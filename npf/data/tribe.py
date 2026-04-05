"""TRIBE v2 wrapper for HBN movie stimuli.

Thin layer over `tribev2.demo_utils.TribeModel` that:
  - Caches source-level predictions per video (same stimulus → same preds for all subjects)
  - Handles the HBN video-duration mismatch: YouTube videos may be longer than
    the clip HBN actually showed; crop to `hbn_duration_sec` if specified.
  - Optionally captures intermediate encoder latents via forward hooks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class TRIBEPredictions:
    preds: np.ndarray          # (n_timesteps, n_vertices)  — 1 TR = 1 sec
    segments: list             # list of segment info from tribev2
    video_path: str
    video_duration_sec: float  # full video duration
    tribe_sec_per_step: float  # seconds per prediction timestep (1.0 for fMRI)
    hbn_crop_sec: float | None = None  # if set, preds were computed on [0, hbn_crop_sec]
    latents: dict[int, np.ndarray] = field(default_factory=dict)


class TRIBEExtractor:
    """Load TRIBE v2 once, reuse for many videos.

    Args:
        cache_folder: HuggingFace model cache.
        capture_latents: if True, register forward hooks to capture encoder layers.
        layer_indices: encoder layer indices to capture (None → all).
    """

    def __init__(
        self,
        cache_folder: str | Path = "./cache/tribev2",
        capture_latents: bool = False,
        layer_indices: list[int] | None = None,
    ) -> None:
        from tribev2.demo_utils import TribeModel

        self.cache_folder = Path(cache_folder)
        self.cache_folder.mkdir(parents=True, exist_ok=True)
        self.model = TribeModel.from_pretrained(
            "facebook/tribev2", cache_folder=self.cache_folder,
        )
        self.capture_latents = capture_latents
        self.layer_indices = layer_indices
        self._hooks: list = []
        self._latents: dict[int, Any] = {}

    # --------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------

    def extract_video(
        self,
        video_path: str | Path,
        hbn_crop_sec: float | None = None,
        cache_path: Path | None = None,
        drop_text_events: bool = False,
    ) -> TRIBEPredictions:
        """Run TRIBE v2 on a video.

        Args:
            video_path: path to the .mp4 stimulus.
            hbn_crop_sec: if set, crop the video to its first `hbn_crop_sec`
                seconds before TRIBE inference, matching HBN's played clip.
                When None, use the full video.
            cache_path: .npz file to cache predictions. If it exists, load it
                instead of re-running TRIBE.
        """
        video_path = Path(video_path)
        cache_path = Path(cache_path) if cache_path else None

        if cache_path and cache_path.exists():
            data = np.load(cache_path, allow_pickle=True)
            return TRIBEPredictions(
                preds=data["preds"],
                segments=list(data["segments"]),
                video_path=str(video_path),
                video_duration_sec=float(data["video_duration_sec"]),
                tribe_sec_per_step=float(data["tribe_sec_per_step"]),
                hbn_crop_sec=(
                    float(data["hbn_crop_sec"])
                    if data["hbn_crop_sec"].item() is not None
                    else None
                ),
            )

        # Optionally crop video to HBN's played duration
        inference_path = video_path
        if hbn_crop_sec is not None:
            inference_path = self._crop_video(video_path, hbn_crop_sec)

        if self.capture_latents:
            self._register_hooks()

        df = self.model.get_events_dataframe(video_path=str(inference_path))
        if drop_text_events:
            df = df[~df["type"].isin(["Text", "Word", "Sentence"])].reset_index(drop=True)
        preds, segments = self.model.predict(events=df)

        if self.capture_latents:
            self._remove_hooks()
            # Concatenate per-batch outputs along batch dim, flatten (batch, seq) → time
            for idx, buffers in self._latent_buffers.items():
                if not buffers:
                    continue
                stacked = torch.cat(buffers, dim=0)  # (n_batches_concat, seq, hidden)
                # Flatten batch×seq into single time dimension
                flat = stacked.reshape(-1, stacked.shape[-1])  # (total_time, hidden)
                self._latents[idx] = flat.numpy()

        result = TRIBEPredictions(
            preds=np.asarray(preds),
            segments=list(segments),
            video_path=str(video_path),
            video_duration_sec=self._probe_duration(video_path),
            tribe_sec_per_step=1.0,
            hbn_crop_sec=hbn_crop_sec,
            latents=dict(self._latents),
        )

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                preds=result.preds,
                segments=np.array(result.segments, dtype=object),
                video_duration_sec=result.video_duration_sec,
                tribe_sec_per_step=result.tribe_sec_per_step,
                hbn_crop_sec=np.array(
                    hbn_crop_sec if hbn_crop_sec is not None else None,
                    dtype=object,
                ),
            )

        return result

    # --------------------------------------------------------------
    # Helpers
    # --------------------------------------------------------------

    @staticmethod
    def _probe_duration(video_path: Path) -> float:
        import subprocess

        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(video_path)],
            capture_output=True, text=True, check=True,
        )
        return float(out.stdout.strip())

    def _crop_video(self, video_path: Path, duration_sec: float) -> Path:
        """Re-encode first `duration_sec` seconds using ffmpeg."""
        import subprocess

        cropped = self.cache_folder / f"{video_path.stem}_crop{int(duration_sec)}.mp4"
        if cropped.exists():
            return cropped
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-t", f"{duration_sec}",
             "-c", "copy", str(cropped)],
            check=True, capture_output=True,
        )
        return cropped

    def _register_hooks(self) -> None:
        """Hook the Residual output (layers[i][2]) of each selected encoder layer.

        Each encoder layer is a ModuleList[FFN, Attention, Residual]. ModuleList
        itself has no forward(); we hook the Residual sub-module which produces
        the layer's post-residual output tensor at shape (batch, seq, hidden).
        """
        self._latents = {}
        self._hooks = []
        encoder_layers = self._find_encoder_layers()
        # Accumulate per-batch outputs (the model runs multiple batches per video)
        self._latent_buffers: dict[int, list] = {}
        for idx, layer in enumerate(encoder_layers):
            if self.layer_indices is not None and idx not in self.layer_indices:
                continue
            self._latent_buffers[idx] = []
            # Hook the Residual sub-module (index 2) inside the layer's ModuleList
            target = layer[2] if isinstance(layer, torch.nn.ModuleList) else layer

            def make_hook(i: int):
                def hook_fn(module, inp, out):  # type: ignore[no-untyped-def]
                    t = out[0] if isinstance(out, (tuple, list)) else out
                    self._latent_buffers[i].append(t.detach().cpu())
                return hook_fn

            self._hooks.append(target.register_forward_hook(make_hook(idx)))

    def _find_encoder_layers(self) -> list:
        """TRIBE v2: FmriEncoderModel._model.encoder.layers (ModuleList, 16 layers)."""
        # TribeModel is a pydantic wrapper; the actual nn.Module is at _model
        inner = getattr(self.model, "_model", None)
        if inner is None:
            raise RuntimeError(
                "TribeModel._model is None — did you call from_pretrained?"
            )
        try:
            return list(inner.encoder.layers)
        except AttributeError as exc:
            raise RuntimeError(
                f"Could not find encoder.layers on FmriEncoderModel: {exc}. "
                f"Top-level modules: {[n for n, _ in inner.named_children()]}"
            )

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []
