"""MNE forward model for the 129-ch EGI HydroCel montage → fsaverage5 source space.

The leadfield matrix L (n_channels, n_sources) maps source-level activity to
scalp potentials: v_scalp = L @ v_source. TRIBE v2 predicts source-level BOLD,
not electrical activity — here the leadfield is used as a GEOMETRIC CONSTRAINT,
telling us which scalp channels are most sensitive to each source vertex
regardless of the prediction modality.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import mne
except ImportError:
    mne = None  # type: ignore


def _check_mne() -> None:
    if mne is None:
        raise ImportError("mne is required for forward model. Install with: uv add mne")


def build_leadfield(
    montage_name: str = "GSN-HydroCel-129",
    n_channels: int = 129,
    spacing: str = "ico4",
    conductivity: tuple[float, float, float] = (0.3, 0.006, 0.3),
    cache_path: Path | str | None = None,
    mindist: float = 5.0,
) -> tuple[np.ndarray, "mne.SourceSpaces", "mne.Forward", "mne.Info"]:
    """Construct the leadfield for GSN-HydroCel-129 → fsaverage5.

    Uses MNE's fsaverage BEM (3-layer: brain 0.3, skull 0.006, scalp 0.3 S/m).
    Downloads fsaverage data if not cached. Caches the result to disk if
    cache_path is given.

    Returns:
        leadfield: (n_channels, n_sources) numpy array
        src: MNE source space
        fwd: full forward solution
        info: MNE Info with montage applied
    """
    _check_mne()

    cache_path = Path(cache_path) if cache_path else None
    if cache_path and cache_path.exists():
        loaded = np.load(cache_path, allow_pickle=True)
        leadfield = loaded["leadfield"]
        # Note: src/fwd/info are not cached; caller must rebuild if needed
        return leadfield, None, None, None  # type: ignore

    montage = mne.channels.make_standard_montage(montage_name)
    ch_names = montage.ch_names[:n_channels]
    info = mne.create_info(ch_names=ch_names, sfreq=256, ch_types="eeg")
    info.set_montage(montage)

    subjects_dir = mne.datasets.fetch_fsaverage(verbose=False)
    subjects_root = Path(subjects_dir).parent

    src = mne.setup_source_space(
        "fsaverage", spacing=spacing,
        subjects_dir=str(subjects_root),
        add_dist=False,
        verbose=False,
    )

    bem_model = mne.make_bem_model(
        "fsaverage",
        conductivity=conductivity,
        subjects_dir=str(subjects_root),
        verbose=False,
    )
    bem = mne.make_bem_solution(bem_model, verbose=False)

    fwd = mne.make_forward_solution(
        info,
        trans="fsaverage",
        src=src,
        bem=bem,
        eeg=True,
        mindist=mindist,
        verbose=False,
    )
    fwd = mne.convert_forward_solution(fwd, force_fixed=True, verbose=False)

    leadfield = fwd["sol"]["data"]  # (n_channels, n_sources)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            leadfield=leadfield,
            channel_names=np.array(ch_names),
            lh_vertno=src[0]["vertno"],
            rh_vertno=src[1]["vertno"],
            lh_np=src[0]["np"],
        )

    return leadfield, src, fwd, info


def project_sources_to_scalp(
    source_activation: np.ndarray,
    leadfield: np.ndarray,
) -> np.ndarray:
    """Project source-level activity to scalp potentials.

    Args:
        source_activation: (n_sources,) or (n_times, n_sources)
        leadfield: (n_channels, n_sources)

    Returns:
        (n_channels,) or (n_times, n_channels)
    """
    if source_activation.ndim == 1:
        return leadfield @ source_activation
    return (leadfield @ source_activation.T).T


def align_tribe_to_source_space(
    tribe_predictions: np.ndarray,
    src: "mne.SourceSpaces",
) -> np.ndarray:
    """Extract forward-model source vertices from TRIBE's full fsaverage5 output.

    TRIBE v2 outputs predictions on the full fsaverage5 mesh (~20k vertices).
    Our forward model uses a subset (determined by `spacing`). This function
    maps TRIBE's dense predictions to the forward model's vertex subset.

    Args:
        tribe_predictions: (n_times, n_vertices_full) — full fsaverage5
        src: MNE source space

    Returns:
        (n_times, n_sources_in_forward_model)
    """
    lh_vertno = src[0]["vertno"]
    rh_vertno = src[1]["vertno"]
    lh_np = src[0]["np"]

    lh_preds = tribe_predictions[:, lh_vertno]
    rh_preds = tribe_predictions[:, rh_vertno + lh_np]
    return np.concatenate([lh_preds, rh_preds], axis=1)
