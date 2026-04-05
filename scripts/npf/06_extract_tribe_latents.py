"""Run TRIBE v2 on a movie with intermediate latent capture.

Captures output from transformer encoder layers [3, 7, 11, 15] (early/mid/late/final)
alongside the final predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from npf.data.tribe import TRIBEExtractor


STIMULI_DIR = Path("/mnt/hdd/datasets/hbn_stimuli")
CROP_DIR = Path("/mnt/hdd/repos/personal/cerebro/cache/tribev2")
CACHE_DIR = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/tribe")

HBN_MOVIES = {
    "ThePresent":       ("ThePresent.mp4", 203.0),
    "FunwithFractals":  ("FunwithFractals.mp4", 163.0),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movies", nargs="+", default=["FunwithFractals"])
    parser.add_argument("--layer-indices", nargs="+", type=int,
                        default=[3, 7, 11, 15])
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading TRIBE v2 (layers to hook: {args.layer_indices})...")
    extractor = TRIBEExtractor(
        cache_folder=str(CROP_DIR),
        capture_latents=True,
        layer_indices=args.layer_indices,
    )
    print(f"Model loaded, {len(extractor._find_encoder_layers())} total layers\n")

    for movie in args.movies:
        if movie not in HBN_MOVIES:
            print(f"skip {movie}: unknown")
            continue
        fname, dur = HBN_MOVIES[movie]
        video_path = STIMULI_DIR / fname
        if not video_path.exists():
            print(f"skip {movie}: {video_path} not found")
            continue

        out_cache = CACHE_DIR / f"{movie}_with_latents.npz"
        if out_cache.exists():
            print(f"[{movie}] cached at {out_cache}")
            continue

        print(f"[{movie}] running inference on {fname} (crop {dur}s)...")
        result = extractor.extract_video(
            video_path=video_path,
            hbn_crop_sec=dur,
            cache_path=None,  # save manually with latents below
            drop_text_events=True,
        )
        print(f"  preds: {result.preds.shape}")
        print(f"  latent layers captured: {sorted(result.latents.keys())}")
        for layer_idx, lat in sorted(result.latents.items()):
            print(f"    layer {layer_idx}: shape={lat.shape}, dtype={lat.dtype}")

        # Save
        latent_arrays = {f"latent_{k}": v for k, v in result.latents.items()}
        np.savez(
            out_cache,
            preds=result.preds,
            segments=np.array(result.segments, dtype=object),
            video_duration_sec=result.video_duration_sec,
            tribe_sec_per_step=result.tribe_sec_per_step,
            hbn_crop_sec=np.array(
                result.hbn_crop_sec if result.hbn_crop_sec is not None else None,
                dtype=object,
            ),
            layer_indices=np.array(args.layer_indices),
            **latent_arrays,
        )
        print(f"  saved: {out_cache}")


if __name__ == "__main__":
    main()
