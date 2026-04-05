"""Run TRIBE v2 on HBN movie stimuli and cache source-level predictions.

HBN used slightly trimmed clips of YouTube videos (detected via events.tsv):
  DespicableMe     : 170.5s  (YouTube HNXxJIhVALI)
  ThePresent       : 203.0s  (YouTube 3XA0bB79oGc, actual: 258.5s)
  FunwithFractals  : 163.0s  (YouTube XwWyTts06tU, actual: 303.5s)
  DiaryOfAWimpyKid : 117.0s  (YouTube 7ZVEIgPeDCE, removed from YouTube)

We crop the YouTube videos to the HBN duration and run TRIBE v2 inference once.
The resulting source predictions are identical for all subjects (video is fixed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from npf.data.tribe import TRIBEExtractor

STIMULI_DIR = Path("/mnt/hdd/datasets/hbn_stimuli")
CACHE_DIR = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/tribe")

# (video_filename, hbn_duration_sec)
HBN_MOVIES = {
    "DespicableMe":     ("DespicableMe.mp4", 170.5),
    "ThePresent":       ("ThePresent.mp4", 203.0),
    "FunwithFractals":  ("FunwithFractals.mp4", 163.0),
    "DiaryOfAWimpyKid": ("DiaryOfAWimpyKid.mp4", 117.0),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movies", nargs="+", default=None,
                        help="Subset of movie names to process (default: all available)")
    parser.add_argument("--cache-folder", default="/mnt/hdd/repos/personal/cerebro/cache/tribev2",
                        help="Where TRIBE model weights are cached")
    parser.add_argument("--drop-text", action="store_true",
                        help="Drop text/word events (for silent videos / no LLaMA access)")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    available = []
    for name, (fname, dur) in HBN_MOVIES.items():
        if args.movies and name not in args.movies:
            continue
        video_path = STIMULI_DIR / fname
        if not video_path.exists():
            print(f"skip {name}: {video_path} not found")
            continue
        available.append((name, video_path, dur))

    if not available:
        print("No videos to process.")
        return

    print(f"Loading TRIBE v2 (cache={args.cache_folder})...")
    extractor = TRIBEExtractor(cache_folder=args.cache_folder)
    print("Model loaded.\n")

    for name, video_path, dur in available:
        cache_path = CACHE_DIR / f"{name}.npz"
        if cache_path.exists():
            print(f"[{name}] cached at {cache_path}, skipping")
            continue

        print(f"[{name}] inference on {video_path.name} (crop to {dur}s)...")
        result = extractor.extract_video(
            video_path=video_path,
            hbn_crop_sec=dur,
            cache_path=cache_path,
            drop_text_events=args.drop_text,
        )
        print(f"  preds shape: {result.preds.shape}")
        print(f"  cached: {cache_path}")


if __name__ == "__main__":
    main()
