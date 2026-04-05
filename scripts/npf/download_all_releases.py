"""Download all HBN-EEG releases (R1-R11) via eegdash.

Resume-safe: eegdash caches downloaded files, so re-running skips existing data.
Downloads the FULL datasets (not mini). Total expected size: ~1.1 TB.

Destination: /mnt/hdd/datasets/eegdash_cache (already symlinked from /home/varun/eegdash_cache)

Usage:
    uv run python scripts/npf/download_all_releases.py
    uv run python scripts/npf/download_all_releases.py --releases R1 R6 R11
    uv run python scripts/npf/download_all_releases.py --n-jobs 16
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

from eegdash.dataset import EEGChallengeDataset
from joblib import Parallel, delayed

warnings.filterwarnings("ignore", category=UserWarning, module="eegdash")

DEFAULT_CACHE_DIR = Path("/mnt/hdd/datasets/eegdash_cache")
ALL_RELEASES = [f"R{i}" for i in range(1, 12)]


def _materialize(dataset_entry) -> str:
    """Trigger download of one subject's data by accessing .raw."""
    try:
        _ = dataset_entry.raw
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def download_release(release: str, cache_dir: Path, n_jobs: int) -> tuple[int, int]:
    """Download one release. Returns (n_ok, n_err)."""
    print(f"\n=== {release} ===")
    t0 = time.time()
    dataset = EEGChallengeDataset(
        release=release, mini=False, cache_dir=str(cache_dir),
    )
    n = len(dataset.datasets)
    print(f"  {n} subjects listed; materializing raws (n_jobs={n_jobs})...")
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_materialize)(d) for d in dataset.datasets
    )
    ok = sum(1 for r in results if r == "ok")
    err = n - ok
    dt = time.time() - t0
    print(f"  {release}: {ok} ok, {err} errors, {dt:.1f}s")
    return ok, err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--releases", nargs="+", default=ALL_RELEASES,
                        help="Subset of releases to download (default: R1-R11)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR,
                        help="Destination cache dir")
    parser.add_argument("--n-jobs", type=int, default=8,
                        help="Parallel workers per release (default: 8)")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cache dir: {args.cache_dir}")
    print(f"Releases:  {args.releases}")
    print(f"Workers:   {args.n_jobs}")

    t_start = time.time()
    totals = {"ok": 0, "err": 0}
    for release in args.releases:
        try:
            ok, err = download_release(release, args.cache_dir, args.n_jobs)
            totals["ok"] += ok
            totals["err"] += err
        except KeyboardInterrupt:
            print(f"\nInterrupted during {release}. Re-run to resume.")
            sys.exit(130)
        except Exception as exc:
            print(f"\nFailed on {release}: {exc}")
            continue

    print("\n" + "=" * 50)
    print(f"Total: {totals['ok']} subjects ok, {totals['err']} errors")
    print(f"Elapsed: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
