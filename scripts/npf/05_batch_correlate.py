"""Run the TRIBE ↔ EEG correlation on all currently-downloaded subjects.

Runnable while the full HBN download is still in progress. Enumerates all
subjects with FunwithFractals EEG (or specified movie) + events files, aligns
each with cached TRIBE predictions, reports correlations across subjects.

Uses existing cached TRIBE predictions at cache/npf/tribe/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

from npf.data.hbn_movies import align_subject_movie
from npf.forward_model.leadfield import build_leadfield

DATA_ROOT = Path("/mnt/hdd/datasets/eegdash_cache")
LEADFIELD_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/leadfield.npz")
OUT_DIR = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/phase2.5")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_subjects_with_movie(movie: str) -> list[tuple[str, Path, Path]]:
    """Return [(subject, eeg_file, events_file), ...] for all available subjects."""
    results: list[tuple[str, Path, Path]] = []
    for ext in ("set", "bdf"):
        for eeg_file in sorted(DATA_ROOT.glob(f"**/*task-{movie}_eeg.{ext}")):
            if "bdf-mini" in str(eeg_file):
                continue
            subject = eeg_file.parent.parent.name
            events = eeg_file.parent / f"{subject}_task-{movie}_events.tsv"
            if events.exists():
                results.append((subject, eeg_file, events))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", default="FunwithFractals")
    parser.add_argument("--max-subjects", type=int, default=0,
                        help="0 = all available")
    args = parser.parse_args()

    # Leadfield
    print("Loading leadfield...")
    leadfield, _, _, _ = build_leadfield(
        montage_name="GSN-HydroCel-129", n_channels=128,
        spacing="ico5", cache_path=LEADFIELD_CACHE,
    )
    print(f"  leadfield: {leadfield.shape}")

    # TRIBE cache check
    tribe_cache = Path(f"/mnt/hdd/repos/personal/cerebro/cache/npf/tribe/{args.movie}.npz")
    if not tribe_cache.exists():
        raise FileNotFoundError(f"TRIBE cache missing: {tribe_cache}")

    # Enumerate subjects
    subjects = find_subjects_with_movie(args.movie)
    if args.max_subjects > 0:
        subjects = subjects[:args.max_subjects]
    print(f"\nFound {len(subjects)} subjects with {args.movie}")

    # Align each
    all_r_per_channel: list[np.ndarray] = []
    all_r_per_time: list[np.ndarray] = []
    per_subject: list[dict] = []
    t0 = time.time()

    for i, (subject, eeg_path, events_path) in enumerate(subjects):
        try:
            pair = align_subject_movie(
                subject=subject, movie=args.movie,
                bdf_path=eeg_path, events_tsv_path=events_path,
                tribe_cache_path=tribe_cache, leadfield=leadfield,
            )
        except Exception as exc:
            print(f"  [{i+1}/{len(subjects)}] {subject}: skip ({exc.__class__.__name__})")
            continue

        n_ch = min(pair.tribe_scalp.shape[1], pair.eeg_exponents.shape[1])
        # Temporal r per channel
        r_ch = np.full(n_ch, np.nan)
        for c in range(n_ch):
            a = pair.tribe_scalp[:, c]
            b = pair.eeg_exponents[:, c]
            if a.std() > 1e-10 and b.std() > 1e-10:
                r_ch[c], _ = pearsonr(a, b)
        # Spatial r per timestep
        T = pair.times_sec.shape[0]
        r_t = np.full(T, np.nan)
        for t in range(T):
            a = pair.tribe_scalp[t, :n_ch]
            b = pair.eeg_exponents[t, :n_ch]
            if a.std() > 1e-10 and b.std() > 1e-10:
                r_t[t], _ = pearsonr(a, b)

        all_r_per_channel.append(r_ch)
        all_r_per_time.append(r_t)
        per_subject.append({
            "subject": subject,
            "n_timepoints": T,
            "mean_abs_r_channel": float(np.nanmean(np.abs(r_ch))),
            "mean_abs_r_time": float(np.nanmean(np.abs(r_t))),
            "max_abs_r_channel": float(np.nanmax(np.abs(r_ch))),
            "max_abs_r_time": float(np.nanmax(np.abs(r_t))),
        })

        if (i + 1) % 10 == 0 or i == len(subjects) - 1:
            dt = time.time() - t0
            print(f"  [{i+1}/{len(subjects)}] processed in {dt:.1f}s")

    if not all_r_per_channel:
        print("No subjects aligned successfully.")
        return

    # Group-level stats
    r_ch_stack = np.stack(all_r_per_channel)  # (N_sub, n_channels)
    r_t_flat = np.concatenate(all_r_per_time)

    group_r_per_channel = np.nanmean(r_ch_stack, axis=0)  # average across subjects
    group_r_per_channel_abs = np.nanmean(np.abs(r_ch_stack), axis=0)

    print(f"\n=== Group results (N={len(per_subject)} subjects) ===")
    print(f"  Mean of subject-level mean|r_channel|: {np.mean([s['mean_abs_r_channel'] for s in per_subject]):.3f}")
    print(f"  Mean of subject-level max|r_channel|:  {np.mean([s['max_abs_r_channel'] for s in per_subject]):.3f}")
    print(f"  Group mean r_channel (signed):         {np.nanmean(group_r_per_channel):+.3f}")
    print(f"  Group mean |r_channel|:                {np.nanmean(group_r_per_channel_abs):.3f}")
    print(f"  Group max |r_channel| (subject-avg):   {np.nanmax(group_r_per_channel_abs):.3f}")
    print(f"  Pooled spatial r: mean={np.nanmean(r_t_flat):+.3f}, |r|={np.nanmean(np.abs(r_t_flat)):.3f}")

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].hist([s["mean_abs_r_channel"] for s in per_subject], bins=20, color="steelblue")
    axes[0].set_xlabel("per-subject mean |r| (channels)")
    axes[0].set_ylabel("subject count")
    axes[0].set_title(f"Temporal correlation distribution (N={len(per_subject)})")

    axes[1].hist(group_r_per_channel, bins=30, color="coral")
    axes[1].axvline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("group-averaged r per channel")
    axes[1].set_ylabel("channel count")
    axes[1].set_title("Signed group r_channel")

    axes[2].hist(r_t_flat[~np.isnan(r_t_flat)], bins=50, color="purple")
    axes[2].axvline(0, color="k", ls="--", lw=1)
    axes[2].set_xlabel("pooled spatial r (all subjects, all timesteps)")
    axes[2].set_ylabel("count")
    axes[2].set_title("Spatial correlations")
    plt.tight_layout()

    plot_path = OUT_DIR / f"batch_correlation_{args.movie}_N{len(per_subject)}.png"
    plt.savefig(plot_path, dpi=120)
    print(f"\nSaved plot: {plot_path}")

    np.savez(
        OUT_DIR / f"batch_correlation_{args.movie}_N{len(per_subject)}.npz",
        r_ch_stack=r_ch_stack,
        r_t_flat=r_t_flat,
        group_r_per_channel=group_r_per_channel,
        subjects=np.array([s["subject"] for s in per_subject]),
    )


if __name__ == "__main__":
    main()
