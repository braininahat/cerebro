"""First correlation check: does leadfield-projected TRIBE predict exponent distribution?

For one subject watching The Present:
  1. Load/build leadfield for 129-ch EGI → fsaverage5
  2. Align EEG specparam (1 Hz) with TRIBE predictions (1 Hz)
  3. Project TRIBE source predictions through leadfield → scalp (129 ch)
  4. Compute Pearson r per channel between projected TRIBE and EEG exponent over time
  5. Also: spatial correlation (correlation across channels at each time)
  6. Report summary + save plots
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

from npf.data.hbn_movies import align_subject_movie
from npf.forward_model.leadfield import build_leadfield

DATA_ROOT = Path("/home/varun/eegdash_cache/ds005505")
MOVIE = "FunwithFractals"
TRIBE_CACHE = Path(f"/mnt/hdd/repos/personal/cerebro/cache/npf/tribe/{MOVIE}.npz")
LEADFIELD_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/leadfield.npz")
OUT_DIR = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/phase2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # 1. Leadfield
    print("Building / loading leadfield...")
    leadfield, src, fwd, info = build_leadfield(
        montage_name="GSN-HydroCel-129",
        n_channels=128,
        spacing="ico5",  # matches TRIBE's fsaverage5 (20484 vertices)
        cache_path=LEADFIELD_CACHE,
    )
    print(f"  leadfield shape: {leadfield.shape}  (n_channels, n_sources)")

    # 2. Map TRIBE full fsaverage5 → leadfield source subset
    if src is None:
        # loaded from cache — need to rebuild source info
        ld_data = np.load(LEADFIELD_CACHE)
        lh_vertno = ld_data["lh_vertno"]
        rh_vertno = ld_data["rh_vertno"]
        lh_np = int(ld_data["lh_np"])
    else:
        lh_vertno = src[0]["vertno"]
        rh_vertno = src[1]["vertno"]
        lh_np = src[0]["np"]

    # 3. Pick a subject with FunwithFractals data
    present_files = sorted(list(DATA_ROOT.glob("sub-*/eeg/*task-FunwithFractals_eeg.set")) +
                           list(DATA_ROOT.glob("sub-*/eeg/*task-FunwithFractals_eeg.bdf")))
    # exclude mini dataset subtree to avoid duplicates
    present_files = [p for p in present_files if "bdf-mini" not in str(p)]
    if not present_files:
        raise RuntimeError(f"No FunwithFractals EEG files in {DATA_ROOT}")

    subject = present_files[0].parent.parent.name
    bdf_path = present_files[0]
    events_tsv = bdf_path.parent / f"{subject}_task-FunwithFractals_events.tsv"
    print(f"\nAligning {subject}...")
    print(f"  BDF: {bdf_path}")

    # 4. With ico5 spacing, the leadfield has one column per TRIBE fsaverage5
    #    vertex in the same order: lh vertices 0..10241, then rh 10242..20483.
    assert leadfield.shape[1] == 20484, f"Expected 20484 sources, got {leadfield.shape[1]}"
    full_leadfield = leadfield
    print(f"  leadfield: {full_leadfield.shape} (projects TRIBE fsaverage5 → scalp)")

    pair = align_subject_movie(
        subject=subject,
        movie="FunwithFractals",
        bdf_path=bdf_path,
        events_tsv_path=events_tsv,
        tribe_cache_path=TRIBE_CACHE,
        leadfield=full_leadfield,
    )
    print(f"  aligned {pair.times_sec.shape[0]} timepoints")
    print(f"  eeg_exponents: {pair.eeg_exponents.shape}")
    print(f"  tribe_scalp:   {pair.tribe_scalp.shape}")

    # 5. Correlations
    n_channels_eeg = pair.eeg_exponents.shape[1]
    n_channels_ld = pair.tribe_scalp.shape[1]
    n_match = min(n_channels_eeg, n_channels_ld)
    print(f"\n  n channels EEG={n_channels_eeg}, leadfield={n_channels_ld}, comparing {n_match}")

    # Temporal correlation per channel: (TRIBE_scalp[t,c], exponent[t,c]) over t
    r_per_channel = np.full(n_match, np.nan)
    for c in range(n_match):
        if np.std(pair.tribe_scalp[:, c]) > 1e-10 and np.std(pair.eeg_exponents[:, c]) > 1e-10:
            r_per_channel[c], _ = pearsonr(
                pair.tribe_scalp[:, c], pair.eeg_exponents[:, c],
            )

    # Spatial correlation per timestep: corr across channels at each t
    r_per_time = np.full(pair.times_sec.shape[0], np.nan)
    for t in range(pair.times_sec.shape[0]):
        a = pair.tribe_scalp[t, :n_match]
        b = pair.eeg_exponents[t, :n_match]
        if np.std(a) > 1e-10 and np.std(b) > 1e-10:
            r_per_time[t], _ = pearsonr(a, b)

    print(f"\n=== Temporal r (per channel) ===")
    print(f"  mean |r| = {np.nanmean(np.abs(r_per_channel)):.3f}")
    print(f"  max |r|  = {np.nanmax(np.abs(r_per_channel)):.3f}")
    print(f"  mean r   = {np.nanmean(r_per_channel):.3f}  (signed)")
    print(f"  n channels with |r|>0.1: {(np.abs(r_per_channel) > 0.1).sum()}/{n_match}")

    print(f"\n=== Spatial r (per timestep) ===")
    print(f"  mean |r| = {np.nanmean(np.abs(r_per_time)):.3f}")
    print(f"  max |r|  = {np.nanmax(np.abs(r_per_time)):.3f}")
    print(f"  mean r   = {np.nanmean(r_per_time):.3f}  (signed)")

    # 6. Plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].hist(r_per_channel, bins=30, color="steelblue", alpha=0.7)
    axes[0, 0].axvline(0, color="k", ls="--", lw=1)
    axes[0, 0].set_xlabel("Pearson r (channel-wise, over time)")
    axes[0, 0].set_ylabel("channel count")
    axes[0, 0].set_title("Temporal r distribution")

    axes[0, 1].hist(r_per_time, bins=30, color="coral", alpha=0.7)
    axes[0, 1].axvline(0, color="k", ls="--", lw=1)
    axes[0, 1].set_xlabel("Pearson r (spatial, across channels)")
    axes[0, 1].set_ylabel("timestep count")
    axes[0, 1].set_title("Spatial r distribution")

    # Time course of mean channels
    axes[1, 0].plot(pair.times_sec, pair.tribe_scalp[:, :n_match].mean(axis=1),
                    label="TRIBE scalp (mean ch)")
    axes[1, 0].plot(pair.times_sec, pair.eeg_exponents[:, :n_match].mean(axis=1),
                    label="EEG exponent (mean ch)")
    axes[1, 0].set_xlabel("time (s, from video_start)")
    axes[1, 0].set_ylabel("signal (z-scored)")
    axes[1, 0].legend()
    axes[1, 0].set_title("Time course (mean over channels)")

    axes[1, 1].plot(pair.times_sec, r_per_time, color="purple", alpha=0.7)
    axes[1, 1].axhline(0, color="k", ls="--", lw=1)
    axes[1, 1].set_xlabel("time (s)")
    axes[1, 1].set_ylabel("spatial r")
    axes[1, 1].set_title("Spatial r over movie time")

    plt.tight_layout()
    plot_path = OUT_DIR / f"first_correlation_{subject}_FunwithFractals.png"
    plt.savefig(plot_path, dpi=120)
    print(f"\nSaved plot: {plot_path}")

    # Save numerical results
    np.savez(
        OUT_DIR / f"first_correlation_{subject}_FunwithFractals.npz",
        r_per_channel=r_per_channel,
        r_per_time=r_per_time,
        times_sec=pair.times_sec,
        eeg_exponents=pair.eeg_exponents,
        tribe_scalp=pair.tribe_scalp,
        channel_names=np.array(pair.channel_names),
    )
    print(f"Saved arrays: {OUT_DIR}/first_correlation_{subject}_FunwithFractals.npz")


if __name__ == "__main__":
    main()
