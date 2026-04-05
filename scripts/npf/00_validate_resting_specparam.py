"""Validate specparam on HBN resting state EEG.

Verifies two known effects:
  1. Eyes-open aperiodic exponent is flatter (smaller) than eyes-closed.
  2. Aperiodic exponent flattens with age across the 5-21 year range.

Uses the mini dataset at /home/varun/eegdash_cache/ds005505/ds005505-bdf-mini
(20 subjects). Reads BIDS-formatted BDF files directly via MNE.

Events marking eyes-open/closed transitions:
  - "instructed_toOpenEyes" (code 20) → eyes-open epoch starts
  - "instructed_toCloseEyes" (code 30) → eyes-closed epoch starts
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from npf.data.specparam import fit_aperiodic_loglog

DATA_ROOT = Path("/home/varun/eegdash_cache/ds005505/ds005505-bdf-mini")
OUT_DIR = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/validation")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_eyes_segments(
    raw: mne.io.BaseRaw,
    events_tsv: Path,
    min_segment_sec: float = 15.0,
) -> dict[str, list[tuple[float, float]]]:
    """Return {'open': [(start, end), ...], 'closed': [(start, end), ...]} in seconds."""
    events = pd.read_csv(events_tsv, sep="\t")
    t_max = raw.times[-1]

    transitions: list[tuple[float, str]] = []
    for _, row in events.iterrows():
        val = str(row["value"])
        if val == "instructed_toOpenEyes":
            transitions.append((float(row["onset"]), "open"))
        elif val == "instructed_toCloseEyes":
            transitions.append((float(row["onset"]), "closed"))

    segments: dict[str, list[tuple[float, float]]] = {"open": [], "closed": []}
    for i, (onset, state) in enumerate(transitions):
        end = transitions[i + 1][0] if i + 1 < len(transitions) else t_max
        if end - onset >= min_segment_sec:
            segments[state].append((onset, end))
    return segments


def mean_exponent_for_segments(
    raw: mne.io.BaseRaw,
    segments: list[tuple[float, float]],
) -> float | None:
    """Concatenate all segments of a state, fit log-log aperiodic, return mean exponent."""
    if not segments:
        return None
    segs = [raw.copy().crop(tmin=s, tmax=e) for s, e in segments]
    combined = mne.concatenate_raws(segs, verbose=False)
    psds, freqs = mne.time_frequency.psd_array_welch(
        combined.get_data(), sfreq=combined.info["sfreq"],
        fmin=1.0, fmax=45.0, n_fft=2048, n_overlap=1024, verbose=False,
    )
    exponents, _ = fit_aperiodic_loglog(psds, freqs, freq_range=(1.0, 40.0))
    return float(np.nanmean(exponents))


def main() -> None:
    participants = pd.read_csv(DATA_ROOT / "participants.tsv", sep="\t")
    subjects = sorted([d.name for d in DATA_ROOT.glob("sub-*") if d.is_dir()])
    print(f"Found {len(subjects)} subjects in mini dataset")

    results: list[dict] = []
    for sub in subjects:
        bdf = DATA_ROOT / sub / "eeg" / f"{sub}_task-RestingState_eeg.bdf"
        events_tsv = DATA_ROOT / sub / "eeg" / f"{sub}_task-RestingState_events.tsv"
        if not bdf.exists() or not events_tsv.exists():
            continue

        try:
            raw = mne.io.read_raw_bdf(str(bdf), preload=True, verbose=False)
            raw.filter(l_freq=0.5, h_freq=45.0, verbose=False)
        except Exception as e:
            print(f"  {sub}: skip (load error: {e})")
            continue

        segs = find_eyes_segments(raw, events_tsv)
        exp_open = mean_exponent_for_segments(raw, segs["open"])
        exp_closed = mean_exponent_for_segments(raw, segs["closed"])

        age_row = participants[participants["participant_id"] == sub]
        age = float(age_row["age"].values[0]) if not age_row.empty else np.nan

        results.append({
            "subject": sub,
            "age": age,
            "exp_open": exp_open,
            "exp_closed": exp_closed,
            "n_open_segs": len(segs["open"]),
            "n_closed_segs": len(segs["closed"]),
        })
        print(f"  {sub} age={age:.1f} | open={exp_open} closed={exp_closed}")

    df = pd.DataFrame(results)
    df.to_csv(OUT_DIR / "resting_exponents.csv", index=False)
    print(f"\nSaved {len(df)} rows → {OUT_DIR / 'resting_exponents.csv'}")

    # Hypothesis 1: eyes-open < eyes-closed
    paired = df.dropna(subset=["exp_open", "exp_closed"])
    if len(paired) > 0:
        delta = paired["exp_closed"] - paired["exp_open"]
        print(f"\n=== H1: eyes-closed > eyes-open ===")
        print(f"  n={len(paired)}")
        print(f"  mean(closed - open) = {delta.mean():.3f} (positive = H1 supported)")
        print(f"  n subjects with closed > open: {(delta > 0).sum()} / {len(paired)}")

    # Hypothesis 2: exponent flattens with age (negative slope)
    age_df = df.dropna(subset=["age"]).copy()
    age_df["mean_exponent"] = age_df[["exp_open", "exp_closed"]].mean(axis=1)
    age_df = age_df.dropna(subset=["mean_exponent"])
    if len(age_df) >= 3:
        slope, intercept = np.polyfit(age_df["age"], age_df["mean_exponent"], 1)
        print(f"\n=== H2: exponent flattens with age (negative slope) ===")
        print(f"  n={len(age_df)}")
        print(f"  slope = {slope:.4f} / year (negative = H2 supported)")
        print(f"  intercept = {intercept:.3f}")

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if len(paired) > 0:
        for _, row in paired.iterrows():
            axes[0].plot(
                [0, 1], [row["exp_open"], row["exp_closed"]],
                "o-", color="steelblue", alpha=0.5,
            )
        axes[0].set_xticks([0, 1])
        axes[0].set_xticklabels(["Eyes Open", "Eyes Closed"])
        axes[0].set_ylabel("Aperiodic exponent")
        axes[0].set_title(f"Eyes state (n={len(paired)})")
        axes[0].grid(alpha=0.3)

    if len(age_df) >= 3:
        axes[1].scatter(age_df["age"], age_df["mean_exponent"], alpha=0.7)
        xs = np.linspace(age_df["age"].min(), age_df["age"].max(), 100)
        axes[1].plot(xs, slope * xs + intercept, "r--", label=f"slope={slope:.3f}/yr")
        axes[1].set_xlabel("Age (years)")
        axes[1].set_ylabel("Mean exponent (open + closed)")
        axes[1].set_title(f"Age gradient (n={len(age_df)})")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "resting_validation.png", dpi=120)
    print(f"\nSaved plot → {OUT_DIR / 'resting_validation.png'}")


if __name__ == "__main__":
    main()
