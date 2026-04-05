"""Align TRIBE v2 source predictions with HBN movie-watching EEG.

Pipeline per (subject, movie):
  1. Load raw EEG from BDF
  2. Parse `video_start` / `video_stop` from events.tsv
  3. Crop EEG to the movie window
  4. Compute time-resolved aperiodic exponent (fit_aperiodic_loglog) on 1s windows
  5. Load cached TRIBE predictions (1 Hz, fsaverage5 vertices)
  6. Optionally project TRIBE sources through leadfield to scalp channels
  7. Return an AlignedPair with matching timepoints

The TRIBE predictions are identical for every subject watching the same movie
(fixed stimulus), so they should be extracted once per movie and reused.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import mne
except ImportError:
    mne = None  # type: ignore

from npf.data.specparam import fit_aperiodic_loglog
from npf.data.tribe import TRIBEPredictions


@dataclass
class AlignedPair:
    subject: str
    movie: str
    times_sec: np.ndarray              # (T,) seconds from video_start
    eeg_exponents: np.ndarray          # (T, n_channels)
    eeg_offsets: np.ndarray            # (T, n_channels)
    tribe_sources: np.ndarray          # (T, n_vertices)
    tribe_scalp: np.ndarray | None     # (T, n_channels) if leadfield projected
    channel_names: list[str]


def load_tribe_cache(cache_path: Path) -> TRIBEPredictions:
    data = np.load(cache_path, allow_pickle=True)
    hbn = data["hbn_crop_sec"].item() if data["hbn_crop_sec"].shape == () else None
    return TRIBEPredictions(
        preds=data["preds"],
        segments=list(data["segments"]),
        video_path="",
        video_duration_sec=float(data["video_duration_sec"]),
        tribe_sec_per_step=float(data["tribe_sec_per_step"]),
        hbn_crop_sec=float(hbn) if hbn is not None else None,
    )


def parse_video_window(events_tsv: Path) -> tuple[float, float]:
    """Return (video_start, video_stop) seconds from HBN events.tsv."""
    df = pd.read_csv(events_tsv, sep="\t")
    t_start = None
    t_stop = None
    for _, row in df.iterrows():
        val = str(row["value"])
        if "video_start" in val and t_start is None:
            t_start = float(row["onset"])
        if "video_stop" in val:
            t_stop = float(row["onset"])
    if t_start is None or t_stop is None:
        raise ValueError(f"video_start/video_stop not found in {events_tsv}")
    return t_start, t_stop


def compute_eeg_exponents_1hz(
    raw: "mne.io.BaseRaw",
    window_sec: float = 2.0,
    n_points: int | None = None,
    freq_range: tuple[float, float] = (1.0, 40.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute time-resolved aperiodic exponent at 1 Hz cadence.

    Returns (times_sec, exponents[T, C], offsets[T, C]).
    """
    sfreq = raw.info["sfreq"]
    data = raw.get_data()
    _, n_samples = data.shape
    w = int(window_sec * sfreq)
    step = int(1.0 * sfreq)

    total = (n_samples - w) // step
    if n_points is not None:
        total = min(total, n_points)

    times: list[float] = []
    exps: list[np.ndarray] = []
    offs: list[np.ndarray] = []
    for k in range(total):
        start = k * step
        segment = data[:, start:start + w]
        psds, freqs = mne.time_frequency.psd_array_welch(
            segment, sfreq=sfreq,
            fmin=freq_range[0], fmax=freq_range[1],
            n_fft=min(w, 2048), n_overlap=min(w // 2, 1024),
            verbose=False,
        )
        e, o = fit_aperiodic_loglog(psds, freqs, freq_range=freq_range)
        exps.append(e)
        offs.append(o)
        times.append((start + w / 2) / sfreq)
    return np.array(times), np.array(exps), np.array(offs)


def align_subject_movie(
    subject: str,
    movie: str,
    bdf_path: Path,
    events_tsv_path: Path,
    tribe_cache_path: Path,
    leadfield: np.ndarray | None = None,
    l_freq: float = 0.5,
    h_freq: float = 45.0,
    specparam_window_sec: float = 2.0,
) -> AlignedPair:
    """Align one (subject, movie) into an AlignedPair."""
    if mne is None:
        raise ImportError("mne required")

    # 1. Load EEG (.bdf or .set)
    suffix = Path(bdf_path).suffix.lower()
    if suffix == ".bdf":
        raw = mne.io.read_raw_bdf(str(bdf_path), preload=True, verbose=False)
    elif suffix == ".set":
        raw = mne.io.read_raw_eeglab(str(bdf_path), preload=True, verbose=False)
    elif suffix in (".edf", ".fif"):
        raw = mne.io.read_raw(str(bdf_path), preload=True, verbose=False)
    else:
        raise ValueError(f"Unknown EEG format: {suffix}")
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)

    # 2. Parse video window from events.tsv
    t_start, t_stop = parse_video_window(events_tsv_path)

    # 3. Crop EEG to movie window
    raw_movie = raw.copy().crop(tmin=t_start, tmax=min(t_stop, raw.times[-1]))

    # 4. Load TRIBE predictions — n_timesteps determines alignment length
    tribe = load_tribe_cache(tribe_cache_path)
    n_tribe = tribe.preds.shape[0]

    # 5. Time-resolved exponents at 1 Hz, matching TRIBE's rate
    eeg_times, eeg_exps, eeg_offs = compute_eeg_exponents_1hz(
        raw_movie, window_sec=specparam_window_sec, n_points=n_tribe,
    )

    # Trim TRIBE to match EEG length (short-circuit on whichever is shorter)
    T = min(n_tribe, eeg_times.shape[0])
    tribe_sources = tribe.preds[:T]
    eeg_times = eeg_times[:T]
    eeg_exps = eeg_exps[:T]
    eeg_offs = eeg_offs[:T]

    # 6. Optional leadfield projection
    tribe_scalp: np.ndarray | None = None
    if leadfield is not None:
        tribe_scalp = (leadfield @ tribe_sources.T).T  # (T, n_channels)

    return AlignedPair(
        subject=subject,
        movie=movie,
        times_sec=eeg_times,
        eeg_exponents=eeg_exps,
        eeg_offsets=eeg_offs,
        tribe_sources=tribe_sources,
        tribe_scalp=tribe_scalp,
        channel_names=list(raw_movie.ch_names),
    )
