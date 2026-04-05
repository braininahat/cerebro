"""Batch specparam (FOOOF) aperiodic exponent extraction for EEG.

Two entry points:
- `run_specparam()` — one spectrum per channel, static over the full recording
- `run_specparam_time_resolved()` — sliding-window fits for time-varying exponent
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import mne as _mne  # noqa: F401
    from fooof import FOOOFGroup as _FOOOFGroup  # noqa: F401

try:
    import mne
except ImportError:
    mne = None  # type: ignore

try:
    from fooof import FOOOFGroup
except ImportError:
    FOOOFGroup = None  # type: ignore


@dataclass
class SpecparamResult:
    exponents: np.ndarray       # (n_channels,)
    offsets: np.ndarray         # (n_channels,)
    r_squared: np.ndarray       # (n_channels,)
    peak_params: list           # per-channel peak parameter arrays
    freqs: np.ndarray
    power_spectra: np.ndarray   # (n_channels, n_freqs)
    channel_names: list[str]


def _check_deps() -> None:
    if mne is None:
        raise ImportError("mne is required for specparam. Install with: uv add mne")
    if FOOOFGroup is None:
        raise ImportError("fooof is required for specparam. Install with: uv add fooof")


def _fit_group(
    psds: np.ndarray,
    freqs: np.ndarray,
    freq_range: tuple[float, float],
    peak_width_limits: tuple[float, float],
    max_n_peaks: int,
    min_peak_height: float,
    aperiodic_mode: str,
    n_jobs: int = -1,
) -> Any:
    fg = FOOOFGroup(
        peak_width_limits=list(peak_width_limits),
        max_n_peaks=max_n_peaks,
        min_peak_height=min_peak_height,
        aperiodic_mode=aperiodic_mode,
        verbose=False,
    )
    fg.fit(freqs, psds, list(freq_range), n_jobs=n_jobs)
    return fg


def run_specparam(
    raw: "mne.io.BaseRaw",
    freq_range: tuple[float, float] = (1.0, 40.0),
    peak_width_limits: tuple[float, float] = (1.0, 8.0),
    max_n_peaks: int = 6,
    min_peak_height: float = 0.1,
    aperiodic_mode: str = "fixed",
    n_fft: int = 2048,
    n_overlap: int = 1024,
    n_jobs: int = -1,
) -> SpecparamResult:
    """Fit FOOOF on every channel of an MNE Raw object. Parallelized across channels."""
    _check_deps()

    psds, freqs = mne.time_frequency.psd_array_welch(
        raw.get_data(),
        sfreq=raw.info["sfreq"],
        fmin=freq_range[0],
        fmax=freq_range[1],
        n_fft=n_fft,
        n_overlap=n_overlap,
        verbose=False,
    )

    fg = _fit_group(
        psds, freqs, freq_range, peak_width_limits,
        max_n_peaks, min_peak_height, aperiodic_mode, n_jobs=n_jobs,
    )

    return SpecparamResult(
        exponents=fg.get_params("aperiodic_params", "exponent"),
        offsets=fg.get_params("aperiodic_params", "offset"),
        r_squared=fg.get_params("r_squared"),
        peak_params=[fg.get_fooof(i).peak_params_ for i in range(len(fg))],
        freqs=freqs,
        power_spectra=psds,
        channel_names=list(raw.ch_names),
    )


def fit_aperiodic_loglog(
    psds: np.ndarray,
    freqs: np.ndarray,
    freq_range: tuple[float, float] = (1.0, 40.0),
    exclude_bands: list[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized aperiodic exponent fit via log-log linear regression.

    Assumes 1/f^beta aperiodic signal. Fits log(P) = offset - beta * log(f)
    on log-spaced bins that AVOID the given peak bands. Much faster than
    FOOOF (~1000x) but ignores peak structure — good for sanity checks
    and large-scale screening.

    Args:
        psds: (n_channels, n_freqs) power spectrum.
        freqs: (n_freqs,) frequency bins.
        freq_range: frequencies to include in the fit.
        exclude_bands: list of (lo, hi) bands to exclude (e.g., alpha [(8, 13)]).
            Default excludes alpha [(8, 13)] and low-beta [(13, 20)] to avoid
            common peaks in resting EEG.

    Returns:
        exponents: (n_channels,) aperiodic exponent beta (positive).
        offsets: (n_channels,) log-log intercept.
    """
    if exclude_bands is None:
        exclude_bands = [(8.0, 13.0), (13.0, 20.0)]  # alpha, low-beta

    mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    for lo, hi in exclude_bands:
        mask &= ~((freqs >= lo) & (freqs <= hi))
    mask &= freqs > 0  # log safety

    f_fit = freqs[mask]
    log_f = np.log10(f_fit)
    log_p = np.log10(psds[:, mask] + 1e-20)  # (n_channels, n_freqs_kept)

    # Vectorized linear regression per channel: log_p = a + b * log_f
    # slope = cov / var_f
    log_f_centered = log_f - log_f.mean()
    var_f = (log_f_centered ** 2).sum()
    cov = (log_p - log_p.mean(axis=1, keepdims=True)) @ log_f_centered
    slope = cov / var_f
    intercept = log_p.mean(axis=1) - slope * log_f.mean()

    exponents = -slope  # positive for typical 1/f
    offsets = intercept
    return exponents, offsets


def run_specparam_time_resolved(
    raw: "mne.io.BaseRaw",
    window_sec: float = 2.0,
    step_sec: float = 0.5,
    freq_range: tuple[float, float] = (1.0, 40.0),
    peak_width_limits: tuple[float, float] = (1.0, 8.0),
    max_n_peaks: int = 6,
    min_peak_height: float = 0.1,
    aperiodic_mode: str = "fixed",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliding-window FOOOF fits. Returns (times, exponents, offsets).

    Shapes:
        times: (n_windows,) — midpoint of each window in seconds
        exponents: (n_windows, n_channels)
        offsets: (n_windows, n_channels)
    """
    _check_deps()

    sfreq = raw.info["sfreq"]
    data = raw.get_data()
    _, n_samples = data.shape

    window = int(window_sec * sfreq)
    step = int(step_sec * sfreq)
    n_fft = min(window, 2048)

    times: list[float] = []
    all_exponents: list[np.ndarray] = []
    all_offsets: list[np.ndarray] = []

    for start in range(0, n_samples - window, step):
        segment = data[:, start:start + window]
        psds, freqs = mne.time_frequency.psd_array_welch(
            segment,
            sfreq=sfreq,
            fmin=freq_range[0],
            fmax=freq_range[1],
            n_fft=n_fft,
            n_overlap=n_fft // 2,
            verbose=False,
        )
        fg = _fit_group(
            psds, freqs, freq_range, peak_width_limits,
            max_n_peaks, min_peak_height, aperiodic_mode, n_jobs=-1,
        )
        all_exponents.append(fg.get_params("aperiodic_params", "exponent"))
        all_offsets.append(fg.get_params("aperiodic_params", "offset"))
        times.append((start + window // 2) / sfreq)

    return (
        np.array(times),
        np.array(all_exponents),
        np.array(all_offsets),
    )
