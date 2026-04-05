"""129-channel EGI HydroCel GSN electrode montage for HBN-EEG."""

from __future__ import annotations

from pathlib import Path

import mne

_SFP_PATH = Path(__file__).parent / "assets" / "GSN_HydroCel_129.sfp"


def load_npf_montage(sfreq: float = 100.0) -> mne.Info:
    """Load the GSN-HydroCel-129 montage as an MNE Info object.

    Reads the .sfp file bundled in npf/data/assets/, excludes fiducials
    (NZ, LPA, RPA), and returns an Info with 129 EEG channels.
    """
    montage = mne.channels.read_custom_montage(str(_SFP_PATH))
    fiducials = {"NZ", "LPA", "RPA"}
    ch_names = [n for n in montage.ch_names if n not in fiducials][:129]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage, on_missing="ignore")
    return info


def load_chs_info(sfreq: float = 100.0) -> list[dict]:
    """Return chs_info list compatible with braindecode SignalJEPA.

    MNE stores channel positions in loc[0:3], but braindecode expects them
    in loc[3:6], so we copy them over.
    """
    info = load_npf_montage(sfreq=sfreq)
    chs_info = info["chs"]
    for ch in chs_info:
        ch["loc"][3:6] = ch["loc"][0:3].copy()
    return chs_info
