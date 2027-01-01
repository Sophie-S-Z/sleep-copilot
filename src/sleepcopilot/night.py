"""Read one night from an EDF file and sort its channels for scoring and display."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mne
import numpy as np

EPOCH = 30.0  # seconds, the AASM scoring epoch
MAX_SHOWN = 8  # channels in the viewer

_EOG = re.compile(r"EOG|LOC|ROC|\bE[12]\b|EYE", re.I)
_EMG = re.compile(r"CHIN|SUBM|MENT|KINN", re.I)
_EEG = re.compile(r"EEG|\b(FP[12Z]|F[34Z]|C[34Z]|P[34Z]|O[12Z]|T[3-6]|F[78])\b", re.I)


def kind(name: str) -> str | None:
    """The modality of a channel from its label: eog, emg or eeg. None for anything else."""
    if _EOG.search(name):
        return "eog"
    if _EMG.search(name):
        return "emg"
    if _EEG.search(name) and not re.fullmatch(r"(EEG\s*)?[AM][12](-[AM][12])?", name.strip(), re.I):
        return "eeg"
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Night:
    path: Path
    sha256: str
    raw: mne.io.BaseRaw  # EEG, EOG and EMG channels only, in volts
    kinds: dict[str, str]  # channel name -> eeg, eog or emg
    start: datetime | None

    @property
    def n_epochs(self) -> int:
        return int(self.raw.n_times / self.raw.info["sfreq"] // EPOCH)

    def first(self, k: str) -> str | None:
        return next((c for c, v in self.kinds.items() if v == k), None)

    def of(self, k: str) -> list[str]:
        return [c for c, v in self.kinds.items() if v == k]


def read(path: Path) -> Night:
    raw = mne.io.read_raw_edf(path, preload=False, verbose="error")
    kinds = {c: k for c in raw.ch_names if (k := kind(c))}
    if not any(k == "eeg" for k in kinds.values()):
        raise ValueError(f"No EEG channel found in {path.name}. Channels: {', '.join(raw.ch_names)}")
    raw.pick(list(kinds)).load_data(verbose="error")
    if raw.n_times / raw.info["sfreq"] < EPOCH:
        raise ValueError(f"{path.name} is shorter than one 30 s epoch.")
    return Night(path, sha256(path), raw, kinds, raw.info["meas_date"])


def display(night: Night) -> tuple[list[str], np.ndarray, float]:
    """Filtered traces for the viewer (AASM display filters), about 100 Hz, in microvolts."""
    names = (night.of("eeg") + night.of("eog") + night.of("emg"))[:MAX_SHOWN]
    raw = night.raw.copy().pick(names)
    nyq = raw.info["sfreq"] / 2
    for k, (lo, hi) in {"eeg": (0.3, 35.0), "eog": (0.3, 35.0), "emg": (10.0, 100.0)}.items():
        picks = [c for c in names if night.kinds[c] == k]
        if picks and lo < nyq - 1:  # Sleep-EDF stores chin EMG as a 1 Hz envelope: leave such channels as they are
            raw.filter(lo, hi if hi < nyq else None, picks=picks, verbose="error")
    step = max(1, int(raw.info["sfreq"] // 100))
    return names, (raw.get_data()[:, ::step] * 1e6).astype(np.float32), raw.info["sfreq"] / step
