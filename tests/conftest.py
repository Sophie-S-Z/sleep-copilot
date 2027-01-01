from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np
import pytest

from sleepcopilot import night as nt

EPOCHS = 20


def make_edf(path: Path, epochs: int = EPOCHS, sfreq: float = 100.0) -> Path:
    """A short synthetic night: alpha-like EEG, slow EOG and chin EMG noise, in volts."""
    rng = np.random.default_rng(0)
    t = np.arange(int(epochs * 30 * sfreq)) / sfreq
    eeg = 20e-6 * np.sin(2 * np.pi * 10 * t) + 10e-6 * rng.standard_normal(t.size)
    eog = 50e-6 * np.sin(2 * np.pi * 0.3 * t)
    emg = 5e-6 * rng.standard_normal(t.size)
    info = mne.create_info(["C4-M1", "C3-M2", "E1-M2", "Chin1-Chin2"], sfreq, ["eeg", "eeg", "eog", "emg"])
    raw = mne.io.RawArray(np.vstack([eeg, eeg[::-1], eog, emg]), info, verbose="error")
    raw.set_meas_date(datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc))
    mne.export.export_raw(path, raw, overwrite=True, verbose="error")
    return path


@pytest.fixture(scope="session")
def edf(tmp_path_factory) -> Path:
    return make_edf(tmp_path_factory.mktemp("night") / "night.edf")


@pytest.fixture
def night(edf):
    return nt.read(edf)
