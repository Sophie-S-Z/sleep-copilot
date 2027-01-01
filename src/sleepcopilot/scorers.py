"""Scorers: each gives one opinion per 30 s epoch, as five stage probabilities.

YASA runs inside the tool. Any other scorer, a model or a person, comes in as a file.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np

from .night import EPOCH, Night

STAGES = ("W", "N1", "N2", "N3", "R")
MAX_YASA = 3  # EEG channels scored by YASA, one scorer each

_WORDS = {
    "W": 0, "WAKE": 0, "N1": 1, "S1": 1, "N2": 2, "S2": 2, "N3": 3, "S3": 3, "S4": 3, "N4": 3,
    "R": 4, "REM": 4,
}  # fmt: skip


def stage_index(text: str) -> int:
    """The stage of a label as 0 W, 1 N1, 2 N2, 3 N3, 4 R, or -1 when the label is no stage.

    Digits follow the YASA coding (0 W, 1 N1, 2 N2, 3 N3, 4 REM), so "4" is REM, while the
    Rechtschaffen and Kales label "S4" or "Sleep stage 4" is N3.
    """
    t = text.strip().upper()
    if m := re.fullmatch(r"SLEEP STAGE (\w+)", t):
        t = {"1": "S1", "2": "S2", "3": "S3", "4": "S4", "?": "?"}.get(m[1], m[1])
    if re.fullmatch(r"-?\d+(\.0+)?", t):
        return int(float(t)) if 0 <= float(t) <= 4 else -1
    return _WORDS.get(t.removeprefix("STAGE ").replace(" ", ""), -1)


@dataclass
class Scorer:
    name: str
    probs: np.ndarray  # (epochs, 5) in STAGES order; a row of NaN where the scorer gave no stage
    source: str

    @property
    def votes(self) -> np.ndarray:
        scored = ~np.isnan(self.probs).any(axis=1)
        return np.where(scored, np.nan_to_num(self.probs, nan=-1).argmax(axis=1), -1)


def one_hot(stages: np.ndarray) -> np.ndarray:
    out = np.full((len(stages), 5), np.nan)
    ok = stages >= 0
    out[ok] = np.eye(5)[stages[ok]]
    return out


def yasa(night: Night) -> list[Scorer]:
    """YASA (Vallat and Walker 2021) on up to three EEG channels, with the first EOG and chin EMG."""
    import warnings

    import yasa as _yasa

    out = []
    for eeg in night.of("eeg")[:MAX_YASA]:
        sls = _yasa.SleepStaging(night.raw, eeg_name=eeg, eog_name=night.first("eog"), emg_name=night.first("emg"))
        with warnings.catch_warnings():  # YASA's classifier was saved with an older scikit-learn
            warnings.simplefilter("ignore", UserWarning)
            proba = sls.predict().proba.rename(columns={"W": "WAKE", "R": "REM"})
        p = proba[["WAKE", "N1", "N2", "N3", "REM"]].to_numpy()
        out.append(Scorer(f"YASA {eeg.removeprefix('EEG ')}", _fit(p, night.n_epochs, eeg), "yasa"))
    return out


SLEEPYLAND_MODELS = {"usleep": "U-Sleep", "deepresnet": "DeepResNet", "sleeptransformer": "SleepTransformer"}


def sleepyland(folder: Path, night: Night) -> list[Scorer]:
    """Each model's result for this night from a SLEEPYLAND-PLUS output folder (its site folder or any parent).

    The all-leads average is preferred, then the average of one lead, as SLEEPYLAND-PLUS writes them.
    """
    out = []
    for model, name in SLEEPYLAND_MODELS.items():
        found = sorted(folder.glob(f"**/{model}/30s/_*/majority/{night.path.stem}_PRED.npy"))
        if found:
            best = next((p for p in found if p.parts[-3] == "_all"), found[0])
            out.append(read(best, night, name))
    if not out:
        raise ValueError(f"No SLEEPYLAND results for {night.path.stem} under {folder}.")
    return out


def _fit(p: np.ndarray, n: int, name: str) -> np.ndarray:
    """Match a scorer's epochs to the night. One epoch more or less is a rounding of the last partial epoch."""
    if abs(len(p) - n) > 1:
        raise ValueError(f"{name} has {len(p)} epochs, the night has {n}. Score the same recording from its start.")
    out = np.full((n, 5), np.nan)
    out[: min(n, len(p))] = p[:n]
    return out


def read(path: Path, night: Night, name: str | None = None) -> Scorer:
    """Read a scorer's file. See the README for the formats."""
    n, suffix = night.n_epochs, path.suffix.lower()
    if suffix == ".npy":
        a = np.load(path)
        p = a.astype(float) if a.ndim == 2 else one_hot(a.astype(int))
    elif suffix == ".annot":
        p = _annot(path)
    elif suffix == ".xml":
        p = _nsrr_xml(path, n)
    elif suffix == ".edf":
        p = _edf_annotations(path, night)
    else:
        p = _table(path)
    if p.shape[1] != 5:
        raise ValueError(f"{path.name}: expected 5 stage columns (W, N1, N2, N3, R), found {p.shape[1]}.")
    p = _fit(p, n, path.name)
    with np.errstate(invalid="ignore"):
        p = p / p.sum(axis=1, keepdims=True)
    return Scorer(name or path.stem.removesuffix("_PRED"), p, str(path))


def _table(path: Path) -> np.ndarray:
    """CSV, TSV or plain text: a stage column, or W, N1, N2, N3, R probability columns, or one stage per line."""
    lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    sep = next((d for d in "\t;" if d in lines[0]), ",")
    rows = list(csv.reader(lines, delimiter=sep))
    head = [h.strip().lower() for h in rows[0]]
    if all(s.lower() in head for s in STAGES):
        cols = [head.index(s.lower()) for s in STAGES]
        return np.array([[float(r[c]) for c in cols] for r in rows[1:]])
    col = next((head.index(h) for h in ("stage", "sleep_stage", "hypnogram", "label") if h in head), None)
    if col is None:
        if len(head) == 1 and stage_index(head[0]) >= 0:
            return one_hot(np.array([stage_index(r[0]) for r in rows]))
        raise ValueError(f"{path.name}: no 'stage' column and no W, N1, N2, N3, R columns.")
    return one_hot(np.array([stage_index(r[col]) for r in rows[1:]]))


def _annot(path: Path) -> np.ndarray:
    """SLEEPYLAND .annot: tab-separated rows with the five probabilities in the meta column."""
    out = []
    for row in csv.DictReader(path.open(), delimiter="\t"):
        meta = dict(kv.split("=") for kv in row["meta"].split(";"))
        out.append([float(meta[f"p{s}"]) for s in STAGES])
    return np.array(out)


def _nsrr_xml(path: Path, n: int) -> np.ndarray:
    """NSRR XML annotations (ScoredEvent with EventType 'Stages'), as the NSRR cohorts ship them."""
    stages = np.full(n + 1, -1)
    for ev in ET.parse(path).getroot().iter("ScoredEvent"):
        if "stage" not in (ev.findtext("EventType") or "").lower():
            continue
        label = (ev.findtext("EventConcept") or "").split("|")[-1]
        label = {"5": "4", "4": "3"}.get(label, label)  # NSRR digits: 4 is stage 4 (N3), 5 is REM
        first = round(float(ev.findtext("Start")) / EPOCH)
        stages[first : first + round(float(ev.findtext("Duration")) / EPOCH)] = stage_index(label)
    return one_hot(stages[:n])


def _edf_annotations(path: Path, night: Night) -> np.ndarray:
    """An EDF+ hypnogram such as Sleep-EDF's, aligned to the night by the recording start times."""
    annot = mne.read_annotations(path)  # onsets from the file's own start, which read_annotations does not return
    began = mne.io.read_raw_edf(path, verbose="error").info["meas_date"]
    shift = (began - night.start).total_seconds() if began and night.start else 0.0
    stages = np.full(night.n_epochs + 1, -1)
    for onset, duration, text in zip(annot.onset + shift, annot.duration, annot.description, strict=True):
        first = round(onset / EPOCH)
        if (s := stage_index(text)) >= 0 and first < len(stages):
            stages[max(first, 0) : first + max(round(duration / EPOCH), 1)] = s
    return one_hot(stages[: night.n_epochs])
