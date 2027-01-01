"""Agreement between scorers, and the review session that settles the epochs they dispute."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .night import EPOCH, Night, display
from .scorers import STAGES, Scorer

THRESHOLD = 0.6  # mean probability of the consensus stage below which an epoch goes to review


@dataclass
class Agreement:
    stage: np.ndarray  # consensus stage per epoch, -1 where no scorer gave one
    confidence: np.ndarray  # mean probability of the consensus stage
    votes: np.ndarray  # (scorers, epochs), -1 where a scorer gave no stage
    flag: np.ndarray  # "" clear, "split" low confidence and scorers differ, "unsure" low confidence, "unscored"


def agree(scorers: list[Scorer], threshold: float = THRESHOLD) -> Agreement:
    """Soft vote: average the stage probabilities, and flag the epochs whose consensus is below the threshold.

    A vote that differs from the consensus only names the reason. On Sleep-EDF the threshold alone catches
    as many errors per flagged epoch as a rule that also flags every split (see docs/benchmark.md).
    """
    p = np.stack([s.probs for s in scorers])
    scored = ~np.isnan(p).any(axis=2)
    with np.errstate(invalid="ignore"):
        mean = np.nansum(p, axis=0) / scored.sum(axis=0)[:, None]
    any_scored = scored.any(axis=0)
    stage = np.where(any_scored, np.nan_to_num(mean, nan=-1).argmax(axis=1), -1)
    confidence = np.where(any_scored, np.take_along_axis(np.nan_to_num(mean), stage.clip(0)[:, None], 1)[:, 0], 0.0)
    votes = np.stack([s.votes for s in scorers])
    split = ((votes != stage) & (votes >= 0)).any(axis=0)
    low = confidence < threshold
    flag = np.select([~any_scored, low & split, low], ["unscored", "split", "unsure"], "")
    return Agreement(stage, confidence, votes, flag)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Session:
    """One night under review. The log on disk is rewritten after every decision, so a review can stop and resume."""

    def __init__(self, night: Night, scorers: list[Scorer], out: Path, threshold: float = THRESHOLD):
        if not scorers:
            raise ValueError("No scorers. Leave YASA on, or add one with --scorer.")
        if len({s.name for s in scorers}) < len(scorers):
            raise ValueError("Two scorers have the same name. Name them with --scorer NAME=FILE.")
        self.night, self.scorers, self.out, self.threshold = night, scorers, out, threshold
        self.agreement = agree(scorers, threshold)
        self.lock = threading.Lock()
        self.decisions: dict[int, dict] = {}
        self.reviewer = ""
        self.signed: str | None = None
        self.resumed = self._resume()
        self.channels, self.traces, self.sfreq = display(night)

    @property
    def log_path(self) -> Path:
        return self.out / "review.json"

    @property
    def final(self) -> np.ndarray:
        stage = self.agreement.stage.copy()
        for e, d in self.decisions.items():
            stage[e] = STAGES.index(d["stage"])
        return stage

    def decide(self, epoch: int, stage: str | None) -> None:
        """Set the stage of an epoch, or clear the reviewer's stage when stage is None."""
        if not 0 <= epoch < self.night.n_epochs:
            raise ValueError(f"Epoch {epoch} is outside the night (0 to {self.night.n_epochs - 1}).")
        if stage is None:
            self.decisions.pop(epoch, None)
        elif stage in STAGES:
            before = int(self.agreement.stage[epoch])
            self.decisions[epoch] = {"stage": stage, "consensus": STAGES[before] if before >= 0 else None, "at": _now()}
        else:
            raise ValueError(f"Unknown stage {stage!r}. Use one of {', '.join(STAGES)}.")
        self.signed = None  # a change after sign-off needs a new sign-off
        self.save()

    def sign(self, reviewer: str) -> None:
        if not reviewer.strip():
            raise ValueError("Enter the reviewer's name or initials to sign off.")
        self.reviewer, self.signed = reviewer.strip(), _now()
        self.save()

    def window(self, epoch: int, context: int = 1) -> dict:
        """The traces from `context` epochs before to `context` epochs after one epoch."""
        if not 0 <= epoch < self.night.n_epochs:
            raise ValueError(f"Epoch {epoch} is outside the night.")
        per = int(round(EPOCH * self.sfreq))
        lo, hi = max(epoch - context, 0), min(epoch + context + 1, self.night.n_epochs)
        return {"first": lo, "last": hi - 1, "sfreq": self.sfreq, "data": self.traces[:, lo * per : hi * per]}

    def log(self) -> dict:
        flagged = self.agreement.flag != ""
        return {
            "tool": f"sleep-copilot {__version__}",
            "input": {"file": self.night.path.name, "sha256": self.night.sha256, "epochs": self.night.n_epochs},
            "threshold": self.threshold,
            "scorers": [{"name": s.name, "source": s.source} for s in self.scorers],
            "flagged": int(flagged.sum()),
            "reviewed_flagged": int(sum(flagged[e] for e in self.decisions)),
            "decisions": {str(e): d for e, d in sorted(self.decisions.items())},
            "reviewer": self.reviewer,
            "signed": self.signed,
        }

    def save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.log_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.log(), indent=1))
        os.replace(tmp, self.log_path)  # never leave a half-written log

    def _resume(self) -> bool:
        """Load earlier decisions when the log is for the same file and the same scorers."""
        if not self.log_path.exists():
            return False
        old = json.loads(self.log_path.read_text())
        if old["input"]["sha256"] != self.night.sha256:
            raise ValueError(f"{self.log_path} belongs to another recording. Choose another --out folder.")
        if [s["name"] for s in old["scorers"]] != [s.name for s in self.scorers] or old["threshold"] != self.threshold:
            raise ValueError(f"{self.log_path} was made with other scorers or another threshold. Use another --out.")
        self.decisions = {int(e): d for e, d in old["decisions"].items()}
        self.reviewer, self.signed = old.get("reviewer", ""), old.get("signed")
        return True
