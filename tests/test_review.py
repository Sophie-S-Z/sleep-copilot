import json

import numpy as np
import pytest

from sleepcopilot import export as ex
from sleepcopilot.review import Session, agree
from sleepcopilot.scorers import Scorer, one_hot

from .conftest import EPOCHS


def scorer(name, stages, p=1.0):
    probs = one_hot(np.array(stages))
    if p < 1:
        probs = np.where(np.isnan(probs), np.nan, np.where(probs == 1, p, (1 - p) / 4))
    return Scorer(name, probs, "test")


def test_agreement_flags_low_consensus_only():
    a = scorer("a", [0, 2, 2, -1])
    b = scorer("b", [0, 3, 2, -1])
    c = scorer("c", [0, 2, 2, -1], p=0.4)
    g = agree([a, b, c], threshold=0.7)
    assert list(g.stage) == [0, 2, 2, -1]
    assert list(g.flag) == ["", "split", "", "unscored"]
    assert g.confidence[0] == pytest.approx((1 + 1 + 0.4) / 3)
    assert list(agree([a, b, c], threshold=0.9).flag) == ["unsure", "split", "unsure", "unscored"]
    assert list(g.votes[:, 3]) == [-1, -1, -1]


def test_a_missing_scorer_does_not_dilute_the_others():
    g = agree([scorer("a", [2, 2]), scorer("b", [-1, 2])])
    assert list(g.stage) == [2, 2] and list(g.confidence) == [1.0, 1.0]


def make_session(night, tmp_path, **kw):
    n = night.n_epochs
    a = scorer("a", [0] * 5 + [2] * (n - 5))
    b = scorer("b", [0] * 5 + [1] * 3 + [2] * (n - 8))
    return Session(night, [a, b], tmp_path / "out", **kw)


def test_decide_resume_and_sign(night, tmp_path):
    s = make_session(night, tmp_path)
    flagged = list(np.flatnonzero(s.agreement.flag != ""))
    assert flagged == [5, 6, 7]
    s.decide(5, "N1")
    s.decide(6, "N2")
    s.decide(7, "N2")
    s.decide(6, None)
    assert s.final[5] == 1 and 6 not in s.decisions
    s.sign("AB")
    log = json.loads(s.log_path.read_text())
    assert log["reviewed_flagged"] == 2 and log["signed"] and log["input"]["sha256"] == night.sha256
    again = make_session(night, tmp_path)
    assert again.resumed and set(again.decisions) == {5, 7} and again.reviewer == "AB"
    again.decide(6, "N1")
    assert again.signed is None  # a change after sign-off needs a new sign-off


def test_refusals(night, tmp_path):
    s = make_session(night, tmp_path)
    s.decide(5, "N1")
    for bad in ((-1, "W"), (EPOCHS, "W"), (3, "N4"), (3, "w")):
        with pytest.raises(ValueError):
            s.decide(*bad)
    with pytest.raises(ValueError, match="name"):
        s.sign("  ")
    with pytest.raises(ValueError, match="threshold"):
        make_session(night, tmp_path, threshold=0.5)
    with pytest.raises(ValueError, match="same name"):
        Session(night, [scorer("a", [0] * EPOCHS)] * 2, tmp_path / "o2")


def test_window_clips_at_the_edges(night, tmp_path):
    s = make_session(night, tmp_path)
    w = s.window(0)
    assert (w["first"], w["last"]) == (0, 1) and w["data"].shape == (4, 6000)
    assert s.window(EPOCHS - 1)["last"] == EPOCHS - 1
    with pytest.raises(ValueError):
        s.window(EPOCHS)


def test_export(night, tmp_path):
    s = make_session(night, tmp_path)
    draft = ex.report(s)
    assert "3 flagged epochs are not reviewed yet." in draft
    s.decide(5, "N1")
    s.decide(6, "N1")
    s.decide(7, "W")
    s.sign("A <b>")
    files = ex.export(s)
    text = open(files["report"]).read()
    assert "Signed off by A &lt;b&gt;" in text and "<b>" not in text.split("<main>")[1].split("Signed")[0]
    rows = open(files["hypnogram"]).read().splitlines()
    assert rows[0].startswith("epoch,onset_s,clock,stage,source,consensus,confidence,flag,a,b")
    assert rows[8].split(",")[3:5] == ["W", "reviewer"]
    assert rows[1].split(",")[2] == "22:00:00"
    assert len(rows) == EPOCHS + 1


def test_kappa_handles_constant_input():
    assert np.isnan(ex.kappa(np.array([1, 1]), np.array([1, 1])))
    assert ex.kappa(np.array([0, 1, 2, -1]), np.array([0, 1, 2, 3])) == pytest.approx(1.0)
