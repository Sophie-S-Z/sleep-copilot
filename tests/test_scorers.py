from pathlib import Path

import numpy as np
import pytest

from sleepcopilot import night as nt
from sleepcopilot import scorers as sc

from .conftest import EPOCHS


@pytest.mark.parametrize(
    ("text", "want"),
    [("W", 0), ("Wake", 0), ("N1", 1), ("S2", 2), ("Sleep stage 3", 3), ("Sleep stage 4", 3), ("S4", 3),
     ("Sleep stage R", 4), ("REM", 4), ("4", 4), ("0", 0), ("2.0", 2), ("-1", -1), ("Movement time", -1),
     ("Sleep stage ?", -1), ("", -1), ("stage N2", 2)],
)  # fmt: skip
def test_stage_labels(text, want):
    assert sc.stage_index(text) == want


@pytest.mark.parametrize(
    ("name", "want"),
    [("EEG Fpz-Cz", "eeg"), ("C4-M1", "eeg"), ("EEG C3-A2", "eeg"), ("E1-M2", "eog"), ("EOG horizontal", "eog"),
     ("LOC", "eog"), ("Chin1-Chin2", "emg"), ("EMG submental", "emg"), ("M1", None), ("EEG A1-A2", None),
     ("ECG", None), ("Resp oro-nasal", None), ("Leg L", None)],
)  # fmt: skip
def test_channel_kinds(name, want):
    assert nt.kind(name) == want


def test_reads_the_night(night):
    assert night.n_epochs == EPOCHS
    assert night.of("eeg") == ["C4-M1", "C3-M2"] and night.first("eog") == "E1-M2" and night.first("emg")
    assert len(night.sha256) == 64


def test_display_is_filtered_and_in_microvolts(night):
    names, data, sfreq = nt.display(night)
    assert names == ["C4-M1", "C3-M2", "E1-M2", "Chin1-Chin2"] and sfreq == 100
    assert data.shape == (4, EPOCHS * 3000) and data.dtype == np.float32
    assert 10 < np.abs(data[0]).max() < 100  # about 20 µV alpha plus noise
    assert abs(float(np.median(data[2]))) < 5  # the 0.3 Hz high-pass centres the EOG


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_formats_agree(tmp_path, night):
    stages = ["W", "W", "N1", "N2", "N2", "N3", "N3", "N2", "R", "R"] * 2
    idx = np.array([sc.STAGES.index(s) for s in stages])
    probs = np.eye(5)[idx] * 0.8 + 0.04
    np.save(tmp_path / "probs.npy", probs)
    np.save(tmp_path / "labels.npy", idx)
    meta = [";".join(f"p{k}={p:.3f}" for k, p in zip(sc.STAGES, row, strict=True)) for row in probs]
    annot = "class\tinstance\tchannel\tstart\tstop\tmeta\n" + "".join(
        f"stage\t{s}\tc4\t{i * 30}\t{i * 30 + 30}\t{meta[i]}\n" for i, s in enumerate(stages)
    )
    concept = {"W": "Wake|0", "N1": "Stage 1 sleep|1", "N2": "Stage 2 sleep|2", "N3": "Stage 4 sleep|4"}
    concept["R"] = "REM sleep|5"
    xml = (
        "<PSGAnnotation><ScoredEvents>"
        + "".join(
            f"<ScoredEvent><EventType>Stages|Stages</EventType><EventConcept>{concept[s]}</EventConcept>"
            f"<Start>{i * 30}.0</Start><Duration>30.0</Duration></ScoredEvent>"
            for i, s in enumerate(stages)
        )
        + "</ScoredEvents></PSGAnnotation>"
    )
    files = [
        tmp_path / "probs.npy", tmp_path / "labels.npy", write(tmp_path, "x_PRED.annot", annot),
        write(tmp_path, "n.xml", xml), write(tmp_path, "one.txt", "\n".join(stages)),
        write(tmp_path, "col.csv", "epoch,stage\n" + "".join(f"{i},{s}\n" for i, s in enumerate(stages))),
        write(tmp_path, "tab.tsv", "Stage\n" + "\n".join(stages)),
        write(tmp_path, "p.csv", "W;N1;N2;N3;R\n" + "\n".join(";".join(map(str, r)) for r in probs)),
    ]  # fmt: skip
    for f in files:
        s = sc.read(f, night)
        assert (s.votes == idx).all(), f.name
        assert np.allclose(np.nansum(s.probs, axis=1), 1), f.name
    assert sc.read(tmp_path / "x_PRED.annot", night).name == "x"


def test_edf_hypnogram_is_aligned_by_start_time(tmp_path, night):
    from datetime import timedelta

    import mne

    # Scoring starts 60 s after the recording: the first two epochs have no stage
    start = night.start + timedelta(seconds=60)
    path = tmp_path / "hyp-annot.edf"
    raw = mne.io.RawArray(np.zeros((1, 700)), mne.create_info(["x"], 1.0), verbose="error")
    raw.set_meas_date(start)
    raw.set_annotations(mne.Annotations([0, 90], [90, 600], ["Sleep stage W", "Sleep stage 2"], orig_time=start))
    mne.export.export_raw(path, raw, overwrite=True, verbose="error")
    v = sc.read(path, night).votes
    assert list(v[:7]) == [-1, -1, 0, 0, 0, 2, 2]


def test_length_mismatch_is_refused(tmp_path, night):
    with pytest.raises(ValueError, match="epochs"):
        sc.read(write(tmp_path, "short.txt", "W\n" * 5), night)
    one_more = sc.read(write(tmp_path, "long.txt", "W\n" * (EPOCHS + 1)), night)
    assert len(one_more.votes) == EPOCHS


def test_bad_tables_are_refused(tmp_path, night):
    with pytest.raises(ValueError, match="stage"):
        sc.read(write(tmp_path, "x.csv", "a,b\n1,2\n"), night)


def test_sleepyland_folder(tmp_path, night):
    p = np.full((EPOCHS, 5), 0.2)
    for model, lead in (("usleep", "_all"), ("usleep", "_eeg"), ("deepresnet", "_eeg")):
        d = tmp_path / "site" / model / "30s" / lead / "majority"
        d.mkdir(parents=True)
        np.save(d / f"{night.path.stem}_PRED.npy", p)
    found = sc.sleepyland(tmp_path, night)
    assert [s.name for s in found] == ["U-Sleep", "DeepResNet"]
    assert Path(found[0].source).parts[-3] == "_all"
    with pytest.raises(ValueError, match="No SLEEPYLAND"):
        sc.sleepyland(tmp_path / "site" / "none", night)


def test_yasa_scores_each_eeg_channel(night):
    out = sc.yasa(night)
    assert [s.name for s in out] == ["YASA C4-M1", "YASA C3-M2"]
    assert out[0].probs.shape == (EPOCHS, 5) and np.allclose(out[0].probs.sum(axis=1), 1)
