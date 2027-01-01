"""Cut Sleep-EDF nights to the scored sleep period and save each with its human hypnogram.

Usage: python scripts/prepare_sleep_edf.py RAW_DIR OUT_DIR

RAW_DIR holds Sleep-EDF Expanded cassette files (SC4xxxE0-PSG.edf and SC4xxxxx-Hypnogram.edf) from
https://physionet.org/content/sleep-edfx/1.0.0/ (ODC-By 1.0). Each night keeps 30 minutes of wake before
the first and after the last sleep epoch, the usual practice for this dataset. The output is one EDF with
the EEG, EOG and EMG channels, and one CSV with the human stage of each 30 s epoch.
"""

import sys
from datetime import timedelta
from pathlib import Path

import mne
import numpy as np

EPOCH = 30.0
STAGE = {"W": "W", "1": "N1", "2": "N2", "3": "N3", "4": "N3", "R": "R"}


def human_stages(annot: mne.Annotations, n: int) -> np.ndarray:
    out = np.full(n, "", dtype=object)
    for onset, duration, text in zip(annot.onset, annot.duration, annot.description, strict=True):
        first, count = round(onset / EPOCH), round(duration / EPOCH)
        out[first : first + count] = STAGE.get(text.removeprefix("Sleep stage "), "")
    return out


def main(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for psg in sorted(raw_dir.glob("SC4*-PSG.edf")):
        hyp = next(raw_dir.glob(psg.name[:6] + "*-Hypnogram.edf"))
        raw = mne.io.read_raw_edf(psg, include=["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal", "EMG submental"])
        n = int(raw.times[-1] // EPOCH)
        stages = human_stages(mne.read_annotations(hyp), n)
        sleep = np.flatnonzero(np.isin(stages, ["N1", "N2", "N3", "R"]))
        first, last = max(sleep[0] - 60, 0), min(sleep[-1] + 61, n)
        start = raw.info["meas_date"] + timedelta(seconds=first * EPOCH)
        raw.crop(first * EPOCH, last * EPOCH, include_tmax=False).load_data()
        raw.set_meas_date(start)  # the export writes meas_date as the start time, which crop leaves unchanged
        name = psg.name[:6]
        mne.export.export_raw(out_dir / f"{name}.edf", raw, overwrite=True)
        (out_dir / f"{name}_human.csv").write_text("stage\n" + "\n".join(s or "?" for s in stages[first:last]) + "\n")
        print(name, last - first, "epochs")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
