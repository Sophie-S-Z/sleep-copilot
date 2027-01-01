"""How much review the flags ask for, and how many of the scorers' errors they catch.

Usage: python scripts/benchmark.py NIGHTS_DIR SLEEPYLAND_DIR [--out docs/benchmark.md]

NIGHTS_DIR holds <night>.edf and <night>_human.csv, as scripts/prepare_sleep_edf.py writes them.
SLEEPYLAND_DIR is the SLEEPYLAND-PLUS output for the same EDF files. The human hypnogram is the reference,
and it never takes part in the vote. A perfect reviewer is assumed: every flagged epoch gets the human stage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sleepcopilot import night as nt
from sleepcopilot import scorers as sc
from sleepcopilot.export import kappa
from sleepcopilot.review import agree

SETS = {"YASA (2 EEG channels)": "yasa", "SLEEPYLAND (3 models)": "sly", "All 5": "all"}
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


def load(nights: Path, sly: Path) -> list[tuple[str, dict[str, list[sc.Scorer]], np.ndarray]]:
    out = []
    for edf in sorted(nights.glob("*.edf")):
        night = nt.read(edf)
        human = sc.read(edf.with_name(f"{edf.stem}_human.csv"), night).votes
        y, s = sc.yasa(night), sc.sleepyland(sly, night)
        out.append((edf.stem, {"yasa": y, "sly": s, "all": y + s}, human))
        print(edf.stem, night.n_epochs, "epochs", flush=True)
    return out


def row(data, key: str, threshold: float) -> dict[str, float]:
    total = flagged = errors = caught = correct_after = 0
    cons_all, human_all = [], []
    for _, sets, human in data:
        a = agree(sets[key], threshold)
        flag = a.flag != ""
        ok = human >= 0
        wrong = (a.stage != human) & ok
        total += ok.sum()
        flagged += (flag & ok).sum()
        errors += wrong.sum()
        caught += (wrong & flag).sum()
        correct_after += (ok & (~wrong | flag)).sum()
        cons_all.append(a.stage[ok])
        human_all.append(human[ok])
    c, h = np.concatenate(cons_all), np.concatenate(human_all)
    return {
        "acc": 100 * np.mean(c == h),
        "kappa": kappa(c, h),
        "flagged": 100 * flagged / total,
        "caught": 100 * caught / max(errors, 1),
        "after": 100 * correct_after / total,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("nights", type=Path)
    p.add_argument("sleepyland", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/benchmark.md"))
    args = p.parse_args()
    data = load(args.nights, args.sleepyland)
    n = sum(int((h >= 0).sum()) for *_, h in data)

    lines = [
        f"# Benchmark: {len(data)} Sleep-EDF nights, {n} scored epochs",
        "",
        "Made by `scripts/benchmark.py`. The reference is the human hypnogram shipped with Sleep-EDF Expanded.",
        "A perfect reviewer is assumed: each flagged epoch gets the human stage. Numbers are percent of epochs.",
        "",
        f"Nights: {', '.join(name for name, *_ in data)} (first night of subjects 0 to {len(data) - 1}), each cut to",
        "30 minutes of wake before and after sleep by `scripts/prepare_sleep_edf.py`. YASA ran inside sleep-copilot.",
        "SLEEPYLAND-PLUS ran on CPU with its adult weights, EEG and EOG leads and default preprocessing:",
        "`python run.py --edf_dir NIGHTS --model_name usleep,deepresnet,sleeptransformer --lead_types eeg,eog`.",
        "",
        "## Each scorer alone",
        "",
        "| Scorer | Accuracy | Cohen's κ |",
        "| --- | ---: | ---: |",
    ]
    for i, s in enumerate(data[0][1]["all"]):
        v = np.concatenate([sets["all"][i].votes[h >= 0] for _, sets, h in data])
        h = np.concatenate([h[h >= 0] for *_, h in data])
        lines.append(f"| {s.name} | {100 * np.mean(v == h):.1f} | {kappa(v, h):.3f} |")
    lines += [
        "",
        "## Consensus and review",
        "",
        "An epoch is flagged when the mean probability of the consensus stage is below the threshold.",
        "*Errors caught* is the share of the consensus errors that fall in flagged epochs.",
        "",
        "| Scorers | Threshold | Consensus accuracy | κ | Flagged | Errors caught | Accuracy after review |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in SETS.items():
        for t in THRESHOLDS:
            r = row(data, key, t)
            lines.append(
                f"| {label} | {t} | {r['acc']:.1f} | {r['kappa']:.3f} | {r['flagged']:.1f} "
                f"| {r['caught']:.1f} | {r['after']:.1f} |"
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
