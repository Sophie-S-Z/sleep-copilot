"""Write the reviewed hypnogram, and a report with the sleep statistics and the record of the review."""

from __future__ import annotations

import csv
import html
from datetime import timedelta
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from . import __version__
from .night import EPOCH
from .review import Session
from .scorers import STAGES

_CSS = """
:root{--paper:#fbfbfa;--ink:#1c2230;--ink2:#555d6b;--rule:#e1e3df;--line:#1c2230;--open:#c2410c;--done:#8b919c;
color-scheme:light dark;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
@media (prefers-color-scheme:dark){:root{--paper:#141619;--ink:#e7e9ec;--ink2:#a0a6b0;--rule:#2b2f35;--line:#e7e9ec;
--open:#f08a4b;--done:#6b7280}}
body{margin:0;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}
main{max-width:940px;margin:0 auto;padding:40px 20px 64px}
h1{font-size:20px;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:14px;margin:36px 0 10px}
.meta{color:var(--ink2);margin:0}
.status{margin:16px 0 0;font-weight:600}
table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:6px 12px 6px 0;border-bottom:1px solid var(--rule)}
th{font-weight:500;color:var(--ink2);font-size:12px}
td:not(:first-child),th:not(:first-child){text-align:right}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 40px}
@media(max-width:700px){.grid{grid-template-columns:1fr}}
svg{width:100%;height:auto;margin-top:8px}
svg text{fill:var(--ink2);font-size:11px;text-anchor:end}
.line{fill:none;stroke:var(--line);stroke-width:1.2}
.open{fill:var(--open)}
.done{fill:var(--done)}
p.methods{max-width:70ch;color:var(--ink2)}
code{font-size:12px}
"""

_STATS = [
    ("TIB", "Time in bed", " min"), ("TST", "Total sleep time", " min"), ("SE", "Sleep efficiency", "%"),
    ("SOL", "Sleep onset latency", " min"), ("WASO", "Wake after sleep onset", " min"),
    ("Lat_REM", "REM latency", " min"), ("N1", "N1", " min"), ("N2", "N2", " min"), ("N3", "N3", " min"),
    ("REM", "REM", " min"),
]  # fmt: skip


def clock(s: Session, epoch: int) -> str:
    if s.night.start is None:
        return str(timedelta(seconds=int(epoch * EPOCH)))
    return (s.night.start + timedelta(seconds=epoch * EPOCH)).strftime("%H:%M:%S")


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    ok = (a >= 0) & (b >= 0)
    if ok.sum() == 0 or (len(set(a[ok])) == 1 and len(set(b[ok])) == 1):
        return float("nan")
    return float(cohen_kappa_score(a[ok], b[ok]))


def stats(stage: np.ndarray) -> dict[str, float]:
    import yasa

    labels = np.array([STAGES[i] if i >= 0 else "UNS" for i in stage], dtype=object)
    return yasa.Hypnogram(labels, freq="30s").sleep_statistics()


def export(s: Session) -> dict[str, str]:
    s.out.mkdir(parents=True, exist_ok=True)
    s.save()
    files = {"hypnogram": s.out / "hypnogram.csv", "report": s.out / "report.html", "log": s.log_path}
    _csv(s, files["hypnogram"])
    files["report"].write_text(report(s), encoding="utf-8")
    return {k: str(v) for k, v in files.items()}


def _csv(s: Session, path: Path) -> None:
    a, final = s.agreement, s.final
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["epoch", "onset_s", "clock", "stage", "source", "consensus", "confidence", "flag"]
            + [sc.name for sc in s.scorers]
        )
        for e in range(s.night.n_epochs):
            name = lambda i: STAGES[i] if i >= 0 else ""  # noqa: E731
            w.writerow([
                e, f"{e * EPOCH:g}", clock(s, e), name(final[e]), "reviewer" if e in s.decisions else "consensus",
                name(a.stage[e]), f"{a.confidence[e]:.3f}", a.flag[e], *(name(v) for v in a.votes[:, e]),
            ])  # fmt: skip


def _hypnogram_svg(stage: np.ndarray, flag: np.ndarray, reviewed: set[int]) -> str:
    n, w, h, top = len(stage), 900, 150, 8
    row = {0: 0, 4: 1, 1: 2, 2: 3, 3: 4}  # W at the top, REM below it, then deeper sleep
    y = lambda i: top + row[i] * 26 + 13  # noqa: E731
    x = lambda e: 40 + e * (w - 48) / n  # noqa: E731
    path, last = [], None
    for e, st in enumerate(stage):
        if st < 0:
            last = None
            continue
        path.append(f"{'L' if last is not None else 'M'}{x(e):.1f},{y(st)} L{x(e + 1):.1f},{y(st)}")
        last = st
    marks = "".join(
        f'<rect x="{x(e):.1f}" y="{h - 10}" width="{max(w / n, 1):.1f}" height="6" '
        f'class="{"done" if e in reviewed else "open"}"/>'
        for e in np.flatnonzero(flag != "")
    )
    labels = "".join(f'<text x="32" y="{y(i) + 4}">{STAGES[i]}</text>' for i in row)
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Hypnogram">{labels}'
        f'<path d="{" ".join(path)}" class="line"/>{marks}</svg>'
    )


def report(s: Session) -> str:
    a, final, e = s.agreement, s.final, html.escape
    flagged = np.flatnonzero(a.flag != "")
    changed = [k for k, d in sorted(s.decisions.items()) if d["stage"] != d["consensus"]]
    open_ = [k for k in flagged if k not in s.decisions]
    st = stats(final)
    status = (
        f"Signed off by {e(s.reviewer)} on {e(s.signed[:10])}."
        if s.signed and not open_
        else f"Draft. {len(open_)} flagged epochs are not reviewed yet."
        if open_
        else "Draft. Not signed off yet."
    )
    reasons = {r: int((a.flag == r).sum()) for r in ("split", "unsure", "unscored")}
    rows = "".join(
        f"<tr><td>{label}</td><td>{st[k]:.1f}{unit}</td></tr>" for k, label, unit in _STATS if np.isfinite(st[k])
    )
    scorer_rows = "".join(
        f"<tr><td>{e(sc.name)}</td><td>{100 * np.mean(a.votes[i] == final):.1f}%</td>"
        f"<td>{kappa(a.votes[i], final):.3f}</td></tr>"
        for i, sc in enumerate(s.scorers)
    )
    change_rows = "".join(
        f"<tr><td>{k + 1}</td><td>{clock(s, k)}</td><td>{s.decisions[k]['consensus'] or '–'}</td>"
        f"<td>{s.decisions[k]['stage']}</td></tr>"
        for k in changed
    )
    head = "<tr><th>Epoch</th><th>Time</th><th>Consensus</th><th>Final</th></tr>"
    changes = f"<h2>Changed epochs</h2><table>{head}{change_rows}</table>" if changed else ""
    names = ", ".join(e(sc.name) for sc in s.scorers)
    methods = (
        f"Sleep stages were scored in 30 s epochs by {len(s.scorers)} automatic scorers ({names}). "
        f"Their stage probabilities were averaged, and an epoch went to manual review when the mean probability "
        f"of the consensus stage was below {s.threshold:g}. "
        f"{len(flagged)} of {s.night.n_epochs} epochs ({100 * len(flagged) / s.night.n_epochs:.1f}%) met this rule, "
        f"and a reviewer scored {len(flagged) - len(open_)} of them, changing {len(changed)}. "
        f"Review with sleep-copilot {__version__}."
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sleep review: {e(s.night.path.name)}</title>
<style>
{_CSS}</style></head><body><main>
<h1>{e(s.night.path.name)}</h1>
<p class="meta">{s.night.n_epochs} epochs · {s.night.n_epochs * EPOCH / 3600:.1f} h ·
SHA-256 <code>{s.night.sha256[:16]}</code></p>
<p class="status">{status}</p>
{_hypnogram_svg(final, a.flag, set(s.decisions))}
<p class="meta">Marks under the hypnogram: flagged epochs, <span style="color:var(--done)">reviewed</span> or
<span style="color:var(--open)">not reviewed</span>.</p>
<div class="grid"><section><h2>Sleep statistics</h2><table>{rows}</table></section>
<section><h2>Review</h2><table>
<tr><td>Flagged: low confidence, scorers disagree</td><td>{reasons["split"]}</td></tr>
<tr><td>Flagged: low confidence, scorers agree</td><td>{reasons["unsure"]}</td></tr>
<tr><td>Flagged: no scorer gave a stage</td><td>{reasons["unscored"]}</td></tr>
<tr><td>Flagged epochs reviewed</td><td>{len(flagged) - len(open_)} of {len(flagged)}</td></tr>
<tr><td>Changed from the consensus</td><td>{len(changed)}</td></tr></table>
<h2>Each scorer against the final hypnogram</h2>
<table><tr><th>Scorer</th><th>Agreement</th><th>Cohen's κ</th></tr>{scorer_rows}</table></section></div>
{changes}
<h2>Methods</h2><p class="methods">{methods}</p>
<p class="meta">For research use. Not for diagnosis.</p>
</main></body></html>
"""
