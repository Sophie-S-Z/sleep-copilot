"""Command line: `sleep-copilot review` opens the review screen, `sleep-copilot score` writes the files only."""

from __future__ import annotations

import argparse
import secrets
import sys
import time
import webbrowser
from pathlib import Path

from . import __version__
from . import scorers as sc
from .export import export
from .night import read
from .review import THRESHOLD, Session


def _scorer_arg(text: str) -> tuple[str | None, Path]:
    name, sep, path = text.partition("=")
    return (name, Path(path)) if sep and not Path(text).exists() else (None, Path(text))


def build(args: argparse.Namespace) -> Session:
    print(f"Reading {args.edf.name}")
    night = read(args.edf)
    scorers = []
    if not args.no_yasa:
        t = time.perf_counter()
        scorers += sc.yasa(night)
        print(f"YASA scored {len(scorers)} EEG channel(s) in {time.perf_counter() - t:.0f} s")
    if args.sleepyland:
        scorers += sc.sleepyland(args.sleepyland, night)
    for name, path in args.scorer:
        scorers.append(sc.read(path, night, name))
    out = args.out or args.edf.with_name(args.edf.stem + "_review")
    return Session(night, scorers, out, args.threshold)


def _summary(s: Session) -> str:
    flagged = int((s.agreement.flag != "").sum())
    n = s.night.n_epochs
    names = ", ".join(x.name for x in s.scorers)
    return f"{flagged} of {n} epochs need review ({100 * flagged / n:.0f}%). Scorers: {names}"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sleep-copilot", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd, text in (("review", "open the review screen"), ("score", "write the consensus files with no review")):
        c = sub.add_parser(cmd, help=text)
        c.add_argument("edf", type=Path, help="the night, as an EDF or EDF+ file")
        c.add_argument("--scorer", type=_scorer_arg, action="append", default=[], metavar="[NAME=]FILE",
                       help="another scorer's stages or probabilities; repeat for more")  # fmt: skip
        c.add_argument("--sleepyland", type=Path, metavar="DIR",
                       help="SLEEPYLAND-PLUS output: adds U-Sleep, DeepResNet and SleepTransformer")  # fmt: skip
        c.add_argument("--no-yasa", action="store_true", help="do not run YASA")
        c.add_argument("--threshold", type=float, default=THRESHOLD,
                       help=f"flag epochs whose consensus probability is below this (default {THRESHOLD})")  # fmt: skip
        c.add_argument("--out", type=Path, help="folder for the log and exports (default: next to the EDF)")
        if cmd == "review":
            c.add_argument("--port", type=int, default=0)
            c.add_argument("--no-browser", action="store_true")
    args = p.parse_args(argv)
    if not 0 < args.threshold <= 1:
        p.error("--threshold must be above 0 and at most 1")
    try:
        session = build(args)
    except (ValueError, FileNotFoundError, OSError) as e:
        sys.exit(f"sleep-copilot: {e}")
    print(_summary(session))
    if args.command == "score":
        files = export(session)
        print("\n".join(f"  {k}: {v}" for k, v in files.items()))
        return

    from .server import serve

    token = secrets.token_urlsafe(16)
    server = serve(session, token, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/?t={token}"
    print(f"Review at {url}\nDecisions save to {session.log_path} as you go. Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
