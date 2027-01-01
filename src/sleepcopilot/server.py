"""A local web server for the review screen. It binds to 127.0.0.1 and needs the token in the URL it prints."""

from __future__ import annotations

import base64
import hmac
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .export import clock, export
from .night import EPOCH
from .review import Session
from .scorers import STAGES

STATIC = Path(__file__).parent / "static"
_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}


def _b64(a: np.ndarray, kind: str) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=kind).tobytes()).decode()


class App:
    def __init__(self, session: Session):
        self.session = session
        self.files: dict[str, str] | None = None

    def state(self) -> dict:
        s, a = self.session, self.session.agreement
        return {
            "file": s.night.path.name,
            "epochs": s.night.n_epochs,
            "epoch_s": EPOCH,
            "clock": [clock(s, e) for e in range(0, s.night.n_epochs)],
            "stages": STAGES,
            "threshold": s.threshold,
            "scorers": [sc.name for sc in s.scorers],
            "channels": [{"name": c, "kind": s.night.kinds[c]} for c in s.channels],
            "consensus": _b64(a.stage, "<i1"),
            "confidence": _b64(a.confidence, "<f4"),
            "votes": _b64(a.votes, "<i1"),
            "flag": list(a.flag),
            "decisions": {str(e): d["stage"] for e, d in s.decisions.items()},
            "reviewer": s.reviewer,
            "signed": s.signed,
            "resumed": s.resumed,
            "out": str(s.out),
            "exported": self.files,
        }

    def get(self, path: str, q: dict[str, str]) -> dict | None:
        s = self.session
        if path == "/api/state":
            return self.state()
        if path == "/api/epoch":
            e = int(q["epoch"])
            w = s.window(e)
            probs = np.stack([sc.probs[e] for sc in s.scorers])
            return {**w, "data": _b64(w["data"], "<f4"), "probs": np.nan_to_num(probs, nan=-1).round(4).tolist()}
        return None

    def post(self, path: str, body: dict) -> dict | None:
        s = self.session
        if path == "/api/decide":
            for e in body["epochs"]:
                s.decide(int(e), body["stage"])
        elif path == "/api/sign":
            s.sign(str(body["reviewer"]))
        elif path == "/api/export":
            self.files = export(s)
            return self.state()
        else:
            return None
        self.files = None  # the files on disk no longer match the screen
        return self.state()


def make_handler(app: App, token: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _fail(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
            self._send(status, json.dumps({"error": message}).encode(), "application/json")

        def _answer(self, call) -> None:
            try:
                with app.session.lock:
                    result = call()
            except (ValueError, KeyError, TypeError) as e:
                return self._fail(f"Could not do that: {e}")
            if result is None:
                return self._fail("Not found.", HTTPStatus.NOT_FOUND)
            self._send(200, json.dumps(result).encode(), "application/json")

        def _allowed(self) -> bool:
            """Refuse other host names (DNS rebinding), and API calls without the session token."""
            if (self.headers.get("Host") or "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
                return False
            given = self.headers.get("X-Token") or ""
            return not self.path.startswith("/api/") or hmac.compare_digest(given, token)

        def do_GET(self):
            if not self._allowed():
                return self._fail("Forbidden.", HTTPStatus.FORBIDDEN)
            url = urlparse(self.path)
            if url.path.startswith("/api/"):
                return self._answer(lambda: app.get(url.path, {k: v[0] for k, v in parse_qs(url.query).items()}))
            given = parse_qs(url.query).get("t", [""])[0]
            if url.path == "/report" and app.files and hmac.compare_digest(given, token):
                return self._send(200, Path(app.files["report"]).read_bytes(), "text/html")
            file = (STATIC / ("index.html" if url.path == "/" else url.path.lstrip("/"))).resolve()
            if file.parent != STATIC.resolve() or not file.is_file():
                return self._fail("Not found.", HTTPStatus.NOT_FOUND)
            self._send(200, file.read_bytes(), _TYPES.get(file.suffix, "application/octet-stream"))

        def do_POST(self):
            if not self._allowed():
                return self._fail("Forbidden.", HTTPStatus.FORBIDDEN)
            if self.headers.get("Content-Type") != "application/json":
                return self._fail("Expected application/json.", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._fail("The request body is not JSON.")
            if not isinstance(body, dict):
                return self._fail("The request body has the wrong shape.")
            self._answer(lambda: app.post(self.path, body))

    return Handler


def serve(session: Session, token: str, port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(App(session), token))
