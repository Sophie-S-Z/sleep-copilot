import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from sleepcopilot import cli
from sleepcopilot.server import serve

from .conftest import EPOCHS
from .test_review import make_session


@pytest.fixture
def server(night, tmp_path):
    s = make_session(night, tmp_path)
    srv = serve(s, "tok")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", s
    srv.shutdown()


def call(url, path, body=None, token="tok", host=None):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode())
    req.add_header("X-Token", token)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    if host:
        req.add_header("Host", host)
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def status(fn):
    try:
        fn()
    except urllib.error.HTTPError as e:
        return e.code
    return 200


def test_api(server):
    url, s = server
    st = call(url, "/api/state")
    assert st["epochs"] == EPOCHS and st["scorers"] == ["a", "b"] and st["flag"][5] == "split"
    ep = call(url, "/api/epoch?epoch=5")
    assert (ep["first"], ep["last"]) == (4, 6) and len(ep["probs"]) == 2
    st = call(url, "/api/decide", {"epochs": [5], "stage": "N1"})
    assert st["decisions"] == {"5": "N1"} and s.final[5] == 1
    assert status(lambda: call(url, "/api/decide", {"epochs": [5], "stage": "X"})) == 400
    st = call(url, "/api/export", {})
    assert set(st["exported"]) == {"hypnogram", "report", "log"}
    with urllib.request.urlopen(f"{url}/report?t=tok") as r:
        assert b"Sleep statistics" in r.read()


def test_guards(server):
    url, _ = server
    assert status(lambda: call(url, "/api/state", token="nope")) == 403
    assert status(lambda: call(url, "/api/state", host="evil.example")) == 403
    assert status(lambda: urllib.request.urlopen(f"{url}/report?t=nope")) == 404
    assert status(lambda: urllib.request.urlopen(f"{url}/../server.py")) == 404
    with urllib.request.urlopen(url + "/") as r:
        assert b"sleep-copilot" in r.read()


def test_score_command(edf, tmp_path, capsys):
    hyp = tmp_path / "h.txt"
    hyp.write_text("\n".join(["W"] * 4 + ["N2"] * (EPOCHS - 4)))
    other = tmp_path / "o.npy"
    np.save(other, np.full((EPOCHS, 5), 0.2))
    cli.main(["score", str(edf), "--no-yasa", "--scorer", f"tech={hyp}", "--scorer", str(other),
              "--out", str(tmp_path / "out")])  # fmt: skip
    out = capsys.readouterr().out
    assert "Scorers: tech, o" in out and (tmp_path / "out" / "report.html").exists()
    with pytest.raises(SystemExit, match="No scorers"):
        cli.main(["score", str(edf), "--no-yasa", "--out", str(tmp_path / "o3")])
