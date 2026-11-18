#!/usr/bin/env python3
"""Offline tests for synergy/status.py (no GPU, stdlib only): the parsers
against fixture files and the live repo, the probes' shape in whatever
environment runs the suite (they must never raise for a missing target), and
an in-process HTTP stand-in for the MLflow up/down paths.

    python3 synergy/test_status_offline.py
"""

from __future__ import annotations

import ast
import http.server
import os
import re
import socket
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from synergy import status  # noqa: E402

REPO_ROOT = HERE.parent


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


_KEEP: list[Path] = []


def _write(text: str) -> Path:
    fd, path = tempfile.mkstemp(suffix=".md")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    p = Path(path)
    _KEEP.append(p)
    return p


# =========================================================================== gate table
_MILESTONES = """\
# MILESTONES — fixture

Status vocabulary. Use exactly these strings; the parser matches on them:

| Status | Means |
|---|---|
| `not started` | no work yet |
| `in progress` | being worked |

## Gates

Phases: **0** Stage 1 sprint.

| ID | Name · due | Gate: what must be true to pass | Status | Date | Evidence / notes |
|---|---|---|---|---|---|
| **S0** | Sprint infrastructure · due Nov 19 2026 | tasks train on the 5090 | `in progress` | 2026-11-16 | tagged at `4083c88` |
| **S1** | Pilots running · due Nov 25 2026 | pilots A/B/C tracked | `not started` | — | none yet |
| **S2** | Bad status row · due Dec 4 2026 | something | `weird state` | — | x |
| **S9** | Out-of-range id must be ignored | x | `pass` | 2026-11-16 | y |

### Phase 0 checklist (S0 → S2)

**S0, infrastructure**
- [x] a done item
- [ ] an open item

## Archived

| ID | Name | Status | Date | Notes |
|---|---|---|---|---|
| E0 | edge row | `pass` | 2026-11-12 | archived |
| M3 | v1 row | `fail` | 2026-11-10 | archived |
"""


def test_parse_gate_table_fixture():
    rows = status.parse_gate_table(_write(_MILESTONES))
    assert [r["id"] for r in rows] == ["S0", "S1", "S2"], [r["id"] for r in rows]
    s0, s1, s2 = rows
    assert s0["status"] == "in progress" and s0["status_ok"]
    assert s0["date"] == "2026-11-16"
    assert "Sprint infrastructure" in s0["name"]
    assert "tasks train on the 5090" == s0["gate"]
    assert s0["evidence"] == "tagged at `4083c88`"
    assert s1["status"] == "not started" and s1["status_ok"] and s1["date"] == "—"
    assert s2["status"] == "weird state" and not s2["status_ok"]
    # vocabulary table, S9, checklist lines and the archived E/M rows are all excluded
    assert all(r["id"] in {"S0", "S1", "S2"} for r in rows)


def test_parse_gate_table_missing_file():
    assert _raises(FileNotFoundError, status.parse_gate_table, "/nonexistent/MILESTONES.md")


def test_parse_gate_table_live_repo():
    rows = status.parse_gate_table(REPO_ROOT / "MILESTONES.md")
    assert [r["id"] for r in rows] == [f"S{i}" for i in range(9)], [r["id"] for r in rows]
    assert all(r["status_ok"] for r in rows), [r["status"] for r in rows]
    assert all(r["gate"] and r["name"] for r in rows)
    assert all(r["date"] for r in rows)


# =========================================================================== decisions
_DECISIONS = """\
# DECISIONS — fixture

| # | Date | Decision | Why |
|---|---|---|---|
| D1 | 2026-11-16 | **Isaac Lab version.** rest of the text | keeps every pin |
| D11 | 2026-11-17 | **No test-split data before approval.** generator checked with fakes | rule 3 |
| D12 | 2026-11-17 | plain decision text without any bold prefix at all, kept reasonably short | plain |
"""


def test_parse_decisions_fixture():
    rows = status.parse_decisions(_write(_DECISIONS))
    assert [r["id"] for r in rows] == ["D1", "D11", "D12"]
    d1, d11, d12 = rows
    assert d1["title"] == "Isaac Lab version."
    assert d1["date"] == "2026-11-16" and d1["why"] == "keeps every pin"
    assert d1["decision"].startswith("**Isaac Lab version.**")
    assert d11["title"] == "No test-split data before approval."
    assert d12["title"] == d12["decision"][:60]


def test_parse_decisions_missing_file():
    assert _raises(FileNotFoundError, status.parse_decisions, "/nonexistent/DECISIONS.md")


def test_parse_decisions_live_repo():
    rows = status.parse_decisions(REPO_ROOT / "DECISIONS.md")
    ids = [r["id"] for r in rows]
    assert "D9" in ids and "D11" in ids
    iso = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    assert all(iso.match(r["date"]) for r in rows), [r["date"] for r in rows]
    assert all(r["title"] and r["why"] for r in rows)
    d9 = next(r for r in rows if r["id"] == "D9")
    assert d9["title"].startswith("Phase 0 post-condition definitions")
    d11 = next(r for r in rows if r["id"] == "D11")
    assert "test_id" in d11["decision"]


# =========================================================================== probes
def test_probe_gpu_shape_never_raises():
    r = status.probe_gpu()
    assert {"available", "gpus", "message"} <= set(r)
    assert isinstance(r["available"], bool) and isinstance(r["gpus"], list)
    assert r["message"]
    if r["available"]:
        assert r["gpus"]
        assert all(set(g) == {"name", "driver_version", "memory_total_mib"} for g in r["gpus"])


def test_probe_docker_images_shape_never_raises():
    r = status.probe_docker_images()
    assert {"available", "images", "message"} <= set(r)
    assert isinstance(r["available"], bool) and isinstance(r["images"], list)
    assert r["message"]


def test_probe_versions_shape_never_raises():
    r = status.probe_versions()
    for key in ("isaac_sim", "isaac_lab", "torch"):
        entry = r[key]
        assert {"name", "version", "source", "message"} <= set(entry), key
        assert entry["message"]
        if entry["version"] is not None:
            assert isinstance(entry["version"], str) and entry["version"]


def test_probe_versions_missing_sim_file():
    r = status.probe_versions(sim_version_file="/nonexistent/VERSION")
    assert r["isaac_sim"]["version"] is None
    assert "not present" in r["isaac_sim"]["message"]


def test_probe_versions_sim_file_content(tmp=None):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "VERSION"
        p.write_text("\n6.0.1-rc.7+release.42383\n")
        r = status.probe_versions(sim_version_file=str(p))
    assert r["isaac_sim"]["version"] == "6.0.1-rc.7+release.42383"
    assert r["isaac_sim"]["message"] == "ok"


def test_probe_nas_paths_shape_never_raises():
    r = status.probe_nas_paths()
    assert [e["path"] for e in r] == ["/mnt/nas/projects", "/mnt/nas/checkpoints", "/mnt/nas/datasets"]
    for e in r:
        assert {"path", "exists", "mounted", "message"} <= set(e)
        assert isinstance(e["exists"], bool) and isinstance(e["mounted"], bool)
        assert e["message"]
        assert (e["exists"] and e["mounted"]) or not e["exists"] or e["message"]


def test_probe_nas_paths_explicit():
    with tempfile.TemporaryDirectory() as d:
        missing = str(Path(d) / "absent")
        present = d  # exists; may or may not be a mount (tmpfs), so no claim on that
        r = status.probe_nas_paths(paths=(missing, present))
    assert r[0]["exists"] is False and "not present" in r[0]["message"]
    assert r[1]["exists"] is True and r[1]["message"]


# =========================================================================== mlflow probe
def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_probe_mlflow_down():
    port = _free_port()
    r = status.probe_mlflow(uri=f"http://127.0.0.1:{port}", timeout=1.0)
    assert r["reachable"] is False and r["status"] is None
    assert "unreachable" in r["message"]
    assert r["uri"] == f"http://127.0.0.1:{port}"


def test_probe_mlflow_up():
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"OK"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        r = status.probe_mlflow(uri=f"http://127.0.0.1:{port}", timeout=2.0)
    finally:
        httpd.shutdown()
    assert r["reachable"] is True and r["status"] == 200 and r["message"] == "OK"


def test_probe_mlflow_default_uri_from_env():
    port = _free_port()
    old = os.environ.get("TRACKING_URI")
    os.environ["TRACKING_URI"] = f"http://127.0.0.1:{port}"
    try:
        r = status.probe_mlflow(timeout=1.0)
    finally:
        if old is None:
            del os.environ["TRACKING_URI"]
        else:
            os.environ["TRACKING_URI"] = old
    assert r["uri"] == f"http://127.0.0.1:{port}"
    assert r["reachable"] is False


def test_probe_mlflow_trailing_slash_stripped():
    port = _free_port()
    r = status.probe_mlflow(uri=f"http://127.0.0.1:{port}/", timeout=1.0)
    assert r["reachable"] is False and r["status"] is None


# =========================================================================== hygiene
def test_status_imports_only_stdlib():
    allowed = {"__future__", "importlib", "os", "pathlib", "re", "shutil", "subprocess",
               "typing", "urllib"}
    tree = ast.parse((HERE / "status.py").read_text())
    for node in ast.walk(tree):
        mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for mod in mods:
            assert mod.split(".")[0] in allowed, f"status.py imports {mod}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    for p in _KEEP:
        p.unlink(missing_ok=True)
    print(f"\nsynergy status offline: {failed} failed, {len(tests) - failed} passed, 0 skipped")
    sys.exit(1 if failed else 0)
