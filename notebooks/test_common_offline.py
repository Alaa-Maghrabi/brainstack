#!/usr/bin/env python3
"""Offline tests for notebooks/_common.py, nbstrip.py and run_notebooks.rules (stdlib only,
no GPU, no network beyond a loopback fake of the MLflow REST API).

    python3 notebooks/test_common_offline.py

Runs on the host (`make test`) and inside brainstack-notebooks (`make notebooks.test`).
The first group is the gate the task exists for: the guard REFUSES every test split on
the repo's PREREGISTRATION.md as it stands today (a draft, DECISIONS.md D7 + D11).
"""

from __future__ import annotations

import ast
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _common as nb  # noqa: E402
import nbstrip  # noqa: E402
import run_notebooks  # noqa: E402

SKIPPED: list[str] = []


class Skip(Exception):
    pass


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


APPROVED_TEXT = ("# PREREGISTRATION — brainstack v2 \"Synergy\"\n\n"
                 "> **Approved 2026-11-21 by Alaa.** Version `prereg-v1`.\n\n## 1. Hypotheses\n")
DRAFT_TEXT = ("# PREREGISTRATION\n\n> **DRAFT - not approved (DECISIONS.md D7).** Version "
              "`prereg-v1-draft`, drafted 2026-11-16.\n")


def _git_repo(d: Path, text: str, commit: bool = True) -> Path:
    """A throwaway repo holding PREREGISTRATION.md. Skips where git cannot commit
    (no identity configured, e.g. inside the container)."""
    path = d / "PREREGISTRATION.md"
    path.write_text(text, encoding="utf-8")
    run = lambda *a: subprocess.run(["git", "-C", str(d), *a], capture_output=True, text=True)  # noqa: E731
    try:
        if run("init", "-q").returncode != 0:
            raise Skip("git init failed")
    except OSError as exc:
        raise Skip("no git here") from exc
    if commit:
        run("add", "PREREGISTRATION.md")
        if run("commit", "-q", "-m", "prereg fixture").returncode != 0:
            raise Skip("git cannot commit here (no identity)")
    return path


# =========================================================================== the guard, today
def test_guard_refuses_every_test_split_on_the_repo_today():
    status = nb.prereg_status()
    assert not status.ok and not status.approved, status
    assert status.version == "prereg-v1-draft", status
    assert "DRAFT" in status.reason
    for split in ("test_id", "test_shift", "test_compound"):
        assert _raises(nb.PreregNotApproved, nb.require_prereg_approved_for_test, split), split


def test_guard_lets_train_val_calib_through_and_rejects_unknown_splits():
    for split in ("train", "val", "calib"):
        assert nb.require_prereg_approved_for_test(split) == "prereg-v1-draft"
    assert _raises(KeyError, nb.require_prereg_approved_for_test, "test")
    assert _raises(KeyError, nb.require_prereg_approved_for_test, "")


def test_guard_has_no_override_and_ignores_full_mode():
    import inspect
    assert list(inspect.signature(nb.require_prereg_approved_for_test).parameters) == ["split", "prereg_file"]
    old = os.environ.get("NB_FULL")
    os.environ["NB_FULL"] = "1"
    try:
        assert nb.is_full()
        assert _raises(nb.PreregNotApproved, nb.require_prereg_approved_for_test, "test_id")
    finally:
        os.environ.pop("NB_FULL") if old is None else os.environ.__setitem__("NB_FULL", old)


def test_split_names_match_the_generator():
    """Read synergy/splits.py with ast (it imports numpy; this suite is stdlib only)."""
    tree = ast.parse((nb.REPO_ROOT / "synergy" / "splits.py").read_text())
    found = {}
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) else None)
        if getattr(target, "id", "") in ("SPLITS", "TEST_SPLITS"):
            value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value   # frozenset({...})
            found[target.id] = set(ast.literal_eval(value))
            if target.id == "SPLITS":
                assert tuple(ast.literal_eval(value)) == nb.SPLITS
    assert found == {"SPLITS": set(nb.SPLITS), "TEST_SPLITS": set(nb.TEST_SPLITS)}, found
    assert nb.TEST_SPLITS == tuple(s for s in nb.SPLITS if s.startswith("test_"))


# =========================================================================== the guard, fixtures
def test_missing_file_is_refused():
    with tempfile.TemporaryDirectory() as d:
        st = nb.prereg_status(Path(d) / "PREREGISTRATION.md")
        assert not st.ok and st.version == "none"
        assert _raises(nb.PreregNotApproved, nb.require_prereg_approved_for_test, "test_id",
                       Path(d) / "PREREGISTRATION.md")


def test_approved_text_that_is_not_committed_is_refused():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "PREREGISTRATION.md"
        path.write_text(APPROVED_TEXT)
        st = nb.prereg_status(path)                      # no repo at all
        assert st.approved and not st.committed and not st.ok, st
        assert _raises(nb.PreregNotApproved, nb.require_prereg_approved_for_test, "test_shift", path)
    with tempfile.TemporaryDirectory() as d:
        path = _git_repo(Path(d), APPROVED_TEXT, commit=False)   # a repo, file untracked
        st = nb.prereg_status(path)
        assert st.approved and not st.committed and "not tracked" in st.reason, st


def test_approved_and_committed_opens_the_test_splits():
    with tempfile.TemporaryDirectory() as d:
        path = _git_repo(Path(d), APPROVED_TEXT)
        st = nb.prereg_status(path)
        assert st.ok and st.version == "prereg-v1" and st.reason == "", st
        for split in nb.TEST_SPLITS:
            assert nb.require_prereg_approved_for_test(split, path) == "prereg-v1"
        # an uncommitted edit after approval closes them again
        path.write_text(APPROVED_TEXT + "\nedited after approval\n")
        st = nb.prereg_status(path)
        assert st.approved and not st.committed and "differs from HEAD" in st.reason, st
        assert _raises(nb.PreregNotApproved, nb.require_prereg_approved_for_test, "test_id", path)


def test_committed_drafts_and_half_approvals_are_refused():
    cases = {
        "draft header": DRAFT_TEXT,
        "draft version": APPROVED_TEXT.replace("prereg-v1", "prereg-v1-draft"),
        "no version": APPROVED_TEXT.replace(" Version `prereg-v1`.", ""),
        "no approval line": "# PREREGISTRATION\n\n> Version `prereg-v1`, 2026-11-21.\n",
        "not approved + date": "# PREREGISTRATION\n\n> Not approved as of 2026-11-21. Version `prereg-v1`.\n",
        "approval without a date": "# PREREGISTRATION\n\n> **Approved by Alaa.** Version `prereg-v1`.\n",
        "draft marker further down": APPROVED_TEXT + "\n" * 20 + "DRAFT — not approved\n",
    }
    for label, text in cases.items():
        with tempfile.TemporaryDirectory() as d:
            path = _git_repo(Path(d), text)
            st = nb.prereg_status(path)
            assert st.committed and not st.approved and not st.ok, (label, st)
            assert _raises(nb.PreregNotApproved, nb.require_prereg_approved_for_test, "test_compound", path), label


# =========================================================================== FAST / FULL, device
def test_full_flag_is_exactly_nb_full_1():
    old = os.environ.get("NB_FULL")
    try:
        for value, want in (("1", True), (" 1 ", True), ("0", False), ("true", False), ("", False)):
            os.environ["NB_FULL"] = value
            assert nb.is_full() is want and nb.mode() == ("FULL" if want else "FAST"), value
        os.environ.pop("NB_FULL")
        assert nb.is_full() is False and nb.mode() == "FAST"
    finally:
        os.environ.pop("NB_FULL", None)
        if old is not None:
            os.environ["NB_FULL"] = old


def test_numbers_carry_device_rtx5090_and_cannot_be_named_edge():
    assert nb.DEVICE == "rtx5090"
    assert nb.label_device("policy_latency_p50", 7.9, "ms") == {
        "name": "policy_latency_p50", "value": 7.9, "unit": "ms", "device": "rtx5090"}
    assert nb.fmt_device(12.345, "ms") == "12.3 ms (device=rtx5090)"
    assert nb.fmt_device(3, "GiB") == "3 GiB (device=rtx5090)"
    for name in ("edge_latency", "Edge latency p50", "jetson_hz", "orin_memory"):
        assert _raises(ValueError, nb.label_device, name, 1.0, "ms"), name
    # a number really measured on the board may say so
    assert nb.label_device("edge_latency", 1.0, "ms", device="orin-nx-16gb")["device"] == "orin-nx-16gb"


def test_git_commit_is_a_short_sha():
    commit = nb.git_commit()
    assert commit != "unknown" and len(commit.split("-")[0]) == 12, commit
    assert nb.git_commit("/nonexistent-dir") == "unknown"


# =========================================================================== MLflow
class _FakeMlflow(http.server.BaseHTTPRequestHandler):
    calls: list = []
    runs: dict = {}
    experiments: dict = {}
    drop_tags = False

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        from urllib.parse import parse_qs, urlparse
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        ep = url.path.split("/mlflow/")[1]
        type(self).calls.append((ep, q))
        if ep == "experiments/get-by-name":
            name = q["experiment_name"]
            if name not in self.experiments:
                return self._send(404, {"error_code": "RESOURCE_DOES_NOT_EXIST"})
            return self._send(200, {"experiment": {"experiment_id": self.experiments[name], "name": name}})
        if ep == "runs/get":
            run = self.runs[q["run_id"]]
            tags = [] if self.drop_tags else run["tags"]
            return self._send(200, {"run": {"info": {"run_id": q["run_id"]}, "data": {"tags": tags}}})
        return self._send(400, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ep = self.path.split("/mlflow/")[1]
        type(self).calls.append((ep, body))
        if ep == "experiments/create":
            self.experiments[body["name"]] = str(len(self.experiments) + 1)
            return self._send(200, {"experiment_id": self.experiments[body["name"]]})
        if ep == "runs/create":
            rid = f"run{len(self.runs) + 1}"
            self.runs[rid] = dict(body)
            return self._send(200, {"run": {"info": {"run_id": rid}}})
        if ep in ("runs/log-batch", "runs/update"):
            self.runs[body["run_id"]].setdefault(ep, []).append(body)
            return self._send(200, {})
        return self._send(400, {})


def _fake_server():
    _FakeMlflow.calls, _FakeMlflow.runs, _FakeMlflow.experiments, _FakeMlflow.drop_tags = [], {}, {}, False
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeMlflow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_mlflow_run_goes_to_synergy_notebooks_name_with_the_required_tags():
    srv, uri = _fake_server()
    try:
        rid = nb.log_mlflow_run("99_smoke", split="val", seed=7, metrics={"success_rate": 0.5},
                                params={"episodes": 10}, tags={"note": "x"}, uri=uri, force=True)
        assert rid == "run1"
        assert _FakeMlflow.experiments == {"synergy/notebooks/99_smoke": "1"}
        run = _FakeMlflow.runs[rid]
        tags = {t["key"]: t["value"] for t in run["tags"]}
        assert tags["split"] == "val" and tags["seed"] == "7" and tags["note"] == "x"
        assert tags["prereg_version"] == "prereg-v1-draft" and tags["device"] == "rtx5090"
        assert tags["git_commit"] == nb.git_commit() and tags["nb_mode"] == "FAST"
        assert run["run_name"] == "99_smoke-val-seed7"
        batch = run["runs/log-batch"][0]
        assert batch["metrics"][0]["key"] == "success_rate" and batch["metrics"][0]["value"] == 0.5
        assert batch["params"] == [{"key": "episodes", "value": "10"}]
        assert run["runs/update"][0]["status"] == "FINISHED"
        # second run reuses the experiment
        assert nb.log_mlflow_run("99_smoke", split="train", seed=1, uri=uri, force=True) == "run2"
        assert len(_FakeMlflow.experiments) == 1
    finally:
        srv.shutdown()


def test_mlflow_is_silent_in_fast_mode_and_never_logs_a_test_split():
    srv, uri = _fake_server()
    try:
        assert not nb.is_full()
        assert nb.log_mlflow_run("99_smoke", split="val", seed=0, metrics={"x": 1}, uri=uri) is None
        assert _raises(nb.PreregNotApproved, nb.log_mlflow_run, "99_smoke", split="test_id", seed=0,
                       uri=uri, force=True)
        assert _raises(ValueError, nb.log_mlflow_run, "99_smoke", split="val", seed=0,
                       metrics={"edge_latency_ms": 1.0}, uri=uri, force=True)
        assert _raises(ValueError, nb.log_mlflow_run, "bad/name", split="val", seed=0, uri=uri, force=True)
        assert _FakeMlflow.calls == [], _FakeMlflow.calls
    finally:
        srv.shutdown()


def test_mlflow_failures_raise_tracking_error():
    assert _raises(nb.TrackingError, nb.log_mlflow_run, "99_smoke", split="val", seed=0,
                   uri="http://127.0.0.1:9", force=True)          # nothing listens on :9
    srv, uri = _fake_server()
    try:
        _FakeMlflow.drop_tags = True                                 # run read back without its tags
        assert _raises(nb.TrackingError, nb.log_mlflow_run, "99_smoke", split="val", seed=0,
                       uri=uri, force=True)
    finally:
        srv.shutdown()


# =========================================================================== GPU jobs
LIST_IDLE = """  UNIT                                  LOAD   ACTIVE SUB     DESCRIPTION
  robolab-job-android-emulator.service  loaded active running /usr/bin/env emulator -avd lab_pixel
  robolab-job-metro-cleaningapp.service loaded active running /usr/bin/env npx expo start

2 loaded units listed.
"""
LIST_GPU = LIST_IDLE + "gpu marker: gpu-job-eureka-train\n"
LIST_PILOT = LIST_IDLE.replace("metro-cleaningapp.service loaded active running",
                               "pilot-b-pour.service      loaded active running")
LIST_DEAD_PILOT = LIST_IDLE.replace("metro-cleaningapp.service loaded active running",
                                    "pilot-b-pour.service      loaded inactive dead")


def _fake_robolab_job(d: Path, listing: str) -> Path:
    """A stand-in robolab-job: `list` prints ``listing``; `start` records its argv."""
    (d / "listing.txt").write_text(listing)
    script = d / "robolab-job"
    script.write_text("#!/usr/bin/env bash\n"
                      f'if [ "$1" = list ]; then cat "{d}/listing.txt"; exit 0; fi\n'
                      f'printf \'%s\\n\' "$@" > "{d}/started.txt"\n'
                      'echo "started robolab-job-$2"\n')
    script.chmod(0o755)
    return script


def _with_job(listing, fn):
    with tempfile.TemporaryDirectory() as d:
        old = nb.ROBOLAB_JOB
        nb.ROBOLAB_JOB = str(_fake_robolab_job(Path(d), listing))
        try:
            return fn(Path(d))
        finally:
            nb.ROBOLAB_JOB = old


def test_gpu_jobs_running_reads_markers_and_running_pilots():
    assert _with_job(LIST_IDLE, lambda d: nb.gpu_jobs_running()) == []
    assert _with_job(LIST_GPU, lambda d: nb.gpu_jobs_running()) == ["eureka-train"]
    assert _with_job(LIST_PILOT, lambda d: nb.gpu_jobs_running()) == ["pilot-b-pour"]
    assert _with_job(LIST_DEAD_PILOT, lambda d: nb.gpu_jobs_running()) == []


def test_start_gpu_job_refuses_while_a_gpu_job_or_pilot_runs_and_starts_nothing():
    for listing in (LIST_GPU, LIST_PILOT):
        def check(d):
            assert _raises(nb.GpuBusy, nb.start_gpu_job, "nb-01", ["make", "isaaclab.eval"])
            assert _raises(nb.GpuBusy, nb.start_gpu_job, "nb-01", ["make", "isaaclab.eval"], dry_run=True)
            assert not (d / "started.txt").exists()
        _with_job(listing, check)


def test_start_gpu_job_starts_through_robolab_job_with_gpu_and_dir():
    def check(d):
        argv = nb.start_gpu_job("nb-01", ["make", "isaaclab.eval", "ARGS=--episodes 5"], dry_run=True)
        assert not (d / "started.txt").exists()
        assert argv == [nb.ROBOLAB_JOB, "start", "nb-01", "--gpu", "--dir", str(nb.REPO_ROOT), "--",
                        "make", "isaaclab.eval", "ARGS=--episodes 5"]
        assert nb.start_gpu_job("nb-01", ["make", "isaaclab.eval", "ARGS=--episodes 5"]) == argv
        assert (d / "started.txt").read_text().splitlines() == argv[1:]
    _with_job(LIST_IDLE, check)


def test_start_gpu_job_validates_and_reports_a_missing_robolab_job():
    assert _raises(ValueError, nb.gpu_job_command, "bad name", ["make"])
    assert _raises(ValueError, nb.gpu_job_command, "ok", [])
    assert _raises(ValueError, nb.gpu_job_command, "ok", "make x")
    old = nb.ROBOLAB_JOB
    nb.ROBOLAB_JOB = "/nonexistent/robolab-job"
    try:
        assert _raises(nb.GpuJobUnavailable, nb.gpu_jobs_running)
        assert _raises(nb.GpuJobUnavailable, nb.start_gpu_job, "nb-01", ["make", "x"])
    finally:
        nb.ROBOLAB_JOB = old


def test_gpu_step_uses_a_fresh_result_and_starts_nothing():
    def check(d):
        result = d / "eval.json"
        result.write_text("{}")
        out = nb.gpu_step("nb-03", ["make", "isaaclab.eval", "ARGS=--video"], result)
        assert out["result"] == result and out["started_here"] is False and out["age_s"] < 60
        assert out["argv"][:4] == [nb.ROBOLAB_JOB, "start", "nb-03", "--gpu"]
        assert not (d / "started.txt").exists()
    _with_job(LIST_IDLE, check)
    _with_job(LIST_PILOT, check)            # a fresh result needs no GPU, so a pilot does not block it


def test_gpu_step_refuses_a_stale_or_missing_result_while_a_pilot_runs():
    for listing in (LIST_GPU, LIST_PILOT):
        def check(d):
            result = d / "eval.json"
            assert _raises(nb.GpuBusy, nb.gpu_step, "nb-03", ["make", "x"], result)       # missing
            result.write_text("{}")
            old = time.time() - 7 * 3600
            os.utime(result, (old, old))
            assert _raises(nb.GpuBusy, nb.gpu_step, "nb-03", ["make", "x"], result)       # 7 h old > 6 h
            assert not (d / "started.txt").exists()                                      # never preempts
        _with_job(listing, check)


def test_gpu_step_starts_the_job_waits_for_it_and_wants_a_fresh_result():
    def check(d):
        result = d / "out" / "eval.json"
        # the fake job "runs" instantly: its start writes the result
        script = Path(nb.ROBOLAB_JOB)
        script.write_text(script.read_text() + f'mkdir -p "{result.parent}"; echo "{{}}" > "{result}"\n')
        out = nb.gpu_step("nb-03", ["make", "isaaclab.eval", "ARGS=--video"], result, poll_s=0.01)
        assert out["started_here"] is True and result.is_file()
        assert (d / "started.txt").read_text().splitlines() == out["argv"][1:]
    _with_job(LIST_IDLE, check)

    def no_result(d):
        try:
            nb.gpu_step("nb-03", ["make", "x"], d / "never.json", poll_s=0.01)
        except RuntimeError as exc:
            assert "without writing a fresh" in str(exc)
        else:
            raise AssertionError("a job that wrote nothing was accepted")
    _with_job(LIST_IDLE, no_result)


def test_gpu_step_in_the_container_names_the_host_command():
    old = nb.ROBOLAB_JOB
    nb.ROBOLAB_JOB = "/nonexistent/robolab-job"
    try:
        with tempfile.TemporaryDirectory() as d:
            try:
                nb.gpu_step("nb-03", ["make", "isaaclab.eval", "ARGS=--seed 1000 --video"], Path(d) / "eval.json")
            except nb.GpuJobUnavailable as exc:
                msg = str(exc)
            else:
                raise AssertionError("no robolab-job, no result, and nothing was raised")
            assert 'python3 notebooks/_common.py gpu-job nb-03 --wait 7200 -- make isaaclab.eval ' \
                   '"ARGS=--seed 1000 --video"' in msg, msg
            (Path(d) / "eval.json").write_text("{}")       # the host ran it: the cell now passes
            assert nb.gpu_step("nb-03", ["make", "x"], Path(d) / "eval.json")["started_here"] is False
    finally:
        nb.ROBOLAB_JOB = old


def test_waiting_queues_behind_a_pilot_and_never_preempts():
    def check(d):
        ticks = {"n": 0}

        def sleep(_s):
            ticks["n"] += 1
            if ticks["n"] == 3:                     # the pilot ends after three polls
                (d / "listing.txt").write_text(LIST_IDLE)

        assert nb.wait_for_gpu_free(60.0, poll_s=1.0, sleep=sleep) == []
        assert ticks["n"] == 3 and not (d / "started.txt").exists()
        (d / "listing.txt").write_text(LIST_PILOT)
        clock = iter(range(0, 1000, 10))
        still = nb.wait_for_gpu_free(25.0, poll_s=1.0, sleep=lambda s: None, clock=lambda: next(clock))
        assert still == ["pilot-b-pour"]            # gave up waiting; nothing was stopped
        assert nb.wait_for_job("pilot-b-pour", 25.0, sleep=lambda s: None, clock=lambda: next(clock)) is False
        assert nb.wait_for_job("not-running", 5.0) is True
    _with_job(LIST_PILOT, check)


def test_cli_gpu_job_wait_refuses_behind_a_pilot_and_runs_when_free():
    def run(d, *args):
        return subprocess.run([sys.executable, str(HERE / "_common.py"), "gpu-job", *args],
                              capture_output=True, text=True, timeout=60,
                              env=dict(os.environ, ROBOLAB_JOB=nb.ROBOLAB_JOB))

    def busy(d):
        r = run(d, "nb-03", "--wait", "0", "--", "make", "x")
        assert r.returncode == 1 and "pilot-b-pour" in r.stderr and not (d / "started.txt").exists()
    _with_job(LIST_PILOT, busy)

    def free(d):
        r = run(d, "nb-03", "--wait", "5", "--", "make", "isaaclab.eval", "ARGS=--video")
        assert r.returncode == 0 and "started:" in r.stdout and "finished: nb-03" in r.stdout, r.stdout + r.stderr
        assert (d / "started.txt").read_text().splitlines()[-1] == "ARGS=--video"
        assert run(d, "nb-03", "--wait", "soon", "--", "make", "x").returncode == 2
    _with_job(LIST_IDLE, free)


# =========================================================================== recorded data
def _recorded_tree(d: Path) -> Path:
    root = d / "recorded"
    (root / "z1").mkdir(parents=True)
    (root / "z1" / "a.json").write_text('{"reach_success": 64}\n')
    (root / "z1" / "b.json").write_text('{"x": 1}\n')
    files = {rel: {"sha256": nb.sha256_file(root / rel), "bytes": (root / rel).stat().st_size,
                   "source": src, "verbatim": True}
             for rel, src in (("z1/a.json", "nas:isaaclab/z1/reach/w1_seed3.json"), ("z1/b.json", "mlflow:synergy/w1/x"))}
    (root / "MANIFEST.json").write_text(json.dumps({"snapshot_utc": "2026-11-18T00:00:00Z", "files": files}))
    return root


def test_recorded_returns_only_files_that_match_the_manifest():
    with tempfile.TemporaryDirectory() as d:
        root = _recorded_tree(Path(d))
        assert nb.recorded("z1/a.json", root) == root / "z1" / "a.json"
        assert nb.recorded_dir("z1", root) == root / "z1"
        assert _raises(nb.RecordedDataError, nb.recorded, "z1/unlisted.json", root)
        (root / "z1" / "a.json").write_text('{"reach_success": 63}\n')          # one digit edited
        assert _raises(nb.RecordedDataError, nb.recorded, "z1/a.json", root)
        assert _raises(nb.RecordedDataError, nb.recorded_dir, "z1", root)
        (root / "z1" / "a.json").unlink()
        assert _raises(nb.RecordedDataError, nb.recorded, "z1/a.json", root)
        assert _raises(nb.RecordedDataError, nb.recorded_dir, "nothing", root)
        assert _raises(nb.RecordedDataError, nb.recorded, "z1/a.json", Path(d) / "no-such-root")


def test_recorded_dir_refuses_a_file_the_manifest_does_not_list():
    with tempfile.TemporaryDirectory() as d:
        root = _recorded_tree(Path(d))
        (root / "z1" / "extra.json").write_text("{}")
        assert _raises(nb.RecordedDataError, nb.recorded_dir, "z1", root)


def test_recorded_source_maps_a_nas_source_onto_the_nas_root():
    with tempfile.TemporaryDirectory() as d:
        root = _recorded_tree(Path(d))
        old = os.environ.get("NB_NAS_ROOT")
        os.environ["NB_NAS_ROOT"] = "/somewhere/nas"
        try:
            assert nb.nas_root() == Path("/somewhere/nas")
            assert nb.recorded_source("z1/a.json", root) == Path("/somewhere/nas/isaaclab/z1/reach/w1_seed3.json")
            assert nb.recorded_source("z1/b.json", root) is None
            assert _raises(nb.RecordedDataError, nb.recorded_source, "z1/c.json", root)
            # drift: the NAS source is missing, then present and equal, then edited
            os.environ["NB_NAS_ROOT"] = str(Path(d) / "nas")
            assert list(nb.recorded_drift("z1/", root)) == ["z1/a.json"]
            src = Path(d) / "nas" / "isaaclab" / "z1" / "reach" / "w1_seed3.json"
            src.parent.mkdir(parents=True)
            src.write_bytes((root / "z1" / "a.json").read_bytes())
            assert nb.recorded_drift("z1/", root) == {}
            src.write_text('{"reach_success": 63}\n')
            assert "changed since the snapshot" in nb.recorded_drift("", root)["z1/a.json"]
            assert nb.recorded_drift("eureka/", root) == {}
        finally:
            if old is None:
                del os.environ["NB_NAS_ROOT"]
            else:
                os.environ["NB_NAS_ROOT"] = old


def test_the_committed_recorded_data_matches_its_manifest_and_names_no_test_split():
    man = nb.recorded_manifest()
    assert man["files"], "notebooks/recorded/MANIFEST.json lists nothing"
    # Every manifest file must be TRACKED by git, not merely present in this working tree:
    # a .gitignore rule (`runs/`) once kept 63 of them out of the commit, and a clean
    # checkout then failed (t_071fc755). Asked of git itself, so an ignored file is caught.
    listed = nb._git(["ls-files", "--", "notebooks/recorded"], nb.REPO_ROOT)
    if listed is not None and listed.returncode == 0 and listed.stdout.strip():
        tracked = {line[len("notebooks/recorded/"):] for line in listed.stdout.splitlines()}
        untracked = sorted(set(man["files"]) - tracked)
        assert not untracked, f"{len(untracked)} manifest file(s) are not committed, e.g. {untracked[:3]}"
        assert "MANIFEST.json" in tracked
        ignored = nb._git(["check-ignore", "--no-index", "--", *[f"notebooks/recorded/{k}" for k in man["files"]]],
                          nb.REPO_ROOT)
        assert ignored.returncode == 1, f".gitignore matches recorded files: {ignored.stdout.split()[:3]}"
    for top in sorted({k.split("/")[0] for k in man["files"]}):
        nb.recorded_dir(top)                                   # every file, sha256, no extras
    for rel, entry in man["files"].items():
        assert not any(s in rel or s in entry["source"] for s in nb.TEST_SPLITS), rel
        if rel.endswith((".json", ".jsonl", ".md")):
            text = (nb.RECORDED_DIR / rel).read_text(encoding="utf-8")
            assert not any(s in text for s in nb.TEST_SPLITS), f"{rel} names a test split"


# =========================================================================== archive, strip, rules
def _nb(executed: bool) -> dict:
    return {"cells": [
        {"cell_type": "markdown", "id": "0", "metadata": {}, "source": [
            "# T\n", "Architecture part: x. PLAN.md §8. Pass looks like: y. Runtime: 1 s. GPU needed? no\n"]},
        {"cell_type": "code", "id": "f3a9c1d2" if executed else "1",
         "metadata": {"collapsed": True} if executed else {},
         "execution_count": 3 if executed else None, "source": ["import _common as nb\n", "assert nb.mode()\n"],
         "outputs": [{"output_type": "stream", "name": "stdout", "text": ["hi\n"]}] if executed else []}],
        "metadata": {"kernelspec": {"name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}


def test_archive_copies_executed_notebooks_and_refuses_stripped_ones_missing_nas_and_bad_dates():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "nas").mkdir()
        root = d / "nas" / "notebooks"
        stripped, executed = d / "s.ipynb", d / "99_smoke.ipynb"
        stripped.write_text(json.dumps(_nb(executed=False)))
        executed.write_text(json.dumps(_nb(executed=True)))
        assert _raises(ValueError, nb.archive_executed_notebook, stripped, root=root)
        assert _raises(FileNotFoundError, nb.archive_executed_notebook, executed, root=d / "absent" / "notebooks")
        assert _raises(ValueError, nb.archive_executed_notebook, executed, date="18-11-2026", root=root)
        out = nb.archive_executed_notebook(executed, date="2026-11-18", root=root)
        assert out == root / "2026-11-18" / "99_smoke.ipynb" and nb.is_executed(out)
        old = os.environ.get("NB_ARCHIVE_ROOT")
        os.environ["NB_ARCHIVE_ROOT"] = str(root)
        try:
            assert nb.archive_root() == root
            assert nb.archive_executed_notebook(executed).parent.parent == root
        finally:
            os.environ.pop("NB_ARCHIVE_ROOT") if old is None else os.environ.__setitem__("NB_ARCHIVE_ROOT", old)


def test_nbstrip_detects_strips_and_is_idempotent():
    dirty = _nb(executed=True)
    reasons = nbstrip.dirty_reasons(dirty)
    assert len(reasons) == 4 and "f3a9c1d2" in reasons[0] and "output" in reasons[1], reasons
    clean = nbstrip.strip(json.loads(json.dumps(dirty)))
    assert nbstrip.dirty_reasons(clean) == [] and clean["cells"][1]["id"] == "1"
    # JupyterLab's save rewrites language_info with the kernel's version: strip keeps the name
    # only, and --check does not call that block "not stripped" (it is no output).
    saved = _nb(executed=False)
    saved["metadata"]["language_info"] = {"name": "python", "version": "3.12.13", "pygments_lexer": "ipython3"}
    assert nbstrip.dirty_reasons(saved) == []
    assert nbstrip.strip(saved)["metadata"]["language_info"] == {"name": "python"}
    old_format = dict(_nb(executed=False), nbformat_minor=4)      # < 4.5: cells carry no id
    for cell in old_format["cells"]:
        del cell["id"]
    assert nbstrip.dirty_reasons(old_format) == [] and "id" not in nbstrip.strip(old_format)["cells"][0]
    assert clean["cells"][1]["source"] == dirty["cells"][1]["source"]
    assert nbstrip.dumps(nbstrip.strip(json.loads(nbstrip.dumps(clean)))) == nbstrip.dumps(clean)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "a.ipynb").write_text(json.dumps(dirty))
        (d / ".ipynb_checkpoints").mkdir()
        (d / ".ipynb_checkpoints" / "a-checkpoint.ipynb").write_text(json.dumps(dirty))
        assert nbstrip.main(["--check", str(d)]) == 1
        assert nbstrip.main(["--in-place", str(d)]) == 0
        assert nbstrip.main(["--check", str(d)]) == 0
        assert nbstrip.dirty_reasons(json.loads((d / ".ipynb_checkpoints" / "a-checkpoint.ipynb").read_text()))
        assert nbstrip.main(["--check", str(d / "missing")]) == 2
    with tempfile.TemporaryDirectory() as d:
        assert nbstrip.main(["--check", d]) == 1          # an empty tree is not a passing check


def test_committed_notebooks_are_stripped_and_follow_the_rules():
    paths = nbstrip.find([str(HERE)])
    top = sorted(HERE.glob("*.ipynb"))
    assert top and (HERE / "99_smoke.ipynb") in top
    assert (HERE / "templates" / "notebook_template.ipynb") in paths
    for path in paths:
        data = json.loads(path.read_text())
        assert nbstrip.dirty_reasons(data) == [], path
        assert run_notebooks.rules(data) == [], (path, run_notebooks.rules(data))
        assert path.read_text() == nbstrip.dumps(data), f"{path} is not in canonical layout"
    smoke = (HERE / "99_smoke.ipynb").read_text()
    assert "require_prereg_approved_for_test" in smoke and "PreregNotApproved" in smoke


def test_rules_flag_a_notebook_that_breaks_them():
    good = _nb(executed=False)
    assert run_notebooks.rules(good) == []
    no_header = json.loads(json.dumps(good))
    no_header["cells"] = no_header["cells"][1:]
    assert "first cell is not markdown" in run_notebooks.rules(no_header)[0]
    thin = json.loads(json.dumps(good))
    thin["cells"][0]["source"] = ["# Title only\n"]
    assert "does not state" in run_notebooks.rules(thin)[0]
    no_assert = json.loads(json.dumps(good))
    no_assert["cells"][1]["source"] = ["import _common as nb\n", "print(1)\n"]
    assert any("no assert" in r for r in run_notebooks.rules(no_assert))
    assert run_notebooks.rules({"cells": []}) == ["the notebook has no cells"]


# =========================================================================== hygiene
def test_common_imports_only_the_stdlib():
    for name in ("_common.py", "nbstrip.py"):
        tree = ast.parse((HERE / name).read_text())
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for mod in mods:
                assert mod.split(".")[0] in sys.stdlib_module_names | {"__future__"}, f"{name} imports {mod}"


def test_server_wrapper_binds_loopback_only_and_keeps_the_token_out_of_argv():
    script = (nb.REPO_ROOT / "scripts" / "notebooks.sh").read_text()
    assert "HOST=127.0.0.1" in script and "PORT=8605" in script
    assert '"--ServerApp.ip=$HOST"' in script and "0.0.0.0" not in script
    assert "tailscale" not in script.lower().replace("never tailscale funnel/serve", "")
    assert "-e JUPYTER_TOKEN " in script and "token=$JUPYTER_TOKEN" not in script.split("url)")[0]
    import re
    assert not re.search(r"(?<!mkdir) -p \S+:\S+", script) and "--publish" not in script
    assert "--group-add" in script and '--user "$(id -u):$(id -g)"' in script
    ignore = (nb.REPO_ROOT / ".gitignore").read_text()
    assert "*token*" in ignore
    attrs = (nb.REPO_ROOT / ".gitattributes").read_text()
    assert "notebooks/**/*.ipynb filter=nbstripout" in attrs


if __name__ == "__main__":
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Skip as exc:
            SKIPPED.append(name)
            print(f"  skip  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {name}")
    passed = len(tests) - failed - len(SKIPPED)
    print(f"\nnotebooks common offline: {failed} failed, {passed} passed, {len(SKIPPED)} skipped")
    sys.exit(1 if failed else 0)
