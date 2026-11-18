"""Shared helpers for every notebook under notebooks/ (objective t_507b2ec6, W8).

A notebook does ``import _common as nb`` in its first code cell and uses the helpers
below; no logic is copied into cells. Stdlib only at import time, so it also runs on the
host python3 (``make test``) and inside brainstack-notebooks.

    nb.FULL / nb.mode()                      FAST (default, CPU, < 2 min) or FULL (NB_FULL=1)
    nb.require_prereg_approved_for_test(s)   raises PreregNotApproved for test_id / test_shift /
                                             test_compound until PREREGISTRATION.md is approved
                                             AND committed (PLAN.md §3 rule 3, DECISIONS.md D7, D11)
    nb.prereg_status() / nb.prereg_version()
    nb.label_device(name, value, unit)       {"name", "value", "unit", "device": "rtx5090"};
    nb.fmt_device(value, unit)               a 5090 number is never called an edge number
    nb.log_mlflow_run(name, split=, seed=)   run under synergy/notebooks/<name> on :8610, tagged
                                             git_commit, split, seed, prereg_version, device, nb_mode
    nb.gpu_jobs_running()                    GPU jobs the lab knows about (robolab-job list)
    nb.start_gpu_job(name, cmd)              refuses while one is running, else
                                             robolab-job start <name> --gpu --dir <repo> -- cmd
    nb.gpu_step(name, cmd, result)           a FULL notebook's GPU step: use a fresh result, else
                                             start the job (host) or say how to (container)
    nb.recorded(rel)                         a file of notebooks/recorded/, sha256-checked against
                                             MANIFEST.json (what FAST mode shows instead of the NAS)
    nb.nas_root()                            the NAS checkpoints root as seen from here
    nb.archive_executed_notebook(path)       copy an EXECUTED notebook to the NAS,
                                             /checkpoints/brainstack/notebooks/<date>/
    nb.git_commit()                          short sha, "-dirty" when tracked files differ

CLI (host): python3 notebooks/_common.py status | gpu-job <name> [--dry-run] [--wait SEC] -- <cmd...>
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("BRAINSTACK_REPO") or NOTEBOOKS_DIR.parent).resolve()

# Notebooks import repo modules (synergy.stats, eureka.accounting, ...), never copies.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# --------------------------------------------------------------------------- #
# FAST / FULL
# --------------------------------------------------------------------------- #

def is_full() -> bool:
    """True when NB_FULL=1 (the optional long/GPU mode). Anything else is FAST."""
    return os.environ.get("NB_FULL", "").strip() == "1"


FULL: bool = is_full()


def mode() -> str:
    return "FULL" if is_full() else "FAST"


# --------------------------------------------------------------------------- #
# Test-split guard (PLAN.md §3 rule 3; DECISIONS.md D7, D11)
# --------------------------------------------------------------------------- #

SPLITS = ("train", "val", "calib", "test_id", "test_shift", "test_compound")   # = synergy.splits.SPLITS
TEST_SPLITS = ("test_id", "test_shift", "test_compound")                      # = synergy.splits.TEST_SPLITS
PREREG_FILE = REPO_ROOT / "PREREGISTRATION.md"

_DRAFT = re.compile(r"draft\s*[-–—,:]?\s*not\s+approved", re.I)
_VERSION = re.compile(r"prereg-v[0-9][A-Za-z0-9._-]*")
_APPROVED = re.compile(r"(?<!not )(?<!un)\bapproved\b[^\n]*\b\d{4}-\d{2}-\d{2}\b", re.I)
_HEADER_LINES = 12


class PreregNotApproved(RuntimeError):
    """A test split was requested before PREREGISTRATION.md was approved and committed."""


@dataclass(frozen=True)
class PreregStatus:
    approved: bool        # the header says approved, with a date and a non-draft version
    committed: bool       # the file is tracked and identical to HEAD
    version: str          # e.g. "prereg-v1-draft"; "none" when the file has no version
    reason: str           # why a test split is refused; "" when it is allowed

    @property
    def ok(self) -> bool:
        return self.approved and self.committed


def _git(args: list[str], repo: Path) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "-c", f"safe.directory={repo}", "-C", str(repo), *args],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None


def _is_committed(path: Path) -> tuple[bool, str]:
    """Tracked, and byte-identical to HEAD. Fails closed when git cannot answer."""
    repo = path.parent
    tracked = _git(["ls-files", "--error-unmatch", "--", path.name], repo)
    if tracked is None:
        return False, "git is not available, so the commit cannot be checked"
    if tracked.returncode != 0:
        return False, f"{path.name} is not tracked by git"
    if _git(["rev-parse", "--verify", "-q", "HEAD"], repo).returncode != 0:
        return False, "the repository has no commit"
    diff = _git(["diff", "--quiet", "HEAD", "--", path.name], repo)
    if diff is None or diff.returncode != 0:
        return False, f"{path.name} differs from HEAD (approval edit not committed)"
    return True, ""


def prereg_status(prereg_file: str | os.PathLike | None = None) -> PreregStatus:
    """Read PREREGISTRATION.md and say whether test splits are open.

    Approved = within the first 12 lines there is NO "DRAFT - not approved" marker, there
    IS a line with "approved" and an ISO date (D7: "the header is replaced by the approval
    date"), and the ``prereg-v…`` version does not contain "draft". Committed = git tracks
    the file and it equals HEAD. Anything unreadable or ambiguous counts as not approved.
    """
    path = Path(prereg_file) if prereg_file else PREREG_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return PreregStatus(False, False, "none", f"{path} is not readable ({exc.__class__.__name__})")
    header = "\n".join(text.splitlines()[:_HEADER_LINES])
    found = _VERSION.search(header)
    version = found.group(0).rstrip(".") if found else "none"
    reasons = []
    if _DRAFT.search(text):
        reasons.append("it still carries the 'DRAFT - not approved' header")
    if version == "none":
        reasons.append("its header names no prereg-v<N> version")
    elif "draft" in version.lower():
        reasons.append(f"its version is {version!r}")
    if not _APPROVED.search(header):
        reasons.append("its header has no 'approved <YYYY-MM-DD>' line")
    approved = not reasons
    committed, why = _is_committed(path)
    if not committed:
        reasons.append(why)
    return PreregStatus(approved, committed, version, "; ".join(reasons))


def prereg_version(prereg_file: str | os.PathLike | None = None) -> str:
    """The version string in PREREGISTRATION.md's header ("none" if absent)."""
    return prereg_status(prereg_file).version


def require_prereg_approved_for_test(split: str, prereg_file: str | os.PathLike | None = None) -> str:
    """Call BEFORE reading or generating any data of ``split``. Returns the prereg version.

    ``train`` / ``val`` / ``calib`` pass. ``test_id`` / ``test_shift`` / ``test_compound``
    raise PreregNotApproved unless PREREGISTRATION.md is approved and committed. There is
    no override flag and no FULL-mode exception.
    """
    if split not in SPLITS:
        raise KeyError(f"unknown split {split!r}; one of {SPLITS}")
    status = prereg_status(prereg_file)
    if split in TEST_SPLITS and not status.ok:
        raise PreregNotApproved(
            f"refusing to touch split {split!r}: PREREGISTRATION.md is not approved and committed "
            f"({status.reason}). PLAN.md §3 rule 3, DECISIONS.md D7 + D11: no test-split data is "
            "read or generated before the approval commit.")
    return status.version


# --------------------------------------------------------------------------- #
# Device labelling: numbers measured here are RTX 5090 numbers, not edge numbers
# --------------------------------------------------------------------------- #

DEVICE = os.environ.get("NB_DEVICE", "rtx5090")
_EDGE_WORDS = re.compile(r"edge|jetson|orin", re.I)


def _check_not_edge(name: str, device: str) -> None:
    if device == "rtx5090" and _EDGE_WORDS.search(name):
        raise ValueError(f"{name!r} would present a device=rtx5090 number as an edge/Jetson number; "
                         "rename it (edge numbers come from the Orin NX harness only)")


def label_device(name: str, value: float, unit: str = "", device: str | None = None) -> dict:
    """One measured number with its device attached: use it for every latency/throughput/
    memory figure a notebook prints or plots."""
    device = device or DEVICE
    _check_not_edge(name, device)
    return {"name": name, "value": value, "unit": unit, "device": device}


def fmt_device(value: float, unit: str = "", device: str | None = None, digits: int = 3) -> str:
    """``fmt_device(12.34, "ms")`` -> ``"12.3 ms (device=rtx5090)"`` for prints, titles, axis labels."""
    shown = f"{value:.{digits}g}" if isinstance(value, float) else str(value)
    return f"{shown}{' ' + unit if unit else ''} (device={device or DEVICE})"


# --------------------------------------------------------------------------- #
# git
# --------------------------------------------------------------------------- #

def git_commit(repo: str | os.PathLike | None = None) -> str:
    """Short sha of HEAD, with ``-dirty`` when tracked files differ; "unknown" without git."""
    repo = Path(repo) if repo else REPO_ROOT
    head = _git(["rev-parse", "--short=12", "HEAD"], repo)
    if head is None or head.returncode != 0:
        return "unknown"
    dirty = _git(["status", "--porcelain", "--untracked-files=no"], repo)
    return head.stdout.strip() + ("-dirty" if dirty is not None and dirty.stdout.strip() else "")


# --------------------------------------------------------------------------- #
# MLflow (REST, stdlib): experiment synergy/notebooks/<name> on :8610
# --------------------------------------------------------------------------- #

EXPERIMENT_PREFIX = "synergy/notebooks"
DEFAULT_TRACKING_URI = "http://127.0.0.1:8610"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class TrackingError(RuntimeError):
    """The MLflow service refused or did not answer."""


def tracking_uri() -> str:
    return (os.environ.get("TRACKING_URI") or DEFAULT_TRACKING_URI).rstrip("/")


def _mlflow(uri: str, endpoint: str, payload: dict | None = None, query: dict | None = None,
            timeout: float = 10.0) -> dict:
    url = f"{uri}/api/2.0/mlflow/{endpoint}"
    if query:
        url += "?" + urllib.parse.urlencode(query)
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def log_mlflow_run(name: str, *, split: str, seed: int, metrics: dict | None = None,
                   params: dict | None = None, tags: dict | None = None, run_name: str | None = None,
                   uri: str | None = None, force: bool = False) -> str | None:
    """Log one run under experiment ``synergy/notebooks/<name>`` and return its run id.

    Always tagged git_commit, split, seed, prereg_version, device, nb_mode. A test split
    goes through require_prereg_approved_for_test first. In FAST mode nothing is logged
    (returns None) unless ``force=True``, so ``make test`` never writes to the tracker.
    Raises TrackingError if the service does not accept the run; the run is read back.
    """
    if not _NAME.match(name):
        raise ValueError(f"notebook name {name!r} must match {_NAME.pattern}")
    version = require_prereg_approved_for_test(split)
    for key in metrics or {}:
        _check_not_edge(key, DEVICE)
    if not (is_full() or force):
        return None
    uri = (uri or tracking_uri()).rstrip("/")
    experiment = f"{EXPERIMENT_PREFIX}/{name}"
    all_tags = {"git_commit": git_commit(), "split": split, "seed": str(seed),
                "prereg_version": version, "device": DEVICE, "nb_mode": mode(), "notebook": name}
    all_tags.update({k: str(v) for k, v in (tags or {}).items()})
    now = int(time.time() * 1000)
    try:
        try:
            exp_id = _mlflow(uri, "experiments/get-by-name",
                             query={"experiment_name": experiment})["experiment"]["experiment_id"]
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            exp_id = _mlflow(uri, "experiments/create", {"name": experiment})["experiment_id"]
        run_name = run_name or f"{name}-{split}-seed{seed}"
        run_id = _mlflow(uri, "runs/create", {
            "experiment_id": exp_id, "start_time": now, "run_name": run_name,
            "tags": [{"key": k, "value": v} for k, v in all_tags.items()]})["run"]["info"]["run_id"]
        _mlflow(uri, "runs/log-batch", {
            "run_id": run_id,
            "metrics": [{"key": k, "value": float(v), "timestamp": now, "step": 0}
                        for k, v in (metrics or {}).items()],
            "params": [{"key": k, "value": str(v)} for k, v in (params or {}).items()]})
        _mlflow(uri, "runs/update", {"run_id": run_id, "status": "FINISHED",
                                     "end_time": int(time.time() * 1000)})
        back = _mlflow(uri, "runs/get", query={"run_id": run_id})["run"]
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        raise TrackingError(f"MLflow at {uri} did not take the run for {experiment}: "
                            f"{exc.__class__.__name__}: {exc}") from exc
    got = {t["key"]: t["value"] for t in back.get("data", {}).get("tags", [])}
    lost = [k for k in ("git_commit", "split", "seed", "prereg_version") if got.get(k) != all_tags[k]]
    if lost:
        raise TrackingError(f"run {run_id} read back without tags {lost}")
    return run_id


# --------------------------------------------------------------------------- #
# GPU jobs: one at a time, pilots first, always detached through robolab-job
# --------------------------------------------------------------------------- #

ROBOLAB_JOB = os.environ.get("ROBOLAB_JOB", "robolab-job")
_JOB_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_GPU_MARKER = re.compile(r"^gpu marker:\s*gpu-job-(\S+)\s*$")
_UNIT = re.compile(r"^\s*(?:●\s*)?robolab-job-(\S+)\.service\s+\S+\s+(\S+)\s+(\S+)")


class GpuBusy(RuntimeError):
    """Another GPU job is running; this one was not started."""


class GpuJobUnavailable(RuntimeError):
    """robolab-job is not reachable from here (e.g. inside the notebook container)."""


def gpu_jobs_running() -> list[str]:
    """Names of the jobs holding the GPU, from ``robolab-job list``: every job started
    with --gpu (its marker line), plus any running job whose name contains "pilot"."""
    try:
        out = subprocess.run([ROBOLAB_JOB, "list"], capture_output=True, text=True, timeout=30)
    except FileNotFoundError as exc:
        raise GpuJobUnavailable(
            f"{ROBOLAB_JOB} is not on PATH here. GPU jobs are started on the gpu-worker host, "
            "not inside the notebook container: python3 notebooks/_common.py gpu-job <name> -- <cmd>"
        ) from exc
    except subprocess.SubprocessError as exc:
        raise GpuJobUnavailable(f"{ROBOLAB_JOB} list did not answer: {exc}") from exc
    names: list[str] = []
    for line in out.stdout.splitlines():
        marker = _GPU_MARKER.match(line.strip())
        unit = _UNIT.match(line)
        if marker:
            names.append(marker.group(1))
        elif unit and "pilot" in unit.group(1).lower() and unit.group(2) == "active":
            names.append(unit.group(1))
    return sorted(set(names))


def gpu_job_command(name: str, cmd: list[str], repo: str | os.PathLike | None = None) -> list[str]:
    if not _JOB_NAME.match(name):
        raise ValueError(f"job name {name!r} must match {_JOB_NAME.pattern}")
    if not cmd or isinstance(cmd, str):
        raise ValueError("cmd must be a non-empty argv list, e.g. ['make', 'isaaclab.eval', 'ARGS=...']")
    return [ROBOLAB_JOB, "start", name, "--gpu", "--dir", str(repo or REPO_ROOT), "--", *map(str, cmd)]


def start_gpu_job(name: str, cmd: list[str], repo: str | os.PathLike | None = None,
                  dry_run: bool = False) -> list[str]:
    """Start ``cmd`` as the lab's ONE detached GPU job and return the argv that was run.

    Raises GpuBusy (starting nothing) while any GPU job is running, a pilot included;
    there is no queue and no force flag: wait, then call again. ``dry_run`` does the
    busy check and returns the argv without starting. Never run a GPU step in a kernel.
    """
    argv = gpu_job_command(name, cmd, repo)
    busy = gpu_jobs_running()
    if busy:
        raise GpuBusy(f"not starting {name!r}: GPU job(s) already running: {', '.join(busy)} "
                      f"(one GPU job at a time; pilot jobs have priority). Check: {ROBOLAB_JOB} list")
    if dry_run:
        return argv
    done = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(argv[:3])} failed (exit {done.returncode}): "
                           f"{(done.stderr or done.stdout).strip()}")
    return argv


def wait_for_gpu_free(wait_s: float, poll_s: float = 15.0, sleep=time.sleep, clock=time.monotonic) -> list[str]:
    """Queue behind whatever holds the GPU (a pilot included): poll until no GPU job is
    listed, for at most ``wait_s`` seconds. Returns the jobs still running ([] = free).
    Never stops or preempts anything."""
    deadline = clock() + max(0.0, wait_s)
    busy = gpu_jobs_running()
    while busy and clock() < deadline:
        sleep(poll_s)
        busy = gpu_jobs_running()
    return busy


def wait_for_job(name: str, timeout_s: float, poll_s: float = 15.0, sleep=time.sleep,
                 clock=time.monotonic) -> bool:
    """True once GPU job ``name`` is no longer listed; False if it still runs after ``timeout_s``."""
    deadline = clock() + max(0.0, timeout_s)
    while name in gpu_jobs_running():
        if clock() >= deadline:
            return False
        sleep(poll_s)
    return True


def _age_s(path: Path) -> float | None:
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return None


def host_gpu_command(name: str, cmd: list[str], wait_s: int = 7200) -> str:
    """The gpu-worker host command line that runs ``cmd`` as the lab's GPU job and waits for it."""
    quoted = " ".join(f'"{a}"' if " " in a else a for a in map(str, cmd))
    return f"python3 notebooks/_common.py gpu-job {name} --wait {wait_s} -- {quoted}"


def gpu_step(name: str, cmd: list[str], result: str | os.PathLike, *, max_age_s: float = 6 * 3600.0,
             wait_s: float = 0.0, timeout_s: float = 3600.0, poll_s: float = 15.0,
             repo: str | os.PathLike | None = None) -> dict:
    """The GPU step of a FULL notebook: ``cmd`` (an existing make target) writes ``result``.

    1. If ``result`` exists and is younger than ``max_age_s``, it is used and nothing is
       started (a notebook re-run does not redo the GPU work).
    2. Otherwise the job is started as the lab's one GPU job through start_gpu_job
       (``robolab-job start <name> --gpu --dir <repo> -- cmd``). That refuses while ANY GPU
       job runs, a pilot included (PLAN.md rule 6: pilots first); with ``wait_s`` > 0 it
       queues behind it instead, and never preempts. Then it waits for the job to end.
    3. Where robolab-job does not exist (the notebook container: a kernel cannot start a
       GPU job and never boots Kit itself) it raises GpuJobUnavailable with the host
       command that produces ``result``.

    Returns {"result", "age_s", "started_here", "argv"}.
    """
    result = Path(result)
    argv = gpu_job_command(name, cmd, repo)
    age = _age_s(result)
    if age is not None and age <= max_age_s:
        return {"result": result, "age_s": age, "started_here": False, "argv": argv}
    why = (f"{result} is missing" if age is None
           else f"{result} is {age / 3600:.1f} h old (limit {max_age_s / 3600:.1f} h)")
    try:
        busy = wait_for_gpu_free(wait_s, poll_s) if wait_s > 0 else gpu_jobs_running()
    except GpuJobUnavailable as exc:
        raise GpuJobUnavailable(
            f"{why}, and a GPU job cannot be started from here (no robolab-job: this is the notebook "
            "container). Run the step on the gpu-worker host, wait for it, then re-run this cell:\n    "
            + host_gpu_command(name, cmd)) from exc
    if busy:
        raise GpuBusy(f"not starting {name!r}: GPU job(s) already running: {', '.join(busy)} "
                      "(one GPU job at a time; pilot jobs have priority, never preempted)")
    started = time.time()
    start_gpu_job(name, cmd, repo)
    if not wait_for_job(name, timeout_s, poll_s):
        raise TimeoutError(f"GPU job {name!r} still runs after {timeout_s:.0f} s ({ROBOLAB_JOB} status {name})")
    age = _age_s(result)
    if age is None or result.stat().st_mtime < started - 1.0:
        raise RuntimeError(f"GPU job {name!r} ended without writing a fresh {result} ({ROBOLAB_JOB} logs {name})")
    return {"result": result, "age_s": age, "started_here": True, "argv": argv}


# --------------------------------------------------------------------------- #
# Recorded data (what FAST mode shows): notebooks/recorded/, pinned by MANIFEST.json
# --------------------------------------------------------------------------- #

RECORDED_DIR = NOTEBOOKS_DIR / "recorded"


class RecordedDataError(RuntimeError):
    """A recorded file is missing, unlisted or no longer matches its sha256."""


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def recorded_manifest(root: str | os.PathLike | None = None) -> dict:
    """MANIFEST.json of the recorded data: {"snapshot_utc", "nas_root", "files": {rel: {sha256,
    bytes, source, verbatim}}} (written by notebooks/recorded/make_snapshot.py)."""
    path = Path(root or RECORDED_DIR) / "MANIFEST.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RecordedDataError(f"{path} is not readable: {exc}") from exc


def recorded(rel: str, root: str | os.PathLike | None = None) -> Path:
    """Path of recorded file ``rel`` after checking it against the manifest. A file that
    is not listed, is missing or was edited raises RecordedDataError: a FAST notebook
    never shows numbers that are not the recorded ones."""
    base = Path(root or RECORDED_DIR)
    entry = recorded_manifest(base).get("files", {}).get(rel)
    if entry is None:
        raise RecordedDataError(f"{rel} is not listed in {base / 'MANIFEST.json'}")
    path = base / rel
    if not path.is_file():
        raise RecordedDataError(f"{path} is listed in the manifest but missing")
    got = sha256_file(path)
    if got != entry["sha256"]:
        raise RecordedDataError(f"{path} has sha256 {got[:12]}, the manifest says {entry['sha256'][:12]} "
                                "(edited after the snapshot? re-run notebooks/recorded/make_snapshot.py)")
    return path


def recorded_dir(rel: str, root: str | os.PathLike | None = None) -> Path:
    """A recorded directory after checking EVERY manifest file under it, and that the
    directory holds no file the manifest does not list."""
    base = Path(root or RECORDED_DIR)
    prefix = rel.rstrip("/") + "/"
    files = [k for k in recorded_manifest(base).get("files", {}) if k.startswith(prefix)]
    if not files:
        raise RecordedDataError(f"the manifest lists nothing under {prefix}")
    for k in files:
        recorded(k, base)
    on_disk = {str(q.relative_to(base)) for q in (base / rel).rglob("*") if q.is_file()}
    extra = sorted(on_disk - set(files))
    if extra:
        raise RecordedDataError(f"{prefix} holds files the manifest does not list: {extra[:5]}")
    return base / rel


def recorded_drift(prefix: str = "", root: str | os.PathLike | None = None) -> dict[str, str]:
    """{rel: why} for every VERBATIM recorded file under ``prefix`` whose NAS source is
    missing or no longer has the recorded sha256 ({} = the recorded copies still equal the
    NAS). Needs the NAS (FULL mode); a file with no NAS source is not looked at."""
    out = {}
    for rel, entry in sorted(recorded_manifest(root).get("files", {}).items()):
        if not rel.startswith(prefix) or not entry.get("verbatim") or not entry.get("source", "").startswith("nas:"):
            continue
        src = nas_root() / entry["source"][len("nas:"):]
        if not src.is_file():
            out[rel] = f"{src} is missing"
        elif sha256_file(src) != entry["sha256"]:
            out[rel] = f"{src} changed since the snapshot"
    return out


def recorded_source(rel: str, root: str | os.PathLike | None = None) -> Path | None:
    """Where recorded file ``rel`` came from on the NAS, as a path readable from here
    (None for a file that did not come from the NAS, e.g. a tracker export)."""
    entry = recorded_manifest(root).get("files", {}).get(rel)
    if entry is None:
        raise RecordedDataError(f"{rel} is not listed in the manifest")
    src = entry.get("source", "")
    return nas_root() / src[len("nas:"):] if src.startswith("nas:") else None


# --------------------------------------------------------------------------- #
# Executed notebooks -> NAS
# --------------------------------------------------------------------------- #

def nas_root() -> Path:
    """The brainstack checkpoints share as seen from here: /checkpoints in a container,
    /mnt/nas/checkpoints/brainstack on the host (``NB_NAS_ROOT`` overrides)."""
    if os.environ.get("NB_NAS_ROOT"):
        return Path(os.environ["NB_NAS_ROOT"])
    if Path("/checkpoints").is_dir():
        return Path("/checkpoints")
    return Path("/mnt/nas/checkpoints/brainstack")


def archive_root() -> Path:
    """Where executed notebooks go. In the container the NAS path
    /mnt/nas/checkpoints/brainstack is mounted at /checkpoints."""
    if os.environ.get("NB_ARCHIVE_ROOT"):
        return Path(os.environ["NB_ARCHIVE_ROOT"])
    if Path("/checkpoints").is_dir():
        return Path("/checkpoints/notebooks")
    return Path("/mnt/nas/checkpoints/brainstack/notebooks")


def is_executed(path: str | os.PathLike) -> bool:
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    return any(c.get("cell_type") == "code" and c.get("execution_count") for c in nb.get("cells", []))


def archive_executed_notebook(path: str | os.PathLike, date: str | None = None,
                              root: str | os.PathLike | None = None) -> Path:
    """Copy an EXECUTED notebook (outputs kept) to ``<root>/<YYYY-MM-DD>/<name>``; the
    stripped copy in git is not evidence. Refuses a notebook that was never run and a
    root whose parent is missing (NAS not mounted): it never creates a fake NAS path."""
    src = Path(path)
    if not is_executed(src):
        raise ValueError(f"{src} has no executed cell; archive the executed copy, not the stripped one")
    base = Path(root) if root else archive_root()
    if not base.parent.is_dir():
        raise FileNotFoundError(f"{base.parent} is missing (NAS not mounted?); nothing archived")
    date = date or _dt.date.today().isoformat()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError(f"date must be YYYY-MM-DD, got {date!r}")
    dest = base / date
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / src.name
    shutil.copy2(src, out)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _main(argv: list[str]) -> int:
    if argv[:1] == ["status"]:
        st = prereg_status()
        print(f"mode={mode()} device={DEVICE} git_commit={git_commit()} tracking={tracking_uri()}")
        print(f"prereg: version={st.version} approved={st.approved} committed={st.committed}")
        print(f"test splits: {'OPEN' if st.ok else 'REFUSED (' + st.reason + ')'}")
        return 0
    if argv[:1] == ["gpu-job"] and len(argv) >= 2 and "--" in argv:
        cut = argv.index("--")
        head, cmd = argv[1:cut], argv[cut + 1:]
        dry = "--dry-run" in head
        wait_s = None
        if "--wait" in head:
            i = head.index("--wait")
            try:
                wait_s = float(head[i + 1])
            except (IndexError, ValueError):
                print("usage: --wait needs a number of seconds", file=sys.stderr)
                return 2
            head = head[:i] + head[i + 2:]
        names = [a for a in head if a != "--dry-run"]
        if len(names) != 1:
            print("usage: _common.py gpu-job <name> [--dry-run] [--wait SEC] -- <cmd...>", file=sys.stderr)
            return 2
        try:
            if wait_s is not None:
                # Queue behind a running GPU job (pilots first), start, then block until it ends.
                busy = wait_for_gpu_free(wait_s)
                if busy:
                    raise GpuBusy(f"GPU still held by {', '.join(busy)} after {wait_s:.0f} s; nothing started")
            started = start_gpu_job(names[0], cmd, dry_run=dry)
            print(("dry run: " if dry else "started: ") + " ".join(started), flush=True)
            if wait_s is not None and not dry:
                if not wait_for_job(names[0], wait_s):
                    print(f"still running after {wait_s:.0f} s: {ROBOLAB_JOB} status {names[0]}", file=sys.stderr)
                    return 1
                print(f"finished: {names[0]}")
        except (GpuBusy, GpuJobUnavailable, ValueError, RuntimeError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 1
        return 0
    print(__doc__.strip().splitlines()[-1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
