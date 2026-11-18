#!/usr/bin/env python3
"""Read-only lab-status probes and MILESTONES / DECISIONS parsers.

Used by notebooks/00_environment_and_status.ipynb. Stdlib only (the notebook
container and the host test env both run it without extra packages).

Convention: every ``probe_*`` function NEVER raises for a target that is
missing or down — it returns a dict with a ``message`` explaining what it
found or why it is absent. The ``parse_*`` functions raise FileNotFoundError
when the file is missing, because a missing MILESTONES.md / DECISIONS.md is a
broken checkout, not an environment fact.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

__all__ = [
    "GATE_STATUSES",
    "parse_gate_table",
    "parse_decisions",
    "probe_gpu",
    "probe_docker_images",
    "probe_versions",
    "probe_nas_paths",
    "probe_mlflow",
]

#: The exact status strings MILESTONES.md uses (its own words: "Use exactly
#: these strings; the parser matches on them").
GATE_STATUSES = ("not started", "in progress", "blocked", "partial", "pass", "fail")

_GATE_ROW = re.compile(r"^\|\s*\*{0,2}(S[0-8])\*{0,2}\s*\|(.*)$")
_DECISION_ROW = re.compile(r"^\|\s*(D\d+)\s*\|(.*)$")
_BOLD_TITLE = re.compile(r"\*\*(.+?)\*\*")


# =========================================================================== parsers
def parse_gate_table(path: str | Path) -> list[dict]:
    """Parse the ``## Gates`` table of MILESTONES.md into one dict per S0–S8 row.

    Each dict has ``id``, ``name``, ``gate``, ``status`` (backticks stripped),
    ``date``, ``evidence`` and ``status_ok`` (True only when the status is one
    of :data:`GATE_STATUSES`).

    Only lines inside the ``## Gates`` section count, and only rows whose ID
    cell is exactly ``S0``–``S8``. The status-vocabulary table above it, the
    ``### Phase 0 checklist`` below it, and the archived E/M tables under the
    later ``## `` headings are all excluded by construction.
    """
    rows: list[dict] = []
    in_gates = False
    for line in Path(path).read_text().splitlines():
        if line.startswith("## "):
            in_gates = line.strip() == "## Gates"
            continue
        if not in_gates:
            continue
        m = _GATE_ROW.match(line.strip())
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) < 5:
            continue
        name, gate, status, date = cells[0], cells[1], cells[2], cells[3]
        evidence = " | ".join(c for c in cells[4:] if c)
        status = status.strip("`* ")
        rows.append({
            "id": m.group(1),
            "name": name,
            "gate": gate,
            "status": status,
            "date": date,
            "evidence": evidence,
            "status_ok": status in GATE_STATUSES,
        })
    return rows


def parse_decisions(path: str | Path) -> list[dict]:
    """Parse the decision table of DECISIONS.md into one dict per ``| D<n> |`` row.

    Each dict has ``id``, ``date``, ``decision``, ``why`` and ``title``. The
    title is the leading ``**bold**`` prefix of the decision cell (the file's
    convention; the trailing period is kept); rows without one fall back to
    the first 60 characters.
    """
    rows: list[dict] = []
    for line in Path(path).read_text().splitlines():
        m = _DECISION_ROW.match(line.strip())
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) < 3:
            continue
        date, decision, why = cells[0], cells[1], cells[2]
        if not decision:
            continue
        mt = _BOLD_TITLE.match(decision)
        title = mt.group(1) if mt else decision[:60]
        rows.append({"id": m.group(1), "date": date, "decision": decision, "why": why, "title": title})
    return rows


# =========================================================================== probes
def probe_gpu(timeout: float = 5.0) -> dict:
    """Report the GPUs via ``nvidia-smi``. Never raises: a missing binary or
    a driver failure come back as a message.

    Returns ``{"available": bool, "gpus": list, "message": str}`` where each
    GPU is ``{"name", "driver_version", "memory_total_mib"}``.
    """
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return {"available": False, "gpus": [], "message": "nvidia-smi not on PATH"}
    try:
        out = subprocess.run(
            [binary, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"available": False, "gpus": [], "message": f"nvidia-smi failed: {exc}"}
    if out.returncode != 0:
        detail = out.stderr.strip().splitlines()
        msg = detail[0] if detail else f"nvidia-smi exited {out.returncode}"
        return {"available": False, "gpus": [], "message": f"nvidia-smi failed: {msg}"}
    gpus: list[dict] = []
    for line in out.stdout.splitlines():
        if not line.strip():
            continue
        name, driver, mem = (p.strip() for p in line.split(","))
        gpus.append({"name": name, "driver_version": driver, "memory_total_mib": int(float(mem))})
    return {"available": True, "gpus": gpus, "message": f"{len(gpus)} GPU(s)"}


def probe_docker_images(timeout: float = 10.0) -> dict:
    """List local docker images via ``docker images``. Never raises.

    Returns ``{"available": bool, "images": list[str], "message": str}``.
    """
    binary = shutil.which("docker")
    if binary is None:
        return {"available": False, "images": [], "message": "docker not on PATH"}
    try:
        out = subprocess.run(
            [binary, "images", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True, text=True, timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"available": False, "images": [], "message": f"docker images failed: {exc}"}
    if out.returncode != 0:
        detail = out.stderr.strip().splitlines()
        msg = detail[0] if detail else f"docker images exited {out.returncode}"
        return {"available": False, "images": [], "message": msg}
    images = [l.strip() for l in out.stdout.splitlines() if l.strip()]
    return {"available": True, "images": images, "message": f"{len(images)} image(s)"}


def probe_versions(sim_version_file: str = "/isaac-sim/VERSION") -> dict:
    """Isaac Sim / Isaac Lab / torch versions, each tolerant of absence.

    Isaac Sim: first non-empty line of ``/isaac-sim/VERSION`` (the image's own
    file). Isaac Lab and torch: ``importlib.metadata``. Returns a dict with
    three entries ``isaac_sim`` / ``isaac_lab`` / ``torch``, each
    ``{"name", "version", "source", "message"}``; ``version`` is None when the
    source is not present in this environment.
    """
    def _meta(package: str) -> tuple[str | None, str]:
        try:
            return importlib.metadata.version(package), "importlib.metadata"
        except importlib.metadata.PackageNotFoundError:
            return None, "package metadata not found in this environment"

    sim = {
        "name": "Isaac Sim",
        "version": None,
        "source": sim_version_file,
        "message": f"{sim_version_file} not present (not in this container)",
    }
    try:
        lines = Path(sim_version_file).read_text().splitlines()
        line = next((l.strip() for l in lines if l.strip()), None)
        if line:
            sim["version"] = line
            sim["message"] = "ok"
    except OSError:
        pass

    lab_version, lab_message = _meta("IsaacLab")
    torch_version, torch_message = _meta("torch")
    return {
        "isaac_sim": sim,
        "isaac_lab": {"name": "Isaac Lab", "version": lab_version,
                      "source": "importlib.metadata", "message": lab_message},
        "torch": {"name": "torch", "version": torch_version,
                  "source": "importlib.metadata", "message": torch_message},
    }


def probe_nas_paths(
    paths: Sequence[str] = ("/mnt/nas/projects", "/mnt/nas/checkpoints", "/mnt/nas/datasets"),
) -> list[dict]:
    """Reachability of the NAS mount points (ENVIRONMENT.md). Never raises.

    Returns one ``{"path", "exists", "mounted", "message"}`` per path.
    """
    out: list[dict] = []
    for p in paths:
        p = str(p)
        if not os.path.exists(p):
            out.append({"path": p, "exists": False, "mounted": False,
                        "message": "not present (NAS not mounted in this environment)"})
        else:
            mounted = os.path.ismount(p)
            out.append({"path": p, "exists": True, "mounted": mounted,
                        "message": "mounted" if mounted else "directory present, not a mount point"})
    return out


def probe_mlflow(uri: str | None = None, timeout: float = 3.0) -> dict:
    """Is the MLflow tracking server up? ``GET <uri>/health``. Never raises on
    an unreachable server.

    ``uri`` defaults to the ``TRACKING_URI`` env var, then
    ``http://127.0.0.1:8610``. Returns ``{"uri", "reachable", "status",
    "message"}`` where ``status`` is the HTTP status (None when unreachable).
    """
    uri = uri or os.environ.get("TRACKING_URI") or "http://127.0.0.1:8610"
    url = uri.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return {"uri": uri, "reachable": True, "status": resp.status, "message": "OK"}
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"uri": uri, "reachable": False, "status": None,
                "message": f"unreachable: {exc}"}
