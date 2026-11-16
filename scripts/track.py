#!/usr/bin/env python3
"""brainstack tracking client — the one call a stack makes to log a run.

Two jobs:

  log        push one run's metadata + metrics to the tracking service
  milestones parse MILESTONES.md and publish the S0-S8 gate status to the same
             UI, so runs and roadmap gates are glanceable in one place

Design constraints that shaped this:

* **Never break a caller.** A smoke test's job is to test a model, not to log.
  If the tracking service is down, unreachable, or mlflow is not installed,
  `log_run()` says so on stderr and returns False — it does not raise. Losing a
  metric must never turn a passing smoke red.
* **No hard dependency.** `mlflow` is imported lazily, so a stack that has not
  installed `mlflow-skinny` still runs; it just cannot log.
* **MILESTONES.md is the source of truth** for gates. This publishes it, it does
  not own it — editing the table in git is how a gate changes.

Usage:
    # from a stack, after a smoke run
    python3 scripts/track.py log --run-name lerobot-smoke --phase 1 \\
        --status pass --metric latency_ms=766 --metric checks_passed=30 \\
        --param device=cpu --param model=smolvla-450m

    # publish the roadmap gates
    python3 scripts/track.py milestones

    # is the service actually up?
    python3 scripts/track.py ping

The endpoint comes from TRACKING_URI (used strictly, even if dead), else .env's
TRACKING_URI (also strict), else the first of CANDIDATE_URIS that answers /health.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Probed in order when nothing is configured: the NAS on the tailnet (works with
# gpu-worker powered off), then the service published on this host.
CANDIDATE_URIS = ["http://nas:8610", "http://127.0.0.1:8610"]
MILESTONES_MD = REPO_ROOT / "MILESTONES.md"
MILESTONE_EXPERIMENT = "brainstack-milestones"
RUN_EXPERIMENT = "brainstack-runs"


def _configured_uri() -> tuple[str, str] | None:
    """(uri, source) when the caller pinned an endpoint, else None."""
    if os.environ.get("TRACKING_URI"):
        return os.environ["TRACKING_URI"], "TRACKING_URI env"
    env = REPO_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line.startswith("TRACKING_URI=") and not line.startswith("#"):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value, ".env TRACKING_URI"
    return None


def tracking_uri() -> str:
    """An explicit endpoint is used strictly; otherwise probe CANDIDATE_URIS."""
    configured = _configured_uri()
    if configured:
        return configured[0]
    for uri in CANDIDATE_URIS:
        if ping(uri, timeout=2.0):
            _warn(f"using {uri} (first candidate that answered /health)")
            return uri
    # Nothing answers: hand back the first so callers' DOWN messages name it.
    _warn(f"no candidate answered ({', '.join(CANDIDATE_URIS)}); using {CANDIDATE_URIS[0]}")
    return CANDIDATE_URIS[0]


def _warn(msg: str) -> None:
    print(f"tracking: {msg}", file=sys.stderr)


def git_commit() -> str | None:
    """Current commit, read straight out of .git — no git binary needed.

    MILESTONES.md says a gate only passes with evidence; tagging every run with
    the commit it came from is what makes that checkable later. The tracking
    image has no git, hence parsing the files rather than shelling out.
    """
    head = REPO_ROOT / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
    except OSError:
        return None
    if ref.startswith("ref: "):
        target = REPO_ROOT / ".git" / ref[5:]
        try:
            return target.read_text().strip()[:12]
        except OSError:
            # Packed refs — fall back to scanning packed-refs for the branch.
            packed = REPO_ROOT / ".git" / "packed-refs"
            name = ref[5:]
            try:
                for line in packed.read_text().splitlines():
                    if line.endswith(" " + name):
                        return line.split()[0][:12]
            except OSError:
                return None
            return None
    return ref[:12] or None


def ping(uri: str | None = None, timeout: float = 5.0) -> bool:
    """Is the service answering? Used by callers to decide whether to bother."""
    uri = uri or tracking_uri()
    try:
        with urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #


def log_run(run_name: str,
            metrics: dict[str, float] | None = None,
            params: dict[str, str] | None = None,
            tags: dict[str, str] | None = None,
            phase: str | int | None = None,
            status: str | None = None,
            experiment: str = RUN_EXPERIMENT,
            artifacts: list[str] | None = None,
            uri: str | None = None,
            timeout: float = 10.0) -> bool:
    """Log one run. Returns True on success, False on any failure — never raises.

    This is THE integration point for the phase stacks: one call, at the end of
    a smoke or a train/eval, with whatever numbers that run produced.
    """
    uri = uri or tracking_uri()

    try:
        import mlflow
    except ImportError:
        _warn("mlflow is not installed here (pip install mlflow-skinny) — run not logged")
        return False

    # Fail fast on a dead endpoint rather than sitting in mlflow's retry loop.
    if not ping(uri, timeout=timeout):
        _warn(f"{uri} is not answering /health — run not logged. "
              "Is the tracking stack deployed on the NAS?")
        return False

    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            all_tags = dict(tags or {})
            all_tags.setdefault("host", os.uname().nodename)
            commit = git_commit()
            if commit:
                all_tags.setdefault("git_commit", commit)
            if phase is not None:
                all_tags["phase"] = str(phase)
            if status is not None:
                all_tags["status"] = str(status)
            mlflow.set_tags(all_tags)
            if params:
                mlflow.log_params({k: str(v) for k, v in params.items()})
            if metrics:
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for path in artifacts or []:
                if os.path.exists(path):
                    mlflow.log_artifact(path)
                else:
                    _warn(f"artifact {path} does not exist — skipped")
        return True
    except Exception as exc:  # noqa: BLE001 — logging must never break a caller
        _warn(f"{type(exc).__name__}: {exc} — run not logged")
        return False


# --------------------------------------------------------------------------- #
# milestones
# --------------------------------------------------------------------------- #

# Rows look like:
#   | **S0** | 2026-11-19 | Sprint infrastructure ... | `in progress` | 2026-11-16 | note |
# S0-S8 are the active gates (v2 "Synergy", 2026-11-16, PLAN.md). E0-E5 are the interim
# edge-direction gates (2026-11-12 -> 2026-11-16) and M0-M6 the v1 (flywheel) gates, both
# kept verbatim in MILESTONES.md's archive sections: parsed on request (gates="edge" /
# gates="v1") so their evidence stays checkable, never published as current.
ROW = re.compile(r"^\|\s*\*{0,2}(S[0-8]|E[0-5]|M[0-6])\*{0,2}\s*\|(.*)$")
GATE_SETS = {"active": "S", "edge": "E", "v1": "M", "all": "SEM"}
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def parse_milestones(path: Path = MILESTONES_MD, gates: str = "active") -> list[dict]:
    """Read the gate table out of MILESTONES.md.

    gates: "active" (S0-S8, the default), "edge" (the archived interim E0-E5),
    "v1" (the archived M0-M6) or "all".

    Deliberately tolerant of column count: the table is a human document first,
    and a parser that breaks when someone adds a column is worse than one that
    reads what it recognises.
    """
    if not path.exists():
        _warn(f"{path} not found")
        return []
    out = []
    for line in path.read_text().splitlines():
        m = ROW.match(line.strip())
        if not m or m.group(1)[0] not in GATE_SETS[gates]:
            continue
        cells = [c.strip().strip("*").strip("`").strip() for c in m.group(2).split("|")]
        cells = [c for c in cells if c != ""]
        if len(cells) < 2:
            continue
        # status is the first cell that looks like a verdict
        status = "unknown"
        for cell in cells:
            low = cell.lower()
            if low in ("pass", "fail", "partial", "blocked", "not started", "in progress"):
                status = low
                break
        # ...and the Date column is the first cell that looks like a date, or the
        # em dash the table uses for "no date yet". Published alongside the status
        # so the dashboard carries every column a gate is judged on, and "does the
        # UI match the file" is answerable without opening both.
        date = "—"
        for cell in cells:
            if DATE.fullmatch(cell) or cell in ("—", "-"):
                date = "—" if cell == "-" else cell
                break
        out.append({"id": m.group(1), "name": cells[0], "status": status,
                    "date": date, "cells": cells})
    return out


def publish_milestones(uri: str | None = None) -> bool:
    """Publish each milestone as a run in the milestones experiment.

    Exactly one run per gate: prior runs for the same milestone are deleted
    first. MLflow has no upsert, and without this every publish would append
    another seven runs — after a few edits the "status board" would be a pile of
    stale duplicates, which is precisely what it is meant not to be.

    Deletion is scoped by the `milestone` tag inside this experiment only, so it
    can never touch `brainstack-runs`.
    """
    uri = uri or tracking_uri()
    rows = parse_milestones()
    if not rows:
        _warn("no milestones parsed — nothing published")
        return False

    try:
        import mlflow
    except ImportError:
        _warn("mlflow is not installed here (pip install mlflow-skinny)")
        return False
    if not ping(uri):
        _warn(f"{uri} is not answering /health — milestones not published")
        return False

    # pass=1, fail=0, anything unfinished=-1, so the UI can sort and chart them.
    score = {"pass": 1.0, "fail": 0.0}
    try:
        mlflow.set_tracking_uri(uri)
        exp = mlflow.set_experiment(MILESTONE_EXPERIMENT)

        # Replace, don't append.
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=uri)
        stale = client.search_runs([exp.experiment_id],
                                   filter_string="tags.milestone != ''",
                                   max_results=200)
        for old in stale:
            client.delete_run(old.info.run_id)
        if stale:
            print(f"replaced {len(stale)} previous milestone run(s)")

        for row in rows:
            with mlflow.start_run(run_name=f"{row['id']} {row['name']}"):
                tags = {"milestone": row["id"], "status": row["status"],
                        "date": row.get("date", "—"), "source": "MILESTONES.md"}
                commit = git_commit()
                if commit:
                    tags["git_commit"] = commit
                mlflow.set_tags(tags)
                mlflow.log_metric("passed", score.get(row["status"], -1.0))
        print(f"published {len(rows)} milestones to {uri}")
        return True
    except Exception as exc:  # noqa: BLE001
        _warn(f"{type(exc).__name__}: {exc} — milestones not published")
        return False


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #


def _kv(pairs: list[str]) -> dict[str, str]:
    out = {}
    for item in pairs or []:
        if "=" not in item:
            sys.exit(f"expected key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser(prog="track.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uri", default=None, help="tracking service URI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("log", help="log one run")
    p.add_argument("--run-name", required=True)
    p.add_argument("--experiment", default=RUN_EXPERIMENT)
    p.add_argument("--phase", default=None)
    p.add_argument("--status", default=None, help="pass / fail / blocked")
    p.add_argument("--metric", action="append", default=[], metavar="K=V")
    p.add_argument("--param", action="append", default=[], metavar="K=V")
    p.add_argument("--tag", action="append", default=[], metavar="K=V")
    p.add_argument("--artifact", action="append", default=[])

    sub.add_parser("milestones", help="publish MILESTONES.md gates")
    sub.add_parser("ping", help="check the service is up")
    p = sub.add_parser("show-milestones", help="parse MILESTONES.md and print, no network")
    p.add_argument("--gates", choices=sorted(GATE_SETS), default="active",
                   help="active = S0-S8 (default), edge = archived E0-E5, v1 = archived M0-M6, all = every set")

    args = ap.parse_args()

    if args.cmd == "ping":
        pinned = (args.uri, "--uri") if args.uri else _configured_uri()
        # Pinned endpoint: that one only. Otherwise show every candidate tried.
        tried = [pinned[0]] if pinned else CANDIDATE_URIS
        results = [(u, ping(u)) for u in tried]
        for u, up in results:
            print(f"{u}: {'up' if up else 'DOWN'}")
        return 0 if any(up for _, up in results) else 1

    uri = args.uri or tracking_uri()

    if args.cmd == "show-milestones":
        rows = parse_milestones(gates=args.gates)
        for r in rows:
            print(f"  {r['id']:3s} {r['status']:12s} {r['date']:12s} {r['name']}")
        return 0 if rows else 1

    if args.cmd == "milestones":
        return 0 if publish_milestones(uri) else 1

    metrics = {k: float(v) for k, v in _kv(args.metric).items()}
    okay = log_run(run_name=args.run_name, metrics=metrics,
                   params=_kv(args.param), tags=_kv(args.tag),
                   phase=args.phase, status=args.status,
                   experiment=args.experiment, artifacts=args.artifact, uri=uri)
    print(f"logged {args.run_name!r} to {uri}" if okay else "run NOT logged")
    return 0 if okay else 1


if __name__ == "__main__":
    sys.exit(main())
