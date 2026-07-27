#!/usr/bin/env python3
"""Log the phase-0 smokes' REAL metrics to the tracking service.

The acceptance asks for "a test run with sample metrics" as evidence. Synthetic
numbers would prove the transport and nothing else, so this reads the artifacts
the phase-0 smokes actually wrote to NFS and logs those. If none are present it
falls back to a clearly-labelled synthetic run, so the logging path can still be
demonstrated on a fresh checkout.

Runs inside the tracking image via scripts/track.sh, which is where mlflow lives.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from track import log_run, tracking_uri  # noqa: E402

# Inside the container the NFS store is mounted read-only at /checkpoints.
STORE = Path(os.environ.get("BRAINSTACK_CHECKPOINTS", "/checkpoints"))

SOURCES = [
    {
        "artifact": STORE / "openvla" / "smoke_action.json",
        "run_name": "openvla-7b-smoke",
        "phase": 0,
        "params": lambda d: {
            "model": d.get("checkpoint_repo", "openvla/openvla-7b"),
            "device": d.get("device", "?"),
            "dtype": d.get("dtype", "?"),
            "unnorm_key": d.get("unnorm_key", "?"),
            "transformers": d.get("transformers", "?"),
        },
        "metrics": lambda d: {
            "latency_ms": d.get("latency_ms", 0.0),
            "load_seconds": d.get("load_seconds", 0.0),
            "parameters_b": d.get("parameters", 0) / 1e9,
            "action_dim": len(d.get("action", [])),
        },
    },
    {
        "artifact": STORE / "worldmodels" / "vjepa2" / "rollout_metadata.json",
        "run_name": "vjepa2-rollout-smoke",
        "phase": 2,
        "params": lambda d: {
            "model": d.get("checkpoint_repo", "facebook/vjepa2-vitl-fpc64-256"),
            "device": d.get("device", "?"),
            "frames": d.get("frames", "?"),
        },
        "metrics": lambda d: {
            "latency_ms": d.get("latency_ms", 0.0),
            "load_seconds": d.get("load_seconds", 0.0),
            "weights_gib": d.get("weights_gib_fp32", 0.0),
            "mean_step_delta": d.get("mean_step_delta", 0.0),
            "mean_drift": d.get("mean_drift", 0.0),
        },
    },
    {
        "artifact": STORE / "worldmodels" / "cosmos3-edge" / "rollout_metadata.json",
        "run_name": "cosmos3-edge-load-smoke",
        "phase": 2,
        "params": lambda d: {
            "model": d.get("checkpoint_repo", "nvidia/Cosmos3-Edge"),
            "device": d.get("device", "?"),
            "pipeline": d.get("pipeline", "?"),
            "generated": str(d.get("generated", False)),
        },
        "metrics": lambda d: {
            "load_seconds": d.get("load_seconds", 0.0),
            "weights_gib_bf16": d.get("weights_gib_bf16", 0.0),
            "parameters_b": d.get("parameters", 0) / 1e9,
        },
    },
]


def main() -> int:
    uri = tracking_uri()
    print(f"tracking service: {uri}")
    logged = 0

    for src in SOURCES:
        path: Path = src["artifact"]
        if not path.exists():
            print(f"  skip {src['run_name']}: {path} not present")
            continue
        try:
            data = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {src['run_name']}: unreadable ({exc})")
            continue

        metrics = {k: v for k, v in src["metrics"](data).items()
                   if isinstance(v, (int, float))}
        okay = log_run(run_name=src["run_name"], phase=src["phase"],
                       status="pass", metrics=metrics, params=src["params"](data),
                       tags={"source": "phase-0 smoke artifact",
                             "artifact": str(path)},
                       artifacts=[str(path)], uri=uri)
        print(f"  {'ok  ' if okay else 'FAIL'} {src['run_name']}: "
              f"{len(metrics)} metrics from {path.name}")
        logged += int(okay)

    if logged == 0:
        print("  no smoke artifacts found — logging a synthetic run instead")
        okay = log_run(run_name="synthetic-test-run", phase=0, status="pass",
                       metrics={"checks_passed": 1.0, "latency_ms": 1.0},
                       params={"note": "synthetic; no smoke artifacts on NFS yet"},
                       tags={"source": "synthetic"}, uri=uri)
        logged += int(okay)

    print(f"\nlogged {logged} run(s) to {uri}")
    return 0 if logged else 1


if __name__ == "__main__":
    sys.exit(main())
