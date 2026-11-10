#!/usr/bin/env python3
"""Round-trip check of a running GR00T policy server with ONE real observation (LIBERO or Z1).

Client side of `make groot.serve.check` (scripts/groot_serve_check.sh starts the
server, runs this in a second container on the host network, stops the server).
No GPU here: waits for the server's ping, asks `info` for the checkpoint's
action horizon, loads one real observation from the NFS dataset
(groot/libero_observation.py), sends `--warmup` untimed and `--iters` timed
requests, and ASSERTS that every action key comes back float32 (1, horizon, D)
with horizon == the checkpoint's. Records the client round-trip latency
(median), the server-side latency the server reports per request, its load
time and measured VRAM, and the mean absolute error of the chunk against the
demonstrator's next actions (informative — a 20k-step policy is not expected to
replay the demo, but a wildly wrong scale or a flipped gripper shows here).

Which dataset the observation comes from follows the view: one written by
`z1_v3.py` (marker `bridge: z1_v3`) is read with `z1_observation.py`, anything
else with `libero_observation.py`; a missing view is built from `--dataset` by
the bridge that dataset's features call for.

Writes <output> (serve_check.json) and prints SERVE_CHECK_OK. Exit 0 ok · 1 the
check failed · 2 preconditions (no view/dataset, server never came up).

    python serve_check.py --host 127.0.0.1 --port 8604 --output /checkpoints/groot/serve_check/x/serve_check.json
                          [--view DIR] [--dataset DIR] [--episode 0] [--frame 0] [--warmup 1] [--iters 5]
                          [--ready-timeout 900] [--timeout-ms 60000]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import groot_common as gc  # noqa: E402
import libero_observation  # noqa: E402
import policy_client as pc  # noqa: E402

DEFAULT_VIEW = os.environ.get("GROOT_LIBERO_VIEW", "/checkpoints/groot/datasets/libero-groot-view")
DEFAULT_DATASET = os.environ.get("GROOT_LIBERO_DATASET", "/models/libero")


def pick_bridge(view: str, dataset: str) -> str:
    """"z1" or "libero": by the view's marker when it exists, by the dataset's features otherwise."""
    import z1_v3

    if os.path.isfile(os.path.join(view, "meta", "episodes.jsonl")):
        return "z1" if z1_v3.is_z1_view(view) else "libero"
    try:
        with open(os.path.join(dataset, "meta", "info.json")) as fh:
            features = json.load(fh).get("features", {})
    except (OSError, ValueError):
        return "libero"
    return "z1" if z1_v3.IMAGE_COLUMN in features else "libero"


def validate_action(action: dict, modality: dict, horizon: int) -> np.ndarray:
    """Every modality action key present, float32, (1, horizon, D); returns the stacked (1, horizon, sum D)."""
    keys = list(modality["action"])
    for k in keys:
        if k not in action:
            raise AssertionError(f"action reply lacks key {k!r}; has {sorted(action)}")
        a = np.asarray(action[k])
        if a.dtype != np.float32:
            raise AssertionError(f"action {k!r}: dtype {a.dtype}, expected float32")
        if a.ndim != 3 or a.shape[0] != 1:
            raise AssertionError(f"action {k!r}: shape {a.shape}, expected (1, {horizon}, D)")
        if a.shape[1] != horizon:
            raise AssertionError(f"action {k!r}: horizon {a.shape[1]} != checkpoint action_horizon {horizon}")
        if not np.all(np.isfinite(a)):
            raise AssertionError(f"action {k!r}: non-finite values")
    return pc.stack_action(action, keys)


def run_check(client: pc.PolicyClient, observation: dict, gt_actions: np.ndarray | None,
              *, warmup: int, iters: int) -> dict:
    """The protocol part, reusable against a stub server (test_policy_client_offline.py)."""
    info = client.info()
    horizon = int(info["action_horizon"])
    modality = info["modality"]
    for _ in range(max(warmup, 0)):
        client.get_action(observation)
    client_ms, server_ms = [], []
    chunk = None
    for _ in range(max(iters, 1)):
        t0 = time.perf_counter()
        action, meta = client.get_action(observation)
        client_ms.append((time.perf_counter() - t0) * 1000.0)
        if "server_latency_ms" in meta:
            server_ms.append(float(meta["server_latency_ms"]))
        chunk = validate_action(action, modality, horizon)
    # Re-ask after inference: the first info() predates every get_action, so its
    # vram peak is the load-time peak only; this one also proves the server is
    # still up and counts what it served.
    info_after = client.info()
    result = {
        "chunk_shape": list(chunk.shape),
        "action_horizon": horizon,
        "action_keys": list(modality["action"]),
        "action_min": float(chunk.min()),
        "action_max": float(chunk.max()),
        "requests": len(client_ms),
        "warmup": max(warmup, 0),
        "latency_ms": round(statistics.median(client_ms), 2),
        "latency_ms_min": round(min(client_ms), 2),
        "latency_ms_max": round(max(client_ms), 2),
        "server_latency_ms": round(statistics.median(server_ms), 2) if server_ms else None,
        "gripper_last_step": float(chunk[0, -1, -1]),
        "info": info,
        "info_after": info_after,
        "requests_served": info_after.get("requests_served"),
    }
    if gt_actions is not None and len(gt_actions):
        n = min(horizon, len(gt_actions))
        if chunk.shape[-1] == gt_actions.shape[-1]:
            diff = np.abs(chunk[0, :n] - gt_actions[:n])
            result["gt_steps_compared"] = int(n)
            result["gt_action_mae"] = float(diff.mean())
            result["gt_action_mae_per_dim"] = [float(x) for x in diff.mean(0)]
            result["gt_gripper_first"] = float(gt_actions[0, -1])
        else:
            result["gt_action_mae"] = None
            result["gt_note"] = f"chunk dim {chunk.shape[-1]} != dataset action dim {gt_actions.shape[-1]}"
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=pc.DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=pc.DEFAULT_PORT)
    ap.add_argument("--output", required=True, help="serve_check.json to write")
    ap.add_argument("--view", default=DEFAULT_VIEW, help="libero_v3 view dir (built if missing from --dataset)")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="LeRobot v3 lerobot/libero root (view source)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--ready-timeout", type=float, default=900.0, help="seconds to wait for the server's ping")
    ap.add_argument("--timeout-ms", type=int, default=60000, help="per-request reply timeout")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    import libero_v3
    import z1_observation
    import z1_v3

    kind = pick_bridge(args.view, args.dataset)
    bridge, source = (z1_v3, z1_observation) if kind == "z1" else (libero_v3, libero_observation)
    view_ok = os.path.isfile(os.path.join(args.view, "meta", "episodes.jsonl"))
    if not view_ok:
        if not os.path.isfile(os.path.join(args.dataset, "meta", "info.json")):
            print(f"no view at {args.view} and no dataset at {args.dataset} (meta/info.json) — "
                  "run `make models.pull NAME=libero` or `make groot.train ARGS=\"--check-data\"` "
                  "(Z1: `make groot.finetune_z1 ARGS=\"--check-data\"`)", file=sys.stderr)
            return gc.EXIT_PRECONDITION
        print(f"view {args.view} missing — building it from {args.dataset}")
        bridge.ensure_view(args.dataset, args.view)

    try:
        observation, gt, obs_meta = source.load_observation(
            args.view, episode=args.episode, frame=args.frame)
    except Exception as exc:  # noqa: BLE001
        print(f"could not load episode {args.episode} frame {args.frame} from {args.view}: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return gc.EXIT_PRECONDITION
    obs_meta.setdefault("dataset", kind)
    print(f"observation: {kind} episode {args.episode} frame {args.frame} — {obs_meta['task']!r}, "
          f"video {obs_meta['video_shapes']}, state dims {obs_meta['state_dims']}")

    with pc.PolicyClient(args.host, args.port, args.timeout_ms) as client:
        print(f"waiting for tcp://{args.host}:{args.port} (up to {args.ready_timeout:.0f}s) ...", flush=True)
        try:
            waited = client.wait_ready(args.ready_timeout)
        except pc.PolicyClientError as exc:
            print(f"SERVE_CHECK_FAILED: {exc}", file=sys.stderr)
            return gc.EXIT_PRECONDITION
        print(f"server answered ping after {waited:.1f}s")
        try:
            result = run_check(client, observation, gt, warmup=args.warmup, iters=args.iters)
        except (AssertionError, pc.PolicyClientError, pc.PolicyServerError) as exc:
            print(f"SERVE_CHECK_FAILED: {exc}", file=sys.stderr)
            return 1

    info = result["info"]
    result.update({
        "host": args.host,
        "port": args.port,
        "policy": info.get("policy"),
        "embodiment_value": info.get("embodiment_value"),
        "embodiment_tag": info.get("embodiment_tag"),
        "load_seconds": info.get("load_seconds"),
        "vram": result["info_after"].get("vram") or info.get("vram") or {"measured": False},
        "vram_load": info.get("vram") or {"measured": False},
        "gr00t_commit": info.get("gr00t_commit", gc.GR00T_COMMIT),
        "transport": info.get("transport"),
        "ready_wait_s": round(waited, 1),
        "observation": obs_meta,
        "check_seconds": round(time.time() - t_start, 1),
        "written_at": gc.now_iso(),
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    vram = result["vram"]
    print(f"\nchunk {tuple(result['chunk_shape'])} float32 (horizon {result['action_horizon']}), range "
          f"[{result['action_min']:.3f}, {result['action_max']:.3f}], gripper(last) {result['gripper_last_step']:.3f}")
    print(f"latency: client median {result['latency_ms']} ms (min {result['latency_ms_min']}, "
          f"max {result['latency_ms_max']}) over {result['requests']} requests; server "
          f"{result['server_latency_ms']} ms; load {result['load_seconds']} s; "
          f"peak VRAM {vram.get('peak_allocated_gib')} GiB allocated after the requests "
          f"(load-time {result['vram_load'].get('peak_allocated_gib')}); server counted "
          f"{result['requests_served']} requests")
    if result.get("gt_action_mae") is not None:
        print(f"vs demonstrator: MAE {result['gt_action_mae']:.4f} over {result['gt_steps_compared']} steps "
              f"(gripper demo {result['gt_gripper_first']:.0f})")
    print(f"serve_check.json: {args.output}")
    print("SERVE_CHECK_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
