#!/usr/bin/env python3
"""GR00T policy server: load ONE checkpoint once, answer observations with action chunks, stay up.

The System 1 end of the M5 loop. The reasoner (or a sim loop) sends
{observation images, state, language instruction}; this answers the
checkpoint's action chunk — (1, action_horizon, D) per action key, 16 steps for
`libero_sim`, 40 for the base checkpoint's pretrain tags. The transport is
upstream Isaac-GR00T's own `PolicyServer` (gr00t/policy/server_client.py at
the pinned commit): ZeroMQ REQ/REP, msgpack + msgpack_numpy, object-dtype
arrays refused. groot/policy_client.py speaks it without torch.

Same preflight as eval_libero.py: the gated backbone must be on NFS (exit 2 +
request_url otherwise), `--policy` must hold a config.json, the embodiment tag
must resolve. Then `Gr00tPolicy` is built once (strict validation on, so a
malformed observation comes back as an {"error": ...} reply, not a crash), and
the loop runs until `kill` or SIGTERM.

Binding: `--host` defaults to 127.0.0.1 — loopback only, as ENVIRONMENT.md's
exposure policy requires. In a container that loopback is the CONTAINER's, so
scripts/groot_serve.sh passes `--host 0.0.0.0` inside and publishes the port as
`-p 127.0.0.1:8604:8604` on the host: the host-side bind is still loopback only.

Endpoints: ping · info (checkpoint, embodiment, modality keys, action_horizon,
load_seconds, requests_served, vram) · get_modality_config · get_action ·
reset · kill.

Usage (inside brainstack-groot, NFS mounted):
    python serve_policy.py --policy /checkpoints/groot/finetune/<run>/checkpoint-N
                           [--embodiment LIBERO_PANDA] [--host 127.0.0.1] [--port 8604]
                           [--device cuda] [--require-device cuda] [--no-strict]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import groot_common as gc  # noqa: E402

DEFAULT_PORT = 8604
DEFAULT_HOST = "127.0.0.1"
DEFAULT_EMBODIMENT = os.environ.get("GROOT_SERVE_EMBODIMENT", "LIBERO_PANDA")


class ServedPolicy:
    """Wraps a BasePolicy: counts requests, times each get_action, exposes `info`.

    Duck-typed on purpose (get_action / reset / get_modality_config) so the
    offline test can serve a stub without importing torch or gr00t.
    """

    def __init__(self, policy: Any, *, description: dict[str, Any], vram_fn=None) -> None:
        self.policy = policy
        self.description = dict(description)
        self.vram_fn = vram_fn
        self.requests_served = 0
        self.errors = 0
        self.last_latency_ms: float | None = None
        self.total_latency_ms = 0.0
        self.started_at = gc.now_iso()

    def get_action(self, observation: dict[str, Any], options: dict[str, Any] | None = None):
        t0 = time.perf_counter()
        try:
            action, info = self.policy.get_action(observation, options)
        except Exception:
            self.errors += 1
            raise
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.requests_served += 1
        self.last_latency_ms = latency_ms
        self.total_latency_ms += latency_ms
        info = dict(info or {})
        info.update({"server_latency_ms": round(latency_ms, 2), "request_index": self.requests_served})
        return action, info

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.policy.reset(options) or {}

    def get_modality_config(self):
        fn = getattr(self.policy, "get_modality_config", None)
        return fn() if fn else {}

    def info(self) -> dict[str, Any]:
        out = dict(self.description)
        out.update({
            "requests_served": self.requests_served,
            "errors": self.errors,
            "last_latency_ms": None if self.last_latency_ms is None else round(self.last_latency_ms, 2),
            "mean_latency_ms": (round(self.total_latency_ms / self.requests_served, 2)
                                if self.requests_served else None),
            "started_at": self.started_at,
            "now": gc.now_iso(),
        })
        if self.vram_fn is not None:
            out["vram"] = self.vram_fn()
        return out


def describe_modality(modality_configs: dict[str, Any]) -> dict[str, Any]:
    """{"video": [keys], "state": [keys], "action": [keys], "language": [keys]} + horizons, plain JSON."""
    keys = {m: list(mc.modality_keys) for m, mc in modality_configs.items()}
    horizons = {m: len(mc.delta_indices) for m, mc in modality_configs.items()}
    return {"modality": keys, "horizon": horizons, "action_horizon": horizons.get("action")}


def serve(policy: ServedPolicy, host: str, port: int, *, on_ready=None) -> None:
    """Bind, register the extra `info` endpoint, run until kill/SIGTERM. Blocks."""
    from gr00t.policy.server_client import PolicyServer

    server = PolicyServer(policy=policy, host=host, port=port)
    server.register_endpoint("info", policy.info, requires_input=False)

    def _stop(signum, _frame):
        print(f"\nserve_policy: signal {signum}, shutting down", flush=True)
        raise SystemExit(0)

    if threading.current_thread() is threading.main_thread():  # signal handlers: main thread only
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
    try:
        print(f"SERVE_READY tcp://{host}:{port} ({policy.description.get('policy')}, "
              f"{policy.description.get('embodiment_tag')}, action_horizon "
              f"{policy.description.get('action_horizon')})", flush=True)
        if on_ready is not None:
            on_ready(server)
        server.run()
    finally:
        server.close()
        print(f"serve_policy: stopped after {policy.requests_served} request(s), {policy.errors} error(s)",
              flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="checkpoint dir (checkpoint-N written by finetune_libero.py)")
    ap.add_argument("--embodiment", default=DEFAULT_EMBODIMENT,
                    help="embodiment tag name or value (default LIBERO_PANDA = libero_sim)")
    ap.add_argument("--host", default=os.environ.get("GROOT_SERVE_HOST", DEFAULT_HOST),
                    help="bind address; 127.0.0.1 = loopback only (default). The wrapper passes 0.0.0.0 "
                         "INSIDE the container and publishes 127.0.0.1:<port> on the host")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GROOT_SERVE_PORT", DEFAULT_PORT)))
    ap.add_argument("--backbone", default=gc.DEFAULT_BACKBONE)
    ap.add_argument("--device", default="cuda", help="cuda | cuda:0 | cpu")
    ap.add_argument("--require-device", choices=["cuda"], default=None)
    ap.add_argument("--no-strict", action="store_true", help="skip Gr00tPolicy's observation/action validation")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    gc.backbone_preflight(args.backbone)
    if not os.path.isfile(os.path.join(args.policy, "config.json")):
        print(f"policy {args.policy} has no config.json — point --policy at a checkpoint-N dir "
              "written by finetune_libero.py (or the base checkpoint with a pretrain --embodiment)",
              file=sys.stderr)
        return gc.EXIT_PRECONDITION
    if not (1 <= args.port <= 65535):
        print(f"--port {args.port} is not a TCP port", file=sys.stderr)
        return gc.EXIT_PRECONDITION

    import torch

    if args.require_device == "cuda" and not torch.cuda.is_available():
        print("FAIL: --require-device cuda but no CUDA device is visible", file=sys.stderr)
        return 1
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("FAIL: --device cuda but no CUDA device is visible (pass --device cpu to serve on CPU)",
              file=sys.stderr)
        return 1
    policy_path = os.path.abspath(args.policy)
    alias = gc.alias_backbone(args.backbone)
    print(f"backbone: {gc.BACKBONE_HUB_ID} -> {alias} -> {args.backbone} (hub offline)")

    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    try:
        tag = EmbodimentTag.resolve(args.embodiment)
    except Exception as exc:  # noqa: BLE001
        print(f"embodiment {args.embodiment!r}: {exc}", file=sys.stderr)
        return gc.EXIT_PRECONDITION

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        inner = Gr00tPolicy(embodiment_tag=tag, model_path=policy_path, device=device, strict=not args.no_strict)
    except Exception as exc:  # noqa: BLE001
        print(f"SERVE_FAILED: could not load {policy_path} as {tag.name}: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        traceback.print_exc()
        return 1
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    params = sum(p.numel() for p in inner.model.parameters())
    desc = {
        "policy": policy_path,
        "embodiment_tag": tag.name,
        "embodiment_value": tag.value,
        "device": device if device == "cpu" else torch.cuda.get_device_name(0),
        "strict": not args.no_strict,
        "parameters_b": round(params / 1e9, 3),
        "load_seconds": round(load_s, 1),
        "gr00t_commit": gc.GR00T_COMMIT,
        "transport": "zmq-req-rep/msgpack-numpy",
        "bind": f"tcp://{args.host}:{args.port}",
    }
    desc.update(describe_modality(inner.modality_configs))
    print(f"policy: {policy_path} as {tag.name} in {load_s:.1f}s, {params / 1e9:.2f}B params on {desc['device']}")
    print(f"modality: {json.dumps(desc['modality'])}; action_horizon {desc['action_horizon']}")

    served = ServedPolicy(inner, description=desc, vram_fn=gc.vram_summary)
    serve(served, args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
