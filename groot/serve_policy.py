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

Binding: `--bind` (old name `--host`) defaults to 127.0.0.1 — loopback only, as
ENVIRONMENT.md's exposure policy requires. To be driven from another machine
(the server on the Jetson, LIBERO on gpu-worker) bind the machine's LAN or
tailnet address: `--bind 192.168.8.x` / `--bind 100.x.y.z`. Every-interface
binds (0.0.0.0, *, ::) are REFUSED unless `--allow-any-interface` is given, and
the port is never to be published through Tailscale Funnel. In a container the
loopback is the CONTAINER's, so scripts/groot_serve.sh passes `--bind 0.0.0.0
--allow-any-interface` inside and publishes the port as `-p <bind>:<port>:8604`
on the host: what the host exposes is still only the address the wrapper was given.

`--edge-budget` (env BRAINSTACK_EDGE_BUDGET=1, groot/edge_budget.py): the Jetson
memory cap `set_per_process_memory_fraction(12.5/32)` is set before the
checkpoint is loaded, requests are batch 1 and one at a time, the GPU's power is
sampled, and an OOM is recorded as `fits_jetson_budget: false` — at load the
server writes `--edge-record` and exits 3, during a request `info` reports it and
the request comes back as an error. The cap is never raised.

Endpoints: ping · info (checkpoint, embodiment, modality keys, action_horizon,
load_seconds, requests_served, vram) · get_modality_config · get_action ·
reset · kill.

Usage (inside brainstack-groot, NFS mounted):
    python serve_policy.py --policy /checkpoints/groot/finetune/<run>/checkpoint-N
                           [--embodiment LIBERO_PANDA] [--bind 127.0.0.1] [--port 8604]
                           [--device cuda] [--require-device cuda] [--no-strict]
                           [--edge-budget] [--edge-record FILE] [--allow-any-interface]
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

import edge_budget as eb  # noqa: E402
import edge_recorder as er  # noqa: E402
import groot_common as gc  # noqa: E402

DEFAULT_PORT = 8604
DEFAULT_HOST = "127.0.0.1"
DEFAULT_EMBODIMENT = os.environ.get("GROOT_SERVE_EMBODIMENT", "LIBERO_PANDA")
# Every-interface binds: reachable from any network the machine is on.
ANY_INTERFACE = ("0.0.0.0", "*", "::", "[::]", "")


class BindRefused(ValueError):
    """--bind names every interface and --allow-any-interface was not given."""


def resolve_bind(bind: str, allow_any: bool = False) -> str:
    """The address to bind, or BindRefused for 0.0.0.0 / * / :: without the explicit flag."""
    addr = (bind or "").strip()
    if addr in ANY_INTERFACE and not allow_any:
        raise BindRefused(
            f"--bind {bind!r} listens on EVERY interface — refused. Bind 127.0.0.1 (default), or this "
            "machine's LAN / tailnet address (192.168.8.x / 100.x.y.z) to be reachable from gpu-worker; "
            "never publish the port through Tailscale Funnel. --allow-any-interface overrides (inside a "
            "container whose port the host publishes on one address).")
    return addr


class ServedPolicy:
    """Wraps a BasePolicy: counts requests, times each get_action, exposes `info`.

    Duck-typed on purpose (get_action / reset / get_modality_config) so the
    offline test can serve a stub without importing torch or gr00t.
    """

    def __init__(self, policy: Any, *, description: dict[str, Any], vram_fn=None,
                 budget: dict | None = None, power=None, on_does_not_fit=None) -> None:
        self.policy = policy
        self.description = dict(description)
        self.vram_fn = vram_fn
        # Edge budget (edge_budget.apply's record, set before the load): batch 1, one
        # request at a time, an OOM flips fits_jetson_budget to false for good.
        self.budget = eb.fits(budget)
        self.flight = eb.SingleFlight()
        self.power = power
        self.on_does_not_fit = on_does_not_fit
        self.requests_served = 0
        self.errors = 0
        self.last_latency_ms: float | None = None
        self.total_latency_ms = 0.0
        self.started_at = gc.now_iso()

    def get_action(self, observation: dict[str, Any], options: dict[str, Any] | None = None):
        t0 = time.perf_counter()
        try:
            if self.budget["enabled"]:
                eb.require_batch_one(observation)
                with self.flight:
                    action, info = self.policy.get_action(observation, options)
            else:
                action, info = self.policy.get_action(observation, options)
        except Exception as exc:
            self.errors += 1
            if self.budget["enabled"] and eb.is_oom(exc):
                self.budget = eb.does_not_fit(self.budget, exc, "get_action")
                print(f"EDGE_BUDGET_DOES_NOT_FIT: OOM during get_action under the "
                      f"{self.budget['cap_gib']} GiB cap — recorded, not retried", flush=True)
                if self.on_does_not_fit is not None:
                    self.on_does_not_fit(self.budget)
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
        out["edge_budget"] = self.budget
        if self.power is not None:
            out["power"] = self.power.summary()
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
    ap.add_argument("--bind", "--host", dest="host",
                    default=os.environ.get("GROOT_SERVE_BIND", os.environ.get("GROOT_SERVE_HOST", DEFAULT_HOST)),
                    help="bind address; 127.0.0.1 = loopback only (default). A LAN / tailnet address makes "
                         "the server reachable from another machine; 0.0.0.0 is refused without "
                         "--allow-any-interface. Never Tailscale Funnel")
    ap.add_argument("--allow-any-interface", action="store_true",
                    help="permit --bind 0.0.0.0 / * / :: (the wrapper passes it INSIDE the container and "
                         "publishes one host address)")
    eb.add_argument(ap)
    ap.add_argument("--edge-record", default=os.environ.get("GROOT_SERVE_EDGE_RECORD") or None,
                    help="with --edge-budget: write the budget record (fits_jetson_budget) to this JSON")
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
    try:
        args.host = resolve_bind(args.host, args.allow_any_interface)
    except BindRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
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

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    device_label = er.detect_device(None if device == "cpu" else gpu_name)
    budget = None
    if args.edge_budget:
        try:
            budget = eb.apply(torch)  # BEFORE the load: the cap must bind the load itself
        except eb.EdgeBudgetError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1
        print(f"edge budget: set_per_process_memory_fraction({eb.JETSON_BUDGET_GIB}/{eb.REFERENCE_GIB:.0f}) "
              f"= {budget['cap_gib']} GiB of {budget['device_total_gib']} GiB on {device_label}; batch 1, "
              "one request at a time", flush=True)

    def record(rec: dict, **extra) -> None:
        if args.edge_record:
            eb.write_record(args.edge_record, {
                **rec, "policy": policy_path, "stage": "serve_policy", **extra,
                "edge": er.edge_block(device=device_label, budget=rec,
                                      vram_peak_gib=gc.vram_summary().get("peak_allocated_gib"))})

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        inner = eb.run(budget, "load", lambda: Gr00tPolicy(
            embodiment_tag=tag, model_path=policy_path, device=device, strict=not args.no_strict))
    except eb.DoesNotFit as exc:
        record(exc.record)
        print(f"EDGE_BUDGET_DOES_NOT_FIT: {exc} — fits_jetson_budget=false recorded"
              + (f" in {args.edge_record}" if args.edge_record else "") + "; the cap is not raised",
              file=sys.stderr)
        return eb.EXIT_DOES_NOT_FIT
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
        "device_label": device_label,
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

    power = None
    if budget is not None:
        record(eb.fits(budget), load_seconds=round(load_s, 1))
        power = er.NvidiaSmiPowerSampler().start()
    served = ServedPolicy(inner, description=desc, vram_fn=gc.vram_summary, budget=budget, power=power,
                          on_does_not_fit=record)
    try:
        serve(served, args.host, args.port)
    finally:
        if power is not None:
            print(f"power: {json.dumps(power.stop())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
