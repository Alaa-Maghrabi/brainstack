#!/usr/bin/env python3
"""Closed-loop LIBERO evaluation of a GR00T checkpoint, through UPSTREAM's rollout code.

Which eval, and why: Isaac-GR00T at the pinned commit ships its own LIBERO
closed-loop harness — `gr00t/eval/sim/LIBERO/libero_env.py` (a Gymnasium wrapper
over LIBERO's OffScreenRenderEnv that emits exactly the `libero_sim` modality
keys) plus `gr00t/eval/rollout_policy.py` (MultiStepWrapper receding-horizon
rollouts). That is what the released `libero_sim` checkpoints were scored with,
so it is used verbatim here rather than adapting `lerobot_eval` (which would
need a LeRobot policy wrapper around GR00T and a second image). The only
additions are around it: one policy load for the whole suite, a loop over the
suite's tasks, a measured peak-VRAM figure, and an `eval_info.json` in the shape
`lerobot_eval` writes (`per_task`, `per_group`, `overall.pc_success` as a
percentage) so the tracked `libero_success_rate` is comparable with the SmolVLA
runs.

`--episodes` is PER TASK, as in `make lerobot.eval`: 5 over libero_spatial's 10
tasks = 50 rollouts.

Remote-server mode (`--host` and/or `--port`): the checkpoint is NOT loaded
here. LIBERO runs in this process and every action chunk is asked of a policy
server (`serve_policy.py`, port 8604) through `policy_client.py` — the server on
the Jetson, LIBERO on gpu-worker, over the LAN or the tailnet. `--host` defaults
to 127.0.0.1 and `--port` to 8604 once either is given; `--policy` is then only a
label for the default output dir. The same upstream rollout code drives it:
`RemoteSimPolicy` does what upstream's `Gr00tSimPolicyWrapper` does (flat
`video.x` / `state.x` keys <-> the nested observation), on this side of the wire.

Edge measurement (`edge` block of eval_info.json, groot/edge_recorder.py): every
action chunk is timed -> `action_latency_ms_p50/_p99` (remote mode: client
end-to-end, plus the server's own `server_action_latency_ms_*`), `control_hz`
(env actions / wall seconds from the first chunk of a task to its last episode:
sim stepping, rendering and resets included), `vram_peak_gib`, `power_w`, each
tagged `device` and `latency_kind=measured`. A 5090 number is a desktop
reference, never an edge latency.

`--edge-budget` (env BRAINSTACK_EDGE_BUDGET=1, groot/edge_budget.py): the Jetson
cap `set_per_process_memory_fraction(12.5/32)` before the load, `--n-envs`
forced to 1; in remote mode the SERVER must have been started with
`--edge-budget` (the cap lives where the model lives). An OOM under the cap is
written as `fits_jetson_budget: false` and the exit code is 3 — never a retry.

Usage (inside brainstack-groot, NFS mounted):
    python eval_libero.py --policy /checkpoints/groot/finetune/<run>/checkpoint-200
                          [--task-suite libero_spatial] [--episodes 5] [--n-envs 1]
                          [--n-action-steps 8] [--max-episode-steps 300] [--output DIR]
                          [--overwrite] [--edge-budget]
    python eval_libero.py --host 192.168.8.x --port 8604 --output DIR [--edge-budget] ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import edge_budget as eb  # noqa: E402
import edge_recorder as er  # noqa: E402
import groot_common as gc  # noqa: E402

DEFAULT_OUTPUT_ROOT = os.environ.get("GROOT_EVAL_OUTPUT_ROOT", "/checkpoints/groot/eval")
LIBERO_ASSETS = os.environ.get("LIBERO_ASSETS", "/models/libero-assets")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
# OpenVLA's per-suite budgets (its LIBERO eval), the de-facto numbers everyone
# compares against; upstream GR00T's CLI default is 720 for a libero_10 task.
DEFAULT_MAX_STEPS = {"libero_spatial": 300, "libero_object": 300, "libero_goal": 300,
                     "libero_10": 520, "libero_90": 400}
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8604


def default_output_dir(policy: str, root: str = DEFAULT_OUTPUT_ROOT) -> str:
    """Default eval output dir, keyed by the run dir plus the checkpoint name.

    <root>/<run dir>/<checkpoint-N>, so every run's `checkpoint-200` lands in its
    own dir instead of overwriting the previous run's `eval_info.json`. A policy
    path with no parent dir (a bare checkpoint name) falls back to <root>/<name>.
    Pure — unit-tested offline in scripts/test_groot_wrappers.py.
    """
    p = policy.rstrip("/")
    name = os.path.basename(p) or "policy"
    parent = os.path.basename(os.path.dirname(p))
    return os.path.join(root, parent, name) if parent else os.path.join(root, name)


def remote_endpoint(args) -> tuple[str, int] | None:
    """(host, port) when --host and/or --port asked for a policy server, None for the in-process policy."""
    if args.host is None and args.port is None:
        return None
    return args.host or DEFAULT_HOST, int(args.port or DEFAULT_PORT)


def _language_batch(value) -> list:
    """Upstream's `_sim_language_batch_to_sequence`: ndarray -> flat list, str -> [str], else as is."""
    if hasattr(value, "reshape") and hasattr(value, "tolist"):
        return value.reshape(-1).tolist()
    if isinstance(value, str):
        return [value]
    return list(value)


class RemoteSimPolicy:
    """A policy server seen as upstream's sim policy: flat sim keys in, flat `action.*` keys out.

    The server holds a plain `Gr00tPolicy` (nested observation). In-process, upstream
    wraps it in `Gr00tSimPolicyWrapper` for the sim envs; here the same translation
    runs on the client, so the rollout code cannot tell the two apart.
    `client` is a `policy_client.PolicyClient` (duck-typed: info / get_modality_config
    / get_action / reset).
    """

    def __init__(self, client, info: dict | None = None, server_recorder=None) -> None:
        self.client = client
        self.info = info if info is not None else client.info()
        self.modality = self.info["modality"]
        self.server_recorder = server_recorder
        self._modality_config = {m: types.SimpleNamespace(**{str(k): v for k, v in cfg.items()})
                                 for m, cfg in client.get_modality_config().items()}

    def get_modality_config(self) -> dict:
        return self._modality_config

    def nested_observation(self, observation: dict) -> dict:
        out: dict = {"video": {}, "state": {}, "language": {}}
        for key in self.modality.get("video", []):
            out["video"][key] = observation[f"video.{key}"]
        for key in self.modality.get("state", []):
            out["state"][key] = observation[f"state.{key}"]
        for key in self.modality.get("language", []):
            flat = "annotation.human.coarse_action" if (
                key == "task" and "annotation.human.coarse_action" in observation) else key
            out["language"][key] = [[str(item)] for item in _language_batch(observation[flat])]
        return out

    def get_action(self, observation: dict, options: dict | None = None):
        action, meta = self.client.get_action(self.nested_observation(observation), options)
        if self.server_recorder is not None and "server_latency_ms" in (meta or {}):
            self.server_recorder.chunk(float(meta["server_latency_ms"]))
        return {f"action.{key}": value for key, value in action.items()}, meta

    def reset(self, options: dict | None = None) -> dict:
        return self.client.reset(options)


class TimedPolicy:
    """Times every get_action (one action chunk) into a LatencyRecorder; otherwise transparent."""

    def __init__(self, policy, recorder, clock=time.perf_counter) -> None:
        self.policy = policy
        self.recorder = recorder
        self.clock = clock
        self.first_call: float | None = None

    def mark(self) -> None:
        """Start of a task: the next get_action opens its closed-loop span."""
        self.first_call = None

    def get_action(self, observation, options=None):
        t0 = self.clock()
        if self.first_call is None:
            self.first_call = t0
        out = self.policy.get_action(observation) if options is None else self.policy.get_action(observation, options)
        self.recorder.chunk((self.clock() - t0) * 1000.0)
        return out

    def close_span(self, n_actions: int) -> None:
        if self.first_call is not None:
            self.recorder.span(n_actions, self.clock() - self.first_call)

    def reset(self, options=None):
        return self.policy.reset() if options is None else self.policy.reset(options)

    def get_modality_config(self):
        return self.policy.get_modality_config()

    def __getattr__(self, name):
        return getattr(self.policy, name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=None,
                    help="checkpoint dir (checkpoint-N or the run root); required unless --host/--port "
                         "point at a policy server, where it only names the default output dir")
    ap.add_argument("--task-suite", default="libero_spatial", choices=SUITES)
    ap.add_argument("--episodes", type=int, default=5, help="PER TASK")
    ap.add_argument("--tasks", default="", help="comma-separated task ids to run (default: the whole suite)")
    ap.add_argument("--n-envs", type=int, default=1, help="parallel envs per task (1 = SyncVectorEnv, one EGL context)")
    ap.add_argument("--n-action-steps", type=int, default=8,
                    help="actions executed per predicted 16-step chunk (upstream LIBERO default 8)")
    ap.add_argument("--max-episode-steps", type=int, default=None, help="default: per-suite table")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--output", default=None,
                    help="default: $GROOT_EVAL_OUTPUT_ROOT/<run dir>/<checkpoint name> "
                         "(root: /checkpoints/groot/eval)")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow the default output dir even if it already has an eval_info.json")
    ap.add_argument("--video-dir", default=None, help="record rollouts here (default: off)")
    ap.add_argument("--backbone", default=gc.DEFAULT_BACKBONE)
    ap.add_argument("--embodiment", default="LIBERO_PANDA")
    ap.add_argument("--require-device", choices=["cuda"], default=None)
    ap.add_argument("--host", default=None,
                    help=f"remote-server mode: the policy server's address (default {DEFAULT_HOST} once --port "
                         "is given). Another machine: its LAN or tailnet address, never a Funnel URL")
    ap.add_argument("--port", type=int, default=None,
                    help=f"remote-server mode: the policy server's port (default {DEFAULT_PORT} once --host is given)")
    ap.add_argument("--timeout-ms", type=int, default=60000, help="remote mode: per-request reply timeout")
    ap.add_argument("--ready-timeout", type=float, default=900.0, help="remote mode: seconds to wait for the server")
    eb.add_argument(ap)
    ap.add_argument("--edge-warmup", type=int, default=1,
                    help="action chunks dropped from the latency percentiles (warm-up)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    remote = remote_endpoint(args)

    if remote is None:
        if not args.policy:
            print("--policy <checkpoint dir> is required (or --host/--port to drive a policy server)",
                  file=sys.stderr)
            return gc.EXIT_PRECONDITION
        gc.backbone_preflight(args.backbone)
        if not os.path.isfile(os.path.join(args.policy, "config.json")):
            print(f"policy {args.policy} has no config.json — point --policy at a checkpoint-N dir "
                  "written by finetune_libero.py", file=sys.stderr)
            return gc.EXIT_PRECONDITION
    elif not (1 <= remote[1] <= 65535):
        print(f"--port {remote[1]} is not a TCP port", file=sys.stderr)
        return gc.EXIT_PRECONDITION
    if not os.path.isdir(LIBERO_ASSETS):
        print(f"LIBERO assets missing at {LIBERO_ASSETS} — run `make models.pull NAME=libero-assets`",
              file=sys.stderr)
        return gc.EXIT_PRECONDITION
    max_steps = args.max_episode_steps or DEFAULT_MAX_STEPS[args.task_suite]
    if args.output is None and not args.policy:
        print("--output <dir> is required in remote-server mode when no --policy names the run", file=sys.stderr)
        return gc.EXIT_PRECONDITION
    output = args.output or default_output_dir(args.policy)
    if args.output is None and not args.overwrite and os.path.isfile(os.path.join(output, "eval_info.json")):
        print(f"REFUSED: default output dir {output} already contains eval_info.json — "
              "a previous eval of this checkpoint is there.", file=sys.stderr)
        print("  Re-run with --overwrite to replace it, or --output <dir> to write elsewhere.",
              file=sys.stderr)
        return gc.EXIT_PRECONDITION
    mujoco_gl = os.environ.get("MUJOCO_GL", "egl")
    if args.edge_budget:
        args.n_envs = eb.force_one("--n-envs", args.n_envs)

    import numpy as np

    torch = None
    policy_path = os.path.abspath(args.policy) if args.policy else None
    if remote is None:
        import torch

        if args.require_device == "cuda" and not torch.cuda.is_available():
            print("FAIL: --require-device cuda but no CUDA device is visible", file=sys.stderr)
            return 1
        alias = gc.alias_backbone(args.backbone)
        print(f"backbone: {gc.BACKBONE_HUB_ID} -> {alias} -> {args.backbone} (hub offline)")

    import gymnasium as gym

    gym.logger.min_level = 40  # register_libero_envs() re-registers per env; silence the overwrite warnings
    from libero.libero import benchmark

    from gr00t.eval._horizon_contract import PolicyHorizonSpec
    from gr00t.eval.rollout_policy import (
        MultiStepConfig,
        VideoConfig,
        WrapperConfigs,
        create_gr00t_sim_policy,
        run_rollout_gymnasium_policy,
    )

    suite = benchmark.get_benchmark_dict()[args.task_suite]()
    task_ids = list(range(suite.get_num_tasks()))
    if args.tasks:
        task_ids = [int(t) for t in args.tasks.split(",") if t.strip()]

    per_task: list[dict] = []
    client = None
    server_info: dict = {}
    budget = None
    power = None
    device_label = "unknown"
    recorder = er.LatencyRecorder(warmup=args.edge_warmup)
    server_recorder = er.LatencyRecorder(warmup=args.edge_warmup)

    def write_info(info: dict) -> str:
        os.makedirs(output, exist_ok=True)
        path = os.path.join(output, "eval_info.json")
        with open(path, "w") as fh:
            json.dump(info, fh, indent=2)
            fh.write("\n")
        return path

    def does_not_fit(record: dict) -> int:
        """An OOM under the cap: the eval's answer is 'does not fit'. Written, exit 3, nothing retried."""
        info = {
            "fits_jetson_budget": False, "per_task": per_task, "policy": policy_path or server_info.get("policy"),
            "task_suite": args.task_suite, "episodes_per_task": args.episodes, "n_envs": args.n_envs,
            "remote": None if remote is None else {"host": remote[0], "port": remote[1]},
            "edge": er.edge_block(device=device_label, budget=record,
                                  power=power.stop() if power is not None else server_info.get("power")),
            "gr00t_commit": gc.GR00T_COMMIT, "written_at": gc.now_iso(),
        }
        path = write_info(info)
        oom = record.get("oom") or {}
        print(f"\ndoes not fit: OOM during {oom.get('stage')} under the {record.get('cap_gib')} GiB cap "
              f"({eb.JETSON_BUDGET_GIB}/{eb.REFERENCE_GIB:.0f}) on {device_label}; "
              "fits_jetson_budget=false recorded, the cap is not raised", file=sys.stderr)
        print(f"eval_info.json: {path}")
        print("EVAL_DOES_NOT_FIT")
        return eb.EXIT_DOES_NOT_FIT

    def server_oom() -> dict | None:
        """Remote mode: did the server record an OOM under its cap? (its `info`, asked after an error)"""
        if client is None:
            return None
        try:
            b = client.info().get("edge_budget") or {}
        except Exception:  # noqa: BLE001
            return None
        return b if b.get("enabled") and b.get("fits_jetson_budget") is False else None

    try:
        t0 = time.perf_counter()
        if remote is None:
            from gr00t.data.embodiment_tags import EmbodimentTag

            tag = EmbodimentTag.resolve(args.embodiment)
            tag_name, tag_value = tag.name, tag.value
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            device_label = er.detect_device(gpu_name)
            if args.edge_budget:
                try:
                    budget = eb.apply(torch)  # BEFORE the load
                except eb.EdgeBudgetError as exc:
                    print(f"FAIL: {exc}", file=sys.stderr)
                    return 1
                power = er.NvidiaSmiPowerSampler().start()
                print(f"edge budget: set_per_process_memory_fraction({eb.JETSON_BUDGET_GIB}/"
                      f"{eb.REFERENCE_GIB:.0f}) = {budget['cap_gib']} GiB of {budget['device_total_gib']} GiB "
                      f"on {device_label}; n_envs 1")
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                inner = eb.run(budget, "load", lambda: create_gr00t_sim_policy(policy_path, tag))
            except eb.DoesNotFit as exc:
                return does_not_fit(exc.record)
            except Exception as exc:  # noqa: BLE001
                print(f"EVAL_FAILED: could not load {policy_path} as {tag.name}: {type(exc).__name__}: {exc}",
                      file=sys.stderr)
                traceback.print_exc()
                return 1
            where = f"{policy_path} as {tag_name}"
        else:
            import policy_client as pc

            client = pc.PolicyClient(remote[0], remote[1], args.timeout_ms)
            print(f"waiting for tcp://{remote[0]}:{remote[1]} (up to {args.ready_timeout:.0f}s) ...", flush=True)
            try:
                waited = client.wait_ready(args.ready_timeout)
            except pc.PolicyClientError as exc:
                print(f"EVAL_FAILED: {exc}", file=sys.stderr)
                return gc.EXIT_PRECONDITION
            server_info = client.info()
            device_label = server_info.get("device_label") or "unknown"
            tag_name, tag_value = server_info.get("embodiment_tag"), server_info.get("embodiment_value")
            if args.edge_budget and not (server_info.get("edge_budget") or {}).get("enabled"):
                print("REFUSED: --edge-budget in remote-server mode needs the SERVER started with --edge-budget "
                      "(the memory cap lives in the process that holds the model)", file=sys.stderr)
                return gc.EXIT_PRECONDITION
            inner = RemoteSimPolicy(client, server_info, server_recorder)
            where = f"server tcp://{remote[0]}:{remote[1]} ({server_info.get('policy')} as {tag_name}, " \
                    f"answered after {waited:.1f}s)"
        load_s = time.perf_counter() - t0
        policy = TimedPolicy(inner, recorder)
        contract = PolicyHorizonSpec.from_policy(policy, n_action_steps=args.n_action_steps)
        print(f"policy: {where} in {load_s:.1f}s; chunk {contract.action_horizon}, "
              f"execute {contract.n_action_steps}, video delta {contract.video_delta_indices}")
        wrapper_configs = WrapperConfigs(
            multistep=MultiStepConfig(contract=contract, max_episode_steps=max_steps, terminate_on_success=True),
            video=VideoConfig(video_dir=args.video_dir, max_episode_steps=max_steps),
        )
        print(f"env: {args.task_suite}, {len(task_ids)} tasks x {args.episodes} episodes, {args.n_envs} env(s), "
              f"max {max_steps} steps, MUJOCO_GL={mujoco_gl}, seed {args.seed}")

        for task_id in task_ids:
            task = suite.get_task(task_id)
            env_name = f"libero_sim/{task.name}"
            t_task = time.perf_counter()
            policy.mark()
            try:
                _, successes, infos = run_rollout_gymnasium_policy(
                    env_name=env_name, policy=policy, wrapper_configs=wrapper_configs,
                    n_episodes=args.episodes, n_envs=args.n_envs, seed=args.seed + 1000 * task_id,
                )
            except Exception as exc:  # noqa: BLE001
                if budget is not None and eb.is_oom(exc):
                    return does_not_fit(eb.does_not_fit(budget, exc, f"rollout task {task_id}"))
                record = server_oom()
                if record is not None:
                    return does_not_fit(record)
                print(f"EVAL_FAILED: task {task_id} {env_name}: {type(exc).__name__}: {exc}", file=sys.stderr)
                traceback.print_exc()
                return 1
            successes = [bool(s) for s in successes[: args.episodes]]
            all_lengths = [int(x) for x in infos.get("episode_lengths", [])]
            policy.close_span(sum(all_lengths))
            lengths = all_lengths[: args.episodes]
            row = {
                "task_id": task_id,
                "task_name": task.name,
                "task_description": task.language,
                "n_episodes": len(successes),
                "sum_success": int(sum(successes)),
                "pc_success": 100.0 * float(np.mean(successes)) if successes else 0.0,
                "avg_episode_length": float(np.mean(lengths)) if lengths else None,
                "eval_s": round(time.perf_counter() - t_task, 1),
            }
            per_task.append(row)
            print(f"  task {task_id:2d} {row['sum_success']}/{row['n_episodes']} "
                  f"({row['pc_success']:.0f}%) {row['eval_s']:.0f}s  {task.language}")

        info_after = client.info() if client is not None else {}
    finally:
        if client is not None:
            client.close()

    n_total = sum(r["n_episodes"] for r in per_task)
    n_success = sum(r["sum_success"] for r in per_task)
    eval_s = round(time.time() - t_start, 1)
    overall = {
        "pc_success": 100.0 * n_success / n_total if n_total else 0.0,
        "n_episodes": n_total,
        "n_success": n_success,
        "n_tasks": len(per_task),
        "eval_s": eval_s,
    }
    if remote is None:
        vram = gc.vram_summary()
        power_summary = power.stop() if power is not None else None
        budget_record = eb.fits(budget)
    else:
        vram = info_after.get("vram") or server_info.get("vram") or {"measured": False}
        power_summary = info_after.get("power")
        budget_record = info_after.get("edge_budget") or eb.disabled()
    edge = er.edge_block(
        device=device_label, client=recorder.summary(),
        server=server_recorder.summary() if remote is not None else None,
        vram_peak_gib=vram.get("peak_allocated_gib") if vram.get("measured") else None,
        power=power_summary, budget=budget_record,
        note="control_hz spans the first chunk of each task to its last episode (sim stepping, rendering "
             "and inter-episode resets included)")
    info = {
        "per_task": per_task,
        "per_group": {args.task_suite: overall},
        "overall": overall,
        "policy": policy_path or server_info.get("policy"),
        "embodiment_tag": tag_name,
        "embodiment_value": tag_value,
        "task_suite": args.task_suite,
        "episodes_per_task": args.episodes,
        "n_envs": args.n_envs,
        "n_action_steps": contract.n_action_steps,
        "action_horizon": contract.action_horizon,
        "max_episode_steps": max_steps,
        "seed": args.seed,
        "mujoco_gl": mujoco_gl,
        "harness": "gr00t.eval.rollout_policy + gr00t.eval.sim.LIBERO.libero_env (upstream)"
                   + ("" if remote is None else "; policy via groot/policy_client.py -> serve_policy.py"),
        "remote": None if remote is None else {"host": remote[0], "port": remote[1],
                                               "requests_served": info_after.get("requests_served")},
        "gr00t_commit": gc.GR00T_COMMIT,
        "load_seconds": round(load_s, 1),
        "vram": vram,
        "edge": edge,
        "fits_jetson_budget": edge["fits_jetson_budget"],
        "written_at": gc.now_iso(),
    }
    path = write_info(info)
    em = edge["tracking"]["metrics"]
    print(f"\nclosed-loop result: {n_success}/{n_total} = {overall['pc_success']:.1f}% over "
          f"{len(per_task)} tasks ({args.task_suite}), {eval_s:.0f}s, "
          f"peak VRAM {vram.get('peak_allocated_gib')} GiB allocated")
    print(f"edge: device={edge['device']} latency_kind={edge['latency_kind']} "
          f"(is_edge_latency={str(edge['is_edge_latency']).lower()}) — action_latency_ms p50 "
          f"{em.get('action_latency_ms_p50')} / p99 {em.get('action_latency_ms_p99')} over "
          f"{edge['latency_chunks']} chunks, control_hz {em.get('control_hz')}, power_w {em.get('power_w')}, "
          f"fits_jetson_budget {edge['fits_jetson_budget']}")
    print(f"eval_info.json: {path}")
    print("EVAL_OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
