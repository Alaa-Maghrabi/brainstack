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

Usage (inside brainstack-groot, NFS mounted):
    python eval_libero.py --policy /checkpoints/groot/finetune/<run>/checkpoint-200
                          [--task-suite libero_spatial] [--episodes 5] [--n-envs 1]
                          [--n-action-steps 8] [--max-episode-steps 300] [--output DIR]
                          [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import groot_common as gc  # noqa: E402

DEFAULT_OUTPUT_ROOT = os.environ.get("GROOT_EVAL_OUTPUT_ROOT", "/checkpoints/groot/eval")
LIBERO_ASSETS = os.environ.get("LIBERO_ASSETS", "/models/libero-assets")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
# OpenVLA's per-suite budgets (its LIBERO eval), the de-facto numbers everyone
# compares against; upstream GR00T's CLI default is 720 for a libero_10 task.
DEFAULT_MAX_STEPS = {"libero_spatial": 300, "libero_object": 300, "libero_goal": 300,
                     "libero_10": 520, "libero_90": 400}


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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="checkpoint dir (checkpoint-N or the run root)")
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
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.time()

    gc.backbone_preflight(args.backbone)
    if not os.path.isfile(os.path.join(args.policy, "config.json")):
        print(f"policy {args.policy} has no config.json — point --policy at a checkpoint-N dir "
              "written by finetune_libero.py", file=sys.stderr)
        return gc.EXIT_PRECONDITION
    if not os.path.isdir(LIBERO_ASSETS):
        print(f"LIBERO assets missing at {LIBERO_ASSETS} — run `make models.pull NAME=libero-assets`",
              file=sys.stderr)
        return gc.EXIT_PRECONDITION
    max_steps = args.max_episode_steps or DEFAULT_MAX_STEPS[args.task_suite]
    output = args.output or default_output_dir(args.policy)
    if args.output is None and not args.overwrite and os.path.isfile(os.path.join(output, "eval_info.json")):
        print(f"REFUSED: default output dir {output} already contains eval_info.json — "
              "a previous eval of this checkpoint is there.", file=sys.stderr)
        print("  Re-run with --overwrite to replace it, or --output <dir> to write elsewhere.",
              file=sys.stderr)
        return gc.EXIT_PRECONDITION
    mujoco_gl = os.environ.get("MUJOCO_GL", "egl")

    import numpy as np
    import torch

    if args.require_device == "cuda" and not torch.cuda.is_available():
        print("FAIL: --require-device cuda but no CUDA device is visible", file=sys.stderr)
        return 1
    policy_path = os.path.abspath(args.policy)
    alias = gc.alias_backbone(args.backbone)
    print(f"backbone: {gc.BACKBONE_HUB_ID} -> {alias} -> {args.backbone} (hub offline)")

    import gymnasium as gym

    gym.logger.min_level = 40  # register_libero_envs() re-registers per env; silence the overwrite warnings
    from libero.libero import benchmark

    from gr00t.data.embodiment_tags import EmbodimentTag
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
    tag = EmbodimentTag.resolve(args.embodiment)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        policy = create_gr00t_sim_policy(policy_path, tag)
    except Exception as exc:  # noqa: BLE001
        print(f"EVAL_FAILED: could not load {policy_path} as {tag.name}: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        traceback.print_exc()
        return 1
    load_s = time.perf_counter() - t0
    contract = PolicyHorizonSpec.from_policy(policy, n_action_steps=args.n_action_steps)
    print(f"policy: {policy_path} as {tag.name} in {load_s:.1f}s; chunk {contract.action_horizon}, "
          f"execute {contract.n_action_steps}, video delta {contract.video_delta_indices}")
    wrapper_configs = WrapperConfigs(
        multistep=MultiStepConfig(contract=contract, max_episode_steps=max_steps, terminate_on_success=True),
        video=VideoConfig(video_dir=args.video_dir, max_episode_steps=max_steps),
    )
    print(f"env: {args.task_suite}, {len(task_ids)} tasks x {args.episodes} episodes, {args.n_envs} env(s), "
          f"max {max_steps} steps, MUJOCO_GL={mujoco_gl}, seed {args.seed}")

    per_task = []
    for task_id in task_ids:
        task = suite.get_task(task_id)
        env_name = f"libero_sim/{task.name}"
        t_task = time.perf_counter()
        try:
            _, successes, infos = run_rollout_gymnasium_policy(
                env_name=env_name, policy=policy, wrapper_configs=wrapper_configs,
                n_episodes=args.episodes, n_envs=args.n_envs, seed=args.seed + 1000 * task_id,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"EVAL_FAILED: task {task_id} {env_name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc()
            return 1
        successes = [bool(s) for s in successes[: args.episodes]]
        lengths = [int(x) for x in infos.get("episode_lengths", [])][: args.episodes]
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
    vram = gc.vram_summary()
    info = {
        "per_task": per_task,
        "per_group": {args.task_suite: overall},
        "overall": overall,
        "policy": policy_path,
        "embodiment_tag": tag.name,
        "embodiment_value": tag.value,
        "task_suite": args.task_suite,
        "episodes_per_task": args.episodes,
        "n_envs": args.n_envs,
        "n_action_steps": contract.n_action_steps,
        "action_horizon": contract.action_horizon,
        "max_episode_steps": max_steps,
        "seed": args.seed,
        "mujoco_gl": mujoco_gl,
        "harness": "gr00t.eval.rollout_policy + gr00t.eval.sim.LIBERO.libero_env (upstream)",
        "gr00t_commit": gc.GR00T_COMMIT,
        "load_seconds": round(load_s, 1),
        "vram": vram,
        "written_at": gc.now_iso(),
    }
    os.makedirs(output, exist_ok=True)
    path = os.path.join(output, "eval_info.json")
    with open(path, "w") as fh:
        json.dump(info, fh, indent=2)
        fh.write("\n")
    print(f"\nclosed-loop result: {n_success}/{n_total} = {overall['pc_success']:.1f}% over "
          f"{len(per_task)} tasks ({args.task_suite}), {eval_s:.0f}s, "
          f"peak VRAM {vram.get('peak_allocated_gib')} GiB allocated")
    print(f"eval_info.json: {path}")
    print("EVAL_OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
