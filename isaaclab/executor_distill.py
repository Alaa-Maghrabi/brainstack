"""Pilot B step 2 on the GPU: DAgger distillation of the transport and tilt teachers into ONE
executor (`--mode train`), and that executor's single-primitive val score (`--mode eval`).

    isaaclab.sh -p executor_distill.py --headless --mode train
        --teacher transport=/checkpoints/....pt --teacher tilt=/checkpoints/....pt
        --out-dir /checkpoints/isaaclab/executor/distill/<label> [--num_envs 4096]
        [--iterations 10] [--chunks 14] [--train-steps 4000] [--batch-size 1024] [--seed 0]
    isaaclab.sh -p executor_distill.py --headless --mode eval --primitive transport|tilt
        --executor /checkpoints/.../executor.pt --executor-sha256 HEX --out /checkpoints/....json
        [--episodes 4096] [--seed 1000000]

TRAIN. Each teacher's sha256 must equal its row in isaaclab/README.md (D36 transport
`handwritten-v2`, D37 tilt `handwritten-v2b`) before it is loaded. ONE env (the transport
task's held-object scene = the tilt task's; `dagger_env_cfg` removes the release
termination), split train, episode seeds from the train block. The executor uses the D26
defaults (dropout null, x1, 256 x 3) at the `priv-v1` observation (56 values). Writes
`executor.pt` (`model.save_checkpoint`) and `distill.json`; prints `EXECUTOR_DISTILL_OK`.

EVAL. A fresh env of the primitive's task with its own release termination and time-out,
the val reset of `primitive_eval` (seed 1,000,000, 4096 episodes), the executor driving
through `executor_distill_lib.ExecutorPolicy`, scored by `primitive_eval.run_eval` with the
off-axis diagnostic on (per-episode `.npz` beside `--out`). The teacher is scored on the same
start states by `make isaaclab.prim.eval ... --off-axis` (same seed, same env, fresh build).
Prints `PRIMITIVE_EVAL_OK` then `EXECUTOR_EVAL_OK`.

Nothing here opens the pour or wipe scene, fuses, or rolls out a compound. Train and val only.
Everything after the env exists is in `executor_distill_lib` (offline-tested); `_train` and
`_eval` only build envs and load files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import executor_distill_lib as dl  # noqa: E402  (Kit-free)
import primitive_eval  # noqa: E402  (Kit-free)
import primitive_lab as lab  # noqa: E402
from synergy import splits  # noqa: E402

MARK_TRAIN = "EXECUTOR_DISTILL"
MARK_EVAL = "EXECUTOR_EVAL"


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    d = dl.DISTILL_DAGGER
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", required=True, choices=("train", "eval"))
    p.add_argument("--teacher", action="append", default=[], help="PRIM=PATH (train)")
    p.add_argument("--out-dir", default=None, help="train: output directory (container path)")
    p.add_argument("--num_envs", type=int, default=d["n_envs"])
    p.add_argument("--iterations", type=int, default=d["iterations"])
    p.add_argument("--chunks", type=int, default=d["chunks_per_episode"])
    p.add_argument("--train-steps", type=int, default=d["train_steps"])
    p.add_argument("--batch-size", type=int, default=d["batch_size"])
    p.add_argument("--seed", type=int, default=None, help="train: DAgger seed (0); eval: val seed")
    p.add_argument("--primitive", choices=sorted(lab.TASKS), default=None)
    p.add_argument("--executor", default=None, help="eval: executor checkpoint")
    p.add_argument("--executor-sha256", default=None)
    p.add_argument("--episodes", type=int, default=4096)
    p.add_argument("--out", default=None, help="eval: summary JSON (container path)")
    p.add_argument("--commit", default="unknown")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def _teachers(args) -> dict:
    """{primitive: (path, sha256)}, every hash checked against the README before Kit."""
    out = {}
    for spec in args.teacher:
        prim, _, path = spec.partition("=")
        if prim not in dl.TEACHER_REWARDS or not path:
            raise ValueError(f"--teacher wants transport=PATH or tilt=PATH, got {spec!r}")
        out[prim] = (path, primitive_eval.verify_checkpoint(path, dl.teacher_sha256(prim)))
    if set(out) != set(dl.TEACHER_REWARDS):
        raise ValueError(
            f"--teacher must name both {sorted(dl.TEACHER_REWARDS)}, got {sorted(out)}"
        )
    return out


def main() -> int:
    t0 = time.time()
    args = _parse()
    mark = MARK_TRAIN if args.mode == "train" else MARK_EVAL
    try:
        if args.mode == "train":
            if args.seed is None:
                args.seed = dl.DISTILL_DAGGER["seed"]
            if not args.out_dir:
                raise ValueError("--out-dir is required")
            args.teachers = _teachers(args)
            for prim, (path, sha) in args.teachers.items():
                print(
                    f"{mark}_TEACHER: {prim} {dl.TEACHER_REWARDS[prim]} {path} sha256={sha} (matches README)",
                    flush=True,
                )
            task = lab.TASKS["transport"]  # the held-object scene; the adapter sets the primitive
        else:
            if args.seed is None:
                args.seed = primitive_eval.VAL_SEED
            if args.primitive is None or not args.executor or not args.out:
                raise ValueError("eval needs --primitive, --executor and --out")
            if not args.out.endswith(".json"):
                raise ValueError("--out must end in .json")
            args.verified_sha256 = primitive_eval.verify_checkpoint(
                args.executor, args.executor_sha256 or ""
            )
            task = lab.TASKS[args.primitive]
        # train: --seed is the DAgger / env seed and the episodes come from the train block
        first = args.seed if args.mode == "eval" else splits.seed_for("train", 0)
        split = primitive_eval.check_seed(first)
    except (ValueError, OSError) as exc:
        print(f"{mark}_FAIL: {exc}", flush=True)
        return 2
    import primitive_envs  # noqa: F401  (registers the gym ids)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    agents = {p: resolve_task_config(t, "rsl_rl_cfg_entry_point")[1] for p, t in lab.TASKS.items()}
    rc = 1
    with launch_simulation(env_cfg, args):  # verdict printed INSIDE: app.close() ends the process
        try:
            if args.mode == "train":
                rc = _train(env_cfg, agents, args, t0)
            else:
                rc = _eval(env_cfg, agent_cfg, args, split, t0)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"{mark}_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _runner_policy(env, agent_cfg, path, device):
    import importlib.metadata as md

    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

    import lift_eval

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, md.version("rsl-rl-lib"))
    std_type = lift_eval.checkpoint_std_type(
        torch.load(path, map_location="cpu", weights_only=False)
    )
    if std_type is not None:
        agent_cfg.actor.distribution_cfg.std_type = std_type
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(path)
    return runner.get_inference_policy(device=device), agent_cfg.clip_actions


def _train(env_cfg, agents, args, t0) -> int:
    import gymnasium as gym
    import torch

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import executor_teacher
    import primitive_mdp
    from synergy.executor import dagger, model, track

    env_cfg = executor_teacher.dagger_env_cfg(env_cfg)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    clips = {p: a.clip_actions for p, a in agents.items()}
    if len(set(map(str, clips.values()))) != 1:
        raise RuntimeError(f"the two teachers' clip_actions differ: {clips}")
    env = RslRlVecEnvWrapper(
        gym.make(lab.TASKS["transport"], cfg=env_cfg), clip_actions=clips["transport"]
    )
    uenv = env.unwrapped
    policies = {}
    for prim, (path, _sha) in args.teachers.items():
        actor, _clip = _runner_policy(env, agents[prim], path, uenv.device)
        policies[prim] = dl.actor_policy(actor)
    port = executor_teacher.IsaacHeldObjectPort(uenv, primitive_mdp)
    dcfg = dagger.DaggerConfig(**{
        **dl.DISTILL_DAGGER, "iterations": args.iterations, "n_envs": args.num_envs,
        "chunks_per_episode": args.chunks, "train_steps": args.train_steps,
        "batch_size": args.batch_size, "seed": args.seed,
    })  # fmt: skip
    ecfg = model.ExecutorConfig(obs_dim=dl.observation.OBS_DIM)
    net, record = dl.run_distill(
        port,
        policies,
        dcfg,
        ecfg,
        clip_actions=clips["transport"],
        device=uenv.device,
        log=lambda m: print(f"{MARK_TRAIN}_LOG: {m}", flush=True),
    )
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir, "executor.pt")
    teachers = {
        p: {"path": path, "sha256": sha, "reward": dl.TEACHER_REWARDS[p]}
        for p, (path, sha) in args.teachers.items()
    }
    meta = {
        "split": dl.DISTILL_SPLIT,
        "seed": args.seed,
        "git_commit": args.commit,
        "teachers": teachers,
        "obs_version": record["obs_version"],
        "device": "rtx5090",
    }
    model.save_checkpoint(ckpt, net.to("cpu"), meta=meta)
    sha = primitive_eval.file_sha256(ckpt)
    report = dl.size_report(net)
    record.update({
        "task": lab.TASKS["transport"], "env_seed": args.seed, "num_envs": args.num_envs,
        "git_commit": args.commit, "teachers": teachers, "checkpoint": ckpt,
        "checkpoint_sha256": sha, "size": report,
        "params": track.run_params(ecfg, dcfg, report=report["alone"]),
        "device": str(uenv.device), "torch": torch.__version__, "wall_s": round(time.time() - t0, 1),
    })  # fmt: skip
    out = os.path.join(args.out_dir, "distill.json")
    with open(out, "w") as f:
        f.write(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    print(model.format_report(report["alone"]), flush=True)
    print(f"{MARK_TRAIN}_CKPT: {ckpt} sha256={sha}", flush=True)
    print(f"{MARK_TRAIN}_OK: {record['rows'][-1]} rows, {len(record['rows'])} iterations, "
          f"loss {record['losses'][-1]:.5f}, {record['dagger_s']} s -> {out}", flush=True)  # fmt: skip
    env.close()
    return 0


def _eval(env_cfg, agent_cfg, args, split, t0) -> int:
    import gymnasium as gym
    import torch

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import executor_teacher
    import primitive_mdp
    from synergy.executor import model

    env_cfg.scene.num_envs = args.episodes
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    clip = agent_cfg.clip_actions
    env = RslRlVecEnvWrapper(gym.make(lab.TASKS[args.primitive], cfg=env_cfg), clip_actions=clip)
    uenv = env.unwrapped
    net, ckpt = model.load_checkpoint(args.executor)
    net = net.to(uenv.device).eval()
    port = executor_teacher.IsaacHeldObjectPort(uenv, primitive_mdp)
    term = uenv.command_manager.get_term(primitive_eval.COMMAND_NAME)
    policy = dl.ExecutorPolicy(net, port, term, args.primitive, clip_actions=clip, seed=args.seed)
    teacher_reward = dl.TEACHER_REWARDS[args.primitive]
    ns = types.SimpleNamespace(
        task=lab.TASKS[args.primitive], checkpoint=args.executor, seed=args.seed,
        reward=f"executor:{teacher_reward}", commit=args.commit, out=args.out, off_axis=True,
        hold_still=False, verified_sha256=args.verified_sha256,
    )  # fmt: skip
    rc = primitive_eval.run_eval(
        env,
        uenv,
        policy,
        ns,
        split,
        args.primitive,
        primitive_mdp.sim_state,
        clip_actions=clip,
        t0=t0,
    )
    with open(args.out) as f:
        summary = json.load(f)
    summary["executor"] = {
        "policy_stats": policy.stats,
        "execute_steps": policy.run,
        "euler_steps": net.cfg.euler_steps,
        "meta": ckpt.get("meta", {}),
        "torch": torch.__version__,
    }
    with open(args.out, "w") as f:
        f.write(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    print(f"{MARK_EVAL}_OK: {args.primitive} {summary['successes']}/{summary['episodes']} "
          f"chunks={policy.stats['chunks']} -> {args.out}", flush=True)  # fmt: skip
    env.close()
    return rc


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"EXECUTOR_DISTILL_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
