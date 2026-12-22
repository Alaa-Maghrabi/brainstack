"""Val score of ONE primitive alone on the held stamp (D49(b)): a PPO teacher or an executor.

    isaaclab.sh -p stamp_prim_eval.py --headless --primitive press|tilt --out /checkpoints/<x>.json
        (--checkpoint /checkpoints/<y>.pt | --executor /checkpoints/<z>.pt) --sha256 HEX | --scripted
        [--reward LABEL] [--episodes 4096] [--seed 1000000] [--commit SHA]

Env i = the episode of seed `seed + i`, after the clean reset of D47(c); rollout and scorer are
`primitive_eval`'s (the last step before the time-out, an episode that ended early fails). The
file's sha256 is checked before it is loaded. Writes the summary and, beside it, one row per
episode (`.npz`); prints `STAMP_PRIM_EVAL_SUMMARY`, then `STAMP_PRIM_EVAL_OK` when it RAN. For a
teacher the summary carries the gate's verdict (`stamp_prim_lab.gate`); an executor has no limit.
`--scripted` (press only, D55): T7's scripted press law as the candidate teacher, same gate.
Train and val seeds only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import primitive_eval  # noqa: E402  (Kit-free)
import stamp_lab  # noqa: E402
import stamp_prim_lab as plab  # noqa: E402

MARK = "STAMP_PRIM_EVAL"


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--primitive", required=True, choices=plab.PRIMITIVES)
    p.add_argument("--checkpoint", default=None, help="an rsl_rl teacher")
    p.add_argument("--executor", default=None, help="a distilled executor")
    p.add_argument("--scripted", action="store_true", help="the scripted press law (D55)")
    p.add_argument("--sha256", default=None)
    p.add_argument("--reward", default="unknown", help="label of what trained it")
    p.add_argument("--episodes", type=int, default=plab.GATE_EPISODES)
    p.add_argument("--seed", type=int, default=primitive_eval.VAL_SEED)
    p.add_argument("--out", required=True)
    p.add_argument("--commit", default="unknown")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    args = _parse()
    try:
        if bool(args.checkpoint) + bool(args.executor) + bool(args.scripted) != 1:
            raise ValueError("exactly one of --checkpoint, --executor and --scripted")
        if args.scripted and args.primitive != "press":
            raise ValueError("--scripted is the press law: --primitive press")
        split = stamp_lab.check_seed(args.seed)
        if stamp_lab.check_seed(args.seed + args.episodes - 1) != split:
            raise ValueError("the episodes leave the split's seed block")
        if not args.out.endswith(".json"):
            raise ValueError("--out must end in .json")
        if args.scripted:
            import stamp_press_script

            args.reward, args.sha256 = stamp_press_script.LABEL, None
        else:
            primitive_eval.verify_checkpoint(args.checkpoint or args.executor, args.sha256)
    except (ValueError, OSError) as exc:
        print(f"{MARK}_FAIL: {exc}", flush=True)
        return 2
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    import stamp_prim_env

    env_cfg, agent_cfg = resolve_task_config(plab.TASKS[args.primitive], "rsl_rl_cfg_entry_point")
    env_cfg = stamp_prim_env.score_cfg(env_cfg, args.seed, args.episodes)
    rc = 1
    with launch_simulation(env_cfg, args):  # verdict printed INSIDE: app.close() ends the process
        try:
            rc = _run(env_cfg, agent_cfg, args, split)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"{MARK}_FAIL: {type(exc).__name__}: {exc}", flush=True)
        sys.stdout.flush()
    return rc


def _run(env_cfg, agent_cfg, args, split: str) -> int:
    import gymnasium as gym
    import torch

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import executor_distill
    import stamp_mdp
    import stamp_prim_mdp as pmdp

    t0 = time.time()
    if args.device is not None:
        env_cfg.sim.device = args.device
    env = RslRlVecEnvWrapper(
        gym.make(plab.TASKS[args.primitive], cfg=env_cfg), clip_actions=agent_cfg.clip_actions
    )
    uenv = env.unwrapped
    term = pmdp.term_of(uenv)
    extra = {}
    if args.scripted:
        policy = pmdp.ScriptedPress(uenv)
    elif args.checkpoint:
        policy, _ = executor_distill._runner_policy(env, agent_cfg, args.checkpoint, uenv.device)
    else:
        import stamp_exec_lib
        from synergy.executor import model

        net, ckpt = model.load_checkpoint(args.executor)
        net = net.to(uenv.device).eval()
        policy = stamp_exec_lib.ChunkPolicy(
            net,
            args.primitive,
            lambda: pmdp.shared_observation(uenv),
            term.theta,
            clip_actions=agent_cfg.clip_actions,
            seed=args.seed,
        )
        extra = {"null_target": net.cfg.null_target, "meta": ckpt.get("meta", {})}
    last = {}

    with torch.inference_mode():
        stamp_mdp.clean_reset(uenv)  # D47(c); env i is seed + i again after it
        seeds, surface = uenv.stamp_seed.clone(), uenv.stamp_surface.clone()
        want = torch.arange(args.seed, args.seed + args.episodes, device=uenv.device)
        if not torch.equal(seeds, want):
            raise RuntimeError("the envs do not hold the episodes of the asked seeds")
        ref_pos, ref_quat = term.ref_obj_pos_w.clone(), term.ref_obj_quat_w.clone()
        axis = term.tilt_cmd[:, :2].clone()
        gap = pmdp.foot_w(uenv)[:, 2] - stamp_mdp.params_of(uenv).surface_top
        start_gap = [float(x) for x in gap[surface].aminmax()] if bool(surface.any()) else None
        obs = env.get_observations()
        policy.reset(torch.ones(args.episodes, dtype=torch.bool, device=uenv.device))

        def step():
            nonlocal obs
            obs, _, dones, _ = env.step(policy(obs))
            policy.reset(dones)
            return dones

        def observer(state, early):
            now = plab.final_columns(state, ref_pos, ref_quat, axis)
            for k, v in now.items():
                old = last.get(k)
                last[k] = v.clone() if old is None else torch.where(early, old, v)

        result = primitive_eval.rollout(uenv, args.primitive, step, pmdp.prim_state, observer)
    summary = primitive_eval.summarise(args.primitive, result)
    cols = {k: v.detach().cpu().numpy() for k, v in {**result, **last}.items() if hasattr(v, "cpu")}
    cols.update(seed=seeds.cpu().numpy(), surface=surface.cpu().numpy())
    summary.update(plab.summary_columns(cols))
    summary.update(
        task=plab.TASKS[args.primitive],
        split=split,
        seed=args.seed,
        kind="scripted" if args.scripted else "teacher" if args.checkpoint else "executor",
        checkpoint=args.checkpoint or args.executor or args.reward,
        checkpoint_sha256=args.sha256,
        reward=args.reward,
        git_commit=args.commit,
        prereg=primitive_eval.PREREG,
        coactive_rows=term.coactive,
        parameter_rows=term.rows,
        surface_start_gap_m=start_gap,
        device=str(uenv.device),
        eval_s=round(time.time() - t0, 1),
        **extra,
    )
    if not args.executor:
        summary["gate"] = plab.gate(summary["successes"], summary["episodes"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    per_episode = args.out[: -len(".json")] + ".npz"
    summary["per_episode_file"] = per_episode
    summary["per_episode_sha256"] = primitive_eval.save_per_episode(per_episode, cols)
    with open(args.out, "w") as f:
        f.write(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    print(f"{MARK}_SUMMARY: {json.dumps(summary, sort_keys=True, default=str)}", flush=True)
    lo, hi = summary["wilson95"]
    verdict = (
        f", gate {'PASS' if summary['gate']['passed'] else 'MISS'}" if not args.executor else ""
    )
    print(
        f"{MARK}_OK: {args.primitive} {summary['successes']}/{summary['episodes']} (Wilson 95% "
        f"[{lo:.4f}, {hi:.4f}]), {split}, {summary['kind']} {args.reward}{verdict}",
        flush=True,
    )
    env.close()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"{MARK}_FAIL: {type(exc).__name__}: {exc}", flush=True)
        code = 1
    sys.stdout.flush()
    os._exit(code)
