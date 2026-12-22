"""Pilot A push teacher by DAgger from the scripted push (DECISIONS.md D56; Kit, GPU).

    isaaclab.sh -p push_distill.py --mode expert --seed S --out /checkpoints/<x>.json --headless
        the scripted expert alone, one episode per env, scored like a teacher
    isaaclab.sh -p push_distill.py --mode train --dir /checkpoints/<dir> --headless
        DAgger on train seeds (schedule = push_distill_lib.SCHEDULE): model_<i>.pt per
        iteration + distill.json
    isaaclab.sh -p push_distill.py --mode select --dir /checkpoints/<dir> --headless
        every model_<i>.pt on the val SELECTION block (seed 1,500,000), the same episodes for
        each; select.json names the kept one (push_distill_lib.choose)

The gate run is `primitive_eval.py` on the kept checkpoint (val seed 1,000,000, a fresh env),
not this script. Logic lives in `push_distill_lib.py`; this file only builds Kit objects.
Markers: PUSH_DISTILL_OK / PUSH_DISTILL_FAIL.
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

import primitive_eval as pe  # noqa: E402
import push_distill_lib as lib  # noqa: E402

MODES = ("expert", "train", "select")


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--dir", default=None, help="train / select: the run's folder")
    p.add_argument("--out", default=None, help="expert: the summary JSON")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--episodes", type=int, default=lib.EPISODES)
    p.add_argument("--iterations", type=int, default=lib.ITERATIONS)
    p.add_argument("--num_envs", type=int, default=lib.NUM_ENVS)
    p.add_argument("--fit-steps", type=int, default=lib.FIT_STEPS)
    p.add_argument("--commit", default="unknown")
    p.add_argument(
        "--reseed",
        action="store_true",
        help="expert: reset once more with the seed before the episode, as D51's trace did; "
        "without it the episodes are those of primitive_eval.py at the same seed",
    )
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def check_args(args) -> str | None:
    try:
        if args.mode == "train":
            for i in range(args.iterations):
                lib.check_split(i, "train")
            lib.check_split(lib.ENV_SEED, "train")
        elif args.mode == "select":
            args.seed = lib.SELECT_SEED if args.seed is None else args.seed
            lib.check_split(args.seed, "val")
        else:
            if args.seed is None:
                return "--mode expert needs --seed"
            pe.check_seed(args.seed)
    except ValueError as exc:
        return str(exc)
    if args.mode == "expert" and not args.out:
        return "--mode expert needs --out"
    if args.mode != "expert" and not args.dir:
        return f"--mode {args.mode} needs --dir"
    return None


def main() -> int:
    args = _parse()
    problem = check_args(args)
    if problem:
        print(f"PUSH_DISTILL_FAIL: {problem}", flush=True)
        return 2
    import primitive_envs  # noqa: F401  (registers the gym ids)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    env_cfg, agent_cfg = resolve_task_config(lib.TASK, "rsl_rl_cfg_entry_point")
    rc = 1
    with launch_simulation(env_cfg, args):  # verdict printed INSIDE: Kit's close ends the process
        try:
            rc = _run(env_cfg, agent_cfg, args)
            if rc == 0:
                print("PUSH_DISTILL_OK", flush=True)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"PUSH_DISTILL_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _eval_args(args, seed, out, checkpoint=None, reward=lib.LABEL, sha=None):
    return types.SimpleNamespace(
        task=lib.TASK, checkpoint=checkpoint, seed=seed, reward=reward, commit=args.commit,
        out=out, off_axis=False, hold_still=False, verified_sha256=sha,
    )  # fmt: skip


def _run(env_cfg, agent_cfg, args) -> int:
    import importlib.metadata as md

    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    import primitive_mdp as pm

    t0 = time.time()
    train = args.mode == "train"
    env_cfg.scene.num_envs = args.num_envs if train else args.episodes
    env_cfg.seed = lib.ENV_SEED if train else args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, md.version("rsl-rl-lib"))
    agent_cfg.seed = env_cfg.seed
    env = RslRlVecEnvWrapper(gym.make(lib.TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    uenv = env.unwrapped
    expert = lib.ScriptedPushPolicy(uenv, pm.sim_state, pm.lead_compensated_delta)

    if args.mode == "expert":
        split = pe.check_seed(args.seed)
        if args.reseed:
            uenv.reset(seed=args.seed)
        expert.reset()
        rc = pe.run_eval(
            env, uenv, expert, _eval_args(args, args.seed, args.out, reward=lib.EXPERT_LABEL),
            split, lib.PRIMITIVE, pm.sim_state, clip_actions=agent_cfg.clip_actions, t0=t0,
        )  # fmt: skip
        env.close()
        return rc

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    actor = runner.alg.actor
    folder = Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)

    if args.mode == "select":
        scores, files = {}, {}
        found = sorted(folder.glob("model_*.pt"), key=lambda f: int(f.stem.split("_")[1]))
        if not found:
            raise FileNotFoundError(f"no model_*.pt in {folder}")
        for f in found:
            i = int(f.stem.split("_")[1])
            sha = pe.file_sha256(f)
            runner.load(str(f))
            policy = runner.get_inference_policy(device=uenv.device)
            uenv.reset(seed=args.seed)
            out = folder / f"select_model_{i}_seed{args.seed}_n{args.episodes}.json"
            pe.run_eval(
                env, uenv, policy, _eval_args(args, args.seed, str(out), str(f), sha=sha),
                "val", lib.PRIMITIVE, pm.sim_state, clip_actions=agent_cfg.clip_actions,
            )  # fmt: skip
            scores[i] = json.loads(out.read_text())["successes"]
            files[i] = {"checkpoint": str(f), "sha256": sha, "successes": scores[i]}
        kept = lib.choose(scores)
        record = {
            "seed": args.seed, "split": "val", "episodes": args.episodes,
            "git_commit": args.commit, "scores": files, "kept_iteration": kept,
            "kept": files[kept], "rule": "most successes, the later iteration on a tie",
            "select_s": round(time.time() - t0, 1),
        }  # fmt: skip
        (folder / "select.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print("PUSH_DISTILL_SELECT: " + json.dumps(record, sort_keys=True), flush=True)
        env.close()
        return 0

    # ---- train: DAgger on train seeds
    steps = int(uenv.max_episode_length) - 1  # the last step would time out and auto-reset
    groups = list(actor.obs_groups)

    def flat(obs):
        return torch.cat([obs[g] for g in groups], dim=-1)

    def mean_of(x):
        return actor.distribution.deterministic_output(actor.mlp(actor.obs_normalizer(x)))

    with torch.no_grad():
        first = env.get_observations()
        if not torch.allclose(mean_of(flat(first)), actor(first), atol=1e-6):
            raise RuntimeError("the fitted function is not the actor's deterministic output")
    obs_dim = flat(first).shape[-1]
    agg = lib.Aggregate(args.iterations * steps * uenv.num_envs, obs_dim, uenv.device)
    gen = torch.Generator(device=uenv.device).manual_seed(lib.ENV_SEED)
    term = uenv.command_manager.get_term(lib.COMMAND)
    last = {}

    def step(action):
        dones = env.step(action)[2].bool()
        last["early"] |= dones
        return dones

    def collect_one(i):
        with torch.no_grad():

            def reset():
                uenv.reset(seed=i)
                last["early"] = torch.zeros(uenv.num_envs, dtype=torch.bool, device=uenv.device)
                last["params"] = term.command.clone()
                last["ref"] = term.ref_obj_pos_w.clone()

            rec = lib.collect(
                i, reset, lambda: flat(env.get_observations()), step, expert,
                mean_of, agg, steps, gen,
            )  # fmt: skip
            ok = pe.push_success(pm.sim_state(uenv), last["params"], last["ref"]) & ~last["early"]
            rec["rollout_successes"] = int(ok.sum())  # the MIXED policy, train seed: a diagnostic
            rec["rollout_early"] = int(last["early"].sum())
        return rec

    def fit_one(i):
        return lib.fit(mean_of, actor.mlp.parameters(), agg, steps=args.fit_steps, generator=gen)

    def save(i):
        saved = runner.alg.save()
        saved["iter"], saved["infos"] = i, None
        path = folder / f"model_{i}.pt"
        torch.save(saved, path)
        return {"checkpoint": str(path), "sha256": pe.file_sha256(path), "aggregate_rows": agg.n}

    records = lib.run_dagger(collect_one, fit_one, save, iterations=args.iterations)
    schedule = {**lib.SCHEDULE, "iterations": args.iterations, "num_envs": uenv.num_envs,
                "fit_steps": args.fit_steps}  # fmt: skip
    record = {
        "task": lib.TASK, "label": lib.LABEL, "expert": lib.EXPERT_LABEL, "split": "train",
        "episode_seeds": list(range(args.iterations)), "schedule": schedule,
        "default_schedule": schedule == lib.SCHEDULE, "steps_per_episode": steps,
        "obs_dim": obs_dim, "actor": str(actor.mlp), "git_commit": args.commit,
        "iterations": records, "train_s": round(time.time() - t0, 1),
    }  # fmt: skip
    (folder / "distill.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print("PUSH_DISTILL_TRAIN: " + json.dumps(record, sort_keys=True), flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"PUSH_DISTILL_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
