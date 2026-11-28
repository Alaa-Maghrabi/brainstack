"""Vectorised transport / tilt post-conditions + the val scorer for the Synergy primitive envs.

    isaaclab.sh -p primitive_eval.py --headless --task Isaac-Synergy-Transport-Franka-v0
                --checkpoint /checkpoints/.../model_1499.pt [--episodes 4096] [--seed 1000000]
                [--reward handwritten] [--commit SHA] [--out /checkpoints/....json]

THE SCORER (importable without Kit, numpy OR torch arrays, one env per row). It is
``synergy/primitives.py``'s ``held`` / ``Transport`` / ``Tilt`` written for a batch, with
the SAME constants (imported from there, never retyped):

  held       gripper commanded closed, finger opening in [5 mm, object width + 5 mm],
             object centre <= 5 cm from the TCP                              (DECISIONS D9)
  transport  held AND |object - target| <= 3 cm (3-D)                        (PLAN.md 4.3 #5)
  tilt       held AND |tilt - angle| <= 10 deg, tilt = the object's rotation since the
             primitive became active (the episode start), projected on the horizontal axis
                                                                              (PLAN.md 4.3 #10)

``test_primitive_envs_offline.py`` checks it state by state against the reference checkers.

THE PROTOCOL (``rollout`` + ``score``, the one of ``lift_eval.py``): one episode per env, one
seeded reset, parameters frozen at the reset, the verdict read on the LAST step before the
time-out. An env that ended early (object released, auto-reset) is a failure: its final state
belongs to another episode. Seeds: only the ``train`` and ``val`` blocks of
``synergy/splits.py`` are accepted (``check_seed``); model selection uses val, seed block
1,000,000. A test-split seed is refused before Kit boots (PLAN.md 3 rule 4).

Prints ``PRIMITIVE_EVAL_SUMMARY: {json}``, ``PRIMITIVE_EVAL_TRACKING: {json}`` (tags + metrics
for a tracked run: git commit, split, seed, prereg=none, reward) and ``PRIMITIVE_EVAL_OK`` when
the evaluation RAN (the score is the result, not a pass/fail).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):  # isaaclab/ siblings, and the tree root for `synergy`
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from synergy import primitives, splits, stats  # noqa: E402  (pure numpy)

PRIMITIVES = ("transport", "tilt")
TASKS = {
    "transport": "Isaac-Synergy-Transport-Franka-v0",
    "tilt": "Isaac-Synergy-Tilt-Franka-v0",
}
COMMAND_NAME = "primitive"  # the env's command term (primitive_envs.py)
ALLOWED_SPLITS = ("train", "val")  # never a test split; calib is for conformal calibration only
VAL_SEED = splits.seed_for("val", 0)  # 1,000,000
PREREG = "none"  # PREREGISTRATION.md is a draft (DECISIONS D7, D17)

STATE_KEYS = ("ee_pos", "gripper_width", "gripper_closed", "obj_pos", "obj_quat", "object_width")


# --------------------------------------------------------------------------- #
# numpy / torch backend: the same formulas run on fake arrays and on sim tensors.
# --------------------------------------------------------------------------- #
def _is_torch(x) -> bool:
    return type(x).__module__.split(".")[0] == "torch"


def _norm(x):
    return (x * x).sum(-1) ** 0.5


def _atan2(y, x):
    if _is_torch(y):
        import torch

        return torch.atan2(y, x)
    import numpy as np

    return np.arctan2(y, x)


def _where(c, a, b):
    if _is_torch(c):
        import torch

        return torch.where(c, a, b)
    import numpy as np

    return np.where(c, a, b)


def _stack(xs):
    if _is_torch(xs[0]):
        import torch

        return torch.stack(xs, -1)
    import numpy as np

    return np.stack(xs, -1)


def _quat_mul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return _stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _quat_conj(q):
    return _stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]])


def rotvec_from_quat(q):
    """(N, 4) x, y, z, w -> (N, 3) rotation vectors of the SHORTEST rotation
    (``primitives.rotvec_from_quat`` for a batch)."""
    q = q / _norm(q)[..., None]
    q = _where((q[..., 3] < 0)[..., None], -q, q)
    v = q[..., :3]
    s = _norm(v)
    angle = 2 * _atan2(s, q[..., 3])
    small = s < 1e-12
    scale = _where(small, s * 0, angle / _where(small, s * 0 + 1, s))
    return v * scale[..., None]


# --------------------------------------------------------------------------- #
# Post-conditions, one row per env. Positions in ONE common frame (the env uses the
# world frame for all of them), metres; quaternions (x, y, z, w); angles in radians.
# --------------------------------------------------------------------------- #
def held(state: dict):
    """``primitives.held`` per row. ``state`` keys: STATE_KEYS."""
    dist = _norm(state["obj_pos"] - state["ee_pos"])
    width = state["gripper_width"]
    return (
        state["gripper_closed"]
        & (width >= primitives.MIN_GRASP_WIDTH)
        & (width <= state["object_width"] + primitives.GRASP_WIDTH_SLACK)
        & (dist <= primitives.HELD_TOL)
    )


def transport_error(state: dict, target):
    """|object - target| (m), 3-D."""
    return _norm(state["obj_pos"] - target)


def tilt_rotvec(state: dict, ref_quat):
    """The object's rotation since the reference orientation, as a rotation vector."""
    return rotvec_from_quat(_quat_mul(state["obj_quat"], _quat_conj(ref_quat)))


def tilt_angle(state: dict, ref_quat, axis_xy):
    """That rotation projected on the horizontal axis ``(axis_x, axis_y, 0)`` (rad)."""
    rv = tilt_rotvec(state, ref_quat)
    return rv[..., 0] * axis_xy[..., 0] + rv[..., 1] * axis_xy[..., 1]


def tilt_error(state: dict, ref_quat, axis_xy, angle):
    err = tilt_angle(state, ref_quat, axis_xy) - angle
    return _where(err < 0, -err, err)


def transport_success(state: dict, target):
    return held(state) & (transport_error(state, target) <= primitives.TOL["transport_pos"])


def tilt_success(state: dict, ref_quat, axis_xy, angle):
    return held(state) & (
        tilt_error(state, ref_quat, axis_xy, angle)
        <= math.radians(primitives.TOL["tilt_angle_deg"])
    )


def error(primitive: str, state: dict, params, ref_quat=None):
    """The primitive's diagnostic error per env: metres (transport) or radians (tilt).
    ``params``: (N, 3) target xyz, or (N, 3) ``axis_x, axis_y, angle``."""
    if primitive == "transport":
        return transport_error(state, params)
    if primitive == "tilt":
        return tilt_error(state, ref_quat, params[..., :2], params[..., 2])
    raise KeyError(f"no vectorised post-condition for {primitive!r}; one of {PRIMITIVES}")


def tolerance(primitive: str) -> float:
    """The post-condition tolerance in ``error``'s unit."""
    if primitive == "transport":
        return float(primitives.TOL["transport_pos"])
    if primitive == "tilt":
        return math.radians(primitives.TOL["tilt_angle_deg"])
    raise KeyError(f"no vectorised post-condition for {primitive!r}; one of {PRIMITIVES}")


def success(primitive: str, state: dict, params, ref_quat=None):
    """Post-condition per env, NOW (no memory): held AND error <= tolerance."""
    return held(state) & (error(primitive, state, params, ref_quat) <= tolerance(primitive))


# --------------------------------------------------------------------------- #
# Protocol: seeds, aggregate, rollout.
# --------------------------------------------------------------------------- #
def check_seed(seed: int) -> str:
    """The split a seed belongs to; raises unless it is ``train`` or ``val``."""
    split = splits.split_of(int(seed))
    if split not in ALLOWED_SPLITS:
        raise splits.SplitLeakError(
            f"seed {seed} belongs to {split!r}: the primitive envs are scored on {ALLOWED_SPLITS} only "
            "(PLAN.md 3 rule 4; val = seed block 1,000,000)"
        )
    return split


def _median(values: list[float]) -> float:
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def score(
    primitive: str, success_final, held_final, error_final, early_done, ever_success=None
) -> dict:
    """Aggregate of one batch of episodes. All inputs are (N,) sequences read on the last
    step before the time-out. An env that ended early is a failure whatever its (new
    episode's) final state says."""
    ok = [bool(s) and not bool(e) for s, e in zip(success_final, early_done, strict=True)]
    n = len(ok)
    if n == 0:
        raise ValueError("no episodes")
    k = sum(ok)
    lo, hi = stats.wilson_ci(k, n)
    full = [i for i in range(n) if not bool(early_done[i])]
    errs = [float(error_final[i]) for i in full]
    out = {
        "primitive": primitive,
        "episodes": n,
        "successes": k,
        "success_rate": k / n,
        "wilson95": [lo, hi],
        "early_done": n - len(full),
        "held_final": sum(bool(held_final[i]) for i in full),
        "error_median": _median(errs) if errs else None,
        "error_unit": "m" if primitive == "transport" else "rad",
        "tolerance": tolerance(primitive),
        "held_tol": primitives.HELD_TOL,
    }
    if ever_success is not None:
        out["ever_success"] = sum(bool(v) for v in ever_success)
    return out


def rollout(uenv, primitive: str, step, sim_state) -> dict:
    """One episode per env from the CURRENT reset, to the last step before the time-out.

    ``step()`` advances every env by one control step with the caller's policy and returns
    the (N,) done flags; ``sim_state(uenv)`` returns the STATE_KEYS tensors
    (``primitive_mdp.sim_state``). The parameters and the tilt reference are frozen here,
    at the reset. Returns torch tensors: success, held, error, early, ever (N,), params (N, 3).
    Call under ``torch.inference_mode()`` after training (rsl_rl leaves inference tensors).
    """
    import torch

    term = uenv.command_manager.get_term(COMMAND_NAME)
    if int(uenv.episode_length_buf.max()) != 0:
        raise RuntimeError("episode counters not at 0: call rollout() right after a reset")
    params0 = term.command.clone()
    target0 = term.target_w.clone() if primitive == "transport" else None
    ref_quat0 = term.ref_obj_quat_w.clone()
    horizon = int(uenv.max_episode_length)
    n = uenv.num_envs
    early = torch.zeros(n, dtype=torch.bool, device=uenv.device)
    ever = torch.zeros(n, dtype=torch.bool, device=uenv.device)
    p0 = target0 if primitive == "transport" else params0

    # horizon - 1 steps: the horizon-th step times out and auto-resets, which would
    # overwrite the state that is scored.
    for _ in range(horizon - 1):
        early |= step().bool()
        ever |= success(primitive, sim_state(uenv), p0, ref_quat0) & ~early
    state = sim_state(uenv)
    keep = ~early
    if bool(keep.any()) and not torch.allclose(term.command[keep], params0[keep]):
        raise RuntimeError(
            "the primitive parameters were resampled mid-episode in an env that did "
            "not end early; the post-condition is ill-defined"
        )
    return {
        "success": success(primitive, state, p0, ref_quat0) & keep,
        "held": held(state) & keep,
        "error": error(primitive, state, p0, ref_quat0),
        "early": early,
        "ever": ever,
        "params": params0,
        "horizon": horizon,
    }


def summarise(primitive: str, result: dict) -> dict:
    """``score`` of a ``rollout`` result (torch tensors -> the JSON summary)."""
    cpu = {k: v.detach().cpu().tolist() for k, v in result.items() if hasattr(v, "detach")}
    out = score(primitive, cpu["success"], cpu["held"], cpu["error"], cpu["early"], cpu["ever"])
    out.update({"horizon_steps": result["horizon"], "scored_at_step": result["horizon"] - 1})
    return out


def tracking_payload(summary: dict) -> dict:
    """Tags + metrics of one evaluation for a tracked run (Part 3 logs it to MLflow)."""
    return {
        "tags": {
            "git_commit": summary.get("git_commit", "unknown"),
            "split": summary["split"],
            "seed": str(summary["seed"]),
            "prereg": PREREG,
            "reward": summary["reward"],
            "primitive": summary["primitive"],
            "task": summary["task"],
            "device": "rtx5090",
        },
        "metrics": {
            "success_rate": summary["success_rate"],
            "successes": summary["successes"],
            "episodes": summary["episodes"],
            "wilson95_lo": summary["wilson95"][0],
            "wilson95_hi": summary["wilson95"][1],
            "early_done": summary["early_done"],
            "held_final": summary["held_final"],
        },
    }


# --------------------------------------------------------------------------- #
# CLI: score an RSL-RL checkpoint (Kit).
# --------------------------------------------------------------------------- #
def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, choices=sorted(TASKS.values()))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=VAL_SEED)
    parser.add_argument(
        "--reward",
        default="handwritten",
        help="what the checkpoint was trained on: handwritten (the reference, D19) or eureka:<sha>",
    )
    parser.add_argument(
        "--commit", default="unknown", help="git commit of the tree (tag of the tracked run)"
    )
    parser.add_argument("--out", default=None, help="write the summary JSON here")
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    args = _parse()
    try:
        split = check_seed(args.seed)
    except ValueError as exc:
        print(f"PRIMITIVE_EVAL_FAIL: {exc}", flush=True)
        return 2
    if not os.path.isfile(args.checkpoint):
        print(f"PRIMITIVE_EVAL_FAIL: checkpoint {args.checkpoint} not found", flush=True)
        return 1
    import primitive_envs  # noqa: F401  (registers the gym ids; config classes only)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    rc = 1
    with launch_simulation(
        env_cfg, args
    ):  # verdict printed INSIDE: Kit's app.close() ends the process
        try:
            rc = _run(env_cfg, agent_cfg, args, split)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"PRIMITIVE_EVAL_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _run(env_cfg, agent_cfg, args, split: str) -> int:
    import importlib.metadata as md

    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    import lift_eval  # checkpoint_std_type: the actor's std parameterisation must match the checkpoint
    import primitive_mdp

    t0 = time.time()
    primitive = env_cfg.primitive
    env_cfg.scene.num_envs = args.episodes
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, md.version("rsl-rl-lib"))
    agent_cfg.seed = args.seed
    std_type = lift_eval.checkpoint_std_type(
        torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    )
    if std_type is not None:
        agent_cfg.actor.distribution_cfg.std_type = std_type

    env = RslRlVecEnvWrapper(
        gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions
    )  # resets once
    uenv = env.unwrapped
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)
    obs = env.get_observations()

    def step():
        nonlocal obs
        obs, _, dones, _ = env.step(policy(obs))
        policy.reset(dones)
        return dones

    with torch.inference_mode():
        result = rollout(uenv, primitive, step, primitive_mdp.sim_state)
    summary = summarise(primitive, result)
    summary.update(
        {
            "task": args.task,
            "checkpoint": args.checkpoint,
            "seed": args.seed,
            "split": split,
            "reward": args.reward,
            "git_commit": args.commit,
            "prereg": PREREG,
            "step_dt": float(uenv.step_dt),
            "device": str(uenv.device),
            "eval_s": round(time.time() - t0, 1),
        }
    )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("PRIMITIVE_EVAL_SUMMARY: " + json.dumps(summary, sort_keys=True), flush=True)
    print(
        "PRIMITIVE_EVAL_TRACKING: " + json.dumps(tracking_payload(summary), sort_keys=True),
        flush=True,
    )
    lo, hi = summary["wilson95"]
    print(
        f"PRIMITIVE_EVAL_OK: {summary['successes']}/{summary['episodes']} = {summary['success_rate']:.3f} "
        f"(Wilson 95% [{lo:.3f}, {hi:.3f}]) on {args.task}, split {split}, reward={args.reward}",
        flush=True,
    )
    env.close()
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:  # report, then let the marker decide
        import traceback

        traceback.print_exc()
        print(f"PRIMITIVE_EVAL_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
