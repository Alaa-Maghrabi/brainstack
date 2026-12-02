"""The restore-fidelity check of the executor's teacher adapter, minus Kit.

`executor_restore_check.py` builds the Isaac Lab env and calls `run_check`; the offline
tests call it on a fake port. Tolerances and the verdict are `executor_teacher`'s
(committed before any GPU run). Kit-free, torch.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import executor_teacher as et  # noqa: E402
import primitive_eval  # noqa: E402
import primitive_lab as lab  # noqa: E402

WARM_STEPS = 32  # hold steps before the second check: the grasp has settled
AMPLITUDE = 1.0  # raw units: +-5 cm / +-0.2 rad offsets per step
PHASES = ("reset", "warm")


class EnvView:
    """What the teacher-input comparison reads from an Isaac Lab primitive env: its own
    policy observation and the command term behind it."""

    def __init__(self, uenv, primitive: str):
        self.uenv, self.primitive = uenv, et.check_primitive(primitive)
        self.term = uenv.command_manager.get_term(primitive_eval.COMMAND_NAME)

    def own_observation(self):
        return self.uenv.obs_buf["policy"]

    def command(self):
        return self.term.command

    def ref_quat(self):
        return self.term.ref_obj_quat_w

    def last_raw(self):
        return self.uenv.action_manager.action


def teacher_input_errors(port, env_view) -> dict:
    """Largest absolute difference per term between the rebuilt teacher input and the
    env's own observation, now."""
    mine = et.teacher_input(
        env_view.primitive,
        port.state(),
        env_view.command(),
        env_view.ref_quat(),
        env_view.last_raw(),
        port.default_joint_pos,
    )
    own = env_view.own_observation()
    if tuple(own.shape) != tuple(mine.shape):
        raise RuntimeError(
            f"the env's observation has shape {tuple(own.shape)}, the rebuilt one "
            f"{tuple(mine.shape)}"
        )
    diff = (mine - own).abs()
    out, start = {}, 0
    for name, dim in et.TEACHER_TERMS:
        out[name] = float(diff[:, start : start + dim].max())
        start += dim
    return out


def _merge(worst: dict, new: dict) -> dict:
    return {k: max(worst.get(k, 0.0), v) for k, v in new.items()}


def run_check(port, env_view, args, split: str, t0: float | None = None) -> int:
    """Reset, compare the teacher input, check the restore from the reset and after the
    warm steps, print the summary and the verdict. Returns the exit code."""
    import torch

    t0 = time.time() if t0 is None else t0
    n = port.num_envs
    hold = torch.zeros(n, lab.ACTION_DIM, device=port.device)
    hold[:, et.GRIPPER_DIM] = 1.0
    phases = {}
    with torch.no_grad():
        port.reset(args.seed)
        parity = teacher_input_errors(port, env_view)
        cols = et.restore_fidelity(
            port, et.check_actions(et.REPLAY_STEPS, n, args.seed, args.amplitude)
        )
        phases["reset"] = et.fidelity_summary(cols, et.REPLAY_STEPS)
        ended = 0
        for _ in range(args.warm_steps):
            ended += int(port.apply(hold).sum())
            parity = _merge(parity, teacher_input_errors(port, env_view))
        cols = et.restore_fidelity(
            port, et.check_actions(et.REPLAY_STEPS, n, args.seed + 1, args.amplitude)
        )
        phases["warm"] = et.fidelity_summary(cols, et.REPLAY_STEPS)
    parity_max = max(parity.values())
    problems = []
    for name in PHASES:
        found = et.evaluate_fidelity(phases[name], parity_max if name == "reset" else None)
        problems += [f"{name}: {p}" for p in found]
    if ended:
        problems.append(f"{ended} env(s) ended an episode during the warm steps")
    stats = {
        "task": getattr(args, "task", None),
        "primitive": env_view.primitive,
        "seed": args.seed,
        "split": split,
        "git_commit": getattr(args, "commit", "unknown"),
        "num_envs": n,
        "device": str(port.device),
        "warm_steps": args.warm_steps,
        "amplitude": args.amplitude,
        "tolerances": et.tolerances(),
        "teacher_input_err": parity,
        "teacher_input_err_max": parity_max,
        "phases": phases,
        "problems": problems,
        "check_s": round(time.time() - t0, 1),
    }
    out = getattr(args, "out", None)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            f.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print("EXECUTOR_RESTORE_SUMMARY: " + json.dumps(stats, sort_keys=True), flush=True)
    for name in PHASES:
        s = phases[name]
        print(
            f"EXECUTOR_RESTORE_{name.upper()}: static obj {s['static_obj_pos']['max']:.2e} m / "
            f"tcp {s['static_tcp_pos']['max']:.2e} m; replay p99 obj "
            f"{s['replay_obj_pos']['p99'] * 1e3:.3f} mm / "
            f"{s['replay_obj_rot']['p99'] * 57.29578:.3f} deg; held differs in "
            f"{s['replay_held_mismatch']}/{n}",
            flush=True,
        )
    print(f"EXECUTOR_TEACHER_INPUT: max {parity_max:.2e} (limit {et.TEACHER_INPUT_TOL:g})")
    if problems:
        print("EXECUTOR_RESTORE_FAIL: " + "; ".join(problems), flush=True)
        return 1
    print(f"EXECUTOR_RESTORE_OK: {env_view.primitive}, {n} envs", flush=True)
    return 0
