"""Vectorised transport / tilt post-conditions + the val scorer for the Synergy primitive envs.

    isaaclab.sh -p primitive_eval.py --headless --task Isaac-Synergy-Transport-Franka-v0
                --checkpoint /checkpoints/.../model_1499.pt [--episodes 4096] [--seed 1000000]
                [--reward handwritten] [--commit SHA] [--out /checkpoints/....json]
                [--checkpoint-sha256 HEX] [--off-axis]
    isaaclab.sh -p primitive_eval.py --headless --task ... --hold-still --off-axis --reward none
                --out /checkpoints/....json          (no checkpoint: the hold-still baseline)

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

OPT-IN, ``--off-axis``: the same rollout also records what the teacher does on the axes its
post-condition does not control (object rotation / displacement from the episode start, and
the six bounded arm-action channels; see "Off-axis diagnostic" below). It needs the
checkpoint's full sha256 to match (``--checkpoint-sha256``, default: the one isaaclab/README.md
lists for the reference teacher) BEFORE the file is loaded, writes the per-episode values next
to the summary (``<out>.npz``), and adds ``off_axis`` to the summary. Without the flag the
summary, the scoring and the printed lines are what they were.

OPT-IN, ``--hold-still`` (with ``--off-axis``, no checkpoint): the same rollout with NO policy,
zero arm action and the gripper commanded closed on every step (``HoldStill``). Its off-axis
numbers are what the grasp settling and the differential IK do to the object on their own, the
baseline a teacher's numbers are read against. The summary carries ``policy = hold-still``, a
null checkpoint and ``reward = none``; the score itself is expected to be 0.

OPT-IN, ``--arm-term generator`` (hold-still only, t_b178938a): the same baseline with the env's
arm term swapped for the one the Synergy task generator drove until D39 (``synergy/franka_adapter.py``
``select_ik_term(..., "corrected")`` = ``ik_actions.TcpDifferentialIKAction``, Isaac Lab's
relative mode: the delta is added to the pose MEASURED each step, no held target, D34(b)).
The built term's class is checked exactly; the summary's ``off_axis_run.arm_term`` names it.

PUSH and PRESS (D41, t_b10c0e5c): the CLI also scores ``Isaac-Synergy-{Push,Press}-Franka-v0``
checkpoints with the same protocol (``rollout`` scores push against the object's start position
and press with the env's own press clock). ``--off-axis`` / ``--hold-still`` are refused there:
they measure the motion of a HELD object.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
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


# --------------------------------------------------------------------------- #
# Push and press (DECISIONS D41): ``primitives.Push`` / ``primitives.Press`` for a batch, the
# SAME constants. Push reads the object's position when push became active (``ref_pos``, the
# reset in the push env); press reads ``state["normal_force"]`` (N,) and, because its
# post-condition has memory (">= 0.5 s without a break"), the per-env ``PressTimer``.
#
#   push   NOT held AND |along - distance| <= 20 % of distance AND lateral < 2 cm, along /
#          lateral = the object's xy movement since ``ref_pos`` along / across (dir_x, dir_y)
#                                                                         (PLAN.md 4.3 #7)
#   press  force_min <= normal force <= force_max AND in band for >= 0.5 s without a break
#          (the first in-band sample counts 0 s); the surface point is NOT part of it
#                                                                         (PLAN.md 4.3 #11)
# params: push (N, 3) ``dir_x, dir_y, distance``; press (N, 5) ``point_x, point_y, point_z,
# force_min, force_max`` (``primitives.PARAMS`` order).
# --------------------------------------------------------------------------- #
CONTACT_PRIMITIVES = ("push", "press")
CONTACT_TASKS = {
    "push": "Isaac-Synergy-Push-Franka-v0",
    "press": "Isaac-Synergy-Press-Franka-v0",
}
ALL_PRIMITIVES = PRIMITIVES + CONTACT_PRIMITIVES
ERROR_UNITS = {"transport": "m", "tilt": "rad", "push": "m", "press": "N"}
PARAM_DIMS = {p: len(primitives.PARAMS[p]) for p in ALL_PRIMITIVES}


def push_components(state: dict, params, ref_pos):
    """(along, lateral) movement (m) of the object in the table plane since ``ref_pos``,
    along and across ``(dir_x, dir_y)`` (``primitives.Push.components`` per row)."""
    d = state["obj_pos"] - ref_pos
    ux, uy = params[..., 0], params[..., 1]
    along = d[..., 0] * ux + d[..., 1] * uy
    lateral = ((d[..., 0] - along * ux) ** 2 + (d[..., 1] - along * uy) ** 2) ** 0.5
    return along, lateral


def push_error(state: dict, params, ref_pos):
    """|along - distance| (m): ``primitives.Push.error``."""
    along, _ = push_components(state, params, ref_pos)
    return _abs(along - params[..., 2])


def push_success(state: dict, params, ref_pos):
    along, lateral = push_components(state, params, ref_pos)
    dist = params[..., 2]
    return (
        ~held(state)
        & (_abs(along - dist) <= primitives.TOL["push_rel"] * dist)
        & (lateral < primitives.TOL["push_lateral"])
    )


def press_in_band(force, f_lo, f_hi):
    """(N,) bool: f_lo <= force <= f_hi, both ends inside (``primitives.Press``); NaN is out."""
    return (force >= f_lo) & (force <= f_hi)


def press_error(force, f_lo, f_hi):
    """Newtons outside the band, 0 inside (``primitives.Press.error``)."""
    return (f_lo - force) * (force < f_lo) + (force - f_hi) * (force > f_hi)


def press_success(force, params, in_band_s):
    """In band NOW and in band without a break for >= 0.5 s (``in_band_s`` from
    ``PressTimer.update`` of this very sample)."""
    return press_in_band(force, params[..., 3], params[..., 4]) & (
        in_band_s >= primitives.TOL["press_hold_s"] - 1e-9
    )


class PressTimer:
    """Seconds the normal force has been inside the band WITHOUT A BREAK, one clock per env.

    ``update(force, f_lo, f_hi)`` once per control step (``dt`` apart) -> (N,) ``in_band_s``:
    the first in-band sample reads 0 s (``primitives.Press``: the time from the first in-band
    sample to now), a sample outside the band reads -dt and restarts the clock. ``reset(ids)``
    restarts the clocks of ``ids`` only (None = all): the env calls it for the envs it resets,
    so one env's new episode never touches another env's clock. numpy or torch."""

    def __init__(self, num_envs: int, dt: float, like=None):
        if dt <= 0:
            raise ValueError(f"dt must be > 0 (got {dt})")
        self.dt = float(dt)
        self.num_envs = int(num_envs)
        if like is not None and _is_torch(like):
            import torch

            self.count = torch.zeros(self.num_envs, dtype=torch.long, device=like.device)
        else:
            import numpy as np

            self.count = np.zeros(self.num_envs, dtype=np.int64)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self.count[:] = 0
        else:
            self.count[env_ids] = 0

    def update(self, force, f_lo, f_hi):
        ok = press_in_band(force, f_lo, f_hi)
        if tuple(ok.shape) != (self.num_envs,):
            raise ValueError(
                f"force has shape {tuple(ok.shape)}, the timer has {self.num_envs} envs"
            )
        ok = ok.long() if _is_torch(ok) else ok.astype("int64")
        self.count = (self.count + 1) * ok
        return self.in_band_s

    @property
    def in_band_s(self):
        """(N,) seconds in band without a break after the last update; < 0 = out of band
        (or no update since the reset)."""
        return (self.count - 1) * self.dt


def mask_reset_command(command, just_reset, reset_command):
    """(N, 7) ``command`` with the rows of ``just_reset`` (N,) replaced by ``reset_command``
    (the shared observation's "no motion, gripper closed" after a reset). numpy or torch."""
    if _is_torch(command):
        import torch

        fill = torch.tensor(reset_command, dtype=command.dtype, device=command.device)
        return torch.where(just_reset[:, None], fill.expand_as(command), command)
    import numpy as np

    fill = np.broadcast_to(np.asarray(reset_command, dtype=command.dtype), command.shape)
    return np.where(np.asarray(just_reset, dtype=bool)[:, None], fill, command)


def _press_force(state: dict):
    if "normal_force" not in state:
        raise KeyError("press needs state['normal_force']: (N,) newtons from force.normal_force")
    return state["normal_force"]


def error(primitive: str, state: dict, params, ref_quat=None, ref_pos=None):
    """The primitive's diagnostic error per env, in ``ERROR_UNITS[primitive]``. ``params``:
    (N, 3) target xyz | (N, 3) ``axis_x, axis_y, angle`` | (N, 3) ``dir_x, dir_y, distance``
    (needs ``ref_pos``) | (N, 5) press (reads ``state["normal_force"]``)."""
    if primitive == "transport":
        return transport_error(state, params)
    if primitive == "tilt":
        return tilt_error(state, ref_quat, params[..., :2], params[..., 2])
    if primitive == "push":
        if ref_pos is None:
            raise KeyError("push needs ref_pos: the object's position when push became active")
        return push_error(state, params, ref_pos)
    if primitive == "press":
        return press_error(_press_force(state), params[..., 3], params[..., 4])
    raise KeyError(f"no vectorised post-condition for {primitive!r}; one of {ALL_PRIMITIVES}")


def tolerance(primitive: str) -> float:
    """The post-condition tolerance: in ``error``'s unit for transport and tilt; push's is
    RELATIVE (a fraction of the commanded distance) and press's is the hold time (s)."""
    if primitive == "transport":
        return float(primitives.TOL["transport_pos"])
    if primitive == "tilt":
        return math.radians(primitives.TOL["tilt_angle_deg"])
    if primitive == "push":
        return float(primitives.TOL["push_rel"])
    if primitive == "press":
        return float(primitives.TOL["press_hold_s"])
    raise KeyError(f"no vectorised post-condition for {primitive!r}; one of {ALL_PRIMITIVES}")


def success(primitive: str, state: dict, params, ref_quat=None, ref_pos=None, in_band_s=None):
    """Post-condition per env, NOW. Transport / tilt: held AND error <= tolerance (no memory).
    Push: ``push_success`` (needs ``ref_pos``). Press: ``press_success`` (needs this step's
    ``in_band_s`` from the env's ``PressTimer``)."""
    if primitive == "push":
        if ref_pos is None:
            raise KeyError("push needs ref_pos: the object's position when push became active")
        return push_success(state, params, ref_pos)
    if primitive == "press":
        if in_band_s is None:
            raise KeyError("press needs in_band_s: PressTimer.update(...) of this step")
        return press_success(_press_force(state), params, in_band_s)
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
        "error_unit": ERROR_UNITS[primitive],
        "tolerance": tolerance(primitive),
        "held_tol": primitives.HELD_TOL,
    }
    if ever_success is not None:
        out["ever_success"] = sum(bool(v) for v in ever_success)
    return out


def rollout(uenv, primitive: str, step, sim_state, observer=None) -> dict:
    """One episode per env from the CURRENT reset, to the last step before the time-out.

    ``step()`` advances every env by one control step with the caller's policy and returns
    the (N,) done flags; ``sim_state(uenv)`` returns the STATE_KEYS tensors
    (``primitive_mdp.sim_state``). The parameters and the tilt / push references are frozen
    here, at the reset. Returns torch tensors: success, held, error, early, ever (N,), params
    (N, 3) (press: (N, 5)). Press reads the command term's ``in_band_s`` (its ``PressTimer``,
    updated by the env inside ``step()``) at every scored step.
    Call under ``torch.inference_mode()`` after training (rsl_rl leaves inference tensors).
    ``observer(state, early)``, if given, is called after every step with the state that was
    just scored and the early flags so far (the off-axis diagnostic); it changes nothing here.
    """
    import torch

    term = uenv.command_manager.get_term(COMMAND_NAME)
    if int(uenv.episode_length_buf.max()) != 0:
        raise RuntimeError("episode counters not at 0: call rollout() right after a reset")
    params0 = term.command.clone()
    target0 = term.target_w.clone() if primitive == "transport" else None
    ref_quat0 = term.ref_obj_quat_w.clone()
    ref_pos0 = term.ref_obj_pos_w.clone() if primitive == "push" else None
    horizon = int(uenv.max_episode_length)
    n = uenv.num_envs
    early = torch.zeros(n, dtype=torch.bool, device=uenv.device)
    ever = torch.zeros(n, dtype=torch.bool, device=uenv.device)
    p0 = target0 if primitive == "transport" else params0
    if primitive in CONTACT_PRIMITIVES:
        p0 = term.params().clone()  # press: the point in the world frame + the band

    def verdict(state):
        in_band_s = term.in_band_s if primitive == "press" else None
        return success(primitive, state, p0, ref_quat0, ref_pos0, in_band_s)

    # horizon - 1 steps: the horizon-th step times out and auto-resets, which would
    # overwrite the state that is scored.
    for _ in range(horizon - 1):
        early |= step().bool()
        state = sim_state(uenv)
        ever |= verdict(state) & ~early
        if observer is not None:
            observer(state, early)
    state = sim_state(uenv)
    keep = ~early
    if bool(keep.any()) and not torch.allclose(term.command[keep], params0[keep]):
        raise RuntimeError(
            "the primitive parameters were resampled mid-episode in an env that did "
            "not end early; the post-condition is ill-defined"
        )
    return {
        "success": verdict(state) & keep,
        "held": held(state) & keep,
        "error": error(primitive, state, p0, ref_quat0, ref_pos0),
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
    out = {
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
    if "checkpoint_sha256" in summary:
        out["tags"]["checkpoint_sha256"] = summary["checkpoint_sha256"]
    if "off_axis" in summary:  # the opt-in diagnostic: its own tags and oa_* metrics
        out["tags"]["diagnostic"] = "off-axis"
        out["tags"]["actions"] = "deterministic"
        out["metrics"].update(off_axis_metrics(summary["off_axis"]))
    if "policy" in summary:  # the hold-still baseline only
        out["tags"]["policy"] = summary["policy"]
        out["tags"]["actions"] = "constant"
    return out


# --------------------------------------------------------------------------- #
# Off-axis diagnostic (opt-in: ``--off-axis``). What a teacher does on the axes its
# post-condition does not control. It measures; it does not score, and nothing above reads it.
#
# OBJECT MOTION (measured, from the simulator state after each control step):
#   rotation      the rotation vector (axis x angle, rad) of the SHORTEST rotation that takes
#                 the object's orientation at the episode start to its orientation now,
#                 ``q_now * conj(q_start)``: components along the WORLD axes x, y, z (the
#                 robot root frame's axes; the root has identity rotation). The same quantity
#                 the tilt post-condition projects. One rotation vector, not Euler angles.
#   displacement  object centre now minus object centre at the episode start, metres, along
#                 the same WORLD axes (the env origin cancels).
#   transport     ``rot`` (3) and ``rot_angle`` = |rot|.
#   tilt          ``disp`` (3), ``disp_norm``; ``tilt_angle`` = rot . axis (the controlled
#                 part, for scale); ``offaxis`` = rot - (rot . axis) axis (3, world axes; its
#                 z component is the turn about the vertical), ``offaxis_angle`` = |offaxis|,
#                 ``offaxis_perp`` = rot . (-axis_y, axis_x, 0), the horizontal part.
# ARM ACTION (commanded, NOT measured motion): the arm action term's processed action of
#   the step, i.e. raw policy output x scale, bounded per step by the env: [dx dy dz] in
#   metres per control step and [rx ry rz] in radians per control step, a TCP delta pose in
#   the robot ROOT frame. The differential-IK controller does not complete an offset within
#   one control step, so these are requests, kept apart from the object motion above.
#
# Per episode each quantity keeps ``_final`` (signed, at the scored step) and ``_peak``
# (largest absolute value over the episode's steps); actions keep the signed mean, the mean
# and the largest absolute value per channel, and the two norms. An episode that ended early
# stops accumulating at its last own step (what follows belongs to another episode) and is
# left out of the statistics, as is an episode with a non-finite value; both are counted.
# --------------------------------------------------------------------------- #
OFF_AXIS_SCHEMA = 1
ARM_ACTION_TERM = "arm_action"  # primitive_envs.py
ARM_CHANNELS = ("dx", "dy", "dz", "rx", "ry", "rz")
XYZ = ("x", "y", "z")
PERCENTILE = 95
OFF_AXIS_META = ("success", "early", "held", "error", "nonfinite", "steps", "params")
OBJECT_FRAME = (
    "world axes (= robot root frame axes), relative to the object's pose at the episode start"
)
ACTION_FRAME = (
    "robot root frame, TCP delta pose per control step, after the env's scale and per-step bound"
)


def _abs(x):
    return _where(x < 0, -x, x)


def _finite(x):
    if _is_torch(x):
        import torch

        return torch.isfinite(x)
    import numpy as np

    return np.isfinite(x)


def _zeros(like, *tail):
    shape = (like.shape[0], *tail)
    if _is_torch(like):
        import torch

        return torch.zeros(shape, dtype=like.dtype, device=like.device)
    import numpy as np

    return np.zeros(shape, dtype=like.dtype)


def _np(x):
    import numpy as np

    return x.detach().cpu().numpy() if _is_torch(x) else np.asarray(x)


class OffAxis:
    """Accumulates the off-axis diagnostic of one batch of episodes (numpy OR torch rows).

    ``ref_pos`` (N, 3), ``ref_quat`` (N, 4) and ``params`` (N, 3) are the object's pose and the
    primitive's parameters at the reset (copies: the env overwrites its own on an auto-reset);
    ``arm_action()`` returns the (N, 6) processed arm action of the step just taken;
    ``max_delta`` (6 numbers) is the env's per-step bound, to count the steps that hit it.
    Call the instance after every control step with the state and the (N,) early flags
    (``rollout(..., observer=...)`` does), then ``per_episode()``.
    """

    def __init__(self, primitive: str, ref_pos, ref_quat, params, arm_action, max_delta=None):
        if primitive not in PRIMITIVES:
            raise KeyError(f"no off-axis diagnostic for {primitive!r}; one of {PRIMITIVES}")
        self.primitive = primitive
        self.ref_pos, self.ref_quat, self.params = ref_pos, ref_quat, params
        self._arm_action = arm_action
        self._max_delta = None if max_delta is None else tuple(float(v) for v in max_delta)
        self.steps = _zeros(ref_pos)
        self.nonfinite = _zeros(ref_pos) > 0
        self._final: dict = {}
        self._peak: dict = {}
        self._acc: dict = {}

    def arm_action(self):
        """The (N, 6) arm action this accumulator reads for the step just taken."""
        return self._arm_action()

    def object_values(self, state: dict) -> dict:
        """The measured object motion NOW, one row per env (see the block comment above)."""
        rot = tilt_rotvec(state, self.ref_quat)
        if self.primitive == "transport":
            return {"rot": rot, "rot_angle": _norm(rot)}
        disp = state["obj_pos"] - self.ref_pos
        ax, ay = self.params[..., 0], self.params[..., 1]
        on = rot[..., 0] * ax + rot[..., 1] * ay
        off = _stack([rot[..., 0] - on * ax, rot[..., 1] - on * ay, rot[..., 2]])
        return {
            "disp": disp,
            "disp_norm": _norm(disp),
            "tilt_angle": on,
            "offaxis": off,
            "offaxis_angle": _norm(off),
            "offaxis_perp": rot[..., 1] * ax - rot[..., 0] * ay,
        }

    @staticmethod
    def _add(store: dict, name: str, value, alive):
        zero = _zeros(value, *value.shape[1:])
        store[name] = store.get(name, zero) + _where(alive, value, zero)

    @staticmethod
    def _max(store: dict, name: str, value, alive):
        old = store.get(name)
        if old is None:
            old = _zeros(value, *value.shape[1:])
        store[name] = _where(alive & (value > old), value, old)  # a nan never enters

    def __call__(self, state: dict, early) -> None:
        alive = ~early
        wide = alive[..., None]
        ok = _finite(self.steps)
        for name, value in self.object_values(state).items():
            flat = len(value.shape) == 1
            a = alive if flat else wide
            fin = _finite(value)
            ok = ok & (fin if flat else fin.all(-1))
            old = self._final.get(name)
            if old is None:
                old = _zeros(value, *value.shape[1:])
            self._final[name] = _where(a, value, old)
            self._max(self._peak, name, _abs(value), a)
        act = self.arm_action()
        ok = ok & _finite(act).all(-1)
        mag = _abs(act)
        lin, ang = _norm(act[..., :3]), _norm(act[..., 3:])
        self._add(self._acc, "action_sum", act, wide)
        self._add(self._acc, "action_abs_sum", mag, wide)
        self._add(self._acc, "action_lin_norm_sum", lin, alive)
        self._add(self._acc, "action_ang_norm_sum", ang, alive)
        self._max(self._acc, "action_peak", mag, wide)
        self._max(self._acc, "action_lin_norm_peak", lin, alive)
        self._max(self._acc, "action_ang_norm_peak", ang, alive)
        if self._max_delta is not None:
            bound = _stack([_zeros(act) + m for m in self._max_delta])
            hit = (mag >= bound).any(-1)
            self._add(
                self._acc, "action_bound_steps", _where(hit, _zeros(act) + 1, _zeros(act)), alive
            )
        self.nonfinite = self.nonfinite | (alive & ~ok)
        self.steps = _where(alive, self.steps + 1, self.steps)

    def per_episode(self, result: dict | None = None) -> dict:
        """numpy columns, one row per episode. With a ``rollout`` result, its success /
        early / held / error columns are added, so the file stands on its own."""
        import numpy as np

        if not self._acc:
            raise RuntimeError("the off-axis diagnostic saw no step")
        steps = _np(self.steps).astype(np.float64)
        div = np.maximum(steps, 1.0)
        cols = {
            "steps": steps.astype(np.int64),
            "nonfinite": _np(self.nonfinite).astype(bool),
            "params": _np(self.params),
        }
        for name in self._final:
            cols[f"{name}_final"] = _np(self._final[name])
            cols[f"{name}_peak"] = _np(self._peak[name])
        acc = {k: _np(v).astype(np.float64) for k, v in self._acc.items()}
        cols["action_mean"] = acc["action_sum"] / div[:, None]
        cols["action_abs_mean"] = acc["action_abs_sum"] / div[:, None]
        cols["action_peak"] = acc["action_peak"]
        for part in ("lin", "ang"):
            cols[f"action_{part}_norm_mean"] = acc[f"action_{part}_norm_sum"] / div
            cols[f"action_{part}_norm_peak"] = acc[f"action_{part}_norm_peak"]
        if "action_bound_steps" in acc:
            cols["action_bound_steps"] = acc["action_bound_steps"]
        if result is not None:
            for key in ("success", "early", "held"):
                cols[key] = _np(result[key]).astype(bool)
            cols["error"] = _np(result["error"])
        return cols


def _off_axis_unit(name: str) -> str:
    if name == "action_bound_steps":
        return "control steps"
    if name.startswith("action_"):
        linear = "_lin_" in name or name[-2:] in ("dx", "dy", "dz")
        return ("m" if linear else "rad") + " per control step"
    return "m" if name.startswith("disp") else "rad"


def off_axis_summary(primitive: str, cols: dict) -> dict:
    """Median, 95th percentile and maximum of every per-episode column (of its ABSOLUTE
    value; ``mean_signed`` keeps the sign), over the full-length episodes without a
    non-finite value. Object motion and arm action are reported apart. A pure function of
    the per-episode columns: the saved file reproduces it (``off_axis_reproduces``)."""
    import numpy as np

    for key in ("early", "nonfinite", "success"):
        if key not in cols:
            raise KeyError(f"per-episode columns lack {key!r}")
    early = np.asarray(cols["early"], dtype=bool)
    bad = np.asarray(cols["nonfinite"], dtype=bool)
    n = len(early)
    if n == 0:
        raise ValueError("no episodes")
    used = ~early & ~bad
    groups: dict = {"object_motion": {}, "arm_action": {}}
    for name in sorted(cols):
        if name in OFF_AXIS_META:
            continue
        arr = np.asarray(cols[name], dtype=np.float64)
        if arr.shape[0] != n:
            raise ValueError(f"column {name!r} has {arr.shape[0]} rows for {n} episodes")
        if arr.ndim == 1:
            parts = [(name, arr)]
        else:
            labels = ARM_CHANNELS if arr.shape[1] == len(ARM_CHANNELS) else XYZ
            parts = [(f"{name}_{label}", arr[:, i]) for i, label in enumerate(labels)]
        for label, values in parts:
            v = values[used]
            entry = {"unit": _off_axis_unit(label)}
            if v.size and np.isfinite(v).all():
                mag = np.abs(v)
                entry.update(
                    median=float(np.median(mag)),
                    p95=float(np.percentile(mag, PERCENTILE)),
                    max=float(mag.max()),
                    mean_signed=float(v.mean()),
                )
            else:  # nothing to report (or a value the per-step flag missed): no number
                entry.update(median=None, p95=None, max=None, mean_signed=None)
            groups["arm_action" if name.startswith("action_") else "object_motion"][label] = entry
    return {
        "schema": OFF_AXIS_SCHEMA,
        "primitive": primitive,
        "episodes": n,
        "successes": int((np.asarray(cols["success"], dtype=bool) & ~early).sum()),
        "early_done": int(early.sum()),
        "nonfinite": int(bad.sum()),
        "nonfinite_full_length": int((bad & ~early).sum()),
        "used": int(used.sum()),
        "stats": (
            "median / p95 / max of the ABSOLUTE per-episode value and mean_signed, over the "
            "`used` episodes (full length, all values finite); p95 = numpy.percentile, linear"
        ),
        "per_episode": (
            "_final = signed value at the scored step; _peak = largest absolute value over "
            "the episode; action_mean / action_abs_mean = mean over the episode's steps"
        ),
        "object_motion": {
            "what": "measured",
            "frame": OBJECT_FRAME,
            "stats": groups["object_motion"],
        },
        "arm_action": {
            "what": "commanded, not measured motion",
            "frame": ACTION_FRAME,
            "channels": list(ARM_CHANNELS),
            "stats": groups["arm_action"],
        },
    }


def save_per_episode(path, cols: dict) -> str:
    """Write the per-episode columns (.npz); returns the file's sha256."""
    import numpy as np

    with open(path, "wb") as f:
        np.savez(f, **cols)
    return file_sha256(path)


def load_per_episode(path) -> dict:
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def off_axis_reproduces(off_axis: dict, cols: dict) -> bool:
    """The saved per-episode columns give exactly the reported summary."""
    again = json.loads(json.dumps(off_axis_summary(off_axis["primitive"], cols)))
    return again == json.loads(json.dumps(off_axis))


def off_axis_metrics(off_axis: dict) -> dict:
    """Flat MLflow metrics: ``oa_<object|action>_<column>_<median|p95|max>`` + the counts."""
    out = {f"oa_{k}": off_axis[k] for k in ("used", "nonfinite", "nonfinite_full_length")}
    for group, short in (("object_motion", "object"), ("arm_action", "action")):
        for name, entry in off_axis[group]["stats"].items():
            for stat in ("median", "p95", "max"):
                if entry[stat] is not None:
                    out[f"oa_{short}_{name.removeprefix('action_')}_{stat}"] = entry[stat]
    return out


# --------------------------------------------------------------------------- #
# Checkpoint identity: the full sha256, checked BEFORE the file is loaded.
# --------------------------------------------------------------------------- #
class CheckpointMismatch(ValueError):
    pass


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def readme_label(reward: str) -> str:
    """First header cell of the README table that lists a teacher's sha256: empty for the
    reference (``handwritten``), the reward tag itself for any other (``handwritten-v2``)."""
    return "" if reward == "handwritten" else reward


def readme_checkpoint_sha256(primitive: str, readme=None, label: str = "") -> str:
    """A teacher's sha256 from isaaclab/README.md: the ``| sha256 |`` row of the table whose
    header is ``| <label> | transport | tilt |`` (``label`` empty = the reference teacher,
    ``handwritten-v2`` = the v2 one). Raises unless exactly one such row."""
    if primitive not in PRIMITIVES:
        raise KeyError(f"no reference checkpoint for {primitive!r}; one of {PRIMITIVES}")
    lines = Path(readme or HERE / "README.md").read_text().splitlines()
    found = []
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] != "sha256":
            continue
        top = i
        while top > 0 and lines[top - 1].startswith("|"):
            top -= 1
        header = [c.strip() for c in lines[top].strip().strip("|").split("|")]
        if header != [label, *PRIMITIVES] or len(cells) != len(header):
            continue
        found.append(cells[1 + PRIMITIVES.index(primitive)].strip("`"))
    if len(found) != 1 or not re.fullmatch(r"[0-9a-f]{64}", found[0]):
        raise CheckpointMismatch(
            f"isaaclab/README.md does not list exactly one full sha256 for the {primitive} "
            f"{label or 'reference'} checkpoint (found {found})"
        )
    return found[0]


def verify_checkpoint(path, expected: str) -> str:
    """sha256 of ``path`` if it equals ``expected`` (64 hex); raises ``CheckpointMismatch``."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected or ""):
        raise CheckpointMismatch(f"expected sha256 {expected!r} is not 64 lower-case hex digits")
    got = file_sha256(path)
    if got != expected:
        raise CheckpointMismatch(
            f"checkpoint {path} has sha256 {got}, expected {expected}: not loaded"
        )
    return got


# --------------------------------------------------------------------------- #
# One evaluation, without Kit: everything `_run` does once the env and the policy exist.
# Offline tests run these functions on a fake env, with the diagnostic on and off.
# --------------------------------------------------------------------------- #
RUN_META_KEYS = (
    "task", "checkpoint", "seed", "split", "reward", "git_commit", "prereg", "step_dt",
    "device", "eval_s",
)  # fmt: skip
READBACK_TOL = 1e-6  # m or rad: processed action vs raw x scale, bounded (float32 arithmetic)


HOLD_STILL = "hold-still"  # the summary's ``policy`` field of the baseline (no checkpoint)
NO_REWARD = "none"  # its ``reward`` field: no policy, so no reward trained it
ARM_TERMS = ("primitive", "generator")  # --arm-term: the env's own (D34) or the generator's
GENERATOR_IK_TERM = "corrected"  # the generator's term until D39 (it now defaults to "held" = D34)


def arm_term(args) -> str:
    return getattr(args, "arm_term", None) or "primitive"


def use_generator_arm_term(env_cfg) -> str:
    """Point the env's arm action at the generator's term through the generator's own
    ``select_ik_term`` (no copy of its class path); return the class the built env must hold."""
    from synergy import franka_adapter

    franka_adapter.select_ik_term(env_cfg, GENERATOR_IK_TERM)
    return franka_adapter.IK_TERMS[GENERATOR_IK_TERM][1]


def check_arm_term_class(term, want: str) -> str:
    """The built term's exact class name; raise when it is not ``want`` (a subclass such as
    ``TcpDeltaPoseAction`` is another term)."""
    got = f"{type(term).__module__}.{type(term).__qualname__}"
    if got != want:
        raise RuntimeError(f"--arm-term generator but the env's arm term is {got}, not {want}")
    return got


class HoldStill:
    """The hold-still baseline's "policy": zero arm action (a zero TCP delta pose) and the
    gripper commanded closed (1), every env, every step. No network, no checkpoint."""

    def __init__(self, num_envs: int, device):
        import torch

        import primitive_lab

        self.action = torch.zeros(num_envs, primitive_lab.ACTION_DIM, device=device)
        self.action[:, primitive_lab.ACTION_DIM - 1] = 1.0

    def __call__(self, obs):
        return self.action.clone()

    def reset(self, dones=None) -> None:
        pass


def is_hold_still(args) -> bool:
    return bool(getattr(args, "hold_still", False))


def check_policy_args(args) -> str | None:
    """None when the arguments name ONE policy (a checkpoint, or the hold-still baseline with
    the diagnostic), else why not."""
    if arm_term(args) not in ARM_TERMS:
        return f"--arm-term must be one of {ARM_TERMS}, got {arm_term(args)!r}"
    if getattr(args, "task", None) in CONTACT_TASKS.values() and (
        is_hold_still(args) or args.off_axis
    ):
        return (
            "--off-axis / --hold-still measure a held object's motion: transport and tilt only "
            f"(got {args.task})"
        )
    if not is_hold_still(args):
        if arm_term(args) != "primitive":
            return "--arm-term generator is for the hold-still baseline only (no policy was trained on it)"
        return None if args.checkpoint else "--checkpoint is required (or --hold-still)"
    if args.checkpoint or args.checkpoint_sha256:
        return "--hold-still takes no --checkpoint / --checkpoint-sha256: it loads no policy"
    if not args.off_axis:
        return "--hold-still needs --off-axis: the diagnostic is its only result"
    if args.reward != NO_REWARD:
        return f"--hold-still needs --reward {NO_REWARD}: no reward trained a policy here"
    return None


def policy_for(args, uenv, load):
    """The policy of this evaluation: ``HoldStill`` for the baseline (``load`` is then never
    called, so no checkpoint is read), else ``load()`` (the checkpoint's inference policy)."""
    if is_hold_still(args):
        return HoldStill(uenv.num_envs, uenv.device)
    return load()


def checkpoint_gate(args):
    """The checkpoint's sha256 once it is verified, or ``None`` when no check was asked for.

    A plain evaluation (no ``--off-axis``, no ``--checkpoint-sha256``) is NOT hash-checked:
    it scores any checkpoint, as before. With ``--off-axis`` the expected hash defaults to
    the reference teacher's in isaaclab/README.md. Raises ``CheckpointMismatch`` / ``OSError``
    before anything is loaded. The hold-still baseline has no file to check."""
    if is_hold_still(args) or not (args.off_axis or args.checkpoint_sha256):
        return None
    expected = args.checkpoint_sha256 or readme_checkpoint_sha256(
        next(p for p, t in TASKS.items() if t == args.task), label=readme_label(args.reward)
    )
    return verify_checkpoint(args.checkpoint, expected)


def off_axis_observer(uenv, primitive: str, enabled: bool):
    """The diagnostic's accumulator for the CURRENT reset, or ``None`` unless ``enabled``.

    The start pose and the parameters are COPIES (the command term overwrites its buffers on
    an auto-reset); the arm action read is the term's PROCESSED action (after the env's scale
    and bound), never the raw policy output."""
    if not enabled:
        return None
    import primitive_lab

    term = uenv.command_manager.get_term(COMMAND_NAME)
    arm = uenv.action_manager.get_term(ARM_ACTION_TERM)
    return OffAxis(
        primitive,
        term.ref_obj_pos_w.clone(),
        term.ref_obj_quat_w.clone(),
        term.command.clone(),
        lambda: arm.processed_actions,
        max_delta=primitive_lab.ARM_MAX_DELTA,
    )


def run_meta(args, split: str, step_dt: float, device, eval_s: float) -> dict:
    """The run's identity fields of the summary (``RUN_META_KEYS``, nothing else)."""
    return {
        "task": args.task,
        "checkpoint": args.checkpoint,
        "seed": args.seed,
        "split": split,
        "reward": args.reward,
        "git_commit": args.commit,
        "prereg": PREREG,
        "step_dt": float(step_dt),
        "device": str(device),
        "eval_s": eval_s,
    }


def run_eval(
    env, uenv, policy, args, split: str, primitive: str, sim_state, clip_actions=None, t0=None
) -> int:
    """Roll the policy out once, score it, write and print the summary. ``env`` is the
    RSL-RL wrapper (``get_observations``, ``step``), ``uenv`` the env under it, ``policy``
    the deterministic inference policy. With ``args.off_axis`` the same rollout feeds the
    off-axis diagnostic; without it nothing of the diagnostic is built, written or printed."""
    import torch

    import primitive_lab

    t0 = time.time() if t0 is None else t0
    verified = getattr(args, "verified_sha256", None)
    observer = off_axis_observer(uenv, primitive, bool(args.off_axis))
    scale = torch.tensor(primitive_lab.ARM_ACTION_SCALE, device=uenv.device)
    bound = torch.tensor(primitive_lab.ARM_MAX_DELTA, device=uenv.device)
    obs = env.get_observations()
    readback = 0.0

    def step():
        nonlocal obs, readback
        action = policy(obs)  # the actor's mean: deterministic
        obs, _, dones, _ = env.step(action)
        if observer is not None:
            # what the diagnostic READS must be the documented contract: raw x scale, bounded
            raw = action[:, : scale.numel()]
            if clip_actions is not None:
                raw = torch.clamp(raw, -clip_actions, clip_actions)
            want = torch.clamp(raw * scale, -bound, bound)
            diff = (observer.arm_action() - want).abs().max(-1).values[~dones.bool()]
            if diff.numel():
                readback = max(readback, float(diff.max()))
        policy.reset(dones)
        return dones

    with torch.inference_mode():
        result = rollout(uenv, primitive, step, sim_state, observer)
    if readback > READBACK_TOL:
        raise RuntimeError(
            f"the arm action the diagnostic read differs from raw x scale, bounded, by "
            f"{readback:g}: not the processed action"
        )
    summary = summarise(primitive, result)
    summary.update(run_meta(args, split, uenv.step_dt, uenv.device, round(time.time() - t0, 1)))
    if verified:
        summary["checkpoint_sha256"] = verified
    if is_hold_still(args):
        summary["policy"] = HOLD_STILL
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if observer is not None:
        cols = observer.per_episode(result)
        summary["off_axis"] = off_axis_summary(primitive, cols)
        per_episode = os.path.splitext(args.out)[0] + ".npz"
        digest = save_per_episode(per_episode, cols)
        if not off_axis_reproduces(summary["off_axis"], load_per_episode(per_episode)):
            raise RuntimeError(f"{per_episode} does not reproduce the off-axis summary")
        summary["off_axis_run"] = {
            "per_episode_file": per_episode,
            "per_episode_sha256": digest,
            "actions": (
                "constant (zero arm action, gripper closed; no policy)"
                if is_hold_still(args)
                else "deterministic (the actor's mean, runner.get_inference_policy)"
            ),
            "arm_action_readback_max_abs_diff": readback,
            "arm_action_scale": list(primitive_lab.ARM_ACTION_SCALE),
            "arm_action_max_delta": list(primitive_lab.ARM_MAX_DELTA),
        }
        if arm_term(args) != "primitive":
            summary["off_axis_run"]["arm_term"] = {
                "name": arm_term(args),
                "class": getattr(args, "arm_term_class", None),
            }
    if args.out:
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
    if observer is not None:
        oa = summary["off_axis"]
        print(
            f"PRIMITIVE_EVAL_OFF_AXIS: {oa['used']}/{oa['episodes']} episodes in the statistics "
            f"(early {oa['early_done']}, non-finite {oa['nonfinite']}), per-episode values -> "
            f"{summary['off_axis_run']['per_episode_file']}",
            flush=True,
        )
    return 0


# --------------------------------------------------------------------------- #
# CLI: score an RSL-RL checkpoint (Kit).
# --------------------------------------------------------------------------- #
def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--task", required=True, choices=sorted({**TASKS, **CONTACT_TASKS}.values())
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--hold-still",
        action="store_true",
        help="no policy: zero arm action, gripper closed (the off-axis baseline; needs "
        "--off-axis and --reward none, takes no --checkpoint)",
    )
    parser.add_argument(
        "--arm-term",
        default="primitive",
        choices=ARM_TERMS,
        help="hold-still only: 'generator' swaps in the Synergy generator's pre-D39 arm term "
        "(ik_actions.TcpDifferentialIKAction, relative to the measured pose) for the env's own",
    )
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
    parser.add_argument(
        "--checkpoint-sha256",
        default=None,
        help="full sha256 the checkpoint must have; checked before it is loaded",
    )
    parser.add_argument(
        "--off-axis",
        action="store_true",
        help="also record the off-axis diagnostic (needs --out; the sha256 defaults to "
        "isaaclab/README.md's for the reference teacher)",
    )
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
    problem = check_policy_args(args)
    if problem:
        print(f"PRIMITIVE_EVAL_FAIL: {problem}", flush=True)
        return 2
    if not is_hold_still(args) and not os.path.isfile(args.checkpoint):
        print(f"PRIMITIVE_EVAL_FAIL: checkpoint {args.checkpoint} not found", flush=True)
        return 1
    if args.off_axis and not args.out:
        print("PRIMITIVE_EVAL_FAIL: --off-axis needs --out (the per-episode file)", flush=True)
        return 2
    # identity first: a file that is not the listed teacher is never loaded (nor replaced)
    try:
        args.verified_sha256 = checkpoint_gate(args)
    except (CheckpointMismatch, OSError) as exc:
        print(f"PRIMITIVE_EVAL_FAIL: {exc}", flush=True)
        return 1
    if args.verified_sha256 is not None:
        print(f"PRIMITIVE_EVAL_CHECKPOINT_SHA256: {args.verified_sha256} (matches)", flush=True)
    import primitive_envs  # noqa: F401  (registers the gym ids; config classes only)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    args.arm_term_want = use_generator_arm_term(env_cfg) if arm_term(args) == "generator" else None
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
    env = RslRlVecEnvWrapper(
        gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions
    )  # resets once
    uenv = env.unwrapped
    if getattr(args, "arm_term_want", None):
        args.arm_term_class = check_arm_term_class(
            uenv.action_manager.get_term(ARM_ACTION_TERM), args.arm_term_want
        )
        print(f"PRIMITIVE_EVAL_ARM_TERM: generator = {args.arm_term_class}", flush=True)

    def load():
        std_type = lift_eval.checkpoint_std_type(
            torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        )
        if std_type is not None:
            agent_cfg.actor.distribution_cfg.std_type = std_type
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        return runner.get_inference_policy(device=uenv.device)

    policy = policy_for(args, uenv, load)
    rc = run_eval(
        env,
        uenv,
        policy,
        args,
        split,
        primitive,
        primitive_mdp.sim_state,
        clip_actions=agent_cfg.clip_actions,
        t0=t0,
    )
    env.close()
    return rc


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
