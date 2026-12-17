"""Press and tilt ALONE on the held stamp (DECISIONS.md D49): the Isaac-Lab-FREE half (numpy).

T7 (press + tilt, `stamp_lab.py`) is only evaluated; its two primitives are learned one at a
time in the same scene. Everything here can be tested without Kit:

  * ids, reward tags, the gate (`gate`)
  * the start of an episode, a function of its seed alone (`episodes`): press and the tilt
    episodes of an even seed start from T7's held start; the tilt episodes of an odd seed start
    with the foot just above the surface at the press point (`surface_joints`, Franka forward
    and inverse kinematics)
  * `coactive_rows`: how many parameter rows name press AND tilt (must be 0, `check_alone`)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import primitive_eval  # noqa: E402
import primitive_lab as lab  # noqa: E402
import stamp_lab  # noqa: E402
from synergy import primitives, splits, stats  # noqa: E402

PRIMITIVES = ("press", "tilt")
TASKS = {
    "press": "Isaac-Synergy-StampPress-Franka-v0",
    "tilt": "Isaac-Synergy-StampTilt-Franka-v0",
}
MIXED = "mixed"  # data collection: the even envs press, the odd ones tilt, each alone
# D49(e), D19: hand-written, never Eureka or H3 evidence. The first tag is the default.
REWARD_TAGS = {
    "press": ("handwritten-stamp-v1", "handwritten-stamp-v2"),
    "tilt": ("handwritten-stamp-v1",),
}

# The existing teachers of D49(c), trained without a stamp (isaaclab/README.md's sha256 rows).
ZERO_SHOT_SHA256 = {
    "press": "4fdb7a622832510fa9428de006a2357a608d33b5bbceed8b9bbb4c1656a0de97",
    "tilt": "f010f0d145705435544ee13b5f382ce1293b7a80751816fd11f991089810a6f0",
}

GATE_WILSON_LO = 0.85  # D49(b)
GATE_EPISODES = 4096
TRAIN_BANK = 65_536  # seeds of the train block the PPO and data-collection episodes start from
STD_DIVERGED = 10.0  # final mean action std above this is reported as a diverged run

SURFACE_GAP = 0.0005  # m between the foot and the surface at a surface start
SURFACE_XY = 0.02  # m, the foot is within this of the press point (each axis)
IK_TOL = 1.0e-4  # m and rad
IK_STEPS = 60


def object_size(p: stamp_lab.StampParams) -> tuple[float, float, float]:
    """The stamp's extents along its own axes (m): the object size of every observation."""
    foot = 2 * (p.foot_radius if p.foot == "round" else p.foot_half)
    return (max(p.handle_x, foot), max(p.width, foot), p.handle_top + p.length)


def gate(successes: int, episodes: int) -> dict:
    """D49(b): passes when the Wilson 95 % lower bound is >= 0.85 on at least 4096 episodes."""
    lo, hi = stats.wilson_ci(int(successes), int(episodes))
    return {
        "successes": int(successes),
        "episodes": int(episodes),
        "wilson95": [lo, hi],
        "limit": GATE_WILSON_LO,
        "passed": bool(episodes >= GATE_EPISODES and lo >= GATE_WILSON_LO),
    }


# ------------------------------------------------------------------ co-activity
def _slots(primitive: str) -> slice:
    off = primitives.PARAM_OFFSETS[primitive]
    return slice(off, off + len(primitives.PARAMS[primitive]))


def coactive_rows(theta) -> int:
    """Rows of packed parameters (N, PARAM_DIM) that name press AND tilt. numpy or torch."""
    press, tilt = ((theta[:, _slots(p)] != 0).any(-1) for p in PRIMITIVES)
    return int((press & tilt).sum())


def check_alone(theta, names=None) -> int:
    """The number of co-active rows, which is 0, or an error. `names`: the primitive of each row,
    to check that the row's parameters are that primitive's."""
    n = coactive_rows(theta)
    if n:
        raise RuntimeError(f"{n} rows name press and tilt together: never in training data (D49)")
    if names is not None:
        for i, name in enumerate(names):
            other = [p for p in PRIMITIVES if p != name and (theta[i, _slots(p)] != 0).any()]
            if other:
                raise RuntimeError(f"row {i} is a {name} row with parameters of {other}")
    return n


# ------------------------------------------------------------------ Franka kinematics
# Modified DH parameters of the Franka Emika Panda (a_{i-1}, d_i, alpha_{i-1}), then the flange
# (0.107 m), the hand (-45 deg) and the TCP of `primitive_lab.TCP_OFFSET`.
_A = (0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088)
_D = (0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0)
_ALPHA = tuple(s * math.pi / 2 for s in (0, -1, 1, 1, -1, 1, 1))
_FLANGE = 0.107
_HAND_YAW = -math.pi / 4
# rad, the arm's joint limits (franka_description); the surface starts stay inside them
JOINT_LIMITS = np.array(
    [
        (-2.8973, 2.8973),
        (-1.7628, 1.7628),
        (-2.8973, 2.8973),
        (-3.0718, -0.0698),
        (-2.8973, 2.8973),
        (-0.0175, 3.7525),
        (-2.8973, 2.8973),
    ]
)


def tcp_pose(q, jacobian: bool = False):
    """TCP position (N, 3) and rotation matrix (N, 3, 3) in the robot root frame for arm joints
    (N, 7); with `jacobian` also the geometric Jacobian (N, 6, 7) at the TCP."""
    q = np.asarray(q, float)
    n = len(q)
    rot, pos = np.broadcast_to(np.eye(3), (n, 3, 3)).copy(), np.zeros((n, 3))
    axes, origins = [], []
    for i in range(7):
        ca, sa = math.cos(_ALPHA[i]), math.sin(_ALPHA[i])
        c, s = np.cos(q[:, i]), np.sin(q[:, i])
        z = np.zeros(n)
        step = np.stack(
            [
                np.stack([c, -s, z], -1),
                np.stack([s * ca, c * ca, z - sa], -1),
                np.stack([s * sa, c * sa, z + ca], -1),
            ],
            -2,
        )
        pos = pos + rot @ np.array([_A[i], -sa * _D[i], ca * _D[i]])
        rot = rot @ step
        axes.append(rot[:, :, 2])
        origins.append(pos)
    pos = pos + rot[:, :, 2] * (_FLANGE + lab.TCP_OFFSET[2])
    c, s = math.cos(_HAND_YAW), math.sin(_HAND_YAW)
    rot = rot @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if not jacobian:
        return pos, rot
    jac = np.stack(
        [np.concatenate([np.cross(a, pos - o), a], -1) for a, o in zip(axes, origins)], -1
    )
    return pos, rot, jac


def _rot_error(want, have) -> np.ndarray:
    """(N, 3) rotation vector that turns `have` into `want` (small angles; 0 when equal)."""
    r = want @ np.swapaxes(have, -1, -2)
    v = np.stack([r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], -1)
    return v / 2


def solve_ik(q0, want_pos, want_rot) -> np.ndarray:
    """Arm joints (N, 7) that put the TCP at the pose, by damped least squares from `q0`. Raises
    unless every row gets within `IK_TOL` inside the joint limits."""
    q = np.array(q0, float)
    for _ in range(IK_STEPS):
        pos, rot, jac = tcp_pose(q, jacobian=True)
        err = np.concatenate([want_pos - pos, _rot_error(want_rot, rot)], -1)
        if np.abs(err).max() < IK_TOL / 10:
            break
        jt = np.swapaxes(jac, -1, -2)
        dq = jt @ np.linalg.solve(jac @ jt + 1e-6 * np.eye(6), err[..., None])
        q = q + np.clip(dq[..., 0], -0.2, 0.2)
    pos, rot = tcp_pose(q)
    worst = max(np.abs(want_pos - pos).max(), np.abs(_rot_error(want_rot, rot)).max())
    if not worst <= IK_TOL:
        raise RuntimeError(f"surface start: inverse kinematics is {worst:.2e} off, above {IK_TOL}")
    if (q < JOINT_LIMITS[:, 0]).any() or (q > JOINT_LIMITS[:, 1]).any():
        raise RuntimeError("surface start: a joint is outside its limits")
    return q


def foot_centre(p: stamp_lab.StampParams, tcp_pos, tcp_rot, inhand_xz) -> np.ndarray:
    """(N, 3) centre of the round foot for a stamp at `inhand_xz` (m, hand x and z)."""
    if p.foot != "round":
        raise stamp_lab.StampConfigError("the surface starts are written for the round stamp")
    local = np.stack(
        [inhand_xz[:, 0], np.zeros(len(inhand_xz)), inhand_xz[:, 1] + p.ball_depth], -1
    )
    return tcp_pos + (tcp_rot @ local[..., None])[..., 0]


def surface_joints(p: stamp_lab.StampParams, joint_pos, inhand_xz, foot_xy) -> np.ndarray:
    """Arm joints (N, 7) with the hand turned as at `joint_pos` and the foot `SURFACE_GAP` above
    the surface at `foot_xy` (N, 2)."""
    joint_pos, inhand_xz = np.asarray(joint_pos, float), np.asarray(inhand_xz, float)
    pos, rot = tcp_pose(joint_pos)
    lever = foot_centre(p, pos, rot, inhand_xz) - pos
    z = np.full(len(pos), p.surface_top + p.foot_radius + SURFACE_GAP)
    return solve_ik(joint_pos, np.concatenate([foot_xy, z[:, None]], -1) - lever, rot)


# ------------------------------------------------------------------ episodes
def surface_start(seed: int) -> bool:
    """D49(a): a tilt episode of an odd seed starts at the surface."""
    return int(seed) % 2 == 1


def episodes(first_seed: int, n: int, p: stamp_lab.StampParams) -> dict[str, np.ndarray]:
    """`n` episodes from seed `first_seed` on (train or val block only), one row each:

    seed | joint_pos (N, 7), T7's held start | tilt_joint_pos (N, 7), where a tilt starts |
    surface (N,) bool | inhand_xz (N, 2) | mass (N,) | task (N, 5) axis x, y, angle, f_min, f_max"""
    stamp_lab.check_seed(first_seed)
    stamp_lab.check_seed(first_seed + n - 1)
    eps = [stamp_lab.draw_episode(first_seed + i, p) for i in range(n)]
    out = {
        "seed": np.array([e.seed for e in eps]),
        "joint_pos": np.array([e.joint_pos for e in eps]),
        "inhand_xz": np.array([e.inhand_xz for e in eps]),
        "mass": np.array([e.mass for e in eps]),
        "task": np.array([(*e.axis_xy, e.angle, *e.band) for e in eps]),
        "surface": np.array([surface_start(e.seed) for e in eps]),
    }
    out["tilt_joint_pos"] = out["joint_pos"].copy()
    rows = np.flatnonzero(out["surface"])
    if len(rows):
        xy = np.array(p.press_xy) + np.array(
            [
                splits.rng_for(int(s), "stamp_tilt_start").uniform(-SURFACE_XY, SURFACE_XY, 2)
                for s in out["seed"][rows]
            ]
        )
        out["tilt_joint_pos"][rows] = surface_joints(
            p, out["joint_pos"][rows], out["inhand_xz"][rows], xy
        )
    return out


def tilt_envs(mode: str, n: int) -> np.ndarray:
    """(N,) bool: which envs tilt. `press` / `tilt`: none / all; `mixed`: the odd ones."""
    if mode == MIXED:
        return np.arange(n) % 2 == 1
    if mode not in PRIMITIVES:
        raise KeyError(f"mode must be one of {(*PRIMITIVES, MIXED)}, got {mode!r}")
    return np.full(n, mode == "tilt")


# ------------------------------------------------------------------ the scorer's extra columns
def final_columns(state: dict, ref_pos, ref_quat, axis_xy) -> dict:
    """Object motion at the scored step (numpy or torch rows): displacement, rotation, the part of
    the rotation off the tilt axis, and the raw state of the press."""
    rv = primitive_eval.tilt_rotvec(state, ref_quat)
    on = rv[:, 0] * axis_xy[:, 0] + rv[:, 1] * axis_xy[:, 1]
    off2 = (rv * rv).sum(-1) - on * on
    return {
        "disp": primitive_eval._norm(state["obj_pos"] - ref_pos),
        "rot": primitive_eval._norm(rv),
        "tilt": on,
        "off_axis": (off2 * (off2 > 0)) ** 0.5,
        "force": state["normal_force"],
        "held_now": primitive_eval.held(state),
    }


def summary_columns(cols: dict) -> dict:
    """Median / p95 of the final columns over full-length episodes, and success split by start."""
    ok = np.asarray(cols["success"], bool) & ~np.asarray(cols["early"], bool)
    full = ~np.asarray(cols["early"], bool)
    out = {"final": {}, "by_start": {}}
    for k in ("disp", "rot", "off_axis", "force"):
        v = np.abs(np.asarray(cols[k], float)[full])
        out["final"][k] = (
            {"median": float(np.median(v)), "p95": float(np.percentile(v, 95))} if v.size else None
        )
    surface = np.asarray(cols["surface"], bool)
    for name, m in (("air", ~surface), ("surface", surface)):
        if m.any():
            disp = np.asarray(cols["disp"], float)[m & full]
            out["by_start"][name] = {
                "episodes": int(m.sum()),
                "successes": int(ok[m].sum()),
                "early": int((~full[m]).sum()),
                "disp_median_m": float(np.median(disp)) if disp.size else None,
            }
    return out
