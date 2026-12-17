"""Primitive vocabulary v0 and the post-condition checkers (PLAN.md §4.3).

Every checker reads ONLY a :class:`SimState` snapshot (privileged simulator state,
world frame, metres / seconds / newtons, quaternions in Isaac Lab 3.0's
``(x, y, z, w)`` order), so the same code labels Isaac Lab episodes and the
offline fake.

Tolerances are the §4.3 starting values. Changing one is a W1 decision that is
logged in ``DECISIONS.md`` (D9 records the definitional choices made here: what
"held" means, which frame each displacement is measured in).

Phase 0 needs lift (grasp folded in), transport, tilt, press and push; those five
have checkers. The other vocabulary entries are listed (their multi-hot slot and
parameter slots exist, so the schema does not change when they arrive) but asking
for their checker raises ``NotImplementedError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- #
# Vocabulary. The ORDER is the multi-hot / weights slot order and is frozen by the
# schema version: append, never reorder. ``null`` is the all-zeros vector.
# --------------------------------------------------------------------------- #
VOCAB: tuple[str, ...] = (
    "reach", "grasp", "release", "lift", "transport", "place",
    "push", "pull", "rotate", "tilt", "press",
)
PHASE0: tuple[str, ...] = ("lift", "transport", "tilt", "press", "push")
NULL = "null"

# Parameters per primitive, in slot order. Directions/axes are unit vectors in the
# world frame; angles in radians; forces in newtons.
PARAMS: dict[str, tuple[str, ...]] = {
    "reach": ("x", "y", "z", "approach_x", "approach_y", "approach_z"),
    "grasp": ("object_id",),
    "release": (),
    "lift": ("height",),
    "transport": ("target_x", "target_y", "target_z"),
    "place": ("center_x", "center_y", "center_z", "half_x", "half_y"),
    "push": ("dir_x", "dir_y", "distance"),
    "pull": ("dir_x", "dir_y", "dir_z", "distance"),
    "rotate": ("axis_x", "axis_y", "axis_z", "angle"),
    "tilt": ("axis_x", "axis_y", "angle"),
    "press": ("point_x", "point_y", "point_z", "force_min", "force_max"),
}
assert tuple(PARAMS) == VOCAB

PARAM_OFFSETS: dict[str, int] = {}
_off = 0
for _p in VOCAB:
    PARAM_OFFSETS[_p] = _off
    _off += len(PARAMS[_p])
PARAM_DIM = _off
PARAM_NAMES: list[str] = [f"{p}.{n}" for p in VOCAB for n in PARAMS[p]]

# --------------------------------------------------------------------------- #
# Tolerances: PLAN.md §4.3 starting values (W1 may tune before S1; log in DECISIONS.md).
# --------------------------------------------------------------------------- #
TOL = {
    "reach_pos": 0.02,          # m
    "reach_angle_deg": 10.0,    # deg
    "grasp_hold_s": 0.5,        # s, object moves with the end-effector
    "release_clear_s": 0.3,     # s, no contact with the object
    "lift_height": 0.01,        # m, raised by the height +-1 cm
    "transport_pos": 0.03,      # m, within 3 cm of the target position
    "push_rel": 0.20,           # moved by the distance +-20 %
    "push_lateral": 0.02,       # m, lateral error under 2 cm
    "pull_rel": 0.20,
    "rotate_angle_deg": 10.0,
    "tilt_angle_deg": 10.0,     # deg, tilted by the angle +-10 deg
    "press_hold_s": 0.5,        # s, normal force inside the band for >= 0.5 s
}

# "Held" (D9): gripper commanded closed, the finger opening stopped AT the object
# (not closed on nothing, not still closing through it), and the object centre within
# HELD_TOL of the TCP. HELD_TOL is the same 5 cm the stock lift eval uses
# (isaaclab/lift_eval.py, t_f9cbc7ce).
HELD_TOL = 0.05             # m, object centre to the Franka TCP
MIN_GRASP_WIDTH = 0.005     # m, finger opening below this = closed on nothing
GRASP_WIDTH_SLACK = 0.005   # m, opening may exceed the object's width by this much


@dataclass
class SimState:
    """One privileged-state snapshot, world frame, taken after a control step.

    ``contact_force`` is the net contact force on the fingertips (N, world frame);
    the press checker reads its +z component (the table normal), UNLESS ``press_force`` is
    set: the normal force (N) on the pressed surface where the load goes through a held tool
    (T7's stamp), from that task's ``isaaclab/force.PressForceSource``. A net fingertip force
    would contain the grip on the tool, which must not count as a press; T7's adapter puts the
    SURFACE's force on the held tool in ``contact_force`` instead (DECISIONS.md D47).
    """

    t: float
    ee_pos: np.ndarray                 # (3,) TCP position
    ee_quat: np.ndarray                # (4,) x, y, z, w
    gripper_width: float               # m, finger opening (sum of both fingers)
    gripper_closed: bool               # last gripper COMMAND was "close"
    obj_pos: np.ndarray                # (3,)
    obj_quat: np.ndarray               # (4,) x, y, z, w
    obj_lin_vel: np.ndarray            # (3,)
    contact_force: np.ndarray          # (3,) N on the fingertips
    joint_pos: np.ndarray = field(default_factory=lambda: np.zeros(9))
    joint_vel: np.ndarray = field(default_factory=lambda: np.zeros(9))
    table_z: float = 0.0               # table surface height, world frame
    object_width: float = 0.048        # m, object extent across the fingers (DexCube @0.8)
    press_force: float | None = None   # N, load through a held tool (None: fingertips press)


def held(s: SimState) -> bool:
    return (bool(s.gripper_closed)
            and MIN_GRASP_WIDTH <= s.gripper_width <= s.object_width + GRASP_WIDTH_SLACK
            and float(np.linalg.norm(s.obj_pos - s.ee_pos)) <= HELD_TOL)


# --------------------------------------------------------------------------- #
# Quaternion helpers, (x, y, z, w) order.
# --------------------------------------------------------------------------- #
def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=float)


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv, dtype=float)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = rv / angle
    s = math.sin(angle / 2)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2)])


def rotvec_from_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    if q[3] < 0:  # shortest rotation
        q = -q
    v = q[:3]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.zeros(3)
    angle = 2 * math.atan2(s, q[3])
    return v / s * angle


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([v[0], v[1], v[2], 0.0])
    return quat_mul(quat_mul(q, qv), quat_conj(q))[:3]


# --------------------------------------------------------------------------- #
# Parameter packing.
# --------------------------------------------------------------------------- #
def pack_params(params: dict[str, dict[str, float]]) -> np.ndarray:
    """``{"lift": {"height": 0.1}, ...}`` -> the flat (PARAM_DIM,) vector, 0 for
    every slot of an inactive primitive (masked by ``active_primitives``)."""
    out = np.zeros(PARAM_DIM, dtype=np.float32)
    for prim, values in params.items():
        names = PARAMS[prim]
        if set(values) != set(names):
            raise ValueError(f"{prim}: expected params {names}, got {sorted(values)}")
        off = PARAM_OFFSETS[prim]
        for i, n in enumerate(names):
            out[off + i] = float(values[n])
    return out


def unpack_params(vec: np.ndarray, prim: str) -> dict[str, float]:
    off = PARAM_OFFSETS[prim]
    return {n: float(vec[off + i]) for i, n in enumerate(PARAMS[prim])}


def validate_params(prim: str, p: dict[str, float]) -> None:
    """Reject parameters a checker cannot score (wrong keys, non-unit axes, empty bands)."""
    if set(p) != set(PARAMS[prim]):
        raise ValueError(f"{prim}: expected params {PARAMS[prim]}, got {sorted(p)}")
    if any(not math.isfinite(float(v)) for v in p.values()):
        raise ValueError(f"{prim}: non-finite parameter in {p}")
    if prim == "lift" and p["height"] <= 0:
        raise ValueError("lift: height must be > 0")
    if prim in ("push", "tilt"):
        n = math.hypot(p["axis_x" if prim == "tilt" else "dir_x"], p["axis_y" if prim == "tilt" else "dir_y"])
        if abs(n - 1.0) > 1e-3:
            raise ValueError(f"{prim}: horizontal direction/axis must be a unit vector, |v|={n:.4f}")
    if prim == "push" and p["distance"] <= 0:
        raise ValueError("push: distance must be > 0")
    if prim == "press" and not 0 <= p["force_min"] < p["force_max"]:
        raise ValueError("press: need 0 <= force_min < force_max")


# --------------------------------------------------------------------------- #
# Post-condition checkers. ``start(state)`` is called on the step the primitive
# becomes active (its reference: start height, start orientation, start position);
# ``update(state)`` returns whether the post-condition holds NOW. Time-window
# conditions (press) keep their own clock from ``state.t``.
# --------------------------------------------------------------------------- #
class Checker:
    name = ""

    def __init__(self, params: dict[str, float]):
        validate_params(self.name, params)
        self.p = dict(params)
        self.ref: SimState | None = None

    def start(self, s: SimState) -> None:
        self.ref = s

    def update(self, s: SimState) -> bool:
        if self.ref is None:
            raise RuntimeError(f"{self.name}: update() before start()")
        return bool(self._check(s))

    def _check(self, s: SimState) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    # diagnostic error (metres / radians / newtons), for logs and tests
    def error(self, s: SimState) -> float:
        return float("nan")


class Lift(Checker):
    """Held object raised by ``height`` +-1 cm, measured from its height when lift
    became active (grasp is folded in, so the object may still be on the table then)."""

    name = "lift"

    def _check(self, s):
        return held(s) and self.error(s) <= TOL["lift_height"]

    def error(self, s):
        return abs((s.obj_pos[2] - self.ref.obj_pos[2]) - self.p["height"])


class Transport(Checker):
    """Held object within 3 cm of the target position (3-D, world frame)."""

    name = "transport"

    def _target(self):
        return np.array([self.p["target_x"], self.p["target_y"], self.p["target_z"]])

    def _check(self, s):
        return held(s) and self.error(s) <= TOL["transport_pos"]

    def error(self, s):
        return float(np.linalg.norm(s.obj_pos - self._target()))


class Tilt(Checker):
    """Held object tilted by ``angle`` +-10 deg about the horizontal ``axis``: the
    object's rotation since tilt became active, projected on the axis."""

    name = "tilt"

    def tilt_angle(self, s) -> float:
        rel = quat_mul(s.obj_quat, quat_conj(self.ref.obj_quat))
        axis = np.array([self.p["axis_x"], self.p["axis_y"], 0.0])
        return float(np.dot(rotvec_from_quat(rel), axis))

    def _check(self, s):
        return held(s) and self.error(s) <= math.radians(TOL["tilt_angle_deg"])

    def error(self, s):
        return abs(self.tilt_angle(s) - self.p["angle"])


class Push(Checker):
    """Unheld object moved along the horizontal direction by ``distance`` +-20 %,
    lateral error under 2 cm; both measured in the table (xy) plane from where the
    object was when push became active."""

    name = "push"

    def components(self, s) -> tuple[float, float]:
        d = (s.obj_pos - self.ref.obj_pos)[:2]
        u = np.array([self.p["dir_x"], self.p["dir_y"]])
        along = float(np.dot(d, u))
        lateral = float(np.linalg.norm(d - along * u))
        return along, lateral

    def _check(self, s):
        along, lateral = self.components(s)
        dist = self.p["distance"]
        return (not held(s)) and abs(along - dist) <= TOL["push_rel"] * dist and lateral < TOL["push_lateral"]

    def error(self, s):
        return abs(self.components(s)[0] - self.p["distance"])


class Press(Checker):
    """Normal force (+z, the table normal) on the fingertips, or through the held tool
    (``SimState.press_force``), inside
    ``[force_min, force_max]`` continuously for >= 0.5 s. The surface point is the
    expert's target; the §4.3 post-condition is the force band only."""

    name = "press"

    def __init__(self, params):
        super().__init__(params)
        self.in_band_since: float | None = None

    def start(self, s):
        super().start(s)
        self.in_band_since = None

    def normal_force(self, s) -> float:
        return float(s.contact_force[2] if s.press_force is None else s.press_force)

    def _check(self, s):
        f = self.normal_force(s)
        if self.p["force_min"] <= f <= self.p["force_max"]:
            if self.in_band_since is None:
                self.in_band_since = s.t
            # held from the first in-band sample to now (>= 0.5 s of samples)
            return (s.t - self.in_band_since) >= TOL["press_hold_s"] - 1e-9
        self.in_band_since = None
        return False

    def error(self, s):
        f = self.normal_force(s)
        return max(0.0, self.p["force_min"] - f, f - self.p["force_max"])


CHECKERS: dict[str, type[Checker]] = {c.name: c for c in (Lift, Transport, Tilt, Push, Press)}
assert set(CHECKERS) == set(PHASE0)


def make_checker(prim: str, params: dict[str, float]) -> Checker:
    if prim not in VOCAB:
        raise KeyError(f"unknown primitive {prim!r}")
    if prim not in CHECKERS:
        raise NotImplementedError(f"{prim}: post-condition not implemented in Phase 0 (PLAN.md §9.2)")
    return CHECKERS[prim](params)


def multi_hot(active) -> np.ndarray:
    v = np.zeros(len(VOCAB), dtype=np.float32)
    for p in active:
        v[VOCAB.index(p)] = 1.0
    return v


def weights_vec(weights: dict[str, float]) -> np.ndarray:
    v = np.zeros(len(VOCAB), dtype=np.float32)
    for p, w in weights.items():
        v[VOCAB.index(p)] = float(w)
    return v
