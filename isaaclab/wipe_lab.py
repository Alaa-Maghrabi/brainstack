"""Pilot B wipe scene — the Isaac-Lab-FREE half (stdlib + numpy + `synergy/`; torch optional).

Wipe = press + push (PLAN.md 9.3): the closed fingertips press on a flat surface and slide
along a straight path of at least 20 cm, sweeping an unheld object ahead of them. That pair is
HELD OUT (DECISIONS.md D18): this scene is for scripted scene checks and, once
PREREGISTRATION.md is approved, for the test_compound arms. No policy, fusion weight or
operator is trained, tuned, chosen or scored on it, and no val set is made from it.

What is decided and tested here without Kit:

  * `WipeSceneParams` / `VARIANTS`: every scene parameter (surface, path ranges, the swept
    object, start ranges, the scripted wipe). A variant is one named set; the test_compound
    wipe can get its own variant when the preregistration fixes it, without touching the code
  * the success function: `path_progress` -> `advance` (one control step) / `coverage` (an
    episode) -> `wipe_success`: the contact normal force is inside [f_lo, f_hi] over at least
    80 % of the path length (160 of the path's 200 cells). The force BAND is an open preregistration field: it has NO
    default anywhere, and every function that needs it raises `WipeConfigError` when it is
    missing (`require_force_band`). The force is `force.normal_force` (isaaclab/force.py)
  * the start state: `draw_start` (from the seed alone) -> `realise` (with the TCP pose the
    simulator's forward kinematics gives) -> `WipeStartState`, saved under a content id by
    `WipeStartStore`. Every arm restores the SAME saved state (`wipe_mdp.restore`)
  * `settle_start_state`: the step and reset that go before EVERY scored episode
  * the wipe's primitive parameters (`wipe_plan`: press point and band, push direction and
    distance) and the time-indexed scripted reference (`reference`) that `wipe_check.py` tracks
  * the GPU check's verdict (`evaluate_check`)

Frames: positions are env-local (relative to the env origin, = the robot root frame; the table
top is z = 0), metres; quaternions (x, y, z, w).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import MISSING, asdict, dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):  # isaaclab/ siblings, and the tree root for `synergy`
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import primitive_eval  # noqa: E402  (numpy OR torch, no Isaac Lab)
import primitive_lab as lab  # noqa: E402
from pour_lab import _quat_err, _r, _rt  # noqa: E402  (rounding of saved states, q = -q)
from synergy import primitives, splits, start_states  # noqa: E402

TASK = "Isaac-Synergy-Wipe-Franka-v0"
EMBODIMENT = "franka"
COMPOUND = ("press", "push")  # the held-out pair (synergy/compound_split.json)
CHECK_SPLIT = "none"  # a scene check uses no data split (DECISIONS.md D23 f, D24)
HELD_OUT_SPLIT = "test_compound"
PREREG = "none"  # PREREGISTRATION.md is a draft (DECISIONS.md D7, D17)
RESTORE_TOL = 1.0e-5  # m / rad / quaternion component: acceptance of a restored start state

# PLAN.md 9.3, fixed: "a path of at least 20 cm", "over at least 80% of the path". These are
# not preregistration fields and not scene parameters.
MIN_PATH_LENGTH = 0.20  # m
MIN_PATH_FRACTION = 0.80
# The path is scored in equal cells (1 mm each on a 20 cm path), so success is decided on an
# integer count, as the pour's is on a bead count.
PATH_CELLS = 200
REQUIRED_CELLS = math.ceil(MIN_PATH_FRACTION * PATH_CELLS - 1e-9)  # 160

# ---- Franka facts (the robot-specific numbers; a Z1 build brings its own) ----------------
# TCP height above the surface at which the closed fingertips touch it, tool vertical.
# Measured by the contact-force check (t_4c690eba: 8.94 mm in 16 envs).
TCP_CONTACT_HEIGHT = 0.00894
# From the TCP to the front of the closed fingers along the hand's x (the wipe direction).
# Measured by wipe_check.py: TCP to object centre while pushing, minus half the object.
TOOL_FRONT = 0.0095
TOOL_DOWN_XYZW = (1.0, 0.0, 0.0, 0.0)  # hand z = world -z, hand x = world x


class WipeConfigError(ValueError):
    """A required wipe setting is missing or out of range (the force band above all)."""


# --------------------------------------------------------------------------- #
# Scene parameters
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WipeSceneParams:
    """One variant of the wipe scene. Robot-free on purpose (lengths, masses, ranges): the
    Franka-specific numbers (hold pose, TCP, contact height) stay in `primitive_lab.py` and
    in the constants above, so the same variant can be built around the Z1."""

    name: str
    # ---- surface: a KINEMATIC rigid slab lying on the table. A rigid body, not a static
    # collider, so that the finger sensors can filter against it (isaaclab/README.md
    # "Contact force"). 2 cm thick like the plate the force check validated, but SMOOTH:
    # at that plate's friction of 1.0 the pushed fingertips jam and hop (0 to 125 N measured),
    # at 0.4 they slide (friction 0.45 of the normal force with the fingers' own 0.5)
    surface_size: tuple[float, float, float] = (0.50, 0.60, 0.02)
    surface_pos: tuple[float, float, float] = (0.52, 0.0, 0.01)
    surface_friction: float = 0.4
    surface_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)  # outward, world frame
    # ---- the path: a straight segment on the surface, drawn per start state
    path_length_range: tuple[float, float] = (0.20, 0.24)  # m, never below MIN_PATH_LENGTH
    path_start_x: tuple[float, float] = (0.36, 0.42)
    path_start_y: tuple[float, float] = (-0.08, 0.08)
    path_yaw_range: tuple[float, float] = (-math.pi / 6, math.pi / 6)  # direction, about +x
    path_lateral_tol: float = 0.02  # m: a TCP further than this from the line is off the path
    edge_margin: float = 0.02  # m the path and the object keep from the surface's edge
    # ---- which sample of the force decides "in band" at a control step: `force.normal_force`'s
    # `reduce` ("last" = the newest physics step, the value the press post-condition reads)
    force_reduce: str = "last"
    # ---- the swept object: an UNHELD box lying on the path ahead of the fingertips (the
    # object of the push post-condition, PLAN.md 4.3 #7). About as wide as the two closed
    # fingers, long along the path: a 5 cm square box turned away from them (4 cm sideways)
    object_size: tuple[float, float, float] = (0.04, 0.025, 0.025)
    object_mass_range: tuple[float, float] = (0.08, 0.20)  # kg
    object_friction: float = 0.8
    object_ahead: float = 0.06  # m, object centre ahead of the path's start, along the path
    object_lateral_noise: float = 0.005  # m, uniform, across the path
    object_yaw_noise: float = 0.15  # rad, uniform, about the path direction
    object_clearance: float = 0.0  # m above the surface at the start: it rests on it
    # ---- start state
    joint_noise: float = 0.05  # rad, uniform per arm joint around the hold pose
    # ---- the scripted wipe (scene checks only)
    pre_height: float = 0.04  # m above the contact height: where the descent starts
    press_depth: float = 0.0025  # m commanded below the contact height
    slide_speed: float = 0.05  # m/s along the path
    episode_s: float = 20.0

    # derived
    @property
    def surface_top(self) -> float:
        return self.surface_pos[2] + self.surface_size[2] / 2

    @property
    def object_width(self) -> float:
        """Extent across the fingers (m): `primitives.held`'s object width."""
        return self.object_size[1]

    def _corners(self):
        """Every extreme a draw can reach: (start xy, yaw, length)."""
        for x in self.path_start_x:
            for y in self.path_start_y:
                for yaw in self.path_yaw_range:
                    yield np.array([x, y]), yaw, self.path_length_range[1]

    def problems(self) -> list[str]:
        out = []
        lo, hi = self.path_length_range
        if not MIN_PATH_LENGTH - 1e-12 <= lo <= hi:
            out.append(f"path_length_range {self.path_length_range} goes below {MIN_PATH_LENGTH} m")
        if self.force_reduce not in ("last", "mean", "min", "max"):
            out.append(f"force_reduce {self.force_reduce!r} is not last, mean, min or max")
        if abs(float(np.linalg.norm(self.surface_normal)) - 1.0) > 1e-9:
            out.append("surface_normal is not a unit vector")
        if self.object_size[1] > 2 * lab.FINGER_OPEN:
            out.append("the object is wider than the open gripper")
        if not 0 < self.object_ahead:
            out.append("object_ahead must be > 0: the object starts ahead of the fingertips")
        half = np.asarray(self.surface_size[:2]) / 2 - self.edge_margin
        centre = np.asarray(self.surface_pos[:2])
        reach = float(np.hypot(*self.object_size[:2])) / 2 + self.object_lateral_noise
        for start, yaw, length in self._corners():
            u = np.array([math.cos(yaw), math.sin(yaw)])
            for name, point, pad in (
                ("path start", start, 0.0),
                ("path end", start + length * u, 0.0),
                ("swept object", start + (length + self.object_ahead) * u, reach),
            ):
                if (np.abs(point - centre) + pad > half + 1e-9).any():
                    out.append(
                        f"{name} leaves the surface for start {start.tolist()}, yaw {yaw:.3f}"
                    )
                    break
        return out


# The Pilot B scene. NOT the preregistered test_compound wipe: when PREREGISTRATION.md fixes
# that one, add its variant here (and its force band in the prereg, never in this file).
VARIANTS: dict[str, WipeSceneParams] = {"pilot_b_v0": WipeSceneParams(name="pilot_b_v0")}
DEFAULT_VARIANT = "pilot_b_v0"


def variant(name: str = DEFAULT_VARIANT) -> WipeSceneParams:
    if name not in VARIANTS:
        raise WipeConfigError(f"unknown wipe variant {name!r}; one of {sorted(VARIANTS)}")
    p = VARIANTS[name]
    bad = p.problems()
    if bad:
        raise WipeConfigError(f"wipe variant {name!r}: " + "; ".join(bad))
    return p


def dr_is_id_only(p: WipeSceneParams) -> list[str]:
    """Empty when the object's mass and friction stay inside the ID partition of
    `synergy/splits.py` (test_shift's masses and frictions are held out)."""
    out = []
    m_lo, m_hi = splits.DR_ID["object_mass"]
    if p.object_mass_range[0] < m_lo - 1e-9 or p.object_mass_range[1] > m_hi + 1e-9:
        out.append(f"object mass {p.object_mass_range} kg leaves the ID range {(m_lo, m_hi)}")
    f_lo, f_hi = splits.DR_ID["object_friction"]
    if not f_lo <= p.object_friction <= f_hi:
        out.append(f"object friction {p.object_friction} outside the ID range {(f_lo, f_hi)}")
    return out


# --------------------------------------------------------------------------- #
# Success: the normal force is in the band over >= 80 % of the path. numpy OR torch.
# --------------------------------------------------------------------------- #
def require_force_band(band) -> tuple[float, float]:
    """(f_lo, f_hi) in newtons, or `WipeConfigError`. There is no default: the band is an
    open preregistration field (PREREGISTRATION.md "Contact-force band: ____ N to ____ N")."""
    if band is None or band is MISSING:
        raise WipeConfigError(
            "wipe success needs a contact-force band and none is configured: it is an open "
            "preregistration field with no default. Set `success_force_band = (f_lo, f_hi)`."
        )
    try:
        lo, hi = band
    except (TypeError, ValueError):
        raise WipeConfigError(f"force band {band!r} is not a pair (f_lo, f_hi)") from None
    if any(v is None or v is MISSING or isinstance(v, bool) for v in (lo, hi)):
        raise WipeConfigError(f"force band {band!r}: both f_lo and f_hi are required, no default")
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        raise WipeConfigError(f"force band {band!r} is not a pair of numbers") from None
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise WipeConfigError(f"force band {band!r} is not finite")
    if not 0.0 < lo < hi:
        raise WipeConfigError(
            f"force band {(lo, hi)}: need 0 < f_lo < f_hi (f_lo = 0 would count no contact)"
        )
    return lo, hi


def in_band(force, band):
    """(...,) bool: f_lo <= force <= f_hi. `band` is REQUIRED."""
    lo, hi = require_force_band(band)
    return (force >= lo) & (force <= hi)


def _minmax(a, b):
    if primitive_eval._is_torch(a):
        import torch

        return torch.minimum(a, b), torch.maximum(a, b)
    return np.minimum(a, b), np.maximum(a, b)


def path_progress(tcp_pos, start, direction):
    """(along, lateral) of the TCP on the path, metres: the distance from the path's start
    along its direction, and the distance from the line. `tcp_pos` (..., 2 or 3), `start`
    (2 or 3,), `direction` (2,) unit; only x and y are used (the path lies on the surface)."""
    dx = tcp_pos[..., 0] - float(start[0])
    dy = tcp_pos[..., 1] - float(start[1])
    ux, uy = float(direction[0]), float(direction[1])
    along = dx * ux + dy * uy
    lateral = abs(dx * uy - dy * ux)
    return along, lateral


def cell_centres(length: float, like=None):
    """(PATH_CELLS,) distance of each cell's centre from the path's start (m)."""
    if like is not None and primitive_eval._is_torch(like):
        import torch

        k = torch.arange(PATH_CELLS, device=like.device, dtype=like.dtype)
    else:
        k = np.arange(PATH_CELLS, dtype=float)
    return (k + 0.5) * (float(length) / PATH_CELLS)


def advance(cells, prev_along, prev_ok, along, lateral, force, length, band, p: WipeSceneParams):
    """One control step of the success bookkeeping -> (cells, ok).

    The path is cut into `PATH_CELLS` equal cells. `ok` (...,) says that NOW the normal force
    is inside the band and the TCP is within `path_lateral_tol` of the line. A cell becomes
    covered when the TCP passed its centre between the previous step and this one with `ok`
    true at both ends: a stretch crossed in the air, out of band or off the line covers
    nothing, and can be covered by a later pass. `cells` (..., PATH_CELLS) bool, `prev_along`
    / `prev_ok` (...,) = `along` / `ok` of the previous step (`prev_ok` False at a reset)."""
    ok = in_band(force, band) & (lateral <= p.path_lateral_tol)
    lo, hi = _minmax(prev_along, along)
    centres = cell_centres(length, along)
    passed = (centres >= lo[..., None]) & (centres <= hi[..., None])
    return cells | (passed & (ok & prev_ok)[..., None]), ok


def coverage(along, lateral, force, length, band, p: WipeSceneParams) -> dict:
    """`advance` over one recorded episode ((T,) numpy traces) -> (T,) `covered_cells` (the
    count after each step) and `ok`."""
    along, lateral, force = (np.asarray(a, dtype=float) for a in (along, lateral, force))
    cells = np.zeros(PATH_CELLS, dtype=bool)
    prev_along, prev_ok = np.zeros(()), np.zeros((), dtype=bool)
    count = np.zeros(len(along), dtype=np.int64)
    oks = np.zeros(len(along), dtype=bool)
    for t in range(len(along)):
        cells, prev_ok = advance(
            cells, prev_along, prev_ok, along[t], lateral[t], force[t], length, band, p
        )
        prev_along = along[t]
        count[t], oks[t] = cells.sum(), prev_ok
    return {"covered_cells": count, "ok": oks}


def covered_fraction(covered_cells):
    """Share of the path length passed with the normal force in the band."""
    return covered_cells / float(PATH_CELLS)


def wipe_success(covered_cells, band):
    """In band over >= 80 % of the path (PLAN.md 9.3), decided on the integer cell count.
    `covered_cells` comes from `advance` at the SAME `band`, which is REQUIRED here too: no
    band, no verdict."""
    require_force_band(band)
    return covered_cells >= REQUIRED_CELLS


# --------------------------------------------------------------------------- #
# Start states
# --------------------------------------------------------------------------- #
def check_split(split: str, seed: int, prereg_version: str = PREREG) -> None:
    """A wipe start state belongs to a scene check (`none`, train/val seed block) or, once
    the preregistration is approved, to test_compound. Never to train / val / calib: wipe is
    a held-out pair, and no val set is made from it."""
    if split == CHECK_SPLIT:
        if splits.split_of(int(seed)) not in ("train", "val"):
            raise splits.SplitLeakError(
                f"seed {seed} is outside the train and val seed blocks: a scene check never "
                "uses a calib or test seed (PLAN.md 3 rule 4)"
            )
        return
    if split != HELD_OUT_SPLIT:
        raise splits.SplitLeakError(
            f"wipe is a held-out pair: no {split!r} start state ({CHECK_SPLIT!r} for a scene "
            f"check, {HELD_OUT_SPLIT!r} after the preregistration)"
        )
    splits.check_generation_allowed(split, prereg_version)
    splits.check_seed(split, seed)


def _yaw_quat(yaw: float) -> tuple:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


@dataclass(frozen=True)
class WipeStartDraw:
    """What the seed alone decides. `realise` turns it into a start state once the
    simulator's forward kinematics has given the TCP pose at `joint_pos`."""

    seed: int
    split: str
    variant: str
    joint_pos: tuple[float, ...]  # 7 arm joints + 2 fingers (closed)
    path_start: tuple[float, float, float]  # on the surface
    path_dir: tuple[float, float]  # unit, in the surface plane
    path_length: float
    object_pos: tuple[float, float, float]
    object_quat: tuple[float, float, float, float]
    dr: dict


def draw_start(
    seed: int,
    p: WipeSceneParams,
    split: str = CHECK_SPLIT,
    prereg_version: str = PREREG,
    hold_joint_pos=lab.HOLD_JOINT_POS,
) -> WipeStartDraw:
    check_split(split, seed, prereg_version)
    rng = splits.rng_for(seed, "wipe_start")
    q = np.asarray(hold_joint_pos, dtype=float) + rng.uniform(
        -p.joint_noise, p.joint_noise, len(hold_joint_pos)
    )
    start = np.array([rng.uniform(*p.path_start_x), rng.uniform(*p.path_start_y)])
    yaw = rng.uniform(*p.path_yaw_range)
    length = rng.uniform(*p.path_length_range)
    u = np.array([math.cos(yaw), math.sin(yaw)])
    side = np.array([-u[1], u[0]])
    obj_xy = start + p.object_ahead * u + rng.uniform(-1.0, 1.0) * p.object_lateral_noise * side
    obj_yaw = yaw + rng.uniform(-p.object_yaw_noise, p.object_yaw_noise)
    dr = {
        "object_mass": _r(rng.uniform(*p.object_mass_range)),
        "object_friction": p.object_friction,
        "surface_friction": p.surface_friction,
        "object_size": list(p.object_size),
    }
    return WipeStartDraw(
        seed=int(seed),
        split=split,
        variant=p.name,
        joint_pos=_rt(q) + (0.0, 0.0),
        path_start=(_r(start[0]), _r(start[1]), _r(p.surface_top)),
        path_dir=(_r(u[0]), _r(u[1])),
        path_length=_r(length),
        object_pos=(
            _r(obj_xy[0]),
            _r(obj_xy[1]),
            _r(p.surface_top + p.object_size[2] / 2 + p.object_clearance),
        ),
        object_quat=_rt(_yaw_quat(obj_yaw)),
        dr=dr,
    )


@dataclass(frozen=True)
class WipeStartState:
    """One saved start of a wipe episode: everything `wipe_mdp.restore` writes, and the path."""

    seed: int
    split: str
    embodiment: str
    variant: str
    joint_pos: tuple[float, ...]
    tcp_pos: tuple[float, float, float]  # for the record: forward kinematics at joint_pos
    tcp_quat: tuple[float, float, float, float]
    surface_pos: tuple[float, float, float]
    surface_quat: tuple[float, float, float, float]
    path_start: tuple[float, float, float]
    path_dir: tuple[float, float]
    path_length: float
    object_pos: tuple[float, float, float]
    object_quat: tuple[float, float, float, float]
    dr: dict

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def id(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]

    @classmethod
    def from_json(cls, text: str) -> "WipeStartState":
        d = json.loads(text)
        vectors = {
            k: tuple(d[k])
            for k in (
                "joint_pos", "tcp_pos", "tcp_quat", "surface_pos", "surface_quat",
                "path_start", "path_dir", "object_pos", "object_quat",
            )
        }  # fmt: skip
        return cls(
            seed=int(d["seed"]),
            split=d["split"],
            embodiment=d["embodiment"],
            variant=d["variant"],
            path_length=float(d["path_length"]),
            dr=d["dr"],
            **vectors,
        )


def realise(draw: WipeStartDraw, tcp_pos, tcp_quat, p: WipeSceneParams) -> WipeStartState:
    """The start state of a draw, given the env-local TCP pose at `draw.joint_pos`."""
    tcp_quat = np.asarray(tcp_quat, dtype=float)
    return WipeStartState(
        seed=draw.seed,
        split=draw.split,
        embodiment=EMBODIMENT,
        variant=draw.variant,
        joint_pos=draw.joint_pos,
        tcp_pos=_rt(np.asarray(tcp_pos, dtype=float)),
        tcp_quat=_rt(tcp_quat / np.linalg.norm(tcp_quat)),
        surface_pos=_rt(p.surface_pos),
        surface_quat=(0.0, 0.0, 0.0, 1.0),
        path_start=draw.path_start,
        path_dir=draw.path_dir,
        path_length=draw.path_length,
        object_pos=draw.object_pos,
        object_quat=draw.object_quat,
        dr=dict(draw.dr),
    )


class WipeStartStore(start_states.StartStateStore):
    """`<root>/<id>.json`, one file per wipe start state, written once, never edited."""

    def load(self, state_id: str) -> WipeStartState:
        s = WipeStartState.from_json(self.path(state_id).read_text())
        if s.id != state_id:
            raise RuntimeError(f"start state file {state_id} hashes to {s.id}: edited after saving")
        return s


READBACK_KEYS = ("joint_pos", "object_pos", "object_quat", "surface_pos", "surface_quat")


def state_arrays(s: WipeStartState) -> dict:
    return {k: np.asarray(getattr(s, k), dtype=float) for k in READBACK_KEYS}


def restore_errors(saved, readback: dict) -> dict:
    """Max abs deviation per quantity of a read-back state (`READBACK_KEYS` arrays, env-local)
    from a saved one (a `WipeStartState` or another read-back)."""
    ref = state_arrays(saved) if isinstance(saved, WipeStartState) else saved
    out = {}
    for k in READBACK_KEYS:
        a, b = np.asarray(ref[k], dtype=float), np.asarray(readback[k], dtype=float)
        if a.shape != b.shape:
            raise ValueError(f"{k}: saved shape {a.shape}, read back {b.shape}")
        out[k] = _quat_err(a, b) if k.endswith("quat") else float(np.abs(a - b).max())
    return out


def assert_restored(saved, readback: dict, tol: float = RESTORE_TOL) -> dict:
    errs = restore_errors(saved, readback)
    bad = {k: v for k, v in errs.items() if not v <= tol}
    if bad:
        raise RuntimeError(f"wipe start state not restored: {bad} (tol {tol})")
    return errs


# --------------------------------------------------------------------------- #
# Before EVERY scored episode: one hold step, then a reset
# --------------------------------------------------------------------------- #
# The first control step after a reset can move the box by 0.4 to 0.8 mm: after the process's
# first reset, after a switch to another state, and after a plain reset of the SAME, already
# settled state when the episode before it moved the box (`t_53777b87`: 3 of 4 episodes at seed
# 7, 0 of 4 at seed 0). After reset, hold step, reset it moves by about 5e-7 m. So this goes
# before every scored episode, not only after a switch. The cause is not known. Tolerances
# written down before the first run judged by them (DECISIONS.md D43, D45).
SETTLE_TOL_POS = 1.0e-5  # m the box may move in the first step after `settle_start_state`
SETTLE_TOL_QUAT = 1.0e-4  # quaternion component, same step (normal: up to 9e-6)
MIN_SETTLE_SWITCHES = 4  # start-state switches a scene check must cover


def first_step_problems(label: str, moved: dict | None) -> list[str]:
    """Failed criteria of a scored episode's FIRST control step: `moved` (`restore_errors` of the
    read-backs before and after it) must show the box where it was. Missing or NaN fails."""
    problems = []
    for key, tol in (("object_pos", SETTLE_TOL_POS), ("object_quat", SETTLE_TOL_QUAT)):
        v = (moved or {}).get(key)
        if v is None or not v <= tol:  # a NaN fails too
            problems.append(f"{label}: the first step moved {key} by {v}, above {tol}")
    return problems


def settle_start_state(env, hold_action, install=None, watch=None):
    """Make the env ready for ONE scored episode -> (obs, info, moved).

    `install()` (optional) makes a new state the env's start state. Then: reset, ONE step of
    `hold_action`, reset. Call it before EVERY scored episode, also when the start state stays
    the same (an episode that moved the box brings the jump back), and start the episode from
    the returned observation, with no further reset. `watch()` (optional) returns a read-back: `moved` is then what the hold step moved
    (`restore_errors`), else None. `wipe_mdp.settle_start_state` is the one to call."""
    if install is not None:
        install()
    env.reset()
    before = watch() if watch is not None else None
    env.step(hold_action)
    moved = restore_errors(before, watch()) if watch is not None else None
    obs, info = env.reset()
    return obs, info, moved


def switch_seeds(seed: int, n: int = MIN_SETTLE_SWITCHES - 1) -> list[int]:
    """`n` other scene-check seeds next to `seed` (train / val blocks only)."""
    out, k = [], 1
    while len(out) < n:
        for s in (seed + k, seed - k):
            if s >= 0 and splits.split_of(s) in ("train", "val") and len(out) < n:
                out.append(s)
        k += 1
    return out


def evaluate_settle(switches: list | None) -> list[str]:
    """Failed criteria of the start-state switches of a wipe check (empty = pass): after
    `settle_start_state` the env is at the saved state, and its next step leaves the box."""
    switches = switches or []
    problems = []
    if len(switches) < MIN_SETTLE_SWITCHES:
        problems.append(
            f"settle: {len(switches)} start-state switches, needs {MIN_SETTLE_SWITCHES}"
        )
    for s in switches:
        restored = s.get("restored") or {}
        if not restored or not all(v <= RESTORE_TOL for v in restored.values()):
            problems.append(f"settle (seed {s.get('seed')}): not at the saved state ({restored})")
        problems += first_step_problems(
            f"settle (seed {s.get('seed')})", s.get("moved_after_settle")
        )
    return problems


# --------------------------------------------------------------------------- #
# The wipe as primitive parameters, and the scripted reference of the scene check
# --------------------------------------------------------------------------- #
def push_distance(s: WipeStartState, p: WipeSceneParams, tool_front: float = TOOL_FRONT) -> float:
    """How far the object moves when the TCP runs the whole path (m): the path length minus
    the gap the fingertips close before they reach the object's rear face."""
    start, u = np.asarray(s.path_start[:2]), np.asarray(s.path_dir)
    ahead = float((np.asarray(s.object_pos[:2]) - start) @ u)
    return s.path_length - (ahead - p.object_size[0] / 2 - tool_front)


def wipe_plan(s: WipeStartState, p: WipeSceneParams, band, tool_front: float = TOOL_FRONT) -> dict:
    """The compound's primitive parameters for one start state (`primitives.PARAMS` names,
    env-local frame): press at the path's start with the force band, push along the path by
    `push_distance`. `band` is REQUIRED (it is press's `force_min` / `force_max`)."""
    lo, hi = require_force_band(band)
    plan = {
        "press": {
            "point_x": float(s.path_start[0]),
            "point_y": float(s.path_start[1]),
            "point_z": float(s.path_start[2]),
            "force_min": lo,
            "force_max": hi,
        },
        "push": {
            "dir_x": float(s.path_dir[0]),
            "dir_y": float(s.path_dir[1]),
            "distance": float(push_distance(s, p, tool_front)),
        },
    }
    for prim, params in plan.items():
        primitives.validate_params(prim, params)
    return plan


def wipe_quat(path_dir) -> np.ndarray:
    """TCP orientation of the wipe: tool down, the hand's x along the path (the fingers close
    across it, so their flat sides lead)."""
    yaw = math.atan2(path_dir[1], path_dir[0])
    return primitives.quat_mul(np.asarray(_yaw_quat(yaw)), np.asarray(TOOL_DOWN_XYZW))


@dataclass(frozen=True)
class WipeSchedule:
    """Control steps (50 Hz) of the scripted wipe: fixed in time, no feedback from the force."""

    settle: int = 25
    approach: int = 100  # to `pre_height` above the path's start, tool down
    descend: int = 75
    press_hold: int = 75  # 1.5 s: the force creeps for 1 to 2.5 s after contact
    finish: int = 50  # the TCP catches up with the end of the path
    dt: float = 0.02

    @property
    def press_start(self) -> int:
        return self.settle + self.approach

    @property
    def slide_start(self) -> int:
        return self.press_start + self.descend + self.press_hold

    def slide_steps(self, length: float, speed: float) -> int:
        return int(math.ceil(length / (speed * self.dt) - 1e-9))

    def total(self, length: float, speed: float) -> int:
        return self.slide_start + self.slide_steps(length, speed) + self.finish


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def reference(
    s: WipeStartState,
    p: WipeSceneParams,
    sched: WipeSchedule,
    t: int,
    depth: float | None = None,
    speed: float | None = None,
    lift_at: float | None = None,
    lift_height: float = 0.03,
    contact_height: float = TCP_CONTACT_HEIGHT,
) -> dict:
    """The scripted wipe at control step `t`: where the TCP should be, and which primitives
    are active. A function of the start state and the clock only.

    approach: from the start pose to `pre_height` above the contact height over the path's
    start, tool down. press (from `press_start`): down to `depth` below the contact height,
    then hold. push (from `slide_start`, press still active): along the path at `speed`, the
    commanded height unchanged. `lift_at` (a fraction of the path): from there on the TCP is
    `lift_height` higher, off the surface: a scene check's failure case."""
    depth = p.press_depth if depth is None else float(depth)
    speed = p.slide_speed if speed is None else float(speed)
    start = np.asarray(s.path_start, dtype=float)
    u = np.array([s.path_dir[0], s.path_dir[1], 0.0])
    contact_z = start[2] + contact_height
    pre = np.array([start[0], start[1], contact_z + p.pre_height])
    tcp0 = np.asarray(s.tcp_pos, dtype=float)
    pos = tcp0 + (pre - tcp0) * _smooth((t - sched.settle) / sched.approach)
    pos[2] -= (p.pre_height + depth) * _smooth((t - sched.press_start) / sched.descend)
    along = min(max((t - sched.slide_start) * speed * sched.dt, 0.0), s.path_length)
    pos = pos + along * u
    if lift_at is not None:
        rise = (along - lift_at * s.path_length) / (speed * sched.dt * 15)  # over 15 steps
        pos[2] += lift_height * _smooth(rise)
    active = []
    if t >= sched.press_start:
        active.append("press")
    if t >= sched.slide_start:
        active.append("push")
    return {
        "tcp_pos": pos,
        "tcp_quat": wipe_quat(s.path_dir) if t >= sched.settle else np.asarray(s.tcp_quat),
        "path_s": along,
        "active": tuple(active),
    }


# --------------------------------------------------------------------------- #
# The GPU check's verdict (wipe_check.py)
# --------------------------------------------------------------------------- #
RESET_FORCE_TOL = 1.0e-6  # N: the helper's force for a just-reset env
PRESSING_MIN = 1.0  # N: "the fingers were pressing" before a reset probe


def evaluate_check(stats: dict) -> list[str]:
    """Failed criteria of a `wipe_check.py` run (empty = pass)."""
    problems = []
    if not str(stats.get("device", "")).startswith("cuda"):
        problems.append(f"env device {stats.get('device')!r} is not a GPU")
    if stats.get("num_envs") != 1:
        problems.append(f"evaluation runs at batch 1, got {stats.get('num_envs')} envs")
    if stats.get("action_dim") != lab.ACTION_DIM:
        problems.append(f"action dim {stats.get('action_dim')}, expected {lab.ACTION_DIM}")
    if "DeltaPose" not in str(stats.get("arm_action")) or stats.get("ik_relative") is not True:
        problems.append(f"arm action {stats.get('arm_action')!r} is not the task-space delta pose")
    if not stats.get("finite", False):
        problems.append("non-finite observation or state")
    if not stats.get("band_required", False):
        problems.append("the env built without a force band (it must raise)")
    if stats.get("fixture_force_band") is None or stats.get("fixture") is not True:
        problems.append("the force band of a scene check must be labelled a fixture")
    if stats.get("force_source") != "force.normal_force" or stats.get("force_filtered") is not True:
        problems.append("the force does not come from force.normal_force on filtered sensors")
    length = (stats.get("start_state") or {}).get("path_length")
    if length is None or length < MIN_PATH_LENGTH - 1e-9:
        problems.append(f"path length {length} m is below {MIN_PATH_LENGTH} m")
    restore = stats.get("restore") or {}
    for key in ("saved_vs_readback", "between_restores", "after_episode"):
        errs = restore.get(key)
        if not errs:
            problems.append(f"restore: no {key} errors")
            continue
        if not all(v <= RESTORE_TOL for v in errs.values()):  # a NaN fails too
            problems.append(f"restore {key}: an error above {RESTORE_TOL} ({errs})")
    if restore.get("id_roundtrip") is not True:
        problems.append("the start state loaded from the store is not the one saved")
    problems += evaluate_settle(stats.get("settle"))
    for path in ("explicit", "auto"):
        r = (stats.get("reset") or {}).get(path) or {}
        before = r.get("force_before_n")
        if before is None or not before >= PRESSING_MIN:
            problems.append(f"reset ({path}): the fingers were not pressing before it ({before} N)")
        for key in ("helper_n", "history_abs_max_n", "obs_n"):
            v = r.get(key)
            if v is None or not abs(v) <= RESET_FORCE_TOL:
                problems.append(f"reset ({path}): {key} = {v} right after the reset, expected 0")
    if not stats.get("sliding"):
        problems.append("no sliding-force measurement")
    demos = stats.get("demos") or {}
    if not any(d.get("success") for d in demos.values()):
        problems.append("no scripted demo succeeded")
    if all(d.get("success") for d in demos.values()):
        problems.append("no scripted demo failed")
    for name, d in demos.items():
        problems += first_step_problems(f"demo {name}", d.get("first_step_moved"))
        if d.get("columns_ok") is not True:
            problems.append(
                f"demo {name}: per-step columns do not match the schema: {d.get('columns_error')}"
            )
        if d.get("tracker_matches_trace") is not True:
            problems.append(f"demo {name}: the env's coverage differs from the logged trace's")
        if d.get("expected_success") is not None and bool(d.get("success")) != bool(
            d["expected_success"]
        ):
            problems.append(
                f"demo {name}: success {d.get('success')} (in band over "
                f"{d.get('covered_fraction')} of the path), expected {d['expected_success']}"
            )
    return problems
