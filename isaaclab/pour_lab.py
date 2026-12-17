"""Pilot B pour scene — the Isaac-Lab-FREE half (stdlib + numpy + `synergy/`; torch optional).

Pour = transport + tilt of a cup of beads into a bowl (PLAN.md 9.3). That pair is HELD OUT
(DECISIONS.md D18): this scene is for scripted scene checks and, once PREREGISTRATION.md is
approved, for the test_compound arms. No policy, fusion weight or operator is trained, tuned,
chosen or scored on it, and no val set is made from it.

What is decided and tested here without Kit:

  * `PourSceneParams` / `VARIANTS`: every scene parameter (beads, cup, bowl, start ranges, the
    bowl volume, the scripted pour). A variant is one named set; the test_compound pour can get
    its own variant when the preregistration fixes it, without touching the code
  * the success function: `beads_in_bowl` -> `bead_count` -> `pour_success`. The bead FRACTION
    threshold is an open preregistration field: it has NO default anywhere, and every function
    that needs it raises `PourConfigError` when it is missing (`require_bead_fraction`)
  * the start state: `draw_start` (from the seed alone) -> `realise` (with the TCP pose the
    simulator's forward kinematics gives) -> `PourStartState`, saved under a content id by
    `PourStartStore`. Every arm restores the SAME saved state (`pour_mdp.restore`), so F1 / F2 /
    F3 / sequencing / single are paired (PLAN.md 3 rule 2)
  * the pour's primitive parameters (`pour_plan`: transport target, tilt axis and angle) and the
    time-indexed scripted reference (`reference`) that `pour_check.py` tracks
  * the containment hold of the scene check (`ContainmentHold`, `evaluate_containment`):
    no bead leaves the held cup or goes too far into a wall, judged on positions
  * the GPU check's verdict (`evaluate_check`)

Frames: positions are env-local (relative to the env origin, = the robot root frame; the table
top is z = 0), metres; quaternions (x, y, z, w). A vessel's frame sits at the centre of its
bounding prism, z along its axis, the opening at +z.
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
from synergy import primitives, splits, start_states  # noqa: E402

TASK = "Isaac-Synergy-Pour-Franka-v0"
EMBODIMENT = "franka"
COMPOUND = ("transport", "tilt")  # the held-out pair (synergy/compound_split.json)
CHECK_SPLIT = "none"  # a scene check uses no data split (DECISIONS.md D23 f, D24)
HELD_OUT_SPLIT = "test_compound"
PREREG = "none"  # PREREGISTRATION.md is a draft (DECISIONS.md D7, D17)
RESTORE_TOL = 1.0e-5  # m / rad / quaternion component: acceptance of a restored start state


class PourConfigError(ValueError):
    """A required pour setting is missing or out of range (the bead fraction above all)."""


# --------------------------------------------------------------------------- #
# Scene parameters
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PourSceneParams:
    """One variant of the pour scene. Robot-free on purpose (lengths, masses, ranges): the
    Franka-specific numbers (hold pose, TCP, finger joints) stay in `primitive_lab.py`, so the
    same variant can be built around the Z1."""

    name: str
    # ---- beads: rigid spheres. `max_beads` prims exist per env; a start state uses
    # `num_beads` of them and parks the rest on the ground, away from the table
    max_beads: int = 20
    num_beads_range: tuple[int, int] = (10, 20)
    bead_radius: float = 0.006
    bead_mass_range: tuple[float, float] = (0.0015, 0.0030)  # kg each
    bead_friction: float = 0.5
    bead_restitution: float = 0.0
    # ---- cup: an open prism with `cup_sides` flat walls (4 = two flat faces for the fingers).
    # Its +x wall leans outward by `cup_spout_angle`: a spout. A straight wall pours only past
    # 90 deg of tilt, which the wrist does not reach from the hold pose (measured: it stops at
    # about 90 deg, joint 6 or 4 at its limit) and which the tilt teachers never saw (30 to
    # 60 deg, primitive_lab.TILT_ANGLE_RANGE). With the spout the beads roll out at
    # tilt > 90 deg - spout angle
    cup_sides: int = 4
    cup_inner_radius: float = 0.020  # apothem of the inside (m)
    cup_wall: float = 0.004
    cup_floor: float = 0.004
    cup_height: float = 0.050
    cup_spout_angle: float = math.radians(45.0)  # from the cup's axis; 0 = a straight wall
    cup_mass_range: tuple[float, float] = (0.065, 0.12)  # kg, empty
    cup_friction: float = 1.0
    grasp_below_rim: float = 0.010  # the TCP holds the cup this far below its rim
    # ---- bowl: a kinematic open prism standing on the table
    bowl_sides: int = 8
    bowl_inner_radius: float = 0.060
    bowl_wall: float = 0.006
    bowl_floor: float = 0.008
    bowl_height: float = 0.040
    bowl_x: tuple[float, float] = (0.50, 0.65)
    bowl_y: tuple[float, float] = (-0.20, 0.20)
    bowl_friction: float = 0.8
    # ---- start state
    joint_noise: float = 0.05  # rad, uniform per arm joint around the hold pose
    inhand_noise: float = 0.003  # m, cup offset along the hand's x and z
    finger_clearance: float = lab.FINGER_CLEARANCE
    bead_gap: float = 0.0012  # m between neighbouring beads in the start lattice
    bead_jitter: float = 0.0004  # m, uniform per bead in the cup's x and y
    # ---- "inside the bowl volume": bead CENTRE within the inner radius of the bowl's axis,
    # between the bowl's floor and its rim (+ margin), and slower than `rest_speed`
    rim_margin: float = 0.0
    rest_speed: float = 0.05  # m/s; a bead bouncing through the volume is not in the bowl
    # ---- the scripted pour (scene checks only): tilt about the finger axis so that the
    # cup's +x wall (the spout) goes down, its lip over the bowl
    pour_angle: float = lab.TILT_ANGLE_RANGE[1]  # 60 deg: the top of the tilt teachers' range
    lip_clearance: float = 0.04  # m, the tilted cup's lip above the bowl's rim
    lip_back: float = 0.06  # m, the lip stops this far short of the bowl's axis (beads roll on)
    episode_s: float = 12.0

    # derived
    @property
    def cup_outer_radius(self) -> float:
        return self.cup_inner_radius + self.cup_wall

    @property
    def cup_width(self) -> float:
        """Extent across the fingers (m): `primitives.held`'s object width."""
        return 2 * self.cup_outer_radius

    @property
    def cup_lip_x(self) -> float:
        """Cup axis to the pouring lip (top of the +x wall, inner edge), m."""
        return self.cup_inner_radius + self.cup_height * math.tan(self.cup_spout_angle)

    @property
    def grasp_offset(self) -> float:
        """Cup centre below the TCP along the cup's axis (m)."""
        return self.cup_height / 2 - self.grasp_below_rim

    @property
    def bowl_center_z(self) -> float:
        return start_states.TABLE_Z + self.bowl_height / 2

    def problems(self) -> list[str]:
        out = []
        lo, hi = self.num_beads_range
        if not 1 <= lo <= hi <= self.max_beads:
            out.append(f"num_beads_range {self.num_beads_range} not inside [1, {self.max_beads}]")
        if self.cup_sides % 2 or self.bowl_sides % 2 or min(self.cup_sides, self.bowl_sides) < 4:
            out.append("vessels need an even number of sides, at least 4")
        if self.cup_width > 2 * lab.FINGER_OPEN - 4 * self.finger_clearance:
            out.append(f"cup width {self.cup_width} does not fit the open gripper")
        if self.grasp_offset > primitives.HELD_TOL:
            out.append("cup centre further from the TCP than primitives.HELD_TOL: never 'held'")
        if not 0.0 <= self.cup_spout_angle < math.radians(80.0):
            out.append("cup_spout_angle must be in [0, 80 deg)")
        if self.cup_spout_angle and self.cup_sides != 4:
            out.append("a spout needs a 4-sided cup")
        if self.cup_floor * math.tan(self.cup_spout_angle) > self.cup_wall + 1e-9:
            out.append("the spout leaves a gap at the floor: floor * tan(spout) > wall")
        try:
            lattice_capacity(self)
        except PourConfigError as exc:
            out.append(str(exc))
        if lattice_capacity_or_zero(self) < hi:
            out.append(f"the cup holds {lattice_capacity_or_zero(self)} beads, fewer than {hi}")
        return out


# The Pilot B scene. NOT the preregistered test_compound pour: when PREREGISTRATION.md fixes
# that one, add its variant here (and its bead fraction in the prereg, never in this file).
VARIANTS: dict[str, PourSceneParams] = {"pilot_b_v0": PourSceneParams(name="pilot_b_v0")}
DEFAULT_VARIANT = "pilot_b_v0"


def variant(name: str = DEFAULT_VARIANT) -> PourSceneParams:
    if name not in VARIANTS:
        raise PourConfigError(f"unknown pour variant {name!r}; one of {sorted(VARIANTS)}")
    p = VARIANTS[name]
    bad = p.problems()
    if bad:
        raise PourConfigError(f"pour variant {name!r}: " + "; ".join(bad))
    return p


def dr_is_id_only(p: PourSceneParams) -> list[str]:
    """Empty when the held mass and the gripped width stay inside the ID partition of
    `synergy/splits.py` (test_shift's instances, masses and frictions are held out)."""
    out = []
    lo = p.cup_mass_range[0] + p.num_beads_range[0] * p.bead_mass_range[0]
    hi = p.cup_mass_range[1] + p.num_beads_range[1] * p.bead_mass_range[1]
    m_lo, m_hi = splits.DR_ID["object_mass"]
    if lo < m_lo - 1e-9 or hi > m_hi + 1e-9:
        out.append(f"held mass {lo:.3f}..{hi:.3f} kg leaves the ID range {(m_lo, m_hi)}")
    w_lo, w_hi = (s * lab.OBJECT_BASE_EDGE for s in lab.OBJECT_SCALE_RANGE)
    if not w_lo - 1e-9 <= p.cup_width <= w_hi + 1e-9:
        out.append(f"cup width {p.cup_width} outside the ID object widths {(w_lo, w_hi)}")
    f_lo, f_hi = splits.DR_ID["object_friction"]
    if not f_lo <= p.cup_friction <= f_hi:
        out.append(f"cup friction {p.cup_friction} outside the ID range {(f_lo, f_hi)}")
    return out


# --------------------------------------------------------------------------- #
# Vessel geometry (what `pour_mdp.spawn_vessel` builds from cuboids)
# --------------------------------------------------------------------------- #
def _yaw_quat(yaw: float) -> tuple:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def vessel_parts(
    sides: int,
    inner_radius: float,
    wall: float,
    floor: float,
    height: float,
    spout_angle: float = 0.0,
):
    """Cuboids of an open prism, in the vessel frame: [(size xyz, centre xyz, quat xyzw)].

    `sides` walls, wall k centred at angle 2 pi k / sides, its inner face at `inner_radius`
    from the axis; the floor is the regular polygon itself (a union of sides / 2 rectangles).
    `spout_angle` > 0 (4 sides only): the +x wall leans outward by that angle from the axis,
    hinged at the floor, and the two walls beside it run on in +x to close its flanks."""
    outer = inner_radius + wall
    edge = 2 * outer * math.tan(math.pi / sides)
    parts = []
    for k in range(sides // 2 if sides > 4 else 1):
        parts.append(
            (
                (2 * outer, edge, floor),
                (0.0, 0.0, -height / 2 + floor / 2),
                _yaw_quat(k * 2 * math.pi / sides),
            )
        )
    ext = height * math.tan(spout_angle) + wall / math.cos(spout_angle) if spout_angle else 0.0
    for k in range(sides):
        yaw = 2 * math.pi * k / sides
        r = inner_radius + wall / 2
        if spout_angle and k == 0:
            length = height / math.cos(spout_angle)
            d = (math.sin(spout_angle), math.cos(spout_angle))  # up the wall (x, z)
            n = (math.cos(spout_angle), -math.sin(spout_angle))  # out of the cup (x, z)
            cx = inner_radius + d[0] * length / 2 + n[0] * wall / 2
            cz = -height / 2 + d[1] * length / 2 + n[1] * wall / 2
            quat = (0.0, math.sin(spout_angle / 2), 0.0, math.cos(spout_angle / 2))
            parts.append(((wall, edge, length), (cx, 0.0, cz), quat))
        elif spout_angle and k in (1, 3):  # the flanks: longer by `ext`, towards +x
            parts.append(
                ((wall, edge + ext, height), (ext / 2, r * math.sin(yaw), 0.0), _yaw_quat(yaw))
            )
        else:
            parts.append(
                ((wall, edge, height), (r * math.cos(yaw), r * math.sin(yaw), 0.0), _yaw_quat(yaw))
            )
    return parts


def _lattice_sites(p: PourSceneParams) -> list[tuple[int, int]]:
    pitch = 2 * p.bead_radius + p.bead_gap
    reach = p.cup_inner_radius - p.bead_radius - p.bead_jitter - 1e-4
    if reach < 0:
        raise PourConfigError("a bead does not fit inside the cup")
    m = int(reach // pitch)
    sites = []
    for i in range(-m, m + 1):
        for j in range(-m, m + 1):
            inside = True if p.cup_sides == 4 else math.hypot(i * pitch, j * pitch) <= reach
            if inside:
                sites.append((i, j))
    return sites


def lattice_capacity(p: PourSceneParams) -> int:
    """Beads the start lattice can hold below the cup's rim."""
    pitch = 2 * p.bead_radius + p.bead_gap
    usable = p.cup_height - p.cup_floor - 2 * p.bead_radius - 0.001
    layers = int(usable // pitch) + 1 if usable >= 0 else 0
    return layers * len(_lattice_sites(p))


def lattice_capacity_or_zero(p: PourSceneParams) -> int:
    try:
        return lattice_capacity(p)
    except PourConfigError:
        return 0


def bead_lattice(p: PourSceneParams, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 3) bead centres in the CUP frame: layers filled from the floor up, the sites of
    the last layer drawn at random, each bead jittered in x and y. No two beads overlap."""
    if n > lattice_capacity(p):
        raise PourConfigError(f"{n} beads do not fit the cup ({lattice_capacity(p)} at most)")
    pitch = 2 * p.bead_radius + p.bead_gap
    sites = _lattice_sites(p)
    z0 = -p.cup_height / 2 + p.cup_floor + p.bead_radius + 0.001
    out = []
    layer = 0
    while len(out) < n:
        order = rng.permutation(len(sites))
        for idx in order[: n - len(out)]:
            i, j = sites[idx]
            jx, jy = rng.uniform(-p.bead_jitter, p.bead_jitter, 2)
            out.append((i * pitch + jx, j * pitch + jy, z0 + layer * pitch))
        layer += 1
    return np.asarray(out, dtype=float)


def parked_positions(p: PourSceneParams) -> np.ndarray:
    """(max_beads, 3) env-local resting places of unused beads: on the ground plane, behind
    the robot, one bead diameter apart."""
    k = np.arange(p.max_beads)
    return np.stack(
        [
            -0.60 - 4 * p.bead_radius * k,
            np.full(p.max_beads, -0.60),
            np.full(p.max_beads, -1.05 + p.bead_radius),
        ],
        axis=-1,
    )


# --------------------------------------------------------------------------- #
# Success: the fraction of beads inside the bowl volume. numpy OR torch.
# --------------------------------------------------------------------------- #
def require_bead_fraction(value) -> float:
    """The success threshold, or `PourConfigError`. There is no default: the fraction is an
    open preregistration field (PLAN.md 9.3 "fix the fraction before testing")."""
    if value is None or value is MISSING or isinstance(value, bool):
        raise PourConfigError(
            "pour success needs a bead fraction and none is configured: it is an open "
            "preregistration field with no default (PLAN.md 9.3). Set `success_bead_fraction`."
        )
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise PourConfigError(f"bead fraction {value!r} is not a number") from None
    if not 0.0 < v <= 1.0:
        raise PourConfigError(f"bead fraction {v} outside (0, 1]")
    return v


def required_count(num_beads, fraction) -> int:
    """Fewest beads in the bowl that reach `fraction` of `num_beads` (count >= this)."""
    f = require_bead_fraction(fraction)
    return max(1, math.ceil(f * int(num_beads) - 1e-9))


def _rotate_inv(q, v):
    """`v` in the frame of quaternion `q` (x, y, z, w): R(q)^T v. Broadcasts over rows."""
    x, y, z, w = -q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return primitive_eval._stack(
        [
            vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx),
        ]
    )


def beads_in_bowl(bead_pos, bowl_pos, bowl_quat, p: PourSceneParams, bead_speed=None):
    """(..., B) bool: bead centre inside the bowl volume (and, with `bead_speed`, at rest).

    `bead_pos` (..., B, 3), `bowl_pos` (..., 3), `bowl_quat` (..., 4), `bead_speed` (..., B):
    one common frame. The volume is the cylinder of the bowl's inner radius about its axis,
    from the top of its floor to its rim + `rim_margin`, in the BOWL's frame."""
    local = _rotate_inv(bowl_quat[..., None, :], bead_pos - bowl_pos[..., None, :])
    radial = (local[..., 0] ** 2 + local[..., 1] ** 2) ** 0.5
    z = local[..., 2]
    inside = (
        (radial <= p.bowl_inner_radius)
        & (z >= -p.bowl_height / 2 + p.bowl_floor)
        & (z <= p.bowl_height / 2 + p.rim_margin)
    )
    if bead_speed is not None:
        inside = inside & (bead_speed <= p.rest_speed)
    return inside


def bead_count(in_bowl, num_beads):
    """(...,) beads in the bowl among the first `num_beads` columns (the rest are parked)."""
    return in_bowl[..., : int(num_beads)].sum(-1)


def bead_fraction(in_bowl, num_beads):
    return bead_count(in_bowl, num_beads) / float(int(num_beads))


def pour_success(count, num_beads, fraction):
    """count / num_beads >= fraction, decided on integer counts. `fraction` is REQUIRED."""
    return count >= required_count(num_beads, fraction)


# --------------------------------------------------------------------------- #
# Start states
# --------------------------------------------------------------------------- #
def check_split(split: str, seed: int, prereg_version: str = PREREG) -> None:
    """A pour start state belongs to a scene check (`none`, train/val seed block) or, once
    the preregistration is approved, to test_compound. Never to train / val / calib: pour is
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
            f"pour is a held-out pair: no {split!r} start state ({CHECK_SPLIT!r} for a scene "
            f"check, {HELD_OUT_SPLIT!r} after the preregistration)"
        )
    splits.check_generation_allowed(split, prereg_version)
    splits.check_seed(split, seed)


def _r(x) -> float:
    return round(float(x), 9)  # the JSON (hence the id) is identical on every platform


def _rt(xs) -> tuple:
    return tuple(_r(v) for v in xs)


@dataclass(frozen=True)
class PourStartDraw:
    """What the seed alone decides. `realise` turns it into a start state once the
    simulator's forward kinematics has given the TCP pose at `joint_pos`."""

    seed: int
    split: str
    variant: str
    joint_pos: tuple[float, ...]  # 7 arm joints + 2 fingers
    inhand: tuple[float, float]  # cup offset along the hand's x and z (m)
    bowl_pos: tuple[float, float, float]
    bowl_quat: tuple[float, float, float, float]
    num_beads: int
    bead_local: tuple[tuple[float, float, float], ...]  # cup frame
    dr: dict


def draw_start(
    seed: int,
    p: PourSceneParams,
    split: str = CHECK_SPLIT,
    prereg_version: str = PREREG,
    hold_joint_pos=lab.HOLD_JOINT_POS,
) -> PourStartDraw:
    check_split(split, seed, prereg_version)
    rng = splits.rng_for(seed, "pour_start")
    q = np.asarray(hold_joint_pos, dtype=float) + rng.uniform(
        -p.joint_noise, p.joint_noise, len(hold_joint_pos)
    )
    finger = p.cup_width / 2 + p.finger_clearance
    inhand = rng.uniform(-p.inhand_noise, p.inhand_noise, 2)
    bowl_xy = (rng.uniform(*p.bowl_x), rng.uniform(*p.bowl_y))
    yaw = rng.uniform(0.0, 2 * math.pi / p.bowl_sides)
    n = int(rng.integers(p.num_beads_range[0], p.num_beads_range[1] + 1))
    dr = {
        "cup_mass": _r(rng.uniform(*p.cup_mass_range)),
        "bead_mass": _r(rng.uniform(*p.bead_mass_range)),
        "cup_friction": p.cup_friction,
        "bead_friction": p.bead_friction,
        "bowl_friction": p.bowl_friction,
        "bead_radius": p.bead_radius,
    }
    local = bead_lattice(p, n, rng)
    return PourStartDraw(
        seed=int(seed),
        split=split,
        variant=p.name,
        joint_pos=_rt(q) + (_r(finger), _r(finger)),
        inhand=_rt(inhand),
        bowl_pos=(_r(bowl_xy[0]), _r(bowl_xy[1]), _r(p.bowl_center_z)),
        bowl_quat=(0.0, 0.0, _r(math.sin(yaw / 2)), _r(math.cos(yaw / 2))),
        num_beads=n,
        bead_local=tuple(_rt(b) for b in local),
        dr=dr,
    )


@dataclass(frozen=True)
class PourStartState:
    """One saved start of a pour episode: everything `pour_mdp.restore` writes."""

    seed: int
    split: str
    embodiment: str
    variant: str
    joint_pos: tuple[float, ...]
    tcp_pos: tuple[float, float, float]  # for the record: forward kinematics at joint_pos
    tcp_quat: tuple[float, float, float, float]
    cup_pos: tuple[float, float, float]
    cup_quat: tuple[float, float, float, float]
    bowl_pos: tuple[float, float, float]
    bowl_quat: tuple[float, float, float, float]
    num_beads: int
    bead_pos: tuple[tuple[float, float, float], ...]
    dr: dict

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def id(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]

    @classmethod
    def from_json(cls, text: str) -> "PourStartState":
        d = json.loads(text)
        return cls(
            seed=int(d["seed"]),
            split=d["split"],
            embodiment=d["embodiment"],
            variant=d["variant"],
            joint_pos=tuple(d["joint_pos"]),
            tcp_pos=tuple(d["tcp_pos"]),
            tcp_quat=tuple(d["tcp_quat"]),
            cup_pos=tuple(d["cup_pos"]),
            cup_quat=tuple(d["cup_quat"]),
            bowl_pos=tuple(d["bowl_pos"]),
            bowl_quat=tuple(d["bowl_quat"]),
            num_beads=int(d["num_beads"]),
            bead_pos=tuple(tuple(b) for b in d["bead_pos"]),
            dr=d["dr"],
        )


_FLIP_X = np.array([1.0, 0.0, 0.0, 0.0])  # 180 deg about x: the cup's axis is -(tool axis)


def realise(draw: PourStartDraw, tcp_pos, tcp_quat, p: PourSceneParams) -> PourStartState:
    """The start state of a draw, given the env-local TCP pose at `draw.joint_pos`.

    The cup's x is the hand's x, its y the finger axis, its opening away from the tool
    direction; its centre sits `grasp_offset` (+ the in-hand draw) down the tool axis from
    the TCP, so the fingers hold it just below the rim."""
    tcp_pos = np.asarray(tcp_pos, dtype=float)
    tcp_quat = np.asarray(tcp_quat, dtype=float)
    tcp_quat = tcp_quat / np.linalg.norm(tcp_quat)
    cup_quat = primitives.quat_mul(tcp_quat, _FLIP_X)
    offset = np.array([draw.inhand[0], 0.0, p.grasp_offset + draw.inhand[1]])
    cup_pos = tcp_pos + primitives.quat_apply(tcp_quat, offset)
    beads = [cup_pos + primitives.quat_apply(cup_quat, np.asarray(b)) for b in draw.bead_local]
    return PourStartState(
        seed=draw.seed,
        split=draw.split,
        embodiment=EMBODIMENT,
        variant=draw.variant,
        joint_pos=draw.joint_pos,
        tcp_pos=_rt(tcp_pos),
        tcp_quat=_rt(tcp_quat),
        cup_pos=_rt(cup_pos),
        cup_quat=_rt(cup_quat),
        bowl_pos=draw.bowl_pos,
        bowl_quat=draw.bowl_quat,
        num_beads=draw.num_beads,
        bead_pos=tuple(_rt(b) for b in beads),
        dr=dict(draw.dr),
    )


class PourStartStore(start_states.StartStateStore):
    """`<root>/<id>.json`, one file per pour start state, written once, never edited."""

    def load(self, state_id: str) -> PourStartState:
        s = PourStartState.from_json(self.path(state_id).read_text())
        if s.id != state_id:
            raise RuntimeError(f"start state file {state_id} hashes to {s.id}: edited after saving")
        return s


READBACK_KEYS = ("joint_pos", "cup_pos", "cup_quat", "bowl_pos", "bowl_quat", "bead_pos")


def state_arrays(s: PourStartState) -> dict:
    return {k: np.asarray(getattr(s, k), dtype=float) for k in READBACK_KEYS}


def _quat_err(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(min(np.abs(a - b).max(), np.abs(a + b).max()))  # q and -q are one rotation


def restore_errors(saved, readback: dict) -> dict:
    """Max abs deviation per quantity of a read-back state (`READBACK_KEYS` arrays, env-local)
    from a saved one (a `PourStartState` or another read-back)."""
    ref = state_arrays(saved) if isinstance(saved, PourStartState) else saved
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
        raise RuntimeError(f"pour start state not restored: {bad} (tol {tol})")
    return errs


# --------------------------------------------------------------------------- #
# The pour as primitive parameters, and the scripted reference of the scene check
# --------------------------------------------------------------------------- #
def pour_direction(cup_quat) -> np.ndarray:
    """Unit horizontal direction the beads leave in: the cup's +x wall (the spout), flattened."""
    u = primitives.quat_apply(np.asarray(cup_quat, dtype=float), np.array([1.0, 0.0, 0.0]))
    u[2] = 0.0
    n = np.linalg.norm(u)
    if n < 1e-6:
        raise PourConfigError("the cup's pour wall points straight up: no pour direction")
    return u / n


def lip_offset(p: PourSceneParams, angle: float) -> tuple[float, float]:
    """(along the pour direction, up) position of the pouring lip relative to the cup's
    centre once the cup is tilted by `angle` about the horizontal axis through its centre."""
    r, h2 = p.cup_lip_x, p.cup_height / 2
    return (r * math.cos(angle) + h2 * math.sin(angle), h2 * math.cos(angle) - r * math.sin(angle))


def pour_plan(
    s: PourStartState, p: PourSceneParams, lateral: float = 0.0, angle: float | None = None
) -> dict:
    """The compound's primitive parameters for one start state (`primitives.PARAMS` names,
    env-local frame): transport the cup's centre to where the tilted cup's lip hangs
    `lip_clearance` above the bowl's rim, `lip_back` short of its axis; tilt by `pour_angle`
    about the horizontal axis that lowers the pour wall. `lateral` shifts the target sideways
    (m, along the tilt axis): the scene check's miss."""
    angle = p.pour_angle if angle is None else float(angle)
    u = pour_direction(s.cup_quat)
    axis = np.array([-u[1], u[0], 0.0])  # z x u: a positive angle lowers the wall at +u
    along, up = lip_offset(p, angle)
    bowl = np.asarray(s.bowl_pos, dtype=float)
    target = bowl - u * (along + p.lip_back) + axis * lateral
    target[2] = bowl[2] + p.bowl_height / 2 + p.lip_clearance - min(up, 0.0)
    plan = {
        "transport": {
            "target_x": float(target[0]),
            "target_y": float(target[1]),
            "target_z": float(target[2]),
        },
        "tilt": {"axis_x": float(axis[0]), "axis_y": float(axis[1]), "angle": angle},
    }
    for prim, params in plan.items():
        primitives.validate_params(prim, params)
    return plan


@dataclass(frozen=True)
class PourSchedule:
    """Control steps (50 Hz) of the scripted pour: fixed in time, no feedback from beads."""

    settle: int = 25
    transport: int = 200
    pause: int = 25
    tilt_ramp: int = 125
    tilt_hold: int = 100
    rest: int = 75

    @property
    def tilt_start(self) -> int:
        return self.settle + self.transport + self.pause

    @property
    def total(self) -> int:
        return self.tilt_start + self.tilt_ramp + self.tilt_hold + self.rest


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def reference(
    s: PourStartState, plan: dict, sched: PourSchedule, t: int, tilt: bool = True
) -> dict:
    """The scripted pour at control step `t`: where the cup's centre and the TCP should be,
    and which primitives are active. A function of the start state and the clock only.

    transport (steps settle .. settle + transport): the cup's centre moves from its start to
    the transport target on a smooth curve, upright. tilt (from `tilt_start`): the cup turns
    about the tilt axis THROUGH ITS CENTRE (the TCP swings around it), transport still active
    and holding the centre in place. `tilt=False` leaves the tilt out (a scene check's
    failure case)."""
    cup0 = np.asarray(s.cup_pos, dtype=float)
    target = np.array([plan["transport"][k] for k in ("target_x", "target_y", "target_z")])
    axis = np.array([plan["tilt"]["axis_x"], plan["tilt"]["axis_y"], 0.0])
    centre = cup0 + (target - cup0) * _smooth((t - sched.settle) / sched.transport)
    angle = 0.0
    active = []
    if t >= sched.settle:
        active.append("transport")
    if tilt and t >= sched.tilt_start:
        active.append("tilt")
        angle = plan["tilt"]["angle"] * _smooth((t - sched.tilt_start) / sched.tilt_ramp)
    rot = primitives.quat_from_rotvec(axis * angle)
    arm = np.asarray(s.tcp_pos, dtype=float) - cup0  # cup centre -> TCP at the start
    return {
        "cup_pos": centre,
        "tcp_pos": centre + primitives.quat_apply(rot, arm),
        "tcp_quat": primitives.quat_mul(rot, np.asarray(s.tcp_quat, dtype=float)),
        "angle": angle,
        "active": tuple(active),
    }


# --------------------------------------------------------------------------- #
# The containment hold: the beads stay in the held cup (scene check only)
# --------------------------------------------------------------------------- #
# Written down BEFORE the first run that is judged by them (DECISIONS.md D43). They judge the
# SCENE (does the cup hold its beads while the arm holds still?), never a pour: the success
# function above does not use them.
CONTAIN_HOLD_STEPS = 550  # control steps (11 s): as long as one scripted pour
CONTAIN_WALL_SHARE = 0.5  # a bead surface at most half a wall thickness past an inner face
REST_WINDOW = 25  # control steps (0.5 s) over which "at rest" is judged
REST_MOVE = 0.001  # m a resting bead may move, in the cup's frame, within that window


def contain_wall_tol(p: PourSceneParams) -> float:
    """Deepest accepted reading of a bead's surface past an inner face of the cup (m)."""
    return CONTAIN_WALL_SHARE * p.cup_wall


def cup_local(bead_pos, cup_pos, cup_quat):
    """(..., B, 3) bead centres in the cup's frame."""
    return _rotate_inv(cup_quat[..., None, :], bead_pos - cup_pos[..., None, :])


def cup_face_depths(local, p: PourSceneParams) -> dict:
    """{face: (..., B)}: how far each bead's SURFACE is past that inner face of the cup (m,
    negative = clear of it). `wall_k` is the wall at angle 2 pi k / sides (`vessel_parts`),
    `wall_0` the spout."""
    out = {"floor": -p.cup_height / 2 + p.cup_floor - local[..., 2] + p.bead_radius}
    for k in range(p.cup_sides):
        yaw = 2 * math.pi * k / p.cup_sides
        along = local[..., 0] * math.cos(yaw) + local[..., 1] * math.sin(yaw) - p.cup_inner_radius
        if k == 0 and p.cup_spout_angle:
            s, c = math.sin(p.cup_spout_angle), math.cos(p.cup_spout_angle)
            along = along * c - (local[..., 2] + p.cup_height / 2) * s
        out[f"wall_{k}"] = along + p.bead_radius
    return out


class ContainmentHold:
    """What the beads did in the held cup, one `add` per control step (numpy, one env).

    Everything is judged on POSITIONS. The speeds PhysX reports in the held cup overstate the
    motion, so they are only logged beside the speeds the positions give."""

    def __init__(self, p: PourSceneParams, num_beads: int, dt: float):
        self.p, self.num_beads, self.dt = p, int(num_beads), float(dt)
        self.local, self.cup, self.held = [], [], []
        self.bead_speed, self.cup_speed = [], []
        self.resets = 0

    def add(
        self, bead_pos, cup_pos, cup_quat, held, bead_speed=None, cup_speed=None, reset=False
    ) -> None:
        bead_pos = np.asarray(bead_pos, dtype=float)
        if bead_pos.shape != (self.num_beads, 3):
            raise ValueError(f"bead_pos {bead_pos.shape}, expected {(self.num_beads, 3)}")
        cup_pos = np.asarray(cup_pos, dtype=float)
        self.local.append(cup_local(bead_pos, cup_pos, np.asarray(cup_quat, dtype=float)))
        self.cup.append(cup_pos)
        self.held.append(bool(held))
        self.resets += bool(reset)
        nan = float("nan")
        self.bead_speed.append(
            np.full(self.num_beads, nan) if bead_speed is None else np.asarray(bead_speed)
        )
        self.cup_speed.append(nan if cup_speed is None else float(cup_speed))

    def arrays(self) -> dict:
        return {
            "bead_local": np.asarray(self.local),
            "cup_pos": np.asarray(self.cup),
            "reported_bead_speed": np.asarray(self.bead_speed, dtype=float),
            "reported_cup_speed": np.asarray(self.cup_speed, dtype=float),
        }

    def summary(self) -> dict:
        a = self.arrays()
        local = a["bead_local"]  # (T, B, 3)
        faces = cup_face_depths(local, self.p)
        names = list(faces)
        depth = np.stack([faces[k] for k in names], axis=-1)  # (T, B, F)
        # out of the cup: the bead's CENTRE is past an inner face or above the rim
        out = (depth > self.p.bead_radius).any(-1) | (local[..., 2] > self.p.cup_height / 2)

        def where(t, b, f) -> dict:
            return {
                "step": int(t) + 1,
                "bead": int(b),
                "face": names[int(f)],
                "depth_m": round(float(depth[t, b, f]), 6),
                "local_m": [round(float(v), 5) for v in local[t, b]],
            }

        worst = np.unravel_index(np.argmax(depth), depth.shape)  # a NaN is the argmax
        tol = contain_wall_tol(self.p)
        deep = np.argwhere(~(depth <= tol))
        first = np.argwhere(out)
        # at rest: the span of each bead's positions in the cup frame over the last window
        tail = local[-(REST_WINDOW + 1) :]
        span = np.linalg.norm(tail.max(0) - tail.min(0), axis=-1)
        n = max(len(tail) - 1, 1)
        step_speed = np.linalg.norm(np.diff(tail, axis=0), axis=-1) / self.dt
        cup_speed = (
            np.linalg.norm(np.diff(a["cup_pos"][-(REST_WINDOW + 1) :], axis=0), axis=-1) / self.dt
        )
        return {
            "steps": len(local),
            "num_beads": self.num_beads,
            "held_steps": int(sum(self.held)),
            "resets": self.resets,
            "beads_left": int(out.any(0).sum()),
            "beads_out_last": int(out[-1].sum()),
            "first_left": where(*first[0], np.argmax(depth[tuple(first[0])]))
            if len(first)
            else None,
            "wall_tol_m": tol,
            "wall_depth_m_max": float(depth[worst]),
            "wall_worst": where(*worst),
            "wall_over_tol": [where(*i) for i in deep[:10]],
            "wall_over_tol_count": len(deep),
            "wall_depth_m_max_after_0p5s": float(depth[REST_WINDOW:].max())
            if len(depth) > REST_WINDOW
            else None,
            # information, no verdict
            "rest_window_steps": n,
            "rest_move_m": REST_MOVE,
            "beads_at_rest": int((span <= REST_MOVE).sum()),
            "bead_span_m_max": float(span.max()),
            "moved_bead_speed_mean": float(step_speed.mean()) if len(tail) > 1 else None,
            "moved_cup_speed_mean": float(cup_speed.mean()) if len(tail) > 1 else None,
            "reported_bead_speed_mean": float(a["reported_bead_speed"][-n:].mean()),
            "reported_cup_speed_mean": float(a["reported_cup_speed"][-n:].mean()),
        }


def evaluate_containment(c: dict | None, p: PourSceneParams) -> list[str]:
    """Failed criteria of a containment hold (`ContainmentHold.summary`); empty = pass. The
    tolerances are this module's, not the ones written in `c`."""
    if not c:
        return ["no containment hold"]
    problems = []
    steps = c.get("steps") or 0
    if steps < CONTAIN_HOLD_STEPS:
        problems.append(f"containment hold: {steps} steps, needs {CONTAIN_HOLD_STEPS}")
    if c.get("resets") != 0:
        problems.append(f"containment hold: {c.get('resets')} resets during the hold")
    if c.get("held_steps") != steps:
        problems.append(
            f"containment hold: the cup was held for {c.get('held_steps')}/{steps} steps"
        )
    if not (c.get("num_beads") or 0) >= 1:
        problems.append("containment hold: no beads")
    if c.get("beads_left") != 0:
        problems.append(
            f"containment hold: {c.get('beads_left')} bead(s) left the cup, first {c.get('first_left')}"
        )
    depth, tol = c.get("wall_depth_m_max"), contain_wall_tol(p)
    if depth is None or not depth <= tol:  # a NaN fails too
        problems.append(
            f"containment hold: a bead {depth} m into a wall, above {tol} ({c.get('wall_worst')})"
        )
    return problems


# --------------------------------------------------------------------------- #
# The GPU check's verdict (pour_check.py)
# --------------------------------------------------------------------------- #
def evaluate_check(stats: dict) -> list[str]:
    """Failed criteria of a `pour_check.py` run (empty = pass)."""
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
    if not stats.get("threshold_required", False):
        problems.append("the env built without a bead fraction (it must raise)")
    if stats.get("fixture_bead_fraction") is None or stats.get("fixture") is not True:
        problems.append("the bead fraction of a scene check must be labelled a fixture")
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
    if not stats.get("beads_in_cup_at_start", False):
        problems.append("a bead starts outside the cup")
    problems += evaluate_containment(
        stats.get("containment"), variant(stats.get("variant", DEFAULT_VARIANT))
    )
    demos = stats.get("demos") or {}
    if not any(d.get("success") for d in demos.values()):
        problems.append("no scripted demo succeeded")
    if all(d.get("success") for d in demos.values()):
        problems.append("no scripted demo failed")
    for name, d in demos.items():
        if d.get("columns_ok") is not True:
            problems.append(
                f"demo {name}: per-step columns do not match the schema: {d.get('columns_error')}"
            )
        if d.get("expected_success") is not None and bool(d.get("success")) != bool(
            d["expected_success"]
        ):
            problems.append(
                f"demo {name}: success {d.get('success')} ({d.get('beads_in_bowl')}/{d.get('num_beads')} "
                f"beads), expected {d['expected_success']}"
            )
    return problems
