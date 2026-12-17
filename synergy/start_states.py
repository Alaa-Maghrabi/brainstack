"""Saved, restorable per-episode start states, so every arm pairs (PLAN.md §3 rule 2).

The lesson of t_c233c32b (reasoner/loop_libero.py): a seeded ``env.reset(seed)`` is
NOT a reproducible start (LIBERO task 4 started 5/10 episodes off the planned
frame). So the start state is never left to the simulator's reset RNG:

1. ``sample_start_state(split, seed, default_joint_pos)`` draws it from the seed
   alone (object pose on the table, small arm-joint offsets, the DR draw);
2. ``StartStateStore.save`` writes it once, as JSON, under a content id
   (``sha256`` of the canonical JSON, 16 hex chars) — the ``start_state_id`` every
   episode row carries;
3. every arm ``load``s it and the adapter WRITES it into the simulator after its
   reset (joints, object pose, zero velocities, DR), then reads the state back and
   ``assert_restored`` checks it within ``RESTORE_TOL``; a mismatch fails the
   episode instead of being scored.

HELD STARTS (T7, DECISIONS.md D47). :class:`HeldStartState` is the same idea for an
episode that begins with a tool in the closed gripper: it also holds the fingers and
their position target, the tool's pose, mass, inertia and friction, the tool's geometry
and the task's parameters, so that every arm of a paired comparison gets the same start
AND the same task. The simulator makes it (``isaaclab/stamp_mdp.make_start_state``);
``held_restore_errors`` / ``HELD_RESTORE_TOL`` check every quantity after every restore.

Positions are env-local (relative to the env origin), metres; quaternions
``(x, y, z, w)``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from synergy import splits

# Franka cube scene (Isaac-Lift-Cube-Franka-*): the stock reset draws the cube at
# (0.5, 0) + U(+-0.1, +-0.25); the start states use the same box so the stock
# lift policy's workspace is covered. Table top at z = 0 (env-local).
OBJECT_X = (0.40, 0.60)
OBJECT_Y = (-0.25, 0.25)
TABLE_Z = 0.0
DEXCUBE_HALF = 0.03          # m, DexCube half-size at scale 1.0
SPAWN_CLEARANCE = 0.002      # m, dropped from just above the table
ARM_JOINT_NOISE = 0.05       # rad, uniform per arm joint around the default
RESTORE_TOL = {"pos": 1e-3, "quat": 1e-3, "joint": 1e-3}


@dataclass(frozen=True)
class StartState:
    seed: int
    split: str
    embodiment: str
    joint_pos: tuple[float, ...]
    object_pos: tuple[float, float, float]
    object_quat: tuple[float, float, float, float]
    dr: dict

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def id(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]

    @classmethod
    def from_json(cls, text: str) -> "StartState":
        d = json.loads(text)
        return cls(seed=int(d["seed"]), split=d["split"], embodiment=d["embodiment"],
                   joint_pos=tuple(d["joint_pos"]), object_pos=tuple(d["object_pos"]),
                   object_quat=tuple(d["object_quat"]), dr=d["dr"])


def _r(x: float) -> float:
    # 9 decimals: the JSON (hence the id) is identical on every platform
    return round(float(x), 9)


def sample_start_state(split: str, seed: int, default_joint_pos, embodiment: str = "franka",
                       n_arm_joints: int = 7, instance_index: int | None = None) -> StartState:
    splits.check_seed(split, seed)
    rng = splits.rng_for(seed, "start_state")
    dr = splits.sample_dr(split, seed, instance_index=instance_index)
    q = np.asarray(default_joint_pos, dtype=float).copy()
    q[:n_arm_joints] += rng.uniform(-ARM_JOINT_NOISE, ARM_JOINT_NOISE, n_arm_joints)
    yaw = rng.uniform(-np.pi / 4, np.pi / 4)  # a cube is 90-degree symmetric
    x, y = rng.uniform(*OBJECT_X), rng.uniform(*OBJECT_Y)
    z = TABLE_Z + DEXCUBE_HALF * dr["object_scale"] + SPAWN_CLEARANCE
    quat = (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))
    return StartState(seed=int(seed), split=split, embodiment=embodiment,
                      joint_pos=tuple(_r(v) for v in q),
                      object_pos=(_r(x), _r(y), _r(z)),
                      object_quat=tuple(_r(v) for v in quat),
                      dr={k: (_r(v) if isinstance(v, float) else v) for k, v in dr.items()})


class StartStateStore:
    """``<root>/<id>.json``, one file per start state, written once, never edited."""

    state_type = StartState

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, state_id: str) -> Path:
        return self.root / f"{state_id}.json"

    def save(self, s) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(s.id)
        text = s.to_json()
        if p.exists():
            if p.read_text() != text:
                raise RuntimeError(f"start state {s.id} exists with different content")
        else:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.replace(p)
        return s.id

    def load(self, state_id: str):
        s = self.state_type.from_json(self.path(state_id).read_text())
        if s.id != state_id:
            raise RuntimeError(f"start state file {state_id} hashes to {s.id}: edited after saving")
        return s


def restore_errors(s: StartState, joint_pos, object_pos, object_quat) -> dict[str, float]:
    """Max abs deviation of a read-back simulator state from the saved one."""
    q = np.asarray(object_quat, dtype=float)
    q_ref = np.asarray(s.object_quat, dtype=float)
    quat_err = min(np.abs(q - q_ref).max(), np.abs(q + q_ref).max())  # q and -q are one rotation
    return {
        "joint": float(np.abs(np.asarray(joint_pos, dtype=float) - np.asarray(s.joint_pos)).max()),
        "pos": float(np.abs(np.asarray(object_pos, dtype=float) - np.asarray(s.object_pos)).max()),
        "quat": float(quat_err),
    }


def assert_restored(s: StartState, joint_pos, object_pos, object_quat) -> dict[str, float]:
    errs = restore_errors(s, joint_pos, object_pos, object_quat)
    bad = {k: v for k, v in errs.items() if v > RESTORE_TOL[k]}
    if bad:
        raise RuntimeError(f"start state {s.id} not restored: {bad} (tol {RESTORE_TOL})")
    return errs


# --------------------------------------------------------------------------- #
# Held starts: the episode begins with a tool in the closed gripper.
# --------------------------------------------------------------------------- #
# Read back from the simulator right after the restoring reset, before any physics step.
# Written before the first GPU run judged by them (DECISIONS.md D47).
HELD_RESTORE_TOL = {
    "joint_pos": 1e-5,        # rad (arm), m (each finger: the gripper's opening is in here)
    "gripper_target": 1e-6,   # m per finger, the position target the fingers squeeze towards
    "gripper_closed": 0.0,    # the last gripper command is the saved one
    "object_pos": 1e-5,       # m
    "object_quat": 1e-5,      # quaternion component
    "velocity": 1e-6,         # m/s, rad/s: joints and object start at rest
    "object_mass": 1e-6,      # kg
    "object_inertia": 1e-5,   # relative to the largest saved entry
    "object_friction": 1e-6,  # static and dynamic, every collider of the object
}
# Spread over repeated restores of ONE state after the un-logged hold steps that close the
# fingers on the tool (what every arm's episode starts from).
HELD_SETTLED_TOL = {"object_pos": 2e-4, "object_rot_deg": 0.2, "gripper_width": 1e-4}
HELD_KEYS = ("joint_pos", "gripper_target", "gripper_closed", "object_pos", "object_quat",
             "object_mass", "object_inertia", "object_friction")


class InvalidHeldStart(RuntimeError):
    """The state was restored as saved, but the tool does not stay in the hand: not a start."""


class SettledElsewhere(RuntimeError):
    """The state was restored as saved, but the tool settled in another place than at the save."""


@dataclass(frozen=True)
class HeldStartState:
    seed: int
    split: str
    embodiment: str
    scene: str                           # which scene can restore it ("stamp")
    variant: str                         # the scene's object variant
    fingerprint: str                     # bodies, materials, force sensor (the D46 gate's)
    joint_pos: tuple[float, ...]         # 7 arm joints (rad) + 2 fingers (m)
    gripper_target: float                # m per finger
    gripper_closed: bool
    object_pos: tuple[float, float, float]
    object_quat: tuple[float, float, float, float]
    object_mass: float
    object_inertia: tuple[float, ...]    # 3 x 3, row by row, kg m^2
    object_friction: float
    tool: dict                           # geometry a scripted expert needs
    task: dict                           # primitive -> its parameters, the same for every arm
    settled: dict | None = None          # ``HELD_SETTLED_TOL``'s quantities after the hold steps

    to_json = StartState.to_json
    id = StartState.id

    @classmethod
    def from_json(cls, text: str) -> "HeldStartState":
        d = json.loads(text)
        for k in ("joint_pos", "object_pos", "object_quat", "object_inertia"):
            d[k] = tuple(d[k])
        return cls(**d)

    @property
    def dr(self) -> dict:
        """The episode metadata's DR record (``splits.sample_dr``'s keys where they apply)."""
        out = dict.fromkeys(splits.RESERVED_VISUAL)
        out.update(partition="id", object_instance=f"{self.scene}-{self.variant}",
                   object_mass=self.object_mass, object_friction=self.object_friction)
        return out


def make_held_start(*, seed: int, readback: dict, embodiment: str = "franka", **fields) -> HeldStartState:
    """A :class:`HeldStartState` from what the simulator holds (``HELD_KEYS``) once the fingers
    have closed on the tool + its scene, variant, fingerprint, tool and task."""
    r = readback
    friction = np.asarray(r["object_friction"], dtype=float).ravel()
    if np.ptp(friction) > HELD_RESTORE_TOL["object_friction"]:
        raise ValueError(f"the object's colliders have different frictions {friction}: one value is saved")
    return HeldStartState(
        seed=int(seed), split=splits.split_of(seed), embodiment=embodiment,
        joint_pos=tuple(_r(v) for v in r["joint_pos"]), gripper_target=_r(r["gripper_target"]),
        gripper_closed=bool(r["gripper_closed"]), object_pos=tuple(_r(v) for v in r["object_pos"]),
        object_quat=tuple(_r(v) for v in r["object_quat"]), object_mass=_r(r["object_mass"]),
        object_inertia=tuple(round(float(v), 13) for v in r["object_inertia"]),   # ~1e-4 kg m^2
        object_friction=_r(friction[0]), **fields)


class HeldStartStore(StartStateStore):
    state_type = HeldStartState

    def save(self, s) -> str:
        if not s.settled:
            raise ValueError(f"start state of seed {s.seed} was never restored: nothing says where it settles")
        return super().save(s)


def held_restore_errors(s: HeldStartState, readback: dict) -> dict[str, float]:
    """Max abs deviation per quantity of ``HELD_RESTORE_TOL``. A missing quantity raises; a
    non-finite one stays non-finite (and fails the check)."""
    def gap(key):
        a, b = np.asarray(readback[key], dtype=float), np.asarray(getattr(s, key), dtype=float)
        if key != "object_friction" and a.shape != b.shape:
            raise ValueError(f"{key}: saved shape {b.shape}, read back {a.shape}")
        return np.abs(a - b)

    q, ref = np.asarray(readback["object_quat"], dtype=float), np.asarray(s.object_quat, dtype=float)
    out = {k: float(gap(k).max()) for k in HELD_KEYS}
    out["object_quat"] = float(min(np.abs(q - ref).max(), np.abs(q + ref).max()))
    out["object_inertia"] /= max(abs(v) for v in s.object_inertia)
    out["velocity"] = float(np.abs(np.asarray(readback["velocity"], dtype=float)).max())
    return out


def assert_held_restored(s: HeldStartState, readback: dict) -> dict[str, float]:
    errs = held_restore_errors(s, readback)
    bad = {k: v for k, v in errs.items() if not v <= HELD_RESTORE_TOL[k]}
    if bad:
        raise RuntimeError(f"held start state {s.id} not restored: {bad} (tol {HELD_RESTORE_TOL})")
    return errs


def settled_spread(rows: list[dict]) -> dict[str, float]:
    """Largest difference between repeated restores of ONE state, in ``HELD_SETTLED_TOL``'s
    quantities. ``rows``: ``object_pos``, ``object_quat``, ``gripper_width`` after the hold steps.
    Fewer than two restores compare nothing: that raises."""
    if len(rows) < 2:
        raise ValueError(f"{len(rows)} restores of a state: nothing to compare")
    pos = np.array([r["object_pos"] for r in rows], dtype=float)
    quat = np.array([r["object_quat"] for r in rows], dtype=float)
    width = np.array([r["gripper_width"] for r in rows], dtype=float)
    # chord between unit quaternions (either sign): no arccos near 1
    chord = np.minimum(np.linalg.norm(quat[:, None] - quat[None], axis=-1),
                       np.linalg.norm(quat[:, None] + quat[None], axis=-1))
    return {"object_pos": float(np.linalg.norm(pos[:, None] - pos[None], axis=-1).max()),
            "object_rot_deg": float(np.degrees(4 * np.arcsin(np.clip(chord / 2, 0, 1))).max()),
            "gripper_width": float(np.ptp(width))}


def assert_held_settled(s: HeldStartState, now: dict) -> None:
    """After the hold steps a restored state is where it was when it was saved. A state that was not
    saved yet has nothing to compare with."""
    bad = settled_problems(settled_spread([s.settled, now])) if s.settled else []
    if bad:
        raise SettledElsewhere(f"held start state {s.id} settled elsewhere than when it was saved: {bad}")


def settled_problems(spread: dict) -> list[str]:
    return [f"{k} differs by {spread[k]} between restores, above {tol}"
            for k, tol in HELD_SETTLED_TOL.items() if not spread[k] <= tol]
