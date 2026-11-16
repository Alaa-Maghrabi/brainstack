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

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, state_id: str) -> Path:
        return self.root / f"{state_id}.json"

    def save(self, s: StartState) -> str:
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

    def load(self, state_id: str) -> StartState:
        s = StartState.from_json(self.path(state_id).read_text())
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
