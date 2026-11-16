"""The Synergy logging schema: LeRobot v3 plus the PLAN.md §4.9 columns.

One dataset directory holds exactly ONE split (``meta/info.json`` ``splits`` names
it; the writer refuses an episode of another split or a seed outside the split's
block). The layout is LeRobot v3.0, written by hand with the writer the Z1 harvest
already uses (``isaac/lerobot_writer.py``: LeRobot 0.4.4 cannot be imported in the
py3.12 Isaac image) — this module only adds features and metadata.

PER-STEP COLUMNS (``data/chunk-000/file-000.parquet``)::

    observation.state   (39,) float32  privileged state, names in STATE_NAMES (env-local)
    action              (7,)  float32  EE delta pos (m) + rotation vector (rad) + gripper [0 open, 1 closed]
    active_primitives   (11,) float32  multi-hot over primitives.VOCAB (all 0 = null)
    weights             (11,) float32  fusion weight per primitive, 0 where inactive
    params              (P,)  float32  primitives.PARAM_NAMES slots, 0 where inactive
    postcond            (11,) float32  1/0 post-condition NOW for active primitives, 0 where inactive
                                       (mask with active_primitives)
    task_done           scalar bool    latched: every stage of the plan has completed
    failure_injected    scalar bool    latched from the injection step on
    failure_type        scalar int64   failures.FAILURE_TYPES code, 0 before injection
    conformal_set       (11,) float32  NULL = NaN until the decision model produces it
    surprise            scalar float32 NULL = NaN until the forward model produces it

NULL ENCODING. LeRobot features are fixed-dtype arrays, so a "not yet produced"
value is NaN (float columns). NaN propagates into those columns' stats; nothing
normalises them yet. When a model fills them, the dataset is re-written, not patched.

EPISODE METADATA (extra columns of ``meta/episodes/chunk-000/file-000.parquet``,
prefixed ``synergy/``; LeRobot ignores unknown episode columns): seed,
start_state_id, split, embodiment, dr (JSON), prereg_version, task_family, plan
(JSON), failure (JSON, "" when none), failure_type, failure_step (-1 = not
injected), task_done, steps, schema_version, git_commit. The same dicts are also
written to ``meta/synergy_episodes.jsonl`` for readers without pyarrow.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from synergy import SCHEMA_VERSION, failures, primitives, splits

STATE_NAMES: list[str] = (
    [f"joint_pos.{i}" for i in range(9)] + [f"joint_vel.{i}" for i in range(9)]
    + ["ee_pos.x", "ee_pos.y", "ee_pos.z", "ee_quat.x", "ee_quat.y", "ee_quat.z", "ee_quat.w",
       "gripper_width",
       "obj_pos.x", "obj_pos.y", "obj_pos.z", "obj_quat.x", "obj_quat.y", "obj_quat.z", "obj_quat.w",
       "obj_lin_vel.x", "obj_lin_vel.y", "obj_lin_vel.z",
       "contact_force.x", "contact_force.y", "contact_force.z"]
)
STATE_DIM = len(STATE_NAMES)
ACTION_NAMES = ["dx", "dy", "dz", "rx", "ry", "rz", "gripper"]
NV = len(primitives.VOCAB)

FEATURES: dict[str, dict] = {
    "observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": STATE_NAMES},
    "action": {"dtype": "float32", "shape": (7,), "names": ACTION_NAMES},
    "active_primitives": {"dtype": "float32", "shape": (NV,), "names": list(primitives.VOCAB)},
    "weights": {"dtype": "float32", "shape": (NV,), "names": list(primitives.VOCAB)},
    "params": {"dtype": "float32", "shape": (primitives.PARAM_DIM,), "names": primitives.PARAM_NAMES},
    "postcond": {"dtype": "float32", "shape": (NV,), "names": list(primitives.VOCAB)},
    "task_done": {"dtype": "bool", "shape": (1,), "names": None},
    "failure_injected": {"dtype": "bool", "shape": (1,), "names": None},
    "failure_type": {"dtype": "int64", "shape": (1,), "names": list(failures.FAILURE_TYPES)},
    "conformal_set": {"dtype": "float32", "shape": (NV,), "names": list(primitives.VOCAB)},
    "surprise": {"dtype": "float32", "shape": (1,), "names": None},
}
EXTRA_COLUMNS = ("active_primitives", "weights", "params", "postcond", "task_done",
                 "failure_injected", "failure_type", "conformal_set", "surprise")
NULLABLE = ("conformal_set", "surprise")
META_KEYS = ("seed", "start_state_id", "split", "embodiment", "dr", "prereg_version",
             "task_family", "plan", "failure", "failure_type", "failure_step", "task_done",
             "steps", "schema_version", "git_commit")


def state_vector(s: primitives.SimState, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """SimState (world frame) -> the (39,) observation.state row (env-local positions)."""
    o = np.asarray(origin, dtype=float)
    return np.concatenate([
        np.asarray(s.joint_pos, float), np.asarray(s.joint_vel, float),
        np.asarray(s.ee_pos, float) - o, np.asarray(s.ee_quat, float), [float(s.gripper_width)],
        np.asarray(s.obj_pos, float) - o, np.asarray(s.obj_quat, float), np.asarray(s.obj_lin_vel, float),
        np.asarray(s.contact_force, float),
    ]).astype(np.float32)


# --------------------------------------------------------------------------- #
# Validation (pure numpy): the rules a dataset row must obey.
# --------------------------------------------------------------------------- #
def validate_episode_arrays(data: dict[str, np.ndarray]) -> None:
    for key, ft in FEATURES.items():
        if key not in data:
            raise ValueError(f"missing column {key}")
        a = np.asarray(data[key])
        want = ft["shape"]
        if want == (1,):
            if a.ndim != 1:
                raise ValueError(f"{key}: scalar column must be (T,), got {a.shape}")
        elif a.ndim != 2 or a.shape[1:] != want:
            raise ValueError(f"{key}: expected (T, {want[0]}), got {a.shape}")
    T = {len(np.asarray(v)) for v in data.values()}
    if len(T) != 1:
        raise ValueError(f"columns disagree on length: {T}")
    act = np.asarray(data["active_primitives"])
    if not np.isin(act, (0.0, 1.0)).all():
        raise ValueError("active_primitives must be multi-hot (0/1)")
    inactive = act == 0
    for key in ("weights", "postcond"):
        if np.any(np.asarray(data[key])[inactive] != 0):
            raise ValueError(f"{key} must be 0 where the primitive is inactive")
    if not np.isin(np.asarray(data["postcond"]), (0.0, 1.0)).all():
        raise ValueError("postcond must be 0/1")
    params = np.asarray(data["params"])
    for j, prim in enumerate(primitives.VOCAB):
        lo = primitives.PARAM_OFFSETS[prim]
        hi = lo + len(primitives.PARAMS[prim])
        if np.any(params[inactive[:, j], lo:hi] != 0):
            raise ValueError(f"params of {prim} must be 0 where it is inactive")
    w = np.asarray(data["weights"])
    if np.any(w < 0) or np.any(w > 1 + 1e-6):
        raise ValueError("weights must lie in [0, 1]")
    for key in ("observation.state", "action", "active_primitives", "weights", "params", "postcond"):
        if not np.all(np.isfinite(np.asarray(data[key], dtype=float))):
            raise ValueError(f"{key} has non-finite values (only {NULLABLE} may be NaN)")
    done = np.asarray(data["task_done"], dtype=bool)
    inj = np.asarray(data["failure_injected"], dtype=bool)
    ftype = np.asarray(data["failure_type"])
    for name, col in (("task_done", done), ("failure_injected", inj)):
        if np.any(col[:-1] & ~col[1:]):
            raise ValueError(f"{name} is latched: once True it stays True")
    if np.any((ftype != 0) != inj):
        raise ValueError("failure_type is non-zero exactly where failure_injected is True")
    if len(set(ftype[inj].tolist())) > 1:
        raise ValueError("one failure type per episode")
    if not set(ftype.tolist()) <= set(range(len(failures.FAILURE_TYPES))):
        raise ValueError("unknown failure_type code")


def validate_meta(meta: dict) -> None:
    missing = set(META_KEYS) - set(meta)
    if missing:
        raise ValueError(f"episode metadata missing {sorted(missing)}")
    splits.check_seed(meta["split"], meta["seed"])
    if meta["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version {meta['schema_version']!r} != {SCHEMA_VERSION!r}")
    if not meta["prereg_version"]:
        raise ValueError("prereg_version must be set ('none' until PREREGISTRATION.md is approved)")


def active_sets_of(active_primitives: np.ndarray) -> list[tuple[str, ...]]:
    return [tuple(p for p, on in zip(primitives.VOCAB, row) if on) for row in np.asarray(active_primitives)]


# --------------------------------------------------------------------------- #
# The writer: isaac/lerobot_writer.py's LeRobotV3Writer + one split + metadata.
# --------------------------------------------------------------------------- #
def _load_base_writer():
    path = Path(__file__).resolve().parents[1] / "isaac" / "lerobot_writer.py"
    spec = importlib.util.spec_from_file_location("brainstack_isaac_lerobot_writer", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_writer_mod = _load_base_writer()


class SynergyWriter(_writer_mod.LeRobotV3Writer):
    """One split per dataset; every episode validated (schema, seed block, held-out
    pairs) before it is accepted, so a leaking episode never reaches the NAS."""

    def __init__(self, root, split: str, fps: int, held_out_pairs, prereg_version: str = "none",
                 robot_type: str = "franka", task: str = "synergy phase 0"):
        if split not in splits.SPLITS:
            raise KeyError(f"unknown split {split!r}")
        super().__init__(root, fps=fps, robot_type=robot_type, features=FEATURES, task=task)
        self.split = split
        self.held_out_pairs = frozenset(tuple(sorted(p)) for p in held_out_pairs)
        self.prereg_version = prereg_version
        self.metas: list[dict] = []

    def add_synergy_episode(self, data: dict[str, np.ndarray], meta: dict, task: str) -> dict:
        validate_episode_arrays(data)
        validate_meta(meta)
        if meta["split"] != self.split:
            raise splits.SplitLeakError(f"{meta['split']} episode offered to the {self.split} dataset")
        if meta["prereg_version"] != self.prereg_version:
            raise ValueError(f"prereg_version {meta['prereg_version']!r} != dataset's {self.prereg_version!r}")
        if any(m["seed"] == meta["seed"] for m in self.metas):
            raise ValueError(f"seed {meta['seed']} already in this dataset")
        splits.check_episode_split(self.split, active_sets_of(data["active_primitives"]), self.held_out_pairs)
        ep = self.add_episode(data, task=task)
        flat = {f"synergy/{k}": (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
                for k, v in meta.items()}
        ep.update(flat)
        self.metas.append(dict(meta))
        return ep

    def finalize(self) -> dict:
        info = super().finalize()
        n = len(self._episodes)
        info["splits"] = {self.split: f"0:{n}"}
        info["synergy"] = {
            "schema_version": SCHEMA_VERSION,
            "split": self.split,
            "prereg_version": self.prereg_version,
            "vocab": list(primitives.VOCAB),
            "phase0_primitives": list(primitives.PHASE0),
            "param_names": primitives.PARAM_NAMES,
            "failure_types": list(failures.FAILURE_TYPES),
            "held_out_pairs": sorted(list(p) for p in self.held_out_pairs),
            "null_encoding": {k: "NaN" for k in NULLABLE},
            "tolerances": primitives.TOL,
            "quat_order": "xyzw",
            "positions": "env-local (relative to the env origin), metres",
        }
        (self.root / _writer_mod.INFO_PATH).write_text(json.dumps(info, indent=4) + "\n")
        with open(self.root / "meta" / "synergy_episodes.jsonl", "w") as f:
            for m in self.metas:
                f.write(json.dumps(m, sort_keys=True) + "\n")
        return info


# --------------------------------------------------------------------------- #
# Reading back (needs pyarrow): used by the offline tests and the verification task.
# --------------------------------------------------------------------------- #
def read_dataset(root) -> dict:
    import pyarrow.parquet as pq

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    frames = pq.read_table(root / _writer_mod.DATA_PATH.format(chunk_index=0, file_index=0))
    episodes = pq.read_table(root / _writer_mod.EPISODES_PATH.format(chunk_index=0, file_index=0))
    return {"info": info, "frames": frames, "episodes": episodes}


def validate_dataset(root, held_out_pairs=None) -> dict:
    """Re-check a written dataset from disk: one split, seeds in its block, every
    episode's arrays and held-out-pair rule. Returns a small summary."""
    ds = read_dataset(root)
    info, frames, eps = ds["info"], ds["frames"], ds["episodes"]
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"codebase_version {info.get('codebase_version')!r}")
    if len(info["splits"]) != 1:
        raise splits.SplitLeakError(f"dataset declares {list(info['splits'])}; exactly one split per dataset")
    split = next(iter(info["splits"]))
    pairs = info["synergy"]["held_out_pairs"] if held_out_pairs is None else held_out_pairs
    pairs = frozenset(tuple(sorted(p)) for p in pairs)
    for key in FEATURES:
        if key not in info["features"]:
            raise ValueError(f"info.json lacks feature {key}")
    cols = frames.to_pydict()
    ep_rows = eps.to_pylist()
    seeds = set()
    for ep in ep_rows:
        meta = {k[len("synergy/"):]: v for k, v in ep.items() if k.startswith("synergy/")}
        for k in ("dr", "plan"):
            meta[k] = json.loads(meta[k])
        validate_meta(meta)
        if meta["split"] != split:
            raise splits.SplitLeakError(f"episode {ep['episode_index']} is {meta['split']} in a {split} dataset")
        if meta["seed"] in seeds:
            raise ValueError(f"seed {meta['seed']} twice")
        seeds.add(meta["seed"])
        lo, hi = ep["dataset_from_index"], ep["dataset_to_index"]
        data = {}
        for key, ft in FEATURES.items():
            col = cols[key][lo:hi]
            data[key] = np.asarray(col, dtype=ft["dtype"] if ft["dtype"] != "bool" else bool)
        validate_episode_arrays(data)
        splits.check_episode_split(split, active_sets_of(data["active_primitives"]), pairs)
        if bool(data["task_done"][-1]) != bool(meta["task_done"]):
            raise ValueError(f"episode {ep['episode_index']}: task_done column and metadata disagree")
    return {"split": split, "episodes": len(ep_rows), "frames": info["total_frames"],
            "seeds": sorted(seeds)}


def nan_scalar(T: int) -> np.ndarray:
    return np.full(T, math.nan, dtype=np.float32)
