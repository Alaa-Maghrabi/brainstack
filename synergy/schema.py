"""The Synergy logging schema: LeRobot v3 plus the PLAN.md §4.9 columns.

One dataset directory holds exactly ONE split (``meta/info.json`` ``splits`` names
it; the writer refuses an episode of another split or a seed outside the split's
block). The layout is LeRobot v3.0, written by hand with the writer the Z1 harvest
already uses (``isaac/lerobot_writer.py``: LeRobot 0.4.4 cannot be imported in the
py3.12 Isaac image) — this module only adds features and metadata.

PER-STEP COLUMNS (``data/chunk-000/file-000.parquet``)::

    observation.state   (39,) float32  privileged state, names in STATE_NAMES (env-local)
    action              (7,)  float32  EE delta pos (m) + rotation vector (rad) + gripper [0 open, 1 closed];
                                       the delta is in the run's arm-term contract (manifest / synergy_run.json
                                       ``ik_term``): "held" (D39) = from the HELD commanded target (D34),
                                       "corrected" / "stock" = from the measured pose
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
injected), task_done, steps, schema_version, git_commit; from ``synergy-v0.2`` on also
recoveries (JSON list), recoveries_started, recoveries_completed, recovery_cap_hit,
hold_loss_ignored (JSON), recovery_rule (JSON). The same dicts are also written to
``meta/synergy_episodes.jsonl`` for readers without pyarrow.

SCHEMA VERSIONS. The per-step columns are the same in ``synergy-v0.1`` and
``synergy-v0.2``. v0.2 (DECISIONS.md D30) labels the recovery of an object lost in a
transport / tilt stage as lift and records it in the metadata; in v0.1 those rows are
labelled transport / tilt (``stale_recovery_labels``). The writer writes the current
version only; ``validate_meta`` / ``validate_dataset`` read both.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from synergy import SCHEMA_VERSION, SCHEMA_VERSIONS, failures, primitives, splits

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
META_KEYS_V01 = ("seed", "start_state_id", "split", "embodiment", "dr", "prereg_version",
                 "task_family", "plan", "failure", "failure_type", "failure_step", "task_done",
                 "steps", "schema_version", "git_commit")
RECOVERY_META_KEYS = ("recoveries", "recoveries_started", "recoveries_completed",
                      "recovery_cap_hit", "hold_loss_ignored", "recovery_rule")
META_KEYS = META_KEYS_V01 + RECOVERY_META_KEYS          # the current version's keys
META_KEYS_OF = {"synergy-v0.1": META_KEYS_V01, "synergy-v0.2": META_KEYS}
assert tuple(META_KEYS_OF) == SCHEMA_VERSIONS and SCHEMA_VERSIONS[-1] == SCHEMA_VERSION
# stored as JSON strings in the episodes parquet ("failure" is "" when there is none)
JSON_META_KEYS = ("dr", "plan", "recoveries", "hold_loss_ignored", "recovery_rule")
RECOVERY_KEYS = ("primitive", "stage", "lost_step", "start_step", "end_step", "height", "fallback",
                 "object_z", "carry_z", "resume_params", "resume_obj_quat")
RECOVERABLE = ("transport", "tilt")   # generator.RECOVERABLE (the generator imports this module)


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
    """Episode metadata of any known schema version (its own key set is required)."""
    version = meta.get("schema_version")
    if version not in SCHEMA_VERSIONS:
        raise ValueError(f"schema_version {version!r} is not one of {SCHEMA_VERSIONS}")
    missing = set(META_KEYS_OF[version]) - set(meta)
    if missing:
        raise ValueError(f"episode metadata ({version}) missing {sorted(missing)}")
    splits.check_seed(meta["split"], meta["seed"])
    if not meta["prereg_version"]:
        raise ValueError("prereg_version must be set ('none' until PREREGISTRATION.md is approved)")
    if version == "synergy-v0.1":
        return
    recs, rule = meta["recoveries"], meta["recovery_rule"]
    if set(rule) != {"hold_loss_steps", "max_recoveries", "min_height"}:
        raise ValueError(f"recovery_rule keys {sorted(rule)}")
    done = [r["end_step"] >= 0 for r in recs]
    if meta["recoveries_started"] != len(recs) or meta["recoveries_completed"] != sum(done):
        raise ValueError("recoveries_started / recoveries_completed disagree with the recoveries list")
    if len(recs) > rule["max_recoveries"]:
        raise ValueError(f"{len(recs)} recoveries, the cap is {rule['max_recoveries']}")
    if not all(done[:-1]):
        raise ValueError("only the last recovery of an episode may be unfinished")
    if meta["recovery_cap_hit"] and (meta["task_done"] or len(recs) != rule["max_recoveries"] or not all(done)):
        raise ValueError("recovery_cap_hit needs the cap's worth of finished recoveries and task_done False")
    if meta["task_done"] and not all(done):
        raise ValueError("task_done with an unfinished recovery")
    for r in recs:
        if set(r) != set(RECOVERY_KEYS):
            raise ValueError(f"recovery record keys {sorted(r)}")
        if r["primitive"] not in RECOVERABLE:
            raise ValueError(f"recovery of {r['primitive']!r}")
        if not (math.isfinite(r["height"]) and r["height"] >= rule["min_height"] > 0):
            raise ValueError(f"recovery height {r['height']} below the minimum {rule['min_height']}")
        if r["fallback"] != (r["carry_z"] - r["object_z"] < rule["min_height"]):
            raise ValueError("recovery fallback flag disagrees with carry_z - object_z")
        if not r["fallback"] and abs(r["height"] - (r["carry_z"] - r["object_z"])) > 1e-9:
            raise ValueError("recovery height is not carry_z - object_z")


def _only(rows: np.ndarray, prim: str) -> bool:
    return bool((rows == primitives.multi_hot([prim])).all())


def validate_recoveries(data: dict[str, np.ndarray], meta: dict) -> None:
    """The per-step labels against the recovery records (v0.2; nothing to check in v0.1):
    rows [start_step, end_step) are lift alone with the recorded height and weight 1,
    the rows around them are the interrupted primitive alone with unchanged parameters,
    and a finished recovery ends on the step lift's post-condition held."""
    if meta["schema_version"] == "synergy-v0.1":
        return
    act = np.asarray(data["active_primitives"])
    params, weights, post = (np.asarray(data[k]) for k in ("params", "weights", "postcond"))
    T = len(act)
    li = primitives.VOCAB.index("lift")
    h_slot = primitives.PARAM_OFFSETS["lift"]
    need = meta["recovery_rule"]["hold_loss_steps"]
    prev_end = 0
    for n, r in enumerate(meta["recoveries"]):
        a, b, prim = r["start_step"], r["end_step"], r["primitive"]
        end = T if b < 0 else b
        if not (prev_end < r["lost_step"] <= a < end <= T and a - r["lost_step"] + 1 == need):
            raise ValueError(f"recovery {n}: steps lost {r['lost_step']} start {a} end {b} of {T}")
        if not _only(act[a:end], "lift"):
            raise ValueError(f"recovery {n}: rows {a}:{end} must be lift alone")
        if not (weights[a:end, li] == 1.0).all() or not np.allclose(params[a:end, h_slot], r["height"], atol=1e-6):
            raise ValueError(f"recovery {n}: lift weight / height rows disagree with the record")
        if (post[a:end].sum(axis=1) != post[a:end, li]).any():
            raise ValueError(f"recovery {n}: a post-condition other than lift is set")
        if not _only(act[r["lost_step"] - 1:a], prim):
            raise ValueError(f"recovery {n}: the rows before it must be {prim} alone")
        if b >= 0:
            if post[b - 1, li] != 1.0:
                raise ValueError(f"recovery {n}: ended without lift's post-condition")
            if b < T and not (_only(act[b:b + 1], prim) and np.array_equal(params[b], params[r["lost_step"] - 1])):
                raise ValueError(f"recovery {n}: row {b} must resume {prim} with its original parameters")
        elif meta["task_done"]:
            raise ValueError(f"recovery {n}: unfinished in a task_done episode")
        prev_end = end


def stale_recovery_labels(meta: dict) -> bool:
    """True for a ``synergy-v0.1`` episode whose plan has a single transport or tilt stage
    directly after a lift stage: there the scripted expert picked a lost object up again
    under the transport / tilt label (D30). Leave such episodes out of selector training
    and calibration; other v0.1 episodes are labelled as v0.2 would label them."""
    if meta["schema_version"] != "synergy-v0.1":
        return False
    stages = [tuple(s["params"]) for s in meta["plan"]["stages"]]
    return any(a == ("lift",) and len(b) == 1 and b[0] in RECOVERABLE for a, b in zip(stages, stages[1:]))


def recovery_rows(meta: dict, steps: int | None = None) -> np.ndarray:
    """(T,) bool: the rows of recovery lifts (all False for v0.1, which has no record)."""
    T = int(meta["steps"] if steps is None else steps)
    mask = np.zeros(T, dtype=bool)
    for r in meta.get("recoveries", ()):
        mask[r["start_step"]:(T if r["end_step"] < 0 else r["end_step"])] = True
    return mask


def decode_meta(ep_row: dict) -> dict:
    """One row of the episodes parquet -> the metadata dict (JSON columns parsed; keys
    of another schema version, which a concatenated table pads with nulls, dropped)."""
    meta = {k[len("synergy/"):]: v for k, v in ep_row.items() if k.startswith("synergy/")}
    keep = META_KEYS_OF.get(meta.get("schema_version"), META_KEYS)
    meta = {k: v for k, v in meta.items() if k in keep}
    for k in JSON_META_KEYS:
        if k in meta:
            meta[k] = json.loads(meta[k])
    if meta.get("failure"):
        meta["failure"] = json.loads(meta["failure"])
    return meta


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
        if meta["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"the writer writes {SCHEMA_VERSION} only, got {meta['schema_version']!r}")
        validate_recoveries(data, meta)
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
    version = info["synergy"]["schema_version"]
    recov = {"started": 0, "completed": 0, "cap_hit": 0, "stale_label_episodes": 0}
    for ep in ep_rows:
        meta = decode_meta(ep)
        validate_meta(meta)
        if meta["schema_version"] != version:
            raise ValueError(f"episode {ep['episode_index']} is {meta['schema_version']!r} in a {version!r} dataset")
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
        validate_recoveries(data, meta)
        recov["started"] += meta.get("recoveries_started", 0)
        recov["completed"] += meta.get("recoveries_completed", 0)
        recov["cap_hit"] += bool(meta.get("recovery_cap_hit", False))
        recov["stale_label_episodes"] += stale_recovery_labels(meta)
        splits.check_episode_split(split, active_sets_of(data["active_primitives"]), pairs)
        if bool(data["task_done"][-1]) != bool(meta["task_done"]):
            raise ValueError(f"episode {ep['episode_index']}: task_done column and metadata disagree")
    return {"split": split, "episodes": len(ep_rows), "frames": info["total_frames"],
            "seeds": sorted(seeds), "schema_version": version, "recoveries": recov}


def nan_scalar(T: int) -> np.ndarray:
    return np.full(T, math.nan, dtype=np.float32)
