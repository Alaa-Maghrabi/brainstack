#!/usr/bin/env python3
"""Read the NFS `lerobot/libero` dataset (LeRobot **v3.0**) through GR00T's episode loader.

Isaac-GR00T's `LeRobotEpisodeLoader` (pinned commit 9fbe86ad) reads the LeRobot
**v2.x** layout: `meta/episodes.jsonl`, `meta/tasks.jsonl`, `meta/modality.json`,
one parquet and one mp4 PER EPISODE. `make models.pull NAME=libero` landed the
v3.0 layout instead: `meta/episodes/*/*.parquet`, `meta/tasks.parquet`, many
episodes per data parquet (`dataset_from_index`/`dataset_to_index`) and many
episodes per mp4 (`from_timestamp`/`to_timestamp`). Nothing may be re-downloaded
or re-encoded, so this module bridges the two without copying a single frame:

1. `ensure_view()` writes a METADATA-ONLY view directory on NFS
   (`<view>/meta/{info,modality,stats}.json`, `episodes.jsonl`, `tasks.jsonl`)
   and symlinks `<view>/data` and `<view>/videos` at the read-only source.
   The v2 metadata GR00T expects is derived from the v3 metadata; each
   `episodes.jsonl` line also carries the v3 locator (`"v3": {...}`).
2. `LiberoV3EpisodeLoader` subclasses the upstream loader and overrides only the
   two file-reading methods: the parquet rows come from the aggregated file by
   index range, the frames from the aggregated mp4 by timestamp range (PyAV).
   Everything else — joint-group slicing, language, statistics — is upstream.

## The modality mapping (LIBERO → GR00T `libero_sim`)

GR00T's pre-registered `libero_sim` embodiment (gr00t/configs/data/
embodiment_configs.py) wants video `image` + `wrist_image`, state
`x y z roll pitch yaw gripper` and action `x y z roll pitch yaw gripper` over a
16-step horizon, language `annotation.human.action.task_description`. The
dataset stores `observation.state[8]` = eef xyz (3) + eef axis-angle (3) +
gripper qpos (2) and `action[7]` = delta xyz (3) + delta axis-angle (3) +
gripper (1), the same layout `gr00t/eval/sim/LIBERO/libero_env.py` builds from
the live simulator, so the slices in MODALITY_JSON are positional.

## The gripper sign flip, and why it is done in the loader

`lerobot/libero` keeps LIBERO's NATIVE gripper action: **-1 = open, +1 = close**
(every episode starts with twenty -1 steps while the gripper qpos sits at its
open width). GR00T's LIBERO env, copied from OpenVLA, instead expects the policy
to emit the OpenVLA convention **1 = open, 0 = close**: `LiberoEnv.step` maps
[0,1] → [-1,1], binarises, then inverts the sign before robosuite sees it. A
policy trained on the raw column would therefore drive the gripper backwards at
eval time. `remap_gripper_action` (g = (1 - raw) / 2) is applied to every action
row the loader hands out, and `meta/stats.json` is written for the REMAPPED
column so normalisation matches. The env stays byte-for-byte upstream.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

GRIPPER_ACTION_DIM = 6
# The embodiment tag whose modality config this view is built for.
EMBODIMENT_TAG_VALUE = "libero_sim"

# Positional slices of the dataset's flat state/action vectors. `original_key`
# names the parquet column (default "observation.state"/"action").
MODALITY_JSON = {
    "state": {
        "x": {"start": 0, "end": 1},
        "y": {"start": 1, "end": 2},
        "z": {"start": 2, "end": 3},
        "roll": {"start": 3, "end": 4},
        "pitch": {"start": 4, "end": 5},
        "yaw": {"start": 5, "end": 6},
        "gripper": {"start": 6, "end": 8},
    },
    "action": {
        "x": {"start": 0, "end": 1},
        "y": {"start": 1, "end": 2},
        "z": {"start": 2, "end": 3},
        "roll": {"start": 3, "end": 4},
        "pitch": {"start": 4, "end": 5},
        "yaw": {"start": 5, "end": 6},
        "gripper": {"start": 6, "end": 7},
    },
    "video": {
        "image": {"original_key": "observation.images.image"},
        "wrist_image": {"original_key": "observation.images.image2"},
    },
    # The loader resolves `annotation.<subkey>` through this table: the parquet
    # column `task_index` is mapped to the task string via tasks.jsonl.
    "annotation": {
        "human.action.task_description": {"original_key": "task_index"},
    },
}

STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")
VIEW_MARKER = "view.json"
VIEW_FORMAT = 1


def remap_gripper_action(action: np.ndarray) -> np.ndarray:
    """LIBERO native {-1 open, +1 close} -> OpenVLA/GR00T {1 open, 0 close}, in place on a copy."""
    out = np.array(action, dtype=np.float32, copy=True)
    out[..., GRIPPER_ACTION_DIM] = (1.0 - out[..., GRIPPER_ACTION_DIM]) / 2.0
    return out


def remap_gripper_stats(stats: dict) -> dict:
    """Apply the affine remap g = (1 - raw)/2 to the action column's statistics.

    A decreasing affine map swaps min/max and q01/q99, halves std and maps the
    mean through the same formula. Exact, no data pass needed.
    """
    out = {k: list(map(float, stats[k])) for k in STAT_KEYS}
    d = GRIPPER_ACTION_DIM
    raw_min, raw_max = stats["min"][d], stats["max"][d]
    raw_q01, raw_q99 = stats["q01"][d], stats["q99"][d]
    out["mean"][d] = (1.0 - stats["mean"][d]) / 2.0
    out["std"][d] = stats["std"][d] / 2.0
    out["min"][d] = (1.0 - raw_max) / 2.0
    out["max"][d] = (1.0 - raw_min) / 2.0
    out["q01"][d] = (1.0 - raw_q99) / 2.0
    out["q99"][d] = (1.0 - raw_q01) / 2.0
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _source_fingerprint(source: Path) -> str:
    return _sha256_file(source / "meta" / "info.json")


def view_is_current(source: Path, view: Path) -> bool:
    marker = view / "meta" / VIEW_MARKER
    if not marker.is_file():
        return False
    try:
        meta = json.loads(marker.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        meta.get("format") == VIEW_FORMAT
        and meta.get("source_info_sha256") == _source_fingerprint(source)
        and (view / "meta" / "episodes.jsonl").is_file()
        and (view / "meta" / "stats.json").is_file()
        and (view / "data").is_dir()
        and (view / "videos").is_dir()
    )


def _episodes_v3(source: Path):
    """Return the v3 episodes table as a list of dicts, sorted by episode_index."""
    import pandas as pd

    files = sorted((source / "meta" / "episodes").glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"{source}/meta/episodes/*/*.parquet: no v3 episode metadata")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sort_values("episode_index").reset_index(drop=True)
    return df


def _task_index_per_episode(source: Path, info: dict) -> dict[int, int]:
    """episode_index -> task_index, read once from the data parquet files (two columns only)."""
    import pandas as pd

    out: dict[int, int] = {}
    for f in sorted((source / "data").glob("*/*.parquet")):
        df = pd.read_parquet(f, columns=["episode_index", "task_index"])
        firsts = df.groupby("episode_index", sort=False)["task_index"].first()
        for ep, ti in firsts.items():
            out[int(ep)] = int(ti)
    if len(out) != info["total_episodes"]:
        raise ValueError(
            f"found task indices for {len(out)} episodes, info.json says {info['total_episodes']}"
        )
    return out


def build_view(source: Path | str, view: Path | str) -> dict:
    """Write the metadata-only view of a LeRobot v3.0 LIBERO dataset. Returns the marker dict."""
    import pandas as pd
    from gr00t.data.stats import STATS_FINGERPRINTS_KEY, _compute_stats_fingerprint

    source, view = Path(source), Path(view)
    info = json.loads((source / "meta" / "info.json").read_text())
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise ValueError(
            f"{source} is codebase_version {info.get('codebase_version')!r}, not v3.x — "
            "GR00T reads v2.x natively; this bridge is for v3.0"
        )
    features = info["features"]
    for key in ("observation.state", "action"):
        if key not in features:
            raise ValueError(f"{source}: info.json has no feature {key!r}")
    if tuple(features["observation.state"]["shape"]) != (8,) or tuple(features["action"]["shape"]) != (7,):
        raise ValueError(
            "MODALITY_JSON is written for state[8]/action[7]; this dataset has "
            f"state{features['observation.state']['shape']} action{features['action']['shape']}"
        )
    video_keys = [v["original_key"] for v in MODALITY_JSON["video"].values()]
    for key in video_keys:
        if key not in features:
            raise ValueError(f"{source}: info.json has no video feature {key!r}")
    fps = float(info["fps"])

    (view / "meta").mkdir(parents=True, exist_ok=True)

    # data/ and videos/ are the SOURCE's, read-only, never copied.
    for sub in ("data", "videos"):
        link = view / sub
        target = source / sub
        if link.is_symlink() or link.exists():
            if link.is_symlink() and Path(os.readlink(link)) == target:
                continue
            if link.is_symlink() or link.is_file():
                link.unlink()
            else:
                raise FileExistsError(f"{link} exists and is a real directory; refusing to replace it")
        os.symlink(target, link)

    # tasks.jsonl — v3 tasks.parquet is indexed by the task string.
    tasks = pd.read_parquet(source / "meta" / "tasks.parquet")
    task_rows = sorted(
        ((int(ti), str(text)) for text, ti in zip(tasks.index, tasks["task_index"])),
        key=lambda t: t[0],
    )
    with open(view / "meta" / "tasks.jsonl", "w") as fh:
        for ti, text in task_rows:
            fh.write(json.dumps({"task_index": ti, "task": text}) + "\n")
    task_map = dict(task_rows)

    # episodes.jsonl — v2 fields GR00T reads + the v3 locator it does not know about.
    eps = _episodes_v3(source)
    ep_task = _task_index_per_episode(source, info)
    total_frames = 0
    with open(view / "meta" / "episodes.jsonl", "w") as fh:
        # to_dict, not itertuples: namedtuples cannot carry the v3 column names
        # ("videos/observation.images.image/chunk_index") and get renamed.
        for r in eps.to_dict("records"):
            ep = int(r["episode_index"])
            length = int(r["length"])
            total_frames += length
            videos = {}
            for key in video_keys:
                videos[key] = {
                    "chunk_index": int(r[f"videos/{key}/chunk_index"]),
                    "file_index": int(r[f"videos/{key}/file_index"]),
                    "from_timestamp": float(r[f"videos/{key}/from_timestamp"]),
                    "to_timestamp": float(r[f"videos/{key}/to_timestamp"]),
                }
            line = {
                "episode_index": ep,
                "tasks": [task_map[ep_task[ep]]],
                "length": length,
                "v3": {
                    "data_chunk_index": int(r["data/chunk_index"]),
                    "data_file_index": int(r["data/file_index"]),
                    "from_index": int(r["dataset_from_index"]),
                    "to_index": int(r["dataset_to_index"]),
                    "videos": videos,
                },
            }
            fh.write(json.dumps(line) + "\n")
    if total_frames != info["total_frames"]:
        raise ValueError(f"episode lengths sum to {total_frames}, info.json says {info['total_frames']}")

    # stats.json — LeRobot's own statistics (which carry q01/q99), the action
    # column remapped, plus GR00T's fingerprints so generate_stats() is a no-op
    # instead of trying to write into the read-only source.
    src_stats = json.loads((source / "meta" / "stats.json").read_text())
    lowdim = [f for f in features if "float" in features[f]["dtype"]]
    stats = {}
    fingerprints = {}
    for feat in lowdim:
        if feat not in src_stats:
            raise ValueError(f"{source}/meta/stats.json has no entry for {feat!r}")
        entry = {k: list(map(float, np.ravel(src_stats[feat][k]))) for k in STAT_KEYS}
        if feat == "action":
            entry = remap_gripper_stats(entry)
        stats[feat] = entry
        fingerprints[feat] = _compute_stats_fingerprint(feat, features[feat])
    stats[STATS_FINGERPRINTS_KEY] = fingerprints
    (view / "meta" / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    (view / "meta" / "modality.json").write_text(json.dumps(MODALITY_JSON, indent=2) + "\n")
    (view / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    marker = {
        "format": VIEW_FORMAT,
        "source": str(source),
        "source_info_sha256": _source_fingerprint(source),
        "codebase_version": info["codebase_version"],
        "embodiment_tag": EMBODIMENT_TAG_VALUE,
        "episodes": int(len(eps)),
        "frames": int(total_frames),
        "tasks": len(task_rows),
        "fps": fps,
        "gripper_action_remap": "g = (1 - raw) / 2  (LIBERO -1 open/+1 close -> 1 open/0 close)",
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (view / "meta" / VIEW_MARKER).write_text(json.dumps(marker, indent=2) + "\n")
    return marker


def ensure_view(source: Path | str, view: Path | str, force: bool = False) -> dict:
    source, view = Path(source), Path(view)
    if not force and view_is_current(source, view):
        return json.loads((view / "meta" / VIEW_MARKER).read_text())
    return build_view(source, view)


def decode_segment(path: Path | str, from_ts: float, to_ts: float, fps: float) -> np.ndarray:
    """Decode the frames of one episode out of an aggregated mp4, as (N, H, W, 3) uint8.

    Seeks to the keyframe at or before `from_ts`, then keeps every frame whose
    presentation time lies in [from_ts, to_ts). Half a frame period of slack
    absorbs the float timestamps v3 writes (0.1 * k is not exact in binary).
    """
    import av

    half = 0.5 / fps
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = stream.time_base
        start_pts = max(int(round((from_ts - half) / tb)), 0) if tb else 0
        container.seek(start_pts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * tb)
            if t < from_ts - half:
                continue
            if t >= to_ts - half:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise ValueError(f"{path}: no frames in [{from_ts}, {to_ts})")
    return np.stack(frames)


def make_loader_class():
    """Build the loader subclass lazily so this module imports without gr00t (host tests, docs)."""
    import pandas as pd
    from gr00t.data.dataset.lerobot_episode_loader import LANG_KEYS, LeRobotEpisodeLoader

    class LiberoV3EpisodeLoader(LeRobotEpisodeLoader):
        """Upstream loader over the view; only the two file readers know about v3."""

        def _load_metadata(self) -> None:
            super()._load_metadata()
            self._v3 = {int(ep["episode_index"]): ep["v3"] for ep in self.episodes_metadata}
            missing = [ep["episode_index"] for ep in self.episodes_metadata if "v3" not in ep]
            if missing:
                raise ValueError(
                    f"{self.dataset_path}/meta/episodes.jsonl: {len(missing)} episodes have no "
                    "'v3' locator — rebuild the view (ensure_view(force=True))"
                )
            self._parquet_cache: tuple[Path | None, pd.DataFrame | None] = (None, None)

        # ---- parquet: one aggregated file per many episodes, sliced by global index
        def _read_episode_rows(self, episode_index: int) -> pd.DataFrame:
            loc = self._v3[episode_index]
            path = (
                self.dataset_path
                / "data"
                / f"chunk-{loc['data_chunk_index']:03d}"
                / f"file-{loc['data_file_index']:03d}.parquet"
            )
            cached_path, cached_df = self._parquet_cache
            if cached_path != path:
                cached_df = pd.read_parquet(path)
                self._parquet_cache = (path, cached_df)
            rows = cached_df[
                (cached_df["index"] >= loc["from_index"]) & (cached_df["index"] < loc["to_index"])
            ].reset_index(drop=True)
            if len(rows) != loc["to_index"] - loc["from_index"]:
                raise ValueError(
                    f"episode {episode_index}: {len(rows)} rows for index range "
                    f"[{loc['from_index']}, {loc['to_index']}) in {path}"
                )
            rows = rows.copy()
            rows["action"] = rows["action"].map(lambda a: remap_gripper_action(np.asarray(a)))
            rows["observation.state"] = rows["observation.state"].map(
                lambda s: np.asarray(s, dtype=np.float32)
            )
            return rows

        def _load_parquet_data(self, episode_index: int) -> pd.DataFrame:
            # Same processing as upstream, over rows read the v3 way.
            original_df = self._read_episode_rows(episode_index)
            loaded_df = pd.DataFrame()
            if "language" in self.modality_configs:
                for key in self.modality_configs["language"].modality_keys:
                    if key in LANG_KEYS:
                        continue
                    assert key.startswith("annotation.")
                    subkey = key.replace("annotation.", "")
                    assert subkey in self.modality_meta["annotation"], (
                        f"Key {subkey} not found in language modality"
                    )
                    original_key = self.modality_meta["annotation"][subkey].get("original_key", key)
                    loaded_df[f"language.{key}"] = original_df[original_key].apply(
                        lambda x: self.tasks_map[int(x)]
                    )
            for modality_type in ["state", "action"]:
                if modality_type not in self.modality_configs:
                    continue
                joint_groups_df = self._extract_joint_groups(
                    original_df,
                    self.modality_configs[modality_type].modality_keys,
                    modality_type,
                )
                for joint_group in joint_groups_df.columns:
                    loaded_df[f"{modality_type}.{joint_group}"] = joint_groups_df[joint_group]
            return loaded_df

        # ---- video: one aggregated mp4 per many episodes, sliced by timestamp
        def _load_video_data(self, episode_index: int, indices: np.ndarray) -> dict[str, np.ndarray]:
            video_data: dict[str, np.ndarray] = {}
            if "video" not in self.modality_configs:
                return video_data
            loc = self._v3[episode_index]
            indices = np.asarray(indices)
            for image_key in self.modality_configs["video"].modality_keys:
                meta_key = self._video_key_mapping.get(image_key, image_key)
                original_key = self.modality_meta["video"][meta_key].get(
                    "original_key", f"observation.images.{meta_key}"
                )
                assert original_key in self.feature_config, (
                    f"Original key {original_key} not found in feature config"
                )
                v = loc["videos"][original_key]
                path = (
                    self.dataset_path
                    / "videos"
                    / original_key
                    / f"chunk-{v['chunk_index']:03d}"
                    / f"file-{v['file_index']:03d}.mp4"
                )
                frames = decode_segment(path, v["from_timestamp"], v["to_timestamp"], self.fps)
                expected = loc["to_index"] - loc["from_index"]
                if len(frames) != expected:
                    raise ValueError(
                        f"episode {episode_index} {original_key}: decoded {len(frames)} frames, "
                        f"expected {expected} ({path} [{v['from_timestamp']}, {v['to_timestamp']}))"
                    )
                video_data[image_key] = frames[indices]
            return video_data

    return LiberoV3EpisodeLoader


def install_loader() -> type:
    """Point every upstream module that instantiates LeRobotEpisodeLoader at the v3 subclass."""
    import gr00t.data.dataset.sharded_single_step_dataset as sssd
    import gr00t.data.stats as stats

    cls = make_loader_class()
    sssd.LeRobotEpisodeLoader = cls
    stats.LeRobotEpisodeLoader = cls
    return cls
