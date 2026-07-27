#!/usr/bin/env python3
"""Write LeRobot **v3.0** datasets by hand, so sim episodes need no reformat.

WHY BY HAND: phase0-lerobot pins `lerobot==0.4.4`, whose `CODEBASE_VERSION` is
`"v3.0"` — but 0.4.4 supports Python 3.10/3.11 only, and this stack's Isaac Sim
6.0.1 image is Python 3.12. LeRobot cannot be imported where the episodes are
generated, so the layout is written directly and pinned by
`test_harvest_offline.py` instead. Every constant below was read out of the
lerobot 0.4.4 wheel, not remembered:

    CODEBASE_VERSION      = "v3.0"           lerobot/datasets/lerobot_dataset.py
    DEFAULT_DATA_PATH     = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    DEFAULT_EPISODES_PATH = "meta/episodes/chunk-{...}/file-{...}.parquet"
    DEFAULT_TASKS_PATH    = "meta/tasks.parquet"
    INFO_PATH             = "meta/info.json"     STATS_PATH = "meta/stats.json"
    DEFAULT_CHUNK_SIZE    = 1000                 DEFAULT_DATA_FILE_SIZE_IN_MB = 100
    DEFAULT_QUANTILES     = [0.01, 0.10, 0.50, 0.90, 0.99]

Layout produced (v3.0 aggregates many episodes per file, unlike v2.1's
one-parquet-per-episode):

    meta/info.json                          codebase_version, fps, features, totals
    meta/tasks.parquet                      task string index -> task_index
    meta/episodes/chunk-000/file-000.parquet  one row per episode + flattened stats
    meta/stats.json                         dataset-wide aggregated stats
    data/chunk-000/file-000.parquet         every frame of every episode

Type mapping follows `get_hf_features_from_features`: a feature of shape `(1,)`
is a SCALAR column, and shape `(n,)` with n > 1 is a list column. Getting that
backwards is the difference between a dataset LeRobot loads and one it rejects.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CODEBASE_VERSION = "v3.0"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
TASKS_PATH = "meta/tasks.parquet"
INFO_PATH = "meta/info.json"
STATS_PATH = "meta/stats.json"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_DATA_FILE_SIZE_IN_MB = 100
DEFAULT_VIDEO_FILE_SIZE_IN_MB = 200
QUANTILES = [0.01, 0.10, 0.50, 0.90, 0.99]

# Added to every dataset by LeRobot itself; callers supply only their own keys.
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}


def feature_stats(array: np.ndarray) -> dict[str, np.ndarray]:
    """Per-feature stats in LeRobot's shape convention.

    `(T,)` reduces to shape `(1,)` (keepdims) and `(T, n)` to `(n,)` — the same
    thing `compute_episode_stats` does with `axis=0`. The quantiles here are
    exact; LeRobot's are a streaming approximation above one sample. Exact is
    the safer direction to differ in, and the aggregation below is identical.
    """
    a = np.asarray(array)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    stats = {
        "min": a.min(axis=0),
        "max": a.max(axis=0),
        "mean": a.mean(axis=0),
        "std": a.std(axis=0),
        "count": np.array([a.shape[0]]),
    }
    for q in QUANTILES:
        stats[f"q{int(q * 100):02d}"] = np.quantile(a, q, axis=0)
    return stats


def aggregate_stats(stats_list: list[dict[str, dict]]) -> dict[str, dict]:
    """Merge per-episode stats — LeRobot's `aggregate_feature_stats`, verbatim in
    behaviour: min/max by extremum, mean count-weighted, std by the parallel
    (Chan) variance algorithm, quantiles count-weighted."""
    keys = {k for s in stats_list for k in s}
    out: dict[str, dict] = {}
    for key in keys:
        per_ep = [s[key] for s in stats_list if key in s]
        means = np.stack([s["mean"] for s in per_ep])
        variances = np.stack([np.asarray(s["std"]) ** 2 for s in per_ep])
        counts = np.stack([np.asarray(s["count"]) for s in per_ep])
        total_count = counts.sum(axis=0)
        while counts.ndim < means.ndim:
            counts = np.expand_dims(counts, axis=-1)
        total_mean = (means * counts).sum(axis=0) / total_count
        delta = means - total_mean
        total_var = ((variances + delta**2) * counts).sum(axis=0) / total_count
        agg = {
            "min": np.min(np.stack([s["min"] for s in per_ep]), axis=0),
            "max": np.max(np.stack([s["max"] for s in per_ep]), axis=0),
            "mean": total_mean,
            "std": np.sqrt(total_var),
            "count": total_count,
        }
        for q_key in [k for k in per_ep[0] if k.startswith("q") and k[1:].isdigit()]:
            values = np.stack([s[q_key] for s in per_ep])
            agg[q_key] = (values * counts).sum(axis=0) / total_count
        out[key] = agg
    return out


class LeRobotV3Writer:
    """Accumulate episodes in memory, then write the whole dataset once.

    In-memory is the right call at this scale — a harvest batch is a handful of
    short state-only episodes (tens of KB) — and it means the dataset on NFS is
    either complete or absent, never half-written from a crashed run.
    """

    def __init__(self, root: str | Path, fps: int, robot_type: str,
                 features: dict, task: str) -> None:
        self.root = Path(root)
        self.fps = int(fps)
        self.robot_type = robot_type
        self.task = task
        self.features = {**features, **DEFAULT_FEATURES}
        for key, ft in features.items():
            if len(ft["shape"]) != 1:
                raise ValueError(f"{key}: only 1-D features are supported here, got {ft['shape']}")
        self._episodes: list[dict] = []
        self._frames: list[dict] = []
        self._total_frames = 0

    # ---------------------------------------------------------------- episodes
    def add_episode(self, data: dict[str, np.ndarray]) -> dict:
        """`data` maps each caller-supplied feature key to a `(T, n)` array."""
        missing = {k for k in self.features if k not in DEFAULT_FEATURES} - set(data)
        if missing:
            raise ValueError(f"episode is missing features: {sorted(missing)}")
        lengths = {k: len(v) for k, v in data.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"features disagree on episode length: {lengths}")

        length = next(iter(lengths.values()))
        if length == 0:
            raise ValueError("refusing to write a zero-frame episode")
        ep_index = len(self._episodes)
        start = self._total_frames

        frame = {k: np.asarray(v, dtype=self.features[k]["dtype"]) for k, v in data.items()}
        frame["timestamp"] = (np.arange(length, dtype=np.float32) / self.fps)
        frame["frame_index"] = np.arange(length, dtype=np.int64)
        frame["episode_index"] = np.full(length, ep_index, dtype=np.int64)
        frame["index"] = np.arange(start, start + length, dtype=np.int64)
        frame["task_index"] = np.zeros(length, dtype=np.int64)  # one task per harvest

        stats = {k: feature_stats(v) for k, v in frame.items()}
        self._frames.append(frame)
        self._total_frames += length
        episode = {
            "episode_index": ep_index,
            "tasks": [self.task],
            "length": length,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": start,
            "dataset_to_index": start + length,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
            "_stats": stats,
        }
        self._episodes.append(episode)
        return episode

    # ----------------------------------------------------------------- writing
    def finalize(self) -> dict:
        """Write every file and return the info dict that was written."""
        if not self._episodes:
            raise ValueError("no episodes to write")
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.root.mkdir(parents=True, exist_ok=True)

        # -- data/chunk-000/file-000.parquet: every frame of every episode.
        columns, schema_fields = {}, []
        for key, ft in self.features.items():
            arrays = [ep[key] for ep in self._frames]
            stacked = np.concatenate(arrays, axis=0)
            arrow_dtype = pa.float32() if ft["dtype"] == "float32" else pa.int64()
            if ft["shape"] == (1,):  # scalar column, per get_hf_features_from_features
                columns[key] = pa.array(stacked.reshape(-1), type=arrow_dtype)
                schema_fields.append(pa.field(key, arrow_dtype))
            else:
                columns[key] = pa.array([row.tolist() for row in stacked],
                                        type=pa.list_(arrow_dtype))
                schema_fields.append(pa.field(key, pa.list_(arrow_dtype)))
        data_path = self.root / DATA_PATH.format(chunk_index=0, file_index=0)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns, schema=pa.schema(schema_fields)), data_path)

        # -- meta/episodes/...: one row per episode, stats flattened as stats/<ft>/<stat>.
        ep_cols: dict[str, list] = {}
        for ep in self._episodes:
            for key, value in ep.items():
                if key == "_stats":
                    continue
                ep_cols.setdefault(key, []).append(value)
            for ft_key, ft_stats in ep["_stats"].items():
                for stat_key, value in ft_stats.items():
                    ep_cols.setdefault(f"stats/{ft_key}/{stat_key}", []).append(
                        np.asarray(value).reshape(-1).tolist())
        episodes_path = self.root / EPISODES_PATH.format(chunk_index=0, file_index=0)
        episodes_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(ep_cols), episodes_path)

        # -- meta/tasks.parquet: written through pandas exactly as LeRobot does
        # (`pd.DataFrame({"task_index": ...}, index=tasks).to_parquet(path)`),
        # so the unnamed string index round-trips through `load_tasks`.
        tasks_path = self.root / TASKS_PATH
        tasks_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"task_index": [0]}, index=[self.task]).to_parquet(tasks_path)

        # -- meta/stats.json
        agg = aggregate_stats([ep["_stats"] for ep in self._episodes])
        stats_json = {k: {sk: np.asarray(sv).reshape(-1).tolist() for sk, sv in v.items()}
                      for k, v in agg.items()}
        (self.root / STATS_PATH).write_text(json.dumps(stats_json, indent=4) + "\n")

        # -- meta/info.json
        info = {
            "codebase_version": CODEBASE_VERSION,
            "robot_type": self.robot_type,
            "total_episodes": len(self._episodes),
            "total_frames": self._total_frames,
            "total_tasks": 1,
            "chunks_size": DEFAULT_CHUNK_SIZE,
            "data_files_size_in_mb": DEFAULT_DATA_FILE_SIZE_IN_MB,
            "video_files_size_in_mb": DEFAULT_VIDEO_FILE_SIZE_IN_MB,
            "fps": self.fps,
            "splits": {"train": f"0:{len(self._episodes)}"},
            "data_path": DATA_PATH,
            "video_path": None,  # state-only harvest; no cameras yet
            "features": {k: {"dtype": ft["dtype"], "shape": list(ft["shape"]),
                             "names": ft["names"]}
                         for k, ft in self.features.items()},
        }
        (self.root / INFO_PATH).write_text(json.dumps(info, indent=4) + "\n")
        return info
