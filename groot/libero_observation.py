#!/usr/bin/env python3
"""One REAL LIBERO observation out of the NFS dataset, shaped for the GR00T policy server.

Reads the metadata-only view groot/libero_v3.py writes over `lerobot/libero`
(LeRobot v3.0): the episode's v3 locator from `meta/episodes.jsonl`, the row
from the aggregated parquet, the frame from the aggregated mp4 by timestamp
(PyAV, same `decode_segment` the fine-tune loader uses), the slices from
`meta/modality.json`. Returns the nested batched observation `Gr00tPolicy`
validates (video uint8 (1,1,H,W,3), state float32 (1,1,D), language [[task]])
plus the dataset's own next `horizon` actions — gripper REMAPPED exactly as the
fine-tune saw them (1 open / 0 close) — so a served chunk can be compared with
what the demonstrator did. Needs pandas + pyarrow + av: runs in the image.

    obs, gt_actions, meta = load_observation("/checkpoints/groot/datasets/libero-groot-view",
                                             episode=0, frame=0, horizon=16)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import libero_v3  # noqa: E402

LANGUAGE_KEY = "annotation.human.action.task_description"


def _episode_record(view: Path, episode: int) -> dict:
    with open(view / "meta" / "episodes.jsonl") as fh:
        for line in fh:
            rec = json.loads(line)
            if int(rec["episode_index"]) == episode:
                if "v3" not in rec:
                    raise ValueError(f"{view}/meta/episodes.jsonl: episode {episode} has no v3 locator")
                return rec
    raise IndexError(f"episode {episode} not in {view}/meta/episodes.jsonl")


def load_observation(view: str | Path, episode: int = 0, frame: int = 0, horizon: int = 16):
    """-> (observation, gt_actions (n<=horizon, 7) float32 remapped, meta dict)."""
    import pandas as pd

    view = Path(view)
    info = json.loads((view / "meta" / "info.json").read_text())
    modality = json.loads((view / "meta" / "modality.json").read_text())
    fps = float(info["fps"])
    rec = _episode_record(view, episode)
    loc = rec["v3"]
    length = int(rec["length"])
    if not (0 <= frame < length):
        raise IndexError(f"frame {frame} outside episode {episode} (length {length})")

    parquet = view / "data" / f"chunk-{loc['data_chunk_index']:03d}" / f"file-{loc['data_file_index']:03d}.parquet"
    df = pd.read_parquet(parquet, columns=["index", "observation.state", "action"])
    lo, hi = loc["from_index"] + frame, min(loc["from_index"] + frame + horizon, loc["to_index"])
    rows = df[(df["index"] >= lo) & (df["index"] < hi)].sort_values("index")
    if len(rows) != hi - lo:
        raise ValueError(f"{parquet}: {len(rows)} rows for index range [{lo}, {hi})")
    state_vec = np.asarray(rows["observation.state"].iloc[0], dtype=np.float32)
    gt_actions = libero_v3.remap_gripper_action(np.stack([np.asarray(a) for a in rows["action"]]))

    state = {}
    for key, sl in modality["state"].items():
        state[key] = state_vec[sl["start"]:sl["end"]].reshape(1, 1, -1).astype(np.float32)

    video = {}
    t0 = float(loc["videos"][next(iter(loc["videos"]))]["from_timestamp"]) + frame / fps
    for key, spec in modality["video"].items():
        original = spec["original_key"]
        v = loc["videos"][original]
        path = view / "videos" / original / f"chunk-{v['chunk_index']:03d}" / f"file-{v['file_index']:03d}.mp4"
        start = float(v["from_timestamp"]) + frame / fps
        frames = libero_v3.decode_segment(path, start, start + 1.0 / fps, fps)
        video[key] = frames[:1][None].astype(np.uint8)  # (1, 1, H, W, 3)

    task = rec["tasks"][0]
    observation = {"video": video, "state": state, "language": {LANGUAGE_KEY: [[task]]}}
    meta = {
        "view": str(view),
        "episode": episode,
        "frame": frame,
        "episode_length": length,
        "timestamp_s": round(t0, 3),
        "task": task,
        "video_shapes": {k: list(v.shape) for k, v in video.items()},
        "state_dims": {k: int(v.shape[-1]) for k, v in state.items()},
        "gt_actions": int(len(gt_actions)),
        "gripper_action_remap": "g = (1 - raw) / 2",
    }
    return observation, gt_actions.astype(np.float32), meta
