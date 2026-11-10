#!/usr/bin/env python3
"""One REAL Z1 pick-and-place observation out of the NFS harvest, shaped for the GR00T policy server.

The Z1 counterpart of `libero_observation.py`, same signature and return shape,
read through the view `z1_v3.py` writes: the episode's v3 locator, the row from
the data parquet, the frame decoded from the parquet's inline PNG column, the
slices from `meta/modality.json`. The ground-truth actions are the harvest's
commanded ABSOLUTE joint targets, unchanged — what a served chunk must be
comparable with, since the policy converts its relative arm action back to
absolute before answering.

    obs, gt_actions, meta = load_observation("/checkpoints/groot/datasets/z1-pickplace-groot-view",
                                             episode=0, frame=0, horizon=16)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import z1_v3  # noqa: E402
from libero_observation import _episode_record  # noqa: E402

LANGUAGE_KEY = z1_v3.LANGUAGE_KEY


def load_observation(view: str | Path, episode: int = 0, frame: int = 0, horizon: int = z1_v3.ACTION_HORIZON):
    """-> (observation, gt_actions (n<=horizon, 7) float32 absolute joint targets, meta dict)."""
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
    index = df["index"].to_numpy()
    lo, hi = loc["from_index"] + frame, min(loc["from_index"] + frame + horizon, loc["to_index"])
    rows = np.flatnonzero((index >= lo) & (index < hi))
    if len(rows) != hi - lo or rows[-1] - rows[0] + 1 != len(rows):
        raise ValueError(f"{parquet}: {len(rows)} rows for index range [{lo}, {hi})")
    state_vec = np.asarray(df["observation.state"].iloc[rows[0]], dtype=np.float32)
    gt_actions = np.stack([np.asarray(a, dtype=np.float32) for a in df["action"].iloc[rows]])

    state = {}
    for key, sl in modality["state"].items():
        state[key] = state_vec[sl["start"]:sl["end"]].reshape(1, 1, -1).astype(np.float32)

    video = {}
    for key, spec in modality["video"].items():
        frames = z1_v3.read_frames(parquet, spec["original_key"], int(rows[0]), 1)
        video[key] = frames[None].astype(np.uint8)  # (1, 1, H, W, 3)

    task = rec["tasks"][0]
    observation = {"video": video, "state": state, "language": {LANGUAGE_KEY: [[task]]}}
    meta = {
        "view": str(view),
        "dataset": "z1",
        "episode": episode,
        "frame": frame,
        "episode_length": length,
        "timestamp_s": round(frame / fps, 3),
        "task": task,
        "video_shapes": {k: list(v.shape) for k, v in video.items()},
        "state_dims": {k: int(v.shape[-1]) for k, v in state.items()},
        "gt_actions": int(len(gt_actions)),
        "gt_actions_are": "absolute joint position targets, harvest order (joint1..joint6, jointGripper)",
    }
    return observation, gt_actions.astype(np.float32), meta
