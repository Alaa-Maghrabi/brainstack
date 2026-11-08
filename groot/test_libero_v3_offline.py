#!/usr/bin/env python3
"""Offline test of libero_v3.py: a synthetic LeRobot v3.0 dataset through GR00T's loader API.

    python /opt/brainstack/test_libero_v3_offline.py      (inside brainstack-groot; `make groot.test`)

No GPU, no NFS, no model. Writes a two-episode v3.0 dataset (aggregated parquet,
aggregated mp4 per camera, v3 episodes/tasks metadata, LeRobot-style stats.json),
builds the view, and pins what the GPU run depends on:
  - the view's v2 metadata and symlinks,
  - episode rows sliced by global index, frames sliced by TIMESTAMP out of the
    shared mp4 (episode 1 starts mid-file — the frame colours prove the offset),
  - the gripper remap on actions AND on the statistics,
  - upstream `extract_step_data` / `get_dataset_statistics` over the result,
  - upstream `generate_stats` leaving the view's stats.json alone.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_v3  # noqa: E402

FPS = 10
H = W = 32
LENGTHS = [20, 30]
TASKS = ["put the bowl on the plate", "open the drawer"]


def _frame_color(ep: int, i: int) -> np.ndarray:
    """A flat colour per (episode, frame) so a decoded frame identifies itself."""
    return np.array([40 + 90 * ep, 8 * i + 20, 200 - 5 * i], dtype=np.uint8)


def _write_video(path: Path, frames: np.ndarray) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.time_base = Fraction(1, FPS)
        for i, arr in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def make_v3_dataset(root: Path) -> None:
    import pandas as pd

    meta = root / "meta"
    meta.mkdir(parents=True)
    features = {
        "observation.images.image": {"dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"]},
        "observation.images.image2": {"dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": [8], "names": ["state"]},
        "action": {"dtype": "float32", "shape": [7], "names": ["actions"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    info = {
        "codebase_version": "v3.0", "robot_type": "panda", "total_episodes": 2,
        "total_frames": sum(LENGTHS), "total_tasks": 2, "chunks_size": 1000,
        "data_files_size_in_mb": 100, "video_files_size_in_mb": 500, "fps": float(FPS),
        "splits": {"train": "0:2"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info))

    rows, ep_rows = [], []
    gidx = 0
    all_frames = {k: [] for k in ("observation.images.image", "observation.images.image2")}
    for ep, n in enumerate(LENGTHS):
        from_ts = gidx / FPS
        for i in range(n):
            state = np.array([0.1 * ep, 0.2, 0.7, 3.1, 0.0, -0.1, 0.03, -0.03], np.float32)
            raw_grip = -1.0 if i < n // 2 else 1.0  # open first half, close second half
            action = np.array([0.01 * i, 0, 0, 0, 0, 0, raw_grip], np.float32)
            rows.append({"observation.state": state, "action": action, "timestamp": np.float32(i / FPS),
                         "frame_index": i, "episode_index": ep, "index": gidx, "task_index": ep})
            for k in all_frames:
                shade = 0 if k.endswith("image") else 30
                all_frames[k].append(np.broadcast_to(_frame_color(ep, i) // 1 + shade, (H, W, 3)).astype(np.uint8))
            gidx += 1
        to_ts = gidx / FPS
        er = {"episode_index": ep, "length": n, "dataset_from_index": gidx - n, "dataset_to_index": gidx,
              "data/chunk_index": 0, "data/file_index": 0}
        for k in all_frames:
            er.update({f"videos/{k}/chunk_index": 0, f"videos/{k}/file_index": 0,
                       f"videos/{k}/from_timestamp": from_ts, f"videos/{k}/to_timestamp": to_ts})
        ep_rows.append(er)
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(ep_rows).to_parquet(meta / "episodes" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"task_index": [0, 1]}, index=TASKS).to_parquet(meta / "tasks.parquet")
    for k, frames in all_frames.items():
        _write_video(root / "videos" / k / "chunk-000" / "file-000.mp4", np.stack(frames))

    acts = np.stack([r["action"] for r in rows])
    states = np.stack([r["observation.state"] for r in rows])
    ts = np.array([r["timestamp"] for r in rows], np.float32)[:, None]

    def lerobot_stats(a):
        return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
                "std": a.std(0).tolist(), "count": [len(a)], "q01": np.quantile(a, 0.01, 0).tolist(),
                "q10": np.quantile(a, 0.1, 0).tolist(), "q50": np.quantile(a, 0.5, 0).tolist(),
                "q90": np.quantile(a, 0.9, 0).tolist(), "q99": np.quantile(a, 0.99, 0).tolist()}

    (meta / "stats.json").write_text(json.dumps({
        "observation.state": lerobot_stats(states), "action": lerobot_stats(acts), "timestamp": lerobot_stats(ts),
    }))


class LiberoV3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="libero_v3_"))
        cls.source = cls.tmp / "libero"
        cls.view = cls.tmp / "view"
        make_v3_dataset(cls.source)
        cls.marker = libero_v3.ensure_view(cls.source, cls.view)
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

        cls.mc = MODALITY_CONFIGS["libero_sim"]
        cls.loader = libero_v3.make_loader_class()(dataset_path=cls.view, modality_configs=cls.mc)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_view_layout(self):
        meta = self.view / "meta"
        for name in ("info.json", "modality.json", "stats.json", "episodes.jsonl", "tasks.jsonl", "view.json"):
            self.assertTrue((meta / name).is_file(), name)
        self.assertTrue((self.view / "data").is_symlink() and (self.view / "data" / "chunk-000").is_dir())
        self.assertTrue((self.view / "videos").is_symlink())
        self.assertEqual(self.marker["episodes"], 2)
        self.assertEqual(self.marker["frames"], sum(LENGTHS))
        eps = [json.loads(l) for l in (meta / "episodes.jsonl").read_text().splitlines()]
        self.assertEqual([e["length"] for e in eps], LENGTHS)
        self.assertEqual(eps[1]["tasks"], [TASKS[1]])
        self.assertEqual(eps[1]["v3"]["from_index"], LENGTHS[0])
        self.assertAlmostEqual(eps[1]["v3"]["videos"]["observation.images.image"]["from_timestamp"], LENGTHS[0] / FPS)
        modality = json.loads((meta / "modality.json").read_text())
        self.assertEqual(modality["state"]["gripper"], {"start": 6, "end": 8})
        self.assertEqual(modality["action"]["gripper"], {"start": 6, "end": 7})
        self.assertEqual(modality["video"]["wrist_image"]["original_key"], "observation.images.image2")

    def test_view_is_reused_not_rebuilt(self):
        before = (self.view / "meta" / "view.json").read_text()
        marker = libero_v3.ensure_view(self.source, self.view)
        self.assertEqual(before, (self.view / "meta" / "view.json").read_text())
        self.assertEqual(marker["written_at"], self.marker["written_at"])
        self.assertTrue(libero_v3.view_is_current(self.source, self.view))

    def test_stats_remapped_and_fingerprinted(self):
        from gr00t.data.stats import STATS_FINGERPRINTS_KEY, generate_stats

        stats = json.loads((self.view / "meta" / "stats.json").read_text())
        g = libero_v3.GRIPPER_ACTION_DIM
        # raw gripper is {-1, +1} -> remapped {1, 0}
        self.assertAlmostEqual(stats["action"]["min"][g], 0.0)
        self.assertAlmostEqual(stats["action"]["max"][g], 1.0)
        self.assertAlmostEqual(stats["action"]["q01"][g], 0.0)
        self.assertAlmostEqual(stats["action"]["q99"][g], 1.0)
        self.assertAlmostEqual(stats["action"]["mean"][g], 0.5, places=1)
        self.assertEqual(set(stats[STATS_FINGERPRINTS_KEY]), {"observation.state", "action", "timestamp"})
        self.assertNotIn("count", stats["action"])
        # upstream's generate_stats must see fresh fingerprints and not rewrite the file
        before = (self.view / "meta" / "stats.json").read_bytes()
        generate_stats(self.view)
        self.assertEqual(before, (self.view / "meta" / "stats.json").read_bytes())

    def test_remap_helpers(self):
        a = libero_v3.remap_gripper_action(np.array([[0, 0, 0, 0, 0, 0, -1.0], [0, 0, 0, 0, 0, 0, 1.0]], np.float32))
        self.assertEqual(a[:, 6].tolist(), [1.0, 0.0])
        s = libero_v3.remap_gripper_stats({"mean": [0] * 6 + [-0.2], "std": [1] * 6 + [0.98],
                                           "min": [0] * 6 + [-1], "max": [0] * 6 + [1],
                                           "q01": [0] * 6 + [-1], "q99": [0] * 6 + [1]})
        self.assertAlmostEqual(s["mean"][6], 0.6)
        self.assertAlmostEqual(s["std"][6], 0.49)
        self.assertEqual((s["min"][6], s["max"][6]), (0.0, 1.0))

    def test_episode_rows_and_frames(self):
        from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
        from gr00t.data.embodiment_tags import EmbodimentTag

        self.assertEqual(len(self.loader), 2)
        self.assertEqual(self.loader.get_episode_lengths(), LENGTHS)
        df = self.loader[1]  # starts mid-parquet and mid-mp4
        self.assertEqual(len(df), LENGTHS[1])
        for col in ("video.image", "video.wrist_image", "state.x", "state.gripper", "action.gripper",
                    "language.annotation.human.action.task_description"):
            self.assertIn(col, df.columns)
        self.assertEqual(df["language.annotation.human.action.task_description"].iloc[0], TASKS[1])
        self.assertEqual(np.asarray(df["state.gripper"].iloc[0]).shape, (2,))
        self.assertAlmostEqual(float(df["state.x"].iloc[0][0]), 0.1, places=5)
        grip = np.array([float(np.asarray(v)[0]) for v in df["action.gripper"]])
        self.assertEqual(grip[: LENGTHS[1] // 2].tolist(), [1.0] * (LENGTHS[1] // 2))  # open -> 1
        self.assertEqual(grip[LENGTHS[1] // 2:].tolist(), [0.0] * (LENGTHS[1] - LENGTHS[1] // 2))  # close -> 0
        # frames: every decoded frame must carry its own (episode, index) colour
        for i in (0, 7, LENGTHS[1] - 1):
            frame = np.asarray(df["video.image"].iloc[i])
            self.assertEqual(frame.shape, (H, W, 3))
            got = frame.reshape(-1, 3).mean(0)
            want = _frame_color(1, i).astype(float)
            self.assertTrue(np.all(np.abs(got - want) < 12), f"frame {i}: {got} vs {want}")
        wrist = np.asarray(df["video.wrist_image"].iloc[0]).reshape(-1, 3).mean(0)
        self.assertTrue(np.all(np.abs(wrist - (_frame_color(1, 0).astype(float) + 30)) < 12))
        # upstream's step extraction over it
        step = extract_step_data(df, 3, self.mc, EmbodimentTag.LIBERO_PANDA)
        self.assertEqual(np.asarray(step.images["image"]).shape, (1, H, W, 3))
        self.assertEqual(np.asarray(step.actions["gripper"]).shape, (16, 1))
        self.assertEqual(np.asarray(step.states["gripper"]).shape, (1, 2))
        self.assertEqual(step.text, TASKS[1])

    def test_dataset_statistics_follow_upstream_shape(self):
        stats = self.loader.get_dataset_statistics()
        self.assertEqual(set(stats), {"state", "action"})
        self.assertEqual(len(stats["state"]["gripper"]["mean"]), 2)
        self.assertEqual(stats["action"]["gripper"]["q99"], [1.0])
        self.assertEqual(stats["action"]["gripper"]["q01"], [0.0])

    def test_install_loader_patches_upstream(self):
        import gr00t.data.dataset.sharded_single_step_dataset as sssd
        import gr00t.data.stats as st

        cls = libero_v3.install_loader()
        self.assertIs(sssd.LeRobotEpisodeLoader, cls)
        self.assertIs(st.LeRobotEpisodeLoader, cls)
        ds = sssd.ShardedSingleStepDataset(dataset_path=self.view, embodiment_tag=st.EmbodimentTag("libero_sim"),
                                           modality_configs=self.mc, shard_size=8, episode_sampling_rate=0.5)
        self.assertGreater(len(ds), 0)
        self.assertEqual(ds.get_effective_episode_length(0), LENGTHS[0] - 16 + 1)

    def test_rejects_non_v3(self):
        bad = self.tmp / "v2"
        (bad / "meta").mkdir(parents=True)
        (bad / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "features": {}}))
        with self.assertRaises(ValueError):
            libero_v3.build_view(bad, self.tmp / "v2view")


if __name__ == "__main__":
    unittest.main(verbosity=2)
