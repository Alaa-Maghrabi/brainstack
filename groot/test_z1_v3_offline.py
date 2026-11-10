#!/usr/bin/env python3
"""Offline test of the Z1 embodiment for GR00T: z1_v3.py, finetune_z1.py's recipe, z1_observation.py.

    python test_z1_v3_offline.py      (inside brainstack-groot; `make groot.test` runs the TREE copy)

No GPU, no NFS, no model. Writes a two-episode LeRobot v3.0 dataset shaped like
the Isaac pick-and-place harvest (ONE data parquet, the camera as an inline
`{bytes: PNG, path: None}` struct column, state/action (7,), two task strings),
builds the view and pins what the GPU fine-tune and the policy server depend on:
  - the modality config: one camera, arm(6)+gripper(1) state and action, 16-step
    chunks, arm RELATIVE to state.arm, gripper ABSOLUTE, registered under
    `new_embodiment` (twice is fine, a different config is refused),
  - the view: v2 metadata, `data/` linked, NO `videos/`, the marker naming the bridge,
  - rows by global index WITHOUT the PNG column, frames decoded from it at the
    episode's row offset (episode 1 starts mid-file — pixel-exact colours prove it),
  - actions left exactly as harvested (no LIBERO gripper remap leaks in),
  - upstream `extract_step_data`, `generate_stats` (leaves stats.json alone) and
    `generate_rel_stats` (writes arm-only relative stats equal to action - state),
  - the served-observation loader and serve_check's choice of it from the view,
  - `finetune_z1.py --check-data`'s verdict on the same view, and that the
    LIBERO recipe is unchanged by the sharing.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finetune_libero  # noqa: E402
import finetune_z1  # noqa: E402
import libero_v3  # noqa: E402
import serve_check  # noqa: E402
import z1_observation  # noqa: E402
import z1_v3  # noqa: E402

FPS = 30
H = W = 24
LENGTHS = [20, 30]
TASKS = ["pick up the blue cube and place it on the green pad",
         "pick up the red cube and place it on the green pad"]
IMG = z1_v3.IMAGE_COLUMN


def _frame_color(ep: int, i: int) -> np.ndarray:
    """A flat colour per (episode, frame); PNG is lossless, so a decoded frame names itself exactly."""
    return np.array([40 + 90 * ep, 8 * i + 20, 200 - 5 * i], dtype=np.uint8)


def _png(arr: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _state(ep: int, i: int) -> np.ndarray:
    return np.array([0.1 * ep, 1.8, -1.3, 1.0, 0.0, 0.05 * i, -0.9 + 0.02 * i], np.float32)


def _action(ep: int, i: int) -> np.ndarray:
    # commanded absolute joint targets: the state a step ahead on joint6, a jaw command
    a = _state(ep, i).copy()
    a[5] += 0.05
    a[6] = -0.8 if i < 10 else -0.1
    return a


def make_z1_dataset(root: Path, *, state_dim: int = 7, image_dtype: str = "image") -> None:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    meta = root / "meta"
    meta.mkdir(parents=True)
    features = {
        "action": {"dtype": "float32", "shape": [7], "names": [f"joint{j}" for j in range(1, 7)] + ["jointGripper"]},
        "observation.state": {"dtype": "float32", "shape": [state_dim], "names": None},
        "observation.velocity": {"dtype": "float32", "shape": [7], "names": None},
        "next.success": {"dtype": "bool", "shape": [1], "names": None},
        IMG: {"dtype": image_dtype, "shape": [H, W, 3], "names": ["height", "width", "channels"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    info = {
        "codebase_version": "v3.0", "robot_type": "unitree_z1_sim", "total_episodes": 2,
        "total_frames": sum(LENGTHS), "total_tasks": 2, "chunks_size": 1000,
        "data_files_size_in_mb": 100, "video_files_size_in_mb": 200, "fps": FPS,
        "splits": {"train": "0:2"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info))

    cols = {k: [] for k in ("action", "observation.state", "observation.velocity", "next.success", IMG,
                            "timestamp", "frame_index", "episode_index", "index", "task_index")}
    ep_rows, gidx = [], 0
    for ep, n in enumerate(LENGTHS):
        for i in range(n):
            state = _state(ep, i)
            cols["action"].append(_action(ep, i).tolist())
            cols["observation.state"].append((state if state_dim == 7 else np.append(state, 0.0)).tolist())
            cols["observation.velocity"].append([0.0] * 7)
            cols["next.success"].append(i == n - 1)
            cols[IMG].append({"bytes": _png(np.broadcast_to(_frame_color(ep, i), (H, W, 3)).copy()), "path": None})
            cols["timestamp"].append(i / FPS)
            cols["frame_index"].append(i)
            cols["episode_index"].append(ep)
            cols["index"].append(gidx)
            cols["task_index"].append(ep)
            gidx += 1
        ep_rows.append({"episode_index": ep, "tasks": [TASKS[ep]], "length": n,
                        "dataset_from_index": gidx - n, "dataset_to_index": gidx,
                        "data/chunk_index": 0, "data/file_index": 0})
    f32 = pa.list_(pa.float32())
    table = pa.table({
        "action": pa.array(cols["action"], f32),
        "observation.state": pa.array(cols["observation.state"], f32),
        "observation.velocity": pa.array(cols["observation.velocity"], f32),
        "next.success": pa.array(cols["next.success"], pa.bool_()),
        IMG: pa.array(cols[IMG], pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "timestamp": pa.array(cols["timestamp"], pa.float32()),
        "frame_index": pa.array(cols["frame_index"], pa.int64()),
        "episode_index": pa.array(cols["episode_index"], pa.int64()),
        "index": pa.array(cols["index"], pa.int64()),
        "task_index": pa.array(cols["task_index"], pa.int64()),
    })
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")  # one row group, as the harvest
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(ep_rows).to_parquet(meta / "episodes" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"task_index": [0, 1]}, index=TASKS).to_parquet(meta / "tasks.parquet")

    def lerobot_stats(a):
        a = np.asarray(a, np.float32)
        a = a[:, None] if a.ndim == 1 else a
        return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
                "std": a.std(0).tolist(), "count": [len(a)], "q01": np.quantile(a, 0.01, 0).tolist(),
                "q10": np.quantile(a, 0.1, 0).tolist(), "q50": np.quantile(a, 0.5, 0).tolist(),
                "q90": np.quantile(a, 0.9, 0).tolist(), "q99": np.quantile(a, 0.99, 0).tolist()}

    (meta / "stats.json").write_text(json.dumps({
        k: lerobot_stats(cols[k]) for k in ("action", "observation.state", "observation.velocity", "timestamp")
    }))


class Z1ModalityTest(unittest.TestCase):
    """The embodiment itself — what a checkpoint is trained and served under."""

    def test_spec_is_one_camera_six_joints_and_a_gripper(self):
        spec = z1_v3.MODALITY_SPEC
        self.assertEqual(spec["video"]["modality_keys"], ["front"])
        self.assertEqual(spec["state"]["modality_keys"], ["arm", "gripper"])
        self.assertEqual(spec["action"]["modality_keys"], ["arm", "gripper"])
        self.assertEqual(spec["action"]["delta_indices"], list(range(16)))
        self.assertEqual(spec["state"]["delta_indices"], [0])
        self.assertEqual(spec["language"]["modality_keys"], ["annotation.human.action.task_description"])
        mj = z1_v3.MODALITY_JSON
        for kind in ("state", "action"):
            self.assertEqual(mj[kind]["arm"], {"start": 0, "end": 6})
            self.assertEqual(mj[kind]["gripper"], {"start": 6, "end": 7})
        self.assertEqual(mj["video"]["front"]["original_key"], "observation.images.harvest_camera")
        self.assertEqual(mj["annotation"]["human.action.task_description"]["original_key"], "task_index")

    def test_arm_is_relative_to_its_state_and_the_gripper_absolute(self):
        from gr00t.data.types import ActionFormat, ActionRepresentation, ActionType

        mc = z1_v3.modality_config()
        arm, gripper = mc["action"].action_configs
        self.assertEqual((arm.rep, arm.type, arm.format, arm.state_key),
                         (ActionRepresentation.RELATIVE, ActionType.NON_EEF, ActionFormat.DEFAULT, "arm"))
        self.assertEqual((gripper.rep, gripper.type, gripper.state_key),
                         (ActionRepresentation.ABSOLUTE, ActionType.NON_EEF, None))
        self.assertEqual(len(mc["action"].delta_indices), z1_v3.ACTION_HORIZON)

    def test_registers_under_new_embodiment_idempotently_and_refuses_another_config(self):
        from gr00t.configs.data import embodiment_configs as ec
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.types import ModalityConfig

        self.assertEqual(EmbodimentTag.resolve(z1_v3.EMBODIMENT_TAG_NAME).value, z1_v3.EMBODIMENT_TAG_VALUE)
        first = z1_v3.register_modality_config()
        self.assertIs(ec.MODALITY_CONFIGS["new_embodiment"], first)
        self.assertIs(z1_v3.register_modality_config(), first)  # upstream would assert on a second register
        saved = ec.MODALITY_CONFIGS.pop("new_embodiment")
        try:
            other = z1_v3.modality_config()
            other["state"] = ModalityConfig(delta_indices=[0], modality_keys=["arm"])
            ec.MODALITY_CONFIGS["new_embodiment"] = other
            with self.assertRaises(RuntimeError):
                z1_v3.register_modality_config()
        finally:
            ec.MODALITY_CONFIGS["new_embodiment"] = saved

    def test_the_training_config_resolves_the_registered_embodiment(self):
        from gr00t.configs.base_config import get_default_config

        z1_v3.register_modality_config()
        config = get_default_config().load_dict({"data": {"download_cache": False, "datasets": [
            {"dataset_paths": ["/nonexistent"], "mix_ratio": 1.0, "embodiment_tag": "new_embodiment"}]}})
        self.assertIn("new_embodiment", config.data.modality_configs)
        self.assertEqual(config.data.modality_configs["new_embodiment"]["action"].modality_keys, ["arm", "gripper"])


class Z1V3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="z1_v3_"))
        cls.source = cls.tmp / "z1_sim_pickplace_v0"
        cls.view = cls.tmp / "view"
        make_z1_dataset(cls.source)
        cls.marker = z1_v3.ensure_view(cls.source, cls.view)
        cls.mc = z1_v3.register_modality_config()
        cls.loader = z1_v3.make_loader_class()(dataset_path=cls.view, modality_configs=cls.mc)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_view_layout_has_no_videos(self):
        meta = self.view / "meta"
        for name in ("info.json", "modality.json", "stats.json", "episodes.jsonl", "tasks.jsonl", "view.json"):
            self.assertTrue((meta / name).is_file(), name)
        self.assertTrue((self.view / "data").is_symlink() and (self.view / "data" / "chunk-000").is_dir())
        self.assertFalse((self.view / "videos").exists())
        self.assertEqual(self.marker["bridge"], "z1_v3")
        self.assertEqual(self.marker["embodiment_tag"], "new_embodiment")
        self.assertEqual(self.marker["links"], ["data"])
        self.assertEqual((self.marker["episodes"], self.marker["frames"], self.marker["tasks"]), (2, sum(LENGTHS), 2))
        self.assertNotIn("gripper_action_remap", self.marker)
        eps = [json.loads(l) for l in (meta / "episodes.jsonl").read_text().splitlines()]
        self.assertEqual([e["length"] for e in eps], LENGTHS)
        self.assertEqual(eps[1]["tasks"], [TASKS[1]])
        self.assertEqual((eps[1]["v3"]["from_index"], eps[1]["v3"]["to_index"]), (LENGTHS[0], sum(LENGTHS)))
        self.assertEqual(eps[1]["v3"]["videos"], {})
        self.assertEqual(json.loads((meta / "modality.json").read_text()), z1_v3.MODALITY_JSON)
        self.assertTrue(z1_v3.is_z1_view(self.view))

    def test_view_is_reused_not_rebuilt(self):
        before = (self.view / "meta" / "view.json").read_text()
        marker = z1_v3.ensure_view(self.source, self.view)
        self.assertEqual(before, (self.view / "meta" / "view.json").read_text())
        self.assertEqual(marker["written_at"], self.marker["written_at"])
        # the LIBERO currency check wants videos/ and must not mistake this view for its own
        self.assertFalse(libero_v3.view_is_current(self.source, self.view))
        self.assertTrue(libero_v3.view_is_current(self.source, self.view, z1_v3.VIEW_LINKS))

    def test_rows_are_read_without_the_png_column(self):
        path = self.loader._data_file(0)
        rows = self.loader._file_rows(path)
        self.assertNotIn(IMG, rows.columns)
        self.assertEqual(len(rows), sum(LENGTHS))
        for col in ("index", "task_index", "observation.state", "action"):
            self.assertIn(col, rows.columns)

    def test_episode_rows_frames_and_untouched_actions(self):
        from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
        from gr00t.data.embodiment_tags import EmbodimentTag

        self.assertEqual(len(self.loader), 2)
        self.assertEqual(self.loader.get_episode_lengths(), LENGTHS)
        df = self.loader[1]  # starts mid-parquet: row offset 20
        self.assertEqual(len(df), LENGTHS[1])
        for col in ("video.front", "state.arm", "state.gripper", "action.arm", "action.gripper",
                    "language.annotation.human.action.task_description"):
            self.assertIn(col, df.columns)
        self.assertEqual(df["language.annotation.human.action.task_description"].iloc[0], TASKS[1])
        for i in (0, 7, LENGTHS[1] - 1):
            frame = np.asarray(df["video.front"].iloc[i])
            self.assertEqual((frame.shape, frame.dtype), ((H, W, 3), np.uint8))
            self.assertEqual(frame[0, 0].tolist(), _frame_color(1, i).tolist(), f"frame {i}")
            self.assertEqual(frame[-1, -1].tolist(), _frame_color(1, i).tolist())
            np.testing.assert_allclose(np.asarray(df["state.arm"].iloc[i]), _state(1, i)[:6], rtol=0, atol=1e-6)
            np.testing.assert_allclose(np.asarray(df["state.gripper"].iloc[i]), _state(1, i)[6:], rtol=0, atol=1e-6)
            # the harvest's commanded joint targets, bit for bit: no remap, no sign flip
            np.testing.assert_allclose(np.asarray(df["action.arm"].iloc[i]), _action(1, i)[:6], rtol=0, atol=1e-6)
            np.testing.assert_allclose(np.asarray(df["action.gripper"].iloc[i]), _action(1, i)[6:], rtol=0, atol=1e-6)
        step = extract_step_data(df, 3, self.mc, EmbodimentTag.NEW_EMBODIMENT)
        self.assertEqual(np.asarray(step.images["front"]).shape, (1, H, W, 3))
        self.assertEqual(np.asarray(step.states["arm"]).shape, (1, 6))
        self.assertEqual(np.asarray(step.states["gripper"]).shape, (1, 1))
        self.assertEqual(np.asarray(step.actions["arm"]).shape, (16, 6))
        self.assertEqual(np.asarray(step.actions["gripper"]).shape, (16, 1))
        self.assertEqual(step.text, TASKS[1])

    def test_state_only_load_never_touches_the_image_column(self):
        from gr00t.data.types import ModalityConfig

        loader = z1_v3.make_loader_class()(dataset_path=self.view, modality_configs={
            "state": ModalityConfig(delta_indices=[0], modality_keys=["arm"]),
            "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=["arm"]),
        })
        df = loader[0]
        self.assertEqual(sorted(df.columns), ["action.arm", "state.arm"])
        self.assertEqual(loader._image_cache, (None, None))

    def test_statistics_and_relative_action_stats(self):
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.stats import STATS_FINGERPRINTS_KEY, generate_rel_stats, generate_stats

        stats = json.loads((self.view / "meta" / "stats.json").read_text())
        self.assertEqual(set(stats[STATS_FINGERPRINTS_KEY]),
                         {"action", "observation.state", "observation.velocity", "timestamp"})
        self.assertAlmostEqual(stats["action"]["min"][6], -0.8, places=5)  # the raw jaw command, not remapped
        self.assertAlmostEqual(stats["action"]["max"][6], -0.1, places=5)
        before = (self.view / "meta" / "stats.json").read_bytes()
        generate_stats(self.view)
        self.assertEqual(before, (self.view / "meta" / "stats.json").read_bytes())

        z1_v3.install_loader()
        generate_rel_stats(self.view, EmbodimentTag.NEW_EMBODIMENT)
        rel = json.loads((self.view / "meta" / "relative_stats.json").read_text())
        self.assertEqual(sorted(k for k in rel if not k.startswith("__")), ["arm"])  # gripper is absolute
        mean = np.asarray(rel["arm"]["mean"])
        self.assertEqual(mean.shape, (16, 6))
        # action(t+k) - state(t): joint6 leads by 0.05 and advances 0.05 per step, the others do not move
        np.testing.assert_allclose(mean[:, 5], 0.05 + 0.05 * np.arange(16), atol=1e-5)
        np.testing.assert_allclose(mean[:, :5], 0.0, atol=1e-6)
        loader = z1_v3.make_loader_class()(dataset_path=self.view, modality_configs=self.mc)
        got = loader.get_dataset_statistics()
        self.assertEqual(set(got), {"state", "action", "relative_action"})
        self.assertEqual(len(got["state"]["arm"]["mean"]), 6)
        self.assertEqual(len(got["action"]["gripper"]["q99"]), 1)
        # and the view is still current afterwards (the extra file is not part of the check)
        self.assertEqual(z1_v3.ensure_view(self.source, self.view)["written_at"], self.marker["written_at"])

    def test_install_loader_patches_upstream(self):
        import gr00t.data.dataset.sharded_single_step_dataset as sssd
        import gr00t.data.stats as st

        cls = z1_v3.install_loader()
        self.assertIs(sssd.LeRobotEpisodeLoader, cls)
        self.assertIs(st.LeRobotEpisodeLoader, cls)
        self.assertEqual(cls.__name__, "Z1V3EpisodeLoader")
        ds = sssd.ShardedSingleStepDataset(dataset_path=self.view, embodiment_tag=st.EmbodimentTag("new_embodiment"),
                                           modality_configs=self.mc, shard_size=8, episode_sampling_rate=0.5)
        self.assertGreater(len(ds), 0)
        self.assertEqual(ds.get_effective_episode_length(0), LENGTHS[0] - 16 + 1)

    def test_rejects_other_shapes_and_mp4_cameras(self):
        wrong = self.tmp / "state8"
        make_z1_dataset(wrong, state_dim=8)
        with self.assertRaisesRegex(ValueError, r"state\[7\]/action\[7\]"):
            z1_v3.build_view(wrong, self.tmp / "state8-view")
        mp4 = self.tmp / "mp4"
        make_z1_dataset(mp4, image_dtype="video")
        with self.assertRaisesRegex(ValueError, "inline"):
            z1_v3.build_view(mp4, self.tmp / "mp4-view")
        # and the LIBERO bridge still refuses the Z1 dataset instead of half-reading it
        with self.assertRaises(ValueError):
            libero_v3.build_view(self.source, self.tmp / "libero-view")

    def test_observation_for_the_policy_server(self):
        obs, gt, meta = z1_observation.load_observation(self.view, episode=1, frame=3, horizon=16)
        self.assertEqual(set(obs), {"video", "state", "language"})
        self.assertEqual(obs["video"]["front"].shape, (1, 1, H, W, 3))
        self.assertEqual(obs["video"]["front"].dtype, np.uint8)
        self.assertEqual(obs["video"]["front"][0, 0, 0, 0].tolist(), _frame_color(1, 3).tolist())
        self.assertEqual(obs["state"]["arm"].shape, (1, 1, 6))
        self.assertEqual(obs["state"]["gripper"].shape, (1, 1, 1))
        self.assertEqual(obs["state"]["arm"].dtype, np.float32)
        np.testing.assert_allclose(obs["state"]["arm"][0, 0], _state(1, 3)[:6], atol=1e-6)
        self.assertEqual(obs["language"], {z1_v3.LANGUAGE_KEY: [[TASKS[1]]]})
        self.assertEqual(gt.shape, (16, 7))
        np.testing.assert_allclose(gt[0], _action(1, 3), atol=1e-6)  # absolute targets, as harvested
        self.assertEqual(meta["state_dims"], {"arm": 6, "gripper": 1})
        _, tail, _ = z1_observation.load_observation(self.view, episode=0, frame=LENGTHS[0] - 5)
        self.assertEqual(len(tail), 5)
        with self.assertRaises(IndexError):
            z1_observation.load_observation(self.view, episode=0, frame=LENGTHS[0])

    def test_serve_check_picks_the_observation_source_from_the_view(self):
        self.assertEqual(serve_check.pick_bridge(str(self.view), "/nonexistent"), "z1")
        # no view yet: the dataset's features decide which bridge builds it
        self.assertEqual(serve_check.pick_bridge(str(self.tmp / "no-view"), str(self.source)), "z1")
        self.assertEqual(serve_check.pick_bridge(str(self.tmp / "no-view"), "/nonexistent"), "libero")
        other = self.tmp / "libero-like-view" / "meta"
        other.mkdir(parents=True)
        (other / "episodes.jsonl").write_text("")
        (other / "view.json").write_text(json.dumps({"format": 1, "embodiment_tag": "libero_sim"}))
        self.assertEqual(serve_check.pick_bridge(str(other.parent), str(self.source)), "libero")

    def test_check_data_passes_on_the_view(self):
        self.assertEqual(finetune_z1.check_data(str(self.view), episode=0), 0)


class RecipeTest(unittest.TestCase):
    def test_z1_recipe(self):
        r = finetune_z1.Z1
        self.assertEqual((r.name, r.embodiment), ("z1", "NEW_EMBODIMENT"))
        self.assertEqual(r.run, "groot-n1.7-z1-pickplace-finetune")
        self.assertEqual(r.dataset_label, "brainstack/z1_sim_pickplace_v0")
        self.assertIs(r.bridge, z1_v3)
        self.assertIs(r.register, z1_v3.register_modality_config)
        self.assertTrue(r.use_relative_action)
        self.assertTrue(r.default_dataset.startswith("/data/"))
        self.assertTrue(r.default_view.startswith("/checkpoints/groot/datasets/"))
        self.assertTrue(r.default_output.startswith("/checkpoints/groot/finetune/"))

    def test_libero_recipe_is_what_the_20k_run_used(self):
        r = finetune_libero.LIBERO
        self.assertEqual((r.name, r.embodiment, r.run), ("libero", "libero_sim", "groot-n1.7-libero-finetune"))
        self.assertEqual(r.dataset_label, "lerobot/libero")
        self.assertIs(r.bridge, libero_v3)
        self.assertIsNone(r.register)
        self.assertTrue(r.use_relative_action)
        self.assertNotEqual(r.default_view, finetune_z1.Z1.default_view)
        self.assertNotEqual(r.default_output, finetune_z1.Z1.default_output)

    def test_both_entry_points_parse_the_same_flags(self):
        argv = sys.argv
        try:
            sys.argv = ["x", "--steps", "7", "--seed", "3", "--save-optimizer"]
            a, b = finetune_libero.parse_args(finetune_libero.LIBERO), finetune_libero.parse_args(finetune_z1.Z1)
        finally:
            sys.argv = argv
        self.assertEqual(set(vars(a)), set(vars(b)))
        self.assertEqual((b.steps, b.seed, b.save_optimizer), (7, 3, True))
        self.assertEqual(b.dataset, finetune_z1.Z1.default_dataset)
        self.assertEqual(a.dataset, finetune_libero.LIBERO.default_dataset)


if __name__ == "__main__":
    unittest.main(verbosity=2)
