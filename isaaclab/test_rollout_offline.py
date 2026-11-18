"""Offline checks of isaaclab/rollout.py (no GPU, no Kit): the trace format and the video writer.

    python3 isaaclab/test_rollout_offline.py [--require-video]

Host (make test, make isaaclab.test): the trace cases; the video cases skip when imageio /
ffmpeg are not installed. In brainstack-isaaclab (build gate) ``--require-video`` makes a
missing video stack a failure, because ``make isaaclab.eval ... --video`` needs it there.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lift_eval  # noqa: E402
import rollout  # noqa: E402

REQUIRE_VIDEO = "--require-video" in sys.argv
if REQUIRE_VIDEO:
    sys.argv.remove("--require-video")


def _have_video() -> bool:
    try:
        import imageio.v2  # noqa: F401
        import imageio_ffmpeg

        imageio_ffmpeg.get_ffmpeg_exe()
        import numpy  # noqa: F401
    except Exception:
        return False
    return True


def lift_trace(n_envs=6, steps=20, lift_env=0):
    """Env ``lift_env`` raises its cube to the goal and holds it; the others leave it on the table."""
    tr = rollout.Trace("lift", 0.02, n_envs, {"height_tol": 0.01, "held_tol": 0.05})
    for k in range(steps):
        z = [0.055] * n_envs
        z[lift_env] = min(0.30, 0.055 + 0.02 * k)
        dist = [0.4] * n_envs
        dist[lift_env] = 0.01
        tr.add(object_z=z, goal_z=[0.30] * n_envs, object_ee_dist=dist, early_done=[False] * n_envs)
    return tr


class TraceTest(unittest.TestCase):
    def test_only_the_first_four_envs_are_kept(self):
        d = lift_trace(n_envs=50).to_dict()
        self.assertEqual(d["envs"], [0, 1, 2, 3])
        self.assertEqual(d["steps"], 20)
        self.assertEqual(len(d["series"]["object_z"][0]), 4)
        self.assertEqual(rollout.validate_trace(d), [])
        self.assertEqual(lift_trace(n_envs=2).to_dict()["envs"], [0, 1])

    def test_a_step_needs_every_series_of_its_kind(self):
        tr = rollout.Trace("lift", 0.02, 4)
        with self.assertRaises(rollout.TraceError):
            tr.add(object_z=[0.0] * 4, goal_z=[0.3] * 4)
        with self.assertRaises(rollout.TraceError):
            rollout.Trace("walk", 0.02, 4)
        with self.assertRaises(rollout.TraceError):
            rollout.Trace("lift", 0.0, 4)

    def test_a_scalar_holds_for_every_env(self):
        tr = rollout.Trace("z1_reach", 1 / 30, 3)
        tr.add(pos_err_m=[0.1, 0.2, 0.3], rot_err_rad=[0.0, 0.1, 0.2], jaw_rad=[-1.57] * 3, gripper_cmd=1.0)
        self.assertEqual(tr.to_dict()["series"]["gripper_cmd"], [[1.0, 1.0, 1.0]])

    def test_write_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = lift_trace().write(Path(tmp) / "sub" / "x.trace.json")
            d = rollout.load_trace(p)
        self.assertEqual(d["kind"], "lift")
        self.assertEqual(rollout.column(d, "object_z", 0)[-1], 0.30)
        self.assertAlmostEqual(rollout.times(d)[0], 0.02)
        self.assertAlmostEqual(rollout.times(d)[-1], 0.40)

    def test_validate_names_each_defect(self):
        good = lift_trace().to_dict()
        self.assertEqual(rollout.validate_trace(good), [])

        def broken(edit):
            d = json.loads(json.dumps(good))
            edit(d)
            return rollout.validate_trace(d)

        self.assertTrue(broken(lambda d: d.update(trace_version=0)))
        self.assertTrue(broken(lambda d: d.update(kind="walk")))
        self.assertTrue(broken(lambda d: d.update(steps=0)))
        self.assertTrue(broken(lambda d: d["series"].pop("goal_z")))
        self.assertTrue(broken(lambda d: d["series"]["object_z"].pop()))
        self.assertTrue(broken(lambda d: d["series"]["object_z"][3].pop()))
        self.assertTrue(broken(lambda d: d["series"]["object_z"][3].__setitem__(0, float("nan"))))
        self.assertTrue(broken(lambda d: d.update(envs=[0, 1, 2, 3, 4])))
        self.assertTrue(rollout.validate_trace([]))

    def test_an_empty_trace_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(rollout.TraceError):
                rollout.Trace("lift", 0.02, 4).write(Path(tmp) / "empty.json")

    def test_load_refuses_a_malformed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text(json.dumps({"trace_version": 1, "kind": "lift"}))
            with self.assertRaises(rollout.TraceError):
                rollout.load_trace(p)

    def test_lift_final_episodes_score_like_the_evaluation(self):
        d = lift_trace(lift_env=1).to_dict()
        eps = rollout.lift_final_episodes(d)
        self.assertEqual([e["env"] for e in eps], [0, 1, 2, 3])
        scored = lift_eval.score(eps)
        self.assertEqual([v["success"] for v in scored["per_episode"]], [False, True, False, False])
        self.assertEqual([e["ever_at_height"] for e in eps], [False, True, False, False])

    def test_a_dropped_cube_is_an_early_end_and_never_at_height_afterwards(self):
        tr = rollout.Trace("lift", 0.02, 1, {"height_tol": 0.01})
        for k in range(10):
            # the env resets at step 5; the NEW episode's cube happens to sit at the old goal height
            tr.add(object_z=[0.30 if k >= 5 else 0.05], goal_z=[0.30], object_ee_dist=[0.01],
                   early_done=[k >= 5])
        ep = rollout.lift_final_episodes(tr.to_dict())[0]
        self.assertTrue(ep["early_done"])
        self.assertFalse(ep["ever_at_height"])
        self.assertFalse(lift_eval.score([ep])["per_episode"][0]["success"])

    def test_reach_final_errors_reads_the_scored_step(self):
        tr = rollout.Trace("z1_reach", 1 / 30, 2)
        for k in range(6):
            tr.add(pos_err_m=[0.1 / (k + 1), 0.2], rot_err_rad=[0.0, 0.5], jaw_rad=[-1.57, -1.57],
                   gripper_cmd=0.0)
        d = tr.to_dict()
        errs = rollout.reach_final_errors(d, at_step=4)
        self.assertAlmostEqual(errs[0][0], 0.025)
        self.assertEqual(errs[1], (0.2, 0.5))
        with self.assertRaises(rollout.TraceError):
            rollout.reach_final_errors(d, at_step=7)
        with self.assertRaises(rollout.TraceError):
            rollout.lift_final_episodes(d)

    def test_sidecar_paths_sit_next_to_the_summary(self):
        self.assertEqual(rollout.sidecar_paths("/checkpoints/x/eval_seed1000_n50.json"),
                         ("/checkpoints/x/eval_seed1000_n50.mp4", "/checkpoints/x/eval_seed1000_n50.trace.json"))
        self.assertEqual(rollout.sidecar_paths("/c/out"), ("/c/out.mp4", "/c/out.trace.json"))

    def test_camera_pose_follows_the_env_origin(self):
        eye, lookat = rollout.camera_pose("lift", [10.0, -5.0, 0.0])
        e0, l0 = rollout.camera_pose("lift", [0.0, 0.0, 0.0])
        self.assertEqual([round(a - b, 9) for a, b in zip(eye, e0)], [10.0, -5.0, 0.0])
        self.assertEqual([round(a - b, 9) for a, b in zip(lookat, l0)], [10.0, -5.0, 0.0])
        self.assertGreater(math.dist(e0, l0), 0.5)


@unittest.skipUnless(_have_video() or REQUIRE_VIDEO, "imageio / ffmpeg not installed here")
class VideoTest(unittest.TestCase):
    def frames(self, n=12, h=48, w=64):
        import numpy as np

        out = []
        for k in range(n):
            f = np.zeros((h, w, 4), dtype=np.uint8)        # RGBA, as the Kit annotator returns
            f[:, : 4 + 4 * k, 0] = 255
            f[..., 3] = 255
            out.append(f)
        return out

    def test_the_video_stack_is_present_when_required(self):
        self.assertTrue(_have_video(), "imageio + imageio-ffmpeg are needed for --video")

    def test_blank_warm_up_frames_are_dropped_and_every_kth_kept(self):
        import numpy as np

        sink = rollout.FrameSink(fps=50, every=2)
        self.assertFalse(sink.offer(np.zeros((48, 64, 3), dtype=np.uint8)))   # blank
        self.assertFalse(sink.offer(self.frames()[0]))                         # skipped (every 2nd)
        self.assertFalse(sink.offer(None))                                     # no frame
        for f in self.frames():
            sink.offer(f)
        self.assertEqual(sink.fps, 25)
        self.assertEqual(sink.blank, 2)
        self.assertEqual(len(sink.frames), 6)
        self.assertEqual(sink.frames[0].shape, (48, 64, 3))
        self.assertEqual(sink.filmstrip(3).shape, (24, 96, 3))

    def test_write_makes_a_playable_mp4_and_a_filmstrip(self):
        import imageio.v2 as imageio

        sink = rollout.FrameSink(fps=30)
        for f in self.frames():
            sink.offer(f)
        with tempfile.TemporaryDirectory() as tmp:
            info = sink.write(Path(tmp) / "v" / "roll.mp4")
            self.assertEqual((info["frames"], info["width"], info["height"]), (12, 64, 48))
            self.assertEqual(info["sha256"], rollout.sha256_file(info["path"]))
            self.assertGreater(info["bytes"], 500)
            self.assertGreater(info["pixel_std"], 1.0)      # something moved
            back = imageio.mimread(info["path"])
            self.assertEqual(len(back), 12)
            self.assertEqual(back[0].shape[:2], (48, 64))
            self.assertEqual(imageio.imread(info["filmstrip"]).shape[:2], (24, 32 * 6))
            self.assertTrue(info["filmstrip"].endswith(".mp4.filmstrip.jpg"))

    def test_a_frozen_video_has_no_pixel_change(self):
        sink = rollout.FrameSink(fps=30)
        for _ in range(8):
            sink.offer(self.frames()[5])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(sink.write(Path(tmp) / "still.mp4")["pixel_std"], 0.0)

    def test_nothing_kept_is_an_error_not_an_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                rollout.FrameSink(fps=30).write(Path(tmp) / "none.mp4")
            self.assertFalse((Path(tmp) / "none.mp4").exists())


if __name__ == "__main__":
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    print(f"rollout offline: {failed} failed, {result.testsRun - failed} passed, {len(result.skipped)} skipped")
    sys.exit(1 if failed else 0)
