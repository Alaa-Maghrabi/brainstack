#!/usr/bin/env python3
"""Offline tests of groot/eval_paired.py — no GPU, no checkpoint.

    python3 groot/test_eval_paired_offline.py          # host: the pure logic (stdlib)
    docker run --rm -v $PWD/groot:/opt/brainstack-tree:ro -v $PWD/reasoner:/opt/brainstack-reasoner:ro \
        -v <NFS>/models:/models:ro brainstack-groot:latest \
        python /opt/brainstack-tree/test_eval_paired_offline.py     # + the real LiberoEnv case

Host cases: the telemetry hooks on a fake env, the frame buffer, which episodes
keep a video, the seeds document, summary.json from records + server info, and
the tracking arguments. In-image case (skipped elsewhere): main() end to end on a
real libero_spatial env (osmesa) against the stub policy server — a capture run,
then a second run restored from the first one's seeds.json that must start every
episode on the same frame.

Prints "  ok <test>" per case and "eval_paired: N failed, M passed".
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_paired as ep  # noqa: E402


class FakeEnv:
    def __init__(self):
        self.t = 0


def fake_probe(env):
    return {"eef": (0.1 * env.t, 0.0, 1.0), "gripper_open": 0.04, "grasped": "bowl" if env.t >= 2 else None,
            "obj_pos": {"bowl": (0.0, 0.0, 0.9 + 0.01 * env.t), "plate": (0.2, 0.0, 0.9)}}


def fake_scene(env):
    return {"objects": ["bowl", "plate"], "target": "bowl", "destination": "plate", "goal": [["on", "bowl", "plate"]]}


def record(task_id, episode, success, *, steps=40, latencies=(90.0, 91.0, 92.0), match=True, video=None):
    seed = ep.episode_seed(7, task_id, episode)
    return {"key": ep.episode_key(task_id, seed), "task_id": task_id, "task_name": f"t{task_id}",
            "instruction": f"do {task_id}", "episode": episode, "seed": seed, "success": success, "steps": steps,
            "loop_s": steps / 10.0, "policy_latencies_ms": list(latencies),
            "server_latencies_ms": [x - 1 for x in latencies], "start_frame_match": match,
            "start_state_restored": True, "video": video}


INFO = {"policy": "/ckpt", "embodiment_tag": "LIBERO_PANDA", "action_horizon": 16, "load_seconds": 9.0,
        "device_label": "rtx5090", "edge_budget": {"enabled": True, "fits_jetson_budget": True, "cap_gib": 12.24}}
INFO_AFTER = {**INFO, "requests_served": 12, "vram": {"measured": True, "peak_allocated_gib": 5.95},
              "power": {"measured": True, "source": "nvidia-smi", "samples": 3000, "mean_w": 170.0, "max_w": 220.0}}


class PureLogicTest(unittest.TestCase):
    def test_seed_and_key(self):
        self.assertEqual(ep.episode_seed(7, 4, 49), 4056)
        self.assertEqual(ep.episode_key(4, 4056), "task04_seed4056")

    def test_telemetry_samples_start_every_step_and_the_final_one(self):
        env, frames = FakeEnv(), ep.FrameBuffer()
        hooks = ep.Telemetry(fake_probe, fake_scene, frames)
        obs = {"video.image": "a", "video.wrist_image": "w", "state.x": [0]}
        hooks.start(env, obs)
        for step in range(3):
            frames.add(obs, [f"step {step + 1}"])
            self.assertIs(hooks.action(step, {"action.gripper": [1.0 if step == 0 else 0.0]})["action.gripper"][0].__class__,
                          float)
            env.t += 1
            if step < 2:  # run_episode breaks before after_step on the final step
                hooks.after_step(env, step + 1, obs)
        out = hooks.finish(env, 3, obs, False)
        trace = out["trace"]
        self.assertEqual(trace["step"], [0, 1, 2, 3])
        self.assertEqual(trace["grasped"], [None, None, "bowl", "bowl"])
        self.assertEqual(trace["gripper_cmd"], [1.0, 0.0, 0.0])
        self.assertEqual(len(trace["obj_pos"]["bowl"]), 4)
        self.assertEqual(trace["obj_pos"]["bowl"][3], [0.0, 0.0, 0.93])
        self.assertEqual(trace["target"], "bowl")
        self.assertEqual(len(frames.items), 4)  # 3 pre-step frames + the final observation
        self.assertEqual(frames.items[-1][1], ["step 3"])

    def test_telemetry_does_not_double_sample_when_after_step_saw_the_last_step(self):
        env = FakeEnv()
        hooks = ep.Telemetry(fake_probe, fake_scene)
        hooks.start(env, {})
        env.t = 1
        hooks.after_step(env, 1, {})
        self.assertEqual(hooks.finish(env, 1, {}, False)["trace"]["step"], [0, 1])

    def test_frame_buffer_replays_into_a_video_and_closes_it(self):
        class Video:
            def __init__(self):
                self.frames, self.closed = [], False

            def add(self, obs, caption):
                self.frames.append((obs, caption))

            def close(self):
                self.closed = True

        buf, video = ep.FrameBuffer(), Video()
        buf.add({"video.image": 1, "state.x": 2}, ["a"])
        buf.final({"video.image": 3})
        self.assertEqual(buf.write(video), 2)
        self.assertEqual(video.frames, [({"video.image": 1}, ["a"]), ({"video.image": 3}, ["a"])])
        self.assertTrue(video.closed)

    def test_keep_video_sample_and_failures(self):
        self.assertTrue(ep.keep_video(0, True, 2, True))
        self.assertTrue(ep.keep_video(1, True, 2, False))
        self.assertFalse(ep.keep_video(2, True, 2, True))
        self.assertTrue(ep.keep_video(40, False, 2, True))
        self.assertFalse(ep.keep_video(40, False, 2, False))

    def test_seeds_document_is_sorted_and_counts(self):
        entries = {"b": {"key": "b", "task_id": 1, "episode": 0}, "a": {"key": "a", "task_id": 0, "episode": 1},
                   "c": {"key": "c", "task_id": 0, "episode": 0}}
        doc = ep.seeds_document(entries, task_suite="libero_spatial", seed=7, episodes_per_task=2, reference=None)
        self.assertEqual([e["key"] for e in doc["entries"]], ["c", "a", "b"])
        self.assertEqual(doc["n_entries"], 3)
        self.assertEqual(doc["base_seed"], 7)

    def test_summary_has_every_gate_field(self):
        records = [record(0, 0, True, video="videos/a.mp4"), record(0, 1, False, steps=300),
                   record(1, 0, True), record(1, 1, True, match=False)]
        s = ep.build_summary(records, info=INFO, info_after=INFO_AFTER, warmup=1,
                             tags={"gate": "E0", "row": "teacher-s1"}, expected_episodes=4,
                             config={"policy": "/ckpt", "task_suite": "libero_spatial"})
        self.assertEqual((s["episodes"], s["n_success"], s["libero_success_rate"]), (4, 3, 0.75))
        self.assertTrue(s["complete"])
        self.assertEqual([r["success_rate"] for r in s["per_task"]], [0.5, 1.0])
        self.assertEqual(s["per_task"][0]["failed_episodes"], ["task00_seed8"])
        self.assertIs(s["fits_jetson_budget"], True)
        self.assertEqual(s["vram_peak_gib"], 5.95)
        self.assertEqual((s["power_w"], s["power_samples"]), (170.0, 3000))
        self.assertIsNotNone(s["action_latency_ms"]["p50"])
        self.assertIsNotNone(s["action_latency_ms"]["p99"])
        self.assertLess(s["server_action_latency_ms"]["p50"], s["action_latency_ms"]["p50"])
        self.assertGreater(s["control_hz"], 0)
        self.assertEqual(s["tags"]["device"], "rtx5090")
        self.assertEqual(s["tags"]["gate"], "E0")
        self.assertEqual(s["tags"]["row"], "teacher-s1")
        self.assertEqual(s["tags"]["latency_kind"], "measured")
        self.assertIs(s["is_edge_latency"], False)
        self.assertEqual(s["pairing"]["start_frame_mismatches"], 1)
        self.assertEqual(s["failure_modes"]["n_failed"], 1)
        self.assertEqual(s["videos"], ["videos/a.mp4"])

    def test_summary_flags_a_short_count(self):
        s = ep.build_summary([record(0, 0, True)], info=INFO, info_after=INFO_AFTER, warmup=0, tags={},
                             expected_episodes=500, config={})
        self.assertFalse(s["complete"])
        self.assertEqual(s["episodes_expected"], 500)

    def test_track_args_carry_tags_metrics_and_per_task(self):
        records = [record(0, 0, True), record(3, 0, False)]
        s = ep.build_summary(records, info=INFO, info_after=INFO_AFTER, warmup=0,
                             tags={"gate": "E0", "row": "teacher-s1"}, expected_episodes=2,
                             config={"policy": "/ckpt", "task_suite": "libero_spatial", "precision": "bf16"})
        args = ep.track_args(s)
        for want in ("--tag=gate=E0", "--tag=row=teacher-s1", "--tag=device=rtx5090", "--tag=latency_kind=measured",
                     "--metric=libero_success_rate=0.5", "--metric=fits_jetson_budget=1.0",
                     "--metric=success_task03=0.0", "--metric=failure_unclassified=1", "--param=precision=bf16",
                     "--metric=power_w=170.0", "--metric=vram_peak_gib=5.95"):
            self.assertIn(want, args)
        self.assertTrue(any(a.startswith("--metric=action_latency_ms_p99=") for a in args))
        self.assertTrue(any(a.startswith("--metric=server_action_latency_ms_p50=") for a in args))

    def test_forbidden_precision_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ep.main(["--output", tmp, "--precision", "fp8"]), ep.EXIT_PRECONDITION)

    def test_existing_summary_is_refused_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "summary.json").write_text("{}")
            self.assertEqual(ep.main(["--output", tmp]), ep.EXIT_PRECONDITION)

    def test_read_policy_config_finds_the_nested_denoising_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps({"action_head_cfg": {"num_inference_timesteps": 4}}))
            self.assertEqual(ep.read_policy_config(tmp), {"num_inference_timesteps": 4})
        self.assertEqual(ep.read_policy_config("/nonexistent"), {})


FAKE_DOCKER = r"""#!/usr/bin/env bash
case " $* " in
    *" container inspect "*) exit 1 ;;
    *"/opt/brainstack/serve_policy.py"*) printf '%s\n' "$@" > "$FAKE_SERVE_ARGV"; echo deadbeef; exit 0 ;;
    *"eval_paired.py"*) ;;
    *) exit 0 ;;
esac
printf '%s\n' "$@" > "$FAKE_ARGV"
host_ckpt=""; out=""; prev=""
for a in "$@"; do
    [[ "$prev" == -v && "$a" == *:/checkpoints ]] && host_ckpt="${a%:/checkpoints}"
    [[ "$prev" == --output ]] && out="$a"
    prev="$a"
done
[[ "${FAKE_RC:-0}" == 0 || "${FAKE_RC}" == 3 ]] || exit "$FAKE_RC"
mkdir -p "$host_ckpt${out#/checkpoints}"
cp "$FAKE_SUMMARY" "$host_ckpt${out#/checkpoints}/summary.json"
exit "${FAKE_RC:-0}"
"""
SCRIPTS = HERE.parent / "scripts"


@unittest.skipUnless((SCRIPTS / "groot_eval_paired.sh").is_file() and (SCRIPTS / "groot_serve.sh").is_file(),
                     "scripts/ not next to groot/ (the in-image tree mount has groot/ only)")
class PairedWrapperTest(unittest.TestCase):
    """scripts/groot_eval_paired.sh with docker, timeout and track.sh shimmed."""

    POLICY = "/checkpoints/groot/finetune/x/checkpoint-200"
    OUT = "/checkpoints/edge/e0/row"
    PORT = "18641"

    def setUp(self):
        import shutil
        import stat

        self.tmp = Path(tempfile.mkdtemp(prefix="groot_paired_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

        def exe(path, text):
            path.write_text(text)
            path.chmod(path.stat().st_mode | stat.S_IXUSR)

        for d in ("scripts", "groot", "reasoner", "models", "shim"):
            (self.tmp / d).mkdir()
        for s in ("groot_eval_paired.sh", "groot_serve.sh"):
            shutil.copy(SCRIPTS / s, self.tmp / "scripts" / s)
        for f in ("eval_paired.py", "failure_modes.py", "policy_client.py", "edge_recorder.py", "edge_budget.py"):
            shutil.copy(HERE / f, self.tmp / "groot" / f)
        for f in ("loop_libero.py", "subgoal_plan.py"):
            (self.tmp / "reasoner" / f).write_text("")
        (self.tmp / "models" / "manifest.yaml").write_text("models: []\n")
        exe(self.tmp / "scripts" / "track.sh", '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_TRACK"\n')
        exe(self.tmp / "shim" / "docker", FAKE_DOCKER)
        exe(self.tmp / "shim" / "timeout", '#!/usr/bin/env bash\nshift\nexec "$@"\n')
        self.ck = self.tmp / "checkpoints"
        for d in ("models/libero-assets", "models/cosmos-reason2-2b", "groot/finetune/x/checkpoint-200"):
            (self.ck / d).mkdir(parents=True)
        (self.ck / "models/cosmos-reason2-2b/config.json").write_text("{}")
        (self.ck / "groot/finetune/x/checkpoint-200/config.json").write_text("{}")
        summary = ep.build_summary([record(0, 0, True), record(0, 1, False)], info=INFO, info_after=INFO_AFTER,
                                   warmup=0, tags={"gate": "E0", "row": "teacher-s1"}, expected_episodes=2,
                                   config={"policy": self.POLICY, "task_suite": "libero_spatial"})
        (self.tmp / "summary.json").write_text(json.dumps(summary))
        self.env = {**os.environ, "PATH": f"{self.tmp / 'shim'}:{os.environ['PATH']}",
                    "NAS_CHECKPOINTS": str(self.ck), "FAKE_ARGV": str(self.tmp / "argv.txt"),
                    "FAKE_SERVE_ARGV": str(self.tmp / "serve_argv.txt"), "FAKE_TRACK": str(self.tmp / "track.txt"),
                    "FAKE_SUMMARY": str(self.tmp / "summary.json")}
        for k in ("BRAINSTACK_EDGE_BUDGET", "FAKE_RC", "GROOT_EVAL_POLICY", "GROOT_EVAL_OUTPUT"):
            self.env.pop(k, None)

    def run_script(self, *args, **env):
        import subprocess

        return subprocess.run(["bash", str(self.tmp / "scripts" / "groot_eval_paired.sh"), *args], cwd=self.tmp,
                              env={**self.env, **env}, capture_output=True, text=True, timeout=120)

    def lines(self, name):
        path = self.tmp / name
        return path.read_text().splitlines() if path.exists() else []

    def test_requires_policy_and_an_nfs_output(self):
        self.assertEqual(self.run_script().returncode, 2)
        self.assertEqual(self.run_script("--policy", self.POLICY).returncode, 2)
        r = self.run_script("--policy", self.POLICY, "--output", "/tmp/x")
        self.assertEqual(r.returncode, 2)
        self.assertIn("under /checkpoints", r.stderr)
        self.assertEqual(self.lines("argv.txt"), [])

    def test_edge_budget_run_caps_the_server_and_logs_the_tagged_run(self):
        r = self.run_script("--policy", self.POLICY, "--output", self.OUT, "--port", self.PORT, "--edge-budget",
                            "--episodes", "50", "--gate", "E0", "--row", "teacher-s1", "--run-name", "e0-teacher")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        serve = self.lines("serve_argv.txt")
        self.assertIn("--edge-budget", serve)
        self.assertIn(f"{self.OUT}/edge_budget_policy.json", serve)
        argv = self.lines("argv.txt")
        self.assertIn("/opt/brainstack-tree/eval_paired.py", argv)
        self.assertIn(f"{self.tmp}/groot:/opt/brainstack-tree:ro", argv)
        self.assertIn(f"{self.tmp}/reasoner:/opt/brainstack-reasoner:ro", argv)
        self.assertIn("--edge-budget", argv)
        self.assertEqual(argv[argv.index("--episodes") + 1], "50")
        self.assertEqual(argv[argv.index("--port") + 1], self.PORT)
        self.assertNotIn("--start-states", argv)
        track = self.lines("track.txt")
        self.assertEqual(track[track.index("--run-name") + 1], "e0-teacher")
        for want in ("--tag=gate=E0", "--tag=row=teacher-s1", "--tag=device=rtx5090", "--tag=latency_kind=measured",
                     "--metric=libero_success_rate=0.5", "--metric=fits_jetson_budget=1.0",
                     f"{self.OUT}/summary.json", f"{self.OUT}/seeds.json"):
            self.assertIn(want, track)
        self.assertIn("EVAL_OK", r.stdout)

    def test_start_states_must_hold_a_seeds_json_and_are_passed_on(self):
        ref = "/checkpoints/edge/e0/teacher"
        r = self.run_script("--policy", self.POLICY, "--output", self.OUT, "--port", self.PORT, "--start-states", ref)
        self.assertEqual(r.returncode, 2)
        self.assertIn("no seeds.json", r.stderr)
        (self.ck / "edge/e0/teacher").mkdir(parents=True)
        (self.ck / "edge/e0/teacher/seeds.json").write_text("{}")
        r = self.run_script("--policy", self.POLICY, "--output", self.OUT, "--port", self.PORT, "--start-states", ref)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.lines("argv.txt")
        self.assertEqual(argv[argv.index("--start-states") + 1], ref)
        self.assertNotIn("--edge-budget", argv)
        self.assertNotIn("--edge-budget", self.lines("serve_argv.txt"))

    def test_existing_summary_is_refused_unless_resume(self):
        out = self.ck / "edge/e0/row"
        out.mkdir(parents=True)
        (out / "summary.json").write_text("{}")
        r = self.run_script("--policy", self.POLICY, "--output", self.OUT, "--port", self.PORT)
        self.assertEqual(r.returncode, 2)
        self.assertEqual(self.lines("serve_argv.txt"), [])
        r = self.run_script("--policy", self.POLICY, "--output", self.OUT, "--port", self.PORT, "--resume")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--resume", self.lines("argv.txt"))

    def test_does_not_fit_is_logged_as_a_result_and_exits_3(self):
        r = self.run_script("--policy", self.POLICY, "--output", self.OUT, "--port", self.PORT, "--edge-budget",
                            FAKE_RC="3")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        track = self.lines("track.txt")
        self.assertIn("--metric=fits_jetson_budget=0", track)
        self.assertEqual(track[track.index("--status") + 1], "fail")

    def test_a_failed_eval_logs_nothing(self):
        r = self.run_script("--policy", self.POLICY, "--output", self.OUT, "--port", self.PORT, FAKE_RC="1")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.lines("track.txt"), [])


def _in_groot_image() -> bool:
    try:
        import gr00t  # noqa: F401
        import libero  # noqa: F401
        import zmq  # noqa: F401
    except ImportError:
        return False
    return os.path.isdir(os.environ.get("LIBERO_ASSETS", "/models/libero-assets")) and \
        os.path.isfile(os.path.join(ep.REASONER_DIR, "loop_libero.py"))


@unittest.skipUnless(_in_groot_image(), "needs brainstack-groot with /models/libero-assets and the reasoner tree")
class LiberoStubServerIntegrationTest(unittest.TestCase):
    """main() on the real LiberoEnv (osmesa) against the stub policy server: capture, then a paired re-run."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
        import test_policy_client_offline as proto

        cls.server = proto.StubServer(proto.StubPolicy())

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def run_main(self, out, *extra):
        return ep.main(["--output", out, "--port", str(self.server.port), "--tasks", "4", "--episodes", "2",
                        "--max-episode-steps", "16", "--videos-per-task", "1", "--gate", "E0", "--row", "stub",
                        *extra])

    def test_capture_then_paired_rerun_start_on_the_same_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
            self.assertEqual(self.run_main(a), 0)
            sa = json.load(open(os.path.join(a, "summary.json")))
            seeds = json.load(open(os.path.join(a, "seeds.json")))
            self.assertEqual((sa["episodes"], sa["n_success"], seeds["n_entries"]), (2, 0, 2))
            self.assertEqual([e["init_state_id"] for e in seeds["entries"]], [0, 1])
            self.assertEqual(seeds["init_states"], "benchmark")
            self.assertEqual(sa["pairing"]["start_frame_mismatches"], 0)
            self.assertEqual(sa["failure_modes"]["n_failed"], 2)
            self.assertEqual(sa["failure_modes"]["counts"]["no_grasp"], 2)  # a constant open-gripper stub
            for e in seeds["entries"]:
                self.assertTrue(os.path.isfile(os.path.join(a, e["start_state"])))
            rec = json.load(open(os.path.join(a, "episodes", f"{seeds['entries'][0]['key']}.json")))
            trace = rec["trace"]
            self.assertEqual(trace["target"], "akita_black_bowl_1")
            self.assertEqual(trace["destination"], "plate_1")
            self.assertEqual(len(trace["eef"]), rec["steps"] + 1)
            self.assertEqual(len(trace["gripper_cmd"]), rec["steps"])
            self.assertEqual(set(trace["obj_pos"]), set(trace["objects"]))
            self.assertTrue(rec["start_frame_match"])
            # every failure keeps its mp4, one frame per step plus the final observation
            self.assertEqual(len(sa["videos"]), 2)
            self.assertEqual(rec["video_frames"], rec["steps"] + 1)
            self.assertGreater(os.path.getsize(os.path.join(a, rec["video"])), 1000)

            self.assertEqual(self.run_main(b, "--start-states", a), 0)
            sb = json.load(open(os.path.join(b, "summary.json")))
            self.assertEqual(sb["pairing"]["start_frame_mismatches"], 0)
            self.assertEqual(sb["pairing"]["reference"], a)
            seeds_b = json.load(open(os.path.join(b, "seeds.json")))
            self.assertEqual([(e["key"], e["start_state_sha256"], e["start_frame_sha256"]) for e in seeds_b["entries"]],
                             [(e["key"], e["start_state_sha256"], e["start_frame_sha256"]) for e in seeds["entries"]])
            # a third episode is not in the reference: refused, never run unpaired
            self.assertEqual(ep.main(["--output", os.path.join(tmp, "c"), "--port", str(self.server.port),
                                      "--tasks", "4", "--episodes", "3", "--max-episode-steps", "16",
                                      "--start-states", a]), ep.EXIT_PRECONDITION)
            # --resume keeps the finished records and runs nothing new
            self.assertEqual(self.run_main(a, "--resume"), 0)
            self.assertEqual(json.load(open(os.path.join(a, "summary.json")))["resumed_episodes"], 2)


class _Result(unittest.TextTestResult):
    def addSuccess(self, test):
        super().addSuccess(test)
        print(f"  ok {test.id().rsplit('.', 1)[-1]}")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        print(f"  skip {test.id().rsplit('.', 1)[-1]} ({reason})")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(resultclass=_Result, verbosity=0).run(suite)
    failed = len(res.failures) + len(res.errors)
    passed = res.testsRun - failed - len(res.skipped)
    print(f"eval_paired: {failed} failed, {passed} passed" + (f", {len(res.skipped)} skipped" if res.skipped else ""))
    sys.exit(1 if failed else 0)
