#!/usr/bin/env python3
"""Offline test of scripts/isaaclab.sh (make isaaclab.check / isaaclab.train / isaaclab.eval): fake docker
and timeout, no GPU, no NFS.

    python3 scripts/test_isaaclab_wrapper.py

The wrapper is copied into a temp tree so its logs/ never land in the repo.
"""
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "isaaclab.sh"

# image inspect / GPU probe succeed (unless FAKE_MISSING); the real run echoes
# FAKE_OUTPUT and exits FAKE_RC.
FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$FAKE_DIR/docker.calls"
case " $* " in
    *" image inspect "*) [[ -n "${FAKE_MISSING:-}" ]] && exit 1; exit 0 ;;
    *" /bin/true "*) exit "${FAKE_GPU_RC:-0}" ;;
esac
printf '%s\0' "$@" > "$FAKE_DIR/run.args"
printf '%b\n' "${FAKE_OUTPUT:-}"
exit "${FAKE_RC:-0}"
"""
FAKE_TIMEOUT = '#!/usr/bin/env bash\nshift\nexec "$@"\n'


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class IsaacLabWrapperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="isaaclab_wrapper_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "scripts").mkdir()
        shutil.copy(SCRIPT, self.tmp / "scripts" / "isaaclab.sh")
        shim = self.tmp / "shim"
        shim.mkdir()
        _exe(shim / "docker", FAKE_DOCKER)
        _exe(shim / "timeout", FAKE_TIMEOUT)
        self.env = dict(os.environ, PATH=f"{shim}:{os.environ['PATH']}", FAKE_DIR=str(self.tmp),
                        ISAACLAB_IMAGE="brainstack-isaaclab:test", NAS_CHECKPOINTS="/nas/ckpt")
        for k in ("FAKE_MISSING", "FAKE_GPU_RC", "FAKE_OUTPUT", "FAKE_RC"):
            self.env.pop(k, None)

    def run_wrapper(self, *argv, **env):
        e = dict(self.env, **env)
        return subprocess.run(["bash", str(self.tmp / "scripts" / "isaaclab.sh"), *argv],
                              env=e, capture_output=True, text=True, timeout=60)

    def run_args(self):
        return (self.tmp / "run.args").read_text().split("\0")[:-1]

    # --------------------------------------------------------------- check
    def test_check_defaults_run_the_franka_lift_headless(self):
        r = self.run_wrapper("check", FAKE_OUTPUT="ISAACLAB_CHECK_SUMMARY: {}\nISAACLAB_CHECK_OK: fine")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        a = self.run_args()
        self.assertIn("--gpus", a)
        self.assertIn("brainstack-isaaclab:test", a)
        i = a.index("/opt/brainstack-isaaclab/lift_check.py")
        self.assertEqual(a[i + 1:], ["--headless", "--task", "Isaac-Lift-Cube-Franka-v0",
                                     "--num_envs", "16", "--steps", "60"])
        self.assertIn("brainstack-isaaclab-kitcache:/isaac-sim/kit/cache", a)
        self.assertFalse(any(v.startswith("brainstack-isaac-") for v in a), "must not share the isaac caches")
        self.assertIn("ISAACLAB_CHECK_OK", (self.tmp / "logs" / "isaaclab_check.log").read_text())

    def test_check_options(self):
        r = self.run_wrapper("check", "--num-envs", "4", "--steps", "10", "--task", "Isaac-Cartpole-v0",
                             FAKE_OUTPUT="ISAACLAB_CHECK_OK")
        self.assertEqual(r.returncode, 0, r.stderr)
        a = self.run_args()
        self.assertEqual(a[-6:], ["--task", "Isaac-Cartpole-v0", "--num_envs", "4", "--steps", "10"])

    def test_check_exit_0_without_marker_is_a_failure(self):
        r = self.run_wrapper("check", FAKE_OUTPUT="ISAACLAB_CHECK_FAIL: the robot did not move")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no ISAACLAB_CHECK_OK", r.stderr)

    def test_check_nonzero_exit_with_marker_is_a_failure(self):
        r = self.run_wrapper("check", FAKE_OUTPUT="ISAACLAB_CHECK_OK", FAKE_RC="139")
        self.assertEqual(r.returncode, 1)

    def test_check_rejects_unknown_args_and_bad_numbers(self):
        self.assertEqual(self.run_wrapper("check", "--bogus").returncode, 2)
        self.assertEqual(self.run_wrapper("check", "--steps", "0").returncode, 2)
        self.assertEqual(self.run_wrapper("check", "--num-envs", "x").returncode, 2)

    # --------------------------------------------------------------- train
    def test_train_passes_task_headless_and_extra_args_to_rsl_rl(self):
        r = self.run_wrapper("train", "--task", "Isaac-Lift-Cube-Franka-v0", "--num_envs", "4096",
                             "--max_iterations", "5", "--seed", "7",
                             FAKE_OUTPUT="ISAACLAB_TRAIN_CKPT: /checkpoints/x/model_4.pt\nISAACLAB_TRAIN_OK")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        a = self.run_args()
        self.assertIn("/nas/ckpt:/checkpoints", a)
        i = a.index("isaaclab-train")
        self.assertEqual(a[i + 1:], ["--task", "Isaac-Lift-Cube-Franka-v0", "--headless", "--num_envs",
                                     "4096", "--max_iterations", "5", "--seed", "7"])
        script = a[a.index("-c") + 1]
        self.assertIn("scripts/reinforcement_learning/rsl_rl/train.py", script)
        self.assertIn('-newer "$stamp"', script)

    def test_train_empty_task_is_usage_error(self):
        self.assertEqual(self.run_wrapper("train", "--task", "").returncode, 2)

    def test_train_without_fresh_checkpoint_fails(self):
        r = self.run_wrapper("train", FAKE_OUTPUT="training finished")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no ISAACLAB_TRAIN_OK", r.stderr)

    def test_train_inner_script_marks_only_a_fresh_checkpoint(self):
        # Run the real in-container script (the argument after -c) against a fake
        # run root with a stale checkpoint and a fake isaaclab.sh.
        self.run_wrapper("train", FAKE_OUTPUT="x")
        args = self.run_args()
        script = args[args.index("-c") + 1]
        root = self.tmp / "root"
        old = root / "checkpoints/isaaclab/runs/logs/rsl_rl/exp/old"
        old.mkdir(parents=True)
        (old / "model_99.pt").write_text("stale")
        fake_lab = self.tmp / "opt/IsaacLab"
        fake_lab.mkdir(parents=True)
        script = script.replace("/checkpoints", str(root / "checkpoints")).replace("/opt/IsaacLab", str(fake_lab))
        for writes, want in ((False, False), (True, True)):
            body = "#!/usr/bin/env bash\n"
            if writes:
                body += f"mkdir -p logs/rsl_rl/exp/new && echo w > logs/rsl_rl/exp/new/model_5.pt\n"
            _exe(fake_lab / "isaaclab.sh", body)
            out = subprocess.run(["bash", "-c", script, "x"], capture_output=True, text=True, timeout=30)
            self.assertEqual("ISAACLAB_TRAIN_OK" in out.stdout, want, out.stdout + out.stderr)
            if want:
                self.assertIn("exp/new/model_5.pt", out.stdout)

    # ---------------------------------------------------------------- eval
    def test_eval_runs_lift_eval_on_the_nas_checkpoint(self):
        ck = "/checkpoints/isaaclab/runs/logs/rsl_rl/franka_lift/run/model_1499.pt"
        r = self.run_wrapper("eval", "--checkpoint", ck, FAKE_OUTPUT="ISAACLAB_EVAL_OK: 40/50")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        a = self.run_args()
        self.assertIn("/nas/ckpt:/checkpoints", a)
        i = a.index("/opt/brainstack-isaaclab/lift_eval.py")
        self.assertEqual(a[i + 1:], ["--headless", "--task", "Isaac-Lift-Cube-Franka-v0", "--checkpoint", ck,
                                     "--episodes", "50", "--seed", "1000", "--out",
                                     "/checkpoints/isaaclab/runs/logs/rsl_rl/franka_lift/run/"
                                     "eval_model_1499_seed1000_n50.json"])
        self.assertIn("ISAACLAB_EVAL_OK", (self.tmp / "logs" / "isaaclab_eval.log").read_text())

    def test_eval_options_and_preconditions(self):
        r = self.run_wrapper("eval", "--checkpoint", "/checkpoints/m.pt", "--episodes", "8", "--seed", "0",
                             "--out", "/checkpoints/e.json", FAKE_OUTPUT="ISAACLAB_EVAL_OK")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.run_args()[-6:], ["--episodes", "8", "--seed", "0", "--out", "/checkpoints/e.json"])
        self.assertEqual(self.run_wrapper("eval").returncode, 2)  # no checkpoint
        self.assertEqual(self.run_wrapper("eval", "--checkpoint", "/mnt/nas/m.pt").returncode, 2)  # host path
        self.assertEqual(self.run_wrapper("eval", "--checkpoint", "/checkpoints/m.pt",
                                          "--episodes", "0").returncode, 2)
        self.assertEqual(self.run_wrapper("eval", "--checkpoint", "/checkpoints/m.pt", "--bogus").returncode, 2)
        self.assertEqual(self.run_wrapper("check", "--checkpoint", "/checkpoints/m.pt").returncode, 2)

    def test_eval_trace_and_video_flags_reach_lift_eval_only_in_eval_mode(self):
        r = self.run_wrapper("eval", "--checkpoint", "/checkpoints/m.pt", "--out", "/checkpoints/e.json",
                             "--video", "--trace", FAKE_OUTPUT="ISAACLAB_EVAL_OK")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.run_args()[-4:], ["--out", "/checkpoints/e.json", "--video", "--trace"])
        r = self.run_wrapper("eval", "--checkpoint", "/checkpoints/m.pt", FAKE_OUTPUT="ISAACLAB_EVAL_OK")
        self.assertNotIn("--video", self.run_args())      # off unless asked for
        self.assertNotIn("--trace", self.run_args())
        self.assertEqual(self.run_wrapper("check", "--video").returncode, 2)

    def test_eval_without_marker_fails(self):
        r = self.run_wrapper("eval", "--checkpoint", "/checkpoints/m.pt", FAKE_OUTPUT="ISAACLAB_EVAL_FAIL: x")
        self.assertEqual(r.returncode, 1)

    # ------------------------------------------------------------- common
    def test_missing_image_and_no_gpu_are_preconditions(self):
        self.assertEqual(self.run_wrapper("check", FAKE_MISSING="1").returncode, 2)
        self.assertEqual(self.run_wrapper("check", FAKE_GPU_RC="1").returncode, 2)
        self.assertFalse((self.tmp / "run.args").exists())

    def test_bad_mode_and_dry_run(self):
        self.assertEqual(self.run_wrapper("serve").returncode, 2)
        r = self.run_wrapper("check", "--dry-run")
        self.assertEqual(r.returncode, 0)
        self.assertIn("dry run: docker run", r.stdout)
        self.assertFalse((self.tmp / "run.args").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
