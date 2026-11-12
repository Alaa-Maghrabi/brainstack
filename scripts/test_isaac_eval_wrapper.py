#!/usr/bin/env python3
"""Offline test of scripts/isaac_eval.sh: fake docker/timeout/track.sh, no GPU, no NFS.

    python3 scripts/test_isaac_eval_wrapper.py

The wrapper is copied into a temp tree (with isaac/ linked in, for the host dry
run) so its logs/ directory never lands in the repo. Needs numpy for the dry-run
cases, which run the real isaac/eval_loop.py on the host.
"""
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "isaac_eval.sh"

# `docker run` is told apart by the script it names; everything else (image
# inspect, the GPU probe, logs, rm -f) is recorded and succeeds.
FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$FAKE_DIR/docker.calls"
case " $* " in
    *" image inspect "*) [[ " $FAKE_MISSING " == *" $3 "* ]] && exit 1; exit 0 ;;
    *"/smolvla_server.py "*) echo "$*" > "$FAKE_DIR/serve.args"; echo cafe1234; exit "${FAKE_SERVE_RC:-0}" ;;
    *" /opt/brainstack/eval_loop.py "*) echo "fake in-image plan"; echo "$*" > "$FAKE_DIR/plan.args"; exit 0 ;;
    *" /opt/brainstack/z1_eval.py "*) ;;
    *) exit 0 ;;
esac
n=$(( $(cat "$FAKE_DIR/count" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$FAKE_DIR/count"
echo "$*" > "$FAKE_DIR/eval.args.$n"
rc=$(echo "$FAKE_RCS" | cut -d, -f"$n")
[[ -z "$rc" ]] && rc=$(echo "$FAKE_RCS" | awk -F, '{print $NF}')
echo "fake kit output from container run $n"
if [[ ( "$rc" == 0 && -z "${FAKE_NO_MARKER:-}" ) || ( "$rc" == 139 && -n "${FAKE_MARKER_ON_139:-}" ) ]]; then
    echo "  summary: /checkpoints/isaac/eval/expert_id_seed0/summary.json"
    echo "  videos: 10/10 in /checkpoints/isaac/eval/expert_id_seed0/videos"
    [[ -n "${FAKE_TRACKING:-}" ]] && echo "EVAL_TRACKING: $FAKE_TRACKING"
    echo "EVAL_OK: closed-loop eval completed, success rate recorded"
fi
exit "$rc"
"""
FAKE_TIMEOUT = '#!/usr/bin/env bash\nshift\nexec "$@"\n'
FAKE_TRACK = '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_DIR/track.args"\nexit "${FAKE_TRACK_RC:-0}"\n'


def payload(rate=0.9, harness=0, split="id", policy="expert"):
    metrics = {"sim_push_episodes": 10, "sim_push_scored_episodes": 10 - harness,
               "sim_push_successes": 9, "sim_push_policy_failures": 1 - harness if harness < 1 else 0,
               "sim_push_harness_failures": harness, "sim_push_mean_final_distance_m": 0.021}
    if rate is not None:
        metrics["sim_push_success_rate"] = rate
    return json.dumps({
        "run_name": f"isaac-eval-{policy}-{split}", "metrics": metrics,
        "tags": {"split": split, "policy": policy, "policy_kind": "expert", "task": "push",
                 "sim": "isaac-z1"},
        "params": {"policy_path": "expert", "episodes": 10, "output": "/checkpoints/isaac/eval/x"}})


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class WrapperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eval_wrapper_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "scripts").mkdir()
        shutil.copy(SCRIPT, self.tmp / "scripts" / "isaac_eval.sh")
        _exe(self.tmp / "scripts" / "track.sh", FAKE_TRACK)
        (self.tmp / "isaac").symlink_to(REPO / "isaac")
        shim = self.tmp / "shim"
        shim.mkdir()
        _exe(shim / "docker", FAKE_DOCKER)
        _exe(shim / "timeout", FAKE_TIMEOUT)
        for d in ("datasets", "checkpoints", "fake"):
            (self.tmp / d).mkdir()
        self.fake = self.tmp / "fake"
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("Z1_", "ISAAC_IMAGE", "LEROBOT_IMAGE"))}
        self.env.update(PATH=f"{shim}:{os.environ['PATH']}",
                        NAS_DATASETS=str(self.tmp / "datasets"),
                        NAS_CHECKPOINTS=str(self.tmp / "checkpoints"),
                        FAKE_DIR=str(self.fake), FAKE_MISSING="", FAKE_TRACKING=payload())

    def run_wrapper(self, rcs, *args, **env):
        p = subprocess.run(["bash", str(self.tmp / "scripts" / "isaac_eval.sh"), *args],
                           env=dict(self.env, FAKE_RCS=rcs, **env),
                           capture_output=True, text=True, timeout=120)
        return p

    def read(self, name):
        path = self.fake / name
        return path.read_text() if path.exists() else None

    def envs(self, n=1):
        """The `-e K=V` pairs handed to eval container run `n`."""
        tokens = self.read(f"eval.args.{n}").split()
        return dict(t.split("=", 1) for prev, t in zip(tokens, tokens[1:]) if prev == "-e")

    # ------------------------------------------------------------ expert
    def test_expert_default_run_logs_the_rate_with_split_and_policy_tags(self):
        p = self.run_wrapper("0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        envs = self.envs()
        self.assertEqual(envs["Z1_EVAL_POLICY"], "expert")
        self.assertEqual(envs["Z1_EVAL_SPLIT"], "id")
        self.assertEqual(envs["Z1_EVAL_EPISODES"], "10")
        # Unset knobs are not forwarded: eval_loop.py owns the defaults (seed index 0).
        for unset in ("Z1_EVAL_SEED", "Z1_EVAL_FRAMES", "Z1_EVAL_OUTPUT", "Z1_EVAL_OVERWRITE",
                      "Z1_GRIPPER", "Z1_EVAL_VIDEO", "Z1_EVAL_POLICY_HOST"):
            self.assertNotIn(unset, envs)
        args = self.read("eval.args.1")
        self.assertIn("--gpus all", args)
        self.assertNotIn("--network", args)
        self.assertIsNone(self.read("serve.args"), "the expert needs no policy server")
        track = self.read("track.args").splitlines()
        self.assertEqual(track[:7], ["log", "--run-name", "isaac-eval-expert-id", "--phase", "6",
                                     "--status", "pass"])
        self.assertIn("--metric=sim_push_success_rate=0.9", track)
        self.assertIn("--metric=sim_push_harness_failures=0", track)
        self.assertIn("--tag=split=id", track)
        self.assertIn("--tag=policy=expert", track)
        self.assertIn("--param=policy_path=expert", track)
        self.assertIn("sim_push_success_rate=0.9000 over 10 scored episodes", p.stdout)
        self.assertIn("EVAL_OK", p.stdout)
        self.assertIn("summary: /checkpoints/isaac/eval/expert_id_seed0/summary.json", p.stdout)
        self.assertIn("videos: 10/10", p.stdout)
        self.assertTrue((self.tmp / "logs" / "isaac_eval_expert_id_seed0.log").exists())

    def test_flags_reach_the_container_as_env(self):
        p = self.run_wrapper(
            "0", "--split", "shift", "--episodes", "4", "--seed", "2", "--frames", "90", "--fps", "15",
            "--output", "/checkpoints/isaac/eval/mine", "--overwrite", "--label", "mine", "--no-video",
            "--gripper", "--camera-res", "256x256", "--image-res", "128x128",
            "--physics-device", "cpu", "--inject-blank", "1:5", "--feedforward", "none",
            FAKE_TRACKING=payload(split="shift"))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        envs = self.envs()
        expected = {
            "Z1_EVAL_SPLIT": "shift", "Z1_EVAL_EPISODES": "4", "Z1_EVAL_SEED": "2",
            "Z1_EVAL_FRAMES": "90", "Z1_EVAL_FPS": "15", "Z1_EVAL_OUTPUT": "/checkpoints/isaac/eval/mine",
            "Z1_EVAL_OVERWRITE": "1", "Z1_EVAL_POLICY_LABEL": "mine", "Z1_EVAL_VIDEO": "0",
            "Z1_GRIPPER": "1", "Z1_EVAL_CAMERA_RES": "256x256", "Z1_EVAL_IMAGE_RES": "128x128",
            "Z1_EVAL_PHYSICS_DEVICE": "cpu", "Z1_EVAL_INJECT_BLANK": "1:5", "Z1_EVAL_FEEDFORWARD": "none"}
        for key, value in expected.items():
            self.assertEqual(envs.get(key), value, key)
        self.assertIn("--tag=split=shift", self.read("track.args").splitlines())
        self.assertTrue((self.tmp / "logs" / "isaac_eval_mine_shift_seed2.log").exists())

    def test_every_eval_knob_is_forwarded_and_in_compose(self):
        """A Z1_EVAL_* variable the eval reads but the wrapper never passes is a
        flag that silently does nothing."""
        read = set()
        for name in ("eval_loop.py", "z1_eval.py"):
            read |= set(re.findall(r'["\'](Z1_[A-Z0-9_]+)["\']', (REPO / "isaac" / name).read_text()))
        read -= {"Z1_HARVEST_SEED"}
        self.assertGreaterEqual(len(read), 20, sorted(read))
        wrapper = SCRIPT.read_text()
        compose = (REPO / "isaac" / "docker-compose.yml").read_text()
        eval_service = compose[compose.index("\n  eval:"):compose.index("\n  # Long-lived")]
        for knob in sorted(read):
            if knob != "Z1_ASSET_CACHE":      # container-side default, as in the harvest
                self.assertIn(f'"{knob}=', wrapper, f"{knob} is not forwarded by isaac_eval.sh")
            # The compose service is expert-only: it has no policy server to point at.
            if "POLICY_HOST" in knob or "POLICY_PORT" in knob or "POLICY_TIMEOUT" in knob \
                    or "POLICY_WAIT" in knob or knob == "Z1_ASSET_CACHE":
                continue
            self.assertIn(f"{knob}:", eval_service, f"{knob} is missing from the compose eval service")

    # -------------------------------------------------------- checkpoint
    def test_checkpoint_starts_the_policy_sidecar_and_joins_its_network(self):
        ckpt = "/checkpoints/phase0-lerobot/z1-push/checkpoints/last/pretrained_model"
        p = self.run_wrapper("0", "--policy", ckpt, "--split", "shift",
                             FAKE_TRACKING=payload(split="shift", policy="z1-push-last"))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        serve = self.read("serve.args")
        self.assertIn("brainstack-lerobot:latest python /opt/brainstack-isaac/smolvla_server.py", serve)
        self.assertIn(f"--policy {ckpt} --host 127.0.0.1 --port 8606", serve)
        self.assertIn("--name brainstack-isaac-eval-policy", serve)
        self.assertIn("/isaac:/opt/brainstack-isaac:ro", serve)
        self.assertIn("run -d ", serve)
        self.assertNotIn(" -p ", serve, "no port may be published on the host")
        self.assertNotIn("--network host", serve)
        args = self.read("eval.args.1")
        self.assertIn("--network container:brainstack-isaac-eval-policy", args)
        envs = self.envs()
        self.assertEqual(envs["Z1_EVAL_POLICY"], ckpt)
        self.assertEqual(envs["Z1_EVAL_POLICY_HOST"], "127.0.0.1")
        self.assertEqual(envs["Z1_EVAL_POLICY_PORT"], "8606")
        calls = self.read("docker.calls")
        self.assertIn("logs brainstack-isaac-eval-policy", calls)
        self.assertTrue(calls.rstrip().endswith("rm -f brainstack-isaac-eval-policy"),
                        "the sidecar must be removed when the wrapper exits")
        self.assertIn("--run-name\nisaac-eval-z1-push-last-shift", self.read("track.args"))

    def test_checkpoint_needs_the_lerobot_image_and_an_absolute_path(self):
        p = self.run_wrapper("0", "--policy", "/checkpoints/x", FAKE_MISSING="brainstack-lerobot:latest")
        self.assertEqual(p.returncode, 2)
        self.assertIn("make lerobot.build", p.stderr)
        self.assertIsNone(self.read("eval.args.1"))
        p = self.run_wrapper("0", "--policy", "outputs/train/x")
        self.assertEqual(p.returncode, 2)
        self.assertIn("absolute container path", p.stderr)

    # ------------------------------------------------------ failure paths
    def test_139_retries_and_the_retry_may_overwrite(self):
        p = self.run_wrapper("139,0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("Z1_EVAL_OVERWRITE", self.envs(1))
        self.assertEqual(self.envs(2)["Z1_EVAL_OVERWRITE"], "1")
        self.assertIn("on attempt 2 of 3", p.stdout)
        self.assertIn("exit 139", p.stderr)
        log = (self.tmp / "logs" / "isaac_eval_expert_id_seed0.log").read_text()
        self.assertIn("=== attempt 1/3 exit code: 139 ===", log)
        self.assertIn("=== attempt 2/3 exit code: 0 ===", log)

    def test_always_139_exhausts_without_logging_a_run(self):
        p = self.run_wrapper("139", "--attempts", "2")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.read("count").strip(), "2")
        self.assertIn("after 2 attempt(s) (limit 2)", p.stderr)
        self.assertIsNone(self.read("track.args"))

    def test_other_failures_do_not_retry_or_log(self):
        p = self.run_wrapper("1")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.read("count").strip(), "1")
        self.assertIn("exit 1, no EVAL_OK", p.stderr)
        self.assertIsNone(self.read("track.args"))
        # Kit exiting 0 without the marker is a failure too.
        p = self.run_wrapper("0", FAKE_NO_MARKER="1")
        self.assertEqual(p.returncode, 1)
        self.assertIsNone(self.read("track.args"))
        # Exit 2 from z1_eval.py (bad config, existing summary.json) stays a precondition.
        p = self.run_wrapper("2")
        self.assertEqual(p.returncode, 2)

    def test_stale_ok_from_an_earlier_attempt_is_not_this_attempts_result(self):
        """Attempt 1 prints EVAL_OK then dies with 139; attempt 2 fails for real."""
        p = self.run_wrapper("139,1", FAKE_MARKER_ON_139="1")
        self.assertEqual(p.returncode, 1)
        self.assertIsNone(self.read("track.args"))
        log = (self.tmp / "logs" / "isaac_eval_expert_id_seed0.log").read_text()
        self.assertEqual(log.count("EVAL_OK"), 1, "attempt 1 did print the marker")

    def test_a_result_without_a_rate_is_not_logged_as_one(self):
        p = self.run_wrapper("0", FAKE_TRACKING=payload(rate=None))
        self.assertEqual(p.returncode, 1)
        self.assertIn("no sim_push_success_rate", p.stderr)
        self.assertIsNone(self.read("track.args"))
        p = self.run_wrapper("0", FAKE_TRACKING="")
        self.assertEqual(p.returncode, 1)

    def test_harness_failures_are_called_out_and_tracking_is_best_effort(self):
        p = self.run_wrapper("0", FAKE_TRACKING=payload(rate=1.0, harness=2), FAKE_TRACK_RC="1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("2 episode(s) were HARNESS failures", p.stdout)
        self.assertIn("over 8 scored episodes", p.stdout)
        self.assertIn("--metric=sim_push_harness_failures=2", self.read("track.args").splitlines())
        self.assertIn("tracking log failed", p.stderr)

    def test_bad_arguments_are_preconditions(self):
        for args in (["--split", "ood"], ["--episodes", "0"], ["--episodes", "x"], ["--bogus"],
                     ["--policy", ""]):
            p = self.run_wrapper("0", *args)
            self.assertEqual(p.returncode, 2, args)
            self.assertIsNone(self.read("eval.args.1"), args)
        p = self.run_wrapper("0", FAKE_MISSING="brainstack-isaac:latest")
        self.assertEqual(p.returncode, 2)
        self.assertIn("make isaac.build", p.stderr)

    # ------------------------------------------------------------ dry run
    def test_dry_run_prints_the_plan_and_runs_nothing(self):
        # Image not built -> the plan comes from the tree's eval_loop.py on the host.
        p = self.run_wrapper("0", "--dry-run", "--split", "shift", "--episodes", "3",
                             FAKE_MISSING="brainstack-isaac:latest")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.count("DR ep"), 3)
        self.assertEqual(len(re.findall(r"^DR ep.* split=shift$", p.stdout, re.M)), 3)
        self.assertIn("EVAL_DRY_RUN_OK", p.stdout)
        self.assertIn("DRY_RUN_OK", p.stdout.splitlines()[-1])
        self.assertIn("/opt/brainstack/z1_eval.py", p.stdout)
        self.assertIn("brainstack-isaac:latest not built", p.stdout)
        self.assertIn("isaac-eval-expert-shift", p.stdout)
        self.assertIsNone(self.read("eval.args.1"))
        self.assertIsNone(self.read("track.args"))
        self.assertFalse((self.tmp / "logs").exists(), "a dry run writes nothing")

    def test_dry_run_prefers_the_image_copy_and_lists_the_sidecar(self):
        p = self.run_wrapper("0", "--dry-run", "--policy", "/checkpoints/ckpt/pretrained_model")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("fake in-image plan", p.stdout)
        plan = self.read("plan.args")
        self.assertIn("Z1_EVAL_POLICY=/checkpoints/ckpt/pretrained_model", plan)
        self.assertNotIn("--gpus", plan, "the plan needs no GPU")
        self.assertIn("1. policy server: docker run -d", p.stdout)
        self.assertIn("smolvla_server.py", p.stdout)
        self.assertIn("--network container:brainstack-isaac-eval-policy", p.stdout)
        self.assertIn("all preconditions met", p.stdout)
        self.assertIsNone(self.read("eval.args.1"))
        self.assertIsNone(self.read("serve.args"))

    def test_dry_run_rejects_a_bad_configuration(self):
        p = self.run_wrapper("0", "--dry-run", "--seed", "abc", FAKE_MISSING="brainstack-isaac:latest")
        self.assertEqual(p.returncode, 2)
        self.assertIn("Z1_EVAL_SEED", p.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
