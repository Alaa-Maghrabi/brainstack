#!/usr/bin/env python3
"""Offline test of scripts/isaac_harvest.sh: fake docker/timeout shims on PATH.

    python3 scripts/test_isaac_harvest_wrapper.py

Drives the wrapper through subprocess (no GPU, no docker, no NFS). The script is
copied into a temp tree so its logs/ directory never lands in the repo.
"""
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "isaac_harvest.sh"

# The harvest container run is the only `docker run` whose args name the script.
FAKE_DOCKER = r"""#!/usr/bin/env bash
case " $* " in
    *" /opt/brainstack/z1_harvest.py "*) ;;
    *) exit 0 ;;   # image inspect, GPU probe, rm -f
esac
n=$(( $(cat "$FAKE_COUNT" 2>/dev/null || echo 0) + 1 ))
echo "$*" > "$FAKE_COUNT.args"
echo "$n" > "$FAKE_COUNT"
rc=$(echo "$FAKE_RCS" | cut -d, -f"$n")
[[ -z "$rc" ]] && rc=$(echo "$FAKE_RCS" | awk -F, '{print $NF}')
echo "fake kit output from container run $n"
[[ "$rc" == 0 ]] && echo "HARVEST_OK"
exit "$rc"
"""
FAKE_TIMEOUT = '#!/usr/bin/env bash\nshift\nexec "$@"\n'

ATTEMPT_HDR = re.compile(r"^=== attempt \d/3 ===$", re.M)


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class WrapperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="harvest_wrapper_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "scripts").mkdir()
        shutil.copy(SCRIPT, self.tmp / "scripts" / "isaac_harvest.sh")
        shim = self.tmp / "shim"
        shim.mkdir()
        _exe(shim / "docker", FAKE_DOCKER)
        _exe(shim / "timeout", FAKE_TIMEOUT)
        for d in ("datasets", "checkpoints"):
            (self.tmp / d).mkdir()
        self.env = dict(
            os.environ,
            PATH=f"{shim}:{os.environ['PATH']}",
            NAS_DATASETS=str(self.tmp / "datasets"),
            NAS_CHECKPOINTS=str(self.tmp / "checkpoints"),
            FAKE_COUNT=str(self.tmp / "count"),
        )
        self.env.pop("Z1_HARVEST_SEED", None)

    def run_wrapper(self, rcs, *extra):
        env = dict(self.env, FAKE_RCS=rcs)
        p = subprocess.run(
            ["bash", str(self.tmp / "scripts" / "isaac_harvest.sh"), "--seed", "7", *extra],
            env=env, capture_output=True, text=True, timeout=60,
        )
        log = (self.tmp / "logs" / "isaac_harvest_seed7.log").read_text()
        return p, log

    def test_139_then_ok(self):
        p, log = self.run_wrapper("139,0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("fake kit output from container run 1", log)
        self.assertIn("fake kit output from container run 2", log)
        self.assertEqual(len(ATTEMPT_HDR.findall(log)), 2)
        self.assertIn("=== attempt 1/3 exit code: 139 ===", log)
        self.assertIn("=== attempt 2/3 exit code: 0 ===", log)
        self.assertIn("on attempt 2 of 3", p.stdout)

    def test_always_139_exhausts(self):
        p, log = self.run_wrapper("139", "--attempts", "3")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        for k in (1, 2, 3):
            self.assertIn(f"fake kit output from container run {k}", log)
            self.assertIn(f"=== attempt {k}/3 exit code: 139 ===", log)
        self.assertEqual(len(ATTEMPT_HDR.findall(log)), 3)
        self.assertIn("after 3 attempt(s) (limit 3)", p.stderr)

    def test_non_139_failure_does_not_retry(self):
        p, log = self.run_wrapper("1", "--attempts", "3")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(len(ATTEMPT_HDR.findall(log)), 1)
        self.assertIn("exit 1, no HARVEST_OK", p.stderr)

    def test_immediate_ok(self):
        p, log = self.run_wrapper("0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("HARVEST_OK", log)
        self.assertEqual(len(ATTEMPT_HDR.findall(log)), 1)
        self.assertNotIn("on attempt", p.stdout)

    def test_rerun_same_seed_truncates_log(self):
        self.run_wrapper("0")
        (self.tmp / "count").unlink()
        _, log = self.run_wrapper("1")
        self.assertNotIn("HARVEST_OK", log)

    def _container_args(self):
        return (self.tmp / "count.args").read_text()

    def test_default_task_leaves_task_and_root_to_the_harvest(self):
        # Unset -> z1_harvest.py picks push and derives the root from the task.
        p, _ = self.run_wrapper("0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        args = self._container_args()
        self.assertNotIn("Z1_HARVEST_TASK=", args)
        self.assertNotIn("Z1_HARVEST_ROOT=", args)
        self.assertIn("z1_sim_push_v0", p.stdout)

    def test_task_flag_is_forwarded_and_names_the_log(self):
        env = dict(self.env, FAKE_RCS="0")
        p = subprocess.run(
            ["bash", str(self.tmp / "scripts" / "isaac_harvest.sh"), "--seed", "7",
             "--task", "sweep", "--root", "/data/x"],
            env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        args = self._container_args()
        self.assertIn("-e Z1_HARVEST_TASK=sweep", args)
        self.assertIn("-e Z1_HARVEST_ROOT=/data/x", args)
        self.assertTrue((self.tmp / "logs" / "isaac_harvest_sweep_seed7.log").exists())

    def test_gripper_is_off_unless_asked_for(self):
        # No flag -> Z1_GRIPPER never reaches the container: the 6-DoF harvest.
        p, _ = self.run_wrapper("0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("Z1_GRIPPER", self._container_args())
        self.assertIn("gripper: off (6-DoF arm)", p.stdout)
        env = dict(self.env, FAKE_RCS="0", Z1_GRIPPER="0")
        p = subprocess.run(["bash", str(self.tmp / "scripts" / "isaac_harvest.sh"), "--seed", "7"],
                           env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("Z1_GRIPPER", self._container_args())

    def test_gripper_flag_is_forwarded_and_names_log_and_root(self):
        env = dict(self.env, FAKE_RCS="0")
        script = ["bash", str(self.tmp / "scripts" / "isaac_harvest.sh"), "--seed", "7"]
        p = subprocess.run(script + ["--gripper"], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("-e Z1_GRIPPER=1", self._container_args())
        self.assertNotIn("Z1_HARVEST_ROOT=", self._container_args())
        self.assertIn("z1_sim_push_gripper_v0", p.stdout)
        self.assertIn("gripper: on - 7 joints", p.stdout)
        self.assertTrue((self.tmp / "logs" / "isaac_harvest_gripper_seed7.log").exists())
        # The environment variable is the same switch.
        p = subprocess.run(script + ["--task", "sweep"], env=dict(env, Z1_GRIPPER="1"),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("-e Z1_GRIPPER=1", self._container_args())
        self.assertIn("z1_sim_sweep_gripper_v0", p.stdout)
        self.assertTrue((self.tmp / "logs" / "isaac_harvest_sweep_gripper_seed7.log").exists())

    def test_pick_place_task_is_forwarded_and_implies_the_gripper(self):
        # The task needs the jaws: --gripper is implied, even against Z1_GRIPPER=0,
        # and the default root / log name are the gripper dataset's.
        script = ["bash", str(self.tmp / "scripts" / "isaac_harvest.sh"), "--seed", "7",
                  "--task", "pick_place"]
        for env in (dict(self.env, FAKE_RCS="0"), dict(self.env, FAKE_RCS="0", Z1_GRIPPER="0")):
            p = subprocess.run(script, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            args = self._container_args()
            self.assertIn("-e Z1_HARVEST_TASK=pick_place", args)
            self.assertIn("-e Z1_GRIPPER=1", args)
            self.assertNotIn("Z1_HARVEST_ROOT=", args)
            self.assertNotIn("Z1_HARVEST_FRAMES=", args)   # the task's own default (300)
            self.assertIn("z1_sim_pick_place_gripper_v0", p.stdout)
            self.assertIn("gripper: on - 7 joints", p.stdout)
            self.assertIn("one language instruction per episode", p.stdout)
            self.assertTrue(
                (self.tmp / "logs" / "isaac_harvest_pick_place_gripper_seed7.log").exists())
        # The env var selects it too (what compose / .env would set).
        p = subprocess.run(script[:-2], env=dict(self.env, FAKE_RCS="0", Z1_HARVEST_TASK="pick_place"),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("-e Z1_HARVEST_TASK=pick_place", self._container_args())
        self.assertIn("-e Z1_GRIPPER=1", self._container_args())

    def test_push_and_sweep_do_not_get_the_pick_place_banner(self):
        for task in ("push", "sweep"):
            p = subprocess.run(["bash", str(self.tmp / "scripts" / "isaac_harvest.sh"),
                                "--seed", "7", "--task", task], env=dict(self.env, FAKE_RCS="0"),
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertNotIn("language instruction", p.stdout)
            self.assertNotIn("Z1_GRIPPER", self._container_args())

    def test_unknown_task_is_a_precondition_error(self):
        p = subprocess.run(
            ["bash", str(self.tmp / "scripts" / "isaac_harvest.sh"), "--task", "pick"],
            env=dict(self.env, FAKE_RCS="0"), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--task must be push or sweep", p.stderr)

    def test_help_unchanged(self):
        p = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0)
        self.assertIn("Exit codes: 0 harvested", p.stdout)
        self.assertIn("--task push|sweep", p.stdout)
        self.assertIn("--task pick_place", p.stdout)
        self.assertIn("z1_sim_pick_place_gripper_v0", p.stdout)
        self.assertIn("--gripper", p.stdout)
        self.assertIn("Z1_GRIPPER=1", p.stdout)


if __name__ == "__main__":
    sys.exit(0 if unittest.main(exit=False).result.wasSuccessful() else 1)
