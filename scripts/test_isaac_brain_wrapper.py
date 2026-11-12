#!/usr/bin/env python3
"""Offline test of scripts/isaac_brain.sh: fake docker/timeout/track.sh/groot_serve.sh, no GPU, no NFS.

    python3 scripts/test_isaac_brain_wrapper.py

The wrapper is copied into a temp tree (with isaac/, reasoner/ and groot/ linked
in, for the preflight and the host dry run) so its logs/ directory never lands
in the repo. Needs numpy + PIL for the dry-run case, which runs the real
isaac/brain_loop.py fake pipeline on the host.

What is pinned: the order frames -> plan -> serve -> run and what each container
is handed (phase, shared output, the reasoner/ and groot/ tree mounts, host
networking only for the run against a real server); the expert stub needing no
server; --arms flat skipping the plan; the retry on Kit's exit 139 only; a
failed step stopping the ones after it; the tracked run (phase 5, both rates);
the refusal to log a run that lacks a rate; bad arguments; --dry-run running
nothing but the fakes; the default of >= 5 episodes per instruction (and the
refusal of a run whose image ignored it); summary.json attached to the tracked run;
the replay policy (--policy replay:/data/...): one Isaac step, flat arm, no plan and
no server, its dataset as a precondition, its tracking error in the tracked run.
"""
import json
import os
import shutil
import socket
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "isaac_brain.sh"
CKPT = "/checkpoints/groot/finetune/z1-pick/checkpoint-20000"
REPLAY = "replay:/data/lerobot/brainstack/z1_sim_pickplace_v0"

# `docker run` is told apart by the script it names; an Isaac run by its phase.
# Everything else (image inspect, the GPU probe, logs, rm -f) is recorded and succeeds.
FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$FAKE_DIR/docker.calls"
case " $* " in
    *" image inspect "*) [[ " $FAKE_MISSING " == *" $3 "* ]] && exit 1; exit 0 ;;
    *"/plan_frames.py "*)
        echo plan >> "$FAKE_DIR/order"; echo "$*" > "$FAKE_DIR/plan.args"
        [[ "${FAKE_PLAN_RC:-0}" == 0 ]] && echo "PLAN_OK"
        exit "${FAKE_PLAN_RC:-0}" ;;
    *" /opt/brainstack/brain_loop.py "*) echo "fake in-image dry run"; echo "$*" > "$FAKE_DIR/dry.args"; exit 0 ;;
    *" /opt/brainstack/z1_brain.py "*) ;;
    *) exit 0 ;;
esac
phase=run; marker=BRAIN_OK; rcs="$FAKE_RUN_RCS"
if [[ " $* " == *" Z1_BRAIN_PHASE=frames "* ]]; then phase=frames; marker=BRAIN_FRAMES_OK; rcs="${FAKE_FRAMES_RCS:-0}"; fi
echo "$phase" >> "$FAKE_DIR/order"
n=$(( $(cat "$FAKE_DIR/count.$phase" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$FAKE_DIR/count.$phase"
echo "$*" > "$FAKE_DIR/$phase.args.$n"
rc=$(echo "$rcs" | cut -d, -f"$n")
[[ -z "$rc" ]] && rc=$(echo "$rcs" | awk -F, '{print $NF}')
echo "fake kit output from the $phase container, run $n"
if [[ "$rc" == 0 && -z "${FAKE_NO_MARKER:-}" ]]; then
    if [[ "$phase" == run ]]; then
        echo "  videos: 10/10 in /checkpoints/isaac/brain/x/videos"
        echo "  summary: /checkpoints/isaac/brain/x/summary.json"
        [[ -n "${FAKE_TRACKING:-}" ]] && echo "BRAIN_TRACKING: $FAKE_TRACKING"
    fi
    echo "$marker: done"
fi
exit "$rc"
"""
FAKE_TIMEOUT = '#!/usr/bin/env bash\nshift\nexec "$@"\n'
FAKE_TRACK = '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_DIR/track.args"\nexit "${FAKE_TRACK_RC:-0}"\n'
FAKE_SERVE = r"""#!/usr/bin/env bash
echo serve >> "$FAKE_DIR/order"
printf '%s\n' "$@" > "$FAKE_DIR/serve.args"
[[ "${FAKE_SERVE_RC:-0}" == 0 ]] && echo "SERVE_STARTED fake 127.0.0.1"
exit "${FAKE_SERVE_RC:-0}"
"""


def payload(flat=0.8, subgoal=0.6, arms=("flat", "subgoal"), harness=0, mismatches=0, policy="expert",
            split="id", vram=5.951, per_instruction=5, episodes=11):
    metrics = {"sim_pick_place_episodes": 10, "start_frame_mismatches": mismatches}
    for arm, rate in (("flat", flat), ("subgoal", subgoal)):
        if arm not in arms:
            continue
        if rate is not None:
            metrics[f"sim_pick_place_success_rate_{arm}"] = rate
        metrics[f"sim_pick_place_scored_{arm}"] = 5
        metrics[f"sim_pick_place_harness_failures_{arm}"] = harness
    if vram is not None:
        metrics["vram_peak_gib"] = vram
    return json.dumps({
        "run_name": f"isaac-brain-{policy}-{split}", "metrics": metrics,
        "tags": {"split": split, "policy": policy, "policy_kind": "expert", "task": "pick_place",
                 "sim": "isaac-z1", "arms": "+".join(arms)},
        "params": {"policy_path": "expert", "episodes": episodes, "per_instruction_min": per_instruction,
                   "output": "/checkpoints/isaac/brain/x"}})


def replay_payload(track=True, flat=0.3):
    """What a replay run prints: the flat rate plus the tracking error against the recorded states."""
    doc = json.loads(payload(flat=flat, arms=("flat",), policy="replay-z1_sim_pickplace_v0",
                             per_instruction="none", episodes=10))
    doc["tags"]["policy_kind"] = "replay"
    doc["params"]["policy_path"] = REPLAY
    if track:
        doc["metrics"].update({"replay_tracking_error_max_rad": 0.412345, "replay_tracking_error_mean_rad": 0.031,
                               "replay_tracking_error_max_rad_joint2": 0.412345,
                               "replay_tracking_error_mean_rad_jointGripper": 0.002,
                               "replay_expert_success_rate": 1.0, "replay_episodes_tracked": 10})
    return json.dumps(doc)


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class WrapperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="brain_wrapper_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "scripts").mkdir()
        shutil.copy(SCRIPT, self.tmp / "scripts" / "isaac_brain.sh")
        _exe(self.tmp / "scripts" / "track.sh", FAKE_TRACK)
        _exe(self.tmp / "scripts" / "groot_serve.sh", FAKE_SERVE)
        for tree in ("isaac", "reasoner", "groot"):
            (self.tmp / tree).symlink_to(REPO / tree)
        shim = self.tmp / "shim"
        shim.mkdir()
        _exe(shim / "docker", FAKE_DOCKER)
        _exe(shim / "timeout", FAKE_TIMEOUT)
        self.ck = self.tmp / "checkpoints"
        for d in ("datasets", "fake", "checkpoints/models/cosmos-reason2-2b",
                  "checkpoints/groot/finetune/z1-pick/checkpoint-20000"):
            (self.tmp / d).mkdir(parents=True)
        (self.ck / "models/cosmos-reason2-2b/config.json").write_text("{}")
        (self.ck / "groot/finetune/z1-pick/checkpoint-20000/config.json").write_text("{}")
        self.fake = self.tmp / "fake"
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("Z1_", "ISAAC_IMAGE", "GROOT_IMAGE", "REASONER_", "GROOT_SERVE"))}
        self.env.update(PATH=f"{shim}:{os.environ['PATH']}",
                        NAS_DATASETS=str(self.tmp / "datasets"), NAS_CHECKPOINTS=str(self.ck),
                        FAKE_DIR=str(self.fake), FAKE_MISSING="", FAKE_TRACKING=payload())

    def run_wrapper(self, *args, rcs="0", **env):
        return subprocess.run(["bash", str(self.tmp / "scripts" / "isaac_brain.sh"), *args],
                              env=dict(self.env, FAKE_RUN_RCS=rcs, **env),
                              capture_output=True, text=True, timeout=300)

    def read(self, name):
        path = self.fake / name
        return path.read_text() if path.exists() else None

    def order(self):
        return (self.read("order") or "").split()

    def envs(self, phase="run", n=1):
        """The `-e K=V` pairs handed to Isaac container run `n` of `phase`."""
        tokens = self.read(f"{phase}.args.{n}").split()
        return dict(t.split("=", 1) for prev, t in zip(tokens, tokens[1:]) if prev == "-e" and "=" in t)

    # ------------------------------------------------------------ expert
    def test_expert_default_is_frames_plan_run_without_a_server(self):
        p = self.run_wrapper()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["frames", "plan", "run"])
        self.assertIsNone(self.read("serve.args"), "the expert stub needs no policy server")
        frames, run = self.envs("frames"), self.envs("run")
        self.assertEqual((frames["Z1_BRAIN_PHASE"], run["Z1_BRAIN_PHASE"]), ("frames", "run"))
        for envs in (frames, run):
            self.assertEqual(envs["Z1_BRAIN_POLICY"], "expert")
            self.assertEqual(envs["Z1_BRAIN_POLICY_LABEL"], "expert")
            self.assertEqual(envs["Z1_BRAIN_ARMS"], "flat,subgoal")
            # the default asks for >= 5 episodes of EVERY instruction, not for a fixed total
            self.assertEqual((envs["Z1_BRAIN_PER_INSTRUCTION"], envs["Z1_BRAIN_SPLIT"], envs["Z1_BRAIN_SEED"]),
                             ("5", "id", "0"))
            self.assertNotIn("Z1_BRAIN_EPISODES", envs)
            self.assertEqual(envs["Z1_BRAIN_OUTPUT"], "/checkpoints/isaac/brain/expert_id_seed0")
            # Unset knobs are not forwarded: brain_loop.py owns the defaults.
            for unset in ("Z1_BRAIN_FRAMES", "Z1_BRAIN_OVERWRITE", "Z1_BRAIN_VIDEO", "Z1_BRAIN_POLICY_HOST",
                          "Z1_BRAIN_N_ACTION_STEPS", "Z1_BRAIN_STATE_LAYOUT"):
                self.assertNotIn(unset, envs)
        for phase in ("frames", "run"):
            args = self.read(f"{phase}.args.1")
            self.assertIn("--gpus all", args)
            self.assertNotIn("--network", args)
            # the shared planning module and the policy client come from the tree, read-only
            self.assertIn(f"{self.tmp}/reasoner:/opt/brainstack-reasoner:ro", args)
            self.assertIn(f"{self.tmp}/groot:/opt/brainstack-groot:ro", args)
            self.assertIn(f"{self.ck}:/checkpoints", args)
            self.assertIn("brainstack-isaac:latest /opt/brainstack/z1_brain.py", args)
        plan = self.read("plan.args")
        self.assertIn("brainstack-groot:latest python /opt/brainstack-reasoner/plan_frames.py", plan)
        self.assertIn("--frames /checkpoints/isaac/brain/expert_id_seed0/frames.json", plan)
        self.assertIn("--output /checkpoints/isaac/brain/expert_id_seed0/plans.json", plan)
        self.assertIn("--require-device cuda", plan)
        self.assertIn(f"{self.tmp}/reasoner:/opt/brainstack-reasoner:ro", plan)
        self.assertIn(f"{self.ck}/models:/models:ro", plan)
        track = self.read("track.args").splitlines()
        self.assertEqual(track[:7], ["log", "--run-name", "isaac-brain-expert-id", "--phase", "5",
                                     "--status", "pass"])
        self.assertIn("--metric=sim_pick_place_success_rate_flat=0.8", track)
        self.assertIn("--metric=sim_pick_place_success_rate_subgoal=0.6", track)
        self.assertIn("--metric=vram_peak_gib=5.951", track)
        self.assertIn("--tag=split=id", track)
        self.assertIn("--tag=policy=expert", track)
        self.assertIn("flat=0.8000 subgoal=0.6000", p.stdout)
        self.assertIn("BRAIN_OK: flat 0.8000 vs subgoal 0.6000", p.stdout)
        self.assertIn("(11 episodes, run isaac-brain-expert-id", p.stdout, "the count the RUN reported")
        self.assertIn("episodes=>=5 per instruction", p.stdout)
        self.assertFalse([a for a in track if a.startswith("--artifact")], "no summary.json readable here")
        self.assertIn("summary: /checkpoints/isaac/brain/x/summary.json", p.stdout)
        self.assertTrue((self.tmp / "logs" / "isaac_brain_expert_id_seed0.log").exists())

    def test_flags_reach_both_isaac_containers_as_env(self):
        p = self.run_wrapper(
            "--split", "shift", "--episodes", "3", "--seed", "2", "--frames", "120", "--fps", "15",
            "--n-action-steps", "4", "--steps-per-subgoal", "24", "--state-layout", "arm:6,jaw:1",
            "--output", "/checkpoints/isaac/brain/mine", "--overwrite", "--label", "mine", "--no-video",
            "--camera-res", "640x480", "--image-res", "224x224", "--physics-device", "cpu",
            "--inject-blank", "1:20", "--start-frame-tol", "4", "--max-new-tokens", "256",
            "--feedforward", "none",
            "--run-name", "my-run", FAKE_TRACKING=payload(split="shift", policy="mine"))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        want = {"Z1_BRAIN_SPLIT": "shift", "Z1_BRAIN_EPISODES": "3", "Z1_BRAIN_SEED": "2",
                "Z1_BRAIN_FRAMES": "120", "Z1_BRAIN_FPS": "15", "Z1_BRAIN_N_ACTION_STEPS": "4",
                "Z1_BRAIN_STEPS_PER_SUBGOAL": "24", "Z1_BRAIN_STATE_LAYOUT": "arm:6,jaw:1",
                "Z1_BRAIN_OUTPUT": "/checkpoints/isaac/brain/mine", "Z1_BRAIN_OVERWRITE": "1",
                "Z1_BRAIN_POLICY_LABEL": "mine", "Z1_BRAIN_VIDEO": "0", "Z1_BRAIN_CAMERA_RES": "640x480",
                "Z1_BRAIN_IMAGE_RES": "224x224", "Z1_BRAIN_PHYSICS_DEVICE": "cpu",
                "Z1_BRAIN_INJECT_BLANK": "1:20", "Z1_BRAIN_START_FRAME_TOL": "4",
                "Z1_BRAIN_FEEDFORWARD": "none"}
        for phase in ("frames", "run"):
            envs = self.envs(phase)
            for k, v in want.items():
                self.assertEqual(envs.get(k), v, (phase, k))
            self.assertNotIn("Z1_BRAIN_PER_INSTRUCTION", envs, "--episodes is the exact count")
        plan = self.read("plan.args")
        self.assertIn("--frames /checkpoints/isaac/brain/mine/frames.json", plan)
        self.assertIn("--max-new-tokens 256", plan)
        self.assertEqual(self.read("track.args").splitlines()[2], "my-run")
        self.assertIn("videos:  off", p.stdout)

    # ---------------------------------------------------- episode count
    def test_per_instruction_reaches_every_isaac_container_and_excludes_episodes(self):
        p = self.run_wrapper("--per-instruction", "2", FAKE_TRACKING=payload(per_instruction=2, episodes=4))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        for phase in ("frames", "run"):
            self.assertEqual(self.envs(phase)["Z1_BRAIN_PER_INSTRUCTION"], "2")
            self.assertNotIn("Z1_BRAIN_EPISODES", self.envs(phase))
        self.assertIn("(4 episodes, run", p.stdout)
        shutil.rmtree(self.fake); self.fake.mkdir()
        for args in (["--per-instruction", "2", "--episodes", "4"], ["--per-instruction", "0"],
                     ["--per-instruction", ""], ["--episodes", ""]):
            p = self.run_wrapper(*args)
            self.assertEqual(p.returncode, 2, args)
            self.assertEqual(self.order(), [], args)
        # the environment spelling works too, and an exact count from the environment wins the default
        p = self.run_wrapper(Z1_BRAIN_EPISODES="3", FAKE_TRACKING=payload(per_instruction="none", episodes=3))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.envs("run")["Z1_BRAIN_EPISODES"], "3")
        self.assertNotIn("Z1_BRAIN_PER_INSTRUCTION", self.envs("run"))

    def test_a_run_that_ignored_per_instruction_is_not_logged(self):
        # what an image built before the knob existed does: runs its own 5 episodes, reports no minimum
        stale = json.loads(payload())
        del stale["params"]["per_instruction_min"]
        p = self.run_wrapper(FAKE_TRACKING=json.dumps(stale))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("make isaac.build", p.stderr)
        self.assertIsNone(self.read("track.args"))

    def test_summary_json_is_the_tracked_runs_artifact_when_it_can_be_read(self):
        out = self.ck / "isaac/brain/mine"
        out.mkdir(parents=True)
        (out / "summary.json").write_text("{}")
        p = self.run_wrapper("--output", "/checkpoints/isaac/brain/mine", "--overwrite")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        # the path track.py sees: track.sh mounts the NFS store at /checkpoints in its container
        self.assertIn("--artifact=/checkpoints/isaac/brain/mine/summary.json", self.read("track.args").splitlines())

    # -------------------------------------------------------- checkpoint
    def test_checkpoint_is_planned_before_it_is_served_and_served_before_it_is_run(self):
        port = str(free_port())
        p = self.run_wrapper("--policy", CKPT, "--port", port, "--embodiment", "Z1_SIM",
                             FAKE_TRACKING=payload(policy="z1-pick-checkpoint-20000"))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["frames", "plan", "serve", "run"])
        serve = self.read("serve.args").splitlines()
        self.assertEqual(serve, ["--policy", CKPT, "--port", port, "--embodiment", "Z1_SIM",
                                 "--name", "brainstack-groot-serve-brain", "--detach"])
        run = self.envs("run")
        self.assertEqual(run["Z1_BRAIN_POLICY"], CKPT)
        self.assertEqual(run["Z1_BRAIN_POLICY_LABEL"], "z1-pick-checkpoint-20000")
        self.assertEqual(run["Z1_BRAIN_OUTPUT"], "/checkpoints/isaac/brain/z1-pick-checkpoint-20000_id_seed0")
        self.assertEqual((run["Z1_BRAIN_POLICY_HOST"], run["Z1_BRAIN_POLICY_PORT"]), ("127.0.0.1", port))
        # only the run container shares the host's network: that is where the server's port is
        self.assertIn("--network host", self.read("run.args.1"))
        self.assertNotIn("--network", self.read("frames.args.1"))
        self.assertNotIn("--network", self.read("plan.args"))
        # the server is taken down afterwards, its log kept
        calls = self.read("docker.calls")
        self.assertIn("logs brainstack-groot-serve-brain", calls)
        self.assertTrue(calls.strip().endswith("rm -f brainstack-groot-serve-brain"))
        self.assertIn("z1-pick-checkpoint-20000", self.read("track.args"))

    def test_default_embodiment_and_checkpoint_preconditions(self):
        port = str(free_port())
        p = self.run_wrapper("--policy", CKPT, "--port", port)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("NEW_EMBODIMENT", self.read("serve.args").splitlines())
        shutil.rmtree(self.fake); self.fake.mkdir()
        p = self.run_wrapper("--policy", "/checkpoints/groot/finetune/nope/checkpoint-1", "--port", port)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("BLOCKED", p.stderr)
        self.assertEqual(self.order(), [], "nothing runs when the checkpoint is not there")
        p = self.run_wrapper("--policy", "relative/ckpt")
        self.assertEqual(p.returncode, 2)

    def test_port_in_use_is_a_precondition(self):
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen(1)
            p = self.run_wrapper("--policy", CKPT, "--port", str(busy.getsockname()[1]))
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("free", p.stdout + p.stderr)
        self.assertEqual(self.order(), [])

    # -------------------------------------------------------------- arms
    def test_flat_only_has_nothing_to_plan(self):
        p = self.run_wrapper("--arms", "flat", FAKE_TRACKING=payload(arms=("flat",)))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["run"])
        self.assertEqual(self.envs("run")["Z1_BRAIN_ARMS"], "flat")
        self.assertIn("flat=0.8000 subgoal=not-run", p.stdout)
        for phase in ("frames", "plan"):
            self.assertEqual(self.run_wrapper("--arms", "flat", "--phase", phase).returncode, 2)

    def test_phases_can_be_run_one_at_a_time(self):
        p = self.run_wrapper("--phase", "frames")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["frames"])
        self.assertIn("FRAMES_DONE", p.stdout)
        self.assertIsNone(self.read("track.args"))
        p = self.run_wrapper("--phase", "plan")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["frames", "plan"])
        self.assertIn("PLAN_DONE", p.stdout)
        p = self.run_wrapper("--phase", "run")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["frames", "plan", "run"])

    # ---------------------------------------------------------- failures
    def test_kit_segfault_is_retried_and_the_retry_may_overwrite(self):
        p = self.run_wrapper(rcs="139,0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["frames", "plan", "run", "run"])
        self.assertNotIn("Z1_BRAIN_OVERWRITE", self.envs("run", 1))
        self.assertEqual(self.envs("run", 2)["Z1_BRAIN_OVERWRITE"], "1")
        self.assertIn("SEGFAULTED", p.stderr)
        # the frames step retries the same way
        shutil.rmtree(self.fake); self.fake.mkdir()
        p = self.run_wrapper(FAKE_FRAMES_RCS="139,139,0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["frames", "frames", "frames", "plan", "run"])

    def test_only_exit_139_is_retried_and_the_limit_holds(self):
        p = self.run_wrapper(rcs="1,0")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.order().count("run"), 1)
        self.assertIsNone(self.read("track.args"))
        shutil.rmtree(self.fake); self.fake.mkdir()
        p = self.run_wrapper("--attempts", "2", rcs="139")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.order().count("run"), 2)

    def test_a_failed_step_stops_the_ones_after_it(self):
        p = self.run_wrapper(FAKE_FRAMES_RCS="1")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.order(), ["frames"])
        shutil.rmtree(self.fake); self.fake.mkdir()
        p = self.run_wrapper("--policy", CKPT, "--port", str(free_port()), FAKE_PLAN_RC="2")
        self.assertEqual(p.returncode, 2, "a missing reasoner is a precondition, passed through")
        self.assertEqual(self.order(), ["frames", "plan"], "no server is started for a run that cannot plan")
        shutil.rmtree(self.fake); self.fake.mkdir()
        p = self.run_wrapper("--policy", CKPT, "--port", str(free_port()), FAKE_SERVE_RC="1")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.order(), ["frames", "plan", "serve"])
        shutil.rmtree(self.fake); self.fake.mkdir()
        p = self.run_wrapper(rcs="2")
        self.assertEqual(p.returncode, 2, "BRAIN_FAIL preconditions (no plans, existing summary) pass through")

    def test_exit_zero_without_the_marker_is_a_failure(self):
        p = self.run_wrapper(FAKE_NO_MARKER="1")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.order(), ["frames"], "frames without BRAIN_FRAMES_OK did not happen")

    def test_a_run_missing_a_rate_is_not_logged(self):
        p = self.run_wrapper(FAKE_TRACKING=payload(subgoal=None))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("sim_pick_place_success_rate_subgoal", p.stderr)
        self.assertIsNone(self.read("track.args"))
        p = self.run_wrapper(FAKE_TRACKING="")
        self.assertEqual(p.returncode, 1)
        self.assertIsNone(self.read("track.args"))

    def test_harness_failures_and_start_mismatches_are_said_out_loud(self):
        p = self.run_wrapper(FAKE_TRACKING=payload(harness=1, mismatches=3, vram=None))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("2 episode(s) were HARNESS failures", p.stdout)
        self.assertIn("start_frame_mismatches=3", p.stderr)
        self.assertIn("peak VRAM not-measured", p.stdout)
        self.assertNotIn("vram_peak_gib", self.read("track.args"))

    def test_tracking_failure_does_not_fail_the_run(self):
        p = self.run_wrapper(FAKE_TRACK_RC="1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("tracking log failed", p.stderr)

    # ------------------------------------------------------------ replay
    def replay_dataset(self):
        meta = self.tmp / "datasets/lerobot/brainstack/z1_sim_pickplace_v0/meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text("{}")
        (meta / "brainstack_domain_randomization.jsonl").write_text("{}\n")
        return meta

    def test_replay_is_one_isaac_step_flat_arm_no_plan_no_server(self):
        self.replay_dataset()
        p = self.run_wrapper("--policy", REPLAY, FAKE_TRACKING=replay_payload())
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), ["run"], "nothing to plan, nothing to serve")
        self.assertIsNone(self.read("serve.args"))
        self.assertIsNone(self.read("plan.args"))
        envs = self.envs("run")
        self.assertEqual(envs["Z1_BRAIN_POLICY"], REPLAY)
        self.assertEqual(envs["Z1_BRAIN_POLICY_LABEL"], "replay-z1_sim_pickplace_v0")
        self.assertEqual((envs["Z1_BRAIN_ARMS"], envs["Z1_BRAIN_EPISODES"], envs["Z1_BRAIN_PHASE"]),
                         ("flat", "10", "run"))
        self.assertNotIn("Z1_BRAIN_PER_INSTRUCTION", envs)
        self.assertNotIn("Z1_BRAIN_POLICY_HOST", envs)
        self.assertEqual(envs["Z1_BRAIN_OUTPUT"], "/checkpoints/isaac/brain/replay-z1_sim_pickplace_v0_id_seed0")
        args = self.read("run.args.1")
        self.assertIn(f"{self.tmp}/datasets:/data", args, "the dataset is read through the harvest's mount")
        self.assertNotIn("--network", args)
        self.assertIn("--gpus all", args)
        track = self.read("track.args").splitlines()
        self.assertEqual(track[:7], ["log", "--run-name", "isaac-brain-replay-z1_sim_pickplace_v0-id", "--phase", "5",
                                     "--status", "pass"])
        for arg in ("--metric=sim_pick_place_success_rate_flat=0.3", "--metric=replay_tracking_error_max_rad=0.412345",
                    "--metric=replay_tracking_error_mean_rad=0.031",
                    "--metric=replay_tracking_error_max_rad_joint2=0.412345",
                    "--metric=replay_tracking_error_mean_rad_jointGripper=0.002",
                    "--tag=policy_kind=replay", "--tag=policy=replay-z1_sim_pickplace_v0"):
            self.assertIn(arg, track)
        self.assertIn("replay result:", p.stdout)
        self.assertIn("max 0.412345 rad, mean 0.031 rad", p.stdout)
        self.assertIn("BRAIN_OK: replay of /data/lerobot/brainstack/z1_sim_pickplace_v0 — success 0.3000", p.stdout)
        self.assertIn("episodes=10", p.stdout)
        # --episodes and the other knobs still reach the container
        shutil.rmtree(self.fake); self.fake.mkdir()
        p = self.run_wrapper("--policy", REPLAY + "/", "--episodes", "12", "--n-action-steps", "16", "--arms", "flat",
                             "--no-video", FAKE_TRACKING=replay_payload())
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        envs = self.envs("run")
        self.assertEqual((envs["Z1_BRAIN_EPISODES"], envs["Z1_BRAIN_N_ACTION_STEPS"], envs["Z1_BRAIN_VIDEO"]),
                         ("12", "16", "0"))
        self.assertEqual(envs["Z1_BRAIN_POLICY_LABEL"], "replay-z1_sim_pickplace_v0")

    def test_replay_refuses_what_does_not_apply_and_needs_its_dataset(self):
        meta = self.replay_dataset()
        for args in (["--arms", "flat,subgoal"], ["--arms", "subgoal"], ["--per-instruction", "5"],
                     ["--phase", "frames"], ["--phase", "plan"]):
            p = self.run_wrapper("--policy", REPLAY, *args, FAKE_TRACKING=replay_payload())
            self.assertEqual(p.returncode, 2, args)
            self.assertEqual(self.order(), [], args)
        for policy in ("replay:", "replay:lerobot/z1", "replay:/checkpoints/elsewhere"):
            p = self.run_wrapper("--policy", policy, FAKE_TRACKING=replay_payload())
            self.assertEqual(p.returncode, 2, policy)
            self.assertIn("/data", p.stderr)
            self.assertEqual(self.order(), [], policy)
        (meta / "brainstack_domain_randomization.jsonl").unlink()
        p = self.run_wrapper("--policy", REPLAY, FAKE_TRACKING=replay_payload())
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("MISSING  replay dataset /data/lerobot/brainstack/z1_sim_pickplace_v0", p.stdout)
        self.assertEqual(self.order(), [])
        # the reasoner weights and the groot image are not this run's preconditions
        (meta / "brainstack_domain_randomization.jsonl").write_text("{}\n")
        (self.ck / "models/cosmos-reason2-2b/config.json").unlink()
        p = self.run_wrapper("--policy", REPLAY, FAKE_TRACKING=replay_payload(),
                             FAKE_MISSING="brainstack-groot:latest")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_a_replay_without_its_tracking_error_is_not_logged(self):
        self.replay_dataset()
        p = self.run_wrapper("--policy", REPLAY, FAKE_TRACKING=replay_payload(track=False))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("replay_tracking_error_max_rad", p.stderr)
        self.assertIsNone(self.read("track.args"))

    def test_replay_dry_run_replays_a_fake_harvest_on_the_host(self):
        p = self.run_wrapper("--policy", REPLAY, "--episodes", "1", "--no-video", "--dry-run",
                             FAKE_MISSING="brainstack-isaac:latest")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), [])
        self.assertIn("dry run: fake harvest of", p.stdout)
        self.assertIn("replay tracking error vs recorded observation.state", p.stdout)
        self.assertIn("BRAIN_DRY_RUN_OK: fakes only", p.stdout)
        self.assertIn("1. run:", p.stdout)
        self.assertIn("2. tracking:", p.stdout)
        self.assertIn("--metric=replay_tracking_error_max_rad=...", p.stdout)
        for absent in ("frames:", "plan:", "serve:"):
            self.assertNotIn(absent, p.stdout.split("commands a real run issues")[1])
        self.assertIn("MISSING  replay dataset", p.stdout, "the dry run says the dataset is not there, and goes on")
        self.assertIn(f'ARGS="--policy {REPLAY} --episodes 1 --split id"', p.stdout)
        self.assertIn("DRY_RUN_OK", p.stdout)

    # ------------------------------------------------------ preconditions
    def test_bad_arguments_are_rejected_before_anything_runs(self):
        for args in (["--split", "ood"], ["--arms", "both"], ["--episodes", "0"], ["--seed", "-1"],
                     ["--phase", "serve"], ["--port", "99999"], ["--output", "/tmp/elsewhere"],
                     ["--bogus"], ["--policy", ""]):
            p = self.run_wrapper(*args)
            self.assertEqual(p.returncode, 2, args)
            self.assertEqual(self.order(), [], args)

    def test_missing_image_weights_or_an_existing_result_block_the_run(self):
        p = self.run_wrapper(FAKE_MISSING="brainstack-isaac:latest")
        self.assertEqual(p.returncode, 2)
        self.assertIn("make isaac.build", p.stdout)
        (self.ck / "models/cosmos-reason2-2b/config.json").unlink()
        p = self.run_wrapper()
        self.assertEqual(p.returncode, 2)
        self.assertIn("cosmos-reason2-2b", p.stdout)
        # ... but a flat-only run does not need the reasoner
        p = self.run_wrapper("--arms", "flat", FAKE_TRACKING=payload(arms=("flat",)))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (self.ck / "models/cosmos-reason2-2b/config.json").write_text("{}")
        out = self.ck / "isaac/brain/expert_id_seed0"
        out.mkdir(parents=True)
        (out / "summary.json").write_text("{}")
        shutil.rmtree(self.fake); self.fake.mkdir()
        p = self.run_wrapper()
        self.assertEqual(p.returncode, 2)
        self.assertIn("--overwrite", p.stdout)
        self.assertEqual(self.order(), [])
        p = self.run_wrapper("--overwrite")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    # ------------------------------------------------------------ dry run
    def test_dry_run_runs_the_fakes_on_the_host_and_no_container(self):
        port = str(free_port())
        p = self.run_wrapper("--policy", CKPT, "--port", port, "--episodes", "1", "--dry-run",
                             FAKE_MISSING="brainstack-isaac:latest brainstack-groot:latest")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.order(), [], "a dry run starts no Isaac, planner or server container")
        self.assertIsNone(self.read("track.args"))
        # the real fake pipeline ran (host python): scene, planner and policy all fakes
        self.assertIn("BRAIN_DRY_RUN_OK: fakes only", p.stdout)
        self.assertIn("dry run: fakes only, writing under", p.stdout)
        self.assertFalse((self.ck / "isaac").exists(), "and wrote nothing under the run directory")
        for step in ("1. frames:", "2. plan:", "3. serve:", "4. run:", "5. tracking:"):
            self.assertIn(step, p.stdout)
        self.assertIn("/opt/brainstack-reasoner/plan_frames.py", p.stdout)
        self.assertIn(f"scripts/groot_serve.sh --policy {CKPT} --port {port}", p.stdout)
        self.assertIn("preconditions not met (2)", p.stdout)
        self.assertIn("robolab-job start isaac-brain --gpu", p.stdout)
        self.assertIn(f'ARGS="--policy {CKPT} --episodes 1 --split id"', p.stdout)
        self.assertIn("DRY_RUN_OK", p.stdout)

    def test_dry_run_prefers_the_image_copy_and_rejects_a_bad_config(self):
        p = self.run_wrapper("--dry-run")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        dry = self.read("dry.args")
        self.assertIn("/opt/brainstack/brain_loop.py --dry-run", dry)
        self.assertIn("/opt/brainstack-reasoner:ro", dry)
        self.assertNotIn("--gpus", dry)
        self.assertIn("all preconditions met", p.stdout)
        self.assertIn("-e Z1_BRAIN_PER_INSTRUCTION=5", dry, "the dry run draws the default's episodes")
        self.assertIn('ARGS="--policy expert --per-instruction 5 --split id"', p.stdout)
        self.assertNotIn("serve:", p.stdout, "the expert stub has no serve step")
        p = self.run_wrapper("--frames", "0", "--dry-run", FAKE_MISSING="brainstack-isaac:latest")
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("Z1_BRAIN_FRAMES", p.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
