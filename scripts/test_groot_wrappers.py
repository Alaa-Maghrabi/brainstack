#!/usr/bin/env python3
"""Offline test of scripts/groot_train.sh and scripts/groot_eval.sh.

    python3 scripts/test_groot_wrappers.py

Fake docker/timeout shims on PATH, a recording scripts/track.sh, a fake
models/manifest.yaml; no GPU, no docker, no NFS, no tracking server. Pins the
tracked run names and metrics, the container argv, the fresh-artifact guard, the
run-keyed default eval output dir (and its refuse-overwrite / --overwrite /
--output behaviour) and — the one the task cares most about — that a missing
gated backbone is a BLOCKED exit 2 that prints the manifest's request_url rather
than anything that tries to download.
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "groot"))
import eval_libero  # noqa: E402  (host-importable: stdlib + groot_common only)
REQUEST_URL = "https://huggingface.co/nvidia/Cosmos-Reason2-2B?fake=manifest"

# Only the container run of our entry points does anything; `image inspect` and
# the GPU probe just succeed. The run records argv and fakes the artefacts under
# the host path the `-v <host>:/checkpoints` mount maps --output to.
FAKE_DOCKER = r"""#!/usr/bin/env bash
case " $* " in
    *" container inspect "*) exit "${FAKE_CONTAINER_EXISTS:-1}" ;;   # 1 = no such container
    *"/opt/brainstack/serve_policy.py"*)
        printf '%s\n' "$@" > "$FAKE_SERVE_ARGV"
        [[ "${FAKE_SERVE_RC:-0}" == 0 ]] || exit "$FAKE_SERVE_RC"
        case " $* " in *" -d "*) echo deadbeefcafe1234 ;; esac
        exit 0 ;;
    *"/opt/brainstack/finetune_libero.py"*|*"/opt/brainstack/finetune_z1.py"*|*"/opt/brainstack/eval_libero.py"*|*"/opt/brainstack/serve_check.py"*) ;;
    *) exit 0 ;;
esac
printf '%s\n' "$@" > "$FAKE_ARGV"
host_ckpt=""; out=""; steps=""
prev=""
for a in "$@"; do
    [[ "$prev" == -v && "$a" == *:/checkpoints ]] && host_ckpt="${a%:/checkpoints}"
    [[ "$prev" == --output ]] && out="$a"
    [[ "$prev" == --steps ]] && steps="$a"
    prev="$a"
done
host_out="$host_ckpt${out#/checkpoints}"
[[ "${FAKE_RC:-0}" == 0 ]] || exit "$FAKE_RC"
case " $* " in
    *" --check-data"*) echo CHECK_DATA_OK; exit 0 ;;
    *"finetune_libero.py"*)
        mkdir -p "$host_out/checkpoint-$steps"
        echo '{}' > "$host_out/checkpoint-$steps/config.json"
        cat > "$host_out/train_summary.json" <<EOF
{"train_steps": $steps, "train_loss_first": 0.388, "train_loss": 0.194, "wall_clock_s": 80.5,
 "vram": {"measured": ${FAKE_VRAM:-true}, "peak_allocated_gib": 18.21, "peak_reserved_gib": 19.0},
 "base_model": "/models/groot-n1.7-3b", "dataset": "lerobot/libero", "dataset_root": "/models/libero",
 "view": "/checkpoints/groot/datasets/libero-groot-view", "embodiment_value": "libero_sim",
 "batch_size": 8, "learning_rate": 0.0001, "optim": "adafactor", "checkpoint": "$out/checkpoint-$steps",
 "gr00t_commit": "9fbe86ad"}
EOF
        if [[ -n "${FAKE_STALE:-}" ]]; then touch -d '2020-01-01' "$host_out/train_summary.json"; fi ;;
    *"finetune_z1.py"*)
        mkdir -p "$host_out/checkpoint-$steps"
        echo '{}' > "$host_out/checkpoint-$steps/config.json"
        cat > "$host_out/train_summary.json" <<EOF
{"train_steps": $steps, "train_loss_first": 1.1, "train_loss": 0.05, "wall_clock_s": 70.0,
 "vram": {"measured": true, "peak_allocated_gib": 18.5, "peak_reserved_gib": 19.5},
 "base_model": "/models/groot-n1.7-3b", "dataset": "brainstack/z1_sim_pickplace_v0",
 "dataset_root": "/data/lerobot/brainstack/z1_sim_pickplace_v0", "recipe": "z1",
 "view": "/checkpoints/groot/datasets/z1-pickplace-groot-view", "embodiment_value": "new_embodiment",
 "batch_size": 8, "learning_rate": 0.0001, "optim": "adafactor", "checkpoint": "$out/checkpoint-$steps",
 "seed": 42, "action_horizon": 16, "gripper_action_remap": null,
 "action_representation": {"arm": "relative to state.arm", "gripper": "absolute"},
 "losses": [[10, 1.1], [20, 0.9], [30, 0.7], [40, 0.5], [50, 0.4], [60, 0.3], [70, 0.2], [80, 0.1], [90, 0.07], [100, 0.05]],
 "gr00t_commit": "9fbe86ad"}
EOF
        ;;
    *"eval_libero.py"*)
        mkdir -p "$host_out"
        if [[ -n "${FAKE_JSON:-}" ]]; then cp "$FAKE_JSON" "$host_out/eval_info.json"; exit "${FAKE_JSON_RC:-0}"; fi
        cat > "$host_out/eval_info.json" <<EOF
{"per_task": [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
 "overall": {"pc_success": 40.0, "n_episodes": 50, "n_tasks": 10, "eval_s": 612.3},
 "vram": {"measured": true, "peak_allocated_gib": 7.5, "peak_reserved_gib": 8.0},
 "policy": "/checkpoints/groot/finetune/x/checkpoint-200", "task_suite": "libero_spatial",
 "embodiment_value": "libero_sim", "episodes_per_task": 5, "n_action_steps": 8,
 "max_episode_steps": 300, "mujoco_gl": "${MUJOCO_GL_SEEN:-egl}", "gr00t_commit": "9fbe86ad"}
EOF
        ;;
    *"serve_check.py"*)
        mkdir -p "$(dirname "$host_out")"
        if [[ -n "${FAKE_JSON:-}" ]]; then cp "$FAKE_JSON" "$host_out"; exit "${FAKE_JSON_RC:-0}"; fi
        cat > "$host_out" <<EOF
{"chunk_shape": [1, 16, 7], "action_horizon": ${FAKE_HORIZON:-16}, "action_keys": ["x","y","z","roll","pitch","yaw","gripper"],
 "latency_ms": 143.2, "latency_ms_min": 120.0, "latency_ms_max": 180.5, "server_latency_ms": 121.0,
 "load_seconds": 68.4, "requests": 5, "warmup": 1, "ready_wait_s": 71.2,
 "vram": {"measured": ${FAKE_VRAM:-true}, "peak_allocated_gib": 6.1, "peak_reserved_gib": 6.3},
 "policy": "/checkpoints/groot/finetune/x/checkpoint-200", "embodiment_value": "libero_sim",
 "embodiment_tag": "LIBERO_PANDA", "transport": "zmq-req-rep/msgpack-numpy", "gr00t_commit": "9fbe86ad",
 "gt_action_mae": 0.1234, "gt_steps_compared": 16, "observation": {"episode": 0, "frame": 0, "task": "t"}}
EOF
        if [[ -n "${FAKE_STALE:-}" ]]; then touch -d '2020-01-01' "$host_out"; fi
        echo SERVE_CHECK_OK ;;
esac
exit 0
"""
FAKE_TIMEOUT = '#!/usr/bin/env bash\nshift\nexec "$@"\n'
FAKE_TRACK = '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_TRACK"\n'
FAKE_MANIFEST = f"""models:
  - name: groot-n1.7-3b
    repo: nvidia/GR00T-N1.7-3B
    request_url: https://example.invalid/wrong-entry
  - name: cosmos-reason2-2b
    repo: nvidia/Cosmos-Reason2-2B
    gated: true
    request_url: {REQUEST_URL}
    license:
      id: other
"""


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="groot_wrappers_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        scripts = self.tmp / "scripts"
        scripts.mkdir()
        for s in ("groot_train.sh", "groot_eval.sh", "groot_serve.sh", "groot_serve_check.sh"):
            shutil.copy(HERE / s, scripts / s)
        _exe(scripts / "track.sh", FAKE_TRACK)
        # the wrappers read a summary's edge block through groot/edge_recorder.py (stdlib)
        (self.tmp / "groot").mkdir()
        shutil.copy(HERE.parent / "groot" / "edge_recorder.py", self.tmp / "groot" / "edge_recorder.py")
        (self.tmp / "models").mkdir()
        (self.tmp / "models" / "manifest.yaml").write_text(FAKE_MANIFEST)
        shim = self.tmp / "shim"
        shim.mkdir()
        _exe(shim / "docker", FAKE_DOCKER)
        _exe(shim / "timeout", FAKE_TIMEOUT)
        self.ck = self.tmp / "checkpoints"
        for d in ("models/libero/meta", "models/libero-assets", "models/groot-n1.7-3b", "models/cosmos-reason2-2b"):
            (self.ck / d).mkdir(parents=True)
        (self.ck / "models/libero/meta/info.json").write_text("{}")
        (self.ck / "models/groot-n1.7-3b/config.json").write_text("{}")
        (self.ck / "models/cosmos-reason2-2b/config.json").write_text("{}")
        self.ds = self.tmp / "datasets"
        (self.ds / "lerobot/brainstack/z1_sim_pickplace_v0/meta").mkdir(parents=True)
        (self.ds / "lerobot/brainstack/z1_sim_pickplace_v0/meta/info.json").write_text("{}")
        self.argv_file = self.tmp / "argv.txt"
        self.serve_argv_file = self.tmp / "serve_argv.txt"
        self.track_file = self.tmp / "track.txt"
        self.env = {
            **os.environ,
            "PATH": f"{shim}:{os.environ['PATH']}",
            "NAS_CHECKPOINTS": str(self.ck),
            "NAS_DATASETS": str(self.ds),
            "FAKE_ARGV": str(self.argv_file),
            "FAKE_SERVE_ARGV": str(self.serve_argv_file),
            "FAKE_TRACK": str(self.track_file),
        }
        for k in ("FAKE_RC", "FAKE_STALE", "FAKE_VRAM", "FAKE_SERVE_RC", "FAKE_CONTAINER_EXISTS", "FAKE_HORIZON",
                  "FAKE_JSON", "FAKE_JSON_RC", "BRAINSTACK_EDGE_BUDGET", "GROOT_SERVE_BIND", "GROOT_SERVE_EDGE_RECORD",
                  "GROOT_EVAL_HOST", "GROOT_EVAL_PORT", "GROOT_SERVE_CHECK_HOST",
                  "GROOT_TRAIN_RECIPE", "GROOT_TRAIN_OUTPUT", "GROOT_TRAIN_RUN_NAME", "GROOT_Z1_DATASET", "GROOT_Z1_VIEW"):
            self.env.pop(k, None)

    def run_script(self, name, *args, **env):
        return subprocess.run(
            ["bash", str(self.tmp / "scripts" / name), *args],
            cwd=self.tmp, env={**self.env, **env}, capture_output=True, text=True, timeout=120,
        )

    def argv(self):
        return self.argv_file.read_text().splitlines()

    def serve_argv(self):
        return self.serve_argv_file.read_text().splitlines()

    def track(self):
        return self.track_file.read_text().splitlines() if self.track_file.exists() else []

    def flag(self, argv, name):
        return argv[argv.index(name) + 1]


class DefaultOutputDirTest(unittest.TestCase):
    """eval_libero.default_output_dir — pure, no GPU/docker."""

    def test_same_checkpoint_name_from_two_runs_lands_in_different_dirs(self):
        a = eval_libero.default_output_dir(
            "/checkpoints/groot/finetune/groot-n1.7-libero/checkpoint-200", "/checkpoints/groot/eval")
        b = eval_libero.default_output_dir(
            "/checkpoints/groot/finetune/_verify_t_307a3025/checkpoint-200", "/checkpoints/groot/eval")
        self.assertEqual(a, "/checkpoints/groot/eval/groot-n1.7-libero/checkpoint-200")
        self.assertEqual(b, "/checkpoints/groot/eval/_verify_t_307a3025/checkpoint-200")
        self.assertNotEqual(a, b)

    def test_trailing_slash_is_ignored(self):
        self.assertEqual(
            eval_libero.default_output_dir("/checkpoints/groot/finetune/x/checkpoint-200/",
                                           "/checkpoints/groot/eval"),
            "/checkpoints/groot/eval/x/checkpoint-200")

    def test_bare_checkpoint_name_falls_back_to_name_only(self):
        self.assertEqual(
            eval_libero.default_output_dir("checkpoint-200", "/checkpoints/groot/eval"),
            "/checkpoints/groot/eval/checkpoint-200")

    def test_run_root_as_policy_keys_by_run_name(self):
        self.assertEqual(
            eval_libero.default_output_dir("/checkpoints/groot/finetune/run-a", "/checkpoints/groot/eval"),
            "/checkpoints/groot/eval/finetune/run-a")

    def test_default_root_comes_from_the_env_or_the_builtin(self):
        self.assertEqual(
            eval_libero.default_output_dir("/a/b/ckpt-1"),
            os.path.join(eval_libero.DEFAULT_OUTPUT_ROOT, "b", "ckpt-1"))


class TrainTest(_Base):
    def test_default_is_the_200_step_proof_and_logs_measured_metrics(self):
        r = self.run_script("groot_train.sh")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertIn("/opt/brainstack/finetune_libero.py", argv)
        self.assertEqual(self.flag(argv, "--steps"), "200")
        self.assertEqual(self.flag(argv, "--batch-size"), "8")
        self.assertEqual(self.flag(argv, "--output"), "/checkpoints/groot/finetune/groot-n1.7-libero")
        self.assertEqual(self.flag(argv, "--dataset"), "/models/libero")
        self.assertIn("--require-device", argv)
        self.assertIn("--gpus", argv)
        self.assertIn("HF_HUB_OFFLINE=1", argv)
        self.assertIn("WANDB_MODE=disabled", argv)
        self.assertIn("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", argv)
        self.assertIn(f"GROOT_BACKBONE_REQUEST_URL={REQUEST_URL}", argv)
        self.assertIn(f"{self.ck}/models:/models:ro", argv)
        t = self.track()
        self.assertEqual(self.flag(t, "--run-name"), "groot-n1.7-libero-finetune")
        self.assertEqual(self.flag(t, "--phase"), "4")
        for m in ("--metric=train_steps=200", "--metric=train_loss=0.194", "--metric=train_loss_first=0.388",
                  "--metric=vram_peak_gib=18.21", "--metric=wall_clock_s=80.5", "--param=finetuned=true",
                  "--param=embodiment=libero_sim", "--param=dataset=lerobot/libero", "--param=optim=adafactor",
                  "--param=checkpoint=/checkpoints/groot/finetune/groot-n1.7-libero/checkpoint-200"):
            self.assertIn(m, t, t)
        self.assertIn("TRAIN_OK", r.stdout)
        self.assertIn("make groot.eval ARGS=\"--policy /checkpoints/groot/finetune/groot-n1.7-libero/checkpoint-200",
                      r.stdout)

    def test_steps_and_output_and_passthrough(self):
        r = self.run_script("groot_train.sh", "--steps", "20000", "--output", "/checkpoints/groot/finetune/long",
                            "--batch-size", "16", "--save-steps", "5000", "--save-optimizer", "--lr", "5e-5",
                            "--optim", "adamw_torch", "--no-tune-diffusion", "--grad-checkpointing")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertEqual(self.flag(argv, "--steps"), "20000")
        self.assertEqual(self.flag(argv, "--batch-size"), "16")
        self.assertEqual(self.flag(argv, "--save-steps"), "5000")
        self.assertEqual(self.flag(argv, "--lr"), "5e-5")
        self.assertEqual(self.flag(argv, "--optim"), "adamw_torch")
        self.assertIn("--save-optimizer", argv)
        self.assertIn("--no-tune-diffusion", argv)
        self.assertIn("--grad-checkpointing", argv)
        self.assertIn("--metric=train_steps=20000", self.track())

    def test_refuses_existing_output(self):
        (self.ck / "groot/finetune/groot-n1.7-libero").mkdir(parents=True)
        (self.ck / "groot/finetune/groot-n1.7-libero/old.txt").write_text("x")
        r = self.run_script("groot_train.sh")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("already exists", r.stderr)
        self.assertFalse(self.argv_file.exists())

    def test_missing_backbone_is_blocked_with_the_manifest_request_url(self):
        shutil.rmtree(self.ck / "models/cosmos-reason2-2b")
        r = self.run_script("groot_train.sh")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("BLOCKED", r.stderr)
        self.assertIn(f"request_url: {REQUEST_URL}", r.stderr)
        self.assertIn("cosmos-reason2-2b", r.stderr)
        self.assertNotIn("wrong-entry", r.stderr)
        self.assertFalse(self.argv_file.exists(), "nothing may run without the backbone")
        self.assertEqual(self.track(), [])

    def test_container_failure_logs_nothing(self):
        r = self.run_script("groot_train.sh", FAKE_RC="1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAILED", r.stderr)
        self.assertEqual(self.track(), [])

    def test_container_precondition_exit_propagates_as_2(self):
        r = self.run_script("groot_train.sh", FAKE_RC="2")
        self.assertEqual(r.returncode, 2)
        self.assertIn("BLOCKED/precondition", r.stderr)
        self.assertEqual(self.track(), [])

    def test_stale_summary_is_not_logged(self):
        r = self.run_script("groot_train.sh", FAKE_STALE="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("do not match this run", r.stderr)
        self.assertEqual(self.track(), [])

    def test_unmeasured_vram_is_not_logged(self):
        r = self.run_script("groot_train.sh", FAKE_VRAM="false")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.track(), [])

    def test_check_data_only_runs_the_probe(self):
        r = self.run_script("groot_train.sh", "--check-data")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--check-data", self.argv())
        self.assertEqual(self.track(), [])
        self.assertIn("CHECK_DATA_OK", r.stdout)

    def test_rejects_bad_steps(self):
        r = self.run_script("groot_train.sh", "--steps", "0")
        self.assertEqual(r.returncode, 2)

    LONG = "/checkpoints/groot/finetune/long"

    def _long_run_dir(self, *ckpts):
        d = self.ck / "groot/finetune/long"
        d.mkdir(parents=True, exist_ok=True)
        for n in ckpts:
            (d / f"checkpoint-{n}").mkdir()
        return d

    def test_resume_lifts_the_refusal_picks_the_latest_and_implies_save_optimizer(self):
        self._long_run_dir(5000, 10000)
        r = self.run_script("groot_train.sh", "--steps", "20000", "--save-steps", "5000",
                            "--output", self.LONG, "--resume")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertIn("--resume", argv)
        self.assertEqual(argv.count("--save-optimizer"), 1)
        self.assertEqual(self.flag(argv, "--output"), self.LONG)
        self.assertEqual(self.flag(argv, "--steps"), "20000")
        self.assertIn(f"resume:   {self.LONG}/checkpoint-10000 (latest)", r.stdout)
        t = self.track()
        self.assertIn("--metric=train_steps=20000", t)
        self.assertIn("--metric=resume_segments=1", t)
        self.assertTrue(any(m.startswith("--metric=wall_clock_all_segments_s=") for m in t), t)

    def test_resume_from_explicit_checkpoint(self):
        self._long_run_dir(5000)
        r = self.run_script("groot_train.sh", "--steps", "20000", "--output", self.LONG,
                            "--save-optimizer", "--resume-from", f"{self.LONG}/checkpoint-5000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertEqual(self.flag(argv, "--resume"), f"{self.LONG}/checkpoint-5000")
        self.assertEqual(argv.count("--save-optimizer"), 1)

    def test_resume_needs_a_checkpoint(self):
        self._long_run_dir()
        r = self.run_script("groot_train.sh", "--steps", "20000", "--output", self.LONG, "--resume")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("no checkpoint-N", r.stderr)
        self.assertFalse(self.argv_file.exists())
        r = self.run_script("groot_train.sh", "--output", self.LONG, "--resume-from", f"{self.LONG}/checkpoint-9")
        self.assertEqual(r.returncode, 2)
        self.assertIn("not a directory", r.stderr)

    def test_segments_accumulate_across_a_crash_and_its_resume(self):
        d = self._long_run_dir()  # empty run dir: the fresh start is allowed
        r = self.run_script("groot_train.sh", "--steps", "20000", "--output", self.LONG, "--save-optimizer",
                            FAKE_RC="1")
        self.assertEqual(r.returncode, 1)
        segs = (d / "train_segments.jsonl").read_text().splitlines()
        self.assertEqual(len(segs), 1)
        self.assertEqual(json.loads(segs[0])["rc"], 1)
        (d / "checkpoint-5000").mkdir()
        r = self.run_script("groot_train.sh", "--steps", "20000", "--output", self.LONG, "--resume")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        segs = [json.loads(s) for s in (d / "train_segments.jsonl").read_text().splitlines()]
        self.assertEqual([s["rc"] for s in segs], [1, 0])
        self.assertEqual(segs[1]["resume"], "latest")
        t = self.track()
        self.assertIn("--metric=resume_segments=2", t)
        total = sum(s["wall_s"] for s in segs)
        self.assertIn(f"--metric=wall_clock_all_segments_s={total}", t)
        self.assertIn("--param=resumed_from=none", t)  # the fake summary carries no resumed_from


class Z1TrainTest(_Base):
    """scripts/groot_train.sh --recipe z1 (`make groot.finetune_z1`) — same wrapper, the Z1 embodiment."""

    Z1_DATASET = "/data/lerobot/brainstack/z1_sim_pickplace_v0"
    Z1_OUTPUT = "/checkpoints/groot/finetune/groot-n1.7-z1-pickplace"

    def test_z1_recipe_runs_finetune_z1_on_the_datasets_share_and_tracks_it(self):
        r = self.run_script("groot_train.sh", "--recipe", "z1", "--steps", "100", "--seed", "7")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertIn("/opt/brainstack/finetune_z1.py", argv)
        self.assertNotIn("/opt/brainstack/finetune_libero.py", argv)
        self.assertEqual(self.flag(argv, "--dataset"), self.Z1_DATASET)
        self.assertEqual(self.flag(argv, "--view"), "/checkpoints/groot/datasets/z1-pickplace-groot-view")
        self.assertEqual(self.flag(argv, "--output"), self.Z1_OUTPUT)
        self.assertEqual(self.flag(argv, "--seed"), "7")
        self.assertIn(f"{self.ds}:/data:ro", argv)  # the harvest is on the datasets share, read-only
        self.assertIn(f"{self.ck}:/checkpoints", argv)
        self.assertIn("--gpus", argv)
        t = self.track()
        self.assertEqual(self.flag(t, "--run-name"), "groot-n1.7-z1-pickplace-finetune")
        self.assertEqual(self.flag(t, "--phase"), "4")
        for m in ("--metric=train_steps=100", "--metric=train_loss=0.05", "--metric=train_loss_first=1.1",
                  "--metric=vram_peak_gib=18.5", "--param=embodiment=new_embodiment",
                  "--param=dataset=brainstack/z1_sim_pickplace_v0", f"--param=dataset_root={self.Z1_DATASET}",
                  "--param=seed=42", "--param=action_horizon=16", "--param=recipe=z1",
                  "--param=action_representation=arm:relative to state.arm,gripper:absolute",
                  "--metric=train_loss_at_10pct=0.9", "--metric=train_loss_at_50pct=0.3",
                  "--metric=train_loss_at_75pct=0.1", "--param=loss_points=10",
                  f"--artifact={self.Z1_OUTPUT}/train_summary.json",
                  f"--param=checkpoint={self.Z1_OUTPUT}/checkpoint-100"):
            self.assertIn(m, t, t)
        self.assertFalse([x for x in t if "gripper_action_remap" in x], t)  # that is LIBERO's
        self.assertIn(f'make groot.serve ARGS="--policy {self.Z1_OUTPUT}/checkpoint-100 --embodiment NEW_EMBODIMENT"',
                      r.stdout)
        self.assertNotIn("make groot.eval", r.stdout)  # the LIBERO eval cannot score a Z1 policy
        self.assertIn("TRAIN_OK", r.stdout)

    def test_libero_run_does_not_mount_the_datasets_share(self):
        r = self.run_script("groot_train.sh")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse([a for a in self.argv() if a.endswith(":/data:ro")])

    def test_z1_missing_dataset_is_a_precondition_naming_the_harvest(self):
        shutil.rmtree(self.ds / "lerobot")
        r = self.run_script("groot_train.sh", "--recipe", "z1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("isaac.harvest", r.stderr)
        self.assertFalse(self.argv_file.exists())

    def test_z1_check_data_and_resume_use_the_same_entry_point(self):
        r = self.run_script("groot_train.sh", "--recipe", "z1", "--check-data")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("/opt/brainstack/finetune_z1.py", self.argv())
        self.assertIn("--check-data", self.argv())
        self.assertEqual(self.track(), [])
        host_out = self.ck / "groot/finetune/groot-n1.7-z1-pickplace"
        (host_out / "checkpoint-50").mkdir(parents=True)
        r = self.run_script("groot_train.sh", "--recipe", "z1", "--steps", "100", "--resume")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertIn("/opt/brainstack/finetune_z1.py", argv)
        self.assertIn("--resume", argv)
        self.assertIn("--save-optimizer", argv)

    def test_unknown_recipe_is_rejected(self):
        r = self.run_script("groot_train.sh", "--recipe", "g1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("libero or z1", r.stderr)

    def test_dataset_and_run_name_overrides(self):
        other = self.ds / "lerobot/brainstack/other/meta"
        other.mkdir(parents=True)
        (other / "info.json").write_text("{}")
        r = self.run_script("groot_train.sh", "--recipe", "z1", "--dataset", "/data/lerobot/brainstack/other",
                            "--output", "/checkpoints/groot/finetune/z1-b", "--run-name", "z1-b",
                            "--episode-sampling-rate", "0.5")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertEqual(self.flag(argv, "--dataset"), "/data/lerobot/brainstack/other")
        self.assertEqual(self.flag(argv, "--episode-sampling-rate"), "0.5")
        self.assertEqual(self.flag(self.track(), "--run-name"), "z1-b")


class EvalTest(_Base):
    POLICY = "/checkpoints/groot/finetune/x/checkpoint-200"

    def setUp(self):
        super().setUp()
        (self.ck / "groot/finetune/x/checkpoint-200").mkdir(parents=True)
        (self.ck / "groot/finetune/x/checkpoint-200/config.json").write_text("{}")

    def test_requires_policy(self):
        r = self.run_script("groot_eval.sh")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--policy", r.stderr)

    def test_default_suite_and_metrics_as_fraction(self):
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertIn("/opt/brainstack/eval_libero.py", argv)
        self.assertEqual(self.flag(argv, "--task-suite"), "libero_spatial")
        self.assertEqual(self.flag(argv, "--episodes"), "5")
        self.assertEqual(self.flag(argv, "--output"), "/checkpoints/groot/eval/x/checkpoint-200")
        self.assertIn("MUJOCO_GL=egl", argv)
        self.assertNotIn("PYOPENGL_PLATFORM=osmesa", argv)
        self.assertIn("HF_HUB_OFFLINE=1", argv)
        t = self.track()
        self.assertEqual(self.flag(t, "--run-name"), "groot-n1.7-libero-eval")
        for m in ("--metric=libero_success_rate=0.4000", "--metric=episodes=50", "--metric=tasks=10",
                  "--metric=vram_peak_gib=7.5", "--param=env=libero/libero_spatial", "--param=closed_loop=true",
                  "--param=finetuned=true", "--param=n_action_steps=8", "--param=embodiment=libero_sim"):
            self.assertIn(m, t, t)
        self.assertIn("EVAL_OK", r.stdout)
        self.assertIn("libero_success_rate=0.4000 over 50 episodes", r.stdout)

    def test_default_output_keyed_by_run_dir(self):
        (self.ck / "groot/finetune/y/checkpoint-200").mkdir(parents=True)
        (self.ck / "groot/finetune/y/checkpoint-200/config.json").write_text("{}")
        r = self.run_script("groot_eval.sh", "--policy", "/checkpoints/groot/finetune/y/checkpoint-200")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.flag(self.argv(), "--output"), "/checkpoints/groot/eval/y/checkpoint-200")

    def test_refuses_existing_default_output(self):
        out = self.ck / "groot/eval/x/checkpoint-200"
        out.mkdir(parents=True)
        (out / "eval_info.json").write_text("{}")
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("already contains eval_info.json", r.stderr)
        self.assertIn("--overwrite", r.stderr)
        self.assertFalse(self.argv_file.exists())
        self.assertEqual(self.track(), [])

    def test_overwrite_allows_existing_default_output(self):
        out = self.ck / "groot/eval/x/checkpoint-200"
        out.mkdir(parents=True)
        (out / "eval_info.json").write_text("{}")
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY, "--overwrite")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("EVAL_OK", r.stdout)
        self.assertTrue((out / "eval_info.json").exists())

    def test_explicit_output_bypasses_refusal(self):
        (self.ck / "groot/eval/x/checkpoint-200").mkdir(parents=True)
        (self.ck / "groot/eval/x/checkpoint-200/eval_info.json").write_text("{}")
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY,
                            "--output", "/checkpoints/groot/eval/elsewhere")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.flag(self.argv(), "--output"), "/checkpoints/groot/eval/elsewhere")
        self.assertTrue((self.ck / "groot/eval/elsewhere/eval_info.json").exists())
        self.assertIn("EVAL_OK", r.stdout)

    def test_bare_checkpoint_name_defaults_to_name_only(self):
        (self.tmp / "checkpoint-200").mkdir()
        (self.tmp / "checkpoint-200/config.json").write_text("{}")
        r = self.run_script("groot_eval.sh", "--policy", "checkpoint-200")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.flag(self.argv(), "--output"), "/checkpoints/groot/eval/checkpoint-200")

    def test_osmesa_and_passthrough(self):
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY, "--mujoco-gl", "osmesa",
                            "--n-envs", "2", "--max-episode-steps", "220", "--episodes", "2", "--seed", "3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertIn("MUJOCO_GL=osmesa", argv)
        self.assertIn("PYOPENGL_PLATFORM=osmesa", argv)
        self.assertEqual(self.flag(argv, "--n-envs"), "2")
        self.assertEqual(self.flag(argv, "--max-episode-steps"), "220")
        self.assertEqual(self.flag(argv, "--episodes"), "2")
        self.assertEqual(self.flag(argv, "--seed"), "3")

    def test_rejects_bad_gl(self):
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY, "--mujoco-gl", "glfw")
        self.assertEqual(r.returncode, 2)

    def test_missing_policy_config(self):
        r = self.run_script("groot_eval.sh", "--policy", "/checkpoints/groot/finetune/nope")
        self.assertEqual(r.returncode, 2)
        self.assertIn("no config.json", r.stderr)

    def test_missing_assets(self):
        shutil.rmtree(self.ck / "models/libero-assets")
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY)
        self.assertEqual(r.returncode, 2)
        self.assertIn("libero-assets", r.stderr)

    def test_missing_backbone_is_blocked(self):
        shutil.rmtree(self.ck / "models/cosmos-reason2-2b")
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY)
        self.assertEqual(r.returncode, 2)
        self.assertIn(f"request_url: {REQUEST_URL}", r.stderr)
        self.assertFalse(self.argv_file.exists())

    def test_failure_logs_nothing(self):
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY, FAKE_RC="1")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.track(), [])


def _port_free(port: int) -> bool:
    import socket

    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


# A port no real server uses, so the wrapper's free-port check passes on any host.
TEST_PORT = "18604"


class ServeTest(_Base):
    """scripts/groot_serve.sh — the 8604 policy server wrapper (make groot.serve)."""

    POLICY = "/checkpoints/groot/finetune/x/checkpoint-200"

    def setUp(self):
        super().setUp()
        (self.ck / "groot/finetune/x/checkpoint-200").mkdir(parents=True)
        (self.ck / "groot/finetune/x/checkpoint-200/config.json").write_text("{}")

    def test_requires_policy(self):
        r = self.run_script("groot_serve.sh")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--policy", r.stderr)

    def test_foreground_publishes_loopback_only_and_binds_all_inside(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.serve_argv()
        self.assertIn("/opt/brainstack/serve_policy.py", argv)
        self.assertIn(f"127.0.0.1:{TEST_PORT}:8604", argv)       # host side: loopback only
        self.assertEqual(self.flag(argv, "--bind"), "0.0.0.0")  # container side: its own namespace
        self.assertIn("--allow-any-interface", argv)             # ... which serve_policy.py refuses otherwise
        self.assertNotIn("--edge-budget", argv)
        self.assertEqual(self.flag(argv, "--port"), "8604")
        self.assertEqual(self.flag(argv, "--policy"), self.POLICY)
        self.assertEqual(self.flag(argv, "--embodiment"), "LIBERO_PANDA")
        self.assertEqual(self.flag(argv, "--name"), "brainstack-groot-serve")
        self.assertIn("--gpus", argv)
        self.assertIn("--rm", argv)
        self.assertNotIn("-d", argv)
        self.assertIn("--require-device", argv)
        self.assertIn("HF_HUB_OFFLINE=1", argv)
        self.assertIn(f"GROOT_BACKBONE_REQUEST_URL={REQUEST_URL}", argv)
        self.assertIn(f"{self.ck}/models:/models:ro", argv)
        self.assertEqual(self.track(), [])  # serving logs no run; the check does

    def test_default_port_is_8604(self):
        if not _port_free(8604):
            self.skipTest("127.0.0.1:8604 is in use on this host (a real server?)")
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--detach")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("127.0.0.1:8604:8604", self.serve_argv())

    def test_detach_and_embodiment(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--detach",
                            "--embodiment", "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT", "--name", "my-serve")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.serve_argv()
        self.assertIn("-d", argv)
        self.assertNotIn("--rm", argv)
        self.assertEqual(self.flag(argv, "--name"), "my-serve")
        self.assertEqual(self.flag(argv, "--embodiment"), "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT")
        self.assertIn(f"SERVE_STARTED my-serve 127.0.0.1:{TEST_PORT}", r.stdout)

    def test_port_in_use_is_a_precondition(self):
        import socket

        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        self.addCleanup(s.close)
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", str(s.getsockname()[1]))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("already in use", r.stderr)
        self.assertFalse(self.serve_argv_file.exists())

    def test_stale_container_is_a_precondition(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, FAKE_CONTAINER_EXISTS="0")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("already exists", r.stderr)
        self.assertFalse(self.serve_argv_file.exists())

    def test_missing_backbone_is_blocked(self):
        shutil.rmtree(self.ck / "models/cosmos-reason2-2b")
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT)
        self.assertEqual(r.returncode, 2)
        self.assertIn("BLOCKED", r.stderr)
        self.assertIn(f"request_url: {REQUEST_URL}", r.stderr)
        self.assertFalse(self.serve_argv_file.exists())

    def test_missing_policy_config(self):
        r = self.run_script("groot_serve.sh", "--policy", "/checkpoints/groot/finetune/nope", "--port", TEST_PORT)
        self.assertEqual(r.returncode, 2)
        self.assertIn("no config.json", r.stderr)

    def test_rejects_bad_port(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", "70000")
        self.assertEqual(r.returncode, 2)

    def test_container_exit_codes_propagate(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, FAKE_SERVE_RC="2")
        self.assertEqual(r.returncode, 2)
        self.assertIn("BLOCKED/precondition", r.stderr)
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, FAKE_SERVE_RC="1")
        self.assertEqual(r.returncode, 1)


class ServeCheckTest(_Base):
    """scripts/groot_serve_check.sh — start, one real observation, assert, stop, track."""

    POLICY = "/checkpoints/groot/finetune/x/checkpoint-200"
    OUT = "/checkpoints/groot/serve_check/x/checkpoint-200/serve_check.json"

    def setUp(self):
        super().setUp()
        (self.ck / "groot/finetune/x/checkpoint-200").mkdir(parents=True)
        (self.ck / "groot/finetune/x/checkpoint-200/config.json").write_text("{}")

    def run_check(self, *args, **env):
        return self.run_script("groot_serve_check.sh", "--policy", self.POLICY, "--port", TEST_PORT, *args, **env)

    def test_requires_policy(self):
        r = self.run_script("groot_serve_check.sh")
        self.assertEqual(r.returncode, 2)

    def test_default_starts_detached_server_runs_host_network_client_and_tracks(self):
        r = self.run_check()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        sv = self.serve_argv()
        self.assertIn("-d", sv)
        self.assertEqual(self.flag(sv, "--name"), "brainstack-groot-serve-check")
        self.assertIn(f"127.0.0.1:{TEST_PORT}:8604", sv)
        self.assertIn("--gpus", sv)
        cl = self.argv()
        self.assertIn("/opt/brainstack/serve_check.py", cl)
        self.assertIn("--network", cl)
        self.assertEqual(self.flag(cl, "--network"), "host")
        self.assertNotIn("--gpus", cl)  # the client needs no GPU
        self.assertEqual(self.flag(cl, "--host"), "127.0.0.1")
        self.assertEqual(self.flag(cl, "--port"), TEST_PORT)
        self.assertEqual(self.flag(cl, "--output"), self.OUT)
        self.assertEqual(self.flag(cl, "--view"), "/checkpoints/groot/datasets/libero-groot-view")
        self.assertEqual(self.flag(cl, "--dataset"), "/models/libero")
        self.assertEqual(self.flag(cl, "--ready-timeout"), "900")
        self.assertTrue((self.ck / "groot/serve_check/x/checkpoint-200/serve_check.json").exists())
        t = self.track()
        self.assertEqual(self.flag(t, "--run-name"), "groot-n1.7-serve-check")
        self.assertEqual(self.flag(t, "--phase"), "4")
        for m in ("--metric=latency_ms=143.2", "--metric=server_latency_ms=121.0", "--metric=load_seconds=68.4",
                  "--metric=vram_peak_gib=6.1", "--metric=action_horizon=16", "--metric=requests=5",
                  "--metric=gt_action_mae=0.1234", "--param=chunk_shape=1x16x7", f"--param=port={TEST_PORT}",
                  "--param=embodiment=libero_sim", "--param=transport=zmq-req-rep/msgpack-numpy",
                  f"--param=policy={self.POLICY}", "--param=finetuned=true"):
            self.assertIn(m, t, t)
        self.assertIn("SERVE_CHECK_OK", r.stdout)
        self.assertIn("1x16x7", r.stdout)

    def test_z1_view_and_dataset_mount_the_datasets_share(self):
        r = self.run_check("--embodiment", "NEW_EMBODIMENT",
                           "--view", "/checkpoints/groot/datasets/z1-pickplace-groot-view",
                           "--dataset", "/data/lerobot/brainstack/z1_sim_pickplace_v0",
                           "--run-name", "groot-n1.7-z1-serve-check")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.flag(self.serve_argv(), "--embodiment"), "NEW_EMBODIMENT")
        cl = self.argv()
        self.assertEqual(self.flag(cl, "--view"), "/checkpoints/groot/datasets/z1-pickplace-groot-view")
        self.assertEqual(self.flag(cl, "--dataset"), "/data/lerobot/brainstack/z1_sim_pickplace_v0")
        self.assertIn(f"{self.ds}:/data:ro", cl)
        self.assertEqual(self.flag(self.track(), "--run-name"), "groot-n1.7-z1-serve-check")

    def test_libero_check_does_not_mount_the_datasets_share(self):
        r = self.run_check()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse([a for a in self.argv() if a.endswith(":/data:ro")])

    def test_passthrough_and_output(self):
        r = self.run_check("--episode", "3", "--frame", "10", "--iters", "2", "--warmup", "0",
                           "--output", "/checkpoints/groot/serve_check/elsewhere.json", "--ready-timeout", "120",
                           "--embodiment", "LIBERO_PANDA")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        cl = self.argv()
        self.assertEqual(self.flag(cl, "--episode"), "3")
        self.assertEqual(self.flag(cl, "--frame"), "10")
        self.assertEqual(self.flag(cl, "--iters"), "2")
        self.assertEqual(self.flag(cl, "--warmup"), "0")
        self.assertEqual(self.flag(cl, "--output"), "/checkpoints/groot/serve_check/elsewhere.json")
        self.assertEqual(self.flag(cl, "--ready-timeout"), "120")
        self.assertTrue((self.ck / "groot/serve_check/elsewhere.json").exists())

    def test_server_start_failure_runs_no_client(self):
        shutil.rmtree(self.ck / "models/cosmos-reason2-2b")
        r = self.run_check()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("BLOCKED", r.stdout + r.stderr)
        self.assertFalse(self.argv_file.exists())
        self.assertEqual(self.track(), [])

    def test_client_failure_logs_nothing(self):
        r = self.run_check(FAKE_RC="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("FAILED", r.stderr)
        self.assertEqual(self.track(), [])

    def test_client_precondition_propagates_as_2(self):
        r = self.run_check(FAKE_RC="2")
        self.assertEqual(r.returncode, 2)
        self.assertEqual(self.track(), [])

    def test_stale_json_is_not_logged(self):
        r = self.run_check(FAKE_STALE="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("does not describe this run", r.stderr)
        self.assertEqual(self.track(), [])

    def test_unmeasured_vram_is_not_logged(self):
        r = self.run_check(FAKE_VRAM="false")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.track(), [])

    def test_horizon_mismatch_is_not_logged(self):
        r = self.run_check(FAKE_HORIZON="40")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.track(), [])

    def test_needs_view_or_dataset(self):
        shutil.rmtree(self.ck / "models/libero")
        r = self.run_check()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("models.pull NAME=libero", r.stderr)
        self.assertFalse(self.serve_argv_file.exists())


sys.path.insert(0, str(HERE.parent / "groot"))
import edge_budget as eb  # noqa: E402
import edge_recorder as er  # noqa: E402

EDGE_BUDGET_RECORD = {"enabled": True, "fraction": eb.FRACTION, "budget_gib": 12.5, "cap_gib": 12.438,
                      "device_total_gib": 31.842, "batch_size": 1, "max_concurrent_requests": 1,
                      "retried_with_larger_cap": False}


def edge_ok_block():
    rec = er.LatencyRecorder()
    rec.extend([140.0, 150.0, 160.0])
    rec.span(400, 40.0)
    return er.edge_block(device="rtx5090", client=rec.summary(), vram_peak_gib=6.1,
                         power={"measured": True, "source": "nvidia-smi", "mean_w": 301.5, "max_w": 410.0},
                         budget={**EDGE_BUDGET_RECORD, "fits_jetson_budget": True})


def edge_does_not_fit_block():
    return er.edge_block(device="rtx5090", budget={
        **EDGE_BUDGET_RECORD, "fits_jetson_budget": False,
        "oom": {"stage": "load", "type": "OutOfMemoryError", "message": "CUDA out of memory."}})


class EdgeWrapperTest(_Base):
    """--bind / --edge-budget / remote --host through the groot wrappers (make edge.test)."""

    POLICY = "/checkpoints/groot/finetune/x/checkpoint-200"
    CHECK_OUT = "groot/serve_check/x/checkpoint-200/serve_check.json"

    def setUp(self):
        super().setUp()
        (self.ck / "groot/finetune/x/checkpoint-200").mkdir(parents=True)
        (self.ck / "groot/finetune/x/checkpoint-200/config.json").write_text("{}")

    def fake_json(self, doc):
        path = self.tmp / "fake.json"
        path.write_text(json.dumps(doc))
        return str(path)

    # ---------------------------------------------------------------- bind
    def test_serve_refuses_every_interface_binds(self):
        for addr in ("0.0.0.0", "*", "::"):
            r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--bind", addr)
            self.assertEqual(r.returncode, 2, addr)
            self.assertIn("REFUSED", r.stderr)
            self.assertIn("Funnel", r.stderr)
            self.assertFalse(self.serve_argv_file.exists(), "no container may start")

    def test_serve_rejects_a_bind_that_is_not_an_address(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--bind", "evil;rm")
        self.assertEqual(r.returncode, 2)
        self.assertFalse(self.serve_argv_file.exists())

    def test_serve_any_interface_needs_the_explicit_flag(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT,
                            "--bind", "0.0.0.0", "--allow-any-interface")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"0.0.0.0:{TEST_PORT}:8604", self.serve_argv())

    def test_serve_bind_is_the_published_host_address(self):
        # 127.0.0.2 is loopback too, so the port check can bind it on any host; a LAN address works alike.
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--bind", "127.0.0.2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.serve_argv()
        self.assertIn(f"127.0.0.2:{TEST_PORT}:8604", argv)
        self.assertNotIn(f"127.0.0.1:{TEST_PORT}:8604", argv)
        self.assertIn("never Funnel", r.stdout)

    def test_serve_bind_that_is_not_this_machines_is_a_precondition(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--bind", "192.0.2.77")
        self.assertEqual(r.returncode, 2)       # TEST-NET-1: never an address of this host
        self.assertFalse(self.serve_argv_file.exists())

    # ---------------------------------------------------------------- edge budget: serve
    def test_serve_edge_budget_flag_and_env_reach_the_server(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--edge-budget",
                            "--edge-record", "/checkpoints/x/edge_budget.json")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.serve_argv()
        self.assertIn("--edge-budget", argv)
        self.assertEqual(self.flag(argv, "--edge-record"), "/checkpoints/x/edge_budget.json")
        self.assertIn("12.5/32", r.stdout)
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT,
                            BRAINSTACK_EDGE_BUDGET="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--edge-budget", self.serve_argv())

    def test_serve_does_not_fit_is_exit_3_only_under_the_budget(self):
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--edge-budget",
                            FAKE_SERVE_RC="3")
        self.assertEqual(r.returncode, 3)
        self.assertIn("DOES NOT FIT", r.stderr)
        r = self.run_script("groot_serve.sh", "--policy", self.POLICY, "--port", TEST_PORT, FAKE_SERVE_RC="3")
        self.assertEqual(r.returncode, 1)

    # ---------------------------------------------------------------- edge budget: serve check
    def check_doc(self, edge):
        return {"chunk_shape": [1, 16, 7], "action_horizon": 16, "latency_ms": 150.0, "server_latency_ms": 121.0,
                "load_seconds": 68.4, "requests": 3, "ready_wait_s": 71.2,
                "vram": {"measured": True, "peak_allocated_gib": 6.1, "peak_reserved_gib": 6.3},
                "policy": self.POLICY, "embodiment_value": "libero_sim", "transport": "zmq", "gr00t_commit": "x",
                "observation": {"episode": 0, "frame": 0}, "edge": edge,
                "fits_jetson_budget": edge["fits_jetson_budget"]}

    def test_serve_check_edge_budget_caps_the_server_and_logs_tagged_metrics(self):
        r = self.run_script("groot_serve_check.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--edge-budget",
                            FAKE_JSON=self.fake_json(self.check_doc(edge_ok_block())))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        sv = self.serve_argv()
        self.assertIn("--edge-budget", sv)
        self.assertEqual(self.flag(sv, "--edge-record"),
                         "/checkpoints/groot/serve_check/x/checkpoint-200/edge_budget.json")
        cl = self.argv()
        self.assertIn("--edge-budget", cl)
        self.assertEqual(self.flag(cl, "--edge-record"), self.flag(sv, "--edge-record"))
        t = self.track()
        for m in ("--metric=action_latency_ms_p50=150.0", "--metric=action_latency_ms_p99=159.8",
                  "--metric=power_w=301.5", "--metric=fits_jetson_budget=1.0", "--metric=vram_peak_gib=6.1",
                  "--tag=device=rtx5090", "--tag=latency_kind=measured", "--tag=edge_budget=true",
                  "--tag=is_edge_latency=false"):
            self.assertIn(m, t, t)
        self.assertEqual(len([x for x in t if x.startswith("--metric=vram_peak_gib=")]), 1)  # not logged twice
        self.assertEqual(self.flag(t, "--status"), "pass")

    def test_serve_check_without_the_flag_starts_an_uncapped_server(self):
        r = self.run_script("groot_serve_check.sh", "--policy", self.POLICY, "--port", TEST_PORT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("--edge-budget", self.serve_argv())
        self.assertNotIn("--edge-budget", self.argv())
        self.assertFalse([x for x in self.track() if x.startswith("--metric=fits_jetson_budget")])

    def test_serve_check_does_not_fit_is_logged_as_fits_0_and_exits_3(self):
        doc = {"fits_jetson_budget": False, "chunk_shape": None, "error": "OOM during load",
               "edge": edge_does_not_fit_block()}
        r = self.run_script("groot_serve_check.sh", "--policy", self.POLICY, "--port", TEST_PORT, "--edge-budget",
                            FAKE_JSON=self.fake_json(doc), FAKE_JSON_RC="3")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("SERVE_CHECK_DOES_NOT_FIT", r.stdout)
        self.assertNotIn("SERVE_CHECK_OK", r.stdout)
        t = self.track()
        self.assertIn("--metric=fits_jetson_budget=0.0", t)
        self.assertIn("--tag=device=rtx5090", t)
        self.assertIn("--param=outcome=does_not_fit", t)
        self.assertEqual(self.flag(t, "--status"), "fail")
        self.assertFalse([x for x in t if x.startswith("--metric=action_latency_ms")])  # no latency was measured
        self.assertEqual(len(self.serve_argv_file.read_text().split("--edge-budget")), 2)  # server started once

    def test_serve_check_remote_host_starts_no_server_here(self):
        r = self.run_script("groot_serve_check.sh", "--policy", self.POLICY, "--port", TEST_PORT,
                            "--host", "192.168.8.77", "--edge-budget",
                            FAKE_JSON=self.fake_json(self.check_doc(edge_ok_block())))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(self.serve_argv_file.exists(), "a remote check must not start a local server")
        cl = self.argv()
        self.assertEqual(self.flag(cl, "--host"), "192.168.8.77")
        self.assertIn("--edge-budget", cl)        # the client still insists the remote server is capped
        self.assertNotIn("--edge-record", cl)     # the remote server's record file is not on this host
        self.assertIn("REMOTE 192.168.8.77", r.stdout)

    # ---------------------------------------------------------------- eval
    def eval_doc(self, edge):
        return {"per_task": [{}] * 10, "overall": {"pc_success": 90.0, "n_episodes": 50, "n_tasks": 10, "eval_s": 600.0},
                "vram": {"measured": True, "peak_allocated_gib": 6.1, "peak_reserved_gib": 6.3},
                "policy": self.POLICY, "task_suite": "libero_spatial", "embodiment_value": "libero_sim",
                "episodes_per_task": 5, "n_action_steps": 8, "max_episode_steps": 300, "mujoco_gl": "egl",
                "gr00t_commit": "x", "edge": edge, "fits_jetson_budget": edge["fits_jetson_budget"]}

    def test_eval_edge_budget_reaches_the_eval_and_logs_tagged_metrics(self):
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY, "--edge-budget",
                            FAKE_JSON=self.fake_json(self.eval_doc(edge_ok_block())))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertIn("--edge-budget", argv)
        self.assertIn("--require-device", argv)
        self.assertNotIn("--host", argv)
        self.assertNotIn("host", [argv[i + 1] for i, a in enumerate(argv) if a == "--network"])
        t = self.track()
        for m in ("--metric=libero_success_rate=0.9000", "--metric=action_latency_ms_p50=150.0",
                  "--metric=control_hz=10.0", "--metric=fits_jetson_budget=1.0", "--tag=device=rtx5090",
                  "--tag=latency_kind=measured"):
            self.assertIn(m, t, t)

    def test_eval_does_not_fit_is_logged_as_fits_0_and_exits_3(self):
        doc = {"fits_jetson_budget": False, "per_task": [], "edge": edge_does_not_fit_block()}
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY, "--edge-budget",
                            FAKE_JSON=self.fake_json(doc), FAKE_JSON_RC="3")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("EVAL_DOES_NOT_FIT", r.stdout)
        self.assertNotIn("EVAL_OK", r.stdout)
        t = self.track()
        self.assertIn("--metric=fits_jetson_budget=0.0", t)
        self.assertFalse([x for x in t if x.startswith("--metric=libero_success_rate")])
        self.assertEqual(self.flag(t, "--status"), "fail")

    def test_eval_exit_3_without_a_fresh_record_is_a_failure(self):
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY, "--edge-budget", FAKE_RC="3")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.track(), [])

    def test_eval_remote_server_mode(self):
        r = self.run_script("groot_eval.sh", "--host", "192.168.8.77", "--port", "8604",
                            "--output", "/checkpoints/groot/eval/jetson/run1", "--edge-budget",
                            FAKE_JSON=self.fake_json(self.eval_doc(edge_ok_block())))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertEqual(self.flag(argv, "--host"), "192.168.8.77")
        self.assertEqual(self.flag(argv, "--port"), "8604")
        self.assertEqual(self.flag(argv, "--network"), "host")
        self.assertNotIn("--policy", argv)             # nothing is loaded here
        self.assertNotIn("--require-device", argv)
        self.assertIn("--edge-budget", argv)
        self.assertIn("--param=policy_server=192.168.8.77:8604", self.track())
        self.assertIn("REMOTE server tcp://192.168.8.77:8604", r.stdout)

    def test_eval_remote_port_alone_means_loopback_and_needs_an_output(self):
        r = self.run_script("groot_eval.sh", "--port", "8605")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--output", r.stderr)
        r = self.run_script("groot_eval.sh", "--port", "8605", "--policy", self.POLICY)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        argv = self.argv()
        self.assertEqual((self.flag(argv, "--host"), self.flag(argv, "--port")), ("127.0.0.1", "8605"))
        self.assertEqual(self.flag(argv, "--policy"), self.POLICY)   # the label only

    def test_eval_remote_skips_the_local_backbone_and_policy_checks(self):
        shutil.rmtree(self.ck / "models/cosmos-reason2-2b")
        r = self.run_script("groot_eval.sh", "--host", "192.168.8.77", "--output", "/checkpoints/groot/eval/j/r")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.run_script("groot_eval.sh", "--policy", self.POLICY, "--overwrite")
        self.assertEqual(r.returncode, 2)             # in-process still needs the gated backbone
        self.assertIn("BLOCKED", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
