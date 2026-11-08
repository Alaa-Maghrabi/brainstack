#!/usr/bin/env python3
"""Offline test of scripts/groot_train.sh and scripts/groot_eval.sh.

    python3 scripts/test_groot_wrappers.py

Fake docker/timeout shims on PATH, a recording scripts/track.sh, a fake
models/manifest.yaml; no GPU, no docker, no NFS, no tracking server. Pins the
tracked run names and metrics, the container argv, the fresh-artifact guard and
— the one the task cares most about — that a missing gated backbone is a BLOCKED
exit 2 that prints the manifest's request_url rather than anything that tries to
download.
"""
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUEST_URL = "https://huggingface.co/nvidia/Cosmos-Reason2-2B?fake=manifest"

# Only the container run of our entry points does anything; `image inspect` and
# the GPU probe just succeed. The run records argv and fakes the artefacts under
# the host path the `-v <host>:/checkpoints` mount maps --output to.
FAKE_DOCKER = r"""#!/usr/bin/env bash
case " $* " in
    *"/opt/brainstack/finetune_libero.py"*|*"/opt/brainstack/eval_libero.py"*) ;;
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
    *"eval_libero.py"*)
        mkdir -p "$host_out"
        cat > "$host_out/eval_info.json" <<EOF
{"per_task": [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
 "overall": {"pc_success": 40.0, "n_episodes": 50, "n_tasks": 10, "eval_s": 612.3},
 "vram": {"measured": true, "peak_allocated_gib": 7.5, "peak_reserved_gib": 8.0},
 "policy": "/checkpoints/groot/finetune/x/checkpoint-200", "task_suite": "libero_spatial",
 "embodiment_value": "libero_sim", "episodes_per_task": 5, "n_action_steps": 8,
 "max_episode_steps": 300, "mujoco_gl": "${MUJOCO_GL_SEEN:-egl}", "gr00t_commit": "9fbe86ad"}
EOF
        ;;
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
        for s in ("groot_train.sh", "groot_eval.sh"):
            shutil.copy(HERE / s, scripts / s)
        _exe(scripts / "track.sh", FAKE_TRACK)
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
        self.argv_file = self.tmp / "argv.txt"
        self.track_file = self.tmp / "track.txt"
        self.env = {
            **os.environ,
            "PATH": f"{shim}:{os.environ['PATH']}",
            "NAS_CHECKPOINTS": str(self.ck),
            "FAKE_ARGV": str(self.argv_file),
            "FAKE_TRACK": str(self.track_file),
        }
        for k in ("FAKE_RC", "FAKE_STALE", "FAKE_VRAM"):
            self.env.pop(k, None)

    def run_script(self, name, *args, **env):
        return subprocess.run(
            ["bash", str(self.tmp / "scripts" / name), *args],
            cwd=self.tmp, env={**self.env, **env}, capture_output=True, text=True, timeout=120,
        )

    def argv(self):
        return self.argv_file.read_text().splitlines()

    def track(self):
        return self.track_file.read_text().splitlines() if self.track_file.exists() else []

    def flag(self, argv, name):
        return argv[argv.index(name) + 1]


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
        self.assertEqual(self.flag(argv, "--output"), "/checkpoints/groot/eval/checkpoint-200")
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


if __name__ == "__main__":
    unittest.main(verbosity=1)
