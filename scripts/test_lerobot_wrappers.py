#!/usr/bin/env python3
"""Offline test of scripts/lerobot_train.sh and scripts/lerobot_eval.sh.

    python3 scripts/test_lerobot_wrappers.py

Fake docker/timeout shims on PATH and a recording scripts/track.sh; no GPU, no
docker, no NFS, no tracking server. Pins what the tracked run is called and what
the container is asked to do — the parts that are cheap to break and expensive
to discover on a 30-minute GPU eval.
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Only the container run names `lerobot.scripts.lerobot_*`; image inspect and the
# GPU probe just succeed. The run records its argv and fakes lerobot's outputs
# under the host path the `-v <host>:/checkpoints` mount maps --output_dir to.
FAKE_DOCKER = r"""#!/usr/bin/env bash
case " $* " in
    *" lerobot.scripts.lerobot_"*) ;;
    *) exit 0 ;;
esac
printf '%s\n' "$@" > "$FAKE_ARGV"
host_ckpt=""; out=""
prev=""
for a in "$@"; do
    [[ "$prev" == -v && "$a" == *:/checkpoints ]] && host_ckpt="${a%:/checkpoints}"
    [[ "$a" == --output_dir=* ]] && out="${a#--output_dir=}"
    prev="$a"
done
host_out="$host_ckpt${out#/checkpoints}"
[[ "${FAKE_RC:-0}" == 0 ]] || exit "$FAKE_RC"
case " $* " in
    *" lerobot.scripts.lerobot_eval "*)
        mkdir -p "$host_out"
        echo '{"per_task": [{}, {}], "overall": {"pc_success": 40.0, "n_episodes": 10, "eval_s": 12.5}}' \
            > "$host_out/eval_info.json" ;;
    *" lerobot.scripts.lerobot_train "*)
        if [[ -z "${FAKE_NO_LOSS:-}" ]]; then
            echo "INFO x ot_train.py:435 step:20 smpl:160 ep:1 epch:0.00 loss:0.388 grdn:2.570 lr:8.8e-05"
            echo "Training: 10%|# | 21/200 INFO x ot_train.py:435 step:1K smpl:8K ep:1 epch:0.00 loss:0.194 grdn:1.0 lr:1e-05"
        fi
        mkdir -p "$host_out/checkpoints/000200/pretrained_model"
        : > "$host_out/checkpoints/000200/pretrained_model/model.safetensors"
        ln -s 000200 "$host_out/checkpoints/last" ;;
esac
exit 0
"""
FAKE_TIMEOUT = '#!/usr/bin/env bash\nshift\nexec "$@"\n'
FAKE_TRACK = '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_TRACK"\n'


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="lerobot_wrappers_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        scripts = self.tmp / "scripts"
        scripts.mkdir()
        for s in ("lerobot_train.sh", "lerobot_eval.sh"):
            shutil.copy(HERE / s, scripts / s)
        _exe(scripts / "track.sh", FAKE_TRACK)
        shim = self.tmp / "shim"
        shim.mkdir()
        _exe(shim / "docker", FAKE_DOCKER)
        _exe(shim / "timeout", FAKE_TIMEOUT)
        ck = self.tmp / "checkpoints"
        for d in ("models/libero/meta", "models/libero-assets", "models/smolvla-450m"):
            (ck / d).mkdir(parents=True)
        (ck / "models/libero/meta/info.json").write_text("{}")
        (ck / "models/smolvla-450m/config.json").write_text("{}")
        (self.tmp / "datasets").mkdir()
        self.ck = ck
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("EVAL_", "TRAIN_"))}
        self.env.update(PATH=f"{shim}:{os.environ['PATH']}",
                        NAS_DATASETS=str(self.tmp / "datasets"),
                        NAS_CHECKPOINTS=str(ck),
                        FAKE_ARGV=str(self.tmp / "argv"),
                        FAKE_TRACK=str(self.tmp / "track"))

    def run_script(self, name, *args, **env):
        p = subprocess.run(["bash", str(self.tmp / "scripts" / name), *args],
                           cwd=self.tmp, env={**self.env, **env},
                           capture_output=True, text=True, timeout=60)
        return p

    def lines(self, which):
        f = self.tmp / which
        return f.read_text().splitlines() if f.exists() else []

    def track_kv(self, flag):
        # Both `--metric k=v` and `--metric=k=v` forms reach track.py.
        t = self.lines("track")
        kv = [t[i + 1] for i, a in enumerate(t) if a == flag]
        kv += [a[len(flag) + 1:] for a in t if a.startswith(flag + "=")]
        return dict(x.split("=", 1) for x in kv)


class EvalWrapper(_Base):
    def test_default_is_the_baseline_run(self):
        p = self.run_script("lerobot_eval.sh")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        t = self.lines("track")
        self.assertEqual(t[t.index("--run-name") + 1], "smolvla-libero-closed-loop")
        params = self.track_kv("--param")
        self.assertEqual(params["finetuned"], "false")
        self.assertEqual(params["policy"], "/models/smolvla-450m")
        argv = self.lines("argv")
        self.assertIn("--output_dir=/checkpoints/phase0-lerobot/eval/smolvla-libero-baseline", argv)
        self.assertIn("MUJOCO_GL=egl", argv)
        self.assertFalse(any(a.startswith("PYOPENGL_PLATFORM") for a in argv))
        self.assertEqual(self.track_kv("--metric")["libero_success_rate"], "0.4000")

    def test_explicit_base_policy_is_still_the_baseline(self):
        p = self.run_script("lerobot_eval.sh", "--policy", "/models/smolvla-450m/")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        t = self.lines("track")
        self.assertEqual(t[t.index("--run-name") + 1], "smolvla-libero-closed-loop")
        self.assertEqual(self.track_kv("--param")["finetuned"], "false")

    def test_checkpoint_policy_is_a_distinct_finetuned_run(self):
        ckpt = "/checkpoints/phase0-lerobot/smolvla-libero/checkpoints/last/pretrained_model"
        p = self.run_script("lerobot_eval.sh", "--policy", ckpt, "--episodes", "5")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        t = self.lines("track")
        self.assertEqual(t[t.index("--run-name") + 1], "smolvla-libero-finetuned-eval")
        params = self.track_kv("--param")
        self.assertEqual(params["finetuned"], "true")
        self.assertEqual(params["policy"], ckpt)
        argv = self.lines("argv")
        self.assertIn(f"--policy.path={ckpt}", argv)
        self.assertIn("--output_dir=/checkpoints/phase0-lerobot/eval/smolvla-libero-finetuned", argv)
        # The checkpoint keeps camera1/2/3, so the default rename map still applies.
        self.assertTrue(any(a.startswith("--rename_map=") and "camera1" in a for a in argv))

    def test_run_name_and_output_override(self):
        p = self.run_script("lerobot_eval.sh", "--policy", "/models/smolvla-libero",
                            "--run-name", "ref", "--output", "/checkpoints/x/ref")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        t = self.lines("track")
        self.assertEqual(t[t.index("--run-name") + 1], "ref")
        self.assertIn("--output_dir=/checkpoints/x/ref", self.lines("argv"))

    def test_osmesa_sets_both_gl_vars(self):
        p = self.run_script("lerobot_eval.sh", "--mujoco-gl", "osmesa")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        argv = self.lines("argv")
        self.assertIn("MUJOCO_GL=osmesa", argv)
        self.assertIn("PYOPENGL_PLATFORM=osmesa", argv)

    def test_bad_gl_backend_is_a_precondition_failure(self):
        p = self.run_script("lerobot_eval.sh", "--mujoco-gl", "glx")
        self.assertEqual(p.returncode, 2)
        self.assertEqual(self.lines("argv"), [])


class TrainWrapper(_Base):
    def test_short_run_trains_and_logs_the_finetune_run(self):
        p = self.run_script("lerobot_train.sh", "--steps", "200")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("TRAIN_OK", p.stdout)
        argv = self.lines("argv")
        for want in ("--policy.path=/models/smolvla-450m", "--policy.push_to_hub=false",
                     "--dataset.repo_id=lerobot/libero", "--dataset.root=/models/libero",
                     "--dataset.video_backend=pyav", "--steps=200", "--batch_size=8",
                     "--log_freq=20", "--wandb.enable=false",
                     "--output_dir=/checkpoints/phase0-lerobot/smolvla-libero",
                     "WANDB_MODE=disabled", "lerobot.scripts.lerobot_train"):
            self.assertIn(want, argv)
        rm = [a for a in argv if a.startswith("--rename_map=")]
        self.assertEqual(json.loads(rm[0].split("=", 1)[1]),
                         {"observation.images.image": "observation.images.camera1",
                          "observation.images.image2": "observation.images.camera2"})
        self.assertIn(f"{self.ck}/models:/models:ro", argv)
        t = self.lines("track")
        self.assertEqual(t[t.index("--run-name") + 1], "smolvla-libero-finetune")
        self.assertEqual(t[t.index("--phase") + 1], "4")
        m = self.track_kv("--metric")
        self.assertEqual(m["train_steps"], "200")
        self.assertEqual(m["train_loss"], "0.194")       # last logged, K-suffixed step
        self.assertEqual(m["train_loss_first"], "0.388")
        self.assertIn("wall_clock_s", m)
        self.assertEqual(self.track_kv("--param")["checkpoint"],
                         "/checkpoints/phase0-lerobot/smolvla-libero/checkpoints/000200/pretrained_model")

    def test_harvested_dataset_takes_its_features_from_the_dataset(self):
        root = self.tmp / "datasets/lerobot/brainstack/z1_push/meta"
        root.mkdir(parents=True)
        (root / "info.json").write_text("{}")
        p = self.run_script("lerobot_train.sh", "--steps", "200",
                            "--dataset-repo", "brainstack/z1_push",
                            "--dataset-root", "/data/lerobot/brainstack/z1_push",
                            "--dataset-features", "--rename-map", "", "--phase", "6",
                            "--output", "/checkpoints/phase0-lerobot/z1", "--run-name", "z1-train")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        argv = self.lines("argv")
        for want in ("--policy.type=smolvla", "--policy.pretrained_path=/models/smolvla-450m",
                     "--dataset.repo_id=brainstack/z1_push",
                     "--dataset.root=/data/lerobot/brainstack/z1_push"):
            self.assertIn(want, argv)
        # --policy.path would keep smolvla-450m's camera1/2/3 + (6,) state.
        self.assertFalse(any(a.startswith(("--policy.path=", "--rename_map=")) for a in argv))
        t = self.lines("track")
        self.assertEqual(t[t.index("--run-name") + 1], "z1-train")
        self.assertEqual(t[t.index("--phase") + 1], "6")
        params = self.track_kv("--param")
        self.assertEqual(params["features_from"], "dataset")
        self.assertEqual(params["dataset"], "brainstack/z1_push")
        self.assertIn("make isaac.eval", p.stdout)

    def test_dataset_features_with_a_rename_map_is_refused(self):
        p = self.run_script("lerobot_train.sh", "--dataset-features")
        self.assertEqual(p.returncode, 2)
        self.assertIn("--rename-map ''", p.stderr)
        self.assertEqual(self.lines("argv"), [])

    def test_missing_harvested_dataset_is_a_precondition_failure(self):
        p = self.run_script("lerobot_train.sh", "--dataset-root", "/data/lerobot/brainstack/nope")
        self.assertEqual(p.returncode, 2)
        self.assertEqual(self.lines("argv"), [])

    def test_default_run_reports_policy_features(self):
        p = self.run_script("lerobot_train.sh", "--steps", "200")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.track_kv("--param")["features_from"], "policy")

    def test_existing_output_is_refused_before_docker(self):
        (self.ck / "phase0-lerobot/smolvla-libero").mkdir(parents=True)
        p = self.run_script("lerobot_train.sh", "--steps", "200")
        self.assertEqual(p.returncode, 2)
        self.assertIn("already exists", p.stderr)
        self.assertEqual(self.lines("argv"), [])

    def test_container_failure_is_exit_1_and_not_tracked(self):
        p = self.run_script("lerobot_train.sh", "--steps", "200", FAKE_RC="1")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.lines("track"), [])

    def test_checkpoint_without_loss_line_is_a_failure(self):
        p = self.run_script("lerobot_train.sh", "--steps", "200", FAKE_NO_LOSS="1")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(self.lines("track"), [])

    def test_bad_steps_is_a_precondition_failure(self):
        for bad in ("0", "abc", "-5"):
            p = self.run_script("lerobot_train.sh", "--steps", bad)
            self.assertEqual(p.returncode, 2, bad)


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=1))
