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
host_ckpt=""; out=""; dst=""
prev=""
for a in "$@"; do
    [[ "$prev" == -v && "$a" == *:/checkpoints ]] && host_ckpt="${a%:/checkpoints}"
    [[ "$a" == --output_dir=* ]] && out="${a#--output_dir=}"
    # A resumed run names its output only through the checkpoint's train_config.json.
    [[ "$a" == --config_path=* ]] && out="${a#--config_path=}" && out="${out%/checkpoints/last/*}"
    [[ "$prev" == --dst ]] && dst="$a"
    prev="$a"
done
# phase0-lerobot/act_prep.py, run in the image before an ACT / single-suite train.
case " $* " in
    *" /opt/act_prep.py episodes "*)
        printf '%s\n' "$@" >> "$FAKE_ARGV.prep"
        echo "== CUDA == banner noise"
        [[ -n "${FAKE_NO_EPISODES:-}" ]] && { echo "SystemExit: no data files"; exit 1; }
        echo 'EPISODES=[1261,1262,1263]'
        echo 'EPISODES_INFO={"suite":"x","episodes":3,"frames":300,"tasks":10}'
        exit 0 ;;
    *" /opt/act_prep.py backbone "*)
        printf '%s\n' "$@" >> "$FAKE_ARGV.prep"
        host_dst="$host_ckpt${dst#/checkpoints}"
        mkdir -p "$(dirname "$host_dst")" && echo weights > "$host_dst"
        echo "BACKBONE_OK: $dst"
        exit 0 ;;
esac
case " $* " in
    *" lerobot.scripts.lerobot_"*) ;;
    *) exit 0 ;;
esac
printf '%s\n' "$@" > "$FAKE_ARGV"
host_out="$host_ckpt${out#/checkpoints}"
[[ "${FAKE_RC:-0}" == 0 ]] || exit "$FAKE_RC"
case " $* " in
    *" lerobot.scripts.lerobot_eval "*)
        mkdir -p "$host_out"
        echo '{"per_task": [{}, {}], "overall": {"pc_success": 40.0, "n_episodes": 10, "eval_s": 12.5}}' \
            > "$host_out/eval_info.json" ;;
    *" lerobot.scripts.lerobot_train "*)
        step_dir="${FAKE_STEP_DIR:-000200}"
        echo "INFO 2026-11-12 10:00:00 ot_train.py:300 num_learnable_params=51597190 (52M)"
        echo "INFO 2026-11-12 10:00:00 ot_train.py:301 num_total_params=51597232 (52M)"
        if [[ -z "${FAKE_NO_LOSS:-}" ]]; then
            echo "INFO 2026-11-12 10:00:05 ot_train.py:435 step:20 smpl:160 ep:1 epch:0.00 loss:${FAKE_LOSS_A:-0.388} grdn:2.570 lr:8.8e-05"
            echo "Training: 10%|# | 21/200 INFO 2026-11-12 10:00:09 ot_train.py:435 step:1K smpl:8K ep:1 epch:0.00 loss:${FAKE_LOSS_B:-0.194} grdn:1.0 lr:1e-05"
        fi
        mkdir -p "$host_out/checkpoints/$step_dir/pretrained_model"
        : > "$host_out/checkpoints/$step_dir/pretrained_model/model.safetensors"
        echo '{"log_freq": 20, "batch_size": 8, "save_freq": 100}' \
            > "$host_out/checkpoints/$step_dir/pretrained_model/train_config.json"
        ln -sfn "$step_dir" "$host_out/checkpoints/last" ;;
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
        for s in ("lerobot_train.sh", "lerobot_eval.sh", "lerobot_train_curve.py"):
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

    def backbone_source(self):
        d = self.ck / "models/resnet18-imagenet"
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.safetensors").write_text("x")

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


class ActTrainWrapper(_Base):
    """`make lerobot.train POLICY=act` — ACT from scratch on one LIBERO suite (t_69298221)."""

    def setUp(self):
        super().setUp()
        self.backbone_source()

    def test_act_trains_one_suite_from_scratch(self):
        p = self.run_script("lerobot_train.sh", "--policy-type", "act")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        argv = self.lines("argv")
        for want in ("--policy.type=act", "--policy.chunk_size=50", "--policy.n_action_steps=25",
                     "--policy.push_to_hub=false", "--dataset.repo_id=lerobot/libero",
                     "--dataset.episodes=[1261,1262,1263]", "--steps=100000", "--batch_size=16",
                     "--save_freq=10000", "--output_dir=/checkpoints/phase0-lerobot/act-libero",
                     "TORCH_HOME=/checkpoints/torch"):
            self.assertIn(want, argv)
        # From scratch, the dataset's own camera keys: no base checkpoint, no rename map.
        self.assertFalse(any(a.startswith(("--policy.path=", "--policy.pretrained_path=", "--rename_map="))
                             for a in argv))
        prep = self.lines("argv.prep")
        self.assertIn("libero_spatial", prep)
        self.assertIn("backbone", prep)
        self.assertTrue((self.ck / "torch/hub/checkpoints/resnet18-f37072fd.pth").is_file())
        t = self.lines("track")
        self.assertEqual(t[t.index("--run-name") + 1], "act-libero-spatial-train")
        self.assertEqual(self.track_kv("--tag"), {"gate": "E0", "row": "act-baseline", "device": "rtx5090"})
        params = self.track_kv("--param")
        self.assertEqual(params["policy_type"], "act")
        self.assertEqual(params["suite"], "libero_spatial")
        self.assertEqual(params["language_conditioned"], "false")
        self.assertEqual(params["finetuned"], "false")
        self.assertEqual(params["features_from"], "dataset")
        m = self.track_kv("--metric")
        self.assertEqual(m["params_total"], "51597232")
        self.assertEqual(m["params_learnable"], "51597190")
        self.assertEqual(m["resume_segments"], "1")
        self.assertIn("--rename-map ''", p.stdout)          # how to eval it

    def test_env_var_selects_act_like_the_makefile_does(self):
        p = self.run_script("lerobot_train.sh", "--steps", "200", TRAIN_POLICY_TYPE="act")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("--policy.type=act", self.lines("argv"))

    def test_existing_backbone_is_not_rewritten(self):
        dst = self.ck / "torch/hub/checkpoints/resnet18-f37072fd.pth"
        dst.parent.mkdir(parents=True)
        dst.write_text("already here")
        p = self.run_script("lerobot_train.sh", "--policy-type", "act", "--steps", "200")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("backbone", self.lines("argv.prep"))
        self.assertEqual(dst.read_text(), "already here")

    def test_missing_backbone_weights_is_a_precondition_failure_not_a_download(self):
        shutil.rmtree(self.ck / "models/resnet18-imagenet")
        p = self.run_script("lerobot_train.sh", "--policy-type", "act", "--steps", "200")
        self.assertEqual(p.returncode, 2)
        self.assertIn("models.pull NAME=resnet18-imagenet", p.stderr)
        self.assertEqual(self.lines("argv"), [])

    def test_unselectable_suite_is_a_precondition_failure(self):
        p = self.run_script("lerobot_train.sh", "--policy-type", "act", "--steps", "200",
                            FAKE_NO_EPISODES="1")
        self.assertEqual(p.returncode, 2)
        self.assertIn("could not select", p.stderr)
        self.assertEqual(self.lines("argv"), [])

    def test_act_refuses_a_base_checkpoint_a_rename_map_and_a_bad_suite(self):
        for extra in (("--policy", "/models/smolvla-450m"), ("--rename-map", '{"a": "b"}'),
                      ("--suite", "libero_90"), ("--chunk-size", "10"), ("--set", "novalue")):
            p = self.run_script("lerobot_train.sh", "--policy-type", "act", *extra)
            self.assertEqual(p.returncode, 2, extra)
            self.assertEqual(self.lines("argv"), [], extra)
        p = self.run_script("lerobot_train.sh", "--policy-type", "diffusion")
        self.assertEqual(p.returncode, 2)

    def test_chunk_and_set_pass_through(self):
        p = self.run_script("lerobot_train.sh", "--policy-type", "act", "--steps", "200",
                            "--chunk-size", "20", "--n-action-steps", "10",
                            "--set", "policy.optimizer_lr=5e-5", "--tag", "note=x")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        argv = self.lines("argv")
        for want in ("--policy.chunk_size=20", "--policy.n_action_steps=10", "--policy.optimizer_lr=5e-5"):
            self.assertIn(want, argv)
        self.assertEqual(self.track_kv("--tag")["note"], "x")

    def test_resume_continues_the_run_and_joins_the_loss_curve(self):
        first = self.run_script("lerobot_train.sh", "--policy-type", "act", "--steps", "200",
                                "--log-freq", "20")
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        again = self.run_script("lerobot_train.sh", "--policy-type", "act", "--steps", "200")
        self.assertEqual(again.returncode, 2)
        self.assertIn("--resume", again.stderr)
        p = self.run_script("lerobot_train.sh", "--policy-type", "act", "--resume", "--steps", "400",
                            FAKE_STEP_DIR="000400", FAKE_LOSS_A="0.150", FAKE_LOSS_B="0.120")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        argv = self.lines("argv")
        cfg = "/checkpoints/phase0-lerobot/act-libero/checkpoints/last/pretrained_model/train_config.json"
        for want in ("--resume=true", f"--config_path={cfg}", "--steps=400", "TORCH_HOME=/checkpoints/torch"):
            self.assertIn(want, argv)
        # The saved config carries policy, dataset and episodes; none of them is restated.
        self.assertFalse(any(a.startswith(("--policy.", "--dataset.", "--output_dir=")) for a in argv))
        curve = json.loads((self.tmp / "logs/lerobot_train_act-libero.curve.json").read_text())
        self.assertEqual(curve["points"], [[20, 0.388], [40, 0.194], [220, 0.15], [240, 0.12]])
        self.assertEqual(len(curve["segments"]), 2)
        self.assertEqual(curve["segments"][1]["start_step"], 200)
        m = self.track_kv("--metric")
        self.assertEqual(m["train_steps"], "400")
        self.assertEqual(m["train_loss_first"], "0.388")
        self.assertEqual(m["train_loss"], "0.12")
        self.assertEqual(m["resume_segments"], "2")
        self.assertEqual(self.track_kv("--param")["checkpoint"],
                         "/checkpoints/phase0-lerobot/act-libero/checkpoints/000400/pretrained_model")
        t = self.lines("track")
        self.assertIn("logs/lerobot_train_act-libero.curve.json", t)

    def test_resume_without_a_checkpoint_is_a_precondition_failure(self):
        p = self.run_script("lerobot_train.sh", "--policy-type", "act", "--resume")
        self.assertEqual(p.returncode, 2)
        self.assertIn("nothing to resume", p.stderr)
        self.assertEqual(self.lines("argv"), [])

    def test_smolvla_can_be_restricted_to_a_suite_and_defaults_to_all(self):
        p = self.run_script("lerobot_train.sh", "--steps", "200", "--suite", "libero_goal")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("--dataset.episodes=[1261,1262,1263]", self.lines("argv"))
        self.assertIn("libero_goal", self.lines("argv.prep"))
        self.assertFalse(any(a.startswith("TORCH_HOME") for a in self.lines("argv")))
        shutil.rmtree(self.ck / "phase0-lerobot")
        p = self.run_script("lerobot_train.sh", "--steps", "200")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse(any(a.startswith("--dataset.episodes") for a in self.lines("argv")))

    def test_eval_finds_the_backbone_cache_too(self):
        p = self.run_script("lerobot_eval.sh")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("TORCH_HOME=/checkpoints/torch", self.lines("argv"))


class TrainCurve(unittest.TestCase):
    """scripts/lerobot_train_curve.py — the x axis lerobot's rounded `step:` cannot give."""

    def setUp(self):
        sys.path.insert(0, str(HERE))
        self.addCleanup(sys.path.remove, str(HERE))
        import lerobot_train_curve
        self.parse = lerobot_train_curve.parse

    @staticmethod
    def line(ts, step, loss):
        return f"INFO 2026-11-12 {ts} ot_train.py:435 step:{step} smpl:1K ep:1 epch:0.1 loss:{loss} grdn:1.0 lr:1e-05"

    def test_steps_come_from_the_marker_not_the_rounded_print(self):
        log = "\n".join(["=== lerobot_train segment: start_step=0 log_freq=500 epoch=100 ===",
                         "INFO 2026-11-12 10:00:00 ot_train.py:300 num_learnable_params=51597190 (52M)",
                         "INFO 2026-11-12 10:00:00 ot_train.py:301 num_total_params=51597232 (52M)",
                         self.line("10:00:10", "500", "4.2"), self.line("10:00:20", "1K", "2.1"),
                         self.line("10:00:30", "2K", "1.5"),
                         "=== lerobot_train segment end: rc=0 wall=33 ==="])
        c = self.parse(log)
        self.assertEqual(c["points"], [[500, 4.2], [1000, 2.1], [1500, 1.5]])
        self.assertEqual((c["loss_first"], c["loss_last"]), (4.2, 1.5))
        self.assertEqual(c["wall_all_segments_s"], 33)
        self.assertTrue(c["wall_all_measured"])
        self.assertEqual((c["num_learnable_params"], c["num_total_params"]), (51597190, 51597232))

    def test_a_killed_segment_is_superseded_past_the_resume_checkpoint(self):
        log = "\n".join(["=== lerobot_train segment: start_step=0 log_freq=100 epoch=100 ===",
                         self.line("10:00:00", "100", "5.0"), self.line("10:01:00", "200", "4.0"),
                         self.line("10:02:00", "300", "3.0"),       # killed here; last checkpoint was 200
                         "=== lerobot_train segment: start_step=200 log_freq=100 epoch=900 ===",
                         self.line("11:00:00", "300", "3.1"), self.line("11:01:00", "400", "2.5"),
                         "=== lerobot_train segment end: rc=0 wall=70 ==="])
        c = self.parse(log)
        self.assertEqual(c["points"], [[100, 5.0], [200, 4.0], [300, 3.1], [400, 2.5]])
        # The killed segment's wall is the span of its log stamps, flagged as not measured.
        self.assertEqual(c["segments"][0]["wall_s"], 120)
        self.assertFalse(c["segments"][0]["wall_measured"])
        self.assertEqual(c["wall_all_segments_s"], 190)
        self.assertFalse(c["wall_all_measured"])

    def test_no_loss_lines_is_an_empty_curve(self):
        c = self.parse("=== lerobot_train segment: start_step=0 log_freq=20 epoch=1 ===\nTraceback\n")
        self.assertEqual(c["points"], [])
        self.assertIsNone(c["loss_last"])


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=1))
