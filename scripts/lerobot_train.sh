#!/usr/bin/env bash
#
# Fine-tune SmolVLA on the LIBERO demonstration dataset (lerobot/libero, NFS copy)
# and record what ran as tracked run `smolvla-libero-finetune` (phase 4).
#
#   scripts/lerobot_train.sh [--steps N] [--batch-size N] [--output DIR]
#                            [--save-freq N] [--log-freq N] [--num-workers N]
#                            [--policy PATH] [--rename-map JSON] [--timeout SEC]
#                            [--run-name NAME] [--dataset-repo ID] [--dataset-root DIR]
#                            [--dataset-features] [--phase N]
#                            [--policy-type smolvla|act] [--suite NAME|all] [--resume]
#                            [--chunk-size N] [--n-action-steps N] [--set KEY=VALUE]...
#                            [--tag K=V]...
#
#   --policy-type act  train LeRobot's ACT from scratch instead of fine-tuning SmolVLA
#                     (`make lerobot.train POLICY=act`, the E0(d) cheap baseline). ACT
#                     has NO language input, so it is trained on ONE suite: --suite
#                     defaults to libero_spatial, output to .../act-libero, tracked run
#                     `act-libero-spatial-train`, tags gate=E0 row=act-baseline
#                     device=rtx5090. See corrections 8-10.
#   --suite NAME      restrict lerobot/libero to one LIBERO suite (libero_spatial,
#                     libero_object, libero_goal, libero_10); `all` = no filter
#                     (the SmolVLA default). Passed as --dataset.episodes=[...].
#   --resume          continue the run in --output from its last checkpoint (same
#                     config, same episodes). With --steps N the run is extended to N.
#   --chunk-size / --n-action-steps   ACT only (defaults 50 / 25, see correction 10)
#   --set KEY=VALUE   pass --KEY=VALUE through to lerobot_train (e.g. policy.optimizer_lr=5e-5)
#
#   --dataset-repo/--dataset-root  another LeRobot v3.0 dataset, e.g. a harvested Z1
#                     push set: --dataset-repo brainstack/z1_sim_push_train50_v0
#                     --dataset-root /data/lerobot/brainstack/z1_sim_push_train50_v0
#   --dataset-features  take the policy's input features from the DATASET, not from
#                     the base checkpoint (see correction 7); needs --rename-map ''
#   --phase N         roadmap phase of the tracked run (default 4; 6 for a sim-harvest train)
#
# The command phase0-lerobot/README.md documented and never ran. Corrections that
# came from reading the installed lerobot 0.4.4 and from running it (t_95202482):
#
#  1. **The module is `lerobot.scripts.lerobot_train`** (0.4.x `lerobot_*` rename).
#  2. **`--policy.push_to_hub=false` is mandatory.** smolvla-450m's config.json
#     ships `push_to_hub: true` with `repo_id: null`, and
#     `TrainPipelineConfig.validate` raises "'policy.repo_id' argument missing"
#     before the dataset is even opened. Nothing in this lab pushes to the Hub.
#  3. **Camera keys, same mismatch the eval hit.** smolvla declares
#     `observation.images.camera1/2/3`; lerobot/libero stores `image` (agentview)
#     and `image2` (wrist). Train takes the same `--rename_map` as eval (it feeds
#     both `make_policy` and the preprocessor's rename step), so the checkpoint
#     keeps camera1/2/3 and `make lerobot.eval --policy <ckpt>` works with the
#     eval wrapper's DEFAULT rename map — no per-checkpoint override.
#  4. **/models is read-only.** The dataset is read in place from
#     /models/libero (complete v3.0 copy: meta + data + videos); everything
#     writable goes to /checkpoints (HF_HOME, output) or /data (HF_LEROBOT_HOME).
#  5. **lerobot refuses an existing output_dir** unless resuming. This script
#     checks first and exits 2 with a clear message instead of a traceback.
#  6. **torchcodec is broken in the image; decode with PyAV.** lerobot defaults
#     `dataset.video_backend` to torchcodec whenever it is importable, but the
#     image's torchcodec 0.10.0 was built against a newer torch than the base's
#     2.8.0 (`libtorchcodec_core4.so: undefined symbol
#     _ZN3c1013MessageLogger6streamB5cxx11Ev`) and there is no FFmpeg for it
#     either — the first DataLoader worker dies. PyAV 15.1 is installed and works
#     (TRAIN_VIDEO_BACKEND overrides). Eval is unaffected: it never decodes video.
#
#  7. **`--policy.path` keeps the base checkpoint's input features.** `make_policy`
#     only fills `input_features` from the dataset when the config has none, and
#     smolvla-450m's has camera1/2/3 + a (6,) state. A checkpoint trained that way
#     on the Z1 harvest would still declare camera1/2/3 and state (6,), and
#     `make isaac.eval` feeds a checkpoint by the names and shapes it declares
#     (`observation.images.harvest_camera`, state (12,)). `--dataset-features`
#     passes `--policy.type=smolvla --policy.pretrained_path=<policy>` instead:
#     a fresh config, features from the dataset, weights still from the base.
#
#  8. **ACT is trained from scratch, features from the dataset.** `--policy.type=act`,
#     no `--policy.path`, no rename map: the checkpoint declares the dataset's own
#     `observation.images.image`/`image2` + state (8,) -> action (7,), which are also
#     the LIBERO env's keys, so `make lerobot.eval` takes it with `--rename-map ''`.
#  9. **ACT's backbone would download.** lerobot builds it with torchvision
#     `ResNet18_Weights.IMAGENET1K_V1`, fetched from download.pytorch.org at train
#     and again at every load unless `$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth`
#     exists. The weights come from the manifest instead (`resnet18-imagenet`), are
#     rewritten once by `phase0-lerobot/act_prep.py backbone`, and the container runs
#     with TORCH_HOME=/checkpoints/torch. Missing manifest entry = exit 2, never a fetch.
# 10. **Suite filter and chunk length.** lerobot/libero's v3.0 episode table has no
#     task column; `phase0-lerobot/act_prep.py episodes` joins the data parquet with
#     the LIBERO benchmark's task strings (libero_spatial = 432 episodes / 52 970
#     frames, 35-47 demos per task). Normalisation stats stay the whole dataset's
#     (`meta/stats.json`). ACT's default chunk of 100 actions is most of a ~120-step
#     LIBERO-spatial episode, so the default here is chunk 50 / n_action_steps 25
#     (n_action_steps can be overridden again at eval time).
# 11. **Resume and the loss curve.** `--resume` runs `--resume=true
#     --config_path=<output>/checkpoints/last/pretrained_model/train_config.json`;
#     the log is appended, each segment starts with a marker line, and
#     `scripts/lerobot_train_curve.py` turns the log into the (step, loss) series
#     (lerobot prints rounded steps: 1K, 20K). The series is logged as an artifact,
#     five points of it as metrics.
#
# Exit codes: 0 trained, checkpoint written, metrics logged · 1 failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${LEROBOT_IMAGE:-brainstack-lerobot:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
POLICY_TYPE="${TRAIN_POLICY_TYPE:-smolvla}"
POLICY="${TRAIN_POLICY:-}"
DATASET_REPO="${TRAIN_DATASET_REPO:-lerobot/libero}"
DATASET_ROOT="${TRAIN_DATASET_ROOT:-/models/libero}"
OUTPUT="${TRAIN_OUTPUT:-}"
STEPS="${TRAIN_STEPS:-}"
BATCH="${TRAIN_BATCH:-}"
SAVE_FREQ="${TRAIN_SAVE_FREQ:-}"
LOG_FREQ="${TRAIN_LOG_FREQ:-}"
NUM_WORKERS="${TRAIN_NUM_WORKERS:-4}"
VIDEO_BACKEND="${TRAIN_VIDEO_BACKEND:-pyav}"   # see correction 6
TIMEOUT="${TRAIN_TIMEOUT:-86400}"
RUN_NAME="${TRAIN_RUN_NAME:-}"
SUITE="${TRAIN_SUITE:-}"
RESUME="${TRAIN_RESUME:-}"
CHUNK_SIZE="${TRAIN_CHUNK_SIZE:-50}"         # see correction 10
N_ACTION_STEPS="${TRAIN_N_ACTION_STEPS:-25}"
TORCH_CACHE="${TRAIN_TORCH_HOME:-/checkpoints/torch}"   # see correction 9
BACKBONE_SRC="${TRAIN_BACKBONE_SRC:-/models/resnet18-imagenet/model.safetensors}"
extra_sets=()
tags=()
steps_given=""
[[ -n "$STEPS" ]] && steps_given=1
DATASET_FEATURES="${TRAIN_DATASET_FEATURES:-}"   # see correction 7
PHASE="${TRAIN_PHASE:-4}"
# See correction 3. `-` not `:-`: TRAIN_RENAME_MAP='' passes no --rename_map.
default_rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
rename_given=""
[[ -n "${TRAIN_RENAME_MAP+x}" ]] && rename_given=1
RENAME_MAP="${TRAIN_RENAME_MAP-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --steps)       STEPS="${2:-}"; steps_given=1; shift 2 ;;
        --batch-size)  BATCH="${2:-}"; shift 2 ;;
        --output)      OUTPUT="${2:-}"; shift 2 ;;
        --save-freq)   SAVE_FREQ="${2:-}"; shift 2 ;;
        --log-freq)    LOG_FREQ="${2:-}"; shift 2 ;;
        --num-workers) NUM_WORKERS="${2:-}"; shift 2 ;;
        --policy)      POLICY="${2:-}"; shift 2 ;;
        --rename-map)  RENAME_MAP="${2:-}"; rename_given=1; shift 2 ;;
        --timeout)     TIMEOUT="${2:-}"; shift 2 ;;
        --run-name)    RUN_NAME="${2:-}"; shift 2 ;;
        --dataset-repo) DATASET_REPO="${2:-}"; shift 2 ;;
        --dataset-root) DATASET_ROOT="${2:-}"; shift 2 ;;
        --dataset-features) DATASET_FEATURES=1; shift ;;
        --phase)       PHASE="${2:-}"; shift 2 ;;
        --policy-type) POLICY_TYPE="${2:-}"; shift 2 ;;
        --suite)       SUITE="${2:-}"; shift 2 ;;
        --resume)      RESUME=1; shift ;;
        --chunk-size)  CHUNK_SIZE="${2:-}"; shift 2 ;;
        --n-action-steps) N_ACTION_STEPS="${2:-}"; shift 2 ;;
        --set)         extra_sets+=("--${2:-}"); shift 2 ;;
        --tag)         tags+=("${2:-}"); shift 2 ;;
        -h|--help)     sed -n '2,/^# Exit codes/p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
# Per-policy defaults. ACT: lerobot's own preset (AdamW, lr 1e-5, no scheduler, 100k
# steps) at batch 16 instead of 8 — about 30 passes over LIBERO-spatial's 52 970
# frames; a 591 MB checkpoint every 10k steps. Rationale in phase0-lerobot/README.md.
case "$POLICY_TYPE" in
    smolvla)
        : "${POLICY:=/models/smolvla-450m}" "${OUTPUT:=/checkpoints/phase0-lerobot/smolvla-libero}"
        : "${STEPS:=20000}" "${BATCH:=8}" "${RUN_NAME:=smolvla-libero-finetune}" "${SUITE:=all}"
        : "${SAVE_FREQ:=5000}"
        [[ -n "$rename_given" ]] || RENAME_MAP="$default_rename_map"
        ;;
    act)
        if [[ -n "$POLICY" || -n "$DATASET_FEATURES" ]]; then
            echo "--policy-type act trains from scratch: --policy / --dataset-features do not apply." >&2
            exit 2
        fi
        if [[ -n "$RENAME_MAP" ]]; then
            echo "--policy-type act keeps the dataset's camera keys: no --rename-map." >&2
            exit 2
        fi
        : "${OUTPUT:=/checkpoints/phase0-lerobot/act-libero}" "${STEPS:=100000}" "${BATCH:=16}"
        : "${SUITE:=libero_spatial}" "${SAVE_FREQ:=10000}"
        if [[ -z "$RUN_NAME" ]]; then
            if [[ "$SUITE" == all ]]; then RUN_NAME="act-libero-train"; else RUN_NAME="act-${SUITE//_/-}-train"; fi
        fi
        tags=("gate=E0" "row=act-baseline" "device=rtx5090" "${tags[@]}")
        ;;
    *) echo "--policy-type must be smolvla or act (got '$POLICY_TYPE')" >&2; exit 2 ;;
esac
case "$SUITE" in
    all|libero_spatial|libero_object|libero_goal|libero_10) ;;
    *) echo "--suite must be all, libero_spatial, libero_object, libero_goal or libero_10 (got '$SUITE')" >&2; exit 2 ;;
esac
if [[ "$POLICY_TYPE" == act && "$SUITE" == all ]]; then
    echo "warn: ACT has no language input — training it on every suite at once gives it no way to tell tasks apart beyond the scene." >&2
fi
case "${RESUME,,}" in ""|0|false|no|off) RESUME="" ;; *) RESUME=1 ;; esac
for v in CHUNK_SIZE N_ACTION_STEPS; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be a positive integer (got '${!v}')" >&2; exit 2; }
done
(( N_ACTION_STEPS <= CHUNK_SIZE )) || { echo "--n-action-steps ($N_ACTION_STEPS) must be <= --chunk-size ($CHUNK_SIZE)" >&2; exit 2; }
for kv in "${extra_sets[@]}" "${tags[@]}"; do
    [[ "$kv" == *=* ]] || { echo "--set / --tag take KEY=VALUE (got '${kv#--}')" >&2; exit 2; }
done
for v in STEPS BATCH SAVE_FREQ TIMEOUT; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be a positive integer (got '${!v}')" >&2; exit 2; }
done
[[ "$PHASE" =~ ^[0-6]$ ]] || { echo "--phase must be 0..6 (got '$PHASE')" >&2; exit 2; }
case "${DATASET_FEATURES,,}" in ""|0|false|no|off) DATASET_FEATURES="" ;; *) DATASET_FEATURES=1 ;; esac
if [[ -n "$DATASET_FEATURES" && -n "$RENAME_MAP" ]]; then
    echo "--dataset-features keeps the dataset's own camera keys: pass --rename-map '' with it." >&2
    exit 2
fi
[[ "$NUM_WORKERS" =~ ^[0-9]+$ ]] || { echo "NUM_WORKERS must be >= 0 (got '$NUM_WORKERS')" >&2; exit 2; }
# A loss reading every ~10% of the run, capped at lerobot's default 200.
if [[ -z "$LOG_FREQ" ]]; then
    LOG_FREQ=$(( STEPS / 10 )); (( LOG_FREQ < 1 )) && LOG_FREQ=1; (( LOG_FREQ > 200 )) && LOG_FREQ=200
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make lerobot.build' first." >&2
    exit 2
fi
for d in "$NAS_DATASETS" "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done
host_policy="${POLICY/#\/models/$NAS_CHECKPOINTS/models}"
host_policy="${host_policy/#\/checkpoints/$NAS_CHECKPOINTS}"
host_dataset="${DATASET_ROOT/#\/models/$NAS_CHECKPOINTS/models}"
host_dataset="${host_dataset/#\/data/$NAS_DATASETS}"
if [[ "$POLICY_TYPE" != act ]]; then
    [[ -f "$host_policy/config.json" ]] || { echo "policy $POLICY has no config.json ($host_policy) — run 'make models.pull'." >&2; exit 2; }
fi
[[ -f "$host_dataset/meta/info.json" ]] || { echo "dataset $DATASET_ROOT has no meta/info.json ($host_dataset) — run 'make models.pull' (or 'make isaac.harvest' for a sim dataset)." >&2; exit 2; }
host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
start_step=0
if [[ -n "$RESUME" ]]; then
    resume_cfg="$OUTPUT/checkpoints/last/pretrained_model/train_config.json"
    if [[ ! -f "$host_output/checkpoints/last/pretrained_model/train_config.json" ]]; then
        echo "--resume: no $resume_cfg ($host_output) — nothing to resume. Start the run without --resume." >&2
        exit 2
    fi
    last_dir="$(readlink "$host_output/checkpoints/last")"
    start_step=$(( 10#${last_dir:-0} ))
    # The resumed run logs at the SAVED config's cadence; the curve's x axis depends on it.
    saved="$(python3 -c 'import json, sys; c = json.load(open(sys.argv[1])); print(c["log_freq"], c["batch_size"], c["save_freq"])' \
                 "$host_output/checkpoints/last/pretrained_model/train_config.json" 2>/dev/null)"
    [[ -n "$saved" ]] && read -r LOG_FREQ BATCH SAVE_FREQ <<<"$saved"
elif [[ -e "$host_output" ]]; then
    echo "output $OUTPUT already exists ($host_output) — lerobot will not overwrite it." >&2
    echo "Pass --resume to continue it, --output <new dir>, or move the old run aside." >&2
    exit 2
else
    mkdir -p "$(dirname "$host_output")"
fi

if ! docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Run 'make verify' to see the host GPU state." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

prep_args=(run --rm --platform linux/amd64
           -v "$NAS_DATASETS:/data"
           -v "$NAS_CHECKPOINTS:/checkpoints"
           -v "$NAS_CHECKPOINTS/models:/models:ro"
           -v "$repo_root/phase0-lerobot/act_prep.py:/opt/act_prep.py:ro")

# Correction 9: ACT's ImageNet backbone comes from the manifest copy, never from a fetch.
if [[ "$POLICY_TYPE" == act ]]; then
    host_torch="${TORCH_CACHE/#\/checkpoints/$NAS_CHECKPOINTS}"
    backbone="hub/checkpoints/resnet18-f37072fd.pth"
    if [[ ! -s "$host_torch/$backbone" ]]; then
        host_src="${BACKBONE_SRC/#\/models/$NAS_CHECKPOINTS/models}"
        if [[ ! -f "$host_src" ]]; then
            echo "ACT backbone weights missing: $BACKBONE_SRC ($host_src) — run 'make models.pull NAME=resnet18-imagenet'." >&2
            exit 2
        fi
        echo "backbone: writing $TORCH_CACHE/$backbone from $BACKBONE_SRC"
        docker "${prep_args[@]}" "$IMAGE" python /opt/act_prep.py backbone \
            --src "$BACKBONE_SRC" --dst "$TORCH_CACHE/$backbone" 2>&1 | grep -E 'BACKBONE_OK|Error|error' >&2
        if [[ ! -s "$host_torch/$backbone" ]]; then
            echo "ACT backbone conversion failed — no $host_torch/$backbone." >&2
            exit 2
        fi
    fi
fi

# Correction 10: one suite of lerobot/libero = an explicit episode list.
episodes=""; episodes_info=""
if [[ "$SUITE" != all && -z "$RESUME" ]]; then
    sel="$(docker "${prep_args[@]}" "$IMAGE" python /opt/act_prep.py episodes \
               --root "$DATASET_ROOT" --suite "$SUITE" 2>&1)"
    episodes="$(sed -n 's/^EPISODES=//p' <<<"$sel" | tail -n1)"
    episodes_info="$(sed -n 's/^EPISODES_INFO=//p' <<<"$sel" | tail -n1)"
    if [[ ! "$episodes" =~ ^\[[0-9]+(,[0-9]+)*\]$ ]]; then
        echo "could not select the $SUITE episodes of $DATASET_ROOT:" >&2
        tail -n 5 <<<"$sel" >&2
        exit 2
    fi
fi

mkdir -p logs
log="logs/lerobot_train_$(basename "$OUTPUT").log"
curve="logs/lerobot_train_$(basename "$OUTPUT").curve.json"
if [[ "$POLICY_TYPE" == act ]]; then
    echo "policy:   ACT from scratch (chunk $CHUNK_SIZE, n_action_steps $N_ACTION_STEPS, ResNet-18 ImageNet backbone from NFS)"
else
    echo "policy:   $POLICY"
fi
echo "suite:    $SUITE${episodes_info:+  $episodes_info}"
[[ -n "$RESUME" ]] && echo "resume:   from step $start_step ($resume_cfg)"
echo "dataset:  $DATASET_REPO @ $DATASET_ROOT (read-only)"
echo "train:    $STEPS steps, batch $BATCH, save every $SAVE_FREQ, log every $LOG_FREQ"
echo "output:   $OUTPUT  (host: $host_output)"
echo "log:      $log"
if [[ "$POLICY_TYPE" == act ]]; then
    echo "features: from the dataset (--policy.type=act)"
elif [[ -n "$DATASET_FEATURES" ]]; then
    echo "features: from the dataset (--policy.type=smolvla, weights from $POLICY)"
else
    echo "cameras:  ${RENAME_MAP:-<no --rename_map — dataset keys must already match the policy>}"
fi

args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g
      -v "$NAS_DATASETS:/data"
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_LEROBOT_HOME=/data/lerobot
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e WANDB_MODE=disabled)
[[ "$POLICY_TYPE" == act ]] && args+=(-e TORCH_HOME="$TORCH_CACHE")

if [[ "$POLICY_TYPE" == act ]]; then
    train_args=(--policy.type=act --policy.chunk_size="$CHUNK_SIZE" --policy.n_action_steps="$N_ACTION_STEPS")
elif [[ -n "$DATASET_FEATURES" ]]; then
    train_args=(--policy.type=smolvla --policy.pretrained_path="$POLICY")
else
    train_args=(--policy.path="$POLICY")
fi
train_args+=(--policy.device=cuda
            --policy.push_to_hub=false
            --dataset.repo_id="$DATASET_REPO"
            --dataset.root="$DATASET_ROOT"
            --dataset.video_backend="$VIDEO_BACKEND"
            --output_dir="$OUTPUT"
            --job_name="$RUN_NAME"
            --batch_size="$BATCH"
            --steps="$STEPS"
            --save_freq="$SAVE_FREQ"
            --log_freq="$LOG_FREQ"
            --num_workers="$NUM_WORKERS"
            --wandb.enable=false)
[[ -n "$RENAME_MAP" ]] && train_args+=(--rename_map="$RENAME_MAP")
[[ -n "$episodes" ]] && train_args+=(--dataset.episodes="$episodes")
train_args+=("${extra_sets[@]}")
# Correction 11: a resumed run takes its whole config from the checkpoint; only the
# step target (when given) and explicit --set overrides are passed on top.
if [[ -n "$RESUME" ]]; then
    train_args=(--resume=true --config_path="$resume_cfg")
    [[ -n "$steps_given" ]] && train_args+=(--steps="$STEPS")
    train_args+=("${extra_sets[@]}")
fi

t0=$(date +%s)
[[ -n "$RESUME" ]] || : > "$log"
echo "=== lerobot_train segment: start_step=$start_step log_freq=$LOG_FREQ epoch=$t0 ===" >> "$log"
timeout "$TIMEOUT" docker "${args[@]}" "$IMAGE" \
    python -m lerobot.scripts.lerobot_train "${train_args[@]}" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
wall=$(( $(date +%s) - t0 ))
echo "=== lerobot_train segment end: rc=$rc wall=$wall ===" >> "$log"

# lerobot names step dirs zero-padded to the width of cfg.steps and keeps a
# relative `last` symlink to the newest one.
ckpt="$host_output/checkpoints/last/pretrained_model"
if [[ $rc -ne 0 || ! -f "$ckpt/model.safetensors" ]]; then
    echo
    if [[ $rc -eq 124 ]]; then
        echo "lerobot train: FAILED — timed out after ${TIMEOUT}s" >&2
    else
        echo "lerobot train: FAILED — exit $rc, no $ckpt/model.safetensors. Full log: $log" >&2
    fi
    exit 1
fi

# The train tracker logs `step:<N> ... loss:<x.xxx> ...` every log_freq steps;
# step uses format_big_number (1K, 20K), so read the loss off the last such line.
# The printed step is rounded, so scripts/lerobot_train_curve.py rebuilds the x axis
# from the segment markers; over a resumed run the curve covers every segment.
curve_fields="$(python3 scripts/lerobot_train_curve.py "$log" --out "$curve" | python3 -c '
import json, sys
c = json.load(sys.stdin)
pts = c["points"]
at = lambda f: pts[min(int(len(pts) * f), len(pts) - 1)][1] if pts else ""
print(c["loss_first"] if pts else "", c["loss_last"] if pts else "", len(pts),
      c["wall_all_segments_s"], len(c["segments"]), int(c["wall_all_measured"]),
      c["num_learnable_params"] or "", c["num_total_params"] or "",
      at(0.1), at(0.25), at(0.5), at(0.75), sep="|")')"
IFS='|' read -r loss_first loss_last loss_points wall_all segments wall_all_measured \
    params_learnable params_total loss_10 loss_25 loss_50 loss_75 <<<"$curve_fields"
if [[ -z "$loss_last" ]]; then
    echo "lerobot train: FAILED — checkpoint written but no 'loss:' line in $log" >&2
    exit 1
fi
step_dir="$(readlink "$host_output/checkpoints/last")"
# A resumed run's step target lives in its saved config; report what was reached.
[[ -n "$RESUME" && -z "$steps_given" ]] && STEPS=$(( 10#$step_dir ))
if [[ -n "$RESUME" ]] && (( 10#$step_dir <= start_step )); then
    echo "note: the run was already at step $start_step — no new checkpoint in this segment." >&2
fi

echo
echo "train result: train_steps=$STEPS train_loss=$loss_last (first logged $loss_first) wall=${wall}s (this segment; all $segments segment(s) ${wall_all}s)"
[[ -n "$params_total" ]] && echo "params:       $params_total total, $params_learnable learnable"
echo "loss curve:   $curve ($loss_points points)"
echo "checkpoint:   $OUTPUT/checkpoints/$step_dir/pretrained_model  (last -> $step_dir)"
if [[ "$POLICY_TYPE" == act ]]; then
    echo "eval it:      make lerobot.eval ARGS=\"--policy $OUTPUT/checkpoints/last/pretrained_model --rename-map '' --task ${SUITE/#all/libero_spatial}\""
elif [[ -n "$DATASET_FEATURES" ]]; then
    echo "eval it:      make isaac.eval ARGS=\"--policy $OUTPUT/checkpoints/$step_dir/pretrained_model --split id\"  (a Z1 harvest checkpoint)"
else
    echo "eval it:      make lerobot.eval ARGS=\"--policy $OUTPUT/checkpoints/last/pretrained_model\""
fi
if [[ -n "$DATASET_FEATURES" || "$POLICY_TYPE" == act ]]; then features_from=dataset; else features_from=policy; fi
track_extra=(--metric "wall_clock_all_segments_s=$wall_all" --metric "resume_segments=$segments"
             --metric "loss_points=$loss_points" --param "suite=$SUITE"
             --param "wall_all_segments_measured=$wall_all_measured" --artifact "$curve")
for pair in "10:$loss_10" "25:$loss_25" "50:$loss_50" "75:$loss_75"; do
    [[ -n "${pair#*:}" ]] && track_extra+=(--metric "train_loss_at_${pair%%:*}pct=${pair#*:}")
done
[[ -n "$params_total" ]] && track_extra+=(--metric "params_total=$params_total" --metric "params_learnable=$params_learnable")
[[ -n "$episodes_info" ]] && track_extra+=(--param "episodes=$episodes_info")
if [[ "$POLICY_TYPE" == act ]]; then
    finetuned=false
    track_extra+=(--param "policy_type=act" --param "chunk_size=$CHUNK_SIZE" --param "n_action_steps=$N_ACTION_STEPS"
                  --param "language_conditioned=false")
else
    finetuned=true
fi
for t in "${tags[@]}"; do track_extra+=(--tag "$t"); done
scripts/track.sh log \
    --run-name "$RUN_NAME" --phase "$PHASE" --status pass \
    --metric "train_steps=$STEPS" --metric "train_loss=$loss_last" \
    --metric "train_loss_first=$loss_first" --metric "wall_clock_s=$wall" \
    "${track_extra[@]}" \
    --param "policy=${POLICY:-act (from scratch)}" --param "dataset=$DATASET_REPO" \
    --param "dataset_root=$DATASET_ROOT" --param "batch_size=$BATCH" \
    --param "checkpoint=$OUTPUT/checkpoints/$step_dir/pretrained_model" \
    --param "rename_map=${RENAME_MAP:-none}" --param "finetuned=$finetuned" \
    --param "features_from=$features_from" \
    || echo "warn: tracking log failed — the checkpoint above still stands." >&2

echo
echo "TRAIN_OK: $STEPS steps trained, checkpoint written, metrics recorded"
exit 0
