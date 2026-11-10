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
# Exit codes: 0 trained, checkpoint written, metrics logged · 1 failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${LEROBOT_IMAGE:-brainstack-lerobot:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
POLICY="${TRAIN_POLICY:-/models/smolvla-450m}"
DATASET_REPO="${TRAIN_DATASET_REPO:-lerobot/libero}"
DATASET_ROOT="${TRAIN_DATASET_ROOT:-/models/libero}"
OUTPUT="${TRAIN_OUTPUT:-/checkpoints/phase0-lerobot/smolvla-libero}"
STEPS="${TRAIN_STEPS:-20000}"
BATCH="${TRAIN_BATCH:-8}"
SAVE_FREQ="${TRAIN_SAVE_FREQ:-5000}"
LOG_FREQ="${TRAIN_LOG_FREQ:-}"
NUM_WORKERS="${TRAIN_NUM_WORKERS:-4}"
VIDEO_BACKEND="${TRAIN_VIDEO_BACKEND:-pyav}"   # see correction 6
TIMEOUT="${TRAIN_TIMEOUT:-86400}"
RUN_NAME="${TRAIN_RUN_NAME:-smolvla-libero-finetune}"
DATASET_FEATURES="${TRAIN_DATASET_FEATURES:-}"   # see correction 7
PHASE="${TRAIN_PHASE:-4}"
# See correction 3. `-` not `:-`: TRAIN_RENAME_MAP='' passes no --rename_map.
default_rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
RENAME_MAP="${TRAIN_RENAME_MAP-$default_rename_map}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --steps)       STEPS="${2:-}"; shift 2 ;;
        --batch-size)  BATCH="${2:-}"; shift 2 ;;
        --output)      OUTPUT="${2:-}"; shift 2 ;;
        --save-freq)   SAVE_FREQ="${2:-}"; shift 2 ;;
        --log-freq)    LOG_FREQ="${2:-}"; shift 2 ;;
        --num-workers) NUM_WORKERS="${2:-}"; shift 2 ;;
        --policy)      POLICY="${2:-}"; shift 2 ;;
        --rename-map)  RENAME_MAP="${2:-}"; shift 2 ;;
        --timeout)     TIMEOUT="${2:-}"; shift 2 ;;
        --run-name)    RUN_NAME="${2:-}"; shift 2 ;;
        --dataset-repo) DATASET_REPO="${2:-}"; shift 2 ;;
        --dataset-root) DATASET_ROOT="${2:-}"; shift 2 ;;
        --dataset-features) DATASET_FEATURES=1; shift ;;
        --phase)       PHASE="${2:-}"; shift 2 ;;
        -h|--help)     sed -n '2,56p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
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
[[ -f "$host_policy/config.json" ]] || { echo "policy $POLICY has no config.json ($host_policy) — run 'make models.pull'." >&2; exit 2; }
[[ -f "$host_dataset/meta/info.json" ]] || { echo "dataset $DATASET_ROOT has no meta/info.json ($host_dataset) — run 'make models.pull' (or 'make isaac.harvest' for a sim dataset)." >&2; exit 2; }
host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
if [[ -e "$host_output" ]]; then
    echo "output $OUTPUT already exists ($host_output) — lerobot will not overwrite it." >&2
    echo "Pass --output <new dir>, or move the old run aside." >&2
    exit 2
fi
mkdir -p "$(dirname "$host_output")"

if ! docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Run 'make verify' to see the host GPU state." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

mkdir -p logs
log="logs/lerobot_train_$(basename "$OUTPUT").log"
echo "policy:   $POLICY"
echo "dataset:  $DATASET_REPO @ $DATASET_ROOT (read-only)"
echo "train:    $STEPS steps, batch $BATCH, save every $SAVE_FREQ, log every $LOG_FREQ"
echo "output:   $OUTPUT  (host: $host_output)"
echo "log:      $log"
if [[ -n "$DATASET_FEATURES" ]]; then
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

if [[ -n "$DATASET_FEATURES" ]]; then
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

t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" "$IMAGE" \
    python -m lerobot.scripts.lerobot_train "${train_args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
wall=$(( $(date +%s) - t0 ))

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
losses="$(sed -n 's/.*step:\([0-9.]*[KMB]\?\) .* loss:\([0-9.]*\) .*/\2/p' "$log")"
loss_last="$(tail -n1 <<<"$losses")"
loss_first="$(head -n1 <<<"$losses")"
if [[ -z "$loss_last" ]]; then
    echo "lerobot train: FAILED — checkpoint written but no 'loss:' line in $log" >&2
    exit 1
fi
step_dir="$(readlink "$host_output/checkpoints/last")"

echo
echo "train result: train_steps=$STEPS train_loss=$loss_last (first logged $loss_first) wall=${wall}s"
echo "checkpoint:   $OUTPUT/checkpoints/$step_dir/pretrained_model  (last -> $step_dir)"
if [[ -n "$DATASET_FEATURES" ]]; then
    echo "eval it:      make isaac.eval ARGS=\"--policy $OUTPUT/checkpoints/$step_dir/pretrained_model --split id\"  (a Z1 harvest checkpoint)"
else
    echo "eval it:      make lerobot.eval ARGS=\"--policy $OUTPUT/checkpoints/last/pretrained_model\""
fi
if [[ -n "$DATASET_FEATURES" ]]; then features_from=dataset; else features_from=policy; fi
scripts/track.sh log \
    --run-name "$RUN_NAME" --phase "$PHASE" --status pass \
    --metric "train_steps=$STEPS" --metric "train_loss=$loss_last" \
    --metric "train_loss_first=$loss_first" --metric "wall_clock_s=$wall" \
    --param "policy=$POLICY" --param "dataset=$DATASET_REPO" \
    --param "dataset_root=$DATASET_ROOT" --param "batch_size=$BATCH" \
    --param "checkpoint=$OUTPUT/checkpoints/$step_dir/pretrained_model" \
    --param "rename_map=${RENAME_MAP:-none}" --param "finetuned=true" \
    --param "features_from=$features_from" \
    || echo "warn: tracking log failed — the checkpoint above still stands." >&2

echo
echo "TRAIN_OK: $STEPS steps trained, checkpoint written, metrics recorded"
exit 0
