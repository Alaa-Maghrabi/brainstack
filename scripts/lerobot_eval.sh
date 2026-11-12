#!/usr/bin/env bash
#
# Closed-loop LIBERO evaluation of a SmolVLA policy — the first time anything in
# this repo drives a VLA in a loop rather than doing one open-loop forward pass.
#
#   scripts/lerobot_eval.sh [--policy PATH] [--task libero_spatial] [--episodes N]
#                           [--batch-size N] [--output DIR] [--timeout SEC]
#                           [--rename-map JSON] [--run-name NAME]
#                           [--mujoco-gl egl|osmesa]
#
# Default (no --policy, or --policy /models/smolvla-450m): the un-finetuned
# baseline, tracked as `smolvla-libero-closed-loop` with finetuned=false. Any other
# --policy (e.g. a `make lerobot.train` checkpoint) is tracked as
# `smolvla-libero-finetuned-eval` with finetuned=true, and defaults its output to
# .../eval/smolvla-libero-finetuned so it never overwrites the baseline's files.
#
# --mujoco-gl osmesa renders LIBERO on the CPU. lerobot builds one env PER TASK
# (libero_spatial = 10) even at batch 1, and each EGL context lives on the GPU;
# with llama-server holding ~26 GB of the 5090 that alone OOMs the policy load
# (t_95202482). OSMesa is slower but takes no VRAM. Default stays egl.
#
# This is the command phase0-lerobot/README.md documented and never ran. The first
# three corrections came from reading the installed lerobot 0.4.4; the fourth came
# from actually running it (t_49f8029d):
#
#  1. **The module is `lerobot.scripts.lerobot_eval`, not `lerobot.scripts.eval`.**
#     0.4.4 renamed every script to a `lerobot_*` prefix (console script:
#     `lerobot-eval`). The documented command dies instantly with
#     "No module named lerobot.scripts.eval".
#  2. **`eval.batch_size` must be <= `eval.n_episodes`.** `EvalConfig.__post_init__`
#     raises otherwise, and the default batch size is 50 — so `--eval.n_episodes=5`
#     alone is a crash. This script always passes both.
#  3. **The baseline has no fine-tune to point at.** M1 has not run, so
#     `--policy.path` defaults to the pretrained `/models/smolvla-450m`.
#     A near-zero success rate is the EXPECTED result there: SmolVLA base has not
#     been trained on LIBERO. That number is still the baseline M4 must beat, and
#     recording it honestly is the point.
#  4. **The camera keys do not line up, and lerobot refuses to guess.** The first
#     real run of this script died in `make_policy` before a single step:
#
#       ValueError: Feature mismatch between dataset/environment and policy config.
#       - Missing features: ['observation.images.camera1', '...camera2', '...camera3']
#       - Extra features: ['observation.images.image', 'observation.images.image2']
#
#     smolvla-450m's config.json declares camera1/2/3; lerobot's LIBERO env offers
#     `image` (agentview) and `image2` (wrist). `validate_visual_features_consistency`
#     accepts either direction as a SUBSET, so mapping the two the env has onto
#     camera1/camera2 passes and camera3 is simply unused. EVAL_RENAME_MAP overrides
#     it for a policy with different keys; empty disables the flag entirely.
#
# Exit codes: 0 the eval ran and a success rate was recorded · 1 it failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${LEROBOT_IMAGE:-brainstack-lerobot:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
BASELINE_POLICY="/models/smolvla-450m"
POLICY="${EVAL_POLICY:-$BASELINE_POLICY}"
TASK="${EVAL_TASK:-libero_spatial}"
EPISODES="${EVAL_EPISODES:-5}"
BATCH="${EVAL_BATCH:-}"
OUTPUT="${EVAL_OUTPUT:-}"
RUN_NAME="${EVAL_RUN_NAME:-}"
MUJOCO_GL="${EVAL_MUJOCO_GL:-egl}"
TIMEOUT="${EVAL_TIMEOUT:-5400}"
# See correction 4 above. LIBERO's two cameras -> the first two the policy declares.
# `-` not `:-`, so EVAL_RENAME_MAP='' means "pass no --rename_map at all".
default_rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
RENAME_MAP="${EVAL_RENAME_MAP-$default_rename_map}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy)     POLICY="${2:-}"; shift 2 ;;
        --task)       TASK="${2:-}"; shift 2 ;;
        --episodes)   EPISODES="${2:-}"; shift 2 ;;
        --batch-size) BATCH="${2:-}"; shift 2 ;;
        --output)     OUTPUT="${2:-}"; shift 2 ;;
        --timeout)    TIMEOUT="${2:-}"; shift 2 ;;
        --rename-map) RENAME_MAP="${2:-}"; shift 2 ;;
        --run-name)   RUN_NAME="${2:-}"; shift 2 ;;
        --mujoco-gl)  MUJOCO_GL="${2:-}"; shift 2 ;;
        -h|--help)    sed -n '2,51p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
case "$MUJOCO_GL" in egl|osmesa) ;; *) echo "--mujoco-gl must be egl or osmesa" >&2; exit 2 ;; esac
# Baseline vs. fine-tuned: decides the tracked run name, the finetuned param and
# the default output dir. Explicit --run-name / --output win.
if [[ "${POLICY%/}" == "$BASELINE_POLICY" ]]; then
    finetuned=false
    [[ -n "$RUN_NAME" ]] || RUN_NAME="smolvla-libero-closed-loop"
    [[ -n "$OUTPUT" ]] || OUTPUT="/checkpoints/phase0-lerobot/eval/smolvla-libero-baseline"
else
    finetuned=true
    [[ -n "$RUN_NAME" ]] || RUN_NAME="smolvla-libero-finetuned-eval"
    [[ -n "$OUTPUT" ]] || OUTPUT="/checkpoints/phase0-lerobot/eval/smolvla-libero-finetuned"
fi
# See correction 2 above.
[[ -n "$BATCH" ]] || BATCH="$EPISODES"
if (( BATCH > EPISODES )); then
    echo "eval.batch_size ($BATCH) must be <= eval.n_episodes ($EPISODES)" >&2
    exit 2
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make lerobot.build' first." >&2
    exit 2
fi
for d in "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done
if [[ ! -d "$NAS_CHECKPOINTS/models/libero" || ! -d "$NAS_CHECKPOINTS/models/libero-assets" ]]; then
    echo "LIBERO or its assets are missing from NFS — run 'make models.pull'." >&2
    exit 2
fi

# A closed-loop LIBERO eval is a rendering simulator plus a 450M policy per step.
# On CPU it is not slow, it is useless, so this is a hard failure.
if ! docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Run 'make verify' to see the host GPU state." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
mkdir -p logs
log="logs/lerobot_eval_$(basename "$OUTPUT").log"
echo "policy:   $POLICY  (finetuned=$finetuned, run $RUN_NAME)"
echo "env:      libero / $TASK · $EPISODES episodes, batch $BATCH"
echo "output:   $OUTPUT  (host: $host_output)"
echo "log:      $log"
echo "render:   MUJOCO_GL=$MUJOCO_GL"
echo "cameras:  ${RENAME_MAP:-<no --rename_map — the env keys must already match the policy>}"

args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g
      -v "$NAS_DATASETS:/data"
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_LEROBOT_HOME=/data/lerobot
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e TORCH_HOME=/checkpoints/torch
      -e MUJOCO_GL="$MUJOCO_GL")
[[ "$MUJOCO_GL" == osmesa ]] && args+=(-e PYOPENGL_PLATFORM=osmesa)

eval_args=(--policy.path="$POLICY"
           --policy.device=cuda
           --env.type=libero
           --env.task="$TASK"
           --eval.n_episodes="$EPISODES"
           --eval.batch_size="$BATCH"
           --output_dir="$OUTPUT")
[[ -n "$RENAME_MAP" ]] && eval_args+=(--rename_map="$RENAME_MAP")

timeout "$TIMEOUT" docker "${args[@]}" "$IMAGE" \
    python -m lerobot.scripts.lerobot_eval "${eval_args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}

info="$host_output/eval_info.json"
if [[ $rc -ne 0 || ! -f "$info" ]]; then
    echo
    if [[ $rc -eq 124 ]]; then
        echo "lerobot eval: FAILED — timed out after ${TIMEOUT}s" >&2
    else
        echo "lerobot eval: FAILED — exit $rc, no $info written. Full log: $log" >&2
    fi
    exit 1
fi

metrics="$(python3 - "$info" "$EPISODES" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
# 0.4.4 writes {"per_task": [...], "per_group": {...}, "overall": {...}}. The key
# was "aggregated" when this was written from the docs; "overall" is what the
# installed version actually produces, and reading the file rather than the docs
# is the whole reason this parser exists. Both are accepted.
agg = info.get("overall") or info.get("aggregated") or {}
if "pc_success" not in agg:
    print(f"eval_info.json has no overall.pc_success (top-level keys: "
          f"{sorted(info)})", file=sys.stderr)
    sys.exit(3)
# MILESTONES.md defines libero_success_rate as a fraction 0-1; lerobot reports a
# percentage. Converting here is what keeps the gate metric comparable.
rate = agg["pc_success"] / 100.0
# --episodes is per TASK: 5 over libero_spatial's 10 tasks is 50 rollouts. Log
# what the run actually did, not what was asked for.
episodes = agg.get("n_episodes", int(sys.argv[2]))
print(f"SUCCESS_RATE={rate:.4f}")
print(f"EPISODES={episodes}")
out = [f"--metric=libero_success_rate={rate:.4f}",
       f"--metric=episodes={episodes}"]
if "avg_sum_reward" in agg:
    out.append(f"--metric=avg_sum_reward={agg['avg_sum_reward']:.4f}")
if "eval_s" in agg:
    out.append(f"--metric=eval_seconds={agg['eval_s']:.1f}")
if isinstance(info.get("per_task"), list):
    out.append(f"--metric=tasks={len(info['per_task'])}")
print("METRICS=" + " ".join(out))
PY
)"
if [[ $? -ne 0 ]]; then
    echo "lerobot eval: FAILED — could not read a success rate out of $info" >&2
    exit 1
fi
rate="$(sed -n 's/^SUCCESS_RATE=//p' <<<"$metrics")"
ran_episodes="$(sed -n 's/^EPISODES=//p' <<<"$metrics")"
metric_args="$(sed -n 's/^METRICS=//p' <<<"$metrics")"

echo
echo "closed-loop result: libero_success_rate=$rate over $ran_episodes episodes ($TASK)"
echo "eval_info.json:     $info"
# shellcheck disable=SC2086
scripts/track.sh log \
    --run-name "$RUN_NAME" --phase 4 --status pass \
    $metric_args \
    --param "policy=$POLICY" --param "env=libero/$TASK" \
    --param "closed_loop=true" --param "finetuned=$finetuned" \
    || echo "warn: tracking log failed — the eval result above still stands." >&2

echo
echo "EVAL_OK: closed-loop eval completed, success rate recorded"
exit 0
