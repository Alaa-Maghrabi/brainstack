#!/usr/bin/env bash
#
# Host wrapper for Pilot B step 2 (isaaclab/executor_distill.py) on the Isaac Lab image. GPU:
# a detached job, one at a time:
#
#   robolab-job start exec-distill --gpu --dir <repo> -- make isaaclab.exec.distill ARGS="..."
#
#   scripts/executor_distill.sh train --teacher transport=/checkpoints/<x>.pt
#                                     --teacher tilt=/checkpoints/<y>.pt [--label NAME]
#                                     [--num-envs 4096] [--iterations 10] [--chunks 14]
#                                     [--train-steps 4000] [--batch-size 1024] [--seed 0]
#       DAgger of the two teachers (sha256 = their isaaclab/README.md rows, D36 / D37) into ONE
#       executor (D26 defaults), split train. -> $NAS_CHECKPOINTS/isaaclab/executor/distill/
#       <label>/{executor.pt,distill.json}, log logs/executor_distill.log.
#       Success = EXECUTOR_DISTILL_OK.
#   scripts/executor_distill.sh eval --primitive transport|tilt --executor /checkpoints/<x>.pt
#                                    --executor-sha256 HEX [--episodes 4096] [--seed 1000000]
#       The executor alone on one primitive, val reset of primitive_eval, off-axis columns.
#       -> <executor dir>/eval_<primitive>_seed<S>_n<N>.{json,npz},
#       log logs/executor_eval_<primitive>.log. Success = EXECUTOR_EVAL_OK.
#   [--timeout SEC] [--dry-run] for both.
#
# Teacher paths are container paths (/checkpoints = $NAS_CHECKPOINTS). Runs from the TREE
# (isaaclab/, isaac/, synergy/ bind-mounted read-only). Seeds outside train / val are refused.
# Exit codes: 0 ok · 1 the run failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

usage() { sed -n '2,25p' "$0"; }

MODE="${1:-}"
[[ $MODE == train || $MODE == eval ]] || { usage >&2; exit 2; }
shift
TEACHERS=()
LABEL="run"
NUM_ENVS=4096
ITERATIONS=10
CHUNKS=14
TRAIN_STEPS=4000
BATCH=1024
SEED=""
PRIMITIVE=""
EXECUTOR=""
EXECUTOR_SHA=""
EPISODES=4096
TIMEOUT="${EXECUTOR_DISTILL_TIMEOUT:-10800}"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --teacher)     TEACHERS+=("${2:-}"); shift 2 ;;
        --label)       LABEL="${2:-}"; shift 2 ;;
        --num-envs|--num_envs) NUM_ENVS="${2:-}"; shift 2 ;;
        --iterations)  ITERATIONS="${2:-}"; shift 2 ;;
        --chunks)      CHUNKS="${2:-}"; shift 2 ;;
        --train-steps) TRAIN_STEPS="${2:-}"; shift 2 ;;
        --batch-size)  BATCH="${2:-}"; shift 2 ;;
        --seed)        SEED="${2:-}"; shift 2 ;;
        --primitive)   PRIMITIVE="${2:-}"; shift 2 ;;
        --executor)    EXECUTOR="${2:-}"; shift 2 ;;
        --executor-sha256) EXECUTOR_SHA="${2:-}"; shift 2 ;;
        --episodes)    EPISODES="${2:-}"; shift 2 ;;
        --timeout)     TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

for v in "$NUM_ENVS" "$ITERATIONS" "$CHUNKS" "$TRAIN_STEPS" "$BATCH" "$EPISODES" "$TIMEOUT"; do
    [[ "$v" =~ ^[0-9]+$ && "$v" -gt 0 ]] || { echo "not a positive integer: '$v'" >&2; exit 2; }
done
if [[ $MODE == train ]]; then
    [[ -n $SEED ]] || SEED=0
    [[ ${#TEACHERS[@]} -eq 2 ]] || { echo "train needs --teacher transport=PATH and --teacher tilt=PATH" >&2; exit 2; }
    for t in "${TEACHERS[@]}"; do
        [[ "$t" =~ ^(transport|tilt)=/checkpoints/[A-Za-z0-9_./:-]+\.pt$ ]] || {
            echo "--teacher must be transport|tilt=/checkpoints/<path>.pt (got '$t')" >&2; exit 2; }
    done
    [[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--label must be [A-Za-z0-9_-]+ (got '$LABEL')" >&2; exit 2; }
else
    [[ -n $SEED ]] || SEED=1000000
    case "$PRIMITIVE" in transport|tilt) ;; *) echo "--primitive must be transport or tilt" >&2; exit 2 ;; esac
    [[ "$EXECUTOR" =~ ^/checkpoints/[A-Za-z0-9_./-]+\.pt$ ]] || { echo "--executor must be /checkpoints/<path>.pt (got '$EXECUTOR')" >&2; exit 2; }
    [[ "$EXECUTOR_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "--executor-sha256 must be 64 hex digits" >&2; exit 2; }
fi
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "--seed must be a non-negative integer (got '$SEED')" >&2; exit 2; }
# synergy/splits.py: train [0, 1e6), val [1e6, 2e6); everything above is calib or a test split.
if [[ "$SEED" -ge 2000000 ]]; then
    echo "--seed $SEED is outside the train and val blocks: calib and test splits are never used here" >&2; exit 2
fi
if [[ $MODE == eval && "$SEED" -lt 1000000 ]]; then
    echo "eval --seed $SEED is a train seed: the executor is scored on val (1000000..)" >&2; exit 2
fi

commit="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git status --porcelain -- isaaclab synergy isaac/z1_urdf.py 2>/dev/null)" ]]; then
    commit="${commit}-dirty"
fi

caches=(
    brainstack-isaaclab-cache:/isaac-sim/.cache
    brainstack-isaaclab-compute-cache:/isaac-sim/.nv/ComputeCache
    brainstack-isaaclab-logs:/isaac-sim/.nvidia-omniverse/logs
    brainstack-isaaclab-config:/isaac-sim/.nvidia-omniverse/config
    brainstack-isaaclab-data:/isaac-sim/.local/share/ov/data
    brainstack-isaaclab-pkg:/isaac-sim/.local/share/ov/pkg
    brainstack-isaaclab-hub:/var/cache/hub
    brainstack-isaaclab-kitcache:/isaac-sim/kit/cache
)
TREE=/opt/brainstack-tree
name="brainstack-executor-$MODE"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for c in "${caches[@]}"; do args+=(-v "$c"); done
args+=("$IMAGE" "$TREE/isaaclab/executor_distill.py" --headless --mode "$MODE" --seed "$SEED" --commit "$commit")
if [[ $MODE == train ]]; then
    out_dir="/checkpoints/isaaclab/executor/distill/$LABEL"
    for t in "${TEACHERS[@]}"; do args+=(--teacher "$t"); done
    args+=(--out-dir "$out_dir" --num_envs "$NUM_ENVS" --iterations "$ITERATIONS" --chunks "$CHUNKS"
           --train-steps "$TRAIN_STEPS" --batch-size "$BATCH")
    marker="EXECUTOR_DISTILL_OK"
    log="logs/executor_distill.log"
    echo "executor distill: teachers=${TEACHERS[*]} num_envs=$NUM_ENVS iterations=$ITERATIONS chunks=$CHUNKS train_steps=$TRAIN_STEPS batch=$BATCH seed=$SEED commit=$commit"
    echo "                  -> $out_dir"
else
    out="$(dirname "$EXECUTOR")/eval_${PRIMITIVE}_seed${SEED}_n${EPISODES}.json"
    args+=(--primitive "$PRIMITIVE" --executor "$EXECUTOR" --executor-sha256 "$EXECUTOR_SHA"
           --episodes "$EPISODES" --out "$out")
    marker="EXECUTOR_EVAL_OK"
    log="logs/executor_eval_${PRIMITIVE}.log"
    echo "executor eval: primitive=$PRIMITIVE executor=$EXECUTOR episodes=$EPISODES seed=$SEED commit=$commit"
    echo "               -> $out"
fi

if [[ $DRY_RUN -eq 1 ]]; then
    printf 'dry run: docker'; printf ' %q' "${args[@]}"; printf '\n'
    exit 0
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make isaaclab.build' first." >&2
    exit 2
fi
if [[ ! -d "$NAS_CHECKPOINTS" ]]; then
    echo "$NAS_CHECKPOINTS missing (NFS not mounted?)" >&2
    exit 2
fi

mkdir -p logs
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
{
    echo "EXECUTOR_${MODE^^}_WALL_S: $(( $(date +%s) - t0 ))"
    echo "EXECUTOR_${MODE^^}_RUN: mode=$MODE commit=$commit seed=$SEED primitive=${PRIMITIVE:-both}"
} | tee -a "$log"

# The marker, not the exit code: Kit exits 0 after complaining often enough.
if [[ $rc -eq 0 ]] && grep -aq "^$marker" "$log"; then
    echo
    echo "executor $MODE: OK ($marker)"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "executor $MODE: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "executor $MODE: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
