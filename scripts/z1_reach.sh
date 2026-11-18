#!/usr/bin/env bash
#
# Host wrapper for the Z1 + gripper differential-IK reach check (isaaclab/z1_reach_check.py,
# env Brainstack-Reach-Z1-IK-Rel-v0) on the Isaac Lab image. GPU: a detached job, one at a time:
#
#   robolab-job start z1-reach --gpu --dir <repo> -- make isaaclab.z1.reach ARGS="--label smoke"
#
#   scripts/z1_reach.sh [--num-envs N] [--rounds R] [--reach-steps N] [--grip-steps N]
#                       [--seed S] [--min-rate F] [--label NAME] [--log] [--task-id T]
#                       [--trace] [--video] [--timeout SEC] [--dry-run]
#       Runs from the TREE (isaaclab/ + isaac/ bind-mounted read-only, no image rebuild).
#       Summary JSON -> $NAS_CHECKPOINTS/isaaclab/z1/reach/<label>_seed<S>.json
#       (/checkpoints/... in the container). Success = Z1_REACH_OK in the output.
#       --trace: per-step errors + jaw angle of the first 4 envs -> <label>_seed<S>.trace.json;
#       --video: also the Kit camera on env 0 -> <label>_seed<S>.mp4 (isaaclab/rollout.py).
#       --log: on success AND failure, log the run to MLflow synergy/w1/z1-reach-ik
#       through scripts/track.sh (tags: git commit, split=none, seed, prereg=none).
#
# Exit codes: 0 ok · 1 the run failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

usage() { sed -n '2,19p' "$0"; }

NUM_ENVS=32
ROUNDS=2
REACH_STEPS=120
GRIP_STEPS=30
SEED=0
MIN_RATE=""
LABEL="reach"
LOG=0
TASK_ID=""
TIMEOUT="${Z1_REACH_TIMEOUT:-1800}"
DRY_RUN=0
rollout_flags=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --num-envs|--num_envs) NUM_ENVS="${2:-}"; shift 2 ;;
        --rounds)      ROUNDS="${2:-}"; shift 2 ;;
        --reach-steps) REACH_STEPS="${2:-}"; shift 2 ;;
        --grip-steps)  GRIP_STEPS="${2:-}"; shift 2 ;;
        --seed)        SEED="${2:-}"; shift 2 ;;
        --min-rate)    MIN_RATE="${2:-}"; shift 2 ;;
        --label)       LABEL="${2:-}"; shift 2 ;;
        --log)         LOG=1; shift ;;
        --trace|--video) rollout_flags+=("$1"); shift ;;
        --task-id)     TASK_ID="${2:-}"; shift 2 ;;
        --timeout)     TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
for v in "$NUM_ENVS" "$ROUNDS" "$REACH_STEPS" "$GRIP_STEPS" "$SEED" "$TIMEOUT"; do
    [[ "$v" =~ ^[0-9]+$ ]] || { echo "not a non-negative integer: '$v'" >&2; exit 2; }
done
[[ "$NUM_ENVS" -gt 0 && "$ROUNDS" -gt 0 && "$REACH_STEPS" -gt 0 && "$TIMEOUT" -gt 0 ]] \
    || { echo "--num-envs, --rounds, --reach-steps and --timeout must be > 0" >&2; exit 2; }
[[ -z "$MIN_RATE" || "$MIN_RATE" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] \
    || { echo "--min-rate must be in [0, 1] (got '$MIN_RATE')" >&2; exit 2; }
[[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--label must be [A-Za-z0-9_-]+ (got '$LABEL')" >&2; exit 2; }

commit="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git status --porcelain -- isaaclab isaac/z1_urdf.py isaac/push_task.py isaac/assets/z1 2>/dev/null)" ]]; then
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
out_rel="isaaclab/z1/reach/${LABEL}_seed${SEED}.json"
name="brainstack-z1-reach"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro"
      -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for c in "${caches[@]}"; do args+=(-v "$c"); done
script=(/opt/brainstack-tree/isaaclab/z1_reach_check.py --headless
        --num_envs "$NUM_ENVS" --rounds "$ROUNDS" --reach-steps "$REACH_STEPS"
        --grip-steps "$GRIP_STEPS" --seed "$SEED" --out "/checkpoints/$out_rel")
[[ -n "$MIN_RATE" ]] && script+=(--min-rate "$MIN_RATE")
script+=("${rollout_flags[@]}")
args+=("$IMAGE" "${script[@]}")
marker="Z1_REACH_OK"
echo "z1 reach: envs=$NUM_ENVS rounds=$ROUNDS reach_steps=$REACH_STEPS grip_steps=$GRIP_STEPS seed=$SEED commit=$commit"
echo "          summary -> $NAS_CHECKPOINTS/$out_rel"

log_cmd=(python3 scripts/z1_reach_track.py --commit "$commit" --label "$LABEL")
[[ -n "$TASK_ID" ]] && log_cmd+=(--task-id "$TASK_ID")

if [[ $DRY_RUN -eq 1 ]]; then
    printf 'dry run: docker'; printf ' %q' "${args[@]}"; printf '\n'
    if [[ $LOG -eq 1 ]]; then printf 'dry run: then'; printf ' %q' "${log_cmd[@]}" "logs/z1_reach_${LABEL}.log"; printf '\n'; fi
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
log="logs/z1_reach_${LABEL}.log"
echo "log:   $log"
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}

ok=0
if [[ $rc -eq 0 ]] && grep -q "^$marker" "$log"; then ok=1; fi
if [[ $LOG -eq 1 ]]; then
    if grep -q '^Z1_REACH_TRACKING: ' "$log"; then
        "${log_cmd[@]}" "$log" || echo "z1 reach: MLflow logging FAILED (the run's verdict stands)" >&2
    else
        echo "z1 reach: no Z1_REACH_TRACKING line — nothing to log" >&2
    fi
fi
echo
if [[ $ok -eq 1 ]]; then
    echo "z1 reach: OK ($marker)"
    exit 0
fi
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "z1 reach: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "z1 reach: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
