#!/usr/bin/env bash
#
# Host wrapper for the state-restore fidelity check of the executor's teacher adapter
# (isaaclab/executor_restore_check.py) on the Isaac Lab image. GPU: a detached job, one at
# a time:
#
#   robolab-job start exec-restore --gpu --dir <repo> -- make isaaclab.exec.check PRIM=transport
#
#   scripts/executor_check.sh --primitive transport|tilt [--num-envs 4096] [--seed 0]
#                             [--warm-steps 32] [--amplitude 1.0] [--label NAME]
#                             [--timeout SEC] [--dry-run]
#       Snapshot, 16 steps, restore, read back, the same 16 steps again, restore: at the
#       reset and after the warm steps; plus the rebuilt teacher input against the env's own
#       observation. Tolerances: isaaclab/executor_teacher.py (committed before any run).
#       Summary -> $NAS_CHECKPOINTS/isaaclab/executor/restore/<primitive>_<label>_seed<S>.json,
#       log -> logs/executor_restore_<primitive>.log. Success = EXECUTOR_RESTORE_OK.
#
# No policy, no training, no pour or wipe scene. Runs from the TREE (isaaclab/, isaac/ and
# synergy/ bind-mounted read-only). Seeds outside the train and val blocks are refused.
# Exit codes: 0 ok · 1 the check failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

usage() { sed -n '2,21p' "$0"; }

PRIMITIVE=""
NUM_ENVS=4096
SEED=0
WARM_STEPS=32
AMPLITUDE=1.0
LABEL="check"
TIMEOUT="${EXECUTOR_CHECK_TIMEOUT:-1800}"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --primitive)  PRIMITIVE="${2:-}"; shift 2 ;;
        --num-envs|--num_envs) NUM_ENVS="${2:-}"; shift 2 ;;
        --seed)       SEED="${2:-}"; shift 2 ;;
        --warm-steps) WARM_STEPS="${2:-}"; shift 2 ;;
        --amplitude)  AMPLITUDE="${2:-}"; shift 2 ;;
        --label)      LABEL="${2:-}"; shift 2 ;;
        --timeout)    TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)    DRY_RUN=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$PRIMITIVE" in
    transport) TASK="Isaac-Synergy-Transport-Franka-v0" ;;
    tilt)      TASK="Isaac-Synergy-Tilt-Franka-v0" ;;
    *) echo "--primitive must be transport or tilt (got '$PRIMITIVE'); make ... PRIM=transport" >&2; exit 2 ;;
esac
for v in "$NUM_ENVS" "$TIMEOUT"; do
    [[ "$v" =~ ^[0-9]+$ && "$v" -gt 0 ]] || { echo "not a positive integer: '$v'" >&2; exit 2; }
done
for v in "$SEED" "$WARM_STEPS"; do
    [[ "$v" =~ ^[0-9]+$ ]] || { echo "not a non-negative integer: '$v'" >&2; exit 2; }
done
[[ "$AMPLITUDE" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "--amplitude must be a number (got '$AMPLITUDE')" >&2; exit 2; }
# synergy/splits.py: train [0, 1e6), val [1e6, 2e6); everything above is calib or a test split.
if [[ "$SEED" -ge 2000000 ]]; then
    echo "--seed $SEED is outside the train and val blocks: calib and test splits are never used here (PLAN.md 3 rule 4)" >&2; exit 2
fi
[[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--label must be [A-Za-z0-9_-]+ (got '$LABEL')" >&2; exit 2; }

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
name="brainstack-executor-restore"
out_rel="isaaclab/executor/restore/${PRIMITIVE}_${LABEL}_seed${SEED}.json"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for c in "${caches[@]}"; do args+=(-v "$c"); done
args+=("$IMAGE" "$TREE/isaaclab/executor_restore_check.py" --headless --task "$TASK"
       --num_envs "$NUM_ENVS" --seed "$SEED" --warm-steps "$WARM_STEPS" --amplitude "$AMPLITUDE"
       --commit "$commit" --out "/checkpoints/$out_rel")
marker="EXECUTOR_RESTORE_OK"
echo "executor restore check: task=$TASK num_envs=$NUM_ENVS seed=$SEED warm_steps=$WARM_STEPS amplitude=$AMPLITUDE commit=$commit"
echo "                        summary -> $NAS_CHECKPOINTS/$out_rel"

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
log="logs/executor_restore_${PRIMITIVE}.log"
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
{
    echo "EXECUTOR_RESTORE_WALL_S: $(( $(date +%s) - t0 ))"
    echo "EXECUTOR_RESTORE_RUN: primitive=$PRIMITIVE commit=$commit seed=$SEED num_envs=$NUM_ENVS"
} | tee -a "$log"

# The marker, not the exit code: Kit exits 0 after complaining often enough.
if [[ $rc -eq 0 ]] && grep -aq "^$marker" "$log"; then
    echo
    echo "executor restore check: OK ($marker)"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "executor restore check: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "executor restore check: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
