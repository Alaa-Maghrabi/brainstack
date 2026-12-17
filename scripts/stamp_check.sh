#!/usr/bin/env bash
#
# Host wrapper for the T7 stamp scene check (isaaclab/stamp_check.py: a Franka holding a stamp
# over a sensored surface; known-load check, tilt-range sweep, scripted demos) on the Isaac Lab
# image. GPU: a detached job, one at a time:
#
#   robolab-job start stamp-check --gpu --dir <repo> -- make isaaclab.check TASK=stamp
#
#   scripts/stamp_check.sh [--variant flat|round] [--phase all|demos] [--seed 0]
#                          [--num-envs 1024] [--label NAME] [--timeout SEC] [--dry-run]
#       Summary -> $NAS_CHECKPOINTS/isaaclab/stamp/<label>_<variant>_seed<S>.json, per-episode
#       columns -> ..._episodes.npz beside it. Success = STAMP_CHECK_OK.
#       STAMP_CHECK_INFEASIBLE (exit 1) = measured, and this stamp supports no usable range.
#
# T7 (press + tilt) is a TRAINING compound: train and val seeds only, the rest is refused.
# Runs from the TREE (isaaclab/, isaac/ and synergy/ bind-mounted read-only).
# Exit codes: 0 ok · 1 the check failed or infeasible · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

usage() { sed -n '2,20p' "$0"; }

VARIANT="round"
PHASE="all"
SEED=0
NUM_ENVS=1024
LABEL="check"
TIMEOUT="${STAMP_CHECK_TIMEOUT:-1800}"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --variant)   VARIANT="${2:-}"; shift 2 ;;
        --phase)     PHASE="${2:-}"; shift 2 ;;
        --seed)      SEED="${2:-}"; shift 2 ;;
        --num-envs|--num_envs) NUM_ENVS="${2:-}"; shift 2 ;;
        --label)     LABEL="${2:-}"; shift 2 ;;
        --timeout)   TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)   DRY_RUN=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

for v in "$NUM_ENVS" "$TIMEOUT"; do
    [[ "$v" =~ ^[0-9]+$ && "$v" -gt 0 ]] || { echo "not a positive integer: '$v'" >&2; exit 2; }
done
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "not a non-negative integer: '$SEED'" >&2; exit 2; }
# synergy/splits.py: train [0, 1e6), val [1e6, 2e6); everything above is calib or a test split.
# The demos use seeds up to SEED + 50000 + NUM_ENVS.
if [[ $((SEED + 50000 + NUM_ENVS)) -ge 2000000 ]]; then
    echo "--seed $SEED reaches outside the train and val blocks: calib and test splits are never used (PLAN.md 3 rule 4)" >&2; exit 2
fi
[[ "$VARIANT" == flat || "$VARIANT" == round ]] || { echo "--variant must be flat or round (got '$VARIANT')" >&2; exit 2; }
[[ "$PHASE" == all || "$PHASE" == demos ]] || { echo "--phase must be all or demos (got '$PHASE')" >&2; exit 2; }
[[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--label must be [A-Za-z0-9_-]+ (got '$LABEL')" >&2; exit 2; }

commit="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git status --porcelain -- isaaclab synergy 2>/dev/null)" ]]; then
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
name="brainstack-stamp-check"
out_rel="isaaclab/stamp/${LABEL}_${VARIANT}_seed${SEED}.json"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for c in "${caches[@]}"; do args+=(-v "$c"); done
args+=("$IMAGE" "$TREE/isaaclab/stamp_check.py" --headless
       --seed "$SEED" --variant "$VARIANT" --phase "$PHASE" --num_envs "$NUM_ENVS"
       --commit "$commit" --out "/checkpoints/$out_rel")
marker="STAMP_CHECK_OK"
echo "stamp check: variant=$VARIANT phase=$PHASE seed=$SEED num_envs=$NUM_ENVS commit=$commit"
echo "             summary -> $NAS_CHECKPOINTS/$out_rel"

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
log="logs/stamp_check_${LABEL}_${VARIANT}.log"
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
echo "STAMP_CHECK_WALL_S: $(( $(date +%s) - t0 ))" | tee -a "$log"

# The marker, not the exit code: Kit exits 0 after complaining often enough.
if [[ $rc -eq 0 ]] && grep -aq "^$marker" "$log"; then
    echo
    echo "stamp check: OK ($marker)"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "stamp check: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "stamp check: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
