#!/usr/bin/env bash
#
# Host wrapper for the Franka IK check (isaaclab/franka_ik_check.py: the stock
# DifferentialInverseKinematicsAction against ik_actions.TcpDifferentialIKAction on the stock
# Isaac-Lift-Cube-Franka-IK-Rel-v0 scene, free space) on the Isaac Lab image. GPU: ONE
# detached job runs the two terms one after the other:
#
#   robolab-job start franka-ik-check --gpu --dir <repo> -- make isaaclab.ik.check
#
#   scripts/franka_ik_check.sh [--seed 0] [--label NAME] [--terms stock,corrected]
#                              [--timeout SEC] [--dry-run]
#       Per term: summary -> $NAS_CHECKPOINTS/isaaclab/ik/<label>_seed<S>_<term>.json, paths and
#       Jacobians -> ..._paths.npz beside it, log -> logs/franka_ik_check_<label>_<term>.log.
#       Success per term = FRANKA_IK_CHECK_OK. With both terms the pair is then compared by
#       isaaclab/ik_lab.py (the rule written before the first run) -> FRANKA_IK_VERDICT:
#       CONFIRMED | NOT_CONFIRMED | INCONCLUSIVE and logs/franka_ik_compare_<label>.json.
#
# Runs from the TREE (isaaclab/, isaac/ and synergy/ bind-mounted read-only): no image
# rebuild after an edit. Log the pair afterwards with `make isaaclab.ik.track`.
# Seeds of a test split are refused. Exit codes: 0 both runs usable (whatever the verdict) ·
# 1 a run failed or the pair is not valid · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

usage() { sed -n '2,20p' "$0"; }

SEED=0
LABEL="check"
TERMS="stock,corrected"
TIMEOUT="${FRANKA_IK_CHECK_TIMEOUT:-1800}"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)      SEED="${2:-}"; shift 2 ;;
        --label)     LABEL="${2:-}"; shift 2 ;;
        --terms)     TERMS="${2:-}"; shift 2 ;;
        --timeout)   TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)   DRY_RUN=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "$TIMEOUT" =~ ^[0-9]+$ && "$TIMEOUT" -gt 0 ]] || { echo "not a positive integer: '$TIMEOUT'" >&2; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "not a non-negative integer: '$SEED'" >&2; exit 2; }
# synergy/splits.py: train [0, 1e6), val [1e6, 2e6); everything above is calib or a test split.
if [[ "$SEED" -ge 2000000 ]]; then
    echo "--seed $SEED is outside the train and val blocks: test splits are never used (PLAN.md 3 rule 4)" >&2; exit 2
fi
[[ "$LABEL" =~ ^[A-Za-z0-9-]+$ ]] || { echo "--label must be [A-Za-z0-9-]+ (got '$LABEL')" >&2; exit 2; }
case "$TERMS" in
    stock,corrected|stock|corrected) ;;
    *) echo "--terms must be stock,corrected, stock or corrected (got '$TERMS')" >&2; exit 2 ;;
esac
IFS=, read -r -a term_list <<< "$TERMS"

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
name="brainstack-franka-ik-check"
marker="FRANKA_IK_CHECK_OK"

docker_args() {   # $1 = term; fills the global array `args`
    args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
          -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
          -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
          -v "$repo_root/isaac:$TREE/isaac:ro"
          -v "$repo_root/synergy:$TREE/synergy:ro"
          -v "$NAS_CHECKPOINTS:/checkpoints")
    local c
    for c in "${caches[@]}"; do args+=(-v "$c"); done
    args+=("$IMAGE" "$TREE/isaaclab/franka_ik_check.py" --headless
           --term "$1" --seed "$SEED" --commit "$commit"
           --out "/checkpoints/isaaclab/ik/${LABEL}_seed${SEED}_$1.json")
}

echo "franka ik check: terms=$TERMS seed=$SEED label=$LABEL commit=$commit"
echo "                 summaries -> $NAS_CHECKPOINTS/isaaclab/ik/${LABEL}_seed${SEED}_<term>.json"

if [[ $DRY_RUN -eq 1 ]]; then
    for term in "${term_list[@]}"; do
        docker_args "$term"
        printf 'dry run: docker'; printf ' %q' "${args[@]}"; printf '\n'
    done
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
failed=0
for term in "${term_list[@]}"; do
    docker_args "$term"
    log="logs/franka_ik_check_${LABEL}_${term}.log"
    echo "log:   $log"
    t0=$(date +%s)
    timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    {
        echo "FRANKA_IK_CHECK_WALL_S: $(( $(date +%s) - t0 ))"
        echo "FRANKA_IK_CHECK_RUN: label=$LABEL term=$term seed=$SEED commit=$commit out=/checkpoints/isaaclab/ik/${LABEL}_seed${SEED}_${term}.json"
    } | tee -a "$log"
    # The marker, not the exit code: Kit exits 0 after complaining often enough.
    if [[ $rc -eq 0 ]] && grep -aq "^$marker" "$log"; then
        echo "franka ik check ($term): OK ($marker)"
    else
        failed=1
        if [[ $rc -eq 124 ]]; then
            docker rm -f "$name" >/dev/null 2>&1
            echo "franka ik check ($term): FAILED — timed out after ${TIMEOUT}s" >&2
        else
            echo "franka ik check ($term): FAILED — exit $rc, no $marker in the output above" >&2
        fi
    fi
done
[[ $failed -eq 0 ]] || exit 1

if [[ ${#term_list[@]} -eq 2 ]]; then
    base="$NAS_CHECKPOINTS/isaaclab/ik/${LABEL}_seed${SEED}"
    echo
    python3 isaaclab/ik_lab.py "${base}_stock.json" "${base}_corrected.json" \
        --out "logs/franka_ik_compare_${LABEL}.json" || { echo "franka ik check: the pair is not valid" >&2; exit 1; }
fi
exit 0
