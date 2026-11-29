#!/usr/bin/env bash
#
# Host wrapper for the wipe scene check (isaaclab/wipe_check.py: a Franka whose closed
# fingertips press on a sensored surface and slide along a path of >= 20 cm; start state
# saved + restored, sliding-force measurement, both reset paths, scripted demos) on the
# Isaac Lab image. GPU, batch 1: a detached job, one at a time:
#
#   robolab-job start wipe-check --gpu --dir <repo> -- make isaaclab.check TASK=wipe
#
#   scripts/wipe_check.sh [--seed 0] [--start-state-id ID] [--variant pilot_b_v0]
#                         [--fixture-force-band LO,HI] [--label NAME] [--timeout SEC] [--dry-run]
#       Start states -> $NAS_CHECKPOINTS/isaaclab/wipe/start_states/<id>.json; summary ->
#       $NAS_CHECKPOINTS/isaaclab/wipe/<label>_seed<S>.json, per-step columns (PLAN.md 4.9)
#       and force traces -> ..._traces.npz beside it. Success = WIPE_CHECK_OK.
#
# The force band is a FIXTURE of the check (the preregistered one is not set, and the check
# proposes none); wipe is a held-out pair, so nothing this prints is a result. Seeds outside
# the train and val blocks are refused. Runs from the TREE (isaaclab/, isaac/ and synergy/
# bind-mounted read-only): no image rebuild after an edit. Log the run afterwards with
# `make isaaclab.wipe.track`.
# Exit codes: 0 ok · 1 the check failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

usage() { sed -n '2,21p' "$0"; }

SEED=0
STATE_ID=""
VARIANT="pilot_b_v0"
BAND=""
LABEL="check"
TIMEOUT="${WIPE_CHECK_TIMEOUT:-1800}"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)      SEED="${2:-}"; shift 2 ;;
        --start-state-id) STATE_ID="${2:-}"; shift 2 ;;
        --variant)   VARIANT="${2:-}"; shift 2 ;;
        --fixture-force-band) BAND="${2:-}"; shift 2 ;;
        --label)     LABEL="${2:-}"; shift 2 ;;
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
[[ -z "$STATE_ID" || "$STATE_ID" =~ ^[0-9a-f]{16}$ ]] || { echo "--start-state-id must be 16 hex chars (got '$STATE_ID')" >&2; exit 2; }
[[ "$VARIANT" =~ ^[A-Za-z0-9_]+$ ]] || { echo "--variant must be [A-Za-z0-9_]+ (got '$VARIANT')" >&2; exit 2; }
if [[ -n "$BAND" ]]; then
    [[ "$BAND" =~ ^[0-9]+(\.[0-9]+)?,[0-9]+(\.[0-9]+)?$ ]] || { echo "--fixture-force-band must be LO,HI in newtons (got '$BAND')" >&2; exit 2; }
    awk -v lo="${BAND%,*}" -v hi="${BAND#*,}" 'BEGIN { exit !(lo > 0 && lo < hi) }' \
        || { echo "--fixture-force-band needs 0 < LO < HI (got '$BAND')" >&2; exit 2; }
fi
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
name="brainstack-wipe-check"
out_rel="isaaclab/wipe/${LABEL}_seed${SEED}.json"
store_rel="isaaclab/wipe/start_states"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for c in "${caches[@]}"; do args+=(-v "$c"); done
args+=("$IMAGE" "$TREE/isaaclab/wipe_check.py" --headless
       --seed "$SEED" --variant "$VARIANT" --store "/checkpoints/$store_rel" --commit "$commit"
       --out "/checkpoints/$out_rel")
[[ -n "$STATE_ID" ]] && args+=(--start-state-id "$STATE_ID")
[[ -n "$BAND" ]] && args+=(--fixture-force-band "$BAND")
marker="WIPE_CHECK_OK"
echo "wipe check: seed=$SEED start_state=${STATE_ID:-<made from the seed>} variant=$VARIANT commit=$commit"
echo "            force band = ${BAND:-default of the check} N (a FIXTURE, not the preregistered band)"
echo "            summary -> $NAS_CHECKPOINTS/$out_rel"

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
log="logs/wipe_check_${LABEL}.log"
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
{
    echo "WIPE_CHECK_WALL_S: $(( $(date +%s) - t0 ))"
    echo "WIPE_CHECK_RUN: label=$LABEL seed=$SEED commit=$commit out=/checkpoints/$out_rel"
} | tee -a "$log"

# The marker, not the exit code: Kit exits 0 after complaining often enough.
if [[ $rc -eq 0 ]] && grep -q "^$marker" "$log"; then
    echo
    echo "wipe check: OK ($marker)"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "wipe check: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "wipe check: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
