#!/usr/bin/env bash
#
# Host wrapper for the Synergy Phase 0 task generator (synergy/, PLAN.md §4.3/§4.9/§6.5)
# on the Isaac Lab image (brainstack-isaaclab). GPU: run it as a detached job, one at a time:
#
#   robolab-job start synergy-gen-train --gpu --dir <repo> -- make synergy.gen ARGS="--split train --episodes 8"
#
#   scripts/synergy.sh gen --split S [--episodes N] [--first K] [--instance-index I]
#                          [--failure-fraction F] [--max-steps N] [--name TAG] [--prereg V]
#                          [--ik-term corrected|stock] [--hold-loss-steps N] [--overwrite]
#                          [--timeout SEC] [--dry-run]
#       synergy/generate.py --headless, from the TREE (synergy/, isaac/ and isaaclab/
#       bind-mounted read-only, no image rebuild needed). --ik-term: the arm's differential-IK
#       term, default the corrected one (isaaclab/ik_actions.py, DECISIONS.md D29); stock =
#       Isaac Lab's own, for paired comparisons. --hold-loss-steps: the not-held steps that start
#       a recovery lift (default = generator.HOLD_LOSS_STEPS, DECISIONS.md D30).
#       Writes $NAS_DATASETS/lerobot/brainstack/synergy_franka_<TAG>_<S>/ and the start states to $NAS_DATASETS/synergy/start_states/franka/.
#       Success = SYNERGY_GEN_OK in the output (dataset written and re-validated from disk).
#
# Exit codes: 0 ok · 1 the run failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"

usage() { sed -n '2,21p' "$0"; }

mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "$mode" in
    gen) ;;
    -h|--help) usage; exit 0 ;;
    *) echo "usage: scripts/synergy.sh gen [options] (got '${mode}')" >&2; exit 2 ;;
esac

SPLIT=""
NAME="p0sample"
PREREG="none"
TIMEOUT="${SYNERGY_GEN_TIMEOUT:-3600}"
DRY_RUN=0
pass=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split)    SPLIT="${2:-}"; shift 2 ;;
        --name)     NAME="${2:-}"; shift 2 ;;
        --prereg)   PREREG="${2:-}"; shift 2 ;;
        --timeout)  TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)  DRY_RUN=1; shift ;;
        --overwrite) pass+=("$1"); shift ;;
        --episodes|--first|--instance-index|--failure-fraction|--max-steps|--hold-loss-steps)
            pass+=("$1" "${2:-}"); shift 2 ;;
        --ik-term)
            case "${2:-}" in
                corrected|stock) pass+=("$1" "$2"); shift 2 ;;
                *) echo "--ik-term must be corrected or stock (got '${2:-}')" >&2; exit 2 ;;
            esac ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
case "$SPLIT" in
    train|val|calib|test_id|test_shift|test_compound) ;;
    *) echo "--split must be one of train val calib test_id test_shift test_compound (got '$SPLIT')" >&2; exit 2 ;;
esac
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--name must be [A-Za-z0-9_-]+ (got '$NAME')" >&2; exit 2; }
[[ "$TIMEOUT" =~ ^[0-9]+$ && "$TIMEOUT" -gt 0 ]] || { echo "not a positive integer: '$TIMEOUT'" >&2; exit 2; }
# PLAN.md §3 rule 3 / DECISIONS.md D11: no data at all on a test split before
# PREREGISTRATION.md is approved and committed (not even scripted-expert samples).
# Refused here (the draft header is still in the file, or --prereg is none/draft) and
# again in synergy/generate.py (splits.check_generation_allowed) before Kit boots.
PREREG_FILE="${SYNERGY_PREREG_FILE:-$repo_root/PREREGISTRATION.md}"
case "$SPLIT" in
    test_*)
        if [[ "$PREREG" == none || "$PREREG" == *[Dd]raft* ]] || [[ ! -f "$PREREG_FILE" ]] \
           || grep -qi "DRAFT - not approved" "$PREREG_FILE"; then
            echo "refusing --split $SPLIT: PREREGISTRATION.md is not approved (prereg=$PREREG; PLAN.md §3 rule 3, D11)." >&2
            echo "Until the approval commit, test-split code paths are checked offline only (make synergy.test)." >&2
            exit 2
        fi ;;
esac
commit="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git status --porcelain -- synergy isaac/lerobot_writer.py isaaclab/ik_actions.py 2>/dev/null)" ]]; then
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
name="brainstack-synergy-gen"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro"
      -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro"
      -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro"
      -v "$NAS_DATASETS:/data")
for c in "${caches[@]}"; do args+=(-v "$c"); done
args+=("$IMAGE" /opt/brainstack-tree/synergy/generate.py --headless
       --split "$SPLIT" --name "$NAME" --prereg "$PREREG" --git-commit "$commit"
       --datasets-root /data "${pass[@]}")
marker="SYNERGY_GEN_OK"
echo "synergy gen: split=$SPLIT name=$NAME prereg=$PREREG commit=$commit timeout=${TIMEOUT}s image=$IMAGE"
echo "             dataset -> $NAS_DATASETS/lerobot/brainstack/synergy_franka_${NAME}_${SPLIT}/"

if [[ $DRY_RUN -eq 1 ]]; then
    printf 'dry run: docker'; printf ' %q' "${args[@]}"; printf '\n'
    exit 0
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make isaaclab.build' first." >&2
    exit 2
fi
if [[ ! -d "$NAS_DATASETS" ]]; then
    echo "$NAS_DATASETS missing (NFS not mounted?)" >&2
    exit 2
fi

mkdir -p logs
log="logs/synergy_gen_${SPLIT}.log"
echo "log:   $log"
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}

if [[ $rc -eq 0 ]] && grep -q "^$marker" "$log"; then
    echo
    echo "synergy gen: OK ($marker)"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "synergy gen: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "synergy gen: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
