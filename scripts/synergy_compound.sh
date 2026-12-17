#!/usr/bin/env bash
#
# Host wrapper for the T7 compound run (synergy/compound_run.py: press + tilt with a held stamp;
# saved held starts, generator episodes, paired scripted arms, repeated restores) on the Isaac
# Lab image. GPU: a detached job, one at a time:
#
#   robolab-job start compound --gpu --dir <repo> -- make synergy.compound ARGS="--split train --name check"
#
#   scripts/synergy_compound.sh --split train|val --name TAG [--starts 8] [--first 0]
#                               [--failure-fraction 0.5] [--starts-only] [--timeout SEC] [--dry-run]
#       --starts-only: save the starts and restore each 3 times, no episode and no arm;
#       the ids go to synergy/compound/<TAG>_<S>/starts.json.
#       Writes $NAS_DATASETS/synergy/compound/<TAG>_<S>/{{rows,repeat,restores}.jsonl,summary.json}, the
#       dataset $NAS_DATASETS/lerobot/brainstack/synergy_franka_stamp_<TAG>_<S>/ and the start states
#       $NAS_DATASETS/synergy/start_states/franka_stamp/. An existing <TAG> is refused.
#       Success = COMPOUND_OK.
#
# T7 is a TRAINING compound: calib and every test split are refused, whatever the prereg says.
# Runs from the TREE (synergy/, isaac/ and isaaclab/ bind-mounted read-only).
# Exit codes: 0 ok · 1 the run failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"

usage() { sed -n '2,20p' "$0"; }

SPLIT=""
NAME=""
STARTS=8
FIRST=0
FRACTION=0.5
TIMEOUT="${SYNERGY_COMPOUND_TIMEOUT:-3600}"
DRY_RUN=0
STARTS_ONLY=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split)    SPLIT="${2:-}"; shift 2 ;;
        --name)     NAME="${2:-}"; shift 2 ;;
        --starts)   STARTS="${2:-}"; shift 2 ;;
        --first)    FIRST="${2:-}"; shift 2 ;;
        --failure-fraction) FRACTION="${2:-}"; shift 2 ;;
        --timeout)  TIMEOUT="${2:-}"; shift 2 ;;
        --starts-only) STARTS_ONLY=(--starts-only); shift ;;
        --dry-run)  DRY_RUN=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ "$SPLIT" != train && "$SPLIT" != val ]]; then
    echo "--split must be train or val (got '$SPLIT'): T7 is a training compound, calib and test splits are never used" >&2
    exit 2
fi
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--name must be [A-Za-z0-9_-]+ (got '$NAME')" >&2; exit 2; }
[[ "$STARTS" =~ ^[0-9]+$ && "$STARTS" -ge 2 ]] || { echo "--starts must be an integer >= 2 (got '$STARTS')" >&2; exit 2; }
[[ "$FIRST" =~ ^[0-9]+$ ]] || { echo "not a non-negative integer: '$FIRST'" >&2; exit 2; }
[[ "$FRACTION" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || { echo "--failure-fraction must be in [0, 1] (got '$FRACTION')" >&2; exit 2; }
[[ "$TIMEOUT" =~ ^[0-9]+$ && "$TIMEOUT" -gt 0 ]] || { echo "not a positive integer: '$TIMEOUT'" >&2; exit 2; }

commit="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git status --porcelain -- isaaclab synergy isaac/lerobot_writer.py 2>/dev/null)" ]]; then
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
name="brainstack-synergy-compound"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$NAS_DATASETS:/data")
for c in "${caches[@]}"; do args+=(-v "$c"); done
args+=("$IMAGE" "$TREE/synergy/compound_run.py" --headless
       --split "$SPLIT" --name "$NAME" --starts "$STARTS" --first "$FIRST"
       --failure-fraction "$FRACTION" --git-commit "$commit" --datasets-root /data
       ${STARTS_ONLY[@]+"${STARTS_ONLY[@]}"})
marker="COMPOUND_OK"
echo "synergy compound: split=$SPLIT name=$NAME starts=$STARTS first=$FIRST commit=$commit"
echo "                  rows -> $NAS_DATASETS/synergy/compound/${NAME}_${SPLIT}/"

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
log="logs/synergy_compound_${NAME}_${SPLIT}.log"
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
echo "COMPOUND_WALL_S: $(( $(date +%s) - t0 ))" | tee -a "$log"

if [[ $rc -eq 0 ]] && grep -aq "^$marker" "$log"; then
    echo
    echo "synergy compound: OK ($marker)"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "synergy compound: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "synergy compound: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
