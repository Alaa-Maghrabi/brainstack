#!/usr/bin/env bash
#
# Host wrapper for a distilled executor on saved T7 starts (synergy/compound_policy_run.py) on the
# Isaac Lab image. GPU: a detached job, one at a time (robolab-job start NAME --gpu ...).
#
#   scripts/synergy_policy.sh --split train|val --starts TAG --name TAG
#                             --executor /checkpoints/<x>.pt --sha256 HEX
#                             [--arms F1,F2,F3,sequencing,press_only,tilt_only] [--first 0] [--limit N]
#                             [--pilot-b] [--timeout SEC] [--dry-run]
#   scripts/synergy_policy.sh --split train|val --starts TAG --name TAG --scripted [--first 0] ...
#       --starts: the --name of the `make synergy.compound ARGS="... --starts-only"` run.
#       --pilot-b: D61's fixed weights and the per-chunk trace (fusion.npz). --scripted: no executor,
#       the scripted arm only (scene control).
#       Writes $NAS_DATASETS/synergy/compound/<name>_<split>/{rows,restores}.jsonl, summary.json; an
#       existing one is refused. Prints no success count. Success = POLICY_OK.
#
# T7 is a TRAINING compound: calib and every test split are refused, whatever the prereg says.
# Runs from the TREE (mounted read-only). Exit codes: 0 ok · 1 the run failed · 2 usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
die() { echo "$*" >&2; exit 2; }

SPLIT="" STARTS="" NAME="" EXECUTOR="" SHA="" FIRST=0
ARMS="F1,F2,F3,sequencing,press_only,tilt_only"
LIMIT=()
SCRIPTED=0
PILOT_B=()
TIMEOUT=7200
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split)    SPLIT="${2:-}"; shift 2 ;;
        --starts)   STARTS="${2:-}"; shift 2 ;;
        --name)     NAME="${2:-}"; shift 2 ;;
        --executor) EXECUTOR="${2:-}"; shift 2 ;;
        --sha256)   SHA="${2:-}"; shift 2 ;;
        --arms)     ARMS="${2:-}"; shift 2 ;;
        --first)    FIRST="${2:-}"; shift 2 ;;
        --limit)    [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "--limit must be a positive integer"
                    LIMIT=(--limit "$2"); shift 2 ;;
        --scripted) SCRIPTED=1; shift ;;
        --pilot-b)  PILOT_B=(--pilot-b); shift ;;
        --timeout)  TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)  DRY_RUN=1; shift ;;
        -h|--help)  sed -n '2,20p' "$0"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done
[[ "$SPLIT" == train || "$SPLIT" == val ]] || die "--split must be train or val (got '$SPLIT'): calib and test splits are never used"
for v in "$STARTS" "$NAME"; do [[ "$v" =~ ^[A-Za-z0-9_-]+$ ]] || die "--starts and --name must be [A-Za-z0-9_-]+ (got '$v')"; done
if [[ $SCRIPTED -eq 1 ]]; then
    [[ -z "$EXECUTOR$SHA" && ${#PILOT_B[@]} -eq 0 ]] || die "--scripted runs no executor: not with --executor, --sha256 or --pilot-b"
    POLICY=(--scripted)
else
    [[ "$EXECUTOR" =~ ^/checkpoints/[A-Za-z0-9_./-]+\.pt$ ]] || die "--executor must be /checkpoints/<path>.pt (got '$EXECUTOR')"
    [[ "$SHA" =~ ^[0-9a-f]{64}$ ]] || die "--sha256 must be 64 lower-case hex digits"
    POLICY=(--executor "$EXECUTOR" --sha256 "$SHA" --arms "$ARMS" ${PILOT_B[@]+"${PILOT_B[@]}"})
fi
[[ "$ARMS" =~ ^[A-Za-z0-9_,]+$ ]] || die "--arms must be a comma list (got '$ARMS')"
[[ "$FIRST" =~ ^[0-9]+$ ]] || die "--first: not a non-negative integer: '$FIRST'"
[[ "$TIMEOUT" =~ ^[1-9][0-9]*$ ]] || die "--timeout: not a positive integer: '$TIMEOUT'"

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
name="brainstack-synergy-policy"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints:ro"
      -v "$NAS_DATASETS:/data")
for c in "${caches[@]}"; do args+=(-v "$c"); done
args+=("$IMAGE" "$TREE/synergy/compound_policy_run.py" --headless --split "$SPLIT" --starts "$STARTS"
       --name "$NAME" "${POLICY[@]}" --first "$FIRST"
       --git-commit "$commit" --datasets-root /data ${LIMIT[@]+"${LIMIT[@]}"})
[[ $SCRIPTED -eq 1 ]] && ARMS=scripted
echo "synergy policy: split=$SPLIT starts=$STARTS name=$NAME arms=$ARMS commit=$commit"

if [[ $DRY_RUN -eq 1 ]]; then
    printf 'dry run: docker'; printf ' %q' "${args[@]}"; printf '\n'
    exit 0
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "$IMAGE not built — run 'make isaaclab.build' first."
for d in "$NAS_DATASETS" "$NAS_CHECKPOINTS"; do [[ -d "$d" ]] || die "$d missing (NFS not mounted?)"; done

mkdir -p logs
log="logs/synergy_policy_${NAME}_${SPLIT}.log"
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
echo "POLICY_WALL_S: $(( $(date +%s) - t0 ))" | tee -a "$log"
if [[ $rc -eq 0 ]] && grep -aq "^POLICY_OK" "$log"; then
    echo "synergy policy: OK"
    exit 0
fi
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "synergy policy: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "synergy policy: FAILED — exit $rc, no POLICY_OK in the output above" >&2
fi
exit 1
