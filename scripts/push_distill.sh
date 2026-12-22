#!/usr/bin/env bash
#
# Pilot A push teacher distilled from the scripted push with DAgger (DECISIONS.md D57;
# isaaclab/push_distill*.py, isaaclab/push_script.py). GPU: a detached job, one at a time
# (robolab-job start NAME --gpu --dir <repo> -- make isaaclab.push.distill MODE=...).
#
#   scripts/push_distill.sh expert --out /checkpoints/<x>.json [--seed 1000000] [--episodes 4096] [--reseed]
#       The scripted expert alone, scored like a teacher (reward label "scripted").
#   scripts/push_distill.sh train --label NAME [--iterations 10] [--num_envs 4096] [--fit-steps 4000]
#       DAgger on train seeds -> /checkpoints/isaaclab/push_distill/NAME/{model_<i>.pt,distill.json}.
#   scripts/push_distill.sh select --label NAME [--seed 1500000] [--episodes 4096]
#       Every model_<i>.pt on the val selection block -> select.json (the kept checkpoint).
#   The gate run of the kept checkpoint is the usual one:
#       make isaaclab.prim.eval PRIM=push ARGS="--checkpoint <kept> --checkpoint-sha256 HEX --reward distilled-scripted"
#
#   every mode: [--timeout SEC] [--dry-run]
#
# Runs from the TREE (mounted read-only). Train and val seeds only. Exit codes: 0 ok · 1 the run
# failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

die() { echo "$*" >&2; exit 2; }

mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "$mode" in
    expert|train|select) ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) die "usage: scripts/push_distill.sh expert|train|select [options] (got '$mode')" ;;
esac

LABEL="" OUT="" SEED="" TIMEOUT=7200 DRY_RUN=0
extra=()
while [[ $# -gt 0 ]]; do
    case "$mode:$1" in
        *:--timeout)   TIMEOUT="${2:-}"; shift 2 ;;
        *:--dry-run)   DRY_RUN=1; shift ;;
        expert:--out)  OUT="${2:-}"; shift 2 ;;
        expert:--reseed) extra+=("$1"); shift ;;
        expert:--seed|select:--seed) SEED="${2:-}"; shift 2 ;;
        expert:--episodes|select:--episodes) extra+=("$1" "${2:-}"); shift 2 ;;
        train:--label|select:--label) LABEL="${2:-}"; shift 2 ;;
        train:--iterations|train:--num_envs|train:--fit-steps) extra+=("$1" "${2:-}"); shift 2 ;;
        *) die "unknown argument for $mode: $1" ;;
    esac
done
[[ "$TIMEOUT" =~ ^[0-9]+$ && "$TIMEOUT" -gt 0 ]] || die "--timeout: not a positive integer: '$TIMEOUT'"
for v in "${extra[@]}"; do
    [[ "$v" == --* || "$v" =~ ^[0-9]+$ ]] || die "not a positive integer: '$v'"
done
if [[ $mode == expert ]]; then
    [[ -n $SEED ]] || SEED=1000000
    [[ "$OUT" == /checkpoints/*.json ]] || die "--out must be /checkpoints/<path>.json (got '$OUT')"
else
    [[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || die "--label must be [A-Za-z0-9_-]+ (got '$LABEL')"
fi
if [[ -n $SEED ]]; then
    # synergy/splits.py: train [0, 1e6), val [1e6, 2e6); everything above is calib or a test split
    [[ "$SEED" =~ ^[0-9]+$ && "$SEED" -lt 2000000 ]] || die "--seed $SEED is outside the train and val blocks"
    extra+=(--seed "$SEED")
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
name="brainstack-push-distill-$mode"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for c in "${caches[@]}"; do args+=(-v "$c"); done
args+=("$IMAGE" "$TREE/isaaclab/push_distill.py" --headless --mode "$mode" --commit "$commit")
if [[ $mode == expert ]]; then args+=(--out "$OUT")
else args+=(--dir "/checkpoints/isaaclab/push_distill/$LABEL"); fi
args+=("${extra[@]}")
echo "push distill $mode: ${LABEL:-$OUT} commit=$commit"

if [[ $DRY_RUN -eq 1 ]]; then
    printf 'dry run: docker'; printf ' %q' "${args[@]}"; printf '\n'
    exit 0
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "$IMAGE not built — run 'make isaaclab.build' first."
[[ -d "$NAS_CHECKPOINTS" ]] || die "$NAS_CHECKPOINTS missing (NFS not mounted?)"

mkdir -p logs
log="logs/push_distill_${mode}.log"
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
echo "PUSH_DISTILL_WALL_S: $(( $(date +%s) - t0 )) mode=$mode commit=$commit" | tee -a "$log"

# The marker, not the exit code: Kit exits 0 after complaining often enough.
if [[ $rc -eq 0 ]] && grep -aq "^PUSH_DISTILL_OK" "$log"; then
    echo "push distill $mode: OK (PUSH_DISTILL_OK)"
    exit 0
fi
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "push distill $mode: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "push distill $mode: FAILED — exit $rc, no PUSH_DISTILL_OK in the output above" >&2
fi
exit 1
