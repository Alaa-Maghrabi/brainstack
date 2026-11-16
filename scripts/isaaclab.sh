#!/usr/bin/env bash
#
# Host wrapper for Isaac Lab (brainstack-isaaclab, v3.0.0-beta2.patch1 on our Isaac
# Sim 6.0.1 image). GPU work: run it through a detached robolab-job, one at a time:
#
#   robolab-job start isaaclab-check --gpu --dir <repo> -- make isaaclab.check
#   robolab-job start isaaclab-train --gpu --dir <repo> -- make isaaclab.train TASK=... ARGS="..."
#
#   scripts/isaaclab.sh check [--task ID] [--num-envs N] [--steps N] [--timeout SEC] [--dry-run]
#       the stock Franka lift imports, resets and steps headless on the GPU
#       (isaaclab/lift_check.py); success = ISAACLAB_CHECK_OK in the output.
#   scripts/isaaclab.sh train --task ID [--timeout SEC] [--dry-run] [-- ] [train.py args...]
#       upstream scripts/reinforcement_learning/rsl_rl/train.py --headless; logs and
#       checkpoints land in $NAS_CHECKPOINTS/isaaclab/runs/logs/rsl_rl/<experiment>/<date>/.
#       Success = exit 0 AND a model_*.pt written by THIS run (ISAACLAB_TRAIN_OK).
#
# Exit codes: 0 ok · 1 the run failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
DEFAULT_TASK="Isaac-Lift-Cube-Franka-v0"

usage() { sed -n '2,17p' "$0"; }

mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "$mode" in
    check|train) ;;
    -h|--help) usage; exit 0 ;;
    *) echo "usage: scripts/isaaclab.sh check|train [options] (got '${mode}')" >&2; exit 2 ;;
esac

TASK="$DEFAULT_TASK"
NUM_ENVS=16
STEPS=60
DRY_RUN=0
if [[ $mode == check ]]; then TIMEOUT="${ISAACLAB_CHECK_TIMEOUT:-1200}"; else TIMEOUT="${ISAACLAB_TRAIN_TIMEOUT:-21600}"; fi
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --task)     TASK="${2:-}"; shift 2 ;;
        --timeout)  TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)  DRY_RUN=1; shift ;;
        --num-envs|--num_envs)
            if [[ $mode == check ]]; then NUM_ENVS="${2:-}"; else extra+=(--num_envs "${2:-}"); fi; shift 2 ;;
        --steps)
            if [[ $mode == check ]]; then STEPS="${2:-}"; shift 2; else extra+=("$1"); shift; fi ;;
        --)         shift; extra+=("$@"); break ;;
        *)
            if [[ $mode == train ]]; then extra+=("$1"); shift
            else echo "unknown argument for check: $1" >&2; exit 2; fi ;;
    esac
done
if [[ -z "$TASK" ]]; then
    echo "--task is empty (make isaaclab.train TASK=<gym id>)" >&2; exit 2
fi
for n in "$NUM_ENVS" "$STEPS" "$TIMEOUT"; do
    [[ "$n" =~ ^[0-9]+$ && "$n" -gt 0 ]] || { echo "not a positive integer: '$n'" >&2; exit 2; }
done

# Named volumes, NOT the brainstack-isaac-* set: the proven isaac stack keeps its
# own caches. Every path exists in the image owned by uid 1234, so the volumes
# come up writable (a missing path would be created root-owned).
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
name="brainstack-isaaclab-$mode"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES)
for c in "${caches[@]}"; do args+=(-v "$c"); done

if [[ $mode == check ]]; then
    args+=("$IMAGE" /opt/brainstack-isaaclab/lift_check.py --headless
           --task "$TASK" --num_envs "$NUM_ENVS" --steps "$STEPS")
    marker="ISAACLAB_CHECK_OK"
    echo "isaaclab check: task=$TASK num_envs=$NUM_ENVS steps=$STEPS timeout=${TIMEOUT}s image=$IMAGE"
else
    # train.py writes ./logs/rsl_rl/<experiment>/<timestamp>/ relative to the cwd,
    # so the cwd is the NFS run root. The stamp file makes "a checkpoint from THIS
    # run" checkable: a failed run would otherwise find last run's model_*.pt.
    inner='set -o pipefail
mkdir -p /checkpoints/isaaclab/runs && cd /checkpoints/isaaclab/runs || exit 2
stamp=$(mktemp) && sleep 1
/opt/IsaacLab/isaaclab.sh -p /opt/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py "$@"
rc=$?
ckpt=$(find logs/rsl_rl -name "model_*.pt" -newer "$stamp" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d" " -f2-)
if [ "$rc" -eq 0 ] && [ -n "$ckpt" ]; then
    echo "ISAACLAB_TRAIN_CKPT: /checkpoints/isaaclab/runs/$ckpt"
    echo "ISAACLAB_TRAIN_OK"
fi
exit "$rc"'
    args+=(-v "$NAS_CHECKPOINTS:/checkpoints" --entrypoint bash "$IMAGE" -c "$inner" isaaclab-train
           --task "$TASK" --headless "${extra[@]}")
    marker="ISAACLAB_TRAIN_OK"
    echo "isaaclab train: task=$TASK args=${extra[*]:-<task defaults>} timeout=${TIMEOUT}s image=$IMAGE"
    echo "               runs -> $NAS_CHECKPOINTS/isaaclab/runs/logs/rsl_rl/"
fi

if [[ $DRY_RUN -eq 1 ]]; then
    printf 'dry run: docker'; printf ' %q' "${args[@]}"; printf '\n'
    exit 0
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make isaaclab.build' first." >&2
    exit 2
fi
if ! docker run --rm --gpus all --entrypoint /bin/true "$IMAGE" >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Isaac Lab runs on Isaac Sim, an RTX application: there is no CPU fallback." >&2
    exit 2
fi

mkdir -p logs
log="logs/isaaclab_$mode.log"
echo "log:   $log"
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}

# The marker, not the exit code: Kit exits 0 after complaining often enough.
if [[ $rc -eq 0 ]] && grep -q "^$marker" "$log"; then
    echo
    echo "isaaclab $mode: OK ($marker)"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "isaaclab $mode: FAILED — timed out after ${TIMEOUT}s (a cold Kit boot compiles shaders; re-run)" >&2
else
    echo "isaaclab $mode: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
