#!/usr/bin/env bash
#
# Press alone and tilt alone on the held stamp, and the two executors made from them
# (DECISIONS.md D49; isaaclab/stamp_prim_*.py, isaaclab/stamp_exec*.py). GPU: a detached job, one
# at a time (robolab-job start NAME --gpu --dir <repo> -- make isaaclab.stamp.prim MODE=... ).
#
#   scripts/stamp_prim.sh train --primitive press|tilt [--reward handwritten-stamp-v1] [train.py args...]
#       PPO (stock lift config, log std, 4096 envs, 1500 iterations), hand-written reward (D19).
#       Runs -> $NAS_CHECKPOINTS/isaaclab/runs/logs/rsl_rl/synergy_stamp_<primitive>_franka/.
#       Success = exit 0 AND a model_*.pt written by THIS run (STAMP_PRIM_TRAIN_OK).
#   scripts/stamp_prim.sh eval --primitive press|tilt --sha256 HEX
#                              (--checkpoint /checkpoints/<x>.pt | --executor /checkpoints/<x>.pt)
#   scripts/stamp_prim.sh eval --primitive press --scripted --out /checkpoints/<y>.json
#       T7's scripted press law as the candidate teacher (D55), same gate; no file, no hash.
#                              [--reward LABEL] [--episodes 4096] [--seed 1000000] [--out /checkpoints/<y>.json]
#       One primitive alone, env i = seed + i after the clean reset. STAMP_PRIM_EVAL_OK = it ran; a
#       teacher's summary carries the gate's verdict. Default --out: beside the checkpoint,
#       stamp_eval_<primitive>_<stem>_seed<S>_n<N>.json.
#   scripts/stamp_prim.sh cube  --label NAME --teacher transport=P --teacher tilt=P
#   scripts/stamp_prim.sh stamp --label NAME --teacher press=P:SHA --teacher tilt=P:SHA
#   scripts/stamp_prim.sh fit   --label NAME
#       The executors' data (cube scene, then stamp scene) and the two fits (null target dropout
#       and idle), all in /checkpoints/isaaclab/executor/stamp/NAME/. More options go to
#       isaaclab/stamp_exec.py: --num_envs, --iterations, --train-steps, --fit-steps, --seed;
#       stamp: --press-reference free|held (D64); fit: --fit d49|d64b (D64).
#       STAMP_EXEC_OK.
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
    train|eval|cube|stamp|fit) ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) die "usage: scripts/stamp_prim.sh train|eval|cube|stamp|fit [options] (got '$mode')" ;;
esac

PRIMITIVE="" REWARD="" CHECKPOINT="" EXECUTOR="" SHA="" EPISODES=4096 SEED=1000000 OUT="" LABEL=""
TIMEOUT=7200
DRY_RUN=0
SCRIPTED=0
extra=()
while [[ $# -gt 0 ]]; do
    case "$mode:$1" in
        *:--timeout)  TIMEOUT="${2:-}"; shift 2 ;;
        *:--dry-run)  DRY_RUN=1; shift ;;
        train:--primitive|eval:--primitive) PRIMITIVE="${2:-}"; shift 2 ;;
        train:--reward|eval:--reward)       REWARD="${2:-}"; shift 2 ;;
        eval:--checkpoint) CHECKPOINT="${2:-}"; shift 2 ;;
        eval:--executor)   EXECUTOR="${2:-}"; shift 2 ;;
        eval:--sha256)     SHA="${2:-}"; shift 2 ;;
        eval:--scripted)   SCRIPTED=1; shift ;;
        eval:--episodes)   EPISODES="${2:-}"; shift 2 ;;
        eval:--seed)       SEED="${2:-}"; shift 2 ;;
        eval:--out)        OUT="${2:-}"; shift 2 ;;
        eval:*)            die "unknown argument for eval: $1" ;;
        train:*)           extra+=("$1"); shift ;;
        *:--label)         LABEL="${2:-}"; shift 2 ;;
        *:--teacher|*:--num_envs|*:--iterations|*:--train-steps|*:--fit-steps|*:--seed|stamp:--press-reference|fit:--fit)
            extra+=("$1" "${2:-}"); shift 2 ;;
        *) die "unknown argument for $mode: $1" ;;
    esac
done

[[ "$TIMEOUT" =~ ^[0-9]+$ && "$TIMEOUT" -gt 0 ]] || die "--timeout: not a positive integer: '$TIMEOUT'"
case "$mode" in
    train|eval)
        case "$PRIMITIVE" in
            press) TASK="Isaac-Synergy-StampPress-Franka-v0" ;;
            tilt)  TASK="Isaac-Synergy-StampTilt-Franka-v0" ;;
            *) die "--primitive must be press or tilt (got '$PRIMITIVE')" ;;
        esac
        [[ -n $REWARD ]] || { if [[ $mode == train ]]; then REWARD=handwritten-stamp-v1; else REWARD=unknown; fi; }
        [[ "$REWARD" =~ ^[A-Za-z0-9_.:-]+$ ]] || die "--reward must be [A-Za-z0-9_.:-]+ (got '$REWARD')" ;;
    *)  [[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || die "--label must be [A-Za-z0-9_-]+ (got '$LABEL')" ;;
esac
if [[ $mode == eval ]]; then
    policy="$CHECKPOINT$EXECUTOR"
    [[ -z $CHECKPOINT || -z $EXECUTOR ]] || die "exactly one of --checkpoint and --executor"
    if [[ $SCRIPTED -eq 1 ]]; then
        [[ -z $policy && -z $SHA && $PRIMITIVE == press && -n $OUT ]] || die "--scripted: press only, with --out, without a checkpoint or hash"
    else
        [[ "$policy" =~ ^/checkpoints/[A-Za-z0-9_./:-]+\.pt$ ]] || die "the policy must be /checkpoints/<path>.pt (got '$policy')"
        [[ "$SHA" =~ ^[0-9a-f]{64}$ ]] || die "--sha256 must be 64 lower-case hex digits (got '$SHA')"
    fi
    [[ "$EPISODES" =~ ^[0-9]+$ && "$EPISODES" -gt 0 ]] || die "--episodes: not a positive integer: '$EPISODES'"
    # synergy/splits.py: train [0, 1e6), val [1e6, 2e6); everything above is calib or a test split
    [[ "$SEED" =~ ^[0-9]+$ && "$SEED" -lt 2000000 ]] || die "--seed $SEED is outside the train and val blocks"
    [[ -n $OUT ]] || OUT="$(dirname "$policy")/stamp_eval_${PRIMITIVE}_$(basename "$policy" .pt)_seed${SEED}_n${EPISODES}.json"
    [[ "$OUT" == /checkpoints/*.json ]] || die "--out must be /checkpoints/<path>.json (got '$OUT')"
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
name="brainstack-stamp-prim-$mode"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for c in "${caches[@]}"; do args+=(-v "$c"); done

case "$mode" in
    train)
        marker=STAMP_PRIM_TRAIN_OK
        # cwd = the run root (upstream writes ./logs); the stamp file makes "a checkpoint from THIS
        # run" checkable
        inner='set -o pipefail
mkdir -p /checkpoints/isaaclab/runs && cd /checkpoints/isaaclab/runs || exit 2
stamp=$(mktemp) && sleep 1
/opt/IsaacLab/isaaclab.sh -p /opt/brainstack-tree/isaaclab/stamp_prim_train.py "$@"
rc=$?
ckpt=$(find logs/rsl_rl -name "model_*.pt" -newer "$stamp" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d" " -f2-)
if [ "$rc" -eq 0 ] && [ -n "$ckpt" ]; then
    echo "STAMP_PRIM_TRAIN_CKPT: /checkpoints/isaaclab/runs/$ckpt $(sha256sum "$ckpt" | cut -d" " -f1)"
    echo "STAMP_PRIM_TRAIN_OK"
fi
exit "$rc"'
        args+=(--entrypoint bash "$IMAGE" -c "$inner" stamp-prim-train --task "$TASK" --headless
               --reward "$REWARD" "${extra[@]}") ;;
    eval)
        marker=STAMP_PRIM_EVAL_OK
        args+=("$IMAGE" "$TREE/isaaclab/stamp_prim_eval.py" --headless --primitive "$PRIMITIVE"
               --reward "$REWARD" --episodes "$EPISODES" --seed "$SEED" --out "$OUT" --commit "$commit")
        if [[ $SCRIPTED -eq 1 ]]; then args+=(--scripted)
        elif [[ -n $CHECKPOINT ]]; then args+=(--checkpoint "$CHECKPOINT" --sha256 "$SHA")
        else args+=(--executor "$EXECUTOR" --sha256 "$SHA"); fi ;;
    *)
        marker=STAMP_EXEC_OK
        args+=("$IMAGE" "$TREE/isaaclab/stamp_exec.py" --mode "$mode"
               --dir "/checkpoints/isaaclab/executor/stamp/$LABEL" --commit "$commit" "${extra[@]}")
        [[ $mode == fit ]] || args+=(--headless) ;;
esac
echo "stamp prim $mode: ${PRIMITIVE:-$LABEL} ${REWARD} commit=$commit"

if [[ $DRY_RUN -eq 1 ]]; then
    printf 'dry run: docker'; printf ' %q' "${args[@]}"; printf '\n'
    exit 0
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "$IMAGE not built — run 'make isaaclab.build' first."
[[ -d "$NAS_CHECKPOINTS" ]] || die "$NAS_CHECKPOINTS missing (NFS not mounted?)"

mkdir -p logs
log="logs/stamp_prim_${mode}_${PRIMITIVE:-$LABEL}.log"
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
echo "STAMP_PRIM_WALL_S: $(( $(date +%s) - t0 )) mode=$mode what=${PRIMITIVE:-$LABEL} commit=$commit" | tee -a "$log"

# The marker, not the exit code: Kit exits 0 after complaining often enough.
if [[ $rc -eq 0 ]] && grep -aq "^$marker" "$log"; then
    echo "stamp prim $mode: OK ($marker)"
    exit 0
fi
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "stamp prim $mode: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "stamp prim $mode: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
