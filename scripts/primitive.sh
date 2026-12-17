#!/usr/bin/env bash
#
# Host wrapper for the Synergy primitive envs (isaaclab/primitive_*.py: Franka transport and
# tilt of a held object, task-space action) on the Isaac Lab image. GPU: a detached job, one
# at a time:
#
#   robolab-job start prim-check --gpu --dir <repo> -- make isaaclab.prim.check PRIM=transport
#   robolab-job start prim-train --gpu --dir <repo> -- make isaaclab.prim.train PRIM=tilt
#   robolab-job start prim-eval  --gpu --dir <repo> -- make isaaclab.prim.eval PRIM=tilt ARGS="--checkpoint /checkpoints/..."
#
#   scripts/primitive.sh check --primitive transport|tilt [--num-envs 4096] [--seed 0]
#                              [--hold-steps 50] [--label NAME] [--timeout SEC] [--dry-run]
#       isaaclab/primitive_check.py: the object is held after the reset (>= 95 %), the
#       parameters and the randomisation vary, a scripted controller reaches them, a released
#       object does not score. Summary -> $NAS_CHECKPOINTS/isaaclab/primitives/check/
#       <primitive>_<label>_seed<S>.json. Success = PRIMITIVE_CHECK_OK.
#   scripts/primitive.sh train --primitive transport|tilt [--timeout SEC] [--dry-run] [--] [train.py args...]
#       isaaclab/primitive_train.py (upstream rsl_rl train.py, the task's PPO config, the
#       hand-written reference reward: reward=handwritten). Runs land in
#       $NAS_CHECKPOINTS/isaaclab/runs/logs/rsl_rl/synergy_<primitive>_franka/<date>/.
#       Success = exit 0 AND a model_*.pt written by THIS run (PRIMITIVE_TRAIN_OK).
#   scripts/primitive.sh eval --primitive transport|tilt --checkpoint /checkpoints/...
#                             [--episodes 4096] [--seed 1000000] [--reward handwritten]
#                             [--out /checkpoints/....json] [--timeout SEC] [--dry-run]
#                             [--checkpoint-sha256 HEX] [--off-axis]
#       isaaclab/primitive_eval.py: the val protocol (seed block 1,000,000, last step before
#       the time-out, Wilson 95% CI). PRIMITIVE_EVAL_OK = it ran; the score is the result.
#       --checkpoint-sha256: the file must have this full sha256 or it is not loaded.
#       --off-axis (opt-in diagnostic): also records the object's rotation / displacement
#       from the episode start and the six bounded arm-action channels. The sha256 check is
#       then mandatory (default: the reference teacher's in isaaclab/README.md). Summary ->
#       offaxis_<ckpt>_seed<S>_n<N>.json + .npz (per-episode values) beside the checkpoint,
#       log -> logs/primitive_offaxis_<primitive>.log; the plain eval's files are not touched.
#   scripts/primitive.sh eval --primitive transport|tilt --hold-still [--episodes 4096] [--seed 1000000]
#       The hold-still baseline of that diagnostic: NO checkpoint, zero arm action, gripper
#       closed (what grasp settling and the IK do on their own). Implies --off-axis and
#       reward=none. Summary -> $NAS_CHECKPOINTS/isaaclab/primitives/holdstill/
#       offaxis_holdstill_<primitive>_seed<S>_n<N>.json + .npz, log ->
#       logs/primitive_holdstill_<primitive>.log.
#       --arm-term generator (hold-still only): the same baseline on the Synergy generator's
#       arm term (ik_actions.TcpDifferentialIKAction, relative to the measured pose, no held
#       target; D34(b)). Summary -> offaxis_holdstill_generator-ik_<primitive>_seed<S>_n<N>.json,
#       log -> logs/primitive_holdstill_generator-ik_<primitive>.log.
#   scripts/primitive.sh train ... --reward handwritten-v2
#       trains on the v2 hand-written reward (isaaclab/primitive_reward_v2.py) instead of the
#       reference; score its checkpoint with eval ... --reward handwritten-v2.
#   --primitive push|press (D41): the unheld-object envs. check = reset + step at the env
#       count, the parameter / randomisation ranges, invalid resets, a do-nothing rollout
#       that must not score (PRIMITIVE_CHECK_OK); train / eval as above with the reference
#       reward only; --off-axis / --hold-still are refused (they measure a held object).
#
# Runs from the TREE (isaaclab/, isaac/ and synergy/ bind-mounted read-only): no image
# rebuild after an edit. Seeds of a test split are refused (exit 2).
# Exit codes: 0 ok · 1 the run failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

usage() { sed -n '2,49p' "$0"; }

mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "$mode" in
    check|train|eval) ;;
    -h|--help) usage; exit 0 ;;
    *) echo "usage: scripts/primitive.sh check|train|eval --primitive transport|tilt|push|press [options] (got '${mode}')" >&2; exit 2 ;;
esac

PRIMITIVE=""
NUM_ENVS=4096
HOLD_STEPS=50
LABEL="check"
CHECKPOINT=""
EPISODES=4096
SEED=""
REWARD="handwritten"
REWARD_GIVEN=0
OUT=""
CKPT_SHA=""
OFF_AXIS=0
HOLD_STILL=0
ARM_TERM=primitive
TRAIN_REWARD="handwritten"
DRY_RUN=0
case "$mode" in
    check) TIMEOUT="${PRIMITIVE_CHECK_TIMEOUT:-1800}" ;;
    eval)  TIMEOUT="${PRIMITIVE_EVAL_TIMEOUT:-1800}" ;;
    *)     TIMEOUT="${PRIMITIVE_TRAIN_TIMEOUT:-21600}" ;;
esac
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --primitive) PRIMITIVE="${2:-}"; shift 2 ;;
        --timeout)   TIMEOUT="${2:-}"; shift 2 ;;
        --dry-run)   DRY_RUN=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        --)          shift; if [[ $mode == train ]]; then extra+=("$@"); break; fi
                     echo "unexpected -- for $mode" >&2; exit 2 ;;
        --seed)
            if [[ $mode == train ]]; then extra+=("$1" "${2:-}"); else SEED="${2:-}"; fi; shift 2 ;;
        --num-envs|--num_envs)
            if [[ $mode == check ]]; then NUM_ENVS="${2:-}"
            elif [[ $mode == train ]]; then extra+=(--num_envs "${2:-}")
            else echo "unknown argument for $mode: $1 (eval takes --episodes)" >&2; exit 2; fi
            shift 2 ;;
        --hold-steps|--label)
            [[ $mode == check ]] || { echo "unknown argument for $mode: $1" >&2; exit 2; }
            if [[ $1 == --label ]]; then LABEL="${2:-}"; else HOLD_STEPS="${2:-}"; fi; shift 2 ;;
        --off-axis)
            [[ $mode == eval ]] || { echo "unknown argument for $mode: $1" >&2; exit 2; }
            OFF_AXIS=1; shift ;;
        --hold-still)
            [[ $mode == eval ]] || { echo "unknown argument for $mode: $1" >&2; exit 2; }
            HOLD_STILL=1; shift ;;
        --arm-term)
            [[ $mode == eval ]] || { echo "unknown argument for $mode: $1" >&2; exit 2; }
            ARM_TERM="${2:-}"; shift 2 ;;
        --checkpoint-sha256)
            [[ $mode == eval ]] || { echo "unknown argument for $mode: $1" >&2; exit 2; }
            CKPT_SHA="${2:-}"; shift 2 ;;
        --reward)
            if [[ $mode == train ]]; then TRAIN_REWARD="${2:-}"; extra+=("$1" "${2:-}")
            elif [[ $mode == eval ]]; then REWARD="${2:-}"; REWARD_GIVEN=1
            else echo "unknown argument for $mode: $1" >&2; exit 2; fi
            shift 2 ;;
        --checkpoint|--episodes|--out)
            [[ $mode == eval ]] || { if [[ $mode == train ]]; then extra+=("$1"); shift; continue; fi
                                     echo "unknown argument for $mode: $1" >&2; exit 2; }
            case "$1" in
                --checkpoint) CHECKPOINT="${2:-}" ;; --episodes) EPISODES="${2:-}" ;;
                --out) OUT="${2:-}" ;;
            esac
            shift 2 ;;
        *)
            if [[ $mode == train ]]; then extra+=("$1"); shift
            else echo "unknown argument for $mode: $1" >&2; exit 2; fi ;;
    esac
done

case "$PRIMITIVE" in
    transport) TASK="Isaac-Synergy-Transport-Franka-v0" ;;
    tilt)      TASK="Isaac-Synergy-Tilt-Franka-v0" ;;
    push)      TASK="Isaac-Synergy-Push-Franka-v0" ;;
    press)     TASK="Isaac-Synergy-Press-Franka-v0" ;;
    *) echo "--primitive must be transport, tilt, push or press (got '$PRIMITIVE'); make ... PRIM=transport" >&2; exit 2 ;;
esac
if [[ $PRIMITIVE == push || $PRIMITIVE == press ]] && [[ $OFF_AXIS -eq 1 || $HOLD_STILL -eq 1 ]]; then
    echo "--off-axis / --hold-still measure a held object: transport and tilt only (got $PRIMITIVE)" >&2; exit 2
fi
if [[ -z "$SEED" ]]; then
    if [[ $mode == eval ]]; then SEED=1000000; else SEED=0; fi
fi
for v in "$NUM_ENVS" "$HOLD_STEPS" "$TIMEOUT" "$EPISODES"; do
    [[ "$v" =~ ^[0-9]+$ && "$v" -gt 0 ]] || { echo "not a positive integer: '$v'" >&2; exit 2; }
done
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "not a non-negative integer: '$SEED'" >&2; exit 2; }
# synergy/splits.py: train [0, 1e6), val [1e6, 2e6); everything above is calib or a test split.
if [[ $mode != train && "$SEED" -ge 2000000 ]]; then
    echo "--seed $SEED is outside the train and val blocks: test splits are never used (PLAN.md 3 rule 4)" >&2; exit 2
fi
[[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--label must be [A-Za-z0-9_-]+ (got '$LABEL')" >&2; exit 2; }
if [[ $HOLD_STILL -eq 1 ]]; then
    # the baseline: no policy, so no checkpoint, no hash and no reward; the diagnostic is its result
    if [[ -n $CHECKPOINT || -n $CKPT_SHA ]]; then
        echo "--hold-still takes no --checkpoint / --checkpoint-sha256 (it loads no policy)" >&2; exit 2
    fi
    if [[ $REWARD_GIVEN -eq 1 && $REWARD != none ]]; then
        echo "--hold-still has reward=none (got --reward '$REWARD')" >&2; exit 2
    fi
    REWARD=none
    OFF_AXIS=1
fi
case "$ARM_TERM" in primitive|generator) ;; *) echo "--arm-term must be primitive or generator (got '$ARM_TERM')" >&2; exit 2 ;; esac
if [[ $ARM_TERM != primitive && $HOLD_STILL -eq 0 ]]; then
    echo "--arm-term generator is for the hold-still baseline only (add --hold-still)" >&2; exit 2
fi
[[ "$REWARD" =~ ^[A-Za-z0-9_:.-]+$ ]] || { echo "--reward must be [A-Za-z0-9_:.-]+ (got '$REWARD')" >&2; exit 2; }
[[ "$TRAIN_REWARD" =~ ^[A-Za-z0-9_:.-]+$ ]] || { echo "--reward must be [A-Za-z0-9_:.-]+ (got '$TRAIN_REWARD')" >&2; exit 2; }
if [[ $mode == eval && $HOLD_STILL -eq 0 && $CHECKPOINT != /checkpoints/* ]]; then
    echo "--checkpoint must be a container path under /checkpoints (= \$NAS_CHECKPOINTS), got '$CHECKPOINT'" >&2; exit 2
fi
if [[ -n $CKPT_SHA && ! $CKPT_SHA =~ ^[0-9a-f]{64}$ ]]; then
    echo "--checkpoint-sha256 must be the full sha256, 64 lower-case hex digits (got '$CKPT_SHA')" >&2; exit 2
fi
out_stem=eval
log_tag="$mode"
if [[ $OFF_AXIS -eq 1 ]]; then out_stem=offaxis; log_tag=offaxis; fi
if [[ $HOLD_STILL -eq 1 ]]; then
    log_tag=holdstill
    hs_tag=""
    [[ $ARM_TERM == generator ]] && { log_tag=holdstill_generator-ik; hs_tag="generator-ik_"; }
    [[ -n $OUT ]] || OUT="/checkpoints/isaaclab/primitives/holdstill/offaxis_holdstill_${hs_tag}${PRIMITIVE}_seed${SEED}_n${EPISODES}.json"
fi
if [[ $mode == eval && -z $OUT ]]; then
    OUT="$(dirname "$CHECKPOINT")/${out_stem}_$(basename "$CHECKPOINT" .pt)_seed${SEED}_n${EPISODES}.json"
fi
if [[ $mode == eval && $OUT != *.json ]]; then
    echo "--out must end in .json (got '$OUT')" >&2; exit 2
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
name="brainstack-primitive-$mode"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES
      -v "$repo_root/isaaclab:$TREE/isaaclab:ro"
      -v "$repo_root/isaac:$TREE/isaac:ro"
      -v "$repo_root/synergy:$TREE/synergy:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for c in "${caches[@]}"; do args+=(-v "$c"); done

if [[ $mode == check ]]; then
    out_rel="isaaclab/primitives/check/${PRIMITIVE}_${LABEL}_seed${SEED}.json"
    args+=("$IMAGE" "$TREE/isaaclab/primitive_check.py" --headless --task "$TASK"
           --num_envs "$NUM_ENVS" --seed "$SEED" --hold-steps "$HOLD_STEPS" --commit "$commit"
           --out "/checkpoints/$out_rel")
    marker="PRIMITIVE_CHECK_OK"
    echo "primitive check: task=$TASK num_envs=$NUM_ENVS seed=$SEED hold_steps=$HOLD_STEPS commit=$commit"
    echo "                 summary -> $NAS_CHECKPOINTS/$out_rel"
elif [[ $mode == eval ]]; then
    args+=("$IMAGE" "$TREE/isaaclab/primitive_eval.py" --headless --task "$TASK")
    if [[ $HOLD_STILL -eq 1 ]]; then args+=(--hold-still); extra+=(--hold-still)
        [[ $ARM_TERM == primitive ]] || { args+=(--arm-term "$ARM_TERM"); extra+=(--arm-term "$ARM_TERM"); }
    else args+=(--checkpoint "$CHECKPOINT"); fi
    args+=(--episodes "$EPISODES" --seed "$SEED" --reward "$REWARD"
           --commit "$commit" --out "$OUT")
    [[ -n $CKPT_SHA ]] && { args+=(--checkpoint-sha256 "$CKPT_SHA"); extra+=(--checkpoint-sha256 "$CKPT_SHA"); }
    [[ $OFF_AXIS -eq 1 ]] && { args+=(--off-axis); extra+=(--off-axis); }
    marker="PRIMITIVE_EVAL_OK"
    echo "primitive eval: task=$TASK checkpoint=${CHECKPOINT:-none (hold-still)} episodes=$EPISODES seed=$SEED reward=$REWARD commit=$commit"
    echo "                summary -> $OUT"
    [[ $OFF_AXIS -eq 1 ]] && echo "                off-axis diagnostic: per-episode values -> ${OUT%.json}.npz"
else
    # train.py writes ./logs/rsl_rl/<experiment>/<timestamp>/ relative to the cwd, so the cwd
    # is the NFS run root. The stamp file makes "a checkpoint from THIS run" checkable.
    inner='set -o pipefail
mkdir -p /checkpoints/isaaclab/runs && cd /checkpoints/isaaclab/runs || exit 2
stamp=$(mktemp) && sleep 1
/opt/IsaacLab/isaaclab.sh -p /opt/brainstack-tree/isaaclab/primitive_train.py "$@"
rc=$?
ckpt=$(find logs/rsl_rl -name "model_*.pt" -newer "$stamp" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d" " -f2-)
if [ "$rc" -eq 0 ] && [ -n "$ckpt" ]; then
    echo "PRIMITIVE_TRAIN_CKPT: /checkpoints/isaaclab/runs/$ckpt"
    echo "PRIMITIVE_TRAIN_OK"
fi
exit "$rc"'
    args+=(--entrypoint bash "$IMAGE" -c "$inner" primitive-train --task "$TASK" --headless "${extra[@]}")
    marker="PRIMITIVE_TRAIN_OK"
    echo "primitive train: task=$TASK reward=$TRAIN_REWARD commit=$commit args=${extra[*]:-<task defaults>} timeout=${TIMEOUT}s"
    echo "                 runs -> $NAS_CHECKPOINTS/isaaclab/runs/logs/rsl_rl/synergy_${PRIMITIVE}_franka/"
fi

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
log="logs/primitive_${log_tag}_${PRIMITIVE}.log"
echo "log:   $log"
t0=$(date +%s)
timeout "$TIMEOUT" docker "${args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
# Wall-clock of the whole container (Kit boot + scene creation included): the GPU-hours a
# tracked run books (scripts/primitive_track.py reads it from the log).
{
    echo "PRIMITIVE_WALL_S: $(( $(date +%s) - t0 ))"
    echo "PRIMITIVE_RUN: mode=$mode primitive=$PRIMITIVE commit=$commit args=${extra[*]:-}"
} | tee -a "$log"

# The marker, not the exit code: Kit exits 0 after complaining often enough.
if [[ $rc -eq 0 ]] && grep -q "^$marker" "$log"; then
    echo
    echo "primitive $mode: OK ($marker)"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "primitive $mode: FAILED — timed out after ${TIMEOUT}s" >&2
else
    echo "primitive $mode: FAILED — exit $rc, no $marker in the output above" >&2
fi
exit 1
