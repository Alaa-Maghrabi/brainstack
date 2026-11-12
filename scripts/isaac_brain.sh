#!/usr/bin/env bash
#
# make isaac.brain — the brain's closed loop on the Z1 pick-and-place task in
# Isaac: GR00T given the flat instruction vs GR00T given Cosmos-Reason2-2B's
# subgoals, on the same scenes. SIM ONLY.
#
# Four steps, in the order that fits the GPU (the reasoner is loaded, measured
# and gone before the policy server comes up; nothing is estimated):
#
#   1. frames  brainstack-isaac  isaac/z1_brain.py (Z1_BRAIN_PHASE=frames): every
#              episode's scene reset once, first viewer frame -> <output>/frames.json
#   2. plan    brainstack-groot  reasoner/plan_frames.py: frame + instruction ->
#              subgoals -> <output>/plans.json (reasoner VRAM peak measured)
#   3. serve   scripts/groot_serve.sh --detach: the policy on 127.0.0.1:<port>
#              (skipped for --policy expert, the in-process harness stub)
#   4. run     brainstack-isaac  isaac/z1_brain.py (Z1_BRAIN_PHASE=run): both arms
#              per episode -> episodes/*.json, videos/*.mp4, summary.json
#   then the server is stopped and the summary's metrics are logged (phase 5).
#
#   scripts/isaac_brain.sh [--policy expert|/checkpoints/...|replay:/data/...] [--embodiment TAG]
#                          [--per-instruction 5 | --episodes N] [--split id|shift] [--seed INDEX]
#                          [--arms flat,subgoal] [--frames N] [--fps N]
#                          [--n-action-steps 8] [--steps-per-subgoal N]
#                          [--state-layout key:dim,...] [--max-new-tokens 512]
#                          [--output DIR] [--overwrite] [--label NAME] [--run-name NAME]
#                          [--no-video] [--camera-res WxH] [--image-res WxH]
#                          [--physics-device cuda:0|cpu] [--mesh-root DIR]
#                          [--inject-blank EP:FRAME,...] [--port 8604]
#                          [--feedforward difference|none]
#                          [--phase frames|plan|run|all] [--timeout SEC] [--attempts N]
#                          [--dry-run]
#
# --policy expert (default) runs the scripted pick-and-place expert as the policy:
#   no GR00T server, the harness check. A checkpoint path is served by step 3.
# --policy replay:<dataset root> (a container path under /data, e.g.
#   replay:/data/lerobot/brainstack/z1_sim_pickplace_v0) feeds a pick-and-place
#   harvest's OWN recorded actions back through the runner, in chunks, exactly as
#   a served checkpoint's are: the first --episodes N (default
#   10) episodes the expert placed, each reset to its stored randomization. Flat
#   arm only, no plan, no server. Tracked: sim_pick_place_success_rate_flat and
#   replay_tracking_error_{max,mean}_rad (+ per joint) against the recorded states.
# --feedforward difference (default) sends every position command with a velocity
#   target = the difference of consecutive chunk rows x fps, as the harvest sent
#   the expert's reference rate; none = position-only (the drive before t_f1165fcc:
#   it lags a moving command, replay 9/12). The expert stub sends its own.
# --per-instruction N (default 5) runs the first seeded episodes that hold at least
#   N of EVERY instruction (the instruction is part of each episode's seeded draw,
#   so the total is a little over 2N); --episodes N runs exactly N instead.
# --arms flat skips steps 1 and 2 (nothing to plan).
# --output (container path) defaults to /checkpoints/isaac/brain/<label>_<split>_seed<index>.
# --dry-run runs the WHOLE pipeline on fakes (isaac/brain_loop.py --dry-run: a
#   kinematic scene, a canned planner, the expert stub — no Isaac, no model, a
#   temp dir), prints the docker commands a real run would issue and the
#   preflight status, and exits 0 even without the GPU or the images.
#
# GPU: llama-server holds ~26 GB of the 5090, so run the whole thing as ONE job:
#   robolab-job start isaac-brain --gpu --dir <repo> -- make isaac.brain ARGS="--policy <ckpt>"
# The reasoner/ and groot/ trees are bind-mounted into the Isaac container (the
# shared planning/switching module and the policy client), so an edit there is
# live; an edit under isaac/ needs `make isaac.build`.
#
# Exit 0 summary written + logged · 1 a step failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAAC_IMAGE:-brainstack-isaac:latest}"
GROOT_IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
REASONER_MODEL="${REASONER_MODEL:-/models/cosmos-reason2-2b}"
POLICY="${Z1_BRAIN_POLICY:-expert}"
EMBODIMENT="${Z1_BRAIN_EMBODIMENT:-NEW_EMBODIMENT}"
# Exactly N episodes, or (the default) as many as hold PER_INSTRUCTION of each instruction.
EPISODES="${Z1_BRAIN_EPISODES:-}"
PER_INSTRUCTION="${Z1_BRAIN_PER_INSTRUCTION:-}"
SPLIT="${Z1_BRAIN_SPLIT:-id}"
SEED="${Z1_BRAIN_SEED:-0}"
ARMS="${Z1_BRAIN_ARMS:-}"   # default: flat,subgoal — a replay: flat
PORT="${Z1_BRAIN_POLICY_PORT:-8604}"
# Everything below stays empty unless chosen, so brain_loop.py keeps owning the defaults.
FRAMES="${Z1_BRAIN_FRAMES:-}"
FPS="${Z1_BRAIN_FPS:-}"
N_ACTION_STEPS="${Z1_BRAIN_N_ACTION_STEPS:-}"
STEPS_PER_SUBGOAL="${Z1_BRAIN_STEPS_PER_SUBGOAL:-}"
STATE_LAYOUT="${Z1_BRAIN_STATE_LAYOUT:-}"
OUTPUT="${Z1_BRAIN_OUTPUT:-}"
OVERWRITE="${Z1_BRAIN_OVERWRITE:-}"
LABEL="${Z1_BRAIN_POLICY_LABEL:-}"
VIDEO="${Z1_BRAIN_VIDEO:-}"
CAMERA_RES="${Z1_BRAIN_CAMERA_RES:-}"
IMAGE_RES="${Z1_BRAIN_IMAGE_RES:-}"
PHYSICS_DEVICE="${Z1_BRAIN_PHYSICS_DEVICE:-}"
INJECT_BLANK="${Z1_BRAIN_INJECT_BLANK:-}"
START_FRAME_TOL="${Z1_BRAIN_START_FRAME_TOL:-}"
FEEDFORWARD="${Z1_BRAIN_FEEDFORWARD:-}"
MESH_ROOT="${Z1_MESH_ROOT:-}"
MAX_NEW_TOKENS="${Z1_BRAIN_MAX_NEW_TOKENS:-512}"
RUN_NAME="${Z1_BRAIN_RUN_NAME:-}"
PHASE="all"
TIMEOUT="${Z1_BRAIN_TIMEOUT:-7200}"
READY_TIMEOUT="${GROOT_SERVE_READY_TIMEOUT:-900}"
# Kit segfaults intermittently in the RTX stack on this host (exit 139); same
# bounded, loud retry as scripts/isaac_eval.sh.
ATTEMPTS="${Z1_BRAIN_ATTEMPTS:-3}"
SERVER_NAME="brainstack-groot-serve-brain"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy)     POLICY="${2:-}"; shift 2 ;;
        --embodiment) EMBODIMENT="${2:-}"; shift 2 ;;
        --episodes)   EPISODES="${2:-}"; [[ -n "$EPISODES" ]] || EPISODES=invalid; shift 2 ;;
        --per-instruction) PER_INSTRUCTION="${2:-}"; [[ -n "$PER_INSTRUCTION" ]] || PER_INSTRUCTION=invalid; shift 2 ;;
        --split)      SPLIT="${2:-}"; shift 2 ;;
        --seed)       SEED="${2:-}"; shift 2 ;;
        --arms)       ARMS="${2:-}"; shift 2 ;;
        --frames)     FRAMES="${2:-}"; shift 2 ;;
        --fps)        FPS="${2:-}"; shift 2 ;;
        --n-action-steps)    N_ACTION_STEPS="${2:-}"; shift 2 ;;
        --steps-per-subgoal) STEPS_PER_SUBGOAL="${2:-}"; shift 2 ;;
        --state-layout)      STATE_LAYOUT="${2:-}"; shift 2 ;;
        --max-new-tokens)    MAX_NEW_TOKENS="${2:-}"; shift 2 ;;
        --output)     OUTPUT="${2:-}"; shift 2 ;;
        --overwrite)  OVERWRITE=1; shift ;;
        --label)      LABEL="${2:-}"; shift 2 ;;
        --run-name)   RUN_NAME="${2:-}"; shift 2 ;;
        --no-video)   VIDEO=0; shift ;;
        --camera-res) CAMERA_RES="${2:-}"; shift 2 ;;
        --image-res)  IMAGE_RES="${2:-}"; shift 2 ;;
        --physics-device) PHYSICS_DEVICE="${2:-}"; shift 2 ;;
        --mesh-root)  MESH_ROOT="${2:-}"; shift 2 ;;
        --inject-blank) INJECT_BLANK="${2:-}"; shift 2 ;;
        --start-frame-tol) START_FRAME_TOL="${2:-}"; shift 2 ;;
        --feedforward) FEEDFORWARD="${2:-}"; [[ -n "$FEEDFORWARD" ]] || FEEDFORWARD=invalid; shift 2 ;;
        --port)       PORT="${2:-}"; shift 2 ;;
        --phase)      PHASE="${2:-}"; shift 2 ;;
        --timeout)    TIMEOUT="${2:-}"; shift 2 ;;
        --attempts)   ATTEMPTS="${2:-}"; shift 2 ;;
        --dry-run)    DRY_RUN=1; shift ;;
        -h|--help)    sed -n '2,61p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$SPLIT" in id|shift) ;; *) echo "--split must be id or shift, got '$SPLIT'" >&2; exit 2 ;; esac
case "$FEEDFORWARD" in ""|difference|none) ;; *) echo "--feedforward must be difference or none, got '$FEEDFORWARD'" >&2; exit 2 ;; esac
case "$PHASE" in frames|plan|run|all) ;; *) echo "--phase must be frames, plan, run or all, got '$PHASE'" >&2; exit 2 ;; esac
[[ -n "$POLICY" ]] || { echo "--policy needs 'expert', a checkpoint path or replay:<dataset root>" >&2; exit 2; }
case "$POLICY" in expert) kind=expert ;; replay:*) kind=replay ;; *) kind=checkpoint ;; esac
if [[ "$kind" == replay ]]; then
    # Recorded actions do not depend on the instruction: one arm, nothing to plan,
    # and the episodes are the dataset's, not seeded draws per instruction.
    REPLAY_ROOT="${POLICY#replay:}"; REPLAY_ROOT="${REPLAY_ROOT%/}"
    if [[ "$REPLAY_ROOT" != /data/* ]]; then
        echo "--policy replay:<dataset root> needs a container path under /data (e.g. replay:/data/lerobot/brainstack/z1_sim_pickplace_v0), got '$POLICY'" >&2
        exit 2
    fi
    if [[ -n "$ARMS" && "$ARMS" != flat ]]; then
        echo "--policy replay:... runs the flat arm only, got --arms '$ARMS'" >&2; exit 2
    fi
    if [[ -n "$PER_INSTRUCTION" ]]; then
        echo "--per-instruction does not apply to a replay; use --episodes N (the dataset's first N expert-successful episodes)" >&2
        exit 2
    fi
    ARMS=flat
    [[ -n "$EPISODES" ]] || EPISODES=10
fi
[[ -n "$ARMS" ]] || ARMS=flat,subgoal
case "$ARMS" in flat,subgoal|subgoal,flat|flat|subgoal) ;;
    *) echo "--arms must be flat,subgoal or one of them, got '$ARMS'" >&2; exit 2 ;; esac
if [[ -n "$EPISODES" && -n "$PER_INSTRUCTION" ]]; then
    echo "--episodes (exactly N) and --per-instruction (at least N of each instruction) exclude each other" >&2
    exit 2
fi
[[ -z "$EPISODES" && -z "$PER_INSTRUCTION" ]] && PER_INSTRUCTION=5
if [[ -n "$EPISODES" ]]; then
    count_var=EPISODES; count_env="Z1_BRAIN_EPISODES=$EPISODES"
    count_flag="--episodes $EPISODES"; count_say="episodes=$EPISODES"
else
    count_var=PER_INSTRUCTION; count_env="Z1_BRAIN_PER_INSTRUCTION=$PER_INSTRUCTION"
    count_flag="--per-instruction $PER_INSTRUCTION"; count_say="episodes=>=$PER_INSTRUCTION per instruction"
fi
for v in "$count_var" TIMEOUT ATTEMPTS MAX_NEW_TOKENS; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be a positive integer (got '${!v}')" >&2; exit 2; }
done
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "--seed must be a non-negative integer (the eval seed index), got '$SEED'" >&2; exit 2; }
[[ "$PORT" =~ ^[1-9][0-9]*$ && "$PORT" -le 65535 ]] || { echo "--port must be a TCP port (got '$PORT')" >&2; exit 2; }
if [[ "$kind" == checkpoint && "$POLICY" != /* ]]; then
    echo "--policy must be 'expert', replay:<dataset root> or an absolute container path (e.g. /checkpoints/groot/finetune/<run>/checkpoint-N), got '$POLICY'" >&2
    exit 2
fi
needs_plan=1
[[ "$ARMS" == flat ]] && needs_plan=0
if [[ "$needs_plan" -eq 0 && ( "$PHASE" == frames || "$PHASE" == plan ) ]]; then
    echo "--arms flat has nothing to plan: --phase $PHASE does not apply" >&2
    exit 2
fi

# The label and the output are decided HERE and handed to every step, so the
# three containers agree on the run directory. Same rule as brain_loop.policy_label.
if [[ -z "$LABEL" ]]; then
    if [[ "$kind" == expert ]]; then
        LABEL=expert
    elif [[ "$kind" == replay ]]; then
        LABEL="replay-$(basename "$REPLAY_ROOT")"
    else
        p="${POLICY%/}"
        ck="$(basename "$p")"
        run="$(basename "$(dirname "$p")")"
        if [[ "$ck" =~ ^checkpoint-[0-9]+$ && -n "$run" && "$run" != "/" && "$run" != "." ]]; then
            LABEL="$run-$ck"
        else
            LABEL="$ck"
        fi
    fi
fi
LABEL="$(printf '%s' "$LABEL" | tr -c 'A-Za-z0-9._-' '-')"
[[ -n "$OUTPUT" ]] || OUTPUT="/checkpoints/isaac/brain/${LABEL}_${SPLIT}_seed${SEED}"
if [[ "$OUTPUT" != /checkpoints/* ]]; then
    echo "--output must be a container path under /checkpoints (the plan and run containers share it), got '$OUTPUT'" >&2
    exit 2
fi
host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
host_policy="${POLICY/#\/models/$NAS_CHECKPOINTS/models}"
host_policy="${host_policy/#\/checkpoints/$NAS_CHECKPOINTS}"
host_reasoner="${REASONER_MODEL/#\/models/$NAS_CHECKPOINTS/models}"

# The run's configuration, as the Isaac containers (and the dry run) read it.
envs=("Z1_BRAIN_POLICY=$POLICY" "Z1_BRAIN_POLICY_LABEL=$LABEL" "Z1_BRAIN_ARMS=$ARMS"
      "$count_env" "Z1_BRAIN_SPLIT=$SPLIT" "Z1_BRAIN_SEED=$SEED"
      "Z1_BRAIN_OUTPUT=$OUTPUT")
[[ -n "$FRAMES" ]] && envs+=("Z1_BRAIN_FRAMES=$FRAMES")
[[ -n "$FPS" ]] && envs+=("Z1_BRAIN_FPS=$FPS")
[[ -n "$N_ACTION_STEPS" ]] && envs+=("Z1_BRAIN_N_ACTION_STEPS=$N_ACTION_STEPS")
[[ -n "$STEPS_PER_SUBGOAL" ]] && envs+=("Z1_BRAIN_STEPS_PER_SUBGOAL=$STEPS_PER_SUBGOAL")
[[ -n "$STATE_LAYOUT" ]] && envs+=("Z1_BRAIN_STATE_LAYOUT=$STATE_LAYOUT")
[[ -n "$OVERWRITE" ]] && envs+=("Z1_BRAIN_OVERWRITE=$OVERWRITE")
[[ -n "$VIDEO" ]] && envs+=("Z1_BRAIN_VIDEO=$VIDEO")
[[ -n "$CAMERA_RES" ]] && envs+=("Z1_BRAIN_CAMERA_RES=$CAMERA_RES")
[[ -n "$IMAGE_RES" ]] && envs+=("Z1_BRAIN_IMAGE_RES=$IMAGE_RES")
[[ -n "$PHYSICS_DEVICE" ]] && envs+=("Z1_BRAIN_PHYSICS_DEVICE=$PHYSICS_DEVICE")
[[ -n "$INJECT_BLANK" ]] && envs+=("Z1_BRAIN_INJECT_BLANK=$INJECT_BLANK")
[[ -n "$START_FRAME_TOL" ]] && envs+=("Z1_BRAIN_START_FRAME_TOL=$START_FRAME_TOL")
[[ -n "$FEEDFORWARD" ]] && envs+=("Z1_BRAIN_FEEDFORWARD=$FEEDFORWARD")
[[ "$kind" == checkpoint ]] && envs+=("Z1_BRAIN_POLICY_HOST=127.0.0.1" "Z1_BRAIN_POLICY_PORT=$PORT"
                                       "Z1_BRAIN_POLICY_WAIT=$READY_TIMEOUT")

# Same documented 6.0.1 cache set, and the same named volumes, as the harvest.
caches=(
    brainstack-isaac-cache:/isaac-sim/.cache
    brainstack-isaac-compute-cache:/isaac-sim/.nv/ComputeCache
    brainstack-isaac-logs:/isaac-sim/.nvidia-omniverse/logs
    brainstack-isaac-config:/isaac-sim/.nvidia-omniverse/config
    brainstack-isaac-data:/isaac-sim/.local/share/ov/data
    brainstack-isaac-pkg:/isaac-sim/.local/share/ov/pkg
    brainstack-isaac-hub:/var/cache/hub
)
name="brainstack-isaac-brain"
# The shared planning/switching module (reasoner/) and the policy client (groot/)
# come from the checkout, read-only: one copy, the tree's.
tree_mounts=(-v "$repo_root/reasoner:/opt/brainstack-reasoner:ro"
             -v "$repo_root/groot:/opt/brainstack-groot:ro")
isaac_args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
            -v "$NAS_DATASETS:/data"
            -v "$NAS_CHECKPOINTS:/checkpoints"
            "${tree_mounts[@]}")
for e in "${envs[@]}"; do isaac_args+=(-e "$e"); done
if [[ -n "$MESH_ROOT" ]]; then
    [[ -d "$MESH_ROOT" ]] || { echo "--mesh-root $MESH_ROOT is not a directory." >&2; exit 2; }
    isaac_args+=(-v "$MESH_ROOT:/meshes:ro" -e "Z1_MESH_ROOT=/meshes")
fi
for c in "${caches[@]}"; do isaac_args+=(-v "$c"); done
frames_args=("${isaac_args[@]}" -e "Z1_BRAIN_PHASE=frames")
run_args=("${isaac_args[@]}" -e "Z1_BRAIN_PHASE=run")
# The policy server publishes 127.0.0.1:<port> on the HOST; the run container
# shares the host's network namespace to reach it. Nothing listens on the LAN.
[[ "$kind" == checkpoint ]] && run_args+=(--network host)

plan_cmd=(docker run --rm --platform linux/amd64 --gpus all --shm-size 16g
          -v "$NAS_CHECKPOINTS:/checkpoints"
          -v "$NAS_CHECKPOINTS/models:/models:ro"
          -v "$repo_root/reasoner:/opt/brainstack-reasoner:ro"
          -e HF_HOME=/checkpoints/hf -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_OFFLINE=1
          -e REASONER_MODEL="$REASONER_MODEL"
          "$GROOT_IMAGE" python /opt/brainstack-reasoner/plan_frames.py
          --frames "$OUTPUT/frames.json" --output "$OUTPUT/plans.json"
          --reasoner-model "$REASONER_MODEL" --max-new-tokens "$MAX_NEW_TOKENS"
          --require-device cuda --overwrite)
serve_cmd=(bash scripts/groot_serve.sh --policy "$POLICY" --port "$PORT" --embodiment "$EMBODIMENT"
           --name "$SERVER_NAME" --detach)

do_frames=0; do_plan=0; do_run=0
case "$PHASE" in
    all)    do_frames=$needs_plan; do_plan=$needs_plan; do_run=1 ;;
    frames) do_frames=1 ;;
    plan)   do_plan=1 ;;
    run)    do_run=1 ;;
esac

slug="$(printf '%s' "${LABEL}_${SPLIT}_seed${SEED}" | tr -c 'A-Za-z0-9._-' '-' | tail -c 80)"
log="logs/isaac_brain_${slug#-}.log"
server_log="${log%.log}_server.log"

echo "brain:   policy=$POLICY ($kind) arms=$ARMS split=$SPLIT $count_say frames=${FRAMES:-<300>} seed index=$SEED"
echo "output:  $OUTPUT  (frames.json, plans.json, episodes/, videos/, summary.json)"
echo "phase:   $PHASE"
[[ "$kind" != expert ]] && echo "drive:   position + velocity feedforward '${FEEDFORWARD:-difference}' (--feedforward difference|none)"
case "$VIDEO" in 0|false|no|off) echo "videos:  off (--no-video)" ;; *) echo "videos:  one mp4 per episode and arm, ${CAMERA_RES:-512x512} + caption strip" ;; esac
[[ -n "$INJECT_BLANK" ]] && echo "inject:  blank frame at (episode:frame) $INJECT_BLANK — those episodes are harness failures by design"
echo "log:     $log"

# ----------------------------------------------------------------- preflight
problems=()
check() {  # check <ok 0/1> <label> <hint>
    if [[ "$1" -eq 0 ]]; then printf '  ok       %s\n' "$2"; else printf '  MISSING  %s — %s\n' "$2" "$3"; problems+=("$2"); fi
}
echo
echo "preflight:"
docker image inspect "$IMAGE" >/dev/null 2>&1; check $? "image $IMAGE" "make isaac.build"
[[ -d "$NAS_DATASETS" && -d "$NAS_CHECKPOINTS" ]]; check $? "NFS $NAS_DATASETS + $NAS_CHECKPOINTS" "make nas.dirs (a sandboxed lane cannot see NFS)"
[[ -f "$repo_root/reasoner/subgoal_plan.py" && -f "$repo_root/reasoner/plan_frames.py" && -f "$repo_root/groot/policy_client.py" ]]
check $? "reasoner/subgoal_plan.py + plan_frames.py + groot/policy_client.py" "git checkout"
if [[ "$do_plan" -eq 1 || "$kind" == checkpoint ]]; then
    docker image inspect "$GROOT_IMAGE" >/dev/null 2>&1; check $? "image $GROOT_IMAGE" "make groot.build"
fi
if [[ "$do_plan" -eq 1 ]]; then
    [[ -f "$host_reasoner/config.json" ]]; check $? "reasoner weights $REASONER_MODEL (cosmos-reason2-2b, GATED)" \
        "HF_TOKEN in .env, HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b"
fi
if [[ "$kind" == replay ]]; then
    host_replay="${REPLAY_ROOT/#\/data/$NAS_DATASETS}"
    [[ -f "$host_replay/meta/info.json" && -f "$host_replay/meta/brainstack_domain_randomization.jsonl" ]]
    check $? "replay dataset $REPLAY_ROOT (meta/info.json + brainstack_domain_randomization.jsonl)" \
        "a pick-and-place harvest: make isaac.harvest ARGS=\"--task pick_place\""
fi
if [[ "$kind" == checkpoint && "$do_run" -eq 1 ]]; then
    [[ -f "$host_policy/config.json" ]]; check $? "policy $POLICY (config.json)" "a checkpoint-N dir written by the GR00T fine-tune"
    python3 - "$PORT" <<'PY' 2>/dev/null
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
finally:
    s.close()
PY
    check $? "host port 127.0.0.1:$PORT free" "another server is up; pass --port"
fi
if [[ "$do_run" -eq 1 && -z "$OVERWRITE" && -f "$host_output/summary.json" ]]; then
    check 1 "output $OUTPUT has no summary.json yet" "pass --overwrite or --output <dir>"
fi
if [[ "$do_frames" -eq 1 && -z "$OVERWRITE" && -f "$host_output/frames.json" ]]; then
    check 1 "output $OUTPUT has no frames.json yet" "pass --overwrite, --phase plan|run to use it, or --output <dir>"
fi

# ------------------------------------------------------------------ dry run
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo
    echo "dry run — the pipeline on FAKES (no Isaac, no reasoner, no GR00T; a temp dir):"
    echo
    fake_rc=1
    # The image's copy is what a real run executes, so prefer it; the tree copy
    # (host python3 + numpy + PIL) is the fallback before `make isaac.build`.
    if docker image inspect "$IMAGE" >/dev/null 2>&1; then
        dry=(run --rm --platform linux/amd64 "${tree_mounts[@]}")
        for e in "${envs[@]}"; do dry+=(-e "$e"); done
        timeout 600 docker "${dry[@]}" "$IMAGE" /opt/brainstack/brain_loop.py --dry-run
        fake_rc=$?
        [[ $fake_rc -ne 0 ]] && echo "  (the fake pipeline did not run in $IMAGE — stale image? run 'make isaac.build')" >&2
    fi
    if [[ $fake_rc -ne 0 ]]; then
        env "${envs[@]}" python3 isaac/brain_loop.py --dry-run
        fake_rc=$?
    fi
    if [[ $fake_rc -ne 0 ]]; then
        echo "isaac brain: dry run FAILED — the configuration was rejected or the fake pipeline broke (above)." >&2
        exit 2
    fi
    echo
    echo "commands a real run issues, in order:"
    step=1
    if [[ "$do_frames" -eq 1 ]]; then
        printf '  %d. frames: timeout %s docker ' "$step" "$TIMEOUT"; printf '%q ' "${frames_args[@]}" "$IMAGE" /opt/brainstack/z1_brain.py; echo; step=$((step + 1))
    fi
    if [[ "$do_plan" -eq 1 ]]; then
        printf '  %d. plan:   ' "$step"; printf '%q ' "${plan_cmd[@]}"; echo; step=$((step + 1))
    fi
    if [[ "$do_run" -eq 1 ]]; then
        if [[ "$kind" == checkpoint ]]; then
            printf '  %d. serve:  ' "$step"; printf '%q ' "${serve_cmd[@]}"; echo; step=$((step + 1))
        fi
        printf '  %d. run:    timeout %s docker ' "$step" "$TIMEOUT"; printf '%q ' "${run_args[@]}" "$IMAGE" /opt/brainstack/z1_brain.py; echo; step=$((step + 1))
        if [[ "$kind" == replay ]]; then
            echo "  $step. tracking: scripts/track.sh log --run-name ${RUN_NAME:-isaac-brain-$LABEL-$SPLIT} --phase 5 --status pass --metric=sim_pick_place_success_rate_flat=... --metric=replay_tracking_error_max_rad=... --metric=replay_tracking_error_mean_rad=... (+ per joint) --tag=split=$SPLIT --tag=policy=$LABEL"
        else
            echo "  $step. tracking: scripts/track.sh log --run-name ${RUN_NAME:-isaac-brain-$LABEL-$SPLIT} --phase 5 --status pass --metric=sim_pick_place_success_rate_flat=... --metric=sim_pick_place_success_rate_subgoal=... --tag=split=$SPLIT --tag=policy=$LABEL"
        fi
    fi
    echo
    if [[ ${#problems[@]} -gt 0 ]]; then
        echo "preconditions not met (${#problems[@]}): ${problems[*]}"
    else
        echo "all preconditions met"
    fi
    echo "GPU job: robolab-job start isaac-brain --gpu --dir $repo_root -- make isaac.brain ARGS=\"--policy $POLICY $count_flag --split $SPLIT\""
    echo "DRY_RUN_OK"
    exit 0
fi

if [[ ${#problems[@]} -gt 0 ]]; then
    echo "isaac brain: BLOCKED — preconditions not met: ${problems[*]}" >&2
    exit 2
fi
# Isaac Sim is an RTX application: without a GPU there is nothing to fall back to.
if ! docker run --rm --gpus all --entrypoint /bin/true "$IMAGE" >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Isaac Sim cannot run headless without one — there is no CPU fallback." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

mkdir -p logs
: > "$log"
started="$(date +%s)"

# One Isaac step (frames or run), with the bounded retry on Kit's exit 139.
# isaac_step <label> <marker> <docker args...>; sets rc and leaves "$log.attempt".
isaac_step() {
    local label="$1" marker="$2"; shift 2
    local base=("$@") attempt
    rc=0
    for attempt in $(seq 1 "$ATTEMPTS"); do
        local attempt_args=("${base[@]}")
        # A retry is the same step: let it replace whatever the crashed attempt left.
        [[ $attempt -gt 1 ]] && attempt_args+=(-e "Z1_BRAIN_OVERWRITE=1")
        echo | tee -a "$log"
        echo "=== $label attempt $attempt/$ATTEMPTS ===" | tee -a "$log"
        : > "$log.attempt"
        timeout "$TIMEOUT" docker "${attempt_args[@]}" "$IMAGE" /opt/brainstack/z1_brain.py 2>&1 | tee -a "$log" "$log.attempt"
        rc=${PIPESTATUS[0]}
        echo "=== $label attempt $attempt/$ATTEMPTS exit code: $rc ===" | tee -a "$log"
        # The marker, not the exit code alone: Kit exits 0 after complaining often enough.
        if [[ $rc -eq 0 ]] && grep -q "^$marker" "$log.attempt"; then
            return 0
        fi
        if [[ $rc -eq 139 ]]; then
            docker rm -f "$name" >/dev/null 2>&1
            echo "isaac brain: Kit SEGFAULTED in the RTX stack (exit 139) on $label attempt $attempt/$ATTEMPTS —" >&2
            echo "             the known intermittent gpu-worker fault, not a runner bug. Retrying." >&2
            continue
        fi
        break
    done
    if [[ $rc -eq 124 ]]; then
        docker rm -f "$name" >/dev/null 2>&1
        echo "isaac brain: FAILED — $label timed out after ${TIMEOUT}s. Full log: $log" >&2
    elif [[ $rc -eq 2 ]]; then
        echo "isaac brain: precondition (exit 2) in $label — see the BRAIN_FAIL line above. Full log: $log" >&2
    else
        echo "isaac brain: FAILED — $label exit $rc, no $marker. Full log: $log" >&2
    fi
    [[ $rc -eq 0 ]] && rc=1
    return 1
}

# ------------------------------------------------------------------- frames
if [[ "$do_frames" -eq 1 ]]; then
    echo
    echo "== frames: one seeded reset per episode -> $OUTPUT/frames.json"
    if ! isaac_step frames BRAIN_FRAMES_OK "${frames_args[@]}"; then
        rm -f "$log.attempt"
        exit $(( rc == 2 ? 2 : 1 ))
    fi
    rm -f "$log.attempt"
    [[ "$PHASE" == frames ]] && { echo; echo "FRAMES_DONE: $OUTPUT/frames.json (--phase plan next)"; exit 0; }
fi

# --------------------------------------------------------------------- plan
if [[ "$do_plan" -eq 1 ]]; then
    echo
    echo "== plan: Cosmos-Reason2-2B subgoals from the start frames -> $OUTPUT/plans.json"
    timeout "$TIMEOUT" "${plan_cmd[@]}" 2>&1 | tee -a "$log" "$log.plan"
    rc=${PIPESTATUS[0]}
    if [[ $rc -ne 0 ]] || ! grep -q "^PLAN_OK" "$log.plan"; then
        rm -f "$log.plan"
        [[ $rc -eq 124 ]] && echo "isaac brain: plan phase timed out" >&2
        echo "isaac brain: plan phase FAILED (exit $rc) — see $log" >&2
        exit $(( rc == 2 ? 2 : 1 ))
    fi
    rm -f "$log.plan"
    [[ "$PHASE" == plan ]] && { echo; echo "PLAN_DONE: $OUTPUT/plans.json (--phase run next)"; exit 0; }
fi

# -------------------------------------------------------------------- serve
if [[ "$kind" == checkpoint ]]; then
    docker rm -f "$SERVER_NAME" >/dev/null 2>&1 || true
    cleanup() {
        docker logs "$SERVER_NAME" > "$server_log" 2>&1 || true
        docker rm -f "$SERVER_NAME" >/dev/null 2>&1 || true
    }
    trap cleanup EXIT
    echo
    echo "== serve: scripts/groot_serve.sh --detach (container $SERVER_NAME, 127.0.0.1:$PORT, embodiment $EMBODIMENT)"
    GROOT_IMAGE="$GROOT_IMAGE" NAS_CHECKPOINTS="$NAS_CHECKPOINTS" "${serve_cmd[@]}" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    if [[ $rc -ne 0 ]]; then
        echo "isaac brain: the policy server did not start (exit $rc) — see above." >&2
        exit $(( rc == 2 ? 2 : 1 ))
    fi
fi

# ---------------------------------------------------------------------- run
echo
echo "== run: ${ARMS//,/ + } per episode -> $OUTPUT/summary.json"
if ! isaac_step run BRAIN_OK "${run_args[@]}"; then
    rm -f "$log.attempt"
    [[ "$kind" == checkpoint ]] && echo "             Server log: $server_log" >&2
    exit $(( rc == 2 ? 2 : 1 ))
fi

# ----------------------------------------------------------------- tracking
# The run prints one BRAIN_TRACKING JSON line (brain_loop.tracking_payload), read
# from the log, not from NFS, so this also works where the shell cannot see NFS.
payload="$(grep "^BRAIN_TRACKING: " "$log.attempt" | tail -1)"
rm -f "$log.attempt"
track_args="$(python3 - "$payload" "$RUN_NAME" "$ARMS" "$PER_INSTRUCTION" "$kind" <<'PY'
import json, sys
line, run_name, arms, per_instruction, kind = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4], sys.argv[5]
if not line.startswith("BRAIN_TRACKING: "):
    print("no BRAIN_TRACKING line in the run's output", file=sys.stderr); sys.exit(3)
p = json.loads(line[len("BRAIN_TRACKING: "):])
for arm in arms:
    if f"sim_pick_place_success_rate_{arm}" not in p["metrics"]:
        print(f"BRAIN_TRACKING carries no sim_pick_place_success_rate_{arm}", file=sys.stderr); sys.exit(3)
for required in ("split", "policy"):
    if not p["tags"].get(required):
        print(f"BRAIN_TRACKING carries no {required} tag", file=sys.stderr); sys.exit(3)
# A replay without its tracking error is not the measurement it was run for (an
# image built before the replay policy existed would refuse the policy outright).
if kind == "replay":
    for required in ("replay_tracking_error_max_rad", "replay_tracking_error_mean_rad"):
        if required not in p["metrics"]:
            print(f"BRAIN_TRACKING carries no {required} — the replay compared no frame", file=sys.stderr); sys.exit(3)
# An image built before --per-instruction existed ignores it and runs its own 5 episodes.
if per_instruction and str(p["params"].get("per_instruction_min")) != per_instruction:
    print(f"the run did not apply --per-instruction {per_instruction} (it reports "
          f"{p['params'].get('per_instruction_min')!r}) — stale image? run 'make isaac.build'", file=sys.stderr)
    sys.exit(3)
print(f"RUN_NAME={run_name or p['run_name']}")
print(f"EPISODES={p['params'].get('episodes', '?')}")
for arm in ("flat", "subgoal"):
    rate = p["metrics"].get(f"sim_pick_place_success_rate_{arm}")
    print(f"{arm.upper()}={'not-run' if rate is None else format(rate, '.4f')}")
print(f"HARNESS={sum(p['metrics'].get(f'sim_pick_place_harness_failures_{a}', 0) for a in arms)}")
print(f"MISMATCHES={p['metrics'].get('start_frame_mismatches', 0)}")
print(f"VRAM={p['metrics'].get('vram_peak_gib', 'not-measured')}")
print(f"TRACK_MAX={p['metrics'].get('replay_tracking_error_max_rad', '')}")
print(f"TRACK_MEAN={p['metrics'].get('replay_tracking_error_mean_rad', '')}")
for kind in ("metric", "tag", "param"):
    for k, v in sorted(p[kind + "s"].items()):
        print(f"--{kind}={k}={v}")
PY
)"
if [[ $? -ne 0 ]]; then
    echo "isaac brain: FAILED — could not read the result out of $log" >&2
    exit 1
fi
run_name="$(sed -n 's/^RUN_NAME=//p' <<<"$track_args")"
episodes_run="$(sed -n 's/^EPISODES=//p' <<<"$track_args")"
flat="$(sed -n 's/^FLAT=//p' <<<"$track_args")"
subgoal="$(sed -n 's/^SUBGOAL=//p' <<<"$track_args")"
harness="$(sed -n 's/^HARNESS=//p' <<<"$track_args")"
mismatches="$(sed -n 's/^MISMATCHES=//p' <<<"$track_args")"
vram="$(sed -n 's/^VRAM=//p' <<<"$track_args")"
track_max="$(sed -n 's/^TRACK_MAX=//p' <<<"$track_args")"
track_mean="$(sed -n 's/^TRACK_MEAN=//p' <<<"$track_args")"
mapfile -t metric_args < <(grep -E '^--(metric|tag|param)=' <<<"$track_args")

echo
echo "closed-loop result: sim_pick_place_success_rate flat=$flat subgoal=$subgoal (split $SPLIT, policy $POLICY, models' peak VRAM $vram GiB)"
[[ "$kind" == replay ]] && echo "replay result:      recorded actions, feedforward ${FEEDFORWARD:-difference} — success $flat, joint tracking error vs the recorded states max $track_max rad, mean $track_mean rad"
[[ "$harness" != 0 ]] && echo "                    $harness episode(s) were HARNESS failures (blank frame / policy server) — in neither rate"
if [[ "$mismatches" != 0 ]]; then
    echo "WARNING: start_frame_mismatches=$mismatches — that many episodes did not start on the planned frame; the rates include them" >&2
fi
grep -E "^  (summary|videos): " "$log" | tail -2
# summary.json rides along as the run's artifact wherever this shell can read NFS.
# track.sh runs track.py in a container with the NFS store at /checkpoints, so the
# path it is handed is the CONTAINER one (the host path does not exist in there).
[[ -r "$host_output/summary.json" ]] && metric_args+=("--artifact=$OUTPUT/summary.json")
scripts/track.sh log --run-name "$run_name" --phase 5 --status pass "${metric_args[@]}" \
    || echo "warn: tracking log failed — the result above still stands." >&2

echo
if [[ "$kind" == replay ]]; then
    echo "BRAIN_OK: replay of $REPLAY_ROOT — success $flat, tracking error max $track_max / mean $track_mean rad ($episodes_run episodes, run $run_name, $(( $(date +%s) - started )) s)"
else
    echo "BRAIN_OK: flat $flat vs subgoal $subgoal on the Z1 pick-and-place task ($episodes_run episodes, run $run_name, $(( $(date +%s) - started )) s)"
fi
exit 0
