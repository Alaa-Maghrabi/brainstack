#!/usr/bin/env bash
#
# Closed-loop eval of a policy on the Z1 push task, in brainstack's OWN Isaac
# Sim 6.0.1 container, tracked as `isaac-eval-<policy>-<split>` with
# `sim_push_success_rate`. SIM ONLY — nothing in this path can reach a real Z1.
#
#   scripts/isaac_eval.sh [--policy expert|CHECKPOINT] [--episodes N] [--split id|shift]
#                         [--seed INDEX] [--frames N] [--fps N] [--output DIR] [--overwrite]
#                         [--label NAME] [--run-name NAME] [--no-video] [--gripper]
#                         [--camera-res WxH] [--image-res WxH] [--physics-device cuda:0|cpu]
#                         [--mesh-root DIR] [--inject-blank EP:FRAME[,..]] [--port N]
#                         [--timeout SEC] [--attempts N] [--dry-run]
#
#   --policy expert   (default) the scripted PushExpert, in-process: the harness check
#   --policy PATH     a LeRobot (SmolVLA) checkpoint dir as the containers see it, e.g.
#                     /checkpoints/phase0-lerobot/<run>/checkpoints/last/pretrained_model.
#                     Served by isaac/smolvla_server.py in the lerobot image, in a
#                     sidecar container whose network namespace the Isaac container
#                     joins (no host port). A (7,) state checkpoint gets the gripper scene.
#   --split id|shift  id: DR inside the training ranges; shift: lighting, friction and
#                     cube placement outside them (isaac/README.md "Eval splits")
#   --seed INDEX      eval seed index (Z1_EVAL_SEED, default 0 — FIXED, so two policies
#                     are scored on the same scenes; never a harvest seed)
#   --episodes N      default 10          --frames N   default 180 (the harvest's)
#   --output DIR      default /checkpoints/isaac/eval/<label>_<split>_seed<index>;
#                     holds summary.json, episodes/episode_NNN.json, videos/episode_NNN.mp4
#   --overwrite       replace an earlier run's summary.json in that directory
#   --no-video        no per-episode mp4
#   --inject-blank    replace the camera readback of EPISODE at FRAME with a black frame
#                     (-1 = right after the reset): exercises the harness-failure path
#   --feedforward     difference (default): a checkpoint's position commands go to the
#                     drives with a velocity target = the difference to the previous
#                     command x fps, as the harvest sent the expert's rate; none =
#                     position-only. The expert sends its own either way.
#   --dry-run         print the plan (config, per-episode scenes, commands); run nothing
#
# A blank camera frame aborts its episode as a HARNESS failure: reported, logged as
# sim_push_harness_failures, and left out of the success rate.
#
# GPU: run as a GPU job (llama-server holds ~26 GB):
#   robolab-job start isaac-eval --gpu --dir <repo> -- make isaac.eval ARGS="--policy expert"
#
# Exit codes: 0 evaluated, a success rate was recorded · 1 it failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAAC_IMAGE:-brainstack-isaac:latest}"
POLICY_IMAGE="${LEROBOT_IMAGE:-brainstack-lerobot:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
POLICY="${Z1_EVAL_POLICY:-expert}"
EPISODES="${Z1_EVAL_EPISODES:-10}"
SPLIT="${Z1_EVAL_SPLIT:-id}"
# Everything below stays empty unless chosen, so eval_loop.py keeps owning the defaults.
SEED="${Z1_EVAL_SEED:-}"
FRAMES="${Z1_EVAL_FRAMES:-}"
FPS="${Z1_EVAL_FPS:-}"
OUTPUT="${Z1_EVAL_OUTPUT:-}"
OVERWRITE="${Z1_EVAL_OVERWRITE:-}"
LABEL="${Z1_EVAL_POLICY_LABEL:-}"
VIDEO="${Z1_EVAL_VIDEO:-}"
CAMERA_RES="${Z1_EVAL_CAMERA_RES:-}"
IMAGE_RES="${Z1_EVAL_IMAGE_RES:-}"
PHYSICS_DEVICE="${Z1_EVAL_PHYSICS_DEVICE:-}"
INJECT_BLANK="${Z1_EVAL_INJECT_BLANK:-}"
FEEDFORWARD="${Z1_EVAL_FEEDFORWARD:-}"
WARMUP_BUDGET="${Z1_EVAL_WARMUP_BUDGET:-}"
RENDER_RETRIES="${Z1_EVAL_RENDER_RETRIES:-}"
POLICY_TIMEOUT="${Z1_EVAL_POLICY_TIMEOUT:-}"
POLICY_WAIT="${Z1_EVAL_POLICY_WAIT:-}"
PORT="${Z1_EVAL_POLICY_PORT:-8606}"
MESH_ROOT="${Z1_MESH_ROOT:-}"
GRIPPER="${Z1_GRIPPER:-}"
RUN_NAME="${Z1_EVAL_RUN_NAME:-}"
TIMEOUT="${Z1_EVAL_TIMEOUT:-3600}"
# Kit segfaults intermittently in the RTX stack on this host (exit 139); same
# bounded, loud retry as scripts/isaac_harvest.sh.
ATTEMPTS="${Z1_EVAL_ATTEMPTS:-3}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy)     POLICY="${2:-}"; shift 2 ;;
        --episodes)   EPISODES="${2:-}"; shift 2 ;;
        --split)      SPLIT="${2:-}"; shift 2 ;;
        --seed)       SEED="${2:-}"; shift 2 ;;
        --frames)     FRAMES="${2:-}"; shift 2 ;;
        --fps)        FPS="${2:-}"; shift 2 ;;
        --output)     OUTPUT="${2:-}"; shift 2 ;;
        --overwrite)  OVERWRITE=1; shift ;;
        --label)      LABEL="${2:-}"; shift 2 ;;
        --run-name)   RUN_NAME="${2:-}"; shift 2 ;;
        --no-video)   VIDEO=0; shift ;;
        --gripper)    GRIPPER=1; shift ;;
        --camera-res) CAMERA_RES="${2:-}"; shift 2 ;;
        --image-res)  IMAGE_RES="${2:-}"; shift 2 ;;
        --physics-device) PHYSICS_DEVICE="${2:-}"; shift 2 ;;
        --mesh-root)  MESH_ROOT="${2:-}"; shift 2 ;;
        --inject-blank) INJECT_BLANK="${2:-}"; shift 2 ;;
        --feedforward) FEEDFORWARD="${2:-}"; [[ -n "$FEEDFORWARD" ]] || FEEDFORWARD=invalid; shift 2 ;;
        --port)       PORT="${2:-}"; shift 2 ;;
        --timeout)    TIMEOUT="${2:-}"; shift 2 ;;
        --attempts)   ATTEMPTS="${2:-}"; shift 2 ;;
        --dry-run)    DRY_RUN=1; shift ;;
        -h|--help)    sed -n '2,43p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "${GRIPPER,,}" in ""|0|false|no|off) GRIPPER="" ;; *) GRIPPER=1 ;; esac
case "$SPLIT" in
    id|shift) ;;
    *) echo "--split must be id or shift, got '$SPLIT'" >&2; exit 2 ;;
esac
case "$FEEDFORWARD" in ""|difference|none) ;; *) echo "--feedforward must be difference or none, got '$FEEDFORWARD'" >&2; exit 2 ;; esac
[[ -n "$POLICY" ]] || { echo "--policy needs 'expert' or a checkpoint path" >&2; exit 2; }
[[ "$EPISODES" =~ ^[1-9][0-9]*$ ]] || { echo "--episodes must be a positive integer, got '$EPISODES'" >&2; exit 2; }
if [[ "$POLICY" == expert ]]; then kind=expert; else kind=checkpoint; fi
if [[ "$kind" == checkpoint && "$POLICY" != /* ]]; then
    echo "--policy must be 'expert' or an absolute container path (e.g. /checkpoints/...), got '$POLICY'" >&2
    exit 2
fi

# The eval's configuration, as the container (or the dry run) reads it.
envs=("Z1_EVAL_POLICY=$POLICY" "Z1_EVAL_EPISODES=$EPISODES" "Z1_EVAL_SPLIT=$SPLIT")
[[ -n "$SEED" ]] && envs+=("Z1_EVAL_SEED=$SEED")
[[ -n "$FRAMES" ]] && envs+=("Z1_EVAL_FRAMES=$FRAMES")
[[ -n "$FPS" ]] && envs+=("Z1_EVAL_FPS=$FPS")
[[ -n "$OUTPUT" ]] && envs+=("Z1_EVAL_OUTPUT=$OUTPUT")
[[ -n "$OVERWRITE" ]] && envs+=("Z1_EVAL_OVERWRITE=$OVERWRITE")
[[ -n "$LABEL" ]] && envs+=("Z1_EVAL_POLICY_LABEL=$LABEL")
[[ -n "$VIDEO" ]] && envs+=("Z1_EVAL_VIDEO=$VIDEO")
[[ -n "$CAMERA_RES" ]] && envs+=("Z1_EVAL_CAMERA_RES=$CAMERA_RES")
[[ -n "$IMAGE_RES" ]] && envs+=("Z1_EVAL_IMAGE_RES=$IMAGE_RES")
[[ -n "$PHYSICS_DEVICE" ]] && envs+=("Z1_EVAL_PHYSICS_DEVICE=$PHYSICS_DEVICE")
[[ -n "$INJECT_BLANK" ]] && envs+=("Z1_EVAL_INJECT_BLANK=$INJECT_BLANK")
[[ -n "$FEEDFORWARD" ]] && envs+=("Z1_EVAL_FEEDFORWARD=$FEEDFORWARD")
[[ -n "$WARMUP_BUDGET" ]] && envs+=("Z1_EVAL_WARMUP_BUDGET=$WARMUP_BUDGET")
[[ -n "$RENDER_RETRIES" ]] && envs+=("Z1_EVAL_RENDER_RETRIES=$RENDER_RETRIES")
[[ -n "$POLICY_TIMEOUT" ]] && envs+=("Z1_EVAL_POLICY_TIMEOUT=$POLICY_TIMEOUT")
[[ -n "$POLICY_WAIT" ]] && envs+=("Z1_EVAL_POLICY_WAIT=$POLICY_WAIT")
[[ -n "$GRIPPER" ]] && envs+=("Z1_GRIPPER=$GRIPPER")
[[ "$kind" == checkpoint ]] && envs+=("Z1_EVAL_POLICY_HOST=127.0.0.1" "Z1_EVAL_POLICY_PORT=$PORT")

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
name="brainstack-isaac-eval"
policy_name="brainstack-isaac-eval-policy"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -v "$NAS_DATASETS:/data"
      -v "$NAS_CHECKPOINTS:/checkpoints")
for e in "${envs[@]}"; do args+=(-e "$e"); done
if [[ -n "$MESH_ROOT" ]]; then
    [[ -d "$MESH_ROOT" ]] || { echo "--mesh-root $MESH_ROOT is not a directory." >&2; exit 2; }
    args+=(-v "$MESH_ROOT:/meshes:ro" -e "Z1_MESH_ROOT=/meshes")
fi
for c in "${caches[@]}"; do args+=(-v "$c"); done
# The Isaac container joins the policy container's network namespace: the two
# talk on ITS loopback, and no port is published on the host or the tailnet.
[[ "$kind" == checkpoint ]] && args+=(--network "container:$policy_name")

# The policy sidecar: LeRobot's image (python 3.11 + lerobot + torch), the tree's
# isaac/ bind-mounted read-only so the server needs no image rebuild.
serve_args=(run -d --platform linux/amd64 --gpus all --shm-size 8g --name "$policy_name"
            -v "$NAS_DATASETS:/data"
            -v "$NAS_CHECKPOINTS:/checkpoints"
            -v "$NAS_CHECKPOINTS/models:/models:ro"
            -v "$repo_root/isaac:/opt/brainstack-isaac:ro"
            -e HF_LEROBOT_HOME=/data/lerobot
            -e HF_HOME=/checkpoints/hf
            -e HF_HUB_DISABLE_TELEMETRY=1
            "$POLICY_IMAGE" python /opt/brainstack-isaac/smolvla_server.py
            --policy "$POLICY" --host 127.0.0.1 --port "$PORT")

slug="$(printf '%s' "${LABEL:-$POLICY}" | tr -c 'A-Za-z0-9._-' '-' | tail -c 60)"
log="logs/isaac_eval_${slug#-}_${SPLIT}_seed${SEED:-0}.log"
server_log="${log%.log}_server.log"

echo "eval:    policy=$POLICY ($kind) split=$SPLIT episodes=$EPISODES frames=${FRAMES:-<180>} seed index=${SEED:-<0, the fixed default>}"
echo "output:  ${OUTPUT:-<default: /checkpoints/isaac/eval/<label>_${SPLIT}_seed${SEED:-0}>}  (summary.json, episodes/, videos/)"
case "$VIDEO" in 0|false|no|off) echo "videos:  off (--no-video)" ;; *) echo "videos:  one mp4 per episode, ${CAMERA_RES:-512x512}" ;; esac
[[ -n "$INJECT_BLANK" ]] && echo "inject:  blank frame at (episode:frame) $INJECT_BLANK — those episodes are harness failures by design"
echo "log:     $log"

# ------------------------------------------------------------------ dry run
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo
    echo "dry run — nothing simulated, nothing written. The plan:"
    echo
    plan_rc=1
    # The image's copy is what a real run executes, so prefer it; the tree copy
    # (host python3 + numpy) is the fallback before `make isaac.build`.
    if docker image inspect "$IMAGE" >/dev/null 2>&1; then
        dry=(run --rm --platform linux/amd64)
        for e in "${envs[@]}"; do dry+=(-e "$e"); done
        timeout 300 docker "${dry[@]}" "$IMAGE" /opt/brainstack/eval_loop.py --dry-run
        plan_rc=$?
        [[ $plan_rc -ne 0 ]] && echo "  (the plan did not run in $IMAGE — stale image? run 'make isaac.build')" >&2
    fi
    if [[ $plan_rc -ne 0 ]]; then
        env "${envs[@]}" python3 isaac/eval_loop.py --dry-run
        plan_rc=$?
    fi
    if [[ $plan_rc -ne 0 ]]; then
        echo "isaac eval: dry run FAILED — the configuration was rejected (above)." >&2
        exit 2
    fi
    echo
    echo "commands, in order:"
    step=1
    if [[ "$kind" == checkpoint ]]; then
        printf '  %d. policy server: docker ' "$step"; printf '%q ' "${serve_args[@]}"; echo; step=$((step + 1))
    fi
    printf '  %d. eval:          timeout %s docker ' "$step" "$TIMEOUT"; printf '%q ' "${args[@]}" "$IMAGE" /opt/brainstack/z1_eval.py; echo
    step=$((step + 1))
    echo "  $step. tracking:      scripts/track.sh log --run-name ${RUN_NAME:-isaac-eval-<label>-$SPLIT} --phase 6 --status pass --metric=sim_push_success_rate=... --tag=split=$SPLIT --tag=policy=<label>"
    echo
    problems=()
    docker image inspect "$IMAGE" >/dev/null 2>&1 || problems+=("$IMAGE not built (make isaac.build)")
    if [[ "$kind" == checkpoint ]]; then
        docker image inspect "$POLICY_IMAGE" >/dev/null 2>&1 || problems+=("$POLICY_IMAGE not built (make lerobot.build)")
    fi
    for d in "$NAS_DATASETS" "$NAS_CHECKPOINTS"; do
        [[ -d "$d" ]] || problems+=("$d not visible from this shell (make nas.dirs; a sandboxed lane cannot see NFS)")
    done
    if [[ ${#problems[@]} -gt 0 ]]; then
        echo "preconditions not met (${#problems[@]}):"; printf '  - %s\n' "${problems[@]}"
    else
        echo "all preconditions met"
    fi
    echo "GPU job: robolab-job start isaac-eval --gpu --dir $repo_root -- make isaac.eval ARGS=\"--policy $POLICY --episodes $EPISODES --split $SPLIT\""
    echo "DRY_RUN_OK"
    exit 0
fi

# ------------------------------------------------------------ preconditions
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make isaac.build' first." >&2
    exit 2
fi
if [[ "$kind" == checkpoint ]] && ! docker image inspect "$POLICY_IMAGE" >/dev/null 2>&1; then
    echo "$POLICY_IMAGE not built — run 'make lerobot.build' first (it serves the checkpoint)." >&2
    exit 2
fi
for d in "$NAS_DATASETS" "$NAS_CHECKPOINTS"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done
# Isaac Sim is an RTX application: without a GPU there is nothing to fall back to.
if ! docker run --rm --gpus all --entrypoint /bin/true "$IMAGE" >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Isaac Sim cannot run headless without one — there is no CPU fallback." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

mkdir -p logs
: > "$log"

# ------------------------------------------------------------ policy server
if [[ "$kind" == checkpoint ]]; then
    docker rm -f "$policy_name" >/dev/null 2>&1 || true
    cleanup() {
        docker logs "$policy_name" > "$server_log" 2>&1 || true
        docker rm -f "$policy_name" >/dev/null 2>&1 || true
    }
    trap cleanup EXIT
    echo "policy server: $POLICY_IMAGE (container $policy_name, 127.0.0.1:$PORT inside its own namespace)"
    if ! docker "${serve_args[@]}" >/dev/null; then
        echo "isaac eval: FAILED — the policy server container did not start." >&2
        exit 1
    fi
    echo "               loading the checkpoint; the eval waits for it. Server log: $server_log"
fi

# --------------------------------------------------------------------- eval
echo "attempts: up to $ATTEMPTS (Kit segfaults in the RTX stack on some runs — exit 139 only)"
rc=0
ran=0
for attempt in $(seq 1 "$ATTEMPTS"); do
    ran=$attempt
    run_args=("${args[@]}")
    # A retry is the same run: let it replace whatever the crashed attempt left.
    [[ $attempt -gt 1 ]] && run_args+=(-e "Z1_EVAL_OVERWRITE=1")
    echo | tee -a "$log"
    echo "=== attempt $attempt/$ATTEMPTS ===" | tee -a "$log"
    # Per-attempt log, so the EVAL_OK / EVAL_TRACKING read below is this attempt's.
    : > "$log.attempt"
    timeout "$TIMEOUT" docker "${run_args[@]}" "$IMAGE" /opt/brainstack/z1_eval.py 2>&1 | tee -a "$log" "$log.attempt"
    rc=${PIPESTATUS[0]}
    echo "=== attempt $attempt/$ATTEMPTS exit code: $rc ===" | tee -a "$log"

    # The marker, not the exit code alone: Kit exits 0 after complaining often enough.
    if [[ $rc -eq 0 ]] && grep -q "^EVAL_OK" "$log.attempt"; then
        break
    fi
    if [[ $rc -eq 139 ]]; then
        docker rm -f "$name" >/dev/null 2>&1
        echo
        echo "isaac eval: Kit SEGFAULTED in the RTX stack (exit 139) on attempt" >&2
        echo "            $attempt/$ATTEMPTS — the known intermittent gpu-worker fault," >&2
        echo "            not an eval bug. Retrying." >&2
        continue
    fi
    break
done

if [[ $rc -ne 0 ]] || ! grep -q "^EVAL_OK" "$log.attempt"; then
    rm -f "$log.attempt"
    echo
    if [[ $rc -eq 124 ]]; then
        docker rm -f "$name" >/dev/null 2>&1
        echo "isaac eval: FAILED — timed out after ${TIMEOUT}s (raise --timeout; the first run" >&2
        echo "            also pays a cold shader cache). Full log: $log" >&2
    elif [[ $rc -eq 139 ]]; then
        echo "isaac eval: FAILED — Kit segfaulted in the RTX stack after $ran attempt(s) (limit $ATTEMPTS)." >&2
        echo "            Full log: $log" >&2
    elif [[ $rc -eq 2 ]]; then
        echo "isaac eval: precondition (exit 2) — see the EVAL_FAIL line above. Full log: $log" >&2
        exit 2
    else
        echo "isaac eval: FAILED — exit $rc, no EVAL_OK. Full log: $log" >&2
    fi
    exit 1
fi

# ----------------------------------------------------------------- tracking
# The run prints one EVAL_TRACKING JSON line (eval_loop.tracking_payload): the
# run name, metrics, tags and params exactly as summary.json records them. Read
# from the log, not from NFS, so this also works where the shell cannot see NFS.
payload="$(grep "^EVAL_TRACKING: " "$log.attempt" | tail -1)"
rm -f "$log.attempt"
track_args="$(python3 - "$payload" "$RUN_NAME" <<'PY'
import json, sys
line, run_name = sys.argv[1], sys.argv[2]
if not line.startswith("EVAL_TRACKING: "):
    print("no EVAL_TRACKING line in the eval's output", file=sys.stderr); sys.exit(3)
p = json.loads(line[len("EVAL_TRACKING: "):])
if "sim_push_success_rate" not in p["metrics"]:
    print("EVAL_TRACKING carries no sim_push_success_rate", file=sys.stderr); sys.exit(3)
for required in ("split", "policy"):
    if not p["tags"].get(required):
        print(f"EVAL_TRACKING carries no {required} tag", file=sys.stderr); sys.exit(3)
print(f"RUN_NAME={run_name or p['run_name']}")
print(f"RATE={p['metrics']['sim_push_success_rate']:.4f}")
print(f"SCORED={p['metrics']['sim_push_scored_episodes']}")
print(f"HARNESS={p['metrics']['sim_push_harness_failures']}")
for kind in ("metric", "tag", "param"):
    for k, v in sorted(p[kind + "s"].items()):
        print(f"--{kind}={k}={v}")
PY
)"
if [[ $? -ne 0 ]]; then
    echo "isaac eval: FAILED — could not read the result out of $log" >&2
    exit 1
fi
run_name="$(sed -n 's/^RUN_NAME=//p' <<<"$track_args")"
rate="$(sed -n 's/^RATE=//p' <<<"$track_args")"
scored="$(sed -n 's/^SCORED=//p' <<<"$track_args")"
harness="$(sed -n 's/^HARNESS=//p' <<<"$track_args")"
mapfile -t metric_args < <(grep -E '^--(metric|tag|param)=' <<<"$track_args")

echo
echo "closed-loop result: sim_push_success_rate=$rate over $scored scored episodes (split $SPLIT, policy $POLICY)"
[[ "$harness" != 0 ]] && echo "                    $harness episode(s) were HARNESS failures (blank frame / policy server) — not in the rate"
[[ $ran -gt 1 ]] && echo "                    (on attempt $ran of $ATTEMPTS)"
grep -E "^  (summary|videos): " "$log" | tail -2
scripts/track.sh log --run-name "$run_name" --phase 6 --status pass "${metric_args[@]}" \
    || echo "warn: tracking log failed — the eval result above still stands." >&2

echo
echo "EVAL_OK: closed-loop eval completed, success rate recorded (run $run_name)"
exit 0
