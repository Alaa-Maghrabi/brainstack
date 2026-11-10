#!/usr/bin/env bash
#
# Host wrapper for the Z1 sim harvest, run inside brainstack's OWN Isaac Sim
# 6.0.1 container. SIM ONLY — nothing in this path can reach a real Z1.
#
#   scripts/isaac_harvest.sh [--task push|sweep|pick_place] [--episodes N] [--frames N]
#                            [--fps N] [--seed N] [--root PATH] [--timeout SEC] [--attempts N]
#                            [--no-camera] [--camera-res WxH] [--mesh-root DIR]
#                            [--physics-device cuda:0|cpu] [--image-res WxH]
#                            [--probe-budget N] [--gripper]
#
#   --task push|sweep push (default): scripted push-to-goal expert with
#                     next.reward/next.success/next.done; sweep: the old
#                     joint-space sweep, no labels (Z1_HARVEST_TASK). The
#                     default --root follows it: .../z1_sim_push_v0 or
#                     .../z1_sim_sweep_v0
#   --task pick_place language-conditioned pick-and-place: pick the cube the
#                     episode's instruction names (red or blue) and put it on the
#                     green pad; instruction stored per episode as the LeRobot
#                     task. Implies --gripper (7 joints); 300 frames by default;
#                     default --root .../z1_sim_pick_place_gripper_v0
#   --no-camera       no RGB at all: state-only dataset, no sidecar PNG
#                     (Z1_HARVEST_CAMERA=0)
#   --camera-res WxH  render + sidecar PNG size, default 512x512 (Z1_HARVEST_CAMERA_RES)
#   --image-res WxH   per-frame dataset image size, default 256x256 (Z1_HARVEST_IMAGE_RES)
#   --probe-budget N  rendered frames the pre-run camera probe may take before
#                     the run goes state-only; 0 forces it (Z1_HARVEST_PROBE_BUDGET)
#   --mesh-root DIR   host dir of real meshes, mounted read-only at /meshes
#                     (Z1_MESH_ROOT); unset -> primitive visuals
#   --physics-device  PhysX device, default cuda:0 = GPU dynamics; cpu = old path
#                     (Z1_HARVEST_PHYSICS_DEVICE)
#   --gripper         build the arm WITH Unitree's gripper (Z1_GRIPPER=1; default
#                     off = the 6-DoF arm, schema unchanged): 7 joints, action and
#                     observation.state (7,), default --root .../z1_sim_<task>_gripper_v0
#
# Episodes land on NFS in LeRobot v3.0 format (see isaac/README.md).
# Exit codes: 0 harvested · 1 the harvest failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAAC_IMAGE:-brainstack-isaac:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
EPISODES="${Z1_HARVEST_EPISODES:-5}"
# Empty unless chosen: the harvest's default follows the task (180 push, 120 sweep).
FRAMES="${Z1_HARVEST_FRAMES:-}"
FPS="${Z1_HARVEST_FPS:-30}"
# Deliberately EMPTY by default. Passing a default of 0 through to the container
# is what made every run of this command byte-identical: the harvest draws its
# run seed from OS entropy when the variable is unset, and prints what it drew.
SEED="${Z1_HARVEST_SEED:-}"
# Empty unless chosen: z1_harvest.py derives the default root from the task.
ROOT="${Z1_HARVEST_ROOT:-}"
TASK="${Z1_HARVEST_TASK:-}"
# Kit's cold boot plus a URDF->USD import plus N episodes. The cache volumes
# make everything after the first run much quicker.
TIMEOUT="${Z1_HARVEST_TIMEOUT:-1800}"
# Kit segfaults intermittently in the RTX stack on this host — see the retry
# block near the bottom for the measured rate and why retrying is the right call.
ATTEMPTS="${Z1_HARVEST_ATTEMPTS:-3}"
# Like the seed, these stay empty unless chosen, so z1_harvest.py keeps owning
# the defaults (camera on, 512x512, primitive visuals).
CAMERA="${Z1_HARVEST_CAMERA:-}"
CAMERA_RES="${Z1_HARVEST_CAMERA_RES:-}"
MESH_ROOT="${Z1_MESH_ROOT:-}"
PHYSICS_DEVICE="${Z1_HARVEST_PHYSICS_DEVICE:-}"
IMAGE_RES="${Z1_HARVEST_IMAGE_RES:-}"
PROBE_BUDGET="${Z1_HARVEST_PROBE_BUDGET:-}"
# Off unless asked for: without it the harvest is the 6-DoF arm it always was.
GRIPPER="${Z1_GRIPPER:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --task)     TASK="${2:-}"; shift 2 ;;
        --episodes) EPISODES="${2:-}"; shift 2 ;;
        --frames)   FRAMES="${2:-}"; shift 2 ;;
        --fps)      FPS="${2:-}"; shift 2 ;;
        --seed)     SEED="${2:-}"; shift 2 ;;
        --root)     ROOT="${2:-}"; shift 2 ;;
        --timeout)  TIMEOUT="${2:-}"; shift 2 ;;
        --attempts) ATTEMPTS="${2:-}"; shift 2 ;;
        --no-camera)  CAMERA=0; shift ;;
        --camera-res) CAMERA_RES="${2:-}"; shift 2 ;;
        --mesh-root)  MESH_ROOT="${2:-}"; shift 2 ;;
        --physics-device) PHYSICS_DEVICE="${2:-}"; shift 2 ;;
        --image-res)  IMAGE_RES="${2:-}"; shift 2 ;;
        --probe-budget) PROBE_BUDGET="${2:-}"; shift 2 ;;
        --gripper)    GRIPPER=1; shift ;;
        -h|--help)  sed -n '2,37p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

# Same reading as push_task.resolve_gripper: anything but these is "on".
case "${GRIPPER,,}" in ""|0|false|no|off) GRIPPER="" ;; *) GRIPPER=1 ;; esac

case "${TASK:-push}" in
    push|sweep|pick_place) ;;
    *) echo "--task must be push or sweep or pick_place, got '$TASK'" >&2; exit 2 ;;
esac
# Pick-and-place cannot be done by the bare arm: the gripper is part of the task
# (push_task.resolve_gripper reads it the same way), whatever Z1_GRIPPER says.
case "$TASK" in pick_place) GRIPPER=1 ;; esac

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make isaac.build' first." >&2
    exit 2
fi
for d in "$NAS_DATASETS" "$NAS_CHECKPOINTS"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done

# Isaac Sim is an RTX application: without a GPU there is nothing to fall back
# to, so this is a hard failure rather than the CPU path the other stacks take.
if ! docker run --rm --gpus all --entrypoint /bin/true "$IMAGE" >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Isaac Sim cannot run headless without one — there is no CPU fallback." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

# Same documented 6.0.1 cache set as scripts/isaac_scene.sh, and the same named
# volumes, so a harvest reuses the shader cache the scene check already built.
caches=(
    brainstack-isaac-cache:/isaac-sim/.cache
    brainstack-isaac-compute-cache:/isaac-sim/.nv/ComputeCache
    brainstack-isaac-logs:/isaac-sim/.nvidia-omniverse/logs
    brainstack-isaac-config:/isaac-sim/.nvidia-omniverse/config
    brainstack-isaac-data:/isaac-sim/.local/share/ov/data
    brainstack-isaac-pkg:/isaac-sim/.local/share/ov/pkg
    brainstack-isaac-hub:/var/cache/hub
)
name="brainstack-isaac-harvest"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -v "$NAS_DATASETS:/data"
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -e "Z1_HARVEST_EPISODES=$EPISODES"
      -e "Z1_HARVEST_FPS=$FPS")
# Only forwarded when the caller actually chose a seed; otherwise the harvest
# draws one and reports it.
[[ -n "$SEED" ]] && args+=(-e "Z1_HARVEST_SEED=$SEED")
[[ -n "$TASK" ]] && args+=(-e "Z1_HARVEST_TASK=$TASK")
[[ -n "$FRAMES" ]] && args+=(-e "Z1_HARVEST_FRAMES=$FRAMES")
[[ -n "$ROOT" ]] && args+=(-e "Z1_HARVEST_ROOT=$ROOT")
[[ -n "$CAMERA" ]] && args+=(-e "Z1_HARVEST_CAMERA=$CAMERA")
[[ -n "$CAMERA_RES" ]] && args+=(-e "Z1_HARVEST_CAMERA_RES=$CAMERA_RES")
[[ -n "$PHYSICS_DEVICE" ]] && args+=(-e "Z1_HARVEST_PHYSICS_DEVICE=$PHYSICS_DEVICE")
[[ -n "$IMAGE_RES" ]] && args+=(-e "Z1_HARVEST_IMAGE_RES=$IMAGE_RES")
[[ -n "$PROBE_BUDGET" ]] && args+=(-e "Z1_HARVEST_PROBE_BUDGET=$PROBE_BUDGET")
[[ -n "$GRIPPER" ]] && args+=(-e "Z1_GRIPPER=$GRIPPER")
# The host dir is bound read-only at a fixed path; the container only sees /meshes.
if [[ -n "$MESH_ROOT" ]]; then
    [[ -d "$MESH_ROOT" ]] || { echo "--mesh-root $MESH_ROOT is not a directory." >&2; exit 2; }
    args+=(-v "$MESH_ROOT:/meshes:ro" -e "Z1_MESH_ROOT=/meshes")
fi
for c in "${caches[@]}"; do args+=(-v "$c"); done

mkdir -p logs
# Timestamped when the seed is drawn, so back-to-back randomized runs do not
# overwrite each other's evidence.
# An explicit --task is in the name, so a push and a sweep run with the same seed
# keep separate evidence.
# So is --gripper: its dataset has a different schema.
tag="${TASK:+${TASK}_}${GRIPPER:+gripper_}"
if [[ -n "$SEED" ]]; then
    log="logs/isaac_harvest_${tag}seed${SEED}.log"
else
    log="logs/isaac_harvest_${tag}$(date +%Y%m%dT%H%M%S).log"
fi
root_txt="${ROOT:-<task default: /data/lerobot/brainstack/z1_sim_${TASK:-push}${GRIPPER:+_gripper}_v0>}"
echo "harvest: task=${TASK:-push} episodes=$EPISODES frames=${FRAMES:-<task default>} fps=$FPS root=$root_txt"
case "$TASK" in pick_place) echo "task:    pick_place - one language instruction per episode (red cube / blue cube -> green pad)" ;; esac
case "$CAMERA" in 0|false|no) cam_txt=off ;; *) cam_txt="on ${CAMERA_RES:-512x512}, dataset images ${IMAGE_RES:-256x256}" ;; esac
echo "camera:  $cam_txt   meshes: ${MESH_ROOT:-<none - primitive visuals>}"
echo "physics: ${PHYSICS_DEVICE:-cuda:0 (default, GPU dynamics)}"
if [[ -n "$GRIPPER" ]]; then gripper_txt="on - 7 joints, action/state (7,)"; else gripper_txt="off (6-DoF arm)"; fi
echo "gripper: $gripper_txt"
echo "seed:    ${SEED:-<unset — drawn from OS entropy, printed by the run below>}"
echo "log:     $log"
echo "attempts: up to $ATTEMPTS (Kit segfaults in the RTX stack on some runs — see below)"

rc=0
ran=0
# One log per run, appended per attempt: truncate once here so a rerun with the
# same --seed neither mixes in nor false-passes the HARVEST_OK grep on an old run.
: > "$log"
for attempt in $(seq 1 "$ATTEMPTS"); do
    ran=$attempt
    echo | tee -a "$log"
    echo "=== attempt $attempt/$ATTEMPTS ===" | tee -a "$log"
    timeout "$TIMEOUT" docker "${args[@]}" "$IMAGE" /opt/brainstack/z1_harvest.py 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    echo "=== attempt $attempt/$ATTEMPTS exit code: $rc ===" | tee -a "$log"

    # The marker, not the exit code: Kit exits 0 after complaining often enough
    # that the code alone proves nothing.
    if [[ $rc -eq 0 ]] && grep -q "HARVEST_OK" "$log"; then
        echo
        echo "isaac harvest: OK — $EPISODES episodes written under $root_txt (on NFS)"
        grep -m1 "^task success:" "$log" || true
        [[ $attempt -gt 1 ]] && echo "               (on attempt $attempt of $ATTEMPTS)"
        echo "randomization values are in the log above and in"
        echo "  \$ROOT/meta/brainstack_domain_randomization.jsonl"
        grep -m1 "^run seed:" "$log" || true
        exit 0
    fi

    # 139 = SIGSEGV. Measured 3 crashes in 5 runs on gpu-worker (driver
    # 580.173.02, Isaac 6.0.1), always inside libnvidia-rtcore/libnvidia-eglcore
    # and at a different point each time — after `app ready`, during the URDF
    # import, or at the camera's first render. Kit also logs "IOMMU is enabled",
    # which NVIDIA documents as a source of RTX instability under containers.
    # That is a host/driver fault this repo cannot fix, and the harvest is
    # idempotent (it rewrites the dataset from scratch), so a bounded retry is
    # the honest mitigation. It is deliberately LOUD: a silent retry would turn a
    # 60%-crash-rate stack into one that merely looks slow.
    # The code alone decides: Kit's breakpad line ("terminating this process with
    # exit code 139") is not guaranteed to be printed before it dies.
    if [[ $rc -eq 139 ]]; then
        docker rm -f "$name" >/dev/null 2>&1
        echo
        echo "isaac harvest: Kit SEGFAULTED in the RTX stack (exit 139) on attempt" >&2
        echo "               $attempt/$ATTEMPTS — this is the known intermittent" >&2
        echo "               gpu-worker fault, not a harvest bug. Retrying." >&2
        continue
    fi
    break
done

echo
if [[ $rc -eq 124 ]]; then
    docker rm -f "$name" >/dev/null 2>&1
    echo "isaac harvest: FAILED — timed out after ${TIMEOUT}s (first run also pulls a" >&2
    echo "               cold shader cache and converts the URDF; raise --timeout)" >&2
elif [[ $rc -eq 139 ]]; then
    echo "isaac harvest: FAILED — Kit segfaulted in the RTX stack after $ran attempt(s) (limit $ATTEMPTS)." >&2
    echo "               Full log: $log" >&2
else
    echo "isaac harvest: FAILED — exit $rc, no HARVEST_OK. Full log: $log" >&2
fi
exit 1
