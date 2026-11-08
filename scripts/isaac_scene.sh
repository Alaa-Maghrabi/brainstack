#!/usr/bin/env bash
#
# Host wrapper for the trivial headless Isaac scene, run inside brainstack's OWN
# Isaac Sim 6.0.1 container — NOT against RoboLab's environment. That separation
# is the point of the image; `make isaac.check` is the other, read-only report.
#
#   scripts/isaac_scene.sh [--ground local|asset] [--steps N] [--timeout SEC]
#                          [--physics-device cuda:0|cpu]   (default cuda:0)
#
# Exit codes: 0 the scene booted and stepped · 1 it did not · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAAC_IMAGE:-brainstack-isaac:latest}"
GROUND="${ISAAC_SCENE_GROUND:-local}"
STEPS="${ISAAC_SCENE_STEPS:-60}"
# cuda:0 = PhysX GPU dynamics + GPU broadphase (default); cpu = the pre-GPU path.
PHYSICS_DEVICE="${ISAAC_SCENE_PHYSICS_DEVICE:-cuda:0}"
# Kit's first boot on a fresh cache compiles shaders and populates the extension
# registry, which is minutes, not seconds. The cache volumes below make every
# later run far quicker.
TIMEOUT="${ISAAC_SCENE_TIMEOUT:-900}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ground)  GROUND="${2:-}"; shift 2 ;;
        --steps)   STEPS="${2:-}"; shift 2 ;;
        --physics-device) PHYSICS_DEVICE="${2:-}"; shift 2 ;;
        --timeout) TIMEOUT="${2:-}"; shift 2 ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make isaac.build' first." >&2
    exit 2
fi

# Isaac Sim is an RTX application: without a GPU there is nothing to fall back
# to, so this is a hard failure rather than the CPU path the other stacks take.
if ! docker run --rm --gpus all --entrypoint /bin/true "$IMAGE" >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Isaac Sim cannot run headless without one — there is no CPU fallback." >&2
    echo "      Run 'make verify' to see the host GPU state." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

# The container paths are NVIDIA's documented 6.0.1 cache set, verbatim. Named
# volumes, not the host bind mounts the docs use: the image runs as uid 1234
# (isaac-sim), a named volume inherits the image directory's ownership, and a
# fresh host directory would be root-owned and unwritable by Kit.
caches=(
    brainstack-isaac-cache:/isaac-sim/.cache
    brainstack-isaac-compute-cache:/isaac-sim/.nv/ComputeCache
    brainstack-isaac-logs:/isaac-sim/.nvidia-omniverse/logs
    brainstack-isaac-config:/isaac-sim/.nvidia-omniverse/config
    brainstack-isaac-data:/isaac-sim/.local/share/ov/data
    brainstack-isaac-pkg:/isaac-sim/.local/share/ov/pkg
    brainstack-isaac-hub:/var/cache/hub
)
name="brainstack-isaac-scene"
args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --name "$name"
      -e "ISAAC_SCENE_GROUND=$GROUND"
      -e "ISAAC_SCENE_STEPS=$STEPS"
      -e "ISAAC_SCENE_PHYSICS_DEVICE=$PHYSICS_DEVICE")
for c in "${caches[@]}"; do args+=(-v "$c"); done

echo "scene: ground=$GROUND steps=$STEPS physics=$PHYSICS_DEVICE timeout=${TIMEOUT}s image=$IMAGE"
# tee rather than capture: a cold Kit boot is minutes of shader compilation and
# an operator staring at a silent terminal cannot tell it from a hang. The log
# is KEPT — a failed boot is exactly when someone wants to read it again, and
# `logs/` is gitignored.
mkdir -p logs
log="logs/isaac_scene.log"
echo "log:   $log"
timeout "$TIMEOUT" docker "${args[@]}" "$IMAGE" /opt/brainstack/trivial_scene.py 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}

# Grep for the marker rather than trusting the exit code: Kit exits 0 after
# complaining often enough that the code alone proves nothing.
if [[ $rc -eq 0 ]] && grep -q "SCENE_OK" "$log"; then
    echo
    echo "isaac scene: OK — Isaac Sim 6.0.1 booted headless, PhysX stepped, the cube fell"
    exit 0
fi
echo
if [[ $rc -eq 124 ]]; then
    # `timeout` kills the docker client; the container itself would survive it.
    docker rm -f "$name" >/dev/null 2>&1
    echo "isaac scene: FAILED — timed out after ${TIMEOUT}s (first boot compiles shaders;" >&2
    echo "             re-run to reuse the cache volumes, or raise --timeout)" >&2
else
    echo "isaac scene: FAILED — exit $rc, no SCENE_OK in the output above" >&2
fi
exit 1
