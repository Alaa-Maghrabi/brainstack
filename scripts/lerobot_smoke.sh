#!/usr/bin/env bash
#
# Host wrapper for the phase-0 SmolVLA smoke test.
#
# Exists so `make lerobot.smoke` is one command that mounts the right NFS paths,
# attaches the GPU when there is one, and degrades to CPU with a clear message
# when there is not — rather than a docker invocation nobody can remember.
#
# Passes any extra arguments straight through to smoke_smolvla.py, so
#   make lerobot.smoke ARGS="--require-device cuda"
# turns a CPU fallback into a failure.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${LEROBOT_IMAGE:-brainstack-lerobot:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make lerobot.build' first." >&2
    exit 2
fi

for d in "$NAS_DATASETS" "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models"; do
    if [[ ! -d "$d" ]]; then
        echo "$d does not exist — run 'make nas.dirs' (and 'make models.pull')." >&2
        exit 2
    fi
done

args=(run --rm --platform linux/amd64
      -v "$NAS_DATASETS:/data"
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      # HF_LEROBOT_HOME only. LeRobot 0.4.4 RAISES on the deprecated
      # LEROBOT_HOME instead of warning, so setting it breaks every import.
      -e HF_LEROBOT_HOME=/data/lerobot
      -e HF_HOME=/checkpoints/hf
      -e OUTPUT_DIR=/checkpoints/phase0-lerobot
      -e SMOLVLA_CHECKPOINT=/models/smolvla-450m
      -e MUJOCO_GL=egl
      -e HF_HUB_DISABLE_TELEMETRY=1)

# Attach the GPU only if a container can actually get one. Asking for --gpus all
# on a host whose driver stack is broken fails at container creation with an
# opaque runc error, which reads like the smoke test itself is broken.
if docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    args+=(--gpus all)
    echo "GPU: attaching (--gpus all)"
else
    echo "WARNING: the GPU cannot be attached to a container on this host."
    echo "         Running the smoke test on CPU. The forward pass is real, but the"
    echo "         latency number will be a CPU number. Run 'make verify' to see why."
fi

[[ -t 1 ]] && args+=(-t)
exec docker "${args[@]}" "$IMAGE" python /opt/brainstack/smoke_smolvla.py "$@"
