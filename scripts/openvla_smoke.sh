#!/usr/bin/env bash
#
# Host wrapper for the OpenVLA-7B smoke.
#
# Mounts the NFS paths, attaches the GPU when a container can actually get one,
# and otherwise says so plainly instead of failing with an opaque runc error.
# Extra arguments pass straight through:
#   make openvla.smoke ARGS="--require-device cuda"
# turns a CPU fallback into a failure.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${OPENVLA_IMAGE:-brainstack-openvla:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make openvla.build' first." >&2
    exit 2
fi
for d in "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done
if [[ ! -d "$NAS_CHECKPOINTS/models/openvla-7b" ]]; then
    echo "openvla-7b weights missing — run 'make models.pull NAME=openvla-7b'." >&2
    exit 2
fi
mkdir -p "$NAS_CHECKPOINTS/openvla" || exit 2

args=(run --rm --platform linux/amd64 --shm-size 16g
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e OPENVLA_CHECKPOINT=/models/openvla-7b
      -e OPENVLA_OUTPUT_DIR=/checkpoints/openvla)

# Ask for the GPU only if a container can actually get one — requesting
# --gpus all on a host whose driver stack is broken fails at container creation
# with a runc error that reads like the smoke itself is broken.
if docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    args+=(--gpus all)
    echo "GPU: attaching (--gpus all)"
else
    echo "WARNING: the GPU cannot be attached to a container on this host."
    echo "         Running on CPU. A 7B autoregressive decode on CPU is slow and the"
    echo "         latency will say nothing about the 5090; no VRAM figure either."
    echo "         Run 'make verify' to see why the GPU is unavailable."
fi

[[ -t 1 ]] && args+=(-t)
exec docker "${args[@]}" "$IMAGE" python /opt/brainstack/smoke_openvla.py "$@"
