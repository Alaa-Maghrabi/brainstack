#!/usr/bin/env bash
#
# Host wrapper for the world-model smokes.
#
#   scripts/wm_smoke.sh vjepa2 [extra args...]
#   scripts/wm_smoke.sh cosmos [extra args...]
#
# Mounts the NFS paths, attaches the GPU when a container can actually get one,
# and otherwise says so plainly instead of failing with an opaque runc error.
# Extra arguments pass straight through, so
#   make wm.smoke.vjepa2 ARGS="--require-device cuda"
# turns a CPU fallback into a failure.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

model="${1:-}"; shift || true
case "$model" in
    vjepa2) script=/opt/brainstack/smoke_vjepa2.py ;;
    cosmos) script=/opt/brainstack/smoke_cosmos.py ;;
    *) echo "usage: $0 {vjepa2|cosmos} [args...]" >&2; exit 2 ;;
esac

IMAGE="${WORLDMODELS_IMAGE:-brainstack-worldmodels:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make wm.build' first." >&2
    exit 2
fi
for d in "$NAS_DATASETS" "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done
mkdir -p "$NAS_CHECKPOINTS/worldmodels" || exit 2

args=(run --rm --platform linux/amd64 --shm-size 16g
      -v "$NAS_DATASETS:/data"
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e WM_OUTPUT_DIR=/checkpoints/worldmodels
      -e VJEPA2_CHECKPOINT=/models/vjepa2
      -e COSMOS_CHECKPOINT=/models/cosmos3-edge)

# Ask for the GPU only if a container can actually get one — requesting
# --gpus all on a host whose driver stack is broken fails at container creation
# with a runc error that reads like the smoke itself is broken.
if docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    args+=(--gpus all)
    echo "GPU: attaching (--gpus all)"
else
    echo "WARNING: the GPU cannot be attached to a container on this host."
    echo "         Running on CPU. No VRAM figure can be measured, and the Cosmos"
    echo "         smoke will stop after loading rather than spend hours denoising."
    echo "         Run 'make verify' to see why the GPU is unavailable."
fi

[[ -t 1 ]] && args+=(-t)
exec docker "${args[@]}" "$IMAGE" python "$script" "$@"
