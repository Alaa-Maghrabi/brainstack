#!/usr/bin/env bash
#
# Host wrapper for the GR00T N1.7-3B smoke.
#
# Mounts the NFS paths, attaches the GPU when a container can actually get one,
# runs one synthetic observation -> one action chunk, and — only if the smoke
# passed AND wrote a fresh artifact — logs run `groot-n1.7-smoke` (phase 4) to the
# tracking service. Extra arguments pass straight through:
#   make groot.smoke ARGS="--require-device cuda"
# turns a CPU fallback into a failure.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
RUN_NAME="groot-n1.7-smoke"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make groot.build' first." >&2
    exit 2
fi
for d in "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done
if [[ ! -f "$NAS_CHECKPOINTS/models/groot-n1.7-3b/config.json" ]]; then
    echo "groot-n1.7-3b weights missing — run 'make models.pull NAME=groot-n1.7-3b'." >&2
    exit 2
fi
if [[ ! -f "$NAS_CHECKPOINTS/models/cosmos-reason2-2b/config.json" ]]; then
    # GR00T builds its VLM backbone from this repo by hub id, so the checkpoint
    # alone is not enough. It is gated ("auto" approval), hence the token.
    echo "cosmos-reason2-2b (GR00T's VLM backbone) missing — it is GATED:" >&2
    echo "  1. accept the licence at https://huggingface.co/nvidia/Cosmos-Reason2-2B" >&2
    echo "  2. put HF_TOKEN=hf_... in .env (or ~/.config/robolab/hf-token)" >&2
    echo "  3. make models.pull NAME=cosmos-reason2-2b" >&2
    exit 2
fi
out_dir="$NAS_CHECKPOINTS/groot"
mkdir -p "$out_dir" || exit 2
artifact="$out_dir/smoke_action.json"

args=(run --rm --platform linux/amd64 --shm-size 16g
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e GROOT_CHECKPOINT=/models/groot-n1.7-3b
      -e GROOT_BACKBONE=/models/cosmos-reason2-2b
      -e GROOT_OUTPUT_DIR=/checkpoints/groot)

# Ask for the GPU only if a container can actually get one — requesting
# --gpus all on a host whose driver stack is broken fails at container creation
# with a runc error that reads like the smoke itself is broken.
if docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    args+=(--gpus all)
    echo "GPU: attaching (--gpus all)"
else
    echo "WARNING: the GPU cannot be attached to a container on this host."
    echo "         Running on CPU: latency says nothing about the 5090, no VRAM figure."
    echo "         Run 'make verify' to see why the GPU is unavailable."
fi
[[ -t 1 ]] && args+=(-t)

started="$(date +%s)"
docker "${args[@]}" "$IMAGE" python /opt/brainstack/smoke_groot.py "$@"
rc=$?
if [[ $rc -ne 0 ]]; then
    echo "groot smoke: FAILED (exit $rc) — not logging to tracking." >&2
    exit "$rc"
fi

# A passing exit is not enough: a stale artifact from an earlier run would make
# the tracked numbers lie. Require this run's mtime and a GPU measurement.
metrics="$(python3 - "$artifact" "$started" <<'PY'
import json, os, sys
path, started = sys.argv[1], int(sys.argv[2])
if not os.path.isfile(path) or os.path.getmtime(path) < started:
    print(f"MISMATCH {path} was not written by this run", file=sys.stderr)
    sys.exit(3)
meta = json.load(open(path))
vram = meta.get("vram") or {}
out = [f"--metric=latency_ms={meta['latency_ms']}",
       f"--metric=parameters_b={meta['parameters_b']}",
       f"--metric=checks_passed={meta['checks_passed']}",
       f"--metric=load_seconds={meta['load_seconds']}"]
if vram.get("measured"):
    out.append(f"--metric=vram_peak_gib={vram['peak_allocated_gib']}")
    out.append(f"--metric=vram_reserved_gib={vram['peak_reserved_gib']}")
else:
    print("note: VRAM was not measured (CPU run) — vram_peak_gib not logged", file=sys.stderr)
out.append(f"--param=model={meta['model']}")
out.append(f"--param=embodiment={meta['embodiment_tag']}")
out.append(f"--param=gr00t_commit={meta['gr00t_commit']}")
out.append(f"--param=device={meta['device']}")
out.append(f"--param=attn={meta['attn_implementation']}")
out.append(f"--param=action_shape={'x'.join(map(str, meta['action_shape']))}")
out.append("--param=finetuned=false")
# One argument per line, read back into a bash array — see wm_sim_rollout.sh for
# why space-joined, unquoted expansion is a trap.
print("\n".join(out))
PY
)"
if [[ $? -ne 0 ]]; then
    echo "refusing to log: the artifact does not match this run" >&2
    exit 1
fi
mapfile -t metric_args <<<"$metrics"

echo
echo "logging to the tracking service:"
scripts/track.sh log --run-name "$RUN_NAME" --phase 4 --status pass "${metric_args[@]}" \
    || echo "warn: tracking log failed — the smoke result above still stands." >&2

echo
echo "artifact: $artifact"
exit 0
