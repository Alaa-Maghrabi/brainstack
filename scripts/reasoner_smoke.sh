#!/usr/bin/env bash
#
# Host wrapper for the Cosmos-Reason2-2B subgoal smoke (phase 5, System 2).
#
# Mounts the NFS paths, attaches the GPU when a container can actually get one,
# runs one instruction + one image -> one JSON subgoal list, and — only if the
# smoke passed AND wrote a fresh artifact — logs run `reasoner-smoke` (phase 5)
# to the tracking service. Extra arguments pass straight through:
#   make reasoner.smoke ARGS="--require-device cuda"
# turns a CPU fallback into a failure.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${REASONER_IMAGE:-brainstack-reasoner:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
RUN_NAME="reasoner-smoke"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make reasoner.build' first." >&2
    exit 2
fi
for d in "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models" "$NAS_DATASETS"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done
if [[ ! -f "$NAS_CHECKPOINTS/models/cosmos-reason2-2b/config.json" ]]; then
    echo "cosmos-reason2-2b missing — it is GATED (auto-approval):" >&2
    echo "  1. accept the licence at https://huggingface.co/nvidia/Cosmos-Reason2-2B" >&2
    echo "  2. put HF_TOKEN=hf_... in .env (or ~/.config/robolab/hf-token)" >&2
    echo "  3. HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b" >&2
    exit 2
fi
out_dir="$NAS_CHECKPOINTS/reasoner"
mkdir -p "$out_dir" || exit 2
artifact="$out_dir/reasoner_output.json"

args=(run --rm --platform linux/amd64 --shm-size 8g
      -v "$NAS_DATASETS:/data:ro"
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e REASONER_MODEL=/models/cosmos-reason2-2b
      -e REASONER_OUTPUT_DIR=/checkpoints/reasoner)
# The default frame is set in the smoke; an override from the environment wins.
[[ -n "${REASONER_FRAME:-}" ]] && args+=(-e "REASONER_IMAGE=$REASONER_FRAME")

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
docker "${args[@]}" "$IMAGE" python /opt/brainstack/smoke_reasoner.py "$@"
rc=$?
if [[ $rc -ne 0 ]]; then
    echo "reasoner smoke: FAILED (exit $rc) — not logging to tracking." >&2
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
       f"--metric=checks_failed={meta['checks_failed']}",
       f"--metric=n_subgoals={meta['n_subgoals']}",
       f"--metric=new_tokens={meta['new_tokens']}",
       f"--metric=load_seconds={meta['load_seconds']}"]
if vram.get("measured"):
    out.append(f"--metric=vram_peak_gib={vram['peak_allocated_gib']}")
    out.append(f"--metric=vram_reserved_gib={vram['peak_reserved_gib']}")
else:
    print("note: VRAM was not measured (CPU run) — vram_peak_gib not logged", file=sys.stderr)
out.append(f"--param=model={meta['model']}")
out.append(f"--param=revision={(meta.get('revision') or 'unknown')[:12]}")
out.append(f"--param=device={meta['device']}")
out.append(f"--param=attn={meta['attn_implementation']}")
out.append(f"--param=thinking={str(meta['thinking']).lower()}")
out.append(f"--param=image={os.path.basename(meta['image'])}")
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
scripts/track.sh log --run-name "$RUN_NAME" --phase 5 --status pass "${metric_args[@]}" \
    || echo "warn: tracking log failed — the smoke result above still stands." >&2

echo
echo "artifact: $artifact"
exit 0
