#!/usr/bin/env bash
#
# Condition a world model on a HARVESTED SIM FRAME, not on the smoke's synthetic
# fallback scene — the first link between phase 3 (Isaac) and phase 2 (world
# models).
#
#   scripts/wm_sim_rollout.sh [--model cosmos|vjepa2] [--frame PATH] [--episode N]
#
# The frame comes from `make isaac.harvest`, which writes one RGB PNG per episode
# beside the LeRobot dataset (`sim_frames/episode_000000.png`). The rollout is
# the existing, unchanged smoke — same VRAM probe, same artifact contract — with
# `--image` pointed at that frame, and `--require-device cuda` so a CPU fallback
# is a failure rather than a rollout the smoke silently skips.
#
# Afterwards the run's real numbers are read out of the artifact's
# `rollout_metadata.json` (structured, not scraped from prose) and logged with
# scripts/track.py, per MILESTONES.md's "a gate only passes with evidence".
#
# Exit codes: 0 rollout + artifact + logging ok · 1 the rollout failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

MODEL="${WM_SIM_MODEL:-cosmos}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
DATASET="${Z1_DATASET:-$NAS_DATASETS/lerobot/brainstack/z1_sim_sweep_v0}"
EPISODE="${WM_SIM_EPISODE:-0}"
FRAME=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)   MODEL="${2:-}"; shift 2 ;;
        --frame)   FRAME="${2:-}"; shift 2 ;;
        --episode) EPISODE="${2:-}"; shift 2 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$MODEL" in
    cosmos)  artifact_dir="$NAS_CHECKPOINTS/worldmodels/cosmos3-edge" ;;
    vjepa2)  artifact_dir="$NAS_CHECKPOINTS/worldmodels/vjepa2" ;;
    *) echo "unknown model: $MODEL (cosmos|vjepa2)" >&2; exit 2 ;;
esac

[[ -n "$FRAME" ]] || FRAME="$DATASET/sim_frames/episode_$(printf '%06d' "$EPISODE").png"
if [[ ! -f "$FRAME" ]]; then
    echo "no harvested sim frame at $FRAME" >&2
    echo "Run 'make isaac.harvest' first — it writes one PNG per episode beside the" >&2
    echo "dataset. If the harvest ran with Z1_HARVEST_CAMERA=0, or RGB capture" >&2
    echo "failed, the dataset is state-only and there is nothing to condition on." >&2
    exit 2
fi

# The smoke sees the datasets mount as /data (see scripts/wm_smoke.sh).
container_frame="${FRAME/#$NAS_DATASETS//data}"
echo "world model: $MODEL"
echo "sim frame:   $FRAME"
echo "             -> $container_frame in the container"

mkdir -p logs
log="logs/wm_sim_rollout_${MODEL}.log"
scripts/wm_smoke.sh "$MODEL" --image "$container_frame" --require-device cuda 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
if [[ $rc -ne 0 ]]; then
    echo "world-model rollout FAILED (exit $rc) — full log: $log" >&2
    exit 1
fi

meta="$artifact_dir/rollout_metadata.json"
if [[ ! -f "$meta" ]]; then
    echo "the smoke passed but wrote no $meta — nothing to log" >&2
    exit 1
fi

# Metrics come from the artifact, not from parsing stdout: the smokes already
# write exactly the numbers MILESTONES.md judges phase 2 on.
metrics="$(python3 - "$meta" "$container_frame" <<'PY'
import json, sys
meta = json.load(open(sys.argv[1]))
frame = sys.argv[2]

if meta.get("input_image") != frame:
    print(f"MISMATCH the artifact was made from {meta.get('input_image')!r}, "
          f"not the sim frame {frame!r}", file=sys.stderr)
    sys.exit(3)

out = []
vram = meta.get("vram") or {}
if vram.get("measured"):
    out.append(f"--metric=vram_peak_gib={vram['peak_allocated_gib']}")
    out.append(f"--metric=vram_reserved_gib={vram['peak_reserved_gib']}")
else:
    print("MISMATCH VRAM was not measured — this was not a GPU run", file=sys.stderr)
    sys.exit(3)

if "latency_ms" in meta:
    out.append(f"--metric=latency_ms={meta['latency_ms']}")
elif "generation_seconds" in meta:
    out.append(f"--metric=latency_ms={round(meta['generation_seconds'] * 1000, 1)}")
for key in ("num_frames", "frames", "num_inference_steps", "load_seconds"):
    if isinstance(meta.get(key), (int, float)):
        out.append(f"--metric={key}={meta[key]}")

out.append(f"--param=model={meta.get('model', 'unknown')}")
out.append(f"--param=device={meta.get('device', 'unknown')}")
out.append(f"--param=input_image={frame}")
out.append("--param=conditioning=isaac_sim_harvest")
# ONE ARGUMENT PER LINE, read back into a bash array. Space-joining them and
# expanding unquoted looked fine until a real run: Cosmos's metadata says
# `"model": "Cosmos 3"`, word-splitting cut it in half, and track.py rejected the
# whole call with "unrecognized arguments: 3" — so the rollout succeeded and
# nothing was logged, which is precisely the failure MILESTONES.md's
# "metrics come from a tracked run" rule exists to prevent.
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
TRACKING_URI="${TRACKING_URI:-http://nas:8610}" scripts/track.sh log \
    --run-name "wm-${MODEL}-on-sim" --phase 2 --status pass "${metric_args[@]}"
track_rc=$?
if [[ $track_rc -ne 0 ]]; then
    # By design: track.py never fails a caller, and neither does this. The
    # rollout and its artifact are the deliverable; the log is bookkeeping.
    echo "warn: tracking log failed (exit $track_rc) — the rollout itself is fine." >&2
    echo "      The tracking stack may not be deployed yet; see tracking/README.md." >&2
fi

echo
echo "SIM_ROLLOUT_OK: $MODEL conditioned on $FRAME"
echo "artifact dir: $artifact_dir"
exit 0
