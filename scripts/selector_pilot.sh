#!/usr/bin/env bash
#
# Host wrapper for synergy/selector_pilot.py (Pilot C's first selector and the calib-size curve,
# DECISIONS.md D50) on the Isaac Lab image. GPU: a detached job, one at a time:
#
#   robolab-job start selector-pilot --gpu --dir <repo> -- make synergy.selector.pilot ARGS="..."
#
#   scripts/selector_pilot.sh --name DATASET --out DIR [--subsets N] [--epochs N] [--sizes a,b,c]
#       Reads the train, val and calib datasets DATASET in $NAS_DATASETS (read-only), writes
#       selector.pt, report.json and predictions.npz into DIR (created, must not hold a report).
#       Log: logs/selector_pilot_<DATASET>.log. Success = SELECTOR_PILOT_OK.
#
# Runs from the TREE (synergy/, isaac/ bind-mounted read-only). Exit: 0 ok · 1 failed · 2 usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAME=""
OUT=""
pass=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) NAME="${2:-}"; shift 2 ;;
        --out)  OUT="${2:-}"; shift 2 ;;
        --subsets|--epochs|--sizes) pass+=("$1" "${2:-}"); shift 2 ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--name must be [A-Za-z0-9_-]+ (got '$NAME')" >&2; exit 2; }
[[ "$OUT" == /* ]] || { echo "--out must be an absolute directory (got '$OUT')" >&2; exit 2; }
[[ ! -e "$OUT/report.json" ]] || { echo "$OUT/report.json exists: a report is never overwritten" >&2; exit 2; }
for s in train val calib; do
    d="$NAS_DATASETS/lerobot/brainstack/synergy_franka_${NAME}_$s"
    [[ -d "$d" ]] || { echo "$d missing" >&2; exit 2; }
done
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "$IMAGE not built — run 'make isaaclab.build' first." >&2; exit 2; }

commit="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
[[ -z "$(git status --porcelain -- synergy isaac/lerobot_writer.py 2>/dev/null)" ]] || commit="${commit}-dirty"
mkdir -p -m 777 "$OUT" && mkdir -p logs
log="logs/selector_pilot_${NAME}.log"
TREE=/opt/brainstack-tree
docker run --rm --platform linux/amd64 --gpus all --name brainstack-selector-pilot \
    -v "$repo_root/synergy:$TREE/synergy:ro" -v "$repo_root/isaac:$TREE/isaac:ro" \
    -v "$NAS_DATASETS:/data:ro" -v "$OUT:/out" \
    --entrypoint /opt/IsaacLab/_isaac_sim/python.sh \
    "$IMAGE" "$TREE/synergy/selector_pilot.py" --root /data --name "$NAME" --out /out --commit "$commit" "${pass[@]}" \
    2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
if [[ $rc -eq 0 ]] && grep -aq "^SELECTOR_PILOT_OK" "$log"; then exit 0; fi
echo "selector pilot: FAILED (exit $rc)" >&2
exit 1
