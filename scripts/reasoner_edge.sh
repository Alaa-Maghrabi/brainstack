#!/usr/bin/env bash
#
# System 2 under the edge budget (MILESTONES.md E0(b')): the Cosmos-Reason2-2B success
# JUDGE and RE-PLAN calls timed on the saved frames of a `make reasoner.recover` run,
# the judge's confusion matrix against LIBERO's success predicate, and one
# co-residency datum next to the capped GR00T policy server (reasoner/edge_s2.py).
#
#   scripts/reasoner_edge.sh [--source DIR] [--output DIR] [--policy PATH] [--port 8604]
#                            [--run-name NAME] [--replan-calls 200] [--coresident-calls 300]
#                            [--limit N] [--no-coresidency] [--overwrite] [--timeout SEC]
#
# Steps, in ONE GPU job (one model process at a time except in step 3, on purpose):
#   1. frames      cut the frame of every v1 judge call out of the episode mp4s (no GPU)
#   2. measure     the planner ALONE on the GPU under the Jetson cap (12.5/32 of the card,
#                  set in the measuring process before the load, batch 1): every judge
#                  frame, then the re-plan frames -> results.json + summary.json
#   3. coresidency scripts/groot_serve.sh --edge-budget --detach, a serve check alone,
#                  then the capped judge next to it while a second serve check runs;
#                  nvidia-smi (whole GPU + per process) is sampled on the host throughout
#   4. report + tracked run (tags device, latency_kind=measured, gate=E0, row=teacher-s2)
#
# --source / --output are container paths under /checkpoints (the NFS mount).
# --limit N is a smoke run on N judge frames. Everything measured on gpu-worker is
# device=rtx5090: a desktop reference, never an edge latency. The co-residency datum
# is informative only (the E4 gate is Jetson-only).
#
#   robolab-job start reasoner-edge --gpu --dir <repo> -- make reasoner.edge
#
# Exit codes: 0 measured and logged · 1 failed · 2 preconditions
#             · 3 does not fit the Jetson budget (recorded and logged).

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
SOURCE="/checkpoints/reasoner/recover/t_705a9e7b/checkpoint-20000"
OUTPUT="/checkpoints/edge/e0/reasoner-teacher-5090"
POLICY="/checkpoints/groot/finetune/groot-n1.7-libero-20k/checkpoint-20000"
PORT="${GROOT_SERVE_PORT:-8604}"
RUN_NAME="e0-reasoner-teacher-s2-rtx5090"
REPLAN_CALLS=200
CORESIDENT_CALLS=300
LIMIT=0
CORESIDENCY=1
OVERWRITE=0
TIMEOUT=7200
SERVER="brainstack-groot-serve-edge-s2"
JUDGE="brainstack-reasoner-edge-s2-judge"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --source)           SOURCE="${2:-}"; shift 2 ;;
        --output)           OUTPUT="${2:-}"; shift 2 ;;
        --policy)           POLICY="${2:-}"; shift 2 ;;
        --port)             PORT="${2:-}"; shift 2 ;;
        --run-name)         RUN_NAME="${2:-}"; shift 2 ;;
        --replan-calls)     REPLAN_CALLS="${2:-}"; shift 2 ;;
        --coresident-calls) CORESIDENT_CALLS="${2:-}"; shift 2 ;;
        --limit)            LIMIT="${2:-}"; shift 2 ;;
        --timeout)          TIMEOUT="${2:-}"; shift 2 ;;
        --no-coresidency)   CORESIDENCY=0; shift ;;
        --overwrite)        OVERWRITE=1; shift ;;
        -h|--help)          sed -n '2,31p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
for v in SOURCE OUTPUT POLICY; do
    case "${!v}" in /checkpoints/*) ;; *) echo "--${v,,} must be under /checkpoints (got '${!v}')" >&2; exit 2 ;; esac
done
for v in PORT REPLAN_CALLS CORESIDENT_CALLS TIMEOUT; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be a positive integer (got '${!v}')" >&2; exit 2; }
done
[[ "$LIMIT" =~ ^[0-9]+$ ]] || { echo "--limit must be an integer >= 0" >&2; exit 2; }

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make groot.build' first." >&2
    exit 2
fi
host_source="${SOURCE/#\/checkpoints/$NAS_CHECKPOINTS}"
host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
[[ -d "$host_source/episodes" && -d "$host_source/videos" ]] || {
    echo "BLOCKED: $SOURCE has no episodes/ + videos/ ($host_source) — it must be a finished 'make reasoner.recover' run." >&2
    exit 2; }
[[ -f "$NAS_CHECKPOINTS/models/cosmos-reason2-2b/config.json" ]] || {
    echo "BLOCKED: reasoner weights missing — HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b" >&2; exit 2; }
for f in reasoner/edge_s2.py reasoner/subgoal_plan.py reasoner/subgoals.py groot/edge_budget.py groot/edge_recorder.py; do
    [[ -f "$repo_root/$f" ]] || { echo "$f missing from the checkout." >&2; exit 2; }
done
summary="$host_output/summary.json"
if [[ -f "$summary" && $OVERWRITE -eq 0 ]]; then
    echo "REFUSED: $OUTPUT already has a summary.json — pass --overwrite or another --output." >&2
    exit 2
fi
if ! docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all) — run this as a GPU job." >&2
    exit 2
fi

mkdir -p logs
slug="$(basename "$OUTPUT")"
log="logs/reasoner_edge_${slug}.log"
smi_log="$repo_root/logs/reasoner_edge_${slug}_nvidia_smi.log"
server_log="logs/reasoner_edge_${slug}_server.log"
: > "$log"
: > "$smi_log"
started="$(date +%s)"

# Tree copies of reasoner/ and groot/ (the edge modules), so no image rebuild after an edit.
common=(--platform linux/amd64
        -v "$NAS_CHECKPOINTS:/checkpoints"
        -v "$NAS_CHECKPOINTS/models:/models:ro"
        -v "$repo_root/reasoner:/opt/brainstack-reasoner:ro"
        -v "$repo_root/groot:/opt/brainstack-tree:ro"
        -e BRAINSTACK_GROOT_DIR=/opt/brainstack-tree
        -e HF_HUB_DISABLE_TELEMETRY=1
        -e HF_HUB_OFFLINE=1)
s2=(python /opt/brainstack-reasoner/edge_s2.py)

smi_snap() {  # $1 = label; whole-GPU and per-process memory as the host sees them (MiB)
    local ts; ts="$(date +%s)"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
        | sed "s/^/$ts $1 gpu /" >> "$smi_log"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null \
        | sed "s/^/$ts $1 app /" >> "$smi_log"
}
cleanup() {
    [[ -n "${smi_pid:-}" ]] && kill "$smi_pid" 2>/dev/null
    # only while the server still exists: the co-residency step has already saved its log
    docker container inspect "$SERVER" >/dev/null 2>&1 && docker logs "$SERVER" > "$server_log" 2>&1
    docker rm -f "$SERVER" "$JUDGE" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker rm -f "$SERVER" "$JUDGE" >/dev/null 2>&1 || true

echo "run:      $RUN_NAME -> $OUTPUT (host $host_output)" | tee -a "$log"
echo "frames:   $SOURCE" | tee -a "$log"

# ------------------------------------------------------------------ 1 frames
echo; echo "== 1/4 frames: judge-call frames out of the source run's videos" | tee -a "$log"
docker run --rm "${common[@]}" "$IMAGE" "${s2[@]}" frames --source "$SOURCE" --output "$OUTPUT" \
    --replan-calls "$REPLAN_CALLS" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
[[ $rc -eq 0 ]] || { echo "reasoner edge: frames FAILED (exit $rc) — see $log" >&2; exit $(( rc == 2 ? 2 : 1 )); }

# ----------------------------------------------------------------- 2 measure
echo; echo "== 2/4 measure: planner alone under the Jetson cap, judge then re-plan" | tee -a "$log"
measure_args=(measure --output "$OUTPUT")
[[ "$LIMIT" -gt 0 ]] && measure_args+=(--limit "$LIMIT")
timeout "$TIMEOUT" docker run --rm --gpus all --shm-size 16g "${common[@]}" "$IMAGE" "${s2[@]}" \
    "${measure_args[@]}" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
fresh() { [[ -f "$1" && "$(stat -c %Y "$1")" -ge "$started" ]]; }
if [[ $rc -eq 3 ]] && fresh "$summary"; then
    mapfile -t track_args < <(python3 reasoner/edge_s2.py track-args "$summary")
    scripts/track.sh log --run-name "$RUN_NAME" --phase 5 --status fail "${track_args[@]}" \
        || echo "warn: tracking log failed — the result above still stands." >&2
    echo "EDGE_S2_DOES_NOT_FIT: fits_jetson_budget=false recorded; the cap is not raised"
    exit 3
fi
if [[ $rc -ne 0 ]] || ! fresh "$summary"; then
    echo "reasoner edge: measure FAILED (exit $rc) — see $log" >&2
    exit $(( rc == 2 ? 2 : 1 ))
fi

# ------------------------------------------------------------- 3 coresidency
co_rc=0
if [[ $CORESIDENCY -eq 1 ]]; then
    echo; echo "== 3/4 co-residency: capped GR00T server + capped judge on one GPU (informative only)" | tee -a "$log"
    co="$OUTPUT/coresidency"
    docker run --rm "${common[@]}" "$IMAGE" bash -c "rm -rf '$co' && mkdir -p '$co'" >/dev/null 2>&1
    smi_snap baseline
    GROOT_IMAGE="$IMAGE" NAS_CHECKPOINTS="$NAS_CHECKPOINTS" bash scripts/groot_serve.sh --policy "$POLICY" \
        --port "$PORT" --name "$SERVER" --detach --edge-budget --edge-record "$co/edge_budget_policy.json" 2>&1 | tee -a "$log"
    co_rc=${PIPESTATUS[0]}
    check=(docker run --rm --network host "${common[@]}" "$IMAGE" python /opt/brainstack/serve_check.py
           --host 127.0.0.1 --port "$PORT" --edge-budget --ready-timeout 900)
    if [[ $co_rc -eq 0 ]]; then
        "${check[@]}" --iters 20 --output "$co/serve_check_alone.json" 2>&1 | tee -a "$log"
        co_rc=${PIPESTATUS[0]}
        smi_snap server_only
    fi
    if [[ $co_rc -eq 0 ]]; then
        docker run -d --name "$JUDGE" --gpus all --shm-size 16g "${common[@]}" "$IMAGE" "${s2[@]}" \
            coresident --output "$OUTPUT" --calls "$CORESIDENT_CALLS" >/dev/null
        for _ in $(seq 1 180); do
            [[ -f "$host_output/coresidency/judge_loaded" ]] && break
            [[ "$(docker inspect -f '{{.State.Running}}' "$JUDGE" 2>/dev/null)" == true ]] || break
            sleep 2
        done
        while true; do smi_snap coresident; sleep 2; done &
        smi_pid=$!
        "${check[@]}" --iters 50 --output "$co/serve_check_coresident.json" 2>&1 | tee -a "$log"
        check_rc=${PIPESTATUS[0]}
        co_rc="$(timeout 3600 docker wait "$JUDGE" 2>/dev/null || echo 1)"
        smi_snap coresident
        kill "$smi_pid" 2>/dev/null; smi_pid=""
        docker logs "$JUDGE" 2>&1 | grep -v -E '^$|^=+$|CUDA Version|Container image|governed by|pulling|ngc|copy of|NVIDIA Driver' | tee -a "$log"
        [[ $check_rc -ne 0 ]] && { echo "warn: the co-resident serve check exited $check_rc" | tee -a "$log"; co_rc=1; }
    fi
    docker logs "$SERVER" > "$server_log" 2>&1 || true
    docker rm -f "$SERVER" "$JUDGE" >/dev/null 2>&1 || true
    if [[ "$co_rc" == 0 ]]; then
        docker run --rm "${common[@]}" -v "$smi_log:/smi.log:ro" "$IMAGE" "${s2[@]}" report --output "$OUTPUT" \
            --smi-log /smi.log 2>&1 | tee -a "$log"
        co_rc=${PIPESTATUS[0]}
    fi
    [[ "$co_rc" == 0 ]] || echo "reasoner edge: the co-residency step FAILED (exit $co_rc) — the measure result stands, see $log" >&2
fi

# ------------------------------------------------------------------- 4 track
echo; echo "== 4/4 tracked run $RUN_NAME" | tee -a "$log"
mapfile -t track_args < <(python3 reasoner/edge_s2.py track-args "$summary")
if [[ ${#track_args[@]} -eq 0 ]]; then
    echo "reasoner edge: FAILED — could not read $summary" >&2
    exit 1
fi
artifacts=(--artifact "$OUTPUT/summary.json" --artifact "$OUTPUT/results.json")
[[ -f "$host_output/coresidency/coresidency.json" ]] && artifacts+=(--artifact "$OUTPUT/coresidency/coresidency.json")
scripts/track.sh log --run-name "$RUN_NAME" --phase 5 --status pass "${track_args[@]}" \
    --param=output="$OUTPUT" "${artifacts[@]}" 2>&1 | tee -a "$log" \
    || echo "warn: tracking log failed — the result above still stands." >&2

echo
if [[ "$co_rc" != 0 ]]; then
    echo "EDGE_S2_PARTIAL: judge/re-plan measured and logged, co-residency step failed"
    exit 1
fi
echo "EDGE_S2_OK: judge + re-plan measured under the edge budget, confusion matrix and co-residency recorded"
exit 0
