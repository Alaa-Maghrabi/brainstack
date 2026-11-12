#!/usr/bin/env bash
#
# Paired closed-loop LIBERO eval of a GR00T checkpoint behind the policy server, one
# record per episode — the harness of the E0 / E1 gate rows (groot/eval_paired.py).
#
#   scripts/groot_eval_paired.sh --policy PATH --output DIR [--episodes 50] [--task-suite libero_spatial]
#                                [--edge-budget] [--gate E0] [--row teacher-s1] [--run-name NAME]
#                                [--start-states DIR] [--resume] [--overwrite] [--tasks 0,3]
#                                [--seed 7] [--max-episode-steps N] [--n-action-steps 8]
#                                [--videos-per-task 2] [--no-failure-videos] [--precision bf16]
#                                [--port 8604] [--mujoco-gl egl|osmesa] [--timeout SEC]
#
# What it does: starts the server (scripts/groot_serve.sh --detach, with --edge-budget
# when asked: the Jetson cap 12.5/32 lives in that process, batch 1, one request at a
# time, power sampled once a second for the whole run), runs groot/eval_paired.py in a
# second brainstack-groot container on the host network (LIBERO, one env; the TREE
# copies of groot/ and reasoner/ are mounted, so no image rebuild is needed after an
# edit), stops the server, and logs the tracked run.
#
# --output DIR (an NFS path under /checkpoints) receives seeds.json + start_states/
# (the pairing reference), episodes/*.json (per-episode records with the trace the
# failure modes are classified from), videos/ and summary.json.
# --start-states DIR: restore a previous run's start states instead of capturing —
# how an E1 row pairs with the teacher. An episode missing from that list is refused.
# --episodes is PER TASK.
#
# The tracked run carries libero_success_rate (+ per task), action_latency_ms_p50/_p99
# (client end-to-end), server_action_latency_ms_p50/_p99, control_hz, vram_peak_gib,
# power_w, fits_jetson_budget, the failure-mode counts, and the tags device,
# latency_kind=measured, gate, row. device=rtx5090 is a desktop reference, never an
# edge latency.
#
# GPU: ONE GPU job for the whole thing (llama-server holds ~26 GB):
#   robolab-job start groot-eval-paired --gpu --dir <repo> -- make groot.eval.paired ARGS="..."
#
# Exit codes: 0 every episode ran and the run was logged · 1 failed · 2 preconditions
#             · 3 does not fit the Jetson budget (recorded and logged).

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
POLICY="${GROOT_EVAL_POLICY:-}"
OUTPUT="${GROOT_EVAL_OUTPUT:-}"
PORT="${GROOT_SERVE_PORT:-8604}"
RUN_NAME="${GROOT_EVAL_RUN_NAME:-groot-n1.7-libero-eval-paired}"
MUJOCO_GL="${GROOT_EVAL_MUJOCO_GL:-egl}"
TIMEOUT="${GROOT_EVAL_TIMEOUT:-21600}"
READY_TIMEOUT="${GROOT_SERVE_READY_TIMEOUT:-900}"
START_STATES=""
NAME="brainstack-groot-eval-paired"
EDGE_BUDGET=0
case "${BRAINSTACK_EDGE_BUDGET:-}" in 1|true|yes|on) EDGE_BUDGET=1 ;; esac
extra=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy)        POLICY="${2:-}"; shift 2 ;;
        --output)        OUTPUT="${2:-}"; shift 2 ;;
        --port)          PORT="${2:-}"; shift 2 ;;
        --run-name)      RUN_NAME="${2:-}"; shift 2 ;;
        --mujoco-gl)     MUJOCO_GL="${2:-}"; shift 2 ;;
        --timeout)       TIMEOUT="${2:-}"; shift 2 ;;
        --ready-timeout) READY_TIMEOUT="${2:-}"; shift 2 ;;
        --start-states)  START_STATES="${2:-}"; shift 2 ;;
        --edge-budget)   EDGE_BUDGET=1; shift ;;
        --resume|--overwrite|--no-failure-videos)
                         extra+=("$1"); shift ;;
        --episodes|--task-suite|--tasks|--seed|--max-episode-steps|--n-action-steps|--videos-per-task|--init-states|--gate|--row|--precision|--edge-warmup|--timeout-ms)
                         extra+=("$1" "${2:-}"); shift 2 ;;
        -h|--help)       sed -n '2,38p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$POLICY" ]] || { echo "--policy <checkpoint dir> is required (a checkpoint-N dir written by make groot.train)" >&2; exit 2; }
[[ -n "$OUTPUT" ]] || { echo "--output <dir under /checkpoints> is required (the run dir: seeds.json, episodes/, summary.json)" >&2; exit 2; }
case "$OUTPUT" in /checkpoints/*) ;; *) echo "--output must be under /checkpoints (the NFS mount inside the container), got '$OUTPUT'" >&2; exit 2 ;; esac
case "$START_STATES" in ""|/checkpoints/*) ;; *) echo "--start-states must be under /checkpoints, got '$START_STATES'" >&2; exit 2 ;; esac
[[ "$PORT" =~ ^[1-9][0-9]*$ && "$PORT" -le 65535 ]] || { echo "--port must be a TCP port (got '$PORT')" >&2; exit 2; }
for v in TIMEOUT READY_TIMEOUT; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be a positive integer (got '${!v}')" >&2; exit 2; }
done
case "$MUJOCO_GL" in egl|osmesa) ;; *) echo "--mujoco-gl must be egl or osmesa" >&2; exit 2 ;; esac

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make groot.build' first." >&2
    exit 2
fi
for d in "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models" "$NAS_CHECKPOINTS/models/libero-assets"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs' / 'make models.pull NAME=libero-assets'." >&2; exit 2; }
done
for f in groot/eval_paired.py groot/failure_modes.py groot/policy_client.py reasoner/loop_libero.py reasoner/subgoal_plan.py; do
    [[ -f "$repo_root/$f" ]] || { echo "$f missing from the checkout." >&2; exit 2; }
done
host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
host_states="${START_STATES/#\/checkpoints/$NAS_CHECKPOINTS}"
if [[ -n "$START_STATES" && ! -f "$host_states/seeds.json" ]]; then
    echo "--start-states $START_STATES has no seeds.json ($host_states)." >&2
    exit 2
fi
summary="$host_output/summary.json"
keep=0
for a in "${extra[@]}"; do [[ "$a" == --resume || "$a" == --overwrite ]] && keep=1; done
if [[ -f "$summary" && $keep -eq 0 ]]; then
    echo "REFUSED: $OUTPUT already has a summary.json — pass --overwrite, --resume or another --output." >&2
    exit 2
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p logs
slug="$(basename "$(dirname "$OUTPUT")")_$(basename "$OUTPUT")"
log="logs/groot_eval_paired_${slug}.log"
server_log="logs/groot_eval_paired_${slug}_server.log"
cleanup() {
    docker logs "$NAME" > "$server_log" 2>&1 || true
    docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

serve_extra=()
eval_extra=()
if [[ $EDGE_BUDGET -eq 1 ]]; then
    serve_extra=(--edge-budget --edge-record "$OUTPUT/edge_budget_policy.json")
    eval_extra=(--edge-budget)
    rm -f "$host_output/edge_budget_policy.json"   # a previous run's record must not answer for this one
fi
echo "server:   scripts/groot_serve.sh --detach (container $NAME, 127.0.0.1:$PORT)${serve_extra[0]:+ --edge-budget}"
GROOT_IMAGE="$IMAGE" NAS_CHECKPOINTS="$NAS_CHECKPOINTS" bash scripts/groot_serve.sh \
    --policy "$POLICY" --port "$PORT" --name "$NAME" --detach "${serve_extra[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
if [[ $rc -ne 0 ]]; then
    echo "groot paired eval: the server did not start (exit $rc) — see above." >&2
    exit $(( rc == 2 ? 2 : 1 ))
fi

echo "client:   groot/eval_paired.py (tree copy) on the host network -> 127.0.0.1:$PORT ${extra[*]:-}"
echo "output:   $OUTPUT  (host: $host_output)"
echo "log:      $log  (server: $server_log)"
echo "render:   MUJOCO_GL=$MUJOCO_GL"

args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g --network host
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -v "$repo_root/groot:/opt/brainstack-tree:ro"
      -v "$repo_root/reasoner:/opt/brainstack-reasoner:ro"
      -e BRAINSTACK_GROOT_DIR=/opt/brainstack-tree
      -e BRAINSTACK_REASONER_DIR=/opt/brainstack-reasoner
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e HF_HUB_OFFLINE=1
      -e MUJOCO_GL="$MUJOCO_GL")
[[ "$MUJOCO_GL" == osmesa ]] && args+=(-e PYOPENGL_PLATFORM=osmesa)
eval_args=(--output "$OUTPUT" --host 127.0.0.1 --port "$PORT" --ready-timeout "$READY_TIMEOUT"
           "${eval_extra[@]}" "${extra[@]}")
[[ -n "$START_STATES" ]] && eval_args+=(--start-states "$START_STATES")

started="$(date +%s)"
timeout "$TIMEOUT" docker "${args[@]}" "$IMAGE" \
    python /opt/brainstack-tree/eval_paired.py "${eval_args[@]}" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}

fresh() { [[ -f "$1" && "$(stat -c %Y "$1")" -ge "$started" ]]; }
if [[ $rc -eq 3 ]]; then
    # Does not fit the Jetson budget: a result. Log it (fits_jetson_budget=0 + tags), exit 3.
    record="$summary"
    fresh "$record" || record="$host_output/edge_budget_policy.json"
    if ! fresh "$record"; then
        echo "groot paired eval: FAILED — exit 3 but no record of this run in $host_output" >&2
        exit 1
    fi
    echo
    echo "groot paired eval: DOES NOT FIT the Jetson budget (12.5/32 cap) — $record"
    scripts/track.sh log --run-name "$RUN_NAME" --phase 4 --status fail --metric=fits_jetson_budget=0 \
        --tag=edge_budget=true --tag=latency_kind=measured \
        --param=policy="$POLICY" --param=outcome=does_not_fit \
        || echo "warn: tracking log failed — the result above still stands." >&2
    echo
    echo "EVAL_DOES_NOT_FIT: fits_jetson_budget=false recorded; the cap is not raised"
    exit 3
fi
if [[ $rc -ne 0 ]] || ! fresh "$summary"; then
    echo
    if [[ $rc -eq 124 ]]; then
        echo "groot paired eval: FAILED — timed out after ${TIMEOUT}s; re-run with --resume to keep the finished episodes" >&2
    elif [[ $rc -eq 2 ]]; then
        echo "groot paired eval: BLOCKED/precondition (exit 2) — see above. Logs: $log, $server_log" >&2
    else
        echo "groot paired eval: FAILED — exit $rc. Logs: $log, $server_log (--resume keeps the finished episodes)" >&2
    fi
    exit $(( rc == 2 ? 2 : 1 ))
fi

mapfile -t track_args < <(python3 "$repo_root/groot/eval_paired.py" track-args "$summary")
if [[ ${#track_args[@]} -eq 0 ]]; then
    echo "groot paired eval: FAILED — could not read $summary" >&2
    exit 1
fi
echo
echo "paired eval: ${track_args[*]}"
echo "summary.json: $summary"
scripts/track.sh log --run-name "$RUN_NAME" --phase 4 --status pass "${track_args[@]}" \
    --param=closed_loop=true --param=finetuned=true --param=output="$OUTPUT" \
    --artifact "$OUTPUT/summary.json" --artifact "$OUTPUT/seeds.json" \
    || echo "warn: tracking log failed — the eval result above still stands." >&2

echo
echo "EVAL_OK: paired closed-loop eval completed, every episode recorded"
exit 0
