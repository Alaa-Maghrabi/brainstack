#!/usr/bin/env bash
#
# GPU round-trip check of the GR00T policy server, tracked as run
# `groot-n1.7-serve-check` (phase 4): start the server (scripts/groot_serve.sh
# --detach), send ONE real LIBERO observation from the NFS dataset through
# groot/policy_client.py, assert the chunk is (1, action_horizon, 7) with the
# checkpoint's horizon, record client/server latency, load time and measured
# VRAM, stop the server.
#
#   scripts/groot_serve_check.sh --policy PATH [--port 8604] [--embodiment LIBERO_PANDA]
#                                [--episode 0] [--frame 0] [--iters 5] [--warmup 1]
#                                [--output FILE] [--ready-timeout SEC] [--run-name NAME]
#                                [--view DIR] [--dataset DIR]
#
# Z1 (a checkpoint from `make groot.finetune_z1`): the observation comes from the
# Z1 view, which serve_check.py recognises by its marker —
#   --embodiment NEW_EMBODIMENT --view /checkpoints/groot/datasets/z1-pickplace-groot-view \
#   --dataset /data/lerobot/brainstack/z1_sim_pickplace_v0 --run-name groot-n1.7-z1-serve-check
# (the NFS datasets share is mounted read-only at /data in the client container).
#
# The client runs in a second brainstack-groot container on the HOST network, so
# it reaches 127.0.0.1:<port> exactly as the reasoner would; it needs no GPU. The
# server container is removed at the end whatever happened; its log is kept
# under logs/.
#
# GPU: run the whole check as ONE GPU job (llama-server holds ~26 GB):
#   robolab-job start groot-serve-check --gpu --dir <repo> -- make groot.serve.check ARGS="--policy <ckpt>"
# Never while another GPU job (train/eval) runs on this board.
#
# Exit codes: 0 the chunk came back with the right shape and the run was logged
#             · 1 the check failed · 2 preconditions (backbone, policy, port, dataset).

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
POLICY="${GROOT_SERVE_POLICY:-}"
PORT="${GROOT_SERVE_PORT:-8604}"
EMBODIMENT="${GROOT_SERVE_EMBODIMENT:-LIBERO_PANDA}"
VIEW="${GROOT_LIBERO_VIEW:-/checkpoints/groot/datasets/libero-groot-view}"
DATASET="${GROOT_LIBERO_DATASET:-/models/libero}"
OUTPUT="${GROOT_SERVE_CHECK_OUTPUT:-}"
RUN_NAME="${GROOT_SERVE_CHECK_RUN_NAME:-groot-n1.7-serve-check}"
READY_TIMEOUT="${GROOT_SERVE_READY_TIMEOUT:-900}"
NAME="brainstack-groot-serve-check"
extra=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy)        POLICY="${2:-}"; shift 2 ;;
        --port)          PORT="${2:-}"; shift 2 ;;
        --embodiment)    EMBODIMENT="${2:-}"; shift 2 ;;
        --output)        OUTPUT="${2:-}"; shift 2 ;;
        --run-name)      RUN_NAME="${2:-}"; shift 2 ;;
        --view)          VIEW="${2:-}"; shift 2 ;;
        --dataset)       DATASET="${2:-}"; shift 2 ;;
        --ready-timeout) READY_TIMEOUT="${2:-}"; shift 2 ;;
        --episode|--frame|--iters|--warmup|--timeout-ms)
                         extra+=("$1" "${2:-}"); shift 2 ;;
        -h|--help)       sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$POLICY" ]] || { echo "--policy <checkpoint dir> is required (a checkpoint-N dir written by make groot.train)" >&2; exit 2; }
[[ "$PORT" =~ ^[1-9][0-9]*$ && "$PORT" -le 65535 ]] || { echo "--port must be a TCP port (got '$PORT')" >&2; exit 2; }
[[ "$READY_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { echo "--ready-timeout must be a positive integer (got '$READY_TIMEOUT')" >&2; exit 2; }
if [[ -z "$OUTPUT" ]]; then
    # Keyed like the eval: <root>/<run dir>/<checkpoint name>/serve_check.json.
    p="${POLICY%/}"
    ck="$(basename "$p")"
    run="$(basename "$(dirname "$p")")"
    case "$run" in
        .|"") OUTPUT="/checkpoints/groot/serve_check/${ck:-policy}/serve_check.json" ;;
        *)    OUTPUT="/checkpoints/groot/serve_check/$run/$ck/serve_check.json" ;;
    esac
fi

case "$DATASET" in
    /data|/data/*) host_dataset="${DATASET/#\/data/$NAS_DATASETS}" ;;
    *)             host_dataset="${DATASET/#\/models/$NAS_CHECKPOINTS/models}" ;;
esac
host_view="${VIEW/#\/checkpoints/$NAS_CHECKPOINTS}"
if [[ ! -f "$host_view/meta/episodes.jsonl" && ! -f "$host_dataset/meta/info.json" ]]; then
    echo "neither the view ($host_view) nor the dataset ($host_dataset, meta/info.json) is on NFS — run 'make models.pull NAME=libero' (Z1: 'make groot.finetune_z1 ARGS=--check-data')." >&2
    exit 2
fi

# A stale check container from an interrupted run is ours to remove; a stale
# `brainstack-groot-serve` (the make groot.serve name) is NOT — groot_serve.sh refuses it.
docker rm -f "$NAME" >/dev/null 2>&1 || true

mkdir -p logs
log="logs/groot_serve_check_$(basename "$(dirname "$OUTPUT")").log"
server_log="logs/groot_serve_check_$(basename "$(dirname "$OUTPUT")")_server.log"
cleanup() {
    docker logs "$NAME" > "$server_log" 2>&1 || true
    docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "server:   scripts/groot_serve.sh --detach (container $NAME, 127.0.0.1:$PORT)"
GROOT_IMAGE="$IMAGE" NAS_CHECKPOINTS="$NAS_CHECKPOINTS" bash scripts/groot_serve.sh \
    --policy "$POLICY" --port "$PORT" --embodiment "$EMBODIMENT" --name "$NAME" --detach 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
if [[ $rc -ne 0 ]]; then
    echo "groot serve check: the server did not start (exit $rc) — see above." >&2
    exit $(( rc == 2 ? 2 : 1 ))
fi

host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
echo "client:   serve_check.py on the host network -> 127.0.0.1:$PORT, episode/frame ${extra[*]:-defaults}"
echo "output:   $OUTPUT  (host: $host_output)"
echo "log:      $log  (server: $server_log)"

args=(run --rm --platform linux/amd64 --network host
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e HF_HUB_OFFLINE=1)
# The Z1 view's data/ link points into the datasets share; mount it only then.
[[ "$DATASET" == /data || "$DATASET" == /data/* ]] && args+=(-v "$NAS_DATASETS:/data:ro")
check_args=(--host 127.0.0.1 --port "$PORT" --view "$VIEW" --dataset "$DATASET" --output "$OUTPUT"
            --ready-timeout "$READY_TIMEOUT" "${extra[@]}")

started="$(date +%s)"
timeout $(( READY_TIMEOUT + 600 )) docker "${args[@]}" "$IMAGE" \
    python /opt/brainstack/serve_check.py "${check_args[@]}" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}

if [[ $rc -ne 0 || ! -f "$host_output" ]]; then
    echo
    if [[ $rc -eq 124 ]]; then
        echo "groot serve check: FAILED — timed out" >&2
    elif [[ $rc -eq 2 ]]; then
        echo "groot serve check: BLOCKED/precondition (exit 2) — see above. Logs: $log, $server_log" >&2
    else
        echo "groot serve check: FAILED — exit $rc, no $host_output written. Logs: $log, $server_log" >&2
    fi
    exit $(( rc == 2 ? 2 : 1 ))
fi

metrics="$(python3 - "$host_output" "$started" "$PORT" <<'PY'
import json, os, sys
path, started, port = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if os.path.getmtime(path) < started:
    print(f"MISMATCH {path} was not written by this run", file=sys.stderr); sys.exit(3)
r = json.load(open(path))
vram = r.get("vram") or {}
if not vram.get("measured"):
    print("MISMATCH vram was not measured — refusing to log a serve check without it", file=sys.stderr); sys.exit(3)
shape = r["chunk_shape"]
if len(shape) != 3 or shape[1] != r["action_horizon"]:
    print(f"MISMATCH chunk_shape {shape} vs action_horizon {r['action_horizon']}", file=sys.stderr); sys.exit(3)
out = [f"--metric=latency_ms={r['latency_ms']}",
       f"--metric=server_latency_ms={r['server_latency_ms']}",
       f"--metric=load_seconds={r['load_seconds']}",
       f"--metric=vram_peak_gib={vram['peak_allocated_gib']}",
       f"--metric=vram_reserved_gib={vram['peak_reserved_gib']}",
       f"--metric=action_horizon={r['action_horizon']}",
       f"--metric=requests={r['requests']}",
       f"--metric=ready_wait_s={r['ready_wait_s']}",
       f"--param=policy={r['policy']}",
       f"--param=embodiment={r['embodiment_value']}",
       f"--param=chunk_shape={'x'.join(map(str, shape))}",
       f"--param=port={port}",
       f"--param=transport={r.get('transport')}",
       f"--param=gr00t_commit={r.get('gr00t_commit')}",
       f"--param=observation={r['observation'].get('dataset', 'libero')}/episode{r['observation']['episode']}/frame{r['observation']['frame']}",
       "--param=finetuned=true"]
if r.get("requests_served") is not None:
    out.append(f"--metric=requests_served={r['requests_served']}")
if r.get("gt_action_mae") is not None:
    out.append(f"--metric=gt_action_mae={r['gt_action_mae']:.4f}")
print(f"SHAPE={'x'.join(map(str, shape))}")
print(f"LATENCY={r['latency_ms']}")
print(f"VRAM={vram['peak_allocated_gib']}")
print("\n".join(out))
PY
)"
if [[ $? -ne 0 ]]; then
    echo "groot serve check: FAILED — $host_output does not describe this run" >&2
    exit 1
fi
shape="$(sed -n 's/^SHAPE=//p' <<<"$metrics")"
latency="$(sed -n 's/^LATENCY=//p' <<<"$metrics")"
vram="$(sed -n 's/^VRAM=//p' <<<"$metrics")"
mapfile -t metric_args < <(grep -E '^--(metric|param)=' <<<"$metrics")

echo
echo "serve check: chunk $shape, latency_ms=$latency (client round trip), vram_peak_gib=$vram"
echo "serve_check.json: $host_output"
scripts/track.sh log --run-name "$RUN_NAME" --phase 4 --status pass "${metric_args[@]}" \
    || echo "warn: tracking log failed — the check result above still stands." >&2

echo
echo "SERVE_CHECK_OK: the policy server answered a real observation with a $shape chunk"
exit 0
