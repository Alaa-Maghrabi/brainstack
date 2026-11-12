#!/usr/bin/env bash
#
# Closed-loop LIBERO evaluation of a fine-tuned GR00T checkpoint, tracked as run
# `groot-n1.7-libero-eval` (phase 4) with `libero_success_rate` as a fraction —
# the same metric, suite and episode count as the SmolVLA runs, so the numbers
# sit side by side.
#
#   scripts/groot_eval.sh --policy PATH [--task-suite libero_spatial] [--episodes N]
#                         [--n-envs N] [--n-action-steps N] [--max-episode-steps N]
#                         [--output DIR] [--overwrite] [--timeout SEC] [--run-name NAME]
#                         [--mujoco-gl egl|osmesa] [--seed N] [--tasks 0,3]
#                         [--edge-budget] [--host ADDR] [--port 8604]
#
# --edge-budget (env BRAINSTACK_EDGE_BUDGET=1): the eval runs under the Jetson memory
# cap (set_per_process_memory_fraction(12.5/32) before the load, one env). An OOM under
# the cap is a RESULT — eval_info.json says fits_jetson_budget=false, the run is logged
# with fits_jetson_budget=0 and this script exits 3; the cap is never raised.
# Every tracked run carries action_latency_ms_p50/_p99, control_hz, vram_peak_gib (and
# power_w under the budget) tagged device + latency_kind=measured. device=rtx5090 is a
# desktop reference, never an edge latency.
#
# --host ADDR / --port N: remote-server mode. The checkpoint is NOT loaded here; LIBERO
# runs in this container (host network) and asks a policy server that is already up —
# on the Jetson: its LAN or tailnet address, never a Funnel URL — for every chunk.
# --policy is then optional (a label for the output dir; without it pass --output),
# and with --edge-budget the SERVER must have been started with --edge-budget.
#
# --episodes is PER TASK (5 over libero_spatial's 10 tasks = 50 rollouts), as in
# `make lerobot.eval`. The harness is UPSTREAM Isaac-GR00T's own LIBERO eval
# (gr00t/eval/rollout_policy.py + gr00t/eval/sim/LIBERO/libero_env.py at the
# pinned commit), driven by groot/eval_libero.py — see groot/README.md for why
# it was preferred over an adapter on lerobot_eval.
#
# --mujoco-gl osmesa renders on the CPU. This eval builds ONE env at a time
# (n_envs 1), so EGL costs one context rather than lerobot's ten; keep egl unless
# llama-server is resident and the policy load OOMs.
#
# GPU: run as a GPU job (llama-server holds ~26 GB):
#   robolab-job start groot-eval --gpu --dir <repo> -- make groot.eval ARGS="--policy <ckpt>"
#
# Exit codes: 0 the eval ran and a success rate was recorded · 1 it failed · 2 preconditions
#             · 3 does not fit the Jetson budget (recorded and logged).

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
BACKBONE="${GROOT_BACKBONE:-/models/cosmos-reason2-2b}"
POLICY="${GROOT_EVAL_POLICY:-}"
SUITE="${GROOT_EVAL_SUITE:-libero_spatial}"
EPISODES="${GROOT_EVAL_EPISODES:-5}"
OUTPUT="${GROOT_EVAL_OUTPUT:-}"
OUTPUT_GIVEN=0
[[ -n "$OUTPUT" ]] && OUTPUT_GIVEN=1
OVERWRITE=0
RUN_NAME="${GROOT_EVAL_RUN_NAME:-groot-n1.7-libero-eval}"
MUJOCO_GL="${GROOT_EVAL_MUJOCO_GL:-egl}"
TIMEOUT="${GROOT_EVAL_TIMEOUT:-7200}"
EDGE_BUDGET=0
case "${BRAINSTACK_EDGE_BUDGET:-}" in 1|true|yes|on) EDGE_BUDGET=1 ;; esac
REMOTE_HOST="${GROOT_EVAL_HOST:-}"
REMOTE_PORT="${GROOT_EVAL_PORT:-}"
extra=()
# --metric= / --tag= lines of a summary's `edge` block (groot/edge_recorder.py, stdlib).
edge_track_args() {
    [[ -f "$repo_root/groot/edge_recorder.py" ]] || { echo "warn: groot/edge_recorder.py missing — edge metrics not logged" >&2; return 0; }
    python3 "$repo_root/groot/edge_recorder.py" track-args "$1"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy)     POLICY="${2:-}"; shift 2 ;;
        --task-suite) SUITE="${2:-}"; shift 2 ;;
        --episodes)   EPISODES="${2:-}"; shift 2 ;;
        --output)     OUTPUT="${2:-}"; OUTPUT_GIVEN=1; shift 2 ;;
        --overwrite)  OVERWRITE=1; shift ;;
        --timeout)    TIMEOUT="${2:-}"; shift 2 ;;
        --run-name)   RUN_NAME="${2:-}"; shift 2 ;;
        --mujoco-gl)  MUJOCO_GL="${2:-}"; shift 2 ;;
        --edge-budget) EDGE_BUDGET=1; shift ;;
        --host)       REMOTE_HOST="${2:-}"; shift 2 ;;
        --port)       REMOTE_PORT="${2:-}"; shift 2 ;;
        --n-envs|--n-action-steps|--max-episode-steps|--seed|--tasks|--video-dir|--timeout-ms|--ready-timeout|--edge-warmup)
                      extra+=("$1" "${2:-}"); shift 2 ;;
        -h|--help)    sed -n '2,43p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
REMOTE=0
if [[ -n "$REMOTE_HOST" || -n "$REMOTE_PORT" ]]; then
    REMOTE=1
    REMOTE_HOST="${REMOTE_HOST:-127.0.0.1}"
    REMOTE_PORT="${REMOTE_PORT:-8604}"
    case "$REMOTE_HOST" in *[!0-9A-Za-z.:_-]*) echo "--host must be an address or host name (got '$REMOTE_HOST')" >&2; exit 2 ;; esac
    [[ "$REMOTE_PORT" =~ ^[1-9][0-9]*$ && "$REMOTE_PORT" -le 65535 ]] || { echo "--port must be a TCP port (got '$REMOTE_PORT')" >&2; exit 2; }
    [[ -n "$POLICY" || -n "$OUTPUT" ]] || { echo "remote-server mode: pass --output <dir> (or --policy as the label the output dir is keyed by)" >&2; exit 2; }
else
    [[ -n "$POLICY" ]] || { echo "--policy <checkpoint dir> is required (a checkpoint-N dir written by make groot.train)" >&2; exit 2; }
fi
case "$MUJOCO_GL" in egl|osmesa) ;; *) echo "--mujoco-gl must be egl or osmesa" >&2; exit 2 ;; esac
for v in EPISODES TIMEOUT; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be a positive integer (got '${!v}')" >&2; exit 2; }
done
if [[ -z "$OUTPUT" ]]; then
    # Mirror groot/eval_libero.py:default_output_dir — key by run dir + checkpoint
    # name so each run's checkpoint-N eval gets its own dir on NFS.
    p="${POLICY%/}"
    ck="$(basename "$p")"
    run="$(basename "$(dirname "$p")")"
    case "$run" in
        .|"") OUTPUT="/checkpoints/groot/eval/${ck:-policy}" ;;
        *)    OUTPUT="/checkpoints/groot/eval/$run/$ck" ;;
    esac
fi

request_url="$(python3 - "$repo_root/models/manifest.yaml" cosmos-reason2-2b <<'PY'
import re, sys
path, name = sys.argv[1], sys.argv[2]
block = False
for line in open(path):
    if re.match(r"^\s*-\s*name:\s*", line):
        block = line.split(":", 1)[1].strip() == name
    elif block:
        m = re.match(r"^\s*request_url:\s*(\S+)", line)
        if m:
            print(m.group(1)); break
PY
)"
request_url="${request_url:-https://huggingface.co/nvidia/Cosmos-Reason2-2B}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make groot.build' first." >&2
    exit 2
fi
for d in "$NAS_CHECKPOINTS" "$NAS_CHECKPOINTS/models"; do
    [[ -d "$d" ]] || { echo "$d missing — run 'make nas.dirs'." >&2; exit 2; }
done
host_backbone="${BACKBONE/#\/models/$NAS_CHECKPOINTS/models}"
if [[ $REMOTE -eq 0 && ! -f "$host_backbone/config.json" ]]; then
    echo "BLOCKED: cosmos-reason2-2b (GR00T's gated VLM backbone) is not at $host_backbone." >&2
    echo "  1. accept the licence at $request_url" >&2
    echo "  2. put HF_TOKEN=hf_... in .env (or ~/.config/robolab/hf-token)" >&2
    echo "  3. HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b" >&2
    echo "  request_url: $request_url" >&2
    exit 2
fi
if [[ ! -d "$NAS_CHECKPOINTS/models/libero-assets" ]]; then
    echo "LIBERO assets are missing from NFS — run 'make models.pull NAME=libero-assets'." >&2
    exit 2
fi
host_policy="${POLICY/#\/models/$NAS_CHECKPOINTS/models}"
host_policy="${host_policy/#\/checkpoints/$NAS_CHECKPOINTS}"
[[ $REMOTE -eq 1 || -f "$host_policy/config.json" ]] || { echo "policy $POLICY has no config.json ($host_policy)." >&2; exit 2; }
host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
if [[ "$OUTPUT_GIVEN" -eq 0 && "$OVERWRITE" -eq 0 && -f "$host_output/eval_info.json" ]]; then
    echo "REFUSED: $OUTPUT already contains eval_info.json — a previous eval of this checkpoint is there." >&2
    echo "  Re-run with --overwrite to replace it, or --output <dir> to write elsewhere." >&2
    exit 2
fi

# A closed-loop eval is a MuJoCo simulator plus a 3B policy per chunk; on CPU it
# is not slow, it is useless, so this is a hard failure.
if ! docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Run 'make verify' to see the host GPU state." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

mkdir -p logs
log="logs/groot_eval_$(basename "$OUTPUT").log"
if [[ $REMOTE -eq 1 ]]; then
    echo "policy:   REMOTE server tcp://$REMOTE_HOST:$REMOTE_PORT${POLICY:+  (label $POLICY)}  (run $RUN_NAME)"
else
    echo "policy:   $POLICY  (embodiment libero_sim, run $RUN_NAME)"
fi
[[ $EDGE_BUDGET -eq 1 ]] && echo "budget:   --edge-budget: Jetson cap 12.5/32, one env; an OOM is recorded as fits_jetson_budget=false"
echo "env:      libero / $SUITE · $EPISODES episodes PER TASK ${extra[*]:-}"
echo "output:   $OUTPUT  (host: $host_output)"
echo "log:      $log"
echo "render:   MUJOCO_GL=$MUJOCO_GL"

args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e HF_HUB_OFFLINE=1
      -e WANDB_MODE=disabled
      -e GROOT_BACKBONE="$BACKBONE"
      -e GROOT_BACKBONE_REQUEST_URL="$request_url"
      -e MUJOCO_GL="$MUJOCO_GL")
[[ "$MUJOCO_GL" == osmesa ]] && args+=(-e PYOPENGL_PLATFORM=osmesa)

eval_args=(--task-suite "$SUITE" --episodes "$EPISODES" --output "$OUTPUT" --backbone "$BACKBONE" "${extra[@]}")
[[ -n "$POLICY" ]] && eval_args+=(--policy "$POLICY")
if [[ $REMOTE -eq 1 ]]; then
    args+=(--network host)   # reach the server as the reasoner loop does; LAN/tailnet for another machine
    eval_args+=(--host "$REMOTE_HOST" --port "$REMOTE_PORT")
else
    eval_args+=(--require-device cuda)
fi
[[ $EDGE_BUDGET -eq 1 ]] && eval_args+=(--edge-budget)

started="$(date +%s)"
timeout "$TIMEOUT" docker "${args[@]}" "$IMAGE" \
    python /opt/brainstack/eval_libero.py "${eval_args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}

info="$host_output/eval_info.json"
if [[ $rc -eq 3 && -f "$info" ]]; then
    # Does not fit the Jetson budget: a result. Log it (fits_jetson_budget=0 + tags), exit 3.
    if [[ "$(stat -c %Y "$info")" -lt "$started" ]]; then
        echo "groot eval: FAILED — exit 3 but $info was not written by this run" >&2
        exit 1
    fi
    mapfile -t edge_args < <(edge_track_args "$info")
    echo
    echo "groot eval: DOES NOT FIT the Jetson budget (12.5/32 cap) — ${edge_args[*]}"
    echo "eval_info.json: $info"
    scripts/track.sh log --run-name "$RUN_NAME" --phase 4 --status fail "${edge_args[@]}" \
        --param=policy="${POLICY:-remote}" --param=env="libero/$SUITE" --param=outcome=does_not_fit \
        || echo "warn: tracking log failed — the result above still stands." >&2
    echo
    echo "EVAL_DOES_NOT_FIT: fits_jetson_budget=false recorded; the cap is not raised"
    exit 3
fi
if [[ $rc -ne 0 || ! -f "$info" ]]; then
    echo
    if [[ $rc -eq 124 ]]; then
        echo "groot eval: FAILED — timed out after ${TIMEOUT}s" >&2
    elif [[ $rc -eq 2 ]]; then
        echo "groot eval: BLOCKED/precondition (exit 2) — see above. Full log: $log" >&2
    else
        echo "groot eval: FAILED — exit $rc, no $info written. Full log: $log" >&2
    fi
    exit $(( rc == 2 ? 2 : 1 ))
fi

metrics="$(python3 - "$info" "$started" <<'PY'
import json, os, sys
path, started = sys.argv[1], int(sys.argv[2])
if os.path.getmtime(path) < started:
    print(f"MISMATCH {path} was not written by this run", file=sys.stderr); sys.exit(3)
info = json.load(open(path))
agg = info.get("overall") or {}
if "pc_success" not in agg:
    print(f"eval_info.json has no overall.pc_success (keys: {sorted(info)})", file=sys.stderr); sys.exit(3)
vram = info.get("vram") or {}
if not vram.get("measured"):
    print("MISMATCH vram was not measured — refusing to log an eval without it", file=sys.stderr); sys.exit(3)
# MILESTONES.md defines libero_success_rate as a fraction 0-1; the file keeps
# lerobot's percentage so the two eval_info.json files read alike.
rate = agg["pc_success"] / 100.0
out = [f"--metric=libero_success_rate={rate:.4f}",
       f"--metric=episodes={agg['n_episodes']}",
       f"--metric=tasks={agg.get('n_tasks', len(info.get('per_task', [])))}",
       f"--metric=eval_seconds={agg.get('eval_s', 0):.1f}",
       f"--metric=vram_peak_gib={vram['peak_allocated_gib']}",
       f"--metric=vram_reserved_gib={vram['peak_reserved_gib']}",
       f"--param=policy={info['policy']}",
       f"--param=env=libero/{info['task_suite']}",
       f"--param=embodiment={info['embodiment_value']}",
       f"--param=episodes_per_task={info['episodes_per_task']}",
       f"--param=n_action_steps={info['n_action_steps']}",
       f"--param=max_episode_steps={info['max_episode_steps']}",
       f"--param=mujoco_gl={info['mujoco_gl']}",
       f"--param=harness=gr00t.eval.rollout_policy@{info['gr00t_commit']}",
       "--param=closed_loop=true", "--param=finetuned=true"]
print(f"SUCCESS_RATE={rate:.4f}")
print(f"EPISODES={agg['n_episodes']}")
print(f"VRAM={vram['peak_allocated_gib']}")
print("\n".join(out))
PY
)"
if [[ $? -ne 0 ]]; then
    echo "groot eval: FAILED — could not read a success rate out of $info" >&2
    exit 1
fi
rate="$(sed -n 's/^SUCCESS_RATE=//p' <<<"$metrics")"
ran_episodes="$(sed -n 's/^EPISODES=//p' <<<"$metrics")"
vram="$(sed -n 's/^VRAM=//p' <<<"$metrics")"
mapfile -t metric_args < <(grep -E '^--(metric|param)=' <<<"$metrics")
# The edge block's metrics (p50/p99, control_hz, power, fits) + its device / latency_kind tags.
mapfile -t edge_args < <(edge_track_args "$info" | grep -v '^--metric=vram_peak_gib=')
metric_args+=("${edge_args[@]}")
[[ $REMOTE -eq 1 ]] && metric_args+=("--param=policy_server=$REMOTE_HOST:$REMOTE_PORT")

echo
echo "closed-loop result: libero_success_rate=$rate over $ran_episodes episodes ($SUITE), vram_peak_gib=$vram"
echo "edge:               ${edge_args[*]}"
echo "eval_info.json:     $info"
scripts/track.sh log --run-name "$RUN_NAME" --phase 4 --status pass "${metric_args[@]}" \
    || echo "warn: tracking log failed — the eval result above still stands." >&2

echo
echo "EVAL_OK: closed-loop eval completed, success rate recorded"
exit 0
