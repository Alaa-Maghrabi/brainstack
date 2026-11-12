#!/usr/bin/env bash
#
# M5 loop (make reasoner.loop): reasoner subgoals -> the served GR00T on LIBERO,
# against the flat-instruction control, tracked as run `reasoner-libero-loop`
# (phase 5). Three containers in sequence, all brainstack-groot (it hosts LIBERO,
# the ZMQ client deps and transformers 4.57.3 — reasoner/README.md says why):
#
#   1. plan   reasoner/loop_libero.py --phase plan  (GPU): seeded start frames ->
#             Cosmos-Reason2-2B subgoals -> <output>/plans.json; the reasoner is
#             freed when the container exits.
#   2. serve  scripts/groot_serve.sh --detach (GPU): the policy server on 127.0.0.1:<port>.
#   3. run    reasoner/loop_libero.py --phase run (GPU for EGL, --network host):
#             flat + subgoal episodes per (task, seed) -> episodes/*.json + summary.json.
#   then the server is stopped and the summary's metrics are logged.
#
#   scripts/reasoner_loop.sh [--policy PATH] [--episodes 5] [--tasks 0,3] [--suite libero_spatial]
#                            [--seed 7] [--max-episode-steps N] [--steps-per-subgoal N]
#                            [--n-action-steps 8] [--max-new-tokens 512] [--mujoco-gl egl|osmesa]
#                            [--port 8604] [--output DIR] [--run-name NAME] [--phase plan|run|all]
#                            [--overwrite] [--video-dir DIR | --no-video] [--timeout SEC] [--dry-run]
#   scripts/reasoner_loop.sh --recover [the options above]            (make reasoner.recover)
#                            [--arms flat_failure,subgoal_failure,judge_replan,judge_control]
#                            [--inject teleport|gripper_open] [--inject-trigger move|step] [--inject-step N]
#                            [--inject-move-threshold M] [--inject-open-steps N] [--inject-settle-steps N]
#                            [--judge-every K] [--judge-max-new-tokens N] [--max-replans N]
#
# --recover runs M5 criterion 3 instead (reasoner/recover_libero.py): the same three
#   containers, but the run phase induces a failure mid-episode and keeps the reasoner
#   loaded as success judge + re-planner. Output /checkpoints/reasoner/recover/<run dir>/
#   <checkpoint name>, tracked run `reasoner-libero-recover`. The in-loop judge runs on the
#   CPU (REASONER_JUDGE_DEVICE=cpu, the default): llama-server + GR00T + the reasoner do
#   not fit the 5090 together. REASONER_JUDGE_DEVICE=cuda puts it beside the policy
#   server; the summary's vram peak is then the measured sum.
# --policy defaults to the 20k fine-tune's checkpoint-20000 (libero_spatial 0.92).
# --output defaults to /checkpoints/reasoner/loop/<run dir>/<checkpoint name>.
# --video-dir (container path) defaults to <output>/videos: one mp4 per episode and arm,
#   taskNN_seedS_{flat,subgoal}.mp4 (agentview | wrist + caption); --no-video records none.
# --dry-run prints the preflight status and the exact docker commands, runs nothing,
#   and exits 0 even without the GPU or the images.
#
# GPU: llama-server holds ~26 GB of the 5090, so run the whole loop as ONE GPU job:
#   robolab-job start reasoner-loop --gpu --dir <repo> -- make reasoner.loop
#   robolab-job start reasoner-recover --gpu --dir <repo> -- make reasoner.recover
# One GPU job at a time on this board. The reasoner tree is bind-mounted into the
# container, so an edit to reasoner/loop_libero.py is live without an image build.
#
# Exit 0 summary written + logged · 1 a phase failed · 2 preconditions (weights,
# assets, policy, port, image).

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
REASONER_MODEL="${REASONER_MODEL:-/models/cosmos-reason2-2b}"
POLICY="${REASONER_LOOP_POLICY:-/checkpoints/groot/finetune/groot-n1.7-libero-20k/checkpoint-20000}"
PORT="${REASONER_LOOP_PORT:-8604}"
EPISODES="${REASONER_LOOP_EPISODES:-5}"
SUITE="${REASONER_LOOP_SUITE:-libero_spatial}"
SEED="${REASONER_LOOP_SEED:-7}"
MUJOCO_GL="${REASONER_LOOP_MUJOCO_GL:-egl}"
OUTPUT="${REASONER_LOOP_OUTPUT:-}"
RUN_NAME="${REASONER_LOOP_RUN_NAME:-}"
PHASE="all"
TIMEOUT="${REASONER_LOOP_TIMEOUT:-}"
JUDGE_DEVICE="${REASONER_JUDGE_DEVICE:-cpu}"
RECOVER=0
recover_extra=()
READY_TIMEOUT="${GROOT_SERVE_READY_TIMEOUT:-900}"
NAME="brainstack-groot-serve-loop"
DRY_RUN=0
OVERWRITE=0
VIDEO_DIR=""
NO_VIDEO=0
# --edge-budget (env BRAINSTACK_EDGE_BUDGET=1): the reasoner (plan phase) and the policy
# server each run under the Jetson memory cap, set_per_process_memory_fraction(12.5/32),
# per process; an OOM is recorded as fits_jetson_budget=false and this script exits 3.
EDGE_BUDGET=0
case "${BRAINSTACK_EDGE_BUDGET:-}" in 1|true|yes|on) EDGE_BUDGET=1 ;; esac
extra=()
# --metric= / --tag= lines of a summary's `edge` block (groot/edge_recorder.py, stdlib).
edge_track_args() {
    [[ -f "$repo_root/groot/edge_recorder.py" ]] || { echo "warn: groot/edge_recorder.py missing — edge metrics not logged" >&2; return 0; }
    python3 "$repo_root/groot/edge_recorder.py" track-args "$1"
}
# Exit 3: a capped process ran out of memory. Log the record it left, never retry.
does_not_fit() {  # does_not_fit <phase>
    # plan phase: the reasoner's record; run phase: the policy server's (the server also
    # writes that file with fits=true after a good load, so the phase picks the file).
    local rec="" f="$host_output/edge_budget_policy.json"
    [[ "$1" == plan ]] && f="$host_output/edge_budget_reasoner.json"
    [[ -f "$f" && "$(stat -c %Y "$f")" -ge "$started" ]] && rec="$f"
    echo
    if [[ -n "$rec" ]]; then
        mapfile -t edge_args < <(edge_track_args "$rec")
        echo "reasoner loop: DOES NOT FIT the Jetson budget ($1 phase) — ${edge_args[*]}"
        echo "record: $rec"
        scripts/track.sh log --run-name "$RUN_NAME" --phase 5 --status fail "${edge_args[@]}" \
            --param=policy="$POLICY" --param=outcome=does_not_fit --param=does_not_fit_phase="$1" \
            || echo "warn: tracking log failed — the result above still stands." >&2
    else
        echo "reasoner loop: exit 3 ($1 phase) but no fresh edge_budget_*.json under $host_output" >&2
        exit 1
    fi
    echo "REASONER_LOOP_DOES_NOT_FIT: fits_jetson_budget=false recorded; the cap is not raised"
    exit 3
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy)     POLICY="${2:-}"; shift 2 ;;
        --port)       PORT="${2:-}"; shift 2 ;;
        --episodes)   EPISODES="${2:-}"; shift 2 ;;
        --suite|--task-suite) SUITE="${2:-}"; shift 2 ;;
        --seed)       SEED="${2:-}"; shift 2 ;;
        --mujoco-gl)  MUJOCO_GL="${2:-}"; shift 2 ;;
        --output)     OUTPUT="${2:-}"; shift 2 ;;
        --run-name)   RUN_NAME="${2:-}"; shift 2 ;;
        --phase)      PHASE="${2:-}"; shift 2 ;;
        --timeout)    TIMEOUT="${2:-}"; shift 2 ;;
        --overwrite)  OVERWRITE=1; shift ;;
        --video-dir)  VIDEO_DIR="${2:-}"; shift 2 ;;
        --no-video)   NO_VIDEO=1; shift ;;
        --dry-run)    DRY_RUN=1; shift ;;
        --edge-budget) EDGE_BUDGET=1; shift ;;
        --recover)    RECOVER=1; shift ;;
        --arms|--inject|--inject-trigger|--inject-step|--inject-move-threshold|--inject-open-steps|--inject-settle-steps|--judge-every|--judge-max-new-tokens|--max-replans)
                      recover_extra+=("$1" "${2:-}"); shift 2 ;;
        --tasks|--max-episode-steps|--steps-per-subgoal|--n-action-steps|--max-new-tokens|--modes|--timeout-ms|--edge-warmup)
                      extra+=("$1" "${2:-}"); shift 2 ;;
        -h|--help)    sed -n '2,48p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ "$PORT" =~ ^[1-9][0-9]*$ && "$PORT" -le 65535 ]] || { echo "--port must be a TCP port (got '$PORT')" >&2; exit 2; }
# The two loops this wrapper drives: the M5 loop (flat vs subgoal) and, with
# --recover, M5 criterion 3 (induced failure + judge + re-plan).
if [[ "$RECOVER" -eq 1 ]]; then
    SCRIPT="recover_libero.py"; KIND="recover"; OK_WORD="REASONER_RECOVER_OK"
    RUN_NAME="${RUN_NAME:-reasoner-libero-recover}"
    TIMEOUT="${TIMEOUT:-28800}"   # a CPU judge call is seconds, and there are several per episode
    case "$JUDGE_DEVICE" in cpu|cuda|auto) ;; *) echo "REASONER_JUDGE_DEVICE must be cpu, cuda or auto (got '$JUDGE_DEVICE')" >&2; exit 2 ;; esac
    extra+=("${recover_extra[@]}")
else
    SCRIPT="loop_libero.py"; KIND="loop"; OK_WORD="REASONER_LOOP_OK"
    RUN_NAME="${RUN_NAME:-reasoner-libero-loop}"
    TIMEOUT="${TIMEOUT:-10800}"
    if [[ ${#recover_extra[@]} -gt 0 ]]; then
        echo "${recover_extra[0]} belongs to the recovery loop — add --recover (make reasoner.recover)" >&2; exit 2
    fi
fi
for v in EPISODES TIMEOUT; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be a positive integer (got '${!v}')" >&2; exit 2; }
done
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "--seed must be a non-negative integer (got '$SEED')" >&2; exit 2; }
case "$MUJOCO_GL" in egl|osmesa) ;; *) echo "--mujoco-gl must be egl or osmesa" >&2; exit 2 ;; esac
case "$PHASE" in plan|run|all) ;; *) echo "--phase must be plan, run or all" >&2; exit 2 ;; esac
case "$SUITE" in libero_spatial|libero_object|libero_goal|libero_10|libero_90) ;;
    *) echo "--suite must be a LIBERO suite (got '$SUITE')" >&2; exit 2 ;; esac
if [[ -z "$OUTPUT" ]]; then
    # Keyed like the eval and the serve check: <root>/<run dir>/<checkpoint name>.
    p="${POLICY%/}"
    ck="$(basename "$p")"
    run="$(basename "$(dirname "$p")")"
    case "$run" in
        .|"") OUTPUT="/checkpoints/reasoner/$KIND/${ck:-policy}" ;;
        *)    OUTPUT="/checkpoints/reasoner/$KIND/$run/$ck" ;;
    esac
fi
host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
host_policy="${POLICY/#\/models/$NAS_CHECKPOINTS/models}"
host_policy="${host_policy/#\/checkpoints/$NAS_CHECKPOINTS}"
host_reasoner="${REASONER_MODEL/#\/models/$NAS_CHECKPOINTS/models}"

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

# ----------------------------------------------------------------- preflight
# Every check is reported in --dry-run and enforced otherwise.
problems=()
check() {  # check <ok 0/1> <label> <hint>
    if [[ "$1" -eq 0 ]]; then printf '  ok       %s\n' "$2"; else printf '  MISSING  %s — %s\n' "$2" "$3"; problems+=("$2"); fi
}
echo "preflight:"
docker image inspect "$IMAGE" >/dev/null 2>&1; check $? "image $IMAGE" "make groot.build"
[[ -d "$NAS_CHECKPOINTS" && -d "$NAS_CHECKPOINTS/models" ]]; check $? "NFS $NAS_CHECKPOINTS{,/models}" "make nas.dirs"
[[ -f "$host_reasoner/config.json" ]]; check $? "reasoner weights $REASONER_MODEL (cosmos-reason2-2b, GATED)" \
    "accept $request_url, HF_TOKEN in .env, HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b"
[[ -d "$NAS_CHECKPOINTS/models/libero-assets" ]]; check $? "LIBERO assets /models/libero-assets" "make models.pull NAME=libero-assets"
[[ -f "$host_policy/config.json" ]]; check $? "policy $POLICY (config.json)" "a checkpoint-N dir written by make groot.train"
[[ -f "$repo_root/reasoner/loop_libero.py" && -f "$repo_root/reasoner/subgoal_plan.py" && -f "$repo_root/reasoner/subgoals.py" ]]
check $? "reasoner/loop_libero.py + subgoal_plan.py + subgoals.py" "git checkout"
if [[ "$RECOVER" -eq 1 ]]; then
    [[ -f "$repo_root/reasoner/recover_libero.py" ]]; check $? "reasoner/recover_libero.py" "git checkout"
fi
if [[ "$OVERWRITE" -eq 0 && -f "$host_output/summary.json" ]]; then
    check 1 "output $OUTPUT has no summary.json yet" "pass --overwrite or --output <dir>"
else
    check 0 "output $OUTPUT (host $host_output)"
fi
if [[ "$PHASE" != plan ]]; then
    python3 - "$PORT" <<'PY' 2>/dev/null
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
finally:
    s.close()
PY
    check $? "host port 127.0.0.1:$PORT free" "another server is up; pass --port"
fi
gpu_ok=1
if [[ "$DRY_RUN" -eq 1 ]]; then
    docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1 && gpu_ok=0
    check $gpu_ok "GPU attachable (--gpus all)" "run as a GPU job: robolab-job start reasoner-$KIND --gpu --dir $repo_root -- make reasoner.$KIND"
fi

common=(run --rm --platform linux/amd64 --gpus all --shm-size 16g
        -v "$NAS_CHECKPOINTS:/checkpoints"
        -v "$NAS_CHECKPOINTS/models:/models:ro"
        -v "$repo_root/reasoner:/opt/brainstack-reasoner:ro"
        -e HF_HOME=/checkpoints/hf
        -e HF_HUB_DISABLE_TELEMETRY=1
        -e HF_HUB_OFFLINE=1
        -e WANDB_MODE=disabled
        -e REASONER_MODEL="$REASONER_MODEL"
        -e MUJOCO_GL="$MUJOCO_GL")
[[ "$MUJOCO_GL" == osmesa ]] && common+=(-e PYOPENGL_PLATFORM=osmesa)
loop_args=(--output "$OUTPUT" --task-suite "$SUITE" --episodes "$EPISODES" --seed "$SEED"
           --reasoner-model "$REASONER_MODEL" "${extra[@]}")
[[ "$OVERWRITE" -eq 1 ]] && loop_args+=(--overwrite)
[[ "$EDGE_BUDGET" -eq 1 ]] && loop_args+=(--edge-budget)
# Per-episode mp4s: default <output>/videos (decided in loop_libero.py), --no-video turns them off.
if [[ "$NO_VIDEO" -eq 1 ]]; then loop_args+=(--no-video)
elif [[ -n "$VIDEO_DIR" ]]; then loop_args+=(--video-dir "$VIDEO_DIR"); fi
plan_cmd=(docker "${common[@]}" "$IMAGE" python "/opt/brainstack-reasoner/$SCRIPT"
          --phase plan --require-device cuda "${loop_args[@]}")
# The recovery run keeps the reasoner loaded as the in-loop judge; its device goes in
# as an env var (the lab's docker shim refuses a literal --device token).
run_env=()
[[ "$RECOVER" -eq 1 ]] && run_env=(-e REASONER_JUDGE_DEVICE="$JUDGE_DEVICE")
serve_cmd=(bash scripts/groot_serve.sh --policy "$POLICY" --port "$PORT" --name "$NAME" --detach)
[[ "$EDGE_BUDGET" -eq 1 ]] && serve_cmd+=(--edge-budget --edge-record "$OUTPUT/edge_budget_policy.json")
run_cmd=(docker "${common[@]}" "${run_env[@]}" --network host "$IMAGE" python "/opt/brainstack-reasoner/$SCRIPT"
         --phase run --host 127.0.0.1 --port "$PORT" --ready-timeout "$READY_TIMEOUT" "${loop_args[@]}")

echo
echo "run:      $RUN_NAME (phase 5) -> $OUTPUT"
echo "policy:   $POLICY  (server $NAME on 127.0.0.1:$PORT)"
if [[ "$RECOVER" -eq 1 ]]; then
    echo "env:      $SUITE · $EPISODES episodes PER TASK · induced failure, judge on $JUDGE_DEVICE, re-plan · seed $SEED · MUJOCO_GL=$MUJOCO_GL ${extra[*]:-}"
else
    echo "env:      $SUITE · $EPISODES episodes PER TASK · modes flat + subgoal · seed $SEED · MUJOCO_GL=$MUJOCO_GL ${extra[*]:-}"
fi
echo "phase:    $PHASE"
if [[ "$NO_VIDEO" -eq 1 ]]; then echo "videos:   off (--no-video)"; else echo "videos:   ${VIDEO_DIR:-$OUTPUT/videos}  (taskNN_seedS_<arm>.mp4)"; fi
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo
    echo "dry run — nothing executed. The commands, in order:"
    [[ "$PHASE" != run ]]  && { echo; printf '  1. plan:  '; printf '%q ' "${plan_cmd[@]}"; echo; }
    [[ "$PHASE" != plan ]] && { echo; printf '  2. serve: '; printf '%q ' "${serve_cmd[@]}"; echo
                                echo; printf '  3. run:   '; printf '%q ' "${run_cmd[@]}"; echo
                                echo; echo "  4. docker rm -f $NAME; scripts/track.sh log --run-name $RUN_NAME --phase 5 ..."; }
    echo
    if [[ ${#problems[@]} -gt 0 ]]; then
        echo "preconditions not met (${#problems[@]}): ${problems[*]}"
    else
        echo "all preconditions met"
    fi
    echo "GPU job: robolab-job start reasoner-$KIND --gpu --dir $repo_root -- make reasoner.$KIND ARGS=\"--policy $POLICY\""
    echo "DRY_RUN_OK"
    exit 0
fi
if [[ ${#problems[@]} -gt 0 ]]; then
    echo "reasoner loop: BLOCKED — preconditions not met: ${problems[*]}" >&2
    [[ ! -f "$host_reasoner/config.json" ]] && echo "  request_url: $request_url" >&2
    exit 2
fi
# A 2B VLM planning 50 frames and a MuJoCo sim behind a 3B policy on CPU is not
# slow, it is useless: hard failure, as the eval and the server.
if ! docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Run 'make verify' to see the host GPU state, or run this as a GPU job." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

mkdir -p logs
slug="$(basename "$(dirname "$OUTPUT")")_$(basename "$OUTPUT")"
log="logs/reasoner_${KIND}_${slug}.log"
server_log="logs/reasoner_${KIND}_${slug}_server.log"
echo "log:      $log  (server: $server_log)"
started="$(date +%s)"

# --------------------------------------------------------------------- plan
if [[ "$PHASE" != run ]]; then
    echo
    echo "== 1/3 plan: start frames -> Cosmos-Reason2-2B subgoals -> $OUTPUT/plans.json"
    timeout "$TIMEOUT" "${plan_cmd[@]}" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    [[ $rc -eq 3 && "$EDGE_BUDGET" -eq 1 ]] && does_not_fit plan
    if [[ $rc -ne 0 ]]; then
        [[ $rc -eq 124 ]] && echo "reasoner loop: plan phase timed out" >&2
        echo "reasoner loop: plan phase FAILED (exit $rc) — see $log" >&2
        exit $(( rc == 2 ? 2 : 1 ))
    fi
    [[ "$PHASE" == plan ]] && { echo; echo "PLAN_DONE: $OUTPUT/plans.json (run --phase run to drive the policy)"; exit 0; }
fi

# -------------------------------------------------------------------- serve
docker rm -f "$NAME" >/dev/null 2>&1 || true
cleanup() {
    docker logs "$NAME" > "$server_log" 2>&1 || true
    docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT
echo
echo "== 2/3 serve: scripts/groot_serve.sh --detach (container $NAME, 127.0.0.1:$PORT)"
GROOT_IMAGE="$IMAGE" NAS_CHECKPOINTS="$NAS_CHECKPOINTS" "${serve_cmd[@]}" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
if [[ $rc -ne 0 ]]; then
    echo "reasoner loop: the policy server did not start (exit $rc) — see above." >&2
    exit $(( rc == 2 ? 2 : 1 ))
fi

# ---------------------------------------------------------------------- run
echo
if [[ "$RECOVER" -eq 1 ]]; then
    echo "== 3/3 run: failure + judge + re-plan arms against 127.0.0.1:$PORT -> $OUTPUT/summary.json"
else
    echo "== 3/3 run: flat + subgoal episodes against 127.0.0.1:$PORT -> $OUTPUT/summary.json"
fi
timeout "$TIMEOUT" "${run_cmd[@]}" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
[[ $rc -eq 3 && "$EDGE_BUDGET" -eq 1 ]] && does_not_fit run
if [[ $rc -ne 0 || ! -f "$host_output/summary.json" ]]; then
    echo
    if [[ $rc -eq 124 ]]; then
        echo "reasoner loop: FAILED — run phase timed out after ${TIMEOUT}s" >&2
    elif [[ $rc -eq 2 ]]; then
        echo "reasoner loop: BLOCKED/precondition (exit 2) — see above. Logs: $log, $server_log" >&2
    else
        echo "reasoner loop: FAILED — exit $rc, no $host_output/summary.json. Logs: $log, $server_log" >&2
    fi
    exit $(( rc == 2 ? 2 : 1 ))
fi

# ----------------------------------------------------------------- tracking
metrics="$(python3 - "$host_output/summary.json" "$started" <<'PY'
import json, os, sys
path, started = sys.argv[1], int(sys.argv[2])
if os.path.getmtime(path) < started:
    print(f"MISMATCH {path} was not written by this run", file=sys.stderr); sys.exit(3)
s = json.load(open(path))
vram = s.get("vram") or {}
if s.get("recovery"):
    # M5 criterion 3 (reasoner/recover_libero.py): the summary carries its own flat metric table.
    t = s.get("tracking") or {}
    metrics, params = t.get("metrics") or {}, t.get("params") or {}
    missing = [f"success_rate_{a}" for a in s.get("arms") or ["?"] if f"success_rate_{a}" not in metrics]
    if missing:
        print(f"MISMATCH summary lacks {missing} — every arm must have run", file=sys.stderr); sys.exit(3)
    if not vram.get("measured"):
        print("MISMATCH vram was not measured — refusing to log a loop without it", file=sys.stderr); sys.exit(3)
    print("HEADLINE=" + " ".join(f"{a}={metrics[f'success_rate_{a}']:.4f}" for a in s["arms"]))
    print(f"VRAM={vram['peak_allocated_gib']}")
    print(f"MISMATCHES={s.get('start_frame_mismatches', 'unknown')}")
    print("\n".join([f"--metric={k}={v}" for k, v in metrics.items()] + [f"--param={k}={v}" for k, v in params.items()]))
    sys.exit(0)
if s.get("libero_success_rate_flat") is None or s.get("libero_success_rate_subgoal") is None:
    print("MISMATCH summary lacks one of the two success rates — both modes must have run", file=sys.stderr); sys.exit(3)
if not vram.get("measured"):
    print("MISMATCH vram was not measured — refusing to log a loop without it", file=sys.stderr); sys.exit(3)
def opt(name, val, fmt="{}"):
    return [f"--metric={name}=" + fmt.format(val)] if val is not None else []
out = [f"--metric=libero_success_rate_flat={s['libero_success_rate_flat']:.4f}",
       f"--metric=libero_success_rate_subgoal={s['libero_success_rate_subgoal']:.4f}",
       f"--metric=vram_peak_gib={vram['peak_allocated_gib']}",
       f"--metric=episodes={s['episodes']}",
       f"--metric=episodes_per_mode={s['episodes_flat']}",
       f"--metric=plan_failures={s['plan_failures']}",
       f"--metric=paired_subgoal_wins={s['paired']['subgoal_wins']}",
       f"--metric=paired_flat_wins={s['paired']['flat_wins']}",
       f"--metric=loop_seconds={s['loop_seconds']}",
       f"--metric=max_episode_steps={s['max_episode_steps']}"]
out += opt("start_frame_mismatches", s.get("start_frame_mismatches"))
out += opt("start_state_restored", s.get("start_state_restored"))
out += opt("mean_subgoal_count", s.get("mean_subgoal_count"))
out += opt("mean_subgoals_issued", s.get("mean_subgoals_issued"))
out += opt("reasoner_latency_ms", s.get("reasoner_latency_ms"))
out += opt("policy_latency_ms", s.get("policy_latency_ms"))
out += opt("vram_peak_gib_reasoner", (vram.get("reasoner") or {}).get("peak_allocated_gib"))
out += opt("vram_peak_gib_policy", (vram.get("policy") or {}).get("peak_allocated_gib"))
out += [f"--param=policy={s['policy']}",
        f"--param=reasoner={(s.get('reasoner') or {}).get('model_dir')}",
        f"--param=env=libero/{s['task_suite']}",
        f"--param=tasks={len(s['task_ids'])}",
        f"--param=episodes_per_task={s['episodes_per_task']}",
        f"--param=n_action_steps={s['n_action_steps']}",
        f"--param=switching=fixed-budget{'' if s.get('steps_per_subgoal_override') is None else '=' + str(s['steps_per_subgoal_override'])}",
        f"--param=seed={s['seed']}",
        f"--param=mujoco_gl={s['mujoco_gl']}",
        f"--param=harness={s['harness']}",
        "--param=finetuned=true"]
print(f"HEADLINE=libero_success_rate_flat={s['libero_success_rate_flat']:.4f} "
      f"libero_success_rate_subgoal={s['libero_success_rate_subgoal']:.4f}")
print(f"FLAT={s['libero_success_rate_flat']:.4f}")
print(f"SUBGOAL={s['libero_success_rate_subgoal']:.4f}")
print(f"VRAM={vram['peak_allocated_gib']}")
print(f"MISMATCHES={s.get('start_frame_mismatches', 'unknown')}")
print("\n".join(out))
PY
)"
if [[ $? -ne 0 ]]; then
    echo "reasoner loop: FAILED — $host_output/summary.json does not describe this run" >&2
    exit 1
fi
flat="$(sed -n 's/^FLAT=//p' <<<"$metrics")"
subgoal="$(sed -n 's/^SUBGOAL=//p' <<<"$metrics")"
vram="$(sed -n 's/^VRAM=//p' <<<"$metrics")"
mismatches="$(sed -n 's/^MISMATCHES=//p' <<<"$metrics")"
mapfile -t metric_args < <(grep -E '^--(metric|param)=' <<<"$metrics")
# The edge block (loop only): p50/p99 per chunk, control_hz, power, fits + device / latency_kind tags.
mapfile -t edge_args < <(edge_track_args "$host_output/summary.json" | grep -v '^--metric=vram_peak_gib=')
metric_args+=("${edge_args[@]}")
[[ ${#edge_args[@]} -gt 0 ]] && echo "edge: ${edge_args[*]}"

echo
headline="$(sed -n 's/^HEADLINE=//p' <<<"$metrics")"
echo "$KIND: $headline vram_peak_gib=$vram"
if [[ "$mismatches" != 0 ]]; then
    echo "WARNING: start_frame_mismatches=$mismatches — that many episodes did not start on the planned frame;" \
         "the rates include them (see matched_start in summary.json)" >&2
fi
echo "summary.json: $host_output/summary.json  episodes: $host_output/episodes/"
scripts/track.sh log --run-name "$RUN_NAME" --phase 5 --status pass "${metric_args[@]}" \
    || echo "warn: tracking log failed — the loop result above still stands." >&2

echo
if [[ "$RECOVER" -eq 1 ]]; then
    echo "$OK_WORD: $headline on $SUITE ($EPISODES episodes per task)"
else
    echo "$OK_WORD: flat $flat vs subgoal $subgoal on $SUITE ($EPISODES episodes per task)"
fi
exit 0
