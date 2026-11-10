#!/usr/bin/env bash
#
# Fine-tune GR00T N1.7-3B on the NFS lerobot/libero dataset (embodiment libero_sim)
# and record what ran as tracked run `groot-n1.7-libero-finetune` (phase 4).
#
#   scripts/groot_train.sh [--steps N] [--batch-size N] [--output DIR] [--lr X]
#                          [--save-steps N] [--log-every N] [--num-workers N]
#                          [--save-optimizer] [--check-data] [--timeout SEC]
#                          [--run-name NAME] [--view DIR] [--rebuild-view]
#                          [--resume | --resume-from DIR]
#                          [--recipe libero|z1] [--dataset DIR]
#
# --recipe z1 (`make groot.finetune_z1`) is the same fine-tune on the Z1
# pick-and-place harvest as a NEW embodiment (groot/finetune_z1.py + z1_v3.py):
# dataset /data/lerobot/brainstack/z1_sim_pickplace_v0 (the NFS datasets share,
# mounted read-only at /data), run `groot-n1.7-z1-pickplace-finetune`, output
# /checkpoints/groot/finetune/groot-n1.7-z1-pickplace.
#
# Default is the 200-step wiring proof, like `make lerobot.train`. The real run
# is the human's call: groot/README.md has the robolab-job command.
#
# Resume: a run started with --save-optimizer that died can be continued with the
# SAME --steps/--output plus --resume (latest <output>/checkpoint-N) or
# --resume-from DIR. The existing-output refusal is lifted only then; the log is
# appended, and every segment's wall clock lands in <output>/train_segments.jsonl
# so wall_clock_all_segments_s (tracked) covers the whole run.
#
# What runs in the container is groot/finetune_libero.py: upstream Isaac-GR00T's
# single-node fine-tune (pinned commit) over a LeRobot-v3.0-aware episode loader
# (groot/libero_v3.py). It writes <output>/train_summary.json with the first and
# last logged loss, the step count, the MEASURED peak VRAM
# (torch.cuda.max_memory_allocated) and the wall clock; this wrapper logs those,
# and only if that file was written by THIS run.
#
# GPU: llama-server holds ~26 GB of the 5090, so run this as a GPU job:
#   robolab-job start groot-train --gpu --dir <repo> -- make groot.train ARGS="--steps 200"
#
# The gated backbone (manifest entry cosmos-reason2-2b) must already be on NFS.
# A missing one is a BLOCKED precondition (exit 2) that prints the manifest's
# request_url; nothing here downloads anything.
#
# Exit codes: 0 trained, checkpoint written, metrics logged · 1 failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
BASE_MODEL="${GROOT_BASE_MODEL:-/models/groot-n1.7-3b}"
BACKBONE="${GROOT_BACKBONE:-/models/cosmos-reason2-2b}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
RECIPE="${GROOT_TRAIN_RECIPE:-libero}"
# Recipe-dependent defaults are filled in after the arguments are read.
DATASET=""
VIEW=""
OUTPUT="${GROOT_TRAIN_OUTPUT:-}"
STEPS="${GROOT_TRAIN_STEPS:-200}"
BATCH="${GROOT_TRAIN_BATCH:-8}"
TIMEOUT="${GROOT_TRAIN_TIMEOUT:-86400}"
RUN_NAME="${GROOT_TRAIN_RUN_NAME:-}"
extra=()
check_data=0
resume=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --steps)          STEPS="${2:-}"; shift 2 ;;
        --batch-size)     BATCH="${2:-}"; shift 2 ;;
        --output)         OUTPUT="${2:-}"; shift 2 ;;
        --view)           VIEW="${2:-}"; shift 2 ;;
        --dataset)        DATASET="${2:-}"; shift 2 ;;
        --recipe)         RECIPE="${2:-}"; shift 2 ;;
        --timeout)        TIMEOUT="${2:-}"; shift 2 ;;
        --run-name)       RUN_NAME="${2:-}"; shift 2 ;;
        --check-data)     check_data=1; shift ;;
        --resume)         resume="latest"; shift ;;
        --resume-from)    resume="${2:-}"; [[ -n "$resume" ]] || { echo "--resume-from needs a dir" >&2; exit 2; }; shift 2 ;;
        --lr|--save-steps|--log-every|--num-workers|--grad-accum|--seed|--shard-size|--save-total-limit|--optim|--episode-sampling-rate)
                          extra+=("$1" "${2:-}"); shift 2 ;;
        --save-optimizer|--rebuild-view|--tune-llm|--tune-visual|--grad-checkpointing|--no-tune-diffusion)
                          extra+=("$1"); shift ;;
        -h|--help)        sed -n '2,35p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
case "$RECIPE" in
    libero)
        entry=finetune_libero.py
        dataset_label="lerobot/libero"
        embodiment_label="libero_sim"
        dataset_hint="run 'make models.pull NAME=libero'"
        : "${DATASET:=${GROOT_LIBERO_DATASET:-/models/libero}}"
        : "${VIEW:=${GROOT_LIBERO_VIEW:-/checkpoints/groot/datasets/libero-groot-view}}"
        : "${OUTPUT:=/checkpoints/groot/finetune/groot-n1.7-libero}"
        : "${RUN_NAME:=groot-n1.7-libero-finetune}" ;;
    z1)
        entry=finetune_z1.py
        dataset_label="brainstack/z1_sim_pickplace_v0"
        embodiment_label="new_embodiment (Z1: arm 6 + gripper 1)"
        dataset_hint="harvest it: make isaac.harvest ARGS=\"--task pick_place\""
        : "${DATASET:=${GROOT_Z1_DATASET:-/data/lerobot/brainstack/z1_sim_pickplace_v0}}"
        : "${VIEW:=${GROOT_Z1_VIEW:-/checkpoints/groot/datasets/z1-pickplace-groot-view}}"
        : "${OUTPUT:=/checkpoints/groot/finetune/groot-n1.7-z1-pickplace}"
        : "${RUN_NAME:=groot-n1.7-z1-pickplace-finetune}" ;;
    *) echo "--recipe must be libero or z1 (got '$RECIPE')" >&2; exit 2 ;;
esac
for v in STEPS BATCH TIMEOUT; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be a positive integer (got '${!v}')" >&2; exit 2; }
done

# The manifest's request_url for the gated backbone — printed when it is missing.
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
if [[ ! -f "$host_backbone/config.json" ]]; then
    # GR00T builds its VLM from this repo by hub id on every load, so the base
    # checkpoint alone is useless. The repo is GATED; this is a blocked
    # precondition, never something to work around.
    echo "BLOCKED: cosmos-reason2-2b (GR00T's gated VLM backbone) is not at $host_backbone." >&2
    echo "  1. accept the licence at $request_url" >&2
    echo "  2. put HF_TOKEN=hf_... in .env (or ~/.config/robolab/hf-token)" >&2
    echo "  3. HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b" >&2
    echo "  request_url: $request_url" >&2
    exit 2
fi
host_base="${BASE_MODEL/#\/models/$NAS_CHECKPOINTS/models}"
[[ -f "$host_base/config.json" ]] || { echo "groot-n1.7-3b weights missing ($host_base) — run 'make models.pull NAME=groot-n1.7-3b'." >&2; exit 2; }
# A dataset lives either with the models (/models, the checkpoints share) or on
# the datasets share, which the container sees read-only at /data.
case "$DATASET" in
    /data|/data/*) host_dataset="${DATASET/#\/data/$NAS_DATASETS}" ;;
    *)             host_dataset="${DATASET/#\/models/$NAS_CHECKPOINTS/models}" ;;
esac
[[ -f "$host_dataset/meta/info.json" ]] || { echo "dataset $DATASET has no meta/info.json ($host_dataset) — $dataset_hint." >&2; exit 2; }
host_output="${OUTPUT/#\/checkpoints/$NAS_CHECKPOINTS}"
if [[ -n "$resume" ]]; then
    # Resuming: the run dir MUST exist and hold a checkpoint; the container checks
    # it carries optimizer state (save_only_model checkpoints cannot resume).
    if [[ "$resume" == "latest" ]]; then
        latest="$(ls -d "$host_output"/checkpoint-[0-9]* 2>/dev/null | sort -t- -k2,2n | tail -1)"
        [[ -n "$latest" ]] || { echo "--resume: no checkpoint-N under $OUTPUT ($host_output) to resume from." >&2; exit 2; }
        extra+=(--resume)
        resume_label="$OUTPUT/$(basename "$latest") (latest)"
    else
        host_resume="${resume/#\/checkpoints/$NAS_CHECKPOINTS}"
        [[ -d "$host_resume" ]] || { echo "--resume-from: $resume is not a directory ($host_resume)." >&2; exit 2; }
        extra+=(--resume "$resume")
        resume_label="$resume"
    fi
    [[ " ${extra[*]} " == *" --save-optimizer "* ]] || extra+=(--save-optimizer)
elif [[ $check_data -eq 0 && -e "$host_output" && -n "$(ls -A "$host_output" 2>/dev/null)" ]]; then
    echo "output $OUTPUT already exists and is not empty ($host_output) — a rerun would overwrite it." >&2
    echo "Pass --output <new dir>, move the old run aside, or --resume to continue an interrupted run." >&2
    exit 2
fi
mkdir -p "$(dirname "$host_output")" "$NAS_CHECKPOINTS/groot/datasets"

# Training on CPU is not slow, it is useless: hard failure, as lerobot_train.sh.
if ! docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Run 'make verify' to see the host GPU state." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

mkdir -p logs
log="logs/groot_train_$(basename "$OUTPUT").log"
echo "base:     $BASE_MODEL  (backbone $BACKBONE, hub offline)"
echo "dataset:  $dataset_label @ $DATASET (v3.0, read-only) via view $VIEW"
echo "train:    $STEPS steps, batch $BATCH, embodiment $embodiment_label ${extra[*]:-}"
echo "output:   $OUTPUT  (host: $host_output)"
[[ -n "$resume" ]] && echo "resume:   $resume_label"
echo "log:      $log"
tee_flags=()
[[ -n "$resume" ]] && tee_flags=(-a)

args=(run --rm --platform linux/amd64 --gpus all --shm-size 16g
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e HF_HUB_OFFLINE=1
      -e WANDB_MODE=disabled
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      -e GROOT_CHECKPOINT="$BASE_MODEL"
      -e GROOT_BACKBONE="$BACKBONE"
      -e GROOT_BACKBONE_REQUEST_URL="$request_url")
# The datasets share only when the dataset is on it: the LIBERO run's argv is unchanged.
[[ "$DATASET" == /data || "$DATASET" == /data/* ]] && args+=(-v "$NAS_DATASETS:/data:ro")

train_args=(--steps "$STEPS" --batch-size "$BATCH" --output "$OUTPUT"
            --dataset "$DATASET" --view "$VIEW" --base-model "$BASE_MODEL" --backbone "$BACKBONE"
            --require-device cuda "${extra[@]}")
[[ $check_data -eq 1 ]] && train_args+=(--check-data)

started="$(date +%s)"
timeout "$TIMEOUT" docker "${args[@]}" "$IMAGE" \
    python "/opt/brainstack/$entry" "${train_args[@]}" 2>&1 | tee "${tee_flags[@]}" "$log"
rc=${PIPESTATUS[0]}
wall=$(( $(date +%s) - started ))

if [[ $check_data -eq 1 ]]; then
    exit "$rc"
fi
# One line per invocation (fresh start or resume), so the whole run's wall clock
# survives a crash: the summary only knows the segment that wrote it.
if [[ -d "$host_output" ]]; then
    printf '{"started": %d, "wall_s": %d, "rc": %d, "resume": "%s", "steps": %d}\n' \
        "$started" "$wall" "$rc" "${resume:-}" "$STEPS" >> "$host_output/train_segments.jsonl"
fi
summary="$host_output/train_summary.json"
if [[ $rc -ne 0 || ! -f "$summary" ]]; then
    echo
    if [[ $rc -eq 124 ]]; then
        echo "groot train: FAILED — timed out after ${TIMEOUT}s" >&2
    elif [[ $rc -eq 2 ]]; then
        echo "groot train: BLOCKED/precondition (exit 2) — see above. Full log: $log" >&2
    else
        echo "groot train: FAILED — exit $rc, no $summary. Full log: $log" >&2
    fi
    exit $(( rc == 2 ? 2 : 1 ))
fi

# A passing exit is not enough: the summary and the checkpoint must be THIS run's.
metrics="$(python3 - "$summary" "$started" "$NAS_CHECKPOINTS" <<'PY'
import json, os, sys
path, started, nas = sys.argv[1], int(sys.argv[2]), sys.argv[3]
segments = os.path.join(os.path.dirname(path), "train_segments.jsonl")
wall_all = 0
if os.path.isfile(segments):
    with open(segments) as fh:
        wall_all = sum(json.loads(l)["wall_s"] for l in fh if l.strip())
if os.path.getmtime(path) < started:
    print(f"MISMATCH {path} was not written by this run", file=sys.stderr); sys.exit(3)
s = json.load(open(path))
ckpt = s["checkpoint"]
host_ckpt = ckpt.replace("/checkpoints", nas, 1) if ckpt.startswith("/checkpoints") else ckpt
cfg = os.path.join(host_ckpt, "config.json")
if not os.path.isfile(cfg) or os.path.getmtime(cfg) < started:
    print(f"MISMATCH checkpoint {cfg} missing or older than this run", file=sys.stderr); sys.exit(3)
vram = s.get("vram") or {}
if not vram.get("measured"):
    print("MISMATCH vram was not measured (CPU run?) — refusing to log a train run without it", file=sys.stderr)
    sys.exit(3)
out = [f"--metric=train_steps={s['train_steps']}",
       f"--metric=train_loss={s['train_loss']}",
       f"--metric=train_loss_first={s['train_loss_first']}",
       f"--metric=wall_clock_s={s['wall_clock_s']}",
       f"--metric=wall_clock_all_segments_s={wall_all}",
       f"--metric=resume_segments={len(open(segments).read().splitlines()) if os.path.isfile(segments) else 1}",
       f"--metric=vram_peak_gib={vram['peak_allocated_gib']}",
       f"--metric=vram_reserved_gib={vram['peak_reserved_gib']}",
       f"--param=policy={s['base_model']}",
       f"--param=dataset={s['dataset']}",
       f"--param=dataset_root={s['dataset_root']}",
       f"--param=view={s['view']}",
       f"--param=embodiment={s['embodiment_value']}",
       f"--param=batch_size={s['batch_size']}",
       f"--param=learning_rate={s['learning_rate']}",
       f"--param=optim={s.get('optim', 'adamw_torch')}",
       f"--param=checkpoint={ckpt}",
       f"--param=resumed_from={s.get('resumed_from') or 'none'}",
       f"--param=save_steps={s.get('save_steps', s['train_steps'])}",
       f"--param=gr00t_commit={s['gr00t_commit']}",
       "--param=finetuned=true"]
if s.get("gripper_action_remap"):
    out.append("--param=gripper_action_remap=(1-raw)/2")
for key in ("seed", "action_horizon", "recipe"):
    if s.get(key) is not None:
        out.append(f"--param={key}={s[key]}")
if s.get("action_representation"):
    out.append("--param=action_representation=" + ",".join(f"{k}:{v}" for k, v in s["action_representation"].items()))
# The loss curve: a few points as metrics, the whole logged series as the artifact.
losses = s.get("losses") or []
if losses:
    for frac in (0.1, 0.25, 0.5, 0.75):
        step, loss = losses[min(int(len(losses) * frac), len(losses) - 1)]
        out.append(f"--metric=train_loss_at_{int(frac * 100)}pct={loss}")
    out.append(f"--param=loss_points={len(losses)}")
    if ckpt.startswith("/checkpoints"):
        out.append("--artifact=" + os.path.join(os.path.dirname(path).replace(nas, "/checkpoints", 1), "train_summary.json"))
print(f"CKPT={ckpt}")
print(f"LOSS={s['train_loss_first']}->{s['train_loss']}")
print(f"VRAM={vram['peak_allocated_gib']}")
print("\n".join(out))
PY
)"
if [[ $? -ne 0 ]]; then
    echo "groot train: refusing to log — the summary/checkpoint do not match this run" >&2
    exit 1
fi
ckpt="$(sed -n 's/^CKPT=//p' <<<"$metrics")"
loss="$(sed -n 's/^LOSS=//p' <<<"$metrics")"
vram="$(sed -n 's/^VRAM=//p' <<<"$metrics")"
mapfile -t metric_args < <(grep -E '^--(metric|param|artifact)=' <<<"$metrics")

echo
echo "train result: train_steps=$STEPS train_loss $loss vram_peak_gib=$vram wall=${wall}s (this segment)"
echo "checkpoint:   $ckpt"
if [[ "$RECIPE" == z1 ]]; then
    echo "serve it:     make groot.serve ARGS=\"--policy $ckpt --embodiment NEW_EMBODIMENT\""
else
    echo "eval it:      make groot.eval ARGS=\"--policy $ckpt --episodes 5\""
fi
scripts/track.sh log --run-name "$RUN_NAME" --phase 4 --status pass "${metric_args[@]}" \
    || echo "warn: tracking log failed — the checkpoint above still stands." >&2

echo
echo "TRAIN_OK: $STEPS steps trained, checkpoint written, metrics recorded"
exit 0
