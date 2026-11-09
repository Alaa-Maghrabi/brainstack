#!/usr/bin/env bash
#
# Run the GR00T policy server (groot/serve_policy.py) on port 8604, loopback only.
#
#   scripts/groot_serve.sh --policy PATH [--port 8604] [--embodiment LIBERO_PANDA]
#                          [--name brainstack-groot-serve] [--detach]
#
# Loads the checkpoint ONCE and answers {images, state, instruction} -> action
# chunk over ZeroMQ REQ/REP (upstream Isaac-GR00T's PolicyServer; client in
# groot/policy_client.py, no torch needed). The container binds 0.0.0.0 inside
# its own network namespace and the port is published as 127.0.0.1:<port> on
# the host — nothing listens on a LAN address (ENVIRONMENT.md exposure policy;
# publish to the tailnet with `tailscale serve` if ever needed, never Funnel).
#
# --detach starts it in the background and prints the container name; stop with
# `docker stop <name>`. Without it the server runs in the foreground until ^C.
#
# GPU: llama-server holds ~26 GB of the 5090, so run this as a GPU job:
#   robolab-job start groot-serve --gpu --dir <repo> -- make groot.serve ARGS="--policy <ckpt>"
# One GPU job at a time on this board: do not start it while a train/eval runs.
#
# The gated backbone (manifest entry cosmos-reason2-2b) must already be on NFS;
# a missing one is a BLOCKED precondition (exit 2) that prints the manifest's
# request_url. Nothing here downloads anything.
#
# Exit codes: 0 the server ran (foreground) / was started (--detach) · 1 failed · 2 preconditions.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
BACKBONE="${GROOT_BACKBONE:-/models/cosmos-reason2-2b}"
POLICY="${GROOT_SERVE_POLICY:-}"
PORT="${GROOT_SERVE_PORT:-8604}"
EMBODIMENT="${GROOT_SERVE_EMBODIMENT:-LIBERO_PANDA}"
NAME="${GROOT_SERVE_NAME:-brainstack-groot-serve}"
DETACH=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy)     POLICY="${2:-}"; shift 2 ;;
        --port)       PORT="${2:-}"; shift 2 ;;
        --embodiment) EMBODIMENT="${2:-}"; shift 2 ;;
        --name)       NAME="${2:-}"; shift 2 ;;
        --detach)     DETACH=1; shift ;;
        -h|--help)    sed -n '2,26p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$POLICY" ]] || { echo "--policy <checkpoint dir> is required (a checkpoint-N dir written by make groot.train)" >&2; exit 2; }
[[ "$PORT" =~ ^[1-9][0-9]*$ && "$PORT" -le 65535 ]] || { echo "--port must be a TCP port (got '$PORT')" >&2; exit 2; }
[[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "--name must be a docker container name (got '$NAME')" >&2; exit 2; }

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
    echo "BLOCKED: cosmos-reason2-2b (GR00T's gated VLM backbone) is not at $host_backbone." >&2
    echo "  1. accept the licence at $request_url" >&2
    echo "  2. put HF_TOKEN=hf_... in .env (or ~/.config/robolab/hf-token)" >&2
    echo "  3. HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b" >&2
    echo "  request_url: $request_url" >&2
    exit 2
fi
host_policy="${POLICY/#\/models/$NAS_CHECKPOINTS/models}"
host_policy="${host_policy/#\/checkpoints/$NAS_CHECKPOINTS}"
[[ -f "$host_policy/config.json" ]] || { echo "policy $POLICY has no config.json ($host_policy)." >&2; exit 2; }

# The host port must be free: a second server would fail at publish time with a
# docker error that reads like a broken image. Check it before paying the load.
if ! python3 - "$PORT" <<'PY'
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError as exc:
    print(f"127.0.0.1:{sys.argv[1]} is already in use ({exc.strerror}) — another server? pick --port", file=sys.stderr)
    sys.exit(1)
finally:
    s.close()
PY
then exit 2; fi
if docker container inspect "$NAME" >/dev/null 2>&1; then
    echo "a container named $NAME already exists — 'docker stop $NAME' (and 'docker rm $NAME') first, or pass --name." >&2
    exit 2
fi

# Serving a 3B policy on CPU is not slow, it is useless: hard failure, as the eval.
if ! docker run --rm --gpus all "$IMAGE" true >/dev/null 2>&1; then
    echo "FAIL: a container on this host cannot get the GPU (--gpus all)." >&2
    echo "      Run 'make verify' to see the host GPU state." >&2
    exit 2
fi
echo "GPU: attaching (--gpus all)"

args=(run --platform linux/amd64 --gpus all --shm-size 16g --name "$NAME"
      -p "127.0.0.1:$PORT:8604"
      -v "$NAS_CHECKPOINTS:/checkpoints"
      -v "$NAS_CHECKPOINTS/models:/models:ro"
      -e HF_HOME=/checkpoints/hf
      -e HF_HUB_DISABLE_TELEMETRY=1
      -e HF_HUB_OFFLINE=1
      -e WANDB_MODE=disabled
      -e GROOT_BACKBONE="$BACKBONE"
      -e GROOT_BACKBONE_REQUEST_URL="$request_url")
serve_args=(--policy "$POLICY" --embodiment "$EMBODIMENT" --backbone "$BACKBONE"
            --host 0.0.0.0 --port 8604 --require-device cuda)

echo "policy:   $POLICY  (embodiment $EMBODIMENT)"
echo "listen:   tcp://127.0.0.1:$PORT on the host (container $NAME binds 0.0.0.0:8604 in its own namespace)"
echo "client:   python groot/policy_client.py --port $PORT info   (pyzmq + msgpack + msgpack-numpy + numpy)"
if [[ $DETACH -eq 1 ]]; then
    if ! docker "${args[@]}" -d "$IMAGE" python /opt/brainstack/serve_policy.py "${serve_args[@]}" >/dev/null; then
        echo "groot serve: FAILED to start container $NAME" >&2
        exit 1
    fi
    echo "started:  $NAME (detached) — logs: docker logs -f $NAME · stop: docker stop $NAME && docker rm $NAME"
    echo "SERVE_STARTED $NAME 127.0.0.1:$PORT"
    exit 0
fi
[[ -t 1 ]] && args+=(-t)
docker "${args[@]}" --rm "$IMAGE" python /opt/brainstack/serve_policy.py "${serve_args[@]}"
rc=$?
if [[ $rc -eq 2 ]]; then
    echo "groot serve: BLOCKED/precondition (exit 2) — see above." >&2
    exit 2
elif [[ $rc -ne 0 ]]; then
    echo "groot serve: exited $rc" >&2
    exit 1
fi
exit 0
