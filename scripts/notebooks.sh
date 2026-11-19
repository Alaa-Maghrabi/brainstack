#!/usr/bin/env bash
#
# Host wrapper for the notebook stack (notebooks/, docker/notebooks.Dockerfile; objective
# t_507b2ec6, W8). JupyterLab listens on 127.0.0.1:8605 and NOWHERE else: there is no bind
# option. Laptop access is an SSH tunnel:  ssh -N -L 8605:127.0.0.1:8605 gpu-worker
# Never Tailscale Funnel/Serve, never a LAN bind.
#
#   scripts/notebooks.sh build              brainstack-notebooks FROM brainstack-isaaclab
#   scripts/notebooks.sh up                 start JupyterLab detached, wait for /login, print the URL
#   scripts/notebooks.sh down               stop it
#   scripts/notebooks.sh status             container state + does 127.0.0.1:8605/login answer
#   scripts/notebooks.sh url                the URL with the token
#   scripts/notebooks.sh test [NB...]       host: _common unit tests + strip check; container
#                                           (no network, no GPU, no NAS, repo read-only): the same
#                                           unit tests + every notebooks/*.ipynb through nbclient, FAST
#   scripts/notebooks.sh run NB [--no-archive]
#                                           execute ONE notebook, copy the executed file to
#                                           $NAS_CHECKPOINTS/notebooks/<date>/; NB_FULL=1 = FULL mode
#                                           with the GPU attached (start it through robolab-job --gpu)
#
# The token is read from $NOTEBOOKS_TOKEN_FILE (default ~/.config/brainstack/notebooks.token,
# mode 600), generated on first `up`. It reaches the container as an environment variable,
# never as an argument, and is never written into the repo.
# The container runs as the calling uid so files saved from JupyterLab stay yours. The repo is
# mounted at /repo; NAS datasets at /data (read-only) and checkpoints at /checkpoints.
#
# Exit codes: 0 ok · 1 failed · 2 preconditions / usage.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${NOTEBOOKS_IMAGE:-brainstack-notebooks:latest}"
BASE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
NAS_DATASETS="${NAS_DATASETS:-/mnt/nas/datasets/brainstack}"
NAS_CHECKPOINTS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
TOKEN_FILE="${NOTEBOOKS_TOKEN_FILE:-$HOME/.config/brainstack/notebooks.token}"
HOST=127.0.0.1          # fixed on purpose: not configurable
PORT=8605               # ENVIRONMENT.md, the 86xx block
NAME=brainstack-notebooks
URL="http://$HOST:$PORT"

usage() { sed -n '2,27p' "$0"; }

need_image() {
    if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
        echo "$IMAGE not built — run 'make notebooks.build' first." >&2
        exit 2
    fi
}

read_token() {
    if [[ ! -s "$TOKEN_FILE" ]]; then
        mkdir -p "$(dirname "$TOKEN_FILE")" || exit 2
        umask 077
        python3 -c "import secrets; print(secrets.token_urlsafe(32))" > "$TOKEN_FILE" || exit 2
        echo "generated a new token in $TOKEN_FILE"
    fi
    JUPYTER_TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
    if [[ ${#JUPYTER_TOKEN} -lt 16 ]]; then
        echo "$TOKEN_FILE holds a token shorter than 16 characters; delete it to regenerate." >&2
        exit 2
    fi
    export JUPYTER_TOKEN
}

running() { [[ -n "$(docker ps -q --filter "name=^${NAME}$" 2>/dev/null)" ]]; }
answers() { [[ "$(curl -s -o /dev/null -m 5 -w '%{http_code}' "$URL/login" 2>/dev/null)" == 200 ]]; }

# Args shared by every container: the calling uid:gid (files saved into /repo stay yours),
# plus the image's isaac-sim group (gid 1234) as a supplementary group, because /isaac-sim
# is mode 750 isaac-sim:isaac-sim and Kit's python lives there.
common=(--platform linux/amd64 --user "$(id -u):$(id -g)" --group-add 1234
        -e BRAINSTACK_REPO=/repo -w /repo)

nas_mounts=()
add_nas_mounts() {
    [[ -d "$NAS_DATASETS" ]] && nas_mounts+=(-v "$NAS_DATASETS:/data:ro")
    [[ -d "$NAS_CHECKPOINTS" ]] && nas_mounts+=(-v "$NAS_CHECKPOINTS:/checkpoints")
    return 0
}

mode="${1:-}"
[[ $# -gt 0 ]] && shift
case "$mode" in
build)
    if ! docker image inspect "$BASE" >/dev/null 2>&1; then
        echo "$BASE not built — run 'make isaaclab.build' first." >&2
        exit 2
    fi
    # BRAINSTACK_BUILD_LABELS: the Makefile's OCI --label flags (space-free values,
    # word-split on purpose).
    # shellcheck disable=SC2086
    exec docker build --platform linux/amd64 ${BRAINSTACK_BUILD_LABELS:-} \
        --build-arg "ISAACLAB_IMAGE=$BASE" \
        -f docker/notebooks.Dockerfile -t "$IMAGE" docker/
    ;;

up)
    need_image
    read_token
    if running; then
        echo "JupyterLab is already running ($NAME)."
    else
        if ss -ltn 2>/dev/null | grep -q "[:.]${PORT}[[:space:]]"; then
            echo "port $PORT is already in use by something else (ss -ltnp | grep $PORT)." >&2
            exit 2
        fi
        docker rm -f "$NAME" >/dev/null 2>&1
        add_nas_mounts
        # --network host so the kernel reaches MLflow on 127.0.0.1:8610; the server itself
        # binds the loopback address only (--ServerApp.ip), so nothing is published.
        docker run -d --name "$NAME" "${common[@]}" --network host \
            -e JUPYTER_TOKEN -e "TRACKING_URI=${TRACKING_URI:-http://127.0.0.1:8610}" \
            ${NB_FULL:+-e "NB_FULL=$NB_FULL"} \
            -v "$repo_root:/repo" "${nas_mounts[@]}" \
            "$IMAGE" -m jupyterlab --no-browser \
            "--ServerApp.ip=$HOST" "--ServerApp.port=$PORT" --ServerApp.port_retries=0 \
            --ServerApp.root_dir=/repo --ServerApp.allow_remote_access=False \
            --ServerApp.open_browser=False >/dev/null || { echo "docker run failed" >&2; exit 1; }
        for _ in $(seq 1 60); do
            answers && break
            running || break
            sleep 1
        done
    fi
    if ! answers; then
        echo "JupyterLab did not answer on $URL/login:" >&2
        docker logs --tail 30 "$NAME" >&2
        exit 1
    fi
    # Belt and braces: the listener must be the loopback address.
    listen="$(ss -ltn 2>/dev/null | grep "[:.]${PORT}[[:space:]]" | awk '{print $4}' | tr '\n' ' ')"
    for addr in $listen; do
        if [[ "$addr" != "$HOST:$PORT" ]]; then
            echo "FATAL: port $PORT is listening on $addr, not only $HOST — stopping." >&2
            docker rm -f "$NAME" >/dev/null 2>&1
            exit 1
        fi
    done
    echo "JupyterLab is up: $URL/lab   (listening on: ${listen:-$HOST:$PORT})"
    echo "  on this machine:  $URL/lab?token=<token>     token: cat $TOKEN_FILE   (or: make notebooks.url)"
    echo "  from the laptop:  ssh -N -L $PORT:$HOST:$PORT gpu-worker   then open http://localhost:$PORT/lab"
    echo "  stop:             make notebooks.stop"
    ;;

down)
    if docker rm -f "$NAME" >/dev/null 2>&1; then echo "stopped $NAME"; else echo "$NAME was not running"; fi
    ;;

status)
    if running; then echo "container: $NAME running"; else echo "container: $NAME not running"; fi
    if answers; then echo "http:      $URL/login answers 200"; else echo "http:      $URL/login does not answer"; exit 1; fi
    ;;

url)
    read_token
    echo "$URL/lab?token=$JUPYTER_TOKEN"
    ;;

test)
    rc=0
    echo "== host: notebooks/test_common_offline.py"
    python3 notebooks/test_common_offline.py || rc=1
    echo "== host: strip check (notebooks/nbstrip.py --check)"
    python3 notebooks/nbstrip.py --check notebooks || rc=1
    need_image
    nbs=()
    for nb in "$@"; do nbs+=("/repo/$nb"); done
    echo "== $IMAGE: notebooks/test_common_offline.py"
    docker run --rm "${common[@]}" --network none -v "$repo_root:/repo:ro" \
        "$IMAGE" /repo/notebooks/test_common_offline.py || rc=1
    echo "== $IMAGE: every notebook through nbclient, FAST (NB_FULL unset), no network, no GPU"
    docker run --rm "${common[@]}" --network none -v "$repo_root:/repo:ro" \
        "$IMAGE" /repo/notebooks/run_notebooks.py "${nbs[@]}" || rc=1
    if [[ $rc -eq 0 ]]; then echo "notebooks.test: OK"; else echo "notebooks.test: FAILED" >&2; fi
    exit $rc
    ;;

run)
    nb="${1:-}"
    [[ $# -gt 0 ]] && shift
    if [[ -z "$nb" || ! -f "$nb" || "$nb" != notebooks/*.ipynb ]]; then
        echo "usage: make notebooks.run NB=notebooks/<name>.ipynb [NB_FULL=1] (got '$nb')" >&2
        exit 2
    fi
    archive=(--archive)
    [[ "${1:-}" == --no-archive ]] && archive=()
    need_image
    add_nas_mounts
    if [[ ${#archive[@]} -gt 0 && ! -d "$NAS_CHECKPOINTS" ]]; then
        echo "$NAS_CHECKPOINTS missing (NFS not mounted?) — the executed notebook cannot be archived." >&2
        exit 2
    fi
    gpu=()
    if [[ "${NB_FULL:-}" == 1 ]]; then
        gpu=(--gpus all -e NB_FULL=1)
        echo "FULL mode with the GPU attached: this must be the lab's one GPU job (robolab-job start <name> --gpu ...)."
    fi
    out="outputs/notebooks-executed"   # gitignored
    mkdir -p "$out"
    docker run --rm "${common[@]}" --network host "${gpu[@]}" \
        -e "TRACKING_URI=${TRACKING_URI:-http://127.0.0.1:8610}" \
        -v "$repo_root:/repo" "${nas_mounts[@]}" \
        "$IMAGE" /repo/notebooks/run_notebooks.py --out "/repo/$out" "${archive[@]}" "/repo/$nb"
    ;;

-h|--help) usage ;;
*) echo "usage: scripts/notebooks.sh build|up|down|status|url|test|run (got '${mode}')" >&2; exit 2 ;;
esac
