#!/usr/bin/env bash
#
# Host wrapper for scripts/models_pull.py.
#
# Runs the puller in the small tool image from models/Dockerfile so the host
# needs no Python packages, and so every machine in the lab pulls with the same
# huggingface_hub. Secrets come from .env as environment variables — they are
# never baked into the image and never written to disk inside it.
#
# Falls back to the host interpreter if Docker is unavailable but the deps
# happen to be importable, so this still works on a box without Docker.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="${MODELS_IMAGE:-brainstack-models:latest}"

# --- secrets ---------------------------------------------------------------- #
# .env is git-ignored (see .gitignore). Only the keys we actually need are
# forwarded, so an unrelated secret in .env never reaches the container.
if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi
: "${HF_TOKEN:=}"
: "${NGC_API_KEY:=}"

# Fall back to the shared lab credential store, same convention as the rest of
# the lab: a file per secret, never committed.
for pair in "HF_TOKEN:hf-token" "NGC_API_KEY:ngc-api-key"; do
    var="${pair%%:*}"; file="$HOME/.config/robolab/${pair##*:}"
    if [[ -z "${!var}" && -r "$file" ]]; then
        printf -v "$var" '%s' "$(<"$file")"
        export "${var?}"
    fi
done
export HF_TOKEN NGC_API_KEY

# --- destination ------------------------------------------------------------ #
# Read the store root out of the manifest so there is exactly one place that
# decides where weights live.
root="${MODELS_ROOT:-$(awk '/^root:/ {print $2; exit}' models/manifest.yaml)}"
if [[ -z "$root" ]]; then
    echo "could not read 'root:' from models/manifest.yaml" >&2
    exit 2
fi

# --list and --help are pure manifest reads: don't demand the store for them.
needs_store=1
for a in "$@"; do
    case "$a" in --list|--help|-h) needs_store=0 ;; esac
done

if (( needs_store )); then
    mount_point="$(df -P "$root" 2>/dev/null | awk 'NR==2 {print $6}')"
    if [[ -z "$mount_point" ]]; then
        # The leaf may not exist yet; check its nearest existing ancestor.
        probe="$root"
        while [[ ! -e "$probe" && "$probe" != "/" ]]; do probe="$(dirname "$probe")"; done
        mount_point="$(df -P "$probe" 2>/dev/null | awk 'NR==2 {print $6}')"
    fi
    if ! grep -q " ${mount_point} nfs" /proc/mounts 2>/dev/null; then
        echo "WARNING: $root is not on an NFS mount (resolved to '${mount_point:-?}')." >&2
        echo "         Weights belong on the NAS, not local disk — see ENVIRONMENT.md." >&2
        echo "         Set MODELS_ROOT deliberately if that is really what you want." >&2
        [[ -n "${MODELS_ALLOW_LOCAL:-}" ]] || exit 2
    fi
    mkdir -p "$root" || exit 2
fi

# --- run -------------------------------------------------------------------- #
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
        echo "building $IMAGE (one-off, ~200 MiB)"
        # Quiet on success, but keep the whole log for a failure — a silent
        # build error here would look like a broken puller.
        buildlog="$(mktemp)"
        if ! docker build --platform linux/amd64 -t "$IMAGE" models/ \
                >"$buildlog" 2>&1; then
            echo "failed to build $IMAGE:" >&2
            cat "$buildlog" >&2
            rm -f "$buildlog"
            exit 2
        fi
        rm -f "$buildlog"
    fi
    args=(run --rm --platform linux/amd64
          -v "$repo_root:/repo:ro"
          -e HF_TOKEN -e NGC_API_KEY -e HF_HUB_DISABLE_XET
          -e "MODELS_ROOT=$root"
          -e "HOME=/tmp"
          -u "$(id -u):$(id -g)")
    (( needs_store )) && args+=(-v "$root:$root")
    [[ -t 1 ]] && args+=(-t)
    exec docker "${args[@]}" "$IMAGE" "$@"
fi

echo "docker unavailable — falling back to the host interpreter" >&2
if ! python3 -c 'import huggingface_hub, yaml' 2>/dev/null; then
    echo "the host is missing huggingface_hub / PyYAML, and Docker is not usable." >&2
    echo "Install Docker, or: pip install 'huggingface_hub==1.24.0' PyYAML" >&2
    exit 2
fi
MODELS_ROOT="$root" exec python3 scripts/models_pull.py "$@"
