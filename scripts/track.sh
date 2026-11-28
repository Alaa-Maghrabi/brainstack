#!/usr/bin/env bash
#
# Run scripts/track.py inside the tracking image.
#
# The client needs `mlflow`, and installing it onto the host interpreter to log a
# metric would be a poor trade — the tracking image already has it. So the CLI
# runs in that image with the repo bind-mounted read-only. Nothing is installed
# on the host.
#
# --network host so the container resolves the tailnet name `nas` through the
# host's resolver (MagicDNS) and can also reach a locally-published service.
#
#   scripts/track.sh ping
#   scripts/track.sh milestones
#   scripts/track.sh log --run-name x --metric a=1

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${TRACKING_IMAGE:-brainstack-tracking:latest}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "$IMAGE not built — run 'make tracking.build' first." >&2
    exit 2
fi

args=(run --rm --network host
      -v "$repo_root:/repo:ro"
      -w /repo)
# Forward only a caller-set endpoint; otherwise track.py reads /repo/.env or
# probes its candidates (127.0.0.1 reaches the host under --network host).
[[ -n "${TRACKING_URI:-}" ]] && args+=(-e "TRACKING_URI=$TRACKING_URI")
# Artifact logging needs to read the checkpoint store (the NFS one unless the caller
# set NAS_CHECKPOINTS, as scripts/primitive.sh accepts); mount it when it exists.
ckpt_store="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}"
[[ -d "$ckpt_store" ]] && args+=(-v "$ckpt_store:/checkpoints:ro")
[[ -t 1 ]] && args+=(-t)

exec docker "${args[@]}" --entrypoint python "$IMAGE" /repo/scripts/track.py "$@"
