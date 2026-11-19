#!/usr/bin/env bash
#
# Host wrapper for the lint/format toolbox (docker/dev.Dockerfile, image brainstack-dev).
#
# The project has no venv: ruff and shellcheck run from a small pinned image with the
# repo bind-mounted, read-only for every command except `format`. No network, no GPU.
#
#   scripts/dev.sh build          build the image (also done on first use)
#   scripts/dev.sh lint           ruff check + formatter check + shellcheck + scripts/repo_lint.py
#   scripts/dev.sh format         ruff format, in place (ruff.toml decides which files)
#   scripts/dev.sh format-check   fail if `format` would change a file
#   scripts/dev.sh run <cmd...>   any command in the image, repo read-only
#
# Exit: 0 clean, 1 findings, 2 usage / docker unavailable.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root" || exit 2

IMAGE="${DEV_IMAGE:-brainstack-dev:latest}"

build() {
    # BRAINSTACK_BUILD_LABELS: the Makefile's OCI --label flags (space-free values,
    # word-split on purpose).
    # shellcheck disable=SC2086
    docker build --platform linux/amd64 ${BRAINSTACK_BUILD_LABELS:-} \
        -f docker/dev.Dockerfile -t "$IMAGE" docker/
}

need_image() {
    if ! command -v docker >/dev/null 2>&1; then
        echo "docker not found: the linters run in the $IMAGE image (README.md, Getting started)." >&2
        exit 2
    fi
    if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
        echo "building $IMAGE (one-off, ~70 MiB of tooling on python-slim)"
        buildlog="$(mktemp)"
        if ! build >"$buildlog" 2>&1; then
            tail -30 "$buildlog" >&2
            echo "build of $IMAGE failed — full log: $buildlog" >&2
            exit 2
        fi
        rm -f "$buildlog"
    fi
}

# in_image <ro|rw> <cmd...> — the calling uid, so `format` keeps the human's ownership.
in_image() {
    local mode="$1"; shift
    docker run --rm --platform linux/amd64 --network none \
        -u "$(id -u):$(id -g)" \
        -v "$repo_root:/repo:$mode" -w /repo \
        "$IMAGE" "$@"
}

# The tracked shell scripts (scratch/ is per-task working files, not project code).
shell_files() {
    if git rev-parse --git-dir >/dev/null 2>&1; then
        git ls-files '*.sh' | grep -v '^scratch/'
    else
        find . -name '*.sh' -not -path './scratch/*' -not -path './.git/*' | sed 's|^\./||'
    fi
}

step() { printf '\033[36m== %s\033[0m\n' "$*"; }

cmd="${1:-}"
[[ $# -gt 0 ]] && shift

case "$cmd" in
build)
    build
    ;;
lint)
    need_image
    rc=0
    step "ruff check (ruff.toml)"
    in_image ro ruff check . || rc=1
    step "ruff format --check (formatter ratchet, ruff.toml [format] exclude)"
    in_image ro ruff format --check . || rc=1
    step "shellcheck --severity=error"
    mapfile -t sh_files < <(shell_files)
    if (( ${#sh_files[@]} )); then
        if in_image ro shellcheck --severity=error "${sh_files[@]}"; then
            echo "${#sh_files[@]} shell scripts clean"
        else
            rc=1
        fi
    fi
    step "repo lint (bash -n, secrets hygiene, Makefile targets, ARCHITECTURE.md references)"
    python3 scripts/repo_lint.py || rc=1
    if (( rc )); then
        printf '\033[31mlint: FAILED\033[0m\n'
    else
        printf '\033[32mlint: all checks passed\033[0m\n'
    fi
    exit "$rc"
    ;;
format)
    need_image
    in_image rw ruff format .
    ;;
format-check)
    need_image
    in_image ro ruff format --check .
    ;;
run)
    need_image
    if [[ $# -eq 0 ]]; then
        echo "usage: scripts/dev.sh run <cmd...>" >&2
        exit 2
    fi
    in_image ro "$@"
    ;;
*)
    echo "usage: scripts/dev.sh {build|lint|format|format-check|run <cmd...>}" >&2
    exit 2
    ;;
esac
