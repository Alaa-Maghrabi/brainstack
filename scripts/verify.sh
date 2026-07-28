#!/usr/bin/env bash
#
# make verify — check that this checkout and this machine are in a sane state.
#
# Two halves:
#   * host  — repo layout, secrets, compose, NFS mounts, driver, Docker + the
#             NVIDIA Container Toolkit.
#   * image — everything that needs the GPU stack (torch/sm_120/matmul,
#             pyrealsense2, NFS r/w) runs *inside* the shared base image, because
#             what later phases actually run is the image, not the host.
#
# Anything genuinely broken is a FAIL and exits non-zero. Anything that is simply
# "not applicable here" (no NVIDIA hardware — i.e. not gpu-worker) is a warning.
# Nothing is ever a silent pass, and every external command has a timeout so a
# wedged driver reports instead of hanging.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

BASE_IMAGE="${BRAINSTACK_BASE_IMAGE:-brainstack-base:latest}"
EXPECT_CAMERAS="${BRAINSTACK_EXPECT_CAMERAS:-2}"
# ':'-separated check names gpu_verify.py should skip. Read here too, because the
# host half decides what to pass into the container based on it.
SKIP="${BRAINSTACK_SKIP:-}"
NFS_SERVER_EXPECT="${BRAINSTACK_NFS_SERVER:-nas.local}"
STACKS=(phase0-lerobot openvla worldmodels isaac groot tracking)
NFS_MOUNTS=(/mnt/nas/projects /mnt/nas/datasets /mnt/nas/checkpoints)

fails=0
warns=0

ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$*"; warns=$((warns + 1)); }
fail() { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; fails=$((fails + 1)); }
head_() { printf '\n\033[1m%s\033[0m\n' "$*"; }

echo "brainstack verify"

# --------------------------------------------------------------------------- #
head_ "repo layout"
# --------------------------------------------------------------------------- #
for f in AGENTS.md README.md ENVIRONMENT.md Makefile base/Dockerfile base/gpu_verify.py \
         models/manifest.yaml scripts/models_pull.py; do
    [[ -f "$f" ]] && ok "$f" || fail "$f missing"
done
for d in "${STACKS[@]}"; do
    [[ -f "$d/docker-compose.yml" ]] && ok "$d/docker-compose.yml" \
        || fail "$d/docker-compose.yml missing"
done

if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
    for d in "${STACKS[@]}"; do
        if (cd "$d" && docker compose config -q >/dev/null 2>&1); then
            ok "$d compose parses"
        else
            fail "$d/docker-compose.yml is not valid compose"
        fi
    done
else
    warn "docker compose unavailable — skipping compose validation"
fi

# --------------------------------------------------------------------------- #
head_ "secrets"
# --------------------------------------------------------------------------- #
if git -C . ls-files --error-unmatch .env >/dev/null 2>&1; then
    fail ".env is tracked by git — secrets must never be committed"
else
    ok ".env not tracked"
fi
[[ -f .env.example ]] && ok ".env.example present" || warn ".env.example missing"

# Scan what git actually tracks for real credential shapes. The .gitignore is the
# first line of defence; this is the one that catches a token pasted into a doc.
#   hf_<37+>       Hugging Face user token
#   nvapi-<many>   NGC API key
#   ghp_/github_pat_  GitHub
if git -C . rev-parse --git-dir >/dev/null 2>&1; then
    leak_re='(hf_[A-Za-z0-9]{34,}|nvapi-[A-Za-z0-9_-]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})'
    # -I skips binaries; the pathspec drops this script, which contains the patterns.
    if leaks="$(git -C . grep -InE "$leak_re" -- . ':!scripts/verify.sh' 2>/dev/null)"; then
        fail "a credential appears in tracked files:"
        sed 's/^/        /' <<<"$leaks" | head -5
    else
        ok "no HF / NGC / GitHub tokens in tracked files"
    fi
fi

# --------------------------------------------------------------------------- #
head_ "storage — NFS from $NFS_SERVER_EXPECT"
# --------------------------------------------------------------------------- #
# The host half only establishes *where* the mounts come from; the read/write
# round trip happens in the container, against these same paths.
nfs_paths=()
for m in "${NFS_MOUNTS[@]}"; do
    spec="$(awk -v m="$m" '$2 == m && $3 ~ /^nfs/ {print $1; exit}' /proc/mounts)"
    if [[ -z "$spec" ]]; then
        warn "$m not an NFS mount here (expected on gpu-worker only)"
        continue
    fi
    if [[ "$spec" == "$NFS_SERVER_EXPECT":* ]]; then
        ok "$m <- $spec"
    else
        fail "$m is served by $spec, not $NFS_SERVER_EXPECT"
    fi
    # Prefer this project's own subpath; fall back to the mount root so the r/w
    # check still runs (and still proves the mount) before `make nas.dirs`.
    sub="$m/${m##*/}"
    case "$m" in
        /mnt/nas/projects) sub="$m/code/brainstack" ;;
        *)                 sub="$m/brainstack" ;;
    esac
    if [[ -d "$sub" ]]; then
        nfs_paths+=("$sub")
    else
        warn "$sub not created yet — run 'make nas.dirs'; using $m for the r/w check"
        nfs_paths+=("$m")
    fi
done

# --------------------------------------------------------------------------- #
head_ "docker + NVIDIA Container Toolkit"
# --------------------------------------------------------------------------- #
have_gpu_hw=0
[[ -e /proc/driver/nvidia/version ]] && have_gpu_hw=1

gpu_gate() {  # FAIL on a machine that has NVIDIA hardware, warn on one that doesn't
    if (( have_gpu_hw )); then fail "$@"; else warn "$@ (no NVIDIA hardware here)"; fi
}

have_docker=0
if command -v docker >/dev/null 2>&1; then
    if server="$(timeout 30 docker version --format '{{.Server.Version}}' 2>&1)"; then
        ok "docker engine $server"
        have_docker=1
    else
        fail "docker is installed but the daemon is unreachable: $server"
    fi
else
    fail "docker not installed"
fi

if (( have_docker )); then
    if timeout 30 docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
        ok "nvidia container runtime registered with dockerd"
    else
        gpu_gate "dockerd has no 'nvidia' runtime — install nvidia-container-toolkit and run 'sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker'"
    fi
    if command -v nvidia-ctk >/dev/null 2>&1; then
        ok "nvidia-ctk $(nvidia-ctk --version 2>/dev/null | awk '/version/ {print $NF; exit}')"
    else
        gpu_gate "nvidia-ctk not on PATH — the NVIDIA Container Toolkit is not installed"
    fi
    # The toolkit's own view of the driver. This goes wrong before any container
    # does, so checking it here turns an opaque runc error into a real diagnosis.
    if command -v nvidia-container-cli >/dev/null 2>&1; then
        if cli_out="$(timeout 60 nvidia-container-cli -k info 2>&1)"; then
            ok "nvidia-container-cli can talk to the driver"
        else
            gpu_gate "nvidia-container-cli cannot initialise: ${cli_out##*$'\n'}"
        fi
    fi
fi

# --------------------------------------------------------------------------- #
head_ "host driver"
# --------------------------------------------------------------------------- #
# Checked on the host as well as in the container: a host/container mismatch is
# exactly the failure mode this section exists to name.
if (( have_gpu_hw )); then
    raw="$(cat /proc/driver/nvidia/version 2>/dev/null)"
    printf '        %s\n' "$raw"
    loaded="$(cat /sys/module/nvidia/version 2>/dev/null)"

    if [[ -n "$loaded" && "${loaded%%.*}" -ge 570 ]]; then
        ok "loaded kernel module $loaded (>= 570)"
    else
        fail "loaded kernel module '${loaded:-unknown}' is below the 570 floor for sm_120"
    fi
    if grep -q "Open Kernel Module" <<<"$raw"; then
        ok "open kernel module"
    else
        fail "proprietary kernel module — Blackwell needs nvidia-driver-<ver>-open"
    fi

    # The userspace libraries must match the loaded module, or every CUDA
    # process (host and container alike) dies with "version mismatch".
    userspace="$(basename "$(readlink -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 2>/dev/null)" \
                 2>/dev/null | sed 's/^libnvidia-ml\.so\.//')"
    if [[ -n "$userspace" && -n "$loaded" && "$userspace" != "$loaded" ]]; then
        fail "driver/library version mismatch: kernel module $loaded vs userspace $userspace. \
The driver packages were upgraded while the old module is still loaded — reboot gpu-worker \
(or reload the nvidia modules) before any CUDA work, host or container."
        [[ -e /var/run/reboot-required ]] && printf '        %s\n' \
            "/var/run/reboot-required is present ($(stat -c %y /var/run/reboot-required 2>/dev/null))"
    elif [[ -n "$userspace" ]]; then
        ok "userspace libnvidia-ml $userspace matches the loaded module"
    else
        warn "could not resolve the userspace libnvidia-ml version"
    fi
else
    warn "no NVIDIA driver on this host — expected on the NAS, a problem on gpu-worker"
fi

# --------------------------------------------------------------------------- #
head_ "base image"
# --------------------------------------------------------------------------- #
run_container=0
if (( have_docker )); then
    if ! timeout 60 docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
        echo "        $BASE_IMAGE not present — building it (cached layers make this fast)"
        if timeout 3600 docker build --platform linux/amd64 -t "$BASE_IMAGE" base/ ; then
            ok "built $BASE_IMAGE"
        else
            fail "docker build of $BASE_IMAGE failed — run 'make base.build' to see why"
        fi
    fi
    if timeout 60 docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
        ok "$BASE_IMAGE present ($(docker image inspect -f '{{.Id}}' "$BASE_IMAGE" \
             2>/dev/null | cut -c1-19))"
        base_from="$(docker image inspect -f '{{index .Config.Labels "brainstack.base"}}' \
                     "$BASE_IMAGE" 2>/dev/null)"
        [[ -n "$base_from" && "$base_from" != "<no value>" ]] && ok "built FROM $base_from"
        run_container=1
    fi
fi

# --------------------------------------------------------------------------- #
head_ "gpu passthrough (docker run --gpus all)"
# --------------------------------------------------------------------------- #
# Its own section because "can a container see the GPU at all" fails for reasons
# that have nothing to do with the checks inside it — and a runc mount error must
# not be reported as "torch failed".
passthrough=0
if (( ! run_container )); then
    gpu_gate "no base image to test passthrough with"
elif (( ! have_gpu_hw )); then
    warn "skipping — no NVIDIA hardware on this host"
else
    if smoke="$(timeout 180 docker run --rm --platform linux/amd64 --gpus all \
                --network none "$BASE_IMAGE" nvidia-smi -L 2>&1)"; then
        ok "docker run --gpus all $BASE_IMAGE nvidia-smi"
        printf '        %s\n' "$smoke"
        passthrough=1
    else
        printf '        %s\n' "$smoke"
        case "$smoke" in
            *"nvidia-persistenced/socket"*|*"driver/library version mismatch"*)
                fail "the container could not be started with --gpus all: the NVIDIA \
Container Toolkit cannot initialise because the loaded kernel module and the installed \
driver packages are different builds. Reboot gpu-worker, then re-run 'make verify'." ;;
            *"OCI runtime create"*|*"failed to create task"*)
                fail "the container could not be started with --gpus all — the nvidia \
runtime hook failed (see the block above). This is a host problem, not an image problem." ;;
            *"could not select device driver"*)
                fail "dockerd cannot resolve --gpus all — the nvidia runtime is not wired \
in. Run 'sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker'." ;;
            *)
                fail "docker run --gpus all failed (see the block above)" ;;
        esac
    fi
fi

# --------------------------------------------------------------------------- #
head_ "gpu stack (inside $BASE_IMAGE)"
# --------------------------------------------------------------------------- #
if (( ! run_container )); then
    gpu_gate "cannot run the in-image checks — no base image"
elif (( ! have_gpu_hw )); then
    warn "skipping the in-image GPU checks — no NVIDIA hardware on this host"
elif (( ! passthrough )); then
    fail "not running the in-image checks — the GPU cannot be attached to a container \
(see above). Fix that first; these checks would all fail for the same single reason."
else
    args=(run --rm --platform linux/amd64 --gpus all --network none)

    # USB + V4L2 access so pyrealsense2 can enumerate the cameras. Narrower than
    # the --privileged recipe librealsense's docs suggest: only the usb (189) and
    # video4linux (81) device classes.
    #
    # Only wired up when the camera check is actually going to run. RoboLab's
    # worker lanes reach docker through ~/RoboLab/bin/robolab-docker, which
    # refuses --device-cgroup-rule and any -v outside its allowed roots, so an
    # unconditional request makes `docker run` exit 77 before a single GPU check
    # executes — the whole in-image half then fails for a reason that has nothing
    # to do with the GPU. `BRAINSTACK_SKIP=pyrealsense2 make verify` is the
    # agent-runnable form; it verifies everything except the cameras.
    if [[ ":$SKIP:" == *":pyrealsense2:"* ]]; then
        warn "pyrealsense2 is skipped — not requesting USB/V4L2 passthrough, so the \
cameras are NOT verified by this run"
    else
        if [[ -d /dev/bus/usb ]]; then
            args+=(-v /dev/bus/usb:/dev/bus/usb --device-cgroup-rule 'c 189:* rmw')
        else
            warn "/dev/bus/usb missing — the container cannot see USB devices"
        fi
        shopt -s nullglob
        for vid in /dev/video*; do args+=(--device "$vid"); done
        shopt -u nullglob
        args+=(--device-cgroup-rule 'c 81:* rmw')
        [[ -d /run/udev ]] && args+=(-v /run/udev:/run/udev:ro)
    fi

    # NFS: bind the same paths the host half resolved, and tell the container
    # which server they came from.
    in_paths=()
    for p in "${nfs_paths[@]}"; do
        args+=(-v "$p:$p")
        in_paths+=("$p")
    done

    args+=(-e "BRAINSTACK_EXPECT_CAMERAS=$EXPECT_CAMERAS")
    args+=(-e "BRAINSTACK_NFS_SERVER=$NFS_SERVER_EXPECT")
    args+=(-e "BRAINSTACK_NFS_PATHS=$(IFS=:; echo "${in_paths[*]}")")
    [[ -n "$SKIP" ]] && args+=(-e "BRAINSTACK_SKIP=$SKIP")

    if timeout 900 docker "${args[@]}" "$BASE_IMAGE" \
            python /opt/brainstack/gpu_verify.py 2>&1 | sed 's/^/    /'; then
        ok "in-image GPU checks passed"
    else
        rc=${PIPESTATUS[0]}
        if (( rc == 124 )); then
            fail "the in-image GPU checks timed out after 900s"
        else
            fail "the in-image GPU checks reported failures (exit $rc) — see the block above"
        fi
    fi
fi

# --------------------------------------------------------------------------- #
echo
if (( fails > 0 )); then
    printf '\033[31mverify: %d failed, %d warnings\033[0m\n' "$fails" "$warns"
    exit 1
fi
printf '\033[32mverify: passed (%d warnings)\033[0m\n' "$warns"
