#!/usr/bin/env bash
#
# make verify — check that this checkout and this machine are in a sane state.
#
# Exits non-zero only on things that are genuinely broken. Anything that is simply
# "not set up yet" (no torch environment, no NFS subpaths) is reported as a warning,
# because during phase 0 that is the expected state.

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

fails=0
warns=0

ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$*"; warns=$((warns + 1)); }
fail() { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; fails=$((fails + 1)); }

echo "brainstack verify"
echo

echo "repo layout"
for f in AGENTS.md README.md ENVIRONMENT.md Makefile; do
    [[ -f "$f" ]] && ok "$f" || fail "$f missing"
done
for d in phase0-lerobot worldmodels isaac groot tracking; do
    if [[ -f "$d/docker-compose.yml" ]]; then
        ok "$d/docker-compose.yml"
    else
        fail "$d/docker-compose.yml missing"
    fi
done

if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
    for d in phase0-lerobot worldmodels isaac groot tracking; do
        if (cd "$d" && docker compose config -q >/dev/null 2>&1); then
            ok "$d compose parses"
        else
            fail "$d/docker-compose.yml is not valid compose"
        fi
    done
else
    warn "docker compose unavailable — skipping compose validation"
fi

echo
echo "secrets"
if git -C . ls-files --error-unmatch .env >/dev/null 2>&1; then
    fail ".env is tracked by git — secrets must never be committed"
else
    ok ".env not tracked"
fi
[[ -f .env.example ]] && ok ".env.example present" || warn ".env.example missing"

echo
echo "storage (NFS from nas.local — see ENVIRONMENT.md)"
for m in /mnt/nas/projects /mnt/nas/datasets /mnt/nas/checkpoints; do
    if mountpoint -q "$m" 2>/dev/null || grep -q " $m nfs" /proc/mounts 2>/dev/null; then
        ok "$m mounted"
    else
        warn "$m not mounted (expected on gpu-worker only)"
    fi
done
for d in /mnt/nas/projects/code/brainstack /mnt/nas/datasets/brainstack /mnt/nas/checkpoints/brainstack; do
    [[ -d "$d" ]] && ok "$d" || warn "$d not created yet — run 'make nas.dirs'"
done

echo
echo "gpu / Blackwell constraints"
if [[ -r /proc/driver/nvidia/version ]]; then
    driver="$(sed -n 's/.*NVRM version:.*Module *for *[^ ]* *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)"
    if [[ -n "$driver" ]]; then
        major="${driver%%.*}"
        if (( major >= 570 )); then
            ok "nvidia driver $driver (>= 570 required for sm_120)"
        else
            fail "nvidia driver $driver is below the 570 floor for Blackwell"
        fi
    else
        warn "could not parse the driver version out of /proc/driver/nvidia/version"
    fi

    model="$(sed -n 's/^Model:[[:space:]]*//p' /proc/driver/nvidia/gpus/*/information 2>/dev/null | head -1)"
    [[ -n "$model" ]] && ok "gpu: $model" || warn "could not read the GPU model"
else
    warn "no nvidia driver here — expected on the NAS, a problem on gpu-worker"
fi

if python3 -c 'import torch' >/dev/null 2>&1; then
    read -r tv cv archs < <(python3 -c "
import torch
print(torch.__version__, torch.version.cuda, ','.join(torch.cuda.get_arch_list()))
" 2>/dev/null)
    if [[ "$archs" == *sm_120* ]]; then
        ok "torch $tv (cuda $cv) carries sm_120"
    else
        fail "torch $tv (cuda $cv) has no sm_120 — reinstall from the cu128 index"
    fi
else
    warn "no torch in this environment yet — phase 1 creates one (see AGENTS.md)"
fi

echo
if (( fails > 0 )); then
    echo "verify: $fails failed, $warns warnings"
    exit 1
fi
echo "verify: passed ($warns warnings)"
