# brainstack — phase0-lerobot: LeRobot + SmolVLA + LIBERO.
#
# Built FROM the shared Blackwell base so torch/CUDA/sm_120 are inherited rather
# than re-pinned here. See base/README.md for why the base is what it is.
ARG BASE_IMAGE=brainstack-base:latest
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ARG LEROBOT_VERSION=0.4.4

LABEL org.opencontainers.image.title="brainstack-lerobot" \
      org.opencontainers.image.description="LeRobot + SmolVLA + LIBERO on the Blackwell base" \
      brainstack.base="${BASE_IMAGE}" \
      brainstack.lerobot_version="${LEROBOT_VERSION}"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MUJOCO_GL=egl \
    HF_HUB_DISABLE_TELEMETRY=1

# LIBERO pulls robosuite/robomimic, which want MuJoCo's EGL/OSMesa offscreen
# renderers and patchelf. ffmpeg is LeRobot's video decode path.
#
# The mesa *-dev headers are for robosuite/MuJoCo offscreen rendering (MUJOCO_GL
# =egl) and for building `egl_probe`, which robosuite 1.4.0 depends on and whose
# setup.py shells out to `cmake .. && make`.
#
# cmake itself is NOT installed here: the base image is conda-based and already
# has cmake 4.0.3 on PATH ahead of /usr/bin, so an apt cmake would be silently
# shadowed.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ffmpeg \
        libegl1 \
        libegl1-mesa-dev \
        libgl1-mesa-dev \
        libgl1-mesa-dri \
        libgles2-mesa-dev \
        libglew2.2 \
        libosmesa6 \
        libosmesa6-dev \
        patchelf \
    && rm -rf /var/lib/apt/lists/*

COPY constraints.txt requirements.txt /tmp/
# CMAKE_POLICY_VERSION_MINIMUM is load-bearing. `egl_probe` (via robosuite 1.4.0)
# ships a CMakeLists declaring `cmake_minimum_required(VERSION 2.8.12)`, and the
# base image's cmake 4.0.3 removed compatibility with <3.5 — so the wheel build
# dies with "Compatibility with CMake < 3.5 has been removed" and takes the whole
# install down with it. 3.5 is the escape hatch CMake itself suggests.
# (hf-libero's own `hf-egl-probe` fork is patched and builds fine; the unpatched
# original still arrives through robosuite, so both are in the graph.)
RUN CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt \
    && rm /tmp/constraints.txt /tmp/requirements.txt

# The whole point of the constraints file: fail the BUILD if anything in the
# dependency graph swapped torch for a wheel without sm_120. A silent swap here
# would only surface as "no kernel image is available" during a training run.
RUN python - <<'PY'
import torch, torchvision, sys
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
assert torch.__version__ == "2.8.0+cu128", f"torch was replaced: {torch.__version__}"
assert torchvision.__version__ == "0.23.0+cu128", f"torchvision was replaced: {torchvision.__version__}"
import subprocess, re
lib = torch.__file__.rsplit("/", 1)[0] + "/lib/libtorch_cuda.so"
out = subprocess.run(["cuobjdump", "--list-elf", lib], capture_output=True, text=True).stdout
assert "sm_120" in set(re.findall(r"sm_\d+", out)), "libtorch_cuda.so lost its sm_120 cubins"
print("ok: torch is still the cu128/sm_120 build")
PY

# LIBERO refuses to be imported unattended: with no config.yaml, `import
# libero.libero` PROMPTS on stdin ("Do you want to specify a custom path for the
# dataset folder? (Y/N)") and dies with EOFError in a container. That would turn
# every later fine-tune/eval into a hang, so the config is written at build time.
#
# LIBERO_CONFIG_PATH is a fixed image path rather than ~/.libero so it works
# whatever user the container runs as.
#
# Only `datasets` is redirected — to NFS. bddl_files/init_states/assets ship
# inside the package and stay there.
#
# Note this key is LIBERO's own raw-hdf5 benchmark data, which is NOT the same
# thing as `lerobot/libero` (the LeRobot-format conversion that `make models.pull
# NAME=libero` lands at /models/libero and that LeRobot training consumes).
# `datasets` and `assets` point at NFS. LIBERO ships no `assets/` directory and
# would otherwise download ~400 MiB of meshes to ~/.cache/libero on first use —
# a throwaway layer in a container, so it would re-download every single run.
# `make models.pull NAME=libero-assets` puts them on the NAS instead.
ENV LIBERO_CONFIG_PATH=/opt/libero-config \
    LIBERO_DATASETS=/data/libero/datasets \
    LIBERO_ASSETS=/models/libero-assets

# ...except that config.yaml's `assets` key does NOT reach the loader. LIBERO's
# `get_assets_path()` (libero/libero/__init__.py) never opens the config: it
# returns `<package>/libero/assets` if that path exists and otherwise calls
# `download_assets_from_huggingface()`. So the run below, before this shim, said
#
#   Local assets not found. Downloading from HuggingFace Hub...
#   Assets downloaded successfully to /root/.cache/libero/assets
#
# — 586 files into a throwaway container layer, on every single eval, exactly the
# behaviour the NFS pull was meant to prevent.
#
# The only hook that function offers is the path it probes, so point it at the
# NFS mount. The link dangles at build time (the mount arrives at run time), which
# is why the guard is lexists: os.path.exists follows the link and would be False.
RUN python - <<'PY'
import os
import libero

link = os.path.join(os.path.dirname(libero.__file__), "libero", "assets")
assert not os.path.lexists(link), (
    f"{link} already exists — LIBERO now ships its own assets, so this shim is "
    "obsolete and would shadow them")
os.symlink(os.environ["LIBERO_ASSETS"], link)
assert os.path.islink(link)
print("libero assets ->", os.readlink(link))
PY

RUN mkdir -p "$LIBERO_CONFIG_PATH" && python - <<'PY'
import os, yaml
# Deliberately NOT `from libero.libero import get_default_path_dict`: importing
# that subpackage is exactly what triggers the prompt we are here to prevent.
# The outer `libero` package imports cleanly, so locate the root through it and
# mirror get_default_path_dict()'s layout by hand.
import libero
root = os.path.join(os.path.dirname(libero.__file__), "libero")
cfg = {
    "benchmark_root": root,
    "bddl_files": os.path.join(root, "bddl_files"),
    "init_states": os.path.join(root, "init_files"),
    "datasets": os.environ["LIBERO_DATASETS"],
    "assets": os.environ["LIBERO_ASSETS"],
}
# Only the two that ship inside the wheel are asserted; datasets and assets are
# NFS mounts that do not exist at build time.
missing = [k for k in ("benchmark_root", "bddl_files", "init_states")
           if not os.path.isdir(cfg[k])]
assert not missing, f"libero package layout changed; no such dirs: {missing}"
with open(os.path.join(os.environ["LIBERO_CONFIG_PATH"], "config.yaml"), "w") as fh:
    yaml.dump(cfg, fh)
print("libero config:", cfg)
PY

# Prove the fix: a non-interactive import with stdin closed must now succeed.
# Without the config above this line hangs or raises EOFError.
RUN python -c "import libero.libero as L; print('libero ok, datasets ->', L.get_libero_path('datasets'))" < /dev/null

COPY smoke_smolvla.py /opt/brainstack/smoke_smolvla.py

WORKDIR /workspace
CMD ["python", "/opt/brainstack/smoke_smolvla.py"]
