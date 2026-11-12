# brainstack — groot: GR00T N1.7-3B inference (phase 4, the System 1 VLA).
#
# Built FROM the shared Blackwell base so torch/CUDA/sm_120 are inherited rather
# than re-pinned. See base/README.md.
ARG BASE_IMAGE=brainstack-base:latest
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
# The GR00T inference code is not on PyPI. It is installed from a PINNED COMMIT
# of NVIDIA/Isaac-GR00T, exactly like worldmodels/ pins diffusers. Never loosen
# this to @main: an unpinned git install makes the image unreproducible and
# silently changes what the smoke tested. See README.md for why this commit.
ARG GR00T_COMMIT=9fbe86ad985f909d412165033267e9cff239b64c
# The base's pinned flash-attn AOT wheel (base/README.md). Never `pip install
# flash-attn` bare — that is a source build straight into the PTX JIT gap.
ARG FA_VERSION=2.8.3.post1
ARG FA_WHEEL=flash_attn-2.8.3.post1+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
# Release asset id + GitHub's published sha256 for exactly that file (v2.8.3.post1).
ARG FA_ASSET_ID=444171392
ARG FA_SHA256=3807faf34d263ad0c3dff6f07c7ebdd27aef4a2614ef124db2afee4578ef7232

LABEL org.opencontainers.image.title="brainstack-groot" \
      org.opencontainers.image.description="GR00T N1.7-3B inference on the Blackwell base" \
      brainstack.base="${BASE_IMAGE}" \
      brainstack.gr00t_commit="${GR00T_COMMIT}" \
      brainstack.flash_attn="${FA_WHEEL}"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GR00T_COMMIT=${GR00T_COMMIT}

# MuJoCo offscreen rendering for the LIBERO closed-loop eval (EGL on the GPU,
# OSMesa as the CPU fallback) and the toolchain hf-egl-probe's setup.py compiles
# with. Same block as phase0-lerobot/Dockerfile; cmake comes from the conda base.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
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

COPY constraints.txt requirements.txt requirements-libero.txt /tmp/
RUN pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt

# Fetched through the GitHub API asset endpoint and checked against the digest
# GitHub publishes for it: on 2026-11-08 the releases/download/ URL returned 504
# for hours while this endpoint served the identical bytes. The sha256 pin makes
# the URL an implementation detail — any mirror that matches is the same wheel.
RUN curl -fsSL --retry 5 --retry-delay 10 -H "Accept: application/octet-stream" \
        -o "/tmp/${FA_WHEEL}" "https://api.github.com/repos/Dao-AILab/flash-attention/releases/assets/${FA_ASSET_ID}" \
    && echo "${FA_SHA256}  /tmp/${FA_WHEEL}" | sha256sum -c - \
    && pip install --no-cache-dir --no-deps "/tmp/${FA_WHEEL}" \
    && rm "/tmp/${FA_WHEEL}"

# --no-deps: upstream's pyproject pins torch==2.9.0 and would otherwise drag in
# a default-index torch. --ignore-requires-python: it declares python>=3.12,<3.13
# (bumped from ==3.10.* on 2026-07-06 together with the torch-2.9 move). The
# inference code parses as 3.11 and the smoke proves it runs; README.md has the
# audit. Both flags are deliberate, not a way to paper over a conflict.
RUN pip install --no-cache-dir --no-deps --ignore-requires-python \
        "gr00t @ git+https://github.com/NVIDIA/Isaac-GR00T.git@${GR00T_COMMIT}"

# Fine-tune + LIBERO eval dependencies, two tiers (requirements-libero.txt says
# why): honest leaf packages WITH deps under the constraints, then the four
# LIBERO packages whose metadata over-declares with --no-deps. The constraints
# now also pin numpy (robosuite/mujoco/numba era) and transformers so nothing in
# this graph can move them either. CMAKE_POLICY_VERSION_MINIMUM: the egl_probe
# CMakeLists declares 2.8.12 and the base's cmake 4.0.3 refuses <3.5.
RUN CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements-libero.txt \
    && pip install --no-cache-dir --no-deps \
        hf-libero==0.1.4 robosuite==1.4.0 robomimic==0.2.0 bddl==1.0.1 \
    && rm /tmp/constraints.txt /tmp/requirements.txt /tmp/requirements-libero.txt

# LIBERO refuses to be imported unattended: with no config.yaml, `import
# libero.libero` PROMPTS on stdin and dies with EOFError in a container, which
# would hang every eval. Written at build time, same shim as phase0-lerobot.
# `assets` is NOT read from the config by LIBERO: get_assets_path() probes
# <pkg>/libero/assets and otherwise downloads ~400 MiB per run, so that path is
# a symlink onto the NFS copy (manifest entry libero-assets). It dangles at build
# time (the mount arrives at run time), hence lexists.
ENV LIBERO_CONFIG_PATH=/opt/libero-config \
    LIBERO_DATASETS=/data/libero/datasets \
    LIBERO_ASSETS=/models/libero-assets \
    MUJOCO_GL=egl \
    WANDB_MODE=disabled
RUN python - <<'PY'
import os
import libero
link = os.path.join(os.path.dirname(libero.__file__), "libero", "assets")
assert not os.path.lexists(link), f"{link} exists — LIBERO now ships assets, drop this shim"
os.symlink(os.environ["LIBERO_ASSETS"], link)
print("libero assets ->", os.readlink(link))
PY
RUN mkdir -p "$LIBERO_CONFIG_PATH" && python - <<'PY'
import os, yaml
import libero  # the outer package imports cleanly; libero.libero is what prompts
root = os.path.join(os.path.dirname(libero.__file__), "libero")
cfg = {"benchmark_root": root, "bddl_files": os.path.join(root, "bddl_files"),
       "init_states": os.path.join(root, "init_files"),
       "datasets": os.environ["LIBERO_DATASETS"], "assets": os.environ["LIBERO_ASSETS"]}
missing = [k for k in ("benchmark_root", "bddl_files", "init_states") if not os.path.isdir(cfg[k])]
assert not missing, f"libero package layout changed; no such dirs: {missing}"
with open(os.path.join(os.environ["LIBERO_CONFIG_PATH"], "config.yaml"), "w") as fh:
    yaml.dump(cfg, fh)
print("libero config:", cfg)
PY
RUN python -c "import libero.libero as L; print('libero ok, bddl ->', L.get_libero_path('bddl_files'))" < /dev/null

# Same guard as every other stack: fail the BUILD if anything in the dependency
# graph swapped torch for a wheel without sm_120.
RUN python - <<'PY'
import re, subprocess, torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
assert torch.__version__ == "2.8.0+cu128", f"torch was replaced: {torch.__version__}"
assert torchvision.__version__ == "0.23.0+cu128", f"torchvision was replaced: {torchvision.__version__}"
lib = torch.__file__.rsplit("/", 1)[0] + "/lib/libtorch_cuda.so"
out = subprocess.run(["cuobjdump", "--list-elf", lib], capture_output=True, text=True).stdout
assert "sm_120" in set(re.findall(r"sm_\d+", out)), "libtorch_cuda.so lost its sm_120 cubins"
print("ok: torch is still the cu128/sm_120 build")
PY

# Prove at build time that the GR00T inference path imports and that the pins
# the checkpoint depends on held. Qwen3-VL (the Cosmos-Reason2-2B backbone) only
# exists in transformers >= 4.57, so a downgrade must break the build.
RUN python - <<'PY'
import glob, re, subprocess
import diffusers, flash_attn, transformers
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor  # noqa: F401
from gr00t.policy.gr00t_policy import Gr00tPolicy  # noqa: F401
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7  # noqa: F401
from gr00t.data.embodiment_tags import EmbodimentTag
print("transformers", transformers.__version__, "| diffusers", diffusers.__version__,
      "| flash_attn", flash_attn.__version__)
assert transformers.__version__ == "4.57.3", transformers.__version__
assert flash_attn.__version__ == "2.8.3.post1", flash_attn.__version__
so = glob.glob(flash_attn.__file__.rsplit("/", 2)[0] + "/flash_attn_2_cuda*.so")
archs = sorted(set(re.findall(r"sm_\d+", subprocess.run(
    ["cuobjdump", "--list-elf", so[0]], capture_output=True, text=True).stdout)))
print("flash_attn_2_cuda cubins:", archs)
print("embodiment tags:", len(list(EmbodimentTag)))
print("ok: gr00t inference path imports")
PY

# Prove the fine-tune and the closed-loop eval import chains at build time: the
# --no-deps installs above are only sound if everything they really import is
# here. register_libero_envs() reads every suite's bddl files, so the count is
# the real LIBERO task table (10+10+10+10+90).
RUN python - <<'PY'
import importlib
import av, pyarrow, gymnasium, mujoco, robosuite, numpy
print("av", av.__version__, "| pyarrow", pyarrow.__version__, "| gymnasium", gymnasium.__version__,
      "| mujoco", mujoco.__version__, "| robosuite", robosuite.__version__, "| numpy", numpy.__version__)
assert numpy.__version__ == "1.26.4", numpy.__version__
for mod in ("gr00t.experiment.experiment", "gr00t.experiment.launch_finetune", "gr00t.data.stats",
            "gr00t.eval.rollout_policy", "gr00t.eval.sim.LIBERO.libero_env"):
    importlib.import_module(mod)
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv  # noqa: F401
from gr00t.eval.sim.LIBERO.libero_env import register_libero_envs
register_libero_envs()
n = sum(1 for k in gymnasium.registry if k.startswith("libero_sim/"))
assert n == 130, f"expected 130 libero_sim envs, registered {n}"
spatial = benchmark.get_benchmark_dict()["libero_spatial"]()
assert spatial.get_num_tasks() == 10, spatial.get_num_tasks()
print(f"ok: {n} libero_sim envs registered; libero_spatial has {spatial.get_num_tasks()} tasks")
PY

COPY smoke_groot.py groot_common.py libero_v3.py finetune_libero.py eval_libero.py \
     serve_policy.py policy_client.py serve_check.py libero_observation.py \
     z1_v3.py finetune_z1.py z1_observation.py edge_budget.py edge_recorder.py \
     test_libero_v3_offline.py test_policy_client_offline.py test_z1_v3_offline.py /opt/brainstack/

# The v3 bridge, end to end, on a synthetic dataset — fails the build, not a GPU run.
RUN python /opt/brainstack/test_libero_v3_offline.py
# The policy-server protocol: client framing byte-identical to upstream's
# MsgSerializer, the server loop over a stub policy, the real-observation loader.
RUN python /opt/brainstack/test_policy_client_offline.py
# The Z1 embodiment: modality config, the inline-PNG loader, relative-action
# statistics, the served observation — on a synthetic harvest-shaped dataset.
RUN python /opt/brainstack/test_z1_v3_offline.py

# The policy server (serve_policy.py). Published on the host as 127.0.0.1:8604 only.
EXPOSE 8604

WORKDIR /workspace
CMD ["python", "/opt/brainstack/smoke_groot.py"]
