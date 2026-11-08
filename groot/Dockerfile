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

COPY constraints.txt requirements.txt /tmp/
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
        "gr00t @ git+https://github.com/NVIDIA/Isaac-GR00T.git@${GR00T_COMMIT}" \
    && rm /tmp/constraints.txt /tmp/requirements.txt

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

COPY smoke_groot.py /opt/brainstack/smoke_groot.py

WORKDIR /workspace
CMD ["python", "/opt/brainstack/smoke_groot.py"]
