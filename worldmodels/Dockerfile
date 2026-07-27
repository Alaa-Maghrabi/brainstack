# brainstack — worldmodels: V-JEPA 2 (Meta) + Cosmos 3 (NVIDIA).
#
# Built FROM the shared Blackwell base so torch/CUDA/sm_120 are inherited rather
# than re-pinned. See base/README.md.
ARG BASE_IMAGE=brainstack-base:latest
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
# Cosmos3OmniPipeline is NOT in any diffusers release — 0.39.0 is the newest and
# it predates Cosmos 3. It exists only on git main, so diffusers is installed
# from a PINNED COMMIT. Never loosen this to `@main`: an unpinned git install
# makes the image unreproducible and silently changes what the smoke tested.
ARG DIFFUSERS_COMMIT=4e52b5fdc594d8662addca186c64ae9404b67740

LABEL org.opencontainers.image.title="brainstack-worldmodels" \
      org.opencontainers.image.description="V-JEPA 2 + Cosmos 3 world models on the Blackwell base" \
      brainstack.base="${BASE_IMAGE}" \
      brainstack.diffusers_commit="${DIFFUSERS_COMMIT}"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
    && rm -rf /var/lib/apt/lists/*

COPY constraints.txt requirements.txt /tmp/
RUN pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt

RUN pip install --no-cache-dir -c /tmp/constraints.txt \
        "diffusers @ git+https://github.com/huggingface/diffusers.git@${DIFFUSERS_COMMIT}" \
    && rm /tmp/constraints.txt /tmp/requirements.txt

# Same guard as phase0-lerobot: fail the BUILD if anything in the dependency
# graph swapped torch for a wheel without sm_120, rather than discovering it as
# "no kernel image is available" halfway through a rollout.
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

# Prove at build time that both model APIs are importable. Cosmos3OmniPipeline is
# the whole reason for the git pin, so a diffusers bump that drops it must break
# the build, not the smoke run.
RUN python - <<'PY'
import diffusers, transformers
from transformers import VJEPA2Model, VJEPA2VideoProcessor
from diffusers import Cosmos3OmniPipeline
print("transformers", transformers.__version__, "| diffusers", diffusers.__version__)
print("ok: VJEPA2Model and Cosmos3OmniPipeline both import")
PY

# test_frame_unwrap.py rides along so the Cosmos frame handling can be checked
# inside the image (where imageio/ffmpeg exist) without spending a GPU rollout.
COPY smoke_vjepa2.py smoke_cosmos.py wm_common.py test_frame_unwrap.py /opt/brainstack/

WORKDIR /workspace
CMD ["python", "/opt/brainstack/smoke_vjepa2.py"]
