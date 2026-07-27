# brainstack — openvla: OpenVLA-7B inference for the Phase-0 VLA comparison.
#
# Built FROM the shared Blackwell base so torch/CUDA/sm_120 are inherited rather
# than re-pinned. See base/README.md.
ARG BASE_IMAGE=brainstack-base:latest
FROM ${BASE_IMAGE}

ARG BASE_IMAGE

LABEL org.opencontainers.image.title="brainstack-openvla" \
      org.opencontainers.image.description="OpenVLA-7B inference on the Blackwell base" \
      brainstack.base="${BASE_IMAGE}"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

COPY constraints.txt requirements.txt /tmp/
RUN pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt \
    && rm /tmp/constraints.txt /tmp/requirements.txt

# Same guard as every other stack: fail the BUILD if anything in the dependency
# graph swapped torch for a wheel without sm_120. transformers 4.40.1 has a loose
# torch requirement, so this is the stack most likely to drift.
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

# OpenVLA's remote code is the fragile part — it was written against
# transformers 4.40.1 and imports internals that moved in later releases. Assert
# the versions here so a bump breaks the build rather than the smoke.
RUN python - <<'PY'
import timm, tokenizers, transformers
print("transformers", transformers.__version__, "| timm", timm.__version__,
      "| tokenizers", tokenizers.__version__)
assert transformers.__version__ == "4.40.1", "openvla-7b's remote code needs transformers 4.40.1"
# modeling_prismatic.py hard-raises NotImplementedError outside this timm range.
# The processor loads fine under timm 1.x, so the failure only appears when the
# model is constructed — assert it here instead.
tv = tuple(int(x) for x in timm.__version__.split(".")[:3])
assert (0, 9, 10) <= tv < (1, 0, 0), \
    f"openvla-7b requires timm >=0.9.10,<1.0.0; found {timm.__version__}"
from transformers.image_processing_utils import ImageProcessingMixin  # noqa: F401
from transformers.processing_utils import ProcessorMixin  # noqa: F401
print("ok: transformers internals present and timm is in openvla's supported range")
PY

COPY smoke_openvla.py /opt/brainstack/smoke_openvla.py

WORKDIR /workspace
CMD ["python", "/opt/brainstack/smoke_openvla.py"]
