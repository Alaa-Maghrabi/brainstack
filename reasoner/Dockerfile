# brainstack — reasoner: Cosmos-Reason2-2B subgoal planning (phase 5, System 2).
#
# Built FROM the shared Blackwell base so torch/CUDA/sm_120 are inherited rather
# than re-pinned. See base/README.md. The model is a Qwen3-VL checkpoint loaded
# with plain transformers (4.57.3, the pin that already loads it inside the groot
# image); no third-party inference package, no flash-attn (sdpa).
ARG BASE_IMAGE=brainstack-base:latest
FROM ${BASE_IMAGE}

ARG BASE_IMAGE

LABEL org.opencontainers.image.title="brainstack-reasoner" \
      org.opencontainers.image.description="Cosmos-Reason2-2B subgoal reasoner on the Blackwell base" \
      brainstack.base="${BASE_IMAGE}"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

COPY constraints.txt requirements.txt /tmp/
RUN pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt \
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

# Prove at build time that the Qwen3-VL classes the checkpoint needs exist at
# this pin (they only appear in transformers >= 4.57), so a downgrade breaks the
# build rather than the smoke.
RUN python - <<'PY'
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen3VLProcessor  # noqa: F401
print("transformers", transformers.__version__)
assert transformers.__version__ == "4.57.3", transformers.__version__
print("ok: Qwen3-VL classes import")
PY

COPY subgoals.py smoke_reasoner.py test_subgoals_offline.py loop_libero.py test_loop_offline.py \
     subgoal_plan.py plan_frames.py recover_libero.py test_recover_offline.py /opt/brainstack/

# The parser the smoke judges the model by is unit-tested at build time; a
# broken parser would otherwise only surface as a failed GPU run. The M5 loop's
# switching logic gets the same gate (its LIBERO/ZMQ cases skip here: the loop
# RUNS in brainstack-groot, which hosts LIBERO — see README.md).
RUN python /opt/brainstack/test_subgoals_offline.py \
    && python /opt/brainstack/test_loop_offline.py \
    && python /opt/brainstack/test_recover_offline.py

WORKDIR /workspace
CMD ["python", "/opt/brainstack/smoke_reasoner.py"]
