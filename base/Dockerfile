# brainstack shared base image — Blackwell (RTX 5090, sm_120)
#
# Every later phase stack builds FROM this. It exists so that the Blackwell
# constraints (CUDA 12.8+, torch >=2.7 with an sm_120 kernel image) are pinned in
# exactly one place instead of drifting per stack.
#
# Why this tag: pytorch/pytorch:*-cuda12.8-cudnn9-* is the official family that
# ships cu128 wheels carrying sm_120 (verified: libtorch_cuda.so has sm_120 cubins).
# `devel` (not `runtime`) because downstream stacks compile CUDA extensions and need
# nvcc + the CUDA headers; see the libnvptxcompiler note in ENVIRONMENT.md before
# relying on runtime JIT.
#
# Why 2.8.0 and not the newer 2.9.x: this image is CPython 3.11, and the Dao-AILab
# prebuilt flash-attn wheels only cover cp311 up to torch 2.8 (torch 2.9 assets are
# cp312-only). Pinning 2.8.0 keeps a working AOT wheel available to the stacks that
# need one instead of pushing them into a source build — which is exactly what the
# libnvptxcompiler gap breaks. See base/README.md.
#
# The digest pin is the real contract — the tag is there for humans to read.
ARG BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6
FROM ${BASE_IMAGE}

# ARG scope resets at FROM; re-declare so the label below records what we built on.
ARG BASE_IMAGE

LABEL org.opencontainers.image.title="brainstack-base" \
      org.opencontainers.image.description="Shared Blackwell (sm_120) CUDA 12.8 / PyTorch base for brainstack" \
      org.opencontainers.image.source="https://github.com/Alaa-Maghrabi/brainstack" \
      brainstack.base="${BASE_IMAGE}"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libusb + udev are what pyrealsense2 needs to enumerate cameras over USB.
# libgl/libglib are the usual OpenCV/Open3D runtime deps every stack ends up wanting.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libgl1 \
        libglib2.0-0 \
        libusb-1.0-0 \
        pciutils \
        udev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# The verification harness ships inside the image so `make verify` can run it
# against any tag of this base without bind-mounting the repo.
COPY gpu_verify.py /opt/brainstack/gpu_verify.py

WORKDIR /workspace
CMD ["python", "/opt/brainstack/gpu_verify.py"]
