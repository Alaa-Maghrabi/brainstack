# brainstack — model puller.
#
# Deliberately NOT built on the shared GPU base: downloading weights needs no
# CUDA, and a 20 GiB image to fetch a 1 GiB checkpoint is silly. This is a
# ~200 MiB tool image so `make models.pull` works on any host in the lab,
# including one with no NVIDIA driver.
#
# huggingface_hub is pinned because it is the thing that decides how gated repos
# report themselves, and scripts/models_pull.py classifies those exceptions.
FROM python:3.12-slim

LABEL org.opencontainers.image.title="brainstack-models" \
      org.opencontainers.image.description="Model/dataset supply chain puller for brainstack"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN pip install --no-cache-dir \
        "huggingface_hub[hf_xet]==1.24.0" \
        "PyYAML==6.0.2"

# The script and manifest are bind-mounted at run time by scripts/models_pull.sh
# so an edit takes effect without a rebuild.
WORKDIR /repo
ENTRYPOINT ["python", "/repo/scripts/models_pull.py"]
