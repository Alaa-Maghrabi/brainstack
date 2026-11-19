# brainstack — model puller.
#
# Deliberately NOT built on the shared GPU base: downloading weights needs no
# CUDA, and a 20 GiB image to fetch a 1 GiB checkpoint is silly. This is a
# ~200 MiB tool image so `make models.pull` works on any host in the lab,
# including one with no NVIDIA driver.
#
# huggingface_hub is pinned because it is the thing that decides how gated repos
# report themselves, and scripts/models_pull.py classifies those exceptions.
#
# The digest pin is the contract; the tag is there for humans to read.
ARG PYTHON_IMAGE=python:3.12-slim@sha256:57cd7c3a7a273101a6485ba99423ee568157882804b1124b4dd04266317710de
FROM ${PYTHON_IMAGE}

ARG PYTHON_IMAGE
LABEL org.opencontainers.image.title="brainstack-models" \
      org.opencontainers.image.description="Model/dataset supply chain puller for brainstack" \
      org.opencontainers.image.source="https://github.com/Alaa-Maghrabi/brainstack" \
      brainstack.base="${PYTHON_IMAGE}"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HOME=/tmp

# requirements.lock is the full resolved set (`make deps.lock`), used as a constraint so
# a rebuild installs exactly the recorded transitive versions. To bump a pin: change it
# here, cut the lock back to its comment header, `make models.build deps.lock`, commit both.
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --constraint /tmp/requirements.lock \
        "huggingface_hub[hf_xet]==1.24.0" \
        "PyYAML==6.0.2"

# The script and manifest are bind-mounted at run time by scripts/models_pull.sh
# so an edit takes effect without a rebuild.
#
# Non-root by default. scripts/models_pull.sh overrides this with the CALLING
# uid (-u) so weights on NFS keep the human's ownership; 10001 is only what a
# bare `docker run` gets. HOME=/tmp because neither uid has a home here.
WORKDIR /repo
USER 10001:10001
ENTRYPOINT ["python", "/repo/scripts/models_pull.py"]
