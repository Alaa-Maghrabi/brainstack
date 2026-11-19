# brainstack — tracking: MLflow server for per-phase runs and milestone gates.
#
# NOT built on the Blackwell base. This service is NAS-resident and CPU-ONLY —
# the NAS has no GPU and never runs GPU work. Inheriting a 10 GiB CUDA base to
# serve a web UI would be absurd, so this follows models/Dockerfile's pattern:
# a thin python:3.12-slim image.
#
# MLflow rather than a hand-rolled tracker: it already has a runs UI, a stable
# REST API and a client library, and the only thing it does not model —
# milestone gates M0-M6 — lives in MILESTONES.md and is published into MLflow by
# scripts/track.py. Writing an experiment tracker to avoid that would be worse.
#
# Single stage on purpose: mlflow installs from wheels, so there is no compiler
# or build tree a second stage could leave behind.
#
# The digest pin is the contract; the tag is there for humans to read.
ARG PYTHON_IMAGE=python:3.12-slim@sha256:57cd7c3a7a273101a6485ba99423ee568157882804b1124b4dd04266317710de
FROM ${PYTHON_IMAGE}

ARG PYTHON_IMAGE
ARG MLFLOW_VERSION=3.14.0

LABEL org.opencontainers.image.title="brainstack-tracking" \
      org.opencontainers.image.description="MLflow experiment + milestone tracking (CPU-only, NAS-resident)" \
      org.opencontainers.image.source="https://github.com/Alaa-Maghrabi/brainstack" \
      brainstack.base="${PYTHON_IMAGE}" \
      brainstack.mlflow_version="${MLFLOW_VERSION}"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_BACKEND_STORE_URI=sqlite:////data/mlflow.db \
    MLFLOW_ARTIFACT_ROOT=/data/artifacts \
    # git is deliberately not installed — mlflow only wants it to auto-tag the
    # source repo, and GitPython emits a 20-line warning per run without it.
    # scripts/track.py reads the commit out of .git directly instead.
    GIT_PYTHON_REFRESH=quiet

# curl is the container healthcheck; MLflow needs no build tooling.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# requirements.lock is the full resolved set (`make deps.lock`), used as a constraint so
# a rebuild installs exactly the recorded transitive versions. To bump MLflow: change the
# ARG, cut the lock back to its comment header, `make tracking.build deps.lock`, commit both.
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --constraint /tmp/requirements.lock "mlflow==${MLFLOW_VERSION}"

RUN python -c "import mlflow; print('mlflow', mlflow.__version__)"

# Runs as a non-root user. /data is created and chowned HERE so that a Docker
# named volume inherits uid 10001 on first use — otherwise mlflow starts as
# 10001 against a root-owned mount and dies in a retry loop with
# "sqlite3.OperationalError: unable to open database file".
#
# A host/NFS bind path does NOT inherit this; it keeps the host's ownership, so
# the operator must chown it to 10001. See tracking/README.md.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin mlflow \
    && mkdir -p /data/artifacts \
    && chown -R 10001:10001 /data
USER 10001

EXPOSE 8610

# --host 0.0.0.0 binds inside the container only; the compose file publishes it
# to 127.0.0.1 on the NAS, and `tailscale serve` is what exposes it to the
# tailnet. Never a public bind, never Funnel.
CMD ["sh", "-c", "exec mlflow server \
    --host 0.0.0.0 --port 8610 \
    --backend-store-uri \"$MLFLOW_BACKEND_STORE_URI\" \
    --artifacts-destination \"$MLFLOW_ARTIFACT_ROOT\" \
    --serve-artifacts"]
