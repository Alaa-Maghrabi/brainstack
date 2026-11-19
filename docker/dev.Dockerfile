# brainstack — dev: the lint/format toolbox behind `make lint` and `make format`.
#
# The project has no venv and wants none (the environment is the stack images), and
# the lab forbids system-wide installs, so the linters live in an image like
# everything else: a thin python-slim layer with ruff (Python lint + format) and
# shellcheck (the scripts/*.sh wrappers), both pinned in dev.requirements.txt.
# The repo is NOT copied in; the Makefile bind-mounts the tree at /repo.
#
# The digest pin is the contract; the tag is there for humans to read.
ARG PYTHON_IMAGE=python:3.12-slim@sha256:57cd7c3a7a273101a6485ba99423ee568157882804b1124b4dd04266317710de
FROM ${PYTHON_IMAGE}

ARG PYTHON_IMAGE
LABEL org.opencontainers.image.title="brainstack-dev" \
      org.opencontainers.image.description="Lint/format toolbox for brainstack: ruff + shellcheck, pinned" \
      org.opencontainers.image.source="https://github.com/Alaa-Maghrabi/brainstack" \
      brainstack.base="${PYTHON_IMAGE}"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    RUFF_NO_CACHE=true \
    HOME=/tmp

# dev.requirements.lock is the full resolved set (`make deps.lock`), used as a constraint.
# To bump a tool: change dev.requirements.txt, cut the lock back to its comment header,
# `make dev.build deps.lock`, commit both.
COPY dev.requirements.txt dev.requirements.lock /opt/brainstack-dev/
RUN pip install --no-cache-dir --constraint /opt/brainstack-dev/dev.requirements.lock \
        -r /opt/brainstack-dev/dev.requirements.txt \
    && ruff --version && shellcheck --version

# Non-root by default; the Makefile passes the CALLING uid (-u) so `make format`
# rewrites files with the human's ownership. HOME=/tmp because neither uid has a home.
WORKDIR /repo
USER 10001:10001
CMD ["ruff", "--version"]
