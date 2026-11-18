# brainstack — notebooks: JupyterLab as a THIN layer on the Isaac Lab image.
#
# FROM brainstack-isaaclab (DECISIONS.md D8), which already carries torch 2.10.0+cu128,
# Isaac Lab, numpy, scipy, matplotlib, pandas and pyarrow. Nothing in brainstack-isaac or
# brainstack-isaaclab changes: this is a sibling image with the notebook tooling only.
# The repo is NOT copied in; `scripts/notebooks.sh` bind-mounts the tree at /repo.
#
# Isaac Sim / Kit is never booted in a kernel: a notebook imports repo modules and Isaac
# Lab's pure-python parts; anything that needs Kit runs as a detached `robolab-job --gpu`
# (notebooks/_common.py start_gpu_job), never in-process.
#
# The install is constrained to the versions Kit's python already has
# (/opt/isaaclab-pip-freeze.txt, written by isaaclab/Dockerfile), so pip can add
# packages but cannot move numpy, torch or anything else the Isaac Lab stack was
# proven on. The build fails if it tries to.
ARG ISAACLAB_IMAGE=brainstack-isaaclab:latest
FROM ${ISAACLAB_IMAGE}

ARG ISAACLAB_IMAGE
LABEL org.opencontainers.image.title="brainstack-notebooks" \
      org.opencontainers.image.description="JupyterLab + nbclient + papermill + nbstripout on brainstack-isaaclab" \
      brainstack.base="${ISAACLAB_IMAGE}"

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

COPY notebooks.requirements.txt /opt/brainstack-notebooks/requirements.txt

RUN grep -E '^[A-Za-z0-9_.-]+==[^ ]+$' /opt/isaaclab-pip-freeze.txt > /opt/brainstack-notebooks/constraints.txt \
    && test -s /opt/brainstack-notebooks/constraints.txt \
    && PIP_NO_CACHE_DIR=1 /isaac-sim/python.sh -m pip install \
         --constraint /opt/brainstack-notebooks/constraints.txt \
         --requirement /opt/brainstack-notebooks/requirements.txt \
    && /isaac-sim/python.sh -m pip list --format=freeze > /opt/brainstack-notebooks/pip-freeze.txt
# `pip list --format=freeze`, not `pip freeze`: it prints name==version for the editable
# Isaac Lab packages too (as root, `pip freeze` prints them as "-e <path>", which would read
# as a changed pin below).

# Build gate, no GPU: every pre-existing pin is unchanged, and the notebook stack imports.
RUN missing="$(grep -vxFf /opt/brainstack-notebooks/pip-freeze.txt /opt/brainstack-notebooks/constraints.txt || true)" \
    && if [ -n "$missing" ]; then echo "FATAL: the notebook layer changed Isaac Lab pins:"; echo "$missing"; exit 1; fi \
    && /isaac-sim/python.sh -c "import jupyterlab, nbclient, nbformat, papermill, nbstripout, matplotlib, scipy, numpy, torch, ipykernel; print('notebooks layer ok: jupyterlab', jupyterlab.__version__, 'nbclient', nbclient.__version__, 'torch', torch.__version__, 'numpy', numpy.__version__)"

# The server runs as the HOST uid (so files written into the bind-mounted repo keep the
# human's ownership), which has no home in the image: give it a world-writable one.
RUN mkdir -p /home/notebook && chmod 1777 /home/notebook
ENV HOME=/home/notebook \
    JUPYTER_CONFIG_DIR=/home/notebook/.jupyter \
    JUPYTER_DATA_DIR=/home/notebook/.local/share/jupyter \
    JUPYTER_RUNTIME_DIR=/home/notebook/.local/share/jupyter/runtime \
    IPYTHONDIR=/home/notebook/.ipython \
    MPLCONFIGDIR=/home/notebook/.config/matplotlib \
    MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1

USER isaac-sim
WORKDIR /repo
ENTRYPOINT ["/isaac-sim/python.sh"]
CMD ["-m", "jupyterlab", "--version"]
