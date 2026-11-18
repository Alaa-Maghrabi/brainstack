# brainstack — isaaclab: Isaac Lab on top of OUR Isaac Sim 6.0.1.0 image.
#
# A SIBLING image, built FROM brainstack-isaac (DECISIONS.md D1, D8): nothing in
# brainstack-isaac changes, so the harvest/eval/brain stack and its tests keep
# running on exactly the image they were proven on. RoboLab's unitree_sim_env is
# not involved at all.
#
# WHICH ISAAC LAB, AND WHY (re-checked 2026-11-16 against the GitHub tags):
#   * v3.0.0 (stable)        pins isaacsim[all,extscache]==6.2.0.0  -> a pin change, no
#   * v2.3.2 (2.x stable)    pins isaacsim[all,extscache]==5.1.0    -> a pin change, no
#   * v3.0.0-beta2.patch1    pins isaacsim[all,extscache]==6.0.1.0  -> OUR pin, yes
#     (source/isaaclab/setup.py; requires-python >=3.12,<3.13 = Kit's 3.12).
# So the newest Isaac Lab that runs on Isaac Sim 6.0.1.0 is still beta2.patch1.
#
# TORCH: Isaac Lab installs torch==2.10.0+cu128 / torchvision==0.25.0 from the
# PyTorch cu128 index into Kit's python (isaaclab/cli/commands/install.py
# _ensure_cuda_torch). This image is not built from base/, so base/'s torch
# 2.8.0 pin does not apply here; cu128 wheels carry sm_120 (asserted below).
#
# The commit sha is the real contract, the tag is for humans.
ARG ISAAC_IMAGE=brainstack-isaac:latest
FROM ${ISAAC_IMAGE}

ARG ISAAC_IMAGE
ARG ISAACLAB_TAG=v3.0.0-beta2.patch1
ARG ISAACLAB_SHA=ffff603eafc6b74264a5261cc0183d6a65390d78
# rsl_rl is the trainer isaaclab.train drives; the other frameworks (skrl,
# rl_games, sb3), newton extras, mimic and teleop are left out on purpose.
ARG ISAACLAB_INSTALL="rl[rsl-rl]"

LABEL org.opencontainers.image.title="brainstack-isaaclab" \
      org.opencontainers.image.description="Isaac Lab ${ISAACLAB_TAG} on brainstack's Isaac Sim 6.0.1.0 image" \
      org.opencontainers.image.source="https://github.com/Alaa-Maghrabi/brainstack" \
      brainstack.base="${ISAAC_IMAGE}" \
      brainstack.isaacsim="6.0.1.0" \
      brainstack.isaaclab="${ISAACLAB_TAG}" \
      brainstack.isaaclab_sha="${ISAACLAB_SHA}"

ENV ISAACLAB_PATH=/opt/IsaacLab \
    ISAACSIM_ROOT_PATH=/isaac-sim \
    BRAINSTACK_ISAACLAB_TAG=${ISAACLAB_TAG} \
    BRAINSTACK_ISAACLAB_SHA=${ISAACLAB_SHA}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# What upstream's docker/Dockerfile.base installs: git for the checkout, cmake +
# build-essential for the sdists isaaclab.sh --install builds (it would otherwise
# apt-get them itself), libglib2.0-0 for Kit.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
         build-essential cmake git libglib2.0-0 ncurses-term \
    && rm -rf /var/lib/apt/lists/*

# Fail the build if the tag was moved: the sha is what the decision record names.
RUN git clone --depth 1 --branch "${ISAACLAB_TAG}" https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_PATH}" \
    && test "$(git -C "${ISAACLAB_PATH}" rev-parse HEAD)" = "${ISAACLAB_SHA}" \
    || { echo "FATAL: ${ISAACLAB_TAG} is not ${ISAACLAB_SHA}"; exit 1; } \
    && grep -q '"isaacsim\[all,extscache\]==6.0.1.0"' "${ISAACLAB_PATH}/source/isaaclab/setup.py" \
    || { echo "FATAL: ${ISAACLAB_TAG} does not pair with isaacsim 6.0.1.0"; exit 1; } \
    && ln -sfn "${ISAACSIM_ROOT_PATH}" "${ISAACLAB_PATH}/_isaac_sim"

# Upstream's own installer, so the editable installs, the torch pin and the
# prebundle re-pointing are exactly what Isaac Lab tests. Runs as root because
# Kit's site-packages under /isaac-sim are root-owned. The quadprog uninstall is
# upstream's ("HACK: Remove install of quadprog dependency").
RUN PIP_NO_CACHE_DIR=1 "${ISAACLAB_PATH}/isaaclab.sh" -p -m pip install toml \
    && PIP_NO_CACHE_DIR=1 "${ISAACLAB_PATH}/isaaclab.sh" --install "${ISAACLAB_INSTALL}"
RUN "${ISAACLAB_PATH}/isaaclab.sh" -p -m pip uninstall -y quadprog || true \
    && "${ISAACLAB_PATH}/isaaclab.sh" -p -m pip freeze > /opt/isaaclab-pip-freeze.txt

# ASSET PATH FIX (the one edit to upstream source, measured 2026-11-16): beta2.patch1
# spawns the Franka from ${ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_instanceable.usd,
# which is HTTP 404 in NVIDIA's Isaac 6.0 asset bucket; the same file (8038 bytes) now
# lives under .../FrankaEmika/Legacy/, which is where stable v3.0.0's franka.py points.
# Without this every Franka task (lift included) dies in gym.make with "USD file not
# found". The packages are editable installs, so patching the source is enough. The
# grep guards fail the build if upstream's line ever differs.
RUN f="${ISAACLAB_PATH}/source/isaaclab_assets/isaaclab_assets/robots/franka.py" \
    && test "$(grep -c '/Robots/FrankaEmika/panda_instanceable.usd' "$f")" = 1 \
    && sed -i 's#/Robots/FrankaEmika/panda_instanceable.usd#/Robots/FrankaEmika/Legacy/panda_instanceable.usd#' "$f" \
    && test "$(grep -c '/Robots/FrankaEmika/Legacy/panda_instanceable.usd' "$f")" = 1

# Kit writes into these as the runtime user (uid 1234); a named volume mounted
# on a missing or root-owned path would come up root-owned (memory: "Named
# docker volumes are root-owned unless the path is in the image").
RUN mkdir -p /isaac-sim/kit/cache /isaac-sim/kit/data /isaac-sim/kit/logs /workspace \
    && chown -R isaac-sim:isaac-sim "${ISAACLAB_PATH}" /isaac-sim/kit/cache \
         /isaac-sim/kit/data /isaac-sim/kit/logs /workspace

RUN mkdir -p /opt/brainstack-isaaclab
COPY --chown=isaac-sim:isaac-sim lift_check.py lift_eval.py rollout.py test_isaaclab_offline.py \
     test_rollout_offline.py /opt/brainstack-isaaclab/

USER isaac-sim

# GPU-free build gate: the pairing, torch + sm_120, rsl_rl, and the offline suite
# (task registry, versions). A broken install fails here, not on the GPU.
RUN "${ISAACLAB_PATH}/isaaclab.sh" -p /opt/brainstack-isaaclab/test_isaaclab_offline.py \
    && "${ISAACLAB_PATH}/isaaclab.sh" -p /opt/brainstack-isaaclab/test_rollout_offline.py --require-video

WORKDIR /workspace
ENTRYPOINT ["/opt/IsaacLab/isaaclab.sh", "-p"]
CMD ["/opt/brainstack-isaaclab/lift_check.py", "--headless"]
