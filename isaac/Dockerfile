# brainstack — isaac: this project's OWN Isaac Sim 6.0.1.0 environment.
#
# WHY THIS IS NOT BUILT FROM base/ (the shared Blackwell image), unlike every
# other stack in this repo: `isaacsim==6.0.1.0` declares `requires_python
# ==3.12.*` (read off PyPI, 2026-07-27), and base/ is CPython **3.11** — a pin
# that binds, because the prebuilt flash-attn wheels stop at cp311/torch-2.8
# (see base/README.md). Hosting Isaac 6.0 on the shared base would mean moving
# base/ to 3.12 and breaking two other stacks. So isaac/ is the one stack with a
# different FROM, and the rest of the convention (own image, `make isaac.build`,
# a smoke target) is unchanged.
#
# WHY NVIDIA'S OWN CONTAINER RATHER THAN pip-INSTALLING isaacsim ON A CUDA BASE:
#   * it is the combination NVIDIA validates and ships — Kit, the extension
#     cache, the Vulkan/EGL ICDs and the GLVND wiring are already correct, and
#     none of that is pip-installable;
#   * `nvidia/isaac-sim` is PUBLIC and guest-pullable on nvcr.io (verified via
#     the NGC catalog API: isPublic + canGuestPull), so no NGC API key is needed;
#   * its own floor is `MIN_DRIVER_VERSION=570.169` (read out of the image
#     config) and gpu-worker runs 580.159.03 — comfortably above it;
#   * the alternative, `pip install isaacsim[all,extscache]==6.0.1.0`, downloads
#     the same payload as ~30 wheels at build time and still has to reproduce the
#     ICD/GLVND setup by hand.
#
# The digest pin is the real contract — the tag is there for humans to read. This
# is the linux/amd64 manifest of tag 6.0.1 (published 2026-06-22, 10.0 GiB), the
# exact version whose Python package line is isaacsim 6.0.1.0.
ARG ISAAC_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.1@sha256:b1c542b2ecc549b3d1ebb78c25664aa3bacba1709e6ad8e0a68e09426d57dedb
FROM ${ISAAC_IMAGE}

# ARG scope resets at FROM; re-declare so the label below records what we built on.
ARG ISAAC_IMAGE

LABEL org.opencontainers.image.title="brainstack-isaac" \
      org.opencontainers.image.description="brainstack's isolated Isaac Sim 6.0.1.0 (Python 3.12) environment" \
      org.opencontainers.image.source="https://github.com/Alaa-Maghrabi/brainstack" \
      brainstack.base="${ISAAC_IMAGE}" \
      brainstack.isaacsim="6.0.1.0" \
      brainstack.physics_backend="physx"

# The EULA/telemetry answers, baked in so no run needs to remember them. Kit
# prompts on stdin without these and a headless run then hangs to its timeout
# rather than failing. Three spellings because Kit, the launcher and the pip
# package each read a different one.
ENV ACCEPT_EULA=Y \
    PRIVACY_CONSENT=Y \
    OMNI_KIT_ACCEPT_EULA=YES

# The base image runs as the unprivileged `isaac-sim` user (uid 1234, home
# /isaac-sim). Drop to root only to lay the scripts down, then go straight back:
# nothing here needs to run privileged, and Kit is happier as its own user.
USER root
RUN mkdir -p /opt/brainstack
COPY --chown=isaac-sim:isaac-sim trivial_scene.py /opt/brainstack/
USER isaac-sim

# Prove the base is what the pin claims WITHOUT needing a GPU: a build that
# silently landed on some other Isaac would otherwise only be caught at run time,
# on a machine that has to have a 5090 attached. `python.sh` is Kit's bundled
# CPython 3.12 launcher — it sets CARB_APP_PATH/ISAAC_PATH/EXP_PATH, and it is
# the only interpreter in this image that can `import isaacsim`.
RUN test -x /isaac-sim/python.sh || { \
        echo "FATAL: /isaac-sim/python.sh is missing — the base image is not an Isaac Sim container"; \
        exit 1; \
    }; \
    printf 'isaac-sim VERSION: '; cat /isaac-sim/VERSION 2>/dev/null || echo "(no VERSION file)"

WORKDIR /isaac-sim

# Making python.sh the entrypoint means `docker run <image>` runs the scene,
# `docker run <image> other_script.py` runs another one, and
# `docker run --entrypoint bash <image>` still gets a shell.
ENTRYPOINT ["/isaac-sim/python.sh"]
CMD ["/opt/brainstack/trivial_scene.py"]
