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
# /isaac-sim). Drop to root for the steps that write outside that home, then go
# back: nothing at run time needs to be privileged, and Kit prefers its own user.
USER root

# Prove the base is what the pin claims BEFORE anything depends on it, and
# without needing a GPU: a build that silently landed on some other Isaac would
# otherwise fail later, in the middle of a pip install, saying something else.
# `python.sh` is Kit's bundled CPython 3.12 launcher — it sets
# CARB_APP_PATH/ISAAC_PATH/EXP_PATH and is the only interpreter in this image
# that can `import isaacsim`.
RUN test -x /isaac-sim/python.sh || { \
        echo "FATAL: /isaac-sim/python.sh is missing — the base image is not an Isaac Sim container"; \
        exit 1; \
    }; \
    printf 'isaac-sim VERSION: '; cat /isaac-sim/VERSION 2>/dev/null || echo "(no VERSION file)"

RUN mkdir -p /opt/brainstack
COPY --chown=isaac-sim:isaac-sim \
     trivial_scene.py z1_harvest.py z1_urdf.py lerobot_writer.py \
     domain_randomization.py frames.py sim_arrays.py push_task.py test_harvest_offline.py \
     test_z1_cache_offline.py \
     z1_scene.py z1_eval.py eval_loop.py policy_wire.py smolvla_server.py \
     test_eval_offline.py pick_place_task.py test_pick_place_offline.py \
     pick_place_fake.py brain_loop.py replay_policy.py z1_brain.py test_brain_offline.py /opt/brainstack/
COPY --chown=isaac-sim:isaac-sim assets /opt/brainstack/assets

# The harvest writes LeRobot v3.0 datasets, which are parquet. pandas and
# pyarrow go into KIT'S OWN python (`python.sh -m pip`, NVIDIA's documented
# mechanism) because that is the only interpreter that can `import isaacsim`.
# Still root here: the base image's `/isaac-sim` tree is root-owned, so an
# install as the isaac-sim user cannot write to Kit's site-packages.
#
# `--no-deps`, with the pure-python dependencies listed explicitly, is
# deliberate: a plain install would let pip resolve **numpy**, and Kit's numpy
# is load-bearing — replacing it breaks the simulator in ways that surface far
# from here. Nothing below is a compiled dependency of numpy.
# pillow is here for the same reason: the harvest saves one RGB frame per episode
# as a PNG, which is what the world-model smokes condition on.
# imageio-ffmpeg is the eval's mp4 encoder (`make isaac.eval` writes one video
# per episode): a pure-python wheel around a bundled static ffmpeg, so H.264 /
# yuv420p files that play in a browser. Kit's own OpenCV only has `mp4v`, which
# eval_loop.Mp4Writer falls back to when this package is absent.
# pyzmq + msgpack + msgpack-numpy are what groot/policy_client.py needs: the
# brain runner (z1_brain.py, `make isaac.brain`) drives the GR00T policy server
# from inside this image. Same versions as the groot image, so the two ends of
# the wire pack arrays identically; msgpack-numpy is pure python and its only
# dependencies (numpy, msgpack) are Kit's numpy and the line above it.
RUN /isaac-sim/python.sh -m pip install --no-cache-dir --no-deps \
        pyarrow==21.0.0 \
        pandas==2.2.3 \
        python-dateutil==2.9.0.post0 \
        pytz==2024.2 \
        tzdata==2024.2 \
        six==1.16.0 \
        pillow==11.0.0 \
        imageio-ffmpeg==0.6.0 \
        pyzmq==27.0.1 \
        msgpack==1.1.0 \
        msgpack-numpy==0.4.8

# The six cache paths scripts/isaac_scene.sh and scripts/isaac_harvest.sh mount as
# named volumes. Named volumes are the right choice there — they inherit the image
# directory's ownership, so Kit (uid 1234) can write them, where a fresh host bind
# would be root-owned. But that only holds if the directory EXISTS in the image:
# for a path the image does not have, docker creates the volume's mountpoint as
# root:root 0755 instead, and the first boot dies with
#
#   SCENE_FAIL: PermissionError: [Errno 13] Permission denied: '/isaac-sim/.cache/warp'
#
# Of the six, only /var/cache/hub and .nvidia-omniverse/config ship in the base
# image. Author the other four here, owned by the user Kit actually runs as.
RUN mkdir -p /isaac-sim/.cache \
             /isaac-sim/.nv/ComputeCache \
             /isaac-sim/.nvidia-omniverse/logs \
             /isaac-sim/.local/share/ov/data \
             /isaac-sim/.local/share/ov/pkg \
    && chown -R isaac-sim:isaac-sim \
             /isaac-sim/.cache /isaac-sim/.nv /isaac-sim/.nvidia-omniverse /isaac-sim/.local

USER isaac-sim

# Fails the build if that install disturbed numpy or landed a broken wheel —
# needs no GPU, so it is a real build-time gate rather than a run-time surprise.
RUN /isaac-sim/python.sh -c "\
import numpy, pandas, pyarrow, PIL, sys, zmq, msgpack, msgpack_numpy; \
print('python', sys.version.split()[0], '| numpy', numpy.__version__, \
      '| pandas', pandas.__version__, '| pyarrow', pyarrow.__version__, \
      '| pillow', PIL.__version__); \
assert sys.version_info[:2] == (3, 12), sys.version"

WORKDIR /isaac-sim

# Making python.sh the entrypoint means `docker run <image>` runs the scene,
# `docker run <image> other_script.py` runs another one, and
# `docker run --entrypoint bash <image>` still gets a shell.
ENTRYPOINT ["/isaac-sim/python.sh"]
CMD ["/opt/brainstack/trivial_scene.py"]
