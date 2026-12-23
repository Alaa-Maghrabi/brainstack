# brainstack — task runner
#
# Target names are `<stack>.<verb>[.<detail>]`, lower case (`make lint` checks it), plus
# the bare project-wide ones: install, verify, test, lint, format, smoke, help.
# `make verify` (GPU) and `make test` (offline) are the gates. `make smoke` is still a
# stub: it exits 0 with a clear "not implemented yet" message so nothing downstream
# mistakes it for a failure.

SHELL := /bin/bash
.DEFAULT_GOAL := help

# NFS subpaths owned by this project (see ENVIRONMENT.md)
NAS_PROJECTS   ?= /mnt/nas/projects/code/brainstack
NAS_DATASETS   ?= /mnt/nas/datasets/brainstack
NAS_CHECKPOINTS?= /mnt/nas/checkpoints/brainstack

GITEA_REMOTE   ?= https://github.com/Alaa-Maghrabi/brainstack.git

# Shared Blackwell base image — every later phase stack builds FROM this.
REGISTRY       ?= registry.example.internal
IMAGE_NAME     ?= mag/brainstack-base
BASE_TAG       ?= cu128-torch2.8.0
BASE_IMAGE     ?= brainstack-base:latest
REMOTE_IMAGE   ?= $(REGISTRY)/$(IMAGE_NAME)

# OCI labels stamped on EVERY image at build time. They go in as `docker build --label`
# and not as LABEL lines in the Dockerfiles on purpose: a --label only rewrites the image
# config, so the revision/date can change on every build without invalidating one cached
# layer of a 30 GiB stack. Values must stay free of spaces (scripts/notebooks.sh
# word-splits BRAINSTACK_BUILD_LABELS). No licenses label: the
# repo has no LICENSE file yet.
GIT_REVISION   := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
GIT_VERSION    := $(shell git describe --tags --always --dirty 2>/dev/null || echo unknown)
BUILD_DATE     := $(shell date -u +%Y-%m-%dT%H:%M:%SZ)
OCI_LABELS     := --label org.opencontainers.image.source=http://$(REGISTRY)/mag/brainstack \
                  --label org.opencontainers.image.vendor=brainstack \
                  --label org.opencontainers.image.revision=$(GIT_REVISION) \
                  --label org.opencontainers.image.version=$(GIT_VERSION) \
                  --label org.opencontainers.image.created=$(BUILD_DATE)

LEROBOT_IMAGE  ?= brainstack-lerobot:latest
WORLDMODELS_IMAGE ?= brainstack-worldmodels:latest
OPENVLA_IMAGE  ?= brainstack-openvla:latest
GROOT_IMAGE    ?= brainstack-groot:latest
REASONER_IMAGE ?= brainstack-reasoner:latest
TRACKING_IMAGE ?= brainstack-tracking:latest
MODELS_IMAGE   ?= brainstack-models:latest
TEX_IMAGE      ?= brainstack-tex:latest
# ruff + shellcheck, pinned (docker/dev.Dockerfile): the toolbox behind lint/format.
DEV_IMAGE      ?= brainstack-dev:latest
# This project's OWN Isaac Sim 6.0.1.0 / Python 3.12 environment. It is the one
# stack that does NOT build FROM $(BASE_IMAGE) — isaacsim 6.0 requires python
# 3.12 and the base is 3.11. See isaac/README.md.
ISAAC_IMAGE    ?= brainstack-isaac:latest
# Isaac Lab v3.0.0-beta2.patch1, a sibling image built FROM $(ISAAC_IMAGE)
# (DECISIONS.md D1/D8). See isaaclab/README.md.
ISAACLAB_IMAGE ?= brainstack-isaaclab:latest
COACTIVE_OUT ?= $(or $(OUT),scratch/coactive)
SYNERGY_DATASET_DIR = $(NAS_DATASETS)/lerobot/brainstack/synergy_franka_$(NAME)_$(SPLIT)
# JupyterLab + nbclient/papermill/nbstripout as a thin layer FROM $(ISAACLAB_IMAGE)
# (docker/notebooks.Dockerfile). Served on 127.0.0.1:8605 only. See notebooks/README.md.
NOTEBOOKS_IMAGE ?= brainstack-notebooks:latest
TASK           ?= Isaac-Lift-Cube-Franka-v0
# TRACKING_URI has no default here: scripts/track.py probes nas then 127.0.0.1.
# It is forwarded only when the caller set it (env, .env or `make X=...`).
TRACKING_URI_PASS = $(if $(TRACKING_URI),TRACKING_URI=$(TRACKING_URI))

# Inspected read-only by isaac.check; belongs to the RoboLab project, never modified.
ISAAC_PYTHON   ?= $(HOME)/miniforge3/envs/unitree_sim_env/bin/python

.PHONY: help install lint format format.check dev.build deps.lock deps.check \
        verify test smoke nas.dirs gitea.push base.build base.push base.shell \
        models.pull models.list models.status models.check \
        lerobot.build lerobot.smoke lerobot.shell lerobot.eval lerobot.train \
        wm.build wm.smoke.vjepa2 wm.smoke.cosmos wm.shell wm.rollout.sim \
        openvla.build openvla.smoke openvla.shell \
        groot.build groot.smoke groot.shell groot.train groot.finetune_z1 groot.eval groot.eval.paired groot.test \
        groot.serve groot.serve.check edge.test \
        reasoner.build reasoner.smoke reasoner.test reasoner.shell reasoner.loop reasoner.recover reasoner.edge \
        isaac.check isaac.build isaac.check.own isaac.shell \
        isaac.harvest isaac.eval isaac.brain isaac.test \
        isaaclab.build isaaclab.check isaaclab.train isaaclab.eval isaaclab.test isaaclab.shell \
        isaaclab.z1.test isaaclab.z1.reach \
        isaaclab.ik.test isaaclab.ik.check isaaclab.ik.track \
        isaaclab.prim.test isaaclab.prim.check isaaclab.prim.train isaaclab.prim.eval isaaclab.prim.track isaaclab.prim.limits \
        isaaclab.exec.test isaaclab.exec.check isaaclab.exec.distill isaaclab.exec.eval isaaclab.exec.track \
        isaaclab.force.test isaaclab.force.check isaaclab.force.track \
        isaaclab.pour.test isaaclab.pour.track \
        isaaclab.wipe.test isaaclab.wipe.track \
        isaaclab.stamp.test isaaclab.stamp.prim isaaclab.stamp.prim.test \
        isaaclab.push.distill isaaclab.push.distill.test \
        synergy.test synergy.gen synergy.compound synergy.compound.test synergy.policy synergy.pilotb synergy.pilotb.test synergy.track synergy.plan synergy.status synergy.validate synergy.coactive synergy.selector.pilot synergy.selector.track \
        eureka.test eureka.gen eureka.train eureka.select eureka.full eureka.stock eureka.report eureka.status \
        notebooks notebooks.build notebooks.stop notebooks.status notebooks.url notebooks.test \
        notebooks.run notebooks.strip notebooks.strip.check notebooks.gitfilter notebooks.shell \
        tracking.build tracking.up tracking.down tracking.ping \
        tracking.milestones tracking.testrun \
        models.build docker.build docker.build.all docker.smoke docker.images

help: ## List available targets
	@echo "brainstack — targets:"
	@grep -hE '^[a-zA-Z0-9._-]+:.*?## ' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

install: ## Set up a checkout: check host prerequisites, build the CPU tool images + the lint toolbox, install the notebook git filter. No venv, nothing system-wide
	@command -v docker >/dev/null 2>&1 || { echo "install: docker not found — the environment is a set of images (README.md)"; exit 1; }
	@docker info >/dev/null 2>&1 || { echo "install: the docker daemon is not reachable from this shell"; exit 1; }
	@python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "install: host python3 >= 3.11 needed for the offline tests, found " + sys.version.split()[0])'
	@echo "install: docker + host python3 ok"
	$(MAKE) docker.build
	@if git rev-parse --git-dir >/dev/null 2>&1; then $(MAKE) --no-print-directory notebooks.gitfilter; fi
	@[ -f .env ] || echo "install: no .env yet — only needed for gated models / NGC: cp .env.example .env and fill it in (never commit it)"
	@echo "install: done. CPU tool images are built. GPU stacks: make base.build && make <stack>.build (or docker.build.all, hours)."
	@echo "install: next — make lint · make test · make docker.images"

dev.build: ## Build the lint/format toolbox image (ruff + shellcheck, pinned in docker/dev.requirements.txt; lint/format also build it on first use)
	@DEV_IMAGE=$(DEV_IMAGE) BRAINSTACK_BUILD_LABELS="$(OCI_LABELS)" bash scripts/dev.sh build

lint: ## Static checks, no GPU: ruff check + formatter check + shellcheck (errors) in brainstack-dev, then bash -n, secrets hygiene, Makefile target names, ARCHITECTURE.md references (scripts/repo_lint.py)
	@DEV_IMAGE=$(DEV_IMAGE) bash scripts/dev.sh lint

format: ## Format Python in place with ruff (ruff.toml: pre-adoption files are excluded and left untouched — a ratchet, see ARCHITECTURE.md)
	@DEV_IMAGE=$(DEV_IMAGE) bash scripts/dev.sh format

format.check: ## Fail if `make format` would change a file (also part of make lint)
	@DEV_IMAGE=$(DEV_IMAGE) bash scripts/dev.sh format-check

deps.lock: ## Write every BUILT image's full resolved package set to the lock file beside its Dockerfile (<stack>/requirements.lock) — ARGS="[--only models,tracking]"
	@$(DOCKER_IMAGES_ENV) python3 scripts/deps_lock.py $(ARGS)

deps.check: ## Compare every built image with its committed lock file; un-built image = SKIP, drift = FAIL — ARGS="[--only models,tracking]"
	@$(DOCKER_IMAGES_ENV) python3 scripts/deps_lock.py --check $(ARGS)

verify: ## Check the environment: repo layout, NFS, Blackwell GPU stack, base image
	@BRAINSTACK_BASE_IMAGE=$(BASE_IMAGE) scripts/verify.sh

test: ## Offline gate, no GPU: milestones + every stack's offline suite + notebooks (un-built image = SKIP), ~35 min with every image built
	@WORLDMODELS_IMAGE=$(WORLDMODELS_IMAGE) ISAAC_IMAGE=$(ISAAC_IMAGE) NOTEBOOKS_IMAGE=$(NOTEBOOKS_IMAGE) \
		bash scripts/test_offline.sh

base.build: ## Build the shared Blackwell base image (linux/amd64)
	docker build --platform linux/amd64 $(OCI_LABELS) \
		-t $(BASE_IMAGE) \
		-t $(REMOTE_IMAGE):$(BASE_TAG) \
		-t $(REMOTE_IMAGE):latest \
		base/

base.push: base.build ## Push the base image to the Gitea registry on the NAS
	@# Gitea serves the registry over plain HTTP, which dockerd refuses unless the
	@# host opts in. That is a root-level host change, so it is a human's call.
	@if ! docker info 2>/dev/null | grep -q '$(REGISTRY)'; then \
		echo "ERROR: $(REGISTRY) is not in dockerd's insecure-registries."; \
		echo "Gitea serves its container registry over plain HTTP, so dockerd will"; \
		echo "refuse with 'server gave HTTP response to HTTPS client'."; \
		echo; \
		echo "A human with root needs to do this once on gpu-worker:"; \
		echo "  1. add to /etc/docker/daemon.json (keep the existing runtimes key):"; \
		echo '       "insecure-registries": ["$(REGISTRY)"]'; \
		echo "  2. sudo systemctl restart docker   # bounces running containers"; \
		echo "  3. docker login $(REGISTRY)        # user mag, token from"; \
		echo "                                     # ~/.config/robolab/git-credentials"; \
		echo; \
		echo "Then re-run 'make base.push'. See ENVIRONMENT.md."; \
		exit 1; \
	fi
	docker push $(REMOTE_IMAGE):$(BASE_TAG)
	docker push $(REMOTE_IMAGE):latest

base.shell: ## Interactive shell in the base image with the GPU attached
	docker run --rm -it --platform linux/amd64 --gpus all \
		-v $(PWD):/workspace $(BASE_IMAGE) bash

smoke: ## End-to-end smoke test across the stacks (stub until phase 1)
	@echo "make smoke: not implemented yet."
	@echo "  Phase 1 wires this to a LeRobot capture -> dataset -> replay round trip."
	@echo "  See README.md for the phase roadmap."

models.build: ## Build the model-puller tool image (python-slim, no CUDA; models.pull also builds it on first use)
	docker build --platform linux/amd64 $(OCI_LABELS) \
		-t $(MODELS_IMAGE) \
		models/

models.pull: ## Fetch manifest weights onto NFS. Usage: models.pull [NAME=x|ARGS=...]
	@scripts/models_pull.sh $(NAME) $(ARGS)

models.list: ## Show the model manifest — versions, licences, gating
	@scripts/models_pull.sh --list

models.status: ## Show which manifest entries are already on the NFS store
	@scripts/models_pull.sh --status

models.check: ## Dry run: confirm access to every entry (incl. NGC) without downloading
	@scripts/models_pull.sh --all --dry-run

lerobot.build: ## Build the phase0-lerobot image (LeRobot + SmolVLA + LIBERO)
	docker build --platform linux/amd64 $(OCI_LABELS) \
		--build-arg BASE_IMAGE=$(BASE_IMAGE) \
		-t $(LEROBOT_IMAGE) \
		-t $(REGISTRY)/mag/brainstack-lerobot:latest \
		phase0-lerobot/

lerobot.smoke: ## SmolVLA smoke test: one action-chunk inference, no training
	@scripts/lerobot_smoke.sh $(ARGS)

openvla.build: ## Build the OpenVLA image (transformers 4.40.1 — see openvla/README.md)
	docker build --platform linux/amd64 $(OCI_LABELS) \
		--build-arg BASE_IMAGE=$(BASE_IMAGE) \
		-t $(OPENVLA_IMAGE) \
		-t $(REGISTRY)/mag/brainstack-openvla:latest \
		openvla/

openvla.smoke: ## OpenVLA-7B: one image+instruction -> one 7-DoF action -> NFS
	@scripts/openvla_smoke.sh $(ARGS)

openvla.shell: ## Interactive shell in the OpenVLA image, NFS mounted
	docker run --rm -it --platform linux/amd64 --gpus all \
		-v /mnt/nas/checkpoints/brainstack:/checkpoints \
		-v /mnt/nas/checkpoints/brainstack/models:/models:ro \
		-e HF_HOME=/checkpoints/hf $(OPENVLA_IMAGE) bash

groot.build: ## Build the GR00T N1.7-3B image (pinned Isaac-GR00T commit — see groot/README.md)
	docker build --platform linux/amd64 $(OCI_LABELS) \
		--build-arg BASE_IMAGE=$(BASE_IMAGE) \
		-t $(GROOT_IMAGE) \
		-t $(REGISTRY)/mag/brainstack-groot:latest \
		groot/

groot.smoke: ## GR00T N1.7-3B: one synthetic obs -> one action chunk -> NFS + tracking
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/groot_smoke.sh $(ARGS)

groot.train: ## Fine-tune GR00T N1.7 on lerobot/libero (GPU) -> checkpoint on NFS + tracking
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/groot_train.sh $(ARGS)

groot.finetune_z1: ## Fine-tune GR00T N1.7 on the Z1 pick-and-place harvest as a NEW embodiment (GPU) -> checkpoint on NFS + tracking
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/groot_train.sh --recipe z1 $(ARGS)

groot.eval: ## Closed-loop LIBERO eval of a GR00T checkpoint (GPU) -> success rate + tracking
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/groot_eval.sh $(ARGS)

groot.eval.paired: ## Paired closed-loop LIBERO eval behind the policy server, one record per episode (GPU) — ARGS="--policy <ckpt> --output /checkpoints/edge/<row> [--edge-budget] [--start-states <teacher run dir>] [--gate E0 --row teacher-s1]"
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/groot_eval_paired.sh $(ARGS)

groot.serve: ## GR00T policy server on 127.0.0.1:8604 (GPU, ZMQ REQ/REP) — ARGS="--policy <ckpt> [--port N] [--detach] [--bind <LAN/tailnet addr>] [--edge-budget]"
	@GROOT_IMAGE=$(GROOT_IMAGE) bash scripts/groot_serve.sh $(ARGS)

groot.serve.check: ## Start the server, send one real LIBERO obs, assert the chunk shape, stop it -> tracking (GPU)
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/groot_serve_check.sh $(ARGS)

groot.test: ## Offline: v3 bridge + policy-server protocol + Z1 embodiment (in-image, the last two on the TREE copies) + wrapper logic (host)
	docker run --rm --platform linux/amd64 $(GROOT_IMAGE) \
		python /opt/brainstack/test_libero_v3_offline.py
	docker run --rm --platform linux/amd64 -v $(CURDIR)/groot:/opt/brainstack-tree:ro $(GROOT_IMAGE) \
		python /opt/brainstack-tree/test_policy_client_offline.py
	docker run --rm --platform linux/amd64 -v $(CURDIR)/groot:/opt/brainstack-tree:ro $(GROOT_IMAGE) \
		python /opt/brainstack-tree/test_z1_v3_offline.py
	@python3 scripts/test_groot_wrappers.py

edge.test: ## Offline: edge-measurement harness — Jetson cap/OOM path (fake torch.cuda), p50/p99/Hz maths, tegrastats fixtures, bind refusal, --edge-budget/--bind/--host through the wrappers, the failure-mode classifier (synthetic rules + real teacher-run fixture) and the paired eval's records/summary/wrapper — host python3, no GPU
	@python3 groot/test_edge_offline.py
	@python3 scripts/test_groot_wrappers.py EdgeWrapperTest
	@python3 groot/test_failure_modes_offline.py
	@python3 groot/test_eval_paired_offline.py

groot.shell: ## Interactive shell in the GR00T image, NFS mounted
	docker run --rm -it --platform linux/amd64 --gpus all \
		-v /mnt/nas/checkpoints/brainstack:/checkpoints \
		-v /mnt/nas/checkpoints/brainstack/models:/models:ro \
		-e HF_HOME=/checkpoints/hf $(GROOT_IMAGE) bash

reasoner.build: ## Build the Cosmos-Reason2-2B reasoner image (phase 5 — see reasoner/README.md)
	docker build --platform linux/amd64 $(OCI_LABELS) \
		--build-arg BASE_IMAGE=$(BASE_IMAGE) \
		-t $(REASONER_IMAGE) \
		-t $(REGISTRY)/mag/brainstack-reasoner:latest \
		reasoner/

reasoner.smoke: ## Cosmos-Reason2-2B: one instruction + one image -> JSON subgoals -> NFS + tracking
	@REASONER_IMAGE=$(REASONER_IMAGE) $(TRACKING_URI_PASS) bash scripts/reasoner_smoke.sh $(ARGS)

reasoner.test: ## Offline: subgoal parser/validator + the M5 loop logic and wrapper — host python3, no GPU
	@python3 reasoner/test_subgoals_offline.py
	@python3 reasoner/test_loop_offline.py
	@python3 reasoner/test_recover_offline.py
	@python3 reasoner/test_edge_s2_offline.py

reasoner.loop: ## M5 loop (GPU job): reasoner subgoals -> served GR00T on LIBERO vs flat control -> NFS + tracking — ARGS="[--policy <ckpt>] [--episodes 5] [--dry-run]"
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/reasoner_loop.sh $(ARGS)

reasoner.recover: ## M5 criterion 3 (GPU job): induced failure + success judge + re-plan arms on LIBERO -> NFS + tracking — ARGS="[--episodes 5] [--tasks 0,3] [--arms ...] [--inject teleport|gripper_open] [--judge-every 4] [--dry-run]"
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/reasoner_loop.sh --recover $(ARGS)

reasoner.edge: ## E0(b') (GPU job): judge + re-plan under the Jetson cap on saved recover frames, confusion matrix, co-residency with the capped GR00T server -> NFS + tracking — ARGS="[--limit N] [--no-coresidency] [--overwrite]"
	@GROOT_IMAGE=$(GROOT_IMAGE) $(TRACKING_URI_PASS) bash scripts/reasoner_edge.sh $(ARGS)

reasoner.shell: ## Interactive shell in the reasoner image, NFS mounted
	docker run --rm -it --platform linux/amd64 --gpus all \
		-v /mnt/nas/datasets/brainstack:/data:ro \
		-v /mnt/nas/checkpoints/brainstack:/checkpoints \
		-v /mnt/nas/checkpoints/brainstack/models:/models:ro \
		-e HF_HOME=/checkpoints/hf $(REASONER_IMAGE) bash

tracking.build: ## Build the tracking image (MLflow, CPU-only, NAS-resident)
	docker build --platform linux/amd64 $(OCI_LABELS) \
		-t $(TRACKING_IMAGE) \
		-t $(REGISTRY)/mag/brainstack-tracking:latest \
		tracking/

tracking.up: ## Start the tracking stack HERE (for local verification; it belongs on the NAS)
	cd tracking && docker compose up -d

tracking.down: ## Stop the locally-running tracking stack
	cd tracking && docker compose down

tracking.ping: ## Is the tracking service answering?
	@$(TRACKING_URI_PASS) scripts/track.sh ping

tracking.milestones: ## Publish MILESTONES.md gates M0–M6 to the tracking UI
	@$(TRACKING_URI_PASS) scripts/track.sh milestones

tracking.testrun: ## Log the phase-0 smokes' real metrics, proving the logging path
	@$(TRACKING_URI_PASS) scripts/track.sh --help >/dev/null 2>&1 || true
	@$(TRACKING_URI_PASS) TRACKING_IMAGE=$(TRACKING_IMAGE) \
		docker run --rm --network host \
		-v $(PWD):/repo:ro \
		-v /mnt/nas/checkpoints/brainstack:/checkpoints:ro \
		$(if $(TRACKING_URI),-e TRACKING_URI=$(TRACKING_URI)) -w /repo \
		--entrypoint python $(TRACKING_IMAGE) /repo/scripts/tracking_testrun.py

isaac.check: ## Isaac readiness: versions, backend policy, optional headless scene
	@# READ-ONLY. Inspects the RoboLab environment, never modifies it.
	@ISAAC_PYTHON=$(ISAAC_PYTHON) python3 isaac/isaac_readiness.py $(ARGS)

isaac.build: ## Build brainstack's OWN Isaac Sim 6.0.1 image (python 3.12, isolated)
	@# ~10 GiB pull from nvcr.io on first build. Public image, no NGC key needed.
	docker build --platform linux/amd64 $(OCI_LABELS) \
		-t $(ISAAC_IMAGE) \
		-t $(REGISTRY)/mag/brainstack-isaac:latest \
		isaac/

isaac.check.own: ## Boot the headless scene INSIDE brainstack's own Isaac container (GPU)
	@ISAAC_IMAGE=$(ISAAC_IMAGE) bash scripts/isaac_scene.sh $(ARGS)

isaac.harvest: ## Harvest randomized Z1 sim episodes to NFS in LeRobot v3.0 (GPU); ARGS="--gripper" = 7-joint arm, ARGS="--task pick_place" = language-conditioned pick-and-place
	@ISAAC_IMAGE=$(ISAAC_IMAGE) bash scripts/isaac_harvest.sh $(ARGS)

isaac.eval: ## Closed-loop Z1 push eval (GPU): ARGS="--policy expert|<ckpt> --episodes N --split id|shift [--dry-run]"
	@ISAAC_IMAGE=$(ISAAC_IMAGE) LEROBOT_IMAGE=$(LEROBOT_IMAGE) bash scripts/isaac_eval.sh $(ARGS)

isaac.brain: ## Brain loop on Z1 pick-and-place (GPU): flat GR00T vs reasoner subgoals, mp4 per episode+arm — ARGS="--policy expert|<ckpt> [--per-instruction 5 | --episodes N] [--arms flat,subgoal] [--dry-run]"; plan -> serve -> run -> summary.json + tracked run. ARGS="--policy replay:/data/lerobot/brainstack/z1_sim_pickplace_v0 [--episodes 10]" replays a harvest's recorded actions position-only (success + per-joint tracking error)
	@ISAAC_IMAGE=$(ISAAC_IMAGE) GROOT_IMAGE=$(GROOT_IMAGE) bash scripts/isaac_brain.sh $(ARGS)

isaac.test: ## Offline harvest + pick-and-place + eval + brain-loop checks (LeRobot schema, randomization, experts, eval loop, flat/subgoal runner on fakes) — no GPU
	docker run --rm --platform linux/amd64 $(ISAAC_IMAGE) \
		/opt/brainstack/test_harvest_offline.py
	docker run --rm --platform linux/amd64 $(ISAAC_IMAGE) \
		/opt/brainstack/test_z1_cache_offline.py
	docker run --rm --platform linux/amd64 $(ISAAC_IMAGE) \
		/opt/brainstack/test_eval_offline.py
	docker run --rm --platform linux/amd64 -v $(CURDIR):/repo:ro -e BRAINSTACK_REPO=/repo $(ISAAC_IMAGE) \
		/opt/brainstack/test_pick_place_offline.py
	docker run --rm --platform linux/amd64 -v $(CURDIR):/repo:ro -e BRAINSTACK_REPO=/repo \
		-e BRAINSTACK_REASONER_DIR=/repo/reasoner -e BRAINSTACK_GROOT_DIR=/repo/groot $(ISAAC_IMAGE) \
		/opt/brainstack/test_brain_offline.py
	python3 scripts/test_isaac_harvest_wrapper.py
	python3 scripts/test_isaac_eval_wrapper.py
	python3 scripts/test_isaac_brain_wrapper.py

isaac.shell: ## Interactive shell in brainstack's Isaac image (GPU attached)
	docker run --rm -it --platform linux/amd64 --gpus all \
		--entrypoint bash $(ISAAC_IMAGE)

isaaclab.build: ## Build Isaac Lab v3.0.0-beta2.patch1 FROM brainstack-isaac (sibling image, Sim 6.0.1 unchanged); runs the offline suite as a build gate
	docker build --platform linux/amd64 $(OCI_LABELS) \
		--build-arg ISAAC_IMAGE=$(ISAAC_IMAGE) \
		-t $(ISAACLAB_IMAGE) \
		-t $(REGISTRY)/mag/brainstack-isaaclab:latest \
		isaaclab/

isaaclab.check: ## Isaac Lab check (GPU), headless. Default: the stock Franka lift imports, resets and steps — ARGS="[--num-envs N] [--steps N] [--task ID]". TASK=pour: the Pilot B pour scene at batch 1 (start state saved + restored within 1e-5, scripted pour / miss / no-tilt demos, PLAN.md 4.9 columns; the bead fraction is a FIXTURE) — ARGS="[--seed 0] [--start-state-id ID] [--fixture-bead-fraction 0.5] [--label NAME]". TASK=wipe: the Pilot B wipe scene at batch 1 (start state saved + restored within 1e-5, sliding-force measurement, force 0 after both reset paths, scripted wipe / lift-off / too-hard / too-light demos, PLAN.md 4.9 columns; the force band is a FIXTURE) — ARGS="[--seed 0] [--start-state-id ID] [--fixture-force-band LO,HI] [--label NAME]". TASK=stamp: the T7 stamp scene (held stamp against known loads, tilt-range sweep, scripted press + tilt demos) — ARGS="[--variant flat|round] [--phase all|demos] [--seed 0] [--num-envs 1024] [--label NAME]"
ifeq ($(TASK),pour)
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/pour_check.sh $(ARGS)
else ifeq ($(TASK),wipe)
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/wipe_check.sh $(ARGS)
else ifeq ($(TASK),stamp)
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/stamp_check.sh $(ARGS)
else
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/isaaclab.sh check $(ARGS)
endif

isaaclab.train: ## Isaac Lab RSL-RL training (GPU), logs to /checkpoints/isaaclab/runs — TASK=Isaac-Lift-Cube-Franka-v0 ARGS="--num_envs 4096 --max_iterations 1500"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/isaaclab.sh train --task "$(TASK)" $(ARGS)

isaaclab.eval: ## Isaac Lab RSL-RL checkpoint eval (GPU): N episodes, PLAN.md 4.3 lift post-condition + Wilson 95% CI — ARGS="--checkpoint /checkpoints/isaaclab/runs/.../model_N.pt [--episodes 50] [--seed 1000] [--out ...json]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/isaaclab.sh eval --task "$(TASK)" $(ARGS)

isaaclab.test: ## Offline Isaac Lab checks (no GPU): pairing, torch sm_120, rsl_rl, task registry in-image + wrapper argv on the host
	docker run --rm --platform linux/amd64 $(ISAACLAB_IMAGE) \
		/opt/brainstack-isaaclab/test_isaaclab_offline.py
	python3 isaaclab/test_rollout_offline.py
	docker run --rm --platform linux/amd64 -v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_rollout_offline.py --require-video
	python3 scripts/test_isaaclab_wrapper.py

isaaclab.z1.test: ## Offline Z1 + gripper Isaac Lab checks (no GPU): URDF facts, gripper map, TCP, reachable targets, IK convention, wrapper — host, then the Isaac Lab configs + gym id in the image on the TREE
	python3 isaaclab/test_z1_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_z1_offline.py --require-isaaclab

isaaclab.z1.reach: ## Z1 + gripper diff-IK reach check (GPU): scripted reach to random TCP targets (2 cm / 10 deg), jaw open/close, limits, collision — ARGS="[--num-envs 32] [--rounds 2] [--seed 0] [--label NAME] [--log --task-id t_x]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/z1_reach.sh $(ARGS)

# Synergy primitive envs (Pilot A): Franka transport / tilt of a held object, push / press of an
# unheld one (D41), task-space action. PRIM=transport|tilt|push|press. They run from the TREE (no image rebuild after an edit).
PRIM ?= transport

# Franka IK check: the stock differential-IK term against the corrected one (isaaclab/ik_*.py,
# isaaclab/franka_ik_check.py). The confirmation rule is in isaaclab/ik_lab.py.
isaaclab.ik.test: ## Offline IK checks (no GPU): the check's cases, metrics and confirmation rule, wrapper + tracking argv — host, then ik_actions.offset_jacobian vs a numerical TCP Jacobian (non-identity body orientation), the refusal of a rotated offset and the stock scene's config in the image on the TREE
	python3 isaaclab/test_ik_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_ik_offline.py --require-isaaclab

isaaclab.ik.check: ## Franka IK check (GPU, one job, two runs): stock DifferentialInverseKinematicsAction vs ik_actions.TcpDifferentialIKAction on Isaac-Lift-Cube-Franka-IK-Rel-v0 in free space, same start joints and commands (5 hand poses x 16 commands, open and closed loop), each Jacobian against a numerical TCP Jacobian; prints FRANKA_IK_VERDICT — ARGS="[--seed 0] [--label check] [--terms stock,corrected]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/franka_ik_check.sh $(ARGS)

isaaclab.ik.track: ## Log one finished Franka IK check pair (logs/franka_ik_check_<label>_{stock,corrected}.log) to MLflow synergy/w1/franka-ik-check: git commit, seed, both terms' numbers, the verdict, summary + path artifacts — ARGS="[--label check] [--task-id t_x] [--print]"
	@python3 scripts/franka_ik_track.py $(ARGS)

isaaclab.prim.test: ## Offline primitive-env checks (no GPU): vectorised transport/tilt/push/press scorers vs synergy.primitives (press timer restarts, per-env clocks), tolerance pins, DR partition, wrapper argv — host, then the Isaac Lab configs + torch in the image on the TREE
	python3 isaaclab/test_primitive_envs_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_primitive_envs_offline.py --require-isaaclab
	python3 isaaclab/test_primitive_push_press_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_primitive_push_press_offline.py --require-isaaclab

isaaclab.exec.test: ## Offline checks of the executor's shared observation (synergy/executor/observation.py, priv-v1, 56 values), teacher adapter (isaaclab/executor_teacher.py) and the step-2 distillation / single-primitive eval / tracker (isaaclab/executor_distill*.py, executor_track.py), no GPU: every field, frames and units, the pour mapping on a start state, raw action <-> command, 16-step chunks from a restored state, refusal of calib and test splits, the committed restore tolerances — host, then torch on CPU in the image on the TREE
	python3 isaaclab/test_executor_teacher_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_executor_teacher_offline.py --require-torch
	python3 isaaclab/test_executor_distill_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_executor_distill_offline.py --require-torch

isaaclab.exec.check: ## State-restore fidelity of the teacher adapter (GPU): snapshot, 16 steps, restore, read back, replay, at the reset and after 32 hold steps, plus the rebuilt teacher input against the env's own observation; tolerances committed in isaaclab/executor_teacher.py — PRIM=transport|tilt ARGS="[--num-envs 4096] [--seed 0] [--label NAME]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/executor_check.sh --primitive "$(PRIM)" $(ARGS)

isaaclab.exec.distill: ## Pilot B step 2 (GPU): DAgger of the transport + tilt teachers (sha256 = isaaclab/README.md rows, D36/D37) into ONE executor (D26 defaults), split train -> $$NAS_CHECKPOINTS/isaaclab/executor/distill/<label>/ — ARGS="--teacher transport=/checkpoints/<x>.pt --teacher tilt=/checkpoints/<y>.pt [--label NAME] [--iterations 10] [--chunks 14]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/executor_distill.sh train $(ARGS)

isaaclab.exec.eval: ## The distilled executor alone on one primitive (GPU), val seed 1,000,000 x 4096, scored + off-axis columns like the teachers — PRIM=transport|tilt ARGS="--executor /checkpoints/<x>/executor.pt --executor-sha256 HEX"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/executor_distill.sh eval --primitive "$(PRIM)" $(ARGS)

isaaclab.exec.track: ## Pair the executor's and the teachers' per-episode val files and log ONE MLflow run under synergy/w3/franka-executor (host + scripts/track.sh) — ARGS="--distill <dir>/distill.json --student-transport <json> --student-tilt <json> --teacher-transport <json> --teacher-tilt <json> --wall-s N [--dry-run]"
	python3 isaaclab/executor_track.py $(ARGS)

isaaclab.prim.check: ## Primitive env check (GPU): object held after the reset (>= 95 %), parameters + DR vary, scripted controller reaches them, released object fails — PRIM=transport|tilt|push|press ARGS="[--num-envs 4096] [--seed 0] [--label NAME]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/primitive.sh check --primitive "$(PRIM)" $(ARGS)

isaaclab.prim.train: ## PPO on a primitive env (GPU), hand-written reference reward (reward=handwritten), log std — PRIM=transport|tilt|push|press ARGS="[--num_envs 4096] [--max_iterations 1500] [--seed 42] [--reward handwritten-v2]" (v2 = the reference reward plus one hold term, isaaclab/primitive_reward_v2.py)
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/primitive.sh train --primitive "$(PRIM)" $(ARGS)

isaaclab.prim.eval: ## Score a primitive checkpoint on val (GPU): seed block 1,000,000, last step before the time-out, Wilson 95% CI — PRIM=transport|tilt|push|press ARGS="--checkpoint /checkpoints/isaaclab/runs/.../model_N.pt [--episodes 4096] [--seed 1000000] [--reward handwritten] [--off-axis]"; the hold-still baseline of the off-axis diagnostic (no checkpoint, zero arm action, gripper closed): ARGS="--hold-still"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/primitive.sh eval --primitive "$(PRIM)" $(ARGS)

isaaclab.prim.track: ## Log one finished primitive train + val-eval pair (logs/primitive_{train,eval}_<PRIM>.log) to MLflow synergy/w1/franka-<PRIM>-ref: reward=handwritten, git commit, seed, split, prereg, env steps, GPU-hours, Wilson CI, checkpoint artifacts — PRIM=transport|tilt|push|press ARGS="[--task-id t_x] [--store TEXT] [--print]"; a handwritten-v2 teacher goes to franka-<PRIM>-ref-v2; ARGS="--off-axis" / "--hold-still" log a diagnostic run / its hold-still baseline to franka-<PRIM>-offaxis
	@python3 scripts/primitive_track.py --primitive "$(PRIM)" $(ARGS)

isaaclab.prim.limits: ## Check an off-axis summary against the v2 teachers' pass limits (DECISIONS D33; no GPU): PRIMITIVE_LIMITS_PASS / _FAIL per limit, with the reference teacher and the hold-still baseline beside each number — PRIM=transport|tilt ARGS="--summary offaxis_*.json [--baseline offaxis_holdstill_*.json] [--v1 offaxis_*.json]"; the baseline alone against half of each limit: ARGS="--baseline-only --baseline offaxis_holdstill_*.json" (PRIMITIVE_BASELINE_OK / _STOP); an Eureka checkpoint against the kept hand-written teacher (D48): add --handwritten offaxis_*.json (PRIMITIVE_TEACHER)
	@python3 isaaclab/primitive_limits.py --primitive "$(PRIM)" $(ARGS)

# Contact force for press / wipe: a Franka over a sensored plate (isaaclab/force*.py).
# Measures only: no force band is set here (the prereg band is Alaa's).
isaaclab.force.test: ## Offline contact-force checks (no GPU): normal_force on mocked sensor tensors (filtered, force_matrix_w=None, history), trace analysis, wrapper + tracking argv — host, then torch + the Isaac Lab scene config in the image on the TREE
	python3 isaaclab/test_force_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_force_offline.py --require-isaaclab

isaaclab.force.check: ## Contact-force check (GPU): blocks of known mass on a ContactSensor plate (m*g within 5 %), scripted differential-IK presses at >= 3 depths (force, noise, settle step at physics and env dt) — ARGS="[--num-envs 16] [--seed 0] [--depths 0.0005,0.001,0.002,0.005,0.01] [--label NAME]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/force_check.sh $(ARGS)

isaaclab.force.track: ## Log one finished contact-force check (logs/force_check_<label>.log) to MLflow synergy/w1/force-check: git commit, seed, forces, noise, settle steps, summary + trace artifacts — ARGS="[--label check] [--task-id t_x] [--print]"
	@python3 scripts/force_track.py $(ARGS)

# Pilot B pour scene (isaaclab/pour*.py, isaaclab/postcond.py): a held-out pair, scene checks
# only. The GPU check is `make isaaclab.check TASK=pour`. The bead fraction has no default.
isaaclab.pour.test: ## Offline pour checks (no GPU): success function on hand-built and recorded state fixtures (all in, none in, just above / below a fixture fraction; no fraction raises), start-state draw / save / load / restore errors, post-condition columns (PLAN.md 4.9), wrapper + tracking argv — host, then torch + the Isaac Lab scene config in the image on the TREE
	python3 isaaclab/test_pour_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_pour_offline.py --require-isaaclab

isaaclab.pour.track: ## Log one finished pour scene check (logs/pour_check_<label>.log) to MLflow synergy/w1/pour-scene-check: git commit, seed, start-state id, restore errors, demo outcomes at the FIXTURE fraction (tag result=no), summary + trace artifacts — ARGS="[--label check] [--task-id t_x] [--print]"
	@python3 scripts/pour_track.py $(ARGS)

# Pilot B wipe scene (isaaclab/wipe*.py, isaaclab/postcond.py, isaaclab/force.py): a held-out
# pair, scene checks only. The GPU check is `make isaaclab.check TASK=wipe`. The force band has
# no default.
isaaclab.wipe.test: ## Offline wipe checks (no GPU): success function on hand-built and recorded episodes (79 % vs 81 % of the path in band, force above / below a fixture band; no band raises), start-state draw / save / load / restore errors, press + push post-conditions and PLAN.md 4.9 columns, wrapper + tracking argv — host, then torch + the Isaac Lab scene config in the image on the TREE
	python3 isaaclab/test_wipe_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_wipe_offline.py --require-isaaclab

isaaclab.wipe.track: ## Log one finished wipe scene check (logs/wipe_check_<label>.log) to MLflow synergy/w1/wipe-scene-check: git commit, seed, start-state id, restore errors, reset readings, sliding-force measurements, demo outcomes at the FIXTURE band (tag result=no), summary + trace artifacts — ARGS="[--label check] [--task-id t_x] [--print]"
	@python3 scripts/wipe_track.py $(ARGS)

# T7 stamp scene (isaaclab/stamp*.py): press + tilt, a TRAINING compound. The GPU check is
# `make isaaclab.check TASK=stamp`.
isaaclab.stamp.test: ## Offline T7 stamp checks (no GPU): success needs press and tilt together (force-only, tilt-only, dropped, interrupted fail), the known-load gate, geometry, range rule, seeds, wrapper argv — host, then torch + the Isaac Lab scene config in the image on the TREE
	python3 isaaclab/test_stamp_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_stamp_offline.py --require-isaaclab

isaaclab.stamp.prim: ## Press alone / tilt alone on the held stamp (DECISIONS D49, GPU): MODE=train|eval (PPO teacher with a hand-written reward; val score of a teacher or an executor, Wilson gate 0.85) ARGS="--primitive press|tilt [--checkpoint|--executor /checkpoints/<x>.pt --sha256 HEX]"; MODE=cube|stamp|fit (executor data of both scenes, then one executor per null target) ARGS="--label NAME [--teacher PRIM=PATH[:SHA]]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/stamp_prim.sh "$(MODE)" $(ARGS)

isaaclab.stamp.prim.test: ## Offline checks of the single-primitive stamp envs and their executors (no GPU): gate, episodes, surface starts (Franka kinematics), press and tilt never co-active, data collection, both fits, wrapper argv — host, then torch + the env configs in the image on the TREE
	python3 isaaclab/test_stamp_prim_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_stamp_prim_offline.py --require-isaaclab

isaaclab.push.distill: ## Pilot A push teacher distilled from the scripted push with DAgger (DECISIONS D57, GPU): MODE=expert (the scripted expert alone, scored like a teacher) ARGS="--out /checkpoints/<x>.json [--seed 1000000] [--reseed]"; MODE=train (DAgger on train seeds -> $$NAS_CHECKPOINTS/isaaclab/push_distill/<label>/model_<i>.pt) ARGS="--label NAME"; MODE=select (every checkpoint on the val selection block 1,500,000, select.json names the kept one) ARGS="--label NAME"; the gate run is make isaaclab.prim.eval PRIM=push ARGS="--checkpoint <kept> --checkpoint-sha256 HEX --reward distilled-scripted"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/push_distill.sh "$(MODE)" $(ARGS)

isaaclab.push.distill.test: ## Offline checks of the push distillation (no GPU): the committed schedule, checkpoint rule, gate and split guards, wrapper argv — host; then the batched scripted push against the generator's, the policy adapter, the DAgger rollout and the fit with torch on CPU in the image on the TREE
	python3 isaaclab/test_push_distill_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/isaaclab/test_push_distill_offline.py --require-isaaclab

isaaclab.shell: ## Interactive shell in the Isaac Lab image (GPU attached)
	docker run --rm -it --platform linux/amd64 --gpus all \
		--entrypoint bash $(ISAACLAB_IMAGE)

synergy.test: ## Offline Synergy task generator + statistics (no GPU): splits/leakage, post-conditions, start states, failures, schema, stats.py, status.py (MILESTONES/DECISIONS parsers + env probes), the toy executor / decision model / forward model of notebooks 07-09, the toy loop / edge budget / baseline rows of notebooks 10-12, the Pilot B executor core (synergy/executor/: flow matching, F1/F2/F3, DAgger on a 2-D toy, size report), the Pilot C selector core (synergy/selector/: decision heads, split conformal on calib rows only, coverage report, rule-switch baseline, synthetic rows) and Pilot C's decision rows, calib-size curve and failure rates (D50) — host python3, then in the Isaac Lab image on the TREE with pyarrow (dataset write/read-back) and torch on CPU (executor, selector)
	python3 synergy/test_stats_offline.py
	python3 synergy/test_status_offline.py
	python3 synergy/test_toy_offline.py
	python3 synergy/test_system_offline.py
	python3 synergy/test_synergy_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/synergy/test_synergy_offline.py --require-pyarrow
	python3 synergy/executor/test_executor_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/synergy/executor/test_executor_offline.py --require-torch
	python3 synergy/selector/test_selector_offline.py
	python3 synergy/test_pilot_c_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/synergy/selector/test_selector_offline.py --require-torch

synergy.gen: ## Synergy Phase 0 sample dataset for ONE split on the Franka (GPU) — ARGS="--split train [--episodes 8] [--name p0sample] [--overwrite]"; sharded, both object sizes, resumable: ARGS="--split train --manifest --episodes 200 --name pilotc [--first K] [--shard-size 50] [--families a,b] [--max-shards N]" (same command again = resume)
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/synergy.sh gen $(ARGS)

synergy.compound: ## T7 training compound (press + tilt with a held stamp), one env (GPU): saved held starts, generator episodes, paired SCRIPTED arms, repeated restores; train and val only, compares no operator — ARGS="--split train --name TAG [--starts 8] [--first 0] [--failure-fraction 0.5] [--starts-only]" (--starts-only: save and restore the starts, no episode, no arm)
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/synergy_compound.sh $(ARGS)

synergy.policy: ## A distilled executor on saved T7 starts, one env (GPU): every arm from the same restored start, rows for a later comparison, no success count printed; train and val only — ARGS="--split train|val --starts TAG --name TAG --executor /checkpoints/<x>/executor.pt --sha256 HEX [--arms F1,F2,F3,sequencing,press_only,tilt_only] [--first 0] [--limit N] [--pilot-b]" (TAG of --starts: a synergy.compound --starts-only run; --pilot-b: D61's fixed weights + fusion.npz; "--scripted" instead of --executor / --sha256: the scripted arm only)
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) bash scripts/synergy_policy.sh $(ARGS)

synergy.pilotb: ## Pilot B on T7 (DECISIONS D61; host, numpy, no GPU): the paired table of three finished synergy.policy runs on the same starts, Wilson / paired bootstrap / McNemar, the fixed choice rule, the overlap of the two primitives' commands — ARGS="--dropout DIR --idle DIR --scripted DIR --split val [--out report.json]"
	@python3 synergy/pilot_b.py $(ARGS)

synergy.pilotb.test: ## Offline checks of Pilot B's table and choice rule (host, numpy): the rule's four steps, pairing across runs, dropped starts, failure modes, the trace's cost and overlap numbers
	python3 synergy/test_pilot_b_offline.py

synergy.compound.test: ## Offline checks of the T7 family, held start states and compound evaluator (no GPU): train / val only, press + tilt the only pair, every restored quantity, calib / test refused, fixture rows -> stats.py, wrapper argv — host, then with pyarrow in the Isaac Lab image on the TREE
	python3 synergy/test_compound_offline.py
	python3 synergy/test_pilot_b_offline.py
	docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/synergy/test_compound_offline.py --require-pyarrow

synergy.track: ## Log one finished synergy.gen run (its meta/synergy_run.json) to MLflow synergy/w1/franka-generator: git commit, seeds, split, task_done, failures scheduled / injected, recovery lifts started / completed, cap hits — train and val only — ARGS="--split train [--name p0sample] [--wall-s SEC] [--task-id t_x] [--print]"
	@python3 scripts/synergy_gen_track.py $(ARGS)

synergy.plan: ## Print the manifest a sharded synergy.gen would write (host, no GPU, writes nothing): seeds, families, failures, object sizes, shards, hashes — ARGS="--split train --episodes 200 --name pilotc [--first K] [--shard-size 50] [--families a,b] [--full]"
	@python3 synergy/dataset_manifest.py plan $(ARGS)

synergy.status: ## Which shards of a sharded synergy dataset are sealed / partial / missing (host, no GPU) — NAME=pilotc SPLIT=train
	@python3 synergy/dataset_manifest.py status $(SYNERGY_DATASET_DIR)

synergy.validate: ## Validate a sharded synergy dataset as a whole, from disk (no GPU; Isaac Lab image for pyarrow, tree bind-mounted, dataset read-only): file hashes, seeds, split, object size per seed, held-out pairs; prints counts per family and object size incl. skips — NAME=pilotc SPLIT=train
	@docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(NAS_DATASETS):/data:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/synergy/dataset_manifest.py validate \
		/data/lerobot/brainstack/synergy_franka_$(NAME)_$(SPLIT)

synergy.coactive: ## Check the logged co-active primitive pairs of every synergy dataset under scratch/ and the NAS dataset root against the held-out pairs of compound_split.json (DECISIONS D52; no GPU, Isaac Lab image for pyarrow, data read-only): exit 1 on a held-out pair in train / val / calib or on any test_* dataset — OUT=<dir> (default scratch/coactive) gets coactive_pairs.json
	@mkdir -p $(COACTIVE_OUT)
	@rc=0; docker run --rm --platform linux/amd64 \
		-v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro -v $(CURDIR)/isaac:/opt/brainstack-tree/isaac:ro \
		-v $(CURDIR)/scratch:/scratch:ro -v $(NAS_DATASETS):/data:ro \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/synergy/coactive_audit.py /scratch /data \
		--full --git-commit $$(git rev-parse --short=12 HEAD)$$(git diff --quiet HEAD -- synergy || echo -dirty) \
		> $(COACTIVE_OUT)/coactive_pairs.raw || rc=$$?; \
	grep -v '^\[' $(COACTIVE_OUT)/coactive_pairs.raw > $(COACTIVE_OUT)/coactive_pairs.json; exit $$rc
# (the image's python wrapper prints an "[INFO] Using Python" line on stdout; no JSON line starts with "[")

synergy.selector.pilot: ## Pilot C: train the first selector on a sharded dataset and measure the calib size it needs (GPU, DECISIONS D50): reads train / val / calib only, judged on val -> selector.pt, report.json, predictions.npz — ARGS="--name pilotc-s3 --out /abs/dir [--subsets 500] [--epochs N] [--sizes 7,14,28]"
	@ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) NAS_DATASETS="$(NAS_DATASETS)" bash scripts/selector_pilot.sh $(ARGS)

synergy.selector.track: ## Log one selector pilot's report.json to MLflow synergy/w4/selector-pilot, one run per training seed — ARGS="--report /abs/dir/report.json [--task-id t_x] [--print]"
	@python3 scripts/selector_pilot_track.py $(ARGS)

# Notebooks (objective t_507b2ec6, W8; notebooks/README.md). JupyterLab binds 127.0.0.1:8605
# ONLY (token auth, token in ~/.config/brainstack/notebooks.token, never in git); from the
# laptop: ssh -N -L 8605:127.0.0.1:8605 gpu-worker. Isaac Sim/Kit is never booted in a kernel.
NOTEBOOKS_ENV = NOTEBOOKS_IMAGE=$(NOTEBOOKS_IMAGE) ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) BRAINSTACK_BUILD_LABELS="$(OCI_LABELS)"

notebooks.build: ## Build the notebooks image: jupyterlab + nbclient + papermill + nbstripout FROM brainstack-isaaclab (pins unchanged, asserted)
	@$(NOTEBOOKS_ENV) bash scripts/notebooks.sh build

notebooks: ## Serve JupyterLab on 127.0.0.1:8605 (detached container, token auth, repo mounted at /repo); prints the URL + the laptop SSH tunnel. Stop: make notebooks.stop
	@$(NOTEBOOKS_ENV) bash scripts/notebooks.sh up

notebooks.stop: ## Stop the JupyterLab container
	@$(NOTEBOOKS_ENV) bash scripts/notebooks.sh down

notebooks.status: ## Is JupyterLab up on 127.0.0.1:8605?
	@$(NOTEBOOKS_ENV) bash scripts/notebooks.sh status

notebooks.url: ## Print the JupyterLab URL with the token (do not paste it anywhere public)
	@$(NOTEBOOKS_ENV) bash scripts/notebooks.sh url

notebooks.test: ## Headless FAST run (NB_FULL unset, CPU) of every notebooks/*.ipynb via nbclient in the container; fails on any cell error; + _common.py unit tests + strip check
	@$(NOTEBOOKS_ENV) bash scripts/notebooks.sh test $(ARGS)

notebooks.run: ## Execute ONE notebook headless and archive the executed copy to the NAS — NB=notebooks/<x>.ipynb [NB_FULL=1 (GPU: run it through robolab-job start <name> --gpu)]
	@$(NOTEBOOKS_ENV) $(if $(NB_FULL),NB_FULL=$(NB_FULL)) bash scripts/notebooks.sh run "$(NB)" $(ARGS)

notebooks.strip: ## Strip outputs from every notebook under notebooks/ in place (host python3, stdlib)
	@python3 notebooks/nbstrip.py --in-place notebooks

notebooks.strip.check: ## Fail if any committed-to-be notebook under notebooks/ carries outputs or execution counts (host python3, stdlib)
	@python3 notebooks/nbstrip.py --check notebooks

notebooks.gitfilter: ## Install the local git clean filter so `git add notebooks/*.ipynb` stages stripped notebooks (.gitattributes names it; the filter lives in .git/config)
	git config --local filter.nbstripout.clean "python3 notebooks/nbstrip.py --filter"
	git config --local filter.nbstripout.smudge cat
	git config --local filter.nbstripout.required true
	git config --local diff.ipynb.textconv "python3 notebooks/nbstrip.py --textconv"

notebooks.shell: ## Interactive shell in the notebooks image, repo mounted, no GPU
	docker run --rm -it --platform linux/amd64 -v $(CURDIR):/repo -w /repo \
		--entrypoint bash $(NOTEBOOKS_IMAGE)

# Eureka harness (PLAN.md 4.4, S0 W2; eureka/README.md). gen talks to the LLM (no GPU job);
# train/full are GPU jobs: robolab-job start <name> --gpu --dir <repo> -- make eureka.train ARGS=...
EUREKA_TREE_MOUNTS = -v $(CURDIR)/eureka:/opt/brainstack-tree/eureka:ro \
	-v $(CURDIR)/isaaclab:/opt/brainstack-tree/isaaclab:ro -v $(CURDIR)/synergy:/opt/brainstack-tree/synergy:ro

eureka.test: ## Offline Eureka harness tests (no GPU, no LLM): cache, D2 LLM resolution, outbound guard, ledger + hard stop, 8x3 loop on fixtures — host, then fixture rewards on torch in the Isaac Lab image (TREE)
	python3 eureka/test_eureka_offline.py
	docker run --rm --platform linux/amd64 $(EUREKA_TREE_MOUNTS) \
		$(ISAACLAB_IMAGE) /opt/brainstack-tree/eureka/test_eureka_offline.py --require-torch

eureka.gen: ## Eureka: LLM writes the round's reward candidates into the cache (LLM per D2, no GPU job) — ARGS="--run NAME --round R [--primitive lift|transport|tilt|push|press]" (the primitive is fixed at round 1 and read from the run afterwards)
	python3 eureka/harness.py gen $(ARGS)

eureka.train: ## Eureka: proxy PPO + val fitness per candidate on the run's primitive (GPU job; refuses while the :8402 LLM is up; GPU-hours booked under that primitive) — ARGS="--run NAME --round R [--only I] [--dry-run]"
	ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) python3 eureka/harness.py train $(ARGS)

eureka.select: ## Eureka: best candidate over the rounds by val success — ARGS="--run NAME"
	python3 eureka/harness.py select $(ARGS)

eureka.full: ## Eureka: winner at the stock 147,456,000 env steps + make isaaclab.eval (lift) or the val eval of scripts/primitive.sh (transport, tilt, push, press) (GPU job) — ARGS="--run NAME [--dry-run]"
	ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) python3 eureka/harness.py full $(ARGS)

eureka.stock: ## Eureka: the STOCK reward through the same trainer + PPO config as the candidates (H3 like for like, D13; GPU job); on a transport / tilt / push / press run = the hand-written reference, labelled reward=handwritten, never Eureka or H3 evidence (D19) — ARGS="--run NAME [--mode full|proxy] [--dry-run]"
	ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) python3 eureka/harness.py stock $(ARGS)

eureka.report: ## Eureka: report.{json,md} (rounds, GPU-hours, cache hashes, success + Wilson); --log -> MLflow synergy/w2/eureka-<primitive> — ARGS="--run NAME [--log]"
	python3 eureka/harness.py report $(ARGS)

eureka.status: ## Eureka: run state + GPU-hours of the run's primitive — ARGS="--run NAME"; ledger: python3 eureka/harness.py ledger --primitive lift|transport|tilt|push|press
	python3 eureka/harness.py status $(ARGS)

wm.build: ## Build the worldmodels image (V-JEPA 2 + Cosmos 3)
	docker build --platform linux/amd64 $(OCI_LABELS) \
		--build-arg BASE_IMAGE=$(BASE_IMAGE) \
		-t $(WORLDMODELS_IMAGE) \
		-t $(REGISTRY)/mag/brainstack-worldmodels:latest \
		worldmodels/

wm.smoke.vjepa2: ## V-JEPA 2: one imagined latent rollout from a single image -> NFS
	@scripts/wm_smoke.sh vjepa2 $(ARGS)

wm.smoke.cosmos: ## Cosmos 3: one image+prompt rollout -> NFS (needs the GPU)
	@scripts/wm_smoke.sh cosmos $(ARGS)

wm.shell: ## Interactive shell in the worldmodels image, NFS mounted
	docker run --rm -it --platform linux/amd64 --gpus all \
		-v /mnt/nas/datasets/brainstack:/data \
		-v /mnt/nas/checkpoints/brainstack:/checkpoints \
		-v /mnt/nas/checkpoints/brainstack/models:/models:ro \
		-e HF_HOME=/checkpoints/hf -e WM_OUTPUT_DIR=/checkpoints/worldmodels \
		$(WORLDMODELS_IMAGE) bash

lerobot.eval: ## Closed-loop LIBERO eval of SmolVLA (GPU) -> success rate + tracking
	@LEROBOT_IMAGE=$(LEROBOT_IMAGE) $(TRACKING_URI_PASS) \
		bash scripts/lerobot_eval.sh $(ARGS)

lerobot.train: ## Train a LeRobot policy (GPU) -> checkpoint + tracking. Default: fine-tune SmolVLA on lerobot/libero (--dataset-root + --dataset-features = a Z1 harvest). POLICY=act: ACT from scratch on ONE suite (no language input; default --suite libero_spatial) -> /checkpoints/phase0-lerobot/act-libero; ARGS="--resume" continues a run
	@LEROBOT_IMAGE=$(LEROBOT_IMAGE) $(TRACKING_URI_PASS) $(if $(POLICY),TRAIN_POLICY_TYPE=$(POLICY)) \
		bash scripts/lerobot_train.sh $(ARGS)

wm.rollout.sim: ## World-model rollout conditioned on a HARVESTED SIM FRAME (GPU)
	@$(TRACKING_URI_PASS) bash scripts/wm_sim_rollout.sh $(ARGS)

lerobot.shell: ## Interactive shell in the phase0-lerobot image, NFS mounted
	docker run --rm -it --platform linux/amd64 --gpus all \
		-v /mnt/nas/datasets/brainstack:/data \
		-v /mnt/nas/checkpoints/brainstack:/checkpoints \
		-v /mnt/nas/checkpoints/brainstack/models:/models:ro \
		-e HF_LEROBOT_HOME=/data/lerobot -e HF_HOME=/checkpoints/hf \
		-e OUTPUT_DIR=/checkpoints/phase0-lerobot -e MUJOCO_GL=egl \
		$(LEROBOT_IMAGE) bash

# Whole-project docker targets. Per-image builds stay `<stack>.build`; these are the
# aggregate entry points. docker.build is the CPU tool/service images only (minutes);
# docker.build.all adds the GPU stacks in dependency order (hours uncached, ~200 GiB).
DOCKER_IMAGES_ENV = BASE_IMAGE=$(BASE_IMAGE) LEROBOT_IMAGE=$(LEROBOT_IMAGE) OPENVLA_IMAGE=$(OPENVLA_IMAGE) \
	WORLDMODELS_IMAGE=$(WORLDMODELS_IMAGE) GROOT_IMAGE=$(GROOT_IMAGE) REASONER_IMAGE=$(REASONER_IMAGE) \
	ISAAC_IMAGE=$(ISAAC_IMAGE) ISAACLAB_IMAGE=$(ISAACLAB_IMAGE) NOTEBOOKS_IMAGE=$(NOTEBOOKS_IMAGE) \
	TRACKING_IMAGE=$(TRACKING_IMAGE) MODELS_IMAGE=$(MODELS_IMAGE) TEX_IMAGE=$(TEX_IMAGE) DEV_IMAGE=$(DEV_IMAGE)

docker.build: models.build tracking.build dev.build ## Build the CPU-only tool/service images: brainstack-models, -tracking, -dev, -tex (no GPU, minutes)
	$(MAKE) -C paper/abstract image IMAGE=$(TEX_IMAGE) BUILD_LABELS="$(OCI_LABELS)"

docker.build.all: base.build lerobot.build openvla.build wm.build groot.build reasoner.build isaac.build isaaclab.build notebooks.build docker.build ## Build EVERY image in dependency order (base -> stacks, isaac -> isaaclab -> notebooks, then the CPU images); hours when uncached

docker.smoke: ## Per built image, no GPU / no network: run its basic command (exit 0) + scan env, history and filesystem for baked secrets; un-built image = SKIP — ARGS="[--only models,tracking] [--no-fs-scan] [--strict-labels]"
	@$(DOCKER_IMAGES_ENV) python3 scripts/docker_smoke.py $(ARGS)

docker.images: ## List the brainstack images: size, user, git revision label, build date
	@$(DOCKER_IMAGES_ENV) python3 scripts/docker_smoke.py --list

nas.dirs: ## Create this project's subpaths on the NFS mounts
	@set -e; for d in "$(NAS_PROJECTS)" "$(NAS_DATASETS)" "$(NAS_CHECKPOINTS)"; do \
		mkdir -p "$$d" && echo "ok   $$d"; \
	done

gitea.push: ## Push to Gitea — FOR A HUMAN TO RUN, agents must never push
	@echo "Agents must not run this target; remotes are the human's to manage."
	@echo
	@echo "  1. Create the repo in Gitea: $(GITEA_REMOTE)"
	@echo "  2. git remote set-url origin $(GITEA_REMOTE)   # already configured"
	@echo "  3. git push -u origin main"
	@echo
	@echo "Credentials come from ~/.config/robolab/git-credentials."
	@echo "Never inline a token into the remote URL."
