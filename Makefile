# brainstack — task runner
#
# `make verify` is the one target that must always work. The rest are stubs that
# later phases fill in; they exit 0 with a clear "not implemented yet" message so
# nothing downstream mistakes a stub for a failure.

SHELL := /bin/bash
.DEFAULT_GOAL := help

# NFS subpaths owned by this project (see ENVIRONMENT.md)
NAS_PROJECTS   ?= /mnt/nas/projects/code/brainstack
NAS_DATASETS   ?= /mnt/nas/datasets/brainstack
NAS_CHECKPOINTS?= /mnt/nas/checkpoints/brainstack

GITEA_REMOTE   ?= https://github.com/Alaa-Maghrabi/brainstack.git

STACKS := phase0-lerobot worldmodels isaac groot tracking

.PHONY: help verify smoke models.pull nas.dirs gitea.push

help: ## List available targets
	@echo "brainstack — targets:"
	@grep -hE '^[a-zA-Z0-9._-]+:.*?## ' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

verify: ## Check the environment: repo layout, NFS mounts, GPU / Blackwell constraints
	@scripts/verify.sh

smoke: ## End-to-end smoke test across the stacks (stub until phase 1)
	@echo "make smoke: not implemented yet."
	@echo "  Phase 1 wires this to a LeRobot capture -> dataset -> replay round trip."
	@echo "  See README.md for the phase roadmap."

models.pull: ## Fetch model weights onto NFS (stub until phase 2)
	@echo "make models.pull: not implemented yet."
	@echo "  Phase 2 pulls world-model and GR00T weights into $(NAS_CHECKPOINTS)."
	@echo "  Weights never land in git — they go to NFS."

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
