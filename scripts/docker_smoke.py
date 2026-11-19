#!/usr/bin/env python3
"""make docker.smoke — every brainstack image answers its basic command and carries no secret.

For each image in the table below (names follow the Makefile's ?= defaults and are
overridden the same way, through the environment):

  smoke    `docker run --rm --network none` of the image's basic command (a --help or a
           version/import line) must exit 0. No GPU, no network, no NFS.
  labels   the image has an OCI title; revision/created are reported (they are stamped
           by `make <stack>.build` — an image built before that prints "unstamped",
           which only fails with --strict-labels).
  secrets  (a) no env var named like a credential has a value in the image config,
           (b) no token-shaped string, and none of THIS host's real secrets (.env,
           ~/.config/robolab/{hf-token,ngc-api-key}), appears in the image config or in
           `docker history --no-trunc` (build args and RUN lines land there),
           (c) no credential file (.netrc, git-credentials, a Hugging Face token, an ssh
           private key...) exists in the image filesystem, and no .env* file in it
           assigns a value to a credential-named key.
           Host secret VALUES are only ever compared, never printed.

One PASS/FAIL line per image, SKIP when it is not built (a skip is not a failure, same
rule as `make test`). Exit 1 iff an image that was checked failed; 2 on usage errors.

  python3 scripts/docker_smoke.py [--only models,tracking] [--no-fs-scan] [--strict-labels]
  python3 scripts/docker_smoke.py --list

Host python3, stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# name -> (env var, default tag, build target, docker-run options, command).
# The command is argv AFTER the image; "--entrypoint" in the options replaces an image
# ENTRYPOINT that would otherwise boot something heavy (Kit, isaaclab.sh).
_TORCH = "import torch, sys; print('python', sys.version.split()[0], '| torch', torch.__version__)"
IMAGES: dict[str, tuple[str, str, str, list[str], list[str]]] = {
    "base": ("BASE_IMAGE", "brainstack-base:latest", "base.build", [],
             ["python", "-c", _TORCH]),
    "lerobot": ("LEROBOT_IMAGE", "brainstack-lerobot:latest", "lerobot.build", [],
                ["python", "/opt/brainstack/smoke_smolvla.py", "--help"]),
    "openvla": ("OPENVLA_IMAGE", "brainstack-openvla:latest", "openvla.build", [],
                ["python", "/opt/brainstack/smoke_openvla.py", "--help"]),
    "worldmodels": ("WORLDMODELS_IMAGE", "brainstack-worldmodels:latest", "wm.build", [],
                    ["python", "/opt/brainstack/smoke_vjepa2.py", "--help"]),
    "groot": ("GROOT_IMAGE", "brainstack-groot:latest", "groot.build", [],
              ["python", "/opt/brainstack/smoke_groot.py", "--help"]),
    "reasoner": ("REASONER_IMAGE", "brainstack-reasoner:latest", "reasoner.build", [],
                 ["python", "/opt/brainstack/smoke_reasoner.py", "--help"]),
    "isaac": ("ISAAC_IMAGE", "brainstack-isaac:latest", "isaac.build",
              ["--entrypoint", "/isaac-sim/python.sh"],
              ["-c", "import numpy, pandas, pyarrow, sys; print('python', sys.version.split()[0], "
                     "'| numpy', numpy.__version__, '| pyarrow', pyarrow.__version__)"]),
    "isaaclab": ("ISAACLAB_IMAGE", "brainstack-isaaclab:latest", "isaaclab.build",
                 ["--entrypoint", "/isaac-sim/python.sh"], ["-c", _TORCH]),
    "notebooks": ("NOTEBOOKS_IMAGE", "brainstack-notebooks:latest", "notebooks.build", [],
                  ["-m", "jupyterlab", "--version"]),
    "tracking": ("TRACKING_IMAGE", "brainstack-tracking:latest", "tracking.build", [],
                 ["mlflow", "--version"]),
    # The puller's entrypoint is the bind-mounted /repo/scripts/models_pull.py.
    "models": ("MODELS_IMAGE", "brainstack-models:latest", "models.build",
               ["-v", f"{REPO_ROOT}:/repo:ro"], ["--help"]),
    "tex": ("TEX_IMAGE", "brainstack-tex:latest", "docker.build", [],
            ["latexmk", "-version"]),
    # The lint/format toolbox behind `make lint` / `make format` (docker/dev.Dockerfile).
    "dev": ("DEV_IMAGE", "brainstack-dev:latest", "dev.build", [],
            ["ruff", "--version"]),
}

SECRET_ENV_NAME = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|CREDENTIAL|PRIVATE_KEY", re.I)
# Env names that match the pattern above but are not credentials.
ENV_NAME_ALLOW = {"GPG_KEY"}  # python:*-slim publishes the release signing key ID
SECRET_SHAPES = {
    "hugging face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "NGC/NVIDIA api key": re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}"),
    "github token": re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{30,}\b"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "credential in a URL": re.compile(r"https?://[^/\s:@]+:[^/\s:@]+@"),
}
HOST_SECRET_KEYS = ("HF_TOKEN", "NGC_API_KEY", "GITEA_TOKEN")
HOST_SECRET_FILES = {"HF_TOKEN": "hf-token", "NGC_API_KEY": "ngc-api-key"}

# Credential FILES, searched on the image's own filesystem only (-xdev; /proc /sys /dev
# pruned). Two rules:
#   name     a .netrc, git-credentials, hub token or ssh private key has no reason to be
#            in an image — its presence alone fails.
#   dotenv   upstream projects ship harmless .env files (Isaac Lab's docker/.env.base is
#            compose settings), so a .env* file fails only when it ASSIGNS a value to a
#            credential-named key. The value itself is never printed.
FS_SCAN = r"""
find / -xdev \( -path /proc -o -path /sys -o -path /dev \) -prune -o -type f \( \
     -name .netrc -o -name .git-credentials -o -name git-credentials \
  -o -name hf-token -o -name ngc-api-key \
  -o -name id_rsa -o -name id_ed25519 -o -name id_ecdsa \
  -o -path '*/huggingface/token' -o -path '*/huggingface/stored_tokens' \
  -o -path '*/.docker/config.json' -o -path '*/.ngc/config' \
  \) -print 2>/dev/null | sed 's/^/name /'
find / -xdev \( -path /proc -o -path /sys -o -path /dev \) -prune -o -type f \
  \( -name .env -o -name '.env.*' \) -print 2>/dev/null |
while IFS= read -r f; do
  if grep -Eiq '^[[:space:]]*(export[[:space:]]+)?[A-Za-z0-9_]*(TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|CREDENTIAL)[A-Za-z0-9_]*[[:space:]]*=[[:space:]]*[^[:space:]#]' "$f" 2>/dev/null
  then echo "dotenv $f"; fi
done
exit 0
"""
FS_RULE = {"name": "credential file in the image",
           "dotenv": "dotenv file with a credential value in the image"}

COLOR = {"PASS": "\033[32m", "FAIL": "\033[31m", "SKIP": "\033[33m"}


def say(verdict: str, text: str) -> None:
    print(f"{COLOR[verdict]}{verdict}\033[0m  {text}", flush=True)


def docker(*argv: str, timeout: int = 600) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *argv], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, 124, "", f"timed out after {timeout}s")


def inspect(tag: str) -> dict | None:
    cp = docker("image", "inspect", tag, timeout=60)
    if cp.returncode != 0:
        return None
    return json.loads(cp.stdout)[0]


def host_secrets() -> dict[str, str]:
    """This host's real secret values, to look for inside the images. Never printed."""
    found: dict[str, str] = {}
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(errors="replace").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key in HOST_SECRET_KEYS:
                found[key] = value.strip().strip("'\"")
    for key in HOST_SECRET_KEYS:
        if os.environ.get(key):
            found[key] = os.environ[key]
    for key, name in HOST_SECRET_FILES.items():
        path = Path.home() / ".config" / "robolab" / name
        if not found.get(key) and path.is_file() and os.access(path, os.R_OK):
            found[key] = path.read_text(errors="replace").strip()
    # A short value would match by accident; a real token is far longer than 12.
    return {k: v for k, v in found.items() if len(v) >= 12}


def scan_text(text: str, secrets: dict[str, str]) -> list[str]:
    hits = [f"{label} pattern" for label, rx in SECRET_SHAPES.items() if rx.search(text)]
    hits += [f"the host's {key} value" for key, value in secrets.items() if value in text]
    return hits


def check_secrets(tag: str, meta: dict, secrets: dict[str, str], fs_scan: bool) -> list[str]:
    problems: list[str] = []
    config = meta.get("Config") or {}
    for entry in config.get("Env") or []:
        name, _, value = entry.partition("=")
        if SECRET_ENV_NAME.search(name) and value and name not in ENV_NAME_ALLOW:
            problems.append(f"env {name} has a value baked in")
    for hit in scan_text(json.dumps(config), secrets):
        problems.append(f"image config contains {hit}")
    # `image history`, not `history`: the lab's lane docker shim only allows the former.
    history = docker("image", "history", "--no-trunc", "--format", "{{.CreatedBy}}", tag, timeout=120)
    if history.returncode != 0:
        problems.append(f"docker history failed: {history.stderr.strip()[:200]}")
    for hit in scan_text(history.stdout, secrets):
        problems.append(f"build history contains {hit}")
    if fs_scan:
        cp = docker("run", "--rm", "--network", "none", "--platform", "linux/amd64", "--user", "0",
                    "--entrypoint", "sh", tag, "-c", FS_SCAN, timeout=900)
        if cp.returncode != 0:
            problems.append(f"filesystem scan did not run (exit {cp.returncode}): {cp.stderr.strip()[:200]}")
        for line in cp.stdout.splitlines():
            rule, _, path = line.strip().partition(" ")
            if rule in FS_RULE and path:
                problems.append(f"{FS_RULE[rule]}: {path}")
    return problems


def check(name: str, args: argparse.Namespace, secrets: dict[str, str]) -> str:
    env, default, target, run_opts, command = IMAGES[name]
    tag = os.environ.get(env) or default
    meta = inspect(tag)
    if meta is None:
        say("SKIP", f"{name}: {tag} not built yet (make {target})")
        return "SKIP"
    config = meta.get("Config") or {}
    labels = config.get("Labels") or {}
    problems: list[str] = []

    cp = docker("run", "--rm", "--network", "none", "--platform", "linux/amd64", *run_opts, tag, *command)
    output = (cp.stdout + cp.stderr).strip()
    if cp.returncode != 0:
        problems.append(f"basic command exited {cp.returncode}")
    # The line worth quoting: argparse's usage line, else the last line (the pytorch base
    # prints a banner first, so the first line says nothing).
    lines = [line.strip() for line in output.splitlines() if line.strip()] or ["(no output)"]
    first = next((line for line in lines if line.startswith("usage:")), lines[-1])

    if not labels.get("org.opencontainers.image.title"):
        problems.append("no org.opencontainers.image.title label")
    revision = labels.get("org.opencontainers.image.revision")
    if not revision and args.strict_labels:
        problems.append(f"no org.opencontainers.image.revision label (rebuild: make {target})")

    problems += check_secrets(tag, meta, secrets, not args.no_fs_scan)

    user = config.get("User") or "root"
    detail = (f"{name}: {tag} — `{' '.join(command)[:60]}` exit {cp.returncode} [{first[:70]}] · "
              f"user {user} · rev {revision[:12] if revision else 'unstamped'} · "
              f"secrets: env/history{'' if args.no_fs_scan else '/filesystem'} clean")
    if problems:
        say("FAIL", f"{name}: {tag} — " + "; ".join(problems))
        if cp.returncode != 0:
            print("\n".join("    " + line for line in output.splitlines()[-15:]))
        return "FAIL"
    say("PASS", detail)
    return "PASS"


def list_images() -> int:
    print(f"{'image':<32} {'size':>9}  {'user':<12} {'revision':<13} created")
    for name, (env, default, target, _, _) in IMAGES.items():
        tag = os.environ.get(env) or default
        meta = inspect(tag)
        if meta is None:
            print(f"{tag:<32} {'-':>9}  not built (make {target})")
            continue
        config = meta.get("Config") or {}
        labels = config.get("Labels") or {}
        size = f"{meta.get('Size', 0) / 2**30:.2f}GiB"
        revision = (labels.get("org.opencontainers.image.revision") or "unstamped")[:12]
        created = labels.get("org.opencontainers.image.created") or str(meta.get("Created", "?"))[:19]
        print(f"{tag:<32} {size:>9}  {(config.get('User') or 'root'):<12} {revision:<13} {created}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma-separated image names: " + ",".join(IMAGES))
    ap.add_argument("--no-fs-scan", action="store_true",
                    help="skip the in-container credential-file search (the slow part on the 30-50 GiB images)")
    ap.add_argument("--strict-labels", action="store_true",
                    help="fail an image with no org.opencontainers.image.revision label")
    ap.add_argument("--list", action="store_true", help="list the images (size, user, revision) and exit")
    args = ap.parse_args(argv)

    if args.list:
        return list_images()
    names = [n for n in args.only.split(",") if n] or list(IMAGES)
    unknown = [n for n in names if n not in IMAGES]
    if unknown:
        print(f"unknown image name(s): {', '.join(unknown)} (known: {', '.join(IMAGES)})", file=sys.stderr)
        return 2
    if docker("info", timeout=60).returncode != 0:
        print("docker is not usable from this shell", file=sys.stderr)
        return 2

    secrets = host_secrets()
    print(f"docker.smoke: {len(names)} image(s); comparing against {len(secrets)} host secret value(s) "
          f"({', '.join(sorted(secrets)) or 'none found'})")
    results = [check(name, args, secrets) for name in names]
    counts = {v: results.count(v) for v in ("PASS", "FAIL", "SKIP")}
    print(f"docker.smoke: {counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['SKIP']} SKIP")
    if counts["PASS"] == 0 and counts["FAIL"] == 0:
        print("docker.smoke: nothing was checked — no image is built", file=sys.stderr)
        return 1
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
