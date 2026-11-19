#!/usr/bin/env python3
"""Repo-level lint — the checks no Python or shell linter does. Part of `make lint`.

  shell      every tracked *.sh parses (`bash -n`)
  secrets    .env is git-ignored and untracked; no tracked file is named like a credential;
             no token-shaped string in a tracked file (the same shapes `make docker.smoke`
             looks for inside the images); .env.example leaves every credential key empty
  makefile   every documented target (`name: ## help`) is in .PHONY, every .PHONY name
             has a rule, and target names follow `stack.verb[.detail]` in lower case
  docs       every repo path and every `make <target>` that ARCHITECTURE.md names exists

One PASS/FAIL line per check on stdout, details indented under a FAIL. Exit 1 iff a check
failed, 2 on usage errors. Host python3, stdlib only, no docker, no network.

  python3 scripts/repo_lint.py [--only shell,secrets,makefile,docs]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docker_smoke import SECRET_ENV_NAME, SECRET_SHAPES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

# Tracked files that contain secret SHAPES on purpose.
SECRET_SCAN_SKIP = (
    "scratch/t_b7fe1339/bad_fixture/",  # the negative fixture docker.smoke must reject
    "eureka/test_eureka_offline.py",  # strings the Eureka outbound guard must refuse
)
# File names that are credentials by construction. `.env.example` is the one allowed dotenv.
CREDENTIAL_NAME = re.compile(
    r"(^|/)(\.env(\..+)?|\.netrc|\.git-credentials|git-credentials|hf-token|ngc-api-key"
    r"|id_rsa|id_ed25519|id_ecdsa|[^/]+\.pem|[^/]+\.key)$"
)
CREDENTIAL_NAME_ALLOW = {".env.example"}
TARGET_NAME = re.compile(r"^[a-z0-9]+(\.[a-z0-9_]+)*$")
DOC = "ARCHITECTURE.md"

COLOR = {"PASS": "\033[32m", "FAIL": "\033[31m"}


def git(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *argv], cwd=REPO_ROOT, capture_output=True, text=True)


def tracked() -> list[str]:
    cp = git("ls-files", "-z")
    if cp.returncode != 0:
        raise SystemExit(f"repo_lint: not a git checkout ({cp.stderr.strip()})")
    return [f for f in cp.stdout.split("\0") if f and (REPO_ROOT / f).is_file()]


def check_shell(files: list[str]) -> tuple[str, list[str]]:
    scripts = [f for f in files if f.endswith(".sh")]
    bad = []
    for f in scripts:
        cp = subprocess.run(["bash", "-n", f], cwd=REPO_ROOT, capture_output=True, text=True)
        if cp.returncode != 0:
            bad.append(
                f"{f}: {cp.stderr.strip().splitlines()[-1] if cp.stderr.strip() else 'bash -n failed'}"
            )
    return f"{len(scripts)} tracked shell scripts parse (bash -n)", bad


def check_secrets(files: list[str]) -> tuple[str, list[str]]:
    bad = []
    if ".env" in files:
        bad.append(".env is tracked by git")
    if git("check-ignore", "-q", ".env").returncode != 0:
        bad.append(".gitignore does not cover .env")
    for f in files:
        if (
            CREDENTIAL_NAME.search(f)
            and f not in CREDENTIAL_NAME_ALLOW
            and not f.startswith(SECRET_SCAN_SKIP)
        ):
            bad.append(f"{f}: a credential-named file is tracked")
    scanned = 0
    for f in files:
        if f.startswith(SECRET_SCAN_SKIP):
            continue
        try:
            text = (REPO_ROOT / f).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: nothing a text scan can say
        scanned += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in SECRET_SHAPES.items():
                # The value is never echoed: file, line and the kind of secret only.
                if rx.search(line) and "repo-lint: allow-secret-shape" not in line:
                    bad.append(f"{f}:{lineno}: {label} pattern")
    example = REPO_ROOT / ".env.example"
    if not example.is_file():
        bad.append(".env.example is missing")
    else:
        for lineno, line in enumerate(example.read_text().splitlines(), 1):
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#") and SECRET_ENV_NAME.search(key) and value.strip():
                bad.append(f".env.example:{lineno}: {key} has a value; credential keys stay empty")
    return (
        f".env ignored + untracked, no credential in {scanned} tracked text files, .env.example clean",
        bad,
    )


def makefile_targets() -> tuple[set[str], set[str], set[str]]:
    """(targets with a rule, targets with a ## help text, names in .PHONY)."""
    text = (REPO_ROOT / "Makefile").read_text().replace("\\\n", " ")
    rules, documented, phony = set(), set(), set()
    for line in text.splitlines():
        if line.startswith(".PHONY:"):
            phony.update(line.split(":", 1)[1].split())
            continue
        m = re.match(r"^([A-Za-z0-9._-]+)\s*:(?!=)(.*)$", line)
        if m:
            rules.add(m.group(1))
            if "## " in m.group(2):
                documented.add(m.group(1))
    return rules, documented, phony


def check_makefile(_files: list[str]) -> tuple[str, list[str]]:
    rules, documented, phony = makefile_targets()
    bad = [f"{t}: documented target missing from .PHONY" for t in sorted(documented - phony)]
    bad += [f"{t}: in .PHONY but has no rule" for t in sorted(phony - rules)]
    bad += [
        f"{t}: target name is not lower-case stack.verb[.detail]"
        for t in sorted(documented)
        if not TARGET_NAME.match(t)
    ]
    return f"{len(documented)} documented make targets, all .PHONY, names consistent", bad


def check_docs(files: list[str]) -> tuple[str, list[str]]:
    doc = REPO_ROOT / DOC
    if not doc.is_file():
        return DOC, [f"{DOC} is missing"]
    rules, _, _ = makefile_targets()
    tops = {f.split("/", 1)[0] for f in files}
    bad, paths, targets = [], 0, 0
    for lineno, line in enumerate(doc.read_text().splitlines(), 1):
        for span in re.findall(r"`([^`\n]+)`", line):
            for target in re.findall(r"\bmake ([A-Za-z0-9][A-Za-z0-9._-]*)", span):
                if target.endswith("."):
                    continue  # `make isaac.<verb>` / `make groot.{a,b}`: a pattern, not a target
                targets += 1
                if target not in rules:
                    bad.append(f"{DOC}:{lineno}: `make {target}` is not a Makefile target")
            if span.startswith("make ") or " " in span or any(c in span for c in "<>*{}$=|"):
                continue  # a command line or a pattern, not one literal path
            candidate = span.rstrip("/").split(":", 1)[0]
            if candidate.split("/", 1)[0] not in tops or candidate.startswith(("/", "~")):
                continue  # not a repo-relative path (an image name, a host path, an identifier)
            paths += 1
            if not (REPO_ROOT / candidate).exists():
                bad.append(f"{DOC}:{lineno}: `{span}` does not exist in the repo")
    return f"{DOC}: {paths} repo paths and {targets} make targets it names all exist", bad


CHECKS = {
    "shell": check_shell,
    "secrets": check_secrets,
    "makefile": check_makefile,
    "docs": check_docs,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="", help="comma-separated subset of: " + ", ".join(CHECKS))
    args = ap.parse_args(argv)
    names = [n for n in args.only.split(",") if n] or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        print(
            f"unknown check(s): {', '.join(unknown)} (known: {', '.join(CHECKS)})", file=sys.stderr
        )
        return 2
    files = tracked()
    failed = 0
    for name in names:
        summary, bad = CHECKS[name](files)
        verdict = "FAIL" if bad else "PASS"
        failed += bool(bad)
        print(
            f"{COLOR[verdict]}{verdict}\033[0m  {name}: {summary if not bad else f'{len(bad)} problem(s)'}",
            flush=True,
        )
        for line in bad[:40]:
            print(f"      {line}")
        if len(bad) > 40:
            print(f"      ... and {len(bad) - 40} more")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
