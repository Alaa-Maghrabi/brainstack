#!/usr/bin/env python3
"""Fetch the weights and datasets in models/manifest.yaml onto the NFS store.

Design rules, in priority order:

1. **Never hang.** Every network call has a timeout. A gated repo, a dead DNS or
   a revoked token has to produce a printed diagnosis in seconds, not a stalled
   terminal.
2. **Idempotent.** A completed download leaves a receipt next to the weights. A
   re-run with a matching repo + revision + file list skips without touching the
   network.
3. **Say what to do next.** "Access denied" is useless on its own; every blocked
   entry prints the exact page to request access on, and whether the problem is a
   missing token or an unapproved one.
4. **The manifest is the source of truth.** Adding a model means editing YAML,
   never this file.

Exit codes:
    0  every requested entry is on disk
    1  at least one requested entry is missing (blocked, failed, or interrupted)
    2  usage / manifest error
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

# Bound every hub call. Without this a flaky CDN can stall the whole run.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

RECEIPT = ".brainstack-receipt.json"
NET_TIMEOUT = 30

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def ok(msg: str) -> None:
    print(f"  {c('32', 'ok')}      {msg}")


def skip(msg: str) -> None:
    print(f"  {c('36', 'present')} {msg}")


def blocked(msg: str) -> None:
    print(f"  {c('33', 'BLOCKED')} {msg}")


def fail(msg: str) -> None:
    print(f"  {c('31', 'FAIL')}    {msg}")


def info(msg: str) -> None:
    print(f"          {msg}")


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #


def load_manifest(path: Path) -> dict:
    try:
        with path.open() as fh:
            man = yaml.safe_load(fh)
    except FileNotFoundError:
        sys.exit(f"manifest not found: {path}")
    except yaml.YAMLError as exc:
        sys.exit(f"manifest is not valid YAML: {exc}")

    if not isinstance(man, dict) or "entries" not in man:
        sys.exit(f"manifest has no 'entries' list: {path}")

    seen = set()
    for e in man["entries"]:
        for field in ("name", "repo", "repo_type", "revision"):
            if not e.get(field):
                sys.exit(f"manifest entry {e.get('name', '?')!r} is missing '{field}'")
        if e["name"] in seen:
            sys.exit(f"manifest has duplicate entry name {e['name']!r}")
        seen.add(e["name"])
    return man


def entry_dest(man: dict, entry: dict, root_override: str | None) -> Path:
    root = root_override or os.environ.get("MODELS_ROOT") or man["root"]
    return Path(root) / entry["name"]


# --------------------------------------------------------------------------- #
# idempotency
# --------------------------------------------------------------------------- #


def read_receipt(dest: Path) -> dict | None:
    try:
        with (dest / RECEIPT).open() as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def is_complete(dest: Path, entry: dict) -> tuple[bool, str]:
    """Has this exact repo+revision already landed here, intact?

    Checked against the receipt's own file list rather than a bare directory
    test, so a half-deleted or interrupted download is re-fetched instead of
    being mistaken for a good one.
    """
    receipt = read_receipt(dest)
    if receipt is None:
        return False, "no receipt"
    if receipt.get("repo") != entry["repo"]:
        return False, f"receipt is for {receipt.get('repo')}"
    if receipt.get("revision") != entry["revision"]:
        return False, (f"receipt is revision {str(receipt.get('revision'))[:12]}, "
                       f"manifest wants {entry['revision'][:12]}")

    missing = [f for f in receipt.get("files", []) if not (dest / f).exists()]
    if missing:
        return False, f"{len(missing)} recorded file(s) missing, e.g. {missing[0]}"
    return True, f"{len(receipt.get('files', []))} files, revision {entry['revision'][:12]}"


def write_receipt(dest: Path, entry: dict, files: list[str]) -> None:
    total = 0
    for f in files:
        try:
            total += (dest / f).stat().st_size
        except OSError:
            pass
    payload = {
        "repo": entry["repo"],
        "repo_type": entry["repo_type"],
        "revision": entry["revision"],
        "license": entry.get("license"),
        "files": sorted(files),
        "bytes": total,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pulled_by": "scripts/models_pull.py",
    }
    with (dest / RECEIPT).open("w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")


# --------------------------------------------------------------------------- #
# access
# --------------------------------------------------------------------------- #


def token_state(token: str | None) -> str:
    if not token:
        return "no HF token is configured"
    return f"an HF token is configured (…{token[-4:]}) but it does not have access"


def report_gated(entry: dict, token: str | None, detail: str) -> None:
    """The whole point of the exercise: a blocked model must be actionable."""
    blocked(f"{entry['name']} — access to {entry['repo']} is not approved")
    info(f"reason:  {detail}")
    info(f"state:   {token_state(token)}")
    info(f"request: {entry.get('request_url') or hub_url(entry)}")
    if not token:
        info("         1. accept the licence on that page while signed in")
        info("         2. create a read token: https://huggingface.co/settings/tokens")
        info("         3. put it in .env as HF_TOKEN=hf_... and re-run")
    else:
        info("         accept the licence on that page with the account that owns")
        info("         this token, then re-run — approval is not retroactive to a")
        info("         token created for a different account")


def hub_url(entry: dict) -> str:
    seg = "" if entry["repo_type"] == "model" else f"{entry['repo_type']}s/"
    return f"https://huggingface.co/{seg}{entry['repo']}"


def classify_error(exc: Exception) -> tuple[str, str]:
    """Map a hub exception onto (kind, human detail). kind is 'gated'|'missing'|'error'."""
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
    )

    if isinstance(exc, GatedRepoError):
        return "gated", "the hub returned GatedRepoError"
    if isinstance(exc, RepositoryNotFoundError):
        # The hub deliberately reports a gated-and-unauthenticated repo as 401
        # "not found" rather than leaking its existence, so this is ambiguous.
        return "missing", ("the hub returned 401/404 — either the repo does not "
                           "exist or it is gated and this client is unauthenticated")
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            return "gated", f"the hub returned HTTP {status}"
        return "error", f"hub HTTP error {status or ''}: {exc}".strip()
    return "error", f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# pull
# --------------------------------------------------------------------------- #


def pull_entry(entry: dict, dest: Path, token: str | None, dry_run: bool) -> str:
    """Returns one of: 'present', 'pulled', 'blocked', 'failed'."""
    from huggingface_hub import HfApi, snapshot_download

    name = entry["name"]
    done, why = is_complete(dest, entry)
    if done:
        skip(f"{name} — {why}")
        info(f"at {dest}")
        return "present"

    if dest.exists() and read_receipt(dest) is not None:
        info(f"{name}: re-fetching ({why})")

    api = HfApi(token=token)

    # Preflight, before announcing any download. auth_check is the only call that
    # answers "may *I* read this?" — repo_info is not enough, because the hub
    # serves metadata for gated repos publicly, so it happily succeeds and the
    # denial only surfaces mid-transfer.
    try:
        api.auth_check(entry["repo"], repo_type=entry["repo_type"], token=token)
    except Exception as exc:  # noqa: BLE001 — classified below
        kind, detail = classify_error(exc)
        if kind in ("gated", "missing"):
            report_gated(entry, token, detail)
            return "blocked"
        fail(f"{name} — {detail}")
        return "failed"

    # Access is fine; now confirm the pinned revision still resolves.
    try:
        api.repo_info(entry["repo"], repo_type=entry["repo_type"],
                      revision=entry["revision"])
    except Exception as exc:  # noqa: BLE001 — classified below
        _, detail = classify_error(exc)
        fail(f"{name} — pinned revision {entry['revision'][:12]} did not resolve: {detail}")
        return "failed"

    if dry_run:
        ok(f"{name} — access confirmed, {entry.get('approx_size_gib', '?')} GiB "
           f"would go to {dest}")
        return "checked"

    print(f"          fetching {entry['repo']}@{entry['revision'][:12]} "
          f"(~{entry.get('approx_size_gib', '?')} GiB) -> {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=entry["repo"],
            repo_type=entry["repo_type"],
            revision=entry["revision"],
            local_dir=str(dest),
            token=token,
            allow_patterns=entry.get("allow_patterns"),
            ignore_patterns=entry.get("ignore_patterns"),
            max_workers=int(os.environ.get("MODELS_PULL_WORKERS", "4")),
        )
    except KeyboardInterrupt:
        fail(f"{name} — interrupted; re-run to resume")
        return "failed"
    except Exception as exc:  # noqa: BLE001 — classified below
        kind, detail = classify_error(exc)
        if kind in ("gated", "missing"):
            report_gated(entry, token, detail)
            return "blocked"
        fail(f"{name} — {detail}")
        return "failed"

    files = [
        str(p.relative_to(dest))
        for p in dest.rglob("*")
        if p.is_file() and p.name != RECEIPT and ".cache" not in p.parts
    ]
    write_receipt(dest, entry, files)
    size = sum((dest / f).stat().st_size for f in files if (dest / f).exists())
    ok(f"{name} — {len(files)} files, {size / 2**30:.2f} GiB at {dest}")
    return "pulled"


# --------------------------------------------------------------------------- #
# NGC
# --------------------------------------------------------------------------- #


def check_ngc(man: dict, key: str | None) -> bool:
    """Report whether nvcr.io images are reachable. Never pulls — that's docker's job."""
    ngc = man.get("ngc") or {}
    images = ngc.get("images") or []
    if not images:
        return True

    print(f"\n{c('1', 'NGC / nvcr.io')}")
    url = (man.get("access") or {}).get("ngc_api_key_url",
                                        "https://org.ngc.nvidia.com/setup/api-key")
    if not key:
        for img in images:
            blocked(f"{img['name']} — NGC_API_KEY is not set, cannot authenticate")
        info(f"request: {url}")
        info("         create the key, then put it in .env as NGC_API_KEY=nvapi-...")
        info(f"         then: docker login nvcr.io -u '$oauthtoken' -p \"$NGC_API_KEY\"")
        return False

    all_ok = True
    for img in images:
        repo = img["image"].split("nvcr.io/", 1)[-1]
        try:
            auth = base64.b64encode(f"$oauthtoken:{key}".encode()).decode()
            req = urllib.request.Request(
                f"https://nvcr.io/proxy_auth?scope=repository:{repo}:pull",
                headers={"Authorization": f"Basic {auth}"})
            with urllib.request.urlopen(req, timeout=NET_TIMEOUT) as r:
                tok = json.load(r).get("token")
            req = urllib.request.Request(
                f"https://nvcr.io/v2/{repo}/manifests/{img['tag']}",
                headers={"Authorization": f"Bearer {tok}",
                         "Accept": "application/vnd.docker.distribution.manifest.list.v2+json"})
            with urllib.request.urlopen(req, timeout=NET_TIMEOUT):
                ok(f"{img['name']} — {img['image']}:{img['tag']} is pullable")
        except urllib.error.HTTPError as exc:
            all_ok = False
            if exc.code in (401, 403):
                blocked(f"{img['name']} — NGC key rejected for {repo} (HTTP {exc.code})")
                info(f"request: {url}")
                info(f"         the key may be expired, or its org may lack access to {repo}")
            else:
                fail(f"{img['name']} — nvcr.io returned HTTP {exc.code}")
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            fail(f"{img['name']} — {type(exc).__name__}: {exc}")
    return all_ok


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


def cmd_list(man: dict) -> int:
    print(f"{c('1', 'brainstack model manifest')}  ({len(man['entries'])} entries)\n")
    hdr = f"  {'NAME':22s} {'SIZE':>8s}  {'GATED':6s} {'LICENCE':14s} PHASE"
    print(c("1", hdr))
    for e in man["entries"]:
        lic = (e.get("license") or {}).get("id", "?")
        gated = "yes" if e.get("gated") else "no"
        tbd = " (TBD)" if e.get("tbd") else ""
        star = "*" if e.get("default") else " "
        print(f" {star}{e['name']:22s} {e.get('approx_size_gib', '?'):>6} GiB  "
              f"{gated:6s} {lic:14s} {e.get('phase', '')}{tbd}")
    print("\n  * = pulled by a bare `make models.pull`")
    return 0


def cmd_status(man: dict, root_override: str | None) -> int:
    print(f"{c('1', 'brainstack model status')}\n")
    root = root_override or os.environ.get("MODELS_ROOT") or man["root"]
    print(f"  store: {root}")
    if not Path(root).parent.exists():
        print(f"  {c('33', 'warn')}    the NFS store is not mounted here")
    else:
        usage = shutil.disk_usage(Path(root).parent)
        print(f"  free:  {usage.free / 2**30:.0f} GiB\n")

    missing = 0
    for e in man["entries"]:
        dest = entry_dest(man, e, root_override)
        done, why = is_complete(dest, e)
        if done:
            skip(f"{e['name']:22s} {why}")
        else:
            missing += 1
            state = "gated, " if e.get("gated") else ""
            print(f"  {c('33', 'absent')}  {e['name']:22s} {state}{why}")
    print(f"\n  {len(man['entries']) - missing}/{len(man['entries'])} present")
    return 0


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(
        prog="models.pull",
        description="Fetch manifest weights/datasets onto the NFS store.")
    ap.add_argument("names", nargs="*", metavar="NAME",
                    help="entries to pull (default: those marked default in the manifest)")
    ap.add_argument("--all", action="store_true",
                    help="every entry, including gated ones (they report as BLOCKED)")
    ap.add_argument("--list", action="store_true", help="show the manifest and exit")
    ap.add_argument("--status", action="store_true",
                    help="show what is already on the store and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="check access and destinations without downloading")
    ap.add_argument("--check-ngc", action="store_true", help="only run the NGC check")
    ap.add_argument("--manifest", type=Path,
                    default=repo_root / "models" / "manifest.yaml")
    ap.add_argument("--root", help="override the destination root (default: manifest)")
    args = ap.parse_args()

    man = load_manifest(args.manifest)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    ngc_key = os.environ.get("NGC_API_KEY") or None

    if args.list:
        return cmd_list(man)
    if args.status:
        return cmd_status(man, args.root)
    if args.check_ngc:
        return 0 if check_ngc(man, ngc_key) else 1

    by_name = {e["name"]: e for e in man["entries"]}
    if args.names:
        unknown = [n for n in args.names if n not in by_name]
        if unknown:
            print(f"unknown entry: {', '.join(unknown)}", file=sys.stderr)
            print(f"known: {', '.join(by_name)}", file=sys.stderr)
            return 2
        targets = [by_name[n] for n in args.names]
    elif args.all:
        targets = man["entries"]
    else:
        targets = [e for e in man["entries"] if e.get("default")]

    print(f"{c('1', 'brainstack models.pull')}")
    print(f"  manifest: {args.manifest}")
    print(f"  token:    {'HF_TOKEN set' if token else c('33', 'no HF_TOKEN — gated repos will be reported, not fetched')}")
    print(f"  targets:  {', '.join(e['name'] for e in targets) or '(none)'}\n")

    results: dict[str, str] = {}
    for entry in targets:
        results[entry["name"]] = pull_entry(
            entry, entry_dest(man, entry, args.root), token, args.dry_run)

    # The NGC check runs on a full sweep, where "is the whole supply chain wired
    # up?" is the actual question being asked.
    if args.all or args.dry_run:
        check_ngc(man, ngc_key)

    print()
    counts = {k: sum(1 for v in results.values() if v == k)
              for k in ("pulled", "present", "checked", "blocked", "failed")}
    summary = ", ".join(f"{v} {k}" for k, v in counts.items() if v)
    stuck = [n for n, v in results.items() if v in ("blocked", "failed")]
    if stuck:
        print(c("33", f"models.pull: {summary}"))
        print(f"  pending access approval or failed: {', '.join(stuck)}")
        return 1
    print(c("32", f"models.pull: {summary or 'nothing to do'}"))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
