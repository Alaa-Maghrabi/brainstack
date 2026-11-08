#!/usr/bin/env python3
"""Shared pieces of the groot/ train + eval entry points (not of the smoke, which stays self-contained).

* `backbone_preflight` — the gated Cosmos-Reason2-2B backbone must already be on
  NFS. GR00T builds its VLM from that hub id on every load, zero-shot included,
  so a missing or unaccepted backbone fails HERE, fast, printing the manifest's
  request URL, instead of as an opaque 401 or a hub download attempt mid-run.
* `alias_backbone` — make the hub id resolve to the manifest copy, offline.
* `VramProbe` / `vram_summary` — peak VRAM from torch's own counters, never estimated.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

BACKBONE_HUB_ID = "nvidia/Cosmos-Reason2-2B"
DEFAULT_REQUEST_URL = "https://huggingface.co/nvidia/Cosmos-Reason2-2B"
DEFAULT_CHECKPOINT = os.environ.get("GROOT_CHECKPOINT", "/models/groot-n1.7-3b")
DEFAULT_BACKBONE = os.environ.get("GROOT_BACKBONE", "/models/cosmos-reason2-2b")
GR00T_COMMIT = os.environ.get("GR00T_COMMIT", "unknown")
EXIT_PRECONDITION = 2


def backbone_request_url() -> str:
    """The manifest's request_url, forwarded by the host wrapper; the hub page otherwise."""
    return os.environ.get("GROOT_BACKBONE_REQUEST_URL") or DEFAULT_REQUEST_URL


def backbone_preflight(backbone_dir: str = DEFAULT_BACKBONE) -> None:
    """Exit 2 with the request URL if the gated backbone is not on NFS. Never touches the hub."""
    cfg = os.path.join(backbone_dir, "config.json")
    if os.path.isfile(cfg):
        return
    print(
        f"BLOCKED: GR00T's VLM backbone {BACKBONE_HUB_ID} is not at {backbone_dir} "
        f"(no {cfg}).\n"
        "  The repo is GATED (NVIDIA Open Model License). Nothing here downloads it; the\n"
        "  human must accept the licence, then pull it through the manifest:\n"
        f"    1. accept the licence at {backbone_request_url()}\n"
        "    2. put HF_TOKEN=hf_... in .env (or ~/.config/robolab/hf-token)\n"
        "    3. HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b\n"
        f"  request_url: {backbone_request_url()}",
        file=sys.stderr,
    )
    sys.exit(EXIT_PRECONDITION)


def alias_backbone(local_dir: str) -> str:
    """Make `nvidia/Cosmos-Reason2-2B` resolve to the manifest copy, hub offline.

    Same trick as smoke_groot.py: GR00T passes the hub id string to
    `from_pretrained` and substring-matches it to pick the backbone class, so the
    string cannot change. transformers treats an existing relative directory as
    a local checkpoint, so a symlink under a scratch cwd is enough, and
    HF_HUB_OFFLINE=1 turns any miss into an error rather than a download.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = tempfile.mkdtemp(prefix="groot-hub-alias-")
    org, name = BACKBONE_HUB_ID.split("/")
    os.makedirs(os.path.join(root, org))
    os.symlink(os.path.abspath(local_dir), os.path.join(root, org, name))
    os.chdir(root)
    return os.path.join(root, BACKBONE_HUB_ID)


def vram_summary() -> dict:
    """Peak allocated/reserved since the process started, from torch's counters."""
    import torch

    if not torch.cuda.is_available():
        return {"measured": False, "device": "cpu"}
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "measured": True,
        "device": torch.cuda.get_device_name(0),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "device_used_gib": round((total - free) / 2**30, 3),
        "device_total_gib": round(total / 2**30, 3),
    }


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
