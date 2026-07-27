#!/usr/bin/env python3
"""Shared plumbing for the world-model smokes: reporting, VRAM, NFS artifacts.

Both smokes have the same shape — load a model, run ONE prediction from a single
image, save an artifact to NFS, record the VRAM footprint — so that shape lives
here and each smoke only supplies the model-specific middle.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

NFS_SERVER = os.environ.get("BRAINSTACK_NFS_SERVER", "nas.local")
OUTPUT_ROOT = os.environ.get("WM_OUTPUT_DIR", "/checkpoints/worldmodels")

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


class Report:
    """Same contract as the other brainstack smokes: every check prints a line,
    nothing is a silent pass, and the exit code is the gate."""

    def __init__(self, title: str) -> None:
        self.failed: list[str] = []
        self.passed: list[str] = []
        print(c("1", title))

    def ok(self, name: str, detail: str = "") -> None:
        self.passed.append(name)
        print(f"  {c('32', 'ok')}    {name}{': ' + detail if detail else ''}")

    def fail(self, name: str, detail: str) -> None:
        self.failed.append(name)
        print(f"  {c('31', 'FAIL')}  {name}: {detail}")

    def warn(self, detail: str) -> None:
        print(f"  {c('33', 'warn')}  {detail}")

    def info(self, detail: str) -> None:
        print(f"  {c('36', 'info')}  {detail}")

    def section(self, title: str) -> None:
        print(f"\n{c('1', title)}")

    def finish(self) -> int:
        print()
        if self.failed:
            print(c("31", f"smoke: {len(self.failed)} failed, {len(self.passed)} passed"))
            for name in self.failed:
                print(f"  - {name}")
            return 1
        print(c("32", f"smoke: all {len(self.passed)} checks passed"))
        return 0


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #


def check_torch(R: Report, want_device: str, require_device: str | None) -> str:
    """Verify the Blackwell pins survived, then resolve a device."""
    import torch
    import torchvision

    R.section("environment")
    print(f"        python {sys.version.split()[0]}")
    R.ok("torch", f"{torch.__version__} (cuda {torch.version.cuda})")
    R.ok("torchvision", torchvision.__version__)

    if torch.__version__ == "2.8.0+cu128":
        R.ok("torch is still the base image's cu128 build")
    else:
        R.fail("torch build", f"expected 2.8.0+cu128, got {torch.__version__} — "
                              "a dependency replaced it; the sm_120 kernels are gone")

    lib = os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_cuda.so")
    try:
        out = subprocess.run(["cuobjdump", "--list-elf", lib],
                             capture_output=True, text=True, timeout=180).stdout
        archs = set(re.findall(r"sm_\d+", out))
        if "sm_120" in archs:
            R.ok("sm_120 in libtorch_cuda.so", f"{len(archs)} arches")
        else:
            R.fail("sm_120 kernel image", f"libtorch_cuda.so carries {sorted(archs)}")
    except Exception as exc:  # noqa: BLE001
        R.warn(f"could not read cubins with cuobjdump ({exc})")

    device = "cpu" if want_device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        R.ok("device", f"cuda — {torch.cuda.get_device_name(0)}, "
                       f"{total / 2**30:.1f} GiB, capability "
                       f"{torch.cuda.get_device_capability()}")
    else:
        R.warn("device: cpu — no usable CUDA device in this container. The prediction "
               "below is real, but NO VRAM FIGURE CAN BE MEASURED and the timing is a "
               "CPU number.")

    if require_device and device != require_device:
        R.fail("required device", f"--require-device {require_device} but resolved {device}")
    return device


# --------------------------------------------------------------------------- #
# NFS
# --------------------------------------------------------------------------- #


def mount_source(path: str) -> tuple[str, str] | None:
    """(device, fstype) backing `path`. A bind of an NFS mount keeps its NFS
    device inside the container, so this really does distinguish the NAS."""
    try:
        with open("/proc/mounts") as fh:
            mounts = [ln.split() for ln in fh]
    except OSError:
        return None
    real = os.path.realpath(path)
    best = None
    for parts in mounts:
        if len(parts) < 3:
            continue
        dev, mnt, fstype = parts[0], parts[1], parts[2]
        if real == mnt or real.startswith(mnt.rstrip("/") + "/"):
            if best is None or len(mnt) > len(best[2]):
                best = (dev, fstype, mnt)
    return (best[0], best[1]) if best else None


def check_nfs(R: Report, paths: dict[str, str]) -> None:
    R.section(f"paths resolve to NFS ({NFS_SERVER})")
    for label, path in paths.items():
        src = mount_source(path)
        if src is None:
            R.fail(label, f"{path} — could not resolve its mount")
            continue
        dev, fstype = src
        if fstype.startswith("nfs") and dev.startswith(NFS_SERVER + ":"):
            R.ok(label, f"{path} <- {dev}")
        else:
            R.fail(label, f"{path} is on {fstype} ({dev}), not NFS from {NFS_SERVER} — "
                          "rollouts must not land on container-local disk")


# --------------------------------------------------------------------------- #
# VRAM
# --------------------------------------------------------------------------- #


def weight_bytes(model) -> int:
    """Bytes of parameters + buffers — the dominant, device-independent term.

    Reported even on CPU, because it is the part of the footprint that is a
    property of the checkpoint rather than of the run.
    """
    import torch  # noqa: F401

    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total


class VramProbe:
    """Peak allocated/reserved VRAM across a block, via torch's own counters.

    On CPU it degrades to None rather than lying — a smoke that invents a VRAM
    number is worse than one that says it could not measure.
    """

    def __init__(self, device: str) -> None:
        self.device = device
        self.peak_alloc = self.peak_reserved = None
        self.used_total = None

    def __enter__(self):
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc):
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()
            self.peak_alloc = torch.cuda.max_memory_allocated()
            self.peak_reserved = torch.cuda.max_memory_reserved()
            free, total = torch.cuda.mem_get_info()
            self.used_total = total - free
        return False

    def report(self, R: Report, label: str) -> dict:
        if self.device != "cuda":
            R.warn(f"{label}: VRAM not measurable on CPU — re-run on the GPU to record it")
            return {"measured": False, "device": "cpu"}
        R.ok(f"{label} peak VRAM",
             f"{self.peak_alloc / 2**30:.2f} GiB allocated, "
             f"{self.peak_reserved / 2**30:.2f} GiB reserved, "
             f"{self.used_total / 2**30:.2f} GiB device-wide")
        return {
            "measured": True,
            "device": "cuda",
            "peak_allocated_gib": round(self.peak_alloc / 2**30, 3),
            "peak_reserved_gib": round(self.peak_reserved / 2**30, 3),
            "device_used_gib": round(self.used_total / 2**30, 3),
        }


# --------------------------------------------------------------------------- #
# artifacts
# --------------------------------------------------------------------------- #


def artifact_dir(model_name: str) -> str:
    """One directory per model under the NFS output root. Stable, not timestamped:
    a smoke is meant to be re-runnable and overwrite its own artifact rather than
    accumulate hundreds of them on the NAS."""
    d = os.path.join(OUTPUT_ROOT, model_name)
    os.makedirs(d, exist_ok=True)
    return d


def write_metadata(R: Report, out_dir: str, payload: dict) -> str:
    path = os.path.join(out_dir, "rollout_metadata.json")
    payload = dict(payload)
    payload["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    R.ok("metadata", path)
    return path


def confirm_artifact(R: Report, path: str, min_bytes: int = 1024) -> None:
    """An artifact only counts if it is on disk and non-trivial — checking the
    call returned is not the same as checking something landed."""
    if not os.path.exists(path):
        R.fail("artifact", f"{path} was not written")
        return
    size = os.path.getsize(path)
    if size < min_bytes:
        R.fail("artifact", f"{path} is only {size} B — suspiciously empty")
        return
    src = mount_source(path)
    on_nfs = bool(src and src[1].startswith("nfs") and src[0].startswith(NFS_SERVER + ":"))
    R.ok("artifact saved", f"{path} ({size / 2**20:.2f} MiB)")
    if on_nfs:
        R.ok("artifact is on NFS", src[0])
    else:
        R.fail("artifact location", f"{path} is not on NFS from {NFS_SERVER}")


def make_input_image(path: str | None, size: int):
    """The single input image every smoke predicts from.

    Falls back to a deterministic synthetic scene so the smoke has no external
    dependency; pass --image to use a real photo.
    """
    import numpy as np
    from PIL import Image

    if path:
        img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
        return img, os.path.abspath(path)

    # A simple, structured scene: horizon, a ground plane and a block. Structure
    # matters — a noise image gives a world model nothing to extrapolate.
    yy, xx = np.mgrid[0:size, 0:size]
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[..., 0] = np.clip(40 + yy * 120 // size, 0, 255)          # warm floor gradient
    arr[..., 1] = np.clip(60 + (size - yy) * 90 // size, 0, 255)  # cool sky
    arr[..., 2] = np.clip(90 + xx * 60 // size, 0, 255)
    horizon = size * 55 // 100
    arr[horizon:, :] = arr[horizon:, :] // 2 + 30                 # ground plane
    b0, b1 = size * 40 // 100, size * 60 // 100
    arr[horizon - (b1 - b0):horizon, b0:b1] = [200, 60, 50]       # red block on the ground
    return Image.fromarray(arr), "synthetic:block-on-plane"
