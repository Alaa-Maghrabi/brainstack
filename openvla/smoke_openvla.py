#!/usr/bin/env python3
"""OpenVLA-7B smoke: ONE inference from a single image + instruction. No fine-tune.

The Phase-0 comparison partner for SmolVLA. Both are vision-language-action
models, but they differ in a way that matters for the comparison and is worth
seeing in the output:

  SmolVLA   flow-matching head -> a CHUNK of continuous actions, (1, 50, 6)
  OpenVLA   autoregressive discrete action TOKENS -> ONE 7-DoF step, (7,)

OpenVLA emits end-effector deltas (x, y, z, roll, pitch, yaw, gripper), decoded
from 256 uniform bins per dimension that occupy the last 256 entries of the Llama
vocabulary. They come out normalised, so `unnorm_key` selects which training
dataset's statistics to un-normalise against — the number is meaningless without
it, which is why this smoke prints both the key and the resulting range.

Usage:
    python smoke_openvla.py [--device auto|cuda|cpu] [--require-device cuda]
                            [--checkpoint PATH] [--image PATH]
                            [--instruction TEXT] [--unnorm-key KEY]
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import traceback

CHECKPOINT = os.environ.get("OPENVLA_CHECKPOINT", "/models/openvla-7b")
OUTPUT_ROOT = os.environ.get("OPENVLA_OUTPUT_DIR", "/checkpoints/openvla")
NFS_SERVER = os.environ.get("BRAINSTACK_NFS_SERVER", "nas.local")
# OpenVLA's prompt template is not optional — the model was trained on this exact
# wrapper and drifts badly without it.
PROMPT = "In: What action should the robot take to {instruction}?\nOut:"
DEFAULT_INSTRUCTION = "pick up the red block and place it on the plate"

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


class Report:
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
            for n in self.failed:
                print(f"  - {n}")
            return 1
        print(c("32", f"smoke: all {len(self.passed)} checks passed"))
        return 0


def mount_source(path: str) -> tuple[str, str] | None:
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


def make_input_image(path: str | None, size: int = 224):
    """The single observation. Synthetic by default so the smoke has no external
    dependency; pass --image for a real workspace photo."""
    import numpy as np
    from PIL import Image

    if path:
        return Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC), \
            os.path.abspath(path)

    yy, xx = np.mgrid[0:size, 0:size]
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[..., 0] = np.clip(40 + yy * 120 // size, 0, 255)
    arr[..., 1] = np.clip(60 + (size - yy) * 90 // size, 0, 255)
    arr[..., 2] = np.clip(90 + xx * 60 // size, 0, 255)
    horizon = size * 55 // 100
    arr[horizon:, :] = arr[horizon:, :] // 2 + 30
    b0, b1 = size * 40 // 100, size * 60 // 100
    arr[horizon - (b1 - b0):horizon, b0:b1] = [200, 60, 50]
    return Image.fromarray(arr), "synthetic:block-on-plane"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=os.environ.get("SMOKE_DEVICE", "auto"),
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--require-device", default=os.environ.get("SMOKE_REQUIRE_DEVICE") or None,
                    choices=["cuda", "cpu"])
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--image", default=os.environ.get("OPENVLA_INPUT_IMAGE") or None)
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--unnorm-key", default=os.environ.get("OPENVLA_UNNORM_KEY", "bridge_orig"),
                    help="which training dataset's action statistics to un-normalise with")
    args = ap.parse_args()

    R = Report("brainstack openvla — OpenVLA-7B one-inference smoke")
    print("  setup + one inference only; this script never fine-tunes")

    import numpy as np
    import torch
    import transformers

    R.section("environment")
    print(f"        python {sys.version.split()[0]}")
    R.ok("torch", f"{torch.__version__} (cuda {torch.version.cuda})")
    R.ok("transformers", transformers.__version__)
    if torch.__version__ == "2.8.0+cu128":
        R.ok("torch is still the base image's cu128 build")
    else:
        R.fail("torch build", f"expected 2.8.0+cu128, got {torch.__version__}")
    if transformers.__version__ != "4.40.1":
        R.fail("transformers pin", f"openvla-7b's remote code needs 4.40.1, "
                                   f"found {transformers.__version__}")

    lib = os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_cuda.so")
    try:
        out = subprocess.run(["cuobjdump", "--list-elf", lib],
                             capture_output=True, text=True, timeout=180).stdout
        archs = set(re.findall(r"sm_\d+", out))
        R.ok("sm_120 in libtorch_cuda.so", f"{len(archs)} arches") if "sm_120" in archs \
            else R.fail("sm_120 kernel image", f"carries {sorted(archs)}")
    except Exception as exc:  # noqa: BLE001
        R.warn(f"could not read cubins ({exc})")

    device = "cpu" if args.device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        R.ok("device", f"cuda — {torch.cuda.get_device_name(0)}")
    else:
        R.warn("device: cpu — no usable CUDA device. The inference below is real, but "
               "a 7B autoregressive decode on CPU is slow and the latency says nothing "
               "about the 5090.")
    if args.require_device and device != args.require_device:
        R.fail("required device", f"--require-device {args.require_device} but got {device}")

    R.section(f"paths resolve to NFS ({NFS_SERVER})")
    for label, path in (("OPENVLA_CHECKPOINT", args.checkpoint),
                        ("OPENVLA_OUTPUT_DIR", OUTPUT_ROOT)):
        src = mount_source(path)
        if src and src[1].startswith("nfs") and src[0].startswith(NFS_SERVER + ":"):
            R.ok(label, f"{path} <- {src[0]}")
        else:
            R.fail(label, f"{path} is not on NFS from {NFS_SERVER} "
                          f"({src[1] if src else 'unresolved'})")

    # ------------------------------------------------------------------ load
    R.section("load OpenVLA-7B")
    if not os.path.isdir(args.checkpoint):
        R.fail("checkpoint", f"{args.checkpoint} missing — run "
                             "`make models.pull NAME=openvla-7b`")
        return R.finish()

    from transformers import AutoModelForVision2Seq, AutoProcessor

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    t0 = time.perf_counter()
    try:
        processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
        vla = AutoModelForVision2Seq.from_pretrained(
            args.checkpoint, torch_dtype=dtype, low_cpu_mem_usage=True,
            trust_remote_code=True)
    except Exception as exc:  # noqa: BLE001
        R.fail("from_pretrained", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()
    vla = vla.to(device).eval()
    load_s = time.perf_counter() - t0

    params = sum(p.numel() for p in vla.parameters())
    R.ok("loaded", f"{params / 1e9:.2f}B params in {load_s:.1f}s (dtype {dtype})")
    R.ok("processor", type(processor).__name__)
    R.ok("action bins", f"{vla.config.n_action_bins} per dimension "
                        f"(discrete tokens at the tail of the Llama vocab)")

    # Which datasets this checkpoint can un-normalise against.
    stats = getattr(vla, "norm_stats", None) or {}
    if stats:
        R.ok("unnorm keys available", f"{len(stats)} (e.g. "
                                      f"{', '.join(sorted(stats)[:4])}…)")
    if args.unnorm_key not in stats:
        R.fail("unnorm_key", f"{args.unnorm_key!r} not in this checkpoint's norm_stats — "
                             f"available: {sorted(stats)[:12]}")
        return R.finish()
    R.ok("unnorm_key", args.unnorm_key)

    # ----------------------------------------------------------------- input
    R.section("input")
    img, img_src = make_input_image(args.image)
    prompt = PROMPT.format(instruction=args.instruction)
    R.ok("input image", f"{img_src} @ {img.size[0]}x{img.size[1]}")
    R.ok("instruction", repr(args.instruction))
    R.ok("prompt template", repr(prompt))

    inputs = processor(prompt, img, return_tensors="pt").to(device, dtype=dtype)
    for k, v in sorted(inputs.items()):
        if hasattr(v, "shape"):
            print(f"        {k} {tuple(v.shape)} {v.dtype}")
    # 6 channels, not 3: OpenVLA fuses two vision backbones (DINOv2 + SigLIP),
    # each contributing a 3-channel view of the same frame.
    px = inputs.get("pixel_values")
    if px is not None and px.shape[1] == 6:
        R.ok("fused vision backbones", "pixel_values has 6 channels (DINOv2 + SigLIP)")

    # ------------------------------------------------------------- inference
    R.section("one inference (no fine-tune)")
    try:
        with torch.inference_mode():
            t0 = time.perf_counter()
            action = vla.predict_action(**inputs, unnorm_key=args.unnorm_key,
                                        do_sample=False)
            if device == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        R.fail("predict_action", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()

    action = np.asarray(action, dtype=np.float64).reshape(-1)
    R.ok("action", f"shape {action.shape}, dtype {action.dtype}")
    R.ok("latency", f"{latency_ms:.0f} ms on {device}")
    if action.shape != (7,):
        R.fail("shape", f"expected a 7-DoF action, got {action.shape}")
    else:
        R.ok("7-DoF end-effector delta", "(x, y, z, roll, pitch, yaw, gripper)")
        labels = ("x", "y", "z", "roll", "pitch", "yaw", "grip")
        print("        " + "  ".join(f"{n}={v:+.4f}" for n, v in zip(labels, action)))
    if not np.isfinite(action).all():
        R.fail("values", "the action contains NaN or Inf")
    else:
        R.ok("values finite", f"min {action.min():+.4f} max {action.max():+.4f}")
    # A constant action would still be finite and correctly shaped, so say
    # explicitly whether the model produced any variation at all.
    if float(action[:6].std()) < 1e-9:
        R.warn("the 6 pose deltas are identical — suspicious, check the input")
    else:
        R.ok("pose deltas vary", f"std {action[:6].std():.4f}")

    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        R.ok("vram", f"{(total - free) / 2**30:.2f} GiB in use of {total / 2**30:.1f} GiB")
    else:
        R.warn("VRAM not measurable on CPU — re-run on the GPU to record it")

    R.section("no fine-tune happened")
    if vla.training:
        R.fail("model.training", "True — the model is in train mode")
    else:
        R.ok("model.training", "False (eval mode)")

    # ------------------------------------------------------------- artifact
    R.section("artifact")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    path = os.path.join(OUTPUT_ROOT, "smoke_action.json")
    import json
    payload = {
        "model": "OpenVLA-7B",
        "checkpoint": args.checkpoint,
        "checkpoint_repo": "openvla/openvla-7b",
        "device": device,
        "dtype": str(dtype),
        "parameters": int(params),
        "transformers": transformers.__version__,
        "instruction": args.instruction,
        "prompt": prompt,
        "input_image": img_src,
        "unnorm_key": args.unnorm_key,
        "n_action_bins": vla.config.n_action_bins,
        "action": action.tolist(),
        "action_labels": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        "latency_ms": round(latency_ms, 1),
        "load_seconds": round(load_s, 1),
        "fine_tuned": False,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    src = mount_source(path)
    R.ok("artifact saved", f"{path} ({os.path.getsize(path)} B)")
    if src and src[1].startswith("nfs") and src[0].startswith(NFS_SERVER + ":"):
        R.ok("artifact is on NFS", src[0])
    else:
        R.fail("artifact location", f"{path} is not on NFS from {NFS_SERVER}")

    return R.finish()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
