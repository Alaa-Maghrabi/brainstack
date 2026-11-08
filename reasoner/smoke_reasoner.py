#!/usr/bin/env python3
"""Cosmos-Reason2-2B subgoal smoke: ONE instruction + ONE image -> a JSON list of
2..8 subgoals. The first step of phase 5 (System 2, the reasoner). No fine-tune.

Where it sits in the brain:

  System 2  Cosmos-Reason2-2B (Qwen3-VL, 2B)  instruction + camera frame
            -> ordered short imperative subgoals (this smoke)
  System 1  GR00T N1.7-3B (groot/)            subgoal + frames -> action chunk

The model is the same gated `nvidia/Cosmos-Reason2-2B` that GR00T uses as its
backbone, loaded here as a full VLM with its language head. It comes through the
manifest (`make models.pull NAME=cosmos-reason2-2b`, pinned revision 9ce19a19)
and is read from NFS with HF_HUB_OFFLINE=1, so a run can never reach the hub.

The reply is judged by `subgoals.py`, which is unit-tested offline
(`test_subgoals_offline.py`). The named checks it adds to the harness:
valid_json, count_2_to_8, entries_non_empty, entries_not_instruction.

Usage:
    python smoke_reasoner.py [--device auto|cuda|cpu] [--require-device cuda]
                             [--model PATH] [--image PATH] [--instruction TEXT]
                             [--max-new-tokens N] [--thinking] [--warmup N] [--iters N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subgoals as sg  # noqa: E402

MODEL_DIR = os.environ.get("REASONER_MODEL", "/models/cosmos-reason2-2b")
MODEL_HUB_ID = "nvidia/Cosmos-Reason2-2B"
MODEL_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"  # models/manifest.yaml
# One harvested Isaac frame: the Z1 scene the brain will eventually run in.
DEFAULT_IMAGE = os.environ.get(
    "REASONER_IMAGE", "/data/lerobot/brainstack/z1_sim_sweep_v0/sim_frames/episode_000000.png")
# A libero_spatial task string, verbatim from the suite the M4 eval runs on.
DEFAULT_INSTRUCTION = ("pick up the black bowl between the plate and the ramekin "
                       "and place it on the plate")
OUTPUT_ROOT = os.environ.get("REASONER_OUTPUT_DIR", "/checkpoints/reasoner")
NFS_SERVER = os.environ.get("BRAINSTACK_NFS_SERVER", "nas.local")
EXPECTED_TRANSFORMERS = "4.57.3"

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


class VramProbe:
    """Peak allocated/reserved VRAM across a block via torch's own counters
    (same probe as groot/smoke_groot.py and worldmodels/wm_common.py; copied
    because those modules live in other images). Reset at entry, so the figure
    is resident weights + whatever the block allocates. None on CPU."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.peak_alloc = self.peak_reserved = self.used_total = None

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


def on_nfs(path: str) -> tuple[bool, str]:
    src = mount_source(path)
    good = bool(src and src[1].startswith("nfs") and src[0].startswith(NFS_SERVER + ":"))
    return good, (src[0] if good else (src[1] if src else "unresolved"))


def receipt_revision(model_dir: str) -> str | None:
    """The puller's receipt says which revision actually landed on NFS."""
    try:
        with open(os.path.join(model_dir, ".brainstack-receipt.json")) as fh:
            return json.load(fh).get("revision")
    except (OSError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=os.environ.get("SMOKE_DEVICE", "auto"),
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--require-device", default=os.environ.get("SMOKE_REQUIRE_DEVICE") or None,
                    choices=["cuda", "cpu"])
    ap.add_argument("--model", default=MODEL_DIR,
                    help=f"local copy of {MODEL_HUB_ID} (manifest entry cosmos-reason2-2b)")
    ap.add_argument("--image", default=DEFAULT_IMAGE,
                    help="one PNG/JPG camera frame (default: a harvested Isaac Z1 frame)")
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("REASONER_MAX_NEW_TOKENS", 512)))
    ap.add_argument("--thinking", action="store_true",
                    help="ask for <think>…</think> reasoning before the answer (longer, "
                         "the parser strips it); default is the JSON-only prompt")
    ap.add_argument("--warmup", type=int, default=1, help="untimed generations first")
    ap.add_argument("--iters", type=int, default=1, help="timed generations after warm-up")
    args = ap.parse_args()

    R = Report("brainstack reasoner — Cosmos-Reason2-2B subgoal smoke")
    print("  one instruction + one image -> JSON subgoals; this script never fine-tunes")

    import torch
    import transformers
    from PIL import Image

    R.section("environment")
    print(f"        python {sys.version.split()[0]}")
    R.ok("torch", f"{torch.__version__} (cuda {torch.version.cuda})")
    R.ok("transformers", transformers.__version__)
    if torch.__version__ == "2.8.0+cu128":
        R.ok("torch is still the base image's cu128 build")
    else:
        R.fail("torch build", f"expected 2.8.0+cu128, got {torch.__version__}")
    if transformers.__version__ != EXPECTED_TRANSFORMERS:
        R.fail("transformers pin", f"reasoner pins {EXPECTED_TRANSFORMERS}, found {transformers.__version__}")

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
        cap = torch.cuda.get_device_capability(0)
        R.ok("device", f"cuda — {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})")
    else:
        R.warn("device: cpu — no usable CUDA device. A 2B VLM generating on CPU is slow "
               "and the latency says nothing about the 5090.")
    if args.require_device and device != args.require_device:
        R.fail("required device", f"--require-device {args.require_device} but got {device}")

    R.section(f"paths resolve to NFS ({NFS_SERVER})")
    for label, path in (("REASONER_MODEL", args.model),
                        ("REASONER_IMAGE", args.image),
                        ("REASONER_OUTPUT_DIR", OUTPUT_ROOT)):
        good, where = on_nfs(path)
        R.ok(label, f"{path} <- {where}") if good else \
            R.fail(label, f"{path} is not on NFS from {NFS_SERVER} ({where})")

    # ------------------------------------------------------------------ load
    R.section("load Cosmos-Reason2-2B")
    if not os.path.isfile(os.path.join(args.model, "config.json")):
        R.fail("weights", f"{args.model} missing — run `make models.pull NAME=cosmos-reason2-2b` "
                          "(GATED: accept the licence on HF and set HF_TOKEN in .env first)")
        return R.finish()
    rev = receipt_revision(args.model)
    if rev == MODEL_REVISION:
        R.ok("revision", f"{rev[:12]} (manifest pin)")
    elif rev is None:
        R.warn("no puller receipt in the model dir — revision unverified")
    else:
        R.fail("revision", f"receipt says {rev[:12]}, manifest pins {MODEL_REVISION[:12]}")
    with open(os.path.join(args.model, "config.json")) as fh:
        cfg = json.load(fh)
    if cfg.get("model_type") != "qwen3_vl":
        R.fail("model_type", f"expected qwen3_vl, got {cfg.get('model_type')!r}")
        return R.finish()
    R.ok("config", f"{cfg['architectures'][0]}, {cfg['text_config']['num_hidden_layers']} text layers, "
                   f"vision depth {cfg['vision_config']['depth']}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    t0 = time.perf_counter()
    try:
        processor = AutoProcessor.from_pretrained(args.model)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    except Exception as exc:  # noqa: BLE001
        R.fail("from_pretrained", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()
    if device == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    params = sum(p.numel() for p in model.parameters())
    R.ok("loaded", f"{params / 1e9:.2f}B params in {load_s:.1f}s (dtype {next(model.parameters()).dtype})")
    attn = getattr(model.config, "_attn_implementation", "unknown")
    R.ok("attention", str(attn))
    if model.training:
        R.fail("model.training", "True — the model is in train mode")
    else:
        R.ok("model.training", "False (eval mode)")

    # ----------------------------------------------------------------- input
    R.section("input")
    try:
        image = Image.open(args.image).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        R.fail("image", f"{args.image}: {type(exc).__name__}: {exc}")
        return R.finish()
    import numpy as np
    arr = np.asarray(image)
    if float(arr.std()) < 1.0:
        R.fail("image content", f"{args.image} is (near) uniform — std {arr.std():.3f}; a blank "
                                "frame says nothing about grounding")
    else:
        R.ok("image", f"{args.image} {image.size[0]}x{image.size[1]} RGB, pixel std {arr.std():.1f}")
    R.ok("instruction", repr(args.instruction))
    messages = sg.build_messages(args.instruction, thinking=args.thinking)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
    n_prompt = int(inputs["input_ids"].shape[-1])
    n_img = int((inputs["input_ids"] == cfg["image_token_id"]).sum())
    R.ok("prompt", f"{n_prompt} tokens, {n_img} of them image tokens; thinking={args.thinking}")

    # ------------------------------------------------------------- generate
    R.section(f"generate ({args.warmup} warm-up + {args.iters} timed, greedy, "
              f"max_new_tokens {args.max_new_tokens})")
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False,
                      temperature=None, top_p=None, top_k=None)

    def generate():
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        if device == "cuda":
            torch.cuda.synchronize()
        return out[:, n_prompt:]

    try:
        for _ in range(max(args.warmup, 0)):
            generate()
        times = []
        with VramProbe(device) as probe:
            for _ in range(max(args.iters, 1)):
                t0 = time.perf_counter()
                new_tokens = generate()
                times.append((time.perf_counter() - t0) * 1000)
    except Exception as exc:  # noqa: BLE001
        R.fail("generate", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()
    latency_ms = statistics.median(times)
    n_new = int(new_tokens.shape[-1])
    reply = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    R.ok("latency", f"median {latency_ms:.0f} ms over {len(times)} run(s) on {device} "
                    f"({n_new} new tokens, {n_new / (latency_ms / 1000):.1f} tok/s)")
    vram = probe.report(R, "generate")
    if n_new >= args.max_new_tokens:
        R.warn(f"hit max_new_tokens={args.max_new_tokens} — the reply may be truncated")
    print("        reply:")
    for ln in reply.strip().splitlines() or ["<empty>"]:
        print(f"          {ln}")

    # ------------------------------------------------------------- judge
    R.section("subgoals (parsed strictly by subgoals.py)")
    subgoals, checks = sg.evaluate(reply, args.instruction)
    for chk in checks:
        R.ok(chk.name, chk.detail) if chk.ok else R.fail(chk.name, chk.detail)
    for i, s in enumerate(subgoals, 1):
        print(f"        {i}. {s}")
    long = sg.long_entries(subgoals)
    if long:
        R.warn(f"entries {long} exceed {sg.SHORT_SUBGOAL_CHARS} chars — not short")

    # ------------------------------------------------------------- artifact
    R.section("artifact")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    path = os.path.join(OUTPUT_ROOT, "reasoner_output.json")
    # Count the two artifact checks before writing so checks_passed is the final total.
    checks_passed = len(R.passed) + 2
    checks_failed = len(R.failed)
    payload = {
        "model": "Cosmos-Reason2-2B",
        "model_repo": MODEL_HUB_ID,
        "model_local": args.model,
        "revision": rev,
        "device": device,
        "dtype": str(next(model.parameters()).dtype),
        "attn_implementation": str(attn),
        "parameters": int(params),
        "parameters_b": round(params / 1e9, 3),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "instruction": args.instruction,
        "image": args.image,
        "image_size": list(image.size),
        "thinking": args.thinking,
        "prompt_tokens": n_prompt,
        "image_tokens": n_img,
        "new_tokens": n_new,
        "max_new_tokens": args.max_new_tokens,
        "raw_reply": reply,
        "subgoals": subgoals,
        "n_subgoals": len(subgoals),
        "checks": [{"name": k.name, "ok": k.ok, "detail": k.detail} for k in checks],
        "latency_ms": round(latency_ms, 1),
        "latency_ms_all": [round(t, 1) for t in times],
        "warmup": args.warmup,
        "vram": vram,
        "load_seconds": round(load_s, 1),
        "checks_passed": checks_passed,
        "checks_failed": checks_failed,
        "fine_tuned": False,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    R.ok("artifact saved", f"{path} ({os.path.getsize(path)} B)")
    good, where = on_nfs(path)
    R.ok("artifact is on NFS", where) if good else \
        R.fail("artifact location", f"{path} is not on NFS from {NFS_SERVER} ({where})")

    return R.finish()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
