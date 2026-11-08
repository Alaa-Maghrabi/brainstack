#!/usr/bin/env python3
"""GR00T N1.7-3B smoke: ONE synthetic observation -> ONE action chunk. No fine-tune.

The phase-4 System 1 candidate. Where the two phase-0 VLAs differ, GR00T sits
with SmolVLA rather than OpenVLA:

  SmolVLA   flow-matching head            -> a CHUNK of continuous actions
  OpenVLA   autoregressive action tokens  -> ONE 7-DoF step
  GR00T     Cosmos-Reason2-2B (Qwen3-VL) backbone + a 32-layer flow-matching
            DiT action head, 4 denoising steps -> a CHUNK of 40 continuous steps

GR00T is multi-embodiment: one checkpoint carries per-embodiment state/action
projectors and normalisation statistics, selected by an embodiment tag. The
smoke uses OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT (see EMBODIMENT below for why)
and feeds it exactly the observation that embodiment declares — 2 cameras x 2
frames, eef_9d + gripper + 7 joints, one instruction — built synthetically so
the smoke has no dataset dependency.

The VLM backbone (nvidia/Cosmos-Reason2-2B) is a GATED Hugging Face repo that
the GR00T code loads by hub id at construction time. It comes through the
manifest like every other weight (`make models.pull NAME=cosmos-reason2-2b`),
and the smoke points the hub id at that local copy with HF_HUB_OFFLINE=1, so a
run can never reach the network.

Usage:
    python smoke_groot.py [--device auto|cuda|cpu] [--require-device cuda]
                          [--checkpoint PATH] [--backbone PATH]
                          [--embodiment TAG] [--instruction TEXT]
                          [--warmup N] [--iters N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

CHECKPOINT = os.environ.get("GROOT_CHECKPOINT", "/models/groot-n1.7-3b")
BACKBONE = os.environ.get("GROOT_BACKBONE", "/models/cosmos-reason2-2b")
BACKBONE_HUB_ID = "nvidia/Cosmos-Reason2-2B"
OUTPUT_ROOT = os.environ.get("GROOT_OUTPUT_DIR", "/checkpoints/groot")
NFS_SERVER = os.environ.get("BRAINSTACK_NFS_SERVER", "nas.local")
# WHY THIS EMBODIMENT. The base checkpoint only accepts its PRETRAIN tags
# (libero_sim / simpler_env_* are post-train tags that need a fine-tuned
# checkpoint). Of those, the DROID one is the only single-arm + parallel-gripper
# manipulator — a Franka with an exterior and a wrist camera, 7 joints, EEF pose
# and one gripper scalar. That is the same shape as brainstack's own target (one
# Z1 arm + gripper, an exterior D455 and a wrist D415), so it is the embodiment
# whose action space a later fine-tune maps onto most directly. The others are
# humanoids / bimanual rigs (G1, R1 Pro, xdof).
EMBODIMENT = os.environ.get("GROOT_EMBODIMENT", "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT")
DEFAULT_INSTRUCTION = "pick up the red block and place it on the plate"
GR00T_COMMIT = os.environ.get("GR00T_COMMIT", "unknown")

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
    """Peak allocated/reserved VRAM across a block, via torch's own counters.

    Same probe as worldmodels/wm_common.VramProbe (copied, not imported: that
    module lives in another image). The peak is reset at entry, so it starts
    from the resident weights and adds whatever the block allocates on top.
    On CPU it degrades to None rather than inventing a number.
    """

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


def alias_backbone(local_dir: str) -> str:
    """Make the hub id `nvidia/Cosmos-Reason2-2B` resolve to the manifest copy.

    The checkpoint's config.json says `model_name: nvidia/Cosmos-Reason2-2B` and
    the GR00T code passes that string to `from_pretrained` (and substring-matches
    it to pick the backbone class), so the string itself cannot change. transformers
    treats an existing directory with that relative path as a local checkpoint,
    so a symlink under a scratch cwd is enough; HF_HUB_OFFLINE=1 makes sure a
    missing file is an error rather than a download.
    """
    root = tempfile.mkdtemp(prefix="groot-hub-alias-")
    org, name = BACKBONE_HUB_ID.split("/")
    os.makedirs(os.path.join(root, org))
    os.symlink(os.path.abspath(local_dir), os.path.join(root, org, name))
    os.chdir(root)
    return os.path.join(root, BACKBONE_HUB_ID)


def synthetic_frame(h: int, w: int, shift: int, wrist: bool):
    """A block-on-a-plane scene; the wrist view is a closer crop of the same idea.
    `shift` moves the block so the two history frames are not identical."""
    import numpy as np

    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = np.clip(40 + yy * 120 // h, 0, 255)
    arr[..., 1] = np.clip(60 + (h - yy) * 90 // h, 0, 255)
    arr[..., 2] = np.clip(90 + xx * 60 // w, 0, 255)
    horizon = h * (35 if wrist else 55) // 100
    arr[horizon:, :] = arr[horizon:, :] // 2 + 30
    bw = w * (30 if wrist else 12) // 100
    x0 = w * 44 // 100 + shift
    arr[horizon - bw // 2:horizon + bw // 4, x0:x0 + bw] = [200, 60, 50]
    return arr


def build_observation(policy, stats: dict, tag_value: str, instruction: str):
    """One observation shaped exactly as the embodiment's modality config asks."""
    import numpy as np

    mc = policy.modality_configs
    t_video = len(mc["video"].delta_indices)
    t_state = len(mc["state"].delta_indices)
    h, w = 180, 320  # DROID's native camera resolution
    video = {}
    for key in mc["video"].modality_keys:
        frames = [synthetic_frame(h, w, shift=4 * i, wrist="wrist" in key)
                  for i in range(t_video)]
        video[key] = np.stack(frames)[None]  # (B=1, T, H, W, 3) uint8

    state = {}
    est = stats[tag_value]["state"]
    for key in mc["state"].modality_keys:
        vec = np.asarray(est[key]["mean"], dtype=np.float32)
        if key == "eef_9d":
            # xyz from the dataset mean; rotation = identity in 6D form (the first
            # two columns of I). A mean of 6D rotations is not a valid rotation.
            vec = np.concatenate([vec[:3], np.array([1, 0, 0, 0, 1, 0], np.float32)])
        state[key] = np.broadcast_to(vec, (1, t_state, vec.shape[0])).astype(np.float32).copy()

    language = {key: [[instruction]] for key in mc["language"].modality_keys}
    return {"video": video, "state": state, "language": language}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=os.environ.get("SMOKE_DEVICE", "auto"),
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--require-device", default=os.environ.get("SMOKE_REQUIRE_DEVICE") or None,
                    choices=["cuda", "cpu"])
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--backbone", default=BACKBONE,
                    help=f"local copy of {BACKBONE_HUB_ID} (manifest entry cosmos-reason2-2b)")
    ap.add_argument("--embodiment", default=EMBODIMENT)
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--warmup", type=int, default=2, help="untimed inferences first")
    ap.add_argument("--iters", type=int, default=5, help="timed inferences after warm-up")
    args = ap.parse_args()

    R = Report("brainstack groot — GR00T N1.7-3B one-inference smoke")
    print("  setup + inference only; this script never fine-tunes")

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
    if transformers.__version__ != "4.57.3":
        R.fail("transformers pin", f"Isaac-GR00T pins 4.57.3, found {transformers.__version__}")
    try:
        import flash_attn
        fa = flash_attn.__version__
        R.ok("flash_attn", fa)
    except ImportError:
        fa = None
        R.warn("flash_attn not importable — the backbone falls back to sdpa")
    R.info(f"gr00t commit {GR00T_COMMIT}")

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
        R.warn("device: cpu — no usable CUDA device. A 3B model with bf16 weights on "
               "CPU is slow and the latency says nothing about the 5090.")
    if args.require_device and device != args.require_device:
        R.fail("required device", f"--require-device {args.require_device} but got {device}")

    R.section(f"paths resolve to NFS ({NFS_SERVER})")
    for label, path in (("GROOT_CHECKPOINT", args.checkpoint),
                        ("GROOT_BACKBONE", args.backbone),
                        ("GROOT_OUTPUT_DIR", OUTPUT_ROOT)):
        good, where = on_nfs(path)
        R.ok(label, f"{path} <- {where}") if good else \
            R.fail(label, f"{path} is not on NFS from {NFS_SERVER} ({where})")

    # ------------------------------------------------------------------ load
    R.section("load GR00T N1.7-3B")
    missing = [(p, n) for p, n in ((args.checkpoint, "groot-n1.7-3b"),
                                   (args.backbone, "cosmos-reason2-2b"))
               if not os.path.isfile(os.path.join(p, "config.json"))]
    for p, n in missing:
        hint = " (GATED: accept the licence on HF and set HF_TOKEN in .env first)" \
            if n == "cosmos-reason2-2b" else ""
        R.fail("weights", f"{p} missing — run `make models.pull NAME={n}`{hint}")
    if missing:
        return R.finish()

    with open(os.path.join(args.checkpoint, "config.json")) as fh:
        ckpt_cfg = json.load(fh)
    if ckpt_cfg.get("model_name") != BACKBONE_HUB_ID:
        R.fail("backbone id", f"checkpoint wants {ckpt_cfg.get('model_name')!r}, "
                              f"smoke aliases {BACKBONE_HUB_ID!r}")
        return R.finish()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    alias = alias_backbone(args.backbone)
    R.ok("backbone", f"{BACKBONE_HUB_ID} -> {alias} -> {args.backbone} (hub offline)")

    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    try:
        tag = EmbodimentTag.resolve(args.embodiment)
    except Exception as exc:  # noqa: BLE001
        R.fail("embodiment", f"{args.embodiment!r}: {exc}")
        return R.finish()
    R.ok("embodiment", f"{tag.name} (value {tag.value!r})")

    t0 = time.perf_counter()
    try:
        policy = Gr00tPolicy(embodiment_tag=tag, model_path=args.checkpoint,
                             device=device, strict=True)
    except Exception as exc:  # noqa: BLE001
        R.fail("Gr00tPolicy", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()
    if device == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    model = policy.model
    params = sum(p.numel() for p in model.parameters())
    R.ok("loaded", f"{params / 1e9:.2f}B params in {load_s:.1f}s "
                   f"(dtype {next(model.parameters()).dtype})")
    attn = getattr(model.backbone.model.config, "_attn_implementation", "unknown")
    R.ok("backbone attention", str(attn))
    if model.training:
        R.fail("model.training", "True — the model is in train mode")
    else:
        R.ok("model.training", "False (eval mode)")

    mc = policy.modality_configs
    horizon = len(mc["action"].delta_indices)
    R.ok("modality config", f"video {mc['video'].modality_keys} x{len(mc['video'].delta_indices)}, "
                            f"state {mc['state'].modality_keys}, action horizon {horizon}")

    # ----------------------------------------------------------------- input
    R.section("input (synthetic)")
    with open(os.path.join(args.checkpoint, "statistics.json")) as fh:
        stats = json.load(fh)
    obs = build_observation(policy, stats, tag.value, args.instruction)
    for mod in ("video", "state"):
        for k, v in obs[mod].items():
            print(f"        {mod}.{k} {tuple(v.shape)} {v.dtype}")
    R.ok("instruction", repr(args.instruction))

    # ------------------------------------------------------------- inference
    R.section(f"inference ({args.warmup} warm-up + {args.iters} timed, no fine-tune)")
    try:
        with torch.inference_mode():
            for _ in range(max(args.warmup, 0)):
                policy.get_action(obs)
            if device == "cuda":
                torch.cuda.synchronize()
            times = []
            with VramProbe(device) as probe:
                for _ in range(max(args.iters, 1)):
                    t0 = time.perf_counter()
                    action, _info = policy.get_action(obs)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000)
    except Exception as exc:  # noqa: BLE001
        R.fail("get_action", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()
    latency_ms = statistics.median(times)
    R.ok("latency", f"median {latency_ms:.1f} ms, min {min(times):.1f}, max {max(times):.1f} "
                    f"over {len(times)} runs on {device} (after {args.warmup} warm-up)")
    vram = probe.report(R, "inference")

    keys = list(mc["action"].modality_keys)
    if sorted(action) != sorted(keys):
        R.fail("action keys", f"expected {keys}, got {sorted(action)}")
        return R.finish()
    chunk = np.concatenate([np.asarray(action[k]) for k in keys], axis=-1)
    R.ok("action chunk", f"shape {chunk.shape} dtype {chunk.dtype} "
                         f"(B, horizon, {' + '.join(str(action[k].shape[-1]) for k in keys)})")
    for k in keys:
        a = np.asarray(action[k])
        print(f"        {k:18s} {tuple(a.shape)}  min {a.min():+.4f}  max {a.max():+.4f}")
    if chunk.ndim != 3 or chunk.shape[0] != 1 or chunk.shape[1] != horizon:
        R.fail("shape", f"expected (1, {horizon}, D), got {chunk.shape}")
    if not np.isfinite(chunk).all():
        R.fail("values", "the action chunk contains NaN or Inf")
    else:
        R.ok("values finite", f"range [{chunk.min():+.4f}, {chunk.max():+.4f}]")
    # A constant chunk would still be finite and correctly shaped; say whether the
    # flow-matching head produced any variation along the horizon.
    if float(chunk[0].std(axis=0).max()) < 1e-9:
        R.warn("the chunk is constant along the horizon — suspicious, check the input")
    else:
        R.ok("chunk varies over the horizon", f"max per-dim std {chunk[0].std(axis=0).max():.4f}")

    # ------------------------------------------------------------- artifact
    R.section("artifact")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    path = os.path.join(OUTPUT_ROOT, "smoke_action.json")
    # Count the artifact checks before writing so `checks_passed` is the final total.
    checks_passed = len(R.passed) + 2
    payload = {
        "model": "GR00T-N1.7-3B",
        "checkpoint": args.checkpoint,
        "checkpoint_repo": "nvidia/GR00T-N1.7-3B",
        "backbone": BACKBONE_HUB_ID,
        "backbone_local": args.backbone,
        "gr00t_commit": GR00T_COMMIT,
        "embodiment_tag": tag.name,
        "embodiment_value": tag.value,
        "device": device,
        "dtype": str(next(model.parameters()).dtype),
        "parameters": int(params),
        "parameters_b": round(params / 1e9, 3),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "flash_attn": fa,
        "attn_implementation": str(attn),
        "instruction": args.instruction,
        "input": "synthetic:block-on-plane, 180x320, state = dataset mean",
        "action_keys": keys,
        "action_dims": {k: int(action[k].shape[-1]) for k in keys},
        "action_shape": list(chunk.shape),
        "action": {k: np.asarray(action[k])[0].tolist() for k in keys},
        "action_min": float(chunk.min()),
        "action_max": float(chunk.max()),
        "latency_ms": round(latency_ms, 1),
        "latency_ms_all": [round(t, 1) for t in times],
        "warmup": args.warmup,
        "vram": vram,
        "load_seconds": round(load_s, 1),
        "checks_passed": checks_passed,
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
