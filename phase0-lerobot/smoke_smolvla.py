#!/usr/bin/env python3
"""Phase-0 smoke test: load SmolVLA and run ONE open-loop action-chunk inference.

This trains nothing. It exists to answer four questions before phase 1 starts
spending GPU-hours:

  1. Is torch still the cu128 / sm_120 build after LeRobot's dependency graph
     landed on top of it?
  2. Does `lerobot/smolvla_base` actually load from the NFS copy the supply
     chain pulled, rather than re-downloading?
  3. Do the dataset / checkpoint / output paths resolve to the NFS share, or has
     something quietly started writing to container-local disk?
  4. Does one image+instruction sample produce a correctly shaped action chunk,
     and how long does that take?

Every check prints its own line and the script exits non-zero if any fail, so a
green run is a real gate rather than a wall of text nobody reads.

Usage:
    python smoke_smolvla.py [--device auto|cuda|cpu] [--require-device cuda]
                            [--checkpoint PATH] [--instruction TEXT]
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import subprocess
import sys
import time
import traceback
import zlib

# ---------------------------------------------------------------------------
# Paths the stack is contractually required to keep on NFS. Values come from the
# compose file; the defaults mirror it so the script is runnable by hand.
# ---------------------------------------------------------------------------
NFS_SERVER = os.environ.get("BRAINSTACK_NFS_SERVER", "nas.local")
CHECKPOINT = os.environ.get("SMOLVLA_CHECKPOINT", "/models/smolvla-450m")
NFS_PATHS = {
    # HF_LEROBOT_HOME, not LEROBOT_HOME: LeRobot 0.4.4 *raises* on the old name
    # rather than warning, so setting it anywhere breaks every import.
    "HF_LEROBOT_HOME (datasets)": os.environ.get("HF_LEROBOT_HOME", "/data/lerobot"),
    "HF_HOME (hub cache)": os.environ.get("HF_HOME", "/checkpoints/hf"),
    "OUTPUT_DIR (train output)": os.environ.get("OUTPUT_DIR", "/checkpoints/phase0-lerobot"),
    "SMOLVLA_CHECKPOINT": CHECKPOINT,
}

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


class Report:
    def __init__(self) -> None:
        self.failed: list[str] = []
        self.passed: list[str] = []

    def ok(self, name: str, detail: str = "") -> None:
        self.passed.append(name)
        print(f"  {c('32', 'ok')}    {name}{': ' + detail if detail else ''}")

    def fail(self, name: str, detail: str) -> None:
        self.failed.append(name)
        print(f"  {c('31', 'FAIL')}  {name}: {detail}")

    def info(self, detail: str) -> None:
        print(f"  {c('36', 'info')}  {detail}")

    def warn(self, detail: str) -> None:
        print(f"  {c('33', 'warn')}  {detail}")


R = Report()


def section(title: str) -> None:
    print(f"\n{c('1', title)}")


# ---------------------------------------------------------------------------
# 1. environment
# ---------------------------------------------------------------------------


def check_env(want_device: str, require_device: str | None) -> str:
    section("environment")
    import torch
    import torchvision

    print(f"        python {sys.version.split()[0]}")
    R.ok("torch", f"{torch.__version__} (cuda {torch.version.cuda})")
    R.ok("torchvision", torchvision.__version__)

    # LeRobot's dependency graph is large and could have pulled a default-index
    # torch. That wheel has no sm_120 and dies at the first kernel launch.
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

    # Device selection. CPU is a legitimate fallback for a smoke test, but it has
    # to be stated loudly — a CPU latency number must never be mistaken for the
    # RTX 5090's.
    if want_device == "cpu":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if device == "cuda":
        R.ok("device", f"cuda — {torch.cuda.get_device_name(0)} "
                       f"(capability {torch.cuda.get_device_capability()})")
    else:
        R.warn("device: cpu — no usable CUDA device in this container. "
               "The forward pass is still real, but the latency below is a CPU "
               "number and says nothing about GPU performance.")

    if require_device and device != require_device:
        R.fail("required device", f"--require-device {require_device} but resolved {device}")

    return device


# ---------------------------------------------------------------------------
# 2. NFS paths
# ---------------------------------------------------------------------------


def mount_source(path: str) -> tuple[str, str] | None:
    """(device, fstype) of the mount backing `path`, from /proc/mounts.

    A bind of an NFS mount keeps its NFS device inside the container, so this
    genuinely distinguishes the NAS from container-local disk.
    """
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


def check_paths() -> None:
    section(f"paths resolve to NFS ({NFS_SERVER})")
    for label, path in NFS_PATHS.items():
        src = mount_source(path)
        if src is None:
            R.fail(label, f"{path} — could not resolve its mount")
            continue
        dev, fstype = src
        if fstype.startswith("nfs") and dev.startswith(NFS_SERVER + ":"):
            R.ok(label, f"{path} <- {dev}")
        else:
            R.fail(label, f"{path} is on {fstype} ({dev}), not NFS from {NFS_SERVER} — "
                          "this stack must not write to container-local disk")


# ---------------------------------------------------------------------------
# 3. import
# ---------------------------------------------------------------------------

# LeRobot moved its policies between releases. Try the known layouts newest
# first and report which one answered, so a version bump produces a clear
# message instead of an ImportError traceback.
SMOLVLA_PATHS = [
    "lerobot.policies.smolvla.modeling_smolvla",
    "lerobot.common.policies.smolvla.modeling_smolvla",
]


def load_policy_class():
    section("lerobot")
    try:
        import lerobot
        R.ok("lerobot", getattr(lerobot, "__version__", "unknown"))
    except Exception as exc:  # noqa: BLE001
        R.fail("import lerobot", f"{type(exc).__name__}: {exc}")
        return None

    for path in SMOLVLA_PATHS:
        try:
            mod = importlib.import_module(path)
        except ImportError:
            continue
        except Exception as exc:  # noqa: BLE001
            # A layout that exists but blows up on import (e.g. LeRobot raising
            # on a deprecated env var) is a real failure, not a "try the next
            # path" — report it instead of burying it in a traceback.
            R.fail(f"import {path}", f"{type(exc).__name__}: {exc}")
            return None
        cls = getattr(mod, "SmolVLAPolicy", None)
        if cls is not None:
            R.ok("SmolVLAPolicy", f"from {path}")
            return cls
    R.fail("SmolVLAPolicy", "not found in any known module path: "
                            + ", ".join(SMOLVLA_PATHS))
    return None


def check_libero() -> None:
    """LIBERO must import *unattended* and know where its data lives.

    `import libero` alone is too weak a check: it succeeds even when
    `libero.libero` — the subpackage everything actually uses — prompts on stdin
    for a dataset path and dies with EOFError. That prompt is what would turn a
    later fine-tune/eval into a hang, so this imports the real thing and then
    asks it to resolve a path.
    """
    try:
        lib = importlib.import_module("libero.libero")
    except Exception as exc:  # noqa: BLE001 — EOFError here is the interesting case
        R.fail("libero.libero import", f"{type(exc).__name__}: {exc} — "
               "if this is EOFError, LIBERO_CONFIG_PATH/config.yaml is missing and "
               "LIBERO is prompting on stdin")
        return
    R.ok("libero.libero imports unattended")

    try:
        datasets = lib.get_libero_path("datasets")
        bddl = lib.get_libero_path("bddl_files")
    except Exception as exc:  # noqa: BLE001
        R.fail("libero config", f"{type(exc).__name__}: {exc}")
        return
    R.ok("libero bddl_files", bddl if os.path.isdir(bddl) else f"{bddl} (missing)")

    src = mount_source(datasets)
    if src and src[1].startswith("nfs") and src[0].startswith(NFS_SERVER + ":"):
        R.ok("libero datasets on NFS", f"{datasets} <- {src[0]}")
    else:
        R.fail("libero datasets", f"{datasets} is not on NFS from {NFS_SERVER} "
                                  f"({src[1] if src else 'unresolved'})")

    for name in ("robosuite", "robomimic", "bddl"):
        try:
            importlib.import_module(name)
            R.ok(f"{name} importable")
        except Exception as exc:  # noqa: BLE001
            R.fail(name, f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# 4-6. load, sample, one inference
# ---------------------------------------------------------------------------


def build_sample(policy, device, instruction: str):
    """A synthetic image+instruction batch, shaped from the policy's OWN config.

    Deriving it from config.input_features rather than hard-coding shapes means
    this keeps working if the checkpoint changes its camera count or state dim.
    """
    import torch

    cfg = policy.config
    batch = {}
    described = []
    for key, ft in sorted(cfg.input_features.items()):
        shape = tuple(ft.shape)
        if key.startswith("observation.image"):
            # Deterministic pseudo-image: a smoke test should not be flaky.
            # crc32, not hash() — str hashing is salted per process by default,
            # so hash() would give a different "deterministic" seed every run.
            g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
            t = torch.rand((1, *shape), generator=g, dtype=torch.float32)
        else:
            t = torch.zeros((1, *shape), dtype=torch.float32)
        batch[key] = t.to(device)
        described.append(f"{key} {tuple(batch[key].shape)}")

    batch["task"] = [instruction]
    return batch, described


def run_smoke(policy_cls, device, checkpoint: str, instruction: str) -> None:
    import torch

    section("load SmolVLA")
    if not os.path.isdir(checkpoint):
        R.fail("checkpoint", f"{checkpoint} does not exist — run `make models.pull "
                             "NAME=smolvla-450m` to land it on NFS")
        return
    R.ok("checkpoint dir", checkpoint)

    t0 = time.perf_counter()
    try:
        policy = policy_cls.from_pretrained(checkpoint)
    except Exception as exc:  # noqa: BLE001
        R.fail("from_pretrained", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return
    policy = policy.to(device)
    policy.eval()
    load_s = time.perf_counter() - t0

    params = sum(p.numel() for p in policy.parameters())
    R.ok("loaded", f"{params / 1e6:.1f}M parameters in {load_s:.1f}s")
    cfg = policy.config
    R.ok("chunk_size", f"{cfg.chunk_size} (n_action_steps {cfg.n_action_steps})")

    # SmolVLA's predict_action_chunk wants an ALREADY-PREPROCESSED batch: it reads
    # `observation.language.tokens`, not a raw `task` string. Those come from the
    # checkpoint's own saved processor pipeline, which also normalises the state
    # and places tensors on the policy device. Building the tokens by hand would
    # be guessing at the tokenizer the checkpoint was trained with.
    section("processor pipeline")
    preprocessor = postprocessor = None
    try:
        from lerobot.policies.factory import make_pre_post_processors

        # The saved pipeline bakes in the device the checkpoint was exported with
        # ("cuda" for smolvla_base). Loading it as-is asserts on a CPU-only host,
        # so the device step is overridden to whatever we actually resolved.
        device_override = {"device_processor": {"device": device}}
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config,
            pretrained_path=checkpoint,
            preprocessor_overrides=device_override,
            postprocessor_overrides=device_override,
        )
        R.ok("pre/post processors", f"loaded from the checkpoint (device -> {device})")
    except Exception as exc:  # noqa: BLE001
        R.fail("pre/post processors", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return

    section("sample")
    batch, described = build_sample(policy, device, instruction)
    for d in described:
        print(f"        {d}")
    R.ok("instruction", repr(instruction))

    try:
        batch = preprocessor(batch)
    except Exception as exc:  # noqa: BLE001
        R.fail("preprocess", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return
    added = [k for k in batch if k not in described and k != "task"]
    R.ok("preprocessed", f"{len(batch)} keys; language tokens present: "
                         f"{'observation.language.tokens' in batch}")
    for k in sorted(added):
        v = batch[k]
        if hasattr(v, "shape"):
            print(f"        {k} {tuple(v.shape)} {v.dtype}")

    section("one action-chunk inference (no training)")
    # Pick the chunk API if this version has it; select_action returns a single
    # step and is the fallback.
    if hasattr(policy, "predict_action_chunk"):
        fn, api = policy.predict_action_chunk, "predict_action_chunk"
    elif hasattr(policy, "select_action"):
        fn, api = policy.select_action, "select_action"
    else:
        R.fail("inference api", "policy exposes neither predict_action_chunk nor select_action")
        return
    R.ok("api", api)

    def one_pass():
        with torch.inference_mode():
            if hasattr(policy, "reset"):
                policy.reset()
            return fn(dict(batch))

    try:
        # Warm-up is not the measurement: it pays for CUDA context creation, lazy
        # kernel loads and any first-call allocation. Timing it would report a
        # number that never occurs again.
        one_pass()
        if device == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        out = one_pass()
        if device == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        R.fail("inference", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return

    action = out[0] if isinstance(out, (tuple, list)) else out
    if isinstance(action, dict):
        action = action.get("action", next(iter(action.values())))

    # The postprocessor un-normalises back into real action units. Without it the
    # numbers are in the policy's internal normalised space.
    try:
        action = postprocessor(action)
        R.ok("postprocessed", "action un-normalised to real units")
    except Exception as exc:  # noqa: BLE001
        R.fail("postprocess", f"{type(exc).__name__}: {exc}")

    R.ok("action chunk", f"shape {tuple(action.shape)}, dtype {action.dtype}, "
                         f"device {action.device}")
    R.ok("latency", f"{latency_ms:.1f} ms on {device} (after warm-up)")
    finite = bool(torch.isfinite(action).all())
    if finite:
        R.ok("values finite", f"min {action.min().item():.4f} max {action.max().item():.4f}")
    else:
        R.fail("values", "the action chunk contains NaN or Inf")

    # Shape contract: (batch, chunk, action_dim) for the chunk API, or
    # (batch, action_dim) for select_action.
    act_dim = cfg.output_features["action"].shape[0]
    want = (1, cfg.chunk_size, act_dim) if api == "predict_action_chunk" else (1, act_dim)
    if tuple(action.shape) == want:
        R.ok("shape matches the config", str(want))
    else:
        R.fail("shape", f"got {tuple(action.shape)}, config implies {want}")

    section("no training happened")
    if policy.training:
        R.fail("policy.training", "True — the policy is in train mode")
    else:
        R.ok("policy.training", "False (eval mode)")
    if action.requires_grad:
        R.fail("autograd", "the output carries grad — this was not an inference-only pass")
    else:
        R.ok("autograd", "output has no grad_fn — inference only")
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        R.ok("vram", f"{(total - free) / 2**30:.2f} GiB in use of {total / 2**30:.1f} GiB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=os.environ.get("SMOKE_DEVICE", "auto"),
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--require-device", default=os.environ.get("SMOKE_REQUIRE_DEVICE") or None,
                    choices=["cuda", "cpu"],
                    help="fail if the resolved device is not this one")
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--instruction",
                    default="pick up the red block and place it on the plate")
    args = ap.parse_args()

    print(c("1", "brainstack phase0-lerobot — SmolVLA smoke test"))
    print("  setup + one forward pass only; this script never trains")

    device = check_env(args.device, args.require_device)
    check_paths()
    policy_cls = load_policy_class()
    check_libero()
    if policy_cls is not None:
        run_smoke(policy_cls, device, args.checkpoint, args.instruction)

    print()
    if R.failed:
        print(c("31", f"smoke: {len(R.failed)} failed, {len(R.passed)} passed"))
        for name in R.failed:
            print(f"  - {name}")
        return 1
    print(c("32", f"smoke: all {len(R.passed)} checks passed"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
