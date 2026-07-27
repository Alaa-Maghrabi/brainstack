#!/usr/bin/env python3
"""Cosmos 3 smoke: one imagined rollout (image + prompt -> video). No training.

Unlike V-JEPA 2, Cosmos is a latent *video diffusion* model with a VAE decoder,
so its rollout really is frames, and the artifact is an mp4.

VARIANT CHOICE — verified 2026-07-27, not assumed. Cosmos 3 (Nano/Super/Edge)
supersedes Predict2/2.5. BF16 weight footprints straight off the hub:

    Cosmos3-Edge    8.55 GiB   transformer 6.28 + vae 1.31 + vision_encoder 0.91
    Cosmos3-Nano   32.58 GiB   transformer 28.26 + sound_tokenizer 1.85 + ...
    Cosmos3-Super ~121-124 GiB

The RTX 5090 has 32 GiB total. Nano's weights ALONE are 32.5 GiB — over budget
before a single activation, so it cannot run unquantised without layer offload.
Edge is the largest that fits, with ~23 GiB left for activations. NVIDIA's own
card benchmarks Edge on Jetson T3000 (32 GB) and T2000 (16 GB) and Nano only on
GB200/H100, which is independent confirmation. See worldmodels/README.md.

`--load-only` stops after constructing the pipeline and recording the footprint;
that is the useful half when no GPU is attachable.

Usage:
    python smoke_cosmos.py [--device auto|cuda|cpu] [--require-device cuda]
                           [--checkpoint PATH] [--image PATH] [--prompt TEXT]
                           [--steps N] [--frames N] [--load-only]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_common import (  # noqa: E402
    OUTPUT_ROOT,
    Report,
    VramProbe,
    artifact_dir,
    check_nfs,
    check_torch,
    confirm_artifact,
    make_input_image,
    weight_bytes,
    write_metadata,
)

CHECKPOINT = os.environ.get("COSMOS_CHECKPOINT", "/models/cosmos3-edge")
DEFAULT_PROMPT = ("A robot arm reaches toward the red block on the table and picks "
                  "it up, smooth continuous motion, fixed camera.")
# Weights-only footprints read off the hub on 2026-07-27 (BF16).
VARIANTS_GIB = {"nvidia/Cosmos3-Edge": 8.55,
                "nvidia/Cosmos3-Nano": 32.58,
                "nvidia/Cosmos3-Super": 123.60}
GPU_BUDGET_GIB = 32.0


def _is_frame(obj) -> bool:
    """True when `obj` is ONE frame: a PIL image, or an [H, W, C] / [C, H, W] array."""
    if hasattr(obj, "save") and hasattr(obj, "size"):        # PIL.Image.Image
        return True
    return getattr(obj, "ndim", None) == 3                   # np.ndarray / torch.Tensor


def unwrap_frames(result):
    """The flat per-frame sequence out of whatever the pipeline returned.

    Cosmos 3 does NOT follow the `result.frames[0]` convention of diffusers'
    other video pipelines. Read off the pinned commit (see the Dockerfile), its
    `__call__` ends in

        video = self.video_processor.postprocess_video(decoded, output_type)[0]
        return Cosmos3OmniPipelineOutput(video=video, sound=..., action=...)

    so the field is `video`, and it is ALREADY unbatched — the pipeline drops
    the batch axis itself. `result.frames[0]` therefore missed on `hasattr` and
    fell through to the whole `BaseOutput`, which is an OrderedDict of one live
    field: `len()` was 1 ("rollout: 1 frames"), `[0]` handed back the frame list
    (`'list' object has no attribute 'save'`), and iterating it yielded the key
    string "video" (`append_data requires ndarray as first arg`).

    Written against shapes rather than against a version: take `video`, else
    `frames`, else the bare return, then peel batch/chunk axes until the
    elements really are frames.
    """
    frames = getattr(result, "video", None)
    if frames is None:
        frames = getattr(result, "frames", None)
    if frames is None:
        frames = result[0] if isinstance(result, tuple) else result
    # At most a batch and a chunk axis; bounded so an unexpected shape cannot loop.
    for _ in range(2):
        if len(frames) and not _is_frame(frames[0]):
            frames = frames[0]
        else:
            break
    return frames


def save_png(frame, path: str) -> None:
    """Write one frame as a PNG whether it is a PIL image or an array.

    `output_type` defaults to "pil" so this is normally a plain `.save()`, but
    the two artifacts have different input contracts — `export_to_video` also
    takes float arrays — and the PNG is the one a human has to be able to open.
    """
    if hasattr(frame, "save"):
        frame.save(path)
        return

    import numpy as np
    from PIL import Image

    arr = frame.detach().cpu().numpy() if hasattr(frame, "detach") else np.asarray(frame)
    if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = arr.transpose(1, 2, 0)                         # [C, H, W] -> [H, W, C]
    if arr.dtype != np.uint8:                                # diffusers emits float [0, 1]
        arr = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
    Image.fromarray(arr.squeeze()).save(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=os.environ.get("SMOKE_DEVICE", "auto"),
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--require-device", default=os.environ.get("SMOKE_REQUIRE_DEVICE") or None,
                    choices=["cuda", "cpu"])
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--image", default=os.environ.get("WM_INPUT_IMAGE") or None)
    ap.add_argument("--prompt", default=os.environ.get("WM_PROMPT", DEFAULT_PROMPT))
    ap.add_argument("--steps", type=int, default=int(os.environ.get("WM_STEPS", "20")),
                    help="denoising steps — a smoke, not a quality run")
    ap.add_argument("--frames", type=int, default=int(os.environ.get("WM_FRAMES", "17")))
    ap.add_argument("--load-only", action="store_true",
                    help="build the pipeline and record the footprint, skip generation")
    args = ap.parse_args()

    R = Report("brainstack worldmodels — Cosmos 3 rollout smoke")
    print("  setup + one rollout only; this script never trains")

    device = check_torch(R, args.device, args.require_device)
    out_dir = artifact_dir("cosmos3-edge")
    check_nfs(R, {"WM_OUTPUT_DIR": OUTPUT_ROOT,
                  "COSMOS_CHECKPOINT": args.checkpoint,
                  "artifact dir": out_dir})

    # ------------------------------------------------------- variant budgeting
    R.section(f"variant fit against {GPU_BUDGET_GIB:.0f} GiB")
    for repo, gib in VARIANTS_GIB.items():
        headroom = GPU_BUDGET_GIB - gib
        if headroom > 4:
            R.ok(f"{repo}", f"{gib:.2f} GiB of BF16 weights, ~{headroom:.1f} GiB left "
                            "for activations — fits")
        else:
            R.warn(f"{repo}: {gib:.2f} GiB of BF16 weights vs a {GPU_BUDGET_GIB:.0f} GiB "
                   f"card — DOES NOT FIT unquantised (needs layer offload or a smaller "
                   f"variant). Smallest viable variant: nvidia/Cosmos3-Edge.")

    import torch

    R.section("load Cosmos 3")
    try:
        from diffusers import Cosmos3OmniPipeline
        import diffusers
        R.ok("diffusers", f"{diffusers.__version__} (Cosmos3OmniPipeline available)")
    except Exception as exc:  # noqa: BLE001
        R.fail("import Cosmos3OmniPipeline",
               f"{type(exc).__name__}: {exc} — Cosmos3 is not in any diffusers release; "
               "the image must install diffusers from the pinned git commit")
        return R.finish()

    if not os.path.isdir(args.checkpoint):
        R.fail("checkpoint", f"{args.checkpoint} missing — run "
                             "`make models.pull NAME=cosmos3-edge`")
        return R.finish()

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    t0 = time.perf_counter()
    try:
        # `dtype`, not `torch_dtype` — diffusers deprecated the latter.
        pipe = Cosmos3OmniPipeline.from_pretrained(args.checkpoint, dtype=dtype)
    except Exception as exc:  # noqa: BLE001
        R.fail("from_pretrained", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()
    load_s = time.perf_counter() - t0
    R.ok("pipeline built", f"{type(pipe).__name__} in {load_s:.1f}s (dtype {dtype})")

    # Walk every component the pipeline actually registered rather than a
    # hardcoded list — a component this script did not know about would
    # otherwise be silently missing from the footprint.
    total_wb, params = 0, 0
    for name in getattr(pipe, "components", {}) or {}:
        mod = getattr(pipe, name, None)
        if mod is None or not hasattr(mod, "parameters"):
            continue
        n = sum(p.numel() for p in mod.parameters())
        if n == 0:
            continue
        wb = weight_bytes(mod)
        total_wb += wb
        params += n
        R.ok(f"{name} weights", f"{wb / 2**30:.2f} GiB ({n / 1e9:.2f}B params)")
    R.ok("total weights", f"{total_wb / 2**30:.2f} GiB in {dtype} "
                          f"({params / 1e9:.2f}B params)")

    # What matters for the 32 GiB question is the BF16 footprint, which is what a
    # GPU run uses. Derive it from the parameter count so the figure holds even
    # when this ran on CPU in fp32.
    bf16_gib = params * 2 / 2**30
    R.ok("BF16 weight footprint", f"{bf16_gib:.2f} GiB "
                                  f"({GPU_BUDGET_GIB - bf16_gib:.1f} GiB left of "
                                  f"{GPU_BUDGET_GIB:.0f} GiB for activations)")
    if bf16_gib > GPU_BUDGET_GIB * 0.9:
        R.fail("fit", f"BF16 weights alone are {bf16_gib:.1f} GiB of a "
                      f"{GPU_BUDGET_GIB:.0f} GiB card — pick a smaller variant")

    meta = {
        "model": "Cosmos 3",
        "checkpoint": args.checkpoint,
        "checkpoint_repo": "nvidia/Cosmos3-Edge",
        "pipeline": type(pipe).__name__,
        "device": device,
        "dtype": str(dtype),
        "weights_bytes": total_wb,
        "weights_gib_loaded_dtype": round(total_wb / 2**30, 3),
        "parameters": params,
        "weights_gib_bf16": round(bf16_gib, 3),
        "variant_fit_gib": VARIANTS_GIB,
        "gpu_budget_gib": GPU_BUDGET_GIB,
        "load_seconds": round(load_s, 1),
        "trained": False,
    }

    if args.load_only or device != "cuda":
        if device != "cuda":
            R.warn("skipping generation: a video-diffusion rollout on CPU would take "
                   "hours and produce no VRAM figure. The pipeline built and its "
                   "footprint is recorded, which is the half that does not need a GPU.")
        else:
            R.info("--load-only: skipping generation")
        meta["generated"] = False
        confirm_artifact(R, write_metadata(R, out_dir, meta), min_bytes=64)
        return R.finish()

    # ----------------------------------------------------------- one rollout
    R.section("input")
    img, img_src = make_input_image(args.image, 512)
    R.ok("input image", f"{img_src} @ {img.size[0]}x{img.size[1]}")
    R.ok("prompt", repr(args.prompt))

    R.section("one rollout (no training)")
    pipe = pipe.to(device)
    probe = VramProbe(device)
    try:
        with probe, torch.inference_mode():
            t0 = time.perf_counter()
            result = pipe(image=img, prompt=args.prompt,
                          num_inference_steps=args.steps,
                          num_frames=args.frames,
                          generator=torch.Generator(device=device).manual_seed(0))
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        R.fail("rollout", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()

    frames = unwrap_frames(result)
    R.ok("rollout", f"{len(frames)} frames in {gen_s:.1f}s "
                    f"({args.steps} steps, {gen_s / max(args.steps, 1):.2f}s/step)")
    vram = probe.report(R, "rollout")

    # Check the shape here rather than letting the two savers below discover it:
    # a pipeline that changes its output layout should say so once, in the words
    # of the layout, not twice as two unrelated-looking encoder errors.
    frame_type = type(frames[0]).__name__ if len(frames) else "nothing"
    if len(frames) and _is_frame(frames[0]):
        R.ok("frame layout", f"{len(frames)} x {frame_type} — flat per-frame sequence")
    else:
        R.fail("frame layout", f"{type(result).__name__} unwrapped to "
                               f"{type(frames).__name__} of {frame_type}, which is not "
                               "a frame — the pipeline's output shape changed")

    R.section("artifacts")
    mp4_path = os.path.join(out_dir, "rollout.mp4")
    try:
        from diffusers.utils import export_to_video
        export_to_video(frames, mp4_path, fps=8)
        confirm_artifact(R, mp4_path)
    except Exception as exc:  # noqa: BLE001
        R.fail("export_to_video", f"{type(exc).__name__}: {exc}")

    first_path = os.path.join(out_dir, "rollout_first_frame.png")
    try:
        save_png(frames[0], first_path)
        confirm_artifact(R, first_path, min_bytes=256)
    except Exception as exc:  # noqa: BLE001
        R.fail("first frame", f"{type(exc).__name__}: {exc}")

    meta.update({
        "generated": True,
        "input_image": img_src,
        "prompt": args.prompt,
        "num_frames": len(frames),
        "frame_type": frame_type,
        "num_inference_steps": args.steps,
        "generation_seconds": round(gen_s, 1),
        "vram": vram,
    })
    confirm_artifact(R, write_metadata(R, out_dir, meta), min_bytes=64)
    return R.finish()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
