#!/usr/bin/env python3
"""V-JEPA 2 smoke: one imagined rollout from a single image. No training.

**What "rollout" means for a JEPA model.** V-JEPA 2 is a *joint-embedding*
predictive architecture: it predicts future/masked content in REPRESENTATION
space and has no pixel decoder. So the artifact here is a predicted latent
trajectory, not a video — that is the model working as designed, not a shortcut.
Anything claiming V-JEPA 2 emitted frames is decoding with something else.

The rollout: the single input image becomes frame 0 of a clip; the encoder sees
only the frame-0 patches (the context), and the predictor is asked for the
latents of every later frame (the targets). That is a genuine open-loop
imagination — the model never sees the future frames it predicts.

Artifacts, all on NFS:
    rollout_latents.npz      predicted latents + the frame-0 context embedding
    rollout_preview.png      per-step latent-drift curve + the input frame
    rollout_metadata.json    shapes, timings, VRAM, checkpoint revision

Usage:
    python smoke_vjepa2.py [--device auto|cuda|cpu] [--require-device cuda]
                           [--checkpoint PATH] [--image PATH] [--frames N]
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

CHECKPOINT = os.environ.get("VJEPA2_CHECKPOINT", "/models/vjepa2")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=os.environ.get("SMOKE_DEVICE", "auto"),
                    choices=["auto", "cuda", "cpu"])
    ap.add_argument("--require-device", default=os.environ.get("SMOKE_REQUIRE_DEVICE") or None,
                    choices=["cuda", "cpu"])
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--image", default=os.environ.get("WM_INPUT_IMAGE") or None,
                    help="single input image; a synthetic scene is used if omitted")
    ap.add_argument("--frames", type=int, default=int(os.environ.get("WM_FRAMES", "16")),
                    help="clip length; frame 0 is context, the rest are imagined")
    args = ap.parse_args()

    R = Report("brainstack worldmodels — V-JEPA 2 imagined-rollout smoke")
    print("  setup + one prediction only; this script never trains")

    device = check_torch(R, args.device, args.require_device)
    out_dir = artifact_dir("vjepa2")
    check_nfs(R, {"WM_OUTPUT_DIR": OUTPUT_ROOT,
                  "VJEPA2_CHECKPOINT": args.checkpoint,
                  "artifact dir": out_dir})

    import numpy as np
    import torch
    from transformers import VJEPA2Model, VJEPA2VideoProcessor

    R.section("load V-JEPA 2")
    if not os.path.isdir(args.checkpoint):
        R.fail("checkpoint", f"{args.checkpoint} missing — run "
                             "`make models.pull NAME=vjepa2`")
        return R.finish()

    t0 = time.perf_counter()
    try:
        model = VJEPA2Model.from_pretrained(args.checkpoint, dtype=torch.float32)
        processor = VJEPA2VideoProcessor.from_pretrained(args.checkpoint)
    except Exception as exc:  # noqa: BLE001
        R.fail("from_pretrained", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()
    load_s = time.perf_counter() - t0

    wb = weight_bytes(model)
    R.ok("loaded", f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params, "
                   f"{wb / 2**30:.2f} GiB of weights (fp32) in {load_s:.1f}s")
    if not hasattr(model, "predictor"):
        R.fail("predictor", "this checkpoint has no JEPA predictor — it cannot imagine")
        return R.finish()
    R.ok("predictor present", type(model.predictor).__name__)

    cfg = model.config
    patch, tubelet = cfg.patch_size, cfg.tubelet_size
    R.ok("config", f"crop {cfg.crop_size}, patch {patch}, tubelet {tubelet}, "
                   f"hidden {cfg.hidden_size}")

    # ----------------------------------------------------------------- sample
    R.section("input")
    img, img_src = make_input_image(args.image, cfg.crop_size)
    # The clip must be a whole number of tubelets deep.
    frames = max(tubelet * 2, (args.frames // tubelet) * tubelet)
    R.ok("input image", f"{img_src} @ {img.size[0]}x{img.size[1]}")

    # Frame 0 is the observation; the rest start as copies and are never shown to
    # the encoder — the context mask below is what makes this open loop.
    clip = np.repeat(np.asarray(img)[None, ...], frames, axis=0)
    inputs = processor(list(clip), return_tensors="pt")
    pixel = inputs["pixel_values_videos"].to(device=device, dtype=torch.float32)
    R.ok("clip tensor", f"{tuple(pixel.shape)} (frames={frames}, tubelet={tubelet})")

    model = model.to(device).eval()

    # Patch grid: (frames/tubelet) temporal steps x (crop/patch)^2 spatial patches.
    n_t = frames // tubelet
    n_s = (cfg.crop_size // patch) ** 2
    total_patches = n_t * n_s
    ctx_idx = torch.arange(0, n_s, device=device)                  # step 0 only
    tgt_idx = torch.arange(n_s, total_patches, device=device)      # every later step
    R.ok("masks", f"context {ctx_idx.numel()} patches (t=0), "
                  f"target {tgt_idx.numel()} patches (t=1..{n_t - 1})")

    # ----------------------------------------------------------- one rollout
    R.section("one imagined rollout (no training)")
    probe = VramProbe(device)
    try:
        with probe, torch.inference_mode():
            # Warm-up is not the measurement: it pays for lazy kernel loads and
            # first-call allocation, which never recur.
            model(pixel_values_videos=pixel,
                  context_mask=[ctx_idx.unsqueeze(0)],
                  target_mask=[tgt_idx.unsqueeze(0)])
            if device == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            out = model(pixel_values_videos=pixel,
                        context_mask=[ctx_idx.unsqueeze(0)],
                        target_mask=[tgt_idx.unsqueeze(0)])
            if device == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        R.fail("rollout", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return R.finish()

    pred = out.predictor_output.last_hidden_state
    ctx = out.last_hidden_state
    R.ok("predicted latents", f"shape {tuple(pred.shape)}, dtype {pred.dtype}")
    R.ok("context embedding", f"shape {tuple(ctx.shape)}")
    R.ok("latency", f"{latency_ms:.0f} ms on {device} (after warm-up)")
    if not torch.isfinite(pred).all():
        R.fail("values", "the predicted latents contain NaN or Inf")
    else:
        R.ok("values finite", f"min {pred.min().item():.4f} max {pred.max().item():.4f}")

    if pred.shape[1] != tgt_idx.numel():
        R.fail("shape", f"predicted {pred.shape[1]} patches, asked for {tgt_idx.numel()}")
    else:
        R.ok("shape matches the target mask", str(tgt_idx.numel()))

    vram = probe.report(R, "rollout")

    # Two metrics, because they answer different questions:
    #   drift  — distance from the observed frame-0 latent. How far the imagined
    #            world has moved from what was actually seen.
    #   step   — distance between consecutive imagined steps. Whether the rollout
    #            is a trajectory at all, or the same latent repeated.
    # Drift alone cannot tell those apart: a constant-but-distant prediction has
    # large drift and zero step delta.
    pred_steps = pred[0].reshape(n_t - 1, n_s, -1).float()
    anchor = ctx[0, :n_s].float().mean(0)
    means = [pred_steps[i].mean(0) for i in range(n_t - 1)]
    drift = [float(torch.linalg.vector_norm(m - anchor)) for m in means]
    step_delta = [float(torch.linalg.vector_norm(means[i + 1] - means[i]))
                  for i in range(len(means) - 1)]
    R.ok("latent drift from t=0", ", ".join(f"{d:.2f}" for d in drift))
    R.ok("step-to-step delta", ", ".join(f"{d:.2f}" for d in step_delta))

    # A static input clip has no motion to extrapolate, so a near-stationary
    # rollout is the correct answer here, not a bug — but it must be stated,
    # because a reader would otherwise assume the rollout is dynamic.
    mean_step = sum(step_delta) / max(len(step_delta), 1)
    mean_drift = sum(drift) / max(len(drift), 1)
    ratio = mean_step / mean_drift if mean_drift else 0.0
    if ratio < 0.05:
        R.info(f"rollout is near-stationary (mean step delta {mean_step:.2f} is "
               f"{ratio * 100:.1f}% of mean drift {mean_drift:.2f}). Expected: the "
               "input is one still image tiled into a clip, so there is no motion "
               "to extrapolate and no action conditioning to drive change. "
               "Action-conditioned rollouts need V-JEPA 2-AC, which Meta has not "
               "published on the Hub — see worldmodels/README.md.")
    else:
        R.ok("rollout is dynamic", f"mean step delta {mean_step:.2f} "
                                   f"({ratio * 100:.1f}% of drift)")

    # ---------------------------------------------------------------- artifacts
    R.section("artifacts")
    npz_path = os.path.join(out_dir, "rollout_latents.npz")
    np.savez_compressed(
        npz_path,
        predicted_latents=pred[0].float().cpu().numpy(),
        context_embedding=ctx[0].float().cpu().numpy(),
        drift_per_step=np.asarray(drift, dtype=np.float32),
        step_delta=np.asarray(step_delta, dtype=np.float32),
        context_patch_index=ctx_idx.cpu().numpy(),
        target_patch_index=tgt_idx.cpu().numpy(),
    )
    confirm_artifact(R, npz_path)

    png_path = os.path.join(out_dir, "rollout_preview.png")
    try:
        _write_preview(png_path, img, drift)
        confirm_artifact(R, png_path, min_bytes=256)
    except Exception as exc:  # noqa: BLE001
        R.fail("preview", f"{type(exc).__name__}: {exc}")

    meta_path = write_metadata(R, out_dir, {
        "model": "V-JEPA 2",
        "checkpoint": args.checkpoint,
        "checkpoint_repo": "facebook/vjepa2-vitl-fpc64-256",
        "device": device,
        "input_image": img_src,
        "frames": frames,
        "tubelet_size": tubelet,
        "temporal_steps": n_t,
        "spatial_patches_per_step": n_s,
        "context_patches": int(ctx_idx.numel()),
        "target_patches": int(tgt_idx.numel()),
        "predicted_latents_shape": list(pred.shape),
        "context_embedding_shape": list(ctx.shape),
        "drift_per_step": [round(d, 4) for d in drift],
        "step_delta": [round(d, 4) for d in step_delta],
        "mean_step_delta": round(mean_step, 4),
        "mean_drift": round(mean_drift, 4),
        "near_stationary": ratio < 0.05,
        "latency_ms": round(latency_ms, 1),
        "load_seconds": round(load_s, 1),
        "weights_bytes": wb,
        "weights_gib_fp32": round(wb / 2**30, 3),
        "vram": vram,
        "note": "JEPA predicts in representation space; there is no pixel decoder, "
                "so the rollout is a latent trajectory rather than frames.",
        "trained": False,
    })
    confirm_artifact(R, meta_path, min_bytes=64)
    return R.finish()


def _write_preview(path: str, img, drift: list[float]) -> None:
    """Input frame beside a bar chart of per-step latent drift.

    Drawn with PIL rather than matplotlib — one less heavyweight dependency in
    an image that already carries torch and diffusers.
    """
    from PIL import Image, ImageDraw

    w, h = 640, 320
    canvas = Image.new("RGB", (w, h), (18, 18, 22))
    thumb = img.copy().resize((280, 280), Image.BICUBIC)
    canvas.paste(thumb, (20, 20))

    d = ImageDraw.Draw(canvas)
    d.text((20, 4), "input frame (t=0)", fill=(210, 210, 215))
    d.text((320, 4), "imagined latent drift per step", fill=(210, 210, 215))

    x0, y0, plot_w, plot_h = 320, 24, 300, 272
    d.rectangle([x0, y0, x0 + plot_w, y0 + plot_h], outline=(70, 70, 80))
    if drift:
        top = max(drift) or 1.0
        bw = max(1, plot_w // max(len(drift), 1))
        for i, v in enumerate(drift):
            bh = int((v / top) * (plot_h - 12))
            x = x0 + i * bw
            d.rectangle([x + 1, y0 + plot_h - bh, x + bw - 1, y0 + plot_h - 1],
                        fill=(90, 170, 240))
        d.text((x0 + 4, y0 + 4), f"max {top:.2f}", fill=(150, 150, 160))
    canvas.save(path)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
