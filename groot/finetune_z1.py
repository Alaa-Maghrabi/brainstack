#!/usr/bin/env python3
"""Fine-tune GR00T N1.7-3B on the Z1 pick-and-place harvest (new embodiment: 6 joints + gripper).

The recipe is `finetune_libero.py`'s, shared not copied: this file only says what
is different for the Z1 and then runs the same `main()`:

  * the dataset is the Isaac harvest `brainstack/z1_sim_pickplace_v0` (LeRobot
    v3.0, frames as PNGs INSIDE the data parquet), read through
    `z1_v3.Z1V3EpisodeLoader` over a metadata-only view;
  * the embodiment is upstream's custom-robot tag `NEW_EMBODIMENT`, with the
    modality config of `z1_v3.py` registered in-process: one camera (`front`),
    state arm(6) + gripper(1) joint positions, action arm(6) relative to the
    state + gripper(1) absolute, 16-step chunks, the episode's instruction;
  * everything else — base model, gated backbone, optimizer, what is trained,
    checkpoints, --resume, train_summary.json — is the LIBERO run's.

Usage (inside brainstack-groot; NFS checkpoints at /checkpoints, datasets at /data):
    python finetune_z1.py [--steps 200] [--batch-size 8] [--output DIR]
                          [--dataset /data/lerobot/brainstack/z1_sim_pickplace_v0] [--view DIR]
                          [--check-data] [--save-steps N --save-optimizer] [--resume [CHECKPOINT]]

Serve the result (the checkpoint carries the modality config and statistics):
    make groot.serve ARGS="--policy <output>/checkpoint-N --embodiment NEW_EMBODIMENT"
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import finetune_libero as ft  # noqa: E402
import z1_v3  # noqa: E402

DEFAULT_DATASET = os.environ.get("GROOT_Z1_DATASET", "/data/lerobot/brainstack/z1_sim_pickplace_v0")
DEFAULT_VIEW = os.environ.get("GROOT_Z1_VIEW", "/checkpoints/groot/datasets/z1-pickplace-groot-view")
DEFAULT_OUTPUT = os.environ.get("GROOT_Z1_TRAIN_OUTPUT", "/checkpoints/groot/finetune/groot-n1.7-z1-pickplace")


def check_data(view: str, episode: int = 0) -> int:
    """Prove the Z1 bridge on the real data: one episode through the upstream loader API (no GPU, no model)."""
    import numpy as np
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag

    mc = z1_v3.register_modality_config()
    cls = z1_v3.make_loader_class()
    t0 = time.perf_counter()
    loader = cls(dataset_path=view, modality_configs=mc)
    df = loader[episode]
    dt = time.perf_counter() - t0
    print(f"check-data: {len(loader)} episodes in the view; episode {episode} -> {len(df)} rows in {dt:.1f}s "
          "(includes reading the whole image column once)")
    for col in df.columns:
        v = df[col].iloc[0]
        shape = getattr(v, "shape", None)
        print(f"  {col:50s} {str(shape) if shape is not None else type(v).__name__}")
    t0 = time.perf_counter()
    loader[min(episode + 1, len(loader) - 1)]
    print(f"  a second episode (image column cached): {time.perf_counter() - t0:.2f}s")
    step = extract_step_data(df, 0, mc, EmbodimentTag.NEW_EMBODIMENT)
    problems = []
    for k, v in step.images.items():
        arr = np.asarray(v)
        print(f"  video.{k}: {arr.shape} {arr.dtype}, mean {arr.mean():.1f}")
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8 or arr.max() == arr.min():
            problems.append(f"video.{k} {arr.shape} {arr.dtype} (blank or not RGB uint8)")
    dims = {"arm": z1_v3.ARM_DOF, "gripper": 1}
    for kind, got in (("state", step.states), ("action", step.actions)):
        for k, dim in dims.items():
            shape = np.asarray(got[k]).shape if k in got else None
            want = (1, dim) if kind == "state" else (z1_v3.ACTION_HORIZON, dim)
            print(f"  {kind}.{k}: {shape}")
            if shape != want:
                problems.append(f"{kind}.{k} {shape}, expected {want}")
    arm0 = np.asarray(step.actions["arm"])[0] - np.asarray(step.states["arm"])[0]
    print(f"  action.arm[0] - state.arm (what RELATIVE trains on at step 0): {np.round(arm0, 4).tolist()}")
    print(f"  text: {step.text!r}")
    if not step.text:
        problems.append("empty instruction")
    stats = loader.get_dataset_statistics()
    print(f"  stats: action.gripper q01/q99 = {stats['action']['gripper']['q01']}/{stats['action']['gripper']['q99']}"
          f"; relative_action stats {'present' if 'relative_action' in stats else 'not written yet (first train run)'}")
    if problems:
        print(f"CHECK_DATA_FAILED: {problems}", file=sys.stderr)
        return 1
    print("CHECK_DATA_OK")
    return 0


Z1 = ft.Recipe(
    name="z1",
    run="groot-n1.7-z1-pickplace-finetune",
    dataset_label="brainstack/z1_sim_pickplace_v0",
    embodiment=z1_v3.EMBODIMENT_TAG_NAME,
    default_dataset=DEFAULT_DATASET,
    default_view=DEFAULT_VIEW,
    default_output=DEFAULT_OUTPUT,
    bridge=z1_v3,
    check_data=check_data,
    missing_dataset_hint='harvest it: `make isaac.harvest ARGS="--task pick_place"` (and mount the datasets at /data)',
    doc=__doc__,
    register=z1_v3.register_modality_config,
)


if __name__ == "__main__":
    try:
        sys.exit(ft.main(Z1))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
