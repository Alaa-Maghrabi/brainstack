#!/usr/bin/env python3
"""Fine-tune GR00T N1.7-3B on the NFS `lerobot/libero` dataset (embodiment `libero_sim`).

This is upstream's single-node fine-tune (gr00t/experiment/launch_finetune.py at
the pinned commit) with three changes, each explained where it happens:

  1. the dataset is the LeRobot v3.0 copy at /models/libero, read through
     `libero_v3.LiberoV3EpisodeLoader` over a metadata-only view (see libero_v3.py);
  2. the gated backbone is resolved offline from the manifest copy and its
     absence fails fast with the licence request URL (groot_common.py);
  3. a Trainer callback records the logged loss per step and the process writes
     `<output>/train_summary.json` (first/last loss, steps, measured peak VRAM,
     wall clock, checkpoint path) for the host wrapper to log to tracking —
     nothing is scraped from stdout.

Usage (inside brainstack-groot, NFS mounted):
    python finetune_libero.py [--steps 200] [--batch-size 8] [--output DIR]
                              [--dataset /models/libero] [--view DIR] [--check-data]
                              [--save-steps N --save-optimizer] [--resume [CHECKPOINT]]

Everything that is specific to LIBERO sits in the `Recipe` at the top (dataset,
view, embodiment tag, bridge module, data check). `finetune_z1.py` runs the same
`main()` with a Z1 recipe, so the two fine-tunes cannot drift apart.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import groot_common as gc  # noqa: E402
import libero_v3  # noqa: E402

DEFAULT_DATASET = os.environ.get("GROOT_LIBERO_DATASET", "/models/libero")
DEFAULT_VIEW = os.environ.get("GROOT_LIBERO_VIEW", "/checkpoints/groot/datasets/libero-groot-view")
DEFAULT_OUTPUT = os.environ.get("GROOT_TRAIN_OUTPUT", "/checkpoints/groot/finetune/groot-n1.7-libero")
EMBODIMENT = "libero_sim"


@dataclasses.dataclass(frozen=True)
class Recipe:
    """What differs between two fine-tunes of the same model: the data and its embodiment."""

    name: str                 # short id: "libero", "z1"
    run: str                  # the `run` written into train_summary.json
    dataset_label: str        # the `dataset` written into train_summary.json
    embodiment: str           # EmbodimentTag name or value
    default_dataset: str
    default_view: str
    default_output: str
    bridge: object            # module with ensure_view(source, view, force=) and install_loader()
    check_data: object        # callable(view) -> exit code, for --check-data (no GPU, no model)
    missing_dataset_hint: str
    doc: str
    # Registers the modality config of an embodiment upstream does not ship
    # (NEW_EMBODIMENT). Must run before the training config is built.
    register: object = None
    use_relative_action: bool = True


def parse_args(recipe: Recipe) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=recipe.doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=200, help="optimizer steps (default: a 200-step wiring proof)")
    ap.add_argument("--batch-size", type=int, default=8, help="global batch size on the one GPU")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--output", default=recipe.default_output)
    ap.add_argument("--dataset", default=recipe.default_dataset, help="LeRobot v3.0 root (read-only NFS copy)")
    ap.add_argument("--view", default=recipe.default_view, help="where the metadata-only GR00T view is written")
    ap.add_argument("--rebuild-view", action="store_true")
    ap.add_argument("--base-model", default=gc.DEFAULT_CHECKPOINT)
    ap.add_argument("--backbone", default=gc.DEFAULT_BACKBONE)
    ap.add_argument("--save-steps", type=int, default=None, help="default: --steps, i.e. one checkpoint at the end")
    ap.add_argument("--save-total-limit", type=int, default=5)
    ap.add_argument("--save-optimizer", action="store_true",
                    help="keep optimizer/scheduler state (resumable, ~2x disk). Default saves the model only.")
    ap.add_argument("--resume", nargs="?", const="latest", default=None, metavar="CHECKPOINT",
                    help="continue an interrupted run from <output>/checkpoint-N (the latest, or the given "
                         "dir). Needs a checkpoint written with --save-optimizer; implies --save-optimizer.")
    ap.add_argument("--log-every", type=int, default=None, help="loss log period; default every ~5%% of the run, max 10")
    ap.add_argument("--optim", default="adafactor",
                    help="HF Trainer optimizer. Default adafactor: upstream's adamw_torch keeps two fp32 "
                         "states for the 1.62B trainable params (~13 GB) and, with fp32 params + grads "
                         "(~19 GB), does not fit the 32 GB 5090. See groot/README.md.")
    ap.add_argument("--grad-checkpointing", action="store_true", help="trade compute for activation memory")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--shard-size", type=int, default=1024)
    ap.add_argument("--episode-sampling-rate", type=float, default=0.1)
    ap.add_argument("--num-shards-per-epoch", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tune-llm", action="store_true", help="also train the LLM (upstream default: frozen)")
    ap.add_argument("--tune-visual", action="store_true", help="also train the vision tower (upstream default: frozen)")
    ap.add_argument("--no-tune-projector", action="store_true")
    ap.add_argument("--no-tune-diffusion", action="store_true")
    ap.add_argument("--check-data", action="store_true",
                    help="build the view, load one episode through the loader, print shapes, exit (no GPU, no model)")
    ap.add_argument("--require-device", choices=["cuda"], default=None)
    return ap.parse_args()


def check_data(view: str, episode: int = 0) -> int:
    """Prove the v3 bridge on the real data: one episode through the upstream loader API."""
    import numpy as np
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag

    cls = libero_v3.make_loader_class()
    mc = MODALITY_CONFIGS[EMBODIMENT]
    t0 = time.perf_counter()
    loader = cls(dataset_path=view, modality_configs=mc)
    df = loader[episode]
    dt = time.perf_counter() - t0
    print(f"check-data: {len(loader)} episodes in the view; episode {episode} -> {len(df)} rows in {dt:.1f}s")
    for col in df.columns:
        v = df[col].iloc[0]
        shape = getattr(v, "shape", None)
        print(f"  {col:50s} {str(shape) if shape is not None else type(v).__name__}")
    step = extract_step_data(df, 0, mc, EmbodimentTag.LIBERO_PANDA)
    for k, v in step.images.items():
        arr = np.asarray(v)
        print(f"  video.{k}: {arr.shape} {arr.dtype}")
    for k, v in step.states.items():
        print(f"  state.{k}: {np.asarray(v).shape}")
    for k, v in step.actions.items():
        print(f"  action.{k}: {np.asarray(v).shape}")
    g = np.concatenate([np.asarray(a).reshape(-1) for a in df["action.gripper"]])
    print(f"  action.gripper values after remap: {sorted(set(np.round(g, 3).tolist()))[:6]} (1 = open, 0 = close)")
    print(f"  text: {step.text!r}")
    stats = loader.get_dataset_statistics()
    print(f"  stats: action.gripper q01/q99 = {stats['action']['gripper']['q01']}/{stats['action']['gripper']['q99']}")
    bad = [k for k in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
           if f"state.{k}" not in df.columns or f"action.{k}" not in df.columns]
    if bad or not set(g.tolist()) <= {0.0, 1.0}:
        print(f"CHECK_DATA_FAILED: missing {bad}, gripper values {set(g.tolist())}", file=sys.stderr)
        return 1
    print("CHECK_DATA_OK")
    return 0


def checkpoint_step(path: str) -> int | None:
    name = os.path.basename(os.path.normpath(path))
    return int(name.split("-", 1)[1]) if name.startswith("checkpoint-") and name[11:].isdigit() else None


def resolve_resume(output: str, which: str) -> str | None:
    """The checkpoint dir to resume from, or None (message printed) if there is no usable one.

    `which` is "latest" (highest checkpoint-N under <output>) or an explicit dir. Resuming
    needs the optimizer/scheduler/RNG state, i.e. a checkpoint written with --save-optimizer:
    HF Trainer would otherwise restore global_step and silently re-init the optimizer.
    """
    if which == "latest":
        cands = [os.path.join(output, d) for d in os.listdir(output)] if os.path.isdir(output) else []
        cands = [c for c in cands if os.path.isdir(c) and checkpoint_step(c) is not None]
        if not cands:
            print(f"resume: no checkpoint-N under {output} — nothing to resume from", file=sys.stderr)
            return None
        path = max(cands, key=checkpoint_step)
    else:
        path = which
        if not os.path.isdir(path):
            print(f"resume: {path} is not a directory", file=sys.stderr)
            return None
    missing = [f for f in ("trainer_state.json", "scheduler.pt") if not os.path.exists(os.path.join(path, f))]
    if missing or not any(f.startswith("optimizer") for f in os.listdir(path)):
        print(f"resume: {path} lacks optimizer/scheduler state ({missing or 'optimizer.*'}) — it was saved "
              "with save_only_model; resuming would re-init the optimizer, refusing", file=sys.stderr)
        return None
    return path


LIBERO = Recipe(
    name="libero",
    run="groot-n1.7-libero-finetune",
    dataset_label="lerobot/libero",
    embodiment=EMBODIMENT,
    default_dataset=DEFAULT_DATASET,
    default_view=DEFAULT_VIEW,
    default_output=DEFAULT_OUTPUT,
    bridge=libero_v3,
    check_data=check_data,
    missing_dataset_hint="run `make models.pull NAME=libero`",
    doc=__doc__,
)


def main(recipe: Recipe = LIBERO) -> int:
    args = parse_args(recipe)
    t_start = time.time()

    gc.backbone_preflight(args.backbone)
    if not os.path.isfile(os.path.join(args.base_model, "config.json")):
        print(f"base model {args.base_model} has no config.json — run `make models.pull NAME=groot-n1.7-3b`",
              file=sys.stderr)
        return gc.EXIT_PRECONDITION
    if not os.path.isfile(os.path.join(args.dataset, "meta", "info.json")):
        print(f"dataset {args.dataset} has no meta/info.json — {recipe.missing_dataset_hint}", file=sys.stderr)
        return gc.EXIT_PRECONDITION

    marker = recipe.bridge.ensure_view(args.dataset, args.view, force=args.rebuild_view)
    print(f"view: {args.view} <- {marker['source']} ({marker['episodes']} episodes, "
          f"{marker['frames']} frames, {marker['tasks']} tasks, {marker['codebase_version']})")

    if args.check_data:
        if recipe.register is not None:
            recipe.register()
        return recipe.check_data(args.view)

    import torch

    if args.require_device == "cuda" and not torch.cuda.is_available():
        print("FAIL: --require-device cuda but no CUDA device is visible", file=sys.stderr)
        return 1
    resume_from = None
    if args.resume:
        resume_from = resolve_resume(args.output, args.resume)
        if resume_from is None:
            return gc.EXIT_PRECONDITION
        if not args.save_optimizer:
            print("resume: --save-optimizer implied (upstream refuses save_only_model + resume)")
            args.save_optimizer = True
    elif os.path.exists(args.output) and os.listdir(args.output):
        print(f"output {args.output} exists and is not empty — pass a new --output "
              "(a rerun into an existing run dir would overwrite it), or --resume to continue it", file=sys.stderr)
        return gc.EXIT_PRECONDITION

    # The three deviations from launch_finetune.py, in order. A custom embodiment's
    # modality config goes in first: the config below and gr00t.data.stats read the table.
    if recipe.register is not None:
        recipe.register()
    recipe.bridge.install_loader()
    alias = gc.alias_backbone(args.backbone)
    print(f"backbone: {gc.BACKBONE_HUB_ID} -> {alias} -> {args.backbone} (hub offline)")

    from transformers import TrainerCallback

    from gr00t.configs.base_config import get_default_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    import gr00t.experiment.experiment as experiment

    losses: list[tuple[int, float]] = []

    class LossRecorder(TrainerCallback):
        def on_log(self, _args, state, _control, logs=None, **_kw):
            if logs and "loss" in logs:
                losses.append((int(state.global_step), float(logs["loss"])))

        def on_train_end(self, _args, state, _control, **_kw):
            # On a resume the Trainer restores log_history from trainer_state.json, so
            # this is the whole run's curve, not just this segment's; prefer it.
            full = [(int(e["step"]), float(e["loss"])) for e in state.log_history if "loss" in e]
            if len(full) > len(losses):
                losses[:] = full

    class RecordingTrainer(experiment.Gr00tTrainer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.add_callback(LossRecorder())

    experiment.Gr00tTrainer = RecordingTrainer

    tag = EmbodimentTag.resolve(recipe.embodiment)
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    action_horizon = len(MODALITY_CONFIGS[tag.value]["action"].delta_indices)
    save_steps = args.save_steps or args.steps
    log_every = args.log_every or max(1, min(10, args.steps // 20))

    # ---- exactly what launch_finetune.py does with a FinetuneConfig, minus wandb
    config = get_default_config().load_dict({
        "data": {
            "download_cache": False,
            "datasets": [{"dataset_paths": [args.view], "mix_ratio": 1.0, "embodiment_tag": tag.value}],
        },
    })
    config.load_config_path = None
    m, t, d = config.model, config.training, config.data
    m.tune_llm = args.tune_llm
    m.tune_visual = args.tune_visual
    m.tune_projector = not args.no_tune_projector
    m.tune_diffusion_model = not args.no_tune_diffusion
    m.state_dropout_prob = 0.2
    m.strict_vl_padding_mask = None
    m.strict_action_padding_mask = None
    m.random_rotation_angle = None
    m.color_jitter_params = None
    m.use_percentiles = True
    m.extra_augmentation_config = None
    m.load_bf16 = False
    m.reproject_vision = False
    m.model_name = gc.BACKBONE_HUB_ID
    m.backbone_trainable_params_fp32 = True
    m.use_relative_action = recipe.use_relative_action

    t.experiment_name = None  # output_dir IS the run dir (no nested experiment subdir)
    t.start_from_checkpoint = args.base_model
    t.optim = args.optim  # upstream: adamw_torch — see --optim help for why the default differs
    t.gradient_checkpointing = args.grad_checkpointing
    t.global_batch_size = args.batch_size
    t.gradient_accumulation_steps = args.grad_accum
    t.dataloader_num_workers = args.num_workers
    t.learning_rate = args.lr
    t.output_dir = args.output
    t.save_steps = save_steps
    t.save_total_limit = args.save_total_limit
    t.num_gpus = 1
    t.use_wandb = False
    t.max_steps = args.steps
    t.weight_decay = args.weight_decay
    t.warmup_ratio = args.warmup_ratio
    t.logging_steps = log_every
    t.save_only_model = not args.save_optimizer
    # HF Trainer: a path resumes from it; upstream sets ignore_data_skip so no replay of seen batches.
    t.resume_from_checkpoint = resume_from if resume_from else False
    t.skip_weight_loading = False
    t.transformers_local_files_only = True

    d.shard_size = args.shard_size
    d.episode_sampling_rate = args.episode_sampling_rate
    d.num_shards_per_epoch = args.num_shards_per_epoch
    d.seed = args.seed

    print(f"train: {args.steps} steps, batch {args.batch_size} x accum {args.grad_accum}, lr {args.lr}, "
          f"optim {t.optim}, grad ckpt {t.gradient_checkpointing}, save every {save_steps}, "
          f"log every {log_every}, embodiment {tag.value}")
    print(f"       tune llm={m.tune_llm} visual={m.tune_visual} projector={m.tune_projector} "
          f"diffusion={m.tune_diffusion_model}; save_only_model={t.save_only_model}")
    print(f"output: {args.output}")
    if resume_from:
        print(f"resume: {resume_from} (step {checkpoint_step(resume_from)}) -> {args.steps}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    try:
        experiment.run(config)
    except Exception as exc:  # noqa: BLE001
        print(f"TRAIN_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    wall_train = time.time() - t_train

    ckpt = os.path.join(args.output, f"checkpoint-{args.steps}")
    if not os.path.isfile(os.path.join(ckpt, "config.json")):
        # save_steps did not divide the run; the root save_model() output is the fallback.
        ckpt = args.output
    if not losses:
        print("TRAIN_FAILED: the trainer logged no loss (logging_steps > steps?)", file=sys.stderr)
        return 1

    vram = gc.vram_summary()
    summary = {
        "run": recipe.run,
        "recipe": recipe.name,
        "model": "GR00T-N1.7-3B",
        "base_model": args.base_model,
        "backbone": gc.BACKBONE_HUB_ID,
        "backbone_local": args.backbone,
        "gr00t_commit": gc.GR00T_COMMIT,
        "embodiment_tag": tag.name,
        "embodiment_value": tag.value,
        "dataset": recipe.dataset_label,
        "dataset_root": args.dataset,
        "view": args.view,
        "view_marker": marker,
        "train_steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "learning_rate": args.lr,
        "seed": int(args.seed),
        "action_horizon": action_horizon,
        "action_representation": marker.get("action_representation"),
        "optim": t.optim,
        "gradient_checkpointing": t.gradient_checkpointing,
        "logging_steps": log_every,
        "save_steps": save_steps,
        "save_only_model": t.save_only_model,
        "tune": {"llm": m.tune_llm, "visual": m.tune_visual, "projector": m.tune_projector,
                 "diffusion": m.tune_diffusion_model},
        "train_loss_first": losses[0][1],
        "train_loss_first_step": losses[0][0],
        "train_loss": losses[-1][1],
        "train_loss_last_step": losses[-1][0],
        "losses": losses,
        "wall_clock_s": round(wall_train, 1),  # this process's training time only (a segment, if resumed)
        "wall_clock_total_s": round(time.time() - t_start, 1),
        "resumed_from": resume_from,
        "resumed_from_step": checkpoint_step(resume_from) if resume_from else None,
        "vram": vram,
        "checkpoint": ckpt,
        "gripper_action_remap": marker.get("gripper_action_remap"),
        "torch": torch.__version__,
        "written_at": gc.now_iso(),
    }
    path = os.path.join(args.output, "train_summary.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(f"\ntrain result: steps={args.steps} loss {losses[0][1]:.4f} (step {losses[0][0]}) -> "
          f"{losses[-1][1]:.4f} (step {losses[-1][0]}), wall {wall_train:.0f}s, "
          f"peak VRAM {vram.get('peak_allocated_gib')} GiB allocated")
    print(f"checkpoint:   {ckpt}")
    print(f"summary:      {path}")
    print("TRAIN_OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
