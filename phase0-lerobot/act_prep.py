#!/usr/bin/env python3
"""Preparation steps `scripts/lerobot_train.sh` runs IN the phase0-lerobot image (CPU).

    python act_prep.py episodes --root /models/libero --suite libero_spatial
    python act_prep.py backbone --src /models/resnet18-imagenet/model.safetensors \
                                --dst /checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth

`episodes` — the episode indices of one LIBERO suite inside `lerobot/libero`.
    The dataset holds all four suites (40 tasks, 1693 episodes) and its v3.0 episode
    table carries no task column, so the mapping is read from the data parquet
    (`episode_index`, `task_index`) and joined with `meta/tasks.parquet` on the
    suite's task strings, which come from the installed LIBERO benchmark — not from
    a hardcoded index range. Prints `EPISODES=[...]` (the value of
    `--dataset.episodes`) and `EPISODES_INFO=...`.

`backbone` — ACT's ResNet-18 ImageNet weights without a download at train time.
    lerobot builds the backbone with `torchvision.models.resnet18(weights=
    "ResNet18_Weights.IMAGENET1K_V1")`, and torchvision fetches
    `resnet18-f37072fd.pth` from download.pytorch.org unless that file is already
    under `$TORCH_HOME/hub/checkpoints/`. This lab downloads nothing outside
    `models/manifest.yaml`, so the manifest pins `timm/resnet18.tv_in1k` (the same
    torchvision weights, republished on the Hub) and this step rewrites its
    safetensors into the file torchvision looks for, after a strict
    `load_state_dict` into torchvision's own resnet18.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def suite_tasks(suite: str) -> list[str]:
    from libero.libero import benchmark

    bench = benchmark.get_benchmark_dict()[suite]()
    return [bench.get_task(i).language for i in range(bench.n_tasks)]


def select_episodes(root: str, wanted_tasks: list[str]) -> tuple[list[int], dict]:
    """Episodes of `root` whose task string is in `wanted_tasks`, plus a small report."""
    import pandas as pd

    tasks = pd.read_parquet(os.path.join(root, "meta", "tasks.parquet"))
    index_of = {str(text): int(ti) for text, ti in zip(tasks.index, tasks["task_index"])}
    missing = [t for t in wanted_tasks if t not in index_of]
    if missing:
        raise SystemExit(f"{root}: {len(missing)} suite task(s) not in meta/tasks.parquet, e.g. {missing[0]!r}")
    wanted = {index_of[t] for t in wanted_tasks}

    files = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
    if not files:
        raise SystemExit(f"{root}/data/*/*.parquet: no data files")
    parts = [pd.read_parquet(f, columns=["episode_index", "task_index"]) for f in files]
    per_ep = pd.concat(parts).groupby("episode_index")["task_index"].agg(["first", "nunique", "count"])
    if int((per_ep["nunique"] > 1).sum()):
        raise SystemExit(f"{root}: some episodes carry more than one task_index — cannot split by suite")
    keep = per_ep[per_ep["first"].isin(wanted)]
    per_task = keep.groupby("first").size()
    report = {
        "episodes": int(len(keep)),
        "frames": int(keep["count"].sum()),
        "tasks": int(len(per_task)),
        "episodes_per_task_min": int(per_task.min()) if len(per_task) else 0,
        "episodes_per_task_max": int(per_task.max()) if len(per_task) else 0,
        "dataset_episodes": int(len(per_ep)),
    }
    if report["tasks"] != len(wanted):
        raise SystemExit(f"{root}: only {report['tasks']} of {len(wanted)} suite tasks have episodes")
    return sorted(int(i) for i in keep.index), report


def cmd_episodes(args: argparse.Namespace) -> int:
    episodes, report = select_episodes(args.root, suite_tasks(args.suite))
    print("EPISODES=" + json.dumps(episodes, separators=(",", ":")))
    print("EPISODES_INFO=" + json.dumps({"suite": args.suite, **report}, separators=(",", ":")))
    return 0


def cmd_backbone(args: argparse.Namespace) -> int:
    import torch
    import torchvision
    from safetensors.torch import load_file

    state = load_file(args.src)
    model = torchvision.models.resnet18(weights=None)
    model.load_state_dict(state, strict=True)  # same key set and shapes as torchvision's, or this raises
    os.makedirs(os.path.dirname(args.dst), exist_ok=True)
    tmp = args.dst + ".tmp"
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, args.dst)
    n = sum(p.numel() for p in model.parameters())
    print(f"BACKBONE_OK: {args.dst} ({n} params, from {args.src})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("episodes")
    p.add_argument("--root", required=True)
    p.add_argument("--suite", required=True, choices=SUITES)
    p.set_defaults(fn=cmd_episodes)
    p = sub.add_parser("backbone")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.set_defaults(fn=cmd_backbone)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
