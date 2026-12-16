"""make synergy.gen — generate one split's LeRobot v3 dataset on the Franka (Kit, GPU).

    isaaclab.sh -p synergy/generate.py --headless --split train --episodes 8
        [--first 0] [--instance-index 0] [--failure-fraction 0.5] [--max-steps 600]
        [--name p0sample] [--datasets-root /data] [--prereg none] [--git-commit SHA]
        [--ik-term held|corrected|stock] [--hold-loss-steps N] [--overwrite]
        [--manifest [--shard-size 50] [--families a,b] [--max-shards 0]]

Writes (container paths; /data = $NAS_DATASETS = /mnt/nas/datasets/brainstack):

    /data/lerobot/brainstack/synergy_franka_<name>_<split>/     the dataset (one split)
        meta/synergy_run.json                                     this run's summary
    /data/synergy/start_states/franka/<start_state_id>.json      shared by every arm

Every episode: seed from the split's block -> start state sampled, SAVED, re-LOADED
and restored (read-back checked) -> plan from the seed -> scripted expert with the
optional failure hook -> labels -> validated by the writer (split / seed block /
held-out pairs, recovery records) before it is accepted. An object lost in a transport
or tilt stage that follows a lift is picked up again under the LIFT label (D30); the
summary counts recoveries started / completed and cap hits. A restore mismatch or an env abort is counted
in the summary and the episode is NOT written; an unfinished episode IS written
(task_done False). Prints ``SYNERGY_GEN_SUMMARY: {json}`` then ``SYNERGY_GEN_OK``
once the dataset is on disk and re-validated from disk.

``--manifest`` builds a SHARDED dataset instead (``synergy/dataset_manifest.py``): the
split's episodes, with both object instances, are planned in ``manifest.json`` before
Kit boots; this run then builds the incomplete shards of ONE instance
(``--instance-index``, default: that of the first incomplete shard) into
``shards/<id>/``. Run the same command again for the other instance, and to resume
after an interruption: sealed shards are verified and never rewritten. Each run prints
``SYNERGY_MANIFEST_REMAINING: <n>`` (shards still to build) before ``SYNERGY_GEN_OK``;
at 0 the whole dataset is validated and ``SYNERGY_DATASET_OK`` is printed too.
``--first`` and ``--episodes`` name the planned range; a dataset is never extended in
place (more episodes = a new ``--name`` with another ``--first``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synergy import dataset_manifest, generator, schema, splits, start_states  # noqa: E402


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", required=True, choices=splits.SPLITS)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--first", type=int, default=0, help="episode number to start from inside the split's block")
    p.add_argument("--instance-index", type=int, default=None,
                   help="object instance of the split's DR partition (default 0; with --manifest: "
                        "the instance of the first incomplete shard)")
    p.add_argument("--failure-fraction", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--name", default="p0sample")
    p.add_argument("--datasets-root", default="/data")
    p.add_argument("--prereg", default="none")
    p.add_argument("--git-commit", default="unknown")
    p.add_argument("--ik-term", default="held", choices=("held", "corrected", "stock"),
                   help="arm action term: the corrected differential IK holding its commanded target "
                        "(default, D34/D39), the same without the held target (pre-D39, D29) or Isaac "
                        "Lab's stock one (paired comparisons only)")
    p.add_argument("--hold-loss-steps", type=int, default=generator.HOLD_LOSS_STEPS,
                   help="consecutive not-held steps that start a recovery lift (default: the D30 constant; "
                        "another value is for measuring it, recorded in every episode's metadata)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--manifest", action="store_true",
                   help="sharded dataset with every object instance of the split (see the module text)")
    p.add_argument("--shard-size", type=int, default=dataset_manifest.DEFAULT_SHARD_SIZE,
                   help="--manifest: episodes per shard")
    p.add_argument("--families", default="",
                   help="--manifest: comma-separated families (default: every family the split allows)")
    p.add_argument("--max-shards", type=int, default=0, help="--manifest: build at most N shards this run (0 = all)")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def dataset_root(datasets_root: str, name: str, split: str) -> Path:
    return Path(datasets_root) / "lerobot" / "brainstack" / f"synergy_franka_{name}_{split}"


def start_state_root(datasets_root: str) -> Path:
    return Path(datasets_root) / "synergy" / "start_states" / "franka"


def main() -> int:
    args = _parse()
    import isaaclab_tasks  # noqa: F401  (registers the gym ids)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    from synergy import franka_adapter

    try:   # before Kit boots: a test split never reaches the simulator unapproved (D11)
        splits.check_generation_allowed(args.split, args.prereg)
    except splits.SplitLeakError as exc:
        print(f"SYNERGY_GEN_FAIL: {exc}", flush=True)
        return 2
    out = dataset_root(args.datasets_root, args.name, args.split)
    if args.manifest:
        return _main_manifest(args, out)
    if args.instance_index is None:
        args.instance_index = 0
    if (out / dataset_manifest.MANIFEST_FILE).exists():   # --overwrite never deletes sealed shards
        print(f"SYNERGY_GEN_FAIL: {out} is a sharded dataset (pass --manifest, or another --name)", flush=True)
        return 2
    if out.exists():
        if not args.overwrite:
            print(f"SYNERGY_GEN_FAIL: {out} exists (pass --overwrite)", flush=True)
            return 2
        shutil.rmtree(out)
    scale = splits.dr_partition(args.split)["object_scale"][args.instance_index]
    env_cfg, _ = resolve_task_config(franka_adapter.TASK, None)   # no agent config: scripted expert
    franka_adapter.configure(env_cfg, scale, episode_s=(args.max_steps + 100) * 0.02, ik_term=args.ik_term)
    env_cfg.seed = splits.seed_for(args.split, args.first)
    if args.device is not None:
        env_cfg.sim.device = args.device
    rc = 1
    with launch_simulation(env_cfg, args):   # verdict printed INSIDE: app.close() can end the process
        try:
            rc = _run(env_cfg, args, out, scale)
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"SYNERGY_GEN_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _main_manifest(args, out: Path) -> int:
    """Plan (or re-read) the manifest, then build the incomplete shards of one instance."""
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    from synergy import franka_adapter

    if args.overwrite:
        print("SYNERGY_GEN_FAIL: --overwrite does not apply to --manifest: a shard is never overwritten", flush=True)
        return 2
    try:   # everything here happens before Kit boots
        manifest = dataset_manifest.build_manifest(
            args.split, args.episodes, name=args.name, first=args.first, shard_size=args.shard_size,
            families=[f for f in args.families.split(",") if f] or None,
            failure_fraction=args.failure_fraction, git_commit=args.git_commit, prereg=args.prereg,
            max_steps=args.max_steps, ik_term=args.ik_term, hold_loss_steps=args.hold_loss_steps)
        state = dataset_manifest.write_manifest(out, manifest)
        for sh in manifest["shards"]:
            if dataset_manifest.shard_states(out, manifest)[sh["id"]] == dataset_manifest.SEALED:
                dataset_manifest.verify_seal(out, manifest, sh)
    except (dataset_manifest.ManifestError, splits.SplitLeakError, KeyError) as exc:
        print(f"SYNERGY_GEN_FAIL: {type(exc).__name__}: {exc}", flush=True)
        return 2
    print(f"SYNERGY_MANIFEST: {state} {out / dataset_manifest.MANIFEST_FILE} "
          + json.dumps(dataset_manifest.plan_summary(manifest), sort_keys=True), flush=True)
    todo = dataset_manifest.incomplete_shards(out, manifest)
    if not todo:
        return _finish_manifest(out, manifest, [], time.time())
    idx = todo[0]["instance_index"] if args.instance_index is None else args.instance_index
    todo = dataset_manifest.incomplete_shards(out, manifest, idx)
    if not todo:
        left = len(dataset_manifest.incomplete_shards(out, manifest))
        print(f"SYNERGY_GEN_FAIL: no incomplete shard of instance {idx} ({left} of other instances)", flush=True)
        return 2
    scale = todo[0]["object_scale"]
    env_cfg, _ = resolve_task_config(franka_adapter.TASK, None)
    franka_adapter.configure(env_cfg, scale, episode_s=(args.max_steps + 100) * 0.02, ik_term=args.ik_term)
    env_cfg.seed = todo[0]["seeds"][0]
    if args.device is not None:
        env_cfg.sim.device = args.device
    rc = 1
    with launch_simulation(env_cfg, args):
        try:
            rc = _run_manifest(env_cfg, args, out, manifest, idx, scale)
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"SYNERGY_GEN_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _run_manifest(env_cfg, args, out: Path, manifest: dict, idx: int, scale: float) -> int:
    import gymnasium as gym

    from synergy import franka_adapter

    t0 = time.time()
    env = gym.make(franka_adapter.TASK, cfg=env_cfg)
    adapter = franka_adapter.FrankaLiftAdapter(env, scale, ik_term=args.ik_term)
    store = start_states.StartStateStore(start_state_root(args.datasets_root))
    built = []
    for sh in dataset_manifest.incomplete_shards(out, manifest, idx)[:args.max_shards or None]:
        t1 = time.time()
        print(f"shard {sh['id']} ({sh['object_instance']}, {len(sh['seeds'])} episodes)", flush=True)
        run = dataset_manifest.build_shard(
            out, manifest, sh, adapter, store, adapter.default_joint_pos(),
            skip_errors=(RuntimeError, franka_adapter.EpisodeAborted),
            run_extra={"ik_term_class": adapter.ik_term_class}, log=lambda m: print(m, flush=True))
        run["wall_s"] = round(time.time() - t1, 1)
        built.append(run)
        print("SYNERGY_SHARD_OK: " + json.dumps(run, sort_keys=True), flush=True)
    rc = _finish_manifest(out, manifest, built, t0)
    env.close()
    return rc


def _finish_manifest(out: Path, manifest: dict, built: list, t0: float) -> int:
    left = dataset_manifest.incomplete_shards(out, manifest)
    summary = {"split": manifest["split"], "dataset": str(out), "manifest_hash": manifest["manifest_hash"],
               "shards_built": [b["shard"] for b in built], "shards_remaining": [sh["id"] for sh in left],
               "episodes_written": sum(b["episodes_written"] for b in built),
               "task_done": sum(b["task_done"] for b in built),
               "skipped": [s for b in built for s in b["skipped"]],
               "frames": sum(b["frames"] for b in built), "wall_s": round(time.time() - t0, 1)}
    if not left:   # every shard sealed: the dataset as a whole, from disk
        whole = dataset_manifest.validate_logical(out, splits.load_compound_split()["held_out_pairs"])
        print("SYNERGY_DATASET_SUMMARY: " + json.dumps({k: v for k, v in whole.items() if k != "seeds"},
                                                       sort_keys=True), flush=True)
        print(f"SYNERGY_DATASET_OK: {whole['episodes']} of {whole['episodes_planned']} planned episodes, "
              f"{len(whole['skipped'])} skipped, {len(whole['shards'])} shards -> {out}", flush=True)
    print("SYNERGY_GEN_SUMMARY: " + json.dumps(summary, sort_keys=True), flush=True)
    print(f"SYNERGY_MANIFEST_REMAINING: {len(left)}", flush=True)
    print(f"SYNERGY_GEN_OK: {len(built)} shards built, {len(left)} remaining -> {out}", flush=True)
    return 0


def _run(env_cfg, args, out: Path, scale: float) -> int:
    import gymnasium as gym

    from synergy import franka_adapter

    t0 = time.time()
    held = splits.load_compound_split()["held_out_pairs"]
    env = gym.make(franka_adapter.TASK, cfg=env_cfg)
    adapter = franka_adapter.FrankaLiftAdapter(env, scale, ik_term=args.ik_term)
    store = start_states.StartStateStore(start_state_root(args.datasets_root))
    writer = schema.SynergyWriter(out, split=args.split, fps=round(1 / adapter.dt),
                                  held_out_pairs=held, prereg_version=args.prereg)
    specs = generator.episode_specs(args.split, args.episodes, held, args.failure_fraction, first=args.first)
    q0 = adapter.default_joint_pos()
    rows, skipped = [], []
    for spec in specs:
        st = start_states.sample_start_state(args.split, spec["seed"], q0, instance_index=args.instance_index)
        sid = store.save(st)
        try:
            r = generator.run_episode(adapter, store.load(sid), sid, spec["family"], spec["failure_type"],
                                      max_steps=args.max_steps, prereg_version=args.prereg,
                                      git_commit=args.git_commit, hold_loss_steps=args.hold_loss_steps)
        except (RuntimeError, franka_adapter.EpisodeAborted) as exc:
            skipped.append({**spec, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  episode seed={spec['seed']} {spec['family']}: SKIPPED {exc}", flush=True)
            continue
        writer.add_synergy_episode(r.data, r.meta, r.task)
        row = {"seed": spec["seed"], "family": spec["family"], "failure_type": r.meta["failure_type"],
               "failure_step": r.meta["failure_step"], "task_done": r.meta["task_done"],
               "steps": r.meta["steps"], "start_state_id": sid, "restore_errors": r.restore_errors,
               "recoveries_started": r.meta["recoveries_started"],
               "recoveries_completed": r.meta["recoveries_completed"],
               "recovery_cap_hit": r.meta["recovery_cap_hit"], "recoveries": r.meta["recoveries"],
               "hold_loss_ignored": r.meta["hold_loss_ignored"]}
        rows.append(row)
        print(f"  episode seed={spec['seed']} {spec['family']:20s} failure={row['failure_type']:18s} "
              f"at={row['failure_step']:4d} done={row['task_done']} steps={row['steps']} "
              f"recoveries={row['recoveries_completed']}/{row['recoveries_started']}"
              f"{' CAP' if row['recovery_cap_hit'] else ''}", flush=True)
    if not rows:
        print("SYNERGY_GEN_FAIL: no episode was written", flush=True)
        return 1
    writer.finalize()
    check = schema.validate_dataset(out)
    per_family: dict[str, list[int]] = {}
    for r in rows:
        d = per_family.setdefault(r["family"], [0, 0])
        d[0] += int(r["task_done"])
        d[1] += 1
    summary = {
        "split": args.split, "dataset": str(out), "episodes_written": len(rows), "skipped": skipped,
        "frames": check["frames"], "task_done": sum(r["task_done"] for r in rows),
        "per_family_done": {k: f"{a}/{b}" for k, (a, b) in per_family.items()},
        "failures_scheduled": sum(r["failure_type"] != "none" for r in rows),
        "failures_injected": sum(r["failure_step"] >= 0 for r in rows),
        # recovery lifts (D30); an episode with one keeps its outcome, done or not
        "recoveries_started": sum(r["recoveries_started"] for r in rows),
        "recoveries_completed": sum(r["recoveries_completed"] for r in rows),
        "recovery_cap_hits": sum(bool(r["recovery_cap_hit"]) for r in rows),
        "episodes_with_recovery": sum(r["recoveries_started"] > 0 for r in rows),
        "episodes_with_recovery_done": sum(r["recoveries_started"] > 0 and r["task_done"] for r in rows),
        "hold_loss_ignored_lengths": sorted(n for r in rows for _, n in r["hold_loss_ignored"]),
        "recovery_rule": {"hold_loss_steps": args.hold_loss_steps, "max_recoveries": generator.MAX_RECOVERIES,
                          "min_height": generator.RECOVERY_MIN_HEIGHT},
        "schema_version": check["schema_version"],
        "object_instance_scale": scale, "prereg": args.prereg, "git_commit": args.git_commit,
        "ik_term": adapter.ik_term, "ik_term_class": adapter.ik_term_class,
        "max_restore_err": {k: max(r["restore_errors"].get(k, 0.0) for r in rows)
                            for k in ("joint", "pos", "quat", "settled_obj_xy_drift")},
        "wall_s": round(time.time() - t0, 1), "episodes": rows,
    }
    (out / "meta" / "synergy_run.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    brief = {k: v for k, v in summary.items() if k != "episodes"}
    print("SYNERGY_GEN_SUMMARY: " + json.dumps(brief, sort_keys=True), flush=True)
    print(f"SYNERGY_GEN_OK: {len(rows)} episodes ({summary['task_done']} task_done) -> {out}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"SYNERGY_GEN_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
