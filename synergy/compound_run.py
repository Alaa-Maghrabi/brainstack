"""make synergy.compound: T7 "rock a held stamp" on the simulator, one env (Kit, GPU).

    isaaclab.sh -p synergy/compound_run.py --headless --split train --name check
        [--starts 8] [--first 0] [--failure-fraction 0.5] [--datasets-root /data]

In this order (DECISIONS.md D47):

  1. starts      one held start per seed of the split's block, made by the scene, restored once
                 to validate it (the stamp must stay in the hand), saved. A seed whose start is
                 not held is listed and the next seed is used
  2. episodes    one generator episode per start (``generator.run_episode``, contact-loss hook
                 on a share of them) -> a LeRobot v3 dataset, re-validated from disk
  3. arms        the SCRIPTED arms of ``compound_eval`` on every start -> rows.jsonl
  4. repeat      the scripted arm once more, starts in reverse order: how often the outcome of one
                 start changes between two runs (reported, no limit)
  5. restores    every saved state was restored in 1 to 4 after different episodes; all of
                 them must agree within ``start_states.HELD_RESTORE_TOL`` / ``HELD_SETTLED_TOL``

``--starts-only`` does step 1, restores every state 3 times in changing orders and writes
``starts.json`` (the ids) instead of steps 2 to 4: no episode is generated and no arm runs.

This runs no policy and no fusion operator and ranks nothing: the scripted arms exist to show
that the scene, the saved starts and the rows work. A policy is evaluated by calling
``compound_eval.evaluate`` with its factory on the starts saved here.

Writes (container paths; /data = $NAS_DATASETS), and refuses to overwrite any of it:

    /data/synergy/start_states/franka_stamp/<start_state_id>.json
    /data/synergy/compound/<name>_<split>/{rows,repeat,restores}.jsonl, summary.json
    /data/lerobot/brainstack/synergy_franka_stamp_<name>_<split>/

Prints ``COMPOUND_SUMMARY: {json}``, then ``COMPOUND_OK`` or ``COMPOUND_FAIL: <why>``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "isaaclab"))

from synergy import compound_eval, generator, schema, splits, start_states  # noqa: E402

SCRIPTED_ARMS = ("scripted", "sequencing", "press_only", "tilt_only")
MAX_STEPS = 600  # control steps of a generator episode
POLICY_NAME = "scripted: held_tool.HeldToolExpert (no policy, no fusion operator)"


def paths(datasets_root, name: str, split: str) -> dict[str, Path]:
    root = Path(datasets_root)
    return {
        "starts": root / "synergy" / "start_states" / "franka_stamp",
        "rows": root / "synergy" / "compound" / f"{name}_{split}",
        "dataset": root / "lerobot" / "brainstack" / f"synergy_franka_stamp_{name}_{split}",
    }


def scripted_policy(start, dt: float):
    return generator.default_expert(compound_eval.FAMILY, start, dt)


def make_starts(adapter, store, split: str, n: int, first: int = 0, log=print):
    """-> (ids of `n` validated saved starts, rejected seeds). At most 2 n seeds are tried."""
    ids, rejected = [], []
    for k in range(first, first + 2 * n):
        if len(ids) == n:
            break
        seed = splits.seed_for(split, k)
        try:
            start = adapter.make_start_state(seed)
            adapter.restore(start)
        except start_states.InvalidHeldStart as exc:
            rejected.append({"seed": seed, "why": str(exc)})
            log(f"  start seed={seed}: REJECTED {exc}")
            continue
        ids.append(store.save(start))
        log(f"  start seed={seed}: {ids[-1]}")
    return ids, rejected


def generate(
    adapter, store, ids, split: str, held, dataset: Path, fraction: float, commit: str, log=print
):
    """One labelled episode per start -> the dataset, re-validated from disk -> its summary."""
    pool = generator.COMPOUND_FAMILIES
    writer = schema.SynergyWriter(
        dataset,
        split=split,
        fps=round(1 / adapter.dt),
        held_out_pairs=held,
        task="synergy compound T7",
    )
    episodes = []
    for sid in ids:
        start = store.load(sid)
        number = start.seed - splits.seed_for(split, 0)
        spec = generator.episode_specs(split, 1, held, fraction, first=number, pool=pool)[0]
        r = generator.run_episode(
            adapter,
            start,
            sid,
            spec["family"],
            spec["failure_type"],
            max_steps=MAX_STEPS,
            git_commit=commit,
        )
        writer.add_synergy_episode(r.data, r.meta, r.task)
        episodes.append(
            {
                k: r.meta[k]
                for k in (
                    "seed",
                    "start_state_id",
                    "failure_type",
                    "failure_step",
                    "task_done",
                    "steps",
                )
            }
        )
        log(f"  episode {json.dumps(episodes[-1])}")
    writer.finalize()
    check = schema.validate_dataset(dataset, held)
    return {
        "episodes": len(episodes),
        "frames": check["frames"],
        "task_done": sum(e["task_done"] for e in episodes),
        "failures_scheduled": sum(e["failure_type"] != "none" for e in episodes),
        "failures_injected": sum(e["failure_step"] >= 0 for e in episodes),
        "per_episode": episodes,
    }


def save_starts(adapter, out: dict, split: str, n: int, first: int, log=print):
    """``--starts-only``: `n` saved starts of the split, each restored ``MIN_RESTORES`` times, and
    no arm at all -> (summary, problems). The restores go over the states in a different order each
    time, so that every state is restored after different ones. A state that a restore refuses is
    listed, left out of the ids, and replaced from the next seeds (D49): that is decided before any
    arm has acted on it."""
    compound_eval.check_split(split)
    if n < 2:
        raise ValueError("at least 2 starts: one state cannot show that another one is left alone")
    store = start_states.HeldStartStore(out["starts"])
    t0 = time.time()
    good, rejected, next_seed = [], [], first
    while len(good) < n and next_seed < first + 2 * n:
        want = min(n - len(good), first + 2 * n - next_seed)
        ids = []
        while len(ids) < want and next_seed < first + 2 * n:
            made, bad = make_starts(adapter, store, split, 1, next_seed, log)
            tried = len(made) + len(bad)
            next_seed += tried
            ids += made
            rejected += bad
        for turn in range(compound_eval.MIN_RESTORES):
            for sid in ids[::-1] if turn % 2 else ids[turn:] + ids[:turn]:
                if any(r.get("start_state_id") == sid for r in rejected):
                    continue
                start = store.load(sid)
                try:
                    adapter.restore(start)
                except (start_states.SettledElsewhere, start_states.InvalidHeldStart) as exc:
                    rejected.append({"seed": start.seed, "start_state_id": sid, "why": str(exc)})
                    log(f"  restore {sid}: REJECTED {exc}")
        refused = {r.get("start_state_id") for r in rejected}
        good += [sid for sid in ids if sid not in refused]
    summary = {"split": split, "start_state_ids": good, "starts_rejected": rejected}
    out["rows"].mkdir(parents=True, exist_ok=True)
    with open(out["rows"] / "restores.jsonl", "x") as f:
        f.writelines(json.dumps(e) + "\n" for e in adapter.restore_log)
    restores = compound_eval.restore_summary(
        [e for e in adapter.restore_log if e["start_state_id"] in set(good)]
    )
    summary["restores"] = {
        "tolerance": {**start_states.HELD_RESTORE_TOL},
        "settled_tolerance": {**start_states.HELD_SETTLED_TOL},
        "per_state": restores,
        "tries": dict(sorted(Counter(e.get("tries", 1) for e in adapter.restore_log).items())),
    }
    summary["rollout_wall_s"] = round(time.time() - t0, 1)
    problems = compound_eval.evaluate_restores(restores, good)
    if len(good) < n:
        problems.append(f"only {len(good)} of {n} held starts are valid")
    with open(out["rows"] / "starts.json", "x") as f:
        f.write(json.dumps({"split": split, "start_state_ids": good}, indent=1) + "\n")
    return summary, problems


def run(
    adapter, out: dict, split: str, n: int, first: int, fraction: float, provenance: dict, log=print
):
    """Steps 1 to 5 on any adapter of the stamp scene -> (summary, problems)."""
    compound_eval.check_split(split)
    if n < 2:
        raise ValueError("at least 2 starts: one state cannot show that another one is left alone")
    held = splits.load_compound_split()["held_out_pairs"]
    store = start_states.HeldStartStore(out["starts"])
    t0 = time.time()
    ids, rejected = make_starts(adapter, store, split, n, first, log)
    summary = {"split": split, "start_state_ids": ids, "starts_rejected": rejected}
    if len(ids) < n:
        return summary, [f"only {len(ids)} of {n} held starts are valid"]
    summary["generator"] = generate(
        adapter, store, ids, split, held, out["dataset"], fraction, provenance["git_commit"], log
    )

    def show(r):
        log(
            f"  arm {json.dumps({k: r[k] for k in compound_eval.ROW_KEYS if k not in ('split', 'family')})}"
        )

    common = dict(split=split, provenance=provenance, log=show)
    arms = dict.fromkeys(SCRIPTED_ARMS, scripted_policy)
    rows = compound_eval.evaluate(adapter, store, ids, arms, **common)
    compound_eval.write_rows(out["rows"] / "rows.jsonl", rows)
    again = compound_eval.evaluate(
        adapter, store, ids[::-1], {"scripted": scripted_policy}, **common
    )
    compound_eval.write_rows(out["rows"] / "repeat.jsonl", again)

    before = {r["start_state_id"]: r["success"] for r in rows if r["arm"] == "scripted"}
    summary["arms"] = compound_eval.counts(rows)
    summary["scripted_repeat"] = {
        "starts": n,
        "outcome_changed": sum(before[r["start_state_id"]] != r["success"] for r in again),
    }
    with open(out["rows"] / "restores.jsonl", "x") as f:
        f.writelines(json.dumps(e) + "\n" for e in adapter.restore_log)
    restores = compound_eval.restore_summary(adapter.restore_log)
    summary["restores"] = {
        "tolerance": {**start_states.HELD_RESTORE_TOL},
        "settled_tolerance": {**start_states.HELD_SETTLED_TOL},
        "per_state": {sid: restores[sid] for sid in ids},
        # a restore that missed the saved settled pose was repeated before the episode began
        "tries": dict(sorted(Counter(e.get("tries", 1) for e in adapter.restore_log).items())),
        "in_hand_drift_max_m": max(e.get("in_hand_drift_m", 0.0) for e in adapter.restore_log),
    }
    summary["rollout_wall_s"] = round(time.time() - t0, 1)
    problems = compound_eval.evaluate_restores(restores, ids) + compound_eval.evaluate_demo(rows)
    return summary, problems


# ------------------------------------------------------------------------- Kit
def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", required=True, choices=compound_eval.ALLOWED_SPLITS)
    p.add_argument("--name", required=True)
    p.add_argument("--starts", type=int, default=8)
    p.add_argument(
        "--first", type=int, default=0, help="number of the first seed in the split's block"
    )
    p.add_argument("--failure-fraction", type=float, default=0.5)
    p.add_argument("--starts-only", action="store_true", help="save and restore starts, no arm")
    p.add_argument("--datasets-root", default="/data")
    p.add_argument("--git-commit", default="unknown")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    args = _parse()
    from isaaclab_tasks.utils import launch_simulation

    import stamp_env

    out = paths(args.datasets_root, args.name, args.split)
    for k in ("rows", "dataset"):
        if out[k].exists():
            print(f"COMPOUND_FAIL: {out[k]} exists (use another --name)", flush=True)
            return 2
    # force-based success needs the committed known-load record: make_env_cfg refuses without it
    cfg = stamp_env.make_env_cfg(first_seed=splits.seed_for(args.split, args.first), num_envs=1)
    cfg.episode_length_s = (MAX_STEPS + 100) * 0.02  # the runner ends episodes, not the env
    if args.device is not None:
        cfg.sim.device = args.device
    rc = 1
    with launch_simulation(cfg, args):  # the verdict is printed INSIDE: closing can end the process
        try:
            rc = _run(cfg, args, out)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"COMPOUND_FAIL: {type(exc).__name__}: {exc}", flush=True)
        sys.stdout.flush()
    return rc


def _run(cfg, args, out) -> int:
    from isaaclab.envs import ManagerBasedRLEnv

    from synergy import franka_adapter

    t0 = time.time()
    env = ManagerBasedRLEnv(cfg=cfg)
    adapter = franka_adapter.FrankaStampAdapter(env)
    provenance = {"git_commit": args.git_commit, "device": str(env.device), "policy": POLICY_NAME}

    def log(m):
        print(m, flush=True)

    if args.starts_only:
        summary, problems = save_starts(adapter, out, args.split, args.starts, args.first, log)
    else:
        summary, problems = run(
            adapter, out, args.split, args.starts, args.first, args.failure_fraction, provenance, log
        )  # fmt: skip
    summary = {
        **provenance,
        "ik_term_class": adapter.ik_term_class,
        "variant": cfg.variant,
        **summary,
        "problems": problems,
        "wall_s": round(time.time() - t0, 1),
    }
    out["rows"].mkdir(parents=True, exist_ok=True)
    (out["rows"] / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"COMPOUND_SUMMARY: {json.dumps(summary)}", flush=True)
    print(f"COMPOUND_FAIL: {'; '.join(problems)}" if problems else "COMPOUND_OK", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"COMPOUND_FAIL: {type(exc).__name__}: {exc}", flush=True)
        code = 1
    sys.stdout.flush()
    os._exit(code)
