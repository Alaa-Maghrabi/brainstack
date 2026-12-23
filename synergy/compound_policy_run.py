"""make synergy.policy: a distilled executor on saved T7 starts, one env (Kit, GPU).

    isaaclab.sh -p synergy/compound_policy_run.py --headless --split train --starts smoke
        --name exec --executor /checkpoints/<x>/executor.pt --sha256 HEX
        [--arms F1,F2,F3,sequencing,press_only,tilt_only] [--first 0] [--limit 8] [--pilot-b]
    isaaclab.sh -p synergy/compound_policy_run.py --headless --split train --starts smoke
        --name script --scripted [--first 0] [--limit 8]

``--starts TAG`` = /data/synergy/compound/<TAG>_<split>/starts.json, the ids a ``--starts-only`` run
of ``compound_run`` saved. Every arm starts from the same restored state
(``compound_eval.evaluate``), train and val only. Writes, and refuses to overwrite,
/data/synergy/compound/<name>_<split>/{rows,restores,dropped}.jsonl and summary.json.

A start whose restore is refused is dropped for every arm and listed in dropped.jsonl and in
the summary (D58); above ``compound_eval.MAX_DROPPED_FRACTION`` the run fails and writes no row.

``--pilot-b`` (D61): the co-active stage uses the fixed weights ``pilot_b.WEIGHTS`` instead of the
stage's own, and every co-active chunk is traced (``executor_policy``, TRACE) into fusion.npz.
``--scripted``: no executor; the one arm ``scripted`` (the scripted controller of ``compound_run``,
scene control only) on the same starts, with the same restores and the same drop rule.

It prints no success count and compares no arm: that is for ``synergy/pilot_b.py``.
Prints ``POLICY_OK`` when every arm has a complete row for every start that was not dropped, else
``POLICY_FAIL: <why>``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "isaaclab"))

import numpy as np  # noqa: E402

from synergy import compound_eval, pilot_b, start_states  # noqa: E402

DEFAULT_ARMS = "F1,F2,F3,sequencing,press_only,tilt_only"
SCRIPTED_ARMS = ["scripted"]


def paths(datasets_root, starts: str, name: str, split: str) -> dict[str, Path]:
    root = Path(datasets_root) / "synergy"
    return {
        "store": root / "start_states" / "franka_stamp",
        "ids": root / "compound" / f"{starts}_{split}" / "starts.json",
        "rows": root / "compound" / f"{name}_{split}",
    }


def load_ids(path, split: str, first: int = 0, limit: int | None = None) -> list[str]:
    """The saved ids of `split`, `limit` of them from number `first` on."""
    compound_eval.check_split(split)
    d = json.loads(Path(path).read_text())
    if d["split"] != split:
        raise ValueError(f"{path} holds {d['split']} starts, not {split}")
    ids = d["start_state_ids"][first : None if limit is None else first + limit]
    if not ids:
        raise ValueError(f"{path}: no start from number {first}")
    return ids


def parse_arms(text: str) -> list[str]:
    arms = text.split(",")
    bad = [a for a in arms if a not in compound_eval.ARMS or a == "scripted"]
    if bad or len(set(arms)) != len(arms):
        raise ValueError(f"--arms: {bad or 'an arm twice'}; the executor runs {DEFAULT_ARMS}")
    return arms


def pack_traces(traces: dict, kept) -> dict:
    """{(start id, arm): [chunk entries]} of the kept starts -> the arrays of fusion.npz, one
    line per co-active chunk in the order the chunks ran."""
    cols = {k: [] for k in ("start_state_id", "arm", "chunk", "executed", "network_calls",
                            "rows_per_call", "weights", "fused", *pilot_b.PRIMITIVES)}  # fmt: skip
    kept = set(kept)
    for (sid, arm), chunks in traces.items():
        if sid not in kept:
            continue
        for i, c in enumerate(chunks):
            cols["start_state_id"].append(sid)
            cols["arm"].append(arm)
            cols["chunk"].append(i)
            for k in ("executed", "network_calls", "rows_per_call", "fused"):
                cols[k].append(c[k])
            cols["weights"].append([c["weights"][p] for p in pilot_b.PRIMITIVES])
            for p in pilot_b.PRIMITIVES:
                cols[p].append(c["alone"][p])
    return {k: np.array(v) for k, v in cols.items()}


def run(
    adapter, out: dict, ids, split: str, policies: dict, provenance: dict, log=print,
    traces: dict | None = None, extra: dict | None = None,
) -> dict:  # fmt: skip
    """Every arm on every start -> rows.jsonl, restores.jsonl -> the summary (no outcome in it).
    ``traces``: the dict the policies' factories fill -> fusion.npz. ``extra``: more summary keys."""
    t0 = time.time()

    def show(r):
        log(f"  row {r['start_state_id']} {r['arm']}: {r['steps']} steps, {r['policy_kind']}")

    store = start_states.HeldStartStore(out["store"])
    dropped = []
    rows = compound_eval.evaluate(
        adapter, store, ids, policies, split=split, provenance=provenance, log=show, dropped=dropped
    )
    compound_eval.write_rows(out["rows"] / "rows.jsonl", rows)
    with open(out["rows"] / "restores.jsonl", "x") as f:
        f.writelines(json.dumps(e) + "\n" for e in adapter.restore_log)
    with open(out["rows"] / "dropped.jsonl", "x") as f:
        f.writelines(json.dumps(e) + "\n" for e in dropped)
    gone = {d["start_state_id"] for d in dropped}
    kept = [i for i in ids if i not in gone]
    if traces is not None:
        packed = pack_traces(traces, kept)
        with open(out["rows"] / "fusion.npz", "xb") as f:
            np.savez_compressed(f, **packed)
        extra = {**(extra or {}), "traced_chunks": len(packed["chunk"])}
    return {
        **provenance,
        **(extra or {}),
        "split": split,
        "start_state_ids": kept,
        "dropped": dropped,
        "max_dropped": compound_eval.max_dropped(len(ids)),
        "arms": list(policies),
        "rows": len(rows),
        "rollout_wall_s": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------------- Kit
def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", required=True, choices=compound_eval.ALLOWED_SPLITS)
    p.add_argument("--starts", required=True, help="--name of the --starts-only run")
    p.add_argument("--name", required=True)
    p.add_argument("--executor")
    p.add_argument("--sha256")
    p.add_argument("--scripted", action="store_true", help="the scripted arm, no executor")
    p.add_argument("--pilot-b", action="store_true", help="D61's fixed weights and the trace")
    p.add_argument("--arms", default=DEFAULT_ARMS)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--datasets-root", default="/data")
    p.add_argument("--git-commit", default="unknown")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    if args.scripted == bool(args.executor) or bool(args.executor) != bool(args.sha256):
        p.error("give --executor and --sha256, or --scripted")
    if args.scripted and args.pilot_b:
        p.error("--pilot-b sets an executor's weights and trace: not with --scripted")
    return args


def main() -> int:
    args = _parse()
    import primitive_eval
    import stamp_env
    from isaaclab_tasks.utils import launch_simulation

    out = paths(args.datasets_root, args.starts, args.name, args.split)
    try:
        arms = SCRIPTED_ARMS if args.scripted else parse_arms(args.arms)
        ids = load_ids(out["ids"], args.split, args.first, args.limit)
        if not args.scripted:
            primitive_eval.verify_checkpoint(args.executor, args.sha256)
        if out["rows"].exists():
            raise FileExistsError(f"{out['rows']} exists (use another --name)")
        seed = start_states.HeldStartStore(out["store"]).load(ids[0]).seed
    except (ValueError, OSError, KeyError) as exc:
        print(f"POLICY_FAIL: {type(exc).__name__}: {exc}", flush=True)
        return 2
    cfg = stamp_env.make_env_cfg(first_seed=seed, num_envs=1)
    steps = compound_eval.APPROACH_STEPS + compound_eval.PHASE_STEPS
    cfg.episode_length_s = (steps + 100) * 0.02  # the evaluator ends episodes, not the env
    if args.device is not None:
        cfg.sim.device = args.device
    rc = 1
    with launch_simulation(cfg, args):  # the verdict is printed INSIDE: closing can end the process
        try:
            rc = _run(cfg, args, out, arms, ids)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"POLICY_FAIL: {type(exc).__name__}: {exc}", flush=True)
        sys.stdout.flush()
    return rc


def _run(cfg, args, out, arms, ids) -> int:
    from isaaclab.envs import ManagerBasedRLEnv

    import primitive_lab
    import stamp_lab
    import stamp_prim_lab

    from synergy import compound_run, franka_adapter

    adapter = franka_adapter.FrankaStampAdapter(ManagerBasedRLEnv(cfg=cfg))
    provenance = {"git_commit": args.git_commit, "device": str(adapter.dev)}
    traces = extra = None
    if args.scripted:
        provenance["policy"] = compound_run.POLICY_NAME
        policies = dict.fromkeys(arms, compound_run.scripted_policy)
    else:
        from synergy import executor_policy
        from synergy.executor import model

        net, _ = model.load_checkpoint(args.executor)
        net = net.to(adapter.dev).eval()
        provenance["policy"] = f"executor null={net.cfg.null_target} sha256={args.sha256}"
        size = stamp_prim_lab.object_size(stamp_lab.variant(cfg.variant))
        weights = None
        if args.pilot_b:
            weights, traces, extra = pilot_b.WEIGHTS, {}, {"weights": pilot_b.WEIGHTS}
        policies = executor_policy.factories(
            net, arms, size, primitive_lab.ARM_MAX_DELTA, weights=weights, traces=traces
        )

    def log(m):
        print(m, flush=True)

    summary = run(adapter, out, ids, args.split, policies, provenance, log, traces, extra)
    (out["rows"] / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    kept = len(summary["start_state_ids"])
    ok = summary["rows"] == kept * len(arms) and kept + len(summary["dropped"]) == len(ids)
    print(
        f"POLICY_{'OK' if ok else 'FAIL'}: {summary['rows']} rows, {kept} of {len(ids)} {args.split} "
        f"starts ({len(summary['dropped'])} dropped), {len(arms)} arms, {summary['rollout_wall_s']} s",
        flush=True,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"POLICY_FAIL: {type(exc).__name__}: {exc}", flush=True)
        code = 1
    sys.stdout.flush()
    os._exit(code)
