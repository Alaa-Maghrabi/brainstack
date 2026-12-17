#!/usr/bin/env python3
"""Pilot C, first selector: train it on generator data and measure the calib size (D50).

Runs in the Isaac Lab image (torch + pyarrow, no Kit) through ``scripts/selector_pilot.sh``:

    selector_pilot.py --root /data --name pilotc-s3 --out /out --commit <git>

It reads the train, val and calib datasets of ONE name (nothing else can be named), builds
the decision rows (``selector/decisions.py``), trains the D27 default selector on train,
keeps the epoch with the lowest val loss, and writes into ``--out``

    selector.pt          the net of the first training seed
    report.json          data checks, coverage and set size against the calib size, ECE,
                         failure head, injection windows, parameters and weight memory
    predictions.npz      the val and calib decisions with the first net's probabilities

Further training seeds repeat the curve, to see how far the answer depends on one net.
Success = a ``SELECTOR_PILOT_OK`` line. The tables are numpy and tested on the host; only
``main`` needs torch and pyarrow.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synergy import failures, schema, splits, stats  # noqa: E402
from synergy.selector import calib_size, conformal, decisions, report  # noqa: E402

SPLITS = ("train", "val", "calib")
SIZES = (7, 14, 28, 42, 56, 84, 112, 140, 196, 280, 420, 560)  # episodes
SUBSETS = 500
TRAIN_SEEDS = (0, 1, 2)
LABELS = ("active", "weights", "done", "postcond", "failing", "split")
MIN_INJECTED, MIN_PUSH_DONE = 0.85, 0.80  # D50 limits
HIT_LIMIT = "every injected failure hits a held or touching object"
WINDOW_KEEP = 0.90  # a window that injects at least this share of its failures is kept
WINDOW_Q = 0.10  # otherwise its end moves to this quantile of the nominal stage length


def rate(k: int, n: int) -> dict:
    return {
        "k": int(k),
        "n": int(n),
        "rate": k / n if n else None,
        "ci95": list(stats.wilson_ci(int(k), int(n))) if n else None,
    }


def data_checks(facts: dict[str, list[dict]]) -> dict:
    """The D50 limits on the data, over all splits."""
    every = [f for s in SPLITS for f in facts[s]]
    sched = [f for f in every if f["failure_type"] != "none"]
    inj = [f for f in sched if f["failure_step"] >= 0]
    push = [f for f in every if f["family"] == "push"]
    out = {
        "episodes": {s: len(facts[s]) for s in SPLITS},
        "done": rate(sum(f["task_done"] for f in every), len(every)),
        "injected": rate(len(inj), len(sched)),
        "touching": rate(sum(f["touch_before"] for f in inj), len(inj)),
        "touch_lost": rate(sum(f["lost_after"] for f in inj), len(inj)),
        "push_done": rate(sum(f["task_done"] for f in push), len(push)),
        "family_done": {
            fam: rate(
                sum(f["task_done"] for f in every if f["family"] == fam),
                sum(f["family"] == fam for f in every),
            )
            for fam in sorted({f["family"] for f in every})
        },
    }
    out["limits"] = {
        HIT_LIMIT: len(inj) > 0 and out["touching"]["k"] == len(inj),
        f"injected >= {MIN_INJECTED}": bool(sched) and out["injected"]["rate"] >= MIN_INJECTED,
        f"push done >= {MIN_PUSH_DONE}": bool(push) and out["push_done"]["rate"] >= MIN_PUSH_DONE,
    }
    return out


def stop_reason(data: dict, skipped: dict[str, int]) -> str | None:
    """Why this dataset may not be trained on (D50(c)), or None."""
    if any(skipped.values()):
        return f"skipped episodes: {skipped}"
    if not data["limits"][HIT_LIMIT]:
        return f"not {HIT_LIMIT}: {data['touching']['k']} of {data['touching']['n']}"
    return None


def window_report(facts: list[dict], dt: float = 0.02) -> dict:
    """Per failure type: how many scheduled failures were injected, how long the nominal stage
    goes on after the touch, and the window D50's rule proposes. ``expected``: the share of
    nominal stages long enough for an offset drawn uniformly from a window."""
    out = {}
    for ft, (lo, hi) in failures.WINDOWS.items():
        sched = [f for f in facts if f["failure_type"] == ft]
        inj = [f for f in sched if f["failure_step"] >= 0]
        secs = np.array([f["touch_s"][ft] for f in facts if ft in f.get("touch_s", {})])
        if not sched or not len(secs):
            continue

        def expected(a, b, secs=secs):
            return float(np.mean([(secs >= x).mean() for x in np.linspace(a, b, 101)]))

        r = {
            "window_s": [lo, hi],
            "injected": rate(len(inj), len(sched)),
            "touching": rate(sum(f["touch_before"] for f in inj), len(inj)),
            "touch_lost": rate(sum(f["lost_after"] for f in inj), len(inj)),
            "nominal_stages": len(secs),
            "nominal_s": dict(
                zip(
                    ("min", "p10", "median", "max"),
                    np.round(np.quantile(secs, [0, WINDOW_Q, 0.5, 1]), 3).tolist(),
                    strict=True,
                )
            ),
            "expected": expected(lo, hi),
        }
        end = hi
        if r["injected"]["rate"] < WINDOW_KEEP:
            end = min(
                hi, max(round(lo + 0.1, 6), np.floor(np.quantile(secs, WINDOW_Q) / dt + 1e-6) * dt)
            )
        r["proposed_s"] = [lo, round(float(end), 3)]
        r["proposed_expected"] = expected(lo, end)
        out[ft] = r
    return out


def groups(val: dict, p_active, cal: conformal.Calibration) -> dict:
    """Coverage and mean set size of the val decisions by kind, for one threshold."""
    run = val["running"]
    sets = conformal.prediction_sets(p_active, cal)
    ok = conformal.covered(sets, val["active"])
    size = sets.sum(1)
    failing = val["failing"] > 0.5
    masks = {
        "boundary": val["boundary"],
        "episode start": val["step"] == 0,
        "inside a primitive": ~val["boundary"] & (val["step"] > 0),
        "failing": failing,
        "not failing": ~failing,
    }
    fam = val["task"][:, : len(decisions.FAMILIES)].argmax(1)
    masks |= {f"family {f}": fam == i for i, f in enumerate(decisions.FAMILIES)}
    return {
        k: {
            "decisions": int((m & run).sum()),
            "coverage": float(ok[m & run].mean()),
            "set_size": float(size[m & run].mean()),
        }
        for k, m in masks.items()
        if (m & run).any()
    }


def evaluate(
    tables: dict,
    facts: dict,
    probs: dict,
    sizes=SIZES,
    subsets: int = SUBSETS,
    alpha: float = conformal.PREREG_ALPHA,
) -> dict:
    """Everything that is judged on val, from one net's probabilities. ``probs``:
    {split: {"p_active", "p_failing"}} for val and calib."""
    scored = {}
    for s in ("val", "calib"):
        t, run = tables[s], tables[s]["running"]
        if set(np.unique(t["split"])) != {s}:
            raise splits.SplitLeakError(f"the {s} table holds rows of {sorted(set(t['split']))}")
        scored[s] = calib_size.Scored(
            probs[s]["p_active"][run], t["active"][run], t["episode"][run], t["split"][run]
        )
    cal, val = scored["calib"], scored["val"]
    blocks = calib_size.blocks_of(cal.seeds, len({f["family"] for f in facts["calib"]}))
    rec = calib_size.curve(cal, val, blocks, sizes, subsets, alpha=alpha)
    every = np.arange(len(cal.seeds))
    out = {"curve": rec, "recommend": calib_size.recommend(rec), "full_pool": {}}
    run = tables["val"]["running"]
    for how in calib_size.CALIBRATORS:
        c = calib_size.fit(cal, every, how, alpha)
        k = int((val.ep_score <= c.q_hat).sum())
        out["full_pool"][how] = {
            **{
                k_: v
                for k_, v in report.split_report(
                    val.p, val.active, c, "val", episode=tables["val"]["episode"][run]
                ).items()
            },
            "episode_coverage": rate(k, len(val.seeds)),
            "groups": groups(tables["val"], probs["val"]["p_active"], c),
        }
    out["ece"] = calib_size.ece_report(val)
    t = tables["val"]
    out["copy_previous_set"] = float((t["was_active"] == t["active"])[run].all(1).mean())
    out["argmax_is_active"] = float(val.active[np.arange(len(val.p)), val.p.argmax(1)].mean())
    out["failure_head"] = calib_size.failure_rates(
        *(
            {
                "p": probs[s]["p_failing"],
                "facts": facts[s],
                **{k: tables[s][k] for k in ("episode", "step", "running", "failing", "split")},
            }
            for s in ("calib", "val")
        )
    )
    return out


def format_lines(rep: dict) -> list[str]:
    """The numbers a log reader needs, one line each."""
    d, e = rep["data"], rep["nets"][0]
    out = [
        f"SELECTOR_DATA: {k} {v['k']}/{v['n']} = {v['rate']:.3f}"
        for k, v in d.items()
        if isinstance(v, dict) and "rate" in v
    ]
    out += [f"SELECTOR_LIMIT: {'PASS' if v else 'FAIL'} {k}" for k, v in d["limits"].items()]
    for r in e["curve"]:
        t = r[r["target"]]
        out.append(
            f"SELECTOR_CURVE: {r['calibrator']} episodes={r['episodes']} scores={r['scores']:.0f} "
            f"{r['target']}={t['mean']:.3f} subsets90=[{t['subset_90'][0]:.3f},{t['subset_90'][1]:.3f}] "
            f"total95=[{t['total_95'][0]:.3f},{t['total_95'][1]:.3f}] set_size={r['set_size']['mean']:.3f} "
            f"[{r['set_size']['subset_90'][0]:.3f},{r['set_size']['subset_90'][1]:.3f}] "
            f"empty={r['empty']['mean']:.3f} saturated={r['saturated']:.3f} below_floor={r['below_floor']:.3f}"
            + (" overlap" if r["overlap"] else "")
        )
    out += [
        f"SELECTOR_CALIB_SIZE: train_seed={n['train_seed']} episodes={n['recommend']['episodes']}"
        for n in rep["nets"]
    ]
    for n in rep["nets"]:
        f = n["failure_head"]
        for r in f["rates"]:
            out.append(
                f"SELECTOR_FAILURE: train_seed={n['train_seed']} target={r['target']} "
                f"threshold={r['threshold']:.4f} false_alarm={r['false_alarm']:.3f} (n={f['nominal_val']}) "
                f"detected={r['detected']:.3f} (n={f['injected_val']}) early={r['early']:.3f}"
            )
        out.append(
            f"SELECTOR_FAILURE_RATE: train_seed={n['train_seed']} {f['recommended']} reached={f['reached']}"
        )
    out += [
        f"SELECTOR_WINDOW: {k} {w['window_s']} injected {w['injected']['k']}/{w['injected']['n']} -> "
        f"{w['proposed_s']} expected {w['proposed_expected']:.3f}"
        for k, w in rep["windows"].items()
    ]
    ece = e["ece"]["decisions"]
    out.append(
        f"SELECTOR_ECE: {ece['ece']:.4f} [{ece['ci95'][0]:.4f},{ece['ci95'][1]:.4f}] params={rep['size']['params']} "
        f"fp16_mib={rep['size']['fp16_weight_mib']:.3f}"
    )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="the dataset store (holds lerobot/brainstack/)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--subsets", type=int, default=SUBSETS)
    ap.add_argument("--epochs", type=int, default=0, help="0 = TrainConfig's default")
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    a = ap.parse_args(argv)

    import torch

    from synergy import dataset_manifest
    from synergy.selector import model

    t0 = time.time()
    tables, facts, data = {}, {}, {}
    for s in SPLITS:
        ds = dataset_manifest.LogicalDataset(
            f"{a.root}/lerobot/brainstack/synergy_franka_{a.name}_{s}"
        )
        if ds.manifest["split"] != s:
            raise splits.SplitLeakError(f"{ds.root} is split {ds.manifest['split']}, not {s}")
        tables[s], facts[s] = decisions.build(ds)
        data[s] = {k: ds.manifest[k] for k in ("manifest_hash", "config_hash", "git_commit")} | {
            "episodes": len(ds),
            "skipped": len(ds.skipped),
            "decisions": len(tables[s]["step"]),
            "running": int(tables[s]["running"].sum()),
            "failing": int(tables[s]["failing"].sum()),
        }
        print(f"SELECTOR_TABLE: {s} {data[s]}", flush=True)
    cfg = model.SelectorConfig(state_dim=len(schema.STATE_NAMES), task_dim=decisions.TASK_DIM)
    for t in tables.values():
        t["X"] = model.pack_features(cfg, t["state"], t["task"], t["was_active"], t["time_in"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    rep = {
        "name": a.name,
        "commit": a.commit,
        "device": dev,
        "datasets": data,
        "data": data_checks(facts),
        "windows": window_report([f for s in SPLITS for f in facts[s]]),
        "selector": cfg.as_params(),
        "nets": [],
    }
    why = stop_reason(rep["data"], {s: data[s]["skipped"] for s in SPLITS})
    if why:
        (out / "data_checks.json").write_text(json.dumps(rep, indent=1) + "\n")
        print(f"SELECTOR_PILOT_STOPPED: {why}")
        return 1
    for seed in TRAIN_SEEDS:
        torch.manual_seed(seed)
        net = model.SelectorNet(cfg).to(dev)
        tc = model.TrainConfig(seed=seed, **({"epochs": a.epochs} if a.epochs else {}))
        fit = {s: {k: tables[s][k] for k in ("X", *LABELS)} for s in ("train", "val")}
        res = model.train(net, fit["train"], tc, val=fit["val"])
        sel = model.SelectorAdapter(net)
        probs = {s: sel.predict(tables[s]["X"]) for s in ("val", "calib")}
        ev = evaluate(tables, facts, probs, [int(x) for x in a.sizes.split(",")], a.subsets)
        rep["nets"].append(
            {
                "train_seed": seed,
                "best_epoch": res.best_epoch,
                "epochs": tc.epochs,
                "batch_size": tc.batch_size,
                "lr": tc.lr,
                "train_loss": res.history,
                "val_loss": res.val_history,
                **ev,
            }
        )
        print(
            f"SELECTOR_TRAIN: seed={seed} best_epoch={res.best_epoch}/{tc.epochs} "
            f"val_loss={min(res.val_history):.4f} wall_s={time.time() - t0:.0f}",
            flush=True,
        )
        if seed == TRAIN_SEEDS[0]:
            rep["size"] = model.selector_report(net)
            model.save_checkpoint(
                out / "selector.pt",
                net.cpu(),
                {"split": "train", "seed": seed, "git_commit": a.commit, "dataset": a.name},
            )
            np.savez_compressed(
                out / "predictions.npz",
                **{
                    f"{s}_{k}": v
                    for s in probs
                    for k, v in [
                        *((k, probs[s][k]) for k in ("p_active", "p_failing", "p_done")),
                        *(
                            (k, tables[s][k])
                            for k in ("active", "failing", "running", "boundary", "step", "episode")
                        ),
                    ]
                },
            )
    rep["wall_s"] = time.time() - t0
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print("\n".join(format_lines(rep)))
    print(f"SELECTOR_PILOT_OK: {out / 'report.json'} wall_s={rep['wall_s']:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
