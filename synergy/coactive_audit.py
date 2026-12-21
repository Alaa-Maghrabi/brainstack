"""Check the logged co-active primitive pairs against the held-out pairs (DECISIONS D52).

PREREGISTRATION.md 4.2: each ``test_compound`` task uses a pair that is never co-active
in training. This reads what is on disk and reports it; it generates, trains and scores
nothing. Scope and pass rule are D52's and were committed before the first run.

    python3 synergy/coactive_audit.py <root> [<root> ...] [--full > result.json]   # needs pyarrow

A dataset = a directory with ``meta/info.json`` holding a ``synergy`` block (a single-run
dataset or one shard). Only its split, ``episode_index`` and ``active_primitives`` are read.
A dataset that declares a ``test_*`` split is listed and never opened (D11).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synergy import primitives, splits  # noqa: E402

AUDIT_VERSION = "coactive-audit-v1"
LABELLED_SPLITS = ("train", "val", "calib")  # 4.2 names train and val; calib is counted apart
INFO = Path("meta") / "info.json"
ARM_ROWS = "rows.jsonl"


def find_datasets(roots) -> list[Path]:
    """Every directory under the roots with a synergy ``meta/info.json``, sorted."""
    found = set()
    for root in roots:
        for dirpath, dirnames, _ in os.walk(root):
            d = Path(dirpath)
            if (d / INFO).is_file():
                try:
                    info = json.loads((d / INFO).read_text())
                except (OSError, ValueError):
                    continue
                if isinstance(info, dict) and "synergy" in info:
                    found.add(d)
                    dirnames[:] = []  # a dataset holds no dataset
    return sorted(found)


def find_arm_rows(roots) -> list[Path]:
    return sorted(
        {Path(dp) / ARM_ROWS for r in roots for dp, _, fs in os.walk(r) if ARM_ROWS in fs}
    )


def declared_split(info: dict) -> str:
    declared = list(info.get("splits", {}))
    if len(declared) != 1:
        raise ValueError(f"exactly one split per dataset, got {declared}")
    return declared[0]


def episode_pairs(episode_index, active_rows) -> dict[int, dict[tuple[str, str], int]]:
    """episode -> {pair: steps on which both were active}."""
    out: dict[int, dict[tuple[str, str], int]] = {}
    for ep, row in zip(episode_index, active_rows):
        per = out.setdefault(int(ep), {})
        active = tuple(p for p, on in zip(primitives.VOCAB, row) if on)
        for pair in splits.coactive_pairs([active]):
            per[pair] = per.get(pair, 0) + 1
    return out


def read_columns(dataset: Path) -> tuple[list, list]:
    import pyarrow.parquet as pq

    eps, rows = [], []
    for f in sorted((dataset / "data").glob("chunk-*/file-*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "active_primitives"]).to_pydict()
        eps += t["episode_index"]
        rows += t["active_primitives"]
    return eps, rows


def audit_dataset(dataset: Path, held_out, read=read_columns) -> dict:
    """One dataset's record. A ``test_*`` dataset is never read."""
    split = declared_split(json.loads((dataset / INFO).read_text()))
    rec = {"path": str(dataset), "split": split, "read": False, "episodes": 0, "steps": 0,
           "pairs": {}, "leaks": []}  # fmt: skip
    if split not in LABELLED_SPLITS:
        return rec
    eps, rows = read(dataset)
    per_episode = episode_pairs(eps, rows)
    rec.update(read=True, episodes=len(set(int(e) for e in eps)), steps=len(eps))
    for ep, pairs in sorted(per_episode.items()):
        for pair, steps in sorted(pairs.items()):
            key = "+".join(pair)
            agg = rec["pairs"].setdefault(key, {"episodes": 0, "steps": 0})
            agg["episodes"] += 1
            agg["steps"] += steps
            if pair in held_out:
                rec["leaks"].append({"episode_index": ep, "pair": key, "steps": steps})
    return rec


def audit_arm_rows(path: Path, held_out) -> dict:
    """T7 arm rows carry no per-step label: the stages come from ``compound_eval.ARMS``."""
    from synergy import compound_eval

    arms: dict[str, int] = {}
    split_names: set[str] = set()
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            arms[row["arm"]] = arms.get(row["arm"], 0) + 1
            split_names.add(row["split"])
    pairs = sorted(
        {"+".join(p) for a in arms for p in splits.coactive_pairs(compound_eval.ARMS[a])}
    )
    held = sorted(p for p in pairs if tuple(p.split("+")) in held_out)
    return {"path": str(path), "splits": sorted(split_names), "rows_by_arm": dict(sorted(arms.items())),
            "pairs_by_construction": pairs, "held_out_by_construction": held}  # fmt: skip


def summarise(datasets: list[dict], arm_rows: list[dict], held_out) -> dict:
    per_split: dict[str, dict] = {}
    for d in datasets:
        if not d["read"]:
            continue
        s = per_split.setdefault(
            d["split"], {"datasets": 0, "episodes": 0, "steps": 0, "pairs": {}}
        )
        s["datasets"] += 1
        s["episodes"] += d["episodes"]
        s["steps"] += d["steps"]
        for key, agg in d["pairs"].items():
            t = s["pairs"].setdefault(key, {"episodes": 0, "steps": 0})
            t["episodes"] += agg["episodes"]
            t["steps"] += agg["steps"]
    test_datasets = [d["path"] for d in datasets if d["split"] in splits.TEST_SPLITS]
    unknown = [d["path"] for d in datasets if d["split"] not in splits.SPLITS]
    leaks = [
        {"path": d["path"], "split": d["split"], **leak} for d in datasets for leak in d["leaks"]
    ]
    arm_leaks = [a["path"] for a in arm_rows if a["held_out_by_construction"]]
    ok = not (leaks or test_datasets or unknown or arm_leaks)
    return {
        "audit_version": AUDIT_VERSION,
        "verdict": "PASS" if ok else "FAIL",
        "held_out_pairs": sorted("+".join(p) for p in held_out),
        "per_split": {k: per_split[k] for k in sorted(per_split)},
        "leaks": leaks,
        "test_split_datasets": test_datasets,
        "unknown_split_datasets": unknown,
        "arm_rows_with_a_held_out_pair": arm_leaks,
        "datasets_found": len(datasets),
        "datasets_read": sum(d["read"] for d in datasets),
    }


def run(roots, held_out=None) -> dict:
    held = (
        splits.load_compound_split()["held_out_pairs"] if held_out is None else frozenset(held_out)
    )
    datasets = [audit_dataset(d, held) for d in find_datasets(roots)]
    arm_rows = [audit_arm_rows(p, held) for p in find_arm_rows(roots)]
    return {
        "summary": summarise(datasets, arm_rows, held),
        "datasets": datasets,
        "arm_rows": arm_rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--full", action="store_true", help="print every dataset, not the summary")
    ap.add_argument("--git-commit", default="unknown")
    args = ap.parse_args(argv)
    missing = [r for r in args.roots if not Path(r).is_dir()]
    result = run([r for r in args.roots if Path(r).is_dir()])
    result["summary"].update(roots=args.roots, roots_missing=missing, git_commit=args.git_commit)
    # stdout is the JSON and nothing else: the container cannot write into the host's directory
    shown = result if args.full else result["summary"]
    print(json.dumps(shown, indent=1, sort_keys=True))
    verdict = result["summary"]["verdict"]
    print(f"COACTIVE_AUDIT_{'OK' if verdict == 'PASS' else 'FAIL'}", file=sys.stderr)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
