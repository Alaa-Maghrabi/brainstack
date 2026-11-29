#!/usr/bin/env python3
"""Sharded datasets: one split planned in a manifest, built shard by shard, read as one.

WHY. The simulator fixes the object size when the scene is built, so one generator run
holds one object instance. A dataset with both sizes of the split's DR partition is
therefore several runs. This module plans them before the simulator starts, builds
each run into its own directory (a SHARD), and validates / reads the shards as one
logical dataset. No LeRobot file is ever merged, appended to or rewritten.

MANIFEST (``<dataset>/manifest.json``, written once, before Kit boots). From the
inputs (split, first episode number, episode count, family list, failure fraction,
shard size, run settings, git commit) it lists, per episode: seed, family, failure
choice, object instance, shard. The same inputs always give the same manifest
(``build_manifest`` is a pure function; ``manifest_hash`` covers all of it;
``config_hash`` covers what decides an episode's CONTENT, so it is the same for two
layouts of the same episodes).

* seed            ``splits.seed_for(split, k)``, k in [first, first + episodes)
* object instance ``splits.instance_index_for(split, seed)`` (``balanced-blocks-v1``):
                  a function of the seed alone, the same in every split
* family          ``families[(k // n_instances) % len(families)]``: the episodes of one
                  instance block share a family, so every family meets every instance
* failure         ``rng_for(seed, "failure_pick")``: with probability
                  ``failure_fraction`` one of the hooks the family can host
* shard           the seeds of one instance, in order, cut every ``shard_size``

BALANCE (the documented tolerance). ``first`` and ``episodes`` must be multiples of
the number of instances, so the PLANNED counts per instance are equal overall and
inside every family (difference 0). Written counts can differ by the skipped episodes,
which the validator lists; nothing is drawn to replace them.

LAYOUT::

    <dataset>/manifest.json
    <dataset>/shards/<id>/            a sealed shard: a LeRobot v3 dataset of ONE instance
        meta/synergy_run.json           the run summary (per-episode rows, skips)
        shard.json                      the seal: seeds written / skipped + sha256 per file
    <dataset>/shards/<id>.partial/    a shard being built, or left by an interrupted run

A shard is built in ``<id>.partial``, re-read from disk, checked against the manifest,
sealed, and only then renamed to ``<id>``. RESUME = run the same command again: sealed
shards are verified and left alone (never appended to, never overwritten), a
``.partial`` is deleted and built again. A sealed shard that no longer verifies stops
the run; nothing is repaired silently.

SKIPS. An episode the simulator could not run (restore mismatch, env abort) is listed
in the seal with its reason. The seed is not reused and no other episode takes its
place. A planned seed that is neither written nor listed as skipped is an error.

``validate_logical`` rejects: a manifest that its own inputs do not reproduce (hand
edits, a wrong instance or family), an unsealed / missing / unknown shard, a changed
file, a shard of another manifest, split, schema version, config or git commit, a seed
in two shards or in none, an episode whose family, failure or object instance is not
the planned one, and a co-active held-out pair. ``LogicalDataset`` reads episodes in
seed order across shards.

Pure python + numpy; pyarrow only to write / read the parquet files (Isaac Lab image).

    python3 synergy/dataset_manifest.py plan --split train --episodes 40 --name pilotc
    python3 synergy/dataset_manifest.py status   <dataset dir>
    python3 synergy/dataset_manifest.py validate <dataset dir>     # needs pyarrow
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synergy import SCHEMA_VERSION, failures, generator, primitives, schema, splits, start_states  # noqa: E402

MANIFEST_VERSION = "synergy-manifest-v1"
MANIFEST_FILE = "manifest.json"
SHARDS_DIR = "shards"
SEAL_FILE = "shard.json"
RUN_FILE = "meta/synergy_run.json"
PARTIAL_SUFFIX = ".partial"
DEFAULT_SHARD_SIZE = 50
BALANCE_TOLERANCE = 0  # planned episodes per instance: max - min, overall and per family
SETTLE_STEPS = 10  # generator.run_episode's default, part of the config
SEALED, PARTIAL, MISSING = "sealed", "partial", "missing"


class ManifestError(ValueError):
    """The manifest, a shard or the logical dataset breaks a rule of this module."""


# --------------------------------------------------------------------------- #
# Hashing.
# --------------------------------------------------------------------------- #
def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_files(root: Path) -> dict[str, str]:
    """sha256 of every file under ``root`` except the seal, by relative path."""
    root = Path(root)
    return {
        p.relative_to(root).as_posix(): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).as_posix() != SEAL_FILE
    }


def shard_hash(shard_dir: Path) -> str:
    """One hash of a sealed shard: every file and the seal itself."""
    shard_dir = Path(shard_dir)
    return digest({"files": tree_files(shard_dir), "seal": file_sha256(shard_dir / SEAL_FILE)})


# --------------------------------------------------------------------------- #
# Planning (pure).
# --------------------------------------------------------------------------- #
def _pairs(held_out_pairs) -> list[list[str]]:
    return sorted(sorted(p) for p in held_out_pairs)


def default_families(split: str, held_out_pairs) -> list[str]:
    """Every family the held-out-pair rule allows in ``split``, the longer sequences
    included (``generator.ALL_FAMILIES`` order)."""
    return generator.families_for(split, held_out_pairs, pool=generator.ALL_FAMILIES)


def episode_config(inputs: dict) -> dict:
    """What decides the content of an episode of this dataset (not how the episodes
    are cut into shards, not the dataset's name)."""
    split, fams = inputs["split"], inputs["families"]
    part = splits.dr_partition(split)
    return {
        "schema_version": SCHEMA_VERSION,
        "embodiment": "franka",
        "split": split,
        "families": list(fams),
        "family_stages": {
            f: [list(st) for st in generator.ALL_FAMILIES[f]["stages"]] for f in fams
        },
        "family_failures": {f: list(generator.family_failures(f)) for f in fams},
        "failure_fraction": float(inputs["failure_fraction"]),
        "failure_windows": {k: list(v) for k, v in failures.WINDOWS.items()},
        "max_steps": int(inputs["max_steps"]),
        "settle_steps": SETTLE_STEPS,
        "ik_term": inputs["ik_term"],
        "prereg": inputs["prereg"],
        "recovery_rule": {
            "hold_loss_steps": int(inputs["hold_loss_steps"]),
            "max_recoveries": int(inputs["max_recoveries"]),
            "min_height": generator.RECOVERY_MIN_HEIGHT,
        },
        "held_out_pairs": _pairs(inputs["held_out_pairs"]),
        "dr_partition": {
            "name": "shift" if part is splits.DR_SHIFT else "id",
            **{k: list(v) for k, v in part.items()},
        },
        "instance_rule": splits.INSTANCE_RULE,
        "tolerances": dict(primitives.TOL),
    }


def pick_failure(family: str, seed: int, failure_fraction: float) -> str:
    """The failure hook of an episode, "none" for a nominal one. A family with one hook
    gets the pick ``generator.episode_specs`` makes for the same seed."""
    opts = generator.family_failures(family)
    rng = splits.rng_for(seed, "failure_pick")
    if not opts or not rng.random() < failure_fraction:
        return "none"
    return opts[0] if len(opts) == 1 else opts[int(rng.integers(len(opts)))]


def balance_of(episodes: list[dict], n_instances: int) -> dict:
    """Episodes per instance, overall and per family, and the largest max - min."""
    overall = [0] * n_instances
    per_family: dict[str, list[int]] = {}
    for e in episodes:
        overall[e["instance_index"]] += 1
        per_family.setdefault(e["family"], [0] * n_instances)[e["instance_index"]] += 1
    spread = max([max(overall) - min(overall)] + [max(c) - min(c) for c in per_family.values()])
    return {
        "overall": overall,
        "per_family": per_family,
        "max_difference": spread,
        "tolerance": BALANCE_TOLERANCE,
    }


def build_manifest(
    split: str,
    episodes: int,
    *,
    name: str,
    first: int = 0,
    shard_size: int = DEFAULT_SHARD_SIZE,
    families=None,
    failure_fraction: float = 0.5,
    held_out_pairs=None,
    git_commit: str = "unknown",
    prereg: str = "none",
    max_steps: int = 600,
    ik_term: str = "corrected",
    hold_loss_steps: int = generator.HOLD_LOSS_STEPS,
    max_recoveries: int = generator.MAX_RECOVERIES,
) -> dict:
    """Plan ``episodes`` episodes of ``split`` from episode number ``first``. Pure: the
    same arguments give the same dict, on any machine."""
    if split not in splits.SPLITS:
        raise KeyError(f"unknown split {split!r}; one of {splits.SPLITS}")
    held = (
        splits.load_compound_split()["held_out_pairs"] if held_out_pairs is None else held_out_pairs
    )
    held = frozenset(tuple(sorted(p)) for p in held)
    allowed = default_families(split, held)
    fams = list(allowed if families is None else families)
    if not fams:
        raise ManifestError(f"no family is allowed in {split} under held-out pairs {sorted(held)}")
    if len(set(fams)) != len(fams):
        raise ManifestError(f"family listed twice: {fams}")
    for f in fams:
        if f not in generator.ALL_FAMILIES:
            raise KeyError(f"unknown family {f!r}; one of {list(generator.ALL_FAMILIES)}")
        if f not in allowed:
            raise splits.SplitLeakError(
                f"family {f!r} may not be generated in {split}: the held-out-pair "
                f"rule offers {allowed}"
            )
    scales = splits.dr_partition(split)["object_scale"]
    n = len(scales)
    if episodes < 1 or shard_size < 1:
        raise ManifestError("episodes and shard_size must be >= 1")
    if first % n or episodes % n:
        raise ManifestError(
            f"first ({first}) and episodes ({episodes}) must be multiples of the {n} object "
            f"instances of {split}, so that every instance is planned equally often"
        )
    if not 0.0 <= failure_fraction <= 1.0:
        raise ManifestError(f"failure_fraction {failure_fraction} outside [0, 1]")
    inputs = {
        "split": split,
        "episodes": int(episodes),
        "name": name,
        "first": int(first),
        "shard_size": int(shard_size),
        "families": fams,
        "failure_fraction": float(failure_fraction),
        "held_out_pairs": _pairs(held),
        "git_commit": git_commit,
        "prereg": prereg,
        "max_steps": int(max_steps),
        "ik_term": ik_term,
        "hold_loss_steps": int(hold_loss_steps),
        "max_recoveries": int(max_recoveries),
    }
    config = episode_config(inputs)
    rows, by_instance = [], {i: [] for i in range(n)}
    for k in range(first, first + episodes):
        seed = splits.seed_for(split, k)
        idx = splits.instance_index_for(split, seed)
        fam = fams[(k // n) % len(fams)]
        rows.append(
            {
                "k": k,
                "seed": seed,
                "family": fam,
                "failure_type": pick_failure(fam, seed, failure_fraction),
                "instance_index": idx,
                "object_instance": f"dex_cube@{scales[idx]:.2f}",
            }
        )
        by_instance[idx].append(seed)
    shards, shard_of = [], {}
    for idx in range(n):
        seeds = by_instance[idx]
        for j in range(0, len(seeds), shard_size):
            sid = f"i{idx}-{j // shard_size:03d}"
            chunk = seeds[j : j + shard_size]
            shards.append(
                {
                    "id": sid,
                    "dir": f"{SHARDS_DIR}/{sid}",
                    "instance_index": idx,
                    "object_instance": f"dex_cube@{scales[idx]:.2f}",
                    "object_scale": float(scales[idx]),
                    "seeds": chunk,
                }
            )
            shard_of.update({s: sid for s in chunk})
    for r in rows:
        r["shard"] = shard_of[r["seed"]]
    balance = balance_of(rows, n)
    if balance["max_difference"] > BALANCE_TOLERANCE:  # cannot happen with whole instance blocks
        raise ManifestError(f"planned instance balance {balance} exceeds the tolerance")
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "inputs": inputs,
        "name": name,
        "split": split,
        "schema_version": SCHEMA_VERSION,
        "git_commit": git_commit,
        "config": config,
        "config_hash": digest(config)[:16],
        "instance_rule": splits.INSTANCE_RULE,
        "instances": [f"dex_cube@{s:.2f}" for s in scales],
        "balance": balance,
        "episodes": rows,
        "shards": shards,
    }
    manifest["manifest_hash"] = digest(manifest)[:16]
    return manifest


def check_manifest(manifest: dict) -> None:
    """The stored manifest must be what its own inputs produce with this code (catches a
    hand edit, a changed instance or family, and a rule that changed since)."""
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestError(
            f"manifest_version {manifest.get('manifest_version')!r}, this code reads "
            f"{MANIFEST_VERSION!r}"
        )
    body = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    if digest(body)[:16] != manifest.get("manifest_hash"):
        raise ManifestError("manifest.json was edited: its hash does not match its content")
    rebuilt = build_manifest(**manifest["inputs"])
    if rebuilt != manifest:
        diff = sorted(k for k in set(rebuilt) | set(manifest) if rebuilt.get(k) != manifest.get(k))
        bad = [
            (a["seed"], key)
            for a, b in zip(manifest["episodes"], rebuilt["episodes"])
            for key in ("family", "failure_type", "instance_index", "object_instance", "shard")
            if a.get(key) != b.get(key)
        ][:5]
        raise ManifestError(
            f"manifest.json is not what its inputs produce (differs in {diff}"
            f"{'; first wrong (seed, field): ' + str(bad) if bad else ''})"
        )


def manifest_path(root) -> Path:
    return Path(root) / MANIFEST_FILE


def load_manifest(root) -> dict:
    p = manifest_path(root)
    if not p.is_file():
        raise ManifestError(f"{p} missing: not a sharded dataset")
    return json.loads(p.read_text())


def write_manifest(root, manifest: dict) -> str:
    """Write the manifest of a new dataset, or confirm that the existing one is the same
    plan. -> "written" | "same". A different plan under the same name is refused: a
    dataset is never extended or re-planned in place."""
    root = Path(root)
    if (root / "meta" / "info.json").exists():
        raise ManifestError(
            f"{root} is a single-run dataset: choose another --name for a sharded one"
        )
    p = manifest_path(root)
    if p.exists():
        old = json.loads(p.read_text())
        if old == manifest:
            return "same"
        keys = sorted(
            k
            for k in set(old.get("inputs", {})) | set(manifest["inputs"])
            if old.get("inputs", {}).get(k) != manifest["inputs"].get(k)
        )
        raise ManifestError(
            f"{p} holds another plan (inputs that differ: {keys or 'none; the code changed'}). "
            "A dataset is resumed with the inputs and git commit it was planned with; "
            "anything else needs a new --name"
        )
    root.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)
    return "written"


# --------------------------------------------------------------------------- #
# Shards: state, seal, build.
# --------------------------------------------------------------------------- #
def shard_dir(root, shard: dict) -> Path:
    return Path(root) / shard["dir"]


def partial_dir(root, shard: dict) -> Path:
    d = shard_dir(root, shard)
    return d.with_name(d.name + PARTIAL_SUFFIX)


def shard_states(root, manifest: dict) -> dict[str, str]:
    """shard id -> sealed | partial | missing (nothing is read or verified here)."""
    out = {}
    for sh in manifest["shards"]:
        if (shard_dir(root, sh) / SEAL_FILE).is_file():
            out[sh["id"]] = SEALED
        elif shard_dir(root, sh).exists() or partial_dir(root, sh).exists():
            out[sh["id"]] = PARTIAL
        else:
            out[sh["id"]] = MISSING
    return out


def incomplete_shards(root, manifest: dict, instance_index: int | None = None) -> list[dict]:
    states = shard_states(root, manifest)
    return [
        sh
        for sh in manifest["shards"]
        if states[sh["id"]] != SEALED
        and (instance_index is None or sh["instance_index"] == instance_index)
    ]


def verify_seal(root, manifest: dict, shard: dict) -> dict:
    """A sealed shard still is the shard that was sealed for this manifest."""
    d = shard_dir(root, shard)
    seal_p = d / SEAL_FILE
    if not seal_p.is_file():
        raise ManifestError(
            f"shard {shard['id']} is not sealed ({seal_p} missing): resume the build"
        )
    seal = json.loads(seal_p.read_text())
    for key, want in (
        ("shard", shard["id"]),
        ("manifest_hash", manifest["manifest_hash"]),
        ("config_hash", manifest["config_hash"]),
        ("git_commit", manifest["git_commit"]),
        ("schema_version", manifest["schema_version"]),
        ("split", manifest["split"]),
        ("instance_index", shard["instance_index"]),
        ("planned_seeds", shard["seeds"]),
    ):
        if seal.get(key) != want:
            raise ManifestError(
                f"shard {shard['id']}: seal {key} = {seal.get(key)!r}, the manifest says {want!r}"
            )
    files = tree_files(d)
    if files != seal["files"] or digest(files) != seal["tree_hash"]:
        changed = sorted(
            k for k in set(files) | set(seal["files"]) if files.get(k) != seal["files"].get(k)
        )
        raise ManifestError(f"shard {shard['id']}: files changed after it was sealed: {changed}")
    return seal


def _seal(d: Path, manifest: dict, shard: dict, checked: dict) -> dict:
    files = tree_files(d)
    seal = {
        "seal_version": 1,
        "shard": shard["id"],
        "manifest_hash": manifest["manifest_hash"],
        "config_hash": manifest["config_hash"],
        "git_commit": manifest["git_commit"],
        "schema_version": manifest["schema_version"],
        "split": manifest["split"],
        "instance_index": shard["instance_index"],
        "object_instance": shard["object_instance"],
        "planned_seeds": shard["seeds"],
        "written_seeds": checked["seeds"],
        "skipped": checked["skipped"],
        "frames": checked["frames"],
        "files": files,
        "tree_hash": digest(files),
    }
    (d / SEAL_FILE).write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    return seal


def episode_row(spec: dict, r, start_state_id: str) -> dict:
    m = r.meta
    return {
        "seed": spec["seed"],
        "family": spec["family"],
        "failure_type": m["failure_type"],
        "failure_step": m["failure_step"],
        "task_done": m["task_done"],
        "steps": m["steps"],
        "start_state_id": start_state_id,
        "restore_errors": r.restore_errors,
        "object_instance": spec["object_instance"],
        "shard": spec["shard"],
        "recoveries_started": m["recoveries_started"],
        "recoveries_completed": m["recoveries_completed"],
        "recovery_cap_hit": m["recovery_cap_hit"],
        "recoveries": m["recoveries"],
        "hold_loss_ignored": m["hold_loss_ignored"],
    }


def summarise_rows(rows: list[dict]) -> dict:
    """The counts ``generate.py`` reports for a run, from its per-episode rows."""
    per_family: dict[str, list[int]] = {}
    for r in rows:
        d = per_family.setdefault(r["family"], [0, 0])
        d[0] += int(r["task_done"])
        d[1] += 1
    return {
        "episodes_written": len(rows),
        "task_done": sum(bool(r["task_done"]) for r in rows),
        "per_family_done": {k: f"{a}/{b}" for k, (a, b) in per_family.items()},
        "failures_scheduled": sum(r["failure_type"] != "none" for r in rows),
        "failures_injected": sum(r["failure_step"] >= 0 for r in rows),
        "recoveries_started": sum(r["recoveries_started"] for r in rows),
        "recoveries_completed": sum(r["recoveries_completed"] for r in rows),
        "recovery_cap_hits": sum(bool(r["recovery_cap_hit"]) for r in rows),
        "episodes_with_recovery": sum(r["recoveries_started"] > 0 for r in rows),
        "episodes_with_recovery_done": sum(
            r["recoveries_started"] > 0 and bool(r["task_done"]) for r in rows
        ),
    }


def check_shard(d, manifest: dict, shard: dict, held_out_pairs=None) -> dict:
    """Re-read a shard directory from disk and hold every episode against the plan.
    -> {"seeds", "skipped", "frames", "metas"}. Needs pyarrow."""
    d = Path(d)
    cfg, sid = manifest["config"], shard["id"]
    run = json.loads((d / RUN_FILE).read_text())
    for key, want in (
        ("shard", sid),
        ("manifest_hash", manifest["manifest_hash"]),
        ("config_hash", manifest["config_hash"]),
        ("git_commit", manifest["git_commit"]),
        ("schema_version", manifest["schema_version"]),
        ("split", manifest["split"]),
    ):
        if run.get(key) != want:
            raise ManifestError(
                f"shard {sid}: its run summary has {key} = {run.get(key)!r}, "
                f"the manifest says {want!r}"
            )
    planned_pairs = frozenset(tuple(p) for p in cfg["held_out_pairs"])
    extra = frozenset(tuple(sorted(p)) for p in (held_out_pairs or ()))
    summ = schema.validate_dataset(
        d, held_out_pairs=planned_pairs | extra
    )  # arrays, labels, held-out pairs
    if summ["split"] != manifest["split"]:
        raise splits.SplitLeakError(
            f"shard {sid} is a {summ['split']} dataset in a {manifest['split']} manifest"
        )
    if summ["schema_version"] != manifest["schema_version"]:
        raise ManifestError(
            f"shard {sid} is {summ['schema_version']}, the manifest is {manifest['schema_version']}"
        )
    ds = schema.read_dataset(d)
    info = ds["info"]["synergy"]
    if (
        _pairs(info["held_out_pairs"]) != cfg["held_out_pairs"]
        or info["prereg_version"] != cfg["prereg"]
    ):
        raise ManifestError(
            f"shard {sid}: held-out pairs or prereg version differ from the manifest's"
        )
    plan = {e["seed"]: e for e in manifest["episodes"] if e["shard"] == sid}
    assert sorted(plan) == sorted(shard["seeds"])
    metas = []
    for ep in ds["episodes"].to_pylist():
        m = schema.decode_meta(ep)
        m["shard"], m["episode_index"] = sid, int(ep["episode_index"])
        m["rows"] = (int(ep["dataset_from_index"]), int(ep["dataset_to_index"]))
        e = plan.get(m["seed"])
        if e is None:
            raise ManifestError(
                f"shard {sid} holds seed {m['seed']}, which the manifest does not plan there"
            )
        dr = m["dr"]
        # label and size, as planned for the seed
        got = (dr["object_instance"], round(float(dr["object_scale"]), 9))
        if got != (e["object_instance"], shard["object_scale"]):
            raise ManifestError(
                f"shard {sid}, seed {m['seed']}: object instance {dr['object_instance']!r}, "
                f"the manifest assigns {e['object_instance']!r}"
            )
        if not splits.in_partition(dr, splits.dr_partition(manifest["split"])):
            raise ManifestError(
                f"shard {sid}, seed {m['seed']}: DR draw outside the split's partition"
            )
        for key, got, want in (
            ("family", m["task_family"], e["family"]),
            ("failure", m["failure_type"], e["failure_type"]),
            ("git_commit", m["git_commit"], manifest["git_commit"]),
            ("prereg", m["prereg_version"], cfg["prereg"]),
            ("recovery_rule", m["recovery_rule"], cfg["recovery_rule"]),
        ):
            if got != want:
                raise ManifestError(
                    f"shard {sid}, seed {m['seed']}: {key} is {got!r}, planned {want!r}"
                )
        if m["steps"] > cfg["max_steps"]:
            raise ManifestError(
                f"shard {sid}, seed {m['seed']}: {m['steps']} steps, max_steps {cfg['max_steps']}"
            )
        metas.append(m)
    written = [m["seed"] for m in metas]
    skipped = run.get("skipped", [])
    for s in skipped:
        if s.get("seed") not in plan or s["seed"] in written or not s.get("reason"):
            raise ManifestError(
                f"shard {sid}: bad skip record {s} (must be a planned, unwritten seed with a reason)"
            )
    skipped_seeds = [s["seed"] for s in skipped]
    if len(set(skipped_seeds)) != len(skipped_seeds):
        raise ManifestError(f"shard {sid}: a seed is skipped twice")
    missing = sorted(set(plan) - set(written) - set(skipped_seeds))
    if missing:
        raise ManifestError(
            f"shard {sid}: planned seeds neither written nor listed as skipped: {missing}"
        )
    return {
        "seeds": sorted(written),
        "skipped": sorted(skipped, key=lambda s: s["seed"]),
        "frames": summ["frames"],
        "metas": sorted(metas, key=lambda m: m["seed"]),
    }


def build_shard(
    root,
    manifest: dict,
    shard: dict,
    adapter,
    store,
    default_joint_pos,
    *,
    skip_errors: tuple = (RuntimeError,),
    run_extra: dict | None = None,
    log=None,
) -> dict:
    """Build ONE shard with ``adapter`` (whose scene holds the shard's object instance)
    and seal it. An existing sealed shard is never touched: that raises. A ``.partial``
    left by an interrupted run is deleted first. An exception outside ``skip_errors``
    (an interruption) leaves the ``.partial`` behind for the next run to rebuild."""
    root, log = Path(root), (log or (lambda *_: None))
    final, partial = shard_dir(root, shard), partial_dir(root, shard)
    if final.exists():
        raise ManifestError(
            f"shard {shard['id']} exists at {final}: a shard is never overwritten or appended to"
        )
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    (partial / "BUILDING").write_text(f"{manifest['manifest_hash']} {shard['id']}\n")
    cfg, split = manifest["config"], manifest["split"]
    plan = {e["seed"]: e for e in manifest["episodes"]}
    held = frozenset(tuple(p) for p in cfg["held_out_pairs"])
    writer = schema.SynergyWriter(
        partial,
        split=split,
        fps=round(1 / adapter.dt),
        held_out_pairs=held,
        prereg_version=cfg["prereg"],
    )
    rows, skipped = [], []
    for seed in shard["seeds"]:
        e = plan[seed]
        st = start_states.sample_start_state(
            split, seed, default_joint_pos, instance_index=e["instance_index"]
        )
        if st.dr["object_instance"] != shard["object_instance"]:
            raise ManifestError(
                f"seed {seed}: start state holds {st.dr['object_instance']}, "
                f"shard {shard['id']} is {shard['object_instance']}"
            )
        sid = store.save(st)
        try:
            r = generator.run_episode(
                adapter,
                store.load(sid),
                sid,
                e["family"],
                None if e["failure_type"] == "none" else e["failure_type"],
                max_steps=cfg["max_steps"],
                settle_steps=cfg["settle_steps"],
                prereg_version=cfg["prereg"],
                git_commit=manifest["git_commit"],
                hold_loss_steps=cfg["recovery_rule"]["hold_loss_steps"],
                max_recoveries=cfg["recovery_rule"]["max_recoveries"],
            )
        except skip_errors as exc:
            skipped.append(
                {
                    "seed": seed,
                    "family": e["family"],
                    "failure_type": e["failure_type"],
                    "object_instance": e["object_instance"],
                    "shard": shard["id"],
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            log(f"  episode seed={seed} {e['family']}: SKIPPED {exc}")
            continue
        writer.add_synergy_episode(r.data, r.meta, r.task)
        row = episode_row(e, r, sid)
        rows.append(row)
        log(
            f"  episode seed={seed} {e['family']:30s} {e['object_instance']} failure={row['failure_type']:18s} "
            f"at={row['failure_step']:4d} done={row['task_done']} steps={row['steps']} "
            f"recoveries={row['recoveries_completed']}/{row['recoveries_started']}"
        )
    if not rows:
        raise ManifestError(f"shard {shard['id']}: no episode was written ({len(skipped)} skipped)")
    writer.finalize()
    (partial / "BUILDING").unlink()
    run = {
        "shard": shard["id"],
        "manifest_hash": manifest["manifest_hash"],
        "config_hash": manifest["config_hash"],
        "git_commit": manifest["git_commit"],
        "schema_version": manifest["schema_version"],
        "split": split,
        "dataset": str(final),
        "object_instance": shard["object_instance"],
        "object_instance_scale": shard["object_scale"],
        "prereg": cfg["prereg"],
        "ik_term": cfg["ik_term"],
        "recovery_rule": cfg["recovery_rule"],
        "planned_seeds": shard["seeds"],
        "skipped": skipped,
        **summarise_rows(rows),
        "hold_loss_ignored_lengths": sorted(n for r in rows for _, n in r["hold_loss_ignored"]),
        "max_restore_err": {
            k: max(float(r["restore_errors"].get(k, 0.0)) for r in rows)
            for k in ("joint", "pos", "quat", "settled_obj_xy_drift")
        },
        **(run_extra or {}),
        "episodes": rows,
    }
    (partial / RUN_FILE).write_text(json.dumps(run, indent=2, sort_keys=True) + "\n")
    checked = check_shard(partial, manifest, shard)
    run["frames"] = checked["frames"]
    seal = _seal(partial, manifest, shard, checked)
    os.replace(partial, final)
    return {**{k: v for k, v in run.items() if k != "episodes"}, "tree_hash": seal["tree_hash"]}


def build_shards(
    root,
    manifest: dict,
    adapter,
    store,
    default_joint_pos,
    *,
    instance_index: int,
    max_shards: int = 0,
    **kw,
) -> list[dict]:
    """Verify the sealed shards (left untouched), then build the incomplete shards of ONE
    object instance, in order (``max_shards`` > 0 stops after that many)."""
    root = Path(root)
    states = shard_states(root, manifest)
    for sh in manifest["shards"]:
        if states[sh["id"]] == SEALED:
            verify_seal(root, manifest, sh)
    todo = incomplete_shards(root, manifest, instance_index)
    if max_shards > 0:
        todo = todo[:max_shards]
    return [build_shard(root, manifest, sh, adapter, store, default_joint_pos, **kw) for sh in todo]


# --------------------------------------------------------------------------- #
# The logical dataset: validate and read the shards as one.
# --------------------------------------------------------------------------- #
def _extra_shard_dirs(root: Path, manifest: dict) -> list[str]:
    base = root / SHARDS_DIR
    known = {sh["id"] for sh in manifest["shards"]}
    known |= {k + PARTIAL_SUFFIX for k in known}
    return sorted(p.name for p in base.iterdir() if p.name not in known) if base.is_dir() else []


def validate_logical(root, held_out_pairs=None, verify_hashes: bool = True) -> dict:
    """Validate every shard of a sharded dataset and the dataset as a whole; raises
    :class:`ManifestError` / :class:`splits.SplitLeakError` on the first broken rule.
    ``held_out_pairs`` adds pairs to the manifest's own (e.g. today's
    ``compound_split.json``). -> a summary with the skipped episodes and the counts per
    family and object instance. Needs pyarrow."""
    return _validate(root, held_out_pairs, verify_hashes)[0]


def _validate(root, held_out_pairs, verify_hashes) -> tuple[dict, list[dict]]:
    root = Path(root)
    manifest = load_manifest(root)
    check_manifest(manifest)
    extra = _extra_shard_dirs(root, manifest)
    if extra:
        raise ManifestError(
            f"{root / SHARDS_DIR} holds directories the manifest does not plan: {extra}"
        )
    states = shard_states(root, manifest)
    open_ = {k: v for k, v in states.items() if v != SEALED}
    if open_:
        raise ManifestError(f"incomplete shards (run the same command again to resume): {open_}")
    seen: dict[int, str] = {}
    metas, skipped, frames, shard_rows = [], [], 0, []
    for sh in manifest["shards"]:
        seal = (
            verify_seal(root, manifest, sh)
            if verify_hashes
            else json.loads((shard_dir(root, sh) / SEAL_FILE).read_text())
        )
        chk = check_shard(shard_dir(root, sh), manifest, sh, held_out_pairs)
        if chk["seeds"] != seal["written_seeds"] or chk["skipped"] != seal["skipped"]:
            raise ManifestError(f"shard {sh['id']}: episodes on disk differ from its seal")
        for s in chk["seeds"] + [x["seed"] for x in chk["skipped"]]:
            if s in seen:
                raise ManifestError(f"seed {s} is in shard {seen[s]} and in shard {sh['id']}")
            seen[s] = sh["id"]
        metas += chk["metas"]
        skipped += chk["skipped"]
        frames += chk["frames"]
        shard_rows.append(
            {
                "id": sh["id"],
                "object_instance": sh["object_instance"],
                "planned": len(sh["seeds"]),
                "written": len(chk["seeds"]),
                "skipped": len(chk["skipped"]),
                "frames": chk["frames"],
                "tree_hash": seal["tree_hash"],
            }
        )
    planned = {e["seed"] for e in manifest["episodes"]}
    if set(seen) != planned:
        raise ManifestError(
            f"seeds missing from every shard: {sorted(planned - set(seen))}; "
            f"unplanned: {sorted(set(seen) - planned)}"
        )
    by_seed = {m["seed"]: m for m in metas}
    skip_seeds = {s["seed"] for s in skipped}
    table: dict[str, dict[str, dict[str, int]]] = {}
    for e in manifest["episodes"]:
        c = table.setdefault(e["family"], {}).setdefault(
            e["object_instance"],
            {
                "planned": 0,
                "written": 0,
                "skipped": 0,
                "task_done": 0,
                "failures_scheduled": 0,
                "failures_injected": 0,
                "recoveries_started": 0,
                "recoveries_completed": 0,
            },
        )
        c["planned"] += 1
        if e["seed"] in skip_seeds:
            c["skipped"] += 1
            continue
        m = by_seed[e["seed"]]
        c["written"] += 1
        c["task_done"] += bool(m["task_done"])
        c["failures_scheduled"] += m["failure_type"] != "none"
        c["failures_injected"] += m["failure_step"] >= 0
        c["recoveries_started"] += m["recoveries_started"]
        c["recoveries_completed"] += m["recoveries_completed"]
    per_instance = {
        inst: sum(m["dr"]["object_instance"] == inst for m in metas)
        for inst in manifest["instances"]
    }
    summary = {
        "name": manifest["name"],
        "split": manifest["split"],
        "manifest_hash": manifest["manifest_hash"],
        "config_hash": manifest["config_hash"],
        "git_commit": manifest["git_commit"],
        "schema_version": manifest["schema_version"],
        "episodes_planned": len(planned),
        "episodes": len(metas),
        "frames": frames,
        "seeds": sorted(by_seed),
        "task_done": sum(bool(m["task_done"]) for m in metas),
        "skipped": skipped,
        "episodes_per_instance": per_instance,
        "planned_balance": manifest["balance"],
        "by_family_instance": table,
        "shards": shard_rows,
    }
    return summary, sorted(metas, key=lambda m: m["seed"])


class LogicalDataset:
    """The shards of a validated dataset as one: episodes in seed order, whichever shard
    holds them. ``metas[i]`` is an episode's metadata (plus ``shard``); ``episode(seed)``
    and iteration give ``(meta, data)`` with the per-step columns of ``schema.FEATURES``;
    ``columns()`` concatenates them with the seed of every row. ``skipped`` lists the
    planned episodes that were not written, with their reasons. Needs pyarrow."""

    def __init__(self, root, held_out_pairs=None, verify_hashes: bool = True):
        self.root = Path(root)
        self.summary, self.metas = _validate(self.root, held_out_pairs, verify_hashes)
        self.manifest = load_manifest(self.root)
        self.skipped = self.summary["skipped"]
        self._shards = {sh["id"]: sh for sh in self.manifest["shards"]}
        self._frames: dict[str, dict] = {}
        self._by_seed = {m["seed"]: m for m in self.metas}

    def __len__(self) -> int:
        return len(self.metas)

    @property
    def seeds(self) -> list[int]:
        return [m["seed"] for m in self.metas]

    def _cols(self, shard_id: str) -> dict:
        if shard_id not in self._frames:
            ds = schema.read_dataset(shard_dir(self.root, self._shards[shard_id]))
            self._frames[shard_id] = ds["frames"].to_pydict()
        return self._frames[shard_id]

    def episode(self, seed: int):
        m = self._by_seed[int(seed)]
        lo, hi = m["rows"]
        cols = self._cols(m["shard"])
        data = {
            k: np.asarray(cols[k][lo:hi], dtype=ft["dtype"] if ft["dtype"] != "bool" else bool)
            for k, ft in schema.FEATURES.items()
        }
        return m, data

    def __iter__(self):
        for m in self.metas:
            yield self.episode(m["seed"])

    def columns(self, keys=None) -> dict[str, np.ndarray]:
        """Per-step columns of every episode, concatenated in seed order, plus
        ``episode_seed`` and ``frame_index`` (row number inside its episode)."""
        keys = list(schema.FEATURES if keys is None else keys)
        parts = {k: [] for k in keys}
        seeds, frame = [], []
        for m, data in self:
            for k in keys:
                parts[k].append(data[k])
            n = len(data["action"])
            seeds.append(np.full(n, m["seed"], dtype=np.int64))
            frame.append(np.arange(n, dtype=np.int64))
        out = {k: np.concatenate(v) for k, v in parts.items()}
        out["episode_seed"], out["frame_index"] = np.concatenate(seeds), np.concatenate(frame)
        return out


# --------------------------------------------------------------------------- #
# Command line (host: plan / status; validate needs pyarrow).
# --------------------------------------------------------------------------- #
def plan_summary(manifest: dict) -> dict:
    fail: dict[str, int] = {}
    for e in manifest["episodes"]:
        fail[e["failure_type"]] = fail.get(e["failure_type"], 0) + 1
    return {
        "name": manifest["name"],
        "split": manifest["split"],
        "episodes": len(manifest["episodes"]),
        "first_seed": manifest["episodes"][0]["seed"],
        "last_seed": manifest["episodes"][-1]["seed"],
        "families": manifest["inputs"]["families"],
        "instances": manifest["instances"],
        "balance": manifest["balance"],
        "failures": fail,
        "shards": [
            {"id": sh["id"], "object_instance": sh["object_instance"], "episodes": len(sh["seeds"])}
            for sh in manifest["shards"]
        ],
        "config_hash": manifest["config_hash"],
        "manifest_hash": manifest["manifest_hash"],
        "git_commit": manifest["git_commit"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Plan, inspect or validate a sharded synergy dataset.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="print the plan the inputs give (writes nothing)")
    pl.add_argument("--split", required=True, choices=splits.SPLITS)
    pl.add_argument("--episodes", type=int, required=True)
    pl.add_argument("--name", required=True)
    pl.add_argument("--first", type=int, default=0)
    pl.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    pl.add_argument(
        "--families", default="", help="comma-separated; default: every family the split allows"
    )
    pl.add_argument("--failure-fraction", type=float, default=0.5)
    pl.add_argument("--git-commit", default="unknown")
    pl.add_argument("--full", action="store_true", help="print the whole manifest, not its summary")
    for name in ("status", "validate"):
        sp = sub.add_parser(name)
        sp.add_argument("root")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "plan":
            m = build_manifest(
                args.split,
                args.episodes,
                name=args.name,
                first=args.first,
                shard_size=args.shard_size,
                failure_fraction=args.failure_fraction,
                families=[f for f in args.families.split(",") if f] or None,
                git_commit=args.git_commit,
            )
            print(json.dumps(m if args.full else plan_summary(m), indent=2, sort_keys=True))
        elif args.cmd == "status":
            m = load_manifest(args.root)
            check_manifest(m)
            print(
                json.dumps(
                    {"manifest_hash": m["manifest_hash"], "shards": shard_states(args.root, m)},
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            summ = validate_logical(args.root, splits.load_compound_split()["held_out_pairs"])
            print(
                "SYNERGY_DATASET_SUMMARY: "
                + json.dumps({k: v for k, v in summ.items() if k != "seeds"}, sort_keys=True)
            )
            print(
                f"SYNERGY_DATASET_OK: {summ['episodes']} of {summ['episodes_planned']} planned episodes, "
                f"{len(summ['skipped'])} skipped, {len(summ['shards'])} shards"
            )
    except (ManifestError, splits.SplitLeakError, KeyError, FileNotFoundError) as exc:
        print(f"SYNERGY_DATASET_FAIL: {type(exc).__name__}: {exc}", flush=True)
        return 2 if args.cmd == "plan" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
