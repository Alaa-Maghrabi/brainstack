"""Read-only views of an Eureka root (reward cache, runs, ledger) — stdlib only.

Used by notebooks/04_eureka_loop.ipynb and by anyone who wants to look at a finished run
without starting anything. Nothing here writes, calls an LLM or starts a container; the
harness (eureka/harness.py) stays the only writer. ``root`` is ``$EUREKA_ROOT`` (the NAS)
or a recorded copy of it (notebooks/recorded/eureka).

    cache_listing(root)            every cache record, re-verified (key + both sha256)
    run_cache_check(root, run)     each candidate of a run -> its record, hashes, reward.py
    candidate_rows(root, run)      one row per candidate and round, val fitness + status
    reflection_tables(root, run)   the table of ALL candidates fed back after each round
    ledger_summary(root, ...)      GPU-hours vs the per-primitive cap, per run and phase
    equal_steps(report)            Eureka vs stock at the same env-step budget
    split_audit(root, run)         proof that no test-split task was used ([] = clean)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from eureka import accounting, harness, llm, prompts
from eureka.cache import CacheCorrupt, RewardCache, sha256_text

TEST_SPLIT_NAMES = ("test_id", "test_shift", "test_compound")
SEED_BLOCK = 1_000_000        # synergy/splits.py: split index * SEED_BLOCK + k
SPLIT_ORDER = ("train", "val", "calib", "test_id", "test_shift", "test_compound")


def _harness(root: str | os.PathLike, run: str, primitive: str | None = None) -> harness.Harness:
    """``primitive`` None = the run's own (run.json); a different one is refused by Harness."""
    return harness.Harness(run, root=root, primitive=primitive)


def split_of_seed(seed: int) -> str:
    """The split a seed belongs to (same blocks as synergy.splits.split_of)."""
    seed = int(seed)
    if not 0 <= seed < len(SPLIT_ORDER) * SEED_BLOCK:
        raise ValueError(f"seed {seed} belongs to no split")
    return SPLIT_ORDER[seed // SEED_BLOCK]


def cache_listing(root: str | os.PathLike) -> list[dict]:
    """One row per record under ``<root>/reward_cache``, oldest first.

    ``verified`` is True when RewardCache.get() accepts the record: the stored request
    fields hash to the key, and the reply / reward code hash to their sha256. A record the
    cache refuses is listed with ``verified: False`` and the reason, never silently skipped.
    Superseded empty records (``*.empty-superseded-*.json``) are counted apart.
    """
    cache = RewardCache(Path(root) / "reward_cache")
    rows = []
    for p in sorted(cache.root.glob("*/*.json")):
        if ".empty-superseded-" in p.name or p.name.startswith(".tmp-"):
            continue
        key = p.stem
        raw = json.loads(p.read_text())
        row = {
            "key": key, "provider": raw.get("provider"), "model": raw.get("model"),
            "model_reported": raw.get("model_reported"), "llm_tag": raw.get("llm_tag"),
            "params": raw.get("params") or {}, "created_utc": raw.get("created_utc"),
            "first_run": raw.get("first_run"), "round": raw.get("round"),
            "primitive": raw.get("primitive"), "messages": len(raw.get("messages") or []),
            "prompt_chars": sum(len(m.get("content", "")) for m in raw.get("messages") or []),
            "response_sha256": raw.get("response_sha256"), "reward_sha256": raw.get("reward_sha256"),
            "empty": not (raw.get("response_text") or "").strip(), "verified": False, "problem": "",
        }
        if row["empty"]:
            row["problem"] = "empty reply (a failed call from before the fix; reads as a miss)"
        else:
            try:
                row["verified"] = cache.get(key) is not None
            except CacheCorrupt as exc:
                row["problem"] = str(exc)
        rows.append(row)
    rows.sort(key=lambda r: (r["created_utc"] or "", r["key"]))
    return rows


def record(root: str | os.PathLike, key: str) -> dict:
    """The verified cache record ``key`` (raises CacheCorrupt on a tampered one, KeyError if absent)."""
    rec = RewardCache(Path(root) / "reward_cache").get(key)
    if rec is None:
        raise KeyError(f"no usable cache record {key}")
    return rec


def run_cache_check(root: str | os.PathLike, run: str, primitive: str | None = None) -> list[dict]:
    """Each candidate of ``run`` against the cache: the record exists and verifies, its
    reward hash is the candidate's, the round's prompt is the record's prompt, the pinned
    model is the run's, and reward.py on disk hashes to the same value."""
    h = _harness(root, run, primitive)
    rj = h.run_json()
    rows = []
    for r in range(1, rj["params"]["rounds"] + 1):
        prompt_path = h.round_dir(r) / "prompt.json"
        prompt = json.loads(prompt_path.read_text()) if prompt_path.exists() else None
        for i, d, c in h._candidates(r):
            row = {"round": r, "index": i, "cache_key": c["cache_key"], "reward_sha256": c["reward_sha256"],
                   "record_found": False, "record_verified": False, "reward_matches_record": False,
                   "reward_file_matches": None, "prompt_matches_record": None, "model_matches_run": False,
                   "problem": ""}
            try:
                rec = h.cache.get(c["cache_key"])
            except CacheCorrupt as exc:
                rec, row["problem"] = None, str(exc)
                row["record_found"] = True
            if rec is not None:
                row.update(record_found=True, record_verified=True,
                           reward_matches_record=rec["reward_sha256"] == c["reward_sha256"],
                           model_matches_run=(rec["provider"], rec["model"]) ==
                           (rj["llm"]["provider"], rj["llm"]["model"]))
                if prompt is not None:
                    row["prompt_matches_record"] = rec["messages"] == prompt
            rp = d / "reward.py"
            if rp.exists():
                row["reward_file_matches"] = sha256_text(rp.read_text()) == c["reward_sha256"]
            rows.append(row)
    return rows


def candidate_rows(root: str | os.PathLike, run: str, primitive: str | None = None) -> list[dict]:
    """One row per candidate over the rounds, built from each candidate's own files
    (candidate.json + result.json, through Harness.round_table): status, val successes /
    episodes / rate, the stage shares and — for a diverged run — the iteration."""
    h = _harness(root, run, primitive)
    rj = h.run_json()
    out = []
    for r in range(1, rj["params"]["rounds"] + 1):
        best = None
        rp = h.round_dir(r) / "round.json"
        if rp.exists():
            best = json.loads(rp.read_text()).get("best")
        for row in h.round_table(r):
            out.append({"round": r, **row, "best_of_round": row["index"] == best})
    return out


def reflection_tables(root: str | os.PathLike, run: str, primitive: str | None = None) -> dict[int, str]:
    """{round: the table of ALL its candidates} exactly as the next round's prompt carries it."""
    h = _harness(root, run, primitive)
    return {r: prompts.format_round_table(h.round_table(r), h.primitive) for r in h.rounds_used()}


def reflection_prompt_carries_table(root: str | os.PathLike, run: str, r: int,
                                    primitive: str | None = None) -> bool:
    """True when round ``r``'s recorded prompt (r >= 2) contains round r-1's table verbatim."""
    h = _harness(root, run, primitive)
    prompt = json.loads((h.round_dir(r) / "prompt.json").read_text())
    table = prompts.format_round_table(h.round_table(r - 1), h.primitive)
    return any(table in m.get("content", "") for m in prompt)


def ledger_summary(root: str | os.PathLike, primitive: str = "lift",
                   cap: float = accounting.CAP_GPU_HOURS) -> dict:
    """GPU-hours of ``primitive`` against the cap (PLAN.md 3.6), with the split per run."""
    led = accounting.Ledger(Path(root) / "ledger" / "gpu_hours.jsonl")
    total = led.report(primitive, cap)
    runs = sorted({e["run"] for e in led.entries(primitive)},
                  key=lambda name: min(e["started_utc"] for e in led.entries(primitive) if e["run"] == name))
    per_run = [led.report(primitive, cap, run=name) for name in runs]
    return {**total, "runs": per_run,
            "within_cap": total["gpu_hours_primitive_total"] <= cap,
            "share_of_cap": total["gpu_hours_primitive_total"] / cap}


def equal_steps(report: dict) -> dict:
    """Eureka's winner against the stock reward at the SAME env-step budget, from a
    ``make eureka.report`` report dict. ``like_for_like`` is the report's own flag: False
    while the stock row was trained with a different PPO std parameterisation."""
    if not report.get("stock_arm"):
        raise ValueError(f"equal_steps is the lift comparison with the stock reward; a {report.get('primitive')} "
                         "run has no stock arm (its reference is hand-written: see report['stock_arm_this_run'])")
    full = report.get("full") or {}
    train, ev = full.get("train") or {}, full.get("eval") or {}
    stock = report["stock_arm"]
    this_run = (report.get("stock_arm_this_run") or {})
    out = {
        "env_steps_eureka": train.get("env_steps"), "env_steps_stock": stock["env_steps"],
        "equal_env_steps": train.get("env_steps") == stock["env_steps"],
        "eval_seed": stock["eval_seed"],
        "eureka": ({"successes": ev["successes"], "episodes": ev["episodes"],
                    "success_rate": ev["success_rate"], "wilson95": ev["wilson95"]} if ev else None),
        "stock": {"successes": stock["successes"], "episodes": stock["eval_episodes"],
                  "success_rate": stock["success_rate"], "wilson95": stock["wilson95"],
                  "ppo_std_type": stock["ppo_std_type"], "tracked_run": stock["mlflow"]},
        "ppo_std_type": report.get("ppo_std_type") or {},
        "like_for_like": bool((report.get("ppo_std_type") or {}).get("like_for_like")),
        "stock_same_trainer_proxy": None,
    }
    proxy = (this_run.get("proxy") or {}).get("train") or {}
    if proxy.get("ok"):
        v = proxy["val"]
        out["stock_same_trainer_proxy"] = {
            "successes": v["successes"], "episodes": v["episodes"], "success_rate": v["success_rate"],
            "wilson95": v["wilson95"], "env_steps": proxy["env_steps"],
            "ppo_std_type": (proxy.get("ppo") or {}).get("std_type"), "split": v.get("split")}
    if ev:
        # Separated = the two 95% Wilson intervals do not overlap.
        out["wilson_intervals_separated"] = ev["wilson95"][1] < stock["wilson95"][0] or \
            stock["wilson95"][1] < ev["wilson95"][0]
    return out


def split_audit(root: str | os.PathLike, run: str, primitive: str | None = None) -> list[str]:
    """Why ``run`` would have touched a test split; [] when it provably did not.

    Checked: the run's declared split is ``val``; its fitness seed and every candidate's
    scored seed sit in the val block; every recorded prompt and every cached prompt of the
    run passes the outbound guard (which refuses any test-split name); no candidate's
    val result names another split.
    """
    h = _harness(root, run, primitive)
    rj = h.run_json()
    problems = []
    if rj.get("split") != "val":
        problems.append(f"run.json declares split {rj.get('split')!r}, not 'val'")
    seed = rj["params"]["val_seed"]
    if split_of_seed(seed) != "val":
        problems.append(f"val_seed {seed} is in the {split_of_seed(seed)} block")
    for r in range(1, rj["params"]["rounds"] + 1):
        pp = h.round_dir(r) / "prompt.json"
        if pp.exists():
            try:
                llm.check_outbound(json.loads(pp.read_text()))
            except llm.OutboundRefused as exc:
                problems.append(f"round {r} prompt: {exc}")
        for i, d, c in h._candidates(r):
            rp = d / "result.json"
            if rp.exists():
                val = (json.loads(rp.read_text()).get("val") or {})
                if val and (val.get("split") != "val" or split_of_seed(val.get("seed", -1)) != "val"):
                    problems.append(f"round {r} candidate {i} was scored on split {val.get('split')!r} "
                                    f"seed {val.get('seed')}")
            try:
                rec = h.cache.get(c["cache_key"])
            except CacheCorrupt as exc:
                problems.append(f"round {r} candidate {i}: {exc}")
                continue
            if rec is None:
                continue
            try:
                llm.check_outbound(rec["messages"])
            except llm.OutboundRefused as exc:
                problems.append(f"round {r} candidate {i} cached prompt: {exc}")
    return problems
