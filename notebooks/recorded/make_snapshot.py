#!/usr/bin/env python3
"""Refresh notebooks/recorded/ from the NAS and the MLflow tracker (stdlib only).

FAST notebooks run with no network and no NAS, so the recorded results they show are
small copies kept in git next to them. This script makes those copies and writes
MANIFEST.json (sha256, size, source, verbatim or trimmed). Run it in the notebooks image,
where the NAS is /checkpoints and the tracker is reachable:

    docker run --rm --network host --user "$(id -u):$(id -g)" --group-add 1234 \
        -v "$PWD:/repo" -v /mnt/nas/checkpoints/brainstack:/checkpoints:ro \
        brainstack-notebooks:latest /repo/notebooks/recorded/make_snapshot.py [--only baselines]

``--only SECTION[,SECTION]`` (franka_lift, eureka, z1, baselines) refreshes those
directories and keeps every other manifest entry as it is.

It only READS the NAS and the tracker. Nothing from a test split exists there to copy
(PREREGISTRATION.md is not approved); the script refuses any source path naming one.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAS = Path(os.environ.get("NB_SNAPSHOT_NAS", "/checkpoints"))
TRACKING = os.environ.get("TRACKING_URI", "http://127.0.0.1:8610").rstrip("/")
STOCK_RUN = "isaaclab/runs/logs/rsl_rl/franka_lift/2026-11-16_16-29-37_stock-t_f9cbc7ce"
EUREKA_RUN = "lift-r2"
TEST_SPLITS = ("test_id", "test_shift", "test_compound")

manifest: dict[str, dict] = {}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def note(rel: str, source: str, verbatim: bool, how: str = "") -> None:
    p = HERE / rel
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size, "source": source,
                     "verbatim": verbatim, **({"trimmed": how} if how else {})}


def guard(source: str) -> None:
    if any(s in source for s in TEST_SPLITS):
        sys.exit(f"refusing to copy {source}: it names a test split (DECISIONS.md D11)")


def copy(src_rel: str, dst_rel: str) -> None:
    guard(src_rel)
    dst = HERE / dst_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(NAS / src_rel, dst)
    note(dst_rel, f"nas:{src_rel}", True)


def copy_json_without(src_rel: str, dst_rel: str, drop: tuple[str, ...]) -> None:
    guard(src_rel)
    d = json.loads((NAS / src_rel).read_text())
    for k in drop:
        d.pop(k, None)
    dst = HERE / dst_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    note(dst_rel, f"nas:{src_rel}", False, "dropped keys: " + ", ".join(drop))


def mlflow(endpoint: str, payload: dict | None = None, query: dict | None = None) -> dict:
    url = f"{TRACKING}/api/2.0/mlflow/{endpoint}"
    if query:
        url += "?" + urllib.parse.urlencode(query)
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode() or "{}")


def tracked_runs(experiment: str, dst_rel: str) -> None:
    """Every run of ``experiment`` (metrics, params, tags; no artifacts), oldest first."""
    guard(experiment)
    exp = mlflow("experiments/get-by-name", query={"experiment_name": experiment})["experiment"]
    runs = mlflow("runs/search", {"experiment_ids": [exp["experiment_id"]], "max_results": 200}).get("runs", [])
    out = []
    for r in sorted(runs, key=lambda r: int(r["info"]["start_time"])):
        data = r.get("data", {})
        out.append({
            "run_id": r["info"]["run_id"], "run_name": r["info"].get("run_name"),
            "status": r["info"].get("status"), "start_time_ms": int(r["info"]["start_time"]),
            "metrics": {m["key"]: m["value"] for m in data.get("metrics", [])},
            "params": {p["key"]: p["value"] for p in data.get("params", [])},
            "tags": {t["key"]: t["value"] for t in data.get("tags", [])
                     if not t["key"].startswith("mlflow.") or t["key"] == "mlflow.runName"},
        })
    dst = HERE / dst_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"experiment": experiment, "experiment_id": exp["experiment_id"], "runs": out},
                              indent=2, sort_keys=True) + "\n")
    note(dst_rel, f"mlflow:{experiment}", False, "metrics, params and tags of every run; no artifacts")


SECTIONS = ("franka_lift", "eureka", "z1", "baselines")


def baselines() -> None:
    # 12: the two recorded LIBERO-spatial baseline rows (desktop references, device=rtx5090).
    # The GR00T run's seed list (init state per episode) is already in git: groot/pairing/.
    copy("edge/e0/groot-teacher-5090/summary.json", "baselines/groot_teacher/summary.json")
    copy("phase0-lerobot/eval/act-libero/eval_info.json", "baselines/act/eval_info.json")
    copy("phase0-lerobot/eval/act-libero-latency/edge_budget.json", "baselines/act/latency_edge_budget.json")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    only = tuple(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else SECTIONS
    if set(only) - set(SECTIONS):
        sys.exit(f"--only takes {SECTIONS}, got {only}")
    if not (NAS / "eureka" / "runs" / EUREKA_RUN / "run.json").is_file():
        sys.exit(f"{NAS} is not the brainstack checkpoints share (no eureka/runs/{EUREKA_RUN}/run.json)")
    for sub in only:
        shutil.rmtree(HERE / sub, ignore_errors=True)
    if only != SECTIONS:      # keep the manifest entries of the sections that are not refreshed
        kept = json.loads((HERE / "MANIFEST.json").read_text())["files"]
        manifest.update({rel: e for rel, e in kept.items() if rel.split("/")[0] not in only})
    if "baselines" in only:
        baselines()
    if only == ("baselines",):
        return finish()
    if set(only) & {"franka_lift", "eureka", "z1"} != {"franka_lift", "eureka", "z1"}:
        sys.exit("franka_lift, eureka and z1 are refreshed together (or use --only baselines)")

    # 03: the stock-reward lift checkpoint, 50 episodes on three seeds (per-episode rows kept)
    for name in ("eval_model_1499_seed1000_n50.json", "eval_t_f742481c_seed1000_n50.json",
                 "eval_t_f742481c_seed2026_n50.json", "eval_t_f742481c_seed3033_n50.json"):
        copy(f"{STOCK_RUN}/{name}", f"franka_lift/{name}")
    for name in ("eval_model_1499_seed1000000_n4096.json", "eval_model_750_seed1000000_n4096.json"):
        copy_json_without(f"{STOCK_RUN}/{name}", f"franka_lift/{name}", ("per_episode",))
    tracked_runs("synergy/w1/franka-lift-stock", "franka_lift/tracked_runs.json")

    # 04: one Eureka run as a small EUREKA_ROOT: the run's files, its 24 cache records, the ledger.
    # response.txt and reward.py are left out: both are inside the cache records, hash-verified.
    run_src = NAS / "eureka" / "runs" / EUREKA_RUN
    for p in sorted(run_src.rglob("*")):
        if p.is_file() and p.name not in ("response.txt", "reward.py") and p.suffix in (".json", ".md"):
            rel = p.relative_to(NAS)
            copy(str(rel), str(rel))
    keys = sorted({json.loads(p.read_text())["cache_key"] for p in run_src.glob("round_*/cand_*/candidate.json")})
    for k in keys:
        copy(f"eureka/reward_cache/{k[:2]}/{k}.json", f"eureka/reward_cache/{k[:2]}/{k}.json")
    copy("eureka/ledger/gpu_hours.jsonl", "eureka/ledger/gpu_hours.jsonl")
    tracked_runs("synergy/w2/eureka-lift", "eureka/tracked_runs.json")

    # 05: the tracked Z1 differential-IK reach check
    copy("isaaclab/z1/reach/w1_seed3.json", "z1/w1_seed3.json")
    tracked_runs("synergy/w1/z1-reach-ik", "z1/tracked_runs.json")

    # Rollout traces and filmstrips recorded by the notebooks' FULL runs, if they exist yet.
    for src, dst in ROLLOUTS:
        if (NAS / src).is_file():
            copy(src, dst)

    return finish()


def finish() -> int:
    out = {"snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "nas_root": "/mnt/nas/checkpoints/brainstack", "tracking_uri": TRACKING,
           "files": dict(sorted(manifest.items()))}
    (HERE / "MANIFEST.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    total = sum(f["bytes"] for f in manifest.values())
    print(f"recorded: {len(manifest)} files, {total / 1024:.0f} KiB -> {HERE}")
    return 0


FULL = "notebooks/full"
ROLLOUTS = [
    (f"{FULL}/03_isaaclab_franka_lift/eval_seed1000_n50.json", "franka_lift/rollout_seed1000.summary.json"),
    (f"{FULL}/04_eureka_loop/rescore_winner_seed1000_n50.json", "eureka/rollout_winner_seed1000.summary.json"),
    ("isaaclab/z1/reach/nb05-full_seed3.json", "z1/rollout_seed3.summary.json"),
    (f"{FULL}/03_isaaclab_franka_lift/eval_seed1000_n50.trace.json", "franka_lift/rollout_seed1000.trace.json"),
    (f"{FULL}/03_isaaclab_franka_lift/eval_seed1000_n50.mp4.filmstrip.jpg", "franka_lift/rollout_seed1000.filmstrip.jpg"),
    (f"{FULL}/04_eureka_loop/rescore_winner_seed1000_n50.trace.json", "eureka/rollout_winner_seed1000.trace.json"),
    (f"{FULL}/04_eureka_loop/rescore_winner_seed1000_n50.mp4.filmstrip.jpg", "eureka/rollout_winner_seed1000.filmstrip.jpg"),
    ("isaaclab/z1/reach/nb05-full_seed3.trace.json", "z1/rollout_seed3.trace.json"),
    ("isaaclab/z1/reach/nb05-full_seed3.mp4.filmstrip.jpg", "z1/rollout_seed3.filmstrip.jpg"),
]

if __name__ == "__main__":
    sys.exit(main())
