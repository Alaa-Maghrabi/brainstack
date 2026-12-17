#!/usr/bin/env python3
"""Eureka harness on Isaac Lab (PLAN.md 4.4, S0 W2) — host-side orchestrator, stdlib only.

    python3 eureka/harness.py gen    --run NAME --round R      # LLM writes 8 rewards (no GPU job)
    python3 eureka/harness.py train  --run NAME --round R      # proxy PPO per candidate (GPU job)
    python3 eureka/harness.py select --run NAME                # best reward over the rounds (val only)
    python3 eureka/harness.py full   --run NAME                # winner at the stock env-step budget + eval
    python3 eureka/harness.py stock  --run NAME [--mode full|proxy]  # stock reward, SAME trainer + PPO cfg
    python3 eureka/harness.py report --run NAME [--log]        # report.{json,md}; --log -> MLflow
    python3 eureka/harness.py status --run NAME
    python3 eureka/harness.py ledger [--primitive lift]

Loop (8 candidates x 3 rounds): gen r1 -> train r1 -> gen r2 (reflection on r1's best plus
a table of ALL r1 candidates) -> train r2 -> gen r3 -> train r3 -> select -> full [-> stock,
the stock reward through the same trainer + PPO config] -> report. Generation and PPO are separate
steps, never resident together (D2): ``train``/``full`` refuse while the local LLM on
:8402 answers, ``gen`` refuses while an Isaac Lab container runs. Run ``train`` and
``full`` through ``robolab-job start <name> --gpu`` (which also stops the local LLM).

State (on the NAS, ``$EUREKA_ROOT``, default /mnt/nas/checkpoints/brainstack/eureka):
    reward_cache/<k[:2]>/<k>.json   every LLM reply + prompt + model + params + sha256 (eureka/cache.py)
    ledger/gpu_hours.jsonl          GPU-hours per primitive, all runs (eureka/accounting.py)
    runs/<run>/run.json             pinned LLM, parameters, git commit
    runs/<run>/round_<r>/prompt.json, cand_<i>/{reward.py,response.txt,candidate.json,result.json},
                         round.json
    runs/<run>/{winner,full,report}.json, report.md, budget_stop.json
    ppo/<run>/...                   rsl_rl logs + checkpoints (written by the container)

Exit codes: 0 ok · 1 a step failed · 2 usage / precondition · 4 GPU-hour or spending cap hit
(report written, PLAN.md 12.2).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from eureka import accounting, llm, prompts, reward_code  # noqa: E402
from eureka.cache import RewardCache, sha256_text  # noqa: E402

NAS_CHECKPOINTS = os.environ.get("NAS_CHECKPOINTS", "/mnt/nas/checkpoints/brainstack")
EUREKA_ROOT = os.environ.get("EUREKA_ROOT", f"{NAS_CHECKPOINTS}/eureka")
IMAGE = os.environ.get("ISAACLAB_IMAGE", "brainstack-isaaclab:latest")
EXPERIMENT = "synergy/w2/eureka-{primitive}"
CONTAINER = "brainstack-eureka-train"

# The stock-reward arm (isaaclab/README.md, t_f9cbc7ce): the Eureka winner's full run
# must match its env-step budget, and is evaluated with the same protocol and seed.
STOCK = {"env_steps": 147_456_000, "num_envs": 4096, "num_steps_per_env": 24, "iterations": 1500,
         "seed": 42, "eval_seed": 1000, "eval_episodes": 50, "successes": 49,
         "success_rate": 0.98, "wilson95": [0.895, 0.996], "gpu_hours": 0.70,
         "mlflow": "synergy/w1/franka-lift-stock / stock-ppo-seed42-t_f9cbc7ce",
         # rsl_rl default; the Eureka arms use "log" since t_3343dfcc (D13), so this row is NOT like
         # for like with them: re-run the stock arm with `harness.py stock --run X --mode full`.
         "ppo_std_type": "scalar"}
VAL_SEED = 1_000_000          # synergy/splits.py seed_for("val", 0): fitness is val ONLY
VAL_BLOCK = (1_000_000, 2_000_000)

DEFAULTS = {
    "samples": 8, "rounds": 3,                       # PLAN.md 4.4
    "temperature": 1.0, "max_tokens": 8192, "sample_seed": 0,
    "enable_thinking": False,                        # local thinking models: off (t_b3e588cb round 1)
    "proxy_iterations": 750,                         # ~11 min of PPO + Kit boot + val => 15-30 min
    "num_envs": 4096, "seed": 42, "val_seed": VAL_SEED,
    "proxy_timeout_s": 45 * 60, "full_timeout_s": 3 * 3600, "eval_timeout_s": 1800,
    "proxy_estimate_h": 0.40, "full_estimate_h": 0.80, "eval_estimate_h": 0.02, "gen_estimate_h": 0.05,
    "cap_gpu_hours": accounting.CAP_GPU_HOURS,
    "stats_points": 10,
}


class Precondition(RuntimeError):
    pass


def _caches() -> list[str]:
    return [f"brainstack-isaaclab-{v}" for v in (
        "cache:/isaac-sim/.cache", "compute-cache:/isaac-sim/.nv/ComputeCache",
        "logs:/isaac-sim/.nvidia-omniverse/logs", "config:/isaac-sim/.nvidia-omniverse/config",
        "data:/isaac-sim/.local/share/ov/data", "pkg:/isaac-sim/.local/share/ov/pkg",
        "hub:/var/cache/hub", "kitcache:/isaac-sim/kit/cache")]


def run_process(argv: list[str], timeout: float, log_path: Path) -> tuple[int, str]:
    """Run argv, tee to log_path and stdout; rc 124 on timeout (the container is removed)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    with open(log_path, "w") as log:
        # coreutils timeout bounds a container that hangs without printing (rc 124).
        proc = subprocess.Popen(["timeout", str(int(timeout)), *argv], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
            lines.append(line)
        rc = proc.wait()
    if rc == 124 and argv[:2] == ["docker", "run"]:
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    return rc, "".join(lines)


def ppo_running() -> bool:
    try:
        r = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True)
    except OSError:          # no docker here: nothing can be holding the GPU through it
        return False
    return any(n.startswith(("brainstack-eureka-", "brainstack-isaaclab-", "brainstack-synergy-"))
               for n in r.stdout.split())


def llm_resident() -> bool:
    return llm.probe_local(llm.LOCAL_BASE_URL) is not None


def git_commit() -> str:
    try:
        c = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=12", "HEAD"],
                           capture_output=True, text=True).stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "eureka", "isaaclab"],
                               capture_output=True, text=True).stdout.strip()
        return c + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


# A PPO run that dies of numerical divergence (not of the reward code raising): rsl_rl's
# scalar std went below 0 (lift-r1c, 7/16 candidates), or NaN reached the env/policy outputs
# (rsl_rl check_for_nan, torch's Normal on a NaN loc/scale).
DIVERGENCE_PATTERNS = (
    re.compile(r"normal expects all elements of std >= 0"),
    re.compile(r"returned by the environment contains? NaN values"),
    re.compile(r"Expected parameter (loc|scale) .* found invalid values"),
)
ITERATION_LINE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")


def divergence_iteration(out: str) -> int | None:
    """The PPO iteration a diverged run died in (0-based, rsl_rl's numbering), else None.

    rsl_rl logs "Learning iteration k/N" after iteration k completed, so the run died in the
    iteration after the last logged one (0 if none was logged)."""
    fails = re.findall(r"^EUREKA_TRAIN_FAIL: (.*)$", out, re.M)
    text = fails[-1] if fails else out[-20000:]
    if not any(p.search(text) for p in DIVERGENCE_PATTERNS):
        return None
    done = [int(m.group(1)) for m in ITERATION_LINE.finditer(out)]
    return done[-1] + 1 if done else 0


def parse_train_output(rc: int, out: str) -> dict:
    res = None
    for line in out.splitlines():
        if line.startswith("EUREKA_TRAIN_RESULT: "):
            res = json.loads(line[len("EUREKA_TRAIN_RESULT: "):])
    if rc == 0 and res is not None and re.search(r"^EUREKA_TRAIN_OK", out, re.M):
        return res
    fails = re.findall(r"^EUREKA_TRAIN_FAIL: (.*)$", out, re.M)
    it = divergence_iteration(out)
    if it is not None:
        detail = fails[-1] if fails else " / ".join(out.strip().splitlines()[-5:])
        return {"ok": False, "status": "diverged", "error": f"diverged at iteration {it}",
                "diverged_at_iteration": it, "detail": detail[:2000]}
    if fails:
        return {"ok": False, "error": fails[-1]}
    if rc == 124:
        return {"ok": False, "error": "timed out (proxy wall-clock cap)"}
    tail = " / ".join(out.strip().splitlines()[-5:])
    return {"ok": False, "error": f"exit {rc}, no EUREKA_TRAIN_OK marker; tail: {tail}"}


def candidate_status(cand: dict, res: dict | None) -> str:
    """ok | diverged | code error | timed out | failed | untrained — the reflection table's status."""
    if not cand.get("valid", True):
        return "code error"
    if res is None:
        return "untrained"
    if res.get("ok"):
        return "ok"
    err = res.get("error") or ""
    if res.get("status") == "diverged" or err.startswith("diverged at iteration"):
        return "diverged"
    if err.startswith(("runtime:", "invalid:", "static check:")):
        return "code error"
    if err.startswith("timed out"):
        return "timed out"
    return "failed"


def rank_key(res: dict, index: int, primitive: str = "lift"):
    """Higher is better: val success rate, then the primitive's own val error (lower wins:
    lift's median height error, transport's median distance to the target, tilt's median
    angle error — ``prompts.PRIMITIVES[p]["val_error"]``), then the lower index."""
    v = res["val"]
    err = v.get(prompts.PRIMITIVES[primitive]["val_error"], 1e9)
    return (v["success_rate"], -(1e9 if err is None else err), -index)


# Val-summary keys a round-table row carries, per scorer family (prompts.format_round_table).
ROW_KEYS = {
    "lift": ("successes", "episodes", "success_rate", "ever_at_height", "height_err_median",
             "early_done", "ever_near", "ever_held"),
    "held": ("successes", "episodes", "success_rate", "ever_success", "error_median", "error_unit",
             "early_done", "held_final"),
    "contact": ("successes", "episodes", "success_rate", "ever_success", "error_median", "error_unit",
                "early_done", "held_final"),
}
# What a held-object env's own reward is (isaaclab/primitive_lab.REWARD_TAG, DECISIONS.md D19):
# a reference and backup teacher, never Eureka or H3 evidence.
HANDWRITTEN = "handwritten"
# D40: runs on the lab server use a different model from the lift runs, say so in every report.
LAB_MODEL_NOTE = ("- Note (D40): the lift Eureka runs (lift-r1c, lift-r2) used the old local model "
                  "Qwen3.8-27B on the 5090; this run uses the lab server's model, so the LLM differs "
                  "across primitives.")


class Harness:
    def __init__(self, run: str, root: str | os.PathLike = EUREKA_ROOT, primitive: str | None = None,
                 client_factory=None, runner=run_process, probes=None, clock=time.time,
                 nas_checkpoints: str = NAS_CHECKPOINTS, image: str = IMAGE, repo: Path = REPO,
                 env=None):
        """``primitive`` None = the run's own (run.json) when the run exists, else lift."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", run):
            raise Precondition(f"--run must be [A-Za-z0-9_.-]+, got {run!r}")
        if primitive is not None and primitive not in prompts.PRIMITIVES:
            raise Precondition(f"unknown primitive {primitive!r} (have {sorted(prompts.PRIMITIVES)})")
        self.root = Path(root).absolute()      # passed to docker -v: a relative path would be a volume name
        self.run_dir = self.root / "runs" / run
        # A run belongs to ONE primitive for good: its task, prompts, val metric and GPU-hour
        # ledger. A later step can therefore never train or book under another primitive.
        rj_path = self.run_dir / "run.json"
        if rj_path.exists():
            pinned = json.loads(rj_path.read_text()).get("primitive", "lift")
            if primitive is not None and primitive != pinned:
                raise Precondition(f"run {run} is a {pinned} run, not {primitive}: one run = one primitive "
                                   "(its GPU-hours are booked under it); use another --run name")
            primitive = pinned
        self.run, self.primitive = run, primitive or "lift"
        self.family = prompts.family(self.primitive)
        self.synergy = prompts.synergy(self.primitive)   # held or contact: primitive_eval scores it
        self.cache = RewardCache(self.root / "reward_cache")
        self.ledger = accounting.Ledger(self.root / "ledger" / "gpu_hours.jsonl", clock=clock)
        self.client_factory = client_factory or (lambda cfg: llm.Client(cfg))
        self.runner = runner
        self.probes = probes or {"ppo_running": ppo_running, "llm_resident": llm_resident}
        self.nas_checkpoints = Path(nas_checkpoints)
        self.image = image
        self.repo = Path(repo)
        self.env = os.environ if env is None else env

    # ------------------------------------------------------------------ helpers
    def _write(self, path: Path, obj) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n" if not isinstance(obj, str) else obj)
        os.replace(tmp, path)

    def _read(self, path: Path):
        return json.loads(path.read_text())

    def run_json(self) -> dict:
        p = self.run_dir / "run.json"
        if not p.exists():
            raise Precondition(f"{p} missing: start the run with `gen --run {self.run} --round 1`")
        return self._read(p)

    def round_dir(self, r: int) -> Path:
        return self.run_dir / f"round_{r}"

    def to_container(self, host: Path) -> str:
        return "/eureka/" + str(Path(host).resolve().relative_to(self.root.resolve()))

    def from_container(self, path: str) -> Path:
        if not path.startswith("/eureka/"):
            raise ValueError(f"not a /eureka path: {path}")
        return self.root / path[len("/eureka/"):]

    def to_checkpoints(self, host: Path) -> str:
        try:
            rel = Path(host).resolve().relative_to(self.nas_checkpoints.resolve())
        except ValueError:
            raise Precondition(f"{host} is not under NAS_CHECKPOINTS={self.nas_checkpoints}; "
                               "make isaaclab.eval can only read /checkpoints paths") from None
        return f"/checkpoints/{rel}"

    def _ensure_run(self, cfg: llm.LLMConfig, overrides: dict) -> dict:
        p = self.run_dir / "run.json"
        if p.exists():
            rj = self._read(p)
            for k in ("provider", "model"):
                if rj["llm"][k] != getattr(cfg, k):
                    raise Precondition(
                        f"run {self.run} is pinned to {rj['llm']['provider']}:{rj['llm']['model']}, "
                        f"not {cfg.provider}:{cfg.model}; a different LLM is a new --run (D2 re-run)")
            if cfg.provider == "lab":
                # The lab server can swap weights (another quantisation) under the same model id.
                pinned = (rj["llm"].get("model_info") or {}).get("model_path")
                now_file = (cfg.model_info or {}).get("model_path")
                if pinned != now_file:
                    raise Precondition(f"run {self.run} is pinned to model file {pinned!r}, the lab server "
                                       f"now serves {now_file!r}; a different model file is a new --run (D40)")
            for k, v in overrides.items():
                if v is not None and rj["params"].get(k) != v:
                    raise Precondition(f"run {self.run} was created with {k}={rj['params'].get(k)}; "
                                       f"parameters are fixed for a run")
            return rj
        params = dict(DEFAULTS)
        params.update({k: v for k, v in overrides.items() if v is not None})
        if not VAL_BLOCK[0] <= params["val_seed"] < VAL_BLOCK[1]:
            raise Precondition(f"val_seed {params['val_seed']} is not in the val block {VAL_BLOCK}")
        rj = {"run": self.run, "primitive": self.primitive, "task": prompts.PRIMITIVES[self.primitive]["task"],
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "git_commit": git_commit(), "prereg": "none", "split": "val",
              "llm": cfg.public(), "params": params,
              # the historical stock row is the lift task's; a held-object primitive has none
              "stock_arm": STOCK if self.family == "lift" else None}
        self._write(p, rj)
        return rj

    def _llm_fields(self) -> dict:
        """The run's LLM (model id, weights file, server) on every ledger entry of the run (D40)."""
        p = self.run_dir / "run.json"
        if not p.exists():
            return {}
        L = self._read(p).get("llm") or {}
        return {"llm_provider": L.get("provider"), "llm_model": L.get("model"),
                "llm_model_file": (L.get("model_info") or {}).get("model_path"),
                "llm_server": L.get("base_url") or None}

    def _candidates(self, r: int) -> list[tuple[int, Path, dict]]:
        out = []
        for d in sorted(self.round_dir(r).glob("cand_*"), key=lambda p: int(p.name.split("_")[1])):
            cj = d / "candidate.json"
            if cj.exists():
                out.append((int(d.name.split("_")[1]), d, self._read(cj)))
        return out

    def round_complete(self, r: int) -> bool:
        return (self.round_dir(r) / "round.json").exists()

    # ------------------------------------------------------------------ gen
    def gen(self, r: int, llm_cfg: llm.LLMConfig, overrides: dict | None = None) -> dict:
        rj = self._ensure_run(llm_cfg, overrides or {})
        P = rj["params"]
        if not 1 <= r <= P["rounds"]:
            raise Precondition(f"round {r} outside 1..{P['rounds']}")
        if self.probes["ppo_running"]():
            raise Precondition("an Isaac Lab container is running: generation and PPO never share the GPU (D2)")
        if r > 1 and not self.round_complete(r - 1):
            raise Precondition(f"round {r - 1} has not been trained yet (train --round {r - 1})")
        if r == 1:
            messages = prompts.initial_messages(self.primitive)
        else:
            best = self._read(self.round_dir(r - 1) / "round.json")
            src = best["best"] if best.get("best") is not None else best["feedback_from"]
            d = self.round_dir(r - 1) / f"cand_{src}"
            # held-object primitives: the feedback is the candidate's own val result; the env's
            # hand-written reference reward and its runs never reach a prompt (D19)
            messages = prompts.reflection_messages(self.primitive, (d / "response.txt").read_text(),
                                                   self._read(d / "result.json"),
                                                   round_table=self.round_table(r - 1))
        llm.check_outbound(messages)        # rule 7 / rule 4, also for cache hits
        rd = self.round_dir(r)
        self._write(rd / "prompt.json", messages)
        client = None
        hits = misses = 0
        failed = []
        for i in range(P["samples"]):
            cd = rd / f"cand_{i}"
            if (cd / "candidate.json").exists():
                continue
            params = {"temperature": P["temperature"], "max_tokens": P["max_tokens"],
                      "sample": i, "seed": P["sample_seed"] + i}
            if llm_cfg.provider in llm.LAB_SERVED:
                # Part of the request, hence of the cache key (a thinking-on reply is a different sample).
                params["enable_thinking"] = bool(P.get("enable_thinking", False))
            if llm_cfg.provider == "lab":
                # Cache key only (not sent): the served weights file, so a re-quantised model
                # under the same id never hits this model's cached rewards (D40).
                params["model_file"] = (llm_cfg.model_info or {}).get("model_path") or ""
            if self.primitive != "lift":
                # The primitive is part of the cache key itself, not only of the prompt text. Lift
                # keeps its historical keys (no entry), so its cached rewards still hit. The
                # clients send only the sampling fields they know; this one stays home.
                params["primitive"] = self.primitive

            def generate(i=i, params=params):
                nonlocal client
                client = client or self.client_factory(llm_cfg)
                local = llm_cfg.provider == "local"
                if local:
                    accounting.check_budget(self.ledger, self.primitive, P["gen_estimate_h"],
                                            P["cap_gpu_hours"], what=f"generation r{r} c{i}")
                accounting.check_spend(self.ledger, llm_cfg.spend_cap_usd)
                with self.ledger.unit(self.primitive, self.run, "gen", f"r{r}_c{i}", gpu=local,
                                      note=llm_cfg.llm_tag, extra=self._llm_fields()) as info:
                    cost = client.cost_usd if hasattr(client, "cost_usd") else (lambda usage: 0.0)
                    try:
                        out = client.chat(messages, params)
                    except llm.LLMBadReply as exc:      # the tokens were still spent
                        info["usd"] = cost(exc.info.get("usage") or {})
                        info["note"] = f"{llm_cfg.llm_tag} BAD REPLY: {exc}"
                        raise
                    info["usd"] = cost(out.get("usage") or {})
                return out

            try:
                rec, hit = self.cache.get_or_generate(
                    llm_cfg.provider, llm_cfg.model, messages, params, generate, reward_code.extract,
                    extra={"llm_tag": llm_cfg.llm_tag, "primitive": self.primitive, "first_run": self.run,
                           "round": r})
            except accounting.BudgetExceeded as exc:
                self._budget_stop(exc, f"gen round {r} candidate {i}")
                raise
            except llm.LLMBadReply as exc:
                # Not cached and no candidate.json: a re-run of gen retries exactly this sample.
                cd.mkdir(parents=True, exist_ok=True)
                with open(cd / "failed_calls.jsonl", "a") as f:
                    f.write(json.dumps({"at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                        "error": str(exc), **exc.info, "params": params}, sort_keys=True) + "\n")
                print(f"eureka: round {r} candidate {i}: {exc} — not cached, re-run gen to retry", file=sys.stderr)
                failed.append(i)
                continue
            hits += hit
            misses += not hit
            code = rec["reward_code"]
            errors = reward_code.validate(code) if code else ["no compute_reward function in the reply"]
            cd.mkdir(parents=True, exist_ok=True)
            (cd / "response.txt").write_text(rec["response_text"])
            if code:
                (cd / "reward.py").write_text(code)
            self._write(cd / "candidate.json", {
                "round": r, "index": i, "cache_key": rec["key"], "cache_hit": hit,
                "response_sha256": rec["response_sha256"], "reward_sha256": rec["reward_sha256"],
                "valid": not errors, "errors": errors, "model": rec["model"], "params": params})
        summary = {"round": r, "cache_hits": hits, "cache_misses": misses,
                   "candidates": len(self._candidates(r)),
                   "valid": sum(c["valid"] for _, _, c in self._candidates(r)),
                   "failed_calls": failed}
        self._write(rd / "generation.json", summary)
        return summary

    def round_table(self, r: int) -> list[dict]:
        """One row per candidate of round r (all of them, not only the best) for the reflection."""
        rows = []
        for i, d, c in self._candidates(r):
            rp = d / "result.json"
            res = self._read(rp) if rp.exists() else None
            row = {"index": i, "reward_sha256": c.get("reward_sha256"), "status": candidate_status(c, res)}
            if row["status"] == "diverged":
                row["diverged_at_iteration"] = res.get("diverged_at_iteration")
            if res and res.get("ok"):
                v = res["val"]
                row.update({k: v.get(k) for k in ROW_KEYS[self.family]})
            rows.append(row)
        return rows

    def missing_candidates(self, r: int) -> list[int]:
        P = self.run_json()["params"]
        have = {i for i, _, _ in self._candidates(r)}
        return [i for i in range(P["samples"]) if i not in have]

    # ------------------------------------------------------------------ train
    def train_argv(self, reward_host: Path | None, sha: str | None, mode: str, iterations: int, num_envs: int,
                   seed: int, val_seed: int, log_dir: str, stats_points: int) -> list[str]:
        """reward_host None = the stock arm (--stock-reward): same trainer, same agent config."""
        args = ["docker", "run", "--rm", "--platform", "linux/amd64", "--gpus", "all",
                "--shm-size", "16g", "--name", CONTAINER,
                "-e", "ACCEPT_EULA=Y", "-e", "PRIVACY_CONSENT=Y", "-e", "OMNI_KIT_ACCEPT_EULA=YES",
                "-v", f"{self.repo}/eureka:/opt/brainstack-tree/eureka:ro",
                "-v", f"{self.repo}/isaaclab:/opt/brainstack-tree/isaaclab:ro",
                "-v", f"{self.root}:/eureka"]
        if self.synergy:
            # isaaclab/primitive_*.py import synergy/ (post-condition constants, splits) and,
            # through z1_mdp, isaac/ — the mounts scripts/primitive.sh uses.
            args += ["-v", f"{self.repo}/synergy:/opt/brainstack-tree/synergy:ro",
                     "-v", f"{self.repo}/isaac:/opt/brainstack-tree/isaac:ro"]
        for c in _caches():
            args += ["-v", c]
        args += [self.image, "/opt/brainstack-tree/eureka/isaac_reward_train.py", "--headless",
                 "--task", prompts.PRIMITIVES[self.primitive]["task"]]
        args += (["--stock-reward"] if reward_host is None else
                 ["--reward-file", self.to_container(reward_host), "--expect-sha256", sha])
        args += ["--mode", mode, "--num_envs", str(num_envs), "--max_iterations", str(iterations),
                 "--seed", str(seed), "--val-seed", str(val_seed), "--log-dir", log_dir,
                 "--stats-points", str(stats_points)]
        return args

    def _proxy_estimate(self, P: dict) -> float:
        done = [e["gpu_s"] for e in self.ledger.entries(self.primitive) if e["phase"] == "proxy"]
        return max(P["proxy_estimate_h"], (sum(done) / len(done) / 3600.0) if done else 0.0)

    def _budget_stop(self, exc: accounting.BudgetExceeded, where: str) -> None:
        self._write(self.run_dir / "budget_stop.json",
                    {"where": where, "message": str(exc), "report": exc.report,
                     "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        try:
            self.report()
        except Exception as rep_exc:  # noqa: BLE001 — the stop itself must still surface
            print(f"eureka: report after the budget stop failed: {rep_exc}", file=sys.stderr)

    def train(self, r: int, only: int | None = None, dry_run: bool = False) -> dict:
        rj = self.run_json()
        P = rj["params"]
        cands = self._candidates(r)
        if not cands:
            raise Precondition(f"round {r} has no candidates (gen --round {r} first)")
        missing = self.missing_candidates(r)
        if missing:
            raise Precondition(f"round {r} is missing candidates {missing} (failed LLM calls, see "
                               f"cand_*/failed_calls.jsonl): re-run gen --round {r} first")
        if not dry_run and self.probes["llm_resident"]():
            raise Precondition("the local LLM on :8402 is resident: PPO never shares the GPU with "
                               "generation (D2) — run train through `robolab-job start ... --gpu`")
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        for i, d, c in cands:
            if only is not None and i != only:
                continue
            if (d / "result.json").exists():
                continue
            if not c["valid"]:
                self._write(d / "result.json", {"ok": False, "error": "static check: " + "; ".join(c["errors"]),
                                                "gpu_s": 0.0})
                continue
            argv = self.train_argv(d / "reward.py", c["reward_sha256"], "proxy", P["proxy_iterations"],
                                   P["num_envs"], P["seed"], P["val_seed"],
                                   f"/eureka/ppo/{self.run}/r{r}_c{i}_{stamp}", P["stats_points"])
            if dry_run:
                print("dry run: " + " ".join(argv))
                continue
            try:
                accounting.check_budget(self.ledger, self.primitive, self._proxy_estimate(P),
                                        P["cap_gpu_hours"], what=f"proxy PPO r{r} c{i}")
            except accounting.BudgetExceeded as exc:
                self._budget_stop(exc, f"train round {r} candidate {i}")
                raise
            t0 = time.time()
            with self.ledger.unit(self.primitive, self.run, "proxy", f"r{r}_c{i}", note=c["reward_sha256"],
                              extra=self._llm_fields()):
                rc, out = self.runner(argv, P["proxy_timeout_s"], self.repo / "logs" / "eureka" / self.run / f"r{r}_c{i}.log")
            res = parse_train_output(rc, out)
            res["wall_s"] = round(time.time() - t0, 1)
            self._write(d / "result.json", res)
        if dry_run:
            return {}
        return self._summarize_round(r)

    def _summarize_round(self, r: int) -> dict:
        rows, ok = [], []
        for i, d, c in self._candidates(r):
            rp = d / "result.json"
            res = self._read(rp) if rp.exists() else None
            row = {"index": i, "reward_sha256": c["reward_sha256"], "cache_key": c["cache_key"],
                   "valid": c["valid"], "trained": res is not None,
                   "ok": bool(res and res.get("ok")), "error": (res or {}).get("error"),
                   "status": candidate_status(c, res)}
            if res and res.get("ok"):
                v = res["val"]
                row.update({"val_success_rate": v["success_rate"], "val_successes": v["successes"],
                            "val_episodes": v["episodes"], "val_wilson95": v["wilson95"],
                            "val_height_err_median": v.get("height_err_median"),
                            "val_ever_near": v.get("ever_near"), "val_ever_held": v.get("ever_held"),
                            "ppo_std_type": (res.get("ppo") or {}).get("std_type")})
                if self.synergy:
                    row.update({"val_error_median": v.get("error_median"), "val_error_unit": v.get("error_unit"),
                                "val_held_final": v.get("held_final"), "val_ever_success": v.get("ever_success"),
                                "val_early_done": v.get("early_done")})
                ok.append((rank_key(res, i, self.primitive), i))
            rows.append(row)
        if any(not row["trained"] for row in rows):
            return {"round": r, "complete": False, "candidates": rows}
        best = max(ok)[1] if ok else None
        # Eureka feeds an execution error back when no candidate ran.
        feedback_from = best if best is not None else next((row["index"] for row in rows if row["error"]), None)
        summary = {"round": r, "complete": True, "best": best, "feedback_from": feedback_from,
                   "candidates": rows}
        self._write(self.round_dir(r) / "round.json", summary)
        return summary

    # ------------------------------------------------------------------ select + full
    def rounds_used(self) -> list[int]:
        P = self.run_json()["params"]
        return [r for r in range(1, P["rounds"] + 1) if self.round_complete(r)]

    def select(self) -> dict:
        best = None
        for r in self.rounds_used():
            for i, d, c in self._candidates(r):
                rp = d / "result.json"
                res = self._read(rp) if rp.exists() else {}
                if res.get("ok"):
                    k = (rank_key(res, i, self.primitive), -r)
                    if best is None or k > best[0]:
                        best = (k, r, i, c, res)
        if best is None:
            raise Precondition("no candidate trained successfully: nothing to select")
        _, r, i, c, res = best
        w = {"round": r, "index": i, "reward_sha256": c["reward_sha256"], "cache_key": c["cache_key"],
             "val": res["val"],
             "selected_by": "max val success_rate, then min "
                            + prompts.PRIMITIVES[self.primitive]["val_error_label"],
             "rounds_used": self.rounds_used()}
        self._write(self.run_dir / "winner.json", w)
        return w

    def full(self, dry_run: bool = False) -> dict:
        rj = self.run_json()
        P = rj["params"]
        wp = self.run_dir / "winner.json"
        if not wp.exists():
            raise Precondition("no winner.json: run `select` first")
        w = self._read(wp)
        env_steps = STOCK["num_envs"] * STOCK["num_steps_per_env"] * STOCK["iterations"]
        if env_steps != STOCK["env_steps"]:
            raise Precondition(f"full-run budget {env_steps} != stock {STOCK['env_steps']}")
        reward = self.round_dir(w["round"]) / f"cand_{w['index']}" / "reward.py"
        if sha256_text(reward.read_text()) != w["reward_sha256"]:
            raise Precondition(f"{reward} no longer matches the winner's sha256")
        return self._full_arm(P, reward, w["reward_sha256"], "full", {"winner": w}, dry_run)

    def stock(self, mode: str = "full", dry_run: bool = False) -> dict:
        """The stock-reward arm through the SAME trainer and agent config as the candidates
        (isaac_reward_train.py --stock-reward; DECISIONS.md D13), so the H3 equal-env-steps
        comparison is like for like. proxy = the candidates' proxy budget + val fitness
        (control, stock_proxy.json); full = the stock env-step budget + the stock eval
        protocol, exactly as ``full`` does for the winner (stock_full.json).

        For a held-object primitive (transport, tilt) the env's own reward is the hand-written
        reference: the arm is recorded as ``handwritten-reference`` with
        ``reward_tag: handwritten`` — a reference and backup teacher, never Eureka or H3
        evidence (DECISIONS.md D19)."""
        P = self.run_json()["params"]
        head = self._reference_head()
        if mode == "full":
            return self._full_arm(P, None, None, "stock_full", head, dry_run)
        if mode != "proxy":
            raise Precondition(f"stock --mode must be proxy or full, not {mode!r}")
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        argv = self.train_argv(None, None, "proxy", P["proxy_iterations"], P["num_envs"], P["seed"],
                               P["val_seed"], f"/eureka/ppo/{self.run}/stock_proxy_{stamp}", P["stats_points"])
        if dry_run:
            print("dry run: " + " ".join(argv))
            return {"argv": argv}
        self._gpu_preflight(P, self._proxy_estimate(P), "stock-reward proxy PPO", "stock proxy")
        with self.ledger.unit(self.primitive, self.run, "proxy", "stock_proxy", note=self._reference_note(),
                              extra=self._llm_fields()):
            rc, out = self.runner(argv, P["proxy_timeout_s"],
                                  self.repo / "logs" / "eureka" / self.run / "stock_proxy.log")
        result = {**head, "train": parse_train_output(rc, out)}
        self._write(self.run_dir / "stock_proxy.json", result)
        if not result["train"].get("ok"):
            raise RuntimeError(f"stock proxy run failed: {result['train'].get('error')}")
        return result

    def _reference_head(self) -> dict:
        if self.synergy:
            return {"arm": "handwritten-reference", "reward_tag": HANDWRITTEN,
                    "evidence": "reference and backup teacher only, never Eureka or H3 evidence (D19)"}
        return {"arm": "stock-reward"}

    def _reference_note(self) -> str:
        return HANDWRITTEN if self.synergy else "stock"

    def eval_protocol(self, P: dict) -> dict:
        """How a full run's checkpoint is scored. lift: the stock arm's protocol
        (scripts/isaaclab.sh eval, seed 1000 x 50). Held-object primitives: the val protocol
        of isaaclab/primitive_eval.py through scripts/primitive.sh eval, in a fresh env
        (val seed, one episode per env) — never a test split."""
        if self.synergy:
            return {"script": "primitive.sh", "seed": P["val_seed"], "episodes": P["num_envs"],
                    "marker": "PRIMITIVE_EVAL_SUMMARY: ", "split": "val"}
        return {"script": "isaaclab.sh", "seed": STOCK["eval_seed"], "episodes": STOCK["eval_episodes"],
                "marker": "ISAACLAB_EVAL_SUMMARY: ", "split": "stock protocol"}

    def _gpu_preflight(self, P: dict, estimate_h: float, what: str, where: str) -> None:
        if self.probes["llm_resident"]():
            raise Precondition(f"the local LLM on :8402 is resident: run {where} through `robolab-job ... --gpu` (D2)")
        try:
            accounting.check_budget(self.ledger, self.primitive, estimate_h, P["cap_gpu_hours"], what=what)
        except accounting.BudgetExceeded as exc:
            self._budget_stop(exc, where)
            raise

    def _full_arm(self, P: dict, reward: Path | None, sha: str | None, name: str, head: dict,
                  dry_run: bool) -> dict:
        """Train at the stock env-step budget, then score the checkpoint (``eval_protocol``:
        lift = ``make isaaclab.eval`` seed 1000 x 50, held-object = ``make isaaclab.prim.eval``
        on val); writes <name>.json. reward None = the env's own reward (lift: stock;
        held-object: the hand-written reference)."""
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        argv = self.train_argv(reward, sha, "full", STOCK["iterations"], STOCK["num_envs"],
                               STOCK["seed"], P["val_seed"], f"/eureka/ppo/{self.run}/{name}_{stamp}",
                               P["stats_points"])
        if dry_run:
            print("dry run: " + " ".join(argv))
            return {"argv": argv}
        self._gpu_preflight(P, P["full_estimate_h"] + P["eval_estimate_h"], f"{name} run + eval", f"{name} run")
        logs = self.repo / "logs" / "eureka" / self.run
        with self.ledger.unit(self.primitive, self.run, "full", name, note=sha or self._reference_note(),
                              extra=self._llm_fields()):
            rc, out = self.runner(argv, P["full_timeout_s"], logs / f"{name}.log")
        train = parse_train_output(rc, out)
        result = {**head, "train": train, "eval": None}
        if not train.get("ok"):
            self._write(self.run_dir / f"{name}.json", result)
            raise RuntimeError(f"{name} run failed: {train.get('error')}")
        if train["env_steps"] != STOCK["env_steps"]:
            raise RuntimeError(f"{name} run did {train['env_steps']} env steps, stock did {STOCK['env_steps']}")
        ckpt_host = self.from_container(train["checkpoint"])
        ckpt = self.to_checkpoints(ckpt_host)
        ep = self.eval_protocol(P)
        out_json = ckpt.rsplit("/", 1)[0] + f"/eval_{Path(ckpt).stem}_seed{ep['seed']}_n{ep['episodes']}.json"
        eval_argv = ["bash", str(self.repo / "scripts" / ep["script"]), "eval"]
        if self.synergy:
            eval_argv += ["--primitive", self.primitive,
                          "--reward", f"eureka:{sha[:12]}" if sha else HANDWRITTEN]
        eval_argv += ["--checkpoint", ckpt, "--episodes", str(ep["episodes"]), "--seed", str(ep["seed"]),
                      "--out", out_json]
        with self.ledger.unit(self.primitive, self.run, "eval", f"{name}_eval", note=ckpt,
                              extra=self._llm_fields()):
            rc, out = self.runner(eval_argv, P["eval_timeout_s"], logs / f"{name}_eval.log")
        summ = None
        for line in out.splitlines():
            if line.startswith(ep["marker"]):
                summ = json.loads(line[len(ep["marker"]):])
        if summ is not None:
            summ.pop("per_episode", None)
        result["eval"] = summ
        result["eval_ok"] = rc == 0 and summ is not None
        self._write(self.run_dir / f"{name}.json", result)
        if not result["eval_ok"]:
            raise RuntimeError(f"eval of {ckpt} failed (exit {rc}); see {logs / f'{name}_eval.log'}")
        return result

    # ------------------------------------------------------------------ report
    def report(self) -> dict:
        rj = self.run_json()
        P = rj["params"]
        rounds = []
        for r in range(1, P["rounds"] + 1):
            rp = self.round_dir(r) / "round.json"
            if rp.exists():
                rounds.append(self._read(rp))
            elif self._candidates(r):
                rounds.append(self._summarize_round(r))
        wp, fp = self.run_dir / "winner.json", self.run_dir / "full.json"
        winner = self._read(wp) if wp.exists() else None
        full = self._read(fp) if fp.exists() else None
        stock_run = {m: self._read(self.run_dir / f"stock_{m}.json") for m in ("proxy", "full")
                     if (self.run_dir / f"stock_{m}.json").exists()}
        lift = self.family == "lift"
        eureka_std = ((full or {}).get("train") or {}).get("ppo", {}).get("std_type")
        # no run-own reference arm yet: lift falls back to the historical stock row, a
        # held-object primitive has nothing to compare with
        stock_std = ((stock_run.get("full") or {}).get("train") or {}).get("ppo", {}).get("std_type") \
            if stock_run.get("full", {}).get("eval_ok") else (STOCK["ppo_std_type"] if lift else None)
        rep = {
            "run": self.run, "primitive": self.primitive, "task": rj["task"],
            "experiment": EXPERIMENT.format(primitive=self.primitive),
            "git_commit_at_start": rj["git_commit"], "git_commit_now": git_commit(),
            "prereg": rj["prereg"], "fitness_split": "val", "val_seed": P["val_seed"],
            "llm": rj["llm"], "params": P,
            "rounds_used": len(self.rounds_used()), "rounds_planned": P["rounds"],
            "rounds": rounds,
            "cache": [{"round": rd["round"], "index": c["index"], "cache_key": c["cache_key"],
                       "reward_sha256": c["reward_sha256"]} for rd in rounds for c in rd["candidates"]],
            "winner": winner,
            "full": full,
            "accounting": self.ledger.report(self.primitive, P["cap_gpu_hours"], run=self.run),
            "budget_stop": self._read(self.run_dir / "budget_stop.json")
            if (self.run_dir / "budget_stop.json").exists() else None,
            "stock_arm": STOCK if lift else None,
            "eval_protocol": self.eval_protocol(P),
            "reference_reward": None if lift else HANDWRITTEN,
            "stock_arm_this_run": stock_run or None,
            "ppo_std_type": {"eureka_full": eureka_std, "stock_compared": stock_std,
                             "like_for_like": eureka_std is not None and eureka_std == stock_std},
        }
        self._write(self.run_dir / "report.json", rep)
        self._write(self.run_dir / "report.md", render_md(rep))
        return rep

    def track_argv(self, rep: dict, task_id: str | None = None) -> list[str]:
        """scripts/track.sh log ... for the run (MLflow ``synergy/w2/eureka-<primitive>``)."""
        acc = rep["accounting"]
        a = ["bash", str(self.repo / "scripts" / "track.sh"), "log",
             "--experiment", rep["experiment"], "--run-name", f"eureka-{rep['run']}", "--phase", "S0",
             "--status", "pass" if rep.get("full") and rep["full"].get("eval_ok") else "partial",
             "--tag", "split=val", "--tag", f"seed={rep['params']['seed']}",
             "--tag", f"val_seed={rep['val_seed']}", "--tag", f"eval_seed={(rep.get('eval_protocol') or {}).get('seed', STOCK['eval_seed'])}",
             "--tag", "prereg=none", "--tag", f"llm={rep['llm']['llm_tag']}",
             "--tag", f"model={rep['llm']['model']}",
             "--tag", f"llm_server={rep['llm'].get('base_url') or 'none'}",
             "--tag", f"llm_model_file={(rep['llm'].get('model_info') or {}).get('model_path') or 'none'}",
             "--tag", f"git_commit_at_start={rep['git_commit_at_start']}",
             "--tag", "arm=eureka-reward",
             "--param", f"task={rep['task']}", "--param", f"provider={rep['llm']['provider']}",
             "--param", f"samples={rep['params']['samples']}", "--param", f"rounds_planned={rep['rounds_planned']}",
             "--param", f"proxy_iterations={rep['params']['proxy_iterations']}",
             "--param", f"temperature={rep['params']['temperature']}",
             "--param", f"max_tokens={rep['params']['max_tokens']}",
             "--param", f"env_step_budget={STOCK['env_steps']}",
             *(["--param", f"stock_arm={STOCK['mlflow']}"] if rep.get("stock_arm") else
               ["--tag", f"primitive={rep['primitive']}", "--tag", "reward=eureka",
                "--param", f"reference_reward={rep.get('reference_reward')}"]),
             "--metric", f"rounds_used={rep['rounds_used']}",
             "--metric", f"gpu_hours={acc['gpu_hours_run']}",
             "--metric", f"gpu_hours_primitive_total={acc['gpu_hours_primitive_total']}",
             "--metric", f"llm_usd={acc['usd']}",
             "--metric", f"llm_wall_hours={acc.get('llm_wall_hours_run', 0.0)}"]
        for ph, h in acc["gpu_hours_by_phase"].items():
            a += ["--metric", f"gpu_hours_{ph}={h}"]
        if task_id:
            a += ["--tag", f"task_id={task_id}"]
        for rd in rep["rounds"]:
            best = [c for c in rd["candidates"] if c.get("ok")]
            if best:
                a += ["--metric", f"round{rd['round']}_best_val_success={max(c['val_success_rate'] for c in best)}"]
        w = rep.get("winner")
        if w:
            a += ["--param", f"winner=r{w['round']}_c{w['index']}",
                  "--param", f"winner_reward_sha256={w['reward_sha256']}",
                  "--param", f"winner_cache_key={w['cache_key']}",
                  "--metric", f"winner_val_success={w['val']['success_rate']}"]
        full = rep.get("full") or {}
        ev = full.get("eval")
        if ev:
            a += ["--metric", f"success_rate={ev['success_rate']}", "--metric", f"successes={ev['successes']}",
                  "--metric", f"episodes={ev['episodes']}", "--metric", f"wilson95_lo={ev['wilson95'][0]}",
                  "--metric", f"wilson95_hi={ev['wilson95'][1]}",
                  "--metric", f"env_steps={full['train']['env_steps']}",
                  "--param", f"checkpoint={full['train']['checkpoint']}"]
        try:
            a += ["--artifact", self.to_checkpoints(self.run_dir / "report.json")]
        except Precondition:
            pass
        return a


def render_md(rep: dict) -> str:
    acc = rep["accounting"]
    # A report written before D40 has no llm_wall_hours_run: render it as it was written
    # (server and LLM wall-time lines are D40's), so a recorded report.md stays reproducible.
    d40 = "llm_wall_hours_run" in acc
    L = [f"# Eureka run `{rep['run']}` — {rep['primitive']} ({rep['task']})", "",
         f"- LLM: `{rep['llm']['provider']}` model `{rep['llm']['model']}` (tag `llm={rep['llm']['llm_tag']}`)"
         + (f", server `{rep['llm'].get('base_url')}`" if d40 and rep['llm'].get('base_url') else ""),
         *([LAB_MODEL_NOTE] if rep['llm']['provider'] == "lab" else []),
         *([f"- LLM generation wall time (another machine, not GPU-hours here): "
            f"{acc['llm_wall_hours_run']} h"] if d40 else []),
         f"- rounds used: {rep['rounds_used']}/{rep['rounds_planned']}; fitness = val split only "
         f"(seed {rep['val_seed']}); prereg={rep['prereg']}",
         f"- GPU-hours this run: {acc['gpu_hours_run']} (by phase {acc['gpu_hours_by_phase']}); "
         f"primitive total {acc['gpu_hours_primitive_total']} / cap {acc['cap_gpu_hours']}; LLM spend {acc['usd']} USD",
         ""]
    if rep.get("budget_stop"):
        L += [f"**BUDGET STOP**: {rep['budget_stop']['message']}", ""]
    for rd in rep["rounds"]:
        L += [f"## Round {rd['round']} (best: {rd.get('best')})", "",
              "| cand | reward sha256 | status | val success | error |", "|---|---|---|---|---|"]
        for c in rd["candidates"]:
            vs = (f"{c['val_successes']}/{c['val_episodes']} = {c['val_success_rate']:.3f}"
                  if c.get("ok") else "—")
            L.append(f"| {c['index']} | `{(c['reward_sha256'] or '-')[:12]}` | {c.get('status', '')} | {vs} | "
                     f"{(c.get('error') or '')[:80]} |")
        L.append("")
    w = rep.get("winner")
    if w:
        L += [f"## Winner: round {w['round']} candidate {w['index']} (`{w['reward_sha256'][:12]}`), "
              f"val {w['val']['successes']}/{w['val']['episodes']}", ""]
    full = rep.get("full") or {}
    if not rep.get("stock_arm", STOCK):
        return "\n".join(L + _render_held_full(rep, full)) + "\n"
    if full.get("eval"):
        ev = full["eval"]
        L += [f"## Full run at {full['train']['env_steps']:,} env steps (stock arm: {STOCK['env_steps']:,})", "",
              f"- Eureka reward: {ev['successes']}/{ev['episodes']} = {ev['success_rate']:.2f}, "
              f"Wilson 95% [{ev['wilson95'][0]:.3f}, {ev['wilson95'][1]:.3f}] (eval seed {STOCK['eval_seed']})",
              f"- stock reward (std_type {STOCK['ppo_std_type']}): {STOCK['successes']}/{STOCK['eval_episodes']} = "
              f"{STOCK['success_rate']:.2f}, Wilson 95% [{STOCK['wilson95'][0]}, {STOCK['wilson95'][1]}] "
              f"({STOCK['mlflow']})",
              f"- checkpoint: `{full['train']['checkpoint']}`", ""]
    sf = (rep.get("stock_arm_this_run") or {}).get("full") or {}
    if sf.get("eval"):
        ev = sf["eval"]
        L += [f"- stock reward through the Eureka trainer (this run, std_type "
              f"{sf['train'].get('ppo', {}).get('std_type')}): {ev['successes']}/{ev['episodes']} = "
              f"{ev['success_rate']:.2f}, Wilson 95% [{ev['wilson95'][0]:.3f}, {ev['wilson95'][1]:.3f}]", ""]
    pst = rep.get("ppo_std_type") or {}
    if full.get("eval") and not pst.get("like_for_like"):
        L += [f"**NOT like for like**: Eureka arm std_type {pst.get('eureka_full')} vs stock arm "
              f"{pst.get('stock_compared')} — run `harness.py stock --run {rep['run']} --mode full`.", ""]
    return "\n".join(L) + "\n"


def _render_held_full(rep: dict, full: dict) -> list[str]:
    """The full-run section of a held-object primitive (transport, tilt): the Eureka winner
    and, apart and labelled, the hand-written reference through the same trainer."""
    ep = rep.get("eval_protocol") or {}
    how = f"{ep.get('split')} seed {ep.get('seed')}, {ep.get('episodes')} episodes, fresh env"
    L = []
    if full.get("eval"):
        ev = full["eval"]
        L += [f"## Full run at {full['train']['env_steps']:,} env steps", "",
              f"- Eureka reward: {ev['successes']}/{ev['episodes']} = {ev['success_rate']:.3f}, "
              f"Wilson 95% [{ev['wilson95'][0]:.3f}, {ev['wilson95'][1]:.3f}] ({how})",
              f"- checkpoint: `{full['train']['checkpoint']}`", ""]
    sf = (rep.get("stock_arm_this_run") or {}).get("full") or {}
    if sf.get("eval"):
        ev = sf["eval"]
        L += [f"- hand-written reference reward through the Eureka trainer (`reward={HANDWRITTEN}`, std_type "
              f"{sf['train'].get('ppo', {}).get('std_type')}; a reference and backup teacher, **not Eureka or "
              f"H3 evidence**, D19): {ev['successes']}/{ev['episodes']} = {ev['success_rate']:.3f}, "
              f"Wilson 95% [{ev['wilson95'][0]:.3f}, {ev['wilson95'][1]:.3f}] ({how})", ""]
    elif full.get("eval"):
        L += [f"No reference arm in this run: `harness.py stock --run {rep['run']} --mode full` trains the "
              f"hand-written reference (`reward={HANDWRITTEN}`) through the same trainer.", ""]
    return L


# ---------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="eureka/harness.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "train", "select", "full", "stock", "report", "status"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--primitive", default=None, choices=sorted(prompts.PRIMITIVES),
                       help="the run's primitive: set it at `gen --round 1` (default lift); later steps "
                            "read it from run.json and refuse a different one")
        p.add_argument("--root", default=EUREKA_ROOT)
        if name in ("gen", "train"):
            p.add_argument("--round", type=int, required=True)
        if name == "gen":
            for k in ("samples", "rounds", "proxy_iterations", "max_tokens", "sample_seed"):
                p.add_argument("--" + k.replace("_", "-"), dest=k, type=int, default=None)
            p.add_argument("--temperature", type=float, default=None)
            p.add_argument("--cap-gpu-hours", dest="cap_gpu_hours", type=float, default=None)
        if name == "train":
            p.add_argument("--only", type=int, default=None)
        if name in ("train", "full", "stock"):
            p.add_argument("--dry-run", action="store_true")
        if name == "stock":
            p.add_argument("--mode", choices=("proxy", "full"), default="full")
        if name == "report":
            p.add_argument("--log", action="store_true", help="log to MLflow via scripts/track.sh")
            p.add_argument("--task-id", default=os.environ.get("EUREKA_TASK_ID"))
    p = sub.add_parser("ledger")
    p.add_argument("--primitive", default="lift", choices=sorted(prompts.PRIMITIVES))
    p.add_argument("--root", default=EUREKA_ROOT)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "ledger":
            led = accounting.Ledger(Path(a.root) / "ledger" / "gpu_hours.jsonl")
            print(json.dumps(led.report(a.primitive), indent=2))
            return 0
        h = Harness(a.run, root=a.root, primitive=a.primitive)
        if a.cmd == "gen":
            overrides = {k: getattr(a, k) for k in ("samples", "rounds", "proxy_iterations", "max_tokens",
                                                    "sample_seed", "temperature", "cap_gpu_hours")}
            cfg = llm.resolve_config()
            out = h.gen(a.round, cfg, overrides)
            if out["failed_calls"]:
                print(f"eureka: FAILED: {len(out['failed_calls'])} LLM call(s) returned no usable reply "
                      f"(candidates {out['failed_calls']}; not cached): re-run gen to retry — {json.dumps(out)}",
                      file=sys.stderr)
                return 1
            if out["valid"] == 0:
                print(f"eureka: FAILED: round {a.round} has no valid reward candidate — {json.dumps(out)}",
                      file=sys.stderr)
                return 1
            print(f"EUREKA_GEN_OK: {json.dumps(out)}")
        elif a.cmd == "train":
            out = h.train(a.round, only=a.only, dry_run=a.dry_run)
            if not a.dry_run:
                print(f"EUREKA_ROUND_OK: round {a.round} best={out.get('best')} complete={out.get('complete')}")
        elif a.cmd == "select":
            w = h.select()
            print(f"EUREKA_SELECT_OK: round {w['round']} cand {w['index']} val {w['val']['success_rate']:.3f}")
        elif a.cmd == "full":
            out = h.full(dry_run=a.dry_run)
            if not a.dry_run:
                ev = out["eval"]
                print(f"EUREKA_FULL_OK: {ev['successes']}/{ev['episodes']} Wilson95 {ev['wilson95']}")
        elif a.cmd == "stock":
            out = h.stock(mode=a.mode, dry_run=a.dry_run)
            if not a.dry_run:
                v = out["eval"] if a.mode == "full" else out["train"]["val"]
                print(f"EUREKA_STOCK_OK: {a.mode} {v['successes']}/{v['episodes']} Wilson95 {v['wilson95']}")
        elif a.cmd == "report":
            rep = h.report()
            print((h.run_dir / "report.md").read_text())
            if a.log:
                rc = subprocess.run(h.track_argv(rep, a.task_id)).returncode
                if rc != 0:
                    print("eureka: MLflow logging failed (see above)", file=sys.stderr)
                    return 1
        elif a.cmd == "status":
            rj = h.run_json()
            print(json.dumps({"run": a.run, "primitive": h.primitive, "llm": rj["llm"]["llm_tag"],
                              "rounds_done": h.rounds_used(),
                              "accounting": h.ledger.report(h.primitive, rj["params"]["cap_gpu_hours"], run=a.run)},
                             indent=2))
        return 0
    except accounting.BudgetExceeded as exc:
        print(f"EUREKA_BUDGET_STOP: {exc}", file=sys.stderr)
        print(json.dumps(exc.report, indent=2), file=sys.stderr)
        return 4
    except (Precondition, llm.LLMNotConfigured, llm.OutboundRefused) as exc:
        print(f"eureka: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"eureka: FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
