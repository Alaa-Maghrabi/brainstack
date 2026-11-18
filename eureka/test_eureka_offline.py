#!/usr/bin/env python3
"""Offline tests for the Eureka harness (make eureka.test; part of make test).

Host (python3, stdlib + numpy for synergy.splits): reward cache, D2 LLM resolution,
clients on a fake HTTP layer, the outbound guard, code extraction/validation on the
recorded fixture replies, GPU-hour ledger and hard stop, the GPU-exclusivity guards and
the whole 8 x 3 loop (gen -> train -> reflect -> select -> full -> report) with a fake
container runner and a fake clock.

In brainstack-isaaclab (torch; ``--require-torch``): the fixture rewards compiled and run
on a synthetic state dict through RewardRecorder (per-term series, NaN/inf refusal,
the runtime import guard), lift_state.success_now.

Never calls an LLM, never starts a container, never touches the NAS (temp dirs only).
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from eureka import accounting, browse, harness, llm, prompts, reward_code  # noqa: E402
from eureka.cache import CacheCorrupt, RewardCache, cache_key, sha256_text  # noqa: E402

FIXTURES = HERE / "fixtures" / "lift_v0"
REQUIRE_TORCH = "--require-torch" in sys.argv
# DECISIONS.md D10 moved D2's local-fallback start to 2026-11-17 00:00.
AFTER_D2 = datetime(2026, 11, 17, 0, 0, 1)
BEFORE_D2 = datetime(2026, 11, 16, 23, 59, 59)


class Skip(Exception):
    pass


def fixture(name: str) -> str:
    return next(FIXTURES.glob(f"{name}*.txt")).read_text()


def fixture_cfg() -> llm.LLMConfig:
    return llm.resolve_config({"EUREKA_LLM_PROVIDER": "fixture", "EUREKA_LLM_FIXTURES": str(FIXTURES)},
                              now=BEFORE_D2)


def raises(exc_type, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc_type as exc:
        return exc
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc_type.__name__}")


# =========================================================================== cache
def test_cache_key_is_deterministic_and_sensitive_to_every_request_field():
    m = [{"role": "user", "content": "x"}]
    k = cache_key("local", "qwen3.8-27b", m, {"temperature": 1.0, "sample": 0})
    assert k == cache_key("local", "qwen3.8-27b", [dict(m[0])], {"sample": 0, "temperature": 1.0})
    assert len(k) == 64
    others = [cache_key("anthropic", "qwen3.8-27b", m, {"temperature": 1.0, "sample": 0}),
              cache_key("local", "qwen3.8-27b-q4", m, {"temperature": 1.0, "sample": 0}),
              cache_key("local", "qwen3.8-27b", [{"role": "user", "content": "y"}], {"temperature": 1.0, "sample": 0}),
              cache_key("local", "qwen3.8-27b", m, {"temperature": 0.7, "sample": 0}),
              cache_key("local", "qwen3.8-27b", m, {"temperature": 1.0, "sample": 1})]
    assert len(set(others) | {k}) == 6


def test_cache_stores_prompt_model_params_and_hashes_and_a_rerun_hits_it():
    with tempfile.TemporaryDirectory() as d:
        c = RewardCache(d)
        msgs = [{"role": "user", "content": "write a reward"}]
        calls = []

        def gen():
            calls.append(1)
            return {"text": fixture("00"), "usage": {"in": 10, "out": 20}, "model_reported": "m-1"}

        rec, hit = c.get_or_generate("local", "m-1", msgs, {"sample": 0}, gen, reward_code.extract)
        assert not hit and calls == [1]
        assert rec["messages"] == msgs and rec["model"] == "m-1" and rec["params"] == {"sample": 0}
        assert rec["response_sha256"] == sha256_text(fixture("00"))
        assert rec["reward_sha256"] == sha256_text(rec["reward_code"])
        assert "<think>" not in rec["reward_code"]
        rec2, hit2 = c.get_or_generate("local", "m-1", msgs, {"sample": 0}, gen, reward_code.extract)
        assert hit2 and calls == [1] and rec2 == rec
        # a hand-edited record is refused, not reused
        p = c.path(rec["key"])
        bad = json.loads(p.read_text())
        bad["reward_code"] = bad["reward_code"].replace("15.0", "150.0")
        p.write_text(json.dumps(bad))
        raises(CacheCorrupt, c.get, rec["key"])
        bad = dict(rec, model="m-2")
        p.write_text(json.dumps(bad))
        raises(CacheCorrupt, c.get, rec["key"])


def test_cache_never_overwrites_a_different_reply():
    with tempfile.TemporaryDirectory() as d:
        c = RewardCache(d)
        msgs = [{"role": "user", "content": "a"}]
        rec, _ = c.get_or_generate("local", "m-1", msgs, {}, lambda: {"text": fixture("00")}, reward_code.extract)
        other = dict(rec, response_text="x", response_sha256=sha256_text("x"))
        raises(CacheCorrupt, c.put, other)
        assert c.put(dict(rec)) == c.path(rec["key"])     # identical content: fine


# =========================================================================== LLM resolution (D2)
def test_d2_no_hosted_model_refuses_before_the_deadline_and_falls_back_to_local_after():
    probe = lambda base: {"id": "qwen3.8-27b", "model_path": "Qwen3.8-27B-UD-Q5_K_XL.gguf"}  # noqa: E731
    exc = raises(llm.LLMNotConfigured, llm.resolve_config, {}, BEFORE_D2, probe)
    assert "2026-11-17 00:00" in str(exc)
    assert llm.LOCAL_FALLBACK_AT == datetime(2026, 11, 17, 0, 0)          # D10, not D2's 11-18 12:00
    raises(llm.LLMNotConfigured, llm.resolve_config, {"EUREKA_LLM_PROVIDER": "local"}, BEFORE_D2, probe)
    cfg = llm.resolve_config({}, AFTER_D2, probe)
    assert cfg.provider == "local" and cfg.model == "qwen3.8-27b"
    assert cfg.llm_tag == "local-qwen3.8-27b-ud-q5_k_xl"
    assert cfg.base_url == "http://127.0.0.1:8402"
    raises(llm.LLMNotConfigured, llm.resolve_config, {}, AFTER_D2, lambda base: None)
    raises(llm.LLMNotConfigured, llm.resolve_config, {"EUREKA_LLM_MODEL": "other-1"}, AFTER_D2, probe)


def test_hosted_needs_a_pinned_model_a_cap_and_prices():
    base = {"EUREKA_LLM_PROVIDER": "anthropic", "EUREKA_LLM_MODEL": "claude-opus-5-5-20261101",
            "EUREKA_LLM_SPEND_CAP_USD": "20", "EUREKA_LLM_USD_PER_MTOK_IN": "5",
            "EUREKA_LLM_USD_PER_MTOK_OUT": "25"}
    cfg = llm.resolve_config(base, BEFORE_D2)         # hosted is allowed any time
    assert cfg.provider == "anthropic" and cfg.spend_cap_usd == 20.0 and cfg.api_key_env == "ANTHROPIC_API_KEY"
    assert cfg.llm_tag.startswith("hosted-")
    for bad in ({"EUREKA_LLM_MODEL": "claude-latest"}, {"EUREKA_LLM_MODEL": "sonnet"},
                {"EUREKA_LLM_SPEND_CAP_USD": ""}, {"EUREKA_LLM_SPEND_CAP_USD": "0"},
                {"EUREKA_LLM_USD_PER_MTOK_OUT": "x"}, {"EUREKA_LLM_PROVIDER": "gemini"}):
        raises(llm.LLMNotConfigured, llm.resolve_config, {**base, **bad}, BEFORE_D2)
    assert "base_url" in cfg.public() and not any("KEY" in str(v) and "sk" in str(v) for v in cfg.public().values())


def test_clients_send_the_key_only_as_a_header_and_meter_hosted_spend():
    sent = []

    def http(url, body=None, headers=None, timeout=0):
        sent.append((url, body, headers))
        if url.endswith("/v1/messages"):
            return {"model": "claude-opus-5-5-20261101", "usage": {"input_tokens": 1000, "output_tokens": 2000},
                    "content": [{"type": "text", "text": fixture("01")}]}
        return {"model": "qwen3.8-27b", "usage": {"prompt_tokens": 5, "completion_tokens": 7},
                "choices": [{"message": {"content": fixture("00")}}]}

    secret = "sk-ant-" + "a" * 40
    cfg = llm.resolve_config({"EUREKA_LLM_PROVIDER": "anthropic", "EUREKA_LLM_MODEL": "claude-opus-5-5-20261101",
                              "EUREKA_LLM_SPEND_CAP_USD": "20", "EUREKA_LLM_USD_PER_MTOK_IN": "5",
                              "EUREKA_LLM_USD_PER_MTOK_OUT": "25"}, BEFORE_D2)
    client = llm.Client(cfg, http=http, env={"ANTHROPIC_API_KEY": secret})
    msgs = prompts.initial_messages("lift")
    out = client.chat(msgs, {"temperature": 1.0, "max_tokens": 4096, "sample": 0, "seed": 0})
    url, body, headers = sent[-1]
    assert url == "https://api.anthropic.com/v1/messages" and headers["x-api-key"] == secret
    assert secret not in json.dumps(body) and body["system"] == prompts.SYSTEM
    assert all(m["role"] != "system" for m in body["messages"])
    assert abs(client.cost_usd(out["usage"]) - (1000 * 5 + 2000 * 25) / 1e6) < 1e-12
    with tempfile.TemporaryDirectory() as d:
        rec, _ = RewardCache(d).get_or_generate(cfg.provider, cfg.model, msgs, {"sample": 0}, lambda: out,
                                                reward_code.extract)
        assert secret not in json.dumps(rec)
    raises(llm.LLMNotConfigured, llm.Client(cfg, http=http, env={}).chat, msgs, {"temperature": 1, "max_tokens": 1})
    # local: OpenAI-compatible, no auth header, seed forwarded, zero cost
    local = llm.LLMConfig(provider="local", model="qwen3.8-27b", base_url="http://127.0.0.1:8402")
    lc = llm.Client(local, http=http, env={})
    out = lc.chat(msgs, {"temperature": 1.0, "max_tokens": 8192, "seed": 3})
    url, body, headers = sent[-1]
    assert url == "http://127.0.0.1:8402/v1/chat/completions" and headers == {}
    assert body["seed"] == 3 and body["model"] == "qwen3.8-27b" and lc.cost_usd(out["usage"]) == 0.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}     # thinking off by default
    lc.chat(msgs, {"temperature": 1.0, "max_tokens": 8192, "seed": 3, "enable_thinking": True})
    assert sent[-1][1]["chat_template_kwargs"] == {"enable_thinking": True}


# =========================================================================== bad replies (t_b3e588cb)
LOCAL = llm.LLMConfig(provider="local", model="qwen3.8-27b", base_url="http://127.0.0.1:8402",
                      llm_tag="local-qwen3.8-27b")


def openai_reply(content, finish="stop", reasoning="", out_tokens=100):
    return {"model": "qwen3.8-27b", "usage": {"prompt_tokens": 1500, "completion_tokens": out_tokens},
            "choices": [{"finish_reason": finish,
                         "message": {"role": "assistant", "content": content, "reasoning_content": reasoning}}]}


def test_a_thinking_only_reply_is_a_bad_reply_not_a_reward():
    # What round 1 got: all 8192 tokens in reasoning_content, content "", finish_reason "length".
    http = lambda url, body=None, headers=None, timeout=0: openai_reply("", "length", "Let me think. " * 2000, 8192)  # noqa: E731
    exc = raises(llm.LLMBadReply, llm.Client(LOCAL, http=http, env={}).chat,
                 prompts.initial_messages("lift"), {"temperature": 1.0, "max_tokens": 8192})
    assert exc.info["finish_reason"] == "length" and exc.info["content_chars"] == 0
    assert exc.info["reasoning_chars"] > 20000 and exc.info["usage"]["out"] == 8192
    # thinking finished but the answer is empty, finish_reason stop: still bad
    http = lambda url, body=None, headers=None, timeout=0: openai_reply("  \n", "stop", "thought")  # noqa: E731
    raises(llm.LLMBadReply, llm.Client(LOCAL, http=http, env={}).chat,
           prompts.initial_messages("lift"), {"temperature": 1.0, "max_tokens": 8192})


def test_a_reply_cut_off_by_the_token_limit_is_a_bad_reply():
    partial = fixture("00")[:600]                                       # code block never closed
    http = lambda url, body=None, headers=None, timeout=0: openai_reply(partial, "length")  # noqa: E731
    exc = raises(llm.LLMBadReply, llm.Client(LOCAL, http=http, env={}).chat,
                 prompts.initial_messages("lift"), {"temperature": 1.0, "max_tokens": 512})
    assert "cut off" in str(exc) and exc.info["content_chars"] == 600
    hosted = llm.resolve_config({"EUREKA_LLM_PROVIDER": "anthropic", "EUREKA_LLM_MODEL": "claude-opus-5-5-20261101",
                                 "EUREKA_LLM_SPEND_CAP_USD": "20", "EUREKA_LLM_USD_PER_MTOK_IN": "5",
                                 "EUREKA_LLM_USD_PER_MTOK_OUT": "25"}, BEFORE_D2)
    http = lambda url, body=None, headers=None, timeout=0: {  # noqa: E731
        "model": hosted.model, "stop_reason": "max_tokens", "usage": {"input_tokens": 10, "output_tokens": 4096},
        "content": [{"type": "text", "text": partial}]}
    exc = raises(llm.LLMBadReply, llm.Client(hosted, http=http, env={"ANTHROPIC_API_KEY": "k" * 12}).chat,
                 prompts.initial_messages("lift"), {"temperature": 1.0, "max_tokens": 4096})
    assert exc.info["finish_reason"] == "max_tokens" and exc.info["usage"]["out"] == 4096
    llm.check_reply(fixture("00"), "stop")                               # a complete reply passes
    llm.check_reply(fixture("01"), "end_turn")


def test_bad_replies_are_never_cached_logged_and_retried_by_the_next_gen():
    with tempfile.TemporaryDirectory() as d:
        state = {"bad": {2, 5}, "bodies": []}

        def http(url, body=None, headers=None, timeout=0):
            state["bodies"].append(body)
            if body["seed"] in state["bad"]:
                return openai_reply("", "length", "thinking " * 3000, 8192)
            return openai_reply(fixture("00"), "stop")

        h, runner, clock = make_harness(d, client_factory=lambda cfg: llm.Client(cfg, http=http, env={}))
        g = h.gen(1, LOCAL)
        assert g["failed_calls"] == [2, 5] and g["candidates"] == 6 and g["cache_misses"] == 6, g
        assert all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in state["bodies"])
        records = list((h.root / "reward_cache").rglob("*.json"))
        assert len(records) == 6 and all(json.loads(p.read_text())["response_text"].strip() for p in records)
        assert all(json.loads(p.read_text())["params"]["enable_thinking"] is False for p in records)
        for i in (2, 5):
            assert not (h.round_dir(1) / f"cand_{i}" / "candidate.json").exists()
            fc = [json.loads(x) for x in (h.round_dir(1) / f"cand_{i}" / "failed_calls.jsonl").read_text().splitlines()]
            assert fc[0]["finish_reason"] == "length" and fc[0]["content_chars"] == 0
        gens = [e for e in h.ledger.entries("lift") if e["phase"] == "gen"]
        assert len(gens) == 8 and sum("BAD REPLY" in e["note"] for e in gens) == 2   # the GPU time still counts
        exc = raises(harness.Precondition, h.train, 1)
        assert "missing candidates [2, 5]" in str(exc) and runner.calls == []
        state["bad"] = set()                                             # the next attempt answers
        g2 = h.gen(1, LOCAL)
        assert g2["failed_calls"] == [] and g2["cache_misses"] == 2 and g2["candidates"] == 8, g2
        assert h.train(1)["complete"]


def test_an_empty_record_from_the_pre_fix_harness_is_a_miss_and_is_superseded():
    with tempfile.TemporaryDirectory() as d:
        c = RewardCache(d)
        msgs = [{"role": "user", "content": "reward please"}]
        params = {"sample": 0, "seed": 0}
        key = cache_key("local", "qwen3.8-27b", msgs, params)
        old = {"key": key, "provider": "local", "model": "qwen3.8-27b", "messages": msgs, "params": params,
               "response_text": "", "response_sha256": sha256_text(""), "reward_code": None, "reward_sha256": None}
        c.path(key).parent.mkdir(parents=True)
        c.path(key).write_text(json.dumps(old))
        assert c.get(key) is None
        rec, hit = c.get_or_generate("local", "qwen3.8-27b", msgs, params,
                                     lambda: {"text": fixture("01"), "finish_reason": "stop"}, reward_code.extract)
        assert not hit and rec["reward_code"] and c.get(key)["response_sha256"] == sha256_text(fixture("01"))
        assert len(list(c.path(key).parent.glob(f"{key}.empty-superseded-*.json"))) == 1
        raises(CacheCorrupt, c.put, dict(old))                            # empty is never stored


# =========================================================================== outbound guard + prompts
def test_outbound_guard_refuses_test_splits_credentials_and_personal_data():
    for text in ("evaluate on test_shift", "the Test_Compound pairs", "use the test split",
                 "key sk-ant-" + "b" * 30, "hf_" + "c" * 30, "api_key = 'x'", "Authorization: Bearer",
                 "mail me at someone@example.org", "see /home/someone/repo", "host 192.168.8.20",
                 "-----BEGIN RSA PRIVATE KEY-----", "from paper/abstract", "PREREGISTRATION.md H1"):
        raises(llm.OutboundRefused, llm.check_outbound, [{"role": "user", "content": text}])
    llm.check_outbound(prompts.initial_messages("lift"))


def test_initial_prompt_sends_only_the_task_and_the_environment_code():
    msgs = prompts.initial_messages("lift")
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    assert "def extract(env)" in user and "goal_pos" in user
    assert "success_now" not in user and prompts.END_MARKER not in user     # scoring code stays home
    assert "val" not in user.split()                                          # no split names at all
    assert "compute_reward" in msgs[0]["content"]


def test_reflection_carries_per_term_statistics_and_the_best_reply():
    res = {"ok": True, "iterations": 750, "env_steps": 73_728_000,
           "stats": {"components": {"near": {"series": [0.1, 0.5], "max": 0.5, "mean": 0.3, "min": 0.1},
                                    "precise": {"series": [0.0, 0.2], "max": 0.2, "mean": 0.1, "min": 0.0}},
                     "total": {"series": [1.0, 3.0], "max": 3.0, "mean": 2.0, "min": 1.0},
                     "train_success": {"series": [0.0, 0.25], "max": 0.25, "mean": 0.125, "min": 0.0}},
           "val": {"success_rate": 0.25, "successes": 1024, "episodes": 4096, "early_done": 3,
                   "ever_at_height": 2000, "height_err_median": 0.02}}
    msgs = prompts.reflection_messages("lift", fixture("01"), res)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    fb = msgs[-1]["content"]
    for frag in ("near: [0.1, 0.5], Max: 0.5, Mean: 0.3, Min: 0.1", "precise:", "total_reward:",
                 "training_success_rate:", "1024/4096", "750 iterations", "73728000"):
        assert frag in fb, frag
    llm.check_outbound(msgs)
    err = prompts.reflection_messages("lift", fixture("03"), {"ok": False, "error": "runtime: RewardError: total reward is not finite"})
    assert "not finite" in err[-1]["content"]


# =========================================================================== reward code
def test_extract_and_validate_on_the_recorded_fixtures():
    good0 = reward_code.extract(fixture("00"))
    assert good0.startswith("def compute_reward") and reward_code.validate(good0) == []
    good1 = reward_code.extract(fixture("01"))
    assert "import torch" in good1 and reward_code.validate(good1) == []
    bad = reward_code.extract(fixture("02"))
    assert any("import of os" in e for e in reward_code.validate(bad))
    assert reward_code.validate(reward_code.extract(fixture("03"))) == []     # fails only at run time
    assert reward_code.extract(fixture("04")) is None
    two = "Old:\n```python\ndef compute_reward(s):\n    return 0\n```\nNew:\n```python\ndef compute_reward(s):\n    return 1\n```\n"
    assert "return 1" in reward_code.extract(two)


def test_validate_refuses_misuse():
    cases = {
        "def compute_reward(s):\n    return open('x')\n": "open",
        "def compute_reward(s):\n    return s.__class__\n": "__class__",
        "def compute_reward(s, t):\n    return 0\n": "exactly one argument",
        "def other(s):\n    return 0\n": "exactly one top-level",
        "from os import path\ndef compute_reward(s):\n    return 0\n": "from-import",
        "def compute_reward(s):\n    return eval('1')\n": "eval",
        "def compute_reward(s)\n    return 0\n": "syntax error",
        "class A:\n    pass\ndef compute_reward(s):\n    return 0\n": "ClassDef",
        "print('hi')\ndef compute_reward(s):\n    return 0\n": "top-level expression",
    }
    for code, frag in cases.items():
        errs = reward_code.validate(code)
        assert any(frag in e for e in errs), (code, errs)


# =========================================================================== accounting
class Clock:
    def __init__(self):
        self.t = 1_794_800_000.0

    def __call__(self):
        return self.t

    def advance_h(self, h):
        self.t += h * 3600.0


def test_ledger_sums_per_primitive_and_records_a_unit_that_raises():
    with tempfile.TemporaryDirectory() as d:
        clock = Clock()
        led = accounting.Ledger(Path(d) / "l.jsonl", clock=clock)
        with led.unit("lift", "r1", "proxy", "a"):
            clock.advance_h(0.5)
        try:
            with led.unit("lift", "r1", "proxy", "b"):
                clock.advance_h(0.25)
                raise ValueError("container died")
        except ValueError:
            pass
        with led.unit("push", "r9", "proxy", "c"):
            clock.advance_h(2.0)
        with led.unit("lift", "r2", "gen", "d", gpu=False) as info:
            clock.advance_h(1.0)
            info["usd"] = 0.12
        assert abs(led.gpu_hours("lift") - 0.75) < 1e-9 and abs(led.gpu_hours("push") - 2.0) < 1e-9
        rep = led.report("lift", run="r1")
        assert rep["gpu_hours_by_phase"]["proxy"] == 0.75 and rep["units"] == 2
        assert abs(led.usd("lift") - 0.12) < 1e-9
        accounting.check_budget(led, "lift", 11.0, 12.0)
        exc = raises(accounting.BudgetExceeded, accounting.check_budget, led, "lift", 11.3, 12.0)
        assert exc.report["gpu_hours_primitive_total"] == 0.75
        raises(accounting.BudgetExceeded, accounting.check_spend, led, 0.10)
        raises(ValueError, led.append, {"phase": "nap"})


# =========================================================================== the loop on fakes
class FakeRunner:
    """Stands in for the Isaac Lab container: scores a reward by its text, burns fake GPU time."""

    def __init__(self, harness_ref, clock, proxy_h=0.3, full_h=0.75, eval_h=0.01, full_env_steps=None):
        self.h, self.clock = harness_ref, clock
        self.proxy_h, self.full_h, self.eval_h = proxy_h, full_h, eval_h
        self.full_env_steps = full_env_steps or harness.STOCK["env_steps"]
        self.calls = []

    def __call__(self, argv, timeout, log_path):
        self.calls.append(argv)
        if "eval" in argv and argv[0] == "bash":
            self.clock.advance_h(self.eval_h)
            s = {"episodes": 50, "successes": 47, "success_rate": 0.94, "wilson95": [0.838, 0.979],
                 "per_episode": []}
            return 0, "ISAACLAB_EVAL_SUMMARY: " + json.dumps(s) + "\nISAACLAB_EVAL_OK: 47/50\n"
        a = dict(zip(argv[::1], argv[1::1]))
        mode = a["--mode"]
        if "--stock-reward" in argv:                    # the stock arm: no reward file at all
            assert "--reward-file" not in argv and "--expect-sha256" not in argv
            code = "stock precise"
        else:
            code = self.h.from_container(a["--reward-file"]).read_text()
            assert sha256_text(code) == a["--expect-sha256"]
        self.clock.advance_h(self.full_h if mode == "full" else self.proxy_h)
        if "torch.log(speed * 0.0)" in code:
            return 1, "EUREKA_TRAIN_FAIL: runtime: RewardError: total reward is not finite (NaN or inf)\n"
        rate = 0.6 if "precise" in code else 0.3
        n = int(a["--num_envs"])
        iters = int(a["--max_iterations"])
        comps = ["near", "height", "precise"] if "precise" in code else ["reach", "grasp", "lifted"]
        res = {"ok": True, "mode": mode, "iterations": iters, "env_steps": (self.full_env_steps if mode == "full"
                                                                           else n * 24 * iters),
               "checkpoint": a["--log-dir"] + f"/model_{iters - 1}.pt", "log_dir": a["--log-dir"],
               "stats": {"components": {c: {"series": [0.1, 0.2], "max": 0.2, "mean": 0.15, "min": 0.1}
                                        for c in comps},
                         "total": {"series": [1.0, 2.0], "max": 2.0, "mean": 1.5, "min": 1.0},
                         "train_success": {"series": [0.0, rate], "max": rate, "mean": rate / 2, "min": 0.0}},
               "ppo": {"std_type": "log", "init_std": 1.0},
               "val": {"split": "val", "seed": int(a["--val-seed"]), "episodes": n,
                       "successes": int(rate * n), "success_rate": int(rate * n) / n, "wilson95": [rate - 0.01, rate + 0.01],
                       "height_err_median": 0.01, "early_done": 0, "ever_at_height": n // 2,
                       "ever_near": 3 * n // 4, "ever_held": n // 2}}
        return 0, "noise\nEUREKA_TRAIN_RESULT: " + json.dumps(res) + "\nEUREKA_TRAIN_OK: val\n"


def make_harness(d, run="lift-t1", clock=None, probes=None, client_factory=None, **kw):
    clock = clock or Clock()
    h = harness.Harness(run, root=Path(d) / "nas" / "eureka", nas_checkpoints=Path(d) / "nas",
                        clock=clock, probes=probes or {"ppo_running": lambda: False, "llm_resident": lambda: False},
                        client_factory=client_factory, repo=Path(d) / "repo", **kw)
    runner = FakeRunner(h, clock)
    h.runner = runner
    return h, runner, clock


def test_full_loop_8x3_on_fixtures_reflects_selects_trains_the_winner_and_reports():
    with tempfile.TemporaryDirectory() as d:
        h, runner, clock = make_harness(d)
        cfg = fixture_cfg()
        g1 = h.gen(1, cfg, {"proxy_iterations": 10})
        assert g1 == {"round": 1, "cache_hits": 0, "cache_misses": 8, "candidates": 8, "valid": 5,
                      "failed_calls": []}, g1
        cand2 = json.loads((h.round_dir(1) / "cand_2" / "candidate.json").read_text())
        assert not cand2["valid"] and "import of os" in cand2["errors"][0]
        raises(harness.Precondition, h.gen, 2, cfg)                      # round 1 not trained yet
        s1 = h.train(1)
        assert s1["complete"] and s1["best"] == 1, s1                    # "precise" fixture, lowest index
        assert len(runner.calls) == 5                                    # invalid candidates cost no GPU
        r3 = json.loads((h.round_dir(1) / "cand_3" / "result.json").read_text())
        assert not r3["ok"] and "not finite" in r3["error"]
        assert abs(h.ledger.gpu_hours("lift") - 5 * 0.3) < 1e-6
        h.gen(2, cfg)
        p2 = json.loads((h.round_dir(2) / "prompt.json").read_text())
        assert p2[2]["role"] == "assistant" and p2[2]["content"] == fixture("01")
        assert "near: [0.1, 0.2]" in p2[3]["content"] and "precise:" in p2[3]["content"]
        h.train(2)
        h.gen(3, cfg)
        h.train(3)
        raises(harness.Precondition, h.gen, 4, cfg)
        w = h.select()
        assert (w["round"], w["index"]) == (1, 1) and w["rounds_used"] == [1, 2, 3]
        full = h.full()
        assert full["train"]["env_steps"] == 147_456_000 and full["eval_ok"]
        fa = runner.calls[-2]
        assert fa[fa.index("--max_iterations") + 1] == "1500" and fa[fa.index("--num_envs") + 1] == "4096"
        assert fa[fa.index("--seed") + 1] == "42" and fa[fa.index("--mode") + 1] == "full"
        ea = runner.calls[-1]
        ck = ea[ea.index("--checkpoint") + 1]
        assert ck.startswith("/checkpoints/eureka/ppo/lift-t1/full_") and ck.endswith("model_1499.pt")
        assert ea[ea.index("--seed") + 1] == "1000" and ea[ea.index("--episodes") + 1] == "50"
        rep = h.report()
        assert rep["rounds_used"] == 3 and len(rep["cache"]) == 24
        assert rep["accounting"]["gpu_hours_by_phase"]["proxy"] == round(15 * 0.3, 4)
        assert rep["accounting"]["gpu_hours_by_phase"]["gen"] == 0.0      # fixture: no GPU
        assert rep["experiment"] == "synergy/w2/eureka-lift"
        md = (h.run_dir / "report.md").read_text()
        assert "47/50" in md and "49/50" in md and "147,456,000" in md
        ta = h.track_argv(rep, task_id="t_x")
        joined = " ".join(ta)
        for frag in ("--experiment synergy/w2/eureka-lift", "prereg=none", "split=val", "seed=42",
                     "llm=fixture-lift_v0", "model=fixture-lift_v0", "success_rate=0.94", "wilson95_lo=0.838",
                     "rounds_used=3", "winner_reward_sha256=", "env_steps=147456000", "task_id=t_x",
                     "/checkpoints/eureka/runs/lift-t1/report.json"):
            assert frag in joined, frag
        assert "test_" not in joined


def test_a_rerun_with_the_same_llm_hits_the_cache_and_never_calls_the_model():
    with tempfile.TemporaryDirectory() as d:
        h, _, _ = make_harness(d)
        cfg = fixture_cfg()
        h.gen(1, cfg)

        def no_client(cfg):
            raise AssertionError("the model was called on a cached request")

        h2, _, _ = make_harness(d, run="lift-t1-rerun", client_factory=no_client)
        g = h2.gen(1, cfg)
        assert g["cache_hits"] == 8 and g["cache_misses"] == 0
        k1 = [json.loads((h.round_dir(1) / f"cand_{i}" / "candidate.json").read_text())["cache_key"] for i in range(8)]
        k2 = [json.loads((h2.round_dir(1) / f"cand_{i}" / "candidate.json").read_text())["cache_key"] for i in range(8)]
        assert k1 == k2 and len(set(k1)) == 8


def test_gpu_hour_hard_stop_writes_a_report_and_stops():
    with tempfile.TemporaryDirectory() as d:
        h, runner, clock = make_harness(d)
        h.gen(1, fixture_cfg(), {"cap_gpu_hours": 0.9, "proxy_iterations": 10})
        exc = raises(accounting.BudgetExceeded, h.train, 1)
        assert len(runner.calls) == 2                       # 0.3 + 0.3; a third (est 0.4) would pass 0.9
        assert "0.9 h cap" in str(exc)
        stop = json.loads((h.run_dir / "budget_stop.json").read_text())
        assert stop["report"]["gpu_hours_primitive_total"] == 0.6
        assert (h.run_dir / "report.md").exists() and "BUDGET STOP" in (h.run_dir / "report.md").read_text()
        assert not h.round_complete(1)


def test_the_cap_is_per_primitive_across_runs():
    with tempfile.TemporaryDirectory() as d:
        h, runner, clock = make_harness(d)
        with h.ledger.unit("lift", "older-run", "proxy", "x"):
            clock.advance_h(11.7)
        h.gen(1, fixture_cfg())
        raises(accounting.BudgetExceeded, h.train, 1)
        assert runner.calls == []


def test_generation_and_ppo_never_share_the_gpu():
    with tempfile.TemporaryDirectory() as d:
        busy = {"ppo_running": lambda: True, "llm_resident": lambda: False}
        h, _, _ = make_harness(d, probes=busy)
        exc = raises(harness.Precondition, h.gen, 1, fixture_cfg())
        assert "never share the GPU" in str(exc)
        h.probes = {"ppo_running": lambda: False, "llm_resident": lambda: True}
        h.gen(1, fixture_cfg())
        exc = raises(harness.Precondition, h.train, 1)
        assert ":8402" in str(exc)
        h.train(1, dry_run=True)                             # a dry run prints argv, no GPU


def test_a_run_is_pinned_to_its_llm_and_parameters():
    with tempfile.TemporaryDirectory() as d:
        h, _, _ = make_harness(d)
        h.gen(1, fixture_cfg())
        other = llm.LLMConfig(provider="local", model="qwen3.8-27b", llm_tag="local-qwen3.8-27b")
        raises(harness.Precondition, h.gen, 1, other)
        raises(harness.Precondition, h.gen, 1, fixture_cfg(), {"samples": 4})
        rj = h.run_json()
        assert rj["prereg"] == "none" and rj["split"] == "val" and rj["params"]["samples"] == 8
        assert rj["params"]["rounds"] == 3 and rj["llm"]["model"] == "fixture-lift_v0"


def test_train_argv_mounts_the_tree_and_uses_the_val_seed_only():
    with tempfile.TemporaryDirectory() as d:
        h, _, _ = make_harness(d)
        rf = h.run_dir / "round_1" / "cand_0" / "reward.py"
        argv = h.train_argv(rf, "ab" * 32, "proxy", 750, 4096, 42, harness.VAL_SEED, "/eureka/ppo/x", 10)
        j = " ".join(argv)
        for frag in ("--gpus all", "eureka:/opt/brainstack-tree/eureka:ro", "isaaclab:/opt/brainstack-tree/isaaclab:ro",
                     "/nas/eureka:/eureka", "/opt/brainstack-tree/eureka/isaac_reward_train.py --headless",
                     "--reward-file /eureka/runs/lift-t1/round_1/cand_0/reward.py", "--val-seed 1000000",
                     "--task Isaac-Lift-Cube-Franka-v0", "brainstack-isaaclab-cache:/isaac-sim/.cache"):
            assert frag in j, frag
        assert "test_" not in j
        try:
            from synergy import splits
        except ImportError as exc:
            raise Skip(f"synergy.splits needs numpy: {exc}") from None
        assert splits.split_of(harness.VAL_SEED) == "val" and splits.seed_for("val", 0) == harness.VAL_SEED
        assert (splits.SPLITS.index("val") * splits.SEED_BLOCK, (splits.SPLITS.index("val") + 1) * splits.SEED_BLOCK) \
            == harness.VAL_BLOCK
        raises(harness.Precondition, h.gen, 1, fixture_cfg(), {"val_seed": 3_000_000})   # a test block


def test_full_run_refuses_a_budget_mismatch_and_a_checkpoint_off_the_nas():
    with tempfile.TemporaryDirectory() as d:
        h, runner, clock = make_harness(d)
        h.gen(1, fixture_cfg(), {"rounds": 1})
        h.train(1)
        raises(harness.Precondition, h.full)                   # no winner selected yet
        h.select()
        runner.full_env_steps = 100
        exc = raises(RuntimeError, h.full)
        assert "env steps" in str(exc)
    with tempfile.TemporaryDirectory() as d:
        h, runner, clock = make_harness(d)
        h.nas_checkpoints = Path(d) / "elsewhere"
        h.gen(1, fixture_cfg(), {"rounds": 1})
        h.train(1)
        h.select()
        raises(harness.Precondition, h.full)


def test_parse_train_output():
    ok = harness.parse_train_output(0, 'x\nEUREKA_TRAIN_RESULT: {"ok": true, "val": {}}\nEUREKA_TRAIN_OK: v\n')
    assert ok["ok"] is True
    assert harness.parse_train_output(0, 'EUREKA_TRAIN_RESULT: {"ok": true}\n')["ok"] is False   # no OK marker
    assert "invalid" in harness.parse_train_output(1, "EUREKA_TRAIN_FAIL: invalid: bad\n")["error"]
    assert "timed out" in harness.parse_train_output(124, "")["error"]
    assert "exit 139" in harness.parse_train_output(139, "Segmentation fault\n")["error"]


TRAIN_LOGS = HERE / "fixtures" / "train_logs"


def test_a_diverged_ppo_run_is_recorded_as_diverged_at_its_iteration():
    # Real lift-r1c r2 c1 log (trimmed): rsl_rl's scalar std went < 0 after iteration 160 had been logged.
    out = (TRAIN_LOGS / "diverged_std_lift-r1c_r2_c1.log").read_text()
    res = harness.parse_train_output(1, out)
    assert res["ok"] is False and res["error"] == "diverged at iteration 161", res
    assert res["status"] == "diverged" and res["diverged_at_iteration"] == 161
    assert "std >= 0.0" in res["detail"]
    assert harness.candidate_status({"valid": True}, res) == "diverged"
    # NaN from the env (rsl_rl check_for_nan), no iteration logged yet -> iteration 0
    nan = ("EUREKA_TRAIN_FAIL: runtime: ValueError: The observation group 'policy' returned by the "
           "environment contains NaN values. This usually indicates ...\n")
    assert harness.parse_train_output(1, nan)["error"] == "diverged at iteration 0"
    # a reward-code crash is NOT a divergence (real lift-r1c r1 c6 log)
    code = harness.parse_train_output(1, (TRAIN_LOGS / "code_error_lift-r1c_r1_c6.log").read_text())
    assert code["error"].startswith("runtime: NotImplementedError") and "status" not in code, code
    assert harness.candidate_status({"valid": True}, code) == "code error"
    assert harness.candidate_status({"valid": False}, None) == "code error"
    assert harness.candidate_status({"valid": True}, {"ok": False, "error": "timed out (proxy wall-clock cap)"}) \
        == "timed out"


def test_agent_cfg_std_cannot_go_negative_on_both_arms():
    import importlib
    from types import SimpleNamespace as NS

    m = importlib.import_module("eureka.isaac_reward_train")
    # the stock LiftCubePPORunnerCfg after handle_deprecated_rsl_rl_cfg: GaussianDistribution, scalar std
    cfg = NS(actor=NS(distribution_cfg=NS(class_name="GaussianDistribution", init_std=1.0, std_type="scalar")),
             max_iterations=1500, seed=0)
    out = m.configure_agent(cfg, 750, 42)
    assert out.actor.distribution_cfg.std_type == "log", "PPO std must be log-parameterised (exp > 0)"
    assert (out.max_iterations, out.seed) == (750, 42)
    assert m.ppo_summary(out) == {"std_type": "log", "init_std": 1.0}
    raises(RuntimeError, m.configure_agent, NS(actor=NS(distribution_cfg=None)), 1, 0)
    # both arms go through the same trainer + configure_agent: the stock arm only swaps the reward
    src = (HERE / "isaac_reward_train.py").read_text()
    assert src.count("= configure_agent(agent_cfg") == 1 and "--stock-reward" in src


def _round_with_eight_mixed_results(h):
    """Round 1 of 8 fixture candidates (3 fail the static check), results written by hand:
    2 ok, 2 diverged (real r2_c1 log), 1 runtime code error (real r1_c6 log)."""
    div = harness.parse_train_output(1, (TRAIN_LOGS / "diverged_std_lift-r1c_r2_c1.log").read_text())
    code = harness.parse_train_output(1, (TRAIN_LOGS / "code_error_lift-r1c_r1_c6.log").read_text())

    def ok(succ, near, held, err):
        return {"ok": True, "iterations": 750, "env_steps": 73_728_000, "ppo": {"std_type": "log"},
                "stats": {"components": {"reach": {"series": [0.1, 0.2], "max": 0.2, "mean": 0.15, "min": 0.1}},
                          "total": {"series": [1.0, 2.0], "max": 2.0, "mean": 1.5, "min": 1.0}},
                "val": {"episodes": 4096, "successes": succ, "success_rate": succ / 4096, "wilson95": [0.0, 0.01],
                        "ever_at_height": 2 * succ, "height_err_median": err, "early_done": 5,
                        "ever_near": near, "ever_held": held}}
    plan = {}
    valid = [i for i, _, c in h._candidates(1) if c["valid"]]
    invalid = [i for i, _, c in h._candidates(1) if not c["valid"]]
    assert len(valid) == 5 and len(invalid) == 3, (valid, invalid)
    plan[valid[0]] = ok(12, 3000, 400, 0.21)
    plan[valid[1]] = ok(0, 1024, 0, 0.354)
    plan[valid[2]] = dict(div)
    plan[valid[3]] = dict(div, error="diverged at iteration 42", diverged_at_iteration=42)
    plan[valid[4]] = code
    for i in invalid:
        c = json.loads((h.round_dir(1) / f"cand_{i}" / "candidate.json").read_text())
        plan[i] = {"ok": False, "error": "static check: " + "; ".join(c["errors"]), "gpu_s": 0.0}
    for i, res in plan.items():
        (h.round_dir(1) / f"cand_{i}" / "result.json").write_text(json.dumps(res))
    return valid, invalid


def test_round_2_prompt_tabulates_every_round_1_candidate_with_stage_diagnostics():
    with tempfile.TemporaryDirectory() as d:
        h, runner, _ = make_harness(d)
        cfg = fixture_cfg()
        h.gen(1, cfg, {"proxy_iterations": 10})
        valid, invalid = _round_with_eight_mixed_results(h)
        s1 = h._summarize_round(1)
        assert s1["complete"] and s1["best"] == valid[0]
        assert [c["status"] for c in s1["candidates"]].count("diverged") == 2
        h.gen(2, cfg)                                         # runs llm.check_outbound on the prompt
        user = json.loads((h.round_dir(2) / "prompt.json").read_text())[-1]["content"]
        llm.check_outbound([{"role": "user", "content": user}])
        rows = [ln for ln in user.splitlines() if ln.startswith("| ") and not ln.startswith("| #")]
        assert len(rows) == 8, rows                            # one row per candidate, not only the best
        for i in range(8):
            cj = json.loads((h.round_dir(1) / f"cand_{i}" / "candidate.json").read_text())
            sha = (cj["reward_sha256"] or "-")[:12]
            assert any(r.startswith(f"| {i} | {sha} |") for r in rows), (i, sha)
        by = {int(r.split("|")[1]): r for r in rows}
        assert "| ok | 12/4096 |" in by[valid[0]] and "73.2% (3000/4096)" in by[valid[0]]
        assert "diverged at iteration 161" in by[valid[2]] and "diverged at iteration 42" in by[valid[3]]
        assert "| code error |" in by[valid[4]] and all("| code error |" in by[i] for i in invalid)
        assert "statuses: code error 4, diverged 2, ok 2" in user
        assert "0.354" in by[valid[1]]
        # stage diagnostics for the candidate whose code is shown (state at every step, not only the end)
        assert "stage reach: the gripper tool centre point came within 2 cm" in user
        assert "stage grasp: the cube was held" in user and "9.8% (400/4096)" in user
        assert "/home/" not in user and "val" not in user.split()


def test_the_stock_arm_uses_the_same_trainer_argv_and_is_compared_like_for_like():
    with tempfile.TemporaryDirectory() as d:
        h, runner, _ = make_harness(d)
        h.gen(1, fixture_cfg(), {"rounds": 1, "proxy_iterations": 10})
        h.train(1)
        cand = runner.calls[-1]
        sp = h.stock("proxy", dry_run=True)["argv"]
        assert "--stock-reward" in sp and "--reward-file" not in sp

        def tail(a):
            return [x for x in a[a.index("--mode"):] if "/eureka/ppo/" not in x]
        assert tail(sp) == tail(cand)                         # identical budget, seeds, val seed
        h.select()
        h.full()
        rep = h.report()
        assert rep["ppo_std_type"] == {"eureka_full": "log", "stock_compared": "scalar", "like_for_like": False}
        assert "NOT like for like" in (h.run_dir / "report.md").read_text()
        st = h.stock("full")
        fa = runner.calls[-2]
        assert "--stock-reward" in fa and fa[fa.index("--max_iterations") + 1] == "1500" and st["eval_ok"]
        assert json.loads((h.run_dir / "stock_full.json").read_text())["train"]["ppo"]["std_type"] == "log"
        rep = h.report()
        assert rep["ppo_std_type"]["like_for_like"] is True
        assert "NOT like for like" not in (h.run_dir / "report.md").read_text()
        units = [e["unit"] for e in h.ledger.entries("lift")]
        assert {"stock_full", "stock_full_eval"} <= set(units)
        raises(harness.Precondition, h.stock, "huge")


def test_wrapper_targets_and_cli_exit_codes():
    import subprocess

    mk = (HERE.parent / "Makefile")
    if not mk.exists():
        raise Skip("Makefile not mounted here (host-only case)")
    text = mk.read_text()
    for t in ("eureka.test:", "eureka.gen:", "eureka.train:", "eureka.select:", "eureka.full:", "eureka.report:"):
        assert t in text, t
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, str(HERE / "harness.py"), "status", "--run", "nope", "--root", d],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "run.json missing" in r.stderr, r.stderr
        r = subprocess.run([sys.executable, str(HERE / "harness.py"), "ledger", "--root", d],
                           capture_output=True, text=True)
        assert r.returncode == 0 and json.loads(r.stdout)["gpu_hours_primitive_total"] == 0.0


def test_host_modules_are_stdlib_only_at_import_time():
    banned = ("torch", "isaacsim", "isaaclab", "isaaclab_tasks", "omni", "carb", "pxr", "numpy", "mlflow")
    for name in ("cache.py", "llm.py", "prompts.py", "reward_code.py", "accounting.py", "harness.py",
                 "lift_state.py", "stats.py"):
        tree = ast.parse((HERE / name).read_text())
        for node in tree.body:                         # top level only: lazy imports are the point
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for mod in mods:
                assert mod.split(".")[0] not in banned, f"{name} imports {mod} at top level"


# =========================================================================== in-image (torch)
def _torch():
    try:
        import torch
    except ImportError:
        if REQUIRE_TORCH:
            raise
        raise Skip("torch not installed here (runs in brainstack-isaaclab)") from None
    return torch


def _state(torch, n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    obj = torch.rand(n, 3, generator=g) * torch.tensor([0.2, 0.5, 0.4]) + torch.tensor([0.4, -0.25, 0.05])
    return {"object_pos": obj, "object_quat": torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
            "object_lin_vel": torch.randn(n, 3, generator=g) * 0.1,
            "ee_pos": obj + torch.randn(n, 3, generator=g) * 0.03,
            "goal_pos": torch.cat([obj[:, :2], obj[:, 2:] + torch.randn(n, 1, generator=g) * 0.01], dim=1),
            "finger_pos": torch.rand(n, 2, generator=g) * 0.04,
            "joint_pos": torch.randn(n, 9, generator=g) * 0.1, "joint_vel": torch.randn(n, 9, generator=g),
            "action": torch.randn(n, 8, generator=g), "prev_action": torch.randn(n, 8, generator=g),
            "progress": torch.rand(n, generator=g)}


def test_fixture_rewards_run_through_the_recorder_with_per_term_series():
    torch = _torch()
    from eureka import lift_state, stats

    for name, comps in (("00", {"reach", "grasp", "lifted", "track", "fine", "action_rate"}),
                        ("01", {"near", "height", "precise", "joint_penalty"})):
        fn = reward_code.compile_reward(reward_code.extract(fixture(name)))
        rec = stats.RewardRecorder(fn, steps_per_iter=4, success_fn=lift_state.success_now)
        for k in range(10):
            r = rec(_state(torch, seed=k))
            assert r.shape == (16,) and bool(r.isfinite().all())
        rec.freeze()
        rec(_state(torch, seed=99))                    # after freeze: checked, not recorded
        s = rec.summary(points=2)
        assert set(s["components"]) == comps, s["components"].keys()
        c = next(iter(s["components"].values()))
        assert c["iterations"] == 3 and len(c["series"]) == 2           # 4 + 4 + 2 (flushed at freeze)
        assert s["reward_calls"] == 10 and 0.0 <= s["train_success"]["max"] <= 1.0
        assert s["total"]["min"] <= s["total"]["mean"] <= s["total"]["max"]


def test_non_finite_and_misshapen_rewards_are_refused_at_run_time():
    torch = _torch()
    from eureka import stats

    fn = reward_code.compile_reward(reward_code.extract(fixture("03")))
    rec = stats.RewardRecorder(fn, steps_per_iter=4)
    s = _state(torch)
    s["object_lin_vel"] = torch.zeros(16, 3)
    exc = raises(stats.RewardError, rec, s)
    assert "not finite" in str(exc)
    bad_shape = reward_code.compile_reward("def compute_reward(s):\n    return s['progress'][:3], {}\n")
    raises(stats.RewardError, stats.RewardRecorder(bad_shape, 4), _state(torch))
    no_dict = reward_code.compile_reward("def compute_reward(s):\n    return s['progress']\n")
    raises(stats.RewardError, stats.RewardRecorder(no_dict, 4), _state(torch))
    raises(ValueError, reward_code.compile_reward, reward_code.extract(fixture("02")))
    # the runtime import guard, even for code the static check does not see through
    sneaky = reward_code.compile_reward("def compute_reward(s):\n    import torch.nn\n    return s['progress'], {}\n")
    sneaky(_state(torch))
    probe = "def compute_reward(s):\n    m = math\n    return s['progress'], {}\n"
    reward_code.compile_reward(probe)(_state(torch))


def test_lift_success_now_matches_lift_eval_tolerances():
    torch = _torch()
    from eureka import lift_state

    s = {"object_pos": torch.tensor([[0.5, 0.0, 0.300], [0.5, 0.0, 0.300], [0.5, 0.0, 0.300]]),
         "goal_pos": torch.tensor([[0.5, 0.0, 0.305], [0.5, 0.0, 0.320], [0.5, 0.0, 0.305]]),
         "ee_pos": torch.tensor([[0.5, 0.0, 0.31], [0.5, 0.0, 0.31], [0.5, 0.1, 0.31]])}
    assert lift_state.success_now(s).tolist() == [True, False, False]
    sys.path.insert(0, str(HERE.parent / "isaaclab"))
    import lift_eval

    assert (lift_state.HEIGHT_TOL, lift_state.HELD_TOL) == (lift_eval.HEIGHT_TOL, lift_eval.HELD_TOL)


class _FakeLiftEnv:
    """Just enough of ManagerBasedRLEnv + RslRlVecEnvWrapper for _evaluate_val, on CPU.

    4 envs, horizon 20. env 0 and 3 lift the cube to the goal and hold it; env 2 never lifts;
    env ``drop`` drops its cube at step 10: done, auto-reset (cube back on the table) and a NEW
    goal, like the real lift task. ``resample_without_done`` changes env 2's goal mid-episode
    without an early end (the ill-defined case that must still raise).
    """

    def __init__(self, torch, drop=1, resample_without_done=False):
        from types import SimpleNamespace as NS

        self.t, self.n, self.max_episode_length, self.device = torch, 4, 20, "cpu"
        self.num_envs = self.n
        self.drop, self.resample = drop, resample_without_done
        self.cmd = torch.tensor([[0.5, 0.0, 0.30]] * self.n)
        self.obj = NS(data=NS(root_pos_w=torch.tensor([[0.5, 0.0, 0.055]] * self.n)))
        self.ee = NS(data=NS(target_pos_w=self.obj.data.root_pos_w.clone()[:, None, :]))
        robot = NS(data=NS(root_pos_w=torch.zeros(self.n, 3), root_quat_w=torch.tensor([[1.0, 0, 0, 0]] * self.n)))
        self.scene = {"robot": robot, "object": self.obj, "ee_frame": self.ee}
        self.command_manager = NS(get_command=lambda name: self.cmd)
        self.episode_length_buf = torch.zeros(self.n, dtype=torch.long)
        self.k = 0
        self.unwrapped = self

    def reset(self, seed=None):
        self.k = 0
        self.episode_length_buf.zero_()

    def get_observations(self):
        return self.t.zeros(self.n, 1)

    def step(self, action):
        t = self.t
        self.k += 1
        dones = t.zeros(self.n, dtype=t.bool)
        pos = self.obj.data.root_pos_w
        lifters = [0, 3] + ([self.drop] if self.drop is not None and self.k < 10 else [])
        for i in lifters:
            pos[i, 2] = min(self.cmd[i, 2].item(), pos[i, 2].item() + 0.05)
        if self.k == 10 and self.drop is not None:
            dones[self.drop] = True
            pos[self.drop, 2] = 0.055                       # auto-reset: cube back on the table
            self.cmd[self.drop, 2] = 0.45                   # and a new goal for the new episode
        if self.resample and self.k == 12:
            self.cmd[2, 2] = 0.40                            # no done: genuinely ill-defined
        self.ee.data.target_pos_w = pos.clone()[:, None, :]
        self.ee.data.target_pos_w[2, 0, 0] += 0.3            # env 2's gripper is far away
        return self.get_observations(), t.zeros(self.n), dones, {}


def _fake_isaaclab_math(torch):
    import types

    mods = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.utils", "isaaclab.utils.math")}
    mods["isaaclab.utils.math"].combine_frame_transforms = lambda p, q, x: (p + x, q)
    return mods


def _run_val(torch, env):
    import importlib
    from types import SimpleNamespace as NS

    m = importlib.import_module("eureka.isaac_reward_train")
    import lift_eval                                   # the tree copy (the trainer put isaaclab/ on sys.path)

    saved = {k: sys.modules.get(k) for k in ("isaaclab", "isaaclab.utils", "isaaclab.utils.math")}
    sys.modules.update(_fake_isaaclab_math(torch))
    try:
        pol = lambda obs: torch.zeros(4, 8)            # noqa: E731
        pol.reset = lambda dones: None
        runner = NS(get_inference_policy=lambda device: pol)
        return m._evaluate_val(env, env, runner, harness.VAL_SEED, lift_eval)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_a_dropped_cube_with_a_new_goal_scores_as_a_failure_not_a_broken_run():
    torch = _torch()
    # lift-r1b cand 2 (t_b3e588cb): ~0.45% of val episodes dropped the cube, the auto-reset gave
    # them a new goal, and the whole candidate was discarded. Now that env is just a failure.
    v = _run_val(torch, _FakeLiftEnv(torch, drop=1))
    assert v["episodes"] == 4 and v["successes"] == 2 and v["early_done"] == 1, v
    assert v["split"] == "val" and v["seed"] == harness.VAL_SEED and v["scored_at_step"] == 19
    assert (v["ever_near"], v["ever_held"]) == (3, 3), v      # envs 0, 3 + env 1 before its drop; env 2 never
    v0 = _run_val(torch, _FakeLiftEnv(torch, drop=None))                     # nobody drops: same 2/4
    assert v0["successes"] == 2 and v0["early_done"] == 0


def test_a_goal_change_on_a_full_length_episode_still_raises():
    torch = _torch()
    exc = raises(RuntimeError, _run_val, torch, _FakeLiftEnv(torch, drop=1, resample_without_done=True))
    assert "1 env(s) that did not end early" in str(exc)


def test_collect_episodes_records_each_episode_against_its_own_goal():
    torch = _torch()
    sys.path.insert(0, str(HERE.parent / "isaaclab"))
    import lift_eval

    goal0 = torch.tensor([[0.5, 0.0, 0.30], [0.5, 0.0, 0.30], [0.5, 0.0, 0.35]])
    goal = goal0.clone()
    goal[1, 2] = 0.45                                                         # env 1 reset with a new goal
    obj = torch.tensor([[0.5, 0.0, 0.302], [0.5, 0.0, 0.45], [0.5, 0.0, 0.35]])
    early = torch.tensor([False, True, False])
    eps = lift_eval.collect_episodes(obj, obj.clone(), goal0, goal, early, torch.tensor([True, True, True]))
    assert [e["goal_z"] for e in eps] == [0.30000001192092896, 0.30000001192092896, 0.3499999940395355]
    s = lift_eval.score(eps)
    assert [e["success"] for e in s["per_episode"]] == [True, False, True]   # env 1: new episode's cube ≠ success
    all_early = lift_eval.collect_episodes(obj, obj, goal0, goal, torch.ones(3, dtype=torch.bool),
                                           torch.zeros(3, dtype=torch.bool))
    assert lift_eval.score(all_early)["successes"] == 0


def test_the_real_stock_agent_cfg_becomes_log_std_and_its_std_stays_positive():
    torch = _torch()
    import importlib
    import importlib.metadata as md

    try:
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
        from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import (
            LiftCubePPORunnerCfg)
        from rsl_rl.modules.distribution import GaussianDistribution
    except ImportError:
        if REQUIRE_TORCH:
            raise
        raise Skip("isaaclab_rl / rsl_rl not installed here") from None
    m = importlib.import_module("eureka.isaac_reward_train")
    stock = handle_deprecated_rsl_rl_cfg(LiftCubePPORunnerCfg(), md.version("rsl-rl-lib"))
    assert stock.actor.distribution_cfg.std_type == "scalar"          # rsl_rl's default: the lift-r1c failure
    cfg = m.configure_agent(handle_deprecated_rsl_rl_cfg(LiftCubePPORunnerCfg(), md.version("rsl-rl-lib")), 750, 42)
    dist_cfg = cfg.to_dict()["actor"]["distribution_cfg"]
    assert dist_cfg["std_type"] == "log", dist_cfg
    kw = {k: v for k, v in dist_cfg.items() if k != "class_name"}
    for std_type, positive in ((dist_cfg["std_type"], True), ("scalar", False)):
        dist = GaussianDistribution(8, **dict(kw, std_type=std_type))
        with torch.no_grad():
            for p in dist.parameters():
                p.sub_(5.0)                                   # a large PPO step against the std
        dist.update(torch.zeros(4, 8))
        assert bool((dist._distribution.scale > 0).all()) is positive, std_type


def test_stage_diagnostics_from_state():
    torch = _torch()
    from eureka import lift_state

    obj = torch.tensor([[0.5, 0.0, 0.10], [0.5, 0.0, 0.10], [0.5, 0.0, 0.06], [0.5, 0.0, 0.10]])
    ee = obj + torch.tensor([[0.0, 0.0, 0.01], [0.0, 0.0, 0.04], [0.0, 0.0, 0.01], [0.0, 0.0, 0.2]])
    near, held = lift_state.stages(obj, ee, torch.full((4,), 0.055))
    assert near.tolist() == [True, False, True, False]
    assert held.tolist() == [True, True, False, False]       # env 2 is on the table; env 3 not held


def test_isaac_trainer_imports_without_kit_and_pins_the_val_block():
    _torch()
    import importlib

    m = importlib.import_module("eureka.isaac_reward_train")
    assert m.VAL_BLOCK == harness.VAL_BLOCK and m.DEFAULT_TASK == prompts.PRIMITIVES["lift"]["task"]


# =========================================================================== browse (read-only views)
def _finished_run(d):
    """The 8 x 3 fixture loop with the full run and the report, as make_harness leaves it."""
    h, runner, clock = make_harness(d)
    cfg = fixture_cfg()
    for r in (1, 2, 3):
        h.gen(r, cfg, {"proxy_iterations": 10} if r == 1 else None)
        h.train(r)
    h.select()
    h.full()
    return h, h.report()


def _tree_digest(root: Path) -> dict:
    return {str(p.relative_to(root)): sha256_text(p.read_text()) for p in sorted(root.rglob("*")) if p.is_file()}


def test_browse_lists_and_verifies_every_cache_record_without_writing():
    with tempfile.TemporaryDirectory() as d:
        h, rep = _finished_run(d)
        before = _tree_digest(h.root)
        rows = browse.cache_listing(h.root)
        assert len(rows) == len({c["cache_key"] for c in rep["cache"]}) and rows, len(rows)
        assert all(r["verified"] and not r["problem"] for r in rows), [r["problem"] for r in rows]
        assert {r["provider"] for r in rows} == {"fixture"} and {r["first_run"] for r in rows} == {"lift-t1"}
        assert all(len(r["key"]) == 64 and r["params"]["temperature"] == 1.0 and r["prompt_chars"] > 100 for r in rows)
        rec = browse.record(h.root, rows[0]["key"])
        assert sha256_text(rec["response_text"]) == rows[0]["response_sha256"]
        raises(KeyError, browse.record, h.root, "0" * 64)
        browse.run_cache_check(h.root, "lift-t1")
        browse.candidate_rows(h.root, "lift-t1")
        browse.reflection_tables(h.root, "lift-t1")
        browse.ledger_summary(h.root)
        browse.split_audit(h.root, "lift-t1")
        assert _tree_digest(h.root) == before          # nothing was written or touched


def test_browse_flags_a_tampered_record_and_a_swapped_reward_file():
    with tempfile.TemporaryDirectory() as d:
        h, rep = _finished_run(d)
        check = browse.run_cache_check(h.root, "lift-t1")
        assert len(check) == 24
        assert all(r["record_verified"] and r["reward_matches_record"] and r["prompt_matches_record"]
                   and r["model_matches_run"] for r in check)
        assert all(r["reward_file_matches"] in (True, None) for r in check)
        valid = next(r for r in check if r["reward_file_matches"])
        # 1. a reward.py edited after the fact no longer hashes to the candidate's sha256
        rp = h.round_dir(valid["round"]) / f"cand_{valid['index']}" / "reward.py"
        rp.write_text(rp.read_text() + "\n# edited\n")
        again = {(r["round"], r["index"]): r for r in browse.run_cache_check(h.root, "lift-t1")}
        assert again[(valid["round"], valid["index"])]["reward_file_matches"] is False
        # 2. a cache record whose reward code was edited is refused, by the listing and by the run check
        cp = h.cache.path(valid["cache_key"])
        rec = json.loads(cp.read_text())
        rec["reward_code"] = rec["reward_code"] + "\n# edited\n"
        cp.write_text(json.dumps(rec))
        bad = [r for r in browse.cache_listing(h.root) if not r["verified"]]
        assert [r["key"] for r in bad] == [valid["cache_key"]] and "reward_sha256" in bad[0]["problem"]
        hit = [r for r in browse.run_cache_check(h.root, "lift-t1") if r["cache_key"] == valid["cache_key"]]
        assert hit and all(r["record_found"] and not r["record_verified"] and r["problem"] for r in hit)
        raises(CacheCorrupt, browse.record, h.root, valid["cache_key"])
        assert any("reward_sha256" in p for p in browse.split_audit(h.root, "lift-t1"))


def test_browse_candidate_rows_and_reflection_tables_match_the_report():
    with tempfile.TemporaryDirectory() as d:
        h, rep = _finished_run(d)
        rows = browse.candidate_rows(h.root, "lift-t1")
        assert len(rows) == 24 and {r["round"] for r in rows} == {1, 2, 3}
        by = {(r["round"], r["index"]): r for r in rows}
        for rd in rep["rounds"]:
            for c in rd["candidates"]:
                row = by[(rd["round"], c["index"])]
                assert row["status"] == c["status"] and row["reward_sha256"] == c["reward_sha256"]
                assert row.get("successes") == c.get("val_successes")
                assert row["best_of_round"] == (c["index"] == rd["best"])
        assert sum(r["best_of_round"] for r in rows) == 3
        tables = browse.reflection_tables(h.root, "lift-t1")
        assert sorted(tables) == [1, 2, 3] and all("| # | reward sha256 | status |" in t for t in tables.values())
        assert tables[1].count("\n") == 2 + 8              # header + rule + all 8 candidates
        assert browse.reflection_prompt_carries_table(h.root, "lift-t1", 2)
        assert browse.reflection_prompt_carries_table(h.root, "lift-t1", 3)
        (h.round_dir(1) / "cand_0" / "result.json").write_text(json.dumps({"ok": False, "error": "timed out"}))
        assert not browse.reflection_prompt_carries_table(h.root, "lift-t1", 2)   # the prompt predates the edit


def test_browse_ledger_summary_splits_the_cap_per_run():
    with tempfile.TemporaryDirectory() as d:
        h, rep = _finished_run(d)
        h.ledger.append({"primitive": "lift", "run": "lift-other", "phase": "proxy", "unit": "x",
                         "started_utc": "2099-01-01T00:00:00Z", "gpu_s": 3600.0, "usd": 0.0})
        h.ledger.append({"primitive": "push", "run": "push-1", "phase": "proxy", "unit": "x",
                         "started_utc": "2099-01-01T00:00:00Z", "gpu_s": 7200.0, "usd": 0.0})
        s = browse.ledger_summary(h.root, "lift", cap=12.0)
        assert [r["run"] for r in s["runs"]] == ["lift-t1", "lift-other"]
        assert abs(sum(r["gpu_hours_run"] for r in s["runs"]) - s["gpu_hours_primitive_total"]) < 1e-3
        assert abs(s["gpu_hours_primitive_total"] - (rep["accounting"]["gpu_hours_primitive_total"] + 1.0)) < 1e-3
        assert s["within_cap"] and abs(s["share_of_cap"] - s["gpu_hours_primitive_total"] / 12.0) < 1e-9
        assert not browse.ledger_summary(h.root, "lift", cap=1.0)["within_cap"]
        assert browse.ledger_summary(h.root, "push")["gpu_hours_primitive_total"] == 2.0


def test_browse_equal_steps_compares_at_the_stock_budget_and_keeps_the_like_for_like_flag():
    with tempfile.TemporaryDirectory() as d:
        h, rep = _finished_run(d)
        e = browse.equal_steps(rep)
        assert e["equal_env_steps"] and e["env_steps_eureka"] == e["env_steps_stock"] == 147_456_000
        assert e["eureka"]["episodes"] == e["stock"]["episodes"] == 50 and e["eval_seed"] == 1000
        assert e["stock"]["successes"] == 49 and e["stock"]["ppo_std_type"] == "scalar"
        assert e["like_for_like"] == rep["ppo_std_type"]["like_for_like"]
        assert e["stock_same_trainer_proxy"] is None
        assert e["wilson_intervals_separated"] is False          # 47/50 vs 49/50 overlap
        zero = json.loads(json.dumps(rep))
        zero["full"]["eval"].update(successes=0, success_rate=0.0, wilson95=[0.0, 0.071])
        assert browse.equal_steps(zero)["wilson_intervals_separated"] is True
        short = json.loads(json.dumps(rep))
        short["full"]["train"]["env_steps"] = 73_728_000
        assert browse.equal_steps(short)["equal_env_steps"] is False
        none = json.loads(json.dumps(rep))
        none["full"] = None
        assert browse.equal_steps(none)["eureka"] is None and not browse.equal_steps(none)["equal_env_steps"]


def test_browse_split_audit_is_clean_on_val_and_names_every_test_split_leak():
    with tempfile.TemporaryDirectory() as d:
        h, rep = _finished_run(d)
        assert browse.split_audit(h.root, "lift-t1") == []
        assert [browse.split_of_seed(s) for s in (0, 1_000_000, 2_000_000, 3_000_000, 5_999_999)] == \
            ["train", "val", "calib", "test_id", "test_compound"]
        raises(ValueError, browse.split_of_seed, 6_000_000)
        rj = h.run_dir / "run.json"
        run = json.loads(rj.read_text())
        # 1. the run declares a test split
        rj.write_text(json.dumps({**run, "split": "test_id"}))
        assert any("declares split 'test_id'" in p for p in browse.split_audit(h.root, "lift-t1"))
        # 2. the fitness seed sits in a test block
        rj.write_text(json.dumps({**run, "params": {**run["params"], "val_seed": 3_000_007}}))
        assert any("test_id block" in p for p in browse.split_audit(h.root, "lift-t1"))
        rj.write_text(json.dumps(run))
        # 3. a candidate was scored on a test-block seed
        res = h.round_dir(2) / "cand_1" / "result.json"
        keep = res.read_text()
        r = json.loads(keep)
        r["val"] = {**r["val"], "split": "val", "seed": 4_000_000}
        res.write_text(json.dumps(r))
        assert any("round 2 candidate 1 was scored" in p for p in browse.split_audit(h.root, "lift-t1"))
        res.write_text(keep)
        # 4. a prompt names a test split
        pp = h.round_dir(3) / "prompt.json"
        msgs = json.loads(pp.read_text())
        msgs[-1]["content"] += "\nNow do it for the test_shift tasks."
        pp.write_text(json.dumps(msgs))
        assert any("round 3 prompt" in p and "test-split" in p for p in browse.split_audit(h.root, "lift-t1"))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = skipped = 0
    for fn in tests:
        try:
            fn()
        except Skip as exc:
            skipped += 1
            print(f"  skip  {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback

            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        else:
            print(f"  ok    {fn.__name__}")
    print(f"\neureka offline: {failed} failed, {len(tests) - failed - skipped} passed, {skipped} skipped")
    sys.exit(1 if failed else 0)
