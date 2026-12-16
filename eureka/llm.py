"""LLM-agnostic client for the Eureka harness (DECISIONS.md D2, PLAN.md section 3 rule 7).

Which LLM writes the rewards is resolved from the environment, never hard-coded:

  EUREKA_LLM_PROVIDER    anthropic | openai  (hosted: Alaa sets model + spending cap,
                                              PLAN.md 12.3 #4)
                         local                (the lab's llama-server on :8402 of the 5090)
                         lab                  (the lab LLM server named by the RoboLab config,
                                              DECISIONS.md D40: Qwen4-35B-A3B on the Precision)
                         fixture              (recorded replies, offline tests only)
  EUREKA_LLM_MODEL       pinned model id (hosted: required; "-latest"-style aliases refused)
  EUREKA_LLM_BASE_URL    override the endpoint (local default http://127.0.0.1:8402)
  EUREKA_LLM_API_KEY_ENV name of the env var that holds the API key (hosted; the key
                         itself is read at call time and is never stored or logged)
  EUREKA_LLM_SPEND_CAP_USD, EUREKA_LLM_USD_PER_MTOK_IN, EUREKA_LLM_USD_PER_MTOK_OUT
                         hosted only, all required: the hard spending cap and the prices
                         the harness meters token usage with.
  EUREKA_LLM_FIXTURES    fixture directory (provider=fixture)

Provider ``lab`` (D40, amends D16 for LLM inference only): URL, model id and key come from
``ROBOLAB_LLM_URL`` / ``ROBOLAB_LLM_MODEL`` / ``ROBOLAB_LLM_KEY`` in the environment, else
from the lab config file (``EUREKA_LAB_LLM_CONF``, default ``~/.config/robolab/llm.env``).
The key is read at call time, sent only as a bearer header, and never stored, logged or
written to a run record. A loopback URL is refused: the lab provider never falls back to an
LLM on this desktop's GPU. An unreachable or rate-limited server is waited for and retried
(``EUREKA_LLM_WAIT_S``, default 7200 s per call) instead of failing over. Its generation
time is wall-clock on another machine, so it books 0 GPU-hours (the ledger keeps its wall
time apart).

D2 + D10: with no hosted provider set, the harness falls back to the local LLM and tags
runs ``llm=local-<model>``. D2 started that fallback on 2026-11-18 12:00; D10
(2026-11-17) moved the start to 2026-11-17, so before that date ``gen`` still refuses.
The local model id is read from the server (``/v1/models``) and pinned into the run record.

Thinking models (the lab's Qwen3.8 on :8402): the local request always carries
``chat_template_kwargs: {enable_thinking: <params["enable_thinking"]>}`` (harness default
False). With thinking on, the model spent the whole max_tokens in ``reasoning_content``
and returned ``content: ""`` with ``finish_reason: "length"`` (t_b3e588cb round 1).
The flag is a sampling parameter, so it is part of the cache key.

Bad replies are errors, never cached: empty content, or a reply cut off by the token
limit (OpenAI-style ``finish_reason: "length"``, Anthropic ``stop_reason: "max_tokens"``)
raises ``LLMBadReply``; the harness logs it and leaves that candidate for a retry.

Outbound guard (rule 7 + rule 4): ``check_outbound`` refuses any prompt that mentions
a test split, looks like a credential, an e-mail address, a home path or a LAN
address. The harness runs it on every prompt before any call (cache hits included).
"""

from __future__ import annotations

import json
import os
import re
import time
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# DECISIONS.md D10 (2026-11-17) amends D2's start time (was 2026-11-18 12:00); lab local time.
LOCAL_FALLBACK_AT = datetime(2026, 11, 17, 0, 0)
LOCAL_BASE_URL = "http://127.0.0.1:8402"
HOSTED = ("anthropic", "openai")
# Lab-run llama-servers (no spend): both get the thinking switch; only "local" holds the 5090.
LAB_SERVED = ("local", "lab")
LAB_CONF_DEFAULT = "~/.config/robolab/llm.env"
LAB_WAIT_S_DEFAULT = 7200.0
RETRY_HTTP = {408, 425, 429, 500, 502, 503, 504}
DEFAULT_BASE = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com"}
DEFAULT_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}

OUTBOUND_FORBIDDEN = [
    (re.compile(r"test[_ ]?(id|shift|compound)\b", re.I), "a test-split name"),
    (re.compile(r"\btest[_ ]split", re.I), "a test-split reference"),
    (re.compile(r"PREREGISTRATION|paper/|abstract\.tex", re.I), "unpublished paper/prereg text"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{20,}|"
                r"gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"), "a credential-like token"),
    (re.compile(r"(api[_-]?key|password|passwd|secret|authorization|bearer)\s*[:=]", re.I),
     "a credential assignment"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "a private key"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "an e-mail address"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+"), "a home-directory path"),
    (re.compile(r"\b(192\.168|10\.10)\.\d{1,3}\.\d{1,3}\b"), "a LAN address"),
]


class LLMNotConfigured(RuntimeError):
    pass


class OutboundRefused(RuntimeError):
    pass


class LLMBadReply(RuntimeError):
    """The call returned, but not a usable reply (empty, or cut off by the token limit).
    Never cached; ``info`` carries the diagnostics (finish reason, sizes, usage)."""

    def __init__(self, msg: str, info: dict):
        super().__init__(msg)
        self.info = info


TRUNCATED = {"length", "max_tokens"}


def check_reply(text: str, finish: str | None, reasoning_chars: int = 0, usage: dict | None = None) -> None:
    info = {"finish_reason": finish, "content_chars": len(text), "reasoning_chars": reasoning_chars,
            "usage": usage or {}}
    if finish in TRUNCATED:
        raise LLMBadReply(f"reply cut off by the token limit (finish_reason={finish}, "
                          f"{len(text)} content chars, {reasoning_chars} reasoning chars)", info)
    if not text.strip():
        raise LLMBadReply(f"empty reply content (finish_reason={finish}, {reasoning_chars} reasoning chars)",
                          info)


def check_outbound(messages: list[dict]) -> None:
    for m in messages:
        text = m.get("content", "")
        for pat, what in OUTBOUND_FORBIDDEN:
            hit = pat.search(text)
            if hit:
                raise OutboundRefused(f"prompt ({m.get('role')}) contains {what}: {hit.group(0)[:40]!r}")


def check_pinned(model: str) -> None:
    if not model:
        raise LLMNotConfigured("EUREKA_LLM_MODEL is empty: rule 7 needs a pinned model id")
    if re.search(r"(latest|preview|default)$", model, re.I) or not re.search(r"\d", model):
        raise LLMNotConfigured(f"model id {model!r} is an alias, not a pinned version (rule 7)")


def slug(text: str) -> str:
    base = text.rstrip("/").split("/")[-1]
    base = re.sub(r"\.gguf$", "", base, flags=re.I)
    return re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-").lower() or "unknown"


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str = ""
    api_key_env: str = ""
    llm_tag: str = ""
    spend_cap_usd: float | None = None
    usd_per_mtok_in: float | None = None
    usd_per_mtok_out: float | None = None
    fixtures: str = ""
    model_info: dict = field(default_factory=dict)
    key_source: str = ""          # lab: where the key is read at call time (never the key itself)

    def public(self) -> dict:
        """What may be written to run records / MLflow (no key, ever)."""
        return {"provider": self.provider, "model": self.model, "base_url": self.base_url,
                "llm_tag": self.llm_tag, "spend_cap_usd": self.spend_cap_usd,
                "usd_per_mtok_in": self.usd_per_mtok_in, "usd_per_mtok_out": self.usd_per_mtok_out,
                "model_info": self.model_info}


def _http_json(url: str, body: dict | None = None, headers: dict | None = None,
               timeout: float = 900.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def probe_local(base_url: str = LOCAL_BASE_URL, http=_http_json, headers: dict | None = None) -> dict | None:
    """{id, model_path} of the model llama-server is serving, or None when it is down."""
    kw = {"headers": headers} if headers else {}
    try:
        models = http(base_url.rstrip("/") + "/v1/models", timeout=5.0, **kw)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    data = models.get("data") or models.get("models") or []
    if not data:
        return None
    mid = data[0].get("id") or data[0].get("name") or data[0].get("model")
    info = {"id": mid}
    try:
        props = http(base_url.rstrip("/") + "/props", timeout=5.0, **kw)
        if props.get("model_path"):
            info["model_path"] = Path(props["model_path"]).name   # basename only, no host path
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return info


def _float_env(env, name) -> float:
    try:
        v = float(env.get(name, ""))
    except ValueError:
        raise LLMNotConfigured(f"{name} must be set to a number for a hosted provider (rule 7)") from None
    if v < 0:
        raise LLMNotConfigured(f"{name} must be >= 0")
    return v


def _unquote(v: str) -> str:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        return v[1:-1]
    return v


def lab_settings(env=None) -> dict:
    """{url, model, key, source} of the lab LLM server: ROBOLAB_LLM_* env vars first, then the
    lab config file (KEY=VALUE lines). The caller must not store or print ``key``."""
    env = os.environ if env is None else env
    out = {"url": env.get("ROBOLAB_LLM_URL", ""), "model": env.get("ROBOLAB_LLM_MODEL", ""),
           "key": env.get("ROBOLAB_LLM_KEY", ""), "source": "env"}
    conf = env.get("EUREKA_LAB_LLM_CONF", LAB_CONF_DEFAULT)
    path = Path(os.path.expanduser(conf))
    if path.is_file():
        vals = {}
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):]
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            vals[k.strip()] = _unquote(v)
        for field_, name in (("url", "ROBOLAB_LLM_URL"), ("model", "ROBOLAB_LLM_MODEL"), ("key", "ROBOLAB_LLM_KEY")):
            if not out[field_] and vals.get(name):
                out[field_] = vals[name]
                out["source"] = conf
    return out


def is_loopback(url: str) -> bool:
    host = urllib.parse.urlparse(url).hostname or ""
    return host in ("localhost", "::1", "0.0.0.0") or host.startswith("127.")


def _wait_s(env) -> float:
    try:
        return max(0.0, float(env.get("EUREKA_LLM_WAIT_S", LAB_WAIT_S_DEFAULT)))
    except ValueError:
        raise LLMNotConfigured("EUREKA_LLM_WAIT_S must be a number of seconds") from None


def _resolve_lab(env, model: str, probe, sleep, clock) -> LLMConfig:
    s = lab_settings(env)
    if not s["url"]:
        raise LLMNotConfigured("provider lab: no ROBOLAB_LLM_URL in the environment or the lab config "
                               f"({env.get('EUREKA_LAB_LLM_CONF', LAB_CONF_DEFAULT)})")
    if is_loopback(s["url"]):
        raise LLMNotConfigured(f"provider lab: {s['url']} is this machine; D40 never falls back to the "
                               "5090's LLM (use provider local for that, a separate run)")
    if not s["key"]:
        raise LLMNotConfigured("provider lab: no ROBOLAB_LLM_KEY in the environment or the lab config")
    headers = {"Authorization": "Bearer " + s["key"]}
    deadline = clock() + _wait_s(env)
    delay = 30.0
    while True:
        info = probe(s["url"], headers=headers)
        if info and info.get("id"):
            break
        if clock() + delay > deadline:
            raise LLMNotConfigured(f"lab LLM at {s['url']} is not answering /v1/models (waited "
                                   f"{_wait_s(env):.0f} s; D40: wait for it, never fall back)")
        print(f"eureka: lab LLM at {s['url']} not answering; retrying in {delay:.0f} s", file=sys.stderr)
        sleep(delay)
        delay = min(delay * 2, 300.0)
    served = info["id"]
    for want, what in ((model, "EUREKA_LLM_MODEL"), (s["model"], "ROBOLAB_LLM_MODEL")):
        if want and want != served:
            raise LLMNotConfigured(f"{what}={want!r} but {s['url']} serves {served!r}")
    return LLMConfig(provider="lab", model=served, base_url=s["url"],
                     llm_tag=f"lab-{slug(info.get('model_path') or served)}", model_info=info,
                     key_source=s["source"])


def resolve_config(env=None, now: datetime | None = None, probe=probe_local,
                   sleep=time.sleep, clock=time.time) -> LLMConfig:
    env = os.environ if env is None else env
    now = now or datetime.now()
    provider = env.get("EUREKA_LLM_PROVIDER", "").strip().lower()
    model = env.get("EUREKA_LLM_MODEL", "").strip()
    if provider == "lab":
        return _resolve_lab(env, model, probe, sleep, clock)
    if provider in HOSTED:
        check_pinned(model)
        cap = _float_env(env, "EUREKA_LLM_SPEND_CAP_USD")
        if cap <= 0:
            raise LLMNotConfigured("EUREKA_LLM_SPEND_CAP_USD must be > 0 (Alaa sets the cap, rule 7)")
        return LLMConfig(
            provider=provider, model=model,
            base_url=env.get("EUREKA_LLM_BASE_URL", DEFAULT_BASE[provider]),
            api_key_env=env.get("EUREKA_LLM_API_KEY_ENV", DEFAULT_KEY_ENV[provider]),
            llm_tag=f"hosted-{slug(model)}", spend_cap_usd=cap,
            usd_per_mtok_in=_float_env(env, "EUREKA_LLM_USD_PER_MTOK_IN"),
            usd_per_mtok_out=_float_env(env, "EUREKA_LLM_USD_PER_MTOK_OUT"))
    if provider == "fixture":
        fx = env.get("EUREKA_LLM_FIXTURES", "")
        if not fx or not Path(fx).is_dir():
            raise LLMNotConfigured(f"EUREKA_LLM_FIXTURES={fx!r} is not a directory")
        return LLMConfig(provider="fixture", model=f"fixture-{Path(fx).name}", fixtures=fx,
                         llm_tag=f"fixture-{Path(fx).name}")
    if provider not in ("", "local"):
        raise LLMNotConfigured(f"EUREKA_LLM_PROVIDER={provider!r}: use anthropic, openai, local, lab or fixture")
    if now < LOCAL_FALLBACK_AT:
        raise LLMNotConfigured(
            "no hosted model set (EUREKA_LLM_PROVIDER/EUREKA_LLM_MODEL/EUREKA_LLM_SPEND_CAP_USD) and "
            f"DECISIONS.md D2's local fallback starts {LOCAL_FALLBACK_AT:%Y-%m-%d %H:%M}; "
            "the first real round waits for Alaa's choice (PLAN.md 12.3 #4) until then")
    base = env.get("EUREKA_LLM_BASE_URL", LOCAL_BASE_URL)
    info = probe(base)
    if not info or not info.get("id"):
        raise LLMNotConfigured(f"local LLM at {base} is not answering /v1/models "
                               "(robolab-llm ensure; it is stopped while a --gpu job runs)")
    served = info["id"]
    if model and model != served:
        raise LLMNotConfigured(f"EUREKA_LLM_MODEL={model!r} but {base} serves {served!r}")
    return LLMConfig(provider="local", model=served, base_url=base,
                     llm_tag=f"local-{slug(info.get('model_path') or served)}", model_info=info)


# --------------------------------------------------------------------------- clients
class Client:
    """chat(messages, params) -> {text, usage{in,out}, model_reported, latency_s}."""

    def __init__(self, cfg: LLMConfig, http=_http_json, env=None, sleep=time.sleep, clock=time.time):
        self.cfg = cfg
        self.http = http
        self.env = os.environ if env is None else env
        self.sleep = sleep
        self.clock = clock
        self.calls = 0
        self.retries = 0

    def _key(self) -> str:
        if self.cfg.provider == "lab":
            key = lab_settings(self.env)["key"]       # read at call time, never kept
            if not key:
                raise LLMNotConfigured("provider lab: no ROBOLAB_LLM_KEY in the environment or the lab config")
            return key
        key = self.env.get(self.cfg.api_key_env, "")
        if not key:
            raise LLMNotConfigured(f"{self.cfg.api_key_env} is not set (hosted provider {self.cfg.provider})")
        return key

    def chat(self, messages: list[dict], params: dict) -> dict:
        check_outbound(messages)
        self.calls += 1
        t0 = time.time()
        p = self.cfg.provider
        if p == "fixture":
            out = self._fixture(params)
        elif p == "anthropic":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            body = {"model": self.cfg.model, "max_tokens": int(params["max_tokens"]),
                    "temperature": float(params["temperature"]),
                    "messages": [m for m in messages if m["role"] != "system"]}
            if system:
                body["system"] = system
            r = self.http(self.cfg.base_url.rstrip("/") + "/v1/messages", body,
                          {"x-api-key": self._key(), "anthropic-version": "2023-06-01"})
            blocks = r.get("content", [])
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            u = r.get("usage") or {}
            out = {"text": text, "model_reported": r.get("model"), "finish_reason": r.get("stop_reason"),
                   "reasoning_chars": sum(len(b.get("thinking", "")) for b in blocks if b.get("type") == "thinking"),
                   "usage": {"in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0)}}
        else:   # openai / local: OpenAI-compatible chat completions
            body = {"model": self.cfg.model, "messages": messages,
                    "temperature": float(params["temperature"]),
                    "max_tokens": int(params["max_tokens"])}
            if "top_p" in params:
                body["top_p"] = float(params["top_p"])
            if "seed" in params:
                body["seed"] = int(params["seed"])
            if p in LAB_SERVED:
                # Qwen-style thinking models: off unless the run asks for it (module docstring).
                body["chat_template_kwargs"] = {"enable_thinking": bool(params.get("enable_thinking", False))}
            url = self.cfg.base_url.rstrip("/") + "/v1/chat/completions"
            if p == "lab":
                r = self._post_waiting(url, body)
            else:
                headers = {"Authorization": "Bearer " + self._key()} if p == "openai" else {}
                r = self.http(url, body, headers)
            ch = (r.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            text = msg.get("content") or ""
            u = r.get("usage") or {}
            out = {"text": text, "model_reported": r.get("model"), "finish_reason": ch.get("finish_reason"),
                   "reasoning_chars": len(msg.get("reasoning_content") or ""),
                   "usage": {"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)}}
        out["latency_s"] = round(time.time() - t0, 3)
        # Empty or token-limit-truncated replies raise LLMBadReply: never returned, never cached.
        check_reply(out["text"], out.get("finish_reason"), out.get("reasoning_chars", 0), out.get("usage"))
        return out

    def _post_waiting(self, url: str, body: dict) -> dict:
        """POST to the lab server; an unreachable or rate-limited / overloaded server (connection
        errors, timeouts, HTTP 408/425/429/5xx) is waited for and retried until EUREKA_LLM_WAIT_S
        has passed (D40: never a fallback). Other HTTP errors (401, 400, ...) raise at once.
        The key is read per attempt and never appears in a message."""
        deadline = self.clock() + _wait_s(self.env)
        delay = 30.0
        while True:
            try:
                return self.http(url, body, {"Authorization": "Bearer " + self._key()})
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRY_HTTP:
                    raise RuntimeError(f"lab LLM answered HTTP {exc.code} {exc.reason}") from None
                why = f"HTTP {exc.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                why = type(exc).__name__ + ": " + str(getattr(exc, "reason", exc))[:120]
            if self.clock() + delay > deadline:
                raise RuntimeError(f"lab LLM at {self.cfg.base_url} still failing after "
                                   f"{_wait_s(self.env):.0f} s ({why}); D40: no fallback")
            self.retries += 1
            print(f"eureka: lab LLM {why}; retrying in {delay:.0f} s", file=sys.stderr)
            self.sleep(delay)
            delay = min(delay * 2, 300.0)

    def _fixture(self, params: dict) -> dict:
        files = sorted(Path(self.cfg.fixtures).glob("*.txt"))
        if not files:
            raise LLMNotConfigured(f"no *.txt replies in {self.cfg.fixtures}")
        f = files[int(params.get("sample", 0)) % len(files)]
        return {"text": f.read_text(), "model_reported": self.cfg.model, "finish_reason": "stop",
                "usage": {"in": 0, "out": 0}}

    def cost_usd(self, usage: dict) -> float:
        if self.cfg.provider not in HOSTED:
            return 0.0
        return (usage.get("in", 0) * (self.cfg.usd_per_mtok_in or 0.0)
                + usage.get("out", 0) * (self.cfg.usd_per_mtok_out or 0.0)) / 1e6
