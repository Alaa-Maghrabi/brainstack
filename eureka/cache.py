"""Reward cache (PLAN.md section 3 rule 7, DECISIONS.md D2).

Every LLM reply that becomes a reward candidate is stored with the exact prompt
(messages), the pinned model id, the sampling parameters and two sha256 hashes:

* ``key``             sha256 of the canonical JSON of {provider, model, messages, params}
                      — the cache key; the same request on a re-run hits it.
* ``response_sha256`` sha256 of the raw reply text.
* ``reward_sha256``   sha256 of the extracted reward code (None when the reply had none).

Records live at ``<root>/<key[:2]>/<key>.json``, written atomically and never
overwritten with different content. ``get`` re-derives the key from the stored
fields, so a hand-edited record is refused instead of silently reused.
Credentials never reach a record: the client's headers are not part of the request
fields that are hashed or stored.

Empty replies are never stored (``put`` refuses them; the client already raises
``llm.LLMBadReply`` for empty or token-limit-truncated replies). A record with an empty
reply written by the pre-fix harness reads as a miss, and the next good reply supersedes
it (the old file is renamed ``<key>.empty-superseded-<t>.json``, not deleted).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable

CACHE_VERSION = 1


class CacheCorrupt(RuntimeError):
    pass


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(provider: str, model: str, messages: list[dict], params: dict) -> str:
    return sha256_text(canonical({"v": CACHE_VERSION, "provider": provider, "model": model,
                                  "messages": messages, "params": params}))


class RewardCache:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self.path(key)
        if not p.exists():
            return None
        rec = json.loads(p.read_text())
        if not rec.get("response_text", "").strip():
            # An empty reply is a failed call, not a reward (t_b3e588cb: records written before
            # the fix). Treat it as a miss; ``put`` supersedes it and keeps it for audit.
            return None
        want = cache_key(rec.get("provider", ""), rec.get("model", ""), rec.get("messages", []),
                         rec.get("params", {}))
        if rec.get("key") != key or want != key:
            raise CacheCorrupt(f"{p}: stored fields hash to {want}, not {key}")
        if sha256_text(rec.get("response_text", "")) != rec.get("response_sha256"):
            raise CacheCorrupt(f"{p}: response_sha256 does not match the stored reply")
        code = rec.get("reward_code")
        if code is not None and sha256_text(code) != rec.get("reward_sha256"):
            raise CacheCorrupt(f"{p}: reward_sha256 does not match the stored reward code")
        return rec

    def put(self, rec: dict) -> Path:
        key = rec["key"]
        if key != cache_key(rec["provider"], rec["model"], rec["messages"], rec["params"]):
            raise CacheCorrupt("record key does not match its request fields")
        if not rec.get("response_text", "").strip():
            raise CacheCorrupt("refusing to cache an empty reply (a failed call is not a reward)")
        p = self.path(key)
        if p.exists():
            old = json.loads(p.read_text())
            if not old.get("response_text", "").strip():
                os.replace(p, p.with_name(f"{key}.empty-superseded-{int(time.time())}.json"))
            elif old.get("response_sha256") != rec.get("response_sha256"):
                raise CacheCorrupt(f"{p} exists with a different reply; refusing to overwrite")
            else:
                return p
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".tmp-", suffix=".json")
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(rec, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
        return p

    def get_or_generate(self, provider: str, model: str, messages: list[dict], params: dict,
                        generate: Callable[[], dict], extract: Callable[[str], str | None],
                        extra: dict | None = None) -> tuple[dict, bool]:
        """(record, hit). ``generate()`` returns {text, usage, model_reported, latency_s}
        and is only called on a miss."""
        key = cache_key(provider, model, messages, params)
        rec = self.get(key)
        if rec is not None:
            return rec, True
        out = generate()
        text = out["text"]
        code = extract(text)
        rec = {
            "cache_version": CACHE_VERSION,
            "key": key,
            "provider": provider,
            "model": model,
            "model_reported": out.get("model_reported"),
            "messages": messages,
            "params": params,
            "response_text": text,
            "response_sha256": sha256_text(text),
            "reward_code": code,
            "reward_sha256": sha256_text(code) if code is not None else None,
            "usage": out.get("usage") or {},
            "latency_s": out.get("latency_s"),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **(extra or {}),
        }
        self.put(rec)
        return rec, False
