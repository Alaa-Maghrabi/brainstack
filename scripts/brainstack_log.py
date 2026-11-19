"""Shared logger for brainstack's host-side tools (stdlib only).

The output contract of this project, which this module does not change:

  stdout   results a caller or a test parses — PASS/FAIL/SKIP lines, the `*_OK` marker a
           GPU wrapper greps for, tables. Keep writing those with print().
  stderr   diagnostics for a human or a log collector — this logger.
  files    the durable record: summary.json / report.json on NFS and the MLflow run.

So `get_logger(name)` writes to STDERR only, as

  2026-11-19T10:00:00Z INFO  deps_lock: wrote models/requirements.lock

or, with BRAINSTACK_LOG_FORMAT=json, one JSON object per line (ts, level, logger, msg plus
whatever was passed in `extra={"fields": {...}}`), which is what to set when the output is
shipped somewhere that indexes it. BRAINSTACK_LOG_LEVEL sets the threshold (default INFO).

    from brainstack_log import get_logger
    log = get_logger("deps_lock")
    log.info("wrote %s", path, extra={"fields": {"image": tag, "packages": 42}})

Never pass a secret value to a logger: log the NAME of the variable, not its content.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time

_ROOT = "brainstack"


class _TextFormatter(logging.Formatter):
    converter = time.gmtime

    def format(self, record: logging.LogRecord) -> str:
        stamp = self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ")
        name = record.name.removeprefix(_ROOT + ".")
        line = f"{stamp} {record.levelname:<5} {name}: {record.getMessage()}"
        fields = getattr(record, "fields", None)
        if fields:
            line += " " + " ".join(f"{k}={v}" for k, v in fields.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


class _JsonFormatter(logging.Formatter):
    converter = time.gmtime

    def format(self, record: logging.LogRecord) -> str:
        doc = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name.removeprefix(_ROOT + "."),
            "msg": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            doc.update({k: v for k, v in fields.items() if k not in doc})
        if record.exc_info:
            doc["exc"] = self.formatException(record.exc_info)
        return json.dumps(doc, default=str, ensure_ascii=False)


def _configure() -> logging.Logger:
    root = logging.getLogger(_ROOT)
    if root.handlers:
        return root
    handler = logging.StreamHandler(sys.stderr)
    as_json = os.environ.get("BRAINSTACK_LOG_FORMAT", "text").strip().lower() == "json"
    handler.setFormatter(_JsonFormatter() if as_json else _TextFormatter())
    root.addHandler(handler)
    level = os.environ.get("BRAINSTACK_LOG_LEVEL", "INFO").strip().upper()
    # An unknown level name must not take a tool down: fall back to INFO.
    root.setLevel(level if level in logging.getLevelNamesMapping() else "INFO")
    root.propagate = False
    return root


def get_logger(name: str) -> logging.Logger:
    """A child of the `brainstack` logger, configured once from the environment."""
    return _configure().getChild(name)
