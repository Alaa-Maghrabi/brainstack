"""The architecture contract the toy stand-ins and the real modules both meet (PLAN.md §4.5-4.7).

Notebooks 07-09 test the architecture on TOY modules (``synergy/toy_executor.py``,
``toy_decision.py``, ``toy_forward.py``). Each notebook also has a REAL MODULE section
that runs the SAME checks on the real module once it exists. This file is the seam:

* the three interfaces, as ``typing.Protocol`` classes (what a check may call);
* ``load_real(part)``: find the real module's notebook entry point, or say why not;
* ``text_scoring_violations``: the "no text / LLM scoring in the method path" check
  (PLAN.md §4.6: the decision model never scores primitives through text).

REAL MODULE ENTRY POINTS. A real module becomes visible to its notebook by providing
a zero-argument function (default locations in ``REAL_ENTRY``; override with the env
var ``BRAINSTACK_REAL_<PART>="package.module:function"``):

``executor``       -> ``(field, probe)``: a ``VelocityField`` and a
                      ``toy_executor.FusionProbe`` naming an observation, two primitives
                      that act on different action axes, and a corrective primitive.
``selector``       -> ``{"model": Selector, "calib": data, "val": data, "sources": [paths]}``
                      where ``data`` has ``"X"`` (float features) and ``"active"``
                      (multi-hot, ``primitives.VOCAB`` order) and ``sources`` are the
                      python files on the method path (scanned for text scoring).
``forward_model``  -> ``{"model": ForwardModel, "scale": per-dim residual std,
                      "calib": [episodes], "val_nominal": [episodes],
                      "val_failures": [episodes]}`` with ``toy_forward.Episode`` items.
``loop``           -> ``{"nominal": [runs], "failures": {correction: [runs]}, "env": str}``
                      with ``toy_loop.LoopRun`` items: the whole loop (real selector,
                      executor and forward model) on Isaac Lab, privileged state, ``val``
                      episodes, the same induced failures under each of
                      ``toy_loop.CORRECTIONS``. The entry point READS finished runs (the
                      GPU job wrote them); it never boots a simulator in the kernel.

Data handed over by an entry point must come from train / val / calib only: the
notebooks call the test-split guard, and no entry point may read ``test_*`` before
PREREGISTRATION.md is approved (DECISIONS.md D11).

Pure stdlib + numpy.
"""

from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

PARTS = ("executor", "selector", "forward_model", "loop")
REAL_ENTRY = {
    "loop": "synergy.loop:notebook_probe",                  # the three real modules on Isaac Lab (notebook 10)
    "executor": "synergy.executor:notebook_probe",          # Pilot B (PLAN.md §9.3)
    "selector": "synergy.selector:notebook_probe",          # Pilot C (PLAN.md §9.4)
    "forward_model": "synergy.forward_model:notebook_probe",  # late Phase 1 (PLAN.md §4.7)
}


@runtime_checkable
class VelocityField(Protocol):
    """The executor's flow field v(a_tau, tau | o, k, theta) (PLAN.md §4.5).

    ``a``: (N, action_dim) noisy actions at flow time ``tau`` in [0, 1); ``k``: a
    primitive name, or ``None`` for the null condition (the field learned through
    condition dropout); ``theta``: that primitive's parameters; ``obs``: the
    observation (the toy ignores it). Returns (N, action_dim)."""

    action_dim: int

    def velocity(self, a: np.ndarray, tau: float, k: str | None, theta: Any, obs: Any = None) -> np.ndarray: ...


@runtime_checkable
class Selector(Protocol):
    """The decision model (PLAN.md §4.6). ``predict(X)`` takes float features (N, F) and
    returns at least ``{"p_active": (N, K)}`` with one probability per primitive in
    ``primitives.VOCAB`` order; the toy also returns ``weights``, ``params``,
    ``p_postcond``, ``p_failing`` and ``p_done``."""

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]: ...


@runtime_checkable
class ForwardModel(Protocol):
    """The latent forward model (PLAN.md §4.7): next latent from the current latent
    (N, Z) and the action chunk (N, H * action_dim)."""

    def predict(self, z: np.ndarray, action_chunk: np.ndarray) -> np.ndarray: ...


# --------------------------------------------------------------------------- real modules
class NotReady(RuntimeError):
    """Raised by a real module's entry point when its code exists but what the notebook
    needs does not yet (no trained checkpoint, no finished run). ``load_real`` turns it
    into a SKIP that names the reason. It is for "not built yet" only: a broken module
    must raise something else."""


def entry_point(part: str) -> str:
    if part not in PARTS:
        raise KeyError(f"unknown part {part!r}; one of {PARTS}")
    return os.environ.get(f"BRAINSTACK_REAL_{part.upper()}") or REAL_ENTRY[part]


def load_real(part: str) -> tuple[Any, str]:
    """``(result, message)``. ``result`` is what the real module's entry point returned,
    or ``None`` when the module does not exist yet (the message says which module was
    looked for) or its entry point raised ``NotReady`` (the message says what is
    missing). Nothing else skips: a real module that exists but fails to import, lacks
    the entry point, or raises anything else is an error, not a skip."""
    spec = entry_point(part)
    mod_name, _, func_name = spec.partition(":")
    if not mod_name or not func_name:
        raise ValueError(f"entry point for {part} must be 'package.module:function', got {spec!r}")
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == mod_name or mod_name.startswith(missing + "."):
            return None, (f"SKIP real {part}: module {mod_name!r} does not exist yet "
                          f"(entry point {spec}; see synergy/contract.py)")
        raise
    func = getattr(mod, func_name, None)
    if func is None:
        raise AttributeError(f"real {part}: {mod_name} exists but has no {func_name}() "
                             f"(the notebook entry point, see synergy/contract.py)")
    try:
        result = func()
    except NotReady as exc:
        return None, f"SKIP real {part}: {exc} (entry point {spec}; see synergy/contract.py)"
    return result, f"real {part}: loaded through {spec}"


# --------------------------------------------------------------------------- no text scoring
# Anything that turns the selection into text generation or an LLM / network call.
TEXT_SCORING_MODULES = (
    "transformers", "tokenizers", "sentencepiece", "tiktoken", "openai", "anthropic", "llama_cpp",
    "vllm", "litellm", "langchain", "ollama", "requests", "httpx", "aiohttp", "urllib", "http", "socket",
    "reasoner",
)
TEXT_SCORING_CALLS = ("generate", "chat", "completion", "completions", "tokenize", "encode_text")


def _imports(tree: ast.AST) -> list[tuple[int, str]]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append((node.lineno, node.module))
            out += [(node.lineno, f"{node.module}.{a.name}") for a in node.names]
    return out


def text_scoring_violations(sources, banned_modules=TEXT_SCORING_MODULES,
                            banned_calls=TEXT_SCORING_CALLS) -> list[str]:
    """Static check of the python files on a selector's method path: every import of a
    text / LLM / network module and every call to a generation-style method, as
    ``"file:line: what"`` strings ([] = none). It reads source, so it also catches a
    lazy import inside a function that a run on numeric inputs would never reach."""
    problems = []
    for src in sources:
        path = Path(src)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line, name in _imports(tree):
            parts = name.split(".")
            if any(p in banned_modules for p in parts):
                problems.append(f"{path.name}:{line}: imports {name}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                called = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if called in banned_calls:
                    problems.append(f"{path.name}:{node.lineno}: calls {called}()")
    return problems


def require_numeric(name: str, x) -> np.ndarray:
    """The selector's inputs are numbers (state, embeddings), never strings."""
    arr = np.asarray(x)
    if arr.dtype.kind not in "fiub":
        raise TypeError(f"{name} must be numeric, got dtype {arr.dtype} (text is not a selector input)")
    return arr
