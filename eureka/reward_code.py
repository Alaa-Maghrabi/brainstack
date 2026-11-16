"""Extract, check and compile an LLM-written reward function.

Contract (stated in the prompt, eureka/prompts.py)::

    def compute_reward(s: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]

returns the total reward, shape (num_envs,), and a dict of named components, each
(num_envs,). Only ``torch`` and ``math`` are available.

The static check is a guard against obvious misuse (imports, file/process access,
dunder tricks), NOT a security sandbox: candidates run inside the Isaac Lab
container, never on the host. ``extract`` and ``validate`` are stdlib only;
``compile_reward`` needs torch (in-image).
"""

from __future__ import annotations

import ast
import re

ENTRY = "compute_reward"
ALLOWED_IMPORTS = {"torch", "math"}
FORBIDDEN_NAMES = {
    "exec", "eval", "compile", "open", "__import__", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "input", "breakpoint", "exit", "quit", "memoryview", "help",
}
SAFE_BUILTINS = (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len",
    "list", "max", "min", "pow", "range", "round", "set", "sorted", "str", "sum", "tuple",
    "zip", "ValueError", "RuntimeError", "KeyError", "TypeError",
)

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract(text: str) -> str | None:
    """The reward code in an LLM reply, or None. Takes the LAST fenced block that
    defines ``compute_reward`` (replies often quote the old function first)."""
    text = _THINK.sub("", text)
    blocks = [b for b in _FENCE.findall(text) if f"def {ENTRY}" in b]
    if blocks:
        code = blocks[-1]
    else:
        i = text.find(f"def {ENTRY}")
        if i < 0:
            return None
        code = text[i:]
    code = code.strip("\n")
    return code.rstrip() + "\n"


def validate(code: str) -> list[str]:
    """Problems with the code; an empty list means it may be run."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error line {exc.lineno}: {exc.msg}"]
    errors: list[str] = []
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == ENTRY]
    if len(entries) != 1:
        errors.append(f"expected exactly one top-level def {ENTRY}, found {len(entries)}")
    else:
        a = entries[0].args
        npos = len(a.posonlyargs) + len(a.args)
        if npos != 1 or a.vararg or a.kwarg or a.kwonlyargs:
            errors.append(f"{ENTRY} must take exactly one argument (the state dict)")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign,
                                 ast.AnnAssign, ast.Expr)):
            errors.append(f"line {node.lineno}: top-level {type(node).__name__} not allowed")
        if isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant):
            errors.append(f"line {node.lineno}: top-level expression not allowed")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
            if bad:
                errors.append(f"line {node.lineno}: import of {', '.join(bad)} not allowed")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                errors.append(f"line {node.lineno}: from-import of {node.module} not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            errors.append(f"line {node.lineno}: use of {node.id} not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            errors.append(f"line {node.lineno}: private/dunder attribute .{node.attr} not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await,
                               ast.ClassDef)):
            errors.append(f"line {node.lineno}: {type(node).__name__} not allowed")
    return errors


def compile_reward(code: str):
    """The checked ``compute_reward`` callable (needs torch: in-image only)."""
    import builtins
    import math

    import torch

    errors = validate(code)
    if errors:
        raise ValueError("invalid reward code: " + "; ".join(errors))

    def _import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if name.split(".")[0] not in ALLOWED_IMPORTS or level:
            raise ImportError(f"import of {name} not allowed in a reward")
        return __import__(name, globals, locals, fromlist, level)

    safe = {k: getattr(builtins, k) for k in SAFE_BUILTINS}
    safe["__import__"] = _import
    ns = {"__builtins__": safe, "torch": torch, "math": math, "__name__": "eureka_reward"}
    exec(compile(code, "<eureka-reward>", "exec"), ns)  # noqa: S102 — checked above, runs in-container
    return ns[ENTRY]
