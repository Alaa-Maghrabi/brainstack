#!/usr/bin/env python3
"""Execute notebooks headless with nbclient (inside brainstack-notebooks).

    run_notebooks.py [--out DIR] [--archive] [--timeout SEC] [--no-verify-strip] [NB ...]

With no NB it runs every notebooks/*.ipynb (top level; templates/ is not run). Each
notebook is checked against the house rules first (rules(), below), then executed with
its own directory as the working directory, so `import _common` works. The SOURCE file
is never written: the executed copy goes to --out (default: a temp dir), and with
--archive also to the NAS through _common.archive_executed_notebook. Any cell error, a
rule violation or a notebook that still carries outputs (`nbstripout --verify`) fails
the run. FAST unless NB_FULL=1 is in the environment.

Prints one "  ok <name> (<s> s)" / "  FAIL <name>: why" line per notebook and a
"notebooks: N failed, M passed" summary; exit 1 if anything failed or nothing ran.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common  # noqa: E402

# What the opening markdown cell must state (notebooks/README.md, "Rules").
HEADER_FIELDS = ("Architecture part", "PLAN.md", "Pass looks like", "Runtime", "GPU")
FAST_LIMIT_S = 120.0


def rules(nb: dict) -> list[str]:
    """House-rule violations that can be read off the file ([] when it complies)."""
    cells = nb.get("cells", [])
    if not cells:
        return ["the notebook has no cells"]
    problems = []
    first = cells[0]
    text = "".join(first.get("source", []))
    if first.get("cell_type") != "markdown":
        problems.append("the first cell is not markdown")
    else:
        missing = [f for f in HEADER_FIELDS if f.lower() not in text.lower()]
        if missing:
            problems.append(f"the opening cell does not state: {', '.join(missing)}")
    code = [c for c in cells if c.get("cell_type") == "code"]
    if not code:
        problems.append("there is no code cell")
    elif "assert" not in "".join(code[-1].get("source", [])):
        problems.append("the last code cell has no assert")
    if code and not any("_common" in "".join(c.get("source", [])) for c in code):
        problems.append("no cell imports _common")
    return problems


def execute(path: Path, out_dir: Path, timeout: int) -> Path:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    try:
        client.execute()
    finally:
        out_dir.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, out_dir / path.name)   # kept on failure too: the traceback is in it
    return out_dir / path.name


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("notebooks", nargs="*")
    ap.add_argument("--out", help="directory for the executed copies (default: a temp dir)")
    ap.add_argument("--archive", action="store_true", help="also copy each executed notebook to the NAS")
    ap.add_argument("--timeout", type=int, default=None, help="per-cell timeout, seconds")
    ap.add_argument("--no-verify-strip", action="store_true")
    args = ap.parse_args(argv)

    paths = [Path(p).resolve() for p in args.notebooks] or sorted(HERE.glob("*.ipynb"))
    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="nb-executed-"))
    timeout = args.timeout or (3600 if _common.is_full() else int(FAST_LIMIT_S))
    print(f"notebooks: mode={_common.mode()} device={_common.DEVICE} cell timeout={timeout}s "
          f"executed copies -> {out_dir}")
    failed = passed = 0
    for path in paths:
        t0 = time.monotonic()
        try:
            if not path.is_file():
                raise FileNotFoundError(f"{path} does not exist")
            problems = rules(json.loads(path.read_text(encoding="utf-8")))
            if problems:
                raise ValueError("rules: " + "; ".join(problems))
            if not args.no_verify_strip:
                # On a copy: nbstripout opens its argument read-write even for --verify,
                # and the tree is mounted read-only in `make notebooks.test`.
                with tempfile.TemporaryDirectory() as tmp:
                    copy = Path(tmp) / path.name
                    copy.write_bytes(path.read_bytes())
                    verify = subprocess.run([sys.executable, "-m", "nbstripout", "--verify", str(copy)],
                                            capture_output=True, text=True)
                if verify.returncode != 0:
                    tail = (verify.stderr or verify.stdout).strip().splitlines()[-1:]
                    raise ValueError("nbstripout --verify failed on the source file (make notebooks.strip): "
                                     + " ".join(tail))
            executed = execute(path, out_dir, timeout)
            took = time.monotonic() - t0
            if not _common.is_full() and took > FAST_LIMIT_S:
                raise TimeoutError(f"FAST mode took {took:.0f} s (> {FAST_LIMIT_S:.0f} s)")
            where = f" -> {_common.archive_executed_notebook(executed)}" if args.archive else ""
            print(f"  ok    {path.name} ({took:.1f} s){where}")
            passed += 1
        except Exception as exc:  # noqa: BLE001 — every failure is reported, then counted
            failed += 1
            detail = str(exc).strip().splitlines()
            print(f"  FAIL  {path.name}: {exc.__class__.__name__}: " + "\n        ".join(detail[-12:]))
    print(f"notebooks: {failed} failed, {passed} passed")
    return 1 if failed or not passed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
