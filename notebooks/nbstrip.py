#!/usr/bin/env python3
"""Strip / check notebook outputs with the stdlib only (host python3, no nbstripout needed).

    nbstrip.py --check    <file|dir>...   exit 1 if any notebook has outputs, execution
                                          counts or run metadata (the `make test` strip check)
    nbstrip.py --in-place <file|dir>...   strip them in place (`make notebooks.strip`)
    nbstrip.py --filter                   stdin -> stripped stdout (the git clean filter,
                                          installed by `make notebooks.gitfilter`)
    nbstrip.py --textconv <file>          stripped notebook on stdout (git diff)

It does what `nbstripout` does by default (drops outputs, execution_count, the run-time
cell metadata, the notebook signature and widget state; renumbers cell ids to "0", "1", ...
so JupyterLab's random ids do not churn the diff) and writes nbformat's own JSON
layout (indent 1, sorted keys), so `nbstripout --verify` in the container agrees with it;
`make notebooks.test` runs that as a cross-check. Directories are searched recursively for
*.ipynb, skipping .ipynb_checkpoints.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CELL_META_DROP = ("collapsed", "scrolled", "ExecuteTime", "execution", "heading_collapsed", "hidden")
NB_META_DROP = ("signature", "widgets")


def strip(nb: dict) -> dict:
    """Return ``nb`` with every output and run trace removed (mutates and returns it)."""
    for key in NB_META_DROP:
        nb.get("metadata", {}).pop(key, None)
    info = nb.get("metadata", {}).get("language_info")
    if isinstance(info, dict) and "name" in info:
        # JupyterLab rewrites this block with the kernel's exact Python version, lexer and
        # exporter on every save, so merely opening a notebook showed up in `git status`.
        # Those are run-time facts, not content: keep the language name only.
        nb["metadata"]["language_info"] = {"name": info["name"]}
    for i, cell in enumerate(nb.get("cells", [])):
        if _wants_ids(nb):
            cell["id"] = str(i)
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        for key in CELL_META_DROP:
            cell.get("metadata", {}).pop(key, None)
    return nb


def _wants_ids(nb: dict) -> bool:
    """nbformat >= 4.5 requires a cell id (older notebooks must not carry one)."""
    return (nb.get("nbformat", 4), nb.get("nbformat_minor", 0)) >= (4, 5)


def dirty_reasons(nb: dict) -> list[str]:
    """Why ``nb`` is not stripped ([] when it is)."""
    reasons = [f"notebook metadata.{k}" for k in NB_META_DROP if k in nb.get("metadata", {})]
    for i, cell in enumerate(nb.get("cells", [])):
        if _wants_ids(nb) and cell.get("id") != str(i):
            reasons.append(f"cell {i}: id {cell.get('id')!r} (stripped ids are 0, 1, 2, ...)")
        if cell.get("cell_type") == "code":
            if cell.get("outputs"):
                reasons.append(f"cell {i}: {len(cell['outputs'])} output(s)")
            if cell.get("execution_count") is not None:
                reasons.append(f"cell {i}: execution_count {cell['execution_count']}")
        reasons += [f"cell {i}: metadata.{k}" for k in CELL_META_DROP if k in cell.get("metadata", {})]
    return reasons


def dumps(nb: dict) -> str:
    return json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def find(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            found += sorted(q for q in p.rglob("*.ipynb") if ".ipynb_checkpoints" not in q.parts)
        elif p.suffix == ".ipynb" and p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"not a notebook or directory: {raw}")
    return found


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("--check", "--in-place", "--filter", "--textconv"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    action, paths = argv[0], argv[1:]
    if action == "--filter":
        sys.stdout.write(dumps(strip(json.loads(sys.stdin.read()))))
        return 0
    if action == "--textconv":
        sys.stdout.write(dumps(strip(json.loads(Path(paths[0]).read_text(encoding="utf-8")))))
        return 0
    try:
        files = find(paths or ["notebooks"])
    except FileNotFoundError as exc:
        print(f"nbstrip: {exc}", file=sys.stderr)
        return 2
    bad = 0
    for path in files:
        nb = json.loads(path.read_text(encoding="utf-8"))
        reasons = dirty_reasons(nb)
        if action == "--check":
            if reasons:
                bad += 1
                print(f"NOT STRIPPED  {path}: {'; '.join(reasons[:4])}"
                      + (f" (+{len(reasons) - 4} more)" if len(reasons) > 4 else ""))
        elif reasons:
            path.write_text(dumps(strip(nb)), encoding="utf-8")
            print(f"stripped  {path}")
    if action == "--check":
        print(f"nbstrip: {bad} not stripped, {len(files) - bad} clean, {len(files)} notebook(s)")
        if not files:
            print("nbstrip: no notebooks found (the check needs at least one)", file=sys.stderr)
            return 1
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
