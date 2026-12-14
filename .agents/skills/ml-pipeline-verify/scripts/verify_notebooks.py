#!/usr/bin/env python3
"""Validate Jupyter notebooks in CIE26 coursework directories (read-only by default)."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parents[4]


def _check_notebook(nb_path: Path, execute: bool = False) -> tuple[bool, str]:
    try:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid JSON: {exc}"

    cells = data.get("cells")
    if not isinstance(cells, list) or not cells:
        return False, "no cells found"

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    syntax_errors = 0
    for idx, cell in enumerate(code_cells, start=1):
        src_lines = cell.get("source", [])
        src = "".join(src_lines) if isinstance(src_lines, list) else str(src_lines)
        # Strip Jupyter line/cell magics and shell escapes before AST parsing
        cleaned = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith(("%", "!"))
        )
        try:
            ast.parse(cleaned)
        except SyntaxError:
            syntax_errors += 1

    if syntax_errors:
        return False, f"{len(code_cells)} code cells, {syntax_errors} syntax error(s)"

    if execute:
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--output-dir",
                tmpdir,
                str(nb_path),
            ]
            proc = subprocess.run(cmd, cwd=nb_path.parent, capture_output=True, text=True)
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
                return False, f"execution failed: {err_tail[0] if err_tail else proc.returncode}"
        return True, f"{len(cells)} cells ({len(code_cells)} code), executed OK"

    return True, f"{len(cells)} cells ({len(code_cells)} code), syntax OK"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit CIE26 Jupyter notebooks (read-only by default).")
    parser.add_argument(
        "targets",
        nargs="*",
        type=Path,
        help="Notebook files or directories to audit (defaults to ex1/ and ex2/ under repo root)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute notebooks headlessly into a temp directory via jupyter nbconvert",
    )
    args = parser.parse_args()

    search_roots = args.targets if args.targets else [REPO_ROOT / "ex1", REPO_ROOT / "ex2"]
    notebooks: list[Path] = []
    for target in search_roots:
        resolved = target if target.is_absolute() else (Path.cwd() / target)
        if not resolved.exists():
            resolved = REPO_ROOT / target
        if resolved.is_file() and resolved.suffix == ".ipynb":
            notebooks.append(resolved.resolve())
        elif resolved.is_dir():
            notebooks.extend(
                sorted(p.resolve() for p in resolved.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
            )

    if not notebooks:
        print("FAIL | No .ipynb notebooks found.")
        return 1

    all_ok = True
    for nb in notebooks:
        ok, detail = _check_notebook(nb, execute=args.execute)
        all_ok = all_ok and ok
        try:
            rel = str(nb.relative_to(REPO_ROOT))
        except ValueError:
            rel = str(nb)
        print(f"{'PASS' if ok else 'FAIL'} | {rel:<45s} | {detail}")

    print(f"\nOverall: {'PASS' if all_ok else 'FAIL'} ({len(notebooks)} notebook(s))")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
