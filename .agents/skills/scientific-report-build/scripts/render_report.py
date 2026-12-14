#!/usr/bin/env python3
"""Check Quarto/Typst availability and optionally compile a .qmd report to PDF."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]


def _resolve_target(raw: Path) -> Path:
    if raw.is_absolute():
        return raw
    if (Path.cwd() / raw).exists():
        return (Path.cwd() / raw).resolve()
    return (REPO_ROOT / raw).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Quarto -> Typst report renderer (dry-run by default).")
    parser.add_argument("report", type=Path, help="Path to .qmd report file")
    parser.add_argument(
        "--render",
        action="store_true",
        help="Actually invoke `quarto render <report> --to typst` (default is dry-run readiness check)",
    )
    parser.add_argument(
        "--list-fonts",
        action="store_true",
        help="Print available Typst fonts via `quarto typst fonts`",
    )
    args = parser.parse_args()

    report_path = _resolve_target(args.report)
    if not report_path.is_file():
        print(f"FAIL | Report file not found: {report_path}")
        return 1

    quarto_bin = shutil.which("quarto")
    if quarto_bin is None:
        msg = (
            "Quarto CLI is not installed on PATH. "
            "Fallback: deliver validated Markdown (.md) via check_report.py, "
            "or install Quarto (`conda install -c conda-forge quarto` or https://quarto.org/docs/get-started/)."
        )
        if args.render:
            print(f"FAIL | Cannot render PDF: {msg}")
            return 2
        print(f"WARN | Dry-run readiness: {msg}")
        print(f"PASS | Target file verified: {report_path}")
        return 0

    if args.list_fonts:
        proc = subprocess.run([quarto_bin, "typst", "fonts"], capture_output=True, text=True)
        print(proc.stdout.strip())
        return proc.returncode

    if not args.render:
        print(f"PASS | Dry-run OK: quarto={quarto_bin}, target={report_path}")
        print(f"     | Run with --render to execute: quarto render {report_path.name} --to typst")
        return 0

    proc = subprocess.run(
        [quarto_bin, "render", str(report_path.name), "--to", "typst"],
        cwd=report_path.parent,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"FAIL | quarto render exited with {proc.returncode}")
        if proc.stderr:
            print(proc.stderr.strip())
        return proc.returncode

    pdf_path = report_path.with_suffix(".pdf")
    print(f"PASS | Rendered Typst PDF: {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
