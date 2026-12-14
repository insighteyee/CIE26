#!/usr/bin/env python3
"""Read-only linter for CIE26 Markdown (.md) and Quarto (.qmd) technical reports."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$")
_LABEL_RE = re.compile(r"\{#((?:fig|tbl|eq)-[A-Za-z0-9_-]+)\b")


def lint_report(report_path: Path) -> list[str]:
    issues: list[str] = []
    text = report_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    in_code_fence = False
    seen_labels: dict[str, int] = {}

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue

        # 1. Verify local image links resolve to existing files (ignore inline code spans)
        line_no_code = re.sub(r"`[^`]*`", "", line)
        for match in _IMAGE_RE.finditer(line_no_code):
            target = match.group(1)
            if target.startswith(("http://", "https://", "data:")):
                continue
            resolved = (report_path.parent / target).resolve()
            if not resolved.is_file():
                issues.append(f"L{lineno}: missing image target '{target}'")

        # 2. Detect raw unescaped '|' inside inline $...$ math within Markdown table rows
        if stripped.startswith("|") and stripped.endswith("|"):
            for math_match in _INLINE_MATH_RE.finditer(line):
                expr = math_match.group(1)
                if re.search(r"(?<!\\)\|", expr):
                    issues.append(
                        f"L{lineno}: unescaped '|' inside table math '${expr}$' (use \\lvert...\\rvert)"
                    )

        # 3. Check duplicate Quarto cross-reference anchors
        for label_match in _LABEL_RE.finditer(line):
            label = label_match.group(1)
            if label in seen_labels:
                issues.append(f"L{lineno}: duplicate anchor '#{label}' (first at L{seen_labels[label]})")
            else:
                seen_labels[label] = lineno

    return issues


def _resolve_target(raw: Path) -> Path:
    if raw.is_absolute():
        return raw
    if (Path.cwd() / raw).exists():
        return (Path.cwd() / raw).resolve()
    return (REPO_ROOT / raw).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Lint .md/.qmd reports for broken images and table-math pipes.")
    parser.add_argument(
        "reports",
        nargs="+",
        type=Path,
        help="Path(s) to .md or .qmd report files",
    )
    args = parser.parse_args()

    all_ok = True
    for raw_path in args.reports:
        path = _resolve_target(raw_path)
        if not path.is_file():
            print(f"FAIL | {raw_path} | file not found")
            all_ok = False
            continue
        issues = lint_report(path)
        try:
            display = str(path.relative_to(REPO_ROOT))
        except ValueError:
            display = str(path)
        if issues:
            all_ok = False
            print(f"FAIL | {display} | {len(issues)} issue(s)")
            for item in issues:
                print(f"     - {item}")
        else:
            print(f"PASS | {display} | images & table-math OK")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
