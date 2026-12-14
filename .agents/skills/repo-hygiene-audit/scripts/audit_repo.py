#!/usr/bin/env python3
"""Audit CIE26 3-layer agent setup and repository hygiene (read-only by default)."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")
_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _parse_frontmatter(text: str) -> dict[str, str] | None:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None

    fm: dict[str, str] = {}
    current_key: str | None = None
    for raw in lines[1:end_idx]:
        if not raw.strip():
            continue
        if not raw.startswith((" ", "\t")) and ":" in raw:
            key, val = raw.split(":", 1)
            current_key = key.strip()
            val_clean = val.strip()
            fm[current_key] = "" if val_clean in (">", ">-", "|", "|-") else val_clean
        elif current_key is not None:
            fm[current_key] = (fm[current_key] + " " + raw.strip()).strip()
    return fm


def _check_relative_links(md_path: Path) -> list[str]:
    broken: list[str] = []
    in_code_fence = False
    for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip().startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue
        stripped_code = re.sub(r"`[^`]*`", "", line)
        for match in _LINK_RE.finditer(stripped_code):
            target = match.group(1)
            if target.startswith(("http://", "https://", "mailto:", "file://", "#")):
                continue
            resolved = (md_path.parent / target).resolve()
            if not resolved.exists():
                rel_src = md_path.relative_to(REPO_ROOT)
                broken.append(f"{rel_src}:L{lineno} -> {target}")
    return broken


def _find_junk_artifacts(root: Path) -> tuple[list[Path], list[Path]]:
    junk_files: list[Path] = []
    junk_dirs: list[Path] = []
    for path in root.rglob("*"):
        if ".git" in path.parts:
            continue
        name = path.name
        if path.is_dir() and name == "__pycache__":
            junk_dirs.append(path)
        elif path.is_file() and (
            name in (".DS_Store", "Thumbs.db") or name.endswith(":Zone.Identifier")
        ):
            junk_files.append(path)
    return sorted(junk_files), sorted(junk_dirs)


def _find_tracked_junk(root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return []
    bad: list[str] = []
    for rel in proc.stdout.splitlines():
        if (
            "__pycache__/" in rel
            or rel.endswith(".pyc")
            or rel.endswith(":Zone.Identifier")
            or rel.endswith(".DS_Store")
        ):
            bad.append(rel)
    return bad


def _fmt_table(rows: list[tuple[str, str, str]]) -> str:
    col1 = max(len("Check"), *(len(r[0]) for r in rows))
    col2 = max(len("Status"), *(len(r[1]) for r in rows))
    lines = [
        f"{'Check':<{col1}} | {'Status':<{col2}} | Details",
        f"{'-' * col1}-+-{'-' * col2}-+-{'-' * 40}",
    ]
    for check, status, detail in rows:
        lines.append(f"{check:<{col1}} | {status:<{col2}} | {detail}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit 3-layer agent setup & workspace hygiene.")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove safe OS/cache junk (*:Zone.Identifier, .DS_Store, Thumbs.db, __pycache__)",
    )
    args = parser.parse_args()

    junk_files, junk_dirs = _find_junk_artifacts(REPO_ROOT)
    if args.clean:
        for f in junk_files:
            f.unlink(missing_ok=True)
        for d in junk_dirs:
            shutil.rmtree(d, ignore_errors=True)
        junk_files, junk_dirs = _find_junk_artifacts(REPO_ROOT)

    checks: list[tuple[str, bool, str]] = []

    # 1. AGENTS.md line & size budget
    agents_md = REPO_ROOT / "AGENTS.md"
    if agents_md.is_file():
        n_lines = len(agents_md.read_text(encoding="utf-8").splitlines())
        n_bytes = agents_md.stat().st_size
        ok = n_lines < 100 and n_bytes < 24 * 1024
        checks.append(("AGENTS.md budget (<100L, <24KB)", ok, f"{n_lines} lines, {n_bytes} bytes"))
    else:
        checks.append(("AGENTS.md budget (<100L, <24KB)", False, "AGENTS.md missing"))

    # 2. References present
    refs_dir = REPO_ROOT / ".agents" / "references"
    ref_files = sorted(refs_dir.glob("*.md")) if refs_dir.is_dir() else []
    checks.append(("Shared references (.agents/references/)", len(ref_files) > 0, f"{len(ref_files)} file(s)"))

    # 3. Skills YAML frontmatter & line budget
    skills_dir = REPO_ROOT / ".agents" / "skills"
    skill_dirs = sorted(p for p in skills_dir.iterdir() if p.is_dir()) if skills_dir.is_dir() else []
    skill_errors: list[str] = []
    for sdir in skill_dirs:
        sfile = sdir / "SKILL.md"
        if not sfile.is_file():
            skill_errors.append(f"{sdir.name}: missing SKILL.md")
            continue
        text = sfile.read_text(encoding="utf-8")
        n_lines = len(text.splitlines())
        if n_lines >= 400:
            skill_errors.append(f"{sdir.name}: {n_lines} lines (>=400)")
        fm = _parse_frontmatter(text)
        if fm is None:
            skill_errors.append(f"{sdir.name}: missing YAML frontmatter")
            continue
        name = fm.get("name", "")
        desc = fm.get("description", "")
        if name != sdir.name or not _SKILL_NAME_RE.match(name):
            skill_errors.append(f"{sdir.name}: invalid name '{name}'")
        if len(desc) < 20:
            skill_errors.append(f"{sdir.name}: description too short")
    checks.append(
        (
            "Skills frontmatter & <400L",
            len(skill_dirs) > 0 and not skill_errors,
            f"{len(skill_dirs)} skill(s) valid" if not skill_errors else "; ".join(skill_errors),
        )
    )

    # 4. Relative link integrity across AGENTS.md, references, and skills
    md_targets: list[Path] = []
    if agents_md.is_file():
        md_targets.append(agents_md)
    md_targets.extend(ref_files)
    md_targets.extend(sdir / "SKILL.md" for sdir in skill_dirs if (sdir / "SKILL.md").is_file())
    broken_links: list[str] = []
    for md in md_targets:
        broken_links.extend(_check_relative_links(md))
    checks.append(
        (
            "Relative Markdown links",
            len(broken_links) == 0,
            f"checked {len(md_targets)} files, 0 broken" if not broken_links else f"broken: {broken_links}",
        )
    )

    # 5. OS metadata artifacts & git-tracked junk
    tracked_junk = _find_tracked_junk(REPO_ROOT)
    checks.append(
        (
            "No OS metadata files on disk",
            len(junk_files) == 0,
            "clean" if not junk_files else f"found {[str(p.relative_to(REPO_ROOT)) for p in junk_files]}",
        )
    )
    checks.append(
        (
            "No git-tracked cache/OS junk",
            len(tracked_junk) == 0,
            "clean" if not tracked_junk else f"tracked: {tracked_junk[:5]}",
        )
    )

    # 6. Informational check for untracked __pycache__ dirs (non-fatal unless tracked, cleanable via --clean)
    checks.append(
        (
            "Python __pycache__ dirs on disk",
            True,
            f"{len(junk_dirs)} dir(s) (gitignored; pass --clean to remove)" if junk_dirs else "none",
        )
    )

    rows = [(name, "PASS" if ok else "FAIL", detail) for name, ok, detail in checks]
    print(_fmt_table(rows))
    all_passed = all(ok for _, ok, _ in checks)
    print(f"\nOverall: {'PASS' if all_passed else 'FAIL'} (mode={'clean' if args.clean else 'read-only'})")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
