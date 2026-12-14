---
name: repo-hygiene-audit
description: >-
  Audits CIE26 repository hygiene and validates the 3-layer agent architecture
  (AGENTS.md line budget, SKILL.md frontmatter and line limits, relative links,
  and OS/cache artifact checks). Use after creating or editing AGENTS.md,
  references, or skills, or before committing changes to verify repo cleanliness.
compatibility: Requires conda env cie26 (Python 3.12) and git.
---

# Repository Hygiene & Agent Setup Audit

## References
- Verify [AGENTS.md](../../../AGENTS.md) stays under 100 lines and links cleanly to all files in `.agents/references/`.

## Procedure
1. **Audit (Read-Only):** Run the deterministic repo audit script from any working directory:
   ```bash
   eval "$(conda shell.bash hook)" && conda activate cie26 && python .agents/skills/repo-hygiene-audit/scripts/audit_repo.py
   ```
   Confirm exit code `0` and PASS on all checks: `AGENTS.md` budget, `SKILL.md` YAML frontmatter/line limits, relative link integrity, and OS/cache artifact hygiene.
2. **Optional Safe Cleanup:** If OS metadata or Python bytecode caches (`*:Zone.Identifier`, `.DS_Store`, `__pycache__`) are flagged, re-run with `--clean`:
   ```bash
   eval "$(conda shell.bash hook)" && conda activate cie26 && python .agents/skills/repo-hygiene-audit/scripts/audit_repo.py --clean
   ```
3. **Final Verification:** Re-run `audit_repo.py` in default read-only mode and check `git status -s` to confirm no unintended files remain.

## Guardrails
- Do **not** trigger this skill for ML model training, plotting, or conceptual coursework questions.
- `--clean` removes only known OS/cache junk (`*:Zone.Identifier`, `.DS_Store`, `Thumbs.db`, `__pycache__`) and must never delete user source files, datasets, or reports.
