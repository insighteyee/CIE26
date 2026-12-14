---
name: scientific-report-build
description: >-
  Prepares publication-quality scientific figures using project color palettes,
  lints Markdown and Quarto technical reports, and compiles Quarto-to-Typst PDF
  deliverables with a verified Markdown fallback. Use when generating plots,
  authoring or checking .md/.qmd reports, or building Typst PDFs for CIE26.
compatibility: Requires conda env cie26 (Python 3.12, matplotlib); optional Quarto CLI for Typst PDF rendering.
---

# Scientific Report & Figure Build

## References
- Read [report_standards.md](../../references/report_standards.md) before writing plotting code or authoring reports.
- Read [benchmarks_and_tolerances.md](../../references/benchmarks_and_tolerances.md) when inserting verified quantitative tables.

## Procedure
1. **Generate Figures Separately (Postprocessing & Font Default):** Export figures headlessly (`MPLBACKEND=Agg`) with `plt.rcParams` postprocessing defaulting to `Inter` (`"font.family": "sans-serif"`, `"font.sans-serif": ["Inter", "DejaVu Sans"]`, `"mathtext.fontset": "dejavusans"`, `"axes.unicode_minus": False`), using the canonical `COLOR_PALETTES` via `axes.prop_cycle`, `#23211E` dashed reference curves, 300 DPI `.png` + vector `.pdf`/`.svg`, and `plt.close(fig)`. Never couple report compilation to model training.
2. **Author from Template:** For new PDF reports, copy [resources/report_template.qmd](resources/report_template.qmd) into the target project folder and use `#fig-*`/`@fig-*`, `#tbl-*`/`@tbl-*`, and `#eq-*`/`@eq-*` cross-references. Inside Markdown tables, always write `\lvert ... \rvert` instead of raw `|` inside `$...$` math.
3. **Lint Report (Read-Only):** Run the deterministic report checker before rendering or committing:
   ```bash
   eval "$(conda shell.bash hook)" && conda activate cie26 && python .agents/skills/scientific-report-build/scripts/check_report.py <report.md|report.qmd>
   ```
   Confirm exit code `0` (all image paths exist, zero unescaped math pipes in tables, no duplicate cross-reference IDs).
4. **Render PDF (or Fallback):** Dry-run check Quarto availability first, then compile with `--render`:
   ```bash
   eval "$(conda shell.bash hook)" && conda activate cie26 && python .agents/skills/scientific-report-build/scripts/render_report.py <report.qmd>
   eval "$(conda shell.bash hook)" && conda activate cie26 && python .agents/skills/scientific-report-build/scripts/render_report.py <report.qmd> --render
   ```
   If `quarto` is not installed on the machine, follow the Markdown fallback documented in [report_standards.md](../../references/report_standards.md).

## Guardrails
- Do **not** trigger this skill for short chat replies or code-only edits.
- Keep figure generation scripts decoupled from report compilation so re-rendering never re-runs training.
