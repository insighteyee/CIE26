# Visualization & Report Standards

## Scope
Canonical hex color palettes, Matplotlib plotting rules, Markdown/LaTeX hygiene, and Quarto → Typst report compilation standards for all CIE26 projects and reports.

## Curated Color Palettes
Visual swatches live in [docs/color_palettes_overview.png](../../docs/color_palettes_overview.png) (raw lists in [docs/color_palette](../../docs/color_palette) and [docs/color_palettes.md](../../docs/color_palettes.md)).

```python
COLOR_PALETTES = {
    1: ["#236B77", "#B66B53", "#844438", "#568A98", "#9BA13B", "#319E79"],  # Default CIE / Project A
    2: ["#75C08A", "#FF7651", "#A34B13", "#006C65", "#FFAB46", "#225074"],
    3: ["#FF7550", "#B9A12E", "#66AC98", "#006C67", "#B21C01", "#5388A4"],
    4: ["#6E2248", "#00A389", "#B84A4E", "#006497", "#E6A400", "#F77543"],
    5: ["#EF8866", "#327471", "#83BDDC", "#3375B0", "#96695A", "#DB7189"],
    6: ["#2057A7", "#1E87A5", "#C43D4D", "#F2BC40", "#8980CB", "#287C6F", "#E07653"],
    7: ["#A01860", "#5FA0A0", "#EB691E", "#69411E", "#23211E"],
}
```

## Matplotlib Styling & Export Contract
1. **Headless Backend:** Always set `MPLBACKEND=Agg` in the shell (and `matplotlib.use("Agg")` before `import matplotlib.pyplot as plt`). Never call `plt.show()`.
2. **Typography & Font Default (`Inter`):** Configure Matplotlib postprocessing/styling globally so all figures and infographics default to `Inter` (installed locally under `~/.local/share/fonts/inter/`, with `DejaVu Sans` fallback for math/glyph coverage):
   ```python
   plt.rcParams.update({
       "font.family": "sans-serif",
       "font.sans-serif": ["Inter", "DejaVu Sans"],
       "mathtext.fontset": "dejavusans",
       "axes.unicode_minus": False,
   })
   ```
3. **Consistent Palette Application:** Pick **one** palette per project (Palette #1 by default) and apply it via `cycler`:
   ```python
   from cycler import cycler
   plt.rcParams["axes.prop_cycle"] = cycler(color=COLOR_PALETTES[1])
   ```
   Avoid Matplotlib's default `tab10` or raw `'b'`/`'g'`/`'r'` primaries.
4. **Reference & Exact Curves:** Use dark neutral `#23211E` with dashed linestyle (`"--"`) for exact, parity ($y = \hat{y}$), or random-baseline curves.
5. **Confusion Matrices:** Use `cmap="Blues"` with adaptive contrast (`"white"` for high cell counts, e.g. `val > 90` in `Project_A`, else `"black"`).
6. **Export Formats & Cleanup:**
   - For all new plots/reports: save both high-DPI `.png` (`dpi=300`, `bbox_inches="tight"`) and vector `.pdf` or `.svg`, then call `plt.close(fig)`.
   - Existing `Project_A/outputs/*.{png,pdf}` figures use `dpi=300`, Palette #1 (`["#B66B53", "#568A98", "#9BA13B"]` for regression bars/parity), and the `Inter` font default.

## Markdown & LaTeX Formatting Rules
- **Table Pipe Escaping Pitfall:** Never place raw `|` characters inside LaTeX math within Markdown table cells (e.g., `$|U_3|/|U_1|$` breaks Markdown table column parsing). Always write `\lvert ... \rvert` or `\lVert ... \rVert` inside table math.
- **Reproducible Separation:** Keep simulation/figure generation scripts decoupled from report compilation so re-rendering a report never re-runs training or simulations.

## Report Rendering (`Quarto → Typst`) & Fallback Strategy
Primary PDF workflow for new CIE26 reports: **Quarto → Typst** (`format: typst`). Reusable template lives at `.agents/skills/scientific-report-build/resources/report_template.qmd`.

- **Cross-Reference Syntax (`.qmd`):**
  - Figures: `![Caption](path/to/fig.png){#fig-label width="85%"}` → cite with `@fig-label`.
  - Tables: append `{#tbl-label}` below Markdown tables → cite with `@tbl-label`.
  - Equations: `$$ ... $$ {#eq-label}` → cite with `@eq-label`.
- **Render & Font Check Commands (when Quarto is installed):**
  - List fonts: `quarto typst fonts`
  - Compile PDF: `quarto render report.qmd --to typst`
- **Machine Status (`cie26` Environment):**
  - Quarto `1.11.9` with bundled Typst `0.15.1` is installed in conda environment `cie26` (verified fonts include `Inter`, `Inter Display`, `Libertinus Serif`, `New Computer Modern`, `DejaVu Serif`, `Lato`).
  - Render PDF via `python .agents/skills/scientific-report-build/scripts/render_report.py <report.qmd> --render` (after passing `check_report.py`).
  - If running on a machine where `quarto` is unavailable, fall back to clean, linted GitHub-flavored Markdown (`.md`) validated by `scripts/check_report.py`.
