# Agent Setup & Skills Guide for Scientific Projects (Antigravity / Gemini CLI)

> [!NOTE]
> **Archived Setup Template (Do Not Read During Normal Work):** This document is a general reference template used to bootstrap `.agents/` in scientific repositories. Once a repository's `AGENTS.md`, `.agents/references/`, and `.agents/skills/` are set up, agents should **not** read this file during routine coding, simulation, or analysis tasks.

---

Small scientific repositories (numerical solvers, simulations, data pipelines, plotting scripts, coursework reports) work best with a **3-layer architecture** separating always-on orientation, on-demand domain references, and repeatable workflows:

| Layer | Location | Loaded When | Purpose |
| :--- | :--- | :--- | :--- |
| **1. Root Index** | `AGENTS.md` | Every session (always-on) | Project summary, environment/execution contract, protected paths, and an index of `.agents/references/`. |
| **2. References** | `.agents/references/` | On demand (via `AGENTS.md` or skills) | Concise, shared lookup sheets: governing equations, solver API contracts, array shapes, tolerances, and report standards. |
| **3. Agent Skills** | `.agents/skills/<name>/` | Progressive disclosure (auto-triggered or `/<name>`) | Repeatable multi-step workflows (e.g., solver verification, project sweeps, report builds) with deterministic `scripts/` and optional skill-local `resources/`. |

### Placement Rule (Human Docs vs. Agent Context)
- **`docs/`** — Long-form human-readable documentation (study notes, lecture slides, implementation plans, daily session logs).
- **`.agents/references/`** — Concise, machine-optimized single-source-of-truth lookup sheets shared across multiple skills.
- **`.agents/skills/<name>/resources/`** — Templates or assets used by a single skill only.

### Rules vs. Skills Boundary
- Put **always-on invariants** (environment commands, directory isolation, hygiene rules) in `AGENTS.md` (strictly `< 100` lines; Antigravity caps rule files at 24 KB).
- Create a **skill** only for repeatable **multi-step procedures** with explicit verification. Do **not** create skills for one-line commands or general conceptual Q&A (those belong in `AGENTS.md` + `.agents/references/`).

---

## 1. Root Index Template (`AGENTS.md`)

Keep `AGENTS.md` **under 100 lines** so the agent is oriented in seconds without burning context on derivations or logs.

```markdown
# <Project Name> — Agent Root Index

## Project Summary
<1–2 sentences: physical/mathematical system modeled and primary solver stack.>

## Environment & Reproducibility
- **Environment:** `<conda/venv name>` (`eval "$(conda shell.bash hook)" && conda activate <env> && <cmd>`)
- **Headless plotting:** `MPLBACKEND=Agg`
- **Working directory:** `<where scripts must be executed from>`
- **Quick verification:** `<single command to run regression checks>`

## Directory Conventions & Protected Paths
- `<src/>` — Primary codebase.
- `<isolated_snapshots/>` — Frozen/self-contained workspaces (never merge with `<src/>`).
- `docs/` — Human-readable docs (`docs/agent_setup_guideline.md` is an archived setup template; do not read during routine tasks).

## Hygiene Rules
- Never commit OS/cache artifacts (`.DS_Store`, `*:Zone.Identifier`, `__pycache__/`, `*.pyc`).
- Keep imports consistent with the repository's package or solver root.

## References Index (Read On Demand)
| Topic | Reference File |
| :--- | :--- |
| Codebase API, array shapes & pitfalls | `.agents/references/solver_architecture.md` |
| Equations, discretization & formulas | `.agents/references/domain_formulations.md` |
| Benchmarks & numerical tolerances | `.agents/references/benchmarks_and_tolerances.md` |
| Visualization & report standards | `.agents/references/report_standards.md` |
```

---

## 2. Shared References Template (`.agents/references/<topic>.md`)

Each file in `.agents/references/` should be dense, scannable, and act as the **single source of truth** for its topic (avoid duplicating equations, tolerances, or API tables across skills):

```markdown
# <Topic Title>

## Scope
<1 sentence explaining what facts live here and what code directories they govern.>

## Canonical Contracts / Equations / Tolerances / Styling
- Tables of exact array shapes, boundary conventions, governing equations, or pass/fail thresholds.
- Visualization & postprocessing standards (if the project exports figures): curated hex color palette templates (e.g., `docs/color_palette`) applied consistently via `matplotlib`'s `axes.prop_cycle` for line plots, bar plots, error curves, and cross-sections, plus DPI/vector export settings.

## Known Pitfalls & Compatibility Notes
- Concrete bugs/version quirks encountered in this codebase and their required workarounds.
```

---

## 3. `SKILL.md` Template (`.agents/skills/<skill-name>/SKILL.md`)

Antigravity reads only YAML `name` and `description` at startup, loads `SKILL.md` when triggered, and reads `.agents/references/` or runs `scripts/` only when instructed.

- `name`: lowercase, hyphenated, matching the skill folder name.
- `description`: third-person, 1–2 sentences stating **what** the skill does and **when** to trigger it (include exact keywords, directories, and tasks).
- Keep `SKILL.md` **under 400 lines**.

```markdown
---
name: <skill-name>
description: >-
  <What the skill does in third person.> Use when <specific trigger conditions,
  target directories, file types, or user tasks>.
compatibility: <Optional: e.g., "Requires conda env <env> (Python 3.11+, numpy, scipy, matplotlib).">
---

# <Skill Title>

## References
- Read [relevant_ref.md](../../references/relevant_ref.md) before modifying code.

## Procedure
1. **Inspect / Audit:** Run `./scripts/<check>.py` to gather deterministic state.
2. **Execute:** Perform the core edits or simulations following the reference contracts.
3. **Verify:** Run `./scripts/<verify>.py` and confirm exit code `0` and all PASS criteria.

## Guardrails
- Do **not** trigger this skill for pure conceptual Q&A or unrelated directories.
- Never overwrite completed files or commit OS/cache artifacts.
```

---

## 4. Deterministic Scripts Contract (`scripts/`)

Offload all math, validation, parsing, and build steps to small scripts under `.agents/skills/<name>/scripts/` rather than asking the LLM to eyeball arrays or logs:

1. **Non-interactive:** Never call `input()` or block on GUI windows (`plt.show()`); enforce `MPLBACKEND=Agg` when importing Matplotlib.
2. **Clear exit codes & compact summaries:** Exit `0` on PASS and non-zero on FAIL; print concise PASS/FAIL tables to stdout.
3. **CWD-independent paths:** Resolve the repository root relative to `Path(__file__).resolve()` (or accept an explicit path argument) so scripts work from any working directory.
4. **Read-only by default:** Scripts that delete or modify files must run in dry-run/audit mode by default and require an explicit opt-in flag (e.g., `--clean` or `--write`).

---

## 5. Postprocessing & Report Generation Standards

### Visualization & Color Palette Template
- Store the project's curated hex color palettes in `.agents/references/report_standards.md` (linking any visual swatch/palette asset in `docs/`, e.g., `docs/color_palette`).
- Whenever a simulation workflow exports Matplotlib figures (line plots, bar plots, convergence curves, cross-sections), pick **one** palette consistently per project and apply it via `cycler(color=...)` on `plt.rcParams["axes.prop_cycle"]` rather than default `tab10` or raw `'b'`/`'g'`/`'r'` primaries. Reserve a dark neutral (e.g., `#23211E` dashed) for exact/reference curves.
- Export figures headlessly (`MPLBACKEND=Agg`) as both high-DPI `.png` (300 DPI) and vector `.pdf`/`.svg`, calling `plt.close(fig)` after saving.

### Document & Report Rendering (`Quarto → Typst`)
Use **Quarto → Typst** (`format: typst`, see [Quarto Typst Docs](https://quarto.org/docs/output-formats/typst.html)) as the primary workflow for generating scientific reports after postprocessing. Quarto bundles the Typst CLI, giving fast PDF rendering with clean typography and zero TeX Live setup overhead.

- **Authoring template (`.qmd`):** Store a reusable project template (e.g., in `docs/report_template.qmd` or `.agents/skills/<report-skill>/resources/report_template.qmd`):

```yaml
---
title: "<Report Title>"
author: "<Author Name>"
format:
  typst:
    section-numbering: 1.1.a
    columns: 1
    papersize: a4
    margin:
      x: 1.25in
      y: 1.25in
    fontsize: 11pt
    mainfont: "Georgia Pro"   # Verify installed fonts via `quarto typst fonts`
---
```

- **Markdown conventions inside `.qmd`:**
  - Standard Markdown headings (`#`, `##`) and LaTeX math (`$...$` inline, `$$...$$` display).
  - Cross-referenced figures: `![Caption](path/to/fig.png){#fig-label width="80%"}` cited in prose as `@fig-label` (similarly `#tbl-*`/`@tbl-*` for tables and `#eq-*`/`@eq-*` for numbered equations).
- **Render commands:**
  - Compile PDF: `quarto render report.qmd --to typst` (or `quarto render report.qmd` when `format: typst` is set in YAML).
  - Check available system fonts for `mainfont`: `quarto typst fonts`.
  - Include a fallback strategy in `.agents/references/report_standards.md` only if a machine does not have `quarto` installed.

---

## 6. Authoring Best Practices & Pre-Commit Checklist

### Best Practices
- **One source of truth in `.agents/references/`:** Point skills to `.agents/references/<file>.md` via relative links instead of copying equations, palettes, or tolerances.
- **No duplication of general knowledge:** Document only project-specific workflows, quirks, and acceptance thresholds.
- **Avoid trigger collisions:** Give each skill crisp, disjoint trigger keywords and include explicit "when NOT to use" guardrails where helpful.
- **Avoid `AGENTS.md` bloat:** Never turn `AGENTS.md` into a changelog or tutorial; keep session history in `docs/logs/`.
- **Keep report artifacts reproducible:** Separate simulation/postprocessing figure generation from `.qmd` report rendering so re-rendering a report never requires re-running expensive simulations.

### Pre-Commit Checklist
1. **Line-budget & frontmatter check:** Confirm `AGENTS.md` `< 100` lines, every `SKILL.md` `< 400` lines, valid YAML `name`/`description`, and intact relative links (or run `skills-ref validate .agents/skills/<skill-name>` if installed).
2. **Discovery check:** Verify all workspace skills appear with expected descriptions in a fresh session (or via `/skills list` where supported).
3. **Trigger tests:** Sanity-check 1–2 positive prompts per skill and 1–2 near-miss prompts that should *not* trigger any skill.
4. **Script dry runs:** Execute every script in `.agents/skills/*/scripts/` directly from the terminal in the project's conda/venv environment to verify non-interactive execution and exit codes.
