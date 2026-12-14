# CIE26 — Agent Root Index

## Project Summary
Coursework and applied machine learning repository for *Computational Intelligence in Engineering* (RWTH Aachen University), covering biomechanical sensor preprocessing, classical ML, neural networks, and Structural Health Monitoring (SHM) pipelines built on Python, NumPy, Pandas, SciPy, scikit-learn, Matplotlib, and TensorFlow/Keras.

## Environment & Reproducibility
- **Environment:** `cie26` (`eval "$(conda shell.bash hook)" && conda activate cie26 && <cmd>`)
- **Headless plotting:** `MPLBACKEND=Agg`
- **Working directory:** Repository root (`/home/nam/SiSc/CIE`) for skills and audit scripts; run `Project_A` via `python Project_A/main.py` (or pass `--data-dir` / `--output-dir`).
- **Quick verification:** `MPLBACKEND=Agg python .agents/skills/repo-hygiene-audit/scripts/audit_repo.py && MPLBACKEND=Agg python .agents/skills/ml-pipeline-verify/scripts/audit_pipeline.py`

## Directory Conventions & Protected Paths
- `Project_A/` — 7-phase SHM pipeline, FEM `.rpt` dataset, figures, and technical report (`report.md`).
- `ex1/`, `ex2/` — Completed exercise notebooks, datasets, and summaries (treat as reference coursework).
- `docs/` — Long-form human documentation: lecture PDFs/summaries, color palette swatches, and daily session logs (`docs/logs/log-<yyyy.mm.dd>.md`). **`docs/agent_setup_guideline.md` is an archived setup template; do not read during routine tasks.**
- `archive/` — Local gitignored archives (e.g., `Project_A.zip`). Never commit.
- `.agents/references/` — Concise single-source-of-truth lookup sheets read on demand.
- `.agents/skills/` — Repeatable multi-step workflows with deterministic scripts.

## Hygiene Rules
- Never commit OS/cache artifacts (`.DS_Store`, `*:Zone.Identifier`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `*.zip`).
- Enforce zero data leakage: split time-series/simulation data by run/group and fit scalers/PCA exclusively on the training partition.
- Keep imports consistent with each project's package root (e.g., `src.*` inside `Project_A/`).
- Check `git status -s` after modifications and log file/verification changes in `docs/logs/log-<yyyy.mm.dd>.md`.

## References Index (Read On Demand)
| Topic | Reference File |
| :--- | :--- |
| Codebase API, array shapes & pitfalls | [.agents/references/pipeline_architecture.md](.agents/references/pipeline_architecture.md) |
| Governing equations, invariants & ML rules | [.agents/references/domain_formulations.md](.agents/references/domain_formulations.md) |
| Verified benchmarks & numerical tolerances | [.agents/references/benchmarks_and_tolerances.md](.agents/references/benchmarks_and_tolerances.md) |
| Color palettes, Matplotlib & report standards | [.agents/references/report_standards.md](.agents/references/report_standards.md) |
