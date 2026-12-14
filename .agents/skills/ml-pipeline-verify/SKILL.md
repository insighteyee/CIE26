---
name: ml-pipeline-verify
description: >-
  Audits and verifies CIE26 machine learning pipelines and coursework notebooks
  against leak-free partitioning rules, numerical tolerances, and benchmark
  thresholds. Use when verifying Project_A or future Project_*/ex* pipelines,
  running regression checks after code edits, checking data leakage or recall
  thresholds, or validating Jupyter notebooks.
compatibility: Requires conda env cie26 (Python 3.12, numpy, pandas, scipy, scikit-learn, matplotlib, jupyter).
---

# ML Pipeline & Notebook Verification

## References
- Read [pipeline_architecture.md](../../references/pipeline_architecture.md) for module contracts, canonical channels, and import paths.
- Read [domain_formulations.md](../../references/domain_formulations.md) for kinematic invariants, leak-free rules, and asymmetric SHM risk policy.
- Read [benchmarks_and_tolerances.md](../../references/benchmarks_and_tolerances.md) for authoritative PASS/FAIL thresholds.

## Procedure
1. **Audit Pipeline (Read-Only):** Run the deterministic verification script in `cie26` without touching saved outputs:
   ```bash
   eval "$(conda shell.bash hook)" && conda activate cie26 && MPLBACKEND=Agg python .agents/skills/ml-pipeline-verify/scripts/audit_pipeline.py
   ```
   Confirm exit code `0` and all PASS rows (ingestion, run-grouped split disjointness, train-only scaler isolation, Task 1 recall/AUC/FN, underfitting-first check, Task 2 rank bound, Task 3 RMSE/$R^2$, and output artifact presence).
2. **Audit Notebooks (Read-Only):** Validate coursework notebooks in `ex1/` and `ex2/` (or a custom directory):
   ```bash
   eval "$(conda shell.bash hook)" && conda activate cie26 && python .agents/skills/ml-pipeline-verify/scripts/verify_notebooks.py
   ```
   Pass `--execute` only when full headless re-execution is explicitly requested.
3. **Regeneration:** Pass `--write` to `audit_pipeline.py` (or run `MPLBACKEND=Agg python Project_A/main.py`) when updating or regenerating `Project_A/outputs/`, then re-run Step 1 to verify.

## Guardrails
- Do **not** trigger this skill for pure conceptual ML or mechanics Q&A.
- Never approve a classifier change that introduces False Negatives (`FN > 0`) on Task 1 or leaks run IDs across train/val/test partitions.
