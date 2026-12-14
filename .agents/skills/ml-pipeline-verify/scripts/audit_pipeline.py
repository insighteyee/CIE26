#!/usr/bin/env python3
"""Deterministic read-only verification audit for the Project_A SHM ML pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PROJECT_DIR = REPO_ROOT / "Project_A"

REQUIRED_OUTPUTS = (
    "mlp_loss_curves.png",
    "classification_roc_curves.png",
    "classification_confusion_matrices.png",
    "regression_benchmark.png",
    "synthesis_report.md",
)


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


def run_audit(project_dir: Path, seed: int = 42, write_outputs: bool = False) -> int:
    project_dir = project_dir.resolve()
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

    import numpy as np

    from main import _run_classification_suite, run_pipeline
    from src.ingestion import load_dataset, verify_runs
    from src.localization_defense import audit_localization_observability
    from src.partitioning import split_by_simulation_run, standardize_splits
    from src.preprocessing import build_feature_matrix, build_raw_feature_matrix
    from src.regression import (
        build_regression_dataset,
        evaluate_regressor,
        train_classical_regressors,
        train_mlp_regressor,
    )
    from src.synthesis import compare_feature_regimes, diagnose_fit_regime

    checks: list[tuple[str, bool, str]] = []

    if write_outputs:
        run_pipeline(project_dir, project_dir / "outputs", random_state=seed)

    # Phase 1: Ingestion & Verification
    runs = load_dataset(project_dir)
    vdf = verify_runs(runs)
    p1_ok = (
        len(runs) == 8
        and bool(vdf["is_valid"].all())
        and bool((vdf["n_steps"] == 101).all())
        and float(vdf["max_mag_err_m"].max()) < 1e-5
    )
    checks.append(
        (
            "Phase 1: Ingestion & Norm Integrity",
            p1_ok,
            f"runs={len(runs)}, all_valid={bool(vdf['is_valid'].all())}, max_err={float(vdf['max_mag_err_m'].max()):.2e}m",
        )
    )

    run_strata_map = {r.run_id: f"{r.geometry_tag}_{int(round(r.load_mn))}MN" for r in runs}
    run_label_map = {r.run_id: r.label for r in runs}

    # Phase 2 & 3: Invariants, Run-Grouped Split, and Train-Only Scaler Check
    X_inv_df, y_inv, inv_run_ids = build_feature_matrix(runs)
    inv_strata = [run_strata_map[rid] for rid in inv_run_ids]
    tr_idx, va_idx, te_idx = split_by_simulation_run(
        X_inv_df.to_numpy(), y_inv, inv_run_ids, inv_strata, random_state=seed
    )
    splits = standardize_splits(X_inv_df.to_numpy(), y_inv, inv_run_ids, tr_idx, va_idx, te_idx)

    tr_set, va_set, te_set = set(splits.train_run_ids), set(splits.val_run_ids), set(splits.test_run_ids)
    disjoint = not ((tr_set & va_set) or (tr_set & te_set) or (va_set & te_set))
    train_mean_err = float(np.max(np.abs(np.mean(splits.X_train, axis=0))))
    train_std_err = float(np.max(np.abs(np.std(splits.X_train, axis=0) - 1.0)))
    both_classes = (
        len(np.unique(splits.y_train)) == 2
        and len(np.unique(splits.y_val)) == 2
        and len(np.unique(splits.y_test)) == 2
    )
    p3_ok = (
        X_inv_df.shape == (800, 15)
        and disjoint
        and both_classes
        and train_mean_err < 1e-9
        and train_std_err < 1e-9
    )
    checks.append(
        (
            "Phase 2-3: Split & Scaler Isolation",
            p3_ok,
            f"shape={X_inv_df.shape}, disjoint={disjoint}, mean_err={train_mean_err:.1e}, std_err={train_std_err:.1e}",
        )
    )

    # Phase 4: Task 1 Classification & Ablation
    inv_metrics, inv_history = _run_classification_suite(
        X_inv_df.to_numpy(), y_inv, inv_run_ids, inv_strata, random_state=seed
    )
    X_raw_df, y_raw, raw_run_ids = build_raw_feature_matrix(runs)
    raw_strata = [run_strata_map[rid] for rid in raw_run_ids]
    raw_metrics, _raw_history = _run_classification_suite(
        X_raw_df.to_numpy(), y_raw, raw_run_ids, raw_strata, random_state=seed
    )
    by_name = {m.model_name: m for m in inv_metrics}
    all_zero_fn = all(int(m.confusion_matrix[1, 0]) == 0 and m.recall == 1.0 for m in inv_metrics)
    mlp_ok = by_name["MLP"].accuracy >= 0.99 and by_name["MLP"].roc_auc >= 0.995
    rf_ok = by_name["RandomForest"].accuracy >= 0.98 and by_name["RandomForest"].roc_auc >= 0.99
    svm_rbf_ok = by_name["SVM_RBF"].accuracy >= 0.98 and by_name["SVM_RBF"].roc_auc >= 0.98
    checks.append(
        (
            "Phase 4: Task 1 Recall & Accuracy",
            all_zero_fn and mlp_ok and rf_ok and svm_rbf_ok,
            f"zero_FN={all_zero_fn}, MLP(acc={by_name['MLP'].accuracy:.3f}, auc={by_name['MLP'].roc_auc:.4f}), RF(acc={by_name['RandomForest'].accuracy:.3f})",
        )
    )

    diag = diagnose_fit_regime(inv_history)
    ablation = compare_feature_regimes(raw_metrics, inv_metrics).set_index("model_name")
    lin_gain = (
        float(ablation.loc["LogisticRegression", "delta_auc"]) > 0.0
        and float(ablation.loc["SVM_Linear", "delta_auc"]) > 0.0
    )
    checks.append(
        (
            "Phase 4: Underfit-First & Ablation",
            bool(diag["underfit_resolved"]) and lin_gain,
            f"regime={diag['regime']}, min_tr={diag['min_train_loss']}, dAUC_LR={ablation.loc['LogisticRegression', 'delta_auc']:+.4f}",
        )
    )

    # Phase 5: Task 2 Observability Audit
    audit = audit_localization_observability(runs)
    min_dkappa = float(audit.empirical_compliance_collisions["kappa_diff"].min())
    p5_ok = (
        audit.monitored_nodes == 2
        and audit.measured_dofs == 6
        and audit.rank_bound == 6
        and min_dkappa < 1e-3
        and len(audit.required_modalities) >= 3
    )
    checks.append(
        (
            "Phase 5: Task 2 Observability Audit",
            p5_ok,
            f"DOFs={audit.measured_dofs}, rank<={audit.rank_bound}, min_dkappa={min_dkappa:.2e}",
        )
    )

    # Phase 6: Task 3 Regression
    X_reg, y_reg, reg_run_ids = build_regression_dataset(runs, target_channel="top_U1", lag_steps=5)
    reg_labels = [run_label_map[rid] for rid in reg_run_ids]
    reg_strata = [run_strata_map[rid] for rid in reg_run_ids]
    r_tr, r_va, r_te = split_by_simulation_run(
        X_reg, reg_labels, reg_run_ids, reg_strata, random_state=seed
    )
    reg_splits = standardize_splits(X_reg, y_reg, reg_run_ids, r_tr, r_va, r_te)
    reg_models = train_classical_regressors(reg_splits, random_state=seed)
    mlp_reg, _ = train_mlp_regressor(reg_splits, random_state=seed)
    reg_models["MLPRegressor"] = mlp_reg
    reg_res = {
        name: evaluate_regressor(name, reg_splits.y_test, model.predict(reg_splits.X_test))
        for name, model in reg_models.items()
    }
    p6_ok = (
        reg_res["RidgeRegression"].rmse <= 0.0010
        and reg_res["RidgeRegression"].r2 >= 0.999
        and reg_res["RandomForestRegressor"].rmse <= 0.0020
        and reg_res["RandomForestRegressor"].r2 >= 0.998
        and reg_res["MLPRegressor"].rmse <= 0.0035
        and reg_res["MLPRegressor"].r2 >= 0.995
    )
    checks.append(
        (
            "Phase 6: Task 3 Regression",
            p6_ok,
            f"Ridge(RMSE={reg_res['RidgeRegression'].rmse:.6f}m, R2={reg_res['RidgeRegression'].r2:.6f}), MLP(R2={reg_res['MLPRegressor'].r2:.6f})",
        )
    )

    # Phase 7: Saved Output Artifacts Presence
    out_dir = project_dir / "outputs"
    missing = [f for f in REQUIRED_OUTPUTS if not (out_dir / f).is_file() or (out_dir / f).stat().st_size == 0]
    checks.append(
        (
            "Phase 7: Output Artifacts Present",
            len(missing) == 0,
            "all 5 artifacts present" if not missing else f"missing={missing}",
        )
    )

    rows = [(name, "PASS" if ok else "FAIL", detail) for name, ok, detail in checks]
    print(_fmt_table(rows))
    all_passed = all(ok for _, ok, _ in checks)
    print(f"\nOverall: {'PASS' if all_passed else 'FAIL'} (mode={'write' if write_outputs else 'read-only'})")
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only benchmark audit for Project_A ML pipeline.")
    parser.add_argument("--project-dir", type=Path, default=DEFAULT_PROJECT_DIR, help="Path to Project_A directory")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Re-run Project_A/main.py and overwrite Project_A/outputs/ before auditing (off by default)",
    )
    args = parser.parse_args()
    return run_audit(args.project_dir, seed=args.seed, write_outputs=args.write)


if __name__ == "__main__":
    raise SystemExit(main())
