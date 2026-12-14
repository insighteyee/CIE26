"""CLI orchestrator executing all seven roadmap phases plus audit upgrades for Project A."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.classification import (
    ClassificationMetrics,
    TrainingHistory,
    calibrate_recall_threshold,
    diagnose_classification_errors,
    evaluate_classifier,
    evaluate_cross_condition_robustness,
    extract_rf_feature_importances,
    sweep_classical_classifiers,
    train_classical_classifiers,
    train_mlp_classifier,
    tune_mlp_classifier,
)
from src.ingestion import load_dataset, verify_runs
from src.localization_defense import audit_localization_observability
from src.partitioning import split_by_simulation_run, standardize_splits
from src.preprocessing import (
    apply_pca_projection,
    build_feature_matrix,
    build_raw_feature_matrix,
    compute_kinematic_invariants,
    extract_temporal_statistics,
    fit_pca_projection,
    mask_initial_steps,
    summarize_u2_sign_physics,
)
from src.regression import (
    RegressionMetrics,
    build_regression_dataset,
    evaluate_regressor,
    run_regression_ablations,
    sweep_classical_regressors,
    train_mlp_regressor,
    tune_mlp_regressor,
)
from src.synthesis import (
    compare_feature_regimes,
    diagnose_fit_regime,
    export_metrics_summary_json,
    export_synthesis_report,
    render_cross_condition_robustness,
    render_diagnostic_figures,
    render_feature_importance_and_u2_physics,
    render_hyperparameter_sensitivity,
    render_task3_baselines_and_loss,
)


def _run_classification_suite(
    X: np.ndarray,
    y: np.ndarray,
    run_ids: list[str],
    strata_tags: list[str],
    random_state: int,
) -> tuple[list[ClassificationMetrics], TrainingHistory]:
    """Partition by run, standardize without leakage, train classifiers, and calibrate recall."""
    tr_idx, va_idx, te_idx = split_by_simulation_run(
        X, y, run_ids, strata_tags, random_state=random_state
    )
    splits = standardize_splits(X, y, run_ids, tr_idx, va_idx, te_idx)

    models = train_classical_classifiers(splits, random_state=random_state)
    mlp, history = train_mlp_classifier(splits, random_state=random_state)
    models["MLP"] = mlp

    metrics_list: list[ClassificationMetrics] = []
    for name, model in models.items():
        val_prob = model.predict_proba(splits.X_val)[:, 1]
        tau = calibrate_recall_threshold(splits.y_val, val_prob, target_recall=1.0)
        test_prob = model.predict_proba(splits.X_test)[:, 1]
        metrics_list.append(evaluate_classifier(name, splits.y_test, test_prob, threshold=tau))

    return metrics_list, history


def _eval_models_on_splits(
    models: dict[str, Any],
    splits: Any,
    test_times: np.ndarray | None = None,
    test_run_ids: list[str] | None = None,
) -> tuple[list[ClassificationMetrics], list[dict[str, Any]]]:
    """Calibrate recall threshold on val and evaluate all models on test with error timestamps."""
    metrics_list: list[ClassificationMetrics] = []
    err_diags: list[dict[str, Any]] = []
    for name, model in models.items():
        val_prob = model.predict_proba(splits.X_val)[:, 1]
        tau = calibrate_recall_threshold(splits.y_val, val_prob, target_recall=1.0)
        test_prob = model.predict_proba(splits.X_test)[:, 1]
        metrics_list.append(evaluate_classifier(name, splits.y_test, test_prob, threshold=tau))
        if test_times is not None and test_run_ids is not None:
            err_diags.append(
                diagnose_classification_errors(name, splits.y_test, test_prob, tau, test_times, test_run_ids)
            )
    return metrics_list, err_diags


def run_pipeline(data_dir: Path, output_dir: Path, random_state: int = 42) -> None:
    """Execute Phases 1-7 sequentially and export diagnostic figures, JSON metrics, and synthesis report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Phase 1: Ingestion & Verification
    runs = load_dataset(Path(data_dir))
    verification_df = verify_runs(runs)
    if not bool(verification_df["is_valid"].all()):
        raise RuntimeError("Dataset verification failed for one or more .rpt files")
    print("=== Phase 1: Dataset Verification ===")
    print(verification_df.to_string(index=False))

    run_strata_map = {r.run_id: f"{r.geometry_tag}_{int(round(r.load_mn))}MN" for r in runs}
    run_label_map = {r.run_id: r.label for r in runs}
    times_all = np.concatenate([mask_initial_steps(r).time for r in runs])

    # Phase 2 & 3: Invariant Engineering, Partitioning, Scaling, Temporal Stats, U2 Physics & PCA
    temporal_stats_df = pd.DataFrame(
        [
            extract_temporal_statistics(compute_kinematic_invariants(mask_initial_steps(r)))
            for r in runs
        ],
        index=[r.run_id for r in runs],
    )
    u2_physics_df = summarize_u2_sign_physics(runs)

    X_inv_df, y_inv, inv_run_ids = build_feature_matrix(runs, pure_invariants_only=False)
    X_pure_df, y_pure, pure_run_ids = build_feature_matrix(runs, pure_invariants_only=True)
    X_raw_df, y_raw, raw_run_ids = build_raw_feature_matrix(runs)

    inv_strata = [run_strata_map[rid] for rid in inv_run_ids]
    tr_idx, va_idx, te_idx = split_by_simulation_run(
        X_inv_df.to_numpy(), y_inv, inv_run_ids, inv_strata, random_state=random_state
    )
    inv_splits = standardize_splits(X_inv_df.to_numpy(), y_inv, inv_run_ids, tr_idx, va_idx, te_idx)
    pure_splits = standardize_splits(X_pure_df.to_numpy(), y_pure, pure_run_ids, tr_idx, va_idx, te_idx)
    raw_splits = standardize_splits(X_raw_df.to_numpy(), y_raw, raw_run_ids, tr_idx, va_idx, te_idx)

    # PCA projection (evaluated as 4th feature regime instead of dead code)
    pca = fit_pca_projection(inv_splits.X_train, n_components=0.95)
    X_pca_all = np.zeros((len(y_inv), pca.n_components_), dtype=np.float64)
    X_pca_all[tr_idx] = apply_pca_projection(pca, inv_splits.X_train)
    X_pca_all[va_idx] = apply_pca_projection(pca, inv_splits.X_val)
    X_pca_all[te_idx] = apply_pca_projection(pca, inv_splits.X_test)
    pca_splits = standardize_splits(X_pca_all, y_inv, inv_run_ids, tr_idx, va_idx, te_idx)

    print(
        f"\n=== Phase 2 & 3: Partitioning, Temporal Stats & PCA ==="
        f"\nRun-level temporal statistics matrix shape: {temporal_stats_df.shape}"
        f"\nEffective run-grouped split ratio: 50% Train ({len(tr_idx)}) / 25% Val ({len(va_idx)}) / 25% Test ({len(te_idx)})"
        f"\nTrain runs: {inv_splits.train_run_ids}"
        f"\nVal runs:   {inv_splits.val_run_ids}"
        f"\nTest runs:  {inv_splits.test_run_ids}"
        f"\nPCA 95% variance components: {pca.n_components_} (explained_var={pca.explained_variance_ratio_.sum():.4f})"
    )

    # Phase 4: Task 1 Modeling, Hyperparameter Tuning, 4-Way Feature Ablation & Error Diagnostics
    inv_cls_models, cls_best_params, cls_sweep_df = sweep_classical_classifiers(inv_splits, random_state=random_state)
    inv_mlp_tuned, inv_history, mlp_cls_best_params, mlp_cls_sweep_df = tune_mlp_classifier(
        inv_splits, random_state=random_state
    )
    inv_cls_models["MLP"] = inv_mlp_tuned

    test_times = times_all[te_idx]
    test_rids = [inv_run_ids[i] for i in te_idx]
    inv_metrics, inv_err_diags = _eval_models_on_splits(inv_cls_models, inv_splits, test_times, test_rids)

    # Pure Invariants (11), Raw (8), and PCA (5) regimes for 4-way ablation
    pure_models = train_classical_classifiers(pure_splits, random_state=random_state)
    pure_mlp, _ = train_mlp_classifier(pure_splits, random_state=random_state)
    pure_models["MLP"] = pure_mlp
    pure_metrics, _ = _eval_models_on_splits(pure_models, pure_splits)

    raw_models = train_classical_classifiers(raw_splits, random_state=random_state)
    raw_mlp, raw_history = train_mlp_classifier(raw_splits, random_state=random_state)
    raw_models["MLP"] = raw_mlp
    raw_metrics, _ = _eval_models_on_splits(raw_models, raw_splits)

    pca_models = train_classical_classifiers(pca_splits, random_state=random_state)
    pca_mlp, _ = train_mlp_classifier(pca_splits, random_state=random_state)
    pca_models["MLP"] = pca_mlp
    pca_metrics, _ = _eval_models_on_splits(pca_models, pca_splits)

    inv_rf_imp = extract_rf_feature_importances(inv_cls_models["RandomForest"], list(X_inv_df.columns))
    raw_rf_imp = extract_rf_feature_importances(raw_models["RandomForest"], list(X_raw_df.columns))

    print("\n=== Phase 4: Task 1 Hyperparameter Tuning & Diagnostics ===")
    print("Classical Best Params:", cls_best_params)
    print("MLP Best Params:      ", mlp_cls_best_params)
    print("Invariants MLP Fit:   ", diagnose_fit_regime(inv_history))
    print("Raw MLP Fit:          ", diagnose_fit_regime(raw_history))
    print("Test Error Timestamps:", inv_err_diags)

    # Cross-condition robustness (LOLO, LOGO, 4-fold LOPO)
    robustness_df = evaluate_cross_condition_robustness(runs, random_state=random_state)
    robustness_summary = (
        robustness_df.groupby(["group", "regime", "model"], as_index=False)[["accuracy", "recall", "f1", "roc_auc"]]
        .mean()
        .round(4)
    )

    # Phase 5: Task 2 Technical Defense
    audit = audit_localization_observability(runs)
    print(f"\n=== Phase 5: Task 2 Observability Audit (DOFs={audit.measured_dofs}, Rank<={audit.rank_bound}) ===")

    # Phase 6: Task 3 Modeling, Hyperparameter Tuning, Naive Baselines & Input/Target Ablations
    X_reg, y_reg, reg_run_ids = build_regression_dataset(runs, target_channel="top_U1", lag_steps=5)
    reg_cls_labels = [run_label_map[rid] for rid in reg_run_ids]
    reg_strata = [run_strata_map[rid] for rid in reg_run_ids]
    r_tr, r_va, r_te = split_by_simulation_run(
        X_reg, reg_cls_labels, reg_run_ids, reg_strata, random_state=random_state
    )
    reg_splits = standardize_splits(X_reg, y_reg, reg_run_ids, r_tr, r_va, r_te)

    reg_models, reg_best_params, reg_sweep_df = sweep_classical_regressors(reg_splits, random_state=random_state)
    mlp_reg_base, _ = train_mlp_regressor(reg_splits, random_state=random_state)
    mlp_reg_tuned, mlp_reg_hist, mlp_reg_best_params, mlp_reg_sweep_df = tune_mlp_regressor(
        reg_splits, random_state=random_state
    )
    reg_models["MLPRegressor"] = mlp_reg_tuned
    reg_models["MLPRegressor_Untuned"] = mlp_reg_base

    reg_metrics: list[RegressionMetrics] = []
    print("\n=== Phase 6: Task 3 Displacement Regression ===")
    print("Classical Reg Best Params:", reg_best_params)
    print("MLP Reg Best Params:      ", mlp_reg_best_params)
    for name in ("RidgeRegression", "RandomForestRegressor", "MLPRegressor"):
        preds = reg_models[name].predict(reg_splits.X_test)
        m = evaluate_regressor(name, reg_splits.y_test, preds)
        reg_metrics.append(m)
        print(f"{m.model_name:22s} | MSE={m.mse:.4e} RMSE={m.rmse*1000:.4f} mm R2={m.r2:.6f}")

    reg_ablation_df = run_regression_ablations(runs, lag_steps=5, random_state=random_state)

    # Phase 7: Engineering Synthesis, 4-Way Feature Regime Table & Figures
    ablation_df = compare_feature_regimes(raw_metrics, inv_metrics)
    four_way_rows: list[dict[str, Any]] = []
    by_reg = {
        "Raw_8": {m.model_name: m for m in raw_metrics},
        "Pure_Inv_11": {m.model_name: m for m in pure_metrics},
        "Full_Inv_15": {m.model_name: m for m in inv_metrics},
        "PCA_5": {m.model_name: m for m in pca_metrics},
    }
    for m_name in ("LogisticRegression", "SVM_Linear", "SVM_RBF", "RandomForest", "MLP"):
        row: dict[str, Any] = {"Model": m_name}
        for r_label, d in by_reg.items():
            row[f"{r_label}_Acc"] = round(d[m_name].accuracy, 4)
            row[f"{r_label}_AUC"] = round(d[m_name].roc_auc, 4)
        four_way_rows.append(row)
    four_way_df = pd.DataFrame(four_way_rows)

    print("\n=== Phase 7: 4-Way Feature Regime Ablation ===")
    print(four_way_df.to_string(index=False))

    fig_paths = render_diagnostic_figures(
        out,
        cls_metrics=inv_metrics,
        reg_metrics=reg_metrics,
        histories={"Invariants_MLP": inv_history, "Raw_MLP": raw_history},
    )
    fig_paths.append(
        render_hyperparameter_sensitivity(out, cls_sweep_df, mlp_cls_sweep_df, reg_sweep_df, mlp_reg_sweep_df)
    )
    fig_paths.append(render_feature_importance_and_u2_physics(out, inv_rf_imp, raw_rf_imp, runs))
    fig_paths.append(render_task3_baselines_and_loss(out, reg_ablation_df, mlp_reg_hist))
    fig_paths.append(render_cross_condition_robustness(out, robustness_df))

    extra_sections = {
        "Hyperparameter Tuning Summary (Task 1 MLP)": mlp_cls_sweep_df,
        "Hyperparameter Tuning Summary (Task 3 MLPRegressor)": mlp_reg_sweep_df,
        "Four-Way Feature Regime Comparison (Raw / Pure Inv / Full Inv / PCA)": four_way_df,
        "Task 1 Random Forest Feature Importances (Top 10 Invariants)": inv_rf_imp.head(10).round(4),
        "Task 3 Baselines and Input/Target Ablations": reg_ablation_df,
        "Cross-Condition Generalization Audit (LOLO / LOGO / 4-Fold LOPO)": robustness_summary,
    }

    report_path = export_synthesis_report(
        out / "synthesis_report.md",
        ablation_df=ablation_df,
        cls_metrics=inv_metrics,
        reg_metrics=reg_metrics,
        audit=audit,
        histories={"Invariants_MLP": inv_history, "Raw_MLP": raw_history},
        extra_sections=extra_sections,
    )

    summary_payload = {
        "split": {
            "train_runs": inv_splits.train_run_ids,
            "val_runs": inv_splits.val_run_ids,
            "test_runs": inv_splits.test_run_ids,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "n_test": int(len(te_idx)),
            "pca_n_components": int(pca.n_components_),
            "pca_explained_variance": round(float(pca.explained_variance_ratio_.sum()), 6),
        },
        "task1_invariants": [
            {
                "model": m.model_name,
                "tau": round(m.threshold, 4),
                "accuracy": round(m.accuracy, 4),
                "precision": round(m.precision, 4),
                "recall": round(m.recall, 4),
                "f1": round(m.f1_score, 4),
                "roc_auc": round(m.roc_auc, 4),
                "fn": int(m.confusion_matrix[1, 0]),
                "fp": int(m.confusion_matrix[0, 1]),
            }
            for m in inv_metrics
        ],
        "task1_classical_best_params": cls_best_params,
        "task1_mlp_best_params": mlp_cls_best_params,
        "task1_mlp_sweep": mlp_cls_sweep_df.to_dict(orient="records"),
        "task1_classical_sweep": cls_sweep_df.to_dict(orient="records"),
        "task1_error_diagnostics": inv_err_diags,
        "task1_four_way_ablation": four_way_df.to_dict(orient="records"),
        "task1_rf_importances_inv": inv_rf_imp.round(6).to_dict(orient="records"),
        "task1_rf_importances_raw": raw_rf_imp.round(6).to_dict(orient="records"),
        "u2_sign_physics": u2_physics_df.to_dict(orient="records"),
        "task1_fit_diagnostics": {
            "Invariants_MLP": diagnose_fit_regime(inv_history),
            "Raw_MLP": diagnose_fit_regime(raw_history),
        },
        "task3_main": [
            {
                "model": r.model_name,
                "mse": r.mse,
                "rmse_m": round(r.rmse, 6),
                "rmse_mm": round(r.rmse * 1000.0, 4),
                "r2": round(r.r2, 6),
            }
            for r in reg_metrics
        ],
        "task3_classical_best_params": reg_best_params,
        "task3_mlp_best_params": mlp_reg_best_params,
        "task3_mlp_sweep": mlp_reg_sweep_df.to_dict(orient="records"),
        "task3_ablations": reg_ablation_df.to_dict(orient="records"),
        "cross_condition_full": robustness_df.to_dict(orient="records"),
        "cross_condition_summary": robustness_summary.to_dict(orient="records"),
    }
    json_path = export_metrics_summary_json(out / "metrics_summary.json", summary_payload)
    print(f"\nArtifacts exported to {out}: {[p.name for p in fig_paths]} + {report_path.name} + {json_path.name}")


def main() -> None:
    """Parse CLI arguments and run the end-to-end Project A pipeline."""
    default_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Project A Structural Health Monitoring Pipeline")
    parser.add_argument("--data-dir", type=Path, default=default_root, help="Directory containing .rpt files")
    parser.add_argument("--output-dir", type=Path, default=default_root / "outputs", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.output_dir, random_state=args.seed)


if __name__ == "__main__":
    main()
