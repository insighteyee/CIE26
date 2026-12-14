"""Phase 7: Engineering synthesis, diagnostic plots, and ablation reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .classification import ClassificationMetrics, TrainingHistory
from .ingestion import SimulationRun
from .localization_defense import ObservabilityAudit
from .preprocessing import compute_kinematic_invariants, mask_initial_steps
from .regression import RegressionMetrics

PALETTE_1: list[str] = ["#236B77", "#B66B53", "#844438", "#568A98", "#9BA13B", "#319E79"]
REF_DARK: str = "#23211E"


def configure_plot_style() -> None:
    """Apply canonical Inter typography and CIE26 Matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
        }
    )


configure_plot_style()


def _save_fig_dual(fig: plt.Figure, png_path: Path, dpi: int = 300) -> Path:
    """Export figure as high-DPI PNG and vector PDF, then close it cleanly."""
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(png_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return png_path


def compare_feature_regimes(
    raw_metrics: Sequence[ClassificationMetrics],
    invariant_metrics: Sequence[ClassificationMetrics],
) -> pd.DataFrame:
    """Quantify performance deltas between raw displacement inputs and kinematic invariants."""
    raw_by_name = {m.model_name: m for m in raw_metrics}
    inv_by_name = {m.model_name: m for m in invariant_metrics}

    rows: list[dict[str, float | int | str]] = []
    for name in inv_by_name:
        inv_m = inv_by_name[name]
        raw_m = raw_by_name.get(name)
        if raw_m is None:
            continue
        raw_fn = int(raw_m.confusion_matrix[1, 0])
        inv_fn = int(inv_m.confusion_matrix[1, 0])
        rows.append(
            {
                "model_name": name,
                "raw_acc": round(raw_m.accuracy, 4),
                "inv_acc": round(inv_m.accuracy, 4),
                "delta_acc": round(inv_m.accuracy - raw_m.accuracy, 4),
                "raw_recall": round(raw_m.recall, 4),
                "inv_recall": round(inv_m.recall, 4),
                "raw_f1": round(raw_m.f1_score, 4),
                "inv_f1": round(inv_m.f1_score, 4),
                "delta_f1": round(inv_m.f1_score - raw_m.f1_score, 4),
                "raw_auc": round(raw_m.roc_auc, 4),
                "inv_auc": round(inv_m.roc_auc, 4),
                "delta_auc": round(inv_m.roc_auc - raw_m.roc_auc, 4),
                "raw_fn": raw_fn,
                "inv_fn": inv_fn,
            }
        )
    return pd.DataFrame(rows)


def diagnose_fit_regime(
    history: TrainingHistory,
    underfit_loss_tol: float = 0.4,
) -> dict[str, str | float | bool]:
    """Verify underfitting resolution prior to overfitting mitigation."""
    if not history.train_loss or not history.val_loss:
        raise ValueError("TrainingHistory must contain non-empty loss trajectories")

    final_train = float(history.train_loss[-1])
    final_val = float(history.val_loss[-1])
    min_train = float(min(history.train_loss))
    min_val = float(min(history.val_loss))
    gap = final_val - final_train

    underfit_resolved = min_train <= underfit_loss_tol and min_val <= underfit_loss_tol
    if not underfit_resolved:
        regime = "underfitting"
    elif gap > 0.15:
        regime = "overfitting_mitigated_by_early_stopping"
    else:
        regime = "well_fitted"

    return {
        "regime": regime,
        "underfit_resolved": underfit_resolved,
        "min_train_loss": round(min_train, 6),
        "min_val_loss": round(min_val, 6),
        "final_train_loss": round(final_train, 6),
        "final_val_loss": round(final_val, 6),
        "generalization_gap": round(gap, 6),
        "stopped_epoch": int(history.stopped_epoch),
    }


def render_diagnostic_figures(
    output_dir: Path,
    cls_metrics: Sequence[ClassificationMetrics],
    reg_metrics: Sequence[RegressionMetrics],
    histories: dict[str, TrainingHistory],
) -> list[Path]:
    """Generate diagnostic plots for training curves, ROC, confusion matrices, and regression."""
    configure_plot_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    palette_1 = PALETTE_1

    # 1. MLP Loss Curves (Raw + Smoothed)
    if histories:
        fig, axes = plt.subplots(1, len(histories), figsize=(6 * len(histories), 4.5), squeeze=False)
        for idx, (label, hist) in enumerate(histories.items()):
            ax = axes[0, idx]
            epochs = np.arange(1, len(hist.train_loss) + 1)
            ax.plot(epochs, hist.train_loss, alpha=0.25, color=palette_1[0], label="Train (raw)")
            ax.plot(epochs, hist.val_loss, alpha=0.25, color=palette_1[1], label="Val (raw)")
            ax.plot(epochs, hist.smoothed_train_loss, color=palette_1[0], lw=2, label="Train (MA)")
            ax.plot(epochs, hist.smoothed_val_loss, color=palette_1[1], lw=2, label="Val (MA)")
            ax.axvline(hist.stopped_epoch, color=palette_1[2], ls="--", lw=1.2, label=f"Stop @ {hist.stopped_epoch}")
            ax.set_title(f"{label} — BCE Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Binary Cross-Entropy")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        saved_paths.append(_save_fig_dual(fig, out / "mlp_loss_curves.png"))

    # 2. Classification ROC Curves
    if cls_metrics:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        for idx, m in enumerate(cls_metrics):
            ax.plot(
                m.fpr,
                m.tpr,
                lw=2,
                color=palette_1[idx % len(palette_1)],
                label=f"{m.model_name} (AUC = {m.roc_auc:.4f})",
            )
        ax.plot([0, 1], [0, 1], color=REF_DARK, ls="--", lw=1.1, alpha=0.75, label="Random Baseline")
        ax.set_title("Task 1: Receiver Operating Characteristic (ROC)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        saved_paths.append(_save_fig_dual(fig, out / "classification_roc_curves.png"))

        # 3. Confusion Matrix Grid
        n_cls = len(cls_metrics)
        fig, axes = plt.subplots(1, n_cls, figsize=(3.6 * n_cls, 3.6), squeeze=False)
        for idx, m in enumerate(cls_metrics):
            ax = axes[0, idx]
            im = ax.imshow(m.confusion_matrix, cmap="Blues", vmin=0)
            for r in range(2):
                for c in range(2):
                    val = int(m.confusion_matrix[r, c])
                    txt_color = "white" if val > 90 else "black"
                    ax.text(c, r, str(val), ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred 0", "Pred 1"])
            ax.set_yticklabels(["True 0", "True 1"])
            ax.set_title(f"{m.model_name}\nRec={m.recall:.2f}, tau={m.threshold:.2f}", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        saved_paths.append(_save_fig_dual(fig, out / "classification_confusion_matrices.png"))

    # 4. Regression Benchmark & Parity Plot
    if reg_metrics:
        names = [r.model_name for r in reg_metrics]
        rmses_mm = [r.rmse * 1000.0 for r in reg_metrics]
        r2s = [r.r2 for r in reg_metrics]
        reg_palette = ["#B66B53", "#568A98", "#9BA13B", "#236B77"]
        colors = [reg_palette[idx % len(reg_palette)] for idx in range(len(names))]
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3))
        ax1.bar(names, rmses_mm, color=colors)
        ax1.set_title("Task 3: Test RMSE (millimeters)")
        ax1.set_ylabel("RMSE [mm]")
        ax1.tick_params(axis="x", rotation=15)
        ax1.grid(axis="y", alpha=0.3)

        ax2.bar(names, r2s, color=colors[: len(names)])
        ax2.set_title("Task 3: Test Coefficient of Determination ($R^2$)")
        ax2.set_ylabel("$R^2$")
        ax2.set_ylim(min(0.99, min(r2s) - 0.002), 1.0005)
        ax2.tick_params(axis="x", rotation=15)
        ax2.grid(axis="y", alpha=0.3)

        for idx, r in enumerate(reg_metrics):
            if r.y_true is not None and r.y_pred is not None:
                ax3.scatter(
                    r.y_true,
                    r.y_pred,
                    s=14,
                    alpha=0.65,
                    color=colors[idx % len(colors)],
                    label=f"{r.model_name} ($R^2$={r.r2:.5f})",
                )
        if any(r.y_true is not None for r in reg_metrics):
            y_all = np.concatenate([r.y_true for r in reg_metrics if r.y_true is not None])
            lims = [float(np.min(y_all)), float(np.max(y_all))]
            ax3.plot(lims, lims, color=REF_DARK, ls="--", lw=1.2, label="Parity ($y = \\hat{y}$)")
            ax3.legend(fontsize=8, loc="upper left")
        ax3.set_title("Task 3: Regression Parity Plot")
        ax3.set_xlabel("True Displacement [m]")
        ax3.set_ylabel("Predicted Displacement [m]")
        ax3.grid(alpha=0.3)

        fig.tight_layout()
        saved_paths.append(_save_fig_dual(fig, out / "regression_benchmark.png"))

    return saved_paths


def render_hyperparameter_sensitivity(
    output_dir: Path,
    cls_sweep_df: pd.DataFrame,
    mlp_cls_sweep_df: pd.DataFrame,
    reg_sweep_df: pd.DataFrame,
    mlp_reg_sweep_df: pd.DataFrame,
) -> Path:
    """Plot classical and MLP hyperparameter sensitivity curves across Task 1 and Task 3."""
    configure_plot_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8))

    # Panel A: Classical Task 1 C sensitivity (LR, Linear SVM, RBF SVM)
    ax = axes[0, 0]
    for idx, model_name in enumerate(("LogisticRegression", "SVM_Linear", "SVM_RBF")):
        sub = cls_sweep_df[(cls_sweep_df["model"] == model_name) & (cls_sweep_df["param_name"] == "C")].copy()
        if not sub.empty:
            xs = sub["param_value"].astype(float).to_numpy()
            ys = sub["val_loss"].to_numpy()
            ax.semilogx(xs, ys, marker="o", lw=2, color=PALETTE_1[idx], label=model_name)
    ax.set_title("Task 1 Classical: Regularization $C$ vs. Val Log-Loss")
    ax.set_xlabel("Inverse Regularization Parameter $C$")
    ax.set_ylabel("Validation Log-Loss (BCE)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: Task 1 MLP Sensitivity (Val BCE & Test Acc across sweep configs)
    ax = axes[0, 1]
    x_pos = np.arange(len(mlp_cls_sweep_df))
    bars = ax.bar(x_pos, mlp_cls_sweep_df["min_val_bce"], color=PALETTE_1[0], alpha=0.85, label="Min Val BCE")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(mlp_cls_sweep_df["tag"], rotation=38, ha="right", fontsize=7.5)
    ax.set_title("Task 1 MLP: Hyperparameter Sensitivity (Val BCE)")
    ax.set_ylabel("Min Validation BCE")
    ax.grid(axis="y", alpha=0.3)
    best_idx = int(mlp_cls_sweep_df["min_val_bce"].idxmin())
    bars[best_idx].set_color(PALETTE_1[5])

    # Panel C: Task 3 Classical Ridge alpha sensitivity
    ax = axes[1, 0]
    r_sub = reg_sweep_df[(reg_sweep_df["model"] == "RidgeRegression") & (reg_sweep_df["param_name"] == "alpha")].copy()
    if not r_sub.empty:
        xs = r_sub["param_value"].astype(float).to_numpy()
        ys = r_sub["val_rmse_mm"].to_numpy()
        ax.semilogx(xs, ys, marker="s", lw=2, color=PALETTE_1[1], label="Ridge Val RMSE")
    ax.set_title("Task 3 Ridge: Regularization $\\alpha$ vs. Val RMSE")
    ax.set_xlabel("Ridge Penalty $\\alpha$")
    ax.set_ylabel("Validation RMSE [mm]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel D: Task 3 MLPRegressor Sensitivity (Val vs Test RMSE)
    ax = axes[1, 1]
    rx = np.arange(len(mlp_reg_sweep_df))
    w = 0.38
    ax.bar(rx - w / 2, mlp_reg_sweep_df["min_val_rmse_mm"], width=w, color=PALETTE_1[3], label="Val RMSE [mm]")
    ax.bar(rx + w / 2, mlp_reg_sweep_df["test_rmse_mm"], width=w, color=PALETTE_1[4], label="Test RMSE [mm]")
    ax.axhline(1.055, color=REF_DARK, ls="--", lw=1.2, label="2-Step Linear Extrap. (1.055 mm)")
    ax.set_xticks(rx)
    ax.set_xticklabels(mlp_reg_sweep_df["tag"], rotation=38, ha="right", fontsize=7.5)
    ax.set_title("Task 3 MLPRegressor: Hyperparameter Sweep vs. Naive Baseline")
    ax.set_ylabel("RMSE [mm]")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.tight_layout()
    return _save_fig_dual(fig, out / "hyperparameter_sensitivity.png")


def render_feature_importance_and_u2_physics(
    output_dir: Path,
    inv_rf_imp: pd.DataFrame,
    raw_rf_imp: pd.DataFrame,
    runs: Sequence[SimulationRun],
) -> Path:
    """Plot RF feature importances alongside U2/U1 sign-flip physics and t=1.92-1.96s FP zone."""
    configure_plot_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Invariant RF feature importances (top 10)
    top_inv = inv_rf_imp.head(10).iloc[::-1]
    axes[0].barh(top_inv["feature"], top_inv["importance"], color=PALETTE_1[0])
    axes[0].set_title("Task 1 RF Feature Importance (Invariants)")
    axes[0].set_xlabel("Gini Importance")
    axes[0].grid(axis="x", alpha=0.3)

    # Panel B: Raw RF feature importances
    top_raw = raw_rf_imp.iloc[::-1]
    axes[1].barh(top_raw["feature"], top_raw["importance"], color=PALETTE_1[1])
    axes[1].set_title("Task 1 RF Feature Importance (Raw Channels)")
    axes[1].set_xlabel("Gini Importance")
    axes[1].grid(axis="x", alpha=0.3)

    # Panel C: Physical mechanism — top_U2/top_U1 (gamma_top) sign inversion on short 1MN/2MN test runs
    ax = axes[2]
    target_runs = [r for r in runs if r.geometry_tag == "short"]
    for idx, r in enumerate(target_runs):
        masked = mask_initial_steps(r)
        inv = compute_kinematic_invariants(masked)
        # Clip extreme t=2.0, 4.0 spikes purely for clear visual scale of the sign flip
        gamma_vis = np.clip(inv["gamma_top"].to_numpy(), -0.015, 0.015)
        ls = "-" if r.label == 0 else "--"
        color = PALETTE_1[0] if r.label == 0 else PALETTE_1[2]
        alpha = 0.95 if r.load_mn == 1.0 else 0.55
        ax.plot(masked.time, gamma_vis * 1e3, ls=ls, lw=1.8, color=color, alpha=alpha, label=r.run_id)
    ax.axhline(0.0, color=REF_DARK, ls=":", lw=1.0)
    ax.axvspan(1.88, 2.04, color=PALETTE_1[4], alpha=0.25, label="Pre-reversal FP zone (1.92–1.96 s)")
    ax.set_title("Physical Mechanism: $\\gamma_{\\mathrm{top}} = U_2/U_1$ Sign Flip")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("$\\gamma_{\\mathrm{top}}$ [$\\times 10^{-3}$, clipped at $\\pm 15$]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")

    fig.tight_layout()
    return _save_fig_dual(fig, out / "feature_importance_and_u2_physics.png")


def render_task3_baselines_and_loss(
    output_dir: Path,
    reg_ablation_df: pd.DataFrame,
    mlp_reg_hist: dict[str, list[float]],
) -> Path:
    """Plot Task 3 baseline & input-regime RMSE comparison plus tuned MLPRegressor MSE curves."""
    configure_plot_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    sub = reg_ablation_df[reg_ablation_df["target"] == "top_U1"].copy()
    sub["label"] = sub["input_regime"] + " | " + sub["model"]
    sub = sub.sort_values("rmse_mm", ascending=True)
    bar_colors = [
        PALETTE_1[2] if "Naive" in m or "Linear_Extrap" in m else (PALETTE_1[0] if "Combined" in reg else PALETTE_1[3])
        for m, reg in zip(sub["model"], sub["input_regime"])
    ]
    ax1.barh(sub["label"], sub["rmse_mm"], color=bar_colors)
    ax1.axvline(1.055, color=REF_DARK, ls="--", lw=1.2, label="2-Step Linear Extrap. (1.055 mm)")
    ax1.set_title("Task 3 (top_U1): Baselines & Input-Regime Ablation")
    ax1.set_xlabel("Test RMSE [mm]")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(fontsize=8)

    epochs = np.arange(1, len(mlp_reg_hist["train_loss"]) + 1)
    tr_rmse = np.sqrt(np.asarray(mlp_reg_hist["train_loss"])) * 1000.0
    va_rmse = np.sqrt(np.asarray(mlp_reg_hist["val_loss"])) * 1000.0
    ax2.semilogy(epochs, tr_rmse, color=PALETTE_1[0], lw=2.0, label="Train RMSE [mm]")
    ax2.semilogy(epochs, va_rmse, color=PALETTE_1[1], lw=2.0, label="Val RMSE [mm]")
    ax2.axhline(1.055, color=REF_DARK, ls="--", lw=1.2, label="2-Step Linear Extrap. (1.055 mm)")
    ax2.set_title("Tuned MLPRegressor Convergence (Log-Scale RMSE)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("RMSE [mm] (log scale)")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return _save_fig_dual(fig, out / "task3_baselines_and_loss.png")


def render_cross_condition_robustness(
    output_dir: Path,
    robustness_df: pd.DataFrame,
) -> Path:
    """Plot LOLO, LOGO, and 4-fold LOPO generalization across Raw, Pure Invariant, and Full Invariant regimes."""
    configure_plot_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharey=True)

    groups = [("LOLO", "Leave-One-Load-Out (Unseen Load)"), ("LOGO", "Leave-One-Geometry-Out (Unseen Tower)"), ("LOPO", "4-Fold LOPO CV (Mean across Pairs)")]
    regimes = ["Raw_8", "Pure_Invariants_11", "Full_Invariants_15"]
    models = ["LogisticRegression", "RandomForest", "MLP"]

    for ax, (grp, title) in zip(axes, groups):
        sub = robustness_df[robustness_df["group"] == grp]
        x = np.arange(len(models))
        w = 0.25
        for idx, reg in enumerate(regimes):
            means = [float(sub[(sub["regime"] == reg) & (sub["model"] == m)]["roc_auc"].mean()) for m in models]
            ax.bar(x + (idx - 1) * w, means, width=w, color=PALETTE_1[idx * 2 % len(PALETTE_1)], label=reg)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["LogReg", "RF", "MLP"])
        ax.set_ylim(0.0, 1.06)
        ax.grid(axis="y", alpha=0.3)
        if grp == "LOLO":
            ax.set_ylabel("Mean Test ROC-AUC")
            ax.legend(fontsize=7.5, loc="lower left")

    fig.tight_layout()
    return _save_fig_dual(fig, out / "cross_condition_robustness.png")


def export_metrics_summary_json(output_path: Path, payload: dict[str, Any]) -> Path:
    """Persist structured JSON summary of all verified pipeline metrics and sweeps."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without external dependencies."""
    if df.empty:
        return "_No records._"
    headers = [str(c) for c in df.columns]
    rows = [[str(v) for v in row] for row in df.to_numpy().tolist()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def export_synthesis_report(
    report_path: Path,
    ablation_df: pd.DataFrame,
    cls_metrics: Sequence[ClassificationMetrics],
    reg_metrics: Sequence[RegressionMetrics],
    audit: ObservabilityAudit,
    histories: dict[str, TrainingHistory] | None = None,
    extra_sections: dict[str, pd.DataFrame] | None = None,
) -> Path:
    """Export complete engineering synthesis report across all Project A tasks."""
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cls_df = pd.DataFrame(
        [
            {
                "Model": m.model_name,
                "Threshold (tau)": round(m.threshold, 3),
                "Accuracy": round(m.accuracy, 4),
                "Precision": round(m.precision, 4),
                "Recall": round(m.recall, 4),
                "F1": round(m.f1_score, 4),
                "ROC-AUC": round(m.roc_auc, 4),
                "FN (Missed Damage)": int(m.confusion_matrix[1, 0]),
                "FP (False Alarm)": int(m.confusion_matrix[0, 1]),
            }
            for m in cls_metrics
        ]
    )

    reg_df = pd.DataFrame(
        [
            {
                "Model": r.model_name,
                "Test MSE [m^2]": f"{r.mse:.4e}",
                "Test RMSE [m]": round(r.rmse, 6),
                "Test RMSE [mm]": round(r.rmse * 1000.0, 4),
                "Test R^2": round(r.r2, 6),
            }
            for r in reg_metrics
        ]
    )

    lines = [
        "# Project A — Engineering Synthesis Report",
        "",
        "## 1. Task 1: Global Anomaly Detection (Engineered Kinematic Invariants)",
        "",
        _df_to_markdown(cls_df),
        "",
        "![Task 1 ROC Curves](classification_roc_curves.png)",
        "",
        "![Task 1 Confusion Matrices](classification_confusion_matrices.png)",
        "",
        "## 2. Feature Engineering Ablation (Raw Displacements vs. Kinematic Invariants)",
        "",
        _df_to_markdown(ablation_df),
        "",
        "![Feature Importance and U2 Sign-Flip Physics](feature_importance_and_u2_physics.png)",
        "",
        "## 3. Task 2: Critical Observability Audit (Defect Localization Defense)",
        "",
        f"- **Monitored Nodes**: {audit.monitored_nodes}",
        f"- **Measured DOFs**: {audit.measured_dofs}",
        f"- **Measurement Operator Rank Bound**: {audit.rank_bound}",
        "",
        audit.formal_justification_markdown.strip(),
        "",
        "### Empirical Cross-Load Global Compliance Separations (Scalar Ambiguity)",
        "",
        _df_to_markdown(audit.empirical_compliance_collisions.head(8)),
        "",
        "### Required Sensor Modalities for Level 2 Localization",
        "",
    ]
    for mod in audit.required_modalities:
        lines.append(f"- {mod}")

    lines.extend(
        [
            "",
            "## 4. Task 3: Top-Node Displacement Prediction (System Identification)",
            "",
            _df_to_markdown(reg_df),
            "",
            "![Task 3 Regression Benchmark & Parity Plot](regression_benchmark.png)",
            "",
            "![Task 3 Baselines and MLP Convergence](task3_baselines_and_loss.png)",
            "",
        ]
    )

    if histories:
        diag_rows = [{"Model": name, **diagnose_fit_regime(hist)} for name, hist in histories.items()]
        diag_df = pd.DataFrame(diag_rows)
        lines.extend(
            [
                "## 5. Underfitting-Before-Overfitting Diagnostic Verification",
                "",
                _df_to_markdown(diag_df),
                "",
                "![MLP Training and Validation Loss Curves](mlp_loss_curves.png)",
                "",
            ]
        )

    if extra_sections:
        sec_idx = 6
        for title, df in extra_sections.items():
            lines.extend([f"## {sec_idx}. {title}", "", _df_to_markdown(df), ""])
            if "Hyperparameter" in title and sec_idx == 6:
                lines.extend(["![Hyperparameter Sensitivity](hyperparameter_sensitivity.png)", ""])
            if "Cross-Condition" in title:
                lines.extend(["![Cross-Condition Robustness](cross_condition_robustness.png)", ""])
            sec_idx += 1

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
