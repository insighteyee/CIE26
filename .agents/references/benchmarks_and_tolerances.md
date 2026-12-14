# Benchmarks & Numerical Tolerances

## Scope
Authoritative pass/fail acceptance thresholds and verified reference metrics for `Project_A/` regression audits and general CIE26 ML pipeline validation.

## Phase 1–3: Data Integrity & Partitioning Tolerances (`Project_A`)

| Check | Requirement / Threshold | Verified Baseline (`seed=42`) |
| :--- | :--- | :--- |
| Discovered `.rpt` runs | `len(runs) == 8` (4 healthy, 4 damaged) | `8` runs (`4` class 0, `4` class 1) |
| Raw time grid | Uniform $\Delta t = 0.04\text{ s}$, $t \in [0.0, 4.0]\text{ s}$, `n_steps == 101` | `101` steps/run, `dt_s == 0.04` |
| Masked active steps | `100` steps/run (`800` total classification rows) | `800` rows × `15` invariants / `8` raw |
| Euclidean norm consistency | $\max \lvert U_{\text{mag}} - \|(U_1,U_2,U_3)\|_2 \rvert < 10^{-5}\text{ m}$ | $\le 8.45 \times 10^{-7}\text{ m}$ |
| NaN / Inf check | Strictly `0` NaN and `0` Inf values | `0` NaN, `0` Inf |
| Kinematic node separation | Pinnacle $\lvert U_3\rvert/\lvert U_1\rvert < 0.05$; Cross-arm $> 0.40$ | Top `0.007–0.010`; Arm `0.477–0.496` |
| Run-grouped split isolation | Disjoint `train_run_ids`, `val_run_ids`, `test_run_ids`; both classes in every split | 4 train / 2 val / 2 test runs (zero overlap) |
| Scaler leak-free check | `X_train` mean $\approx 0$ ($\lvert\mu\rvert < 10^{-9}$), std $\approx 1$ ($\lvert\sigma - 1\rvert < 10^{-9}$) | Exact within float64 machine precision |

## Phase 4: Task 1 Classification Benchmarks (Engineered Invariants, `seed=42`)

| Model | Verified Test Acc | Verified Recall | Verified F1 | Verified ROC-AUC | Verified FN | Acceptance Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `LogisticRegression` | `0.8450` | `1.0000` | `0.8658` | `1.0000` | `0` | `Recall == 1.0`, `FN == 0`, `AUC >= 0.99` |
| `SVM_Linear` | `0.5000` | `1.0000` | `0.6667` | `0.9999` | `0` | `Recall == 1.0`, `FN == 0`, `AUC >= 0.99` (`StratifiedGroupKFold(2)`) |
| `SVM_RBF` | `0.9900` | `1.0000` | `0.9901` | `0.9900` | `0` | `Recall == 1.0`, `FN == 0`, `Acc >= 0.98`, `AUC >= 0.98` |
| `RandomForest` | `0.9900` | `1.0000` | `0.9901` | `1.0000` | `0` | `Recall == 1.0`, `FN == 0`, `Acc >= 0.98`, `AUC >= 0.99` |
| `MLP` (default / tuned) | `0.9950` | `1.0000` | `0.9950` | `0.9982–0.9998` | `0` | `Recall == 1.0`, `FN == 0`, `Acc >= 0.99`, `AUC >= 0.995` |

- **Underfitting-First Gate:** `diagnose_fit_regime` requires `min_train_loss <= 0.4` and `min_val_loss <= 0.4` (`underfit_resolved == True`). Verified tuned `Invariants_MLP` (`lr=3e-3`): `min_train_loss = 0.000514`, `min_val_loss = 0.010594`, `regime = "well_fitted"`, `stopped_epoch = 112`.
- **Invariant vs. Raw Ablation:** Linear models (`LogisticRegression`, `SVM_Linear`) must show positive ROC-AUC gain with invariants over raw amplitudes; Pure Dimensionless Invariants (11 features) achieve `0.9600` LR Acc, `0.9950` RF Acc, and `0.9825` LOGO MLP Recall (`AUC = 0.9942`).

## Phase 5: Task 2 Observability Audit Checks

| Metric | Expected Threshold | Verified Baseline |
| :--- | :--- | :--- |
| `monitored_nodes` | `== 2` | `2` |
| `measured_dofs` / `rank_bound` | `== 6` | `6` |
| Minimum cross-class $\Delta\kappa$ | $< 10^{-3}$ (confirms near-collision) | `8.2e-05` (`c0_short_2MN` vs `c1_short_1MN`) |
| `required_modalities` | `>= 3` concrete local sensor modalities | `4` modalities |

## Phase 6: Task 3 Displacement Regression Benchmarks (`top_U1`, `lag_steps=5`, `seed=42`)

| Model | Verified MSE ($\text{m}^2$) | Verified RMSE ($\text{m}$) | Verified $R^2$ | Acceptance Threshold |
| :--- | :---: | :---: | :---: | :--- |
| `RidgeRegression` | `3.7311e-07` | `0.000611` | `0.999871` | `RMSE <= 0.0010 m`, `R2 >= 0.999` (beats 2-step linear extrap. `0.001055 m`) |
| `RandomForestRegressor` | `2.1905e-06` | `0.001480` | `0.999242` | `RMSE <= 0.0020 m`, `R2 >= 0.998` |
| `MLPRegressor` (default / tuned) | `5.9985e-06` / `6.8226e-06` | `0.002449` / `0.002612` | `0.997923` / `0.997638` | `RMSE <= 0.0035 m`, `R2 >= 0.995` (val RMSE `0.000611 m`) |

## Required Output Artifacts (`Project_A/outputs/` & Reports)
- `mlp_loss_curves.png` (+ `.pdf`)
- `classification_roc_curves.png` (+ `.pdf`)
- `classification_confusion_matrices.png` (+ `.pdf`)
- `regression_benchmark.png` (+ `.pdf`)
- `hyperparameter_sensitivity.png` (+ `.pdf`)
- `feature_importance_and_u2_physics.png` (+ `.pdf`)
- `task3_baselines_and_loss.png` (+ `.pdf`)
- `cross_condition_robustness.png` (+ `.pdf`)
- `synthesis_report.md` & `metrics_summary.json`
- `Project_A/projectA.qmd` → `Project_A/projectA.pdf` & `Project_A/report.md`
