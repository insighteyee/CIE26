# Pipeline Architecture & Codebase Contracts

## Scope
Defines the module boundaries, canonical data containers, feature matrix shapes, and known quirks for `Project_A/` and CIE26 exercise directories (`ex1/`, `ex2/`, and future `ex*/` or `Project_*/` folders).

## Repository Layout & Module Contracts

### `Project_A/` (7-Phase SHM Pipeline)
Entry point: `Project_A/main.py` (`run_pipeline(data_dir, output_dir, random_state=42)`).

| Phase | Module (`Project_A/src/`) | Primary Entrypoints | Output Type / Shape |
| :--- | :--- | :--- | :--- |
| 1. Ingestion | `ingestion.py` | `load_dataset(root_dir)`, `parse_rpt_file(path)`, `verify_runs(runs)` | `list[SimulationRun]` (8 runs), verification `DataFrame` |
| 2. Preprocessing | `preprocessing.py` | `mask_initial_steps`, `compute_kinematic_invariants`, `extract_temporal_statistics`, `build_feature_matrix`, `build_raw_feature_matrix`, `fit_pca_projection`, `apply_pca_projection` | `X_inv_df`: `(800, 15)`, `X_raw_df`: `(800, 8)`, `y`: `(800,)` |
| 3. Partitioning | `partitioning.py` | `split_by_simulation_run`, `standardize_splits` | `DatasetSplits` (run-grouped, train-only `StandardScaler`) |
| 4. Task 1 (Cls) | `classification.py` | `train_classical_classifiers`, `train_mlp_classifier`, `calibrate_recall_threshold`, `evaluate_classifier`, `NumpyMLPClassifier` | `dict[str, estimator]`, `TrainingHistory`, `ClassificationMetrics` |
| 5. Task 2 (Obs) | `localization_defense.py` | `audit_localization_observability(runs, tol=1e-3)` | `ObservabilityAudit` |
| 6. Task 3 (Reg) | `regression.py` | `build_regression_dataset`, `train_classical_regressors`, `train_mlp_regressor`, `evaluate_regressor`, `NumpyMLPRegressor` | `X_reg`: `(760, 9)`, `y_reg`: `(760,)`, `RegressionMetrics` |
| 7. Synthesis | `synthesis.py` | `compare_feature_regimes`, `diagnose_fit_regime`, `render_diagnostic_figures`, `export_synthesis_report` | 4 `.png` figures + `outputs/synthesis_report.md` |

### Canonical Data Contracts (`Project_A`)
- **`CANONICAL_CHANNELS`** (8 float64 columns in meters):
  `("top_U_mag", "top_U1", "top_U2", "top_U3", "arm_U_mag", "arm_U1", "arm_U2", "arm_U3")`
- **`SimulationRun`** (`frozen=True`): `run_id` (`c{0|1}_{long|short}_{1|2}MN`), `file_path`, `label` (`0` healthy, `1` damaged), `geometry_tag` (`"long"` / `"short"`), `load_mn`, `node_ids: (top_node, arm_node)`, `time: (N,)`, `channels: DataFrame(N, 8)`.
- **Invariant Feature Columns** (15):
  `delta_U1`, `delta_U2`, `delta_U3`, `delta_U_mag`, `norm_delta_U1`, `norm_delta_U2`, `norm_delta_U3`, `norm_delta_U_mag`, `kappa`, `kappa_u1`, `gamma_top`, `gamma_arm`, `gamma_top_mag`, `gamma_arm_mag`, `arm_u3_u1_ratio`.
- **Regression Feature Layout** (`lag_steps=5`, `include_concurrent_load_node=True`):
  `[top_U1(t*-1), ..., top_U1(t*-5), arm_U1(t*), arm_U2(t*), arm_U3(t*), arm_U_mag(t*)]` (9 features; 95 samples/run × 8 runs = 760 rows).
- **Neural Network Interfaces**: Both `NumpyMLPClassifier` (`(d, 32, 16, 1)`, He/Xavier init, ReLU + Sigmoid, mini-batch Adam) and `NumpyMLPRegressor` (`(d, 32, 16, 1)`, ReLU + Linear, target-standardized MSE) expose scikit-learn-compatible `.predict_proba(X)` / `.predict(X)`.

### Course Exercise Directories (`ex1/`, `ex2/`)
- `ex1/`: Biomechanical IMU gait dataset (`imu_walk.csv`) + `AI_exercise_I_solutions.ipynb` + `cie-exercise-ai-1-summary.md`.
- `ex2/`: `MELBOURNE_HOUSE_PRICES_LESS.csv` + `RF_DT_SVM_exercise.ipynb` + `Feedforward_neural_network.ipynb`.

## Known Pitfalls & Compatibility Notes
1. **Heterogeneous Abaqus Mesh Node IDs & Column Order:** Raw `.rpt` files do *not* share uniform node IDs (`N:83/N:156` Long, `N:359/N:333` Healthy Short, `N:257/N:231` Damaged Short) and swap column order between Long and Short meshes. Always rely on `ingestion._identify_top_and_arm_nodes` (kinematic $\max|U_3|/\max|U_1|$ ratio: pinnacle `< 0.01`, cross-arm `~0.48–0.50`) rather than hardcoded node IDs.
2. **Import Path Convention:** `Project_A/main.py` imports `from src.<module> import ...`. External scripts running from repo root must prepend `Project_A` to `sys.path` before importing `src.*`.
3. **Matplotlib Headless Backend:** `Project_A/src/synthesis.py` calls `matplotlib.use("Agg")`, and all scripts must enforce `MPLBACKEND=Agg` to avoid GUI blocking in headless shells.
4. **CalibratedClassifierCV API:** scikit-learn 1.9.1 in `cie26` uses `CalibratedClassifierCV(SVC(...), ensemble=False)` for probability calibration of linear/RBF SVMs.
