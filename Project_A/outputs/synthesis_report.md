# Project A — Engineering Synthesis Report

## 1. Task 1: Global Anomaly Detection (Engineered Kinematic Invariants)

| Model | Threshold (tau) | Accuracy | Precision | Recall | F1 | ROC-AUC | FN (Missed Damage) | FP (False Alarm) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.021 | 0.845 | 0.7634 | 1.0 | 0.8658 | 1.0 | 0 | 31 |
| SVM_Linear | 0.28 | 0.5 | 0.5 | 1.0 | 0.6667 | 0.9999 | 0 | 100 |
| SVM_RBF | 0.439 | 0.99 | 0.9804 | 1.0 | 0.9901 | 0.99 | 0 | 2 |
| RandomForest | 0.34 | 0.99 | 0.9804 | 1.0 | 0.9901 | 1.0 | 0 | 2 |
| MLP | 0.25 | 0.995 | 0.9901 | 1.0 | 0.995 | 0.9982 | 0 | 1 |

![Task 1 ROC Curves](classification_roc_curves.png)

![Task 1 Confusion Matrices](classification_confusion_matrices.png)

## 2. Feature Engineering Ablation (Raw Displacements vs. Kinematic Invariants)

| model_name | raw_acc | inv_acc | delta_acc | raw_recall | inv_recall | raw_f1 | inv_f1 | delta_f1 | raw_auc | inv_auc | delta_auc | raw_fn | inv_fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.5 | 0.845 | 0.345 | 1.0 | 1.0 | 0.6667 | 0.8658 | 0.1991 | 0.7827 | 1.0 | 0.2173 | 0 | 0 |
| SVM_Linear | 0.47 | 0.5 | 0.03 | 0.94 | 1.0 | 0.6395 | 0.6667 | 0.0272 | 0.211 | 0.9999 | 0.7889 | 6 | 0 |
| SVM_RBF | 0.955 | 0.99 | 0.035 | 1.0 | 1.0 | 0.9569 | 0.9901 | 0.0332 | 0.9885 | 0.99 | 0.0015 | 0 | 0 |
| RandomForest | 0.98 | 0.99 | 0.01 | 1.0 | 1.0 | 0.9804 | 0.9901 | 0.0097 | 0.9979 | 1.0 | 0.0021 | 0 | 0 |
| MLP | 1.0 | 0.995 | -0.005 | 1.0 | 1.0 | 1.0 | 0.995 | -0.005 | 1.0 | 0.9982 | -0.0018 | 0 | 0 |

![Feature Importance and U2 Sign-Flip Physics](feature_importance_and_u2_physics.png)

## 3. Task 2: Critical Observability Audit (Defect Localization Defense)

- **Monitored Nodes**: 2
- **Measured DOFs**: 6
- **Measurement Operator Rank Bound**: 6

### Task 2 (Level 2 SHM): Four-Part Defense of Unsolvability & Ill-Posedness

0. **Dataset-Level Blocker — Absence of Ground-Truth Spatial Labels**:
   Before physical observability is even invoked, the provided FEM dataset encodes **only binary global health labels** (`class_0_perfect_structure(healthy)` vs. `class_1_imperfect_structure(damaged)`) with a single damaged simulation per `(geometry, load)` combination. No defect coordinates, member IDs, or elevation zone targets exist anywhere in the dataset or filenames; consequently, supervised Level 2 spatial classification or regression cannot be trained or evaluated on the provided data.

1. **Rank-Deficient Observation Operator**:
   Even if spatial defect labels were supplied, let $u(t) \in \mathbb{R}^{N_{\text{dof}}}$ denote the full 3D lattice space-truss nodal displacement vector ($N_{\text{dof}} \gg 6$). The two-node sensor configuration (pinnacle and cross-arm) defines a linear measurement operator $C \in \mathbb{R}^{6 \times N_{\text{dof}}}$ such that $y(t) = C u(t) \in \mathbb{R}^{6}$. Therefore:
   $$\operatorname{rank}(C) \le 6 \ll N_{\text{dof}}, \qquad \dim(\ker(C)) \ge N_{\text{dof}} - 6.$$

2. **Non-Uniqueness of Stiffness Perturbations (Inverse Problem Indeterminacy)**:
   Under a structural damage perturbation $\Delta K = \sum_{e=1}^{M} \delta_e K_e$ across $M$ truss members, quasi-static equilibrium satisfies $(K_0 - \Delta K) u = f$. Because only $C K(\delta)^{-1} f$ is observed in $\mathbb{R}^{6}$, mapping $M \gg 6$ unknown element damage parameters $\delta \in \mathbb{R}^M$ from at most 6 spatial components has Jacobian rank at most 6 and nullspace dimension $\ge M - 6$. Distinct member fractures at different elevations or opposing truss faces can induce identical macro-compliance changes at the two measured nodes. Empirically, even scalar global compliance overlaps across load states (minimum cross-class cross-load separation $\Delta \kappa = 0.000082$ between `c0_short_2MN` and `c1_short_1MN`), confirming that a single global compliance descriptor cannot uniquely invert structural state across operating loads.

3. **Absence of Spatial Strain Gradients**:
   Localizing damage to an elevation tier or truss quadrant requires spatial derivatives $\nabla u$ (strain fields) or higher-order vibration mode shapes $\phi_r(x)$ across distributed coordinates. With only two global measurement points, $\nabla u$ along the tower body is unobserved, making Level 2 spatial localization mathematically non-identifiable without denser local instrumentation.

### Empirical Cross-Load Global Compliance Separations (Scalar Ambiguity)

| run_a | run_b | label_a | label_b | kappa_diff | top_u1_peak_diff_m | within_tol |
| --- | --- | --- | --- | --- | --- | --- |
| c0_long_1MN | c1_long_1MN | 0 | 1 | 0.001915 | 0.003599 | False |
| c0_long_1MN | c1_long_2MN | 0 | 1 | 0.004408 | 0.099895 | False |
| c0_long_2MN | c1_long_1MN | 0 | 1 | 0.00066 | 0.089062 | True |
| c0_long_2MN | c1_long_2MN | 0 | 1 | 0.001833 | 0.007233 | False |
| c0_short_1MN | c1_short_1MN | 0 | 1 | 0.003383 | 0.002776 | False |
| c0_short_1MN | c1_short_2MN | 0 | 1 | 0.006547 | 0.061433 | False |
| c0_short_2MN | c1_short_1MN | 0 | 1 | 8.2e-05 | 0.053089 | True |
| c0_short_2MN | c1_short_2MN | 0 | 1 | 0.003246 | 0.005568 | False |

### Required Sensor Modalities for Level 2 Localization

- Distributed uniaxial/rosette strain gauge arrays along primary leg and diagonal bracing tiers
- Multi-elevation triaxial accelerometer network for mode-shape curvature and modal strain energy
- Fiber Bragg Grating (FBG) optical strain sensing along critical load-transfer paths
- Full-field Digital Image Correlation (DIC) for localized spatial displacement gradients

## 4. Task 3: Top-Node Displacement Prediction (System Identification)

| Model | Test MSE [m^2] | Test RMSE [m] | Test RMSE [mm] | Test R^2 |
| --- | --- | --- | --- | --- |
| RidgeRegression | 3.7311e-07 | 0.000611 | 0.6108 | 0.999871 |
| RandomForestRegressor | 2.1905e-06 | 0.00148 | 1.48 | 0.999242 |
| MLPRegressor | 6.8226e-06 | 0.002612 | 2.612 | 0.997638 |

![Task 3 Regression Benchmark & Parity Plot](regression_benchmark.png)

![Task 3 Baselines and MLP Convergence](task3_baselines_and_loss.png)

## 5. Underfitting-Before-Overfitting Diagnostic Verification

| Model | regime | underfit_resolved | min_train_loss | min_val_loss | final_train_loss | final_val_loss | generalization_gap | stopped_epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Invariants_MLP | well_fitted | True | 0.000514 | 0.010594 | 0.000514 | 0.014603 | 0.014089 | 112 |
| Raw_MLP | well_fitted | True | 0.007719 | 0.007712 | 0.007719 | 0.008203 | 0.000484 | 300 |

![MLP Training and Validation Loss Curves](mlp_loss_curves.png)

## 6. Hyperparameter Tuning Summary (Task 1 MLP)

| tag | hidden_units | lr | l2_reg | batch_size | min_train_bce | min_val_bce | stopped_epoch | val_auc | test_acc | test_f1 | test_fn | test_fp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arch_(16,) | (16,) | 0.001 | 0.0001 | 16 | 0.003177 | 0.036788 | 300 | 0.999 | 0.99 | 0.9901 | 0 | 2 |
| arch_(32,16) | (32, 16) | 0.001 | 0.0001 | 16 | 0.00078 | 0.013944 | 172 | 1.0 | 0.995 | 0.995 | 0 | 1 |
| arch_(64,32) | (64, 32) | 0.001 | 0.0001 | 16 | 0.000912 | 0.045931 | 129 | 0.9988 | 0.995 | 0.995 | 0 | 1 |
| lr_3e-4 | (32, 16) | 0.0003 | 0.0001 | 16 | 0.001798 | 0.018747 | 300 | 0.9997 | 0.995 | 0.995 | 0 | 1 |
| lr_3e-3 | (32, 16) | 0.003 | 0.0001 | 16 | 0.000514 | 0.010594 | 112 | 1.0 | 0.995 | 0.995 | 0 | 1 |
| lr_1e-2 | (32, 16) | 0.01 | 0.0001 | 16 | 0.000591 | 0.018631 | 33 | 0.9999 | 0.995 | 0.995 | 0 | 1 |
| l2_0 | (32, 16) | 0.001 | 0.0 | 16 | 0.001142 | 0.021538 | 129 | 0.9995 | 0.995 | 0.995 | 0 | 1 |
| l2_1e-3 | (32, 16) | 0.001 | 0.001 | 16 | 0.005185 | 0.025798 | 109 | 0.9999 | 0.99 | 0.9901 | 0 | 2 |
| l2_1e-2 | (32, 16) | 0.001 | 0.01 | 16 | 0.028922 | 0.058957 | 109 | 1.0 | 0.99 | 0.9901 | 0 | 2 |
| bs_8 | (32, 16) | 0.001 | 0.0001 | 8 | 0.001258 | 0.017495 | 88 | 0.9999 | 0.995 | 0.995 | 0 | 1 |
| bs_32 | (32, 16) | 0.001 | 0.0001 | 32 | 0.000927 | 0.015598 | 263 | 0.9998 | 0.995 | 0.995 | 0 | 1 |
| bs_64 | (32, 16) | 0.001 | 0.0001 | 64 | 0.001991 | 0.017825 | 300 | 0.9998 | 0.99 | 0.9901 | 0 | 2 |

![Hyperparameter Sensitivity](hyperparameter_sensitivity.png)

## 7. Hyperparameter Tuning Summary (Task 3 MLPRegressor)

| tag | hidden_units | lr | l2_reg | batch_size | min_train_rmse_mm | min_val_rmse_mm | test_rmse_mm | test_r2 | epochs_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_(32,16)_lr1e-3_bs32 | (32, 16) | 0.001 | 1e-07 | 32 | 0.9919 | 5.3169 | 2.4492 | 0.997923 | 90 |
| arch_(16,) | (16,) | 0.003 | 1e-06 | 16 | 1.0446 | 1.5126 | 2.8422 | 0.997203 | 109 |
| arch_(32,16)_lr3e-3_bs16 | (32, 16) | 0.003 | 1e-06 | 16 | 0.4415 | 2.522 | 3.2194 | 0.996412 | 142 |
| arch_(64,32)_lr3e-3_bs16 | (64, 32) | 0.003 | 1e-06 | 16 | 0.3404 | 2.6253 | 3.4296 | 0.995928 | 198 |
| lr_5e-3_bs16 | (32, 16) | 0.005 | 1e-06 | 16 | 0.4702 | 1.1689 | 2.4965 | 0.997842 | 161 |
| lr_1e-2_bs16 | (32, 16) | 0.01 | 1e-06 | 16 | 0.6592 | 0.9119 | 2.5574 | 0.997736 | 67 |
| l2_0_lr5e-3 | (32, 16) | 0.005 | 0.0 | 16 | 0.4985 | 1.2559 | 2.4981 | 0.997839 | 133 |
| l2_1e-4_lr5e-3 | (32, 16) | 0.005 | 0.0001 | 16 | 0.6435 | 0.6111 | 2.612 | 0.997638 | 223 |
| l2_1e-3_lr5e-3 | (32, 16) | 0.005 | 0.001 | 16 | 0.907 | 0.7858 | 2.2357 | 0.998269 | 85 |
| bs_8_lr3e-3 | (32, 16) | 0.003 | 1e-06 | 8 | 0.5073 | 0.9906 | 2.2305 | 0.998278 | 170 |
| bs_32_lr5e-3 | (32, 16) | 0.005 | 1e-06 | 32 | 0.3724 | 1.1232 | 2.2931 | 0.998179 | 276 |

## 8. Four-Way Feature Regime Comparison (Raw / Pure Inv / Full Inv / PCA)

| Model | Raw_8_Acc | Raw_8_AUC | Pure_Inv_11_Acc | Pure_Inv_11_AUC | Full_Inv_15_Acc | Full_Inv_15_AUC | PCA_5_Acc | PCA_5_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.5 | 0.7827 | 0.96 | 1.0 | 0.845 | 1.0 | 0.65 | 0.7852 |
| SVM_Linear | 0.47 | 0.211 | 0.715 | 0.9999 | 0.5 | 0.9999 | 0.625 | 0.583 |
| SVM_RBF | 0.955 | 0.9885 | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 | 0.99 |
| RandomForest | 0.98 | 0.9979 | 0.995 | 1.0 | 0.99 | 1.0 | 0.5 | 0.7075 |
| MLP | 1.0 | 1.0 | 0.99 | 1.0 | 0.995 | 0.9982 | 0.65 | 0.6282 |

## 9. Task 1 Random Forest Feature Importances (Top 10 Invariants)

| feature | importance |
| --- | --- |
| gamma_top | 0.3738 |
| gamma_arm | 0.1397 |
| gamma_top_mag | 0.1322 |
| norm_delta_U2 | 0.0597 |
| kappa_u1 | 0.0564 |
| norm_delta_U3 | 0.0487 |
| norm_delta_U_mag | 0.0412 |
| gamma_arm_mag | 0.0365 |
| norm_delta_U1 | 0.0304 |
| arm_u3_u1_ratio | 0.0262 |

## 10. Task 3 Baselines and Input/Target Ablations

| target | input_regime | model | mse | rmse_m | rmse_mm | r2 |
| --- | --- | --- | --- | --- | --- | --- |
| top_U1 | Lags_Only | Naive_Persistence_y(t-1) | 1.3202097553266534e-05 | 0.003633 | 3.6335 | 0.995429 |
| top_U1 | Lags_Only | Linear_Extrapolation_2y(t-1)-y(t-2) | 1.1122166467598268e-06 | 0.001055 | 1.0546 | 0.999615 |
| top_U1 | Lag_Only_5 | RidgeRegression | 1.0191538181958318e-06 | 0.00101 | 1.0095 | 0.999647 |
| top_U1 | Lag_Only_5 | RandomForestRegressor | 2.959186896096652e-06 | 0.00172 | 1.7202 | 0.998975 |
| top_U1 | Arm_Only_4 | RidgeRegression | 4.6957337513777123e-07 | 0.000685 | 0.6853 | 0.999837 |
| top_U1 | Arm_Only_4 | RandomForestRegressor | 2.434000718478754e-06 | 0.00156 | 1.5601 | 0.999157 |
| top_U1 | Combined_9 | RidgeRegression | 3.731052285795202e-07 | 0.000611 | 0.6108 | 0.999871 |
| top_U1 | Combined_9 | RandomForestRegressor | 2.190520024903816e-06 | 0.00148 | 1.48 | 0.999242 |
| top_U1 | Combined_9 | MLPRegressor_Tuned | 6.822581504275092e-06 | 0.002612 | 2.612 | 0.997638 |
| top_U_mag | Lags_Only | Naive_Persistence_y(t-1) | 1.31345906097546e-05 | 0.003624 | 3.6242 | 0.985522 |
| top_U_mag | Lags_Only | Linear_Extrapolation_2y(t-1)-y(t-2) | 1.6044527250905379e-06 | 0.001267 | 1.2667 | 0.998231 |
| top_U_mag | Lag_Only_5 | RidgeRegression | 1.443591409370223e-06 | 0.001201 | 1.2015 | 0.998409 |
| top_U_mag | Lag_Only_5 | RandomForestRegressor | 2.631618180653213e-06 | 0.001622 | 1.6222 | 0.997099 |
| top_U_mag | Arm_Only_4 | RidgeRegression | 3.6493144402447157e-06 | 0.00191 | 1.9103 | 0.995977 |
| top_U_mag | Arm_Only_4 | RandomForestRegressor | 2.131831321295617e-06 | 0.00146 | 1.4601 | 0.99765 |
| top_U_mag | Combined_9 | RidgeRegression | 1.3558285185891823e-06 | 0.001164 | 1.1644 | 0.998505 |
| top_U_mag | Combined_9 | RandomForestRegressor | 2.0462276843651166e-06 | 0.00143 | 1.4305 | 0.997744 |
| top_U_mag | Combined_9 | MLPRegressor_Tuned | 2.3823746563741817e-06 | 0.001543 | 1.5435 | 0.997374 |

## 11. Cross-Condition Generalization Audit (LOLO / LOGO / 4-Fold LOPO)

| group | regime | model | accuracy | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| LOGO | Full_Invariants_15 | LogisticRegression | 0.645 | 0.53 | 0.4734 | 0.7545 |
| LOGO | Full_Invariants_15 | MLP | 0.7412 | 0.4825 | 0.6198 | 0.9233 |
| LOGO | Full_Invariants_15 | RandomForest | 0.885 | 0.9475 | 0.897 | 0.9968 |
| LOGO | Pure_Invariants_11 | LogisticRegression | 0.63 | 0.5025 | 0.4234 | 0.8248 |
| LOGO | Pure_Invariants_11 | MLP | 0.9262 | 0.9825 | 0.9337 | 0.9942 |
| LOGO | Pure_Invariants_11 | RandomForest | 0.785 | 0.755 | 0.7595 | 0.9974 |
| LOGO | Raw_8 | LogisticRegression | 0.505 | 0.515 | 0.5099 | 0.5053 |
| LOGO | Raw_8 | MLP | 0.705 | 0.8425 | 0.7545 | 0.9062 |
| LOGO | Raw_8 | RandomForest | 0.8412 | 0.6975 | 0.8074 | 0.8854 |
| LOLO | Full_Invariants_15 | LogisticRegression | 0.9925 | 0.9875 | 0.9924 | 0.9946 |
| LOLO | Full_Invariants_15 | MLP | 0.995 | 0.995 | 0.995 | 0.998 |
| LOLO | Full_Invariants_15 | RandomForest | 0.9962 | 1.0 | 0.9962 | 1.0 |
| LOLO | Pure_Invariants_11 | LogisticRegression | 0.9912 | 0.985 | 0.9912 | 0.995 |
| LOLO | Pure_Invariants_11 | MLP | 0.9962 | 0.9975 | 0.9962 | 0.9983 |
| LOLO | Pure_Invariants_11 | RandomForest | 0.9962 | 1.0 | 0.9962 | 1.0 |
| LOLO | Raw_8 | LogisticRegression | 0.5388 | 0.4225 | 0.468 | 0.5527 |
| LOLO | Raw_8 | MLP | 0.9975 | 0.9975 | 0.9975 | 1.0 |
| LOLO | Raw_8 | RandomForest | 0.9962 | 1.0 | 0.9962 | 1.0 |
| LOPO | Full_Invariants_15 | LogisticRegression | 0.9762 | 0.9725 | 0.9762 | 0.9905 |
| LOPO | Full_Invariants_15 | MLP | 0.9962 | 0.995 | 0.9962 | 0.9998 |
| LOPO | Full_Invariants_15 | RandomForest | 0.995 | 0.9975 | 0.995 | 0.9999 |
| LOPO | Pure_Invariants_11 | LogisticRegression | 0.9875 | 0.98 | 0.9874 | 0.9937 |
| LOPO | Pure_Invariants_11 | MLP | 0.9962 | 0.995 | 0.9962 | 1.0 |
| LOPO | Pure_Invariants_11 | RandomForest | 0.995 | 0.9975 | 0.995 | 1.0 |
| LOPO | Raw_8 | LogisticRegression | 0.1588 | 0.1525 | 0.1489 | 0.0968 |
| LOPO | Raw_8 | MLP | 0.99 | 0.99 | 0.99 | 0.9998 |
| LOPO | Raw_8 | RandomForest | 0.895 | 0.895 | 0.8903 | 0.993 |

![Cross-Condition Robustness](cross_condition_robustness.png)
