# Project A — Technical Report: Machine Learning for Structural Health Monitoring of High-Voltage Power Transmission Poles

**Course:** Computational Intelligence in Engineering (RWTH Aachen University — WS 2026/27)  
**Author:** Phuong-Nam Nguyen (`phuong-nam.nguyen@rwth-aachen.de`)  
**Repository Path:** `Project_A/`  
**PDF Deliverable:** `Project_A/projectA.pdf` (compiled via Quarto 1.11.9 → Typst 0.15.1 from `Project_A/projectA.qmd`)  
**Environment:** Conda `cie26` (Python 3.12, NumPy, Pandas, scikit-learn, Matplotlib, Quarto/Typst)

---

## Executive Summary

This report documents the end-to-end data-driven Structural Health Monitoring (SHM) pipeline developed for **Project A**. Using deterministic dynamic Finite Element Method (FEM) displacement time histories of 3D stainless-steel lattice transmission poles across two structural geometries (`long` 17.0 m and `short` 15.5 m), two lateral dynamic peak loads (1 MN and 2 MN), and two structural health states (`class 0` healthy vs. `class 1` damaged), the pipeline addresses all three engineering tasks and all five course learning objectives in `ProjectA-Introduction.pdf`:

1. **Task 1 — Global Anomaly Detection (Level 1 SHM):** Five benchmarked classifiers (`LogisticRegression`, `SVM_Linear`, `SVM_RBF`, `RandomForest`, and a tuned `(32, 16)` ReLU `MLP`) with run-grouped internal `StratifiedGroupKFold(2)` SVM calibration achieve **100% test recall (0 False Negatives)** after validation threshold calibration. The tuned **MLP** (`lr = 3e-3`, `l2_reg = 1e-4`, `batch_size = 16`) reaches **99.5% accuracy (F1 = 0.9950, ROC-AUC = 0.9982, 1 FP)** on the 15-feature set, while **Random Forest** reaches **99.5% accuracy (ROC-AUC = 1.0000)** on pure dimensionless invariants.
2. **Task 2 — Defect Localization Feasibility Defense (Level 2 SHM):** A four-part proof establishes unsolvability on this dataset: (0) complete absence of spatial defect-location ground-truth labels, (1) observation operator rank deficiency ($\operatorname{rank}(C) \le 6 \ll N_{\text{dof}}$), (2) element stiffness perturbation non-uniqueness ($\partial y/\partial \delta \in \mathbb{R}^{6 \times M}$), and (3) absence of spatial strain gradients $\nabla u$, supported by cross-load scalar compliance overlap ($\Delta\kappa = 8.2 \times 10^{-5}$).
3. **Task 3 — Top-Node Displacement Prediction (System Identification):** Predicting `top_U1` from 5 historical lags and 4 concurrent cross-arm channels achieves **RMSE = 0.6108 mm ($R^2 = 0.999871$)** with validation-tuned **Ridge Regression** ($\alpha = 10^{-6}$), outperforming naive persistence (`3.6335 mm`), 2-step linear extrapolation (`1.0546 mm`), `RandomForestRegressor` (`1.4800 mm`), and tuned `MLPRegressor` (`2.6120 mm` test vs. `0.6111 mm` validation).
4. **Cross-Condition Robustness & Pure Invariance Discovery:** Removing the four load-scaled `delta_U*` columns (`Pure_Invariants_11`) boosts `LogisticRegression` test accuracy from `84.5%` to `96.0%`, lifts Leave-One-Geometry-Out (unseen tower) **MLP recall from 48.25% to 98.25% (ROC-AUC 0.9233 → 0.9942)**, and delivers **99.62% mean accuracy (ROC-AUC = 1.0000)** across 4-fold LOPO CV.

```mermaid
flowchart LR
    A["Phase 1: .rpt Ingestion\n& Node Canonicalization"] --> B["Phase 2: Masking, Pure/Full\nInvariants & U2 Physics"]
    B --> C["Phase 3: Run-Grouped Split\n& Train-Only StandardScaler"]
    C --> D["Phase 4: Task 1 Tuning,\n4-Way Ablation & LOLO/LOGO/LOPO"]
    C --> E["Phase 5: Task 2 4-Part\nObservability & Label Audit"]
    C --> F["Phase 6: Task 3 Regression,\nNaive Baselines & MLP Tuning"]
    D --> G["Phase 7: 300 DPI + PDF Figures\n& Quarto->Typst Report"]
    E --> G
    F --> G
```

---

## 1. Physical System, FEM Dataset Architecture & Node Canonicalization

### 1.1 Structural Configurations & Sensor Locations

The monitored structures are 3D linear-elastic stainless-steel space-truss transmission poles fixed at four foundation corner supports ($u_x = u_y = u_z = 0$) and subjected to downward gravity along the vertical $Z$-axis plus a cyclic concentrated lateral force along the global $X$-axis at the upper cross-arm tip.

| Long Tower Geometry (17.0 m, 3 Cross-Arm Tiers) | Short Tower Geometry (15.5 m, 2 Cross-Arm Tiers) |
| :---: | :---: |
| ![Long Structure 17m](LongStructure_17m.png) | ![Short Structure 15.5m](ShortStructure_15.5m.png) |

### 1.2 Heterogeneous Mesh Node IDs vs. Lecture Specification

Auditing the raw `.rpt` files against `ProjectA-Introduction.pdf` (Slides 26–27) revealed that Slide 26 labels `Node 332` as pinnacle and `Node 359` as load point, whereas Slide 27's table exhibits swapped bending ratios and the actual `.rpt` files use mesh-dependent IDs (`83/156`, `359/333`, `257/231`) with reversed column orders. `src/ingestion.py` canonicalizes `top` (pinnacle, $\max\lvert U_3\rvert/\max\lvert U_1\rvert < 0.01$) and `arm` (cross-arm tip, $\max\lvert U_3\rvert/\max\lvert U_1\rvert \approx 0.48\text{–}0.50$) automatically and verifies Euclidean magnitude consistency:

$$\|u(t)\|_2 = \sqrt{U_1(t)^2 + U_2(t)^2 + U_3(t)^2}$$

| `run_id` | Class Label | Geometry | Peak Load (MN) | Pinnacle Node (`top`) | Cross-Arm Node (`arm`) | Steps | $t_{\min}\text{–}t_{\max}$ (s) | $\Delta t$ (s) | Max Norm Error (m) | `top` $\lvert U_3\rvert / \lvert U_1\rvert$ | `arm` $\lvert U_3\rvert / \lvert U_1\rvert$ | Valid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c0_long_1MN` | 0 (Healthy) | `long` | 1.0 | 83 | 156 | 101 | 0.0–4.0 | 0.04 | $9.24 \times 10^{-8}$ | 0.00848 | 0.49574 | `True` |
| `c0_long_2MN` | 0 (Healthy) | `long` | 2.0 | 83 | 156 | 101 | 0.0–4.0 | 0.04 | $8.06 \times 10^{-7}$ | 0.00937 | 0.49616 | `True` |
| `c0_short_1MN` | 0 (Healthy) | `short` | 1.0 | 359 | 333 | 101 | 0.0–4.0 | 0.04 | $1.11 \times 10^{-7}$ | 0.00871 | 0.48657 | `True` |
| `c0_short_2MN` | 0 (Healthy) | `short` | 2.0 | 359 | 333 | 101 | 0.0–4.0 | 0.04 | $8.45 \times 10^{-7}$ | 0.00725 | 0.48462 | `True` |
| `c1_long_1MN` | 1 (Damaged) | `long` | 1.0 | 83 | 156 | 101 | 0.0–4.0 | 0.04 | $9.20 \times 10^{-8}$ | 0.00867 | 0.48700 | `True` |
| `c1_long_2MN` | 1 (Damaged) | `long` | 2.0 | 83 | 156 | 101 | 0.0–4.0 | 0.04 | $8.16 \times 10^{-7}$ | 0.00959 | 0.48733 | `True` |
| `c1_short_1MN` | 1 (Damaged) | `short` | 1.0 | 257 | 231 | 101 | 0.0–4.0 | 0.04 | $8.93 \times 10^{-8}$ | 0.00863 | 0.47874 | `True` |
| `c1_short_2MN` | 1 (Damaged) | `short` | 2.0 | 257 | 231 | 101 | 0.0–4.0 | 0.04 | $7.47 \times 10^{-7}$ | 0.00748 | 0.47703 | `True` |

---

## 2. Preprocessing, Kinematic Invariants, `U2/U1` Physics & Partitioning

### 2.1 Temporal Masking & Zero-Crossing Stabilization
`mask_initial_steps` removes the zero-displacement $t = 0.0\text{ s}$ state, retaining 100 active steps per run (800 total samples). At the cyclic zero-load crossings ($t = 2.0\text{ s}, 4.0\text{ s}$), lateral $U_1 \approx 0$ while secular gravity deflection ($U_3$) and small negative $U_2$ drift remain nonzero; signed ratio denominators are sign-clamped at $10^{-4}\text{ m}$ to prevent division singularities.

### 2.2 Pure vs. Full Kinematic Invariants & `U2/U1` Sign-Flip Physics
We evaluate both the full 15-feature set (4 load-scaled $\Delta U_i$ + 11 pure dimensionless ratios) and the strictly load-invariant 11-feature subset (`Pure_Invariants_11`: $\tilde{\Delta U}_i$, $\kappa$, $\kappa_{U_1}$, $\gamma_{\text{top}}$, $\gamma_{\text{arm}}$, $\gamma_{\text{top,mag}}$, $\gamma_{\text{arm,mag}}$, $\beta_{\text{arm}}$), plus 5-component PCA (`95.33%` training variance).

Inspecting `top_U2` at peak loads ($t = 1.0, 3.0\text{ s}$) reveals the exact physical signature separating classes: **healthy towers exhibit $\gamma_{\text{top}} = U_2/U_1 > 0$** (`+1.16e-3` to `+2.17e-3`), whereas **damaged towers invert torsional coupling to $\gamma_{\text{top}} < 0$** (`-4.4e-5` to `-2.89e-4`). Right before $t = 2.0\text{ s}$ (`t = 1.92–1.96 s`), negative gravity-induced `U2` drift briefly pulls healthy `gamma_top` below zero while `U1 > 0`, accounting for **100% of nonlinear False Positives**.

### 2.3 Run-Grouped Partitioning (50/25/25 Constraint) & Train-Only Scaling
With only 4 runs per class, a 3-way run-grouped split yields **50% Train (4 runs, 400 steps) / 25% Val (2 `long` runs, 200 steps) / 25% Test (2 `short` runs, 200 steps)** rather than 70/15/15:
- **Train:** `['c0_long_1MN', 'c0_short_2MN', 'c1_long_2MN', 'c1_short_1MN']`
- **Val:** `['c0_long_2MN', 'c1_long_1MN']`
- **Test:** `['c0_short_1MN', 'c1_short_2MN']`

`StandardScaler` is fitted strictly on `X_train` ($\lvert\mu_{\text{train}}\rvert < 10^{-14}$, $\lvert\sigma_{\text{train}}-1\rvert < 10^{-15}$). Section 6 supplements this single split with LOLO, LOGO, and 4-fold LOPO CV.

---

## 3. Task 1: Global Anomaly Detection, Hyperparameter Tuning & Feature Ablation

### 3.1 Tuned Benchmark Results & Run-Grouped SVM Calibration
`CalibratedClassifierCV` for linear and RBF SVMs uses `StratifiedGroupKFold(2)` over `train_row_run_ids` to eliminate internal temporal fold leakage. Decision thresholds $\tau$ are calibrated on validation probabilities for `Recall = 1.0` (0 FN).

| Model | Selected Hyperparameters | $\tau$ | Accuracy | Precision | Recall | $F_1$-Score | ROC-AUC | $FN$ | $FP$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | `C=100.0` | 0.021 | 0.8450 | 0.7634 | **1.0000** | 0.8658 | 1.0000 | **0** | 31 |
| **SVM_Linear** | `C=10.0`, `SGKF(2)` | 0.280 | 0.5000 | 0.5000 | **1.0000** | 0.6667 | 0.9999 | **0** | 100 |
| **SVM_RBF** | `C=10.0`, `gamma=scale`, `SGKF(2)` | 0.439 | 0.9900 | 0.9804 | **1.0000** | 0.9901 | 0.9900 | **0** | 2 |
| **RandomForest** | `n=200`, `max_depth=10` | 0.340 | 0.9900 | 0.9804 | **1.0000** | 0.9901 | 1.0000 | **0** | 2 |
| **MLP (Tuned)** | **`(32,16)`, `lr=3e-3`, `l2=1e-4`, `bs=16`** | **0.250** | **0.9950** | **0.9901** | **1.0000** | **0.9950** | **0.9982** | **0** | **1** |

![Task 1 ROC Curves](outputs/classification_roc_curves.png)

![Task 1 Confusion Matrices](outputs/classification_confusion_matrices.png)

### 3.2 Four-Way Feature Regime Ablation & Feature Importances

| Model | Raw (8) Acc | Raw (8) AUC | Pure Inv (11) Acc | Pure Inv (11) AUC | Full Inv (15) Acc | Full Inv (15) AUC | PCA (5) Acc | PCA (5) AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | 0.5000 | 0.7827 | **0.9600** | **1.0000** | 0.8450 | 1.0000 | 0.6500 | 0.7852 |
| **SVM_Linear** | 0.4700 | 0.2110 | **0.7150** | **0.9999** | 0.5000 | 0.9999 | 0.6250 | 0.5830 |
| **SVM_RBF** | 0.9550 | 0.9885 | **0.9900** | 0.9900 | 0.9900 | 0.9900 | 0.9800 | 0.9900 |
| **RandomForest** | 0.9800 | 0.9979 | **0.9950** | **1.0000** | 0.9900 | 1.0000 | 0.5000 | 0.7075 |
| **MLP** | 1.0000 | 1.0000 | 0.9900 | **1.0000** | **0.9950** | 0.9982 | 0.6500 | 0.6282 |

- **Pure Invariants vs. Full Invariants:** Removing load-scaled `delta_U*` raises `LogisticRegression` accuracy from `84.5%` to `96.0%`, `SVM_Linear` from `50.0%` to `71.5%`, and `RandomForest` from `99.0%` to `99.5%`.
- **Why `Raw_MLP` Hits 100% on the Fixed Split:** Nonlinear MLPs learn the multiplicative XOR sign interaction $\operatorname{sign}(U_1 \cdot U_2)$ directly from raw `top_U2` (RF raw importance `0.456`) and `arm_U2` (`0.135`), whereas linear models fail (`AUC = 0.211–0.783`). However, `Raw_MLP` degrades under unseen tower geometries (Section 6).
- **Why PCA (5) Degrades Nonlinear Classifiers:** Unsupervised variance maximization preserves the large $U_1$ loading wave while attenuating low-variance `U2`/`gamma_top` damage signatures (`RF` drops to `50.0%`, `MLP` to `65.0%`).
- **Exact Error Timestamps:** `MLP` has 1 FP (`t = 1.96 s`), `SVM_RBF` and `RandomForest` have 2 FPs (`t = 1.92, 1.96 s`), all in `c0_short_1MN` right before the `t = 2.0 s` zero-crossing.

![Feature Importance and U2 Sign-Flip Physics](outputs/feature_importance_and_u2_physics.png)

### 3.3 Underfitting-First Verification & Hyperparameter Sensitivity

| Model Regime | Fit Diagnosis | Underfit Resolved | Min Train BCE | Min Val BCE | Generalization Gap | Stop Epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Invariants_MLP (Tuned)** | `well_fitted` | `True` | 0.000514 | 0.010594 | 0.014089 | 112 |
| **Raw_MLP** | `well_fitted` | `True` | 0.007719 | 0.007712 | 0.000484 | 300 |

![MLP Training and Validation BCE Loss Curves](outputs/mlp_loss_curves.png)

![Hyperparameter Sensitivity Across Task 1 and Task 3](outputs/hyperparameter_sensitivity.png)

---

## 4. Task 2: Defect Localization Feasibility & Four-Part Proof of Unsolvability

1. **Part 0 — Absence of Spatial Ground-Truth Labels:** Dataset folders provide only binary global labels (`class_0` vs. `class_1`) with one damaged simulation per `(geometry, load)` pair; no defect coordinates or zone targets exist to train or evaluate supervised Level 2 models.
2. **Part 1 — Rank-Deficient Observation Operator:** Monitoring 2 nodes ($6$ DOFs) out of $N_{\text{dof}} \gg 6$ imposes $\operatorname{rank}(C) \le 6 \ll N_{\text{dof}}$ and $\dim(\ker C) \ge N_{\text{dof}} - 6$.
3. **Part 2 — Stiffness Perturbation Non-Uniqueness:** Inverting $y = C (K_0 - \sum_{e=1}^M \delta_e K_e)^{-1} f$ for $M \gg 6$ member parameters yields a Jacobian of rank $\le 6$ and nullspace dimension $\ge M - 6$.
4. **Part 3 — Absence of Spatial Strain Gradients & Cross-Load Scalar Ambiguity:** Two endpoints capture zero intermediate strain gradients $\nabla u$ or mode-shape curvatures $\nabla^2 \phi_r(z)$, and even global compliance $\bar{\kappa}$ overlaps across load states ($\Delta\kappa = 8.2 \times 10^{-5}$ between `c0_short_2MN` and `c1_short_1MN`).

| Run A (Healthy) | Run B (Damaged) | $\lvert\bar{\kappa}_A - \bar{\kappa}_B\rvert$ | Peak $\lvert U_1^{\text{top}}\rvert$ Diff (m) | Within $10^{-3}$ Tol |
| :--- | :--- | :---: | :---: | :---: |
| `c0_short_2MN` | `c1_short_1MN` | **0.000082** | 0.053089 | **`True`** |
| `c0_long_2MN` | `c1_long_1MN` | **0.000660** | 0.089062 | **`True`** |
| `c0_long_2MN` | `c1_long_2MN` | 0.001833 | 0.007233 | `False` |
| `c0_long_1MN` | `c1_long_1MN` | 0.001915 | 0.003599 | `False` |
| `c0_short_2MN` | `c1_short_2MN` | 0.003246 | 0.005568 | `False` |
| `c0_short_1MN` | `c1_short_1MN` | 0.003383 | 0.002776 | `False` |

**Required Level 2 Instrumentation:** Distributed uniaxial/rosette strain gauge arrays, multi-elevation triaxial accelerometers, Fiber Bragg Grating (FBG) optical strain sensing, and targeted Digital Image Correlation (DIC) / ultrasonic inspection.

---

## 5. Task 3: Top-Node Displacement Prediction, Baselines & Input Ablations

| Target | Input Regime | Model | Test MSE ($\text{m}^2$) | Test RMSE (mm) | Test $R^2$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `top_U1` | Lags Only | Naive Persistence $y(t-1)$ | $1.3202 \times 10^{-5}$ | 3.6335 | 0.995429 |
| `top_U1` | Lags Only | 2-Step Linear Extrapolation | $1.1122 \times 10^{-6}$ | 1.0546 | 0.999615 |
| `top_U1` | `Lag_Only_5` | `RidgeRegression` | $1.0192 \times 10^{-6}$ | 1.0095 | 0.999647 |
| `top_U1` | `Arm_Only_4` | `RidgeRegression` | $4.6957 \times 10^{-7}$ | 0.6853 | 0.999837 |
| `top_U1` | **`Combined_9`** | **`RidgeRegression` ($\alpha=10^{-6}$)** | **$3.7311 \times 10^{-7}$** | **0.6108** | **0.999871** |
| `top_U1` | `Combined_9` | `RandomForestRegressor` (`depth=15`) | $2.1905 \times 10^{-6}$ | 1.4800 | 0.999242 |
| `top_U1` | `Combined_9` | `MLPRegressor` (Tuned, `lr=5e-3`, `l2=1e-4`) | $6.8226 \times 10^{-6}$ | 2.6120 | 0.997638 |
| `top_U_mag` | Lags Only | 2-Step Linear Extrapolation | $1.6045 \times 10^{-6}$ | 1.2667 | 0.998231 |
| `top_U_mag` | **`Combined_9`** | **`RidgeRegression`** | **$1.3558 \times 10^{-6}$** | **1.1644** | **0.998505** |
| `top_U_mag` | `Combined_9` | `RandomForestRegressor` | $2.0462 \times 10^{-6}$ | 1.4305 | 0.997744 |
| `top_U_mag` | `Combined_9` | `MLPRegressor` (Tuned) | $2.3824 \times 10^{-6}$ | 1.5435 | 0.997374 |

![Task 3 Regression Benchmark & Parity Plot](outputs/regression_benchmark.png)

![Task 3 Baselines, Input Ablations & Tuned MLPRegressor Loss Curve](outputs/task3_baselines_and_loss.png)

**Diagnosis:** Underfit-first probing confirms `MLPRegressor` reaches `0.5252 mm` training RMSE and `0.6111 mm` validation RMSE on `long` tower runs, beating linear extrapolation (`1.0546 mm`) on validation. However, piecewise-linear ReLU activations overfit the `long` tower compliance slope and shift to `2.6120 mm` on unseen `short` test runs, whereas linear **Ridge Regression** (`0.6108 mm`, $R^2 = 0.999871$) aligns directly with linear elasticity ($K u = F$).

---

## 6. Cross-Condition Generalization Audit (LOLO, LOGO & 4-Fold LOPO CV)

| Protocol | Feature Regime | `LogisticRegression` Acc / AUC | `RandomForest` Acc / AUC | `MLP` Acc / AUC | `MLP` Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LOLO (Unseen Load)** | `Raw_8` | 0.5388 / 0.5527 | 0.9962 / 1.0000 | 0.9975 / 1.0000 | 0.9975 |
| **LOLO (Unseen Load)** | `Pure_Invariants_11` | **0.9912 / 0.9950** | **0.9962 / 1.0000** | **0.9962 / 0.9983** | **0.9975** |
| **LOLO (Unseen Load)** | `Full_Invariants_15` | 0.9925 / 0.9946 | 0.9962 / 1.0000 | 0.9950 / 0.9980 | 0.9950 |
| **LOGO (Unseen Tower)** | `Raw_8` | 0.5050 / 0.5053 | 0.8412 / 0.8854 | 0.7050 / 0.9062 | 0.8425 |
| **LOGO (Unseen Tower)** | **`Pure_Invariants_11`** | **0.6300 / 0.8248** | **0.7850 / 0.9974** | **0.9262 / 0.9942** | **0.9825** |
| **LOGO (Unseen Tower)** | `Full_Invariants_15` | 0.6450 / 0.7545 | 0.8850 / 0.9968 | 0.7412 / 0.9233 | 0.4825 |
| **4-Fold LOPO CV** | `Raw_8` | 0.1588 / 0.0968 | 0.8950 / 0.9930 | 0.9900 / 0.9998 | 0.9900 |
| **4-Fold LOPO CV** | **`Pure_Invariants_11`** | **0.9875 / 0.9937** | **0.9950 / 1.0000** | **0.9962 / 1.0000** | **0.9950** |
| **4-Fold LOPO CV** | `Full_Invariants_15` | 0.9762 / 0.9905 | 0.9950 / 0.9999 | 0.9962 / 0.9998 | 0.9950 |

![Cross-Condition Generalization Audit](outputs/cross_condition_robustness.png)

---

## 7. Course Learning Objectives Synthesis (`ProjectA-Introduction.pdf` Slide 30)

1. **What is training a supervised learning model mathematically?** Regularized Empirical Risk Minimization: $\hat{\theta} = \arg\min_\theta \frac{1}{N}\sum_{i=1}^N \mathcal{L}(f_\theta(x_i), y_i) + \lambda R(\theta)$ using BCE for Task 1 and MSE for Task 3—solved via closed-form/convex optimization in Ridge, Logistic Regression, and SVMs, and via non-convex backpropagation with mini-batch Adam and early stopping in MLPs.
2. **What kind of preprocessing steps are required?** Kinematic node canonicalization across heterogeneous meshes, temporal masking of zero-load initial states and zero-crossing stabilization, dimensionless kinematic invariant engineering, run-grouped splitting, and train-only standardization.
3. **How can we evaluate the performance of a trained model?** Underfitting-first loss diagnostics, confusion matrices, Precision/Recall/$F_1$, ROC-AUC, safety-calibrated thresholds (0 FN), physical RMSE/$R^2$ against parameter-free baselines (persistence, 2-step linear extrapolation), and out-of-distribution LOLO/LOGO/LOPO cross-validation.
4. **Does feature engineering affect the results?** Yes: pure dimensionless invariants lift linear classifiers from ~50% (and 0.097 LOPO AUC) to 96–99%, boost unseen-tower MLP recall from 48.25% to 98.25%, and outperform unsupervised PCA (which discards low-variance `U2`/`gamma_top` damage signals).
5. **How do hyper-parameters affect training and resulting performance?** Capacity (`hidden_units`, `max_depth`), learning rate (`lr`), batch size, and regularization (`l2_reg`, $C$, $\alpha$) directly govern convergence speed and the bias-variance trade-off; e.g., tuning MLP `lr = 3e-3` reduces Task 1 validation BCE from `0.0139` to `0.0106` (112 epochs), whereas excessive `l2 = 1e-2` or small $C \le 0.1$ underfits and excessive width `(64, 32)` overfits.

---

## 8. Conclusions & Recommendations

1. **Deploy Pure Dimensionless Invariants (`Pure_Invariants_11`)** with a compact tuned `(32, 16)` MLP or Random Forest for Level 1 anomaly detection (`0 FN`, `99.62%` LOPO accuracy, `98.25%` unseen-tower recall).
2. **Use Ridge Regression ($\alpha = 10^{-6}$)** for Task 3 linear-elastic top-node displacement prediction (`0.6108 mm` RMSE, $R^2 = 0.999871$), outperforming both naive linear extrapolation and nonlinear models.
3. **Pair Global Screening with Local Instrumentation** (strain gauges, FBG fibers, multi-elevation accelerometers) when advancing from Level 1 detection to Level 2 spatial defect localization.
