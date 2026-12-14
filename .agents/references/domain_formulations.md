# Domain Formulations & ML Invariants

## Scope
Single source of truth for governing structural mechanics equations, SHM diagnostic principles, signal preprocessing rules, engineered kinematic invariants, and ML training/evaluation protocols across CIE26.

## Structural Mechanics & SHM Foundations
- **Elastic Bar Equilibrium:** $\varepsilon = \frac{du}{dx}$, $\sigma = E\varepsilon$, $u(x) = \frac{F}{EA}x$.
- **Quasi-Static & Dynamic FEM Systems:**
  $$K u = F, \qquad M\ddot{u}(t) + C\dot{u}(t) + K u(t) = F(t)$$
- **Euclidean Displacement Magnitude:** $\|u(t)\|_2 = \sqrt{U_1(t)^2 + U_2(t)^2 + U_3(t)^2}$.
- **Rytter SHM Hierarchy:**
  - **Level 1 (Detection):** Binary classification $y \in \{0\text{ (healthy)}, 1\text{ (damaged)}\}$.
  - **Level 2 (Localization):** Spatial defect identification (requires spatial strain gradients $\nabla u$ or distributed modal sensors).
  - **Level 3 (Assessment):** Quantitative severity/stiffness-loss estimation.
  - **Level 4 (Life Prediction):** Remaining useful service life under cyclic loads.

## Kinematic Invariants (Decoupling Damage from Load & Geometry)
Raw deflection scales linearly with peak load ($1\text{ MN} \to 2\text{ MN}$ doubles amplitude), whereas structural damage shifts stiffness by $\sim 3.9\%$. Always prefer dimensionless invariants over raw displacement amplitudes for Level 1 classification:

| Descriptor | Formula | Physical Role |
| :--- | :--- | :--- |
| Relative displacement | $\Delta U_i(t) = U_i^{\text{top}}(t) - U_i^{\text{arm}}(t)$ | Isolates upper-tower flexure between pinnacle and cross-arm |
| Normalized relative deflection | $\tilde{\Delta U}_i(t) = \frac{\Delta U_i(t)}{\|U^{\text{arm}}(t)\|_2 + \epsilon}$ | Load-invariant normalized deformation vector |
| Kinematic compliance ratio | $\kappa(t) = \frac{\|U^{\text{top}}(t)\|_2}{\|U^{\text{arm}}(t)\|_2 + \epsilon}$ | Constant under linear load scaling; shifts with stiffness loss |
| Lateral compliance ratio | $\kappa_{U_1}(t) = \frac{\lvert U_1^{\text{top}}(t)\rvert}{\lvert U_1^{\text{arm}}(t)\rvert + \max(\epsilon, 10^{-4})}$ | Primary-axis load-invariant stiffness ratio |
| Out-of-plane coupling ratio | $\gamma(t) = \frac{U_2(t)}{U_1(t) + \epsilon},\quad \gamma_{\text{mag}}(t) = \frac{U_2(t)}{\|U(t)\|_2 + \epsilon}$ | Detects asymmetric torsional/out-of-plane bending induced by defects |
| Cross-arm bending ratio | $\beta_{\text{arm}}(t) = \frac{U_3^{\text{arm}}(t)}{U_1^{\text{arm}}(t) + \epsilon}$ | Captures coupled vertical-to-lateral cross-arm deflection |

- **Zero-Crossing Stabilization:** When dividing by signed components ($U_1$), clamp denominator magnitudes below `floor = 1e-4` m (preserving sign) to avoid singular spikes at load reversals ($t = 2.0\text{ s}, 4.0\text{ s}$).

## Level 2 Observability & Ill-Posedness Condition
For a 3D truss with $N_{\text{dof}} \gg 6$ and $m = 2$ monitored 3D nodes ($6$ measured DOFs), observation operator $C \in \mathbb{R}^{6 \times N_{\text{dof}}}$ satisfies:
$$\operatorname{rank}(C) \le 6 \ll N_{\text{dof}}, \qquad \dim(\ker C) \ge N_{\text{dof}} - 6$$
Mapping $M \gg 6$ unknown member stiffness perturbations $\Delta K = \sum_{e=1}^M \delta_e K_e$ from $y(t) = C u(t) \in \mathbb{R}^6$ is strictly underdetermined and non-unique. Level 2 localization requires dense spatial gradients (strain gauge arrays, multi-elevation accelerometers, FBG optical fibers, or DIC).

## Sensor Preprocessing & ML Protocol Invariants
1. **Time-Series Missing Data (`ex1` / IMU):** Never use listwise row deletion (breaks uniform $\Delta t$) or global column mean imputation (introduces step discontinuities). Use local temporal interpolation.
2. **Temporal Masking (`Project_A`):** Remove pre-excitation zero-load steps ($t \le 0.0\text{ s}$ or $\max(\|U^{\text{top}}\|, \|U^{\text{arm}}\|) \le 10^{-9}\text{ m}$).
3. **Zero Data Leakage:** Partition time-series/FEM datasets strictly by **simulation run / subject group** (never random row-level shuffling). Fit `StandardScaler` ($z = (x - \mu_{\text{train}})/\sigma_{\text{train}}$) and PCA strictly on `X_train`.
4. **Training Diagnostic Order:** Resolve **underfitting first** (verify unregularized training loss drops below tolerance) before applying L2 regularization and early stopping for overfitting.
5. **Loss Functions & Asymmetric Risk Policy:**
   - Binary classification: BCE $\mathcal{L}_{\text{BCE}} = -\frac{1}{N}\sum [y_i\ln\hat{y}_i + (1-y_i)\ln(1-\hat{y}_i)]$.
   - Continuous regression: MSE $\mathcal{L}_{\text{MSE}} = \frac{1}{N}\sum (y_i - \hat{y}_i)^2$.
   - **SHM Safety Policy:** False Negatives (missed structural damage) are catastrophic; calibrate decision threshold $\tau$ on validation probabilities to prioritize damaged-class Recall (`target_recall = 1.0`), selecting the median $\tau$ among max-F1 feasible thresholds.
