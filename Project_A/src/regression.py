"""Phase 6: Task 3 top-node displacement prediction (system identification / regression)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

from .ingestion import SimulationRun
from .partitioning import DatasetSplits, split_by_simulation_run, standardize_splits
from .preprocessing import mask_initial_steps


@dataclass(frozen=True)
class RegressionMetrics:
    """Continuous displacement prediction performance summary."""

    model_name: str
    mse: float
    rmse: float
    r2: float
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None


def _smooth_curve(values: list[float], window: int = 5) -> list[float]:
    """Compute causal moving average for regression loss trajectories."""
    if not values:
        return []
    return [float(np.mean(values[max(0, i - window + 1) : i + 1])) for i in range(len(values))]


class NumpyMLPRegressor:
    """Compact ReLU feed-forward neural network with linear output trained on MSE loss."""

    def __init__(
        self,
        input_dim: int,
        hidden_units: tuple[int, ...] = (32, 16),
        l2_reg: float = 1e-7,
        random_state: int = 42,
    ) -> None:
        self.layer_dims = (input_dim, *hidden_units, 1)
        self.l2_reg = l2_reg
        self._y_mean = 0.0
        self._y_std = 1.0
        rng = np.random.default_rng(random_state)

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for idx in range(len(self.layer_dims) - 1):
            fan_in = self.layer_dims[idx]
            fan_out = self.layer_dims[idx + 1]
            scale = np.sqrt(2.0 / fan_in) if idx < len(self.layer_dims) - 2 else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out), dtype=np.float64))

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_activations: list[np.ndarray] = []
        a = X
        n_layers = len(self.weights)
        for idx, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            pre_activations.append(z)
            # ReLU for hidden layers, linear identity for final output unit
            a = np.maximum(0.0, z) if idx < n_layers - 1 else z
            activations.append(a)
        return activations, pre_activations

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous displacement in meters."""
        activations, _ = self._forward(np.asarray(X, dtype=np.float64))
        return activations[-1].ravel() * self._y_std + self._y_mean

    def compute_mse_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute Mean Squared Error loss in physical units (m^2)."""
        preds = self.predict(X)
        return float(np.mean((y.astype(np.float64) - preds) ** 2))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        lr: float = 1e-3,
        batch_size: int = 32,
        max_epochs: int = 300,
        patience: int = 20,
        random_state: int = 42,
    ) -> dict[str, list[float]]:
        """Train with mini-batch Adam on MSE loss and early stopping on validation MSE."""
        rng = np.random.default_rng(random_state)
        n_samples = X_train.shape[0]
        y_train_arr = y_train.astype(np.float64)
        self._y_mean = float(np.mean(y_train_arr))
        self._y_std = float(np.std(y_train_arr)) or 1.0
        y_train_norm = ((y_train_arr - self._y_mean) / self._y_std).reshape(-1, 1)

        m_W = [np.zeros_like(W) for W in self.weights]
        v_W = [np.zeros_like(W) for W in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        best_val_loss = float("inf")
        best_weights = [W.copy() for W in self.weights]
        best_biases = [b.copy() for b in self.biases]
        epochs_no_improve = 0

        train_losses: list[float] = []
        val_losses: list[float] = []

        for _epoch in range(1, max_epochs + 1):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch_idx = perm[start : start + batch_size]
                Xb = X_train[batch_idx]
                yb = y_train_norm[batch_idx]
                bs = float(len(batch_idx))

                activations, pre_activations = self._forward(Xb)
                dz = (2.0 * (activations[-1] - yb)) / bs

                grad_W: list[np.ndarray] = [np.empty_like(W) for W in self.weights]
                grad_b: list[np.ndarray] = [np.empty_like(b) for b in self.biases]

                for layer_idx in reversed(range(len(self.weights))):
                    a_prev = activations[layer_idx]
                    grad_W[layer_idx] = a_prev.T @ dz + self.l2_reg * self.weights[layer_idx]
                    grad_b[layer_idx] = np.sum(dz, axis=0, keepdims=True)
                    if layer_idx > 0:
                        da_prev = dz @ self.weights[layer_idx].T
                        dz = da_prev * (pre_activations[layer_idx - 1] > 0.0)

                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for idx in range(len(self.weights)):
                    m_W[idx] = beta1 * m_W[idx] + (1.0 - beta1) * grad_W[idx]
                    v_W[idx] = beta2 * v_W[idx] + (1.0 - beta2) * (grad_W[idx] ** 2)
                    self.weights[idx] -= lr * (m_W[idx] / bc1) / (np.sqrt(v_W[idx] / bc2) + eps)

                    m_b[idx] = beta1 * m_b[idx] + (1.0 - beta1) * grad_b[idx]
                    v_b[idx] = beta2 * v_b[idx] + (1.0 - beta2) * (grad_b[idx] ** 2)
                    self.biases[idx] -= lr * (m_b[idx] / bc1) / (np.sqrt(v_b[idx] / bc2) + eps)

            tr_loss = self.compute_mse_loss(X_train, y_train)
            va_loss = self.compute_mse_loss(X_val, y_val)
            train_losses.append(tr_loss)
            val_losses.append(va_loss)

            if va_loss < best_val_loss - 1e-12:
                best_val_loss = va_loss
                best_weights = [W.copy() for W in self.weights]
                best_biases = [b.copy() for b in self.biases]
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

        self.weights = best_weights
        self.biases = best_biases

        return {
            "train_loss": train_losses,
            "val_loss": val_losses,
            "smoothed_train_loss": _smooth_curve(train_losses),
            "smoothed_val_loss": _smooth_curve(val_losses),
        }


def build_regression_dataset(
    runs: Sequence[SimulationRun],
    target_channel: str = "top_U1",
    lag_steps: int = 5,
    include_concurrent_load_node: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build lagged historical and concurrent cross-arm features to predict top-node displacement."""
    if lag_steps < 1:
        raise ValueError("lag_steps must be >= 1")

    X_rows: list[np.ndarray] = []
    y_vals: list[float] = []
    run_ids: list[str] = []

    concurrent_cols = ["arm_U1", "arm_U2", "arm_U3", "arm_U_mag"]

    for run in runs:
        masked = mask_initial_steps(run)
        ch = masked.channels
        if target_channel not in ch.columns:
            raise ValueError(f"Unknown target_channel: {target_channel}")

        target_series = ch[target_channel].to_numpy(dtype=np.float64)
        arm_mat = ch[concurrent_cols].to_numpy(dtype=np.float64)

        for t_idx in range(lag_steps, len(ch)):
            # Historical target displacements at t* - 1, ..., t* - lag_steps
            lags = target_series[t_idx - lag_steps : t_idx][::-1]
            if include_concurrent_load_node:
                feat = np.concatenate([lags, arm_mat[t_idx]])
            else:
                feat = lags
            X_rows.append(feat)
            y_vals.append(float(target_series[t_idx]))
            run_ids.append(run.run_id)

    return np.vstack(X_rows), np.asarray(y_vals, dtype=np.float64), run_ids


def sweep_classical_regressors(
    splits: DatasetSplits,
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], pd.DataFrame]:
    """Train, validation-tune, and log hyperparameter sweeps for Ridge and Random Forest regressors."""
    models: dict[str, Any] = {}
    best_params: dict[str, dict[str, Any]] = {}
    sweep_rows: list[dict[str, Any]] = []

    best_ridge, best_ridge_mse, best_alpha = None, float("inf"), 1.0
    for alpha in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0):
        reg = Ridge(alpha=alpha, random_state=random_state)
        reg.fit(splits.X_train, splits.y_train)
        val_mse = float(mean_squared_error(splits.y_val, reg.predict(splits.X_val)))
        sweep_rows.append(
            {
                "model": "RidgeRegression",
                "param_name": "alpha",
                "param_value": str(alpha),
                "val_mse": val_mse,
                "val_rmse_mm": float(np.sqrt(val_mse) * 1000.0),
            }
        )
        if val_mse < best_ridge_mse:
            best_ridge_mse = val_mse
            best_ridge = reg
            best_alpha = alpha
    models["RidgeRegression"] = best_ridge
    best_params["RidgeRegression"] = {"alpha": best_alpha, "val_rmse_mm": round(float(np.sqrt(best_ridge_mse) * 1000.0), 4)}

    best_rf, best_rf_mse, best_depth = None, float("inf"), None
    for depth in (3, 5, 8, 10, 15, None):
        reg = RandomForestRegressor(
            n_estimators=200,
            max_depth=depth,
            random_state=random_state,
        )
        reg.fit(splits.X_train, splits.y_train)
        val_mse = float(mean_squared_error(splits.y_val, reg.predict(splits.X_val)))
        sweep_rows.append(
            {
                "model": "RandomForestRegressor",
                "param_name": "max_depth",
                "param_value": "None" if depth is None else str(depth),
                "val_mse": val_mse,
                "val_rmse_mm": float(np.sqrt(val_mse) * 1000.0),
            }
        )
        if val_mse < best_rf_mse:
            best_rf_mse = val_mse
            best_rf = reg
            best_depth = depth
    models["RandomForestRegressor"] = best_rf
    best_params["RandomForestRegressor"] = {"n_estimators": 200, "max_depth": best_depth, "val_rmse_mm": round(float(np.sqrt(best_rf_mse) * 1000.0), 4)}

    return models, best_params, pd.DataFrame(sweep_rows)


def train_classical_regressors(splits: DatasetSplits, random_state: int = 42) -> dict[str, Any]:
    """Train and validation-tune Ridge Regression and Random Forest Regressor."""
    models, _best_params, _sweep_df = sweep_classical_regressors(splits, random_state=random_state)
    return models


def train_mlp_regressor(
    splits: DatasetSplits,
    hidden_units: tuple[int, ...] = (32, 16),
    lr: float = 1e-3,
    batch_size: int = 32,
    max_epochs: int = 300,
    patience: int = 20,
    l2_reg: float = 1e-7,
    random_state: int = 42,
) -> tuple[Any, dict[str, list[float]]]:
    """Train a compact ReLU MLP regressor with linear output on MSE loss."""
    mlp = NumpyMLPRegressor(
        input_dim=splits.X_train.shape[1],
        hidden_units=hidden_units,
        l2_reg=l2_reg,
        random_state=random_state,
    )
    history = mlp.fit(
        splits.X_train,
        splits.y_train,
        splits.X_val,
        splits.y_val,
        lr=lr,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        random_state=random_state,
    )
    return mlp, history


def tune_mlp_regressor(
    splits: DatasetSplits,
    max_epochs: int = 500,
    patience: int = 35,
    random_state: int = 42,
) -> tuple[NumpyMLPRegressor, dict[str, list[float]], dict[str, Any], pd.DataFrame]:
    """Verify underfitting resolution first, then tune MLPRegressor hyperparameters on val MSE."""
    # Stage 1: Unregularized capacity probe to verify training MSE converges cleanly
    probe = NumpyMLPRegressor(
        input_dim=splits.X_train.shape[1],
        hidden_units=(32, 16),
        l2_reg=0.0,
        random_state=random_state,
    )
    probe_hist = probe.fit(
        splits.X_train,
        splits.y_train,
        splits.X_val,
        splits.y_val,
        lr=3e-3,
        batch_size=16,
        max_epochs=150,
        patience=150,
        random_state=random_state,
    )
    probe_min_train_rmse_mm = float(np.sqrt(min(probe_hist["train_loss"])) * 1000.0)

    # Stage 2: Structured hyperparameter sensitivity sweep
    configs: list[tuple[str, tuple[int, ...], float, float, int]] = [
        ("baseline_(32,16)_lr1e-3_bs32", (32, 16), 1e-3, 1e-7, 32),
        ("arch_(16,)", (16,), 3e-3, 1e-6, 16),
        ("arch_(32,16)_lr3e-3_bs16", (32, 16), 3e-3, 1e-6, 16),
        ("arch_(64,32)_lr3e-3_bs16", (64, 32), 3e-3, 1e-6, 16),
        ("lr_5e-3_bs16", (32, 16), 5e-3, 1e-6, 16),
        ("lr_1e-2_bs16", (32, 16), 1e-2, 1e-6, 16),
        ("l2_0_lr5e-3", (32, 16), 5e-3, 0.0, 16),
        ("l2_1e-4_lr5e-3", (32, 16), 5e-3, 1e-4, 16),
        ("l2_1e-3_lr5e-3", (32, 16), 5e-3, 1e-3, 16),
        ("bs_8_lr3e-3", (32, 16), 3e-3, 1e-6, 8),
        ("bs_32_lr5e-3", (32, 16), 5e-3, 1e-6, 32),
    ]

    rows: list[dict[str, Any]] = []
    best_model: NumpyMLPRegressor | None = None
    best_hist: dict[str, list[float]] | None = None
    best_params: dict[str, Any] = {}
    best_val_mse = float("inf")

    for tag, units, lr, l2_reg, bs in configs:
        mlp = NumpyMLPRegressor(
            input_dim=splits.X_train.shape[1],
            hidden_units=units,
            l2_reg=l2_reg,
            random_state=random_state,
        )
        hist = mlp.fit(
            splits.X_train,
            splits.y_train,
            splits.X_val,
            splits.y_val,
            lr=lr,
            batch_size=bs,
            max_epochs=max_epochs,
            patience=patience,
            random_state=random_state,
        )
        min_tr_mse = float(min(hist["train_loss"]))
        min_va_mse = float(min(hist["val_loss"]))
        te_preds = mlp.predict(splits.X_test)
        te_m = evaluate_regressor(tag, splits.y_test, te_preds)
        rows.append(
            {
                "tag": tag,
                "hidden_units": str(units),
                "lr": lr,
                "l2_reg": l2_reg,
                "batch_size": bs,
                "min_train_rmse_mm": round(float(np.sqrt(min_tr_mse) * 1000.0), 4),
                "min_val_rmse_mm": round(float(np.sqrt(min_va_mse) * 1000.0), 4),
                "test_rmse_mm": round(te_m.rmse * 1000.0, 4),
                "test_r2": round(te_m.r2, 6),
                "epochs_run": len(hist["train_loss"]),
            }
        )
        if min_va_mse < best_val_mse:
            best_val_mse = min_va_mse
            best_model = mlp
            best_hist = hist
            best_params = {
                "tag": tag,
                "hidden_units": units,
                "lr": lr,
                "l2_reg": l2_reg,
                "batch_size": bs,
                "probe_min_train_rmse_mm": round(probe_min_train_rmse_mm, 4),
                "min_val_rmse_mm": round(float(np.sqrt(min_va_mse) * 1000.0), 4),
                "epochs_run": len(hist["train_loss"]),
            }

    assert best_model is not None and best_hist is not None
    return best_model, best_hist, best_params, pd.DataFrame(rows)


def evaluate_regressor(model_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    """Compute test MSE, RMSE (meters), and R^2 score."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_t, y_p))
    return RegressionMetrics(model_name=model_name, mse=mse, rmse=rmse, r2=r2, y_true=y_t, y_pred=y_p)


def run_regression_ablations(
    runs: Sequence[SimulationRun],
    lag_steps: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Benchmark naive baselines, input-regime ablations (Lag-Only, Arm-Only, Combined), and top_U_mag target."""
    run_label_map = {r.run_id: r.label for r in runs}
    run_strata_map = {r.run_id: f"{r.geometry_tag}_{int(round(r.load_mn))}MN" for r in runs}

    rows: list[dict[str, Any]] = []
    for target in ("top_U1", "top_U_mag"):
        X_full, y_all, run_ids = build_regression_dataset(
            runs, target_channel=target, lag_steps=lag_steps, include_concurrent_load_node=True
        )
        cls_labels = [run_label_map[rid] for rid in run_ids]
        strata = [run_strata_map[rid] for rid in run_ids]
        r_tr, r_va, r_te = split_by_simulation_run(
            X_full, cls_labels, run_ids, strata, random_state=random_state
        )

        # 1. Naive time-series baselines (unscaled physical space)
        y_te = y_all[r_te]
        y_persist = X_full[r_te, 0]
        y_linext = 2.0 * X_full[r_te, 0] - X_full[r_te, 1]
        for b_name, b_pred in (
            ("Naive_Persistence_y(t-1)", y_persist),
            ("Linear_Extrapolation_2y(t-1)-y(t-2)", y_linext),
        ):
            m = evaluate_regressor(b_name, y_te, b_pred)
            rows.append(
                {
                    "target": target,
                    "input_regime": "Lags_Only",
                    "model": b_name,
                    "mse": m.mse,
                    "rmse_m": round(m.rmse, 6),
                    "rmse_mm": round(m.rmse * 1000.0, 4),
                    "r2": round(m.r2, 6),
                }
            )

        # 2. Input-regime ablations: Lag-Only (5), Concurrent Arm-Only (4), Combined (9)
        regime_mats = [
            ("Lag_Only_5", X_full[:, :lag_steps]),
            ("Arm_Only_4", X_full[:, lag_steps:]),
            ("Combined_9", X_full),
        ]
        for reg_name, X_mat in regime_mats:
            sp = standardize_splits(X_mat, y_all, run_ids, r_tr, r_va, r_te)
            c_models = train_classical_regressors(sp, random_state=random_state)
            for m_name, model in c_models.items():
                m = evaluate_regressor(m_name, sp.y_test, model.predict(sp.X_test))
                rows.append(
                    {
                        "target": target,
                        "input_regime": reg_name,
                        "model": m_name,
                        "mse": m.mse,
                        "rmse_m": round(m.rmse, 6),
                        "rmse_mm": round(m.rmse * 1000.0, 4),
                        "r2": round(m.r2, 6),
                    }
                )
            if reg_name == "Combined_9":
                mlp_tuned, _, _, _ = tune_mlp_regressor(sp, random_state=random_state)
                m = evaluate_regressor("MLPRegressor_Tuned", sp.y_test, mlp_tuned.predict(sp.X_test))
                rows.append(
                    {
                        "target": target,
                        "input_regime": reg_name,
                        "model": "MLPRegressor_Tuned",
                        "mse": m.mse,
                        "rmse_m": round(m.rmse, 6),
                        "rmse_mm": round(m.rmse * 1000.0, 4),
                        "r2": round(m.r2, 6),
                    }
                )

    return pd.DataFrame(rows)
