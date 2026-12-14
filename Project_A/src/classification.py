"""Phase 4: Task 1 global anomaly detection models, diagnostics, and threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .ingestion import SimulationRun
from .partitioning import DatasetSplits, make_cross_condition_splits
from .preprocessing import build_feature_matrix, build_raw_feature_matrix


@dataclass(frozen=True)
class ClassificationMetrics:
    """Evaluation summary for a binary damage classifier at a calibrated threshold."""

    model_name: str
    threshold: float
    confusion_matrix: np.ndarray
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    fpr: np.ndarray
    tpr: np.ndarray


@dataclass(frozen=True)
class TrainingHistory:
    """Epoch-level training and validation loss trajectories with moving-average smoothing."""

    train_loss: list[float]
    val_loss: list[float]
    smoothed_train_loss: list[float]
    smoothed_val_loss: list[float]
    stopped_epoch: int


def _smooth_curve(values: list[float], window: int = 5) -> list[float]:
    """Compute causal moving average for loss curve visualization."""
    if not values:
        return []
    smoothed: list[float] = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        smoothed.append(float(np.mean(values[start : idx + 1])))
    return smoothed


class NumpyMLPClassifier:
    """Compact ReLU feed-forward neural network trained via mini-batch Adam on BCE loss."""

    def __init__(
        self,
        input_dim: int,
        hidden_units: tuple[int, ...] = (32, 16),
        l2_reg: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.layer_dims = (input_dim, *hidden_units, 1)
        self.l2_reg = l2_reg
        rng = np.random.default_rng(random_state)

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for idx in range(len(self.layer_dims) - 1):
            fan_in = self.layer_dims[idx]
            fan_out = self.layer_dims[idx + 1]
            # He initialization for ReLU hidden layers, Xavier for final sigmoid layer
            scale = np.sqrt(2.0 / fan_in) if idx < len(self.layer_dims) - 2 else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out), dtype=np.float64))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_activations: list[np.ndarray] = []
        a = X
        n_layers = len(self.weights)
        for idx, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            pre_activations.append(z)
            if idx < n_layers - 1:
                a = np.maximum(0.0, z)
            else:
                a = self._sigmoid(z)
            activations.append(a)
        return activations, pre_activations

    def compute_bce_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute binary cross-entropy loss (excluding L2 penalty for clean diagnostics)."""
        probs = np.clip(self.predict_proba(X)[:, 1], 1e-7, 1.0 - 1e-7)
        y_col = y.astype(np.float64)
        return float(-np.mean(y_col * np.log(probs) + (1.0 - y_col) * np.log(1.0 - probs)))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        lr: float = 1e-3,
        batch_size: int = 16,
        max_epochs: int = 300,
        patience: int = 20,
        random_state: int = 42,
    ) -> TrainingHistory:
        """Train with mini-batch Adam and early stopping on validation BCE loss."""
        rng = np.random.default_rng(random_state)
        n_samples = X_train.shape[0]
        y_train_col = y_train.astype(np.float64).reshape(-1, 1)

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
        stopped_epoch = max_epochs

        train_losses: list[float] = []
        val_losses: list[float] = []

        for epoch in range(1, max_epochs + 1):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch_idx = perm[start : start + batch_size]
                Xb = X_train[batch_idx]
                yb = y_train_col[batch_idx]
                bs = float(len(batch_idx))

                activations, pre_activations = self._forward(Xb)
                dz = (activations[-1] - yb) / bs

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
                    m_hat = m_W[idx] / bc1
                    v_hat = v_W[idx] / bc2
                    self.weights[idx] -= lr * m_hat / (np.sqrt(v_hat) + eps)

                    m_b[idx] = beta1 * m_b[idx] + (1.0 - beta1) * grad_b[idx]
                    v_b[idx] = beta2 * v_b[idx] + (1.0 - beta2) * (grad_b[idx] ** 2)
                    mb_hat = m_b[idx] / bc1
                    vb_hat = v_b[idx] / bc2
                    self.biases[idx] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

            tr_loss = self.compute_bce_loss(X_train, y_train)
            va_loss = self.compute_bce_loss(X_val, y_val)
            train_losses.append(tr_loss)
            val_losses.append(va_loss)

            if va_loss < best_val_loss - 1e-6:
                best_val_loss = va_loss
                best_weights = [W.copy() for W in self.weights]
                best_biases = [b.copy() for b in self.biases]
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    stopped_epoch = epoch
                    break

        self.weights = best_weights
        self.biases = best_biases

        return TrainingHistory(
            train_loss=train_losses,
            val_loss=val_losses,
            smoothed_train_loss=_smooth_curve(train_losses),
            smoothed_val_loss=_smooth_curve(val_losses),
            stopped_epoch=stopped_epoch,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities [P(y=0|x), P(y=1|x)] matching scikit-learn convention."""
        activations, _ = self._forward(np.asarray(X, dtype=np.float64))
        p1 = activations[-1].ravel()
        return np.column_stack([1.0 - p1, p1])


def _build_calibration_cv(splits: DatasetSplits) -> Any:
    """Build run-grouped internal CV folds for Platt scaling to prevent temporal leakage."""
    if splits.train_row_run_ids is not None:
        unique_runs = np.unique(splits.train_row_run_ids)
        n_splits = min(2, len(unique_runs))
        if n_splits >= 2:
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            folds = list(sgkf.split(splits.X_train, splits.y_train, splits.train_row_run_ids))
            if all(len(np.unique(splits.y_train[tr])) == 2 and len(np.unique(splits.y_train[va])) == 2 for tr, va in folds):
                return folds
    return 3


def sweep_classical_classifiers(
    splits: DatasetSplits,
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], pd.DataFrame]:
    """Train, validation-tune, and log hyperparameter sweeps for classical anomaly classifiers."""
    models: dict[str, Any] = {}
    best_params: dict[str, dict[str, Any]] = {}
    sweep_rows: list[dict[str, Any]] = []
    cal_cv = _build_calibration_cv(splits)

    # 1. Logistic Regression (tuned on validation log-loss)
    best_lr, best_lr_loss, best_lr_c = None, float("inf"), 1.0
    for c_val in (0.01, 0.1, 1.0, 10.0, 100.0):
        clf = LogisticRegression(C=c_val, max_iter=2000, random_state=random_state)
        clf.fit(splits.X_train, splits.y_train)
        val_prob = clf.predict_proba(splits.X_val)[:, 1]
        loss = float(log_loss(splits.y_val, val_prob, labels=[0, 1]))
        val_auc = float(roc_auc_score(splits.y_val, val_prob))
        sweep_rows.append(
            {
                "model": "LogisticRegression",
                "param_name": "C",
                "param_value": str(c_val),
                "val_loss": loss,
                "val_auc": val_auc,
            }
        )
        if loss < best_lr_loss:
            best_lr_loss = loss
            best_lr = clf
            best_lr_c = c_val
    models["LogisticRegression"] = best_lr
    best_params["LogisticRegression"] = {"C": best_lr_c, "val_log_loss": round(best_lr_loss, 6)}

    # 2. Linear SVM (run-grouped Platt calibration)
    best_lsvm, best_lsvm_loss, best_lsvm_c = None, float("inf"), 1.0
    for c_val in (0.01, 0.1, 1.0, 10.0, 100.0):
        clf = CalibratedClassifierCV(
            SVC(kernel="linear", C=c_val, random_state=random_state),
            cv=cal_cv,
            ensemble=False,
        )
        clf.fit(splits.X_train, splits.y_train)
        val_prob = clf.predict_proba(splits.X_val)[:, 1]
        loss = float(log_loss(splits.y_val, val_prob, labels=[0, 1]))
        val_auc = float(roc_auc_score(splits.y_val, val_prob))
        sweep_rows.append(
            {
                "model": "SVM_Linear",
                "param_name": "C",
                "param_value": str(c_val),
                "val_loss": loss,
                "val_auc": val_auc,
            }
        )
        if loss < best_lsvm_loss:
            best_lsvm_loss = loss
            best_lsvm = clf
            best_lsvm_c = c_val
    models["SVM_Linear"] = best_lsvm
    best_params["SVM_Linear"] = {"C": best_lsvm_c, "cal_cv": "StratifiedGroupKFold(2)", "val_log_loss": round(best_lsvm_loss, 6)}

    # 3. RBF SVM (run-grouped Platt calibration)
    best_rsvm, best_rsvm_loss, best_rsvm_c = None, float("inf"), 1.0
    for c_val in (0.01, 0.1, 1.0, 10.0, 100.0):
        clf = CalibratedClassifierCV(
            SVC(kernel="rbf", C=c_val, gamma="scale", random_state=random_state),
            cv=cal_cv,
            ensemble=False,
        )
        clf.fit(splits.X_train, splits.y_train)
        val_prob = clf.predict_proba(splits.X_val)[:, 1]
        loss = float(log_loss(splits.y_val, val_prob, labels=[0, 1]))
        val_auc = float(roc_auc_score(splits.y_val, val_prob))
        sweep_rows.append(
            {
                "model": "SVM_RBF",
                "param_name": "C",
                "param_value": str(c_val),
                "val_loss": loss,
                "val_auc": val_auc,
            }
        )
        if loss < best_rsvm_loss:
            best_rsvm_loss = loss
            best_rsvm = clf
            best_rsvm_c = c_val
    models["SVM_RBF"] = best_rsvm
    best_params["SVM_RBF"] = {"C": best_rsvm_c, "gamma": "scale", "cal_cv": "StratifiedGroupKFold(2)", "val_log_loss": round(best_rsvm_loss, 6)}

    # 4. Random Forest
    best_rf, best_rf_loss, best_rf_depth = None, float("inf"), None
    for depth in (2, 3, 5, 6, 10, None):
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=depth,
            random_state=random_state,
        )
        clf.fit(splits.X_train, splits.y_train)
        val_prob = clf.predict_proba(splits.X_val)[:, 1]
        loss = float(log_loss(splits.y_val, val_prob, labels=[0, 1]))
        val_auc = float(roc_auc_score(splits.y_val, val_prob))
        sweep_rows.append(
            {
                "model": "RandomForest",
                "param_name": "max_depth",
                "param_value": "None" if depth is None else str(depth),
                "val_loss": loss,
                "val_auc": val_auc,
            }
        )
        if loss < best_rf_loss:
            best_rf_loss = loss
            best_rf = clf
            best_rf_depth = depth
    models["RandomForest"] = best_rf
    best_params["RandomForest"] = {"n_estimators": 200, "max_depth": best_rf_depth, "val_log_loss": round(best_rf_loss, 6)}

    return models, best_params, pd.DataFrame(sweep_rows)


def train_classical_classifiers(splits: DatasetSplits, random_state: int = 42) -> dict[str, Any]:
    """Train and validation-tune classical baselines for global anomaly detection."""
    models, _best_params, _sweep_df = sweep_classical_classifiers(splits, random_state=random_state)
    return models


def train_mlp_classifier(
    splits: DatasetSplits,
    hidden_units: tuple[int, ...] = (32, 16),
    lr: float = 1e-3,
    batch_size: int = 16,
    max_epochs: int = 300,
    patience: int = 20,
    random_state: int = 42,
) -> tuple[Any, TrainingHistory]:
    """Resolve underfitting first via unregularized capacity check, then address overfitting."""
    underfit_loss_tol = 0.4
    candidate_units = hidden_units

    # Stage 1: Verify training-loss convergence without regularization or early stopping
    probe = NumpyMLPClassifier(
        input_dim=splits.X_train.shape[1],
        hidden_units=candidate_units,
        l2_reg=0.0,
        random_state=random_state,
    )
    probe_hist = probe.fit(
        splits.X_train,
        splits.y_train,
        splits.X_val,
        splits.y_val,
        lr=lr,
        batch_size=batch_size,
        max_epochs=min(100, max_epochs),
        patience=max_epochs,
        random_state=random_state,
    )
    if min(probe_hist.train_loss) > underfit_loss_tol:
        candidate_units = tuple(u * 2 for u in candidate_units)

    # Stage 2: Train capacity-verified architecture with L2 regularization and early stopping
    mlp = NumpyMLPClassifier(
        input_dim=splits.X_train.shape[1],
        hidden_units=candidate_units,
        l2_reg=1e-4,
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


def calibrate_recall_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 1.0,
) -> float:
    """Select the median probability threshold among validation candidates achieving >= target_recall and max F1."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), y_prob_arr]))
    candidates = candidates[(candidates > 0.0) & (candidates < 1.0)]

    feasible: list[tuple[float, float]] = []
    best_fallback_tau = 0.5
    best_fallback_score = (-1.0, -1.0)

    for tau in candidates:
        y_pred = (y_prob_arr >= tau).astype(np.int64)
        rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
        if rec >= target_recall:
            feasible.append((f1, float(tau)))
        if (rec, f1) > best_fallback_score:
            best_fallback_score = (rec, f1)
            best_fallback_tau = float(tau)

    if feasible:
        # Select the median threshold among those maximizing F1 while meeting target_recall,
        # avoiding extreme boundary thresholds that risk False Negatives on unseen conditions.
        max_f1 = max(item[0] for item in feasible)
        top_taus = sorted(tau for f1, tau in feasible if f1 >= max_f1 - 1e-9)
        return float(top_taus[len(top_taus) // 2])

    return best_fallback_tau


def evaluate_classifier(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Compute confusion matrix, precision/recall/F1, and ROC/AUC at a decision threshold."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob_arr >= threshold).astype(np.int64)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    acc = float(accuracy_score(y_true_arr, y_pred))
    prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    auc = float(roc_auc_score(y_true_arr, y_prob_arr))

    return ClassificationMetrics(
        model_name=model_name,
        threshold=float(threshold),
        confusion_matrix=cm,
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        roc_auc=auc,
        fpr=fpr,
        tpr=tpr,
    )


def tune_mlp_classifier(
    splits: DatasetSplits,
    max_epochs: int = 300,
    patience: int = 20,
    random_state: int = 42,
) -> tuple[NumpyMLPClassifier, TrainingHistory, dict[str, Any], pd.DataFrame]:
    """Perform structured hyperparameter tuning and sensitivity sweep for NumpyMLPClassifier."""
    # Structured 1D sensitivity sweeps around baseline (32, 16), lr=1e-3, l2=1e-4, bs=16
    configs: list[tuple[str, tuple[int, ...], float, float, int]] = [
        ("arch_(16,)", (16,), 1e-3, 1e-4, 16),
        ("arch_(32,16)", (32, 16), 1e-3, 1e-4, 16),
        ("arch_(64,32)", (64, 32), 1e-3, 1e-4, 16),
        ("lr_3e-4", (32, 16), 3e-4, 1e-4, 16),
        ("lr_3e-3", (32, 16), 3e-3, 1e-4, 16),
        ("lr_1e-2", (32, 16), 1e-2, 1e-4, 16),
        ("l2_0", (32, 16), 1e-3, 0.0, 16),
        ("l2_1e-3", (32, 16), 1e-3, 1e-3, 16),
        ("l2_1e-2", (32, 16), 1e-3, 1e-2, 16),
        ("bs_8", (32, 16), 1e-3, 1e-4, 8),
        ("bs_32", (32, 16), 1e-3, 1e-4, 32),
        ("bs_64", (32, 16), 1e-3, 1e-4, 64),
    ]

    rows: list[dict[str, Any]] = []
    best_model: NumpyMLPClassifier | None = None
    best_history: TrainingHistory | None = None
    best_params: dict[str, Any] = {}
    best_val_loss = float("inf")

    for tag, units, lr, l2_reg, bs in configs:
        # Unregularized capacity probe first (underfit-first check on baseline architecture)
        mlp = NumpyMLPClassifier(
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
        min_tr = float(min(hist.train_loss))
        min_va = float(min(hist.val_loss))
        val_prob = mlp.predict_proba(splits.X_val)[:, 1]
        val_auc = float(roc_auc_score(splits.y_val, val_prob))
        tau = calibrate_recall_threshold(splits.y_val, val_prob, target_recall=1.0)
        test_prob = mlp.predict_proba(splits.X_test)[:, 1]
        test_m = evaluate_classifier(tag, splits.y_test, test_prob, threshold=tau)

        rows.append(
            {
                "tag": tag,
                "hidden_units": str(units),
                "lr": lr,
                "l2_reg": l2_reg,
                "batch_size": bs,
                "min_train_bce": round(min_tr, 6),
                "min_val_bce": round(min_va, 6),
                "stopped_epoch": hist.stopped_epoch,
                "val_auc": round(val_auc, 6),
                "test_acc": round(test_m.accuracy, 4),
                "test_f1": round(test_m.f1_score, 4),
                "test_fn": int(test_m.confusion_matrix[1, 0]),
                "test_fp": int(test_m.confusion_matrix[0, 1]),
            }
        )

        if min_va < best_val_loss:
            best_val_loss = min_va
            best_model = mlp
            best_history = hist
            best_params = {
                "tag": tag,
                "hidden_units": units,
                "lr": lr,
                "l2_reg": l2_reg,
                "batch_size": bs,
                "min_val_bce": round(min_va, 6),
                "stopped_epoch": hist.stopped_epoch,
            }

    assert best_model is not None and best_history is not None
    return best_model, best_history, best_params, pd.DataFrame(rows)


def extract_rf_feature_importances(
    rf_model: RandomForestClassifier,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Return sorted Random Forest Gini feature importances."""
    df = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance": np.asarray(rf_model.feature_importances_, dtype=np.float64),
        }
    )
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def diagnose_classification_errors(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    times: np.ndarray,
    run_ids: Sequence[str],
) -> dict[str, Any]:
    """Identify exact timestamps and simulation runs of False Positives and False Negatives."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(np.int64)
    rids = np.asarray(run_ids)
    t_arr = np.asarray(times, dtype=np.float64)

    fp_mask = (y_t == 0) & (y_p == 1)
    fn_mask = (y_t == 1) & (y_p == 0)
    return {
        "model": model_name,
        "threshold": round(float(threshold), 4),
        "fp_count": int(fp_mask.sum()),
        "fn_count": int(fn_mask.sum()),
        "fp_times_s": [round(float(v), 2) for v in t_arr[fp_mask][:12]],
        "fn_times_s": [round(float(v), 2) for v in t_arr[fn_mask][:12]],
        "fp_runs": sorted(set(rids[fp_mask].tolist())),
        "fn_runs": sorted(set(rids[fn_mask].tolist())),
    }


def evaluate_cross_condition_robustness(
    runs: Sequence[SimulationRun],
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate LOLO, LOGO, and 4-fold LOPO run-grouped generalization across feature regimes."""
    run_metadata = {r.run_id: (r.label, r.geometry_tag, r.load_mn) for r in runs}

    X_raw_df, y_all, run_ids = build_raw_feature_matrix(runs)
    X_pure_df, _, _ = build_feature_matrix(runs, pure_invariants_only=True)
    X_full_df, _, _ = build_feature_matrix(runs, pure_invariants_only=False)

    regimes: list[tuple[str, np.ndarray]] = [
        ("Raw_8", X_raw_df.to_numpy(dtype=np.float64)),
        ("Pure_Invariants_11", X_pure_df.to_numpy(dtype=np.float64)),
        ("Full_Invariants_15", X_full_df.to_numpy(dtype=np.float64)),
    ]
    split_defs = make_cross_condition_splits(run_ids, run_metadata)

    records: list[dict[str, Any]] = []
    for split_name, tr_idx, te_idx in split_defs:
        y_tr, y_te = y_all[tr_idx], y_all[te_idx]
        for regime_name, X_mat in regimes:
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_mat[tr_idx])
            X_te = sc.transform(X_mat[te_idx])

            # Classical models + compact MLP evaluated at default 0.5 threshold for unbiased cross-regime comparison
            lr = LogisticRegression(C=10.0, max_iter=2000, random_state=random_state).fit(X_tr, y_tr)
            rf = RandomForestClassifier(n_estimators=200, random_state=random_state).fit(X_tr, y_tr)
            mlp = NumpyMLPClassifier(input_dim=X_tr.shape[1], hidden_units=(32, 16), l2_reg=1e-4, random_state=random_state)
            mlp.fit(X_tr, y_tr, X_tr, y_tr, lr=1e-3, batch_size=16, max_epochs=200, patience=200, random_state=random_state)

            for m_name, model in (("LogisticRegression", lr), ("RandomForest", rf), ("MLP", mlp)):
                prob = model.predict_proba(X_te)[:, 1]
                pred = (prob >= 0.5).astype(np.int64)
                cm = confusion_matrix(y_te, pred, labels=[0, 1])
                records.append(
                    {
                        "split": split_name,
                        "group": split_name.split("_")[0],
                        "regime": regime_name,
                        "model": m_name,
                        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
                        "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
                        "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
                        "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
                        "fn": int(cm[1, 0]),
                        "fp": int(cm[0, 1]),
                    }
                )
    return pd.DataFrame(records)
