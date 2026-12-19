"""
Strict Zero-Leakage Out-of-Fold Probability Calibration (Temperature Scaling) & Metrics.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from ..config import load_model_config


def probs_to_logits(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert probability simplex to zero-mean centered log-probabilities (logits)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    log_p = np.log(p)
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by 1/T and return normalized softmax probabilities."""
    T = max(float(temperature), 1e-4)
    scaled = logits / T
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true_int: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true_int).astype(np.float64)

    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = boundaries[i], boundaries[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        prop = float(np.mean(in_bin))
        if prop > 0.0:
            ece += abs(float(np.mean(conf[in_bin])) - float(np.mean(acc[in_bin]))) * prop
    return float(ece)


def compute_brier_multiclass(probs: np.ndarray, y_true_int: np.ndarray) -> float:
    """Compute canonical multi-class Brier score: mean_i sum_k (p_ik - y_ik)^2."""
    n, k = probs.shape
    onehot = np.zeros((n, k), dtype=np.float64)
    onehot[np.arange(n), y_true_int] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def fit_temperature_oof(
    val_logits: np.ndarray,
    val_y_int: np.ndarray,
    bounds: tuple[float, float] | None = None,
) -> float:
    """Fit scalar temperature T strictly by minimizing NLL on validation/OOF logits."""
    if bounds is None:
        b_cfg = load_model_config()["calibration_and_triage"]["temperature_bounds"]
        bounds = (float(b_cfg[0]), float(b_cfg[1]))

    def _nll(t_val: float) -> float:
        scaled_probs = apply_temperature_scaling(val_logits, t_val)
        p_true = np.clip(scaled_probs[np.arange(len(val_y_int)), val_y_int], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    return float(res.x)


def fit_meta_oof_temperature(
    meta_estimator,
    oof_meta_X: np.ndarray,
    y_true_int: np.ndarray,
    n_folds: int = 5,
    random_state: int = 42,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Generate strictly out-of-fold validation predictions of Tier-2 meta-learner over OOF_Z,
    then fit scalar temperature T on those OOF meta-logits with zero in-sample leakage.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    K = int(np.max(y_true_int) + 1)
    oof_meta_probs = np.zeros((len(y_true_int), K), dtype=np.float64)

    for tr_idx, val_idx in skf.split(oof_meta_X, y_true_int):
        m = clone(meta_estimator)
        m.fit(oof_meta_X[tr_idx], y_true_int[tr_idx])
        p = m.predict_proba(oof_meta_X[val_idx])
        if p.shape[1] == K:
            oof_meta_probs[val_idx] = p
        else:
            for j, cls in enumerate(m.classes_):
                oof_meta_probs[val_idx, int(cls)] = p[:, j]

    logits_oof = probs_to_logits(oof_meta_probs)
    T_opt = fit_temperature_oof(logits_oof, y_true_int)
    scaled_oof = apply_temperature_scaling(logits_oof, T_opt)
    return T_opt, oof_meta_probs, scaled_oof

