"""
Bayes-Optimal Two-Way Closed-Set Chow Triage + Upstream Split-Conformal k-NN Gate.

Closed-set triage minimizes binary Bayes risk over {ACCEPT, HUMAN_REVIEW}:
  - Risk(ACCEPT y_hat | x) = (1 - p_max(x)) * C_FP
  - Risk(HUMAN_REVIEW | x) = C_review
  -> tau_accept = 1 - C_review / C_FP.

Out-of-taxonomy novelty rejection (REJECT_NOVEL) is decoupled upstream via
finite-sample split-conformal k-NN screening (p_conformal <= alpha, calibrated
on a strictly held-out stratified calibration split D_cal), avoiding conflating
closed-set low-confidence ambiguity with novel-family detection.
"""
from __future__ import annotations

import math
from typing import NamedTuple
import numpy as np
from ..config import load_model_config


class TriageResult(NamedTuple):
    predicted_class: str
    confidence: float
    action: str  # 'ACCEPT', 'HUMAN_REVIEW', or 'REJECT_NOVEL'
    probabilities: dict[str, float]


def derive_chow_threshold(
    C_fp: float | None = None,
    C_review: float | None = None,
) -> float:
    """Derive Bayes-optimal closed-set Accept/Defer cutoff: tau_accept = 1 - C_review / C_FP."""
    defaults = load_model_config()["calibration_and_triage"]["default_costs"]
    C_fp_v = float(defaults["C_FP"] if C_fp is None else C_fp)
    C_rev_v = float(defaults["C_review"] if C_review is None else C_review)
    if C_fp_v <= 0 or C_rev_v <= 0:
        raise ValueError("Costs C_fp and C_review must be strictly positive.")
    if C_rev_v > C_fp_v:
        raise ValueError(f"Secondary review cost C_review ({C_rev_v}) exceeds C_fp ({C_fp_v}).")
    return float(max(0.0, min(1.0, 1.0 - (C_rev_v / C_fp_v))))


def derive_chow_thresholds(
    C_fp: float | None = None,
    C_fn: float | None = None,
    C_review: float | None = None,
    C_reject_base: float | None = None,
    fn_in_accept_weight: float = 0.0,
) -> tuple[float, float | None]:
    """
    Backwards-compatible wrapper returning (tau_accept, None) under the clean
    two-way closed-set Accept/Defer Chow rule (novelty rejection is handled
    upstream by the decoupled split-conformal k-NN gate, not a closed-set tau_reject).
    """
    _ = (C_fn, C_reject_base, fn_in_accept_weight)
    return derive_chow_threshold(C_fp=C_fp, C_review=C_review), None


def conformal_knn_pvalues(
    cal_distances: np.ndarray,
    query_distances: np.ndarray,
) -> np.ndarray:
    """Compute finite-sample split-conformal p-values from held-out D_cal k-NN distances:
      p_conf(x) = (1 + #{i in D_cal : d_i >= d(x)}) / (|D_cal| + 1).
    Smaller p-values indicate stronger novelty; reject as REJECT_NOVEL when p_conf(x) <= alpha.
    """
    ref = np.sort(np.asarray(cal_distances, dtype=np.float64))
    q = np.asarray(query_distances, dtype=np.float64)
    n_ref = len(ref)
    if n_ref == 0:
        raise ValueError("Reference calibration distance array must be non-empty.")
    idx_left = np.searchsorted(ref, q, side="left")
    n_ge = n_ref - idx_left
    return (1.0 + n_ge) / (n_ref + 1.0)


def conformal_knn_threshold(
    cal_distances: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Exact finite-sample split-conformal threshold q_{1-alpha} on D_cal distances."""
    ref = np.sort(np.asarray(cal_distances, dtype=np.float64))
    n_ref = len(ref)
    if n_ref == 0:
        raise ValueError("Reference calibration distance array must be non-empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    rank_1based = min(n_ref, max(1, int(math.ceil((1.0 - alpha) * (n_ref + 1)))))
    return float(ref[rank_1based - 1])


def compute_triage_expected_cost(
    is_correct: np.ndarray,
    confidences: np.ndarray,
    tau_accept: float,
    tau_reject: float | None = None,
    C_fp: float = 10.0,
    C_fn: float = 2.0,
    C_review: float = 1.0,
    C_reject_base: float = 0.0,
    is_known: np.ndarray | None = None,
    ood_flags: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate realized expected cost per read under two-way closed-set Accept/Defer
    and optional upstream novelty rejection (via explicit ``ood_flags`` or legacy ``tau_reject``).

    - Accepted errors (including novel reads erroneously accepted): C_FP
    - Deferred to HUMAN_REVIEW (e.g., secondary Infernal confirmation): C_review
    - Rejected known reads (false conformal rejection): C_reject_base + C_FN
    - Rejected novel reads (true novelty detection): C_reject_base
    """
    is_correct_arr = np.asarray(is_correct, dtype=bool)
    conf_arr = np.asarray(confidences, dtype=float)
    n = len(is_correct_arr)
    known_mask = (
        np.ones(n, dtype=bool) if is_known is None else np.asarray(is_known, dtype=bool)
    )
    if ood_flags is not None:
        rejected = np.asarray(ood_flags, dtype=bool)
    elif tau_reject is not None:
        rejected = conf_arr < float(tau_reject)
    else:
        rejected = np.zeros(n, dtype=bool)

    accepted = (~rejected) & (conf_arr >= tau_accept)
    reviewed = (~rejected) & (conf_arr < tau_accept)

    cost_accept_err = float(np.sum(accepted & (~is_correct_arr)) * C_fp)
    cost_review = float(np.sum(reviewed) * C_review)
    cost_reject_known = float(np.sum(rejected & known_mask) * (C_reject_base + C_fn))
    cost_reject_novel = float(np.sum(rejected & (~known_mask)) * C_reject_base)
    total_cost = cost_accept_err + cost_review + cost_reject_known + cost_reject_novel
    manual_cost = float(n * C_review)
    untriaged_cost = float(np.sum(~is_correct_arr) * C_fp)

    return {
        "n_samples": int(n),
        "tau_accept": float(tau_accept),
        "tau_reject": float(tau_reject) if tau_reject is not None else None,
        "accepted_fraction": float(np.mean(accepted)),
        "review_fraction": float(np.mean(reviewed)),
        "rejected_fraction": float(np.mean(rejected)),
        "triaged_cost_per_read": total_cost / max(n, 1),
        "untriaged_error_cost_per_read": untriaged_cost / max(n, 1),
        "baseline_review_cost_per_read": float(C_review),
        "net_savings_vs_full_review": (manual_cost - total_cost) / max(manual_cost, 1e-12),
        "net_savings_vs_untriaged": (untriaged_cost - total_cost) / max(untriaged_cost, 1e-12),
    }


def apply_chow_triage(
    probabilities: np.ndarray,
    classes: list[str] | np.ndarray,
    tau_review: float = 0.90,
    tau_reject: float | None = None,
    tau_accept: float | None = None,
    ood_flags: np.ndarray | None = None,
) -> list[TriageResult]:
    """
    Apply upstream novelty gate (optional) + downstream two-way Chow triage:
      1. Upstream novelty gate (``ood_flags[i] is True`` or explicit ``tau_reject``): ``REJECT_NOVEL``
      2. Closed-set Bayes Accept/Defer: ``ACCEPT`` if p_max >= tau_accept else ``HUMAN_REVIEW``
    """
    eff_tau_accept = float(tau_review if tau_accept is None else tau_accept)
    eff_tau_reject = None if tau_reject is None else float(tau_reject)
    results = []
    classes_arr = np.asarray(classes)
    ood_arr = None if ood_flags is None else np.asarray(ood_flags, dtype=bool)

    for idx, row in enumerate(probabilities):
        top_idx = int(np.argmax(row))
        p_max = float(row[top_idx])
        pred_class = str(classes_arr[top_idx])

        if ood_arr is not None and bool(ood_arr[idx]):
            action = "REJECT_NOVEL"
        elif eff_tau_reject is not None and p_max < eff_tau_reject:
            action = "REJECT_NOVEL"
        elif p_max >= eff_tau_accept:
            action = "ACCEPT"
        else:
            action = "HUMAN_REVIEW"

        prob_dict = {str(c): float(p) for c, p in zip(classes_arr, row)}
        results.append(
            TriageResult(
                predicted_class=pred_class,
                confidence=p_max,
                action=action,
                probabilities=prob_dict,
            )
        )

    return results
