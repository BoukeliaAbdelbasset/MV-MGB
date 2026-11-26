"""
Chow-Type Bayesian 3-Way Diagnostic Triage Rule.
Explicitly parameterized by cost matrix (C_FP, C_FN, C_review, C_accept, C_reject_base).
"""
from __future__ import annotations
from typing import NamedTuple
import numpy as np
from ..config import load_model_config


class TriageResult(NamedTuple):
    predicted_class: str
    confidence: float
    action: str  # 'ACCEPT', 'HUMAN_REVIEW', or 'REJECT_NOVEL'
    probabilities: dict[str, float]


def derive_chow_thresholds(
    C_fp: float | None = None,
    C_fn: float | None = None,
    C_review: float | None = None,
    C_reject_base: float | None = None,
    fn_in_accept_weight: float = 0.0,
) -> tuple[float, float]:
    """
    Derive optimal 3-way Chow decision thresholds (tau_accept, tau_reject) from explicit costs:
      - Expected risk(ACCEPT y_hat) = (1 - p_max) * (C_FP + fn_in_accept_weight * C_FN)
      - Expected risk(HUMAN_REVIEW) = C_review
      - Expected risk(REJECT_NOVEL) = C_reject_base + p_max * C_FN

    Solving pairwise indifference boundaries yields:
      tau_accept = 1 - C_review / (C_FP + fn_in_accept_weight * C_FN)
      tau_reject = (C_review - C_reject_base) / C_FN
    """
    defaults = load_model_config()["calibration_and_triage"]["default_costs"]
    C_fp = float(defaults["C_FP"] if C_fp is None else C_fp)
    C_fn = float(defaults["C_FN"] if C_fn is None else C_fn)
    C_review = float(defaults["C_review"] if C_review is None else C_review)
    C_reject_base = float(defaults["C_reject_base"] if C_reject_base is None else C_reject_base)

    if C_fp <= 0 or C_fn <= 0 or C_review <= 0:
        raise ValueError("Costs C_fp, C_fn, and C_review must be strictly positive.")
    if C_review > C_fp:
        raise ValueError(f"Secondary review cost C_review ({C_review}) exceeds C_fp ({C_fp}).")

    eff_fp_cost = C_fp + float(fn_in_accept_weight) * C_fn
    tau_accept = max(0.0, min(1.0, 1.0 - (C_review / eff_fp_cost)))
    tau_reject_raw = max(0.0, (C_review - C_reject_base) / C_fn)
    if tau_reject_raw >= tau_accept:
        # No interior review band exists; exact two-way Bayes threshold between ACCEPT and REJECT is p_switch
        p_switch = max(0.0, min(1.0, (eff_fp_cost - C_reject_base) / (eff_fp_cost + C_fn)))
        tau_accept = p_switch
        tau_reject = p_switch
    else:
        tau_reject = float(tau_reject_raw)
    return float(tau_accept), float(tau_reject)


def compute_triage_expected_cost(
    is_correct: np.ndarray,
    confidences: np.ndarray,
    tau_accept: float,
    tau_reject: float,
    C_fp: float = 10.0,
    C_fn: float = 2.0,
    C_review: float = 1.0,
    C_reject_base: float = 0.0,
    is_known: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate realized 3-way triage cost per read vs unguided full secondary screening.

    On closed-set known reads (``is_known is None`` or ``True``), any sample
    placed in ``REJECT_NOVEL`` incurs the full false-negative penalty ``1.0 * C_fn``
    plus ``C_reject_base``. When ``is_known`` is supplied on an open-world
    cohort, novel reads rejected incur only ``C_reject_base`` whereas accepted
    errors (including novel reads erroneously accepted) incur ``C_fp``.
    """
    is_correct_arr = np.asarray(is_correct, dtype=bool)
    conf_arr = np.asarray(confidences, dtype=float)
    n = len(is_correct_arr)
    known_mask = (
        np.ones(n, dtype=bool) if is_known is None else np.asarray(is_known, dtype=bool)
    )

    accepted = conf_arr >= tau_accept
    rejected = conf_arr < tau_reject
    reviewed = (~accepted) & (~rejected)

    cost_accept_err = float(np.sum(accepted & (~is_correct_arr)) * C_fp)
    cost_review = float(np.sum(reviewed) * C_review)
    cost_reject_known = float(np.sum(rejected & known_mask) * (C_reject_base + C_fn))
    cost_reject_novel = float(np.sum(rejected & (~known_mask)) * C_reject_base)
    total_cost = cost_accept_err + cost_review + cost_reject_known + cost_reject_novel
    manual_cost = float(n * C_review)

    return {
        "n_samples": int(n),
        "tau_accept": float(tau_accept),
        "tau_reject": float(tau_reject),
        "accepted_fraction": float(np.mean(accepted)),
        "review_fraction": float(np.mean(reviewed)),
        "rejected_fraction": float(np.mean(rejected)),
        "triaged_cost_per_read": total_cost / max(n, 1),
        "baseline_review_cost_per_read": C_review,
        "net_savings_vs_full_review": (manual_cost - total_cost) / max(manual_cost, 1e-12),
    }


def conformal_knn_pvalues(
    cal_distances: np.ndarray,
    query_distances: np.ndarray,
) -> np.ndarray:
    """Compute finite-sample inductive conformal p-values from reference k-NN distances.

    Smaller p-values indicate stronger novelty (larger distance than reference knowns):
      p(x) = (1 + #{i in cal : d_i >= d(x)}) / (|cal| + 1).
    """
    ref = np.sort(np.asarray(cal_distances, dtype=np.float64))
    q = np.asarray(query_distances, dtype=np.float64)
    n_ref = len(ref)
    if n_ref == 0:
        raise ValueError("Reference calibration distance array must be non-empty.")
    # Number of reference distances < d(x) -> count(>= d(x)) = n_ref - searchsorted(left)
    idx_left = np.searchsorted(ref, q, side="left")
    n_ge = n_ref - idx_left
    return (1.0 + n_ge) / (n_ref + 1.0)


def apply_chow_triage(
    probabilities: np.ndarray,
    classes: list[str] | np.ndarray,
    tau_review: float = 0.90,
    tau_reject: float = 0.50,
    tau_accept: float | None = None,
    ood_flags: np.ndarray | None = None,
) -> list[TriageResult]:
    """
    Apply Chow-type Bayesian 3-way triage to multi-class prediction probabilities.
      - Optional decoupled OOD gate (if ``ood_flags[i]`` is True): ``REJECT_NOVEL``
      - ACCEPT:       p_max >= effective_tau_accept
      - HUMAN_REVIEW: tau_reject <= p_max < effective_tau_accept
      - REJECT_NOVEL: p_max < tau_reject
    ``tau_review`` is kept as a backwards-compatible alias when ``tau_accept`` is None.
    """
    eff_tau_accept = float(tau_review if tau_accept is None else tau_accept)
    results = []
    classes_arr = np.asarray(classes)
    ood_arr = None if ood_flags is None else np.asarray(ood_flags, dtype=bool)

    for idx, row in enumerate(probabilities):
        top_idx = int(np.argmax(row))
        p_max = float(row[top_idx])
        pred_class = str(classes_arr[top_idx])

        if ood_arr is not None and bool(ood_arr[idx]):
            action = "REJECT_NOVEL"
        elif p_max >= eff_tau_accept:
            action = "ACCEPT"
        elif p_max < tau_reject:
            action = "REJECT_NOVEL"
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
