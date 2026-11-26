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
) -> dict[str, float]:
    """Evaluate realized 3-way triage cost per read vs unguided full secondary screening."""
    n = len(is_correct)
    accepted = confidences >= tau_accept
    rejected = confidences < tau_reject
    reviewed = (~accepted) & (~rejected)

    cost_accept_err = float(np.sum(accepted & (~is_correct)) * C_fp)
    cost_review = float(np.sum(reviewed) * C_review)
    # Known samples wrongly auto-rejected incur C_FN; background/novel incurs C_reject_base
    cost_reject = float(np.sum(rejected) * (C_reject_base + C_fn * 0.25))
    total_cost = cost_accept_err + cost_review + cost_reject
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


def apply_chow_triage(
    probabilities: np.ndarray,
    classes: list[str] | np.ndarray,
    tau_review: float = 0.90,
    tau_reject: float = 0.50,
) -> list[TriageResult]:
    """
    Apply Chow-type Bayesian 3-way triage to multi-class prediction probabilities.
      - ACCEPT:       p_max >= tau_review
      - HUMAN_REVIEW: tau_reject <= p_max < tau_review
      - REJECT_NOVEL: p_max < tau_reject
    """
    results = []
    classes_arr = np.asarray(classes)

    for row in probabilities:
        top_idx = int(np.argmax(row))
        p_max = float(row[top_idx])
        pred_class = str(classes_arr[top_idx])

        if p_max >= tau_review:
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
