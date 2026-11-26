"""
Models module for stacking, nested tuning, out-of-fold calibration, and diagnostic triage.
"""
from .stacking import MultiViewStacking, make_tier1_estimators
from .decision_rule import apply_chow_triage, derive_chow_thresholds, compute_triage_expected_cost, TriageResult
from .calibration import (
    fit_temperature_oof,
    fit_meta_oof_temperature,
    apply_temperature_scaling,
    probs_to_logits,
    compute_ece,
    compute_brier_multiclass,
)
from .tuning import select_tier1_infold, select_tier2_meta_infold, build_candidate_learners_for_view
