"""
High-Level End-to-End Pipeline API for MV-MGB.
Integrates canonical model_config.yaml, all four view extractors with ablation/control toggles,
MultiViewStacking ('simplex' / 'hybrid', 'refit' / 'fold_average', nested CV), OOF calibration,
and Bayesian 3-way Chow triage.
"""
from __future__ import annotations
import os
from typing import Sequence, Union
import joblib
import numpy as np
import pandas as pd

from .canonicalization import canonicalize_rna
from .config import load_model_config
from .views.view2_natural_vectors import NaturalVectorEncoder
from .views.view3_structural_fingerprints import BSFEncoder
from .views.view4_stacking_profiles import StackingPropensityEncoder
from .models.stacking import MultiViewStacking
from .models.decision_rule import apply_chow_triage, derive_chow_thresholds, TriageResult


class MVMGBClassifier:
    """
    Multi-View Meta-Gradient Boosting (MV-MGB) Classifier for Non-Coding RNA.
    """

    def __init__(
        self,
        n_folds: int | None = None,
        inference_mode: str | None = None,
        test_inference_mode: str | None = None,
        meta_representation_mode: str | None = None,
        intermediate_projection_type: str | None = None,
        intermediate_dim_per_view: int | None = None,
        append_raw_features: bool = False,
        drop_view3: bool | None = None,
        disable_snoRNA_regexes: bool | None = None,
        view2_drop_length: bool = False,
        view2_drop_composition: bool = False,
        view3_drop_length: bool = False,
        view3_drop_composition: bool = False,
        view4_drop_dG: bool | None = None,
        view4_permute_dG: bool | None = None,
        view4_dG_permute_seed: int | None = None,
        view4_positional_composition_only: bool | None = None,
        nested_tuning: bool = False,
        enable_temperature_scaling: bool = False,
        random_state: int | None = None,
    ):
        cfg = load_model_config()
        t2_cfg = cfg["tier2_meta_learner"]
        self.n_folds = int(n_folds if n_folds is not None else cfg["reproducibility"]["n_cv_folds"])
        mode = inference_mode if inference_mode is not None else test_inference_mode
        if mode is None:
            mode = str(t2_cfg["inference_mode"])
        self.inference_mode = mode
        self.test_inference_mode = mode
        self.meta_representation_mode = str(
            meta_representation_mode
            if meta_representation_mode is not None
            else t2_cfg["meta_representation_mode"]
        )
        self.intermediate_projection_type = str(
            intermediate_projection_type
            if intermediate_projection_type is not None
            else t2_cfg["intermediate_projection_type"]
        )
        self.intermediate_dim_per_view = int(
            intermediate_dim_per_view
            if intermediate_dim_per_view is not None
            else t2_cfg["intermediate_dim_per_view"]
        )
        self.append_raw_features = bool(append_raw_features)
        self.drop_view3 = bool(
            drop_view3 if drop_view3 is not None else cfg["features"]["view3_bsf"].get("drop_view3", False)
        )
        self.disable_snoRNA_regexes = bool(
            disable_snoRNA_regexes
            if disable_snoRNA_regexes is not None
            else cfg["features"]["view3_bsf"].get("disable_snoRNA_regexes", False)
        )
        self.nested_tuning = bool(nested_tuning)
        self.enable_temperature_scaling = bool(enable_temperature_scaling)
        self.random_state = int(random_state if random_state is not None else cfg["reproducibility"]["global_seed"])

        # Feature encoders
        self.nv_encoder = NaturalVectorEncoder(
            drop_length=view2_drop_length,
            drop_composition=view2_drop_composition,
        )
        self.bsf_encoder = BSFEncoder(
            disable_snoRNA_regexes=self.disable_snoRNA_regexes,
            drop_length=view3_drop_length,
            drop_composition=view3_drop_composition,
        )
        self.bsp_encoder = StackingPropensityEncoder(
            drop_dG=view4_drop_dG,
            permute_dG=view4_permute_dG,
            dG_permute_seed=view4_dG_permute_seed,
            positional_composition_only=view4_positional_composition_only,
        )

        self.stacker = MultiViewStacking(
            n_folds=self.n_folds,
            inference_mode=self.inference_mode,
            meta_representation_mode=self.meta_representation_mode,
            intermediate_projection_type=self.intermediate_projection_type,
            intermediate_dim_per_view=self.intermediate_dim_per_view,
            append_raw_features=self.append_raw_features,
            drop_view3=self.drop_view3,
            nested_tuning=self.nested_tuning,
            enable_temperature_scaling=self.enable_temperature_scaling,
            random_state=self.random_state,
        )
        self.classes_ = None
        self.is_fitted_ = False

    def extract_features(self, sequences: Sequence[str]) -> dict[str, Union[list[str], np.ndarray]]:
        clean_seqs = [canonicalize_rna(s) for s in sequences]
        views: dict[str, Union[list[str], np.ndarray]] = {
            "view1_tfidf": clean_seqs,
            "view2_nv": self.nv_encoder.encode_dataset(clean_seqs),
            "view4_bsp": self.bsp_encoder.encode_dataset(clean_seqs),
        }
        if not self.drop_view3:
            views["view3_bsf"] = self.bsf_encoder.encode_dataset(clean_seqs)
        return views

    def fit(self, sequences: Sequence[str], labels: Sequence[str]) -> MVMGBClassifier:
        views = self.extract_features(sequences)
        self.stacker.fit(views, labels)
        self.classes_ = np.array(self.stacker.classes_)
        self.is_fitted_ = True
        return self

    def predict(self, sequences: Sequence[str]) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Model is not fitted yet. Call fit() or load().")
        views = self.extract_features(sequences)
        return self.stacker.predict(views)

    def predict_proba(self, sequences: Sequence[str]) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Model is not fitted yet. Call fit() or load().")
        views = self.extract_features(sequences)
        return self.stacker.predict_proba(views)

    def predict_triage(
        self,
        sequences: Sequence[str],
        tau_accept: float | None = None,
        tau_review: float | None = None,
        tau_reject: float | None = None,
        C_fp: float | None = None,
        C_fn: float | None = None,
        C_review: float | None = None,
    ) -> list[TriageResult]:
        eff_accept = tau_accept if tau_accept is not None else tau_review
        if eff_accept is None or tau_reject is None:
            t_acc, t_rej = derive_chow_thresholds(C_fp=C_fp, C_fn=C_fn, C_review=C_review)
            eff_accept = t_acc if eff_accept is None else eff_accept
            tau_reject = t_rej if tau_reject is None else tau_reject
        probs = self.predict_proba(sequences)
        return apply_chow_triage(
            probs,
            self.classes_,
            tau_accept=eff_accept,
            tau_reject=tau_reject,
        )

    def predict_dataframe(
        self,
        sequences: Sequence[str],
        seq_ids: Sequence[str] | None = None,
        tau_accept: float | None = None,
        tau_review: float = 0.90,
        tau_reject: float = 0.50,
    ) -> pd.DataFrame:
        if seq_ids is None:
            seq_ids = [f"seq_{i+1:04d}" for i in range(len(sequences))]

        eff_accept = float(tau_review if tau_accept is None else tau_accept)
        probs = self.predict_proba(sequences)
        triage = apply_chow_triage(
            probs,
            self.classes_,
            tau_accept=eff_accept,
            tau_reject=tau_reject,
        )

        rows = []
        for sid, seq, res in zip(seq_ids, sequences, triage):
            row = {
                "Sequence_ID": sid,
                "Length": len(seq),
                "Predicted_Class": res.predicted_class,
                "Confidence": res.confidence,
                "Triage_Action": res.action,
            }
            row.update(res.probabilities)
            rows.append(row)

        return pd.DataFrame(rows)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        joblib.dump(self, filepath, compress=3)
        print(f"[OK] Saved MV-MGB pipeline to: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> MVMGBClassifier:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        model = joblib.load(filepath)
        if not isinstance(model, cls):
            raise TypeError(f"Loaded object is of type {type(model)}, expected {cls}.")
        return model
