"""
Multi-View Stacking Engine (Tier-1 Base Models + Tier-2 Meta-Learner).
Supports:
  - Strict in-fold out-of-fold probability simplex generation Z in [0,1]^(N x M*K)
  - Hybrid intermediate meta-representation Z_hybrid (simplex + in-fold SVD/PLS projections)
  - Inference modes: 'refit' and 'fold_average'
  - Optional nested inner-CV Tier-1 & Tier-2 hyperparameter selection (zero test leakage)
  - Out-of-fold post-hoc temperature calibration
  - Modular circularity toggle: drop_view3=True
"""
from __future__ import annotations
import numpy as np
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ..config import load_model_config
from ..views.view1_tfidf import make_tfidf_pipeline, make_tfidf_vectorizer
from .calibration import apply_temperature_scaling, fit_meta_oof_temperature, probs_to_logits
from .tuning import select_tier1_infold, select_tier2_meta_infold


def make_tier1_estimators(
    random_state: int | None = None,
    class_weight: str | None = None,
    drop_view3: bool | None = None,
) -> dict[str, Pipeline]:
    """Instantiate canonical Tier-1 base pipelines synced with config/model_config.yaml."""
    cfg = load_model_config()
    if random_state is None:
        random_state = int(cfg["reproducibility"]["global_seed"])
    t1_cfg = cfg["tier1_estimators"]
    if drop_view3 is None:
        drop_view3 = bool(cfg["features"]["view3_bsf"].get("drop_view3", False))

    estimators = {
        "view1_tfidf": make_tfidf_pipeline(
            C=float(t1_cfg["view1_tfidf"]["C"]),
            max_iter=int(t1_cfg["view1_tfidf"]["max_iter"]),
            class_weight=class_weight,
            random_state=random_state,
        ),
        "view2_nv": Pipeline([
            ("scaler", StandardScaler()),
            ("estimator", HistGradientBoostingClassifier(
                max_iter=int(t1_cfg["view2_nv"]["max_iter"]),
                learning_rate=float(t1_cfg["view2_nv"]["learning_rate"]),
                class_weight=class_weight,
                random_state=random_state,
            )),
        ]),
        "view4_bsp": Pipeline([
            ("scaler", StandardScaler()),
            ("estimator", MLPClassifier(
                hidden_layer_sizes=tuple(t1_cfg["view4_bsp"]["hidden_layer_sizes"]),
                max_iter=int(t1_cfg["view4_bsp"]["max_iter"]),
                early_stopping=bool(t1_cfg["view4_bsp"]["early_stopping"]),
                random_state=random_state,
            )),
        ]),
    }
    if not drop_view3:
        estimators["view3_bsf"] = Pipeline([
            ("scaler", StandardScaler()),
            ("estimator", RandomForestClassifier(
                n_estimators=int(t1_cfg["view3_bsf"]["n_estimators"]),
                max_features=t1_cfg["view3_bsf"]["max_features"],
                class_weight=class_weight,
                random_state=random_state,
                n_jobs=4,
            )),
        ])
    return estimators


def _make_intermediate_projector(
    view_name: str,
    n_features_or_sparse,
    n_classes: int,
    proj_type: str = "svd",
    target_dim: int = 8,
    random_state: int = 42,
):
    """Build an unfitted in-fold intermediate projection pipeline for one view."""
    if view_name == "view1_tfidf":
        if proj_type == "pls":
            # PLS on sparse 35k TF-IDF first reduces via SVD(64) cleanly in-fold, then PLS(target_dim)
            return Pipeline([
                ("tfidf", make_tfidf_vectorizer()),
                ("svd_pre", TruncatedSVD(n_components=min(64, max(target_dim, 16)), random_state=random_state)),
                ("scaler", StandardScaler()),
                ("pls", PLSRegression(n_components=min(target_dim, n_classes))),
            ])
        return Pipeline([
            ("tfidf", make_tfidf_vectorizer()),
            ("svd", TruncatedSVD(n_components=target_dim, random_state=random_state)),
        ])

    n_feat = int(n_features_or_sparse.shape[1])
    comp = min(target_dim, max(1, n_feat - 1))
    if proj_type == "pls":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pls", PLSRegression(n_components=min(comp, n_feat))),
        ])
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svd", TruncatedSVD(n_components=comp, random_state=random_state)),
    ])


class MultiViewStacking(BaseEstimator, ClassifierMixin):
    """
    Two-Tier Multi-View Stacked Generalization Engine.
    """

    def __init__(
        self,
        tier1_estimators: dict | None = None,
        meta_learner: BaseEstimator | None = None,
        n_folds: int | None = None,
        inference_mode: str | None = None,
        test_inference_mode: str | None = None,
        meta_representation_mode: str | None = None,
        intermediate_projection_type: str | None = None,
        intermediate_dim_per_view: int | None = None,
        append_raw_features: bool = False,
        drop_view3: bool | None = None,
        nested_tuning: bool = False,
        enable_temperature_scaling: bool = False,
        random_state: int | None = None,
    ):
        cfg = load_model_config()
        t2_cfg = cfg["tier2_meta_learner"]
        self.tier1_estimators = tier1_estimators
        self.meta_learner = meta_learner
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
        self.nested_tuning = bool(nested_tuning)
        self.enable_temperature_scaling = bool(enable_temperature_scaling)
        self.random_state = int(random_state if random_state is not None else cfg["reproducibility"]["global_seed"])

    @staticmethod
    def _align_proba(proba: np.ndarray, model_classes: np.ndarray, n_classes: int) -> np.ndarray:
        if len(model_classes) == n_classes:
            return proba
        aligned = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
        for j, c_idx in enumerate(model_classes):
            aligned[:, int(c_idx)] = proba[:, j]
        return aligned

    def fit(self, view_data: dict, y: np.ndarray):
        cfg = load_model_config()
        t2_cfg = cfg["tier2_meta_learner"]

        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_
        K = len(self.classes_)
        N = len(y_encoded)

        # Resolve active views cleanly (supporting drop_view3=True circularity control)
        active_view_data = {
            k: v for k, v in view_data.items() if not (self.drop_view3 and k == "view3_bsf")
        }

        self.nested_selection_matrix_ = None
        if self.tier1_estimators is None:
            if self.nested_tuning:
                base_est, sel_mat = select_tier1_infold(
                    active_view_data,
                    y_encoded,
                    random_state=self.random_state,
                )
                self.tier1_estimators_ = base_est
                self.nested_selection_matrix_ = sel_mat
            else:
                self.tier1_estimators_ = make_tier1_estimators(
                    random_state=self.random_state,
                    drop_view3=self.drop_view3,
                )
        else:
            self.tier1_estimators_ = {
                k: clone(v)
                for k, v in self.tier1_estimators.items()
                if k in active_view_data
            }

        self.view_names_ = sorted(list(self.tier1_estimators_.keys()))

        # Meta-learner setup synced to model_config.yaml (400 trees canonical default)
        if self.meta_learner is None and not self.nested_tuning:
            self.meta_learner_ = HistGradientBoostingClassifier(
                learning_rate=float(t2_cfg["learning_rate"]),
                max_iter=int(t2_cfg["max_iter"]),
                max_depth=int(t2_cfg["max_depth"]) if t2_cfg["max_depth"] is not None else None,
                l2_regularization=float(t2_cfg["l2_regularization"]),
                random_state=self.random_state,
            )
        elif self.meta_learner is not None:
            self.meta_learner_ = clone(self.meta_learner)

        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        self.cv_splits_ = list(skf.split(np.zeros(N), y_encoded))

        self.fold_models_ = {v: [] for v in self.view_names_}
        self.refit_models_ = {}
        self.fold_projectors_ = {v: [] for v in self.view_names_}
        self.refit_projectors_ = {}
        self.fit_call_records_ = {v: [] for v in self.view_names_}

        oof_probs = {v: np.zeros((N, K), dtype=np.float64) for v in self.view_names_}
        use_hybrid = self.meta_representation_mode == "hybrid"
        oof_inter = {}
        if use_hybrid:
            Y_onehot = np.eye(K, dtype=np.float64)[y_encoded]
            for v in self.view_names_:
                proto_proj = _make_intermediate_projector(
                    v,
                    active_view_data[v],
                    K,
                    proj_type=self.intermediate_projection_type,
                    target_dim=self.intermediate_dim_per_view,
                    random_state=self.random_state,
                )
                # Inspect exact component dim
                last_step = proto_proj.steps[-1][1]
                d_out = int(getattr(last_step, "n_components"))
                oof_inter[v] = np.zeros((N, d_out), dtype=np.float64)

        # Step 1: Strictly in-fold Tier-1 (+ optional intermediate SVD/PLS) training
        for fold_idx, (train_idx, val_idx) in enumerate(self.cv_splits_):
            y_fold_tr = y_encoded[train_idx]
            for v in self.view_names_:
                X_v = active_view_data[v]
                if isinstance(X_v, list):
                    X_tr_fold = [X_v[i] for i in train_idx]
                    X_val_fold = [X_v[i] for i in val_idx]
                else:
                    X_tr_fold = X_v[train_idx]
                    X_val_fold = X_v[val_idx]

                model = clone(self.tier1_estimators_[v])
                model.fit(X_tr_fold, y_fold_tr)
                self.fold_models_[v].append(model)
                self.fit_call_records_[v].append({
                    "fold": fold_idx,
                    "n_train": len(train_idx),
                    "n_val": len(val_idx),
                })

                val_proba = model.predict_proba(X_val_fold)
                oof_probs[v][val_idx] = self._align_proba(val_proba, model.classes_, K)

                if use_hybrid:
                    proj = _make_intermediate_projector(
                        v,
                        X_v,
                        K,
                        proj_type=self.intermediate_projection_type,
                        target_dim=self.intermediate_dim_per_view,
                        random_state=self.random_state,
                    )
                    if self.intermediate_projection_type == "pls":
                        proj.fit(X_tr_fold, Y_onehot[train_idx])
                    else:
                        proj.fit(X_tr_fold)
                    Z_val_inter = proj.transform(X_val_fold)
                    if isinstance(Z_val_inter, tuple):
                        Z_val_inter = Z_val_inter[0]
                    oof_inter[v][val_idx] = Z_val_inter
                    self.fold_projectors_[v].append(proj)

        # Step 2: Full-training refit models (+ intermediate projectors if hybrid)
        for v in self.view_names_:
            refit_model = clone(self.tier1_estimators_[v])
            refit_model.fit(active_view_data[v], y_encoded)
            self.refit_models_[v] = refit_model

            if use_hybrid:
                refit_proj = _make_intermediate_projector(
                    v,
                    active_view_data[v],
                    K,
                    proj_type=self.intermediate_projection_type,
                    target_dim=self.intermediate_dim_per_view,
                    random_state=self.random_state,
                )
                if self.intermediate_projection_type == "pls":
                    refit_proj.fit(active_view_data[v], Y_onehot)
                else:
                    refit_proj.fit(active_view_data[v])
                self.refit_projectors_[v] = refit_proj

        # Step 3: Assemble OOF meta-feature matrix Z (or Z_hybrid)
        meta_blocks = [oof_probs[v] for v in self.view_names_]
        if use_hybrid:
            meta_blocks.extend([oof_inter[v] for v in self.view_names_])
        if self.append_raw_features:
            for v in self.view_names_:
                if v != "view1_tfidf":
                    meta_blocks.append(active_view_data[v])

        self.oof_meta_features_ = np.hstack(meta_blocks)

        # Nested Tier-2 hyperparameter tuning strictly inside OOF training folds if requested
        self.tier2_tuning_trace_ = None
        if self.meta_learner is None and self.nested_tuning:
            self.meta_learner_, self.tier2_tuning_trace_ = select_tier2_meta_infold(
                self.oof_meta_features_,
                y_encoded,
                random_state=self.random_state,
            )

        # Out-of-fold Temperature Scaling strictly before final fit
        self.temperature_ = 1.0
        self.oof_calibrated_probs_ = None
        if self.enable_temperature_scaling:
            T_opt, _, scaled_oof = fit_meta_oof_temperature(
                self.meta_learner_,
                self.oof_meta_features_,
                y_encoded,
                n_folds=self.n_folds,
                random_state=self.random_state,
            )
            self.temperature_ = T_opt
            self.oof_calibrated_probs_ = scaled_oof

        self.meta_learner_.fit(self.oof_meta_features_, y_encoded)
        return self

    def _assemble_test_meta_refit(self, view_data: dict) -> np.ndarray:
        K = len(self.classes_)
        meta_blocks = []
        for v in self.view_names_:
            model = self.refit_models_[v]
            proba = model.predict_proba(view_data[v])
            meta_blocks.append(self._align_proba(proba, model.classes_, K))
        if self.meta_representation_mode == "hybrid":
            for v in self.view_names_:
                z_inter = self.refit_projectors_[v].transform(view_data[v])
                if isinstance(z_inter, tuple):
                    z_inter = z_inter[0]
                meta_blocks.append(z_inter)
        if self.append_raw_features:
            for v in self.view_names_:
                if v != "view1_tfidf":
                    meta_blocks.append(view_data[v])
        return np.hstack(meta_blocks)

    def _assemble_test_meta_fold_avg(self, view_data: dict) -> np.ndarray:
        """Return averaged simplex (if pure simplex) or per-fold meta matrices."""
        K = len(self.classes_)
        meta_blocks = []
        for v in self.view_names_:
            fold_probas = []
            for model in self.fold_models_[v]:
                proba = model.predict_proba(view_data[v])
                fold_probas.append(self._align_proba(proba, model.classes_, K))
            meta_blocks.append(np.mean(fold_probas, axis=0))
        if self.meta_representation_mode == "hybrid":
            # Compute fold-specific projections and average or pair per fold downstream
            for v in self.view_names_:
                fold_proj = []
                for proj in self.fold_projectors_[v]:
                    z = proj.transform(view_data[v])
                    if isinstance(z, tuple):
                        z = z[0]
                    fold_proj.append(z)
                meta_blocks.append(np.mean(fold_proj, axis=0))
        if self.append_raw_features:
            for v in self.view_names_:
                if v != "view1_tfidf":
                    meta_blocks.append(view_data[v])
        return np.hstack(meta_blocks)

    def _get_tier1_test_meta_features(self, view_data: dict) -> np.ndarray:
        if self.inference_mode == "refit":
            return self._assemble_test_meta_refit(view_data)
        if self.inference_mode == "fold_average":
            return self._assemble_test_meta_fold_avg(view_data)
        raise ValueError(f"Unknown inference_mode: {self.inference_mode}")

    def predict_logits(self, view_data: dict) -> np.ndarray:
        """Predict raw log-probability logits before optional temperature scaling."""
        if self.inference_mode == "fold_average" and self.meta_representation_mode == "hybrid":
            K = len(self.classes_)
            fold_probs = []
            for f_idx in range(self.n_folds):
                blocks = []
                for v in self.view_names_:
                    p = self.fold_models_[v][f_idx].predict_proba(view_data[v])
                    blocks.append(self._align_proba(p, self.fold_models_[v][f_idx].classes_, K))
                for v in self.view_names_:
                    z = self.fold_projectors_[v][f_idx].transform(view_data[v])
                    if isinstance(z, tuple):
                        z = z[0]
                    blocks.append(z)
                if self.append_raw_features:
                    for v in self.view_names_:
                        if v != "view1_tfidf":
                            blocks.append(view_data[v])
                fold_probs.append(self.meta_learner_.predict_proba(np.hstack(blocks)))
            raw_probs = np.mean(fold_probs, axis=0)
            return probs_to_logits(raw_probs)

        X_meta = self._get_tier1_test_meta_features(view_data)
        raw_probs = self.meta_learner_.predict_proba(X_meta)
        return probs_to_logits(raw_probs)

    def predict_proba(self, view_data: dict) -> np.ndarray:
        """Compute posterior class probabilities (applying fitted OOF temperature if enabled)."""
        if self.enable_temperature_scaling and self.temperature_ != 1.0:
            logits = self.predict_logits(view_data)
            return apply_temperature_scaling(logits, self.temperature_)
        X_meta = self._get_tier1_test_meta_features(view_data)
        if self.inference_mode == "fold_average" and self.meta_representation_mode == "hybrid":
            logits = self.predict_logits(view_data)
            return apply_temperature_scaling(logits, 1.0)
        return self.meta_learner_.predict_proba(X_meta)

    def predict(self, view_data: dict) -> np.ndarray:
        """Predict class labels with maximum posterior probability."""
        probas = self.predict_proba(view_data)
        max_idx = np.argmax(probas, axis=1)
        return self.label_encoder_.inverse_transform(max_idx)
