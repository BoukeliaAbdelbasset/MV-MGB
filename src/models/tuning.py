"""
Strict Zero-Leakage Nested Cross-Validation Selector for Tier-1 Learners & Tier-2 Meta-Learner.
Ensures Table 6 / Table 7 learner selection and hyperparameters are fit strictly inside
training/validation folds without ever touching the held-out test set.
"""
from __future__ import annotations
import numpy as np
from sklearn.base import clone, BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ..config import load_model_config
from ..views.view1_tfidf import make_tfidf_vectorizer


def build_candidate_learners_for_view(
    view_name: str,
    random_state: int = 42,
    class_weight: str | None = None,
) -> dict[str, BaseEstimator]:
    """Instantiate candidate Tier-1 learner pipelines for nested in-fold evaluation."""
    if view_name == "view1_tfidf":
        return {
            "LogisticRegression": Pipeline([
                ("tfidf", make_tfidf_vectorizer()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight=class_weight, random_state=random_state, n_jobs=1)),
            ]),
            "LinearSVC_Calibrated": Pipeline([
                ("tfidf", make_tfidf_vectorizer()),
                ("clf", CalibratedClassifierCV(
                    LinearSVC(C=1.0, class_weight=class_weight, random_state=random_state),
                    cv=3,
                    method="sigmoid",
                )),
            ]),
            "HistGBDT_DenseSVD": None,  # Handled only on dense views unless truncated SVD requested
        }

    # Dense views (view2_nv, view3_bsf, view4_bsp)
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight=class_weight, random_state=random_state, n_jobs=1)),
        ]),
        "HistGradientBoostingClassifier": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight=class_weight, random_state=random_state)),
        ]),
        "RandomForestClassifier": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_features="sqrt", class_weight=class_weight, random_state=random_state, n_jobs=1)),
        ]),
        "MLPClassifier": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=random_state)),
        ]),
    }


def select_tier1_infold(
    view_data: dict[str, list | np.ndarray],
    y_encoded: np.ndarray,
    n_inner_folds: int | None = None,
    random_state: int = 42,
    class_weight: str | None = None,
) -> tuple[dict[str, BaseEstimator], dict[str, dict[str, dict[str, float]]]]:
    """
    Evaluate all candidate Tier-1 learners per view strictly inside training folds (inner CV).
    Returns:
      - selected_estimators: dict[view_name, best_unfitted_pipeline_clone]
      - selection_matrix: dict[view_name][learner_name] = {'oof_accuracy', 'oof_macro_f1', 'oof_nll'}
    """
    cfg = load_model_config()
    if n_inner_folds is None:
        n_inner_folds = int(cfg["nested_tuning"]["inner_cv_folds"])

    K = int(np.max(y_encoded) + 1)
    skf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=random_state)
    inner_splits = list(skf.split(np.zeros(len(y_encoded)), y_encoded))

    selected_estimators: dict[str, BaseEstimator] = {}
    selection_matrix: dict[str, dict[str, dict[str, float]]] = {}

    for vname, X_v in view_data.items():
        candidates = build_candidate_learners_for_view(vname, random_state=random_state, class_weight=class_weight)
        selection_matrix[vname] = {}
        best_score = -1.0
        best_model = None

        for cname, proto in candidates.items():
            if proto is None:
                continue
            oof_p = np.zeros((len(y_encoded), K), dtype=np.float64)
            for tr_idx, val_idx in inner_splits:
                X_tr = [X_v[i] for i in tr_idx] if isinstance(X_v, list) else X_v[tr_idx]
                X_va = [X_v[i] for i in val_idx] if isinstance(X_v, list) else X_v[val_idx]
                m = clone(proto)
                m.fit(X_tr, y_encoded[tr_idx])
                p = m.predict_proba(X_va)
                if len(m.classes_) == K:
                    oof_p[val_idx] = p
                else:
                    for j, cls in enumerate(m.classes_):
                        oof_p[val_idx, int(cls)] = p[:, j]

            oof_p = oof_p / np.maximum(oof_p.sum(axis=1, keepdims=True), 1e-12)
            preds = np.argmax(oof_p, axis=1)
            acc = float(accuracy_score(y_encoded, preds))
            mf1 = float(f1_score(y_encoded, preds, average="macro", zero_division=0))
            nll = float(log_loss(y_encoded, np.clip(oof_p, 1e-12, 1.0), labels=list(range(K))))
            selection_matrix[vname][cname] = {
                "oof_accuracy": acc,
                "oof_macro_f1": mf1,
                "oof_nll": nll,
            }
            if acc > best_score:
                best_score = acc
                best_model = clone(proto)

        assert best_model is not None, f"No valid candidate learner found for view {vname}"
        selected_estimators[vname] = best_model

    return selected_estimators, selection_matrix


def select_tier2_meta_infold(
    oof_meta_X: np.ndarray,
    y_encoded: np.ndarray,
    n_inner_folds: int | None = None,
    random_state: int = 42,
) -> tuple[HistGradientBoostingClassifier, list[dict]]:
    """
    Tune Tier-2 HistGradientBoostingClassifier hyperparameters strictly on inner OOF validation folds.
    """
    cfg = load_model_config()
    nt_cfg = cfg["nested_tuning"]
    t2_cfg = cfg["tier2_meta_learner"]
    if n_inner_folds is None:
        n_inner_folds = int(nt_cfg["inner_cv_folds"])

    K = int(np.max(y_encoded) + 1)
    skf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=random_state)
    inner_splits = list(skf.split(oof_meta_X, y_encoded))

    max_iters = [int(x) for x in nt_cfg.get("tier2_max_iter_grid", [int(t2_cfg["max_iter"])])]
    lrs = [float(x) for x in nt_cfg.get("tier2_learning_rate_grid", [float(t2_cfg["learning_rate"])])]
    depths = [None if d is None else int(d) for d in nt_cfg.get("tier2_max_depth_grid", [int(t2_cfg["max_depth"])])]
    l2_reg = float(t2_cfg["l2_regularization"])

    trace = []
    best_nll = float("inf")
    best_params = None

    for mi in max_iters:
        for lr in lrs:
            for md in depths:
                oof_p = np.zeros((len(y_encoded), K), dtype=np.float64)
                for tr_idx, val_idx in inner_splits:
                    clf = HistGradientBoostingClassifier(
                        max_iter=mi,
                        learning_rate=lr,
                        max_depth=md,
                        l2_regularization=l2_reg,
                        random_state=random_state,
                    )
                    clf.fit(oof_meta_X[tr_idx], y_encoded[tr_idx])
                    p = clf.predict_proba(oof_meta_X[val_idx])
                    if len(clf.classes_) == K:
                        oof_p[val_idx] = p
                    else:
                        for j, cls in enumerate(clf.classes_):
                            oof_p[val_idx, int(cls)] = p[:, j]
                oof_p = oof_p / np.maximum(oof_p.sum(axis=1, keepdims=True), 1e-12)
                preds = np.argmax(oof_p, axis=1)
                acc = float(accuracy_score(y_encoded, preds))
                nll = float(log_loss(y_encoded, np.clip(oof_p, 1e-12, 1.0), labels=list(range(K))))
                trace.append({
                    "max_iter": mi,
                    "learning_rate": lr,
                    "max_depth": md,
                    "oof_accuracy": acc,
                    "oof_nll": nll,
                })
                if nll < best_nll:
                    best_nll = nll
                    best_params = (mi, lr, md)

    best_clf = HistGradientBoostingClassifier(
        max_iter=best_params[0],
        learning_rate=best_params[1],
        max_depth=best_params[2],
        l2_regularization=l2_reg,
        random_state=random_state,
    )
    return best_clf, trace
