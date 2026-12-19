"""
View 1: Sublinear Oligonucleotide Spectrum (TF-IDF char n-grams, 35,000D).
"""
from __future__ import annotations
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from ..canonicalization import canonicalize_rna
from ..config import load_model_config


def make_tfidf_vectorizer(
    max_features: int | None = None,
    ngram_range: tuple[int, int] | None = None,
    sublinear_tf: bool | None = None,
    norm: str | None = None,
) -> TfidfVectorizer:
    """Construct TF-IDF vectorizer locked to config/model_config.yaml defaults."""
    v1_cfg = load_model_config()["features"]["view1_tfidf"]
    return TfidfVectorizer(
        analyzer=v1_cfg.get("analyzer", "char"),
        ngram_range=ngram_range or (int(v1_cfg["ngram_min"]), int(v1_cfg["ngram_max"])),
        max_features=max_features if max_features is not None else int(v1_cfg["dim"]),
        sublinear_tf=sublinear_tf if sublinear_tf is not None else bool(v1_cfg["sublinear_tf"]),
        norm=norm if norm is not None else v1_cfg.get("norm", "l2"),
    )


def make_tfidf_pipeline(
    max_features: int | None = None,
    ngram_range: tuple[int, int] | None = None,
    C: float | None = None,
    max_iter: int | None = None,
    class_weight: str | None = None,
    random_state: int = 42,
) -> Pipeline:
    """
    Construct in-fold (strictly out-of-fold) TF-IDF + Logistic Regression pipeline.
    Vocabulary selection and IDF weights are strictly fitted inside training folds.
    """
    cfg = load_model_config()
    t1_cfg = cfg["tier1_estimators"]["view1_tfidf"]
    vec = make_tfidf_vectorizer(max_features=max_features, ngram_range=ngram_range)
    clf = LogisticRegression(
        C=C if C is not None else float(t1_cfg["C"]),
        max_iter=max_iter if max_iter is not None else int(t1_cfg["max_iter"]),
        solver=t1_cfg.get("solver", "lbfgs"),
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=1,
    )
    return Pipeline([("tfidf", vec), ("lr", clf)])


def build_tfidf_features(
    train_seqs: list[str],
    test_seqs: list[str],
    max_features: int | None = None,
    ngram_range: tuple[int, int] | None = None,
):
    """
    Fit TF-IDF on training sequences and transform both training and test sets.
    Returns (X_train_sparse, X_test_sparse, vectorizer).
    """
    train_clean = [canonicalize_rna(s) for s in train_seqs]
    test_clean = [canonicalize_rna(s) for s in test_seqs]
    vec = make_tfidf_vectorizer(max_features=max_features, ngram_range=ngram_range)
    X_tr = vec.fit_transform(train_clean)
    X_te = vec.transform(test_clean)
    return X_tr, X_te, vec
