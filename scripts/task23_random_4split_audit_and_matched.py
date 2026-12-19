#!/usr/bin/env python3
"""
Task 2.3 — Audit & Strictly Matched Random 4-Split Control (R2 #3).
1. Audits the exact architectural/code differences between:
   - d1_arch_partB_rand.json (random_subset_stacking, 87.93%)
   - postreview_calib_m4_v4.json["m4_hetero_ensembling_controls"]["random_4way_hetero_stack"] (93.75%)
2. Runs a strictly matched Random 4-Split Stack control across 10 seeds [42..51]
   where the ONLY change from semantic MV-MGB is random feature grouping vs semantic view grouping:
   - Partitioning: 4 random stratified shards of the full 35,103D feature matrix (TF-IDF + 103D physical)
   - Tier-1 learners: EXACT same 4 learners as semantic MV-MGB:
       shard_1 -> LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')
       shard_2 -> StandardScaler + TruncatedSVD(128) + HistGradientBoostingClassifier(max_iter=200, lr=0.1)
       shard_3 -> StandardScaler + RandomForestClassifier(n_estimators=200, max_features='sqrt')
       shard_4 -> StandardScaler + TruncatedSVD(128) + MLPClassifier((128,64), max_iter=300, early_stopping=True)
   - Tier-2 meta-learner: EXACT same HistGradientBoostingClassifier(lr=0.05, max_iter=400, max_depth=6, l2=0.1)
   - Also tests a size-matched control (shard_1=35000? no, that's View 1; so we use BOTH equal-4-way random split
     AND a shard-size-matched control keeping |V1|=35000, |V2|=21, |V3|=22, |V4|=60 randomly permuted across the 35,103D features!)
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

WORKSPACE = Path(__file__).resolve().parents[3]
SRC_ROOT = WORKSPACE / "RevisedVersion" / "MV-MGB"
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "scripts" / "phase2"))

from common import (
    BENCHMARK_SEEDS, RAW_DIR, aggregate_seed_metrics, compute_classification_metrics,
    encode_dense_views_cached, load_split_by_name,
)
from src.models.stacking import MultiViewStacking
from src.views.view1_tfidf import make_tfidf_vectorizer

OUT_DIR = WORKSPACE / "FinalRevision_Ready" / "github_repo" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class SparseSlicePipeline:
    """Slice sparse CSR columns, optionally apply SVD, then fit dense/sparse classifier."""
    def __init__(self, base_clf, col_idx: np.ndarray, use_svd: int | None = None, scale_dense: bool = False, random_state: int = 42):
        self.base_clf = base_clf
        self.col_idx = np.asarray(col_idx)
        self.use_svd = use_svd
        self.scale_dense = scale_dense
        self.random_state = random_state

    def get_params(self, deep=True):
        return {
            "base_clf": self.base_clf,
            "col_idx": self.col_idx,
            "use_svd": self.use_svd,
            "scale_dense": self.scale_dense,
            "random_state": self.random_state,
        }

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        from sklearn.base import clone
        Xs = X[:, self.col_idx]
        if self.use_svd is not None and Xs.shape[1] > self.use_svd:
            self.svd_ = TruncatedSVD(n_components=self.use_svd, random_state=self.random_state)
            Xd = self.svd_.fit_transform(Xs)
        else:
            self.svd_ = None
            Xd = Xs.toarray() if (self.scale_dense and hasattr(Xs, "toarray")) else Xs
        if self.scale_dense:
            self.scaler_ = StandardScaler(with_mean=True)
            Xd = self.scaler_.fit_transform(Xd.toarray() if hasattr(Xd, "toarray") else Xd)
        else:
            self.scaler_ = None
        self.clf_ = clone(self.base_clf)
        self.clf_.fit(Xd, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, X):
        Xs = X[:, self.col_idx]
        if self.svd_ is not None:
            Xd = self.svd_.transform(Xs)
        else:
            Xd = Xs.toarray() if (self.scale_dense and hasattr(Xs, "toarray")) else Xs
        if self.scaler_ is not None:
            Xd = self.scaler_.transform(Xd.toarray() if hasattr(Xd, "toarray") else Xd)
        return self.clf_.predict_proba(Xd)

    def predict(self, X):
        idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[idx]


def main():
    t0 = time.perf_counter()
    # 1. Forensic architectural audit comparing 87.93% vs 93.75%
    part_b = json.loads((RAW_DIR / "d1_arch_partB_rand.json").read_text())
    m4 = json.loads((RAW_DIR / "postreview_calib_m4_v4.json").read_text())["m4_hetero_ensembling_controls"]
    r_het = m4["random_4way_hetero_stack"]

    audit = {
        "gap_pp_mean": round((r_het["accuracy_mean"] - part_b["accuracy_mean"]) * 100.0, 4),
        "gap_pp_seed42": round((r_het["seed42"]["accuracy"] - part_b["seed42"]["accuracy"]) * 100.0, 4),
        "random_subset_stacking_87_93": {
            "source_file": "scripts/phase2/run_ablations_confounders_stats.py",
            "artifact": "artifacts/raw/d1_arch_partB_rand.json",
            "accuracy_mean": part_b["accuracy_mean"],
            "accuracy_std": part_b["accuracy_std"],
            "seed42_accuracy": part_b["seed42"]["accuracy"],
            "feature_partitioning": "Per-seed random permutation of 35,000 TF-IDF cols split into 4 (~8,750 each) + per-seed random permutation of 103 physical cols split into 4 (~25-26 each, separately StandardScaled).",
            "tier1_base_learners": "HOMOGENEOUS: 4x LogisticRegression(C=1.0, max_iter=500, tol=1e-3, n_jobs=1)",
            "tier2_meta_learner": "Default MultiViewStacking HistGradientBoostingClassifier(lr=0.05, max_iter=400, max_depth=6, l2=0.1)",
            "cv_protocol": "5-fold StratifiedKFold OOF, inference_mode='refit', 10 seeds [42..51]",
            "tuning_settings": "None (fixed defaults)",
            "key_reason_for_lower_score": "Homogeneous linear LR learners on 1/4 TF-IDF shards discard non-linear tree/MLP diversity AND dilute TF-IDF vocabulary capacity across 4 weak linear models instead of matching MV-MGB's heterogeneous Tier-1 learners.",
        },
        "m4_random_4way_hetero_stack_93_75": {
            "source_file": "scripts/phase2/run_forensic_cpu_controls.py",
            "artifact": "artifacts/raw/postreview_calib_m4_v4.json",
            "accuracy_mean": r_het["accuracy_mean"],
            "accuracy_std": r_het["accuracy_std"],
            "seed42_accuracy": r_het["seed42"]["accuracy"],
            "feature_partitioning": "Fixed seed=42 random permutation of concatenated 35,103D matrix (TF-IDF float32 + StandardScaled 103D physical) split into 4 equal shards (~8,776 cols each).",
            "tier1_base_learners": "HETEROGENEOUS (matching MV-MGB learner families): l1=LR(C=1.0, max_iter=1000), l2=SVD(128)+HistGBDT(max_iter=200, lr=0.1), l3=RF(n_estimators=200, max_features='sqrt'), l4=SVD(128)+MLP((128,64), max_iter=300, early_stopping=True)",
            "tier2_meta_learner": "Default MultiViewStacking HistGradientBoostingClassifier(lr=0.05, max_iter=400, max_depth=6, l2=0.1)",
            "cv_protocol": "5-fold StratifiedKFold OOF, inference_mode='refit', 10 seeds [42..51]",
            "tuning_settings": "None (fixed canonical MV-MGB hyperparameters)",
            "note_on_shard_permutation": "Used fixed seed=42 permutation across all 10 model seeds, so std (0.27%) reflects learner stochasticity rather than shard variance.",
        },
    }
    (OUT_DIR / "random_4split_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"[Audit] Gap = {audit['gap_pp_mean']:.2f} pp (mean) | {audit['gap_pp_seed42']:.2f} pp (seed 42)")

    # 2. Strictly matched Random 4-Split controls (10 seeds [42..51])
    #    (a) Equal-size random 4-way split with per-seed permutation + EXACT MV-MGB Tier-1/Tier-2 learners
    #    (b) Cardinality-matched random 4-way split (|s1|=35000, |s2|=21, |s3|=22, |s4|=60) with per-seed permutation + EXACT MV-MGB learners
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    v2_tr, v3_tr, v4_tr = feats["tr"]
    v2_te, v3_te, v4_te = feats["te"]

    vec = make_tfidf_vectorizer()
    X1_tr = vec.fit_transform(seq_tr).astype(np.float32)
    X1_te = vec.transform(seq_te).astype(np.float32)
    sc_ph = StandardScaler().fit(np.hstack([v2_tr, v3_tr, v4_tr]))
    X_ph_tr = csr_matrix(sc_ph.transform(np.hstack([v2_tr, v3_tr, v4_tr])).astype(np.float32))
    X_ph_te = csr_matrix(sc_ph.transform(np.hstack([v2_te, v3_te, v4_te])).astype(np.float32))
    X_uni_tr = hstack([X1_tr, X_ph_tr], format="csr")
    X_uni_te = hstack([X1_te, X_ph_te], format="csr")
    n_tot = X_uni_tr.shape[1]

    def _run_matched(mode: str):
        seed_res = []
        for seed in BENCHMARK_SEEDS:
            rng = np.random.RandomState(seed)
            perm = rng.permutation(n_tot)
            if mode == "equal_4way_per_seed_perm":
                s1, s2, s3, s4 = np.array_split(perm, 4)
            elif mode == "cardinality_matched_35000_21_22_60":
                s1 = perm[:35000]
                s2 = perm[35000:35021]
                s3 = perm[35021:35043]
                s4 = perm[35043:35103]
            else:
                raise ValueError(mode)

            use_svd_s2 = 128 if len(s2) > 128 else None
            use_svd_s4 = 128 if len(s4) > 128 else None
            est_map = {
                "s1": SparseSlicePipeline(LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=seed), s1, use_svd=None, scale_dense=False, random_state=seed),
                "s2": SparseSlicePipeline(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed), s2, use_svd=use_svd_s2, scale_dense=(use_svd_s2 is None), random_state=seed),
                "s3": SparseSlicePipeline(RandomForestClassifier(n_estimators=200, max_features="sqrt", n_jobs=16, random_state=seed), s3, use_svd=None, scale_dense=False, random_state=seed),
                "s4": SparseSlicePipeline(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=seed), s4, use_svd=use_svd_s4, scale_dense=True, random_state=seed),
            }
            tr_d = {k: X_uni_tr for k in est_map}
            te_d = {k: X_uni_te for k in est_map}
            st = MultiViewStacking(tier1_estimators=est_map, inference_mode="refit", random_state=seed)
            st.fit(tr_d, y_tr)
            probs = st.predict_proba(te_d)
            preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
            m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
            m["seed"] = seed
            seed_res.append(m)
            print(f"  [{mode}] seed={seed}: acc={m['accuracy']:.4f}, mf1={m['macro_f1']:.4f}")
        return aggregate_seed_metrics(seed_res) | {"n_total_features": int(n_tot), "mode": mode}

    res_eq = _run_matched("equal_4way_per_seed_perm")
    res_cm = _run_matched("cardinality_matched_35000_21_22_60")

    mv_sum = json.loads((RAW_DIR / "dataset1_mvmgb_summary.json").read_text())["mv_mgb_refit"]
    out = {
        "semantic_mv_mgb_refit_reference": {
            "accuracy_mean": mv_sum["accuracy_mean"],
            "accuracy_std": mv_sum["accuracy_std"],
            "seed42_accuracy": mv_sum["seed42"]["accuracy"],
        },
        "equal_4way_per_seed_perm_hetero": res_eq,
        "cardinality_matched_35000_21_22_60_hetero": res_cm,
        "delta_semantic_minus_equal_4way_pp": round((mv_sum["accuracy_mean"] - res_eq["accuracy_mean"]) * 100.0, 4),
        "delta_semantic_minus_cardinality_matched_pp": round((mv_sum["accuracy_mean"] - res_cm["accuracy_mean"]) * 100.0, 4),
        "prior_random_subset_homog_lr_acc": part_b["accuracy_mean"],
        "prior_random_4way_fixed_perm_hetero_acc": r_het["accuracy_mean"],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "matched_random_4split_control.json").write_text(json.dumps(out, indent=2))
    print(f"[Task 2.3 DONE] equal_4way={res_eq['accuracy_mean']*100:.2f}±{res_eq['accuracy_std']*100:.2f}%, "
          f"card_matched={res_cm['accuracy_mean']*100:.2f}±{res_cm['accuracy_std']*100:.2f}%, "
          f"semantic={mv_sum['accuracy_mean']*100:.2f}±{mv_sum['accuracy_std']*100:.2f}%")


if __name__ == "__main__":
    main()

