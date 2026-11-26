#!/usr/bin/env python3
"""
Phase 2: MV-MGB (10 seeds, both Refit & Fold-Average) & Classical/Tabular Baselines + Rfam41/177 + Cluster/Clan Splits.
Zero hardcoded metrics; saves per-sample predictions & logits under artifacts/raw/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import (  # noqa: E402
    RAW_DIR,
    aggregate_seed_metrics,
    compute_classification_metrics,
    encode_dense_views_cached,
    ensure_dirs,
    load_split_by_name,
)
from src.config import BENCHMARK_SEEDS, FEATURE_DIMS, load_model_config  # noqa: E402
from src.models.calibration import probs_to_logits  # noqa: E402
from src.models.stacking import MultiViewStacking  # noqa: E402
from src.views.view1_tfidf import make_tfidf_vectorizer  # noqa: E402


def _save_preds(path_stem: Path, y_true: np.ndarray, classes: list[str], probs: np.ndarray, extra: dict | None = None):
    pred_idx = np.argmax(probs, axis=1)
    y_pred = np.asarray([classes[i] for i in pred_idx])
    save = {
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs.astype(np.float32),
        "classes": np.asarray(classes),
    }
    if extra:
        save.update(extra)
    np.savez_compressed(path_stem.with_suffix(".npz"), **save)


def run_mvmgb_10seed_dataset(split_name: str, run_nested_table7: bool = False):
    print(f"\n=== Running 10-seed MV-MGB (Refit & Fold-Average) on {split_name} ===")
    sp = load_split_by_name(split_name)
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))

    feats = encode_dense_views_cached(split_name, seq_tr, seq_te)
    v2_tr, v3_tr, v4_tr = feats["tr"]
    v2_te, v3_te, v4_te = feats["te"]

    tr_views = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": v4_tr}
    te_views = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": v4_te}

    refit_seeds = []
    foldavg_seeds = []
    nested_table7 = None
    tier2_trace = None
    nested_test_metrics = None

    if run_nested_table7:
        t7_cache = RAW_DIR / "d1_table7_nested_audit.json"
        if t7_cache.exists():
            t7_d = json.loads(t7_cache.read_text())
            nested_table7 = t7_d["table7_nested_oof_selection"]
            tier2_trace = t7_d["tier2_nested_tuning_trace"]
            nested_test_metrics = t7_d["nested_selected_test_metrics"]
        else:
            print("  [Table 7 & Nested Tier-2 Audit] Running strict inner-CV learner/hyperparameter audit on train fold...")
            st_nested = MultiViewStacking(
                inference_mode="refit",
                meta_representation_mode="simplex",
                nested_tuning=True,
                enable_temperature_scaling=False,
                random_state=42,
            )
            st_nested.fit(tr_views, y_tr)
            nested_table7 = st_nested.nested_selection_matrix_
            tier2_trace = st_nested.tier2_tuning_trace_
            nested_preds = st_nested.predict(te_views)
            nested_test_metrics = compute_classification_metrics(y_te, nested_preds, classes=classes, with_ci=False)
            t7_cache.write_text(json.dumps({
                "table7_nested_oof_selection": nested_table7,
                "tier2_nested_tuning_trace": tier2_trace,
                "nested_selected_test_metrics": nested_test_metrics,
                "nested_winners": {k: type(v.steps[-1][1]).__name__ for k, v in st_nested.tier1_estimators_.items()},
                "nested_meta_max_iter": int(st_nested.meta_learner_.max_iter),
            }, indent=2))
            print(f"  [Nested Winner Test] acc={nested_test_metrics['accuracy']:.4f}, winners={ {k: type(v.steps[-1][1]).__name__ for k, v in st_nested.tier1_estimators_.items()} }, meta_trees={st_nested.meta_learner_.max_iter}")

    for seed in BENCHMARK_SEEDS:
        t0 = time.perf_counter()
        stacker = MultiViewStacking(
            inference_mode="refit",
            meta_representation_mode="simplex",
            nested_tuning=False,
            enable_temperature_scaling=(seed == 42),
            random_state=seed,
        )
        stacker.fit(tr_views, y_tr)

        # Predict in Refit mode
        stacker.inference_mode = "refit"
        # Save uncalibrated raw probabilities & temperature
        stacker.enable_temperature_scaling = False
        probs_refit_raw = stacker.predict_proba(te_views)
        logits_refit = stacker.predict_logits(te_views)

        # Re-enable if seed==42 so we also save OOF logits and fitted T
        if seed == 42:
            # Also save OOF raw probabilities of meta_learner via 5-fold CV on oof_meta_features_
            le = stacker.label_encoder_
            y_enc = le.transform(y_tr)
            K = len(classes)
            oof_meta_probs = np.zeros((len(y_enc), K), dtype=np.float64)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            from sklearn.base import clone
            for ftr, fva in skf.split(stacker.oof_meta_features_, y_enc):
                mc = clone(stacker.meta_learner_)
                mc.fit(stacker.oof_meta_features_[ftr], y_enc[ftr])
                oof_meta_probs[fva] = mc.predict_proba(stacker.oof_meta_features_[fva])
            oof_meta_logits = probs_to_logits(oof_meta_probs)

        preds_refit = np.asarray([classes[i] for i in np.argmax(probs_refit_raw, axis=1)])
        m_refit = compute_classification_metrics(y_te, preds_refit, classes=classes, with_ci=(seed == 42), seed=seed)
        m_refit["seed"] = seed
        refit_seeds.append(m_refit)

        # Predict in Fold-Average mode on same fitted stacker
        stacker.inference_mode = "fold_average"
        probs_fa_raw = stacker.predict_proba(te_views)
        preds_fa = np.asarray([classes[i] for i in np.argmax(probs_fa_raw, axis=1)])
        m_fa = compute_classification_metrics(y_te, preds_fa, classes=classes, with_ci=(seed == 42), seed=seed)
        m_fa["seed"] = seed
        foldavg_seeds.append(m_fa)

        if seed == 42:
            cm = confusion_matrix(y_te, preds_refit, labels=classes).tolist()
            _save_preds(
                RAW_DIR / f"{split_name}_mvmgb_refit_seed42",
                y_te,
                classes,
                probs_refit_raw,
                extra={
                    "logits": logits_refit.astype(np.float32),
                    "oof_meta_probs": oof_meta_probs.astype(np.float32),
                    "oof_meta_logits": oof_meta_logits.astype(np.float32),
                    "y_tr": y_tr,
                    "oof_simplex": stacker.oof_meta_features_.astype(np.float32),
                    "test_simplex_refit": stacker._assemble_test_meta_refit(te_views).astype(np.float32),
                },
            )
            _save_preds(
                RAW_DIR / f"{split_name}_mvmgb_foldavg_seed42",
                y_te,
                classes,
                probs_fa_raw,
                extra={"logits": probs_to_logits(probs_fa_raw).astype(np.float32)},
            )
            if split_name == "dataset1":
                np.savez_compressed(
                    RAW_DIR / "dataset1_mvmgb_confusion_seed42.npz",
                    confusion_matrix=np.asarray(cm),
                    classes=np.asarray(classes),
                )
        if seed != 42:
            # Save compact seed pred indices for 10-seed variance/SHAP checks
            _save_preds(
                RAW_DIR / f"{split_name}_mvmgb_refit_seed{seed}",
                y_te,
                classes,
                probs_refit_raw,
            )
        print(f"  [{split_name}] seed={seed}: refit acc={m_refit['accuracy']:.4f} | fold_avg acc={m_fa['accuracy']:.4f} ({time.perf_counter()-t0:.1f}s)")

    summary = {
        "split": split_name,
        "n_train": len(seq_tr),
        "n_test": len(seq_te),
        "classes": classes,
        "mv_mgb_refit": aggregate_seed_metrics(refit_seeds),
        "mv_mgb_fold_average": aggregate_seed_metrics(foldavg_seeds),
    }
    if split_name == "dataset1":
        summary["confusion_matrix_seed42"] = cm
    if nested_table7 is not None:
        summary["table7_nested_oof_selection"] = nested_table7
        summary["tier2_nested_tuning_trace"] = tier2_trace
        summary["nested_selected_test_metrics"] = nested_test_metrics

    (RAW_DIR / f"{split_name}_mvmgb_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {split_name}_mvmgb_summary.json: refit_mean={summary['mv_mgb_refit']['accuracy_mean']:.4f}±{summary['mv_mgb_refit']['accuracy_std']:.4f}")
    return summary


def run_tabular_baselines_10seed(split_name: str):
    print(f"\n=== Running Classical & Tabular Baselines (10 seeds) on {split_name} ===")
    sp = load_split_by_name(split_name)
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)
    y_te_int = le.transform(y_te)

    feats = encode_dense_views_cached(split_name, seq_tr, seq_te)
    v2_tr, v3_tr, v4_tr = feats["tr"]
    v2_te, v3_te, v4_te = feats["te"]

    X_phys_tr = np.hstack([v2_tr, v3_tr, v4_tr])
    X_phys_te = np.hstack([v2_te, v3_te, v4_te])

    results = {}

    # 1. TF-IDF Linear SVM (Calibrated, inner-CV tuned C on seed 42; 10-seed Calibrated CV/SVM stochasticity)
    # Tune C on inner 3-fold CV on train set once (strict zero leakage)
    vec = make_tfidf_vectorizer()
    X_tfidf_tr = vec.fit_transform(seq_tr)
    X_tfidf_te = vec.transform(seq_te)
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    best_c, best_c_acc = 1.0, -1.0
    svm_grid = []
    for C_val in [0.5, 1.0, 2.0, 5.0]:
        oof_p = np.zeros(len(y_tr_int), dtype=int)
        for tr_i, va_i in skf3.split(X_tfidf_tr, y_tr_int):
            clf = LinearSVC(C=C_val, random_state=42)
            clf.fit(X_tfidf_tr[tr_i], y_tr_int[tr_i])
            oof_p[va_i] = clf.predict(X_tfidf_tr[va_i])
        acc_c = float(accuracy_score(y_tr_int, oof_p))
        svm_grid.append({"C": C_val, "oof_accuracy": acc_c})
        if acc_c > best_c_acc:
            best_c_acc = acc_c
            best_c = C_val

    svm_seeds = []
    for seed in BENCHMARK_SEEDS:
        # CalibratedClassifierCV uses seed-dependent StratifiedKFold internally
        cal_svm = CalibratedClassifierCV(LinearSVC(C=best_c, random_state=seed), cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed), method="sigmoid")
        cal_svm.fit(X_tfidf_tr, y_tr_int)
        # Raw val logits via OOF
        skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        if seed == 42:
            oof_svm_p = np.zeros((len(y_tr_int), len(classes)))
            for ftr, fva in skf5.split(X_tfidf_tr, y_tr_int):
                cs = CalibratedClassifierCV(LinearSVC(C=best_c, random_state=seed), cv=3, method="sigmoid")
                cs.fit(X_tfidf_tr[ftr], y_tr_int[ftr])
                oof_svm_p[fva] = cs.predict_proba(X_tfidf_tr[fva])
        probs = cal_svm.predict_proba(X_tfidf_te)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
        m["seed"] = seed
        svm_seeds.append(m)
        if seed == 42:
            _save_preds(
                RAW_DIR / f"{split_name}_tfidf_svm_seed42",
                y_te,
                classes,
                probs,
                extra={
                    "logits": probs_to_logits(probs).astype(np.float32),
                    "oof_probs": oof_svm_p.astype(np.float32),
                    "oof_logits": probs_to_logits(oof_svm_p).astype(np.float32),
                    "y_tr": y_tr,
                },
            )
    results["tfidf_linear_svm"] = aggregate_seed_metrics(svm_seeds) | {"best_C": best_c, "tuning_grid": svm_grid, "stochastic": True}
    print(f"  [{split_name}] TF-IDF Linear SVM (C={best_c}): {results['tfidf_linear_svm']['accuracy_mean']:.4f}")

    # 2. k-mer SVD + LightGBM (3-8mer TF-IDF -> 128D TruncatedSVD -> LightGBM, 10 seeds)
    svd128 = TruncatedSVD(n_components=128, random_state=42)
    X_svd_tr = svd128.fit_transform(X_tfidf_tr)
    X_svd_te = svd128.transform(X_tfidf_te)
    lgb_seeds = []
    for seed in BENCHMARK_SEEDS:
        clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=8,
            verbose=-1,
        )
        clf.fit(X_svd_tr, y_tr_int)
        probs = clf.predict_proba(X_svd_te)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
        m["seed"] = seed
        lgb_seeds.append(m)
        if seed == 42:
            _save_preds(RAW_DIR / f"{split_name}_kmer_lightgbm_seed42", y_te, classes, probs)
    results["kmer_lightgbm"] = aggregate_seed_metrics(lgb_seeds) | {"stochastic": True}
    print(f"  [{split_name}] k-mer LightGBM: {results['kmer_lightgbm']['accuracy_mean']:.4f}")

    # 3. Biophysical-Only GBDT (V2+V3+V4 = 103D)
    bio_seeds = []
    for seed in BENCHMARK_SEEDS:
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=8, l2_regularization=0.1, random_state=seed)
        clf.fit(X_phys_tr, y_tr_int)
        probs = clf.predict_proba(X_phys_te)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
        m["seed"] = seed
        bio_seeds.append(m)
        if seed == 42:
            _save_preds(RAW_DIR / f"{split_name}_biophysical_only_gbdt_seed42", y_te, classes, probs)
    results["biophysical_only_gbdt"] = aggregate_seed_metrics(bio_seeds) | {"stochastic": True}
    print(f"  [{split_name}] Biophysical-Only GBDT (103D): {results['biophysical_only_gbdt']['accuracy_mean']:.4f}")

    # 4. Early-Fusion GBDT (128D SVD TF-IDF + 103D Physical = 231D -> HistGBDT, 10 seeds)
    X_ef_tr = np.hstack([X_svd_tr, X_phys_tr])
    X_ef_te = np.hstack([X_svd_te, X_phys_te])
    ef_seeds = []
    for seed in BENCHMARK_SEEDS:
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=8, l2_regularization=0.1, random_state=seed)
        clf.fit(X_ef_tr, y_tr_int)
        probs = clf.predict_proba(X_ef_te)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
        m["seed"] = seed
        ef_seeds.append(m)
        if seed == 42:
            _save_preds(RAW_DIR / f"{split_name}_early_fusion_gbdt_seed42", y_te, classes, probs)
    results["early_fusion_gbdt"] = aggregate_seed_metrics(ef_seeds) | {"stochastic": True}
    print(f"  [{split_name}] Early-Fusion GBDT: {results['early_fusion_gbdt']['accuracy_mean']:.4f}")

    (RAW_DIR / f"{split_name}_tabular_summary.json").write_text(json.dumps(results, indent=2))
    return results


def run_large_or_homology_split(split_name: str, skip_mvmgb_on_104: bool = False):
    """Run MV-MGB (Refit + FoldAvg) and TF-IDF Linear SVM on Rfam41/177 and CD-HIT-80/Cluster-70/Clan splits."""
    out_summary_path = RAW_DIR / f"{split_name}_split_summary.json"
    if out_summary_path.exists():
        # Verify open-set artifacts also present if novel test exists
        if not (split_name in ("177", "rfam177_cdhit80", "rfam177_clust70", "rfam177_clan_held_out") and not (RAW_DIR / f"{split_name}_openset_artifacts.npz").exists()):
            print(f"Skipping existing {out_summary_path.name}")
            return json.loads(out_summary_path.read_text())
    print(f"\n=== Running Large/Homology Split: {split_name} ===")
    sp = load_split_by_name(split_name)
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    if split_name == "177":
        seq_te = sp["seq_te_closed"]
        y_te = np.asarray(sp["y_te_closed"])
        seq_nov = sp["seq_nov"]
        y_nov = np.asarray(sp["y_nov"])
    else:
        seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
        seq_nov = sp.get("seq_nov")
        y_nov = np.asarray(sp["y_nov"]) if "y_nov" in sp else None

    classes = sorted(set(y_tr.tolist()))
    test_classes_present = sorted(set(y_te.tolist()))
    print(f"  Train={len(seq_tr)} ({len(classes)} classes), ClosedTest={len(seq_te)} ({len(test_classes_present)} classes), NovelTest={len(seq_nov) if seq_nov else 0}")

    feats = encode_dense_views_cached(split_name, seq_tr, seq_te, seqs_nov=seq_nov, n_workers=20)
    v2_tr, v3_tr, v4_tr = feats["tr"]
    v2_te, v3_te, v4_te = feats["te"]

    out_summary = {
        "split": split_name,
        "n_train": len(seq_tr),
        "n_test_closed": len(seq_te),
        "n_novel": len(seq_nov) if seq_nov else 0,
        "n_train_classes": len(classes),
        "n_test_classes": len(test_classes_present),
        "models": {},
    }

    # 1. TF-IDF Linear SVM (always fast and strong on large Rfam)
    t0 = time.perf_counter()
    vec = make_tfidf_vectorizer()
    X_v1_tr = vec.fit_transform(seq_tr)
    X_v1_te = vec.transform(seq_te)
    svm = LinearSVC(C=1.0, random_state=42)
    svm.fit(X_v1_tr, y_tr)
    svm_pred = svm.predict(X_v1_te)
    out_summary["models"]["tfidf_linear_svm"] = compute_classification_metrics(
        y_te, svm_pred, classes=test_classes_present, with_ci=False
    ) | {"elapsed_s": time.perf_counter() - t0}
    print(f"  [{split_name}] TF-IDF Linear SVM: acc={out_summary['models']['tfidf_linear_svm']['accuracy']:.4f}, mf1={out_summary['models']['tfidf_linear_svm']['macro_f1']:.4f} ({out_summary['models']['tfidf_linear_svm']['elapsed_s']:.1f}s)")

    if not skip_mvmgb_on_104:
        t1 = time.perf_counter()
        tr_views = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": v4_tr}
        te_views = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": v4_te}

        # For huge multi-class (K >= 40) Tier-1 LR uses lbfgs with tol=1e-3 cleanly and fast HistGBDT
        cfg = load_model_config()
        from src.models.stacking import make_tier1_estimators
        t1_est = make_tier1_estimators(random_state=42)
        if len(classes) >= 35:
            # Keep exact architecture, increase LR tol slightly (1e-3) and threads for 166k-219k x 42-104 convergence
            t1_est["view1_tfidf"].set_params(lr__tol=1e-3, lr__max_iter=250)
            t1_est["view3_bsf"].set_params(estimator__n_jobs=12)
            # For 104-class Meta-Learner, HistGBDT 400 iters * 104 classes = 41,600 trees (~very slow in pure HistGBDT if 219k x 416)
            # Wait: check K < 45 vs K == 104!
        t2_meta = HistGradientBoostingClassifier(
            learning_rate=float(cfg["tier2_meta_learner"]["learning_rate"]),
            max_iter=int(cfg["tier2_meta_learner"]["max_iter"]),
            max_depth=int(cfg["tier2_meta_learner"]["max_depth"]),
            l2_regularization=float(cfg["tier2_meta_learner"]["l2_regularization"]),
            random_state=42,
        )
        stacker = MultiViewStacking(
            tier1_estimators=t1_est,
            meta_learner=t2_meta,
            inference_mode="refit",
            meta_representation_mode="simplex",
            nested_tuning=False,
            enable_temperature_scaling=False,
            random_state=42,
        )
        stacker.fit(tr_views, y_tr)
        stacker.inference_mode = "refit"
        probs_refit = stacker.predict_proba(te_views)
        preds_refit = np.asarray([stacker.classes_[i] for i in np.argmax(probs_refit, axis=1)])
        m_refit = compute_classification_metrics(y_te, preds_refit, classes=test_classes_present, with_ci=False)

        stacker.inference_mode = "fold_average"
        probs_fa = stacker.predict_proba(te_views)
        preds_fa = np.asarray([stacker.classes_[i] for i in np.argmax(probs_fa, axis=1)])
        m_fa = compute_classification_metrics(y_te, preds_fa, classes=test_classes_present, with_ci=False)

        m_refit["elapsed_s"] = time.perf_counter() - t1
        out_summary["models"]["mv_mgb_refit"] = m_refit
        out_summary["models"]["mv_mgb_fold_average"] = m_fa
        print(f"  [{split_name}] MV-MGB Refit: acc={m_refit['accuracy']:.4f}, mf1={m_refit['macro_f1']:.4f} | FoldAvg: acc={m_fa['accuracy']:.4f} ({m_refit['elapsed_s']:.1f}s)")

        if split_name == "41":
            # Export complete 41-family breakdown strictly verified
            rows = []
            for fam in test_classes_present:
                supp_tr = int(np.sum(y_tr == fam))
                supp_te = int(np.sum(y_te == fam))
                rows.append({"family": fam, "train_support": supp_tr, "test_support": supp_te, "f1_score": m_refit["per_class_f1"][fam]})
            df_fam = pd.DataFrame(rows)
            df_fam.to_csv(RAW_DIR / "rfam41_per_family.csv", index=False)
            assert len(df_fam) == 41
            assert abs(df_fam["f1_score"].mean() - m_refit["macro_f1"]) < 1e-9

        if "nov" in feats and seq_nov:
            v2_nov, v3_nov, v4_nov = feats["nov"]
            nov_views = {"view1_tfidf": seq_nov, "view2_nv": v2_nov, "view3_bsf": v3_nov, "view4_bsp": v4_nov}
            stacker.inference_mode = "refit"
            probs_nov = stacker.predict_proba(nov_views)
            # Save full logits, probs, simplex features for Step 4 open-set OOD (MSP, Energy, Mahalanobis, k-NN)
            test_simplex_closed = stacker._assemble_test_meta_refit(te_views)
            test_simplex_nov = stacker._assemble_test_meta_refit(nov_views)
            # Also save OOF raw probs/logits for OOD fitting without leakage
            le = stacker.label_encoder_
            y_enc = le.transform(y_tr)
            np.savez_compressed(
                RAW_DIR / f"{split_name}_openset_artifacts.npz",
                classes=np.asarray(stacker.classes_),
                y_tr_int=y_enc.astype(np.int32),
                y_te_closed=y_te,
                y_te_nov=y_nov,
                oof_simplex=stacker.oof_meta_features_.astype(np.float32),
                probs_closed=probs_refit.astype(np.float32),
                probs_nov=probs_nov.astype(np.float32),
                simplex_closed=test_simplex_closed.astype(np.float32),
                simplex_nov=test_simplex_nov.astype(np.float32),
                # Raw View 2+3+4 physical space for Mahalanobis / kNN feature-space OOD checks too
                phys_tr=np.hstack([v2_tr, v3_tr, v4_tr]).astype(np.float32),
                phys_closed=np.hstack([v2_te, v3_te, v4_te]).astype(np.float32),
                phys_nov=np.hstack([v2_nov, v3_nov, v4_nov]).astype(np.float32),
            )
            print(f"  Saved {split_name}_openset_artifacts.npz (closed={len(probs_refit)}, novel={len(probs_nov)})")

    (RAW_DIR / f"{split_name}_split_summary.json").write_text(json.dumps(out_summary, indent=2))
    return out_summary


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["primary", "tabular", "homology", "rfam", "all"], default="all")
    args = parser.parse_args()

    if args.stage in ("primary", "all"):
        run_mvmgb_10seed_dataset("dataset1", run_nested_table7=True)
        run_mvmgb_10seed_dataset("dataset1-nd", run_nested_table7=False)
        run_mvmgb_10seed_dataset("dataset2", run_nested_table7=False)

    if args.stage in ("tabular", "all"):
        run_tabular_baselines_10seed("dataset1")
        run_tabular_baselines_10seed("dataset1-nd")
        run_tabular_baselines_10seed("dataset2")

    if args.stage in ("homology", "all"):
        for s in ["dataset1_cdhit80", "dataset1_clust70", "dataset2_cdhit80", "dataset2_clust70"]:
            run_large_or_homology_split(s)

    if args.stage in ("rfam", "all"):
        for s in ["41", "rfam41_cdhit80", "rfam41_clust70", "rfam41_clan_held_out", "177", "rfam177_cdhit80", "rfam177_clust70", "rfam177_clan_held_out"]:
            run_large_or_homology_split(s)


if __name__ == "__main__":
    main()

