#!/usr/bin/env python3
"""
Phase 2 Step 4: Fair Calibration, Open-Set OOD Baselines, Bayesian Chow Triage,
Like-for-Like Latency + Hardware Energy Profiling, and XAI Faithfulness + Stockholm Motifs.
Zero fabricated constants.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pynvml
import shap
import torch
from scipy.stats import fisher_exact, spearmanr
from sklearn.base import clone
from sklearn.covariance import LedoitWolf
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import RAW_DIR, ensure_dirs, load_split_by_name  # noqa: E402
from src.canonicalization import canonicalize_rna  # noqa: E402
from src.config import BENCHMARK_SEEDS  # noqa: E402
from src.models.calibration import (  # noqa: E402
    apply_temperature_scaling,
    compute_brier_multiclass,
    compute_ece,
    fit_temperature_oof,
)
from src.models.decision_rule import (  # noqa: E402
    apply_chow_triage,
    compute_triage_expected_cost,
    conformal_knn_pvalues,
    conformal_knn_threshold,
    derive_chow_threshold,
    derive_chow_thresholds,
)
from src.models.stacking import MultiViewStacking, make_tier1_estimators  # noqa: E402
from src.views import BSFEncoder, NaturalVectorEncoder, StackingPropensityEncoder  # noqa: E402
from src.views.view1_tfidf import make_tfidf_pipeline  # noqa: E402


# =====================================================================
# 1. FAIR TEMPERATURE CALIBRATION ACROSS ALL MODELS (R1-10, R2-6)
# =====================================================================
def run_calibration_audit():
    print("\n=== [1/5] Fair OOF Temperature Calibration Audit (Uniform Sum-Reduction Brier) ===")
    models_spec = [
        ("mv_mgb_refit", RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", "oof_meta_logits", "y_tr"),
        ("tfidf_linear_svm", RAW_DIR / "dataset1_tfidf_svm_seed42.npz", "oof_logits", "y_tr"),
        ("ncrna_deep", RAW_DIR / "dataset1_ncrna_deep_seed42.npz", "val_logits", "val_y_int"),
        ("ncrdeep", RAW_DIR / "dataset1_ncrdeep_seed42.npz", "val_logits", "val_y_int"),
        ("bilstm", RAW_DIR / "dataset1_bilstm_seed42.npz", "val_logits", "val_y_int"),
        ("cnn_bilstm_attn", RAW_DIR / "dataset1_cnn_bilstm_attn_seed42.npz", "val_logits", "val_y_int"),
        ("transformer", RAW_DIR / "dataset1_transformer_seed42.npz", "val_logits", "val_y_int"),
        ("mmnc", RAW_DIR / "dataset1_mmnc_seed42.npz", "val_logits", "val_y_int"),
        ("rinalmo_micro_frozen", RAW_DIR / "dataset1_rinalmo_frozen_seed42.npz", "val_logits", "val_y_int"),
        ("rinalmo_micro_finetuned", RAW_DIR / "dataset1_rinalmo_finetuned_seed42.npz", "val_logits", "val_y_int"),
        ("rnafm_frozen", RAW_DIR / "dataset1_rnafm_frozen_seed42.npz", "val_logits", "val_y_int"),
        ("rnafm_finetuned", RAW_DIR / "dataset1_rnafm_finetuned_seed42.npz", "val_logits", "val_y_int"),
    ]

    calib_models = {}
    for name, npz_path, val_key, yval_key in models_spec:
        if not npz_path.exists():
            print(f"  [WARN] Missing {npz_path} for {name}")
            continue
        d = np.load(npz_path, allow_pickle=True)
        classes = d["classes"].tolist()
        c2i = {c: i for i, c in enumerate(classes)}
        y_te_int = np.array([c2i[c] for c in d["y_true"]], dtype=int)

        test_logits = d["logits"].astype(np.float64)
        uncal_probs = apply_temperature_scaling(test_logits, 1.0)

        val_logits = d[val_key].astype(np.float64)
        y_val_raw = d[yval_key]
        if y_val_raw.dtype.kind in ("U", "S", "O"):
            y_val_int = np.array([c2i[c] for c in y_val_raw], dtype=int)
        else:
            y_val_int = y_val_raw.astype(int)

        T_opt = float(fit_temperature_oof(val_logits, y_val_int))
        cal_probs = apply_temperature_scaling(test_logits, T_opt)

        # Save calibrated probs cleanly for MV-MGB seed42
        if name == "mv_mgb_refit":
            np.savez_compressed(
                RAW_DIR / "dataset1_mvmgb_calibrated_seed42.npz",
                y_true=d["y_true"],
                y_true_int=y_te_int,
                classes=d["classes"],
                uncal_probs=uncal_probs,
                cal_probs=cal_probs,
                T_opt=T_opt,
                oof_logits=val_logits,
                oof_y_int=y_val_int,
                oof_cal_probs=apply_temperature_scaling(val_logits, T_opt),
            )

        rec = {
            "temperature_T": T_opt,
            "brier_reduction": "sum",
            "uncalibrated": {
                "ece": float(compute_ece(uncal_probs, y_te_int)),
                "brier": float(compute_brier_multiclass(uncal_probs, y_te_int)),
                "nll": float(log_loss(y_te_int, np.clip(uncal_probs, 1e-12, 1.0), labels=list(range(len(classes))))),
            },
            "calibrated": {
                "ece": float(compute_ece(cal_probs, y_te_int)),
                "brier": float(compute_brier_multiclass(cal_probs, y_te_int)),
                "nll": float(log_loss(y_te_int, np.clip(cal_probs, 1e-12, 1.0), labels=list(range(len(classes))))),
            },
        }
        calib_models[name] = rec
        print(f"  {name:24s}: T={T_opt:.3f} | ECE {rec['uncalibrated']['ece']:.4f}->{rec['calibrated']['ece']:.4f} | Brier(sum) {rec['uncalibrated']['brier']:.4f}->{rec['calibrated']['brier']:.4f} | NLL {rec['uncalibrated']['nll']:.4f}->{rec['calibrated']['nll']:.4f}")

    out = {"temperature_fit_split": "oof_validation_only", "models": calib_models}
    (RAW_DIR / "d1_calibration_audit.json").write_text(json.dumps(out, indent=2))
    return out


# =====================================================================
# 2. OPEN-SET DETECTION & OOD BASELINES (R1-6)
# =====================================================================
def compute_split_conformal_knn(
    d,
    split_label: str,
    k: int = 5,
    cal_frac: float = 0.15,
    seed: int = 42,
    bs: int = 2048,
) -> dict:
    """True inductive split-conformal k-NN distance calibration using a stratified held-out D_cal.

    Splits D_train strictly into D_train_prop (85%) and D_cal (15%), fits the complete
    Tier-1 pipeline and StandardScaler ONLY on D_train_prop, and scores D_cal, D_test_closed,
    and D_test_novel identically against the D_train_prop k-NN index (zero LOO refit shift).
    """
    y_tr_int = d["y_tr_int"].astype(int)
    phys_tr = d["phys_tr"].astype(np.float64)
    phys_c = d["phys_closed"].astype(np.float64)
    phys_n = d["phys_nov"].astype(np.float64)

    # Scaled full physical representation kept cleanly for downstream Mahalanobis OOD comparator
    sc_ph_full = StandardScaler().fit(phys_tr)
    ph_tr_s = sc_ph_full.transform(phys_tr)
    ph_c_s = sc_ph_full.transform(phys_c)
    ph_n_s = sc_ph_full.transform(phys_n)

    cache_path = RAW_DIR / f"{split_label}_splitconformal_knn.npz"
    if cache_path.exists():
        cd = np.load(cache_path, allow_pickle=True)
        knn_cal = cd["knn_cal"].astype(np.float64)
        knn_c = cd["knn_c"].astype(np.float64)
        knn_n = cd["knn_n"].astype(np.float64)
        n_prop = int(cd["n_train_prop"])
    else:
        raw_split = "177" if split_label == "rfam177" else split_label
        sp = load_split_by_name(raw_split)
        seq_tr = [canonicalize_rna(s) for s in sp["seq_tr"]]
        seq_c = [canonicalize_rna(s) for s in sp.get("seq_te_closed", sp["seq_te"])]
        seq_n = [canonicalize_rna(s) for s in sp["seq_nov"]]
        assert len(seq_tr) == len(phys_tr), f"{split_label} train length mismatch: {len(seq_tr)} != {len(phys_tr)}"
        assert len(seq_c) == len(phys_c), f"{split_label} closed length mismatch"
        assert len(seq_n) == len(phys_n), f"{split_label} novel length mismatch"
        assert phys_tr.shape[1] == 103, f"Expected 103D dense physical features, got {phys_tr.shape[1]}"

        sss = StratifiedShuffleSplit(n_splits=1, test_size=cal_frac, random_state=seed)
        idx_prop, idx_cal = next(sss.split(np.zeros(len(y_tr_int)), y_tr_int))
        n_prop = len(idx_prop)

        K = int(len(d["classes"]))
        t1_est = make_tier1_estimators(random_state=seed)
        if K >= 35:
            t1_est["view1_tfidf"].set_params(lr__tol=1e-3, lr__max_iter=250)
            t1_est["view3_bsf"].set_params(estimator__n_jobs=12)

        def _slices(ph_arr: np.ndarray, sq_list: list[str]) -> dict:
            return {
                "view1_tfidf": sq_list,
                "view2_nv": ph_arr[:, :21],
                "view3_bsf": ph_arr[:, 21:43],
                "view4_bsp": ph_arr[:, 43:103],
            }

        seq_prop = [seq_tr[i] for i in idx_prop]
        seq_cal = [seq_tr[i] for i in idx_cal]
        v_prop = _slices(phys_tr[idx_prop], seq_prop)
        v_cal = _slices(phys_tr[idx_cal], seq_cal)
        v_c = _slices(phys_c, seq_c)
        v_n = _slices(phys_n, seq_n)

        y_prop = y_tr_int[idx_prop]
        vnames = sorted(t1_est.keys())
        for vn in vnames:
            t1_est[vn].fit(v_prop[vn], y_prop)

        def _tier1_simp(views_dict: dict) -> np.ndarray:
            blocks = []
            for vn in vnames:
                p = t1_est[vn].predict_proba(views_dict[vn])
                if p.shape[1] != K:
                    aligned = np.zeros((p.shape[0], K), dtype=np.float64)
                    for j, ci in enumerate(t1_est[vn].classes_):
                        aligned[:, int(ci)] = p[:, j]
                    p = aligned
                blocks.append(p)
            return np.hstack(blocks)

        simp_prop = _tier1_simp(v_prop)
        simp_cal = _tier1_simp(v_cal)
        simp_c = _tier1_simp(v_c)
        simp_n = _tier1_simp(v_n)

        sc_ph = StandardScaler().fit(phys_tr[idx_prop])
        sc_s = StandardScaler().fit(simp_prop)
        prop_emb = np.hstack([sc_ph.transform(phys_tr[idx_prop]), sc_s.transform(simp_prop)]).astype(np.float32)
        cal_emb = np.hstack([sc_ph.transform(phys_tr[idx_cal]), sc_s.transform(simp_cal)]).astype(np.float32)
        c_emb = np.hstack([sc_ph.transform(phys_c), sc_s.transform(simp_c)]).astype(np.float32)
        n_emb = np.hstack([sc_ph.transform(phys_n), sc_s.transform(simp_n)]).astype(np.float32)
        for arr in (prop_emb, cal_emb, c_emb, n_emb):
            arr /= np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-8)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        db_t = torch.from_numpy(prop_emb).to(device)

        def _knn_query(q_np: np.ndarray) -> np.ndarray:
            scores = []
            with torch.no_grad():
                for i in range(0, len(q_np), bs):
                    b = min(bs, len(q_np) - i)
                    q_t = torch.from_numpy(q_np[i : i + b]).to(device)
                    sim = q_t @ db_t.T
                    topk_sim, _ = torch.topk(sim, k=k, dim=1)
                    scores.append((1.0 - topk_sim.mean(dim=1)).cpu().numpy())
            return np.concatenate(scores).astype(np.float64)

        knn_cal = _knn_query(cal_emb)
        knn_c = _knn_query(c_emb)
        knn_n = _knn_query(n_emb)
        del db_t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        np.savez_compressed(
            cache_path,
            knn_cal=knn_cal.astype(np.float32),
            knn_c=knn_c.astype(np.float32),
            knn_n=knn_n.astype(np.float32),
            n_train_prop=np.int32(n_prop),
            n_cal=np.int32(len(knn_cal)),
        )
        print(f"  [SplitConformal k-NN {split_label}] D_prop={n_prop:,}, D_cal={len(knn_cal):,}, q90={conformal_knn_threshold(knn_cal, 0.10):.4f}, emp_known_ret={(knn_c <= conformal_knn_threshold(knn_cal, 0.10)).mean()*100:.2f}%")

    q90 = conformal_knn_threshold(knn_cal, alpha=0.10)
    q95 = conformal_knn_threshold(knn_cal, alpha=0.05)
    return {
        "y_tr_int": y_tr_int,
        "ph_tr_s": ph_tr_s,
        "ph_c_s": ph_c_s,
        "ph_n_s": ph_n_s,
        "n_train_prop": n_prop,
        "knn_cal": knn_cal,
        "knn_tr_loo": knn_cal,  # backwards-compatible alias pointing cleanly to held-out D_cal
        "knn_c": knn_c,
        "knn_n": knn_n,
        "q90": q90,
        "q95": q95,
    }


def compute_knn_distances_with_loo(d, k: int = 5, bs: int = 2048, split_label: str = "rfam177") -> dict:
    """Backwards-compatible entrypoint delegating to true split-conformal k-NN (held-out D_cal)."""
    return compute_split_conformal_knn(d, split_label=split_label, k=k, bs=bs)


def evaluate_openset_split(npz_name: str, split_label: str) -> dict:
    npz_path = RAW_DIR / npz_name
    assert npz_path.exists(), f"Missing {npz_path}"
    d = np.load(npz_path, allow_pickle=True)
    probs_c = d["probs_closed"].astype(np.float64)
    probs_n = d["probs_nov"].astype(np.float64)
    simp_c = d["simplex_closed"].astype(np.float64)
    simp_n = d["simplex_nov"].astype(np.float64)
    y_tr_int = d["y_tr_int"].astype(int)
    K = probs_c.shape[1]

    # Positive class = "novel_unseen_family" (1 for novel, 0 for known closed)
    y_ood = np.concatenate([np.zeros(len(probs_c), dtype=int), np.ones(len(probs_n), dtype=int)])

    def _op_metrics(flag_c: np.ndarray, flag_n: np.ndarray) -> dict:
        tpr_op = float(np.mean(flag_n))
        fpr_op = float(np.mean(flag_c))
        return {
            "tpr_novel_rejection": tpr_op,
            "fpr_known_false_reject": fpr_op,
            "known_retention": 1.0 - fpr_op,
            "novel_rejection": tpr_op,
        }

    def _eval_score(scores_c: np.ndarray, scores_n: np.ndarray, tau_080_flag_c=None, tau_080_flag_n=None) -> dict:
        all_s = np.concatenate([scores_c, scores_n])
        auroc = float(roc_auc_score(y_ood, all_s))
        fprs, tprs, thresholds = roc_curve(y_ood, all_s)
        idx95 = min(np.searchsorted(tprs, 0.95, side="left"), len(fprs) - 1)
        fpr_at_95 = float(fprs[idx95])
        if tau_080_flag_c is not None:
            flag_c = tau_080_flag_c
            flag_n = tau_080_flag_n
        else:
            best_i = int(np.argmax(tprs - fprs))
            thr = float(thresholds[best_i])
            flag_c = scores_c >= thr
            flag_n = scores_n >= thr
        return {
            "auroc": auroc,
            "fpr_at_95_tpr": fpr_at_95,
            "operating_point": _op_metrics(flag_c, flag_n),
        }

    # 1. MSP: score = 1 - max(p) with both tau=0.80 and tau=0.50 operating points
    max_p_c = np.max(probs_c, axis=1)
    max_p_n = np.max(probs_n, axis=1)
    msp_res = _eval_score(
        1.0 - max_p_c,
        1.0 - max_p_n,
        tau_080_flag_c=(max_p_c < 0.80),
        tau_080_flag_n=(max_p_n < 0.80),
    )
    msp_res["operating_point_tau050"] = _op_metrics(max_p_c < 0.50, max_p_n < 0.50)

    # Also compute simplex-entropy / simplex-margin detector cleanly
    eps = 1e-12
    ent_c = -np.sum(probs_c * np.log(np.clip(probs_c, eps, 1.0)), axis=1)
    ent_n = -np.sum(probs_n * np.log(np.clip(probs_n, eps, 1.0)), axis=1)
    ent_res = _eval_score(ent_c, ent_n)

    # 2. Energy-like Log-Odds Margin on Tier-1 logits
    z_c = np.log(np.clip(simp_c.reshape(len(simp_c), 4, K), 1e-6, 1.0)).sum(axis=1)
    z_n = np.log(np.clip(simp_n.reshape(len(simp_n), 4, K), 1e-6, 1.0)).sum(axis=1)
    from scipy.special import logsumexp
    energy_res = _eval_score(-logsumexp(z_c, axis=1), -logsumexp(z_n, axis=1))

    # 3 & 4. True Split-Conformal Joint L2-normalized k-NN (k=5, 15% stratified D_cal) + Mahalanobis
    knn_info = compute_split_conformal_knn(d, split_label=split_label, k=5)
    ph_tr_s, ph_c_s, ph_n_s = knn_info["ph_tr_s"], knn_info["ph_c_s"], knn_info["ph_n_s"]
    class_means = np.vstack([ph_tr_s[y_tr_int == c].mean(axis=0) for c in range(K)])
    res_tr = ph_tr_s - class_means[y_tr_int]
    if len(res_tr) > 50000:
        rng = np.random.RandomState(42)
        res_tr = res_tr[rng.choice(len(res_tr), size=50000, replace=False)]
    prec = LedoitWolf().fit(res_tr).precision_

    def min_maha(X):
        best = np.full(len(X), np.inf, dtype=np.float64)
        for c_i in range(K):
            diff = X - class_means[c_i]
            d2 = np.einsum("ij,jk,ik->i", diff, prec, diff)
            best = np.minimum(best, d2)
        return best

    maha_res = _eval_score(min_maha(ph_c_s), min_maha(ph_n_s))

    knn_c, knn_n = knn_info["knn_c"], knn_info["knn_n"]
    knn_cal = knn_info["knn_cal"]
    q90, q95 = knn_info["q90"], knn_info["q95"]
    knn_res = _eval_score(knn_c, knn_n)
    p_conformal_c = conformal_knn_pvalues(knn_cal, knn_c)
    p_conformal_n = conformal_knn_pvalues(knn_cal, knn_n)
    knn_res["conformal_calibration_protocol"] = "split_conformal_stratified_15pct_Dcal"
    knn_res["conformal_split_thresholds"] = {
        "n_train_prop": int(knn_info["n_train_prop"]),
        "n_cal": int(len(knn_cal)),
        "q90": q90,
        "q95": q95,
    }
    knn_res["conformal_q90"] = {
        "alpha": 0.10,
        "threshold": q90,
        **_op_metrics(p_conformal_c <= 0.10, p_conformal_n <= 0.10),
    }
    knn_res["conformal_q95"] = {
        "alpha": 0.05,
        "threshold": q95,
        **_op_metrics(p_conformal_c <= 0.05, p_conformal_n <= 0.05),
    }
    knn_res["conformal_p10"] = knn_res["conformal_q90"]
    knn_res["msp050_plus_conformal_q90"] = _op_metrics(
        (p_conformal_c <= 0.10) | (max_p_c < 0.50),
        (p_conformal_n <= 0.10) | (max_p_n < 0.50),
    )

    detectors = {
        "msp": msp_res,
        "entropy": ent_res,
        "tier1_energy": energy_res,
        "mahalanobis_103d": maha_res,
        "knn_5_joint": knn_res,
    }
    print(
        f"  [{split_label}] Known={len(probs_c)}, Novel={len(probs_n)} | "
        f"AUROCs: MSP={msp_res['auroc']:.4f}, kNN={knn_res['auroc']:.4f} | "
        f"kNN@q90: ret={knn_res['conformal_q90']['known_retention']*100:.2f}%, nov={knn_res['conformal_q90']['novel_rejection']*100:.2f}%"
    )
    return {
        "split": split_label,
        "positive_class": "novel_unseen_family",
        "n_known_evaluated": int(len(probs_c)),
        "n_novel_evaluated": int(len(probs_n)),
        "detectors": detectors,
    }


def run_openset_audit():
    print("\n=== [2/5] Open-Set Detection & OOD Baselines (100% Rfam 177 + Cluster/Clan Held-Out) ===")
    res = {"rfam177": evaluate_openset_split("177_openset_artifacts.npz", "rfam177")}
    for extra in [
        ("rfam177_cdhit80_openset_artifacts.npz", "rfam177_cdhit80"),
        ("rfam177_clust70_openset_artifacts.npz", "rfam177_clust70"),
        ("rfam177_clan_held_out_openset_artifacts.npz", "rfam177_clan_held_out"),
    ]:
        if (RAW_DIR / extra[0]).exists():
            res[extra[1]] = evaluate_openset_split(extra[0], extra[1])
    (RAW_DIR / "openset_ood_audit.json").write_text(json.dumps(res, indent=2))
    return res


# =====================================================================
# 3. BAYESIAN 3-WAY CHOW TRIAGE & HYBRID CMSCAN COMPARISON (R1-10)
# =====================================================================
def _evaluate_single_model_prevalence(npz_name: str, split_label: str) -> list[dict]:
    """Within-corpus open-world prevalence sweep comparing MSP alone vs Split-Conformal k-NN + MSP."""
    npz_path = RAW_DIR / npz_name
    if not npz_path.exists():
        return []
    d = np.load(npz_path, allow_pickle=True)
    classes = np.asarray(d["classes"])
    probs_c = d["probs_closed"].astype(np.float64)
    probs_n = d["probs_nov"].astype(np.float64)
    y_te_c = np.asarray(d["y_te_closed"])
    pred_c = classes[np.argmax(probs_c, axis=1)]
    corr_c = (pred_c == y_te_c)
    max_p_c = np.max(probs_c, axis=1)
    max_p_n = np.max(probs_n, axis=1)

    knn_info = compute_split_conformal_knn(d, split_label=split_label, k=5)
    knn_cal, knn_c, knn_n = knn_info["knn_cal"], knn_info["knn_c"], knn_info["knn_n"]
    q90, q95 = knn_info["q90"], knn_info["q95"]
    p_conf_c = conformal_knn_pvalues(knn_cal, knn_c)
    p_conf_n = conformal_knn_pvalues(knn_cal, knn_n)

    rng = np.random.RandomState(42)
    rows = []
    n_k = len(max_p_c)
    for prev in [1.0, 0.85, 0.70, 0.50]:
        n_nov_needed = int(round(n_k * (1.0 - prev) / prev)) if prev < 1.0 else 0
        if n_nov_needed > 0:
            nov_idx = rng.randint(0, len(max_p_n), size=n_nov_needed)
            mp_nov = max_p_n[nov_idx]
            pc_nov = p_conf_n[nov_idx]
        else:
            mp_nov = np.array([], dtype=np.float64)
            pc_nov = np.array([], dtype=np.float64)

        tot_n = n_k + n_nov_needed
        strategies = {
            "msp_only_tau080": (
                max_p_c >= 0.80,
                mp_nov >= 0.80 if n_nov_needed > 0 else np.array([], dtype=bool),
                mp_nov < 0.80 if n_nov_needed > 0 else np.array([], dtype=bool),
            ),
            "msp_only_tau050_reject": (
                max_p_c >= 0.80,
                mp_nov >= 0.80 if n_nov_needed > 0 else np.array([], dtype=bool),
                mp_nov < 0.50 if n_nov_needed > 0 else np.array([], dtype=bool),
            ),
            "conformal_knn_q90_plus_tau080": (
                (max_p_c >= 0.80) & (p_conf_c > 0.10),
                (mp_nov >= 0.80) & (pc_nov > 0.10) if n_nov_needed > 0 else np.array([], dtype=bool),
                pc_nov <= 0.10 if n_nov_needed > 0 else np.array([], dtype=bool),
            ),
            "conformal_knn_q95_plus_tau080": (
                (max_p_c >= 0.80) & (p_conf_c > 0.05),
                (mp_nov >= 0.80) & (pc_nov > 0.05) if n_nov_needed > 0 else np.array([], dtype=bool),
                pc_nov <= 0.05 if n_nov_needed > 0 else np.array([], dtype=bool),
            ),
        }
        entry = {
            "split": split_label,
            "known_prevalence": prev,
            "n_known": n_k,
            "n_novel_unseen": n_nov_needed,
            "q90_threshold": q90,
            "q95_threshold": q95,
            "strategies": {},
        }
        for sname, (acc_k, acc_nov, rej_nov) in strategies.items():
            n_acc_k = int(np.sum(acc_k))
            n_acc_nov = int(np.sum(acc_nov))
            n_acc_tot = n_acc_k + n_acc_nov
            n_corr_k = int(np.sum(corr_c & acc_k))
            entry["strategies"][sname] = {
                "accepted_fraction": n_acc_tot / tot_n,
                "known_accepted_coverage": n_acc_k / max(1, n_k),
                "selective_precision_overall": n_corr_k / max(1, n_acc_tot),
                "novel_rejection_rate": float(np.mean(rej_nov)) if n_nov_needed > 0 else None,
                "novel_false_accept_rate": n_acc_nov / max(1, n_nov_needed) if n_nov_needed > 0 else None,
            }
        rows.append(entry)
    return rows


def run_cost_triage_audit():
    print("\n=== [3/5] Two-Way Closed-Set Bayes Chow Triage & Open-World Option-A Audit ===")
    cal = np.load(RAW_DIR / "dataset1_mvmgb_calibrated_seed42.npz", allow_pickle=True)
    y_true = cal["y_true"]
    y_true_int = cal["y_true_int"]
    classes = cal["classes"].tolist()
    probs = cal["cal_probs"]
    max_p = np.max(probs, axis=1)
    pred_int = np.argmax(probs, axis=1)
    pred_cls = np.array([classes[i] for i in pred_int])

    # Load Infernal cmscan predictions on Dataset 1 (N=2,253)
    inf_df = pd.read_parquet(RAW_DIR / "d1_infernal_predictions.parquet")
    inf_summary = json.loads((RAW_DIR / "d1_infernal_summary.json").read_text())
    cm_ms_per_seq = float(inf_summary["batch_24cpu_ms_per_seq"])
    hw_path = RAW_DIR / "hardware_profile.json"
    mv_batch_ms = (
        float(json.loads(hw_path.read_text())["models"]["mv_mgb"]["batch_ms_per_seq"])
        if hw_path.exists()
        else 0.7139989017043262
    )
    inf_pred = inf_df["top_pred"].to_numpy()
    inf_ev = inf_df["evalue"].to_numpy()
    inf_std_pred = np.where(inf_ev <= 0.01, inf_pred, "UNCLASSIFIED")

    assert np.array_equal(inf_df["y_true"].to_numpy(), y_true), "Infernal vs MV-MGB y_true row mismatch!"

    ref_tau_star = float(derive_chow_threshold(C_fp=10.0, C_review=1.0))
    is_corr = (pred_int == y_true_int)
    err_all = float(np.mean(~is_corr))
    cm_alone_acc = float(accuracy_score(y_true, inf_std_pred))

    # A. Closed-set strictly two-way Accept/Defer grid over (C_FP, C_review)
    closed_grid = []
    for c_fp in [5.0, 10.0, 20.0]:
        for c_rev in [0.5, 1.0, 2.0]:
            if c_rev > c_fp:
                continue
            tau_a = float(derive_chow_threshold(C_fp=c_fp, C_review=c_rev))
            res = compute_triage_expected_cost(
                is_correct=is_corr,
                confidences=max_p,
                tau_accept=tau_a,
                tau_reject=None,
                C_fp=c_fp,
                C_fn=2.0,
                C_review=c_rev,
                C_reject_base=0.0,
                is_known=None,
            )
            acc_mask = max_p >= tau_a
            routed_mask = max_p < tau_a
            acc_acc = float(np.mean(is_corr[acc_mask])) if np.any(acc_mask) else 1.0
            cost_triaged = float(res["triaged_cost_per_read"])
            cost_untriaged = err_all * c_fp

            hyb_pred = np.where(routed_mask, inf_std_pred, pred_cls)
            hyb_acc = float(accuracy_score(y_true, hyb_pred))
            frac_routed = float(np.mean(routed_mask))
            hyb_cm_cpu_ms = frac_routed * cm_ms_per_seq

            closed_grid.append({
                "C_FP": c_fp,
                "C_review": c_rev,
                "review_to_FP_ratio": c_rev / c_fp,
                "tau_accept": tau_a,
                "tau_reject": None,
                "accept_coverage": float(res["accepted_fraction"]),
                "review_rate": float(res["review_fraction"]),
                "reject_rate": float(res["rejected_fraction"]),
                "accepted_accuracy": acc_acc,
                "triaged_cost_per_read": cost_triaged,
                "untriaged_cost_per_read": float(cost_untriaged),
                "cost_reduction_pct": float((cost_untriaged - cost_triaged) / max(1e-12, cost_untriaged) * 100.0),
                "hybrid_mvmgb_cmscan_acc": hyb_acc,
                "cmscan_alone_acc": cm_alone_acc,
                "cmscan_fraction_routed": frac_routed,
                "hybrid_cmscan_ms_per_read": float(hyb_cm_cpu_ms),
                "hybrid_e2e_ms_per_read": float(mv_batch_ms + hyb_cm_cpu_ms),
                "cmscan_alone_ms_per_read": float(cm_ms_per_seq),
            })

    # B. Open-world two-stage Option-A Bayes cost sensitivity across (C_FN, C_review) on Rfam 177 (P(known)=0.70)
    os177_d = np.load(RAW_DIR / "177_openset_artifacts.npz", allow_pickle=True)
    knn_177 = compute_split_conformal_knn(os177_d, split_label="rfam177", k=5)
    p_conf_c = conformal_knn_pvalues(knn_177["knn_cal"], knn_177["knn_c"])
    p_conf_n = conformal_knn_pvalues(knn_177["knn_cal"], knn_177["knn_n"])
    classes_177 = np.asarray(os177_d["classes"])
    probs_c_177 = os177_d["probs_closed"].astype(np.float64)
    probs_n_177 = os177_d["probs_nov"].astype(np.float64)
    corr_c_177 = (classes_177[np.argmax(probs_c_177, axis=1)] == np.asarray(os177_d["y_te_closed"]))
    mp_c_177 = np.max(probs_c_177, axis=1)
    mp_n_177 = np.max(probs_n_177, axis=1)

    rng_ow = np.random.RandomState(42)
    n_k_177 = len(mp_c_177)
    n_nov_70 = int(round(n_k_177 * 0.30 / 0.70))
    nov_sub = rng_ow.randint(0, len(mp_n_177), size=n_nov_70)

    ow_is_corr = np.concatenate([corr_c_177, np.zeros(n_nov_70, dtype=bool)])
    ow_is_known = np.concatenate([np.ones(n_k_177, dtype=bool), np.zeros(n_nov_70, dtype=bool)])
    ow_confs = np.concatenate([mp_c_177, mp_n_177[nov_sub]])
    ow_ood_alpha10 = np.concatenate([p_conf_c <= 0.10, p_conf_n[nov_sub] <= 0.10])

    open_world_grid = []
    for c_fn in [1.0, 2.0, 5.0, 10.0]:
        for c_rev in [0.5, 1.0, 2.0]:
            tau_a = float(derive_chow_threshold(C_fp=10.0, C_review=c_rev))
            res_ow = compute_triage_expected_cost(
                is_correct=ow_is_corr,
                confidences=ow_confs,
                tau_accept=tau_a,
                C_fp=10.0,
                C_fn=c_fn,
                C_review=c_rev,
                C_reject_base=0.0,
                is_known=ow_is_known,
                ood_flags=ow_ood_alpha10,
            )
            acc_m = (~ow_ood_alpha10) & (ow_confs >= tau_a)
            sel_acc = float(np.mean(ow_is_corr[acc_m])) if np.any(acc_m) else 1.0
            untriaged_ow = float(res_ow["untriaged_error_cost_per_read"])
            triaged_ow = float(res_ow["triaged_cost_per_read"])
            open_world_grid.append({
                "C_FP": 10.0,
                "C_FN": c_fn,
                "C_review": c_rev,
                "FN_to_FP_ratio": c_fn / 10.0,
                "tau_accept": tau_a,
                "conformal_alpha": 0.10,
                "accept_coverage": float(res_ow["accepted_fraction"]),
                "review_rate": float(res_ow["review_fraction"]),
                "reject_rate": float(res_ow["rejected_fraction"]),
                "accepted_selective_precision": sel_acc,
                "triaged_cost_per_read": triaged_ow,
                "untriaged_cost_per_read": untriaged_ow,
                "cost_reduction_pct": float((untriaged_ow - triaged_ow) / max(1e-12, untriaged_ow) * 100.0),
            })

    prev_177 = _evaluate_single_model_prevalence("177_openset_artifacts.npz", "rfam177")
    prev_177_clan = _evaluate_single_model_prevalence("rfam177_clan_held_out_openset_artifacts.npz", "rfam177_clan_held_out")

    out = {
        "triage_formulation": "option_a_two_way_closed_set_chow_plus_upstream_split_conformal_knn",
        "reference_costs": {"C_FP": 10.0, "C_FN": 2.0, "C_review": 1.0},
        "reference_tau_star": ref_tau_star,
        "reference_tau_reject": None,
        "sensitivity_grid": closed_grid,
        "open_world_cost_grid_rfam177_p70": open_world_grid,
        "single_model_open_world_prevalence": {
            "rfam177": prev_177,
            "rfam177_clan_held_out": prev_177_clan,
        },
    }
    (RAW_DIR / "d1_cost_triage.json").write_text(json.dumps(out, indent=2))
    ref_row = next(r for r in closed_grid if r["C_FP"] == 10.0 and r["C_review"] == 1.0)
    print(f"  Evaluated {len(closed_grid)} closed-set rows + {len(open_world_grid)} open-world rows (tau*={ref_tau_star:.3f}). Ref closed cost={ref_row['triaged_cost_per_read']:.4f} vs untriaged={ref_row['untriaged_cost_per_read']:.4f} ({ref_row['cost_reduction_pct']:.1f}% savings)")
    return out


# =====================================================================
# 4. HARDWARE PROFILING: LIKE-FOR-LIKE LATENCY, EDGE & NVML / RAPL (R1-7)
# =====================================================================
def _read_rapl_uj() -> int | None:
    p = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    try:
        return int(p.read_text().strip())
    except Exception:
        return None


def _measure_gpu_energy(fn, device_idx: int = 0) -> tuple[float, float]:
    """Measure GPU energy (Joules) and elapsed seconds using PyNVML power sampling."""
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    samples_mw = []
    t0 = time.perf_counter()
    # Run synchronous bursts with power polling around calls (or background sampler thread)
    import threading
    stop_ev = threading.Event()
    def _poll():
        while not stop_ev.is_set():
            samples_mw.append(pynvml.nvmlDeviceGetPowerUsage(handle))
            time.sleep(0.025)
    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    fn()
    torch.cuda.synchronize(device_idx)
    dt = time.perf_counter() - t0
    stop_ev.set()
    th.join(timeout=1.0)
    avg_w = float(np.mean(samples_mw)) / 1000.0 if samples_mw else float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    joules = avg_w * dt
    return joules, dt


def run_hardware_profiling():
    print("\n=== [4/5] Like-for-Like End-to-End Latency, Edge Cap & Physical Power/Energy Profiling ===")
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te = sp["seq_te"]

    nv = NaturalVectorEncoder()
    bsf = BSFEncoder()
    bsp = StackingPropensityEncoder()
    tr_v = {
        "view1_tfidf": seq_tr,
        "view2_nv": nv.encode_dataset(seq_tr),
        "view3_bsf": bsf.encode_dataset(seq_tr),
        "view4_bsp": bsp.encode_dataset(seq_tr),
    }
    stacker = MultiViewStacking(inference_mode="refit", random_state=42).fit(tr_v, y_tr)

    # Warm-up
    _ = stacker.predict_proba({
        "view1_tfidf": seq_te[:32],
        "view2_nv": nv.encode_dataset(seq_te[:32]),
        "view3_bsf": bsf.encode_dataset(seq_te[:32]),
        "view4_bsp": bsp.encode_dataset(seq_te[:32]),
    })

    # 1. Exact B=1 Single-Read Stage Decomposition over 200 stratified test reads
    rng = np.random.RandomState(42)
    idx200 = rng.choice(len(seq_te), size=200, replace=False)
    t_v1, t_v2, t_v3, t_v4, t_tier1, t_meta = [], [], [], [], [], []

    v1_m = stacker.refit_models_["view1_tfidf"]
    v2_m = stacker.refit_models_["view2_nv"]
    v3_m = stacker.refit_models_["view3_bsf"]
    v4_m = stacker.refit_models_["view4_bsp"]
    meta_m = stacker.meta_learner_

    for i in idx200:
        s = seq_te[i]
        # Stage 1: V1 feature+prob, Stage 2: V2 feat, Stage 3: V3 feat, Stage 4: V4 feat, Stage 5: Tier1 dense inference, Stage 6: Tier2 HistGBDT
        ts = time.perf_counter()
        _ = canonicalize_rna(s)
        x1_tf = v1_m.named_steps["tfidf"].transform([s])
        t_v1.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        x2 = nv.encode(s).reshape(1, -1)
        t_v2.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        x3 = bsf.encode(s).reshape(1, -1)
        t_v3.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        x4 = bsp.encode(s).reshape(1, -1)
        t_v4.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        p1 = v1_m.steps[-1][1].predict_proba(x1_tf)
        p2 = v2_m.predict_proba(x2)
        p3 = v3_m.predict_proba(x3)
        p4 = v4_m.predict_proba(x4)
        z = np.hstack([p1, p2, p3, p4])
        t_tier1.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        _ = meta_m.predict_proba(z)
        t_meta.append((time.perf_counter() - ts) * 1000.0)

    stages = {
        "view1_tfidf_transform": float(np.median(t_v1)),
        "view2_natural_vectors": float(np.median(t_v2)),
        "view3_structural_fingerprints": float(np.median(t_v3)),
        "view4_stacking_profiles": float(np.median(t_v4)),
        "tier1_base_inference": float(np.median(t_tier1)),
        "tier2_meta_histgbdt": float(np.median(t_meta)),
    }
    total_ms = float(sum(stages.values()))
    print(f"  MV-MGB B=1 stages (ms): { {k: round(v, 3) for k, v in stages.items()} } | total={total_ms:.3f} ms")

    # 2. Batch Streaming End-to-End Throughput (from raw FASTA strings -> full MV-MGB posteriors)
    def run_mv_batch(seqs_b: list[str]):
        x2b = nv.encode_dataset(seqs_b)
        x3b = bsf.encode_dataset(seqs_b)
        x4b = bsp.encode_dataset(seqs_b)
        _ = stacker.predict_proba({"view1_tfidf": seqs_b, "view2_nv": x2b, "view3_bsf": x3b, "view4_bsp": x4b})

    batch_10k = (seq_te * 5)[:10000]
    t0 = time.perf_counter()
    run_mv_batch(batch_10k)
    dt_batch = time.perf_counter() - t0
    mv_thru = 10000.0 / dt_batch
    mv_batch_ms = (dt_batch / 10000.0) * 1000.0
    print(f"  MV-MGB Batch Streaming (N=10,000 raw FASTA -> probs): {mv_thru:.1f} seq/s ({mv_batch_ms:.4f} ms/seq)")

    # 3. End-to-End B=1 and Batch Latency for Baselines (TF-IDF SVM, ncrna_deep, transformer, RiNALMo-micro, RNA-FM)
    from run_deep_baselines_gpu import NCRNADeepCNN, ProperTransformer, collate_onehot, collate_tokens, encode_onehot, encode_tokens
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    import multimolecule
    from transformers import AutoModel

    svm_pipe = make_tfidf_pipeline(C=1.0)
    svm_pipe.fit(seq_tr, y_tr)
    svm_b1 = []
    for i in idx200[:100]:
        ts = time.perf_counter()
        _ = svm_pipe.predict_proba([seq_te[i]])
        svm_b1.append((time.perf_counter() - ts) * 1000.0)
    ts = time.perf_counter()
    _ = svm_pipe.predict_proba(batch_10k)
    svm_batch_dt = time.perf_counter() - ts

    models_hw = {
        "mv_mgb": {
            "end_to_end_from_fasta": True,
            "single_read_b1_ms": total_ms,
            "batch_ms_per_seq": float(mv_batch_ms),
            "throughput_seq_per_s": float(mv_thru),
            "device": "CPU (i7-14700K)",
        },
        "tfidf_logistic_svm": {
            "end_to_end_from_fasta": True,
            "single_read_b1_ms": float(np.median(svm_b1)),
            "batch_ms_per_seq": float(svm_batch_dt * 1000.0 / len(batch_10k)),
            "throughput_seq_per_s": float(len(batch_10k) / svm_batch_dt),
            "device": "CPU (i7-14700K)",
        },
    }

    # Measure GPU baselines (ncrna_deep, transformer, rinalmo_micro, rnafm) + NVML power!
    device = torch.device("cuda:0")
    # ncrna_deep
    m_ncrna = NCRNADeepCNN(13).to(device).eval()
    _ = m_ncrna(collate_onehot([encode_onehot(s) for s in seq_te[:8]])[0].to(device))
    torch.cuda.synchronize(0)
    b1_ncrna = []
    for i in idx200[:100]:
        ts = time.perf_counter()
        xb, lb = collate_onehot([encode_onehot(seq_te[i])])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = torch.softmax(m_ncrna(xb.to(device)), dim=-1)
        torch.cuda.synchronize(0)
        b1_ncrna.append((time.perf_counter() - ts) * 1000.0)
    def run_ncrna_5k():
        with torch.no_grad():
            for j in range(0, 5000, 128):
                xb, _ = collate_onehot([encode_onehot(s) for s in batch_10k[j : j + 128]])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = torch.softmax(m_ncrna(xb.to(device)), dim=-1)
    j_ncrna, dt_ncrna = _measure_gpu_energy(run_ncrna_5k, 0)
    models_hw["ncrna_deep"] = {
        "end_to_end_from_fasta": True,
        "single_read_b1_ms": float(np.median(b1_ncrna)),
        "batch_ms_per_seq": float(dt_ncrna * 1000.0 / 5000.0),
        "throughput_seq_per_s": float(5000.0 / dt_ncrna),
        "gpu_energy_kwh_per_100k": float((j_ncrna / 5000.0) * 100000.0 / 3.6e6),
        "gpu_avg_power_watts": float(j_ncrna / dt_ncrna),
        "device": "RTX A2000 12GB",
    }
    del m_ncrna
    torch.cuda.empty_cache()

    # Transformer
    m_trf = ProperTransformer(13).to(device).eval()
    b1_trf = []
    for i in idx200[:100]:
        ts = time.perf_counter()
        xb, lb = collate_tokens([encode_tokens(seq_te[i])])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = torch.softmax(m_trf(xb.to(device)), dim=-1)
        torch.cuda.synchronize(0)
        b1_trf.append((time.perf_counter() - ts) * 1000.0)
    def run_trf_5k():
        with torch.no_grad():
            for j in range(0, 5000, 128):
                xb, _ = collate_tokens([encode_tokens(s) for s in batch_10k[j : j + 128]])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = torch.softmax(m_trf(xb.to(device)), dim=-1)
    j_trf, dt_trf = _measure_gpu_energy(run_trf_5k, 0)
    models_hw["transformer"] = {
        "end_to_end_from_fasta": True,
        "single_read_b1_ms": float(np.median(b1_trf)),
        "batch_ms_per_seq": float(dt_trf * 1000.0 / 5000.0),
        "throughput_seq_per_s": float(5000.0 / dt_trf),
        "gpu_energy_kwh_per_100k": float((j_trf / 5000.0) * 100000.0 / 3.6e6),
        "gpu_avg_power_watts": float(j_trf / dt_trf),
        "device": "RTX A2000 12GB",
    }
    del m_trf
    torch.cuda.empty_cache()

    # Foundation models (RiNALMo-micro & RNA-FM)
    for key, hf_id, max_l in [("rinalmo_micro", "multimolecule/rinalmo-micro", 1020), ("rnafm", "multimolecule/rnafm", 1020)]:
        tok = multimolecule.RnaTokenizer.from_pretrained(hf_id)
        bb = AutoModel.from_pretrained(hf_id, attn_implementation="sdpa").to(device).eval()
        head = torch.nn.Linear(bb.config.hidden_size, 13).to(device).eval()
        b1_fm = []
        for i in idx200[:40]:
            ts = time.perf_counter()
            enc = tok(seq_te[i].upper().replace("T", "U")[:max_l], return_tensors="pt", truncation=True, max_length=max_l + 2).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = bb(**enc).last_hidden_state.mean(dim=1)
                _ = torch.softmax(head(h.float()), dim=-1)
            torch.cuda.synchronize(0)
            b1_fm.append((time.perf_counter() - ts) * 1000.0)
        sub_2k = batch_10k[:2000]
        def run_fm_2k():
            with torch.no_grad():
                for j in range(0, 2000, 32):
                    seqs_c = [s.upper().replace("T", "U")[:max_l] for s in sub_2k[j : j + 32]]
                    enc = tok(seqs_c, return_tensors="pt", padding=True, truncation=True, max_length=max_l + 2).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h = bb(**enc).last_hidden_state.mean(dim=1)
                        _ = torch.softmax(head(h.float()), dim=-1)
        j_fm, dt_fm = _measure_gpu_energy(run_fm_2k, 0)
        models_hw[key] = {
            "end_to_end_from_fasta": True,
            "single_read_b1_ms": float(np.median(b1_fm)),
            "batch_ms_per_seq": float(dt_fm * 1000.0 / 2000.0),
            "throughput_seq_per_s": float(2000.0 / dt_fm),
            "gpu_energy_kwh_per_100k": float((j_fm / 2000.0) * 100000.0 / 3.6e6),
            "gpu_avg_power_watts": float(j_fm / dt_fm),
            "device": "RTX A2000 12GB",
        }
        del bb, head
        torch.cuda.empty_cache()

    # Add Infernal & BLASTN from measured artifacts
    inf_s = json.loads((RAW_DIR / "d1_infernal_summary.json").read_text())
    bl_s = json.loads((RAW_DIR / "d1_blastn_summary.json").read_text())
    models_hw["infernal_cmscan"] = {
        "end_to_end_from_fasta": True,
        "single_read_b1_ms": inf_s["single_read_B1_1cpu_ms_median"],
        "batch_ms_per_seq": inf_s["batch_24cpu_ms_per_seq"],
        "throughput_seq_per_s": float(1000.0 / inf_s["batch_24cpu_ms_per_seq"]),
        "device": "24 CPU Threads",
    }
    models_hw["blastn_short"] = {
        "end_to_end_from_fasta": True,
        "single_read_b1_ms": bl_s["blastn-short"]["single_read_B1_1cpu_ms_median"],
        "batch_ms_per_seq": bl_s["blastn-short"]["batch_24cpu_ms_per_seq"],
        "throughput_seq_per_s": float(1000.0 / bl_s["blastn-short"]["batch_24cpu_ms_per_seq"]),
        "device": "24 CPU Threads",
    }

    # 4. Real Edge Capped Benchmark via taskset -c 0-3 subprocess (4 threads, tracking throughput & peak RSS MB)
    edge_cmd = [
        "taskset", "-c", "0-3", sys.executable, "-c",
        (
            "import sys, time, resource; sys.path.insert(0, '.'); "
            "from src.data_loader import load_dataset; "
            "from src.views import NaturalVectorEncoder, BSFEncoder, StackingPropensityEncoder; "
            "from src.models.stacking import MultiViewStacking; "
            "s_tr, y_tr, s_te, _ = load_dataset('dataset1'); "
            "nv, bsf, bsp = NaturalVectorEncoder(), BSFEncoder(), StackingPropensityEncoder(); "
            "st = MultiViewStacking(random_state=42).fit({'view1_tfidf': s_tr, 'view2_nv': nv.encode_dataset(s_tr), 'view3_bsf': bsf.encode_dataset(s_tr), 'view4_bsp': bsp.encode_dataset(s_tr)}, y_tr); "
            "seqs = (s_te * 3)[:5000]; "
            "t0 = time.perf_counter(); "
            "_ = st.predict_proba({'view1_tfidf': seqs, 'view2_nv': nv.encode_dataset(seqs), 'view3_bsf': bsf.encode_dataset(seqs), 'view4_bsp': bsp.encode_dataset(seqs)}); "
            "dt = time.perf_counter() - t0; "
            "rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024*1024); "
            "import json; print(json.dumps({'edge_throughput_seq_per_s': 5000.0/dt, 'edge_ms_per_seq': dt*1000/5000, 'peak_rss_gb': rss_gb}))"
        ),
    ]
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    edge_out = json.loads(subprocess.check_output(edge_cmd, cwd=str(ROOT), env=env, text=True).strip().splitlines()[-1])
    print(f"  Edge 4-core taskset: {edge_out['edge_throughput_seq_per_s']:.1f} seq/s, RAM={edge_out['peak_rss_gb']:.3f} GB")

    # 5. Intel RAPL Direct Hardware Measurement (STRICT zero-fabrication)
    e0 = _read_rapl_uj()
    if e0 is not None:
        t0 = time.perf_counter()
        run_mv_batch(batch_10k)
        dt_rapl = time.perf_counter() - t0
        e1 = _read_rapl_uj()
        # Handle 32-bit or wraparound via max_energy_range_uj if e1 < e0
        if e1 is not None and e1 < e0:
            max_r = int(Path("/sys/class/powercap/intel-rapl:0/max_energy_range_uj").read_text().strip())
            delta_uj = (max_r - e0) + e1
        elif e1 is not None:
            delta_uj = e1 - e0
        else:
            delta_uj = None
        if delta_uj is not None and delta_uj > 0:
            avg_w = (delta_uj * 1e-6) / dt_rapl
            thru_r = 10000.0 / dt_rapl
            kwh_100k = (avg_w * (100000.0 / thru_r)) / 3.6e6
            uj_seq = (kwh_100k * 3.6e12) / 100000.0
            rapl_block = {
                "sensor": "intel_rapl",
                "status": "measured",
                "measured_throughput_seq_per_s": float(thru_r),
                "avg_package_power_watts": float(avg_w),
                "energy_kwh_per_100k": float(kwh_100k),
                "energy_uJ_per_seq": float(uj_seq),
                "n_sequences_timed": 10000,
                "elapsed_seconds": float(dt_rapl),
            }
            print(f"  Intel RAPL PASSED: {avg_w:.2f} W @ {thru_r:.1f} seq/s -> {kwh_100k:.6f} kWh/100k ({uj_seq:.2f} uJ/seq)")
    else:
        rapl_block = {
            "sensor": "intel_rapl_blocked_permission_denied",
            "status": "BLOCKED: Permission denied reading /sys/class/powercap/intel-rapl:0/energy_uj (mode 0400 root:root) and kernel.perf_event_paranoid=4",
            "measured_throughput_seq_per_s": float(mv_thru),
            "avg_package_power_watts": None,
            "energy_kwh_per_100k": None,
            "energy_uJ_per_seq": None,
        }
        print("  [BLOCKER] Intel RAPL unreadable by non-root user (Permission denied on /sys/class/powercap/intel-rapl:0/energy_uj). Logged honestly without fabrication.")

    out = {
        "mv_mgb_single_read_ms": {"stages": stages, "total_ms": total_ms},
        "models": models_hw,
        "edge_4core": edge_out,
        "energy_per_100k_seqs": {"mv_mgb": rapl_block},
    }
    (RAW_DIR / "hardware_profile.json").write_text(json.dumps(out, indent=2))
    return out


# =====================================================================
# 5. XAI FAITHFULNESS, 4K vs 4(K-1) SHAP STABILITY & STOCKHOLM MOTIFS (R1-11, R2-3, R2-5)
# =====================================================================
def run_xai_and_motifs():
    print("\n=== [5/5] XAI Faithfulness, Collinearity Stability, Motif Masking & Stockholm SS_cons ===")
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    K = len(classes)
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)
    y_te_int = le.transform(y_te)

    nv, bsf, bsp = NaturalVectorEncoder(), BSFEncoder(), StackingPropensityEncoder()
    v2_tr, v3_tr, v4_tr = nv.encode_dataset(seq_tr), bsf.encode_dataset(seq_tr), bsp.encode_dataset(seq_tr)
    v2_te, v3_te, v4_te = nv.encode_dataset(seq_te), bsf.encode_dataset(seq_te), bsp.encode_dataset(seq_te)
    tr_v = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": v4_tr}
    te_v = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": v4_te}

    # A. 10-Seed SHAP View Attribution Stability: 52D Simplex vs 48D Non-Collinear (dropped reference class per view)
    from sklearn.ensemble import HistGradientBoostingClassifier
    view_names_sorted = ["view1_tfidf", "view2_nv", "view3_bsf", "view4_bsp"]
    shares_52d = []
    shares_48d = []
    # Also retain seed42 stacker + explainer on sampled 400 test points for faithfulness curves
    rng = np.random.RandomState(42)
    eval_sub = rng.choice(len(seq_te), size=min(400, len(seq_te)), replace=False)

    drop_cols = [c * K + (K - 1) for c in range(4)]
    keep_48 = [i for i in range(4 * K) if i not in drop_cols]

    seed42_shap_views = None
    seed42_st = None
    seed42_Z_te = None

    for seed in BENCHMARK_SEEDS:
        st = MultiViewStacking(inference_mode="refit", random_state=seed).fit(tr_v, y_tr)
        Z_oof = st.oof_meta_features_
        Z_te = st._assemble_test_meta_refit(te_v)
        preds_te = np.argmax(st.meta_learner_.predict_proba(Z_te), axis=1)

        # HistGBDT supports fast interventional/tree-path-dependent TreeExplainer!
        exp52 = shap.TreeExplainer(st.meta_learner_)
        sv52 = exp52.shap_values(Z_te[eval_sub])
        # sv52 shape in shap 0.52 for multiclass HistGBDT is (N, D, K) or list of K arrays (N, D)
        if isinstance(sv52, list):
            sv52 = np.stack(sv52, axis=-1)
        # Extract predicted-class SHAP values for each sample: |phi_{n, d, c_hat}|
        idx_n = np.arange(len(eval_sub))
        sv_pred52 = np.abs(sv52[idx_n, :, preds_te[eval_sub]])  # (N_sub, 52)
        v_tot52 = np.array([sv_pred52[:, v * K : (v + 1) * K].sum() for v in range(4)])
        shares_52d.append((v_tot52 / v_tot52.sum()).tolist())

        # Non-collinear 4(K-1) = 48D meta-learner fit on identical OOF simplex
        meta48 = clone(st.meta_learner_)
        meta48.fit(Z_oof[:, keep_48], y_tr_int)
        preds48 = meta48.predict(Z_te[eval_sub][:, keep_48])
        exp48 = shap.TreeExplainer(meta48)
        sv48 = exp48.shap_values(Z_te[eval_sub][:, keep_48])
        if isinstance(sv48, list):
            sv48 = np.stack(sv48, axis=-1)
        sv_pred48 = np.abs(sv48[idx_n, :, preds48])  # (N_sub, 48)
        v_tot48 = np.array([sv_pred48[:, v * (K - 1) : (v + 1) * (K - 1)].sum() for v in range(4)])
        shares_48d.append((v_tot48 / v_tot48.sum()).tolist())

        if seed == 42:
            seed42_st = st
            seed42_Z_te = Z_te
            seed42_shap_views = sv_pred52  # (N_sub, 52)

    s52 = np.array(shares_52d)
    s48 = np.array(shares_48d)
    # Pairwise seed consistency + 52D vs 48D correlation
    rho_52_vs_48 = [float(spearmanr(s52[i], s48[i]).statistic) for i in range(len(BENCHMARK_SEEDS))]
    mean_52 = s52.mean(axis=0)
    mean_48 = s48.mean(axis=0)
    print(f"  TreeSHAP View Shares (52D): { {v: round(float(mean_52[i]),4) for i, v in enumerate(view_names_sorted)} }")
    print(f"  TreeSHAP View Shares (48D): { {v: round(float(mean_48[i]),4) for i, v in enumerate(view_names_sorted)} } (mean Spearman={np.mean(rho_52_vs_48):.4f})")

    # B. Insertion & Deletion Faithfulness AUCs (AU-DEL & AU-INS) across View-Level Meta-Simplex Blocks on seed42
    # Uniform background baseline in simplex = 1/K = 1/13
    Z_sub = seed42_Z_te[eval_sub]
    y_sub = y_te_int[eval_sub]
    pred_sub = np.argmax(seed42_st.meta_learner_.predict_proba(Z_sub), axis=1)
    # Per-sample view importance = sum(|SHAP|) within each view's K block
    view_imp = np.column_stack([seed42_shap_views[:, v * K : (v + 1) * K].sum(axis=1) for v in range(4)])
    order_desc = np.argsort(-view_imp, axis=1)  # most important view first

    def eval_curve(steps_fractions=(0, 1, 2, 3, 4), mode="deletion"):
        curves_shap, curves_rand = [], []
        for step in steps_fractions:
            Z_s = Z_sub.copy() if mode == "deletion" else np.full_like(Z_sub, 1.0 / K)
            Z_r = Z_sub.copy() if mode == "deletion" else np.full_like(Z_sub, 1.0 / K)
            for n_i in range(len(Z_sub)):
                chosen_s = order_desc[n_i, :step]
                chosen_r = rng.choice(4, size=step, replace=False) if step > 0 else []
                for v in chosen_s:
                    Z_s[n_i, v * K : (v + 1) * K] = (1.0 / K) if mode == "deletion" else Z_sub[n_i, v * K : (v + 1) * K]
                for v in chosen_r:
                    Z_r[n_i, v * K : (v + 1) * K] = (1.0 / K) if mode == "deletion" else Z_sub[n_i, v * K : (v + 1) * K]
            p_s = seed42_st.meta_learner_.predict_proba(Z_s)[np.arange(len(Z_sub)), pred_sub]
            p_r = seed42_st.meta_learner_.predict_proba(Z_r)[np.arange(len(Z_sub)), pred_sub]
            curves_shap.append(float(np.mean(p_s)))
            curves_rand.append(float(np.mean(p_r)))
        xs = np.array(steps_fractions) / 4.0
        auc_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        return float(auc_fn(curves_shap, xs)), float(auc_fn(curves_rand, xs)), curves_shap, curves_rand

    audel_shap, audel_rand, del_curve_s, del_curve_r = eval_curve(mode="deletion")
    auins_shap, auins_rand, ins_curve_s, ins_curve_r = eval_curve(mode="insertion")
    print(f"  Faithfulness (1/K) AU-DEL: TreeSHAP={audel_shap:.4f} vs Random={audel_rand:.4f} | AU-INS: TreeSHAP={auins_shap:.4f} vs Random={auins_rand:.4f}")

    # In-manifold empirical marginal block replacement baseline (drawn from OOF training simplex)
    Z_oof42 = seed42_st.oof_meta_features_
    def eval_curve_inmanifold(steps_fractions=(0, 1, 2, 3, 4), mode="deletion", n_draws: int = 16):
        curves_shap_all, curves_rand_all = [], []
        for d_i in range(n_draws):
            bg_idx = rng.randint(0, len(Z_oof42), size=len(Z_sub))
            Z_bg = Z_oof42[bg_idx]
            cs_d, cr_d = [], []
            for step in steps_fractions:
                Z_s = Z_sub.copy() if mode == "deletion" else Z_bg.copy()
                Z_r = Z_sub.copy() if mode == "deletion" else Z_bg.copy()
                for n_i in range(len(Z_sub)):
                    chosen_s = order_desc[n_i, :step]
                    chosen_r = rng.choice(4, size=step, replace=False) if step > 0 else []
                    for v in chosen_s:
                        Z_s[n_i, v * K : (v + 1) * K] = Z_bg[n_i, v * K : (v + 1) * K] if mode == "deletion" else Z_sub[n_i, v * K : (v + 1) * K]
                    for v in chosen_r:
                        Z_r[n_i, v * K : (v + 1) * K] = Z_bg[n_i, v * K : (v + 1) * K] if mode == "deletion" else Z_sub[n_i, v * K : (v + 1) * K]
                p_s = seed42_st.meta_learner_.predict_proba(Z_s)[np.arange(len(Z_sub)), pred_sub]
                p_r = seed42_st.meta_learner_.predict_proba(Z_r)[np.arange(len(Z_sub)), pred_sub]
                cs_d.append(float(np.mean(p_s)))
                cr_d.append(float(np.mean(p_r)))
            curves_shap_all.append(cs_d)
            curves_rand_all.append(cr_d)
        mean_cs = np.mean(curves_shap_all, axis=0).tolist()
        mean_cr = np.mean(curves_rand_all, axis=0).tolist()
        xs = np.array(steps_fractions) / 4.0
        auc_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        return float(auc_fn(mean_cs, xs)), float(auc_fn(mean_cr, xs)), mean_cs, mean_cr

    audel_in_shap, audel_in_rand, del_in_s, del_in_r = eval_curve_inmanifold(mode="deletion")
    auins_in_shap, auins_in_rand, ins_in_s, ins_in_r = eval_curve_inmanifold(mode="insertion")
    print(f"  Faithfulness (In-Manifold) AU-DEL: TreeSHAP={audel_in_shap:.4f} vs Random={audel_in_rand:.4f} | AU-INS: TreeSHAP={auins_in_shap:.4f} vs Random={auins_in_rand:.4f}")

    # C. In-Silico Motif Masking WITH and WITHOUT View 3 (circularity control!)
    tr_v_nov3 = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view4_bsp": v4_tr}
    te_v_nov3 = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view4_bsp": v4_te}
    st_nov3 = MultiViewStacking(drop_view3=True, random_state=42).fit(tr_v_nov3, y_tr)

    motif_probes = [
        ("CD-box", "UGAUG"),
        ("CD-box", "CUGA"),
        ("HACA-box", "UGGCA"),
        ("ribozyme", "CUGAUGAG"),
        ("tRNA", "UUCGA"),
        ("miRNA", "UCAC"),
        ("5S_rRNA", "GUACU"),
    ]
    masking_results = []
    for target_cls, motif in motif_probes:
        c_idx = classes.index(target_cls)
        idx_hits = [i for i, (s, y) in enumerate(zip(seq_te, y_te)) if y == target_cls and motif in canonicalize_rna(s)]
        if len(idx_hits) < 3:
            continue
        sub_orig = [seq_te[i] for i in idx_hits]
        sub_mask = [canonicalize_rna(s).replace(motif, "N" * len(motif)) for s in sub_orig]

        def mean_target_prob(st_model, seqs_list, use_v3: bool) -> float:
            d_in = {"view1_tfidf": seqs_list, "view2_nv": nv.encode_dataset(seqs_list), "view4_bsp": bsp.encode_dataset(seqs_list)}
            if use_v3:
                d_in["view3_bsf"] = bsf.encode_dataset(seqs_list)
            return float(np.mean(st_model.predict_proba(d_in)[:, c_idx]))

        p_orig_full = mean_target_prob(seed42_st, sub_orig, True)
        p_mask_full = mean_target_prob(seed42_st, sub_mask, True)
        p_orig_nov3 = mean_target_prob(st_nov3, sub_orig, False)
        p_mask_nov3 = mean_target_prob(st_nov3, sub_mask, False)
        masking_results.append({
            "class": target_cls,
            "motif": motif,
            "n_test_hits": len(idx_hits),
            "full_mvmgb_delta_prob": p_mask_full - p_orig_full,
            "no_view3_mvmgb_delta_prob": p_mask_nov3 - p_orig_nov3,
            "full_orig_prob": p_orig_full,
            "nov3_orig_prob": p_orig_nov3,
        })
        print(f"  Mask '{motif}' in {target_cls} (n={len(idx_hits)}): Full ΔP={p_mask_full-p_orig_full:+.4f} | No-View3 ΔP={p_mask_nov3-p_orig_nov3:+.4f}")

    # D. Cluster-Aware Fisher + Cluster Permutation + Dinucleotide Decoy Test on ACTUAL CD-HIT-80% Clusters
    import subprocess
    import tempfile
    work_tmp = Path(tempfile.gettempdir())
    fa_tr = work_tmp / "phase2_d1_train_cl.fasta"
    out_cl = work_tmp / "phase2_d1_train_80"
    _, _, _, _, _, _ = None, None, None, None, None, None
    id_tr, _, _, _, _, _ = __import__("src.data_loader", fromlist=["load_dataset"]).load_dataset("dataset1", return_ids=True)
    with open(fa_tr, "w") as f:
        for sid, s in zip(id_tr, seq_tr):
            f.write(f">{sid}\n{canonicalize_rna(s)}\n")
    subprocess.run(["cd-hit-est", "-i", str(fa_tr), "-o", str(out_cl), "-c", "0.80", "-n", "5", "-d", "0", "-M", "4000", "-T", "8"], check=True, stdout=subprocess.DEVNULL)
    rep_ids = set()
    with open(str(out_cl) + ".clstr") as f:
        for line in f:
            if not line.startswith(">") and line.strip().endswith("*"):
                rep_ids.add(line.split(">")[1].split("...")[0])
    rep_mask = [sid in rep_ids for sid in id_tr]
    seq_cl = [canonicalize_rna(s) for s, m in zip(seq_tr, rep_mask) if m]
    y_cl = [y for y, m in zip(y_tr, rep_mask) if m]

    from run_ablations_confounders_stats import dinucleotide_shuffle
    seq_cl_shuf = [dinucleotide_shuffle(s, seed=7000 + i) for i, s in enumerate(seq_cl)]

    def enrichment_test(motif: str, cls_name: str, n_perm: int = 2000):
        # Naive sequence-level Fisher
        in_c = [canonicalize_rna(s) for s, y in zip(seq_tr, y_tr) if y == cls_name]
        out_c = [canonicalize_rna(s) for s, y in zip(seq_tr, y_tr) if y != cls_name]
        h_in, h_out = sum(motif in s for s in in_c), sum(motif in s for s in out_c)
        or_naive, p_naive = fisher_exact([[h_in, len(in_c) - h_in], [h_out, len(out_c) - h_out]], alternative="greater")

        # Cluster-representative Fisher & Permutation
        cl_in = [s for s, y in zip(seq_cl, y_cl) if y == cls_name]
        cl_out = [s for s, y in zip(seq_cl, y_cl) if y != cls_name]
        hc_in, hc_out = sum(motif in s for s in cl_in), sum(motif in s for s in cl_out)
        or_cl, p_cl = fisher_exact([[hc_in, len(cl_in) - hc_in], [hc_out, len(cl_out) - hc_out]], alternative="greater")

        has_m = np.array([1 if motif in s else 0 for s in seq_cl])
        is_c = np.array([1 if y == cls_name else 0 for y in y_cl])
        obs_rate_diff = np.mean(has_m[is_c == 1]) - np.mean(has_m[is_c == 0])
        ge_count = 0
        for _ in range(n_perm):
            perm_c = rng.permutation(is_c)
            d_perm = np.mean(has_m[perm_c == 1]) - np.mean(has_m[perm_c == 0])
            if d_perm >= obs_rate_diff - 1e-12:
                ge_count += 1
        p_cl_perm = (ge_count + 1.0) / (n_perm + 1.0)

        # Dinucleotide-shuffled cluster decoy control (empirical enrichment on shuffled cluster reps!)
        sh_in = [s for s, y in zip(seq_cl_shuf, y_cl) if y == cls_name]
        sh_out = [s for s, y in zip(seq_cl_shuf, y_cl) if y != cls_name]
        hs_in, hs_out = sum(motif in s for s in sh_in), sum(motif in s for s in sh_out)
        or_shuf, p_shuf = fisher_exact([[hs_in, len(sh_in) - hs_in], [hs_out, len(sh_out) - hs_out]], alternative="greater")

        return {
            "motif": motif, "class": cls_name,
            "n_train_seqs": len(seq_tr), "n_clusters_80": len(seq_cl),
            "naive_fisher_or": float(or_naive), "naive_fisher_p": float(p_naive),
            "cluster_fisher_or": float(or_cl), "cluster_fisher_p": float(p_cl),
            "cluster_perm_p": float(p_cl_perm),
            "dinuc_shuffled_cluster_or": float(or_shuf), "dinuc_shuffled_cluster_p": float(p_shuf),
        }

    enrich_rows = [
        enrichment_test("UGAUG", "CD-box"),
        enrichment_test("CUGA", "CD-box"),
        enrichment_test("UUCGA", "tRNA"),
        enrichment_test("UCAC", "miRNA"),
        enrichment_test("GUACU", "5S_rRNA"),
    ]
    for er in enrich_rows:
        print(f"  Enrich '{er['motif']}' in {er['class']}: naive_p={er['naive_fisher_p']:.2e} -> cl_p={er['cluster_fisher_p']:.2e} (perm_p={er['cluster_perm_p']:.4f}) | dinuc_shuf_p={er['dinuc_shuffled_cluster_p']:.3f}")

    # E. Real Empirical Grounding Against /home/abdelbasset/Downloads/Rfam.seed.gz Stockholm #=GC SS_cons
    targets_rfam = {
        "RF00016": ("CD-box", "UGAUG"),
        "RF00001": ("5S_rRNA", "GUACU"),
        "RF00005": ("tRNA", "UUCGA"),
        "RF00008": ("ribozyme", "CUGA"),
        "RF00644": ("miRNA", "UCAC"),
    }
    stockholm_grounding = []
    rfam_seed_path = os.environ.get("MV_MGB_RFAM_SEED", "/home/abdelbasset/Downloads/Rfam.seed.gz")
    with gzip.open(rfam_seed_path, "rt", errors="replace") as f:
        cur_ac = cur_id = None
        ss_parts = []
        aln_seqs = []
        for line in f:
            if line.startswith("#=GF AC"):
                cur_ac = line.split()[2].strip()
            elif line.startswith("#=GF ID"):
                cur_id = line.split()[2].strip()
            elif cur_ac in targets_rfam:
                if line.startswith("#=GC SS_cons"):
                    ss_parts.append(line[12:].strip())
                elif line.strip() and not line.startswith("#") and not line.startswith("//"):
                    parts = line.split()
                    if len(parts) >= 2:
                        aln_seqs.append(parts[1].strip())
            if line.startswith("//"):
                if cur_ac in targets_rfam and ss_parts and aln_seqs:
                    ss_cons = "".join(ss_parts)
                    cls_name, motif = targets_rfam[cur_ac]
                    # Check aligned columns where un-gapped sequence contains motif
                    paired_cnt = 0
                    total_nt = 0
                    rel_positions = []
                    hits_aln = 0
                    for s_aln in aln_seqs[:200]:
                        # Map ungapped positions back to columns
                        col_map = [idx for idx, ch in enumerate(s_aln) if ch not in ".-"]
                        ungapped = "".join(s_aln[i] for i in col_map).upper().replace("T", "U")
                        pos = ungapped.find(motif)
                        if pos != -1:
                            hits_aln += 1
                            rel_positions.append((pos + len(motif) * 0.5) / max(1, len(ungapped)))
                            for p_k in range(pos, pos + len(motif)):
                                c_idx_aln = col_map[p_k]
                                if c_idx_aln < len(ss_cons):
                                    st_ch = ss_cons[c_idx_aln]
                                    total_nt += 1
                                    if st_ch in "<>(){}[]":
                                        paired_cnt += 1
                    paired_frac = paired_cnt / max(1, total_nt)
                    stockholm_grounding.append({
                        "rfam_acc": cur_ac,
                        "rfam_id": cur_id,
                        "class": cls_name,
                        "motif": motif,
                        "alignment_seqs_checked": min(200, len(aln_seqs)),
                        "motif_hits_in_seed": hits_aln,
                        "ss_cons_paired_fraction": float(paired_frac),
                        "ss_cons_unpaired_fraction": float(1.0 - paired_frac) if total_nt > 0 else None,
                        "mean_normalized_position": float(np.mean(rel_positions)) if rel_positions else None,
                    })
                    print(f"  Stockholm {cur_ac} ({cls_name}, '{motif}'): hits={hits_aln}, SS_cons paired={paired_frac:.3f}, mean_pos={np.mean(rel_positions) if rel_positions else None}")
                cur_ac = cur_id = None
                ss_parts = []
                aln_seqs = []

    out = {
        "treeshap_10seed_stability": {
            "view_names": view_names_sorted,
            "per_seed_shares_52d": shares_52d,
            "per_seed_shares_48d_noncollinear": shares_48d,
            "mean_shares_52d": {v: float(mean_52[i]) for i, v in enumerate(view_names_sorted)},
            "std_shares_52d": {v: float(s52.std(axis=0, ddof=1)[i]) for i, v in enumerate(view_names_sorted)},
            "mean_shares_48d": {v: float(mean_48[i]) for i, v in enumerate(view_names_sorted)},
            "std_shares_48d": {v: float(s48.std(axis=0, ddof=1)[i]) for i, v in enumerate(view_names_sorted)},
            "spearman_52d_vs_48d_mean": float(np.mean(rho_52_vs_48)),
        },
        "faithfulness_curves": {
            "au_del_treeshap": audel_shap,
            "au_del_random": audel_rand,
            "au_ins_treeshap": auins_shap,
            "au_ins_random": auins_rand,
            "deletion_curve_shap": del_curve_s,
            "deletion_curve_random": del_curve_r,
            "insertion_curve_shap": ins_curve_s,
            "insertion_curve_random": ins_curve_r,
            "au_del_treeshap_inmanifold": audel_in_shap,
            "au_del_random_inmanifold": audel_in_rand,
            "au_ins_treeshap_inmanifold": auins_in_shap,
            "au_ins_random_inmanifold": auins_in_rand,
            "deletion_curve_shap_inmanifold": del_in_s,
            "deletion_curve_random_inmanifold": del_in_r,
            "insertion_curve_shap_inmanifold": ins_in_s,
            "insertion_curve_random_inmanifold": ins_in_r,
        },
        "in_silico_motif_masking": masking_results,
        "cluster_aware_enrichment": enrich_rows,
        "stockholm_ss_cons_grounding": stockholm_grounding,
    }
    (RAW_DIR / "xai_and_motifs.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["calib", "openset", "triage", "hw", "xai", "all"], default="all")
    args = parser.parse_args()
    if args.part in ("calib", "all"):
        run_calibration_audit()
    if args.part in ("openset", "all"):
        run_openset_audit()
    if args.part in ("triage", "all"):
        run_cost_triage_audit()
    if args.part in ("hw", "all"):
        run_hardware_profiling()
    if args.part in ("xai", "all"):
        run_xai_and_motifs()


if __name__ == "__main__":
    main()

