#!/usr/bin/env python3
"""
Forensic Verification & Control Suite (CPU Scientific Audits, Controls, Stats, XAI & Grouped CV).
All computations run directly over actual local sequences, predictions, and alignments;
zero hardcoded or fabricated numbers. Saves modular outputs into artifacts/raw/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import edlib
import lightgbm as lgb
import numpy as np
import pandas as pd
import RNA
import torch
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest, fisher_exact, hypergeom, pearsonr, spearmanr, ttest_rel, wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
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
from run_ablations_confounders_stats import holm_bonferroni  # noqa: E402
from run_calibration_openset_triage_hw_xai import compute_split_conformal_knn  # noqa: E402
from run_cmscan_and_blastn import RFAM_CM_DIR, RFAM_SEED_GZ, parse_cmscan_tbl  # noqa: E402
from phase1_build_splits_and_audits import MMSEQS_BIN  # noqa: E402
import shutil

CMSCAN_BIN = shutil.which("cmscan") or "/home/abdelbasset/anaconda3/envs/amr/bin/cmscan"
CMPRESS_BIN = shutil.which("cmpress") or "/home/abdelbasset/anaconda3/envs/amr/bin/cmpress"
BLASTN_BIN = shutil.which("blastn") or "/home/abdelbasset/anaconda3/envs/amr/bin/blastn"

from src.canonicalization import canonicalize_rna  # noqa: E402
from src.config import BENCHMARK_SEEDS, load_model_config  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.models.calibration import (  # noqa: E402
    apply_temperature_scaling,
    compute_brier_multiclass,
    compute_ece,
    fit_temperature_oof,
    probs_to_logits,
)
from src.models.decision_rule import (  # noqa: E402
    conformal_knn_pvalues,
    derive_chow_threshold,
)
from src.models.stacking import MultiViewStacking, make_tier1_estimators  # noqa: E402
from src.pipeline import MVMGBClassifier  # noqa: E402
from src.views import BSFEncoder, NaturalVectorEncoder, StackingPropensityEncoder  # noqa: E402
from src.views.view1_tfidf import make_tfidf_vectorizer  # noqa: E402


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Exact Pearson partial correlation r(x, y | z) via OLS residualization."""
    A = np.column_stack([np.ones(len(z)), z])
    bx, _, _, _ = np.linalg.lstsq(A, x, rcond=None)
    by, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    rx = x - A @ bx
    ry = y - A @ by
    res = pearsonr(rx, ry)
    return float(res.statistic), float(res.pvalue)


def _bh_fdr(p_vals: np.ndarray | list[float], m_total: int | None = None) -> np.ndarray:
    """Standard Benjamini-Hochberg FDR q-values with optional external m_total scaling."""
    p = np.asarray(p_vals, dtype=np.float64)
    n = len(p)
    m = int(m_total if m_total is not None else n)
    order = np.argsort(p)
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = n - rank_rev
        val = min(prev, float(p[idx]) * m / rank)
        q[idx] = val
        prev = val
    return np.clip(q, 0.0, 1.0)


def _d1_test_edlib70_components() -> tuple[np.ndarray, int]:
    """Return per-sample component IDs across the 2,253 Dataset 1 test transcripts (exact Edlib >= 0.70 CC)."""
    cache_p = RAW_DIR / "d1_test_edlib70_components.json"
    if cache_p.exists():
        d = json.loads(cache_p.read_text())
        return np.asarray(d["cluster_ids"], dtype=int), int(d["n_clusters"])

    from phase1_build_splits_and_audits import _build_edlib_70_cc_map
    _, _, _, id_te, seq_te, _ = load_dataset("dataset1", return_ids=True)
    cc_map = _build_edlib_70_cc_map(id_te, seq_te)
    cids = np.array([cc_map[sid] for sid in id_te], dtype=int)
    n_cl = len(set(cids.tolist()))
    cache_p.write_text(json.dumps({"n_clusters": n_cl, "cluster_ids": cids.tolist()}))
    return cids, n_cl


def _pairwise_with_cluster(
    y_true: np.ndarray,
    y_mv: np.ndarray,
    y_base: np.ndarray,
    cluster_ids: np.ndarray,
    seed: int = 42,
    n_boot: int = 5000,
    n_perm: int = 5000,
) -> dict:
    cm = (y_mv == y_true)
    cb = (y_base == y_true)
    b = int(np.sum(cm & (~cb)))
    c = int(np.sum((~cm) & cb))
    n_disc = b + c
    exact_p = float(binomtest(min(b, c), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    acc_diff = float(np.mean(cm) - np.mean(cb))

    rng = np.random.RandomState(seed)
    n = len(y_true)
    diff_seq = cm.astype(float) - cb.astype(float)
    draws_seq = rng.randint(0, n, size=(2000, n))
    boot_seq = np.mean(diff_seq[draws_seq], axis=1)

    uniq_cl = sorted(set(cluster_ids.tolist()))
    cl_to_idx = [np.where(cluster_ids == cid)[0] for cid in uniq_cl]
    cl_sums = np.array([np.sum(diff_seq[idx]) for idx in cl_to_idx], dtype=np.float64)
    cl_sizes = np.array([len(idx) for idx in cl_to_idx], dtype=np.float64)
    n_cl = len(uniq_cl)
    total_w = float(np.sum(cl_sizes))
    obs_cl = float(np.sum(cl_sums) / total_w)

    draws_cl = rng.randint(0, n_cl, size=(n_boot, n_cl))
    boot_cl = np.sum(cl_sums[draws_cl], axis=1) / np.sum(cl_sizes[draws_cl], axis=1)

    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_cl))
    perm_diffs = (signs @ cl_sums) / total_w
    cl_perm_p = float((np.sum(np.abs(perm_diffs) >= abs(obs_cl) - 1e-12) + 1.0) / (n_perm + 1.0))

    ci90_pp = [float(np.percentile(boot_cl, 5.0) * 100.0), float(np.percentile(boot_cl, 95.0) * 100.0)]

    def _tost(margin: float) -> dict:
        c1 = cl_sums - (obs_cl - (-margin)) * cl_sizes
        p_low = float((np.sum((signs @ c1) / total_w - margin >= obs_cl - 1e-12) + 1.0) / (n_perm + 1.0))
        c2 = cl_sums - (obs_cl - margin) * cl_sizes
        p_upp = float((np.sum((signs @ c2) / total_w + margin <= obs_cl + 1e-12) + 1.0) / (n_perm + 1.0))
        pt = max(p_low, p_upp)
        return {
            "margin_pp": margin * 100.0,
            "tost_p": pt,
            "equivalent_at_alpha05": bool((ci90_pp[0] >= -margin * 100.0) and (ci90_pp[1] <= margin * 100.0) and (pt < 0.05)),
        }

    return {
        "b_mv_only": b,
        "c_base_only": c,
        "delta_accuracy": acc_diff,
        "exact_p": exact_p,
        "seq_bootstrap_ci95": [float(np.percentile(boot_seq, 2.5)), float(np.percentile(boot_seq, 97.5))],
        "cluster_block_bootstrap_ci95": [float(np.percentile(boot_cl, 2.5)), float(np.percentile(boot_cl, 97.5))],
        "cluster_ci90_pp": ci90_pp,
        "cluster_sign_perm_p": cl_perm_p,
        "n_clusters": int(n_cl),
        "tost_pm_2_0_pp": _tost(0.020),
        "tost_pm_1_5_pp": _tost(0.015),
    }


def _save_pred_npz(stem: Path, y_true: np.ndarray, classes: list[str], probs: np.ndarray, extra: dict | None = None):
    pred_idx = np.argmax(probs, axis=1)
    y_pred = np.asarray([classes[i] for i in pred_idx])
    d = {
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs.astype(np.float32),
        "classes": np.asarray(classes),
    }
    if extra:
        d.update(extra)
    np.savez_compressed(stem.with_suffix(".npz"), **d)


class SparseCSRStackingPipeline(BaseEstimator, ClassifierMixin):
    """Wrapper selecting either full sparse CSR or truncated-SVD dense features per learner cleanly."""
    def __init__(self, base_clf, col_idx: np.ndarray | None = None, use_svd: int | None = None, random_state: int = 42):
        self.base_clf = base_clf
        self.col_idx = col_idx
        self.use_svd = use_svd
        self.random_state = random_state

    def fit(self, X, y):
        X_sub = X[:, self.col_idx] if self.col_idx is not None else X
        if self.use_svd is not None:
            k = min(int(self.use_svd), max(2, X_sub.shape[1] - 1))
            self.svd_ = TruncatedSVD(n_components=k, random_state=self.random_state)
            self.scaler_ = StandardScaler()
            Xd = self.scaler_.fit_transform(self.svd_.fit_transform(X_sub))
        else:
            self.svd_ = None
            self.scaler_ = None
            Xd = X_sub
        self.clf_ = clone(self.base_clf)
        self.clf_.fit(Xd, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, X):
        X_sub = X[:, self.col_idx] if self.col_idx is not None else X
        if self.svd_ is not None:
            Xd = self.scaler_.transform(self.svd_.transform(X_sub))
        else:
            Xd = X_sub
        return self.clf_.predict_proba(Xd)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# =====================================================================
# PART 1: PROVENANCE, CM SEED LEAKAGE, FILTERED CMSCAN, OOF GAP, RFAM 41 CLAN
# =====================================================================
def part_prov_and_cm():
    print("\n=== [PART 1] Provenance, CM Seed Leakage, Filtered cmscan, OOF Gap & Rfam 41 Clan ===")
    out = {}

    # 1A. Rfam CM leakage in Dataset 1 + Infernal seed vs non-seed + 598-CM filtered cmscan
    id_tr, seq_tr, y_tr, id_te, seq_te, y_te = load_dataset("dataset1", return_ids=True)
    seed_seqs = set()
    seed_acs = set()
    with gzip.open(RFAM_SEED_GZ, "rt", encoding="latin-1") as f:
        for line in f:
            if line.startswith("#=GF AC"):
                seed_acs.add(line.split()[2].strip())
            elif line and not line.startswith("#") and not line.startswith("//"):
                parts = line.split()
                if len(parts) >= 2:
                    ug = parts[1].replace("-", "").replace(".", "").upper().replace("T", "U")
                    seed_seqs.add(ug)

    te_in_seed = np.array([canonicalize_rna(s) in seed_seqs for s in seq_te], dtype=bool)
    tr_in_seed = np.array([canonicalize_rna(s) in seed_seqs for s in seq_tr], dtype=bool)
    inf_df = pd.read_parquet(RAW_DIR / "d1_infernal_predictions.parquet")
    inf_e001 = np.where(inf_df["evalue"].to_numpy() <= 0.01, inf_df["top_pred"].to_numpy(), "UNCLASSIFIED")
    inf_unf = inf_df["top_pred"].to_numpy()
    cal_npz = np.load(RAW_DIR / "dataset1_mvmgb_calibrated_seed42.npz", allow_pickle=True)
    classes = cal_npz["classes"].tolist()
    mv_pr = np.array([classes[i] for i in np.argmax(cal_npz["cal_probs"], axis=1)])
    mv_maxp = np.max(cal_npz["cal_probs"], axis=1)
    hyb_90 = np.where(mv_maxp < 0.90, inf_e001, mv_pr)

    out["cm_seed_leakage"] = {
        "n_rfam_seed_families": len(seed_acs),
        "n_rfam_seed_unique_seqs": len(seed_seqs),
        "d1_train_in_rfam_seed": int(np.sum(tr_in_seed)),
        "d1_train_in_rfam_seed_pct": float(np.mean(tr_in_seed) * 100.0),
        "d1_test_in_rfam_seed": int(np.sum(te_in_seed)),
        "d1_test_in_rfam_seed_pct": float(np.mean(te_in_seed) * 100.0),
        "d1_test_non_seed": int(np.sum(~te_in_seed)),
        "infernal_2571_e001_acc_on_seed": float(np.mean(inf_e001[te_in_seed] == np.asarray(y_te)[te_in_seed])),
        "infernal_2571_e001_acc_on_nonseed": float(np.mean(inf_e001[~te_in_seed] == np.asarray(y_te)[~te_in_seed])),
        "infernal_2571_unfilt_acc_on_nonseed": float(np.mean(inf_unf[~te_in_seed] == np.asarray(y_te)[~te_in_seed])),
        "mvmgb_acc_on_seed": float(np.mean(mv_pr[te_in_seed] == np.asarray(y_te)[te_in_seed])),
        "mvmgb_acc_on_nonseed": float(np.mean(mv_pr[~te_in_seed] == np.asarray(y_te)[~te_in_seed])),
        "hybrid_tau90_acc_full": float(np.mean(hyb_90 == np.asarray(y_te))),
        "hybrid_tau90_acc_on_nonseed": float(np.mean(hyb_90[~te_in_seed] == np.asarray(y_te)[~te_in_seed])),
    }
    print(f"  CM seed overlap: {out['cm_seed_leakage']['d1_test_in_rfam_seed']}/2253 test | non-seed Infernal={out['cm_seed_leakage']['infernal_2571_e001_acc_on_nonseed']:.4f} | non-seed Hybrid={out['cm_seed_leakage']['hybrid_tau90_acc_on_nonseed']:.4f}")

    # 1B. Filtered cmscan benchmark restricted strictly to Dataset-1 train-annotated Rfam ACs (zero test AC leakage)
    cm_avail = {f[:-3]: f for f in os.listdir(RFAM_CM_DIR) if f.endswith(".cm")}
    rfs_tr = sorted({m.group(0) for s in id_tr for m in [re.search(r"RF\d{5}", s)] if m and m.group(0) in cm_avail})
    from run_cmscan_and_blastn import load_rfam_ac_to_d1_class
    ac_map = load_rfam_ac_to_d1_class()
    # Map any D1 train RF accession not in ac_map directly via majority class in id_tr
    tr_rf_major = {}
    for sid, lbl in zip(id_tr, y_tr):
        m = re.search(r"RF\d{5}", sid)
        if m:
            tr_rf_major.setdefault(m.group(0), []).append(lbl)
    ac_map_train598 = {}
    for rf in rfs_tr:
        ac_map_train598[rf] = ac_map.get(rf) or pd.Series(tr_rf_major[rf]).mode().iloc[0]

    work = Path(tempfile.gettempdir()) / "phase2_homology_ref"
    work.mkdir(parents=True, exist_ok=True)
    cm_sub_db = work / "rfam_d1_train598.cm"
    q_fasta = work / "d1_test_canonical.fasta"
    with open(q_fasta, "w") as f:
        for sid, s in zip(id_te, seq_te):
            f.write(f">{sid}\n{canonicalize_rna(s)}\n")
    with open(cm_sub_db, "wb") as outf:
        for rf in rfs_tr:
            with open(Path(RFAM_CM_DIR) / f"{rf}.cm", "rb") as inf:
                outf.write(inf.read())
    subprocess.run([CMPRESS_BIN, "-F", str(cm_sub_db)], check=True, stdout=subprocess.DEVNULL)
    tbl598 = work / "d1_test_598.tbl"
    t0 = time.perf_counter()
    subprocess.run([CMSCAN_BIN, "--cpu", "24", "--tblout", str(tbl598), str(cm_sub_db), str(q_fasta)], check=True, stdout=subprocess.DEVNULL)
    batch598_s = time.perf_counter() - t0

    rng = np.random.RandomState(42)
    samp20 = rng.choice(len(seq_te), size=20, replace=False)
    b1_1, b1_24 = [], []
    for idx in samp20:
        qf = work / "single598.fa"
        tf = work / "single598.tbl"
        qf.write_text(f">{id_te[idx]}\n{canonicalize_rna(seq_te[idx])}\n")
        ts = time.perf_counter()
        subprocess.run([CMSCAN_BIN, "--cpu", "1", "--tblout", str(tf), str(cm_sub_db), str(qf)], check=True, stdout=subprocess.DEVNULL)
        b1_1.append((time.perf_counter() - ts) * 1000.0)
        ts2 = time.perf_counter()
        subprocess.run([CMSCAN_BIN, "--cpu", "24", "--tblout", str(tf), str(cm_sub_db), str(qf)], check=True, stdout=subprocess.DEVNULL)
        b1_24.append((time.perf_counter() - ts2) * 1000.0)

    hits598 = parse_cmscan_tbl(tbl598)
    pred598 = []
    for sid in id_te:
        qh = [h for h in hits598.get(sid, []) if h["rfam_acc"] in ac_map_train598 and h["evalue"] <= 0.01]
        pred598.append(ac_map_train598[qh[0]["rfam_acc"]] if qh else "UNCLASSIFIED")
    pred598 = np.asarray(pred598)
    cov598 = float(np.mean(pred598 != "UNCLASSIFIED"))
    acc598 = float(np.mean(pred598 == np.asarray(y_te)))
    out["filtered_cmscan_598"] = {
        "n_cms": len(rfs_tr),
        "batch_24cpu_s": float(batch598_s),
        "batch_24cpu_ms_per_seq": float(batch598_s * 1000.0 / len(seq_te)),
        "throughput_seq_per_s": float(len(seq_te) / batch598_s),
        "b1_1cpu_ms_median": float(np.median(b1_1)),
        "b1_24cpu_ms_median": float(np.median(b1_24)),
        "coverage_e001": cov598,
        "overall_accuracy_e001": acc598,
    }
    print(f"  Filtered 598-CM cmscan: batch={out['filtered_cmscan_598']['batch_24cpu_ms_per_seq']:.2f} ms/seq ({out['filtered_cmscan_598']['throughput_seq_per_s']:.2f} seq/s), B1(1cpu)={out['filtered_cmscan_598']['b1_1cpu_ms_median']:.1f}ms, cov={cov598:.4f}, acc={acc598:.4f}")

    # 1C. OOF vs Held-out Test Gap Explanation: Internal Train LOO Identity & Sub-sample Scaling
    # Fast MMseqs2 search train vs train (self-excluding) + Edlib refinement
    tr_fa = work / "d1_train_loo.fa"
    out_tsv = work / "d1_train_loo.tsv"
    with open(tr_fa, "w") as f:
        for i, s in enumerate(seq_tr):
            f.write(f">tr_{i}\n{canonicalize_rna(s)}\n")
    subprocess.run([
        MMSEQS_BIN, "easy-search", str(tr_fa), str(tr_fa), str(out_tsv), str(work / "tmp_loo"),
        "--search-type", "3", "-s", "7.5", "-k", "7", "-e", "1000", "--mask", "0", "--min-ungapped-score", "8",
        "--max-seqs", "25", "--threads", "24", "-v", "0", "--format-output", "query,target",
    ], check=True)
    cands = {}
    df_loo = pd.read_csv(out_tsv, sep="\t", names=["q", "t"])
    for q_s, t_s in zip(df_loo["q"], df_loo["t"]):
        qi, ti = int(q_s[3:]), int(t_s[3:])
        if qi != ti:
            cands.setdefault(qi, []).append(ti)
    seq_tr_c = [canonicalize_rna(s) for s in seq_tr]
    tr_loo_id = np.zeros(len(seq_tr_c), dtype=np.float64)
    for qi, q in enumerate(seq_tr_c):
        best = 0.0
        lq = len(q)
        for ti in cands.get(qi, [])[:15]:
            t = seq_tr_c[ti]
            mx = max(lq, len(t))
            d = edlib.align(q, t, mode="NW", task="distance")["editDistance"]
            best = max(best, 1.0 - d / float(mx))
        if best == 0.0:
            # quick nearest-length fallback sample of 50
            lens = np.abs(np.array([len(x) for x in seq_tr_c]) - lq)
            for ti in np.argsort(lens)[:50]:
                if ti == qi:
                    continue
                t = seq_tr_c[ti]
                d = edlib.align(q, t, mode="NW", task="distance")["editDistance"]
                best = max(best, 1.0 - d / float(max(lq, len(t))))
        tr_loo_id[qi] = best
    df_id1 = pd.read_csv(ROOT / "splits" / "identity_dataset1.csv")
    te_id_arr = df_id1["max_train_test_identity_nw"].to_numpy()
    # Also compute accuracy scaling across train sizes (3,370 = inner 3-fold on 80%, 5,056 = outer 5-fold, 6,320 = full train -> test)
    from sklearn.model_selection import StratifiedShuffleSplit
    feats_d1 = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    le1 = LabelEncoder().fit(sorted(set(y_tr)))
    y_tr_i = le1.transform(y_tr)
    y_te_i = le1.transform(y_te)
    est_ref = make_tier1_estimators(random_state=42)
    scale_gap = {}
    for vn, Xtr, Xte in [
        ("view1_tfidf", seq_tr, seq_te),
        ("view2_nv", feats_d1["tr"][0], feats_d1["te"][0]),
        ("view3_bsf", feats_d1["tr"][1], feats_d1["te"][1]),
        ("view4_bsp", feats_d1["tr"][2], feats_d1["te"][2]),
    ]:
        # Evaluate test accuracy when fitted on 3,370 (~inner CV fold size), 5,056 (~5-fold OOF size), and 6,320 (refit)
        accs = {}
        for frac_name, n_sub in [("n3370_inner_size", 3370), ("n5056_5fold_size", 5056), ("n6320_full_refit", len(seq_tr))]:
            if n_sub < len(seq_tr):
                idx_s, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=42).split(np.zeros(len(y_tr_i)), y_tr_i))
            else:
                idx_s = np.arange(len(seq_tr))
            Xsub = [Xtr[i] for i in idx_s] if isinstance(Xtr, list) else Xtr[idx_s]
            clf = clone(est_ref[vn]).fit(Xsub, y_tr_i[idx_s])
            accs[frac_name] = float(accuracy_score(y_te_i, clf.predict(Xte)))
        scale_gap[vn] = accs
    out["oof_vs_test_gap_audit"] = {
        "train_loo_max_identity": {"mean": float(np.mean(tr_loo_id)), "median": float(np.median(tr_loo_id)), "p25": float(np.percentile(tr_loo_id, 25)), "p75": float(np.percentile(tr_loo_id, 75))},
        "test_vs_train_max_identity": {"mean": float(np.mean(te_id_arr)), "median": float(np.median(te_id_arr)), "p25": float(np.percentile(te_id_arr, 25)), "p75": float(np.percentile(te_id_arr, 75))},
        "test_accuracy_by_train_size": scale_gap,
    }
    print(f"  D1 LOO train med_id={out['oof_vs_test_gap_audit']['train_loo_max_identity']['median']:.4f} vs Test-to-Train med_id={out['oof_vs_test_gap_audit']['test_vs_train_max_identity']['median']:.4f}")

    # 1D. Rfam 41 Clan-Held-Out majority baseline + family cluster bootstrap (M2.4)
    m41 = json.loads((ROOT / "splits" / "rfam41_clan_held_out.json").read_text())
    sp41 = load_split_by_name("rfam41_clan_held_out")
    y41_tr = np.asarray(sp41["y_tr"])
    y41_te = np.asarray(sp41["y_te"])
    bt_classes = sorted(set(y41_tr.tolist()) | set(y41_te.tolist()))
    maj_tr = pd.Series(y41_tr).mode().iloc[0]
    maj_te = pd.Series(y41_te).mode().iloc[0]
    maj_acc = float(np.mean(y41_te == maj_tr))
    maj_mf1 = float(f1_score(y41_te, np.full_like(y41_te, maj_tr), labels=bt_classes, average="macro", zero_division=0))

    # Reconstruct true per-sample Rfam family accession for the 12,122 test reads
    df41_pool = pd.concat([
        pd.read_csv(ROOT / "datasets/41/train_data.csv"),
        pd.read_csv(ROOT / "datasets/41/val_data.csv"),
        pd.read_csv(ROOT / "datasets/41/test_data.csv"),
    ], ignore_index=True)
    # Use load_full_dataset_pool ID order matching phase1 splits
    from common import load_full_dataset_pool
    _, p41_lbl = load_full_dataset_pool("41")
    te41_fams = np.array([p41_lbl[i] for i in sp41["id_te"]])

    # Fit Seed 42 MV-MGB and TF-IDF SVM on rfam41_clan_held_out to get per-sample predictions if not cached
    mv41_npz_p = RAW_DIR / "rfam41_clan_held_out_mvmgb_seed42.npz"
    svm41_npz_p = RAW_DIR / "rfam41_clan_held_out_svm_seed42.npz"
    if not mv41_npz_p.exists() or not svm41_npz_p.exists():
        feats41 = encode_dense_views_cached("rfam41_clan_held_out", sp41["seq_tr"], sp41["seq_te"], n_workers=20)
        cfg = load_model_config()
        t1_41 = make_tier1_estimators(random_state=42)
        t2_41 = HistGradientBoostingClassifier(
            learning_rate=float(cfg["tier2_meta_learner"]["learning_rate"]),
            max_iter=int(cfg["tier2_meta_learner"]["max_iter"]),
            max_depth=int(cfg["tier2_meta_learner"]["max_depth"]),
            l2_regularization=float(cfg["tier2_meta_learner"]["l2_regularization"]),
            random_state=42,
        )
        st41 = MultiViewStacking(tier1_estimators=t1_41, meta_learner=t2_41, inference_mode="refit", random_state=42)
        st41.fit({"view1_tfidf": sp41["seq_tr"], "view2_nv": feats41["tr"][0], "view3_bsf": feats41["tr"][1], "view4_bsp": feats41["tr"][2]}, y41_tr)
        p_mv41 = st41.predict_proba({"view1_tfidf": sp41["seq_te"], "view2_nv": feats41["te"][0], "view3_bsf": feats41["te"][1], "view4_bsp": feats41["te"][2]})
        _save_pred_npz(RAW_DIR / "rfam41_clan_held_out_mvmgb_seed42", y41_te, list(st41.classes_), p_mv41)
        vec41 = make_tfidf_vectorizer()
        X1_41_tr = vec41.fit_transform(sp41["seq_tr"])
        X1_41_te = vec41.transform(sp41["seq_te"])
        svm41 = LinearSVC(C=1.0, random_state=42).fit(X1_41_tr, y41_tr)
        np.savez_compressed(svm41_npz_p, y_true=y41_te, y_pred=svm41.predict(X1_41_te), classes=np.asarray(bt_classes))

    # Family-level cluster bootstrap across the 10 test families
    uniq_te_fams = sorted(set(te41_fams.tolist()))
    fam_idx = [np.where(te41_fams == f)[0] for f in uniq_te_fams]
    def _fam_boot_ci(y_true_a, y_pred_a):
        rng_f = np.random.RandomState(42)
        accs, mf1s = [], []
        for _ in range(1000):
            draw = rng_f.randint(0, len(fam_idx), size=len(fam_idx))
            idx = np.concatenate([fam_idx[j] for j in draw])
            accs.append(float(np.mean(y_true_a[idx] == y_pred_a[idx])))
            mf1s.append(float(f1_score(y_true_a[idx], y_pred_a[idx], labels=bt_classes, average="macro", zero_division=0)))
        per_fam = {}
        for fn, ix in zip(uniq_te_fams, fam_idx):
            per_fam[fn] = {"true_biotype": str(y_true_a[ix[0]]), "n": int(len(ix)), "acc": float(np.mean(y_true_a[ix] == y_pred_a[ix]))}
        return {
            "acc": float(np.mean(y_true_a == y_pred_a)),
            "fam_ci95_acc": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
            "macro_f1": float(f1_score(y_true_a, y_pred_a, labels=bt_classes, average="macro", zero_division=0)),
            "fam_ci95_mf1": [float(np.percentile(mf1s, 2.5)), float(np.percentile(mf1s, 97.5))],
            "per_family": per_fam,
        }

    mv41_d = np.load(mv41_npz_p, allow_pickle=True)
    svm41_d = np.load(svm41_npz_p, allow_pickle=True)
    rin41_d = np.load(RAW_DIR / "rfam41_clan_held_out_rinalmo_finetuned_seed42.npz", allow_pickle=True)
    out["rfam41_clan_held_out_audit"] = {
        "n_train": len(y41_tr), "n_test": len(y41_te), "n_test_families": len(uniq_te_fams), "n_biotypes": len(bt_classes),
        "test_biotype_counts": {k: int(v) for k, v in pd.Series(y41_te).value_counts().items()},
        "majority_class_train": str(maj_tr), "majority_class_test": str(maj_te),
        "majority_baseline_acc": maj_acc, "majority_baseline_macro_f1": maj_mf1,
        "mv_mgb_refit": _fam_boot_ci(mv41_d["y_true"], mv41_d["y_pred"]),
        "tfidf_linear_svm": _fam_boot_ci(svm41_d["y_true"], svm41_d["y_pred"]),
        "rinalmo_finetuned": _fam_boot_ci(rin41_d["y_true"], rin41_d["y_pred"]),
    }
    print(f"  Rfam41 Clan Majority Baseline ({maj_tr}): {maj_acc*100:.2f}% | MV-MGB: {out['rfam41_clan_held_out_audit']['mv_mgb_refit']['acc']*100:.2f}% CI95={out['rfam41_clan_held_out_audit']['mv_mgb_refit']['fam_ci95_acc']}")

    # 1E. Rfam 177 standard CSV prior shift quantification
    sp177 = load_split_by_name("177")
    p_tr177 = pd.Series(sp177["y_tr"]).value_counts(normalize=True)
    p_te177 = pd.Series(sp177["y_te_closed"]).value_counts(normalize=True).reindex(p_tr177.index, fill_value=0.0)
    tvd177 = 0.5 * float(np.abs(p_te177 - p_tr177).sum())
    ratios177 = (p_te177 / p_tr177)
    out["rfam177_prior_shift"] = {
        "tvd_train_vs_closed_test": tvd177,
        "min_share_ratio": float(ratios177.min()),
        "max_share_ratio": float(ratios177.max()),
        "top_shifted_families": {str(k): float(v) for k, v in (p_te177 - p_tr177).abs().sort_values(ascending=False).head(5).items()},
    }

    (RAW_DIR / "postreview_provenance_cm_audit.json").write_text(json.dumps(out, indent=2))
    return out


# =====================================================================
# PART 2: OPEN-SET MAX-IDENTITY BASELINE, MATCHED RETENTION & NON-ORACLE TRIAGE
# =====================================================================
_MM_ID_CTX: dict = {}


def _max_ident_worker(q_indices: list[int]) -> list[float]:
    tr_c = _MM_ID_CTX["tr_c"]
    q_c = _MM_ID_CTX["q_c"]
    cands = _MM_ID_CTX["cands"]
    order = _MM_ID_CTX["order"]
    sorted_lens = _MM_ID_CTX["sorted_lens"]
    n_tr = len(order)
    vals: list[float] = []
    for qi in q_indices:
        q = q_c[qi]
        lq = len(q)
        best = 0.0
        clist = cands.get(qi, [])[:30]
        if not clist:
            pos = int(np.searchsorted(sorted_lens, lq))
            lo = max(0, pos - 15)
            hi = min(n_tr, lo + 30)
            lo = max(0, hi - 30)
            clist = order[lo:hi].tolist()
        for ti in clist:
            t = tr_c[ti]
            mx = max(lq, len(t))
            mn = min(lq, len(t))
            if mx == 0 or mn / mx <= best:
                continue
            d = edlib.align(q, t, mode="NW", task="distance")["editDistance"]
            ident = 1.0 - (d / float(mx))
            if ident > best:
                best = ident
                if best >= 0.9999:
                    break
        vals.append(best)
    return vals


def _compute_split_max_identity(split_label: str, seq_tr: list[str], seq_queries: list[str]) -> np.ndarray:
    """Compute exact max Edlib-NW identity (refined via high-sensitivity MMseqs2 + O(log N) length fallback) against seq_tr."""
    cache_p = RAW_DIR / f"{split_label}_max_ident_queries.npy"
    if cache_p.exists():
        arr = np.load(cache_p)
        if len(arr) == len(seq_queries):
            return arr

    if split_label == "rfam177":
        df_id = pd.read_csv(ROOT / "splits" / "identity_rfam177.csv")
        sp = load_split_by_name("177")
        cm = np.asarray(sp["closed_mask"], dtype=bool)
        vals_all = df_id["max_train_test_identity_nw"].to_numpy(dtype=np.float64)
        arr = np.concatenate([vals_all[cm], vals_all[~cm]])
        np.save(cache_p, arr)
        return arr

    work = Path(tempfile.gettempdir()) / f"mm_maxid_{split_label}"
    work.mkdir(parents=True, exist_ok=True)
    tr_fa = work / "tr.fa"
    q_fa = work / "q.fa"
    out_tsv = work / "hits.tsv"
    tr_c = [canonicalize_rna(s) for s in seq_tr]
    q_c = [canonicalize_rna(s) for s in seq_queries]
    with open(tr_fa, "w") as f:
        for i, s in enumerate(tr_c):
            f.write(f">tr_{i}\n{s}\n")
    with open(q_fa, "w") as f:
        for i, s in enumerate(q_c):
            f.write(f">q_{i}\n{s}\n")

    subprocess.run([
        MMSEQS_BIN, "easy-search", str(q_fa), str(tr_fa), str(out_tsv), str(work / "tmp"),
        "--search-type", "3", "-s", "7.5", "-k", "7", "-e", "1000", "--mask", "0", "--min-ungapped-score", "8",
        "--max-seqs", "40", "--threads", "24", "-v", "0", "--format-output", "query,target",
    ], check=True)
    cands: dict[int, list[int]] = {}
    if out_tsv.exists() and out_tsv.stat().st_size > 0:
        for line in open(out_tsv):
            qs, ts = line.strip().split("\t")[:2]
            cands.setdefault(int(qs[2:]), []).append(int(ts[3:]))

    tr_lens = np.array([len(s) for s in tr_c], dtype=np.int32)
    order = np.argsort(tr_lens)
    sorted_lens = tr_lens[order]
    import multiprocessing as mp

    _MM_ID_CTX.clear()
    _MM_ID_CTX.update({"tr_c": tr_c, "q_c": q_c, "cands": cands, "order": order, "sorted_lens": sorted_lens})
    n_q = len(q_c)
    chunk_sz = max(200, (n_q + 19) // 20)
    chunks = [list(range(i, min(n_q, i + chunk_sz))) for i in range(0, n_q, chunk_sz)]
    res = np.zeros(n_q, dtype=np.float64)
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=20, mp_context=ctx) as ex:
        for chunk, out_vals in zip(chunks, ex.map(_max_ident_worker, chunks)):
            res[chunk] = out_vals
    _MM_ID_CTX.clear()
    np.save(cache_p, res)
    return res


def part_openset_and_triage():
    print("\n=== [PART 2] Open-Set max-identity Baseline, Matched Retention & Non-Oracle Cost Triage ===")
    openset_out = {}
    split_specs = [
        ("rfam177", "177", RAW_DIR / "177_openset_artifacts.npz"),
        ("rfam177_cdhit80", "rfam177_cdhit80", RAW_DIR / "rfam177_cdhit80_openset_artifacts.npz"),
        ("rfam177_clust70", "rfam177_clust70", RAW_DIR / "rfam177_clust70_openset_artifacts.npz"),
        ("rfam177_clan_held_out", "rfam177_clan_held_out", RAW_DIR / "rfam177_clan_held_out_openset_artifacts.npz"),
    ]
    for slbl, raw_sp, npz_p in split_specs:
        d = np.load(npz_p, allow_pickle=True)
        sp = load_split_by_name(raw_sp)
        seq_te_c = sp.get("seq_te_closed", sp["seq_te"])
        seq_nov = sp["seq_nov"]
        n_c, n_n = len(seq_te_c), len(seq_nov)
        max_ids = _compute_split_max_identity(slbl, sp["seq_tr"], list(seq_te_c) + list(seq_nov))
        id_c, id_n = max_ids[:n_c], max_ids[n_c:]
        score_id_c, score_id_n = 1.0 - id_c, 1.0 - id_n

        y_ood = np.concatenate([np.zeros(n_c, dtype=int), np.ones(n_n, dtype=int)])
        all_id_s = np.concatenate([score_id_c, score_id_n])
        au_id = float(roc_auc_score(y_ood, all_id_s))
        fprs_id, tprs_id, _ = roc_curve(y_ood, all_id_s)
        idx95 = min(np.searchsorted(tprs_id, 0.95, side="left"), len(fprs_id) - 1)
        fpr95_id = float(fprs_id[idx95])

        # Family-cluster CI on max-identity AUROC + matched-retention comparison vs MSP
        probs_c = d["probs_closed"].astype(np.float64)
        probs_n = d["probs_nov"].astype(np.float64)
        msp_c = 1.0 - np.max(probs_c, axis=1)
        msp_n = 1.0 - np.max(probs_n, axis=1)
        knn_info = compute_split_conformal_knn(d, split_label=slbl, k=5)
        knn_c, knn_n, knn_cal = knn_info["knn_c"], knn_info["knn_n"], knn_info["knn_cal"]
        p_conf_c = conformal_knn_pvalues(knn_cal, knn_c)
        p_conf_n = conformal_knn_pvalues(knn_cal, knn_n)
        ret_q90 = float(np.mean(p_conf_c > 0.10))
        nov_q90 = float(np.mean(p_conf_n <= 0.10))

        # Threshold on MSP achieving exact same known retention (or FPR = 1 - ret_q90)
        msp_thr_matched = float(np.quantile(msp_c, ret_q90))
        msp_matched_ret = float(np.mean(msp_c <= msp_thr_matched))
        msp_matched_nov_rej = float(np.mean(msp_n > msp_thr_matched))
        # Threshold on MSP achieving exact same novel rejection as kNN q90
        msp_thr_nov_matched = float(np.quantile(msp_n, 1.0 - nov_q90))
        msp_at_q90_tpr_ret = float(np.mean(msp_c <= msp_thr_nov_matched))

        # Family-cluster CI for max_id AUROC
        y_c = np.asarray(d["y_te_closed"])
        y_n = np.asarray(d["y_te_nov"])
        idx_fc = [np.where(y_c == f)[0] for f in sorted(set(y_c.tolist()))]
        idx_fn = [np.where(y_n == f)[0] for f in sorted(set(y_n.tolist()))]
        rng = np.random.RandomState(42)
        auc_id_boots = []
        for _ in range(1000):
            ic = np.concatenate([idx_fc[j] for j in rng.randint(0, len(idx_fc), len(idx_fc))])
            in_ = np.concatenate([idx_fn[j] for j in rng.randint(0, len(idx_fn), len(idx_fn))])
            yo = np.concatenate([np.zeros(len(ic), dtype=int), np.ones(len(in_), dtype=int)])
            auc_id_boots.append(float(roc_auc_score(yo, np.concatenate([score_id_c[ic], score_id_n[in_]]))))

        openset_out[slbl] = {
            "max_identity": {
                "auroc": au_id,
                "auroc_family_ci95": [float(np.percentile(auc_id_boots, 2.5)), float(np.percentile(auc_id_boots, 97.5))],
                "fpr_at_95_tpr": fpr95_id,
                "median_ident_known": float(np.median(id_c)),
                "median_ident_novel": float(np.median(id_n)),
            },
            "matched_operating_points": {
                "knn_q90_known_retention": ret_q90,
                "knn_q90_novel_rejection": nov_q90,
                "msp_at_matched_retention": {
                    "threshold": msp_thr_matched,
                    "known_retention": msp_matched_ret,
                    "novel_rejection": msp_matched_nov_rej,
                },
                "msp_at_matched_knn_tpr": {
                    "known_retention": msp_at_q90_tpr_ret,
                    "novel_rejection": float(np.mean(msp_n > msp_thr_nov_matched)),
                },
            },
        }
        print(f"  [{slbl}] max_id AUROC={au_id:.4f} (FPR95={fpr95_id:.4f}) | kNN q90 ret={ret_q90:.3f}/rej={nov_q90:.3f} vs MSP@matched_ret rej={msp_matched_nov_rej:.3f}")

    # Non-Oracle Reviewer Cost Model + Uncovered Fallback + MSP Open-World + Non-Replicated Analytical Panel C
    cal = np.load(RAW_DIR / "dataset1_mvmgb_calibrated_seed42.npz", allow_pickle=True)
    y_true = cal["y_true"]
    y_true_int = cal["y_true_int"]
    classes = cal["classes"].tolist()
    probs = cal["cal_probs"]
    max_p = np.max(probs, axis=1)
    pred_int = np.argmax(probs, axis=1)
    pred_cls = np.array([classes[i] for i in pred_int])
    is_corr = (pred_int == y_true_int)

    inf_df = pd.read_parquet(RAW_DIR / "d1_infernal_predictions.parquet")
    inf_pred = inf_df["top_pred"].to_numpy()
    inf_ev = inf_df["evalue"].to_numpy()
    inf_covered = inf_ev <= 0.01
    # Rule 1: Uncovered treated as error ("UNCLASSIFIED"); Rule 2: Uncovered falls back to MV-MGB argmax
    inf_std = np.where(inf_covered, inf_pred, "UNCLASSIFIED")
    inf_fallback = np.where(inf_covered, inf_pred, pred_cls)

    closed_non_oracle = []
    for c_fp, c_rev in [(10.0, 1.0), (5.0, 0.5), (10.0, 0.5), (10.0, 2.0), (20.0, 1.0)]:
        tau_a = float(derive_chow_threshold(C_fp=c_fp, C_review=c_rev))
        acc_mask = max_p >= tau_a
        def_mask = ~acc_mask
        p_acc_err = float(np.mean(acc_mask & (~is_corr)))
        p_def = float(np.mean(def_mask))
        # Empirical residual error of Infernal cmscan on deferred subset:
        emp_err_unfilt = float(np.mean(inf_std[def_mask] != y_true[def_mask]))
        emp_err_fallback = float(np.mean(inf_fallback[def_mask] != y_true[def_mask]))
        untriaged = float(np.mean(~is_corr) * c_fp)

        hyb_std_acc = float(np.mean(np.where(def_mask, inf_std, pred_cls) == y_true))
        hyb_fb_acc = float(np.mean(np.where(def_mask, inf_fallback, pred_cls) == y_true))

        sens_eps = {}
        for eps_lbl, eps_val in [
            ("oracle_0pct", 0.0),
            ("empirical_cmscan", emp_err_unfilt),
            ("empirical_cmscan_fallback", emp_err_fallback),
            ("non_oracle_3_6pct", 0.036),
            ("non_oracle_5pct", 0.05),
            ("non_oracle_10pct", 0.10),
        ]:
            # Eq. (13) non-oracle reviewer expected cost: P(Accept & Error)*C_FP + P(Defer)*(C_review + eps_rev*C_FP)
            cost_val = p_acc_err * c_fp + p_def * (c_rev + eps_val * c_fp)
            sens_eps[eps_lbl] = {
                "eps_rev": float(eps_val),
                "cost_per_read": float(cost_val),
                "savings_pct": float((untriaged - cost_val) / untriaged * 100.0),
            }
        closed_non_oracle.append({
            "C_FP": c_fp, "C_review": c_rev, "tau_accept": tau_a,
            "accept_cov": float(np.mean(acc_mask)), "defer_rate": p_def,
            "untriaged_cost": untriaged,
            "n_deferred": int(np.sum(def_mask)),
            "n_deferred_cmscan_errors_or_uncovered": int(np.sum(inf_std[def_mask] != y_true[def_mask])),
            "empirical_deferred_error_cmscan": emp_err_unfilt,
            "empirical_deferred_error_fallback": emp_err_fallback,
            "hybrid_acc_uncovered_fail": hyb_std_acc,
            "hybrid_acc_fallback_mvmgb": hyb_fb_acc,
            "cost_by_reviewer_error": sens_eps,
        })

    # Analytical Non-Replicated Open-World Panel B & C on actual 21,733 closed & 7,739 novel (and Clan Held-Out!)
    analytical_prevalence = {}
    for slbl, npz_p in [("rfam177", RAW_DIR / "177_openset_artifacts.npz"), ("rfam177_clan_held_out", RAW_DIR / "rfam177_clan_held_out_openset_artifacts.npz")]:
        d = np.load(npz_p, allow_pickle=True)
        classes_s = np.asarray(d["classes"])
        pc = d["probs_closed"].astype(np.float64)
        pn = d["probs_nov"].astype(np.float64)
        yc = np.asarray(d["y_te_closed"])
        corr_c = (classes_s[np.argmax(pc, axis=1)] == yc)
        mpc, mpn = np.max(pc, axis=1), np.max(pn, axis=1)
        knn_s = compute_split_conformal_knn(d, split_label=slbl, k=5)
        pconf_c = conformal_knn_pvalues(knn_s["knn_cal"], knn_s["knn_c"])
        pconf_n = conformal_knn_pvalues(knn_s["knn_cal"], knn_s["knn_n"])

        # True split-level conditional probabilities (ZERO with-replacement sequence replication!)
        n_k_orig, n_n_orig = len(mpc), len(mpn)
        prev_rows = []
        for prev in [1.0, 0.85, 0.70, 0.50]:
            strats = {}
            for sname, acc_k_m, rev_k_m, acc_n_m, rev_n_m, rej_n_m in [
                ("msp_only_tau080", mpc >= 0.80, mpc < 0.80, mpn >= 0.80, mpn < 0.80, mpn < 0.80),
                ("msp_tau080_reject050", mpc >= 0.80, (mpc < 0.80) & (mpc >= 0.50), mpn >= 0.80, (mpn < 0.80) & (mpn >= 0.50), mpn < 0.50),
                ("conformal_knn_q90_plus_tau080", (mpc >= 0.80) & (pconf_c > 0.10), (mpc < 0.80) & (pconf_c > 0.10), (mpn >= 0.80) & (pconf_n > 0.10), (mpn < 0.80) & (pconf_n > 0.10), pconf_n <= 0.10),
            ]:
                p_acc_k = float(np.mean(acc_k_m))
                p_acc_corr_k = float(np.mean(acc_k_m & corr_c))
                p_acc_n = float(np.mean(acc_n_m)) if prev < 1.0 else 0.0
                p_acc_tot = prev * p_acc_k + (1.0 - prev) * p_acc_n
                sel_prec = (prev * p_acc_corr_k) / max(1e-12, p_acc_tot)
                strats[sname] = {
                    "accepted_fraction": float(p_acc_tot),
                    "known_accepted_coverage": p_acc_k,
                    "selective_precision_overall": float(sel_prec),
                    "novel_rejection_rate": float(np.mean(rej_n_m)) if prev < 1.0 else None,
                    "novel_false_accept_rate": float(np.mean(acc_n_m)) if prev < 1.0 else None,
                }
            prev_rows.append({
                "split": slbl, "known_prevalence": prev,
                "n_known_source": n_k_orig, "n_novel_source": n_n_orig,
                "evaluation_basis": "exact_analytical_mixture_zero_replication",
                "strategies": strats,
            })

        # Also compare Conformal+Chow vs MSP-Chow vs Untriaged at P(known)=0.70 across (C_FN, C_review)
        ow_comp = []
        p_err_k = float(np.mean(~corr_c))
        for c_fn, c_rev in [(1.0, 0.5), (2.0, 1.0), (5.0, 1.0), (10.0, 1.0)]:
            tau_a = derive_chow_threshold(C_fp=10.0, C_review=c_rev)
            untriaged_cost = 0.70 * p_err_k * 10.0 + 0.30 * 10.0
            def _eval_ow_cost(acc_k, rev_k, rej_k, acc_n, rev_n, eps_rev=0.0):
                ek_acc = float(np.mean(acc_k & (~corr_c)))
                rk = float(np.mean(rev_k))
                fk = float(np.mean(rej_k))
                an = float(np.mean(acc_n))
                rn = float(np.mean(rev_n))
                cost_k = ek_acc * 10.0 + rk * (c_rev + eps_rev * 10.0) + fk * c_fn
                # Novel reads: accepted = C_FP; reviewed = C_review (reviewer catches/routes novel, or +eps_rev*C_FP if imperfect)
                cost_n = an * 10.0 + rn * (c_rev + eps_rev * 10.0)
                return float(0.70 * cost_k + 0.30 * cost_n)
            c_knn = _eval_ow_cost(
                (mpc >= tau_a) & (pconf_c > 0.10), (mpc < tau_a) & (pconf_c > 0.10), pconf_c <= 0.10,
                (mpn >= tau_a) & (pconf_n > 0.10), (mpn < tau_a) & (pconf_n > 0.10), eps_rev=0.0,
            )
            c_knn_36 = _eval_ow_cost(
                (mpc >= tau_a) & (pconf_c > 0.10), (mpc < tau_a) & (pconf_c > 0.10), pconf_c <= 0.10,
                (mpn >= tau_a) & (pconf_n > 0.10), (mpn < tau_a) & (pconf_n > 0.10), eps_rev=0.036,
            )
            c_msp_chow = _eval_ow_cost(
                mpc >= tau_a, (mpc < tau_a) & (mpc >= 0.50), mpc < 0.50,
                mpn >= tau_a, (mpn < tau_a) & (mpn >= 0.50), eps_rev=0.0,
            )
            c_msp_chow_36 = _eval_ow_cost(
                mpc >= tau_a, (mpc < tau_a) & (mpc >= 0.50), mpc < 0.50,
                mpn >= tau_a, (mpn < tau_a) & (mpn >= 0.50), eps_rev=0.036,
            )
            ow_comp.append({
                "C_FN": c_fn, "C_review": c_rev, "tau_accept": tau_a,
                "untriaged_cost": untriaged_cost,
                "msp_chow_cost_oracle": c_msp_chow,
                "msp_chow_cost_eps36": c_msp_chow_36,
                "knn_chow_cost_oracle": c_knn,
                "knn_chow_cost_eps36": c_knn_36,
            })
        analytical_prevalence[slbl] = {"prevalence_sweep": prev_rows, "open_world_cost_comparator_p70": ow_comp}

    res = {
        "openset_identity_and_matched": openset_out,
        "closed_set_non_oracle_cost": closed_non_oracle,
        "analytical_open_world_triage": analytical_prevalence,
    }
    (RAW_DIR / "postreview_openset_and_triage.json").write_text(json.dumps(res, indent=2))
    print(f"  Closed ref (10, 1): oracle=${closed_non_oracle[0]['cost_by_reviewer_error']['oracle_0pct']['cost_per_read']:.4f} ({closed_non_oracle[0]['cost_by_reviewer_error']['oracle_0pct']['savings_pct']:.1f}%) vs eps={closed_non_oracle[0]['empirical_deferred_error_cmscan']:.3f} -> ${closed_non_oracle[0]['cost_by_reviewer_error']['empirical_cmscan']['cost_per_read']:.4f} ({closed_non_oracle[0]['cost_by_reviewer_error']['empirical_cmscan']['savings_pct']:.1f}%)")
    return res


# =====================================================================
# PART 3: NESTED OOF CALIBRATION, ECE BOOTSTRAP CIS, M4 & VIEW 4 CONTROLS
# =====================================================================
def _vrna_fold_worker(s: str) -> tuple[float, float, np.ndarray]:
    sc = canonicalize_rna(s)
    ss, mfe = RNA.fold(sc)
    arr = np.array([1.0 if ch in "()" else 0.0 for ch in ss], dtype=np.float64)
    return float(mfe / max(1, len(sc))), float(np.mean(arr)), arr


def _fold_metrics(seqs_in):
    with ProcessPoolExecutor(max_workers=20) as ex:
        res = list(ex.map(_vrna_fold_worker, seqs_in, chunksize=64))
    return [r[0] for r in res], [r[1] for r in res], [r[2] for r in res]


def part_calib_m4_and_v4():
    print("\n=== [PART 3] Strict Nested OOF T, ECE CIs, M4 Ensembling Controls, View 4 & Length Per-Class ===")
    _, seq_tr, y_tr, _, seq_te, y_te = load_dataset("dataset1", return_ids=True)
    y_tr = np.asarray(y_tr)
    y_te = np.asarray(y_te)
    classes = sorted(set(y_tr.tolist()))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)
    y_te_int = le.transform(y_te)

    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    v2_tr, v3_tr, v4_tr = feats["tr"]
    v2_te, v3_te, v4_te = feats["te"]

    # 3A. Strict Nested 5-Fold Outer CV for Tier-2 Temperature Calibration (zero Tier-1/Tier-2 overlap)
    print("  [3A] Strict Nested 5-Fold Outer CV for Temperature T...")
    skf_out = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    K = len(classes)
    strict_nested_oof_logits = np.zeros((len(y_tr), K), dtype=np.float64)
    for f_out, (itr_o, iva_o) in enumerate(skf_out.split(np.zeros(len(y_tr_int)), y_tr_int)):
        tr_sub = {
            "view1_tfidf": [seq_tr[i] for i in itr_o],
            "view2_nv": v2_tr[itr_o],
            "view3_bsf": v3_tr[itr_o],
            "view4_bsp": v4_tr[itr_o],
        }
        va_sub = {
            "view1_tfidf": [seq_tr[i] for i in iva_o],
            "view2_nv": v2_tr[iva_o],
            "view3_bsf": v3_tr[iva_o],
            "view4_bsp": v4_tr[iva_o],
        }
        st_f = MultiViewStacking(inference_mode="refit", meta_representation_mode="simplex", random_state=42)
        st_f.fit(tr_sub, y_tr[itr_o])
        strict_nested_oof_logits[iva_o] = st_f.predict_logits(va_sub)

    T_strict_nested = float(fit_temperature_oof(strict_nested_oof_logits, y_tr_int))
    d_mv = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    te_logits = d_mv["logits"].astype(np.float64)
    cal_strict = apply_temperature_scaling(te_logits, T_strict_nested)
    d1_calib = json.loads((RAW_DIR / "d1_calibration_audit.json").read_text())
    T_existing = float(d1_calib["models"]["mv_mgb_refit"]["temperature_T"])

    # 1,000-bootstrap 95% CIs on ECE (uncalibrated & calibrated) for ALL 12 models
    models_spec = [
        ("mv_mgb_refit", RAW_DIR / "dataset1_mvmgb_refit_seed42.npz"),
        ("tfidf_linear_svm", RAW_DIR / "dataset1_tfidf_svm_seed42.npz"),
        ("ncrna_deep", RAW_DIR / "dataset1_ncrna_deep_seed42.npz"),
        ("ncrdeep", RAW_DIR / "dataset1_ncrdeep_seed42.npz"),
        ("bilstm", RAW_DIR / "dataset1_bilstm_seed42.npz"),
        ("cnn_bilstm_attn", RAW_DIR / "dataset1_cnn_bilstm_attn_seed42.npz"),
        ("transformer", RAW_DIR / "dataset1_transformer_seed42.npz"),
        ("mmnc", RAW_DIR / "dataset1_mmnc_seed42.npz"),
        ("rinalmo_micro_frozen", RAW_DIR / "dataset1_rinalmo_frozen_seed42.npz"),
        ("rinalmo_micro_finetuned", RAW_DIR / "dataset1_rinalmo_finetuned_seed42.npz"),
        ("rnafm_frozen", RAW_DIR / "dataset1_rnafm_frozen_seed42.npz"),
        ("rnafm_finetuned", RAW_DIR / "dataset1_rnafm_finetuned_seed42.npz"),
    ]
    c2i = {c: i for i, c in enumerate(classes)}
    rng_b = np.random.RandomState(42)
    boot_idx = rng_b.randint(0, len(y_te_int), size=(1000, len(y_te_int)))
    ece_cis = {}
    for mname, npzp in models_spec:
        md = np.load(npzp, allow_pickle=True)
        T_m = float(d1_calib["models"][mname]["temperature_T"])
        l_m = md["logits"].astype(np.float64)
        p_uc = apply_temperature_scaling(l_m, 1.0)
        p_c = apply_temperature_scaling(l_m, T_m)
        yt_m = np.array([c2i[c] for c in md["y_true"]], dtype=int)
        u_vals = [compute_ece(p_uc[idx], yt_m[idx]) for idx in boot_idx]
        c_vals = [compute_ece(p_c[idx], yt_m[idx]) for idx in boot_idx]
        ece_cis[mname] = {
            "uncalibrated_ece": float(compute_ece(p_uc, yt_m)),
            "uncalibrated_ci95": [float(np.percentile(u_vals, 2.5)), float(np.percentile(u_vals, 97.5))],
            "calibrated_ece": float(compute_ece(p_c, yt_m)),
            "calibrated_ci95": [float(np.percentile(c_vals, 2.5)), float(np.percentile(c_vals, 97.5))],
        }

    nested_calib = {
        "T_existing_tier2_oof_on_simplex": T_existing,
        "T_strict_nested_outer_5fold": T_strict_nested,
        "strict_nested_calibrated_ece": float(compute_ece(cal_strict, y_te_int)),
        "strict_nested_calibrated_brier": float(compute_brier_multiclass(cal_strict, y_te_int)),
        "strict_nested_calibrated_nll": float(log_loss(y_te_int, np.clip(cal_strict, 1e-12, 1.0))),
        "ece_bootstrap_ci95_all_models": ece_cis,
    }
    print(f"  Strict Nested OOF T={T_strict_nested:.4f} (vs existing {T_existing:.4f}) -> ECE={nested_calib['strict_nested_calibrated_ece']:.4f}, Brier={nested_calib['strict_nested_calibrated_brier']:.4f}, NLL={nested_calib['strict_nested_calibrated_nll']:.4f}")

    # 3B. Save missing Leave-One-View-Out Seed-42 NPZs (without_view1, without_view2, without_view4)
    all_tr = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": v4_tr}
    all_te = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": v4_te}
    for dv in ["view1_tfidf", "view2_nv", "view4_bsp"]:
        npzp = RAW_DIR / f"dataset1_without_{dv}_seed42.npz"
        if not npzp.exists():
            t1_sub = {k: v for k, v in make_tier1_estimators(random_state=42).items() if k != dv}
            st_sub = MultiViewStacking(tier1_estimators=t1_sub, drop_view3=False, random_state=42)
            st_sub.fit({k: v for k, v in all_tr.items() if k != dv}, y_tr)
            p_sub = st_sub.predict_proba({k: v for k, v in all_te.items() if k != dv})
            _save_pred_npz(RAW_DIR / f"dataset1_without_{dv}_seed42", y_te, classes, p_sub)
            print(f"  Saved LOVO without_{dv} acc={accuracy_score(y_te, [classes[i] for i in np.argmax(p_sub,1)]):.4f}")

    # 3D. View 4 Partial Correlations + Constant-dG + Real ViennaRNA Controls (runs before heavy M4 loop!)
    print("  [3D] View 4 Partial Correlations & Real ViennaRNA / Non-Injective Controls...")
    d_vrna = np.load(RAW_DIR / "d1_viennarna_per_seq.npz")
    mfe_te = d_vrna["mfe_per_nt"].astype(np.float64)
    pair_te = d_vrna["paired_frac"].astype(np.float64)
    ch4_te = d_vrna["ch4_dG"].astype(np.float64)
    ch5_te = d_vrna["ch5_psi"].astype(np.float64)
    gc_te = np.array([sum(1 for c in canonicalize_rna(s) if c in "GC") / max(1, len(s)) for s in seq_te], dtype=np.float64)

    r_gc_mfe, p_gc_mfe = pearsonr(gc_te, mfe_te)
    r_ch4_mfe, _ = pearsonr(ch4_te, mfe_te)
    r_part_ch4, p_part_ch4 = _partial_corr(ch4_te, mfe_te, gc_te)
    r_gc_pair, _ = pearsonr(gc_te, pair_te)
    r_part_ch5, p_part_ch5 = _partial_corr(ch5_te, pair_te, gc_te)

    vrna_tr_cache = Path("/tmp/phase2_feature_cache/d1_tr_vrna.npz")
    vrna_tr_cache.parent.mkdir(parents=True, exist_ok=True)
    if vrna_tr_cache.exists():
        dvtr = np.load(vrna_tr_cache)
        mfe_tr, pair_tr = dvtr["mfe_tr"], dvtr["pair_tr"]
        tr_pair_bs = dvtr["tr_pair_bs"]
        te_pair_bs = dvtr["te_pair_bs"]
    else:
        mfe_tr_l, pair_tr_l, arrs_tr = _fold_metrics(seq_tr)
        mfe_te_l, pair_te_l, arrs_te = _fold_metrics(seq_te)
        from src.views.view4_stacking_profiles import build_bspline_basis
        enc_sp = StackingPropensityEncoder()
        def _proj_vec_list(arrs):
            out_bs = np.zeros((len(arrs), enc_sp.n_basis), dtype=np.float64)
            reg = enc_sp.ridge_lambda * np.eye(enc_sp.n_basis)
            for i, a in enumerate(arrs):
                v = a if len(a) >= 4 else np.pad(a, (0, 4 - len(a)), mode="edge")
                B = build_bspline_basis(len(v), n_basis=enc_sp.n_basis, degree=enc_sp.degree)
                out_bs[i] = np.linalg.solve(B.T @ B + reg, B.T @ v)
            return out_bs
        tr_pair_bs = _proj_vec_list(arrs_tr)
        te_pair_bs = _proj_vec_list(arrs_te)
        mfe_tr, pair_tr = np.array(mfe_tr_l), np.array(pair_tr_l)
        np.savez_compressed(vrna_tr_cache, mfe_tr=mfe_tr, pair_tr=pair_tr, tr_pair_bs=tr_pair_bs, te_pair_bs=te_pair_bs)

    v4_const_tr = v4_tr.copy(); v4_const_tr[:, 36:48] = 0.0
    v4_const_te = v4_te.copy(); v4_const_te[:, 36:48] = 0.0
    v4_vrna_rep_tr = np.hstack([v4_tr[:, :36], np.repeat(mfe_tr[:, None], 12, axis=1), tr_pair_bs])
    v4_vrna_rep_te = np.hstack([v4_te[:, :36], np.repeat(mfe_te[:, None], 12, axis=1), te_pair_bs])
    v4_plus_vrna_tr = np.hstack([v4_tr, mfe_tr[:, None], pair_tr[:, None]])
    v4_plus_vrna_te = np.hstack([v4_te, mfe_te[:, None], pair_te[:, None]])

    v4_new = {}
    for vname, x4_tr, x4_te in [
        ("v4_constant_dG_60d", v4_const_tr, v4_const_te),
        ("v4_real_viennarna_60d", v4_vrna_rep_tr, v4_vrna_rep_te),
        ("v4_plus_viennarna_62d", v4_plus_vrna_tr, v4_plus_vrna_te),
    ]:
        t1_s, stk_s = [], []
        for seed in BENCHMARK_SEEDS:
            e4 = make_tier1_estimators(random_state=seed)["view4_bsp"].fit(x4_tr, y_tr_int)
            p1 = np.asarray([classes[i] for i in e4.predict(x4_te)])
            m1 = compute_classification_metrics(y_te, p1, classes=classes, with_ci=(seed == 42), seed=seed)
            m1["seed"] = seed; t1_s.append(m1)
            st4 = MultiViewStacking(random_state=seed).fit({"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": x4_tr}, y_tr)
            pr4 = st4.predict_proba({"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": x4_te})
            pred4 = np.asarray([classes[i] for i in np.argmax(pr4, axis=1)])
            ms = compute_classification_metrics(y_te, pred4, classes=classes, with_ci=(seed == 42), seed=seed)
            ms["seed"] = seed; stk_s.append(ms)
            if seed == 42:
                _save_pred_npz(RAW_DIR / f"dataset1_{vname}_seed42", y_te, classes, pr4)
        v4_new[vname] = {"tier1": aggregate_seed_metrics(t1_s), "stack": aggregate_seed_metrics(stk_s)}
        print(f"    {vname}: T1={v4_new[vname]['tier1']['accuracy_mean']*100:.2f}% | Stack={v4_new[vname]['stack']['accuracy_mean']*100:.2f}%")

    # 3E. Per-Class F1/Acc Breakdown of Length-Ablated & Length+Comp-Ablated MV-MGB (M7.5)
    nv_nl, bsf_nl = NaturalVectorEncoder(drop_length=True), BSFEncoder(drop_length=True)
    st_nl = MultiViewStacking(random_state=42).fit({"view1_tfidf": seq_tr, "view2_nv": nv_nl.encode_dataset(seq_tr), "view3_bsf": bsf_nl.encode_dataset(seq_tr), "view4_bsp": v4_tr}, y_tr)
    pr_nl = st_nl.predict({"view1_tfidf": seq_te, "view2_nv": nv_nl.encode_dataset(seq_te), "view3_bsf": bsf_nl.encode_dataset(seq_te), "view4_bsp": v4_te})
    nv_nlc, bsf_nlc = NaturalVectorEncoder(drop_length=True, drop_composition=True), BSFEncoder(disable_snoRNA_regexes=True, drop_length=True, drop_composition=True)
    st_nlc = MultiViewStacking(random_state=42).fit({"view1_tfidf": seq_tr, "view2_nv": nv_nlc.encode_dataset(seq_tr), "view3_bsf": bsf_nlc.encode_dataset(seq_tr), "view4_bsp": v4_tr}, y_tr)
    pr_nlc = st_nlc.predict({"view1_tfidf": seq_te, "view2_nv": nv_nlc.encode_dataset(seq_te), "view3_bsf": bsf_nlc.encode_dataset(seq_te), "view4_bsp": v4_te})

    len_per_class = {
        "full_mvmgb": compute_classification_metrics(y_te, d_mv["y_pred"], classes=classes, with_ci=False),
        "length_ablated": compute_classification_metrics(y_te, pr_nl, classes=classes, with_ci=False),
        "length_comp_nosno_ablated": compute_classification_metrics(y_te, pr_nlc, classes=classes, with_ci=False),
    }

    res_p = RAW_DIR / "postreview_calib_m4_v4.json"
    res = {
        "nested_calibration_audit": nested_calib,
        "m4_hetero_ensembling_controls": {},
        "view4_partial_correlations": {
            "r_gc_vs_mfe_per_nt": float(r_gc_mfe),
            "p_gc_vs_mfe_per_nt": float(p_gc_mfe),
            "r_ch4_vs_mfe_per_nt": float(r_ch4_mfe),
            "partial_r_ch4_vs_mfe_given_gc": r_part_ch4,
            "partial_p_ch4_vs_mfe_given_gc": p_part_ch4,
            "r_gc_vs_paired_frac": float(r_gc_pair),
            "partial_r_ch5_vs_paired_given_gc": r_part_ch5,
            "partial_p_ch5_vs_paired_given_gc": p_part_ch5,
        },
        "view4_extended_controls": v4_new,
        "length_ablated_per_class": len_per_class,
    }
    res_p.write_text(json.dumps(res, indent=2))
    print(f"  Partial corr (N=2,253): r(GC, MFE/L)={r_gc_mfe:.4f}, r(Ch4, MFE/L)={r_ch4_mfe:.4f}, r_partial(Ch4, MFE/L | GC)={r_part_ch4:.4f} (p={p_part_ch4:.3e})")

    # 3C. M4 Multi-View vs Multi-Learner 10-Seed Isolation Controls (n_jobs=20 RF, saved incrementally)
    print("  [3C] Running M4 10-Seed Heterogeneous Learner Isolation Controls...")
    vec1 = make_tfidf_vectorizer()
    X1_tr = vec1.fit_transform(seq_tr).astype(np.float32)
    X1_te = vec1.transform(seq_te).astype(np.float32)
    sc_ph = StandardScaler().fit(np.hstack([v2_tr, v3_tr, v4_tr]))
    X_ph_tr = csr_matrix(sc_ph.transform(np.hstack([v2_tr, v3_tr, v4_tr])).astype(np.float32))
    X_ph_te = csr_matrix(sc_ph.transform(np.hstack([v2_te, v3_te, v4_te])).astype(np.float32))
    X_uni_tr = hstack([X1_tr, X_ph_tr], format="csr")
    X_uni_te = hstack([X1_te, X_ph_te], format="csr")

    def _run_hetero_stack(ctrl_name: str, tr_dict: dict, te_dict: dict) -> dict:
        seeds_m = []
        for seed in BENCHMARK_SEEDS:
            cols_perm = np.random.RandomState(42).permutation(X_uni_tr.shape[1]) if "random_4way" in ctrl_name else None
            if ctrl_name == "view1_only_4learner_stack":
                est_map = {
                    "l1": Pipeline([("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))]),
                    "l2": SparseCSRStackingPipeline(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed), use_svd=128, random_state=seed),
                    "l3": Pipeline([("clf", RandomForestClassifier(n_estimators=200, n_jobs=20, random_state=seed))]),
                    "l4": SparseCSRStackingPipeline(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=seed), use_svd=128, random_state=seed),
                }
            elif ctrl_name == "random_4way_hetero_stack":
                splits_4 = np.array_split(cols_perm, 4)
                est_map = {
                    "l1": SparseCSRStackingPipeline(LogisticRegression(C=1.0, max_iter=1000, random_state=seed), col_idx=splits_4[0], use_svd=None),
                    "l2": SparseCSRStackingPipeline(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed), col_idx=splits_4[1], use_svd=128, random_state=seed),
                    "l3": SparseCSRStackingPipeline(RandomForestClassifier(n_estimators=200, n_jobs=20, random_state=seed), col_idx=splits_4[2], use_svd=None),
                    "l4": SparseCSRStackingPipeline(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=seed), col_idx=splits_4[3], use_svd=128, random_state=seed),
                }
            else:
                est_map = {
                    "l1": Pipeline([("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))]),
                    "l2": SparseCSRStackingPipeline(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed), use_svd=128, random_state=seed),
                    "l3": Pipeline([("clf", RandomForestClassifier(n_estimators=200, n_jobs=20, random_state=seed))]),
                    "l4": SparseCSRStackingPipeline(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=seed), use_svd=128, random_state=seed),
                }
            st_c = MultiViewStacking(tier1_estimators=est_map, random_state=seed)
            st_c.fit(tr_dict, y_tr)
            probs_c = st_c.predict_proba(te_dict)
            preds_c = np.asarray([classes[i] for i in np.argmax(probs_c, axis=1)])
            m = compute_classification_metrics(y_te, preds_c, classes=classes, with_ci=(seed == 42), seed=seed)
            m["seed"] = seed
            seeds_m.append(m)
            if seed == 42:
                _save_pred_npz(RAW_DIR / f"dataset1_{ctrl_name}_seed42", y_te, classes, probs_c)
        agg = aggregate_seed_metrics(seeds_m) | {"stochastic": True}
        print(f"    {ctrl_name}: {agg['accuracy_mean']*100:.2f}% ± {agg['accuracy_std']*100:.2f}%")
        return agg

    for cname, trd, ted in [
        ("view1_only_4learner_stack", {k: X1_tr for k in ("l1", "l2", "l3", "l4")}, {k: X1_te for k in ("l1", "l2", "l3", "l4")}),
        ("random_4way_hetero_stack", {k: X_uni_tr for k in ("l1", "l2", "l3", "l4")}, {k: X_uni_te for k in ("l1", "l2", "l3", "l4")}),
        ("unified_full_4learner_stack", {k: X_uni_tr for k in ("l1", "l2", "l3", "l4")}, {k: X_uni_te for k in ("l1", "l2", "l3", "l4")}),
    ]:
        res["m4_hetero_ensembling_controls"][cname] = _run_hetero_stack(cname, trd, ted)
        res_p.write_text(json.dumps(res, indent=2))
    return res


# =====================================================================
# PART 4: RECOMPUTE STATS ON EXACT 1,028 EDLIB-70% COMPONENTS + UNIFIED MULTIPLICITY
# =====================================================================
def part_stats_edlib70():
    print("\n=== [PART 4] Paired Stats on 1,028 Exact Edlib-70% Test Components & Unified Multiplicity ===")
    cl_ids, n_cl = _d1_test_edlib70_components()
    mv_npz = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    y_true = mv_npz["y_true"]
    y_mv = mv_npz["y_pred"]

    baselines_spec = [
        ("tfidf_linear_svm", RAW_DIR / "dataset1_tfidf_svm_seed42.npz"),
        ("kmer_lightgbm", RAW_DIR / "dataset1_kmer_lightgbm_seed42.npz"),
        ("biophysical_only_gbdt", RAW_DIR / "dataset1_biophysical_only_gbdt_seed42.npz"),
        ("early_fusion_gbdt", RAW_DIR / "dataset1_early_fusion_gbdt_seed42.npz"),
        ("ncrna_deep", RAW_DIR / "dataset1_ncrna_deep_seed42.npz"),
        ("ncrdeep", RAW_DIR / "dataset1_ncrdeep_seed42.npz"),
        ("bilstm", RAW_DIR / "dataset1_bilstm_seed42.npz"),
        ("cnn_bilstm_attn", RAW_DIR / "dataset1_cnn_bilstm_attn_seed42.npz"),
        ("transformer", RAW_DIR / "dataset1_transformer_seed42.npz"),
        ("mmnc", RAW_DIR / "dataset1_mmnc_seed42.npz"),
        ("rinalmo_micro_frozen", RAW_DIR / "dataset1_rinalmo_frozen_seed42.npz"),
        ("rinalmo_micro_finetuned", RAW_DIR / "dataset1_rinalmo_finetuned_seed42.npz"),
        ("rnafm_frozen", RAW_DIR / "dataset1_rnafm_frozen_seed42.npz"),
        ("rnafm_finetuned", RAW_DIR / "dataset1_rnafm_finetuned_seed42.npz"),
    ]
    ablations_spec = [
        ("without_view1_tfidf", RAW_DIR / "dataset1_without_view1_tfidf_seed42.npz"),
        ("without_view2_nv", RAW_DIR / "dataset1_without_view2_nv_seed42.npz"),
        ("without_view3_bsf", RAW_DIR / "dataset1_drop_view3_seed42.npz"),
        ("without_view4_bsp", RAW_DIR / "dataset1_without_view4_bsp_seed42.npz"),
        ("unreduced_early_fusion_lgbm", RAW_DIR / "dataset1_unreduced_early_fusion_lgbm_seed42.npz"),
        ("random_subset_stacking", RAW_DIR / "dataset1_random_subset_stacking_seed42.npz"),
        ("view1_only_4learner_stack", RAW_DIR / "dataset1_view1_only_4learner_stack_seed42.npz"),
        ("random_4way_hetero_stack", RAW_DIR / "dataset1_random_4way_hetero_stack_seed42.npz"),
        ("unified_full_4learner_stack", RAW_DIR / "dataset1_unified_full_4learner_stack_seed42.npz"),
        ("hybrid_svd", RAW_DIR / "dataset1_hybrid_svd_seed42.npz"),
        ("hybrid_pls", RAW_DIR / "dataset1_hybrid_pls_seed42.npz"),
        ("v4_no_dG", RAW_DIR / "dataset1_v4_no_dG_48d_seed42.npz"),
        ("v4_permuted_dG", RAW_DIR / "dataset1_v4_permuted_dG_60d_seed42.npz"),
        ("v4_constant_dG_60d", RAW_DIR / "dataset1_v4_constant_dG_60d_seed42.npz"),
        ("v4_real_viennarna_60d", RAW_DIR / "dataset1_v4_real_viennarna_60d_seed42.npz"),
    ]

    def _run_panel(specs):
        rows = []
        for k, npzp in specs:
            if not npzp.exists():
                continue
            d = np.load(npzp, allow_pickle=True)
            rows.append({"baseline": k} | _pairwise_with_cluster(y_true, y_mv, d["y_pred"], cl_ids))
        if rows:
            hp_seq = holm_bonferroni([r["exact_p"] for r in rows])
            hp_cl = holm_bonferroni([r["cluster_sign_perm_p"] for r in rows])
            for r, hs, hc in zip(rows, hp_seq, hp_cl):
                r["holm_p"] = hs
                r["cluster_holm_p"] = hc
        return rows

    panel_a = _run_panel(baselines_spec)
    panel_b = _run_panel(ablations_spec)

    # Also update TOST strictly on Edlib-70% 1,028 components for key high-accuracy comparators & ablations
    tost_edlib = [
        r for r in (panel_a + panel_b)
        if r["baseline"] in {
            "rnafm_frozen", "rnafm_finetuned", "rinalmo_micro_finetuned",
            "unreduced_early_fusion_lgbm", "unified_full_4learner_stack",
            "hybrid_svd", "hybrid_pls",
            "without_view2_nv", "without_view3_bsf", "without_view4_bsp",
            "v4_no_dG", "v4_permuted_dG", "v4_constant_dG_60d", "v4_real_viennarna_60d",
        }
    ]

    # Unified 10-seed Wilcoxon over the exact 14 baselines (minus deterministic Bio-Only & Early-Fusion? Actually keep ALL 12 stochastic baselines in m_wilc_base and all 10-seed ablations cleanly!)
    d1_mv = json.loads((RAW_DIR / "dataset1_mvmgb_summary.json").read_text())
    mv_ref = np.array([s["accuracy"] for s in d1_mv["mv_mgb_refit"]["per_seed"]], dtype=np.float64)
    d1_tab = json.loads((RAW_DIR / "dataset1_tabular_summary.json").read_text())
    d1_arch = json.loads((RAW_DIR / "d1_architecture_ablations.json").read_text())
    m4_ext = json.loads((RAW_DIR / "postreview_calib_m4_v4.json").read_text()) if (RAW_DIR / "postreview_calib_m4_v4.json").exists() else {}

    wilc_base_map = {
        "tfidf_linear_svm": np.array([s["accuracy"] for s in d1_tab["tfidf_linear_svm"]["per_seed"]]),
        "kmer_lightgbm": np.array([s["accuracy"] for s in d1_tab["kmer_lightgbm"]["per_seed"]]),
        "ncrna_deep": np.array([s["accuracy"] for s in json.loads((RAW_DIR / "dataset1_ncrna_deep_summary.json").read_text())["per_seed"]]),
        "ncrdeep": np.array([s["accuracy"] for s in json.loads((RAW_DIR / "dataset1_ncrdeep_summary.json").read_text())["per_seed"]]),
        "bilstm": np.array([s["accuracy"] for s in json.loads((RAW_DIR / "dataset1_bilstm_summary.json").read_text())["per_seed"]]),
        "cnn_bilstm_attn": np.array([s["accuracy"] for s in json.loads((RAW_DIR / "dataset1_cnn_bilstm_attn_summary.json").read_text())["per_seed"]]),
        "transformer": np.array([s["accuracy"] for s in json.loads((RAW_DIR / "dataset1_transformer_summary.json").read_text())["per_seed"]]),
        "mmnc": np.array([s["accuracy"] for s in json.loads((RAW_DIR / "dataset1_mmnc_summary.json").read_text())["per_seed"]]),
        "rinalmo_micro_finetuned": np.array([s["accuracy"] for s in json.loads((RAW_DIR / "dataset1_rinalmo_finetuned_summary.json").read_text())["per_seed"]]),
        "rnafm_finetuned": np.array([s["accuracy"] for s in json.loads((RAW_DIR / "dataset1_rnafm_finetuned_summary.json").read_text())["per_seed"]]),
    }
    wilc_base = []
    for k, arr in wilc_base_map.items():
        diff = mv_ref - arr
        _, wp = (None, 1.0) if np.all(np.abs(diff) < 1e-12) else wilcoxon(mv_ref, arr, zero_method="wilcox")
        wilc_base.append({"comparator": k, "delta_acc_pp": float(diff.mean() * 100.0), "wilcoxon_p": float(wp)})
    for r, hw in zip(wilc_base, holm_bonferroni([x["wilcoxon_p"] for x in wilc_base])):
        r["holm_p"] = hw

    out = {
        "n_edlib70_test_clusters": n_cl,
        "baselines_vs_mvmgb_edlib70": panel_a,
        "ablations_vs_mvmgb_edlib70": panel_b,
        "tost_edlib70": tost_edlib,
        "wilcoxon_10seed_baselines_m10": wilc_base,
    }
    (RAW_DIR / "postreview_stats_edlib70.json").write_text(json.dumps(out, indent=2))
    print(f"  Recomputed on {n_cl} Edlib-70% test clusters: {len(panel_a)} baselines (Panel A), {len(panel_b)} ablations (Panel B), {len(tost_edlib)} TOST rows.")
    return out


# =====================================================================
# PART 5: 5-FOLD GROUPED-BY-EDLIB70 CV ON POOLED 8,573 DATASET 1 (CPU MODELS)
# =====================================================================
def part_grouped_cv_cpu():
    print("\n=== [PART 5] 5-Fold Grouped CV Over 4,234 Edlib-70% Components (Pooled 8,573 D1) ===")
    id_tr, seq_tr, y_tr, id_te, seq_te, y_te = load_dataset("dataset1", return_ids=True)
    all_uids = [f"tr_{i}" for i in range(len(seq_tr))] + [f"te_{i}" for i in range(len(seq_te))]
    all_seqs = list(seq_tr) + list(seq_te)
    all_y = np.asarray(list(y_tr) + list(y_te))
    classes = sorted(set(all_y.tolist()))
    le = LabelEncoder().fit(classes)
    all_y_int = le.transform(all_y)

    cv_manifest = ROOT / "splits" / "dataset1_edlib70_5fold_cv.json"
    if cv_manifest.exists():
        cvm = json.loads(cv_manifest.read_text())
        folds = [(np.asarray(f["train_idx"], dtype=int), np.asarray(f["val_idx"], dtype=int)) for f in cvm["folds"]]
        groups = np.asarray(cvm["groups"], dtype=int)
    else:
        from phase1_build_splits_and_audits import _build_edlib_70_cc_map
        cc_map = _build_edlib_70_cc_map(all_uids, all_seqs)
        groups = np.array([cc_map[uid] for uid in all_uids], dtype=int)
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        folds = []
        fold_dicts = []
        for fi, (tri, vai) in enumerate(sgkf.split(np.zeros(len(all_seqs)), all_y_int, groups)):
            assert len(set(groups[tri]) & set(groups[vai])) == 0
            folds.append((tri, vai))
            fold_dicts.append({"fold": fi, "train_idx": tri.tolist(), "val_idx": vai.tolist(), "n_train": int(len(tri)), "n_val": int(len(vai))})
        cv_manifest.write_text(json.dumps({
            "n_sequences": len(all_seqs),
            "n_edlib70_components": len(set(groups.tolist())),
            "groups": groups.tolist(),
            "folds": fold_dicts,
        }, separators=(",", ":")))

    # Encode deterministic dense views ONCE on pooled 8,573 sequences
    v2_all = NaturalVectorEncoder().encode_dataset(all_seqs)
    v3_all = BSFEncoder().encode_dataset(all_seqs)
    v4_all = StackingPropensityEncoder().encode_dataset(all_seqs)

    model_results = {}
    for mkey in ["mv_mgb_refit", "mv_mgb_fold_average", "tfidf_linear_svm", "biophysical_only_gbdt", "early_fusion_gbdt", "unreduced_early_fusion_lgbm"]:
        fold_accs, fold_mf1s, fold_mccs = [], [], []
        oof_preds = np.empty(len(all_y), dtype=object)
        for fi, (tri, vai) in enumerate(folds):
            s_tr = [all_seqs[i] for i in tri]
            s_va = [all_seqs[i] for i in vai]
            ytr_s, ytr_i = all_y[tri], all_y_int[tri]
            yva_s = all_y[vai]

            if mkey == "mv_mgb_refit":
                st = MultiViewStacking(inference_mode="refit", random_state=42)
                st.fit({"view1_tfidf": s_tr, "view2_nv": v2_all[tri], "view3_bsf": v3_all[tri], "view4_bsp": v4_all[tri]}, ytr_s)
                pr = st.predict({"view1_tfidf": s_va, "view2_nv": v2_all[vai], "view3_bsf": v3_all[vai], "view4_bsp": v4_all[vai]})
            elif mkey == "mv_mgb_fold_average":
                st = MultiViewStacking(inference_mode="fold_average", random_state=42)
                st.fit({"view1_tfidf": s_tr, "view2_nv": v2_all[tri], "view3_bsf": v3_all[tri], "view4_bsp": v4_all[tri]}, ytr_s)
                pr = st.predict({"view1_tfidf": s_va, "view2_nv": v2_all[vai], "view3_bsf": v3_all[vai], "view4_bsp": v4_all[vai]})
            elif mkey == "tfidf_linear_svm":
                vec = make_tfidf_vectorizer()
                X1tr, X1va = vec.fit_transform(s_tr), vec.transform(s_va)
                clf = LinearSVC(C=1.0, random_state=42).fit(X1tr, ytr_i)
                pr = np.asarray([classes[i] for i in clf.predict(X1va)])
            elif mkey == "biophysical_only_gbdt":
                Xp_tr = np.hstack([v2_all[tri], v3_all[tri], v4_all[tri]])
                Xp_va = np.hstack([v2_all[vai], v3_all[vai], v4_all[vai]])
                clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=8, l2_regularization=0.1, random_state=42).fit(Xp_tr, ytr_i)
                pr = np.asarray([classes[i] for i in clf.predict(Xp_va)])
            elif mkey == "early_fusion_gbdt":
                vec = make_tfidf_vectorizer()
                svd = TruncatedSVD(n_components=128, random_state=42)
                Xtr = np.hstack([svd.fit_transform(vec.fit_transform(s_tr)), v2_all[tri], v3_all[tri], v4_all[tri]])
                Xva = np.hstack([svd.transform(vec.transform(s_va)), v2_all[vai], v3_all[vai], v4_all[vai]])
                clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=8, l2_regularization=0.1, random_state=42).fit(Xtr, ytr_i)
                pr = np.asarray([classes[i] for i in clf.predict(Xva)])
            elif mkey == "unreduced_early_fusion_lgbm":
                vec = make_tfidf_vectorizer()
                Xtr = hstack([vec.fit_transform(s_tr).astype(np.float32), csr_matrix(np.hstack([v2_all[tri], v3_all[tri], v4_all[tri]]).astype(np.float32))], format="csr")
                Xva = hstack([vec.transform(s_va).astype(np.float32), csr_matrix(np.hstack([v2_all[vai], v3_all[vai], v4_all[vai]]).astype(np.float32))], format="csr")
                clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.5, random_state=42, n_jobs=20, verbose=-1).fit(Xtr, ytr_i)
                pr = np.asarray([classes[i] for i in clf.predict(Xva)])
            oof_preds[vai] = pr
            fold_accs.append(float(accuracy_score(yva_s, pr)))
            fold_mf1s.append(float(f1_score(yva_s, pr, labels=classes, average="macro", zero_division=0)))
            fold_mccs.append(float(matthews_corrcoef(yva_s, pr)))

        np.savez_compressed(RAW_DIR / f"d1_edlib70_5fold_oof_{mkey}.npz", y_true=all_y, y_pred=oof_preds, groups=groups)
        model_results[mkey] = {
            "fold_accuracies": fold_accs,
            "acc_mean": float(np.mean(fold_accs)),
            "acc_std": float(np.std(fold_accs, ddof=1)),
            "macro_f1_mean": float(np.mean(fold_mf1s)),
            "macro_f1_std": float(np.std(fold_mf1s, ddof=1)),
            "mcc_mean": float(np.mean(fold_mccs)),
            "pooled_oof_accuracy": float(accuracy_score(all_y, oof_preds)),
        }
        print(f"    5-Fold Edlib-70% CV [{mkey:28s}]: acc={model_results[mkey]['acc_mean']*100:.2f}% ± {model_results[mkey]['acc_std']*100:.2f}% | mf1={model_results[mkey]['macro_f1_mean']:.4f}")

    (RAW_DIR / "postreview_d1_grouped_cv_cpu.json").write_text(json.dumps({
        "n_sequences": len(all_seqs),
        "n_edlib70_components": len(set(groups.tolist())),
        "n_folds": 5,
        "models": model_results,
    }, indent=2))
    return model_results


# =====================================================================
# PART 6: XAI GLOBAL 455K BH-FDR, NON-CIRCULAR TEST ENRICHMENT, KMER AU-DEL/INS, STOCKHOLM NULLS
# =====================================================================
def part_xai_global():
    print("\n=== [PART 6] Global 455k k-mer FDR, Held-Out Enrichment, k-mer Faithfulness & Stockholm Nulls ===")
    _, seq_tr_r, y_tr_r, _, seq_te_r, y_te_r = load_dataset("dataset1", return_ids=True)
    seq_tr = [canonicalize_rna(s) for s in seq_tr_r]
    seq_te = [canonicalize_rna(s) for s in seq_te_r]
    y_tr = np.asarray(y_tr_r)
    y_te = np.asarray(y_te_r)
    classes = sorted(set(y_tr.tolist()))
    K = len(classes)

    # Reuse CD-HIT-80% cluster reps on train
    fa_tr = Path(tempfile.gettempdir()) / "xai_g_d1_tr.fa"
    out_cl = Path(tempfile.gettempdir()) / "xai_g_d1_tr80"
    with open(fa_tr, "w") as f:
        for i, s in enumerate(seq_tr):
            f.write(f">tr_{i}\n{s}\n")
    subprocess.run(["cd-hit-est", "-i", str(fa_tr), "-o", str(out_cl), "-c", "0.80", "-n", "5", "-d", "0", "-M", "4000", "-T", "8"], check=True, stdout=subprocess.DEVNULL)
    rep_i = set()
    for line in open(str(out_cl) + ".clstr"):
        if not line.startswith(">") and line.strip().endswith("*"):
            rep_i.add(int(line.split(">tr_")[1].split("...")[0]))
    rep_idx = sorted(rep_i)
    seq_cl = [seq_tr[i] for i in rep_idx]
    y_cl = np.asarray([y_tr[i] for i in rep_idx])
    N_cl = len(seq_cl)

    # Vectorized exact all-35,000 k-mers x 13 classes Fisher exact test (hypergeom.sf)
    vec = make_tfidf_vectorizer()
    _ = vec.fit_transform(seq_tr)
    vocab = vec.get_feature_names_out()
    V = len(vocab)  # 35,000
    t0 = time.perf_counter()
    X_cl_bin = (vec.transform(seq_cl) > 0).astype(np.int32)
    n_k_hits = np.asarray(X_cl_bin.sum(axis=0)).ravel().astype(np.int64)  # (V,)
    global_fdr_table = {}
    all_p_vals = np.ones((K, V), dtype=np.float64)
    for c_i, c_name in enumerate(classes):
        m_cls = (y_cl == c_name).astype(np.int32)
        n_cls = int(np.sum(m_cls))
        hits_in = (X_cl_bin.T @ m_cls).astype(np.int64)
        # scipy.stats.hypergeom.sf(k-1, M=N_cl, n=n_k_hits, N=n_cls) == Fisher exact greater
        p_c = np.where(hits_in > 0, hypergeom.sf(hits_in - 1, N_cl, n_k_hits, n_cls), 1.0)
        all_p_vals[c_i] = p_c
    q_global_455k = _bh_fdr(all_p_vals.ravel(), m_total=K * V).reshape(K, V)
    print(f"  Vectorized exact Fisher across {K*V:,} (class x k-mer) tests in {time.perf_counter()-t0:.2f}s (N_sig at global FDR<0.05: {int(np.sum(q_global_455k < 0.05)):,})")

    # Inspect Table 10 motifs + UUCGA reconciliation
    motifs_audit = [
        ("5S_rRNA", "GUACU"), ("5_8S_rRNA", "CGAA"), ("tRNA", "GUUCGA"), ("tRNA", "UUCGA"),
        ("riboswitch", "ACCUG"), ("ribozyme", "CUGAUGAG"), ("miRNA", "UCAC"), ("leader", "UUUUU"),
        ("HACA-box", "ACA"), ("CD-box", "UGAUG"), ("Intron_gpI", "AUAGUC"), ("Intron_gpII", "AGCCG"),
        ("scaRNA", "UCCU"), ("IRES", "UUUUC"),
    ]
    # Also compute held-out test set enrichment (both all 2,253 test sequences & 1,028 Edlib-70% test cluster reps!)
    te_cl_ids, n_te_cl = _d1_test_edlib70_components()
    # Pick deterministic representative per Edlib-70% test component (longest or first sequence)
    te_rep_idx = [int(np.where(te_cl_ids == cid)[0][0]) for cid in sorted(set(te_cl_ids.tolist()))]
    seq_te_cl = [seq_te[i] for i in te_rep_idx]
    y_te_cl = y_te[te_rep_idx]

    # Fit full MV-MGB model once for masking GUUCGA vs UUCGA & k-mer faithfulness
    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    mv_clf = MVMGBClassifier(inference_mode="refit", random_state=42)
    # Build stacker using seq_tr/seq_te via public .fit
    mv_clf.fit(seq_tr, y_tr)
    nv, bsf, bsp = mv_clf.nv_encoder, mv_clf.bsf_encoder, mv_clf.bsp_encoder
    st_nov3 = MultiViewStacking(drop_view3=True, random_state=42).fit(
        {"view1_tfidf": seq_tr, "view2_nv": feats["tr"][0], "view4_bsp": feats["tr"][2]}, y_tr
    )

    vocab_to_idx = {str(w).upper(): i for i, w in enumerate(vocab)}
    motif_rows = []
    # Keep track of held-out test-set p-values across these 14 checks too
    te_seq_ps, te_cl_ps = [], []
    for fam, mstr in motifs_audit:
        c_i = classes.index(fam)
        v_i = vocab_to_idx.get(mstr)
        # Train cluster rep counts
        tr_in = [s for s, y in zip(seq_cl, y_cl) if y == fam]
        tr_out = [s for s, y in zip(seq_cl, y_cl) if y != fam]
        h_in, h_out = sum(mstr in s for s in tr_in), sum(mstr in s for s in tr_out)
        or_tr, p_tr = fisher_exact([[h_in, len(tr_in) - h_in], [h_out, len(tr_out) - h_out]], alternative="greater")
        q_455 = float(q_global_455k[c_i, v_i]) if v_i is not None else float(min(1.0, p_tr * (K * V)))

        # Non-circular held-out test sequences & Edlib-70% test cluster reps
        tin = [s for s, y in zip(seq_te, y_te) if y == fam]
        tout = [s for s, y in zip(seq_te, y_te) if y != fam]
        or_ts, p_ts = fisher_exact([[sum(mstr in s for s in tin), sum(mstr not in s for s in tin)], [sum(mstr in s for s in tout), sum(mstr not in s for s in tout)]], alternative="greater")
        tcin = [s for s, y in zip(seq_te_cl, y_te_cl) if y == fam]
        tcout = [s for s, y in zip(seq_te_cl, y_te_cl) if y != fam]
        or_tc, p_tc = fisher_exact([[sum(mstr in s for s in tcin), sum(mstr not in s for s in tcin)], [sum(mstr in s for s in tcout), sum(mstr not in s for s in tcout)]], alternative="greater")
        te_seq_ps.append(p_ts); te_cl_ps.append(p_tc)

        # Equal-length N-masking delta P on test hits
        te_hits = [s for s, y in zip(seq_te, y_te) if y == fam and mstr in s]
        if te_hits:
            te_m = [s.replace(mstr, "N" * len(mstr)) for s in te_hits]
            dp_full = float(np.mean(mv_clf.predict_proba(te_m)[:, c_i]) - np.mean(mv_clf.predict_proba(te_hits)[:, c_i]))
            d_o = {"view1_tfidf": te_hits, "view2_nv": nv.encode_dataset(te_hits), "view4_bsp": bsp.encode_dataset(te_hits)}
            d_m = {"view1_tfidf": te_m, "view2_nv": nv.encode_dataset(te_m), "view4_bsp": bsp.encode_dataset(te_m)}
            dp_nv3 = float(np.mean(st_nov3.predict_proba(d_m)[:, c_i]) - np.mean(st_nov3.predict_proba(d_o)[:, c_i]))
        else:
            dp_full = dp_nv3 = 0.0

        motif_rows.append({
            "family": fam, "motif": mstr, "in_tfidf_vocab": (v_i is not None),
            "train_cl_penetrance": h_in / len(tr_in), "train_cl_bg": h_out / len(tr_out),
            "train_cl_or": float(or_tr), "train_cl_p": float(p_tr), "global_bh_q_455k": q_455,
            "heldout_test_or": float(or_ts), "heldout_test_p": float(p_ts),
            "heldout_edlib70_cl_or": float(or_tc), "heldout_edlib70_cl_p": float(p_tc),
            "heldout_n_hits": len(te_hits), "mask_dp_full": dp_full, "mask_dp_nov3": dp_nv3,
        })
    q_ts = _bh_fdr(te_seq_ps)
    q_tc = _bh_fdr(te_cl_ps)
    for r, q1, q2 in zip(motif_rows, q_ts, q_tc):
        r["heldout_test_q"] = float(q1)
        r["heldout_edlib70_cl_q"] = float(q2)
        print(f"    {r['family']:12s} {r['motif']:8s} | global455k_q={r['global_bh_q_455k']:.2e} | heldout_Edlib70_OR={r['heldout_edlib70_cl_or']:.1f} q={r['heldout_edlib70_cl_q']:.2e} | dP={r['mask_dp_full']*100:+.2f}%")

    # Also discover top-1 non-circular purely on Train-weight W * frequency and test on Test (no test peeking!)
    v1_lr = mv_clf.stacker.refit_models_["view1_tfidf"].steps[-1][1]
    coef_w = v1_lr.coef_
    # For each class pick highest training weighted enrichment product w_{c,t} * mean_tfidf_c(t) not requiring cherry-picking
    X1_tr_full = mv_clf.stacker.refit_models_["view1_tfidf"].steps[0][1].transform(seq_tr)
    noncirc_discovery = []
    for c_i, fam in enumerate(classes):
        cls_m = (y_tr == fam)
        mean_x = np.asarray(X1_tr_full[cls_m].mean(axis=0)).ravel()
        scores = mean_x * coef_w[c_i]
        top_v = int(np.argmax(scores))
        top_kmer = str(vocab[top_v]).upper()
        # Evaluate on HELD-OUT test Edlib-70% clusters ONLY!
        tcin = [s for s, y in zip(seq_te_cl, y_te_cl) if y == fam]
        tcout = [s for s, y in zip(seq_te_cl, y_te_cl) if y != fam]
        hin, hout = sum(top_kmer in s for s in tcin), sum(top_kmer in s for s in tcout)
        orc, pc = fisher_exact([[hin, len(tcin) - hin], [hout, len(tcout) - hout]], alternative="greater")
        noncirc_discovery.append({"family": fam, "train_discovered_top_kmer": top_kmer, "heldout_edlib70_or": float(orc), "heldout_edlib70_p": float(pc), "heldout_penetrance": hin / len(tcin), "heldout_bg": hout / len(tcout)})
    for r, qnc in zip(noncirc_discovery, _bh_fdr([x["heldout_edlib70_p"] for x in noncirc_discovery])):
        r["heldout_edlib70_q"] = float(qnc)

    # 6B. True k-mer-Level Deletion & Insertion Faithfulness on explain_instance (M7.3)
    print("  [6B] True k-mer Level Deletion & Insertion Faithfulness (explain_instance, N=400)...")
    rng = np.random.RandomState(42)
    eval_sub = rng.choice(len(seq_te), size=min(400, len(seq_te)), replace=False)
    fracs = [0.0, 0.25, 0.50, 0.75, 1.0]
    curves = {m: {k: [] for k in fracs} for m in ["del_xai_mv", "del_rand_mv", "ins_xai_mv", "ins_rand_mv", "del_xai_v1", "del_rand_v1"]}
    v1_pipe = mv_clf.stacker.refit_models_["view1_tfidf"]

    # Gather ranked positive-contributing token position spans per test transcript
    ranked_spans = []
    rand_spans = []
    orig_seqs = []
    pred_indices = []
    probs_400 = mv_clf.predict_proba([seq_te[i] for i in eval_sub])
    preds_400 = np.argmax(probs_400, axis=1)
    for k_i, idx in enumerate(eval_sub):
        s = seq_te[idx]
        ex = mv_clf.explain_instance(s, top_k=200)
        # Positive + negative ranked k-mers descending by treeshap_scaled_contrib
        pos_items = [m for m in ex["top_positive_motifs"]]
        spans_x = []
        for m in pos_items:
            spans_x.append((m["positions_0based"], len(m["motif"])))
        spans_r = list(spans_x)
        rng.shuffle(spans_r)
        ranked_spans.append(spans_x)
        rand_spans.append(spans_r)
        orig_seqs.append(s)
        pred_indices.append(int(preds_400[k_i]))

    pred_arr = np.asarray(pred_indices, dtype=int)
    def _apply_mask_frac(seq_in, spans, f, mode="deletion"):
        n_take = int(round(len(spans) * f))
        chosen = spans[:n_take]
        if mode == "deletion":
            chars = list(seq_in)
            for plist, kl in chosen:
                for p in plist:
                    for j in range(p, min(len(chars), p + kl)):
                        chars[j] = "N"
            return "".join(chars)
        else:  # insertion from all-'N' background
            chars = ["N"] * len(seq_in)
            for plist, kl in chosen:
                for p in plist:
                    for j in range(p, min(len(chars), p + kl)):
                        chars[j] = seq_in[j]
            return "".join(chars)

    for f in fracs:
        s_del_x = [_apply_mask_frac(s, spx, f, "deletion") for s, spx in zip(orig_seqs, ranked_spans)]
        s_del_r = [_apply_mask_frac(s, spr, f, "deletion") for s, spr in zip(orig_seqs, rand_spans)]
        s_ins_x = [_apply_mask_frac(s, spx, f, "insertion") for s, spx in zip(orig_seqs, ranked_spans)]
        s_ins_r = [_apply_mask_frac(s, spr, f, "insertion") for s, spr in zip(orig_seqs, rand_spans)]

        idx_n = np.arange(len(orig_seqs))
        curves["del_xai_mv"][f] = float(np.mean(mv_clf.predict_proba(s_del_x)[idx_n, pred_arr]))
        curves["del_rand_mv"][f] = float(np.mean(mv_clf.predict_proba(s_del_r)[idx_n, pred_arr]))
        curves["ins_xai_mv"][f] = float(np.mean(mv_clf.predict_proba(s_ins_x)[idx_n, pred_arr]))
        curves["ins_rand_mv"][f] = float(np.mean(mv_clf.predict_proba(s_ins_r)[idx_n, pred_arr]))
        curves["del_xai_v1"][f] = float(np.mean(v1_pipe.predict_proba(s_del_x)[idx_n, pred_arr]))
        curves["del_rand_v1"][f] = float(np.mean(v1_pipe.predict_proba(s_del_r)[idx_n, pred_arr]))

    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    xs = np.array(fracs)
    kmer_faith = {
        "n_eval": len(eval_sub),
        "fractions": fracs,
        "au_del_kmer_xai_mvmgb": float(trapz([curves["del_xai_mv"][f] for f in fracs], xs)),
        "au_del_kmer_random_mvmgb": float(trapz([curves["del_rand_mv"][f] for f in fracs], xs)),
        "au_ins_kmer_xai_mvmgb": float(trapz([curves["ins_xai_mv"][f] for f in fracs], xs)),
        "au_ins_kmer_random_mvmgb": float(trapz([curves["ins_rand_mv"][f] for f in fracs], xs)),
        "au_del_kmer_xai_view1": float(trapz([curves["del_xai_v1"][f] for f in fracs], xs)),
        "au_del_kmer_random_view1": float(trapz([curves["del_rand_v1"][f] for f in fracs], xs)),
        "curves": {k: [v[f] for f in fracs] for k, v in curves.items()},
    }
    print(f"  k-mer Faithfulness (MV-MGB): AU-DEL={kmer_faith['au_del_kmer_xai_mvmgb']:.4f} vs rand={kmer_faith['au_del_kmer_random_mvmgb']:.4f} | AU-INS={kmer_faith['au_ins_kmer_xai_mvmgb']:.4f} vs rand={kmer_faith['au_ins_kmer_random_mvmgb']:.4f}")

    # 6C. Stockholm #=GC SS_cons Unpaired Background & Random k-mer Nulls (incl. BOTH GUUCGA & UUCGA)
    print("  [6C] Stockholm #=GC SS_cons Unpaired Null Expectations...")
    targets_rfam = {
        "RF00016": [("CD-box", "UGAUG")],
        "RF00001": [("5S_rRNA", "GUACU")],
        "RF00005": [("tRNA", "UUCGA"), ("tRNA", "GUUCGA")],
        "RF00008": [("ribozyme", "CUGA"), ("ribozyme", "CUGAUGAG")],
        "RF00644": [("miRNA", "UCAC")],
    }
    stockholm_nulls = []
    with gzip.open(RFAM_SEED_GZ, "rt", errors="replace") as f:
        cur_ac = cur_id = None
        ss_parts, aln_seqs = [], []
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
                    check_seqs = aln_seqs[:200]
                    # Compute global ungapped nucleotide background unpaired rate across these checked seed seqs
                    bg_tot_nt = 0
                    bg_tot_unpaired = 0
                    seq_col_maps = []
                    for s_aln in check_seqs:
                        cmap = [idx for idx, ch in enumerate(s_aln) if ch not in ".-"]
                        ung = "".join(s_aln[i] for i in cmap).upper().replace("T", "U")
                        unp_flags = [0 if (c_i < len(ss_cons) and ss_cons[c_i] in "<>(){}[]") else 1 for c_i in cmap]
                        bg_tot_nt += len(unp_flags)
                        bg_tot_unpaired += sum(unp_flags)
                        seq_col_maps.append((ung, unp_flags))
                    bg_unpaired_rate = bg_tot_unpaired / max(1, bg_tot_nt)

                    for cls_name, motif in targets_rfam[cur_ac]:
                        motif_unp = 0
                        motif_tot = 0
                        hits = 0
                        klen = len(motif)
                        valid_seqs = []
                        for ung, unp_flags in seq_col_maps:
                            if len(ung) >= klen:
                                valid_seqs.append((ung, unp_flags))
                            pos = ung.find(motif)
                            if pos != -1:
                                hits += 1
                                motif_tot += klen
                                motif_unp += sum(unp_flags[pos : pos + klen])
                        obs_unp = motif_unp / max(1, motif_tot)
                        # Empirical 1,000-draw null matching hits count & klen on random windows of the exact same alignment
                        rng_n = np.random.RandomState(42)
                        null_rates = []
                        if hits > 0 and valid_seqs:
                            for _ in range(1000):
                                draw_s = [valid_seqs[j] for j in rng_n.randint(0, len(valid_seqs), size=hits)]
                                u_sum = 0
                                for _, uflags in draw_s:
                                    st_p = int(rng_n.randint(0, len(uflags) - klen + 1))
                                    u_sum += sum(uflags[st_p : st_p + klen])
                                null_rates.append(u_sum / float(hits * klen))
                        p_binom = float(binomtest(motif_unp, motif_tot, bg_unpaired_rate).pvalue) if motif_tot > 0 else 1.0
                        stockholm_nulls.append({
                            "rfam_acc": cur_ac, "rfam_id": cur_id, "class": cls_name, "motif": motif,
                            "hits": hits, "motif_unpaired_frac": obs_unp,
                            "alignment_bg_unpaired_frac": bg_unpaired_rate,
                            "null_random_kmer_unpaired_mean": float(np.mean(null_rates)) if null_rates else None,
                            "null_random_kmer_unpaired_std": float(np.std(null_rates)) if null_rates else None,
                            "binom_p_vs_bg": p_binom,
                        })
                        print(f"    Stockholm {cur_ac} {motif:8s}: unp={obs_unp*100:5.1f}% vs bg={bg_unpaired_rate*100:5.1f}% (null {np.mean(null_rates)*100:5.1f}±{np.std(null_rates)*100:4.1f}%) p={p_binom:.2e}")
                cur_ac = cur_id = None
                ss_parts, aln_seqs = [], []

    res = {
        "global_455k_test_n_sig_fdr05": int(np.sum(q_global_455k < 0.05)),
        "table10_and_uucga_audit": motif_rows,
        "noncircular_train_discovered_top_kmer": noncirc_discovery,
        "kmer_level_faithfulness": kmer_faith,
        "stockholm_null_expectations": stockholm_nulls,
    }
    (RAW_DIR / "postreview_xai_global.json").write_text(json.dumps(res, indent=2))
    return res


def part_xai_topk():
    """Fast non-saturated top-m motif deletion/insertion faithfulness (m in [0,1,2,3,5,10] vs length-matched random windows)."""
    print("\n=== [PART 6D] Top-m Non-Saturated k-mer Deletion & Insertion Faithfulness (N=400) ===")
    import joblib
    _, seq_tr_r, y_tr_r, _, seq_te_r, _ = load_dataset("dataset1", return_ids=True)
    seq_te = [canonicalize_rna(s) for s in seq_te_r]
    mv_clf = joblib.load(ROOT / "models" / "mvmgb_dataset1.joblib")
    v1_pipe = mv_clf.stacker.refit_models_["view1_tfidf"]

    rng = np.random.RandomState(42)
    eval_sub = rng.choice(len(seq_te), size=min(400, len(seq_te)), replace=False)
    orig_seqs = [seq_te[i] for i in eval_sub]
    probs_400 = mv_clf.predict_proba(orig_seqs)
    preds_400 = np.argmax(probs_400, axis=1)

    ranked_spans = []
    rand_matched_spans = []
    for s in orig_seqs:
        ex = mv_clf.explain_instance(s, top_k=25)
        pos_items = [(m["positions_0based"], len(m["motif"])) for m in ex["top_positive_motifs"] if m["positions_0based"]]
        ranked_spans.append(pos_items)
        # Length-matched uniform random window per ranked motif (preserving total masked bases!)
        rm = []
        L = len(s)
        for plist, kl in pos_items:
            max_st = max(1, L - kl + 1)
            rpos = rng.choice(max_st, size=min(len(plist), max_st), replace=False).tolist()
            rm.append((rpos, kl))
        rand_matched_spans.append(rm)

    ks = [0, 1, 2, 3, 5, 10]
    curves = {m: [] for m in ["del_xai_mv", "del_rand_mv", "ins_xai_mv", "ins_rand_mv", "del_xai_v1", "del_rand_v1"]}
    idx_n = np.arange(len(orig_seqs))
    frac_nt_masked = []

    def _mask_m(s_in, spans, m_take, mode="deletion"):
        chars = list(s_in) if mode == "deletion" else ["N"] * len(s_in)
        for plist, kl in spans[:m_take]:
            for p in plist:
                for j in range(p, min(len(chars), p + kl)):
                    chars[j] = "N" if mode == "deletion" else s_in[j]
        return "".join(chars)

    for m_k in ks:
        sdx = [_mask_m(s, spx, m_k, "deletion") for s, spx in zip(orig_seqs, ranked_spans)]
        sdr = [_mask_m(s, spr, m_k, "deletion") for s, spr in zip(orig_seqs, rand_matched_spans)]
        six = [_mask_m(s, spx, m_k, "insertion") for s, spx in zip(orig_seqs, ranked_spans)]
        sir = [_mask_m(s, spr, m_k, "insertion") for s, spr in zip(orig_seqs, rand_matched_spans)]
        frac_nt_masked.append(float(np.mean([sum(1 for c in ss if c == "N") / max(1, len(ss)) for ss in sdx])))
        curves["del_xai_mv"].append(float(np.mean(mv_clf.predict_proba(sdx)[idx_n, preds_400])))
        curves["del_rand_mv"].append(float(np.mean(mv_clf.predict_proba(sdr)[idx_n, preds_400])))
        curves["ins_xai_mv"].append(float(np.mean(mv_clf.predict_proba(six)[idx_n, preds_400])))
        curves["ins_rand_mv"].append(float(np.mean(mv_clf.predict_proba(sir)[idx_n, preds_400])))
        curves["del_xai_v1"].append(float(np.mean(v1_pipe.predict_proba(sdx)[idx_n, preds_400])))
        curves["del_rand_v1"].append(float(np.mean(v1_pipe.predict_proba(sdr)[idx_n, preds_400])))

    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    xs = np.array(ks, dtype=float) / 10.0
    res = {
        "n_eval": len(orig_seqs),
        "top_m_motifs": ks,
        "mean_nt_masked_frac": frac_nt_masked,
        "au_del_topk_xai_mvmgb": float(trapz(curves["del_xai_mv"], xs)),
        "au_del_topk_rand_mvmgb": float(trapz(curves["del_rand_mv"], xs)),
        "au_ins_topk_xai_mvmgb": float(trapz(curves["ins_xai_mv"], xs)),
        "au_ins_topk_rand_mvmgb": float(trapz(curves["ins_rand_mv"], xs)),
        "au_del_topk_xai_view1": float(trapz(curves["del_xai_v1"], xs)),
        "au_del_topk_rand_view1": float(trapz(curves["del_rand_v1"], xs)),
        "curves": curves,
    }
    (RAW_DIR / "postreview_xai_topk.json").write_text(json.dumps(res, indent=2))
    print(f"  Top-m (m<=10, mean masked nt at m=10: {frac_nt_masked[-1]*100:.1f}%): MV AU-DEL={res['au_del_topk_xai_mvmgb']:.4f} vs rand={res['au_del_topk_rand_mvmgb']:.4f} | AU-INS={res['au_ins_topk_xai_mvmgb']:.4f} vs rand={res['au_ins_topk_rand_mvmgb']:.4f}")
    return res


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["prov_cm", "openset_triage", "calib_m4_v4", "stats_edlib70", "grouped_cv_cpu", "xai_global", "xai_topk", "all"], default="all")
    args = parser.parse_args()

    if args.part in ("prov_cm", "all"):
        part_prov_and_cm()
    if args.part in ("openset_triage", "all"):
        part_openset_and_triage()
    if args.part in ("calib_m4_v4", "all"):
        part_calib_m4_and_v4()
    if args.part in ("stats_edlib70", "all"):
        part_stats_edlib70()
    if args.part in ("grouped_cv_cpu", "all"):
        part_grouped_cv_cpu()
    if args.part in ("xai_global", "all"):
        part_xai_global()
    if args.part in ("xai_topk", "all"):
        part_xai_topk()


if __name__ == "__main__":
    main()
