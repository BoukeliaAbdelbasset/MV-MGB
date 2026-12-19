#!/usr/bin/env python3
"""
Task 2.4 — Hybrid SVD/PLS Fold Alignment Audit & Deterministic Procrustes Re-Run (R2 #4).
Audits stacking.py for sign/rotation ambiguity across independently fitted CV folds and refit basis,
then runs BOTH unaligned (baseline) and orthogonally Procrustes-aligned SVD(8) & PLS(8) hybrid stacking
across 10 seeds [42..51] on Dataset 1 (both Refit and Fold-Average inference modes).
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

WORKSPACE = Path(__file__).resolve().parents[3]
SRC_ROOT = WORKSPACE / "RevisedVersion" / "MV-MGB"
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "scripts" / "phase2"))

from common import (
    BENCHMARK_SEEDS, RAW_DIR, aggregate_seed_metrics, compute_classification_metrics,
    encode_dense_views_cached, load_split_by_name,
)
from src.models.stacking import _make_intermediate_projector, make_tier1_estimators

OUT_DIR = WORKSPACE / "FinalRevision_Ready" / "github_repo" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _align_to_ref_procrustes(Z_ref: np.ndarray, Z_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find optimal orthogonal matrix R minimizing ||Z_cur @ R - Z_ref||_F."""
    R, _ = orthogonal_procrustes(Z_cur, Z_ref)
    return Z_cur @ R, R


def _align_signs_to_ref(Z_ref: np.ndarray, Z_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flip column signs to maximize inner product with reference projection."""
    dots = np.sum(Z_ref * Z_cur, axis=0)
    signs = np.where(dots < 0, -1.0, 1.0)
    return Z_cur * signs, signs


def run_hybrid_variant(seq_tr, y_tr, seq_te, y_te, feats, classes, proj_type: str, align_mode: str, n_dim: int = 8):
    le = LabelEncoder().fit(classes)
    y_enc = le.transform(y_tr)
    K = len(classes)
    N = len(y_enc)
    Y_oh = np.eye(K, dtype=np.float64)[y_enc]

    v2_tr, v3_tr, v4_tr = feats["tr"]
    v2_te, v3_te, v4_te = feats["te"]
    tr_v = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": v4_tr}
    te_v = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": v4_te}
    vnames = sorted(tr_v.keys())

    refit_seeds, fa_seeds = [], []
    diag_cosines = []

    for seed in BENCHMARK_SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(skf.split(np.zeros(N), y_enc))
        t1_proto = make_tier1_estimators(random_state=seed)

        oof_p = {v: np.zeros((N, K), dtype=np.float64) for v in vnames}
        oof_z = {v: np.zeros((N, n_dim), dtype=np.float64) for v in vnames}
        fold_models = {v: [] for v in vnames}
        fold_projs = {v: [] for v in vnames}
        fold_R = {v: [] for v in vnames}
        ref_projs = {}

        # Fit fold-0 projectors FIRST on full fold-0 train as canonical coordinate reference
        tr0_idx, _ = splits[0]
        for v in vnames:
            Xv = tr_v[v]
            X_tr0 = [Xv[i] for i in tr0_idx] if isinstance(Xv, list) else Xv[tr0_idx]
            p0 = _make_intermediate_projector(v, Xv, K, proj_type=proj_type, target_dim=n_dim, random_state=seed)
            if proj_type == "pls":
                p0.fit(X_tr0, Y_oh[tr0_idx])
            else:
                p0.fit(X_tr0)
            ref_projs[v] = p0

        for f_idx, (tr_i, va_i) in enumerate(splits):
            yf = y_enc[tr_i]
            for v in vnames:
                Xv = tr_v[v]
                X_tr_f = [Xv[i] for i in tr_i] if isinstance(Xv, list) else Xv[tr_i]
                X_va_f = [Xv[i] for i in va_i] if isinstance(Xv, list) else Xv[va_i]
                m = clone(t1_proto[v])
                m.fit(X_tr_f, yf)
                fold_models[v].append(m)
                oof_p[v][va_i] = m.predict_proba(X_va_f)

                proj = ref_projs[v] if f_idx == 0 else _make_intermediate_projector(v, Xv, K, proj_type=proj_type, target_dim=n_dim, random_state=seed)
                if f_idx > 0:
                    if proj_type == "pls":
                        proj.fit(X_tr_f, Y_oh[tr_i])
                    else:
                        proj.fit(X_tr_f)
                fold_projs[v].append(proj)

                Z_va = proj.transform(X_va_f)
                if isinstance(Z_va, tuple):
                    Z_va = Z_va[0]

                if align_mode == "procrustes" and f_idx > 0:
                    # Align using shared training overlap (tr_i ∩ tr0_idx) — strictly zero val/test leakage!
                    overlap = np.intersect1d(tr_i, tr0_idx)
                    X_ov = [Xv[i] for i in overlap] if isinstance(Xv, list) else Xv[overlap]
                    Z_ov_ref = ref_projs[v].transform(X_ov)
                    Z_ov_cur = proj.transform(X_ov)
                    if isinstance(Z_ov_ref, tuple): Z_ov_ref = Z_ov_ref[0]
                    if isinstance(Z_ov_cur, tuple): Z_ov_cur = Z_ov_cur[0]
                    _, R = _align_to_ref_procrustes(Z_ov_ref, Z_ov_cur)
                    fold_R[v].append(R)
                    Z_va = Z_va @ R
                    if seed == 42:
                        # Measure pre-alignment diagonal cosine similarity to document sign/rotation flips!
                        num = np.sum(Z_ov_ref * Z_ov_cur, axis=0)
                        den = np.linalg.norm(Z_ov_ref, axis=0) * np.linalg.norm(Z_ov_cur, axis=0) + 1e-12
                        diag_cosines.append({"view": v, "fold": f_idx, "raw_diag_cos": [round(float(x), 4) for x in (num / den)]})
                elif align_mode == "sign" and f_idx > 0:
                    overlap = np.intersect1d(tr_i, tr0_idx)
                    X_ov = [Xv[i] for i in overlap] if isinstance(Xv, list) else Xv[overlap]
                    Z_ov_ref = ref_projs[v].transform(X_ov)
                    Z_ov_cur = proj.transform(X_ov)
                    if isinstance(Z_ov_ref, tuple): Z_ov_ref = Z_ov_ref[0]
                    if isinstance(Z_ov_cur, tuple): Z_ov_cur = Z_ov_cur[0]
                    _, sgn = _align_signs_to_ref(Z_ov_ref, Z_ov_cur)
                    fold_R[v].append(np.diag(sgn))
                    Z_va = Z_va * sgn
                else:
                    fold_R[v].append(np.eye(n_dim))

                oof_z[v][va_i] = Z_va

        Z_meta_tr = np.hstack([oof_p[v] for v in vnames] + [oof_z[v] for v in vnames])
        meta = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_depth=6, l2_regularization=0.1, random_state=seed)
        meta.fit(Z_meta_tr, y_enc)

        # Full-training refit models + aligned refit projectors
        ref_blocks_p, ref_blocks_z = [], []
        fa_blocks_p, fa_blocks_z = [], []
        for v in vnames:
            Xv_tr, Xv_te = tr_v[v], te_v[v]
            rm = clone(t1_proto[v])
            rm.fit(Xv_tr, y_enc)
            ref_blocks_p.append(rm.predict_proba(Xv_te))

            rp = _make_intermediate_projector(v, Xv_tr, K, proj_type=proj_type, target_dim=n_dim, random_state=seed)
            if proj_type == "pls":
                rp.fit(Xv_tr, Y_oh)
            else:
                rp.fit(Xv_tr)
            Z_te_r = rp.transform(Xv_te)
            if isinstance(Z_te_r, tuple): Z_te_r = Z_te_r[0]
            if align_mode in ("procrustes", "sign"):
                X_tr0 = [Xv_tr[i] for i in tr0_idx] if isinstance(Xv_tr, list) else Xv_tr[tr0_idx]
                Z_r0_ref = ref_projs[v].transform(X_tr0)
                Z_r0_cur = rp.transform(X_tr0)
                if isinstance(Z_r0_ref, tuple): Z_r0_ref = Z_r0_ref[0]
                if isinstance(Z_r0_cur, tuple): Z_r0_cur = Z_r0_cur[0]
                if align_mode == "procrustes":
                    _, R_ref = _align_to_ref_procrustes(Z_r0_ref, Z_r0_cur)
                    Z_te_r = Z_te_r @ R_ref
                else:
                    _, sgn_ref = _align_signs_to_ref(Z_r0_ref, Z_r0_cur)
                    Z_te_r = Z_te_r * sgn_ref
            ref_blocks_z.append(Z_te_r)

            fa_blocks_p.append(np.mean([fm.predict_proba(Xv_te) for fm in fold_models[v]], axis=0))
            zs = []
            for fp, R_f in zip(fold_projs[v], fold_R[v]):
                zf = fp.transform(Xv_te)
                if isinstance(zf, tuple): zf = zf[0]
                zs.append(zf @ R_f)
            fa_blocks_z.append(np.mean(zs, axis=0))

        p_ref = meta.predict_proba(np.hstack(ref_blocks_p + ref_blocks_z))
        p_fa = meta.predict_proba(np.hstack(fa_blocks_p + fa_blocks_z))
        pr_ref = np.asarray([classes[i] for i in np.argmax(p_ref, axis=1)])
        pr_fa = np.asarray([classes[i] for i in np.argmax(p_fa, axis=1)])
        mr = compute_classification_metrics(y_te, pr_ref, classes=classes, with_ci=(seed == 42), seed=seed) | {"seed": seed}
        mf = compute_classification_metrics(y_te, pr_fa, classes=classes, with_ci=(seed == 42), seed=seed) | {"seed": seed}
        refit_seeds.append(mr)
        fa_seeds.append(mf)
        print(f"  [{proj_type.upper()}-{align_mode}] seed={seed}: refit={mr['accuracy']:.4f}, fold_avg={mf['accuracy']:.4f}")

    return {
        "refit": aggregate_seed_metrics(refit_seeds),
        "fold_average": aggregate_seed_metrics(fa_seeds),
        "seed42_raw_fold_diag_cosines": diag_cosines if diag_cosines else None,
    }


def main():
    t0 = time.perf_counter()
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)

    # Load existing unaligned cached results as baseline verification
    unaligned_svd_cached = json.loads((RAW_DIR / "d1_arch_partC_svd.json").read_text())
    unaligned_pls_cached = json.loads((RAW_DIR / "d1_arch_partC_pls.json").read_text())

    out = {
        "code_audit_finding": (
            "In Revision 1 src/models/stacking.py (lines 284-325, 360-405), intermediate TruncatedSVD(8) and "
            "PLSRegression(8) projectors were fitted independently inside each CV fold and again on full training data "
            "without sign or orthogonal Procrustes alignment across folds. Consequently, OOF latent coordinates mixed "
            "distinct fold bases, and fold_average mode averaged unaligned coordinates."
        ),
        "alignment_protocol": (
            "Fold 0's training-fold projector defines the canonical 8D basis per view. For folds f in {1,2,3,4} "
            "and for the full-training refit projector, an orthogonal rotation R (scipy.linalg.orthogonal_procrustes) "
            "is estimated strictly on shared training-fold overlap (train_f ∩ train_0; zero validation/test leakage) "
            "and applied to validation/test latent projections."
        ),
        "existing_unaligned_cached": {
            "svd_refit_mean": unaligned_svd_cached["refit"]["accuracy_mean"],
            "svd_refit_std": unaligned_svd_cached["refit"]["accuracy_std"],
            "svd_fold_avg_mean": unaligned_svd_cached["fold_average"]["accuracy_mean"],
            "pls_refit_mean": unaligned_pls_cached["refit"]["accuracy_mean"],
            "pls_refit_std": unaligned_pls_cached["refit"]["accuracy_std"],
            "pls_fold_avg_mean": unaligned_pls_cached["fold_average"]["accuracy_mean"],
        },
        "re_run": {},
    }

    for pt in ("svd", "pls"):
        for am in ("unaligned", "procrustes"):
            out["re_run"][f"{pt}_{am}"] = run_hybrid_variant(seq_tr, y_tr, seq_te, y_te, feats, classes, pt, am, n_dim=8)

    mv_sum = json.loads((RAW_DIR / "dataset1_mvmgb_summary.json").read_text())["mv_mgb_refit"]
    out["pure_simplex_52d_reference"] = {
        "refit_mean": mv_sum["accuracy_mean"],
        "refit_std": mv_sum["accuracy_std"],
    }
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "svd_pls_alignment_audit.json").write_text(json.dumps(out, indent=2))
    print(f"[Task 2.4 DONE in {out['elapsed_seconds']}s]")
    for k, v in out["re_run"].items():
        print(f"  {k}: refit={v['refit']['accuracy_mean']*100:.2f}±{v['refit']['accuracy_std']*100:.2f}%, "
              f"fold_avg={v['fold_average']['accuracy_mean']*100:.2f}±{v['fold_average']['accuracy_std']*100:.2f}%")


if __name__ == "__main__":
    main()

