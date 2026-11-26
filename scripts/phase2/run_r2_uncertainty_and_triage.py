#!/usr/bin/env python3
"""
Round-2 Uncertainty Quantification, Post-Hoc TOST Equivalence Bounds, Wilson CIs,
Cluster/Family-Level Open-Set CIs, and Non-Circular Demo Conformal Check.

Reads strictly from existing benchmark artifacts under artifacts/raw/ and
models/mvmgb_dataset1.joblib; writes artifacts/raw/r2_uncertainty_and_triage.json.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import RAW_DIR, ensure_dirs, load_split_by_name  # noqa: E402
from run_ablations_confounders_stats import holm_bonferroni  # noqa: E402
from run_calibration_openset_triage_hw_xai import compute_knn_distances_with_loo  # noqa: E402
from src.canonicalization import canonicalize_rna  # noqa: E402
from src.data_loader import load_dataset, load_fasta_sequences  # noqa: E402
from src.models.decision_rule import conformal_knn_pvalues  # noqa: E402
from src.pipeline import MVMGBClassifier  # noqa: E402


def wilson_ci95(p: float, n: int, z: float = 1.95996398454) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [max(0.0, float(center - half)), min(1.0, float(center + half))]


def compute_dataset2_uncertainty(seed: int = 42, n_boot: int = 2000) -> dict:
    mv_ref = np.load(RAW_DIR / "dataset2_mvmgb_refit_seed42.npz", allow_pickle=True)
    y_true = mv_ref["y_true"]
    y_pred_ref = mv_ref["y_pred"]
    n = len(y_true)
    rng = np.random.RandomState(seed)

    def _boot_metrics(yt, yp) -> dict:
        idx_draws = rng.randint(0, n, size=(n_boot, n))
        accs = (yp[idx_draws] == yt[idx_draws]).mean(axis=1)
        f1s = [
            float(f1_score(yt[d], yp[d], average="macro", zero_division=0))
            for d in idx_draws[:1000]
        ]
        mccs = [float(matthews_corrcoef(yt[d], yp[d])) for d in idx_draws[:1000]]
        return {
            "accuracy": float(accuracy_score(yt, yp)),
            "ci95_accuracy": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "ci95_macro_f1": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
            "mcc": float(matthews_corrcoef(yt, yp)),
            "ci95_mcc": [float(np.percentile(mccs, 2.5)), float(np.percentile(mccs, 97.5))],
        }

    ref_m = _boot_metrics(y_true, y_pred_ref)
    fa_m = None
    fa_path = RAW_DIR / "dataset2_mvmgb_foldavg_seed42.npz"
    if fa_path.exists():
        fa = np.load(fa_path, allow_pickle=True)
        fa_m = _boot_metrics(fa["y_true"], fa["y_pred"])

    # Paired McNemar + Holm on Dataset 2 (N=13,646) across all seed42 baseline predictions
    candidates = [
        ("tfidf_linear_svm", RAW_DIR / "dataset2_tfidf_svm_seed42.npz"),
        ("kmer_lightgbm", RAW_DIR / "dataset2_kmer_lightgbm_seed42.npz"),
        ("biophysical_only_gbdt", RAW_DIR / "dataset2_biophysical_only_gbdt_seed42.npz"),
        ("early_fusion_gbdt", RAW_DIR / "dataset2_early_fusion_gbdt_seed42.npz"),
        ("ncrna_deep", RAW_DIR / "dataset2_ncrna_deep_seed42.npz"),
        ("ncrdeep", RAW_DIR / "dataset2_ncrdeep_seed42.npz"),
        ("bilstm", RAW_DIR / "dataset2_bilstm_seed42.npz"),
        ("cnn_bilstm_attn", RAW_DIR / "dataset2_cnn_bilstm_attn_seed42.npz"),
        ("transformer", RAW_DIR / "dataset2_transformer_seed42.npz"),
        ("rinalmo_micro_frozen", RAW_DIR / "dataset2_rinalmo_frozen_seed42.npz"),
        ("rinalmo_micro_finetuned", RAW_DIR / "dataset2_rinalmo_finetuned_seed42.npz"),
    ]
    paired = []
    cm = (y_pred_ref == y_true)
    for name, npz_p in candidates:
        if not npz_p.exists():
            continue
        bd = np.load(npz_p, allow_pickle=True)
        yb = bd["y_pred"]
        if "y_true" in bd.files:
            assert np.array_equal(bd["y_true"], y_true), f"Dataset 2 y_true mismatch in {name}"
        cb = (yb == y_true)
        b = int(np.sum(cm & (~cb)))
        c = int(np.sum((~cm) & cb))
        exact_p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        diff = cm.astype(float) - cb.astype(float)
        boots = np.array([float(np.mean(diff[rng.randint(0, n, size=n)])) for _ in range(2000)])
        paired.append({
            "baseline": name,
            "accuracy_base": float(np.mean(cb)),
            "delta_accuracy_pp": float((np.mean(cm) - np.mean(cb)) * 100.0),
            "b_mv_only": b,
            "c_base_only": c,
            "exact_p": exact_p,
            "seq_bootstrap_ci95_pp": [float(np.percentile(boots, 2.5) * 100.0), float(np.percentile(boots, 97.5) * 100.0)],
        })
    holms = holm_bonferroni([r["exact_p"] for r in paired])
    for r, hp in zip(paired, holms):
        r["holm_p"] = hp

    return {
        "n_test": int(n),
        "mv_mgb_refit_seed42": ref_m,
        "mv_mgb_fold_average_seed42": fa_m,
        "paired_mcnemar_vs_mvmgb": paired,
    }


def compute_rfam177_cluster_uncertainty(seed: int = 42, n_boot: int = 1000) -> dict:
    splits = [
        ("rfam177", RAW_DIR / "177_openset_artifacts.npz"),
        ("rfam177_cdhit80", RAW_DIR / "rfam177_cdhit80_openset_artifacts.npz"),
        ("rfam177_clust70", RAW_DIR / "rfam177_clust70_openset_artifacts.npz"),
        ("rfam177_clan_held_out", RAW_DIR / "rfam177_clan_held_out_openset_artifacts.npz"),
    ]
    out = {}
    for label, path in splits:
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        classes = np.asarray(d["classes"])
        probs_c = d["probs_closed"].astype(np.float64)
        probs_n = d["probs_nov"].astype(np.float64)
        y_c = np.asarray(d["y_te_closed"])
        y_n = np.asarray(d["y_te_nov"])
        pred_c = classes[np.argmax(probs_c, axis=1)]
        corr_c = (pred_c == y_c).astype(np.float64)

        knn_info = compute_knn_distances_with_loo(d, k=5)
        knn_c, knn_n = knn_info["knn_c"], knn_info["knn_n"]
        msp_c = 1.0 - np.max(probs_c, axis=1)
        msp_n = 1.0 - np.max(probs_n, axis=1)

        rng = np.random.RandomState(seed)
        n_c = len(y_c)
        n_n = len(y_n)

        # Sequence bootstrap for closed accuracy & AUROC
        seq_acc_boots = []
        seq_knn_auc_boots = []
        seq_msp_auc_boots = []
        for _ in range(n_boot):
            ic = rng.randint(0, n_c, size=n_c)
            in_ = rng.randint(0, n_n, size=n_n)
            seq_acc_boots.append(float(np.mean(corr_c[ic])))
            y_ood = np.concatenate([np.zeros(n_c, dtype=int), np.ones(n_n, dtype=int)])
            seq_knn_auc_boots.append(float(roc_auc_score(y_ood, np.concatenate([knn_c[ic], knn_n[in_]]))))
            seq_msp_auc_boots.append(float(roc_auc_score(y_ood, np.concatenate([msp_c[ic], msp_n[in_]]))))

        # Family-cluster bootstrap across unique closed & novel Rfam families
        fams_c = sorted(set(y_c.tolist()))
        fams_n = sorted(set(y_n.tolist()))
        idx_c_by_fam = [np.where(y_c == f)[0] for f in fams_c]
        idx_n_by_fam = [np.where(y_n == f)[0] for f in fams_n]
        n_fc, n_fn = len(fams_c), len(fams_n)

        fam_acc_boots = []
        fam_knn_auc_boots = []
        fam_msp_auc_boots = []
        for _ in range(n_boot):
            dc = rng.randint(0, n_fc, size=n_fc)
            dn = rng.randint(0, n_fn, size=n_fn)
            ic = np.concatenate([idx_c_by_fam[j] for j in dc])
            in_ = np.concatenate([idx_n_by_fam[j] for j in dn])
            fam_acc_boots.append(float(np.mean(corr_c[ic])))
            y_ood = np.concatenate([np.zeros(len(ic), dtype=int), np.ones(len(in_), dtype=int)])
            fam_knn_auc_boots.append(float(roc_auc_score(y_ood, np.concatenate([knn_c[ic], knn_n[in_]]))))
            fam_msp_auc_boots.append(float(roc_auc_score(y_ood, np.concatenate([msp_c[ic], msp_n[in_]]))))

        y_ood_obs = np.concatenate([np.zeros(n_c, dtype=int), np.ones(n_n, dtype=int)])
        out[label] = {
            "n_closed": int(n_c),
            "n_novel": int(n_n),
            "n_closed_families": int(n_fc),
            "n_novel_families": int(n_fn),
            "closed_accuracy": float(np.mean(corr_c)),
            "closed_acc_seq_ci95": [float(np.percentile(seq_acc_boots, 2.5)), float(np.percentile(seq_acc_boots, 97.5))],
            "closed_acc_family_ci95": [float(np.percentile(fam_acc_boots, 2.5)), float(np.percentile(fam_acc_boots, 97.5))],
            "closed_macro_f1": float(f1_score(y_c, pred_c, average="macro", zero_division=0)),
            "msp_auroc": float(roc_auc_score(y_ood_obs, np.concatenate([msp_c, msp_n]))),
            "msp_auroc_seq_ci95": [float(np.percentile(seq_msp_auc_boots, 2.5)), float(np.percentile(seq_msp_auc_boots, 97.5))],
            "msp_auroc_family_ci95": [float(np.percentile(fam_msp_auc_boots, 2.5)), float(np.percentile(fam_msp_auc_boots, 97.5))],
            "knn_auroc": float(roc_auc_score(y_ood_obs, np.concatenate([knn_c, knn_n]))),
            "knn_auroc_seq_ci95": [float(np.percentile(seq_knn_auc_boots, 2.5)), float(np.percentile(seq_knn_auc_boots, 97.5))],
            "knn_auroc_family_ci95": [float(np.percentile(fam_knn_auc_boots, 2.5)), float(np.percentile(fam_knn_auc_boots, 97.5))],
        }
        print(
            f"  [Rfam177 {label}] closed_acc={out[label]['closed_accuracy']*100:.2f}% "
            f"(fam CI95 [{out[label]['closed_acc_family_ci95'][0]*100:.2f}%, {out[label]['closed_acc_family_ci95'][1]*100:.2f}%]) | "
            f"kNN AUROC={out[label]['knn_auroc']:.4f} (fam CI95 [{out[label]['knn_auroc_family_ci95'][0]:.4f}, {out[label]['knn_auroc_family_ci95'][1]:.4f}])"
        )
    return out


def compute_d1_posthoc_tost_and_cluster_ci90(seed: int = 42, n_boot: int = 5000, n_perm: int = 5000) -> list[dict]:
    """Post-hoc TOST equivalence analysis using CD-HIT-EST 80% clusters on Dataset 1 test set."""
    mv_npz = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    y_true = mv_npz["y_true"]
    y_mv = mv_npz["y_pred"]

    work_tmp = Path(tempfile.gettempdir())
    fa = work_tmp / "r2_d1_test_clusters.fasta"
    out_cl = work_tmp / "r2_d1_test_80"
    _, _, _, ids_te, seq_te, _ = load_dataset("dataset1", return_ids=True)
    with open(fa, "w") as f:
        for sid, s in zip(ids_te, seq_te):
            f.write(f">{sid}\n{canonicalize_rna(s)}\n")
    subprocess.run(
        ["cd-hit-est", "-i", str(fa), "-o", str(out_cl), "-c", "0.80", "-n", "5", "-d", "0", "-M", "4000", "-T", "4"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    id_to_cluster = {}
    cur_cid = -1
    with open(str(out_cl) + ".clstr") as f:
        for line in f:
            if line.startswith(">Cluster"):
                cur_cid = int(line.split()[1])
            else:
                sid = line.split(">")[1].split("...")[0]
                id_to_cluster[sid] = cur_cid
    cluster_ids = np.array([id_to_cluster[sid] for sid in ids_te])
    uniq_cl = sorted(set(cluster_ids.tolist()))
    cl_to_idx = {cid: np.where(cluster_ids == cid)[0] for cid in uniq_cl}
    cl_sizes = np.array([len(idx) for idx in cl_to_idx.values()], dtype=np.float64)
    n_cl = len(uniq_cl)

    targets = [
        ("rnafm_finetuned", RAW_DIR / "dataset1_rnafm_finetuned_seed42.npz"),
        ("rinalmo_micro_finetuned", RAW_DIR / "dataset1_rinalmo_finetuned_seed42.npz"),
        ("unreduced_early_fusion_lgbm", RAW_DIR / "dataset1_unreduced_early_fusion_lgbm_seed42.npz"),
        ("hybrid_svd", RAW_DIR / "dataset1_hybrid_svd_seed42.npz"),
        ("hybrid_pls", RAW_DIR / "dataset1_hybrid_pls_seed42.npz"),
        ("drop_view3", RAW_DIR / "dataset1_drop_view3_seed42.npz"),
        ("v4_no_dG", RAW_DIR / "dataset1_v4_no_dG_48d_seed42.npz"),
        ("v4_permuted_dG", RAW_DIR / "dataset1_v4_permuted_dG_60d_seed42.npz"),
    ]
    cm = (y_mv == y_true)
    rng = np.random.RandomState(seed)
    rows = []
    for name, p in targets:
        d = np.load(p, allow_pickle=True)
        cb = (d["y_pred"] == y_true)
        diff_seq = cm.astype(float) - cb.astype(float)
        cl_sums = np.array([np.sum(diff_seq[idx]) for idx in cl_to_idx.values()], dtype=np.float64)
        obs_diff = float(np.sum(cl_sums) / np.sum(cl_sizes))
        draws = rng.randint(0, n_cl, size=(n_boot, n_cl))
        boot_cl = np.sum(cl_sums[draws], axis=1) / np.sum(cl_sizes[draws], axis=1)
        ci90_pp = [float(np.percentile(boot_cl, 5.0) * 100.0), float(np.percentile(boot_cl, 95.0) * 100.0)]

        # Cluster sign-flip permutation p-value for H01 (delta <= -margin) and H02 (delta >= +margin)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n_cl))
        total_w = float(np.sum(cl_sizes))

        def _tost_margin(margin: float) -> dict:
            # Under H01 (mean = -margin): shifted observations have mean 0 if true delta == -margin
            c1 = cl_sums - (obs_diff - (-margin)) * cl_sizes
            perm1 = (signs @ c1) / total_w - margin
            p_lower = float((np.sum(perm1 >= obs_diff) + 1.0) / (n_perm + 1.0))

            c2 = cl_sums - (obs_diff - margin) * cl_sizes
            perm2 = (signs @ c2) / total_w + margin
            p_upper = float((np.sum(perm2 <= obs_diff) + 1.0) / (n_perm + 1.0))
            p_tost = max(p_lower, p_upper)
            return {
                "margin_pp": margin * 100.0,
                "tost_p": p_tost,
                "equivalent_at_alpha05": bool((ci90_pp[0] >= -margin * 100.0) and (ci90_pp[1] <= margin * 100.0) and (p_tost < 0.05)),
            }

        rows.append({
            "comparator": name,
            "n_clusters": int(n_cl),
            "delta_accuracy_pp": obs_diff * 100.0,
            "cluster_ci90_pp": ci90_pp,
            "tost_pm_2_0_pp": _tost_margin(0.020),
            "tost_pm_1_5_pp": _tost_margin(0.015),
        })
    return rows


def compute_wilson_cis_rfam41_and_homology() -> dict:
    rf41 = json.loads((RAW_DIR / "41_split_summary.json").read_text())
    n41 = int(rf41["n_test_closed"])
    rf41_cis = {
        "mv_mgb_refit": {"accuracy": rf41["models"]["mv_mgb_refit"]["accuracy"], "n": n41, "wilson_ci95": wilson_ci95(rf41["models"]["mv_mgb_refit"]["accuracy"], n41)},
        "mv_mgb_fold_average": {"accuracy": rf41["models"]["mv_mgb_fold_average"]["accuracy"], "n": n41, "wilson_ci95": wilson_ci95(rf41["models"]["mv_mgb_fold_average"]["accuracy"], n41)},
        "tfidf_linear_svm": {"accuracy": rf41["models"]["tfidf_linear_svm"]["accuracy"], "n": n41, "wilson_ci95": wilson_ci95(rf41["models"]["tfidf_linear_svm"]["accuracy"], n41)},
    }
    for mname, fn in [("ncrna_deep", "41_ncrna_deep_summary.json"), ("rinalmo_finetuned", "41_rinalmo_finetuned_summary.json")]:
        p = RAW_DIR / fn
        if p.exists():
            acc = float(json.loads(p.read_text())["accuracy"])
            rf41_cis[mname] = {"accuracy": acc, "n": n41, "wilson_ci95": wilson_ci95(acc, n41)}

    split_names = [
        "dataset1_cdhit80", "dataset1_clust70",
        "dataset2_cdhit80", "dataset2_clust70",
        "rfam41_cdhit80", "rfam41_clust70", "rfam41_clan_held_out",
        "rfam177_cdhit80", "rfam177_clust70", "rfam177_clan_held_out",
    ]
    hom_cis = {}
    for sp in split_names:
        sp_p = RAW_DIR / f"{sp}_split_summary.json"
        if not sp_p.exists():
            continue
        sd = json.loads(sp_p.read_text())
        n_te = int(sd["n_test_closed"])
        row = {"n_test": n_te, "models": {}}
        for mkey, mval in sd.get("models", {}).items():
            acc = float(mval["accuracy"])
            row["models"][mkey] = {"accuracy": acc, "wilson_ci95": wilson_ci95(acc, n_te)}
        for mkey, fn in [("ncrna_deep", f"{sp}_ncrna_deep_summary.json"), ("rinalmo_finetuned", f"{sp}_rinalmo_finetuned_summary.json")]:
            mp = RAW_DIR / fn
            if mp.exists():
                acc = float(json.loads(mp.read_text())["accuracy"])
                row["models"][mkey] = {"accuracy": acc, "wilson_ci95": wilson_ci95(acc, n_te)}
        hom_cis[sp] = row

    return {"rfam41": rf41_cis, "homology_and_clan_splits": hom_cis}


def compute_demo_noncircular_audit() -> dict:
    model = MVMGBClassifier.load(str(ROOT / "models" / "mvmgb_dataset1.joblib"))
    demo_path = ROOT / "datasets" / "demo" / "demo_transcripts.fasta"
    seq_ids, seqs, _ = load_fasta_sequences(str(demo_path))
    df = model.predict_dataframe(seqs, seq_ids=seq_ids, tau_accept=0.90, tau_reject=0.50)

    # Also compute k-NN distance vs Dataset 1 training features for honest OOD check on broad D1 classes
    sp = load_split_by_name("dataset1")
    seq_tr = [canonicalize_rna(s) for s in sp["seq_tr"]]
    # Use cached dense views + fitted OOF simplex from serialized model for non-circular D1 distance calibration
    train_views = model.extract_features(seq_tr)
    d1_phys_tr = np.hstack([
        train_views["view2_nv"],
        train_views["view3_bsf"],
        train_views["view4_bsp"],
    ])
    d1_simp_tr = np.asarray(model.stacker.oof_meta_features_, dtype=np.float64)
    demo_views = model.extract_features(seqs)
    demo_phys = np.hstack([demo_views["view2_nv"], demo_views["view3_bsf"], demo_views["view4_bsp"]])
    demo_simp = np.asarray(model.stacker._get_tier1_test_meta_features(demo_views), dtype=np.float64)

    sc_ph = StandardScaler().fit(d1_phys_tr)
    sc_s = StandardScaler().fit(d1_simp_tr)
    tr_emb = np.hstack([sc_ph.transform(d1_phys_tr), sc_s.transform(d1_simp_tr)]).astype(np.float32)
    q_emb = np.hstack([sc_ph.transform(demo_phys), sc_s.transform(demo_simp)]).astype(np.float32)
    tr_emb /= np.linalg.norm(tr_emb, axis=1, keepdims=True).clip(min=1e-8)
    q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True).clip(min=1e-8)

    # LOO k=5 on train + query distance for demo transcripts
    tr_t = torch.from_numpy(tr_emb)
    q_t = torch.from_numpy(q_emb)
    loo_dists = []
    for i in range(0, len(tr_emb), 1024):
        b = min(1024, len(tr_emb) - i)
        sim = tr_t[i : i + b] @ tr_t.T
        sim[torch.arange(b), torch.arange(i, i + b)] = -float("inf")
        topk_sim, _ = torch.topk(sim, k=5, dim=1)
        loo_dists.append((1.0 - topk_sim.mean(dim=1)).numpy())
    knn_tr_loo = np.concatenate(loo_dists).astype(np.float64)
    q_sim = q_t @ tr_t.T
    q_topk, _ = torch.topk(q_sim, k=5, dim=1)
    q_knn = (1.0 - q_topk.mean(dim=1)).numpy().astype(np.float64)
    q_pvals = conformal_knn_pvalues(knn_tr_loo, q_knn)

    records = []
    for idx, row in df.iterrows():
        records.append({
            "sequence_id": str(row["Sequence_ID"]),
            "length": int(row["Length"]),
            "predicted_class": str(row["Predicted_Class"]),
            "confidence": float(row["Confidence"]),
            "triage_action_msp": str(row["Triage_Action"]),
            "knn_d5": float(q_knn[idx]),
            "conformal_p": float(q_pvals[idx]),
        })
    return {
        "d1_train_q90": float(np.quantile(knn_tr_loo, 0.90)),
        "d1_train_q95": float(np.quantile(knn_tr_loo, 0.95)),
        "demo_records": records,
    }


def main():
    ensure_dirs()
    print("=== Round-2 Uncertainty Quantification, TOST Equivalence & Non-Circular Demo Audit ===")
    d2_unc = compute_dataset2_uncertainty()
    rfam177_unc = compute_rfam177_cluster_uncertainty()
    d1_tost = compute_d1_posthoc_tost_and_cluster_ci90()
    wilson_cis = compute_wilson_cis_rfam41_and_homology()
    demo_audit = compute_demo_noncircular_audit()

    out = {
        "dataset2_uncertainty": d2_unc,
        "rfam177_cluster_uncertainty": rfam177_unc,
        "dataset1_posthoc_tost_equivalence": d1_tost,
        "wilson_ci95_splits": wilson_cis,
        "demo_noncircular_triage_audit": demo_audit,
    }
    out_path = RAW_DIR / "r2_uncertainty_and_triage.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[OK] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
