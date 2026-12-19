#!/usr/bin/env python3
"""
Task 2.2 — Paired 10-Seed Comparison Table & TOST Margin Sensitivity (R2 #2 + R1 #2).
Produces:
  - results/paired_10seed_comparison.csv (every seed 42..51, Seed 42 marked, paired delta_s, mean+-SD,
    paired Wilcoxon p, Seed-42 McNemar p, Edlib-70% cluster permutation p)
  - results/tost_margin_sensitivity.json (exact 90% cluster-bootstrap CIs + TOST at +-1.0, +-1.5, +-2.0 pp)
"""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.stats import wilcoxon
from sklearn.preprocessing import LabelEncoder

WORKSPACE = Path(__file__).resolve().parents[3]
SRC_ROOT = WORKSPACE / "RevisedVersion" / "MV-MGB"
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "scripts" / "phase2"))

from common import BENCHMARK_SEEDS, RAW_DIR, encode_dense_views_cached, load_split_by_name
from src.views.view1_tfidf import make_tfidf_vectorizer

OUT_DIR = WORKSPACE / "FinalRevision_Ready" / "github_repo" / "results"
CACHE_DIR = OUT_DIR / "mmnc_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _exact_mcnemar_p(b: int, c: int) -> float:
    from scipy.stats import binomtest
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def _edlib70_clusters() -> tuple[np.ndarray, int]:
    d = json.loads((RAW_DIR / "d1_test_edlib70_components.json").read_text())
    cl = np.asarray(d["cluster_ids"], dtype=np.int64)
    return cl, int(len(np.unique(cl)))


def _cluster_boot_ci90_and_tost(corr_a: np.ndarray, corr_b: np.ndarray, cl_ids: np.ndarray, n_boot: int = 5000, n_perm: int = 5000, seed: int = 42) -> dict:
    diff = (corr_a.astype(np.float64) - corr_b.astype(np.float64))  # +1 if MV right & comp wrong
    n = len(diff)
    obs = float(np.mean(diff))
    b = int(np.sum((corr_a == 1) & (corr_b == 0)))
    c = int(np.sum((corr_a == 0) & (corr_b == 1)))
    mcnemar_p = _exact_mcnemar_p(b, c)

    uniq_cl = np.unique(cl_ids)
    cl_sums = np.array([diff[cl_ids == cid].sum() for cid in uniq_cl], dtype=np.float64)
    cl_cnts = np.array([(cl_ids == cid).sum() for cid in uniq_cl], dtype=np.float64)
    K = len(uniq_cl)

    rng = np.random.RandomState(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.randint(0, K, size=K)
        boot_deltas[i] = float(cl_sums[idx].sum() / cl_cnts[idx].sum())
    ci90_lo, ci90_hi = float(np.percentile(boot_deltas, 5.0)), float(np.percentile(boot_deltas, 95.0))
    ci95_lo, ci95_hi = float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))

    # Cluster sign-flip permutation test (two-sided)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, K))
    perm_deltas = (signs @ cl_sums) / n
    perm_p = float((np.sum(np.abs(perm_deltas) >= abs(obs) - 1e-15) + 1) / (n_perm + 1))

    # Bootstrap-SE cluster TOST across nested margins: +-1.0, +-1.5, +-2.0 pp
    se_cl = float(np.std(boot_deltas, ddof=1))
    from scipy.stats import norm
    tost_margins = {}
    for mg_pp in (1.0, 1.5, 2.0):
        mg = mg_pp / 100.0
        if se_cl < 1e-12:
            p_low = 0.0 if obs > -mg else 1.0
            p_hi = 0.0 if obs < mg else 1.0
        else:
            p_low = float(1.0 - norm.cdf((obs + mg) / se_cl))
            p_hi = float(norm.cdf((obs - mg) / se_cl))
        p_tost = max(p_low, p_hi)
        tost_margins[f"pm_{mg_pp:.1f}pp"] = {
            "margin_pp": mg_pp,
            "p_tost": round(p_tost, 5),
            "p_lower": round(p_low, 5),
            "p_upper": round(p_hi, 5),
            "equivalent_at_alpha_0_05": bool(p_tost < 0.05 and ci90_lo > -mg and ci90_hi < mg),
            "ci90_contained_in_margin": bool(ci90_lo > -mg and ci90_hi < mg),
        }

    return {
        "n_test": int(n),
        "n_edlib70_clusters": int(K),
        "delta_acc_seed42_pp": round(obs * 100.0, 4),
        "mcnemar_b_mv_only": b,
        "mcnemar_c_comp_only": c,
        "mcnemar_p_seed42": mcnemar_p,
        "cluster_perm_p_seed42": round(perm_p, 5),
        "cluster_boot_se_pp": round(se_cl * 100.0, 4),
        "ci90_cluster_pp": [round(ci90_lo * 100.0, 4), round(ci90_hi * 100.0, 4)],
        "ci95_cluster_pp": [round(ci95_lo * 100.0, 4), round(ci95_hi * 100.0, 4)],
        "tost_nested_margins": tost_margins,
    }


def _paired_wilcoxon(accs_a: list[float], accs_b: list[float]) -> float:
    d = np.array(accs_a) - np.array(accs_b)
    if np.allclose(d, 0.0):
        return 1.0
    try:
        return float(wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        return 1.0


def main():
    sp = load_split_by_name("dataset1")
    y_te = np.asarray(sp["y_te"])
    cl_ids, n_cl = _edlib70_clusters()

    # Load MV-MGB 10-seed exact arrays
    mv_sum = json.loads((RAW_DIR / "dataset1_mvmgb_summary.json").read_text())["mv_mgb_refit"]
    mv_accs = [float(x["accuracy"]) for x in mv_sum["per_seed"]]
    mv_seeds = [int(x["seed"]) for x in mv_sum["per_seed"]]
    z_mv42 = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    corr_mv42 = (np.asarray(z_mv42["y_pred"]) == y_te).astype(int)

    # Load comparator 10-seed summaries + seed42 npz
    comps = {}

    def _load_json_comp(label: str, path: Path, npz_path: Path, key_path: list[str] | None = None):
        d = json.loads(path.read_text())
        if key_path:
            for k in key_path:
                d = d[k]
        if "per_seed" in d and d["per_seed"]:
            accs = [float(x["accuracy"]) for x in d["per_seed"]]
            mean_v = float(d["accuracy_mean"])
            std_v = float(d["accuracy_std"])
        else:
            v0 = float(d.get("accuracy_mean", d.get("accuracy", d.get("seed42", {}).get("accuracy"))))
            accs = [v0] * len(mv_accs)
            mean_v = v0
            std_v = 0.0
        z = np.load(npz_path, allow_pickle=True)
        corr42 = (np.asarray(z["y_pred"]) == y_te).astype(int)
        comps[label] = {"accs": accs, "corr42": corr42, "std": std_v, "mean": mean_v}

    _load_json_comp("Unreduced_LightGBM_35103D", RAW_DIR / "d1_arch_partA_unred.json", RAW_DIR / "dataset1_unreduced_early_fusion_lgbm_seed42.npz")
    _load_json_comp("MMnc_GIN_MXfold2_ViennaRNA", RAW_DIR / "dataset1_mmnc_summary.json", RAW_DIR / "dataset1_mmnc_seed42.npz")
    _load_json_comp("RiNALMo_micro_FT", RAW_DIR / "dataset1_rinalmo_finetuned_summary.json", RAW_DIR / "dataset1_rinalmo_finetuned_seed42.npz")
    _load_json_comp("TFIDF_Linear_SVM", RAW_DIR / "dataset1_tabular_summary.json", RAW_DIR / "dataset1_tfidf_svm_seed42.npz", key_path=["tfidf_linear_svm"])
    _load_json_comp("RNAFM_Frozen", RAW_DIR / "dataset1_rnafm_frozen_summary.json", RAW_DIR / "dataset1_rnafm_frozen_seed42.npz")
    _load_json_comp("RNAFM_FT_6ep", RAW_DIR / "dataset1_rnafm_finetuned_summary.json", RAW_DIR / "dataset1_rnafm_finetuned_seed42.npz")

    # Add newly executed MMnc GraphSAGE (MXfold2 & ViennaRNA) if present!
    gs_json = OUT_DIR / "mmnc_graphsage_dataset1_and_1nd.json"
    if gs_json.exists():
        gd = json.loads(gs_json.read_text())["runs"]
        for rkey, lbl, src_tag in [
            ("dataset1_graphsage_mxfold2", "MMnc_GraphSAGE_MXfold2", "mxfold2"),
            ("dataset1_graphsage_viennarna", "MMnc_GraphSAGE_ViennaRNA", "viennarna"),
        ]:
            if rkey in gd:
                rd = gd[rkey]
                accs = [float(x["accuracy"]) for x in rd["per_seed"]]
                z = np.load(CACHE_DIR / f"dataset1_mmnc_graphsage_{src_tag}_seed42.npz", allow_pickle=True)
                corr42 = (np.asarray(z["y_pred"]) == y_te).astype(int)
                comps[lbl] = {"accs": accs, "corr42": corr42, "std": float(rd["accuracy_std"]), "mean": float(rd["accuracy_mean"])}

    # Build paired_10seed_comparison.csv
    csv_path = OUT_DIR / "paired_10seed_comparison.csv"
    tost_out = {
        "reference_model": "MV-MGB (Refit, 52D simplex)",
        "mv_mgb_10seed_mean_pct": round(float(np.mean(mv_accs)) * 100.0, 4),
        "mv_mgb_10seed_std_pct": round(float(np.std(mv_accs, ddof=1)) * 100.0, 4),
        "mv_mgb_seed42_pct": round(float(mv_accs[0]) * 100.0, 4),
        "n_test": int(len(y_te)),
        "n_edlib70_clusters": n_cl,
        "comparisons": {},
    }

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "comparator", "seed", "is_seed42", "mv_mgb_acc_pct", "comp_acc_pct", "delta_pp",
            "comp_mean_pct", "comp_std_pct", "mean_delta_pp", "sd_delta_pp",
            "wilcoxon_p_10seed", "mcnemar_p_seed42", "cluster_perm_p_seed42",
            "ci90_cluster_lo_pp", "ci90_cluster_hi_pp",
        ])
        for lbl, info in comps.items():
            c_accs = info["accs"]
            deltas_pp = [(a - b) * 100.0 for a, b in zip(mv_accs, c_accs)]
            wilc_p = _paired_wilcoxon(mv_accs, c_accs)
            stats = _cluster_boot_ci90_and_tost(corr_mv42, info["corr42"], cl_ids, n_boot=5000, n_perm=5000, seed=42)
            stats["mean_10seed_mv_pct"] = round(float(np.mean(mv_accs)) * 100.0, 4)
            stats["mean_10seed_comp_pct"] = round(info["mean"] * 100.0, 4)
            stats["std_10seed_comp_pct"] = round(info["std"] * 100.0, 4)
            stats["mean_10seed_delta_pp"] = round(float(np.mean(deltas_pp)), 4)
            stats["sd_10seed_delta_pp"] = round(float(np.std(deltas_pp, ddof=1)), 4)
            stats["paired_wilcoxon_p_10seed"] = round(wilc_p, 6)
            stats["per_seed_deltas_pp"] = [round(x, 4) for x in deltas_pp]
            tost_out["comparisons"][lbl] = stats

            for s, a, b, dp in zip(mv_seeds, mv_accs, c_accs, deltas_pp):
                w.writerow([
                    lbl, s, int(s == 42), f"{a*100:.4f}", f"{b*100:.4f}", f"{dp:+.4f}",
                    f"{info['mean']*100:.4f}", f"{info['std']*100:.4f}",
                    f"{np.mean(deltas_pp):+.4f}", f"{np.std(deltas_pp, ddof=1):.4f}",
                    f"{wilc_p:.6f}", f"{stats['mcnemar_p_seed42']:.3e}", f"{stats['cluster_perm_p_seed42']:.5f}",
                    f"{stats['ci90_cluster_pp'][0]:+.4f}", f"{stats['ci90_cluster_pp'][1]:+.4f}",
                ])
            print(f"  vs {lbl:28s}: S42={stats['delta_acc_seed42_pp']:+.2f} pp | 10s={stats['mean_10seed_delta_pp']:+.2f}±{stats['sd_10seed_delta_pp']:.2f} pp "
                  f"| Wilc p={wilc_p:.4f} | McN p={stats['mcnemar_p_seed42']:.3e} | ClPerm p={stats['cluster_perm_p_seed42']:.4f} "
                  f"| 90%CI={stats['ci90_cluster_pp']} | TOST(1.0/1.5/2.0)="
                  f"{stats['tost_nested_margins']['pm_1.0pp']['p_tost']:.3f}/"
                  f"{stats['tost_nested_margins']['pm_1.5pp']['p_tost']:.3f}/"
                  f"{stats['tost_nested_margins']['pm_2.0pp']['p_tost']:.3f}")

    (OUT_DIR / "tost_margin_sensitivity.json").write_text(json.dumps(tost_out, indent=2))
    print(f"[Task 2.2 DONE] Saved {csv_path.name} and tost_margin_sensitivity.json")


if __name__ == "__main__":
    main()

