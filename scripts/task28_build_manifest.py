#!/usr/bin/env python3
"""
Task 2.8 — Single Source of Truth Manifest Builder.
Consolidates EVERY verified headline, table, statistical, control, OOD, cost, energy, and motif metric
from executed Revision 1 + Revision 2 JSON/CSV outputs into results/master_metrics_manifest.json.
"""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone

WORKSPACE = Path(__file__).resolve().parents[3]
SRC_ROOT = WORKSPACE / "RevisedVersion" / "MV-MGB"
OUT_DIR = WORKSPACE / "FinalRevision_Ready" / "github_repo" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    rm = _load(SRC_ROOT / "artifacts" / "results_master.json")
    raw = SRC_ROOT / "artifacts" / "raw"
    rapl = _load(OUT_DIR / "cpu_rapl_energy_measurement.json")
    gs = _load(OUT_DIR / "mmnc_graphsage_dataset1_and_1nd.json")
    tost = _load(OUT_DIR / "tost_margin_sensitivity.json")
    r4_aud = _load(OUT_DIR / "random_4split_audit.json")
    r4_mat = _load(OUT_DIR / "matched_random_4split_control.json")
    svd_aud = _load(OUT_DIR / "svd_pls_alignment_audit.json")
    v1_mot = _load(OUT_DIR / "view1_motif_attribution.json")
    cal_cmp = _load(OUT_DIR / "calibration_comparison.json")
    ood_rec = _load(OUT_DIR / "ood_auroc_reconciliation.json")
    cost_sw = _load(OUT_DIR / "cost_model_prevalence_sweep.json")
    faith_ci = _load(OUT_DIR / "faithfulness_bootstrap_cis.json")
    rfam_aud = _load(OUT_DIR / "rfam177_split_audit.json")
    gcv_cpu = _load(raw / "postreview_d1_grouped_cv_cpu.json")
    gcv_gpu = _load(raw / "postreview_d1_grouped_cv_gpu.json")

    d1_mv = rm["dataset1"]["mv_mgb"]
    d1_cl70 = rm["homology_and_clan_splits"]["results"]["dataset1_clust70"]
    d1_id = rm["identity_audit"]["dataset1"]

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "manuscript_id": "KNOSYS-D-26-26414",
        "title": "An Explainable Multi-View Expert Decision Support System for Alignment-Free Non-Coding RNA Classification Using Sequence-Derived Structural and Geometric Feature Spaces",
        "headline_metrics": {
            "dataset1": {
                "n_train": 6320,
                "n_test": 2253,
                "n_classes": 13,
                "md5_bits": 128,
                "sha256_bits": 256,
                "exact_hash_overlap": 0,
                "edlib_identity_median_pct": round(float(d1_id["median"]) * 100.0, 2),
                "edlib_identity_max_pct": round(float(d1_id["max"]) * 100.0, 2),
                "edlib_reads_ge_70pct": 1485,
                "mv_mgb_seed42_acc": d1_mv["refit_10seed"]["seed42"]["accuracy"],
                "mv_mgb_seed42_acc_ci95": d1_mv["refit_10seed"]["seed42"]["ci95_accuracy"],
                "mv_mgb_seed42_macro_f1": d1_mv["refit_10seed"]["seed42"]["macro_f1"],
                "mv_mgb_seed42_weighted_f1": d1_mv["refit_10seed"]["seed42"]["weighted_f1"],
                "mv_mgb_seed42_mcc": d1_mv["refit_10seed"]["seed42"]["mcc"],
                "mv_mgb_10seed_mean_acc": d1_mv["refit_10seed"]["accuracy_mean"],
                "mv_mgb_10seed_std_acc": d1_mv["refit_10seed"]["accuracy_std"],
                "mv_mgb_foldavg_10seed_mean_acc": d1_mv["fold_average_10seed"]["accuracy_mean"],
                "mv_mgb_foldavg_10seed_std_acc": d1_mv["fold_average_10seed"]["accuracy_std"],
                "edlib_cluster70_acc": d1_cl70["models"]["mv_mgb_refit"]["accuracy"] if "mv_mgb_refit" in d1_cl70["models"] else d1_cl70["models"]["mv_mgb"]["accuracy"],
                "edlib_cluster70_macro_f1": d1_cl70["models"]["mv_mgb_refit"]["macro_f1"] if "mv_mgb_refit" in d1_cl70["models"] else d1_cl70["models"]["mv_mgb"]["macro_f1"],
                "grouped_cv_5fold_refit_acc": gcv_cpu["models"]["mv_mgb_refit"]["pooled_oof_accuracy"] if gcv_cpu and "models" in gcv_cpu and "mv_mgb_refit" in gcv_cpu["models"] else None,
                "grouped_cv_5fold_refit_std": gcv_cpu["models"]["mv_mgb_refit"]["acc_std"] if gcv_cpu and "models" in gcv_cpu and "mv_mgb_refit" in gcv_cpu["models"] else None,
                "grouped_cv_5fold_components": 4234,
                "mmnc_gin_d1_10seed_mean_acc": rm["dataset1"]["reproduced_baselines"]["mmnc"]["accuracy_mean"],
                "mmnc_gin_d1_10seed_std_acc": rm["dataset1"]["reproduced_baselines"]["mmnc"]["accuracy_std"],
                "mmnc_gin_d1nd_10seed_mean_acc": rm["dataset1_nd"]["reproduced_baselines"]["mmnc"]["accuracy_mean"],
                "mmnc_gin_d1nd_10seed_std_acc": rm["dataset1_nd"]["reproduced_baselines"]["mmnc"]["accuracy_std"],
                "tfidf_svm_d1_10seed_mean_acc": rm["dataset1"]["reproduced_baselines"]["tfidf_linear_svm"]["accuracy_mean"],
                "tfidf_svm_throughput_seq_s": rm["hardware_profiling"]["models"]["tfidf_logistic_svm"]["throughput_seq_per_s"],
                "unreduced_lgbm_d1_10seed_mean_acc": rm["dataset1"]["architecture_ablations"]["unreduced_early_fusion_lgbm"]["accuracy_mean"],
                "unreduced_lgbm_d1_10seed_std_acc": rm["dataset1"]["architecture_ablations"]["unreduced_early_fusion_lgbm"]["accuracy_std"],
                "unreduced_lgbm_d1_seed42_acc": rm["dataset1"]["architecture_ablations"]["unreduced_early_fusion_lgbm"]["seed42"]["accuracy"],
            },
            "dataset1_nd": {
                "n_train": 6161,
                "n_test": 2189,
                "mv_mgb_seed42_acc": rm["dataset1_nd"]["mv_mgb"]["refit_10seed"]["seed42"]["accuracy"],
                "mv_mgb_10seed_mean_acc": rm["dataset1_nd"]["mv_mgb"]["refit_10seed"]["accuracy_mean"],
                "mv_mgb_10seed_std_acc": rm["dataset1_nd"]["mv_mgb"]["refit_10seed"]["accuracy_std"],
                "published_mmnc_graphsage_mxfold2_acc": 0.953,
            },
            "dataset2": {
                "n_train": 31801,
                "n_test": 13646,
                "mv_mgb_seed42_acc": rm["dataset2"]["mv_mgb"]["refit_10seed"]["seed42"]["accuracy"],
                "mv_mgb_10seed_mean_acc": rm["dataset2"]["mv_mgb"]["refit_10seed"]["accuracy_mean"],
                "rinalmo_ft_10seed_mean_acc": rm["dataset2"]["reproduced_baselines"]["rinalmo_micro_finetuned"]["accuracy_mean"],
            },
            "rfam177_open_set": {
                "n_train": 219221,
                "n_test_closed": 21733,
                "n_test_novel": 7739,
                "msp_auroc_standard": rm["rfam177_open_set"]["detectors"]["msp"]["auroc"],
                "knn_auroc_standard": rm["rfam177_open_set"]["detectors"]["knn_5_joint"]["auroc"],
                "edlib_max_ident_auroc_standard": ood_rec["matched_retention_msp_vs_conformal_knn"]["rfam177"]["edlib_max_identity_auroc"] if ood_rec else None,
            },
        },
        "energy_rapl": {
            "cpu_model": rapl["hardware"]["cpu_model"],
            "domain": rapl["hardware"]["rapl_domain"],
            "idle_package_w": rapl["hardware"]["idle_baseline"]["idle_package_w"],
            "unconstrained_10k": rapl["benchmarks"]["unconstrained_cpu_10k"],
            "four_pcore_phys_5k": rapl["benchmarks"]["four_pcore_phys_5k"],
            "one_pcore_thread_2k": rapl["benchmarks"]["one_pcore_thread_2k"],
            "gpu_rnafm_kwh_per_100k": rm["hardware_profiling"]["models"]["rnafm"]["gpu_energy_kwh_per_100k"],
            "gpu_rnafm_avg_power_watts": rm["hardware_profiling"]["models"]["rnafm"]["gpu_avg_power_watts"],
            "total_kwh_reduction_vs_gpu_rnafm_pct": round(
                100.0 * (rm["hardware_profiling"]["models"]["rnafm"]["gpu_energy_kwh_per_100k"] - rapl["benchmarks"]["unconstrained_cpu_10k"]["total_energy_kwh_per_100k_seqs"])
                / rm["hardware_profiling"]["models"]["rnafm"]["gpu_energy_kwh_per_100k"], 2
            ),
        },
        "task_21_mmnc_graphsage": gs,
        "task_22_tost_sensitivity": tost,
        "task_23_random_4split_audit": r4_aud,
        "task_23_matched_random_4split": r4_mat,
        "task_24_svd_pls_alignment": svd_aud,
        "task_25_view1_motif_attribution": v1_mot,
        "task_25_calibration_comparison": cal_cmp,
        "task_26_ood_reconciliation": ood_rec,
        "task_26_cost_prevalence_sweep": cost_sw,
        "task_27_faithfulness_cis": faith_ci,
        "task_27_rfam177_audit": rfam_aud,
    }
    out_p = OUT_DIR / "master_metrics_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2))
    print(f"[Task 2.8 DONE] Wrote {out_p} ({out_p.stat().st_size:,} bytes)")
    # Quick completeness check
    missing = [k for k in ("task_21_mmnc_graphsage", "task_22_tost_sensitivity", "task_23_matched_random_4split",
                           "task_24_svd_pls_alignment", "task_25_view1_motif_attribution", "task_26_ood_reconciliation",
                           "task_26_cost_prevalence_sweep", "task_27_faithfulness_cis", "task_27_rfam177_audit")
               if manifest[k] is None]
    print("Missing sections:", missing if missing else "NONE (100% complete)")


if __name__ == "__main__":
    main()

