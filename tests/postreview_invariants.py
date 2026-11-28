"""
Post-review empirical audit invariant checks against artifacts/results_master.json.
Verifies exact consistency of:
  - 1,028 Dataset-1 Edlib-70% connected components & unified m=10 Wilcoxon tests
  - 5-fold Grouped Edlib-70% CV over all 4,234 components (N=8,573, 12 models)
  - Homology comparator parity (RNA-FM, RiNALMo, MMnc, BLASTN, Infernal)
  - Rfam.seed leakage & filtered 599-CM Infernal audit
  - Open-set max-identity, matched-retention MSP vs kNN, non-oracle cost & analytical mixture
  - M4 orthogonal-learner isolation & View 4 partial correlations given GC
  - Extended 12-ep RNA-FM fine-tuning control & post-hoc Dataset 2 McNemar exact tests
  - Global 455k BH-FDR motif test, non-circular held-out Edlib-70% test, top-m XAI faithfulness & Stockholm nulls
  - Pure-idle CPU affinity matrix, CPU-mode foundation models, & length-matched MMnc B=1
"""
from __future__ import annotations

import math


def check_postreview_forensic_invariants(M: dict) -> None:
    pr = M.get("postreview")
    assert pr, "Missing M['postreview'] — re-run scripts/compile_master_registry.py"

    # 1. Dataset 1 exact Edlib-70% cluster stats & m=10 Wilcoxon
    ed70 = pr["stats_edlib70"]
    assert ed70["n_edlib70_test_clusters"] == 1028
    base_map = {r["baseline"]: r for r in ed70["baselines_vs_mvmgb_edlib70"]}
    assert "rnafm_frozen" in base_map and "rnafm_finetuned" in base_map
    assert base_map["rnafm_frozen"]["tost_pm_2_0_pp"]["equivalent_at_alpha05"] is True
    assert base_map["rnafm_finetuned"]["tost_pm_2_0_pp"]["equivalent_at_alpha05"] is False
    assert abs(base_map["rnafm_finetuned"]["tost_pm_2_0_pp"]["tost_p"] - 0.0592) < 0.002
    assert len(ed70["wilcoxon_10seed_baselines_m10"]) == 10
    for row in ed70["wilcoxon_10seed_baselines_m10"]:
        assert math.isclose(row["wilcoxon_p"], 0.001953125, rel_tol=1e-6)
        assert math.isclose(row["holm_p"], 0.01953125, rel_tol=1e-6)

    abl_map = {r["baseline"]: r for r in ed70["ablations_vs_mvmgb_edlib70"]}
    for k in ("without_view2_nv", "without_view3_bsf", "without_view4_bsp", "unreduced_early_fusion_lgbm"):
        assert k in abl_map
    assert abl_map["unreduced_early_fusion_lgbm"]["tost_pm_2_0_pp"]["equivalent_at_alpha05"] is True

    # 2. 5-fold Grouped Edlib-70% CV (N=8,573, 4,234 components, 12 models)
    gcv = pr["d1_grouped_cv"]
    assert gcv["n_sequences"] == 8573
    assert gcv["n_edlib70_components"] == 4234
    assert gcv["n_folds"] == 5
    assert len(gcv["models"]) == 12
    assert 0.89 < gcv["models"]["mv_mgb_refit"]["acc_mean"] < 0.90
    assert 0.90 < gcv["models"]["rnafm_frozen"]["acc_mean"] < 0.91

    # 3. Homology split comparators
    hc = pr["homology_comparators"]
    assert hc["dataset1_cdhit80"]["n_test"] == 1709
    assert hc["dataset1_clust70"]["n_test"] == 1694
    c70 = hc["dataset1_clust70"]["models"]
    assert abs(c70["rnafm_finetuned"]["accuracy"] - 0.9327) < 0.001
    assert abs(c70["infernal_cmscan_e001"]["accuracy"] - 0.9917) < 0.001

    # 4. CM provenance, seed leakage, D1 OOF gap, Rfam 41 Clan, Rfam 177 shift
    prov = pr["provenance_cm_audit"]
    cm = prov["cm_seed_leakage"]
    assert cm["n_rfam_seed_families"] == 4178
    assert cm["n_rfam_seed_unique_seqs"] == 82409
    assert cm["d1_train_in_rfam_seed"] == 366
    assert cm["d1_test_in_rfam_seed"] == 123
    assert cm["d1_test_non_seed"] == 2130
    assert math.isclose(cm["infernal_2571_e001_acc_on_seed"], 1.0, abs_tol=1e-9)

    fcm = prov["filtered_cmscan_599"]
    assert fcm["n_cms"] == 599
    assert 300.0 < fcm["batch_24cpu_ms_per_seq"] < 315.0
    assert 0.96 < fcm["overall_accuracy_e001"] < 0.98

    clan = prov["rfam41_clan_held_out_audit"]
    assert clan["n_train"] == 115041 and clan["n_test"] == 12122
    assert clan["n_test_families"] == 10
    assert abs(clan["majority_baseline_acc"] - 0.16903) < 0.001
    assert abs(clan["mv_mgb_refit"]["acc"] - 0.43178) < 0.001

    assert abs(prov["rfam177_prior_shift"]["tvd_train_vs_closed_test"] - 0.5292) < 0.001

    # 5. Open-set max-identity, non-oracle cost, analytical mixture
    oset = pr["openset_and_triage"]
    assert oset["openset_identity_and_matched"]["rfam177"]["max_identity"]["auroc"] > 0.99
    c_default = [
        r for r in oset["closed_set_non_oracle_cost"]
        if math.isclose(r["C_FP"], 10.0) and math.isclose(r["C_review"], 1.0)
    ][0]
    assert abs(c_default["cost_by_reviewer_error"]["oracle_0pct"]["savings_pct"] - 62.6) < 0.1
    assert abs(c_default["cost_by_reviewer_error"]["empirical_cmscan"]["savings_pct"] - 54.6) < 0.1

    ow_rfam = oset["analytical_open_world_triage"]["rfam177"]
    for row in ow_rfam["prevalence_sweep"]:
        assert row["evaluation_basis"] == "exact_analytical_mixture_zero_replication"

    # 6. M4 isolation, View 4 partial correlations, extended 12-ep RNA-FM, Dataset 2 McNemar
    cm4 = pr["calib_m4_v4"]
    ncal = cm4["nested_calibration_audit"]
    assert abs(ncal["T_strict_nested_outer_5fold"] - 1.8020) < 0.002
    assert abs(ncal["strict_nested_calibrated_ece"] - 0.0110) < 0.001
    assert len(ncal["ece_bootstrap_ci95_all_models"]) == 12

    v4p = cm4["view4_partial_correlations"]
    assert abs(v4p["partial_r_ch4_vs_mfe_given_gc"]) < 0.05
    assert v4p["partial_p_ch4_vs_mfe_given_gc"] > 0.05
    assert v4p["partial_r_ch5_vs_paired_given_gc"] > 0.40

    m4c = cm4["m4_hetero_ensembling_controls"]
    assert m4c["view1_only_4learner_stack"]["accuracy_mean"] < m4c["random_4way_hetero_stack"]["accuracy_mean"]
    assert m4c["unified_full_4learner_stack"]["accuracy_mean"] < M["dataset1"]["mv_mgb"]["refit_10seed"]["accuracy_mean"]

    assert pr["rnafm_ft_extended_recipe"]["accuracy"] > 0.96

    d2mc = M["r2_uncertainty_and_triage"]["dataset2_uncertainty"]["paired_mcnemar_vs_mvmgb"]
    for row in d2mc:
        assert row["exact_p"] > 1e-300

    # 7. Global XAI 455k BH-FDR, top-m faithfulness & Stockholm nulls
    xg = pr["xai_global"]
    assert xg["global_455k_test_n_sig_fdr05"] == 40377
    motifs = {(r["family"], r["motif"]): r for r in xg["table10_and_uucga_audit"]}
    assert motifs[("tRNA", "UUCGA")]["heldout_edlib70_cl_q"] < 1e-10
    assert motifs[("tRNA", "GUUCGA")]["heldout_edlib70_cl_q"] < 1e-20
    assert motifs[("miRNA", "UCAC")]["heldout_edlib70_cl_q"] > 0.05
    assert motifs[("IRES", "UUUUC")]["heldout_edlib70_cl_q"] > 0.05

    xt = pr["xai_topk"]
    assert xt["au_del_topk_xai_mvmgb"] < xt["au_del_topk_rand_mvmgb"]
    assert xt["au_ins_topk_xai_mvmgb"] > xt["au_ins_topk_rand_mvmgb"]

    # 8. Pure-idle hardware benchmarks
    hw = pr["hardware_benchmarks"]
    assert len(hw["cpu_affinity_scaling"]) == 5
    assert hw["foundation_models_on_cpu"]["rnafm"]["batch_ms_per_seq"] > 100.0
    assert hw["mmnc_matched_b1"]["n_queries"] == 100
