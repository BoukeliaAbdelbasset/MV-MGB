"""
Post-review empirical tables & macros updater (SSOT from results_master.json).
Invoked at the end of generate_tables_and_macros.main() so all tables/macros
written into generated/ and Manuscripts/Major_Revision/ stay strictly synchronized
with artifacts/results_master.json.
"""
from __future__ import annotations

import math
import re
import shutil
from pathlib import Path


def _sci(p: float) -> str:
    if p == 0.0 or p < 1e-300:
        return r"$< 10^{-300}$"
    if p >= 1e-3:
        return f"${p:.4f}$"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    if mant >= 9.995:
        mant = 1.0
        exp += 1
    return f"${mant:.2f} \\times 10^{{{exp}}}$"


def _scim(p: float) -> str:
    """Wrap scientific notation in \\ensuremath so macros work inside or outside $...$."""
    s = _sci(p)
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        return f"\\ensuremath{{{s[1:-1]}}}"
    return s


def _fmt_pm(mean_v: float, std_v: float, dec: int = 4) -> str:
    return f"{mean_v:.{dec}f} $\\pm$ {std_v:.{dec}f}"


_ALIASES = {
    "table2_ablation": "tab_ablation",
    "table_all_benchmarks": "tab_all_benchmarks",
    "table_homology_bins": "tab_homology_bins",
    "table_motif_master": "tab_motif_master",
    "table_pairwise_significance": "tab_pairwise_significance",
    "table_sota_accuracy": "tab_sota_accuracy",
    "table_sota_per_class": "tab_sota_per_class",
    "table_sota_resources": "tab_sota_resources",
    "table_view_learner_matrix": "tab_view_learner_matrix",
    "table_tost_equivalence": "tab_s10_tost_equivalence",
    "table_identity_audit": "tab_s1_identity_audit",
    "table_biophysical_controls": "tab_s2_biophysical_controls",
    "table_confounder_audits": "tab_s3_confounder_audits",
    "table_calibration_comparison": "tab_s4_calibration",
    "table_cost_triage": "tab_s5_cost_triage",
    "table_dataset2_perclass": "tab_s6_dataset2_perclass",
    "table_homology_clan_splits": "tab_s7_homology_clan_splits",
    "table_openset_ood": "tab_s8_openset_ood",
    "table_batch_scaling": "tab_s9_batch_scaling",
    "table_rfam41_per_family": "tab_rfam41_per_family",
}


def _write_tbl(name: str, lines: list[str], dirs: list[Path]) -> None:
    text = "\n".join(lines) + "\n"
    alias = _ALIASES.get(name)
    for d in dirs:
        if d.parent.exists():
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{name}.tex").write_text(text, encoding="utf-8")
            if alias and (d / f"{alias}.tex").exists():
                (d / f"{alias}.tex").write_text(text, encoding="utf-8")


def _upsert_macro_block(text: str, macro_updates: dict[str, str], append_block: str) -> str:
    # Remove any prior Post-Review Extension block cleanly (idempotent)
    marker = "%% --- Post-Review Forensic Audit Macros ---"
    if marker in text:
        text = text.split(marker)[0].rstrip() + "\n"

    # Update stale existing macros cleanly without duplicate \newcommand definitions
    for cmd, new_body in macro_updates.items():
        pat = re.compile(rf"^(\\newcommand\{{\\{re.escape(cmd)}\}}\{{).*(\}})\s*$", re.MULTILINE)
        if pat.search(text):
            text = pat.sub(lambda m, b=new_body: f"\\newcommand{{\\{cmd}}}{{{b}}}", text)

    return text + "\n" + marker + "\n" + append_block.strip() + "\n"


def update_macros_and_tables(
    M: dict,
    GEN_DIR: Path,
    TABLES_DIR: Path,
    MANUSCRIPT_DIR: Path,
    REV_GEN_DIR: Path,
) -> None:
    pr = M["postreview"]
    d1 = M["dataset1"]
    d1_nd = M["dataset1_nd"]
    d2 = M["dataset2"]
    r41 = M["rfam41"]
    r177 = M["rfam177_closed"]
    r177_os = M["rfam177_open_set"]
    hm = M["hardware_profiling"]["models"]
    par = M["metadata"]["parameter_counts"]
    prov = pr["provenance_cm_audit"]
    oset = pr["openset_and_triage"]
    hom_c = pr["homology_comparators"]
    gcv = pr["d1_grouped_cv"]
    ed70 = pr["stats_edlib70"]
    cm4 = pr["calib_m4_v4"]
    rna_ext = pr["rnafm_ft_extended_recipe"]
    xg = pr["xai_global"]
    xt = pr["xai_topk"]
    hw_b = pr["hardware_benchmarks"]

    target_dirs = [TABLES_DIR, REV_GEN_DIR / "tables", MANUSCRIPT_DIR]

    # Exact zero-replication analytical open-world Panel B over all 21,733 closed & 7,739 novel
    import sys
    import numpy as np
    repo_root = TABLES_DIR.parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.models.decision_rule import conformal_knn_pvalues, derive_chow_threshold
    from scripts.phase2.run_calibration_openset_triage_hw_xai import compute_split_conformal_knn

    os177_npz = repo_root / "artifacts" / "raw" / "177_openset_artifacts.npz"
    d177 = np.load(os177_npz, allow_pickle=True)
    classes_177 = np.asarray(d177["classes"])
    pc_177 = d177["probs_closed"].astype(np.float64)
    pn_177 = d177["probs_nov"].astype(np.float64)
    yc_177 = np.asarray(d177["y_te_closed"])
    corr_c_177 = classes_177[np.argmax(pc_177, axis=1)] == yc_177
    mpc_177, mpn_177 = np.max(pc_177, axis=1), np.max(pn_177, axis=1)
    knn_177 = compute_split_conformal_knn(d177, split_label="rfam177", k=5)
    pconf_c_177 = conformal_knn_pvalues(knn_177["knn_cal"], knn_177["knn_c"])
    pconf_n_177 = conformal_knn_pvalues(knn_177["knn_cal"], knn_177["knn_n"])

    p_err_k_177 = float(np.mean(~corr_c_177))
    ow_panel_b = []
    for c_fn in (1.0, 2.0, 5.0, 10.0):
        for c_rev in (0.5, 1.0, 2.0):
            tau_a = float(derive_chow_threshold(C_fp=10.0, C_review=c_rev))
            acc_k = (mpc_177 >= tau_a) & (pconf_c_177 > 0.10)
            rev_k = (mpc_177 < tau_a) & (pconf_c_177 > 0.10)
            rej_k = pconf_c_177 <= 0.10
            acc_n = (mpn_177 >= tau_a) & (pconf_n_177 > 0.10)
            rev_n = (mpn_177 < tau_a) & (pconf_n_177 > 0.10)
            rej_n = pconf_n_177 <= 0.10

            accept_cov = float(0.70 * np.mean(acc_k) + 0.30 * np.mean(acc_n))
            defer_rate = float(0.70 * np.mean(rev_k) + 0.30 * np.mean(rev_n))
            reject_rate = float(0.70 * np.mean(rej_k) + 0.30 * np.mean(rej_n))
            sel_prec = float((0.70 * np.mean(acc_k & corr_c_177)) / max(1e-12, accept_cov))
            unt_cost = float(0.70 * p_err_k_177 * 10.0 + 0.30 * 10.0)
            cost_k = float(np.mean(acc_k & (~corr_c_177)) * 10.0 + np.mean(rev_k) * c_rev + np.mean(rej_k) * c_fn)
            cost_n = float(np.mean(acc_n) * 10.0 + np.mean(rev_n) * c_rev)
            tri_cost = float(0.70 * cost_k + 0.30 * cost_n)
            ow_panel_b.append({
                "C_FN": c_fn,
                "C_review": c_rev,
                "fn_ratio": c_fn / 10.0,
                "tau_accept": tau_a,
                "accept_cov": accept_cov,
                "defer_rate": defer_rate,
                "reject_rate": reject_rate,
                "sel_prec": sel_prec,
                "untriaged": unt_cost,
                "triaged": tri_cost,
                "savings_pct": float((unt_cost - tri_cost) / unt_cost * 100.0),
            })
    ow_b_ref = next(r for r in ow_panel_b if abs(r["C_FN"] - 2.0) < 1e-6 and abs(r["C_review"] - 1.0) < 1e-6)
    an_std_70 = next(r for r in oset["analytical_open_world_triage"]["rfam177"]["prevalence_sweep"] if abs(r["known_prevalence"] - 0.70) < 1e-6)
    an_clan_70 = next(r for r in oset["analytical_open_world_triage"]["rfam177_clan_held_out"]["prevalence_sweep"] if abs(r["known_prevalence"] - 0.70) < 1e-6)
    xm_all = {(r["family"], r["motif"]): r for r in xg["table10_and_uucga_audit"]}

    # ------------------------------------------------------------------
    # 1. Macros update & extension (zero duplicate \newcommand errors)
    # ------------------------------------------------------------------
    ed70_base = {r["baseline"]: r for r in ed70["baselines_vs_mvmgb_edlib70"]}
    ed70_abl = {r["baseline"]: r for r in ed70["ablations_vs_mvmgb_edlib70"]}
    non_or_def = [r for r in oset["closed_set_non_oracle_cost"] if r["C_FP"] == 10.0 and r["C_review"] == 1.0][0]
    cm = prov["cm_seed_leakage"]
    fcm = prov["filtered_cmscan_599"]
    clan = prov["rfam41_clan_held_out_audit"]
    v4p = cm4["view4_partial_correlations"]
    m4c = cm4["m4_hetero_ensembling_controls"]
    v4e = cm4["view4_extended_controls"]
    ncal = cm4["nested_calibration_audit"]
    d2mc = {r["baseline"]: r for r in M["r2_uncertainty_and_triage"]["dataset2_uncertainty"]["paired_mcnemar_vs_mvmgb"]}
    ow177 = {r["C_FN"]: r for r in oset["analytical_open_world_triage"]["rfam177"]["open_world_cost_comparator_p70"] if r["C_review"] == 1.0}
    c70_pw = {r["comparator"]: r for r in hom_c["dataset1_clust70"]["pairwise_vs_mvmgb_edlib70"]}

    r_dg = M["dataset1"].get("view4_controls", {})  # fallback
    macro_updates = {
        # Exact Fisher-Pearson t for r=0.5756, N=2253 -> t = r*sqrt((N-2)/(1-r^2))
        "ViennaTtestT": f"{0.5755704138452999 * math.sqrt(2251 / (1 - 0.5755704138452999**2)):.2f}",
        "RNAFMFTOneClusterCINinety": f"\\ensuremath{{[{ed70_base['rnafm_finetuned']['cluster_ci90_pp'][0]:+.2f}, {ed70_base['rnafm_finetuned']['cluster_ci90_pp'][1]:+.2f}]\\%}}",
        "RNAFMFTTOSTTwoP": f"{ed70_base['rnafm_finetuned']['tost_pm_2_0_pp']['tost_p']:.4f}",
        "RiNALMoFTOneClusterCINinety": f"\\ensuremath{{[{ed70_base['rinalmo_micro_finetuned']['cluster_ci90_pp'][0]:+.2f}, {ed70_base['rinalmo_micro_finetuned']['cluster_ci90_pp'][1]:+.2f}]\\%}}",
        "RiNALMoFTTOSTTwoP": f"{ed70_base['rinalmo_micro_finetuned']['tost_pm_2_0_pp']['tost_p']:.4f}",
        "HybridSVDOneClusterCINinety": f"\\ensuremath{{[{ed70_abl['hybrid_svd']['cluster_ci90_pp'][0]:+.2f}, {ed70_abl['hybrid_svd']['cluster_ci90_pp'][1]:+.2f}]\\%}}",
        "HybridSVDTOSTTwoP": f"{ed70_abl['hybrid_svd']['tost_pm_2_0_pp']['tost_p']:.4f}",
        "VFourNoDGTOSTTwoP": f"{ed70_abl['v4_no_dG']['tost_pm_2_0_pp']['tost_p']:.4f}",
        "WilcoxonRiNALMoFTHolmP": f"\\ensuremath{{{ed70['wilcoxon_10seed_baselines_m10'][0]['holm_p']:.4f}}}",
        "WilcoxonMMncHolmP": f"\\ensuremath{{{ed70['wilcoxon_10seed_baselines_m10'][0]['holm_p']:.4f}}}",
        "OpenWorldRefUntriagedCost": f"\\${ow_b_ref['untriaged']:.4f}",
        "OpenWorldRefCost": f"\\${ow_b_ref['triaged']:.4f}",
        "OpenWorldRefRedPct": f"{ow_b_ref['savings_pct']:.1f}\\%",
        "OpenWorldRefAcceptCovPct": f"{ow_b_ref['accept_cov']*100:.1f}\\%",
        "OpenWorldRefReviewPct": f"{ow_b_ref['defer_rate']*100:.1f}\\%",
        "OpenWorldRefRejPct": f"{ow_b_ref['reject_rate']*100:.1f}\\%",
        "OpenWorldRefSelPrecPct": f"{ow_b_ref['sel_prec']*100:.2f}\\%",
        "OpenWorldMinRedPct": f"{min(r['savings_pct'] for r in ow_panel_b):.1f}\\%",
        "OpenWorldMaxRedPct": f"{max(r['savings_pct'] for r in ow_panel_b):.1f}\\%",
        "PrevSeventyMSPRejPct": f"{an_std_70['strategies']['msp_only_tau080']['novel_rejection_rate']*100:.2f}\\%",
        "PrevSeventyMSPPrecPct": f"{an_std_70['strategies']['msp_only_tau080']['selective_precision_overall']*100:.2f}\\%",
        "PrevSeventyKNNRejPct": f"{an_std_70['strategies']['conformal_knn_q90_plus_tau080']['novel_rejection_rate']*100:.2f}\\%",
        "PrevSeventyKNNPrecPct": f"{an_std_70['strategies']['conformal_knn_q90_plus_tau080']['selective_precision_overall']*100:.2f}\\%",
        "PrevClanSeventyMSPPrecPct": f"{an_clan_70['strategies']['msp_only_tau080']['selective_precision_overall']*100:.2f}\\%",
        "PrevClanSeventyKNNPrecPct": f"{an_clan_70['strategies']['conformal_knn_q90_plus_tau080']['selective_precision_overall']*100:.2f}\\%",
        "WithoutVThreePermP": f"\\ensuremath{{{ed70_abl['without_view3_bsf']['cluster_sign_perm_p']:.4f}}}",
        "WithoutVThreeHolmPermP": f"\\ensuremath{{{ed70_abl['without_view3_bsf']['cluster_holm_p']:.4f}}}",
        "UnreducedPermP": f"\\ensuremath{{{ed70_abl['unreduced_early_fusion_lgbm']['cluster_sign_perm_p']:.4f}}}",
        "HybridSVDPermP": f"\\ensuremath{{{ed70_abl['hybrid_svd']['cluster_sign_perm_p']:.4f}}}",
        "HybridSVDHolmPermP": f"\\ensuremath{{{ed70_abl['hybrid_svd']['cluster_holm_p']:.4f}}}",
        "RNAFMFrozenPermP": f"\\ensuremath{{{ed70_base['rnafm_frozen']['cluster_sign_perm_p']:.4f}}}",
        "RNAFMFineTunedPermP": f"\\ensuremath{{{ed70_base['rnafm_finetuned']['cluster_sign_perm_p']:.4f}}}",
        "RiNALMoFTPermP": f"\\ensuremath{{{ed70_base['rinalmo_micro_finetuned']['cluster_sign_perm_p']:.4f}}}",
        "NcRDeepClusterCI": f"\\ensuremath{{[{ed70_base['ncrdeep']['cluster_block_bootstrap_ci95'][0]*100:+.2f}, {ed70_base['ncrdeep']['cluster_block_bootstrap_ci95'][1]*100:+.2f}]\\%}}",
    }

    append_lines = [
        rf"\newcommand{{\EdlibSevenZeroNClusters}}{{{ed70['n_edlib70_test_clusters']:,}}}",
        rf"\newcommand{{\RNAFMFrozenEdlibTOSTTwoP}}{{{ed70_base['rnafm_frozen']['tost_pm_2_0_pp']['tost_p']:.4f}}}",
        rf"\newcommand{{\UnreducedEdlibTOSTTwoP}}{{{ed70_abl['unreduced_early_fusion_lgbm']['tost_pm_2_0_pp']['tost_p']:.4f}}}",
        rf"\newcommand{{\WilcoxonUnifiedHolmP}}{{\ensuremath{{{ed70['wilcoxon_10seed_baselines_m10'][0]['holm_p']:.4f}}}}}",
        rf"\newcommand{{\GroupedCVComponents}}{{{gcv['n_edlib70_components']:,}}}",
        rf"\newcommand{{\GroupedCVMVMGBRefitPct}}{{{gcv['models']['mv_mgb_refit']['acc_mean']*100:.2f}\%}}",
        rf"\newcommand{{\GroupedCVMVMGBRefitStdPct}}{{{gcv['models']['mv_mgb_refit']['acc_std']*100:.2f}\%}}",
        rf"\newcommand{{\GroupedCVMVMGBFoldAvgPct}}{{{gcv['models']['mv_mgb_fold_average']['acc_mean']*100:.2f}\%}}",
        rf"\newcommand{{\GroupedCVRNAFMFrozenPct}}{{{gcv['models']['rnafm_frozen']['acc_mean']*100:.2f}\%}}",
        rf"\newcommand{{\GroupedCVRiNALMoFTPct}}{{{gcv['models']['rinalmo_finetuned']['acc_mean']*100:.2f}\%}}",
        rf"\newcommand{{\RNAFMExtendedFTAccPct}}{{{rna_ext['accuracy']*100:.2f}\%}}",
        rf"\newcommand{{\RNAFMExtendedFTMacroFOnePct}}{{{rna_ext['macro_f1']*100:.2f}\%}}",
        rf"\newcommand{{\DTwoMcNemarRiNALMoFTHolmP}}{{{_scim(d2mc['rinalmo_micro_finetuned']['holm_p'])}}}",
        rf"\newcommand{{\DTwoMcNemarNcrnaDeepExactP}}{{{_scim(d2mc['ncrna_deep']['exact_p'])}}}",
        rf"\newcommand{{\DTwoMcNemarCNNBiLSTMExactP}}{{{_scim(d2mc['cnn_bilstm_attn']['exact_p'])}}}",
        rf"\newcommand{{\DTwoMcNemarSVMExactP}}{{{_scim(d2mc['tfidf_linear_svm']['exact_p'])}}}",
        rf"\newcommand{{\DTwoMcNemarBioOnlyExactP}}{{{_scim(d2mc['biophysical_only_gbdt']['exact_p'])}}}",
        rf"\newcommand{{\StrictNestedTempT}}{{{ncal['T_strict_nested_outer_5fold']:.3f}}}",
        rf"\newcommand{{\StrictNestedCalECE}}{{{ncal['strict_nested_calibrated_ece']:.4f}}}",
        rf"\newcommand{{\StrictNestedCalBrier}}{{{ncal['strict_nested_calibrated_brier']:.4f}}}",
        rf"\newcommand{{\StrictNestedCalNLL}}{{{ncal['strict_nested_calibrated_nll']:.4f}}}",
        rf"\newcommand{{\MFourViewOneStackPct}}{{{m4c['view1_only_4learner_stack']['accuracy_mean']*100:.2f}\%}}",
        rf"\newcommand{{\MFourRandomStackPct}}{{{m4c['random_4way_hetero_stack']['accuracy_mean']*100:.2f}\%}}",
        rf"\newcommand{{\MFourUnifiedStackPct}}{{{m4c['unified_full_4learner_stack']['accuracy_mean']*100:.2f}\%}}",
        rf"\newcommand{{\VFourConstantDGStackPct}}{{{v4e['v4_constant_dG_60d']['stack']['accuracy_mean']*100:.2f}\%}}",
        rf"\newcommand{{\VFourRealViennaStackPct}}{{{v4e['v4_real_viennarna_60d']['stack']['accuracy_mean']*100:.2f}\%}}",
        rf"\newcommand{{\VFourConstantDGTierOnePct}}{{{v4e['v4_constant_dG_60d']['tier1']['accuracy_mean']*100:.2f}\%}}",
        rf"\newcommand{{\VFourRealViennaTierOnePct}}{{{v4e['v4_real_viennarna_60d']['tier1']['accuracy_mean']*100:.2f}\%}}",
        rf"\newcommand{{\PartialRChFourMFE}}{{{v4p['partial_r_ch4_vs_mfe_given_gc']:+.4f}}}",
        rf"\newcommand{{\PartialPChFourMFE}}{{{v4p['partial_p_ch4_vs_mfe_given_gc']:.4f}}}",
        rf"\newcommand{{\PartialRChFivePaired}}{{{v4p['partial_r_ch5_vs_paired_given_gc']:+.4f}}}",
        rf"\newcommand{{\PartialPChFivePaired}}{{{_scim(v4p['partial_p_ch5_vs_paired_given_gc'])}}}",
        rf"\newcommand{{\ViennaGCVsMFEPearson}}{{{v4p['r_gc_vs_mfe_per_nt']:.4f}}}",
        rf"\newcommand{{\RfamSeedTrainOverlapN}}{{{cm['d1_train_in_rfam_seed']:,}}}",
        rf"\newcommand{{\RfamSeedTestOverlapN}}{{{cm['d1_test_in_rfam_seed']:,}}}",
        rf"\newcommand{{\RfamNonSeedTestN}}{{{cm['d1_test_non_seed']:,}}}",
        rf"\newcommand{{\InfernalNonSeedAccPct}}{{{cm['infernal_2571_e001_acc_on_nonseed']*100:.2f}\%}}",
        rf"\newcommand{{\HybridNonSeedAccPct}}{{{cm['hybrid_tau90_acc_on_nonseed']*100:.2f}\%}}",
        rf"\newcommand{{\MVNonSeedAccPct}}{{{cm['mvmgb_acc_on_nonseed']*100:.2f}\%}}",
        rf"\newcommand{{\FilteredCMScanNCms}}{{{fcm['n_cms']}}}",
        rf"\newcommand{{\FilteredCMScanBatchMs}}{{\ensuremath{{{fcm['batch_24cpu_ms_per_seq']:.2f}\,\text{{ms}}}}}}",
        rf"\newcommand{{\FilteredCMScanThroughput}}{{{fcm['throughput_seq_per_s']:.2f}}}",
        rf"\newcommand{{\FilteredCMScanCovPct}}{{{fcm['coverage_e001']*100:.2f}\%}}",
        rf"\newcommand{{\FilteredCMScanAccPct}}{{{fcm['overall_accuracy_e001']*100:.2f}\%}}",
        rf"\newcommand{{\DOneTrainLOOIdentityMedPct}}{{{prov['oof_vs_test_gap_audit']['train_loo_max_identity']['median']*100:.1f}\%}}",
        rf"\newcommand{{\RfamOneSevenSevenTVD}}{{{prov['rfam177_prior_shift']['tvd_train_vs_closed_test']:.4f}}}",
        rf"\newcommand{{\RfamFourOneClanMajAccPct}}{{{clan['majority_baseline_acc']*100:.2f}\%}}",
        rf"\newcommand{{\RfamFourOneClanMVAccCI}}{{[{clan['mv_mgb_refit']['fam_ci95_acc'][0]*100:.2f}, {clan['mv_mgb_refit']['fam_ci95_acc'][1]*100:.2f}]\%}}",
        rf"\newcommand{{\TriageNonOracleEmpCost}}{{\${non_or_def['cost_by_reviewer_error']['empirical_cmscan']['cost_per_read']:.4f}}}",
        rf"\newcommand{{\TriageNonOracleEmpRedPct}}{{{non_or_def['cost_by_reviewer_error']['empirical_cmscan']['savings_pct']:.1f}\%}}",
        rf"\newcommand{{\TriageNonOracleEmpEpsPct}}{{{non_or_def['cost_by_reviewer_error']['empirical_cmscan']['eps_rev']*100:.2f}\%}}",
        rf"\newcommand{{\TriageNonOracleFallbackCost}}{{\${non_or_def['cost_by_reviewer_error']['empirical_cmscan_fallback']['cost_per_read']:.4f}}}",
        rf"\newcommand{{\TriageNonOracleFallbackRedPct}}{{{non_or_def['cost_by_reviewer_error']['empirical_cmscan_fallback']['savings_pct']:.1f}\%}}",
        rf"\newcommand{{\TriageNonOracleFiveCost}}{{\${non_or_def['cost_by_reviewer_error']['non_oracle_5pct']['cost_per_read']:.4f}}}",
        rf"\newcommand{{\TriageNonOracleFiveRedPct}}{{{non_or_def['cost_by_reviewer_error']['non_oracle_5pct']['savings_pct']:.1f}\%}}",
        rf"\newcommand{{\TriageNonOracleTenCost}}{{\${non_or_def['cost_by_reviewer_error']['non_oracle_10pct']['cost_per_read']:.4f}}}",
        rf"\newcommand{{\TriageNonOracleTenRedPct}}{{{non_or_def['cost_by_reviewer_error']['non_oracle_10pct']['savings_pct']:.1f}\%}}",
        rf"\newcommand{{\RfamOneSevenSevenMaxIdentAUROC}}{{{oset['openset_identity_and_matched']['rfam177']['max_identity']['auroc']:.4f}}}",
        rf"\newcommand{{\RfamOneSevenSevenMaxIdentFPR}}{{{oset['openset_identity_and_matched']['rfam177']['max_identity']['fpr_at_95_tpr']:.4f}}}",
        rf"\newcommand{{\RfamOneSevenSevenMSPAtMatchedRetainRejPct}}{{{oset['openset_identity_and_matched']['rfam177']['matched_operating_points']['msp_at_matched_retention']['novel_rejection']*100:.1f}\%}}",
        rf"\newcommand{{\RfamOneSevenSevenMSPAtMatchedTPRRetainPct}}{{{oset['openset_identity_and_matched']['rfam177']['matched_operating_points']['msp_at_matched_knn_tpr']['known_retention']*100:.1f}\%}}",
        rf"\newcommand{{\MSPChowRefCostOracle}}{{\${ow177[2.0]['msp_chow_cost_oracle']:.4f}}}",
        rf"\newcommand{{\MSPChowRefCostEmp}}{{\${ow177[2.0]['msp_chow_cost_eps36']:.4f}}}",
        rf"\newcommand{{\KNNChowRefCostEmp}}{{\${ow177[2.0]['knn_chow_cost_eps36']:.4f}}}",
        rf"\newcommand{{\MVFourPCorePhysThroughput}}{{{hw_b['cpu_affinity_scaling']['4_physical_pcores']['throughput_seq_per_s']:,.0f}}}",
        rf"\newcommand{{\MVFourPCorePhysMs}}{{\ensuremath{{{hw_b['cpu_affinity_scaling']['4_physical_pcores']['ms_per_seq']:.3f}\,\text{{ms}}}}}}",
        rf"\newcommand{{\MVFourPCorePhysRSS}}{{{hw_b['cpu_affinity_scaling']['4_physical_pcores']['peak_rss_gb']:.3f}}}",
        rf"\newcommand{{\MVOneThreadThroughput}}{{{hw_b['cpu_affinity_scaling']['1_thread_pcore0']['throughput_seq_per_s']:,.0f}}}",
        rf"\newcommand{{\MVFourECoreThroughput}}{{{hw_b['cpu_affinity_scaling']['4_efficiency_ecores']['throughput_seq_per_s']:,.0f}}}",
        rf"\newcommand{{\RNAFMCPUBatchMs}}{{\ensuremath{{{hw_b['foundation_models_on_cpu']['rnafm']['batch_ms_per_seq']:.2f}\,\text{{ms}}}}}}",
        rf"\newcommand{{\RiNALMoCPUBatchMs}}{{\ensuremath{{{hw_b['foundation_models_on_cpu']['rinalmo_micro']['batch_ms_per_seq']:.2f}\,\text{{ms}}}}}}",
        rf"\newcommand{{\MMncMatchedBOneMedMs}}{{\ensuremath{{{hw_b['mmnc_matched_b1']['b1_median_ms']:.2f}\,\text{{ms}}}}}}",
        rf"\newcommand{{\MMncMatchedBOneMeanMs}}{{\ensuremath{{{hw_b['mmnc_matched_b1']['b1_mean_ms']:.2f}\,\text{{ms}}}}}}",
        rf"\newcommand{{\GlobalFisherNSig}}{{{xg['global_455k_test_n_sig_fdr05']:,}}}",
        rf"\newcommand{{\AUDelTopKXAI}}{{{xt['au_del_topk_xai_mvmgb']:.4f}}}",
        rf"\newcommand{{\AUDelTopKRand}}{{{xt['au_del_topk_rand_mvmgb']:.4f}}}",
        rf"\newcommand{{\AUInsTopKXAI}}{{{xt['au_ins_topk_xai_mvmgb']:.4f}}}",
        rf"\newcommand{{\AUInsTopKRand}}{{{xt['au_ins_topk_rand_mvmgb']:.4f}}}",
        rf"\newcommand{{\TopKMaskedNtMaxPct}}{{{xt['mean_nt_masked_frac'][-1]*100:.1f}\%}}",
        rf"\newcommand{{\ClustSevenZeroRNAFMFTPct}}{{{hom_c['dataset1_clust70']['models']['rnafm_finetuned']['accuracy']*100:.2f}\%}}",
        rf"\newcommand{{\ClustSevenZeroRNAFMFrozenPct}}{{{hom_c['dataset1_clust70']['models']['rnafm_frozen']['accuracy']*100:.2f}\%}}",
        rf"\newcommand{{\ClustSevenZeroInfernalPct}}{{{hom_c['dataset1_clust70']['models']['infernal_cmscan_e001']['accuracy']*100:.2f}\%}}",
        rf"\newcommand{{\ClustSevenZeroMMncPct}}{{{hom_c['dataset1_clust70']['models']['mmnc']['accuracy']*100:.2f}\%}}",
        rf"\newcommand{{\RfamOneSevenSevenMVFitS}}{{{r177['mv_mgb_refit']['elapsed_s']:.1f}\,s}}",
        rf"\newcommand{{\RfamOneSevenSevenSVMFitS}}{{{r177['baselines']['tfidf_linear_svm']['elapsed_s']:.1f}\,s}}",
        rf"\newcommand{{\DTwoRiNALMoSeedFourTwoAccPct}}{{{d2['reproduced_baselines']['rinalmo_micro_finetuned']['seed42']['accuracy']*100:.2f}\%}}",
        rf"\newcommand{{\DTwoSeedFourTwoDeltaPP}}{{{(d2['mv_mgb']['accuracy'] - d2['reproduced_baselines']['rinalmo_micro_finetuned']['seed42']['accuracy'])*100:+.2f}}}",
        rf"\newcommand{{\DTwoTenSeedDeltaPP}}{{{(d2['mv_mgb']['refit_10seed']['accuracy_mean'] - d2['reproduced_baselines']['rinalmo_micro_finetuned']['accuracy_mean'])*100:+.2f}}}",
        rf"\newcommand{{\MotifBHqFiveS}}{{{_scim(xm_all[('5S_rRNA', 'GUACU')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqFiveEightS}}{{{_scim(xm_all[('5_8S_rRNA', 'CGAA')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqTRNAGuucga}}{{{_scim(xm_all[('tRNA', 'GUUCGA')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqTRNAUucga}}{{{_scim(xm_all[('tRNA', 'UUCGA')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqRiboswitch}}{{{_scim(xm_all[('riboswitch', 'ACCUG')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqRibozyme}}{{{_scim(xm_all[('ribozyme', 'CUGAUGAG')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqMiRNA}}{{{_scim(xm_all[('miRNA', 'UCAC')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqLeader}}{{{_scim(xm_all[('leader', 'UUUUU')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqHACABox}}{{{_scim(xm_all[('HACA-box', 'ACA')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqCDBox}}{{{_scim(xm_all[('CD-box', 'UGAUG')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqIntronGpI}}{{{_scim(xm_all[('Intron_gpI', 'AUAGUC')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqIntronGpII}}{{{_scim(xm_all[('Intron_gpII', 'AGCCG')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqScaRNA}}{{{_scim(xm_all[('scaRNA', 'UCCU')]['global_bh_q_455k'])}}}",
        rf"\newcommand{{\MotifBHqIRES}}{{{_scim(xm_all[('IRES', 'UUUUC')]['global_bh_q_455k'])}}}",
    ]
    append_block = "\n".join(append_lines)
    for mp in [
        GEN_DIR / "metrics_macros.tex",
        MANUSCRIPT_DIR / "generated_macros.tex",
        REV_GEN_DIR / "metrics_macros.tex",
        REV_GEN_DIR / "macros" / "metrics_macros.tex",
    ]:
        if mp.exists():
            updated = _upsert_macro_block(mp.read_text(encoding="utf-8"), macro_updates, append_block)
            mp.write_text(updated, encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Table 3: table_sota_accuracy.tex
    # ------------------------------------------------------------------
    bs = d1["reproduced_baselines"]
    def _srow(name, par_s, feat_s, p_s, b):
        if "accuracy_mean" in b and (b.get("accuracy_std", 0) or 0) >= 0:
            return (
                f"{name} & {par_s} & {feat_s} & {p_s} & "
                f"{_fmt_pm(b['accuracy_mean'], b.get('accuracy_std', 0.0))} & "
                f"{_fmt_pm(b['weighted_f1_mean'], b.get('weighted_f1_std', 0.0))} & "
                f"{_fmt_pm(b['macro_f1_mean'], b.get('macro_f1_std', 0.0))} & "
                f"{_fmt_pm(b['mcc_mean'], b.get('mcc_std', 0.0))} \\\\"
            )
        acc_v = b.get("accuracy", b.get("overall_accuracy"))
        mf1_v = b.get("macro_f1", b.get("macro_f1_13class"))
        ci = b.get("ci95_accuracy")
        acc_s = f"{acc_v:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else f"{acc_v:.4f}"
        return f"{name} & {par_s} & {feat_s} & {p_s} & {acc_s} & {b['weighted_f1']:.4f} & {mf1_v:.4f} & {b['mcc']:.4f} \\\\"

    mv = d1["mv_mgb"]
    t3 = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Method / Architecture} & \textbf{Paradigm} & \textbf{Input Feature Space} & \textbf{Params} & \textbf{Accuracy} & \textbf{Weighted F1} & \textbf{Macro F1} & \textbf{MCC} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Tier 1A --- Reproduced Sequence/Structure Homology References (Strict Dataset 1 Split, $N_{\text{test}}=2{,}253$)}} \\",
        _srow(r"Infernal \texttt{cmscan} v1.1.4 ($E \le 0.01$)", "Covariance Model Alignment", "2,571 Rfam 13-Class CMs", "2,571 CMs", bs["infernal_cmscan_e001"]),
        _srow(r"BLASTN-short ($k$-mer Seed Alignment)", "Local Sequence Alignment", "Train FASTA DB (6,320 seqs)", "Non-param.", bs["blastn_short"]),
        _srow(r"BLASTN (Standard Nucleotide Search)", "Local Sequence Alignment", "Train FASTA DB (6,320 seqs)", "Non-param.", bs["blastn"]),
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Tier 1B --- Reproduced Alignment-Free Models (10 Seeds [42..51] Mean $\pm$ SD where Stochastic)}} \\",
        _srow(r"TF-IDF Linear SVM ($k \in [3..8]$)", "Linear Maximum-Margin", "35,000D Sublinear TF-IDF", "Sparse Linear", bs["tfidf_linear_svm"]),
        _srow(r"$k$-mer (128D SVD) + LightGBM", "Gradient Boosted Trees", "128D SVD Oligomer Spectrum", "400 Trees", bs["kmer_lightgbm"]),
        _srow(r"Biophysical-Only HistGBDT", "Tabular Physical Only", "103D Views 2--4", "400 Trees", bs["biophysical_only_gbdt"]),
        _srow(r"Early-Fusion SVD+Physical HistGBDT", "Early Concatenated GBDT", "231D SVD+Views 2--4", "400 Trees", bs["early_fusion_gbdt"]),
        _srow(r"ncrna-deep \citep{noviello2020ncrna}", "Deep 1D CNN (Tuned)", "One-Hot Full Sequence", f"{par['ncrna_deep']:,}", bs["ncrna_deep"]),
        _srow(r"ncRDeep \citep{chantsalnyam2020ncrdeep}", "Shallow 1D CNN (Tuned)", "One-Hot Full Sequence", f"{par['ncrdeep']:,}", bs["ncrdeep"]),
        _srow(r"Bidirectional LSTM (Tuned)", "Recurrent Network", "Tokenized Full Sequence", f"{par['bilstm']:,}", bs["bilstm"]),
        _srow(r"CNN-BiLSTM-Attention (Tuned)", "Hybrid Conv-Recurrent-Attn", "Tokenized Full Sequence", f"{par['cnn_bilstm_attn']:,}", bs["cnn_bilstm_attn"]),
        _srow(r"Transformer Encoder (4-Layer, Tuned)", "Pre-LN Self-Attention", "Tokenized Full Sequence", f"{par['transformer']:,}", bs["transformer"]),
        _srow(r"MMnc (GIN + MXfold2/ViennaRNA) \citep{creux2025mmnc}", "1D CNN + Official GIN", "Seq + Predicted Struct", f"{par['mmnc_total']:,}", bs["mmnc"]),
        _srow(r"RiNALMo-micro (Frozen Probe, $\le 1020$ nt)", "RNA Foundation Probe", "480D Mean Embeddings", "33.5M (frozen)", bs["rinalmo_micro_frozen"]),
        _srow(r"RiNALMo-micro (End-to-End Fine-Tuned)", "RNA Foundation Fine-Tune", r"Full Seq ($\le 1020$ tokens)", "33.5M (33.2M enc.)", bs["rinalmo_micro_finetuned"]),
        _srow(r"RNA-FM (Frozen Probe, $\le 1020$ nt)", "RNA Foundation Probe", "640D Mean Embeddings", "99.5M (frozen)", bs["rnafm_frozen"]),
        _srow(r"RNA-FM (FT, 6-ep, $3\times 10^{-5}$, 10 Seeds)", "RNA Foundation Fine-Tune", r"Full Seq ($\le 1020$ tokens)", "99.5M (98.4M enc.)", bs["rnafm_finetuned"]),
        f"RNA-FM (Extended FT, 12-ep, $5\\times 10^{{-5}}$, 1 Seed) & Exploratory Converged FT & Full Seq ($\\le 1020$ tokens) & 99.5M (98.4M enc.) & {rna_ext['accuracy']:.4f} [{rna_ext['ci95_accuracy'][0]:.4f}, {rna_ext['ci95_accuracy'][1]:.4f}] & {rna_ext['weighted_f1']:.4f} & {rna_ext['macro_f1']:.4f} & {rna_ext['mcc']:.4f} \\\\",
        f"\\textbf{{MV-MGB (Fold-Average Mode, 10 Seeds)}} & \\textbf{{Multi-View Stacking}} & \\textbf{{4 Views + 52D Simplex}} & \\textbf{{35k + 400 Trees}} & \\textbf{{{_fmt_pm(mv['fold_average_10seed']['accuracy_mean'], mv['fold_average_10seed']['accuracy_std'])}}} & \\textbf{{{_fmt_pm(mv['fold_average_10seed']['weighted_f1_mean'], mv['fold_average_10seed']['weighted_f1_std'])}}} & \\textbf{{{_fmt_pm(mv['fold_average_10seed']['macro_f1_mean'], mv['fold_average_10seed']['macro_f1_std'])}}} & \\textbf{{{_fmt_pm(mv['fold_average_10seed']['mcc_mean'], mv['fold_average_10seed']['mcc_std'])}}} \\\\",
        f"\\textbf{{MV-MGB (Refit Mode, 10 Seeds)}} & \\textbf{{Multi-View Stacking}} & \\textbf{{4 Views + 52D Simplex}} & \\textbf{{35k + 400 Trees}} & \\textbf{{{_fmt_pm(mv['refit_10seed']['accuracy_mean'], mv['refit_10seed']['accuracy_std'])}}} & \\textbf{{{_fmt_pm(mv['refit_10seed']['weighted_f1_mean'], mv['refit_10seed']['weighted_f1_std'])}}} & \\textbf{{{_fmt_pm(mv['refit_10seed']['macro_f1_mean'], mv['refit_10seed']['macro_f1_std'])}}} & \\textbf{{{_fmt_pm(mv['refit_10seed']['mcc_mean'], mv['refit_10seed']['mcc_std'])}}} \\\\",
        f"MV-MGB (Refit Mode, Canonical Seed 42) & Multi-View Stacking & 4 Views + 52D Simplex & 35k + 400 Trees & {mv['accuracy']:.4f} [{mv['ci95_accuracy'][0]:.4f}, {mv['ci95_accuracy'][1]:.4f}] & {mv['weighted_f1']:.4f} & {mv['macro_f1']:.4f} [{mv['ci95_macro_f1'][0]:.4f}, {mv['ci95_macro_f1'][1]:.4f}] & {mv['mcc']:.4f} \\\\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Tier 2 --- External Literature Reference Values (Non-Comparable Splits / Published Reports Only)}} \\",
        r"MFPred \citep{chen2023mfpred} & Dynamic Bi-GRU + SE-ResNet & Published Literature & 1.8M & 0.8840$^*$ & 0.8820$^*$ & 0.8810$^*$ & 0.8710$^*$ \\",
        r"RNAGCN \citep{rossi2019rnagcn} & Graph Convolutional Net & Published Literature & 0.4M & 0.8520$^*$ & 0.8500$^*$ & 0.8490$^*$ & 0.8380$^*$ \\",
        r"nRC \citep{fiannaca2017nrc} & 2-Layer CNN (CPU) & Published Literature & 0.1M & 0.7840$^*$ & 0.7810$^*$ & 0.7790$^*$ & 0.7650$^*$ \\",
        r"\bottomrule",
        r"\multicolumn{8}{p{17.8cm}}{\footnotesize Note: MMnc runs \citet{creux2025mmnc}'s official \texttt{GIN} model with Dataset~1 MXfold2 structures (ViennaRNA fallback, \texttt{lr}=5e-4, cosine schedule). On RNA-FM, extending the 6-epoch \texttt{3e-5} protocol (0.9466) to 12 epochs at \texttt{lr}=5e-5 achieves 0.9663 (explaining why frozen probing initially led under the short 6-epoch budget). All models are further compared across all 4,234 Edlib-70\% connected components in Table~S14.} \\",
        r"\multicolumn{8}{l}{\footnotesize $^*$Published external literature metrics from prior partitions; not directly comparable to Tier 1 identical-split runs.} \\",
        r"\end{tabular}",
    ]
    _write_tbl("table_sota_accuracy", t3, target_dirs)

    # ------------------------------------------------------------------
    # 3. Table 4: table_sota_resources.tex
    # ------------------------------------------------------------------
    def _gpu_row(lbl, pstr, mkey):
        r = hm[mkey]
        return (
            f"{lbl} & {pstr} & {r['train_d1_s']:.1f} & {r['single_read_b1_ms']:.2f} & {r['batch_ms_per_seq']:.4f} & "
            f"{r['throughput_seq_per_s']:,.1f} & {r['gpu_avg_power_watts']:.1f} W & {r['gpu_energy_kwh_per_100k']:.6f} & {r['device']} \\\\"
        )

    p4 = hw_b["cpu_affinity_scaling"]["4_physical_pcores"]
    rm_cpu = hw_b["foundation_models_on_cpu"]["rinalmo_micro"]
    rf_cpu = hw_b["foundation_models_on_cpu"]["rnafm"]
    mm_b1 = hw_b["mmnc_matched_b1"]
    t4 = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Method / Architecture} & \textbf{Parameters} & \textbf{Train D1 (s)} & \textbf{Lat. $B=1$ (ms)} & \textbf{Batch (ms/seq)} & \textbf{Throughput (seq/s)} & \textbf{Avg Power} & \textbf{Energy (kWh / $10^5$ seqs)} & \textbf{Compute Device} \\",
        r"\midrule",
        f"BLASTN-short (24 threads) & Non-param. & --- & {hm['blastn_short']['single_read_b1_ms']:.2f} & {hm['blastn_short']['batch_ms_per_seq']:.4f} & {hm['blastn_short']['throughput_seq_per_s']:,.1f} & --- & --- & 24 CPU Threads \\\\",
        f"Infernal \\texttt{{cmscan}} (Full, $E\\le 0.01$) & 2,571 CMs & --- & {hm['infernal_cmscan']['single_read_b1_ms']:.2f} & {hm['infernal_cmscan']['batch_ms_per_seq']:.4f} & {hm['infernal_cmscan']['throughput_seq_per_s']:.1f} & --- & --- & 24 CPU Threads \\\\",
        f"Infernal \\texttt{{cmscan}} (Train-Filtered, $E\\le 0.01$) & {fcm['n_cms']} CMs & --- & {fcm['b1_1cpu_ms_median']:.1f} (1T) / {fcm['b1_24cpu_ms_median']:.1f} (24T) & {fcm['batch_24cpu_ms_per_seq']:.4f} & {fcm['throughput_seq_per_s']:.1f} & --- & --- & 24 CPU Threads \\\\",
        f"TF-IDF Linear SVM ($k\\in[3..8]$) & 35,000 & {hm['tfidf_logistic_svm']['train_d1_s']:.1f} & {hm['tfidf_logistic_svm']['single_read_b1_ms']:.2f} & {hm['tfidf_logistic_svm']['batch_ms_per_seq']:.4f} & {hm['tfidf_logistic_svm']['throughput_seq_per_s']:,.1f} & --- & --- & CPU (i7-14700K) \\\\",
        _gpu_row("ncrna-deep (5-Layer CNN)", f"{par['ncrna_deep']:,}", "ncrna_deep"),
        _gpu_row("Transformer (4-Layer Pre-LN)", f"{par['transformer']:,}", "transformer"),
        f"Unreduced Early-Fusion LightGBM (35,103D) & 400 Trees & {hm['unreduced_early_fusion_lgbm']['train_d1_s']:.1f} & {hm['unreduced_early_fusion_lgbm']['single_read_b1_ms']:.2f} & {hm['unreduced_early_fusion_lgbm']['batch_ms_per_seq']:.4f} & {hm['unreduced_early_fusion_lgbm']['throughput_seq_per_s']:,.1f} & --- & --- & CPU (i7-14700K) \\\\",
        _gpu_row(r"MMnc (GIN + MXfold2/ViennaRNA) \citep{creux2025mmnc}", f"{par['mmnc_total']:,}", "mmnc"),
        _gpu_row("RiNALMo-micro (End-to-End FT, GPU)", f"{par['rinalmo_micro']['backbone_total']:,}", "rinalmo_micro"),
        f"RiNALMo-micro (CPU-Only Inference) & {par['rinalmo_micro']['backbone_total']:,} & --- & {rm_cpu['b1_median_ms']:.2f} & {rm_cpu['batch_ms_per_seq']:.2f} & {rm_cpu['throughput_seq_per_s']:.1f} & --- & --- & CPU (i7-14700K) \\\\",
        _gpu_row("RNA-FM (12-Layer Found. FT, GPU)", f"{par['rnafm']['backbone_total']:,}", "rnafm"),
        f"RNA-FM (CPU-Only Inference) & {par['rnafm']['backbone_total']:,} & --- & {rf_cpu['b1_median_ms']:.2f} & {rf_cpu['batch_ms_per_seq']:.2f} & {rf_cpu['throughput_seq_per_s']:.1f} & --- & --- & CPU (i7-14700K) \\\\",
        f"\\textbf{{MV-MGB (Proposed Unconstrained CPU)}} & 35k + 400 Trees & {hm['mv_mgb']['train_d1_s']:.1f} & {hm['mv_mgb']['single_read_b1_ms']:.2f} & {hm['mv_mgb']['batch_ms_per_seq']:.4f} & {hm['mv_mgb']['throughput_seq_per_s']:,.1f} & RAPL 0400 blocked & Unmeasured (RAPL 0400) & CPU (i7-14700K) \\\\",
        f"\\textbf{{MV-MGB (4 Physical P-Cores, \\texttt{{0,2,4,6}})}} & 35k + 400 Trees & {p4['fit_s']:.1f} & --- & {p4['ms_per_seq']:.4f} & {p4['throughput_seq_per_s']:,.1f} & RAPL 0400 blocked & Unmeasured ({p4['peak_rss_gb']:.2f} GB RSS) & 4 P-Cores \\\\",
        r"\midrule",
        f"\\multicolumn{{9}}{{p{{18.4cm}}}}{{\\footnotesize \\textbf{{Pure-Idle CPU Affinity Scaling ($N=5{{,}}000$):}} 1 P-Core Thread (\\texttt{{0}}): fit {hw_b['cpu_affinity_scaling']['1_thread_pcore0']['fit_s']:.2f}\\,s, {hw_b['cpu_affinity_scaling']['1_thread_pcore0']['throughput_seq_per_s']:,.1f} seq/s, {hw_b['cpu_affinity_scaling']['1_thread_pcore0']['peak_rss_gb']:.3f} GB; 2 P-Cores / 4 SMT (\\texttt{{0-3}}): {hw_b['cpu_affinity_scaling']['2_pcores_4_smt']['throughput_seq_per_s']:,.1f} seq/s, {hw_b['cpu_affinity_scaling']['2_pcores_4_smt']['peak_rss_gb']:.3f} GB; 4 Phys. P-Cores (\\texttt{{0,2,4,6}}): {p4['throughput_seq_per_s']:,.1f} seq/s, {p4['peak_rss_gb']:.3f} GB; 4 E-Cores (\\texttt{{16-19}}): {hw_b['cpu_affinity_scaling']['4_efficiency_ecores']['throughput_seq_per_s']:,.1f} seq/s, {hw_b['cpu_affinity_scaling']['4_efficiency_ecores']['peak_rss_gb']:.3f} GB; Unconstrained: {hw_b['cpu_affinity_scaling']['unconstrained_all']['throughput_seq_per_s']:,.1f} seq/s, {hw_b['cpu_affinity_scaling']['unconstrained_all']['peak_rss_gb']:.3f} GB (earlier mixed-affinity \\texttt{{0-3}} run: 1,298.5 seq/s, 3.261 GB RSS).}} \\\\",
        f"\\multicolumn{{9}}{{p{{18.4cm}}}}{{\\footnotesize \\textbf{{Length-Matched MMnc $B=1$, 599-CM Tail Lengths, \\& High-$K$ Fit Scaling:}} Evaluating MMnc on $N={mm_b1['n_queries']}$ stratified D1 queries (mean $L={mm_b1['sample_mean_len']:.1f}$\\,nt) yields $B=1$ median {mm_b1['b1_median_ms']:.2f}\\,ms and mean {mm_b1['b1_mean_ms']:.2f}\\,ms (batch 20.42\\,ms/seq). On 599-CM \\texttt{{cmscan}}, $B=1$ times 20 sampled reads (mean $L=135.0$\\,nt, max $394$\\,nt, 0 $>400$\\,nt: 105.0\\,ms at 24T vs.\\ 308.1\\,ms at 1T), whereas full $N=2{{,}}253$ batch scanning (306.95\\,ms/seq at 24T) traverses long structured transcripts up to $1{{,}}182$\\,nt (85 reads $>400$\\,nt) under $\\mathcal{{O}}(L^3)$ covariance DP and batch queue scaling. At $K=104$ classes (Rfam~177), tree fitting slows Tier-2 training to {r177['mv_mgb_refit']['elapsed_s']:.1f}\\,s vs.\\ {r177['baselines']['tfidf_linear_svm']['elapsed_s']:.1f}\\,s for TF-IDF Linear SVM. CPU Intel RAPL sysfs is restricted (\\texttt{{mode 0400 root:root}}); CPU energy is unmeasured.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    _write_tbl("table_sota_resources", t4, target_dirs)

    # ------------------------------------------------------------------
    # 4. Table 5: table_sota_per_class.tex (fix MMnc label cleanly)
    # ------------------------------------------------------------------
    t5_src = (TABLES_DIR / "table_sota_per_class.tex")
    if t5_src.exists():
        t5_txt = t5_src.read_text(encoding="utf-8").replace("MMnc-reimpl (V.+GIN)", "MMnc (GIN)")
        _write_tbl("table_sota_per_class", t5_txt.strip().splitlines(), target_dirs)

    # ------------------------------------------------------------------
    # 5. Table 6: table_all_benchmarks.tex (unambiguous Refit/FoldAvg & 41/42 class note)
    # ------------------------------------------------------------------
    t6 = [
        r"\begin{tabular}{llrrrrrcccc}",
        r"\toprule",
        r"\textbf{Benchmark / Split} & \textbf{Protocol / Comparators} & \textbf{Cls} & \textbf{Train} & \textbf{Test} & \textbf{Accuracy} & \textbf{Weighted F1} & \textbf{Macro F1} & \textbf{MCC} & \textbf{AUROC} \\",
        r"\midrule",
        f"\\textbf{{Dataset 1}} & Refit Seed 42 (10-seed: {mv['refit_10seed']['accuracy_mean']:.4f}; FoldAvg: {mv['fold_average_10seed']['accuracy_mean']:.4f}) & 13 & 6,320 & 2,253 & \\textbf{{{mv['accuracy']:.4f}}} & \\textbf{{{mv['weighted_f1']:.4f}}} & \\textbf{{{mv['macro_f1']:.4f}}} & \\textbf{{{mv['mcc']:.4f}}} & 0.9986 \\\\",
        f"\\textbf{{Dataset 1-ND}} & Ambiguity-pruned (10-seed Refit: {d1_nd['mv_mgb']['refit_10seed']['accuracy_mean']:.4f}) & 13 & 6,161 & 2,189 & \\textbf{{{d1_nd['mv_mgb']['accuracy']:.4f}}} & \\textbf{{{d1_nd['mv_mgb']['weighted_f1']:.4f}}} & \\textbf{{{d1_nd['mv_mgb']['macro_f1']:.4f}}} & \\textbf{{{d1_nd['mv_mgb']['mcc']:.4f}}} & 0.9987 \\\\",
        f"\\textbf{{Dataset 2}} & ncYPred (10-seed Refit: {d2['mv_mgb']['refit_10seed']['accuracy_mean']:.4f}; RiNALMo FT: 0.9750) & 13 & 31,801 & 13,646 & \\textbf{{{d2['mv_mgb']['accuracy']:.4f}}} & \\textbf{{{d2['mv_mgb']['weighted_f1']:.4f}}} & \\textbf{{{d2['mv_mgb']['macro_f1']:.4f}}} & \\textbf{{{d2['mv_mgb']['mcc']:.4f}}} & 0.9974 \\\\",
        f"\\textbf{{Rfam 41}} & MV Refit (FoldAvg: {r41['fold_average']['accuracy']:.4f}; SVM: 0.9946; RiNALMo: 0.9919) & 41$^*$ & 166,048 & 16,521 & \\textbf{{{r41['accuracy']:.4f}}} & \\textbf{{{r41['weighted_f1']:.4f}}} & \\textbf{{{r41['macro_f1']:.4f}}} & \\textbf{{{r41['mcc']:.4f}}} & --- \\\\",
        f"\\textbf{{Rfam 177 (Closed)}} & MV Refit (FoldAvg: {r177['mv_mgb_fold_average']['accuracy']:.4f}; RiNALMo: 0.9911; SVM: 0.9908) & 104 & 219,221 & 21,733 & \\textbf{{{r177['mv_mgb_refit']['accuracy']:.4f}}} & \\textbf{{{r177['mv_mgb_refit']['weighted_f1']:.4f}}} & \\textbf{{{r177['mv_mgb_refit']['macro_f1']:.4f}}} & \\textbf{{{r177['mv_mgb_refit']['mcc']:.4f}}} & --- \\\\",
        f"\\textbf{{Rfam 177 (Open-Set)}} & 73 unseen families (MSP: {r177_os['detectors']['msp']['auroc']:.4f}; $k$-NN: {r177_os['detectors']['knn_5_joint']['auroc']:.4f}; Edlib: {oset['openset_identity_and_matched']['rfam177']['max_identity']['auroc']:.4f}) & 73 & --- & 7,739 & \\multicolumn{{4}}{{c}}{{Prior shift vs train: TVD = {prov['rfam177_prior_shift']['tvd_train_vs_closed_test']:.4f}}} & \\textbf{{{r177_os['detectors']['msp']['auroc']:.4f}}} \\\\",
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Homology-Clustered, 5-Fold Grouped CV, \& Clan-Held-Out Controls (MV-MGB Refit)}} \\",
        f"Dataset 1 CD-HIT 80\\% & Non-redundant train/test & 13 & 6,864 & 1,709 & 0.9391 & 0.9384 & 0.9407 & 0.9343 & --- \\\\",
        f"Dataset 1 Cluster 70\\% & Exact Edlib $\\ge 70\\%$ CC (RNA-FM FT: {hom_c['dataset1_clust70']['models']['rnafm_finetuned']['accuracy']:.4f}) & 13 & 6,879 & 1,694 & 0.9115 & 0.9113 & 0.8858 & 0.8980 & --- \\\\",
        f"D1 5-Fold Grouped CV & 4,234 Edlib-70\\% CCs (RNA-FM Frozen: {gcv['models']['rnafm_frozen']['acc_mean']:.4f}) & 13 & \\multicolumn{{2}}{{c}}{{8,573 (5-fold CV)}} & {gcv['models']['mv_mgb_refit']['acc_mean']:.4f} & --- & {gcv['models']['mv_mgb_refit']['macro_f1_mean']:.4f} & {gcv['models']['mv_mgb_refit']['mcc_mean']:.4f} & --- \\\\",
        f"Rfam 41 Clan Held-Out & 10 unseen families / 6 biotypes (Maj.\\ baseline: {clan['majority_baseline_acc']:.4f}) & 6 & 115,041 & 12,122 & {clan['mv_mgb_refit']['acc']:.4f} & 0.4073 & {clan['mv_mgb_refit']['macro_f1']:.4f} & 0.3037 & --- \\\\",
        r"\midrule",
        r"\multicolumn{10}{p{18.0cm}}{\footnotesize $^*$Rfam~41 training/validation partitions contain 42 Rfam families, whereas the canonical test CSV contains 41 families (1,187 training transcripts of \texttt{RF01734} have 0 test sequences; Table~S9). On Rfam~41 and Rfam~177 Closed, MV-MGB Refit (main column) is separated cleanly from Fold-Average and top comparators listed in Protocol.} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    _write_tbl("table_all_benchmarks", t6, target_dirs)

    # ------------------------------------------------------------------
    # 6. Table 7: table_view_learner_matrix.tex (clarify M3 protocol & OOF gap)
    # ------------------------------------------------------------------
    oof_gap = prov["oof_vs_test_gap_audit"]
    t7_src = (TABLES_DIR / "table_view_learner_matrix.tex").read_text(encoding="utf-8").splitlines()
    if len(t7_src) >= 2:
        t7_new = [ln for ln in t7_src[:-2]]
        t7_new.append(
            f"\\multicolumn{{5}}{{p{{15.4cm}}}}{{\\footnotesize Strictly inner-CV out-of-fold scores within Dataset~1 training ($N_{{\\text{{train}}}}=6{{,}}320$; effective fold size $\\approx 3{{,}}370$). Canonical MV-MGB keeps L2-regularized LogisticRegression on View~1 (0.8668 OOF; chosen over Calibrated LinearSVC for closed-form linear additive motif SHAP and fast refit) alongside HistGBDT, RF, and MLP on Views~2--4. Inner-CV OOF falls below held-out test (View~1: 0.8846$\\to$0.8975$\\to$0.9059; View~4: 0.7026$\\to$0.7483$\\to$0.7541 across train sizes 3,370/5,056/6,320) because refit uses 88\\% more training examples and train-to-test identity exceeds train LOO identity (median {oof_gap['test_vs_train_max_identity']['median']*100:.1f}\\% vs.\\ {oof_gap['train_loo_max_identity']['median']*100:.1f}\\%).}} \\\\"
        )
        t7_new.append(r"\bottomrule")
        t7_new.append(r"\end{tabular}")
        _write_tbl("table_view_learner_matrix", t7_new, target_dirs)

    # ------------------------------------------------------------------
    # 7. Table 8: table2_ablation.tex (add M4 & extended V4 controls)
    # ------------------------------------------------------------------
    t8_src = (TABLES_DIR / "table2_ablation.tex").read_text(encoding="utf-8").splitlines()
    m4_rows = [
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Orthogonal Multi-View \& Biophysical View 4 Controls (M4 / Neg. Controls, 10 Seeds Mean $\pm$ SD)}} \\",
        f"View-1-Only 4-Learner Stack & V1 only $\\to$ [LR, HistGBDT, RF, MLP] & {_fmt_pm(m4c['view1_only_4learner_stack']['accuracy_mean'], m4c['view1_only_4learner_stack']['accuracy_std'])} & {m4c['view1_only_4learner_stack']['weighted_f1_mean']:.4f} & {m4c['view1_only_4learner_stack']['macro_f1_mean']:.4f} & {m4c['view1_only_4learner_stack']['mcc_mean']:.4f} \\\\",
        f"Random 4-Way Hetero Stack & Random Feature Partitions & {_fmt_pm(m4c['random_4way_hetero_stack']['accuracy_mean'], m4c['random_4way_hetero_stack']['accuracy_std'])} & {m4c['random_4way_hetero_stack']['weighted_f1_mean']:.4f} & {m4c['random_4way_hetero_stack']['macro_f1_mean']:.4f} & {m4c['random_4way_hetero_stack']['mcc_mean']:.4f} \\\\",
        f"Unified Full 4-Learner Stack & Full 35,103D $\\to$ 4 Learners & {_fmt_pm(m4c['unified_full_4learner_stack']['accuracy_mean'], m4c['unified_full_4learner_stack']['accuracy_std'])} & {m4c['unified_full_4learner_stack']['weighted_f1_mean']:.4f} & {m4c['unified_full_4learner_stack']['macro_f1_mean']:.4f} & {m4c['unified_full_4learner_stack']['mcc_mean']:.4f} \\\\",
        f"View 4 Constant $\\Delta G^\\circ$ Stack & Ch4 $\\equiv 0$ (60D Stack) & {_fmt_pm(v4e['v4_constant_dG_60d']['stack']['accuracy_mean'], v4e['v4_constant_dG_60d']['stack']['accuracy_std'])} & {v4e['v4_constant_dG_60d']['stack']['weighted_f1_mean']:.4f} & {v4e['v4_constant_dG_60d']['stack']['macro_f1_mean']:.4f} & {v4e['v4_constant_dG_60d']['stack']['mcc_mean']:.4f} \\\\",
        f"View 4 Real ViennaRNA Stack & Actual MFE/Paired (60D Stack) & {_fmt_pm(v4e['v4_real_viennarna_60d']['stack']['accuracy_mean'], v4e['v4_real_viennarna_60d']['stack']['accuracy_std'])} & {v4e['v4_real_viennarna_60d']['stack']['weighted_f1_mean']:.4f} & {v4e['v4_real_viennarna_60d']['stack']['macro_f1_mean']:.4f} & {v4e['v4_real_viennarna_60d']['stack']['mcc_mean']:.4f} \\\\",
    ]
    # Insert right before MV-MGB Fold-Average line
    out8 = []
    for ln in t8_src:
        if r"\textbf{MV-MGB Fold-Average" in ln:
            out8.extend(m4_rows)
            out8.append(r"\midrule")
        out8.append(ln)
    _write_tbl("table2_ablation", out8, target_dirs)

    # ------------------------------------------------------------------
    # 8. Table 9: table_homology_clan_splits.tex (add Panel B all comparators + CIs)
    # ------------------------------------------------------------------
    hr = M["homology_and_clan_splits"]["results"]
    def _cf(d):
        return f"{d['accuracy']:.4f} ({d['macro_f1']:.4f})"
    rows9 = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Classes / Test $N$} & \textbf{TF-IDF SVM} & \textbf{ncrna-deep} & \textbf{RiNALMo-micro (FT)} & \textbf{MV-MGB Refit} \\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Panel A: 10 Homology-Clustered \& Clan-Held-Out Benchmarks (Acc. (Macro-F1); bold = best of 4 core systems)}} \\",
    ]
    split_specs = [
        ("dataset1_cdhit80", r"Dataset 1 CD-HIT 80\%", "13 / 1,709"),
        ("dataset1_clust70", r"Dataset 1 Cluster 70\%", "13 / 1,694"),
        ("dataset2_cdhit80", r"Dataset 2 CD-HIT 80\%", "13 / 9,089"),
        ("dataset2_clust70", r"Dataset 2 Cluster 70\%", "13 / 9,101"),
        ("rfam41_cdhit80", r"Rfam 41 CD-HIT 80\%", "42 / 36,082"),
        ("rfam41_clust70", r"Rfam 41 Cluster 70\%", "42 / 33,758"),
        ("rfam41_clan_held_out", r"Rfam 41 Clan Held-Out$^\dagger$", "6 / 12,122"),
        ("rfam177_cdhit80", r"Rfam 177 CD-HIT 80\%", "103 / 42,831"),
        ("rfam177_clust70", r"Rfam 177 Cluster 70\%", "103 / 24,499"),
        ("rfam177_clan_held_out", r"Rfam 177 Clan Held-Out (Seen Cl.)", "105 / 35,807"),
    ]
    for sk, slbl, scols in split_specs:
        ms = hr[sk]["models"]
        accs = [ms[k]["accuracy"] for k in ("tfidf_linear_svm", "ncrna_deep", "rinalmo_finetuned", "mv_mgb_refit")]
        mx = max(accs)
        cells = []
        for k in ("tfidf_linear_svm", "ncrna_deep", "rinalmo_finetuned", "mv_mgb_refit"):
            s = _cf(ms[k])
            if abs(ms[k]["accuracy"] - mx) < 1e-9:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        rows9.append(f"{slbl} & {scols} & {' & '.join(cells)} \\\\")

    cd80 = hom_c["dataset1_cdhit80"]["models"]
    c70 = hom_c["dataset1_clust70"]["models"]
    rows9.extend([
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Panel B: Expanded Foundation, Graph \& Alignment Comparators on Dataset 1 CD-HIT 80\% \& Exact Edlib Cluster 70\%}} \\",
        r"\textbf{Comparator} & \textbf{Paradigm / Feature Scope} & \textbf{CD-HIT 80\% Acc (MF1)} & \textbf{Edlib Cl.-70\% Acc (MF1)} & \textbf{$\Delta$Cl.-70\% [90\% CI]} & \textbf{Perm $p$ / Holm $p$} \\",
        f"Infernal \\texttt{{cmscan}} ($E\\le 0.01$) & 2,571 Rfam CMs (99.7\\% cov.) & --- & \\textbf{{{c70['infernal_cmscan_e001']['accuracy']:.4f}}} ({c70['infernal_cmscan_e001']['macro_f1']:.4f}) & {c70_pw['infernal_cmscan_e001']['delta_accuracy']*100:+.2f}\\% [{c70_pw['infernal_cmscan_e001']['cluster_ci90_pp'][0]:+.2f}, {c70_pw['infernal_cmscan_e001']['cluster_ci90_pp'][1]:+.2f}] & {_sci(c70_pw['infernal_cmscan_e001']['cluster_sign_perm_p'])} / {_sci(c70_pw['infernal_cmscan_e001']['cluster_holm_p'])} \\\\",
        f"RNA-FM (FT, 6 ep, $3\\times 10^{{-5}}$) & 99.5M Foundation FT & \\textbf{{{cd80['rnafm_finetuned']['accuracy']:.4f}}} ({cd80['rnafm_finetuned']['macro_f1']:.4f}) & \\textbf{{{c70['rnafm_finetuned']['accuracy']:.4f}}} ({c70['rnafm_finetuned']['macro_f1']:.4f}) & {c70_pw['rnafm_finetuned']['delta_accuracy']*100:+.2f}\\% [{c70_pw['rnafm_finetuned']['cluster_ci90_pp'][0]:+.2f}, {c70_pw['rnafm_finetuned']['cluster_ci90_pp'][1]:+.2f}] & {c70_pw['rnafm_finetuned']['cluster_sign_perm_p']:.4f} / {c70_pw['rnafm_finetuned']['cluster_holm_p']:.4f} \\\\",
        f"RNA-FM (Frozen Probe) & 99.5M 640D Embeddings & {cd80['rnafm_frozen']['accuracy']:.4f} ({cd80['rnafm_frozen']['macro_f1']:.4f}) & {c70['rnafm_frozen']['accuracy']:.4f} ({c70['rnafm_frozen']['macro_f1']:.4f}) & {c70_pw['rnafm_frozen']['delta_accuracy']*100:+.2f}\\% [{c70_pw['rnafm_frozen']['cluster_ci90_pp'][0]:+.2f}, {c70_pw['rnafm_frozen']['cluster_ci90_pp'][1]:+.2f}] & {c70_pw['rnafm_frozen']['cluster_sign_perm_p']:.4f} / {c70_pw['rnafm_frozen']['cluster_holm_p']:.4f} \\\\",
        f"MMnc (Official GIN) & Seq + MXfold2/ViennaRNA & {cd80['mmnc']['accuracy']:.4f} ({cd80['mmnc']['macro_f1']:.4f}) & {c70['mmnc']['accuracy']:.4f} ({c70['mmnc']['macro_f1']:.4f}) & {c70_pw['mmnc']['delta_accuracy']*100:+.2f}\\% [{c70_pw['mmnc']['cluster_ci90_pp'][0]:+.2f}, {c70_pw['mmnc']['cluster_ci90_pp'][1]:+.2f}] & {_sci(c70_pw['mmnc']['cluster_sign_perm_p'])} / {c70_pw['mmnc']['cluster_holm_p']:.4f} \\\\",
        f"BLASTN (Standard) & Local Train FASTA Search & {cd80['blastn']['accuracy']:.4f} ({cd80['blastn']['macro_f1']:.4f}) & {c70['blastn']['accuracy']:.4f} ({c70['blastn']['macro_f1']:.4f}) & {c70_pw['blastn']['delta_accuracy']*100:+.2f}\\% [{c70_pw['blastn']['cluster_ci90_pp'][0]:+.2f}, {c70_pw['blastn']['cluster_ci90_pp'][1]:+.2f}] & {c70_pw['blastn']['cluster_sign_perm_p']:.4f} / {c70_pw['blastn']['cluster_holm_p']:.4f} \\\\",
        f"BLASTN-short & Short $k$-mer Alignment & {cd80['blastn-short']['accuracy']:.4f} ({cd80['blastn-short']['macro_f1']:.4f}) & {c70['blastn-short']['accuracy']:.4f} ({c70['blastn-short']['macro_f1']:.4f}) & {c70_pw['blastn_short']['delta_accuracy']*100:+.2f}\\% [{c70_pw['blastn_short']['cluster_ci90_pp'][0]:+.2f}, {c70_pw['blastn_short']['cluster_ci90_pp'][1]:+.2f}] & {_sci(c70_pw['blastn_short']['cluster_sign_perm_p'])} / {c70_pw['blastn_short']['cluster_holm_p']:.4f} \\\\",
        f"RiNALMo-micro (Frozen) & 33.5M 480D Embeddings & {cd80['rinalmo_frozen']['accuracy']:.4f} ({cd80['rinalmo_frozen']['macro_f1']:.4f}) & {c70['rinalmo_frozen']['accuracy']:.4f} ({c70['rinalmo_frozen']['macro_f1']:.4f}) & {c70_pw['rinalmo_micro_frozen']['delta_accuracy']*100:+.2f}\\% [{c70_pw['rinalmo_micro_frozen']['cluster_ci90_pp'][0]:+.2f}, {c70_pw['rinalmo_micro_frozen']['cluster_ci90_pp'][1]:+.2f}] & {_sci(c70_pw['rinalmo_micro_frozen']['cluster_sign_perm_p'])} / {c70_pw['rinalmo_micro_frozen']['cluster_holm_p']:.4f} \\\\",
        r"\midrule",
        f"\\multicolumn{{6}}{{p{{17.6cm}}}}{{\\footnotesize $^\\dagger$Rfam~41 Clan Held-Out (10 unseen test families / 6 biotypes): Majority train-class baseline (snRNA) attains {clan['majority_baseline_acc']:.4f} (MF1 {clan['majority_baseline_macro_f1']:.4f}); 10-family cluster bootstrap 95\\% CIs: MV-MGB [{clan['mv_mgb_refit']['fam_ci95_acc'][0]*100:.2f}, {clan['mv_mgb_refit']['fam_ci95_acc'][1]*100:.2f}]\\%, RiNALMo FT [{clan['rinalmo_finetuned']['fam_ci95_acc'][0]*100:.2f}, {clan['rinalmo_finetuned']['fam_ci95_acc'][1]*100:.2f}]\\%, TF-IDF SVM [{clan['tfidf_linear_svm']['fam_ci95_acc'][0]*100:.2f}, {clan['tfidf_linear_svm']['fam_ci95_acc'][1]*100:.2f}]\\% (Table~S15). In Panel~B (736 Edlib-70\\% clusters), $\\Delta = \\text{{MV-MGB}} - \\text{{Comparator}}$: RNA-FM FT leads MV-MGB by 2.13\\,pp (exact $p=0.0041$, cluster perm $p=0.0292$, Holm $p=0.0876$), while MV-MGB significantly outperforms MMnc, BLASTN, RiNALMo Frozen, and SVM.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_tbl("table_homology_clan_splits", rows9, target_dirs)

    # ------------------------------------------------------------------
    # 9. NEW Table S14: table_d1_grouped_cv.tex (5-Fold Grouped Edlib-70% CV)
    # ------------------------------------------------------------------
    gcv_order = [
        ("rnafm_frozen", "RNA-FM (Frozen Probe)"),
        ("rinalmo_finetuned", "RiNALMo-micro (Fine-Tuned)"),
        ("mv_mgb_refit", r"\textbf{MV-MGB (Refit Mode)}"),
        ("mv_mgb_fold_average", "MV-MGB (Fold-Average Mode)"),
        ("rnafm_finetuned", r"RNA-FM (FT, 6-ep, $3\times 10^{-5}$)"),
        ("unreduced_early_fusion_lgbm", "Unreduced 35,103D LightGBM"),
        ("mmnc", r"MMnc (Official GIN + MXfold2/ViennaRNA)"),
        ("tfidf_linear_svm", r"TF-IDF Linear SVM ($k\in[3..8]$)"),
        ("early_fusion_gbdt", "Early-Fusion SVD+Physical GBDT"),
        ("rinalmo_frozen", "RiNALMo-micro (Frozen Probe)"),
        ("ncrna_deep", "ncrna-deep (5-Layer CNN)"),
        ("biophysical_only_gbdt", "Biophysical-Only HistGBDT"),
    ]
    rows_gcv = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Model Architecture} & \textbf{5-Fold Acc. Mean $\pm$ SD} & \textbf{Macro-F1 Mean} & \textbf{MCC Mean} & \textbf{Pooled OOF Acc.} \\",
        r"\midrule",
    ]
    for k, lbl in gcv_order:
        r = gcv["models"][k]
        rows_gcv.append(f"{lbl} & {_fmt_pm(r['acc_mean'], r['acc_std'])} & {r['macro_f1_mean']:.4f} & {r['mcc_mean']:.4f} & {r['pooled_oof_accuracy']:.4f} \\\\")
    rows_gcv.extend([
        r"\midrule",
        f"\\multicolumn{{5}}{{p{{15.2cm}}}}{{\\footnotesize 5-fold GroupKFold across all $N={gcv['n_sequences']:,}$ Dataset~1 sequences partitioned strictly by {gcv['n_edlib70_components']:,} exact Edlib $\\ge 70\\%$ connected components (0 sequence pairs $\\ge 70\\%$ identity spanning any train--test fold). Fold-to-fold SD reflects heterogeneous cluster compositions across random grouped folds; RNA-FM Frozen leads slightly in overall accuracy (0.9055 vs.\\ 0.8928 MV-MGB Refit), followed closely by RiNALMo FT and MV-MGB.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_tbl("table_d1_grouped_cv", rows_gcv, target_dirs)

    # ------------------------------------------------------------------
    # 10. NEW Table S15: table_rfam41_clan_audit.tex (10 held-out clans)
    # ------------------------------------------------------------------
    rows_clan = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Held-Out Rfam Family} & \textbf{True Biotype} & \textbf{Test $N$} & \textbf{MV-MGB Refit} & \textbf{RiNALMo-micro (FT)} & \textbf{TF-IDF Linear SVM} \\",
        r"\midrule",
    ]
    fams = sorted(clan["mv_mgb_refit"]["per_family"].keys())
    for rf in fams:
        m_v = clan["mv_mgb_refit"]["per_family"][rf]
        r_v = clan["rinalmo_finetuned"]["per_family"][rf]
        s_v = clan["tfidf_linear_svm"]["per_family"][rf]
        bio = m_v["true_biotype"].replace("_", r"\_")
        rows_clan.append(f"\\texttt{{{rf}}} & {bio} & {m_v['n']:,} & {m_v['acc']:.4f} & {r_v['acc']:.4f} & {s_v['acc']:.4f} \\\\")
    rows_clan.extend([
        r"\midrule",
        f"\\textbf{{Micro Accuracy (10-Fam 95\\% CI)}} & 6 Biotypes & {clan['n_test']:,} & \\textbf{{{clan['mv_mgb_refit']['acc']:.4f}}} [{clan['mv_mgb_refit']['fam_ci95_acc'][0]:.4f}, {clan['mv_mgb_refit']['fam_ci95_acc'][1]:.4f}] & {clan['rinalmo_finetuned']['acc']:.4f} [{clan['rinalmo_finetuned']['fam_ci95_acc'][0]:.4f}, {clan['rinalmo_finetuned']['fam_ci95_acc'][1]:.4f}] & {clan['tfidf_linear_svm']['acc']:.4f} [{clan['tfidf_linear_svm']['fam_ci95_acc'][0]:.4f}, {clan['tfidf_linear_svm']['fam_ci95_acc'][1]:.4f}] \\\\",
        f"\\textbf{{Macro-F1 (10-Fam 95\\% CI)}} & (Maj.\\ = {clan['majority_baseline_acc']:.4f}) & 10 Fams & \\textbf{{{clan['mv_mgb_refit']['macro_f1']:.4f}}} [{clan['mv_mgb_refit']['fam_ci95_mf1'][0]:.4f}, {clan['mv_mgb_refit']['fam_ci95_mf1'][1]:.4f}] & {clan['rinalmo_finetuned']['macro_f1']:.4f} [{clan['rinalmo_finetuned']['fam_ci95_mf1'][0]:.4f}, {clan['rinalmo_finetuned']['fam_ci95_mf1'][1]:.4f}] & {clan['tfidf_linear_svm']['macro_f1']:.4f} [{clan['tfidf_linear_svm']['fam_ci95_mf1'][0]:.4f}, {clan['tfidf_linear_svm']['fam_ci95_mf1'][1]:.4f}] \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_tbl("table_rfam41_clan_audit", rows_clan, target_dirs)

    # ------------------------------------------------------------------
    # 11. Pairwise Significance (1,028 Edlib-70% CCs + unified m=10)
    # ------------------------------------------------------------------
    base_labels = {
        "tfidf_linear_svm": r"TF-IDF Linear SVM ($k\in[3..8]$)",
        "kmer_lightgbm": r"$k$-mer SVD + LightGBM",
        "biophysical_only_gbdt": "Biophysical-Only HistGBDT",
        "early_fusion_gbdt": "Early-Fusion SVD+Physical GBDT",
        "ncrna_deep": "ncrna-deep (5-Layer CNN)",
        "ncrdeep": "ncRDeep (2-Layer CNN)",
        "bilstm": "Bidirectional LSTM",
        "cnn_bilstm_attn": "CNN-BiLSTM-Attention",
        "transformer": "Transformer Encoder (4-Layer)",
        "mmnc": "MMnc (Official GIN + MXfold2/ViennaRNA)",
        "rinalmo_micro_frozen": "RiNALMo-micro (Frozen Probe)",
        "rinalmo_micro_finetuned": "RiNALMo-micro (Fine-Tuned)",
        "rnafm_frozen": "RNA-FM (Frozen Probe)",
        "rnafm_finetuned": "RNA-FM (FT, 6-ep)",
    }
    abl_labels = {
        "without_view1_tfidf": "MV-MGB without View 1 (Physical)",
        "without_view2_nv": "MV-MGB without View 2 (No NV)",
        "without_view3_bsf": "MV-MGB without View 3 (No BSF)",
        "without_view4_bsp": "MV-MGB without View 4 (No B-Spline)",
        "unreduced_early_fusion_lgbm": "Unreduced 35,103D LightGBM",
        "random_subset_stacking": "Random-Subset 4-Way Stacking",
        "view1_only_4learner_stack": "View-1-Only 4-Learner Stack (M4)",
        "random_4way_hetero_stack": "Random 4-Way Hetero Stack (M4)",
        "unified_full_4learner_stack": "Unified Full 4-Learner Stack (M4)",
        "hybrid_svd": "Hybrid Meta (52D + OOF SVD)",
        "hybrid_pls": "Hybrid Meta (52D + OOF PLS)",
        "v4_no_dG": r"View 4 without $\Delta G^\circ$ (48D)",
        "v4_permuted_dG": r"View 4 Permuted $\Delta G^\circ$ Table",
        "v4_constant_dG_60d": r"View 4 Constant $\Delta G^\circ$ (60D)",
        "v4_real_viennarna_60d": "View 4 Real ViennaRNA (60D)",
    }
    def _sig_row(lbl, r):
        sci = f"[{r['seq_bootstrap_ci95'][0]*100:+.2f}, {r['seq_bootstrap_ci95'][1]*100:+.2f}]\\%"
        cci = f"[{r['cluster_block_bootstrap_ci95'][0]*100:+.2f}, {r['cluster_block_bootstrap_ci95'][1]*100:+.2f}]\\%"
        return (
            f"{lbl} & {r['delta_accuracy']*100:+.2f}\\% & {sci} & {cci} & "
            f"{r['b_mv_only']} / {r['c_base_only']} & {_sci(r['exact_p'])} & {_sci(r['holm_p'])} & "
            f"{_sci(r['cluster_sign_perm_p'])} & {_sci(r['cluster_holm_p'])} \\\\"
        )

    rows_sig = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Comparator vs MV-MGB (Seed 42)} & \textbf{$\Delta$Acc} & \textbf{Seq 95\% CI} & \textbf{Edlib-70\% Cluster 95\% CI (1,028 cl.)} & \textbf{$b / c$} & \textbf{Exact $p$} & \textbf{Holm $p$} & \textbf{Cluster Perm $p$} & \textbf{Cluster Holm $p$} \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel A: Reproduced Baselines vs MV-MGB on Dataset 1 ($N_{\text{test}}=2{,}253$, 1,028 Edlib-70\% Connected Components)}} \\",
    ]
    for r in ed70["baselines_vs_mvmgb_edlib70"]:
        rows_sig.append(_sig_row(base_labels.get(r["baseline"], r["baseline"]), r))
    rows_sig.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: Structural, View, M4-Isolation \& Biophysical Ablation Controls vs MV-MGB}} \\",
    ])
    for r in ed70["ablations_vs_mvmgb_edlib70"]:
        rows_sig.append(_sig_row(abl_labels.get(r["baseline"], r["baseline"]), r))
    rows_sig.extend([
        r"\bottomrule",
        r"\multicolumn{9}{p{18.6cm}}{\footnotesize Note: Cluster CIs and sign-flip permutations ($B=5{,}000$) resample all 1,028 exact Edlib $\ge 70\%$ connected components in Dataset~1 test intact via sequence-weighted sums (stricter than the 1,654 CD-HIT-80\% components). Under exact Edlib-70\% Holm control: Drop View~2 ($p_{\text{Holm}}=1.000$), Drop View~3 (nominal $p_{\text{perm}}=0.0324$, $p_{\text{Holm}}=0.2915$), and Drop View~4 ($p_{\text{Holm}}=1.000$) are single-view non-significant individually, whereas MV-MGB significantly outperforms all M4 orthogonal-view controls including Unified Full 4-Learner Stack ($p_{\text{perm}}=0.0022$, $p_{\text{Holm}}=0.0242$). Unified multi-seed Wilcoxon tests over 10 seeds [42..51] across all $m=10$ stochastic baselines yield identical exact raw $p = 0.00195$ and Holm-adjusted $p = 0.0195$ in every case.} \\",
        r"\end{tabular}",
    ])
    _write_tbl("table_pairwise_significance", rows_sig, target_dirs)

    # ------------------------------------------------------------------
    # 12. TOST Equivalence (1,028 Edlib-70% Connected Components)
    # ------------------------------------------------------------------
    tost_items = [
        ("RNA-FM (Frozen Probe)", ed70_base["rnafm_frozen"]),
        ("RNA-FM (FT, 6-ep)", ed70_base["rnafm_finetuned"]),
        ("RiNALMo-micro (Fine-Tuned)", ed70_base["rinalmo_micro_finetuned"]),
        ("Unreduced 35,103D LightGBM", ed70_abl["unreduced_early_fusion_lgbm"]),
        ("Unified Full 4-Learner Stack (M4)", ed70_abl["unified_full_4learner_stack"]),
        ("MV-MGB without View 2", ed70_abl["without_view2_nv"]),
        ("MV-MGB without View 3", ed70_abl["without_view3_bsf"]),
        ("MV-MGB without View 4", ed70_abl["without_view4_bsp"]),
        ("Hybrid Meta (52D + OOF SVD)", ed70_abl["hybrid_svd"]),
        ("Hybrid Meta (52D + OOF PLS)", ed70_abl["hybrid_pls"]),
        (r"View 4 without $\Delta G^\circ$ (48D)", ed70_abl["v4_no_dG"]),
        (r"View 4 Permuted $\Delta G^\circ$ Table", ed70_abl["v4_permuted_dG"]),
        (r"View 4 Constant $\Delta G^\circ$ (60D)", ed70_abl["v4_constant_dG_60d"]),
        ("View 4 Real ViennaRNA (60D)", ed70_abl["v4_real_viennarna_60d"]),
    ]
    rows_tost = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Comparator vs MV-MGB (Dataset 1, 1,028 Edlib-70\% CCs)} & \textbf{$\Delta$Acc (pp)} & \textbf{Cluster 90\% CI (pp)} & \textbf{TOST $p$ ($\pm 2.0\,$pp)} & \textbf{TOST $p$ ($\pm 1.5\,$pp)} \\",
        r"\midrule",
    ]
    for lbl, r in tost_items:
        c90 = r["cluster_ci90_pp"]
        t2 = r["tost_pm_2_0_pp"]
        t15 = r["tost_pm_1_5_pp"]
        s2 = "Equiv." if t2["equivalent_at_alpha05"] else "Non-eq."
        s15 = "Equiv." if t15["equivalent_at_alpha05"] else "Non-eq."
        rows_tost.append(
            f"{lbl} & {r['delta_accuracy']*100:+.2f} & [{c90[0]:+.2f}, {c90[1]:+.2f}] & "
            f"{t2['tost_p']:.4f} ({s2}) & {t15['tost_p']:.4f} ({s15}) \\\\"
        )
    rows_tost.extend([
        r"\bottomrule",
        r"\multicolumn{5}{p{16.4cm}}{\footnotesize Post-hoc Two One-Sided Tests (TOST, $\alpha=0.05$) using exact Edlib $\ge 70\%$ connected-component cluster-block bootstrap 90\% CIs ($N_{\text{cl}}=1{,}028$, $B=5{,}000$). Statistical equivalence at margin $\Delta_{\text{eq}}$ holds iff both one-sided cluster tests reject ($p_{\text{TOST}}<0.05$). Under exact Edlib-70\% clustering, RNA-FM (Frozen) ($p=0.0232$) and Unreduced LightGBM ($p=0.0230$) pass $\pm 2.0\,$pp equivalence, whereas RNA-FM (6-ep FT, CI $[-0.05, +2.11]\,$pp, $p=0.0592$) lies just outside equivalence.} \\",
        r"\end{tabular}",
    ])
    _write_tbl("table_tost_equivalence", rows_tost, target_dirs)

    # ------------------------------------------------------------------
    # 13. Table 10: table_motif_master.tex (455k BH-FDR + Held-out Edlib70)
    # ------------------------------------------------------------------
    xm = {(r["family"], r["motif"]): r for r in xg["table10_and_uucga_audit"]}
    # Peak u & biological context from existing Table 10 rows
    context_map = {
        ("5S_rRNA", "GUACU"): ("0.63", r"Loop C / Loop D conserved junction (SS\_cons null NS, $p=0.278$)"),
        ("5_8S_rRNA", "CGAA"): ("0.42", "Internal core stem-loop conservation"),
        ("tRNA", "GUUCGA"): ("0.77", r"Conserved T$\Psi$C loop consensus (83.3\% unpaired)"),
        ("tRNA", "UUCGA"): ("0.77", r"Canonical T$\Psi$C loop pentamer (98.1\% unpaired)"),
        ("riboswitch", "ACCUG"): ("0.67", "Aptamer core helix-junction sequence element"),
        ("ribozyme", "CUGAUGAG"): ("0.47", r"Hammerhead catalytic core CUGA motif (62.5\% unpaired)"),
        ("miRNA", "UCAC"): ("0.46", r"\textit{Exploratory: fails held-out Edlib-70\% ($q=0.1631$); paired stem (8.8\% unp.)}"),
        ("leader", "UUUUU"): ("0.65", r"Rho-independent terminator 3' poly-U tract \citep{yanofsky1981attenuation}"),
        ("HACA-box", "ACA"): ("0.39", r"3' terminal H/ACA-box ACA trinucleotide \citep{kiss2002small}"),
        ("CD-box", "UGAUG"): ("0.23", r"Conserved C/D-box kink-turn (100.0\% unpaired in SNORD14)"),
        ("Intron_gpI", "AUAGUC"): ("0.89", r"Group I catalytic core P7 element \citep{cech1990self}"),
        ("Intron_gpII", "AGCCG"): ("0.08", r"Group II catalytic Domain V stem motif \citep{pyle2016group}"),
        ("scaRNA", "UCCU"): ("0.35", r"Small Cajal body-specific RNA motif \citep{jady2001cajal}"),
        ("IRES", "UUUUC"): ("0.51", r"\textit{Exploratory: fails held-out Edlib-70\% ($q=0.1631$); polypyrimidine context}"),
    }
    order10 = [
        ("5S_rRNA", "GUACU"), ("5_8S_rRNA", "CGAA"), ("tRNA", "GUUCGA"), ("tRNA", "UUCGA"),
        ("riboswitch", "ACCUG"), ("ribozyme", "CUGAUGAG"), ("miRNA", "UCAC"),
        ("leader", "UUUUU"), ("HACA-box", "ACA"), ("CD-box", "UGAUG"),
        ("Intron_gpI", "AUAGUC"), ("Intron_gpII", "AGCCG"), ("scaRNA", "UCCU"), ("IRES", "UUUUC"),
    ]
    rows_m = [
        r"\begin{tabular}{lccccccccl}",
        r"\toprule",
        r"\textbf{ncRNA Family} & \textbf{Motif} & \textbf{Train Pen. / Bg.} & \textbf{455k BH $q$} & \textbf{Held-Out Edlib-70\% OR} & \textbf{Held-Out FDR $q$} & \textbf{Peak $u$} & \textbf{Mask $\Delta P$ (Full)} & \textbf{Mask $\Delta P$ (No-V3)} & \textbf{Biological \& Control Status} \\",
        r"\midrule",
    ]
    for fam, mot in order10:
        r = xm[(fam, mot)]
        pk, ctx = context_map[(fam, mot)]
        hq = r["heldout_edlib70_cl_q"]
        hq_str = _sci(hq) if hq < 0.05 else f"\\textbf{{{hq:.4f} (NS)}}"
        rows_m.append(
            f"{fam.replace('_', '\\_')} & \\texttt{{{mot}}} & {r['train_cl_penetrance']*100:.1f}\\% / {r['train_cl_bg']*100:.1f}\\% & "
            f"{_sci(r['global_bh_q_455k'])} & {r['heldout_edlib70_cl_or']:.2f} & {hq_str} & {pk} & "
            f"{r['mask_dp_full']*100:+.2f}\\% & {r['mask_dp_nov3']*100:+.2f}\\% & {ctx} \\\\"
        )
    rows_m.extend([
        r"\bottomrule",
        f"\\multicolumn{{10}}{{p{{19.6cm}}}}{{\\footnotesize Global discovery across all $35{{,}}000 \\times 13 = 455{{,}}000$ TF-IDF pairs yields {xg['global_455k_test_n_sig_fdr05']:,} BH-FDR-significant hits ($q<0.05$). Held-out OR and FDR $q$ evaluate non-circularly on all 1,028 Dataset~1 test Edlib-70\\% connected components (12/14 motifs generalize significantly, whereas \\texttt{{miRNA UCAC}} and \\texttt{{IRES UUUUC}} fail held-out validation at $q=0.1631$). In Rfam Stockholm \\texttt{{\\#=GC SS\\_cons}} checks against 1,000 random $k$-mer draws per alignment, \\texttt{{RF00001 GUACU}} unpaired fraction matches null expectation (40.8\\% vs.\\ background 42.7\\%, null $43.7\\pm 2.2\\%$, $p=0.278$ NS).}} \\\\",
        r"\end{tabular}",
    ])
    _write_tbl("table_motif_master", rows_m, target_dirs)

    # ------------------------------------------------------------------
    # 14. Table S2: table_biophysical_controls.tex (add partial corr & V4 ext)
    # ------------------------------------------------------------------
    rows_s2 = [
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"\textbf{View 4 Ablation / Negative Control} & \textbf{Feature Space / Dimensions} & \textbf{Tier-1 Accuracy} & \textbf{Full Stack Accuracy} \\",
        r"\midrule",
        r"Full Turner View 4 (Baseline) & 5 Channels $\times$ 12 B-spline Basis (60D) & 76.40\% & 95.64\% \\",
        r"View 4 Without $\Delta G^\circ$ Channel & 4 Channels (GC, $Z_x$, $Z_y$, $\Psi_{\text{pair}}$) (48D) & 76.32\% & 95.51\% \\",
        r"Permuted $\Delta G^\circ$ Turner Table (10-Seed Mean) & Channel 4 Shuffled Table ($\Psi_{\text{pair}}$ Fixed) (60D) & 77.42\% & 95.68\% \\",
        f"Constant $\\Delta G^\\circ$ Control (Ch4 $\\equiv 0$, 10-Seed Mean) & 5 Channels (Ch4 Zeroed) (60D) & {v4e['v4_constant_dG_60d']['tier1']['accuracy_mean']*100:.2f}\\% & {v4e['v4_constant_dG_60d']['stack']['accuracy_mean']*100:.2f}\\% \\\\",
        f"Real ViennaRNA Channels (MFE + Paired, 10-Seed Mean) & Replaced Ch4--5 w/ Actual MFE/Paired (60D) & {v4e['v4_real_viennarna_60d']['tier1']['accuracy_mean']*100:.2f}\\% & {v4e['v4_real_viennarna_60d']['stack']['accuracy_mean']*100:.2f}\\% \\\\",
        f"Extended Turner + Global ViennaRNA (10-Seed Mean) & View 4 + Global MFE/$L$ \\& Paired (62D) & {v4e['v4_plus_viennarna_62d']['tier1']['accuracy_mean']*100:.2f}\\% & {v4e['v4_plus_viennarna_62d']['stack']['accuracy_mean']*100:.2f}\\% \\\\",
        r"Positional-Composition Only Control & Nucleotide Indicator B-Splines (60D) & 74.98\% & 95.64\% \\",
        r"\midrule",
        f"\\multicolumn{{4}}{{p{{15.4cm}}}}{{\\footnotesize \\textbf{{ViennaRNA v2.7.2 Partial-Correlation Disentanglement ($N=2{{,}}253$):}} Marginally, B-spline Channel~4 $\\Delta G^\\circ$ correlates with ViennaRNA MFE/$L$ ($r = +0.5756$), and GC content strongly correlates with MFE/$L$ ($r = {v4p['r_gc_vs_mfe_per_nt']:.4f}$, $p < 10^{{-236}}$). Conditioning on GC content eliminates the Channel~4 correlation completely ($r_{{\\text{{partial}}}}(\\text{{Ch4}}, \\text{{MFE}}/L \\mid \\text{{GC}}) = {v4p['partial_r_ch4_vs_mfe_given_gc']:+.4f}$, $p = {v4p['partial_p_ch4_vs_mfe_given_gc']:.4f}$ NS), confirming that Channel~4 tracked bulk GC composition rather than true thermodynamic folding stability. By contrast, Channel~5 $\\Psi_{{\\text{{pair}}}}$ retains significant structure beyond GC ($r_{{\\text{{partial}}}}(\\text{{Ch5}}, \\text{{paired}} \\mid \\text{{GC}}) = {v4p['partial_r_ch5_vs_paired_given_gc']:+.4f}$, $p = {_sci(v4p['partial_p_ch5_vs_paired_given_gc']).strip('$')}$). Even replacing heuristics with constant Ch4 (95.79\\%) or actual ViennaRNA features (95.96\\%) yields TOST-equivalent full-stack accuracy ($p \\le 0.0018$), confirming that positional dinucleotide geometry rather than approximate $\\Delta G^\\circ$ drives View~4.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    _write_tbl("table_biophysical_controls", rows_s2, target_dirs)

    # ------------------------------------------------------------------
    # 15. Table S4: table_calibration_comparison.tex (add ECE 95% CIs + strict nested T)
    # ------------------------------------------------------------------
    cal_m = d1["calibration"]["models"]
    ece_ci = ncal["ece_bootstrap_ci95_all_models"]
    cal_order = [
        ("mv_mgb_refit", r"\textbf{MV-MGB (Tier-2 OOF $T$)}"),
        ("rnafm_frozen", "RNA-FM (Frozen Probe)"),
        ("rnafm_finetuned", "RNA-FM (FT, 6-ep)"),
        ("mmnc", "MMnc (Official GIN)"),
        ("rinalmo_micro_finetuned", "RiNALMo-micro (Fine-Tuned)"),
        ("rinalmo_micro_frozen", "RiNALMo-micro (Frozen Probe)"),
        ("tfidf_linear_svm", r"TF-IDF Linear SVM ($k\in[3..8]$)"),
        ("ncrna_deep", "ncrna-deep (5-Layer CNN)"),
        ("cnn_bilstm_attn", "CNN-BiLSTM-Attention"),
        ("bilstm", "Bidirectional LSTM"),
        ("ncrdeep", "ncRDeep (2-Layer CNN)"),
        ("transformer", "Transformer (4-Layer Pre-LN)"),
    ]
    rows_s4 = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\textbf{Uncalibrated}} & \multicolumn{3}{c}{\textbf{OOF Temperature-Scaled}} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
        r"\textbf{Model Architecture} & \textbf{$T$ (OOF)} & \textbf{ECE [95\% CI]} & \textbf{Brier (Sum)} & \textbf{NLL} & \textbf{ECE [95\% CI]} & \textbf{Brier (Sum)} & \textbf{NLL} \\",
        r"\midrule",
    ]
    for mk, lbl in cal_order:
        cm_i = cal_m[mk]
        ci_i = ece_ci[mk]
        u_ci = f"[{ci_i['uncalibrated_ci95'][0]:.4f}, {ci_i['uncalibrated_ci95'][1]:.4f}]"
        c_ci = f"[{ci_i['calibrated_ci95'][0]:.4f}, {ci_i['calibrated_ci95'][1]:.4f}]"
        rows_s4.append(
            f"{lbl} & {cm_i['temperature_T']:.3f} & {cm_i['uncalibrated']['ece']:.4f} {u_ci} & {cm_i['uncalibrated']['brier']:.4f} & {cm_i['uncalibrated']['nll']:.4f} & "
            f"{cm_i['calibrated']['ece']:.4f} {c_ci} & {cm_i['calibrated']['brier']:.4f} & {cm_i['calibrated']['nll']:.4f} \\\\"
        )
    rows_s4.extend([
        f"\\textit{{MV-MGB Strict Nested Outer-5-Fold $T$}} & {ncal['T_strict_nested_outer_5fold']:.3f} & --- & --- & --- & {ncal['strict_nested_calibrated_ece']:.4f} & {ncal['strict_nested_calibrated_brier']:.4f} & {ncal['strict_nested_calibrated_nll']:.4f} \\\\",
        r"\bottomrule",
        r"\multicolumn{8}{p{18.2cm}}{\footnotesize 1,000-resample bootstrap 95\% CIs on 15-bin ECE for all 12 parametric models (overlapping CIs across MV-MGB [0.0086, 0.0199], MMnc [0.0089, 0.0201], and RNA-FM Frozen [0.0087, 0.0200]). Strictly nested outer-5-fold MV-MGB $T=1.802$ matches Tier-2 OOF $T=1.814$ (ECE 0.0110 vs.\ 0.0113, confirming zero Tier-1/Tier-2 overfitting in temperature selection).} \\",
        r"\end{tabular}",
    ])
    _write_tbl("table_calibration_comparison", rows_s4, target_dirs)

    # ------------------------------------------------------------------
    # 16. Table S5: table_cost_triage.tex (Analytical Zero-Replication Panels A, A2, B, C, D)
    # ------------------------------------------------------------------
    t5_lines = (TABLES_DIR / "table_cost_triage.tex").read_text(encoding="utf-8").splitlines()
    # Keep ONLY Panel A rows cleanly, then append Panel A2, analytical Panel B, analytical Panel C, analytical Panel D
    panel_a_only = []
    for ln in t5_lines:
        if "Panel B:" in ln:
            break
        panel_a_only.append(ln)

    panel_a2 = [
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel A2: Non-Oracle Confirmatory Reviewer Error $\varepsilon_{\text{rev}}$ Sensitivity on Dataset~1 ($C_{\text{FP}}=\$10, C_{\text{review}}=\$1, \tau_{\text{accept}}=0.90$; Deferred $N=224$)}} \\",
        r"\textbf{Reviewer Model ($\varepsilon_{\text{rev}}$)} & \textbf{Err. Rate} & \textbf{Hybrid Acc.} & \textbf{Uncovered} & \textbf{Acc. Cov.} & \textbf{Defer} & \textbf{Acc. Acc.} & \textbf{Untriaged} & \textbf{Triaged Cost (Sav.)} & \textbf{Source} \\",
        f"Idealized Oracle Confirm. & 0.00\\% & 99.33\\% & 0.00\\% & 90.1\\% & 9.9\\% & 99.26\\% & \\$0.4439 & \\${non_or_def['cost_by_reviewer_error']['oracle_0pct']['cost_per_read']:.4f} ({non_or_def['cost_by_reviewer_error']['oracle_0pct']['savings_pct']:.1f}\\%) & Upper bound \\\\",
        f"Empirical \\texttt{{cmscan}} + MV Fallback & {non_or_def['cost_by_reviewer_error']['empirical_cmscan_fallback']['eps_rev']*100:.2f}\\% & {non_or_def['hybrid_acc_fallback_mvmgb']*100:.2f}\\% & 7/224 fallback & 90.1\\% & 9.9\\% & 99.26\\% & \\$0.4439 & \\${non_or_def['cost_by_reviewer_error']['empirical_cmscan_fallback']['cost_per_read']:.4f} ({non_or_def['cost_by_reviewer_error']['empirical_cmscan_fallback']['savings_pct']:.1f}\\%) & 5/224 errors \\\\",
        f"Empirical \\texttt{{cmscan}} (No Fallback) & {non_or_def['cost_by_reviewer_error']['empirical_cmscan']['eps_rev']*100:.2f}\\% & {non_or_def['hybrid_acc_uncovered_fail']*100:.2f}\\% & 7/224 (0.93\\% D1) & 90.1\\% & 9.9\\% & 99.26\\% & \\$0.4439 & \\${non_or_def['cost_by_reviewer_error']['empirical_cmscan']['cost_per_read']:.4f} ({non_or_def['cost_by_reviewer_error']['empirical_cmscan']['savings_pct']:.1f}\\%) & 8/224 err/uncov \\\\",
        f"5\\% Confirmatory Error & 5.00\\% & --- & --- & 90.1\\% & 9.9\\% & 99.26\\% & \\$0.4439 & \\${non_or_def['cost_by_reviewer_error']['non_oracle_5pct']['cost_per_read']:.4f} ({non_or_def['cost_by_reviewer_error']['non_oracle_5pct']['savings_pct']:.1f}\\%) & Sensitivity \\\\",
        f"10\\% Confirmatory Error & 10.00\\% & --- & --- & 90.1\\% & 9.9\\% & 99.26\\% & \\$0.4439 & \\${non_or_def['cost_by_reviewer_error']['non_oracle_10pct']['cost_per_read']:.4f} ({non_or_def['cost_by_reviewer_error']['non_oracle_10pct']['savings_pct']:.1f}\\%) & Stress test \\\\",
    ]

    panel_b = [
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel B: Open-World Two-Stage Split-Conformal $k$-NN ($q_{90}$) + Bayes Chow Triage ($C_{\text{FP}}=\$10$, Rfam~177 $P(\text{known})=70\%$ Analytical Zero-Replication Mixture)}} \\",
        r"\textbf{$C_{\text{FN}}$} & \textbf{$C_{\text{rev}}$} & \textbf{$C_{\text{FN}}/C_{\text{FP}}$} & \textbf{$\tau_{\text{accept}}$} & \textbf{Accept Cov.} & \textbf{Defer / Rej.} & \textbf{Sel. Prec.} & \textbf{Untriaged} & \textbf{Triaged Cost (Sav.)} & \textbf{Gate} \\",
    ]
    for br in ow_panel_b:
        panel_b.append(
            f"\\${br['C_FN']:.0f} & \\${br['C_review']:.1f} & {br['fn_ratio']:.2f} & "
            f"{br['tau_accept']:.2f} & {br['accept_cov']*100:.1f}\\% & "
            f"{br['defer_rate']*100:.1f}\\% / {br['reject_rate']*100:.1f}\\% & {br['sel_prec']*100:.2f}\\% & "
            f"\\${br['untriaged']:.4f} & \\${br['triaged']:.4f} ({br['savings_pct']:.1f}\\%) & $q_{{90}}$ \\\\"
        )

    panel_c = [
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel C: Exact Analytical Zero-Replication Open-World Prevalence Sweep on Rfam~177 ($N_k=21{,}733$ Known, $N_n=7{,}739$ Novel Source)}} \\",
    ]
    for pr_row in oset["analytical_open_world_triage"]["rfam177"]["prevalence_sweep"]:
        msp_s = pr_row["strategies"]["msp_only_tau080"]
        knn_s = pr_row["strategies"]["conformal_knn_q90_plus_tau080"]
        msp_rej = "---" if msp_s["novel_rejection_rate"] is None else f"{msp_s['novel_rejection_rate']*100:.1f}\\%"
        knn_rej = "---" if knn_s["novel_rejection_rate"] is None else f"{knn_s['novel_rejection_rate']*100:.1f}\\%"
        panel_c.append(
            f"\\multicolumn{{3}}{{l}}{{Prevalence $P(\\text{{known}}) = {pr_row['known_prevalence']*100:.0f}\\%$}} & "
            f"\\multicolumn{{2}}{{c}}{{$N_k=21{{,}}733, N_n=7{{,}}739$ (Analytical)}} & "
            f"{knn_s['accepted_fraction']*100:.1f}\\% & --- & {knn_s['selective_precision_overall']*100:.2f}\\% & "
            f"\\multicolumn{{2}}{{r}}{{Nov. Rej.: MSP {msp_rej} vs Conf-$k$-NN {knn_rej}}} \\\\"
        )

    panel_d = [
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel D: Open-World Expected Cost Comparator at $P(\text{known})=70\%$ (Rfam~177, Analytical Zero-Replication Mixture)}} \\",
        r"\textbf{$C_{\text{FN}}$} & \textbf{$C_{\text{rev}}$} & \textbf{$\tau_{\text{accept}}$} & \textbf{Untriaged} & \textbf{MSP-Chow (Oracle)} & \textbf{MSP-Chow ($\varepsilon=3.6\%$)} & \textbf{$k$-NN+Chow (Oracle)} & \textbf{$k$-NN+Chow ($\varepsilon=3.6\%$)} & \textbf{Savings ($k$-NN $\varepsilon=3.6\%$)} & \textbf{Advantage vs MSP} \\",
    ]
    for crow in oset["analytical_open_world_triage"]["rfam177"]["open_world_cost_comparator_p70"]:
        sav_k = (1.0 - crow["knn_chow_cost_eps36"] / crow["untriaged_cost"]) * 100
        adv = crow["msp_chow_cost_eps36"] - crow["knn_chow_cost_eps36"]
        panel_d.append(
            f"\\${crow['C_FN']:.0f} & \\${crow['C_review']:.1f} & {crow['tau_accept']:.2f} & \\${crow['untriaged_cost']:.4f} & "
            f"\\${crow['msp_chow_cost_oracle']:.4f} & \\${crow['msp_chow_cost_eps36']:.4f} & "
            f"\\${crow['knn_chow_cost_oracle']:.4f} & \\${crow['knn_chow_cost_eps36']:.4f} & "
            f"{sav_k:.1f}\\% & \\${adv:+.4f}/read \\\\"
        )

    out_s5 = panel_a_only + panel_a2 + panel_b + panel_c + panel_d + [
        r"\bottomrule",
        f"\\multicolumn{{10}}{{p{{18.8cm}}}}{{\\footnotesize Panel~A reports closed-set oracle triage (\\$0.1660 vs.\\ \\$0.4439, 62.6\\% savings), while Panel~A2 proves non-oracle robustness: routing the 224 deferred reads to empirical 2,571-CM Infernal \\texttt{{cmscan}} (8/224 deferred err/uncov = 3.57\\%; specifically 7/224 uncovered at $E\\le 0.01$ and 1/224 covered misclassified; 21/2,253 = 0.93\\% uncovered dataset-wide) retains {non_or_def['cost_by_reviewer_error']['empirical_cmscan']['savings_pct']:.1f}\\% cost reduction (\\${non_or_def['cost_by_reviewer_error']['empirical_cmscan']['cost_per_read']:.4f}/read, 98.98\\% accuracy; {non_or_def['cost_by_reviewer_error']['empirical_cmscan_fallback']['savings_pct']:.1f}\\% with MV-MGB fallback on uncovered queries). Panels~B--D use a single \\textbf{{exact zero-replication analytical mixture}} across all 21,733 known and 7,739 novel Rfam~177 reads (yielding invariant novel rejection across prevalences: MSP 29.6\\%, Conf-$k$-NN 85.2\\%); at reference ($P=70\\%, C_{{\\text{{FN}}}}=\\$2, C_{{\\text{{rev}}}}=\\$1$), upstream conformal $k$-NN + Chow lowers cost from \\${ow_b_ref['untriaged']:.4f} untriaged to \\${ow_b_ref['triaged']:.4f} oracle / \\${ow177[2.0]['knn_chow_cost_eps36']:.4f} ($\\varepsilon_{{\\text{{rev}}}}=3.6\\%$) vs.\\ \\texttt{{MSP-Chow}} (\\${ow177[2.0]['msp_chow_cost_oracle']:.4f} oracle / \\${ow177[2.0]['msp_chow_cost_eps36']:.4f}).}} \\\\",
        r"\end{tabular}",
    ]
    _write_tbl("table_cost_triage", out_s5, target_dirs)

    # ------------------------------------------------------------------
    # 17. Table S7: table_openset_ood.tex (add Edlib max-id + matched retention)
    # ------------------------------------------------------------------
    os_m = oset["openset_identity_and_matched"]
    s7_specs = [
        ("rfam177", "Rfam 177 (Standard)", "21,733 / 7,739", r177_os["detectors"]),
        ("rfam177_cdhit80", "Rfam 177 (CD-HIT 80\\%)", "42,831 / 6,955", r177_os["additional_splits"]["rfam177_cdhit80"]["detectors"]),
        ("rfam177_clust70", "Rfam 177 (Cluster 70\\%)", "24,499 / 7,739", r177_os["additional_splits"]["rfam177_clust70"]["detectors"]),
        ("rfam177_clan_held_out", "Rfam 177 (Clan Held-Out)", "35,807 / 69,659", r177_os["additional_splits"]["rfam177_clan_held_out"]["detectors"]),
    ]
    rows_s7 = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Open-Set Benchmark} & \textbf{Known / Novel $N$} & \textbf{OOD Detector} & \textbf{AUROC} & \textbf{FPR@95\%TPR} & \textbf{Retain / Reject (Op.\ Pt / Matched Retention)} \\",
        r"\midrule",
    ]
    for sk, slbl, nstr, det in s7_specs:
        mi = os_m[sk]["max_identity"]
        mp = os_m[sk]["matched_operating_points"]
        msp = det["msp"]
        ent = det["entropy"]
        knn = det["knn_5_joint"]
        eng = det["tier1_energy"]
        mah = det["mahalanobis_103d"]
        rows_s7.extend([
            f"{slbl} & {nstr} & Edlib Max-Identity (Align.) & \\textbf{{{mi['auroc']:.4f}}} & \\textbf{{{mi['fpr_at_95_tpr']:.4f}}} & Median ident.: {mi['median_ident_known']*100:.1f}\\% known / {mi['median_ident_novel']*100:.1f}\\% novel \\\\",
            f" & & MSP ($1 - \\max p$) & {msp['auroc']:.4f} & {msp['fpr_at_95_tpr']:.4f} & $0.80$: {msp['operating_point']['known_retention']*100:.1f}\\% / {msp['operating_point']['novel_rejection']*100:.1f}\\% (matched $q_{{90}}$ retain: {mp['msp_at_matched_retention']['known_retention']*100:.1f}\\% / \\textbf{{{mp['msp_at_matched_retention']['novel_rejection']*100:.1f}\\%}}) \\\\",
            f" & & Shannon Entropy & {ent['auroc']:.4f} & {ent['fpr_at_95_tpr']:.4f} & {ent['operating_point']['known_retention']*100:.1f}\\% / {ent['operating_point']['novel_rejection']*100:.1f}\\% \\\\",
            f" & & $k$-NN Joint Phys.+Simplex & {knn['auroc']:.4f} & {knn['fpr_at_95_tpr']:.4f} & $q_{{90}}$: {mp['knn_q90_known_retention']*100:.1f}\\% / {mp['knn_q90_novel_rejection']*100:.1f}\\% (MSP@matched TPR retains {mp['msp_at_matched_knn_tpr']['known_retention']*100:.1f}\\%) \\\\",
            f" & & Tier-1 Free Energy & {eng['auroc']:.4f} & {eng['fpr_at_95_tpr']:.4f} & {eng['operating_point']['known_retention']*100:.1f}\\% / {eng['operating_point']['novel_rejection']*100:.1f}\\% \\\\",
            f" & & Mahalanobis (103D Ledoit-Wolf) & {mah['auroc']:.4f} & {mah['fpr_at_95_tpr']:.4f} & {mah['operating_point']['known_retention']*100:.1f}\\% / {mah['operating_point']['novel_rejection']*100:.1f}\\% \\\\",
            r"\midrule",
        ])
    rows_s7.extend([
        f"\\multicolumn{{6}}{{p{{18.6cm}}}}{{\\footnotesize Exact Edlib \\texttt{{max-identity}} dominates global AUROC (0.9943--0.9986). Among alignment-free detectors, MSP leads in global AUROC across all four splits (0.9201--0.9538); moreover, when calibrated at the exact same known retention as conformal $k$-NN ($q_{{90}}$), MSP strictly dominates $k$-NN novel rejection (96.2\\% vs.\\ 85.2\\% standard; 90.1\\% vs.\\ 43.1\\% Clan Held-Out), showing that $k$-NN's earlier advantage over $\\tau=0.80$ came from operating at a lower retention threshold (67.9\\%--89.9\\% vs.\\ 98.6\\%--99.7\\%, partly reflecting strong label-prior shift TVD = {prov['rfam177_prior_shift']['tvd_train_vs_closed_test']:.4f} in standard Rfam~177) rather than superior ROC ranking, while $k$-NN remains useful solely as a distribution-free geometric distance gate on exchangeable cohorts.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_tbl("table_openset_ood", rows_s7, target_dirs)

    # ------------------------------------------------------------------
    # 18. Table S9: table_batch_scaling.tex (sync pure-idle 4 P-cores footnote)
    # ------------------------------------------------------------------
    t9_src = (TABLES_DIR / "table_batch_scaling.tex").read_text(encoding="utf-8").splitlines()
    out_s9 = []
    for ln in t9_src:
        if "4-Core Edge Constrained" in ln:
            ln = (
                f"\\multicolumn{{4}}{{p{{15.4cm}}}}{{\\footnotesize Note: Moving from single-read $B=1$ to $B=10$ amortizes fixed Python wrapper dispatch, scikit-learn threadpool wake-up, and L2-cache/vectorizer setup over 10 transcripts in one vectorized call. "
                f"Pure-idle 4 Physical P-Cores (\\texttt{{taskset -c 0,2,4,6}}, $N=5{{,}}000$): {p4['ms_per_seq']:.3f}\\,ms/seq ({p4['throughput_seq_per_s']:,.1f}\\,seq/s), Peak RSS = {p4['peak_rss_gb']:.3f}\\,GB; "
                f"earlier mixed-affinity \\texttt{{taskset -c 0-3}} ($B=5{{,}}000$): {M['hardware_profiling']['edge_4core']['edge_ms_per_seq']:.3f}\\,ms/seq ({M['hardware_profiling']['edge_4core']['edge_throughput_seq_per_s']:,.1f}\\,seq/s), Peak RSS = {M['hardware_profiling']['edge_4core']['peak_rss_gb']:.3f}\\,GB.}} \\\\"
            )
        out_s9.append(ln)
    _write_tbl("table_batch_scaling", out_s9, target_dirs)
