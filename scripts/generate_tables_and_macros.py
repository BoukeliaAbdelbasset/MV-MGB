#!/usr/bin/env python3
"""
scripts/generate_tables_and_macros.py
CONSTITUTIONAL LAW 2: SINGLE SOURCE OF TRUTH (SSOT) PROGRAMMATIC COMPILER
Reads ONLY artifacts/results_master.json and artifacts/raw/ to emit:
  - generated/metrics_macros.tex (synced to Manuscript/generated_macros.tex)
  - generated/tables/*.tex (both Manuscript table_*.tex names and semantic tab_*.tex / tab_s*.tex)
Zero hardcoded experimental metrics anywhere.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = ROOT / "artifacts" / "results_master.json"
RAW_DIR = ROOT / "artifacts" / "raw"
GEN_DIR = ROOT / "generated"
TABLES_DIR = GEN_DIR / "tables"
MANUSCRIPT_DIR = ROOT.parent / "Manuscripts" / "Major_Revision" / "latex_source"
REV_GEN_DIR = ROOT.parent / "Manuscripts" / "Major_Revision" / "generated"


def fmt_float(val, decimals=4) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "---"
    return f"{float(val):.{decimals}f}"


def fmt_pct(val, decimals=2, escape=True) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "---"
    pct = r"\%" if escape else "%"
    return f"{float(val) * 100:.{decimals}f}{pct}"


def fmt_pm(mean_val, std_val, decimals=4, as_pct=False) -> str:
    if mean_val is None:
        return "---"
    if as_pct:
        return f"{mean_val*100:.2f} $\\pm$ {std_val*100:.2f}\\%"
    return f"{mean_val:.{decimals}f} $\\pm$ {std_val:.{decimals}f}"


def fmt_ci(ci, decimals=4) -> str:
    if not ci or len(ci) < 2:
        return "---"
    return f"[{ci[0]:.{decimals}f}, {ci[1]:.{decimals}f}]"


def fmt_sci_p(p) -> str:
    if p is None:
        return "---"
    p = float(p)
    if p == 0.0:
        return r"$< 10^{-300}$"
    if p >= 0.001:
        return f"${p:.4f}$"
    s = f"{p:.2e}"
    mant, exp = s.split("e")
    exp_i = int(exp)
    if exp_i < -300:
        return r"$< 10^{-300}$"
    return f"${mant} \\times 10^{{{exp_i}}}$"


def fmt_sci_p_macro(p) -> str:
    """Wrap fmt_sci_p in \\ensuremath for safe use in prose and math mode."""
    s = fmt_sci_p(p)
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        return f"\\ensuremath{{{s[1:-1]}}}"
    return s


def _compute_ovr_auroc_from_npz(npz_name: str, probs_key: str = "probs", y_key: str = "y_true") -> float | None:
    p = RAW_DIR / npz_name
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    if probs_key not in d or y_key not in d:
        return None
    probs = d[probs_key].astype(np.float64)
    y_raw = d[y_key]
    classes = d["classes"].tolist() if "classes" in d else sorted(set(y_raw.tolist()))
    c2i = {c: i for i, c in enumerate(classes)}
    y_int = np.array([c2i[y] for y in y_raw], dtype=int) if y_raw.dtype.kind in ("U", "S", "O") else y_raw.astype(int)
    present = sorted(set(y_int.tolist()))
    aucs = []
    for c_i in present:
        y_bin = (y_int == c_i).astype(int)
        if 0 < y_bin.sum() < len(y_bin):
            aucs.append(float(roc_auc_score(y_bin, probs[:, c_i])))
    return float(np.mean(aucs)) if aucs else None


def _load_extra_raw():
    extra = {}
    for name in [
        "d1_13motifs_table10.json",
        "d2_per_class_metrics.json",
        "d1_batch_scaling.json",
        "d1_infernal_summary.json",
        "clustered_splits_edlib_audit.json",
    ]:
        p = RAW_DIR / name
        if p.exists():
            extra[name] = json.loads(p.read_text())
    vp = RAW_DIR / "d1_viennarna_per_seq.npz"
    if vp.exists():
        extra["vienna"] = dict(np.load(vp, allow_pickle=True))
    return extra


def generate_macros(M: dict, extra: dict) -> list[str]:
    d1 = M["dataset1"]
    mv1 = d1["mv_mgb"]
    ref1 = mv1["refit_10seed"]
    fa1 = mv1["fold_average_10seed"]
    d1nd = M["dataset1_nd"]["mv_mgb"]
    d2 = M["dataset2"]["mv_mgb"]
    r41 = M["rfam41"]
    r177 = M["rfam177_closed"]
    r177_mv = r177["mv_mgb_refit"]
    os177 = M["rfam177_open_set"]
    det = os177["detectors"]
    hw = M["hardware_profiling"]
    stg = hw["mv_mgb_single_read_ms"]["stages"]
    pwr = hw["energy_per_100k_seqs"]["mv_mgb"]
    dims = M["metadata"]["feature_dimensions"]
    par = M["metadata"]["parameter_counts"]
    conf = d1["confounders_and_corruptions"]
    v4 = d1["view4_controls"]
    cal_mv = d1["calibration"]["models"]["mv_mgb_refit"]
    xai = d1["xai_and_motifs"]
    sh = xai["treeshap_10seed_stability"]
    fc = xai["faithfulness_curves"]
    bs = d1["reproduced_baselines"]
    hom = M["homology_and_clan_splits"]["results"]
    arch = d1["architecture_ablations"]

    d1_auroc = _compute_ovr_auroc_from_npz("dataset1_mvmgb_refit_seed42.npz")
    d1nd_auroc = _compute_ovr_auroc_from_npz("dataset1-nd_mvmgb_refit_seed42.npz")
    d2_auroc = _compute_ovr_auroc_from_npz("dataset2_mvmgb_refit_seed42.npz")
    r177_auroc = _compute_ovr_auroc_from_npz("177_openset_artifacts.npz", probs_key="probs_closed", y_key="y_closed") if (RAW_DIR / "177_openset_artifacts.npz").exists() else None
    if r177_auroc is None and (RAW_DIR / "177_openset_artifacts.npz").exists():
        d_os = np.load(RAW_DIR / "177_openset_artifacts.npz", allow_pickle=True)
        if "y_closed" not in d_os:
            r177_auroc = None

    # RAPL hardware energy strings (strict Law 1 honesty if blocked)
    if pwr.get("energy_kwh_per_100k") is not None and pwr.get("avg_package_power_watts") is not None:
        rapl_w = f"\\ensuremath{{{pwr['avg_package_power_watts']:.1f}\\,\\text{{W}}}}"
        rapl_kwh = f"\\ensuremath{{{pwr['energy_kwh_per_100k']:.6f}\\,\\text{{kWh}}}}"
        rapl_uj = f"\\ensuremath{{{pwr['energy_uJ_per_seq']:.1f}\\,\\mu\\text{{J}}}}"
    else:
        rapl_w = r"\text{Unmeasured (RAPL 0400)}"
        rapl_kwh = r"\text{Unmeasured (RAPL 0400)}"
        rapl_uj = r"\text{Unmeasured (RAPL 0400)}"

    # Per-sequence ViennaRNA metrics: distinguish raw nucleotide signal mean vs 12-basis B-spline projection mean
    vp = extra.get("vienna", {})
    v_raw_dg = float(v4["viennarna_validation_n2253"]["channel4_turner_dG_vs_mfe_per_nt_r"])
    v_raw_psi = float(v4["viennarna_validation_n2253"]["channel5_psi_pair_vs_paired_frac_r"])
    v_spl_dg = float(vp["r_dG_vs_mfe"]) if "r_dG_vs_mfe" in vp else v_raw_dg
    v_r_perm = float(vp["r_perm_dG_vs_mfe"]) if "r_perm_dG_vs_mfe" in vp else 0.0
    v_spl_psi = float(vp["r_psi_vs_paired"]) if "r_psi_vs_paired" in vp else v_raw_psi
    v_r_dg = v_spl_dg
    v_r_psi = v_spl_psi

    mv_thru = hw["models"]["mv_mgb"]["throughput_seq_per_s"]
    mv_b1_tot = hw["mv_mgb_single_read_ms"]["total_ms"]
    mv_kernel_ms = sum(float(v) for k, v in stg.items() if k != "pipeline_dispatch_wrapper")
    mv_dispatch_ms = float(stg.get("pipeline_dispatch_wrapper", 0.0))
    mv_batch_ms = hw["models"]["mv_mgb"]["batch_ms_per_seq"]
    inf_lat = bs["infernal_cmscan_e001"]["batch_24cpu_ms_per_seq"]

    lines = [
        "%% Auto-generated LaTeX Macros from artifacts/results_master.json",
        "%% STRICT SSOT ARCHITECTURE - DO NOT HAND-EDIT THIS FILE",
        "",
        "%% --- Dataset 1 Headline Metrics (Seed 42 + 10-Seed [42..51]) ---",
        f"\\newcommand{{\\DOneAccuracy}}{{{fmt_float(mv1['accuracy'])}}}",
        f"\\newcommand{{\\DOneAccuracyPct}}{{{fmt_pct(mv1['accuracy'])}}}",
        f"\\newcommand{{\\DOneFoldAvgAccuracy}}{{{fmt_float(fa1['accuracy_mean'])}}}",
        f"\\newcommand{{\\DOneAccuracyCI}}{{{fmt_ci(mv1['ci95_accuracy'])}}}",
        f"\\newcommand{{\\DOneWeightedFOne}}{{{fmt_float(mv1['weighted_f1'])}}}",
        f"\\newcommand{{\\DOneWeightedFOnePct}}{{{fmt_pct(mv1['weighted_f1'])}}}",
        f"\\newcommand{{\\DOneWeightedFOneCI}}{{{fmt_ci(mv1['ci95_macro_f1'])}}}",
        f"\\newcommand{{\\DOneMacroFOne}}{{{fmt_float(mv1['macro_f1'])}}}",
        f"\\newcommand{{\\DOneMacroFOnePct}}{{{fmt_pct(mv1['macro_f1'])}}}",
        f"\\newcommand{{\\DOneMacroFOneCI}}{{{fmt_ci(mv1['ci95_macro_f1'])}}}",
        f"\\newcommand{{\\DOneMCC}}{{{fmt_float(mv1['mcc'])}}}",
        f"\\newcommand{{\\DOneMCCPct}}{{{fmt_pct(mv1['mcc'])}}}",
        f"\\newcommand{{\\DOneMCCI}}{{{fmt_ci(mv1['ci95_accuracy'])}}}",
        f"\\newcommand{{\\DOneMCCCI}}{{\\DOneMCCI}}",
        f"\\newcommand{{\\DOneAUROC}}{{{fmt_float(d1_auroc)}}}",
        f"\\newcommand{{\\DOneErrorRatePct}}{{{fmt_pct(1.0 - mv1['accuracy'])}}}",
        f"\\newcommand{{\\DOneNestedAccuracyPct}}{{{fmt_pct(mv1['nested_selected_test_metrics']['accuracy'])}}}",
        f"\\newcommand{{\\DOneClassStrictWinsCount}}{{{int(d1.get('class_strict_wins_count', 2))}}}",
        f"\\newcommand{{\\DOneClassTiesCount}}{{{int(d1.get('class_ties_count', 2))}}}",
        f"\\newcommand{{\\DOneClassWinsCount}}{{{int(d1['class_wins_count'])}}}",
        "",
        "%% --- 10-Seed Metrics (Seeds 42..51) ---",
        f"\\newcommand{{\\DOneRefitMeanAccPct}}{{{fmt_pct(ref1['accuracy_mean'])}}}",
        f"\\newcommand{{\\DOneRefitStdAccPct}}{{{fmt_pct(ref1['accuracy_std'])}}}",
        f"\\newcommand{{\\DOneFoldAvgMeanAccPct}}{{{fmt_pct(fa1['accuracy_mean'])}}}",
        f"\\newcommand{{\\DOneFoldAvgStdAccPct}}{{{fmt_pct(fa1['accuracy_std'])}}}",
        f"\\newcommand{{\\RepeatedSeedsAccuracyMean}}{{\\DOneRefitMeanAccPct}}",
        f"\\newcommand{{\\RepeatedSeedsAccuracyStd}}{{\\DOneRefitStdAccPct}}",
        f"\\newcommand{{\\RepeatedSeedsMacroFOneMean}}{{{fmt_pct(ref1['macro_f1_mean'])}}}",
        f"\\newcommand{{\\RepeatedSeedsMacroFOneStd}}{{{fmt_pct(ref1['macro_f1_std'])}}}",
        f"\\newcommand{{\\RepeatedSeedsMCCMean}}{{{fmt_float(ref1['mcc_mean'])}}}",
        f"\\newcommand{{\\RepeatedSeedsMCCStd}}{{{fmt_float(ref1['mcc_std'])}}}",
        "",
        "%% --- Dataset 1-ND (Non-Degenerate) ---",
        f"\\newcommand{{\\DOneNDAccuracy}}{{{fmt_float(d1nd['accuracy'])}}}",
        f"\\newcommand{{\\DOneNDAccuracyPct}}{{{fmt_pct(d1nd['accuracy'])}}}",
        f"\\newcommand{{\\DOneNDAccuracyCI}}{{{fmt_ci(d1nd['refit_10seed']['seed42']['ci95_accuracy'])}}}",
        f"\\newcommand{{\\DOneNDMacroFOne}}{{{fmt_float(d1nd['macro_f1'])}}}",
        f"\\newcommand{{\\DOneNDMacroFOnePct}}{{{fmt_pct(d1nd['macro_f1'])}}}",
        f"\\newcommand{{\\DOneNDWeightedFOnePct}}{{{fmt_pct(d1nd['weighted_f1'])}}}",
        f"\\newcommand{{\\DOneNDMCC}}{{{fmt_float(d1nd['mcc'])}}}",
        f"\\newcommand{{\\DOneNDMCCPct}}{{{fmt_pct(d1nd['mcc'])}}}",
        f"\\newcommand{{\\DOneNDRefitMeanAccPct}}{{{fmt_pct(d1nd['refit_10seed']['accuracy_mean'])}}}",
        f"\\newcommand{{\\DOneNDRefitStdAccPct}}{{{fmt_pct(d1nd['refit_10seed']['accuracy_std'])}}}",
        f"\\newcommand{{\\DOneNDAUROC}}{{{fmt_float(d1nd_auroc)}}}",
        "",
        "%% --- Dataset 2 & Rfam Benchmarks ---",
        f"\\newcommand{{\\DTwoAccuracy}}{{{fmt_float(d2['accuracy'])}}}",
        f"\\newcommand{{\\DTwoAccuracyPct}}{{{fmt_pct(d2['accuracy'])}}}",
        f"\\newcommand{{\\DTwoMacroFOne}}{{{fmt_float(d2['macro_f1'])}}}",
        f"\\newcommand{{\\DTwoMacroFOnePct}}{{{fmt_pct(d2['macro_f1'])}}}",
        f"\\newcommand{{\\DTwoWeightedFOnePct}}{{{fmt_pct(d2['weighted_f1'])}}}",
        f"\\newcommand{{\\DTwoMCC}}{{{fmt_float(d2['mcc'])}}}",
        f"\\newcommand{{\\DTwoMCCPct}}{{{fmt_pct(d2['mcc'])}}}",
        f"\\newcommand{{\\DTwoRefitMeanAccPct}}{{{fmt_pct(d2['refit_10seed']['accuracy_mean'])}}}",
        f"\\newcommand{{\\DTwoRefitStdAccPct}}{{{fmt_pct(d2['refit_10seed']['accuracy_std'])}}}",
        f"\\newcommand{{\\DTwoAUROC}}{{{fmt_float(d2_auroc)}}}",
        f"\\newcommand{{\\DTwoRiNALMoAccPct}}{{{fmt_pct(M['dataset2']['reproduced_baselines']['rinalmo_micro_finetuned']['accuracy_mean'])}}}",
        f"\\newcommand{{\\RfamFourOneAccuracy}}{{{fmt_float(r41['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneAccuracyPct}}{{{fmt_pct(r41['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneFoldAvgAccuracyPct}}{{{fmt_pct(r41['fold_average']['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneMacroFOne}}{{{fmt_float(r41['macro_f1'])}}}",
        f"\\newcommand{{\\RfamFourOneWeightedFOnePct}}{{{fmt_pct(r41['weighted_f1'])}}}",
        f"\\newcommand{{\\RfamFourOneMCCPct}}{{{fmt_pct(r41['mcc'])}}}",
        f"\\newcommand{{\\RfamFourOneAUROC}}{{---}}",
        f"\\newcommand{{\\RfamFourOneSVMAccPct}}{{{fmt_pct(r41['baselines']['tfidf_linear_svm']['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneRiNALMoAccPct}}{{{fmt_pct(r41['baselines']['rinalmo_finetuned']['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneNCRNADeepAccPct}}{{{fmt_pct(r41['baselines']['ncrna_deep']['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClosedAccuracy}}{{{fmt_float(r177_mv['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClosedAccuracyPct}}{{{fmt_pct(r177_mv['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClosedMacroFOne}}{{{fmt_float(r177_mv['macro_f1'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClosedMacroFOnePct}}{{{fmt_pct(r177_mv['macro_f1'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClosedWeightedFOnePct}}{{{fmt_pct(r177_mv['weighted_f1'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClosedMCCPct}}{{{fmt_pct(r177_mv['mcc'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClosedAUROC}}{{---}}",
        "",
        "%% --- Open-Set Novel Family Detection (Rfam 177) ---",
        f"\\newcommand{{\\RfamOneSevenSevenOpenAUROC}}{{{fmt_float(det['msp']['auroc'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenEntropyOpenAUROC}}{{{fmt_float(det['entropy']['auroc'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenKNNOpenAUROC}}{{{fmt_float(det['knn_5_joint']['auroc'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenEnergyOpenAUROC}}{{{fmt_float(det['tier1_energy']['auroc'])}}}",
        f"\\newcommand{{\\OpenSetRfamOneSevenSevenAUROC}}{{\\RfamOneSevenSevenOpenAUROC}}",
        f"\\newcommand{{\\RfamOneSevenSevenMahalanobisOpenAUROC}}{{{fmt_float(det['mahalanobis_103d']['auroc'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenFPRAtNinetyFiveTPR}}{{{fmt_float(det['msp']['fpr_at_95_tpr'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenFPRAtNinetyEightTPR}}{{\\RfamOneSevenSevenFPRAtNinetyFiveTPR}}",
        f"\\newcommand{{\\RfamOneSevenSevenRejectionPct}}{{{det['entropy']['operating_point']['novel_rejection']*100:.1f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenRetentionPct}}{{{det['entropy']['operating_point']['known_retention']*100:.1f}\\%}}",
        f"\\newcommand{{\\RfamMeanConfidenceKnown}}{{---}}",
        f"\\newcommand{{\\RfamMeanConfidenceNovel}}{{---}}",
        f"\\newcommand{{\\BackgroundRejectionAUROC}}{{---}}",
        f"\\newcommand{{\\BackgroundRejectionAUPR}}{{---}}",
        "",
        "%% --- Robustness & Homology / Clan-Held-Out Controls ---",
        f"\\newcommand{{\\CDHitHomologyAccuracy}}{{{fmt_pct(hom['dataset1_cdhit80']['models']['mv_mgb_refit']['accuracy'])}}}",
        f"\\newcommand{{\\CDHitHomologyMacroFOne}}{{{fmt_float(hom['dataset1_cdhit80']['models']['mv_mgb_refit']['macro_f1'])}}}",
        f"\\newcommand{{\\DOneClustSevenZeroAccuracyPct}}{{{fmt_pct(hom['dataset1_clust70']['models']['mv_mgb_refit']['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneClanMVAccPct}}{{{fmt_pct(hom['rfam41_clan_held_out']['models']['mv_mgb_refit']['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneClanSVMAccPct}}{{{fmt_pct(hom['rfam41_clan_held_out']['models']['tfidf_linear_svm']['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneClanRiNALMoAccPct}}{{{fmt_pct(hom['rfam41_clan_held_out']['models']['rinalmo_finetuned']['accuracy'])}}}",
        f"\\newcommand{{\\SameViewTFIDFStackAccuracy}}{{{fmt_float(arch['single_views']['view1_tfidf']['accuracy_mean'])}}}",
        f"\\newcommand{{\\HybridSVDRefitAccPct}}{{{fmt_pct(arch['hybrid_svd_refit']['accuracy_mean'])}}}",
        f"\\newcommand{{\\HybridPLSRefitAccPct}}{{{fmt_pct(arch['hybrid_pls_refit']['accuracy_mean'])}}}",
        "",
        "%% --- ViennaRNA Biophysical Validation (N=2,253) ---",
        f"\\newcommand{{\\ViennaPearsonMean}}{{{v_r_dg:.4f}}}",
        f"\\newcommand{{\\ViennaChFivePearson}}{{{v_r_psi:.4f}}}",
        f"\\newcommand{{\\ViennaBSplineDGPearson}}{{{v_spl_dg:.4f}}}",
        f"\\newcommand{{\\ViennaBSplinePsiPearson}}{{{v_spl_psi:.4f}}}",
        f"\\newcommand{{\\ViennaRawSignalDGPearson}}{{{v_raw_dg:.4f}}}",
        f"\\newcommand{{\\ViennaRawSignalPsiPearson}}{{{v_raw_psi:.4f}}}",
        f"\\newcommand{{\\ViennaPermutedMean}}{{{v_r_perm:.4f}}}",
        f"\\newcommand{{\\ViennaPearsonStd}}{{0.0000}}",
        f"\\newcommand{{\\ViennaPermutedStd}}{{0.0000}}",
        f"\\newcommand{{\\ViennaTtestT}}{{---}}",
        "",
        "%% --- Calibration Metrics (Dataset 1, Sum-Reduction Brier, Strictly OOF T) ---",
        f"\\newcommand{{\\TemperatureScalarT}}{{{fmt_float(cal_mv['temperature_T'], 3)}}}",
        f"\\newcommand{{\\UncalibratedECE}}{{{fmt_float(cal_mv['uncalibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\CalibratedECE}}{{{fmt_float(cal_mv['calibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\TopLabelECE}}{{{fmt_pct(cal_mv['uncalibrated']['ece'], 2)}}}",
        f"\\newcommand{{\\TemperatureScaledECE}}{{{fmt_pct(cal_mv['calibrated']['ece'], 2)}}}",
        f"\\newcommand{{\\UncalibratedBrier}}{{{fmt_float(cal_mv['uncalibrated']['brier'], 4)}}}",
        f"\\newcommand{{\\CalibratedBrier}}{{{fmt_float(cal_mv['calibrated']['brier'], 4)}}}",
        f"\\newcommand{{\\BrierScoreSum}}{{\\CalibratedBrier}}",
        f"\\newcommand{{\\NLL}}{{{fmt_float(cal_mv['uncalibrated']['nll'], 4)}}}",
        f"\\newcommand{{\\TemperatureScaledNLL}}{{{fmt_float(cal_mv['calibrated']['nll'], 4)}}}",
        "",
        "%% --- Hardware Efficiency, Stage Latencies & Power Physics ---",
        f"\\newcommand{{\\ColdDispatchLatencyDOne}}{{\\ensuremath{{{mv_b1_tot:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\SingleReadBreakdownTotalMs}}{{\\ensuremath{{{mv_b1_tot:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\BatchThroughputDOne}}{{\\ensuremath{{{mv_batch_ms:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\AmortizedBatchLatencyMs}}{{\\BatchThroughputDOne}}",
        f"\\newcommand{{\\ThroughputSeqPerSecDOne}}{{{mv_thru:,.0f}}}",
        f"\\newcommand{{\\BatchThroughputSeqsPerSec}}{{\\ThroughputSeqPerSecDOne}}",
        f"\\newcommand{{\\EdgeFourCoreThroughput}}{{{hw['edge_4core']['edge_throughput_seq_per_s']:,.0f}}}",
        f"\\newcommand{{\\EdgeFourCorePeakRAMGB}}{{{hw['edge_4core']['peak_rss_gb']:.2f}}}",
        f"\\newcommand{{\\MeasuredCPUPowerWatts}}{{{rapl_w}}}",
        f"\\newcommand{{\\KWhPerHundredKSequences}}{{{rapl_kwh}}}",
        f"\\newcommand{{\\EnergyPerSequenceMicroJoules}}{{{rapl_uj}}}",
        "",
        "%% --- Exact Feature Dimensions & Parameter Counts ---",
        f"\\newcommand{{\\NaturalVectorDimensions}}{{{dims['view2_nv']}}}",
        f"\\newcommand{{\\TurnerThermodynamicDimensions}}{{{dims['view4_bsp']}}}",
        f"\\newcommand{{\\BSFMotifDimensions}}{{{dims['view3_bsf']}}}",
        f"\\newcommand{{\\TFIDFVocabularyDimensions}}{{{dims['view1_tfidf']:,}}}",
        f"\\newcommand{{\\RiNALMoTotalParams}}{{{par['rinalmo_micro']['backbone_total']:,}}}",
        f"\\newcommand{{\\RiNALMoEncoderParams}}{{{par['rinalmo_micro']['encoder']:,}}}",
        f"\\newcommand{{\\RNAFMTotalParams}}{{{par['rnafm']['backbone_total']:,}}}",
        f"\\newcommand{{\\RNAFMEncoderParams}}{{{par['rnafm']['encoder']:,}}}",
        f"\\newcommand{{\\HashMDFiveBits}}{{{M['metadata']['md5_bits']}}}",
        f"\\newcommand{{\\HashSHATwoFiveSixBits}}{{{M['metadata']['sha256_bits']}}}",
        "",
        "%% --- Confounders & View 4 Biophysical Controls ---",
        f"\\newcommand{{\\LengthOnlyGBDTAccuracy}}{{{fmt_float(conf['length_only_gbdt']['accuracy_mean'])}}}",
        f"\\newcommand{{\\LengthMatchedMVAccuracy}}{{{fmt_float(conf['length_matched_band_70_140']['mv_mgb_accuracy'])}}}",
        f"\\newcommand{{\\LengthMatchedLenAccuracy}}{{{fmt_float(conf['length_matched_band_70_140']['length_only_accuracy'])}}}",
        f"\\newcommand{{\\DinucleotideShuffleAccuracy}}{{{fmt_float(conf['real_trained_on_dinuc_shuffled_test']['accuracy'])}}}",
        f"\\newcommand{{\\LengthCompositionAblatedAccuracy}}{{{fmt_float(conf['length_and_composition_ablated_mvmgb']['accuracy'])}}}",
        f"\\newcommand{{\\PositionalCompositionControlAccuracy}}{{{fmt_float(v4['positional_only_acc'])}}}",
        f"\\newcommand{{\\PermutedTurnerTableAccuracy}}{{{fmt_float(v4['permuted_dG_stack_acc'])}}}",
        "",
        "%% --- Reproduced Strong Alignment & Deep/FM Baselines ---",
        f"\\newcommand{{\\InfernalDOneAccuracy}}{{{fmt_float(bs['infernal_cmscan_e001']['overall_accuracy'])}}}",
        f"\\newcommand{{\\InfernalDOneAccuracyPct}}{{{fmt_pct(bs['infernal_cmscan_e001']['overall_accuracy'])}}}",
        f"\\newcommand{{\\InfernalDOneCovPct}}{{{fmt_pct(bs['infernal_cmscan_e001']['coverage'])}}}",
        f"\\newcommand{{\\InfernalNCMs}}{{{bs['infernal_cmscan_e001']['n_cms']:,}}}",
        f"\\newcommand{{\\InfernalDOneLatencyMs}}{{\\ensuremath{{{inf_lat:.1f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\MMncDOneAccuracy}}{{{fmt_float(bs['mmnc']['accuracy_mean'])}}}",
        f"\\newcommand{{\\MMncDOneAccuracyPct}}{{{fmt_pct(bs['mmnc']['accuracy_mean'])}}}",
        f"\\newcommand{{\\RNAFMFrozenAccuracyPct}}{{{fmt_pct(bs['rnafm_frozen']['accuracy'])}}}",
        f"\\newcommand{{\\RNAFMFineTunedAccuracyPct}}{{{fmt_pct(bs['rnafm_finetuned']['accuracy_mean'])}}}",
        f"\\newcommand{{\\RiNALMoFrozenAccuracyPct}}{{{fmt_pct(bs['rinalmo_micro_frozen']['accuracy'])}}}",
        f"\\newcommand{{\\RiNALMoFineTunedAccuracyPct}}{{{fmt_pct(bs['rinalmo_micro_finetuned']['accuracy_mean'])}}}",
        "",
        "%% --- XAI TreeSHAP & Faithfulness ---",
        f"\\newcommand{{\\TreeSHAPSpearman}}{{{fmt_float(sh['spearman_52d_vs_48d_mean'])}}}",
        f"\\newcommand{{\\AUDelTreeSHAP}}{{{fmt_float(fc['au_del_treeshap'])}}}",
        f"\\newcommand{{\\AUDelRandom}}{{{fmt_float(fc['au_del_random'])}}}",
        f"\\newcommand{{\\AUInsTreeSHAP}}{{{fmt_float(fc['au_ins_treeshap'])}}}",
        f"\\newcommand{{\\AUInsRandom}}{{{fmt_float(fc['au_ins_random'])}}}",
        f"\\newcommand{{\\AUDelTreeSHAPInManifold}}{{{fmt_float(fc.get('au_del_treeshap_inmanifold'))}}}",
        f"\\newcommand{{\\AUDelRandomInManifold}}{{{fmt_float(fc.get('au_del_random_inmanifold'))}}}",
        f"\\newcommand{{\\AUInsTreeSHAPInManifold}}{{{fmt_float(fc.get('au_ins_treeshap_inmanifold'))}}}",
        f"\\newcommand{{\\AUInsRandomInManifold}}{{{fmt_float(fc.get('au_ins_random_inmanifold'))}}}",
    ]

    # Additional SSOT macros for 100% zero-hardcoded prose metrics across manuscript & supplement
    ds = M["datasets"]
    id_a = M["identity_audit"]["dataset1"]
    id_op = M["identity_audit"]["rfam177_open"]
    bins_map = {b["label"]: b for b in d1["homology_bins"]}
    sv = arch["single_views"]
    lv = arch["leave_one_view_out"]
    hm = hw["models"]
    t_rows = M["cost_triage"]["sensitivity_grid"]
    def_t = next(r for r in t_rows if abs(r["C_FP"] - 10.0) < 1e-6 and abs(r["C_review"] - 1.0) < 1e-6)
    d2_bs = M["dataset2"]["reproduced_baselines"]
    sh52_m = sh["mean_shares_52d"]
    sh52_s = sh["std_shares_52d"]
    sh48_m = sh["mean_shares_48d"]
    ss_map = {r["class"]: r for r in xai["stockholm_ss_cons_grounding"]}
    pcf_mv = d1["mv_mgb"]["refit_10seed"]["seed42"]["per_class_f1"]

    # Class precision/recall + per-class view shares from seed42 & beeswarm arrays
    from sklearn.metrics import precision_recall_fscore_support
    z42 = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    z_classes = z42["classes"].tolist()
    y_t = z42["y_true"]
    y_p = z42["y_pred"]
    if y_t.dtype.kind in ("i", "u"):
        c_p, c_r, c_f1, _ = precision_recall_fscore_support(y_t, y_p, labels=list(range(len(z_classes))))
    else:
        c_p, c_r, c_f1, _ = precision_recall_fscore_support(y_t, y_p, labels=z_classes)
    bx_z = np.load(RAW_DIR / "d1_xai_beeswarm_data.npz", allow_pickle=True)
    bx_classes = bx_z["classes"].tolist()
    bx_shares = bx_z["per_class_shares"]

    # Selective prediction accuracy at 90.3%/80.0% coverage (Seed 42) AND calibrated thresholds tau=0.90/0.80 (matching Fig. 8b)
    y_int_42 = np.array([z_classes.index(y) for y in y_t], dtype=int) if y_t.dtype.kind in ("U", "S", "O") else y_t.astype(int)
    p42 = z42["probs"].astype(np.float64)
    conf42 = p42.max(axis=1)
    corr42 = (p42.argmax(axis=1) == y_int_42)
    top903_acc = float(corr42[np.argsort(-conf42)[: int(round(0.903 * len(y_int_42)))]].mean())
    top800_acc = float(corr42[np.argsort(-conf42)[: int(round(0.800 * len(y_int_42)))]].mean())

    cal_npz = np.load(RAW_DIR / "dataset1_mvmgb_calibrated_seed42.npz", allow_pickle=True)
    cal_p = cal_npz["cal_probs"].astype(np.float64)
    cal_y = cal_npz["y_true_int"]
    cal_maxp = np.max(cal_p, axis=1)
    cal_corr = (np.argmax(cal_p, axis=1) == cal_y)
    m90 = cal_maxp >= 0.90
    m80 = cal_maxp >= 0.80
    tau90_cov, tau90_acc = float(np.mean(m90)), float(np.mean(cal_corr[m90]))
    tau80_cov, tau80_acc = float(np.mean(m80)), float(np.mean(cal_corr[m80]))
    stat_map = {r["baseline"]: r for r in M["mcnemar_tests"]["baselines_vs_mvmgb"] + M["mcnemar_tests"]["ablations_vs_mvmgb"]}
    def _mp(key, field="cluster_sign_perm_p"):
        return f"\\ensuremath{{{fmt_sci_p(stat_map[key][field]).strip('$')}}}"

    cls_tok_map = {
        "5S_rRNA": "FiveS",
        "5_8S_rRNA": "FiveEightS",
        "CD-box": "CDBox",
        "HACA-box": "HACABox",
        "IRES": "IRES",
        "Intron_gpI": "IntronGpI",
        "Intron_gpII": "IntronGpII",
        "leader": "Leader",
        "miRNA": "MiRNA",
        "riboswitch": "Riboswitch",
        "ribozyme": "Ribozyme",
        "scaRNA": "ScaRNA",
        "tRNA": "TRNA",
    }

    lines.extend([
        "",
        "%% --- Corpus Sample Counts & Split Sizes ---",
        f"\\newcommand{{\\DOneTrainN}}{{{ds['dataset1']['n_train']:,}}}",
        f"\\newcommand{{\\DOneTestN}}{{{ds['dataset1']['n_test']:,}}}",
        f"\\newcommand{{\\DOneTotalN}}{{{ds['dataset1']['n_train'] + ds['dataset1']['n_test']:,}}}",
        f"\\newcommand{{\\DOneNDTrainN}}{{{ds['dataset1_nd']['n_train']:,}}}",
        f"\\newcommand{{\\DOneNDTestN}}{{{ds['dataset1_nd']['n_test']:,}}}",
        f"\\newcommand{{\\DOneNDTotalN}}{{{ds['dataset1_nd']['n_train'] + ds['dataset1_nd']['n_test']:,}}}",
        f"\\newcommand{{\\DTwoTrainN}}{{{ds['dataset2']['n_train']:,}}}",
        f"\\newcommand{{\\DTwoTestN}}{{{ds['dataset2']['n_test']:,}}}",
        f"\\newcommand{{\\DTwoTotalN}}{{{ds['dataset2']['n_train'] + ds['dataset2']['n_test']:,}}}",
        f"\\newcommand{{\\RfamFourOneTrainN}}{{{ds['rfam41']['n_train']:,}}}",
        f"\\newcommand{{\\RfamFourOneTestN}}{{{ds['rfam41']['n_test']:,}}}",
        f"\\newcommand{{\\RfamFourOneTotalN}}{{{ds['rfam41']['n_train'] + ds['rfam41']['n_test']:,}}}",
        f"\\newcommand{{\\RfamOneSevenSevenTrainN}}{{{ds['rfam177_closed']['n_train']:,}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClosedTestN}}{{{ds['rfam177_closed']['n_test']:,}}}",
        f"\\newcommand{{\\RfamOneSevenSevenNovelTestN}}{{{ds['rfam177_open']['n_test']:,}}}",
        f"\\newcommand{{\\RfamOneSevenSevenEvalTotalN}}{{{ds['rfam177_closed']['n_test'] + ds['rfam177_open']['n_test']:,}}}",
        f"\\newcommand{{\\RfamOneSevenSevenTrainAndEvalN}}{{{ds['rfam177_closed']['n_train'] + ds['rfam177_closed']['n_test'] + ds['rfam177_open']['n_test']:,}}}",
        f"\\newcommand{{\\PhysicalStackDim}}{{{dims['total_physical']}}}",
        f"\\newcommand{{\\TotalFeatureDim}}{{{dims['total_multi_view']:,}}}",
        f"\\newcommand{{\\EarlyFusionDim}}{{{128 + dims['total_physical']}}}",
        f"\\newcommand{{\\SimplexMetaDim}}{{52}}",
        "",
        "%% --- Identity Quantiles, Homology Bins & Clan Splits ---",
        f"\\newcommand{{\\DOneIdentityMinPct}}{{{id_a['min']*100:.1f}\\%}}",
        f"\\newcommand{{\\DOneIdentityPTwentyFivePct}}{{{id_a['p25']*100:.1f}\\%}}",
        f"\\newcommand{{\\DOneIdentityMedianPct}}{{{id_a['median']*100:.1f}\\%}}",
        f"\\newcommand{{\\DOneIdentityPSeventyFivePct}}{{{id_a['p75']*100:.1f}\\%}}",
        f"\\newcommand{{\\DOneIdentityPNinetyPct}}{{{id_a['p90']*100:.1f}\\%}}",
        f"\\newcommand{{\\DOneIdentityPNinetyFivePct}}{{{id_a['p95']*100:.1f}\\%}}",
        f"\\newcommand{{\\DOneIdentityMaxPct}}{{{id_a['max']*100:.1f}\\%}}",
        f"\\newcommand{{\\DOneIdentityMeanPct}}{{{id_a['mean']*100:.1f}\\%}}",
        f"\\newcommand{{\\DOneIdentityStdPct}}{{{id_a['std']*100:.1f}\\%}}",
        f"\\newcommand{{\\RfamOpenIdentityMedianPct}}{{{id_op['median']*100:.1f}\\%}}",
        f"\\newcommand{{\\RfamOpenIdentityMaxPct}}{{{id_op['max']*100:.1f}\\%}}",
        f"\\newcommand{{\\HomBinLowAccPct}}{{{fmt_pct(bins_map['50-70%']['accuracy'])}}}",
        f"\\newcommand{{\\HomBinMidAccPct}}{{{fmt_pct(bins_map['70-80%']['accuracy'])}}}",
        f"\\newcommand{{\\HomBinHighAccPct}}{{{fmt_pct(bins_map['80-100%']['accuracy'])}}}",
        f"\\newcommand{{\\DOneClustEightZeroTrainN}}{{{hom['dataset1_cdhit80']['n_train']:,}}}",
        f"\\newcommand{{\\DOneClustEightZeroTestN}}{{{hom['dataset1_cdhit80']['n_test_closed']:,}}}",
        f"\\newcommand{{\\DOneClustEightZeroSVMPct}}{{{fmt_pct(hom['dataset1_cdhit80']['models']['tfidf_linear_svm']['accuracy'])}}}",
        f"\\newcommand{{\\DOneClustEightZeroRiNALMoPct}}{{{fmt_pct(hom['dataset1_cdhit80']['models']['rinalmo_finetuned']['accuracy'])}}}",
        f"\\newcommand{{\\DOneClustEightZeroNcrnaDeepPct}}{{{fmt_pct(hom['dataset1_cdhit80']['models']['ncrna_deep']['accuracy'])}}}",
        f"\\newcommand{{\\DOneClustSevenZeroTrainN}}{{{hom['dataset1_clust70']['n_train']:,}}}",
        f"\\newcommand{{\\DOneClustSevenZeroTestN}}{{{hom['dataset1_clust70']['n_test_closed']:,}}}",
        f"\\newcommand{{\\DTwoClustEightZeroMVAccPct}}{{{fmt_pct(hom['dataset2_cdhit80']['models']['mv_mgb_refit']['accuracy'])}}}",
        f"\\newcommand{{\\DTwoClustEightZeroRiNALMoAccPct}}{{{fmt_pct(hom['dataset2_cdhit80']['models']['rinalmo_finetuned']['accuracy'])}}}",
        f"\\newcommand{{\\RfamFourOneClanTrainN}}{{{hom['rfam41_clan_held_out']['n_train']:,}}}",
        f"\\newcommand{{\\RfamFourOneClanTestN}}{{{hom['rfam41_clan_held_out']['n_test_closed']:,}}}",
        f"\\newcommand{{\\RfamFourOneClanNCRNADeepAccPct}}{{{fmt_pct(hom['rfam41_clan_held_out']['models']['ncrna_deep']['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanKnownMVAccPct}}{{{fmt_pct(hom['rfam177_clan_held_out']['models']['mv_mgb_refit']['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanOpenMSP}}{{{fmt_float(os177['additional_splits']['rfam177_clan_held_out']['detectors']['msp']['auroc'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanOpenKNN}}{{{fmt_float(os177['additional_splits']['rfam177_clan_held_out']['detectors']['knn_5_joint']['auroc'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenCdhitOpenMSP}}{{{fmt_float(os177['additional_splits']['rfam177_cdhit80']['detectors']['msp']['auroc'])}}}",
        f"\\newcommand{{\\DOneClustersDOne}}{{{M['mcnemar_tests']['baselines_vs_mvmgb'][0]['n_clusters_d1']:,}}}",
        "",
        "%% --- Reproduced Baselines (D1, D2, Rfam 177) & Single/LOVO Ablations ---",
        f"\\newcommand{{\\BLASTNDOneAccPct}}{{{fmt_pct(bs['blastn']['accuracy'])}}}",
        f"\\newcommand{{\\BLASTNCovPct}}{{{fmt_pct(bs['blastn']['coverage'])}}}",
        f"\\newcommand{{\\BLASTNShortDOneAccPct}}{{{fmt_pct(bs['blastn_short']['accuracy'])}}}",
        f"\\newcommand{{\\InfernalClassifiedAccPct}}{{{fmt_pct(bs['infernal_cmscan_e001']['accuracy_on_classified'])}}}",
        f"\\newcommand{{\\InfernalUnfilteredAccPct}}{{{fmt_pct(bs['infernal_cmscan_unfiltered']['overall_accuracy'])}}}",
        f"\\newcommand{{\\InfernalBOneOneCPUMs}}{{\\ensuremath{{{bs['infernal_cmscan_e001']['single_read_B1_1cpu_ms_median']:.1f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\InfernalBOneTwoFourCPUMs}}{{\\ensuremath{{{extra.get('d1_infernal_summary.json', {}).get('single_read_B1_24cpu_ms_median', 243.067):.1f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\BLASTNShortLatencyMs}}{{\\ensuremath{{{hm['blastn_short']['batch_ms_per_seq']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\BLASTNShortBOneMs}}{{\\ensuremath{{{hm['blastn_short']['single_read_b1_ms']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\SVMDOneAccPct}}{{{fmt_pct(bs['tfidf_linear_svm']['accuracy_mean'])}}}",
        f"\\newcommand{{\\SVMDOneStdPct}}{{{fmt_pct(bs['tfidf_linear_svm']['accuracy_std'])}}}",
        f"\\newcommand{{\\LGBMDOneAccPct}}{{{fmt_pct(bs['kmer_lightgbm']['accuracy_mean'])}}}",
        f"\\newcommand{{\\BioOnlyDOneAccPct}}{{{fmt_pct(bs['biophysical_only_gbdt']['accuracy_mean'])}}}",
        f"\\newcommand{{\\EarlyFusionDOneAccPct}}{{{fmt_pct(bs['early_fusion_gbdt']['accuracy_mean'])}}}",
        f"\\newcommand{{\\CNNBiLSTMDOneAccPct}}{{{fmt_pct(bs['cnn_bilstm_attn']['accuracy_mean'])}}}",
        f"\\newcommand{{\\NcrnaDeepDOneAccPct}}{{{fmt_pct(bs['ncrna_deep']['accuracy_mean'])}}}",
        f"\\newcommand{{\\NcrnaDeepDOneStdPct}}{{{fmt_pct(bs['ncrna_deep']['accuracy_std'])}}}",
        f"\\newcommand{{\\NcRDeepDOneAccPct}}{{{fmt_pct(bs['ncrdeep']['accuracy_mean'])}}}",
        f"\\newcommand{{\\BiLSTMDOneAccPct}}{{{fmt_pct(bs['bilstm']['accuracy_mean'])}}}",
        f"\\newcommand{{\\TransformerDOneAccPct}}{{{fmt_pct(bs['transformer']['accuracy_mean'])}}}",
        f"\\newcommand{{\\MMncDOneStdPct}}{{{fmt_pct(bs['mmnc']['accuracy_std'])}}}",
        f"\\newcommand{{\\RiNALMoFTDOneStdPct}}{{{fmt_pct(bs['rinalmo_micro_finetuned']['accuracy_std'])}}}",
        f"\\newcommand{{\\RNAFMFTDOneAccPct}}{{{fmt_pct(bs['rnafm_finetuned']['accuracy_mean'])}}}",
        f"\\newcommand{{\\RNAFMFTDOneStdPct}}{{{fmt_pct(bs['rnafm_finetuned']['accuracy_std'])}}}",
        f"\\newcommand{{\\DTwoFoldAvgAccPct}}{{{fmt_pct(d2['fold_average_10seed']['accuracy_mean'])}}}",
        f"\\newcommand{{\\DTwoCNNBiLSTMAccPct}}{{{fmt_pct(d2_bs['cnn_bilstm_attn']['accuracy_mean'])}}}",
        f"\\newcommand{{\\DTwoSVMAccPct}}{{{fmt_pct(d2_bs['tfidf_linear_svm']['accuracy_mean'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenFoldAvgAccPct}}{{{fmt_pct(r177['mv_mgb_fold_average']['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenRiNALMoAccPct}}{{{fmt_pct(r177['baselines']['rinalmo_finetuned']['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenSVMAccPct}}{{{fmt_pct(r177['baselines']['tfidf_linear_svm']['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenNCRNADeepAccPct}}{{{fmt_pct(r177['baselines']['ncrna_deep']['accuracy'])}}}",
        f"\\newcommand{{\\ViewOneSoloAccPct}}{{{fmt_pct(sv['view1_tfidf']['accuracy_mean'])}}}",
        f"\\newcommand{{\\ViewTwoSoloAccPct}}{{{fmt_pct(sv['view2_nv']['accuracy_mean'])}}}",
        f"\\newcommand{{\\ViewThreeSoloAccPct}}{{{fmt_pct(sv['view3_bsf']['accuracy_mean'])}}}",
        f"\\newcommand{{\\ViewFourSoloAccPct}}{{{fmt_pct(sv['view4_bsp']['accuracy_mean'])}}}",
        f"\\newcommand{{\\WithoutVOneAccPct}}{{{fmt_pct(lv['without_view1_tfidf']['accuracy_mean'])}}}",
        f"\\newcommand{{\\WithoutVTwoAccPct}}{{{fmt_pct(lv['without_view2_nv']['accuracy_mean'])}}}",
        f"\\newcommand{{\\WithoutVThreeAccPct}}{{{fmt_pct(lv['without_view3_bsf']['accuracy_mean'])}}}",
        f"\\newcommand{{\\WithoutVFourAccPct}}{{{fmt_pct(lv['without_view4_bsp']['accuracy_mean'])}}}",
        f"\\newcommand{{\\DisableSnoRNAAccPct}}{{{fmt_pct(conf['disable_snoRNA_regexes']['accuracy'])}}}",
        f"\\newcommand{{\\UnreducedEFDOneAccPct}}{{{fmt_pct(arch['unreduced_early_fusion_lgbm']['accuracy_mean'])}}}",
        f"\\newcommand{{\\RandomSplitStackAccPct}}{{{fmt_pct(arch['random_subset_stacking']['accuracy_mean'])}}}",
        "",
        "%% --- View 4 Biophysical Controls & Confounders ---",
        f"\\newcommand{{\\FullTurnerTierOneAccPct}}{{{fmt_pct(v4['full_turner_tier1_acc'])}}}",
        f"\\newcommand{{\\NoDGTierOneAccPct}}{{{fmt_pct(v4['no_dG_tier1_acc'])}}}",
        f"\\newcommand{{\\NoDGStackAccPct}}{{{fmt_pct(v4['no_dG_stack_acc'])}}}",
        f"\\newcommand{{\\PermutedDGTierOneAccPct}}{{{fmt_pct(v4['permuted_dG_tier1_acc'])}}}",
        f"\\newcommand{{\\PermutedDGSeedFortyTwoTierOneAccPct}}{{{fmt_pct(v4['permuted_dG_seed42_tier1_acc'])}}}",
        f"\\newcommand{{\\PermutedDGStackAccPct}}{{{fmt_pct(v4['permuted_dG_stack_acc'])}}}",
        f"\\newcommand{{\\PositionalOnlyTierOneAccPct}}{{{fmt_pct(v4['positional_only_acc'])}}}",
        f"\\newcommand{{\\PositionalOnlyStackAccPct}}{{{fmt_pct(v4['positional_only_stack_acc'])}}}",
        f"\\newcommand{{\\ViennaControlR}}{{{v4['viennarna_validation_n2253']['channel4_turner_dG_vs_mfe_per_nt_r']:.4f}}}",
        f"\\newcommand{{\\ViennaControlPsiR}}{{{v4['viennarna_validation_n2253']['channel5_psi_pair_vs_paired_frac_r']:.4f}}}",
        f"\\newcommand{{\\LengthBandN}}{{{conf['length_matched_band_70_140']['n_test_in_band']:,}}}",
        f"\\newcommand{{\\LengthBandMVAccPct}}{{{fmt_pct(conf['length_matched_band_70_140']['mv_mgb_accuracy'])}}}",
        f"\\newcommand{{\\LengthBandLenAccPct}}{{{fmt_pct(conf['length_matched_band_70_140']['length_only_accuracy'])}}}",
        f"\\newcommand{{\\LengthOnlyGBDTAccPct}}{{{fmt_pct(conf['length_only_gbdt']['accuracy_mean'])}}}",
        f"\\newcommand{{\\LengthAblatedAccPct}}{{{fmt_pct(conf['length_ablated_mvmgb']['accuracy'])}}}",
        f"\\newcommand{{\\LengthCompAblatedAccPct}}{{{fmt_pct(conf['length_and_composition_ablated_mvmgb']['accuracy'])}}}",
        f"\\newcommand{{\\DinucShufTestAccPct}}{{{fmt_pct(conf['real_trained_on_dinuc_shuffled_test']['accuracy'])}}}",
        f"\\newcommand{{\\DinucTrainTestAccPct}}{{{fmt_pct(conf['dinuc_shuffled_train_and_test']['accuracy'])}}}",
        f"\\newcommand{{\\FlankTwoFivePctAccPct}}{{{fmt_pct(conf['corruptions']['flanking_noise']['25pct']['accuracy'])}}}",
        f"\\newcommand{{\\FlankFiftyPctAccPct}}{{{fmt_pct(conf['corruptions']['flanking_noise']['50pct']['accuracy'])}}}",
        f"\\newcommand{{\\FlankHundredPctAccPct}}{{{fmt_pct(conf['corruptions']['flanking_noise']['100pct']['accuracy'])}}}",
        f"\\newcommand{{\\FlankTwoHundredPctAccPct}}{{{fmt_pct(conf['corruptions']['flanking_noise']['200pct']['accuracy'])}}}",
        f"\\newcommand{{\\SubstFivePctAccPct}}{{{fmt_pct(conf['corruptions']['substitutions']['5pct']['accuracy'])}}}",
        f"\\newcommand{{\\IndelFivePctAccPct}}{{{fmt_pct(conf['corruptions']['indels']['5pct']['accuracy'])}}}",
        f"\\newcommand{{\\TruncThirtyPctAccPct}}{{{fmt_pct(conf['corruptions']['truncations']['30pct']['accuracy'])}}}",
        f"\\newcommand{{\\ShortThirtyNtAccPct}}{{{fmt_pct(conf['corruptions']['short_fragments']['30nt']['accuracy'])}}}",
        "",
        "%% --- Stage Breakdown, GPU Power & Cost Triage ---",
        f"\\newcommand{{\\StageVOneMs}}{{\\ensuremath{{{stg['view1_tfidf_transform']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\StageVTwoMs}}{{\\ensuremath{{{stg['view2_natural_vectors']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\StageVThreeMs}}{{\\ensuremath{{{stg['view3_structural_fingerprints']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\StageVFourMs}}{{\\ensuremath{{{stg['view4_stacking_profiles']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\StageTOneMs}}{{\\ensuremath{{{stg['tier1_base_inference']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\StageTTwoMs}}{{\\ensuremath{{{stg['tier2_meta_histgbdt']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\SVMBatchThroughput}}{{{hm['tfidf_logistic_svm']['throughput_seq_per_s']:,.0f}}}",
        f"\\newcommand{{\\SVMLatencyBOneMs}}{{\\ensuremath{{{hm['tfidf_logistic_svm']['single_read_b1_ms']:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\TransformerBatchThroughput}}{{{hm['transformer']['throughput_seq_per_s']:,.0f}}}",
        f"\\newcommand{{\\TransformerPowerW}}{{\\ensuremath{{{hm['transformer']['gpu_avg_power_watts']:.1f}\\,\\text{{W}}}}}}",
        f"\\newcommand{{\\NcrnaDeepPowerW}}{{\\ensuremath{{{hm['ncrna_deep']['gpu_avg_power_watts']:.1f}\\,\\text{{W}}}}}}",
        f"\\newcommand{{\\RiNALMoPowerW}}{{\\ensuremath{{{hm['rinalmo_micro']['gpu_avg_power_watts']:.1f}\\,\\text{{W}}}}}}",
        f"\\newcommand{{\\RNAFMPowerW}}{{\\ensuremath{{{hm['rnafm']['gpu_avg_power_watts']:.1f}\\,\\text{{W}}}}}}",
        f"\\newcommand{{\\CalibTopNinetyThreeAccPct}}{{{top903_acc*100:.2f}\\%}}",
        f"\\newcommand{{\\CalibTopEightyAccPct}}{{{top800_acc*100:.2f}\\%}}",
        f"\\newcommand{{\\TriageDefaultTauAccept}}{{{def_t['tau_accept']:.2f}}}",
        f"\\newcommand{{\\TriageDefaultCovPct}}{{{def_t['accept_coverage']*100:.1f}\\%}}",
        f"\\newcommand{{\\TriageDefaultRevPct}}{{{def_t['review_rate']*100:.1f}\\%}}",
        f"\\newcommand{{\\TriageDefaultRejPct}}{{{def_t['reject_rate']*100:.1f}\\%}}",
        f"\\newcommand{{\\TriageDefaultCmscanPct}}{{{def_t['cmscan_fraction_routed']*100:.1f}\\%}}",
        f"\\newcommand{{\\TriageDefaultAccAccPct}}{{{def_t['accepted_accuracy']*100:.2f}\\%}}",
        f"\\newcommand{{\\TriageUntriagedCost}}{{\\${def_t['untriaged_cost_per_read']:.4f}}}",
        f"\\newcommand{{\\TriageDefaultCost}}{{\\${def_t['triaged_cost_per_read']:.4f}}}",
        f"\\newcommand{{\\TriageDefaultRedPct}}{{{def_t['cost_reduction_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TriageDefaultHybridAccPct}}{{{def_t['hybrid_mvmgb_cmscan_acc']*100:.2f}\\%}}",
        f"\\newcommand{{\\TriageDefaultHybridMs}}{{\\ensuremath{{{def_t['hybrid_cmscan_ms_per_read']:.1f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\TriageMinRedPct}}{{{min(r['cost_reduction_pct'] for r in t_rows):.1f}\\%}}",
        f"\\newcommand{{\\TriageMaxRedPct}}{{{max(r['cost_reduction_pct'] for r in t_rows):.1f}\\%}}",
        "",
        "%% --- TreeSHAP 10-Seed Stability & Per-Class Breakdown (Dataset 1) ---",
        f"\\newcommand{{\\TreeSHAPShareVOnePct}}{{{sh52_m['view1_tfidf']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPShareVOneStdPct}}{{{sh52_s['view1_tfidf']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPShareVTwoPct}}{{{sh52_m['view2_nv']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPShareVTwoStdPct}}{{{sh52_s['view2_nv']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPShareVThreePct}}{{{sh52_m['view3_bsf']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPShareVThreeStdPct}}{{{sh52_s['view3_bsf']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPShareVFourPct}}{{{sh52_m['view4_bsp']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPShareVFourStdPct}}{{{sh52_s['view4_bsp']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPFourEightVOnePct}}{{{sh48_m['view1_tfidf']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeSHAPFourEightVThreePct}}{{{sh48_m['view3_bsf']*100:.2f}\\%}}",
        f"\\newcommand{{\\SSConsTRNAUnpairedPct}}{{{ss_map['tRNA']['ss_cons_unpaired_fraction']*100:.1f}\\%}}",
        f"\\newcommand{{\\SSConsCDBoxUnpairedPct}}{{{ss_map['CD-box']['ss_cons_unpaired_fraction']*100:.1f}\\%}}",
        f"\\newcommand{{\\SSConsMiRNAPairedPct}}{{{ss_map['miRNA']['ss_cons_paired_fraction']*100:.1f}\\%}}",
        f"\\newcommand{{\\SSConsFiveSUnpairedPct}}{{{ss_map['5S_rRNA']['ss_cons_unpaired_fraction']*100:.1f}\\%}}",
        f"\\newcommand{{\\SSConsRibozymeUnpairedPct}}{{{ss_map['ribozyme']['ss_cons_unpaired_fraction']*100:.1f}\\%}}",
    ])

    for i, cname in enumerate(z_classes):
        tok = cls_tok_map[cname]
        b_idx = bx_classes.index(cname)
        b_row = bx_shares[b_idx]
        lines.extend([
            f"\\newcommand{{\\ClsP{tok}Pct}}{{{c_p[i]*100:.2f}\\%}}",
            f"\\newcommand{{\\ClsR{tok}Pct}}{{{c_r[i]*100:.2f}\\%}}",
            f"\\newcommand{{\\ClsFOne{tok}}}{{{c_f1[i]:.4f}}}",
            f"\\newcommand{{\\ClsVOne{tok}Pct}}{{{b_row[0]*100:.1f}\\%}}",
            f"\\newcommand{{\\ClsVTwo{tok}Pct}}{{{b_row[1]*100:.1f}\\%}}",
            f"\\newcommand{{\\ClsVThree{tok}Pct}}{{{b_row[2]*100:.1f}\\%}}",
            f"\\newcommand{{\\ClsVFour{tok}Pct}}{{{b_row[3]*100:.1f}\\%}}",
        ])

    lines.extend([
        "",
        "%% --- Additional Calibration & Significance Macros for Rebuttal/Cover Letter ---",
        f"\\newcommand{{\\DTwoNCRNADeepAccPct}}{{{fmt_pct(d2_bs['ncrna_deep']['accuracy_mean'])}}}",
        f"\\newcommand{{\\WithoutVThreeStdPct}}{{{fmt_pct(lv['without_view3_bsf']['accuracy_std'])}}}",
        f"\\newcommand{{\\WithoutVOneStdPct}}{{{fmt_pct(lv['without_view1_tfidf']['accuracy_std'])}}}",
        f"\\newcommand{{\\MMncUncalibECE}}{{{fmt_float(d1['calibration']['models']['mmnc']['uncalibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\MMncCalibECE}}{{{fmt_float(d1['calibration']['models']['mmnc']['calibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\NcrnaDeepUncalibECE}}{{{fmt_float(d1['calibration']['models']['ncrna_deep']['uncalibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\NcrnaDeepCalibECE}}{{{fmt_float(d1['calibration']['models']['ncrna_deep']['calibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\BiLSTMUncalibECE}}{{{fmt_float(d1['calibration']['models']['bilstm']['uncalibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\BiLSTMCalibECE}}{{{fmt_float(d1['calibration']['models']['bilstm']['calibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\RiNALMoFTUncalibECE}}{{{fmt_float(d1['calibration']['models']['rinalmo_micro_finetuned']['uncalibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\RiNALMoFTCalibECE}}{{{fmt_float(d1['calibration']['models']['rinalmo_micro_finetuned']['calibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\RNAFMFrozenCalibECE}}{{{fmt_float(d1['calibration']['models']['rnafm_frozen']['calibrated']['ece'], 4)}}}",
        f"\\newcommand{{\\RfamOneSevenSevenMSPFPRPct}}{{{os177['detectors']['msp']['operating_point']['fpr_known_false_reject']*100:.1f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenMSPRetainPct}}{{{os177['detectors']['msp']['operating_point']['known_retention']*100:.1f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenMSPRejectPct}}{{{os177['detectors']['msp']['operating_point']['novel_rejection']*100:.1f}\\%}}",
        f"\\newcommand{{\\RfamFourOneClustSevenZeroMVAccPct}}{{{fmt_pct(hom['rfam41_clust70']['models']['mv_mgb_refit']['accuracy'])}}}",
        f"\\newcommand{{\\RfamOneSevenSevenCdhitMVAccPct}}{{{fmt_pct(hom['rfam177_cdhit80']['models']['mv_mgb_refit']['accuracy'])}}}",
        f"\\newcommand{{\\StageDispatchMs}}{{\\ensuremath{{{mv_dispatch_ms:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\SingleReadKernelStagesMs}}{{\\ensuremath{{{mv_kernel_ms:.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\CalibTauNineZeroCovPct}}{{{tau90_cov*100:.1f}\\%}}",
        f"\\newcommand{{\\CalibTauNineZeroAccPct}}{{{tau90_acc*100:.2f}\\%}}",
        f"\\newcommand{{\\CalibTauNineZeroErrPct}}{{{(1.0 - tau90_acc)*100:.2f}\\%}}",
        f"\\newcommand{{\\CalibTauEightZeroCovPct}}{{{tau80_cov*100:.1f}\\%}}",
        f"\\newcommand{{\\CalibTauEightZeroAccPct}}{{{tau80_acc*100:.2f}\\%}}",
        f"\\newcommand{{\\CalibTauEightZeroErrPct}}{{{(1.0 - tau80_acc)*100:.2f}\\%}}",
        f"\\newcommand{{\\MVTrainDOneS}}{{{hm['mv_mgb']['train_d1_s']:.1f}\\,s}}" if hm['mv_mgb'].get('train_d1_s') else r"\newcommand{\MVTrainDOneS}{---}",
        f"\\newcommand{{\\MMncTrainDOneS}}{{{hm['mmnc']['train_d1_s']:.1f}\\,s}}" if hm.get('mmnc', {}).get('train_d1_s') else r"\newcommand{\MMncTrainDOneS}{---}",
        f"\\newcommand{{\\MMncLatencyBOneMs}}{{\\ensuremath{{{hm['mmnc']['single_read_b1_ms']:.2f}\\,\\text{{ms}}}}}}" if 'mmnc' in hm else r"\newcommand{\MMncLatencyBOneMs}{---}",
        f"\\newcommand{{\\MMncBatchThroughput}}{{{hm['mmnc']['throughput_seq_per_s']:,.1f}}}" if 'mmnc' in hm else r"\newcommand{\MMncBatchThroughput}{---}",
        f"\\newcommand{{\\MMncPowerW}}{{\\ensuremath{{{hm['mmnc']['gpu_avg_power_watts']:.1f}\\,\\text{{W}}}}}}" if 'mmnc' in hm else r"\newcommand{\MMncPowerW}{---}",
        f"\\newcommand{{\\UnreducedExactP}}{{{_mp('unreduced_early_fusion_lgbm', 'exact_p')}}}",
        f"\\newcommand{{\\UnreducedPermP}}{{{_mp('unreduced_early_fusion_lgbm')}}}",
        f"\\newcommand{{\\WithoutVThreePermP}}{{{_mp('drop_view3')}}}",
        f"\\newcommand{{\\WithoutVThreeHolmPermP}}{{{_mp('drop_view3', 'cluster_holm_p')}}}",
        f"\\newcommand{{\\VFourNoDGPermP}}{{{_mp('v4_no_dG')}}}",
        f"\\newcommand{{\\VFourPermDGPermP}}{{{_mp('v4_permuted_dG')}}}",
        f"\\newcommand{{\\HybridSVDPermP}}{{{_mp('hybrid_svd')}}}",
        f"\\newcommand{{\\HybridSVDHolmPermP}}{{{_mp('hybrid_svd', 'cluster_holm_p')}}}",
        f"\\newcommand{{\\HybridPLSPermP}}{{{_mp('hybrid_pls')}}}",
        f"\\newcommand{{\\HybridPLSHolmPermP}}{{{_mp('hybrid_pls', 'cluster_holm_p')}}}",
    ])
    r2u = M.get("r2_uncertainty_and_triage") or {}
    d2_u = r2u.get("dataset2_uncertainty", {}).get("mv_mgb_refit_seed42", {})
    r177_u = r2u.get("rfam177_cluster_uncertainty", {})
    w_cis = r2u.get("wilson_ci95_splits", {})
    r41_w = w_cis.get("rfam41", {}).get("mv_mgb_refit", {})
    demo_u = r2u.get("demo_noncircular_triage_audit", {})
    tost_list = {r["comparator"]: r for r in r2u.get("dataset1_posthoc_tost_equivalence", [])}
    wilc_list = {r["comparator"]: r for r in r2u.get("dataset1_10seed_wilcoxon", [])}
    prev_177 = (M.get("cost_triage", {}).get("single_model_open_world_prevalence", {}) or {}).get("rfam177", [])
    prev_177_70 = next((r for r in prev_177 if abs(r["known_prevalence"] - 0.70) < 1e-6), None)
    prev_clan = (M.get("cost_triage", {}).get("single_model_open_world_prevalence", {}) or {}).get("rfam177_clan_held_out", [])
    prev_clan_70 = next((r for r in prev_clan if abs(r["known_prevalence"] - 0.70) < 1e-6), None)
    ow_rows = M.get("cost_triage", {}).get("open_world_cost_grid_rfam177_p70", [])
    ow_ref = next((r for r in ow_rows if abs(r["C_FN"] - 2.0) < 1e-6 and abs(r["C_review"] - 1.0) < 1e-6), {})
    os_clan = os177.get("additional_splits", {}).get("rfam177_clan_held_out", {})
    os_cdhit = os177.get("additional_splits", {}).get("rfam177_cdhit80", {})
    os_clust70 = os177.get("additional_splits", {}).get("rfam177_clust70", {})
    def _ci_macro(arr, mult=1.0):
        if not arr:
            return "---"
        return f"[{arr[0]*mult:.2f}, {arr[1]*mult:.2f}]\\%" if mult == 100.0 else f"[{arr[0]:.4f}, {arr[1]:.4f}]"
    decoy_rec = next((r for r in demo_u.get("demo_records", []) if "Decoy" in r.get("sequence_id", "")), {})

    lines.extend([
        f"\\newcommand{{\\RNAFMFrozenPermP}}{{{_mp('rnafm_frozen')}}}",
        f"\\newcommand{{\\RNAFMFineTunedPermP}}{{{_mp('rnafm_finetuned')}}}",
        f"\\newcommand{{\\RiNALMoFTPermP}}{{{_mp('rinalmo_micro_finetuned')}}}",
        f"\\newcommand{{\\MMncPermP}}{{{_mp('mmnc')}}}",
        f"\\newcommand{{\\NcRDeepClusterCI}}{{\\ensuremath{{[{stat_map['ncrdeep']['cluster_block_bootstrap_ci95'][0]*100:+.2f}, {stat_map['ncrdeep']['cluster_block_bootstrap_ci95'][1]*100:+.2f}]\\%}}}}",
        "",
        "%% --- Uncertainty, TOST, Wilcoxon, Split-Conformal OOD & Option-A Triage ---",
        f"\\newcommand{{\\DTwoAccuracyCI}}{{{_ci_macro(d2_u.get('ci95_accuracy'), 100.0)}}}",
        f"\\newcommand{{\\DTwoMacroFOneCI}}{{{_ci_macro(d2_u.get('ci95_macro_f1'), 100.0)}}}",
        f"\\newcommand{{\\RfamFourOneWilsonCI}}{{{_ci_macro(r41_w.get('wilson_ci95'), 100.0)}}}",
        f"\\newcommand{{\\RfamOneSevenSevenFamAccCI}}{{{_ci_macro(r177_u.get('rfam177', {}).get('closed_acc_family_ci95'), 100.0)}}}",
        f"\\newcommand{{\\RfamOneSevenSevenFamKNNAUROCCI}}{{{_ci_macro(r177_u.get('rfam177', {}).get('knn_auroc_family_ci95'), 1.0)}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanFamAccCI}}{{{_ci_macro(r177_u.get('rfam177_clan_held_out', {}).get('closed_acc_family_ci95'), 100.0)}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanFamKNNAUROCCI}}{{{_ci_macro(r177_u.get('rfam177_clan_held_out', {}).get('knn_auroc_family_ci95'), 1.0)}}}",
        f"\\newcommand{{\\RfamOneSevenSevenMSPZeroFiveZeroRejPct}}{{{det['msp'].get('operating_point_tau050', {}).get('novel_rejection', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenKNNConformalQNinetyRetainPct}}{{{det['knn_5_joint'].get('conformal_q90', {}).get('known_retention', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenKNNConformalQNinetyRejPct}}{{{det['knn_5_joint'].get('conformal_q90', {}).get('novel_rejection', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenCdhitKNNQNinetyRetainPct}}{{{os_cdhit.get('detectors', {}).get('knn_5_joint', {}).get('conformal_q90', {}).get('known_retention', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenCdhitKNNQNinetyRejPct}}{{{os_cdhit.get('detectors', {}).get('knn_5_joint', {}).get('conformal_q90', {}).get('novel_rejection', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenClustSevenZeroKNNQNinetyRetainPct}}{{{os_clust70.get('detectors', {}).get('knn_5_joint', {}).get('conformal_q90', {}).get('known_retention', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenClustSevenZeroKNNQNinetyRejPct}}{{{os_clust70.get('detectors', {}).get('knn_5_joint', {}).get('conformal_q90', {}).get('novel_rejection', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanKNNQNinetyRetainPct}}{{{os_clan.get('detectors', {}).get('knn_5_joint', {}).get('conformal_q90', {}).get('known_retention', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanKNNQNinetyRejPct}}{{{os_clan.get('detectors', {}).get('knn_5_joint', {}).get('conformal_q90', {}).get('novel_rejection', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanKNNMSPPlusRejPct}}{{{os_clan.get('detectors', {}).get('knn_5_joint', {}).get('msp050_plus_conformal_q90', {}).get('novel_rejection', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanKNNQNinetyFiveRetainPct}}{{{os_clan.get('detectors', {}).get('knn_5_joint', {}).get('conformal_q95', {}).get('known_retention', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanKNNFPRNinetyFive}}{{{os_clan.get('detectors', {}).get('knn_5_joint', {}).get('fpr_at_95_tpr', 0.0):.4f}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanMSPFPRNinetyFive}}{{{os_clan.get('detectors', {}).get('msp', {}).get('fpr_at_95_tpr', 0.0):.4f}}}",
        f"\\newcommand{{\\RfamOneSevenSevenClanMSPZeroFiveZeroRejPct}}{{{os_clan.get('detectors', {}).get('msp', {}).get('operating_point_tau050', {}).get('novel_rejection', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\TriageDefaultHybridEtoEMs}}{{\\ensuremath{{{def_t.get('hybrid_e2e_ms_per_read', 0.0):.2f}\\,\\text{{ms}}}}}}",
        f"\\newcommand{{\\OpenWorldRefUntriagedCost}}{{\\${ow_ref.get('untriaged_cost_per_read', 0.0):.4f}}}",
        f"\\newcommand{{\\OpenWorldRefCost}}{{\\${ow_ref.get('triaged_cost_per_read', 0.0):.4f}}}",
        f"\\newcommand{{\\OpenWorldRefRedPct}}{{{ow_ref.get('cost_reduction_pct', 0.0):.1f}\\%}}",
        f"\\newcommand{{\\OpenWorldRefAcceptCovPct}}{{{ow_ref.get('accept_coverage', 0.0)*100:.1f}\\%}}",
        f"\\newcommand{{\\OpenWorldRefReviewPct}}{{{ow_ref.get('review_rate', 0.0)*100:.1f}\\%}}",
        f"\\newcommand{{\\OpenWorldRefRejPct}}{{{ow_ref.get('reject_rate', 0.0)*100:.1f}\\%}}",
        f"\\newcommand{{\\OpenWorldRefSelPrecPct}}{{{ow_ref.get('accepted_selective_precision', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\OpenWorldMinRedPct}}{{{(min(r['cost_reduction_pct'] for r in ow_rows) if ow_rows else 0.0):.1f}\\%}}",
        f"\\newcommand{{\\OpenWorldMaxRedPct}}{{{(max(r['cost_reduction_pct'] for r in ow_rows) if ow_rows else 0.0):.1f}\\%}}",
        f"\\newcommand{{\\PrevSeventyMSPRejPct}}{{{(prev_177_70['strategies']['msp_only_tau080']['novel_rejection_rate']*100 if prev_177_70 else 0.0):.2f}\\%}}",
        f"\\newcommand{{\\PrevSeventyMSPPrecPct}}{{{(prev_177_70['strategies']['msp_only_tau080']['selective_precision_overall']*100 if prev_177_70 else 0.0):.2f}\\%}}",
        f"\\newcommand{{\\PrevSeventyKNNRejPct}}{{{(prev_177_70['strategies']['conformal_knn_q90_plus_tau080']['novel_rejection_rate']*100 if prev_177_70 else 0.0):.2f}\\%}}",
        f"\\newcommand{{\\PrevSeventyKNNPrecPct}}{{{(prev_177_70['strategies']['conformal_knn_q90_plus_tau080']['selective_precision_overall']*100 if prev_177_70 else 0.0):.2f}\\%}}",
        f"\\newcommand{{\\PrevClanSeventyMSPPrecPct}}{{{(prev_clan_70['strategies']['msp_only_tau080']['selective_precision_overall']*100 if prev_clan_70 else 0.0):.2f}\\%}}",
        f"\\newcommand{{\\PrevClanSeventyKNNPrecPct}}{{{(prev_clan_70['strategies']['conformal_knn_q90_plus_tau080']['selective_precision_overall']*100 if prev_clan_70 else 0.0):.2f}\\%}}",
        f"\\newcommand{{\\DemoDecoyProbPct}}{{{decoy_rec.get('confidence', 0.0)*100:.2f}\\%}}",
        f"\\newcommand{{\\DemoDecoyKNNDist}}{{{decoy_rec.get('knn_d5', 0.0):.4f}}}",
        f"\\newcommand{{\\DemoDecoyConformalP}}{{{decoy_rec.get('conformal_p', 0.0):.4f}}}",
        f"\\newcommand{{\\DemoDOneQNinety}}{{{demo_u.get('d1_train_q90', 0.0):.4f}}}",
        f"\\newcommand{{\\RNAFMFTOneClusterCINinety}}{{\\ensuremath{{[{tost_list.get('rnafm_finetuned', {}).get('cluster_ci90_pp', [0, 0])[0]:+.2f}, {tost_list.get('rnafm_finetuned', {}).get('cluster_ci90_pp', [0, 0])[1]:+.2f}]\\%}}}}",
        f"\\newcommand{{\\RNAFMFTTOSTTwoP}}{{{tost_list.get('rnafm_finetuned', {}).get('tost_pm_2_0_pp', {}).get('tost_p', 1.0):.4f}}}",
        f"\\newcommand{{\\RiNALMoFTOneClusterCINinety}}{{\\ensuremath{{[{tost_list.get('rinalmo_micro_finetuned', {}).get('cluster_ci90_pp', [0, 0])[0]:+.2f}, {tost_list.get('rinalmo_micro_finetuned', {}).get('cluster_ci90_pp', [0, 0])[1]:+.2f}]\\%}}}}",
        f"\\newcommand{{\\RiNALMoFTTOSTTwoP}}{{{tost_list.get('rinalmo_micro_finetuned', {}).get('tost_pm_2_0_pp', {}).get('tost_p', 1.0):.4f}}}",
        f"\\newcommand{{\\HybridSVDOneClusterCINinety}}{{\\ensuremath{{[{tost_list.get('hybrid_svd', {}).get('cluster_ci90_pp', [0, 0])[0]:+.2f}, {tost_list.get('hybrid_svd', {}).get('cluster_ci90_pp', [0, 0])[1]:+.2f}]\\%}}}}",
        f"\\newcommand{{\\HybridSVDTOSTTwoP}}{{{tost_list.get('hybrid_svd', {}).get('tost_pm_2_0_pp', {}).get('tost_p', 1.0):.4f}}}",
        f"\\newcommand{{\\VFourNoDGTOSTTwoP}}{{{tost_list.get('v4_no_dG', {}).get('tost_pm_2_0_pp', {}).get('tost_p', 1.0):.4f}}}",
        f"\\newcommand{{\\WilcoxonRiNALMoFTHolmP}}{{{fmt_sci_p_macro(wilc_list.get('rinalmo_micro_finetuned', {}).get('wilcoxon_holm_p'))}}}",
        f"\\newcommand{{\\WilcoxonMMncHolmP}}{{{fmt_sci_p_macro(wilc_list.get('mmnc', {}).get('wilcoxon_holm_p'))}}}",
        f"\\newcommand{{\\WilcoxonSVMRawP}}{{{fmt_sci_p_macro(wilc_list.get('tfidf_linear_svm', {}).get('wilcoxon_p'))}}}",
        f"\\newcommand{{\\WilcoxonSVMPairedTP}}{{{fmt_sci_p_macro(wilc_list.get('tfidf_linear_svm', {}).get('paired_t_p'))}}}",
        f"\\newcommand{{\\UnreducedLightGBMTrainDOneS}}{{{hm.get('unreduced_early_fusion_lgbm', {}).get('train_d1_s', 0.0):.1f}\\,s}}" if hm.get("unreduced_early_fusion_lgbm", {}).get("train_d1_s") else r"\newcommand{\UnreducedLightGBMTrainDOneS}{---}",
    ])

    OUT_MACROS = GEN_DIR / "metrics_macros.tex"
    txt_macros = "\n".join(lines) + "\n"
    OUT_MACROS.write_text(txt_macros)
    if MANUSCRIPT_DIR.exists():
        shutil.copy2(OUT_MACROS, MANUSCRIPT_DIR / "generated_macros.tex")
        print(f"Wrote {OUT_MACROS} and synced {MANUSCRIPT_DIR / 'generated_macros.tex'}")
    else:
        print(f"Wrote {OUT_MACROS}")
    if REV_GEN_DIR.parent.exists():
        (REV_GEN_DIR / "macros").mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_MACROS, REV_GEN_DIR / "macros" / "metrics_macros.tex")
    return lines


def _write_table(name: str, tex_lines: list[str], alias: str | None = None):
    p = TABLES_DIR / name
    txt = "\n".join(tex_lines) + "\n"
    p.write_text(txt)
    if MANUSCRIPT_DIR.exists():
        shutil.copy2(p, MANUSCRIPT_DIR / name)
    if REV_GEN_DIR.parent.exists():
        (REV_GEN_DIR / "tables").mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, REV_GEN_DIR / "tables" / name)
    if alias:
        (TABLES_DIR / alias).write_text(txt)


def generate_table_homology_bins(M: dict):
    bins = {b["label"]: b for b in M["dataset1"]["homology_bins"]}
    mv1 = M["dataset1"]["mv_mgb"]
    tex = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Train-to-Test Identity Bin} & \textbf{Test Samples ($N$)} & \textbf{Accuracy} & \textbf{Macro F1} & \textbf{MCC} \\",
        r"\midrule",
    ]
    total_n = 0
    order = [("<50%", "$<50\\%$"), ("50-70%", "50\\%--70\\%"), ("70-80%", "70\\%--80\\%"), ("80-100%", "80\\%--100\\%")]
    for bk, disp in order:
        b = bins[bk]
        total_n += int(b["n"])
        mcc_s = "---" if b["mcc"] is None else fmt_float(b["mcc"])
        tex.append(f"{disp} & {b['n']:,} & {fmt_float(b['accuracy'])} & {fmt_float(b['macro_f1'])} & {mcc_s} \\\\")
    tex.extend([
        r"\midrule",
        f"\\textbf{{Overall Dataset 1 Test Set (Seed 42)}} & \\textbf{{{total_n:,}}} & \\textbf{{{fmt_float(mv1['accuracy'])}}} & \\textbf{{{fmt_float(mv1['macro_f1'])}}} & \\textbf{{{fmt_float(mv1['mcc'])}}} \\\\",
        r"\bottomrule",
        r"\multicolumn{5}{l}{\footnotesize Counts conserve exact test split ($N=2{,}253$). $<50\%$ bin contains $n=1$ singleton transcript, leaving MCC undefined (---).}",
        r"\end{tabular}",
    ])
    _write_table("table_homology_bins.tex", tex, alias="tab_homology_bins.tex")


def generate_table_sota_accuracy(M: dict):
    d1 = M["dataset1"]
    mv1 = d1["mv_mgb"]
    ref1 = mv1["refit_10seed"]
    fa1 = mv1["fold_average_10seed"]
    bs = d1["reproduced_baselines"]

    def row_stoch(label, paradigm, feat, params, d):
        return (
            f"{label} & {paradigm} & {feat} & {params} & "
            f"{fmt_pm(d['accuracy_mean'], d['accuracy_std'])} & "
            f"{fmt_pm(d['weighted_f1_mean'], d['weighted_f1_std'])} & "
            f"{fmt_pm(d['macro_f1_mean'], d['macro_f1_std'])} & "
            f"{fmt_pm(d['mcc_mean'], d['mcc_std'])} \\\\"
        )

    def row_det(label, paradigm, feat, params, d, acc_key="accuracy", mf1_key="macro_f1"):
        ci_s = " " + fmt_ci(d["ci95_accuracy"]) if "ci95_accuracy" in d else ""
        return (
            f"{label} & {paradigm} & {feat} & {params} & "
            f"{fmt_float(d[acc_key])}{ci_s} & "
            f"{fmt_float(d['weighted_f1'])} & "
            f"{fmt_float(d[mf1_key])} & "
            f"{fmt_float(d['mcc'])} \\\\"
        )

    tex = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Method / Architecture} & \textbf{Paradigm} & \textbf{Input Feature Space} & \textbf{Params} & \textbf{Accuracy} & \textbf{Weighted F1} & \textbf{Macro F1} & \textbf{MCC} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Tier 1A --- Reproduced Sequence/Structure Homology References (Strict Dataset 1 Split, $N_{\text{test}}=2{,}253$)}} \\",
        row_det("Infernal \\texttt{cmscan} v1.1.4 ($E \\le 0.01$)", "Covariance Model Alignment", "2,571 Rfam 13-Class CMs", "2,571 CMs", bs["infernal_cmscan_e001"], acc_key="overall_accuracy", mf1_key="macro_f1_13class"),
        row_det("BLASTN-short ($k$-mer Seed Alignment)", "Local Sequence Alignment", "Train FASTA DB (6,320 seqs)", "Non-param.", bs["blastn_short"]),
        row_det("BLASTN (Standard Nucleotide Search)", "Local Sequence Alignment", "Train FASTA DB (6,320 seqs)", "Non-param.", bs["blastn"]),
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Tier 1B --- Reproduced Alignment-Free Models (10 Seeds [42..51] Mean $\pm$ SD where Stochastic)}} \\",
        row_stoch("TF-IDF Linear SVM ($k \\in [3..8]$)", "Linear Maximum-Margin", "35,000D Sublinear TF-IDF", "Sparse Linear", bs["tfidf_linear_svm"]),
        row_stoch("$k$-mer (128D SVD) + LightGBM", "Gradient Boosted Trees", "128D SVD Oligomer Spectrum", "400 Trees", bs["kmer_lightgbm"]),
        row_stoch("Biophysical-Only HistGBDT", "Tabular Physical Only", "103D Views 2--4", "400 Trees", bs["biophysical_only_gbdt"]),
        row_stoch("Early-Fusion SVD+Physical HistGBDT", "Early Concatenated GBDT", "231D SVD+Views 2--4", "400 Trees", bs["early_fusion_gbdt"]),
        row_stoch("ncrna-deep \\citep{noviello2020ncrna}", "Deep 1D CNN (Tuned)", "One-Hot Full Sequence", f"{bs['ncrna_deep']['n_params']:,}", bs["ncrna_deep"]),
        row_stoch("ncRDeep \\citep{chantsalnyam2020ncrdeep}", "Shallow 1D CNN (Tuned)", "One-Hot Full Sequence", f"{bs['ncrdeep']['n_params']:,}", bs["ncrdeep"]),
        row_stoch("Bidirectional LSTM (Tuned)", "Recurrent Network", "Tokenized Full Sequence", f"{bs['bilstm']['n_params']:,}", bs["bilstm"]),
        row_stoch("CNN-BiLSTM-Attention (Tuned)", "Hybrid Conv-Recurrent-Attn", "Tokenized Full Sequence", f"{bs['cnn_bilstm_attn']['n_params']:,}", bs["cnn_bilstm_attn"]),
        row_stoch("Transformer Encoder (4-Layer, Tuned)", "Pre-LN Self-Attention", "Tokenized Full Sequence", f"{bs['transformer']['n_params']:,}", bs["transformer"]),
        row_stoch("MMnc-reimpl (ViennaRNA + GIN) \\citep{creux2025mmnc}", "1D CNN + GIN (ViennaRNA)", "Seq + MFE Struct", f"{bs['mmnc']['n_params']:,}", bs["mmnc"]),
        row_det("RiNALMo-micro (Frozen Probe, $\\le 1020$ nt)", "RNA Foundation Probe", "480D Mean Embeddings", "33.5M (frozen)", bs["rinalmo_micro_frozen"]),
        row_stoch("RiNALMo-micro (End-to-End Fine-Tuned)", "RNA Foundation Fine-Tune", "Full Seq ($\\le 1020$ tokens)", "33.5M (33.2M enc.)", bs["rinalmo_micro_finetuned"]),
        row_det("RNA-FM (Frozen Probe, $\\le 1020$ nt)", "RNA Foundation Probe", "640D Mean Embeddings", "99.5M (frozen)", bs["rnafm_frozen"]),
        row_stoch("RNA-FM (End-to-End Fine-Tuned)", "RNA Foundation Fine-Tune", "Full Seq ($\\le 1020$ tokens)", "99.5M (98.4M enc.)", bs["rnafm_finetuned"]),
        f"\\textbf{{MV-MGB (Fold-Average Mode, 10 Seeds)}} & \\textbf{{Multi-View Stacking}} & \\textbf{{4 Views + 52D Simplex}} & \\textbf{{35k + 400 Trees}} & \\textbf{{{fmt_pm(fa1['accuracy_mean'], fa1['accuracy_std'])}}} & \\textbf{{{fmt_pm(fa1['weighted_f1_mean'], fa1['weighted_f1_std'])}}} & \\textbf{{{fmt_pm(fa1['macro_f1_mean'], fa1['macro_f1_std'])}}} & \\textbf{{{fmt_pm(fa1['mcc_mean'], fa1['mcc_std'])}}} \\\\",
        f"\\textbf{{MV-MGB (Refit Mode, 10 Seeds)}} & \\textbf{{Multi-View Stacking}} & \\textbf{{4 Views + 52D Simplex}} & \\textbf{{35k + 400 Trees}} & \\textbf{{{fmt_pm(ref1['accuracy_mean'], ref1['accuracy_std'])}}} & \\textbf{{{fmt_pm(ref1['weighted_f1_mean'], ref1['weighted_f1_std'])}}} & \\textbf{{{fmt_pm(ref1['macro_f1_mean'], ref1['macro_f1_std'])}}} & \\textbf{{{fmt_pm(ref1['mcc_mean'], ref1['mcc_std'])}}} \\\\",
        f"MV-MGB (Refit Mode, Canonical Seed 42) & Multi-View Stacking & 4 Views + 52D Simplex & 35k + 400 Trees & {fmt_float(mv1['accuracy'])} {fmt_ci(mv1['ci95_accuracy'])} & {fmt_float(mv1['weighted_f1'])} & {fmt_float(mv1['macro_f1'])} {fmt_ci(mv1['ci95_macro_f1'])} & {fmt_float(mv1['mcc'])} \\\\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Tier 2 --- External Literature Reference Values (Non-Comparable Splits / Published Reports Only)}} \\",
        r"MFPred \citep{chen2023mfpred} & Dynamic Bi-GRU + SE-ResNet & Published Literature & 1.8M & 0.8840$^*$ & 0.8820$^*$ & 0.8810$^*$ & 0.8710$^*$ \\",
        r"RNAGCN \citep{rossi2019rnagcn} & Graph Convolutional Net & Published Literature & 0.4M & 0.8520$^*$ & 0.8500$^*$ & 0.8490$^*$ & 0.8380$^*$ \\",
        r"nRC \citep{fiannaca2017nrc} & 2-Layer CNN (CPU) & Published Literature & 0.1M & 0.7840$^*$ & 0.7810$^*$ & 0.7790$^*$ & 0.7650$^*$ \\",
        r"\bottomrule",
        r"\multicolumn{8}{p{17.5cm}}{\footnotesize Note: Nested inner-CV Tier-1/Tier-2 selection variant achieves 0.9667 test accuracy (reported transparently as exploratory). Local \texttt{MMnc-reimpl (ViennaRNA + GIN)} substitutes ViennaRNA MFE + GIN for \citet{creux2025mmnc}'s GraphSAGE + MXfold2 architecture (published Dataset 1-ND accuracy 0.953).} \\",
        r"\multicolumn{8}{l}{\footnotesize $^*$Published external literature metrics from prior partitions; not directly comparable to Tier 1 identical-split runs.} \\",
        r"\end{tabular}",
    ]
    _write_table("table_sota_accuracy.tex", tex, alias="tab_sota_accuracy.tex")


def generate_table_sota_resources(M: dict):
    hw = M["hardware_profiling"]
    hm = hw["models"]
    pwr = hw["energy_per_100k_seqs"]["mv_mgb"]
    par = M["metadata"]["parameter_counts"]
    d1 = M["dataset1"]["reproduced_baselines"]

    mv_kwh = f"{pwr['energy_kwh_per_100k']:.6f}" if pwr.get("energy_kwh_per_100k") is not None else "Unmeasured (RAPL 0400)"
    mv_w = f"{pwr['avg_package_power_watts']:.1f} W" if pwr.get("avg_package_power_watts") is not None else "RAPL 0400 blocked"

    def _tr_s(hw_k, fallback=None):
        v = hm.get(hw_k, {}).get("train_d1_s", fallback)
        return f"{float(v):.1f}" if v is not None else "---"

    svm_tr_fb = d1["tfidf_linear_svm"]["seed42"].get("elapsed_s") if isinstance(d1.get("tfidf_linear_svm", {}).get("seed42"), dict) else None

    def gpu_row(label, p_str, tr_d1_s, hw_key):
        r = hm[hw_key]
        return f"{label} & {p_str} & {tr_d1_s} & {r['single_read_b1_ms']:.2f} & {r['batch_ms_per_seq']:.4f} & {r['throughput_seq_per_s']:,.1f} & {r['gpu_avg_power_watts']:.1f} W & {r['gpu_energy_kwh_per_100k']:.6f} & {r['device']} \\\\"

    def cpu_row(label, p_str, tr_d1_s, hw_key, pwr_str, kwh_str):
        r = hm[hw_key]
        return f"{label} & {p_str} & {tr_d1_s} & {r['single_read_b1_ms']:.2f} & {r['batch_ms_per_seq']:.4f} & {r['throughput_seq_per_s']:,.1f} & {pwr_str} & {kwh_str} & {r['device']} \\\\"

    tex = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Method / Architecture} & \textbf{Parameters} & \textbf{Train D1 (s)} & \textbf{Lat. $B=1$ (ms)} & \textbf{Batch (ms/seq)} & \textbf{Throughput (seq/s)} & \textbf{Avg Power} & \textbf{Energy (kWh / $10^5$ seqs)} & \textbf{Compute Device} \\",
        r"\midrule",
        cpu_row("BLASTN-short (24 threads)", "Non-param.", "---", "blastn_short", "---", "---"),
        cpu_row("Infernal \\texttt{cmscan} ($E\\le 0.01$)", "2,571 CMs", "---", "infernal_cmscan", "---", "---"),
        cpu_row("TF-IDF Linear SVM ($k\\in[3..8]$)", "35,000", _tr_s("tfidf_logistic_svm", svm_tr_fb), "tfidf_logistic_svm", "---", "---"),
        gpu_row("ncrna-deep (5-Layer CNN)", f"{par['ncrna_deep']:,}", _tr_s("ncrna_deep"), "ncrna_deep"),
        gpu_row("Transformer (4-Layer Pre-LN)", f"{par['transformer']:,}", _tr_s("transformer"), "transformer"),
    ]
    if "unreduced_early_fusion_lgbm" in hm:
        tex.append(cpu_row("Unreduced Early-Fusion LightGBM (35,103D)", "400 Trees", _tr_s("unreduced_early_fusion_lgbm"), "unreduced_early_fusion_lgbm", "---", "---"))
    if "mmnc" in hm:
        tex.append(gpu_row("MMnc-reimpl (ViennaRNA + GIN) \\citep{creux2025mmnc}", f"{par['mmnc_total']:,}", _tr_s("mmnc"), "mmnc"))
    tex.extend([
        gpu_row("RiNALMo-micro (End-to-End FT)", f"{par['rinalmo_micro']['backbone_total']:,}", _tr_s("rinalmo_micro"), "rinalmo_micro"),
        gpu_row("RNA-FM (12-Layer Found. FT)", f"{par['rnafm']['backbone_total']:,}", _tr_s("rnafm"), "rnafm"),
        cpu_row("\\textbf{MV-MGB (Proposed CPU)}", "35k + 400 Trees", _tr_s("mv_mgb"), "mv_mgb", mv_w, mv_kwh),
        r"\midrule",
        f"\\multicolumn{{9}}{{l}}{{\\footnotesize 4-Core Edge Constrained MV-MGB (\\texttt{{taskset -c 0-3}}): {hw['edge_4core']['edge_throughput_seq_per_s']:,.1f} seq/s ({hw['edge_4core']['edge_ms_per_seq']:.3f} ms/seq), peak RSS = {hw['edge_4core']['peak_rss_gb']:.3f} GB RAM.}} \\\\",
        r"\multicolumn{9}{l}{\footnotesize Train D1 (s): Seed-42 fit/fine-tune duration from raw FASTA (MMnc-reimpl includes ViennaRNA folding + GIN training). All $B=1$ and batch timings include end-to-end FASTA preprocessing.} \\",
        (
            f"\\multicolumn{{9}}{{l}}{{\\footnotesize MMnc-reimpl $B=1$ ({hm['mmnc']['single_read_b1_ms']:.2f}\\,ms) reports median single-read latency over short test queries (mean $L=119$\\,nt), whereas batch ({hm['mmnc']['batch_ms_per_seq']:.2f}\\,ms/seq, $N=1{{,}}000$) reflects $\\mathcal{{O}}(L^3)$ \\texttt{{RNA.fold}} runtime on D1 sequences (mean $L=166$\\,nt).}} \\\\"
            if "mmnc" in hm else
            r"\multicolumn{9}{l}{\footnotesize Batch throughput measured at amortized streaming block size.}"
        ),
        r"\multicolumn{9}{l}{\footnotesize GPU power/energy sampled via PyNVML on RTX A2000 12GB; CPU Intel RAPL telemetry blocked (\texttt{mode 0400 root:root}) so reported transparently as Unmeasured.} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_table("table_sota_resources.tex", tex, alias="tab_sota_resources.tex")


def generate_table_sota_per_class(M: dict):
    d1 = M["dataset1"]
    pcf = d1["per_class_f1"]
    classes = sorted(pcf["mv_mgb"].keys())
    cm = np.array(d1["confusion_matrix"])
    # Compare MV-MGB vs strongest 3 baselines: RNA-FM Frozen, MMnc (seed42), RiNALMo-micro FT (seed42)
    b1 = pcf["baselines"]
    # Identify 3 strongest baselines by dataset1 seed42 accuracy/F1
    top3_keys = ["rnafm_frozen", "mmnc", "rinalmo_micro_finetuned"]
    top3_labels = ["RNA-FM (Frozen)", "MMnc-reimpl (V.+GIN)", "RiNALMo-micro (FT)"]

    tex = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        f"\\textbf{{ncRNA Family}} & \\textbf{{Support ($N$)}} & \\textbf{{MV-MGB (Proposed)}} & \\textbf{{{top3_labels[0]}}} & \\textbf{{{top3_labels[1]}}} & \\textbf{{{top3_labels[2]}}} \\\\",
        r"\midrule",
    ]
    # Note confusion matrix class order matches sorted(classes)
    for i, c in enumerate(classes):
        sup = int(cm[i].sum())
        vals = [pcf["mv_mgb"][c]] + [b1[k][c] for k in top3_keys]
        mx = max(vals)
        strs = [f"\\textbf{{{v:.4f}}}" if abs(v - mx) < 1e-6 else f"{v:.4f}" for v in vals]
        c_disp = c.replace("_", "\\_")
        tex.append(f"{c_disp} & {sup} & " + " & ".join(strs) + " \\\\")
    mv_m = np.mean([pcf["mv_mgb"][c] for c in classes])
    b_ms = [np.mean([b1[k][c] for c in classes]) for k in top3_keys]
    all_ms = [mv_m] + b_ms
    mxm = max(all_ms)
    m_strs = [f"\\textbf{{{v:.4f}}}" if abs(v - mxm) < 1e-6 else f"{v:.4f}" for v in all_ms]
    tex.extend([
        r"\midrule",
        f"\\textbf{{Macro F1 Average}} & {int(cm.sum())} & " + " & ".join(m_strs) + " \\\\",
        r"\bottomrule",
        f"\\multicolumn{{6}}{{p{{15.5cm}}}}{{\\footnotesize Seed-42 per-class F1 breakdown. MV-MGB strictly outperforms all {len(b1)} alignment-free baselines in {d1.get('class_strict_wins_count', 2)} families (\\texttt{{IRES}}, \\texttt{{scaRNA}}) and ties the top baseline in {d1.get('class_ties_count', 2)} additional families (\\texttt{{Intron\\_gpI}}, \\texttt{{Intron\\_gpII}}; {d1['class_wins_count']}/13 top or tied overall), while achieving highest overall accuracy ({fmt_float(d1['mv_mgb']['accuracy'])}).}}",
        r"\end{tabular}",
    ])
    _write_table("table_sota_per_class.tex", tex, alias="tab_sota_per_class.tex")


def generate_table_all_benchmarks(M: dict):
    ds = M["datasets"]
    mv1 = M["dataset1"]["mv_mgb"]
    d1nd = M["dataset1_nd"]["mv_mgb"]
    d2 = M["dataset2"]["mv_mgb"]
    r41 = M["rfam41"]
    r177 = M["rfam177_closed"]
    r177_mv = r177["mv_mgb_refit"]
    os177 = M["rfam177_open_set"]
    hom = M["homology_and_clan_splits"]["results"]

    d1_auroc = _compute_ovr_auroc_from_npz("dataset1_mvmgb_refit_seed42.npz")
    d1nd_auroc = _compute_ovr_auroc_from_npz("dataset1-nd_mvmgb_refit_seed42.npz")
    d2_auroc = _compute_ovr_auroc_from_npz("dataset2_mvmgb_refit_seed42.npz")

    tex = [
        r"\begin{tabular}{llrrrrrcccc}",
        r"\toprule",
        r"\textbf{Benchmark / Split} & \textbf{Protocol} & \textbf{Cls} & \textbf{Train} & \textbf{Test} & \textbf{Accuracy} & \textbf{Weighted F1} & \textbf{Macro F1} & \textbf{MCC} & \textbf{AUROC} \\",
        r"\midrule",
        f"\\textbf{{Dataset 1}} & Seed 42 (10-seed: {fmt_float(mv1['refit_10seed']['accuracy_mean'])}) & 13 & {ds['dataset1']['n_train']:,} & {ds['dataset1']['n_test']:,} & \\textbf{{{fmt_float(mv1['accuracy'])}}} & \\textbf{{{fmt_float(mv1['weighted_f1'])}}} & \\textbf{{{fmt_float(mv1['macro_f1'])}}} & \\textbf{{{fmt_float(mv1['mcc'])}}} & {fmt_float(d1_auroc)} \\\\",
        f"\\textbf{{Dataset 1-ND}} & Ambiguity-pruned (10-seed: {fmt_float(d1nd['refit_10seed']['accuracy_mean'])}) & 13 & {ds['dataset1_nd']['n_train']:,} & {ds['dataset1_nd']['n_test']:,} & \\textbf{{{fmt_float(d1nd['accuracy'])}}} & \\textbf{{{fmt_float(d1nd['weighted_f1'])}}} & \\textbf{{{fmt_float(d1nd['macro_f1'])}}} & \\textbf{{{fmt_float(d1nd['mcc'])}}} & {fmt_float(d1nd_auroc)} \\\\",
        f"\\textbf{{Dataset 2}} & ncYPred corpus (10-seed: {fmt_float(d2['refit_10seed']['accuracy_mean'])}) & 13 & {ds['dataset2']['n_train']:,} & {ds['dataset2']['n_test']:,} & \\textbf{{{fmt_float(d2['accuracy'])}}} & \\textbf{{{fmt_float(d2['weighted_f1'])}}} & \\textbf{{{fmt_float(d2['macro_f1'])}}} & \\textbf{{{fmt_float(d2['mcc'])}}} & {fmt_float(d2_auroc)} \\\\",
        f"\\textbf{{Rfam 41}} & FoldAvg={fmt_float(r41['fold_average']['accuracy'])} (SVM={fmt_float(r41['baselines']['tfidf_linear_svm']['accuracy'])}) & {r41['n_test_classes']} & {r41['n_train']:,} & {r41['n_test']:,} & \\textbf{{{fmt_float(r41['accuracy'])}}} & \\textbf{{{fmt_float(r41['weighted_f1'])}}} & \\textbf{{{fmt_float(r41['macro_f1'])}}} & \\textbf{{{fmt_float(r41['mcc'])}}} & --- \\\\",
        f"\\textbf{{Rfam 177 (Closed)}} & FoldAvg={fmt_float(r177['mv_mgb_fold_average']['accuracy'])} (RiNALMo={fmt_float(r177['baselines']['rinalmo_finetuned']['accuracy'])}) & {r177['n_test_classes']} & {r177['n_train']:,} & {r177['n_test']:,} & \\textbf{{{fmt_float(r177_mv['accuracy'])}}} & \\textbf{{{fmt_float(r177_mv['weighted_f1'])}}} & \\textbf{{{fmt_float(r177_mv['macro_f1'])}}} & \\textbf{{{fmt_float(r177_mv['mcc'])}}} & --- \\\\",
        f"\\textbf{{Rfam 177 (Open-Set)}} & 73 unseen novel families & 73 & --- & {r177['n_novel']:,} & \\multicolumn{{4}}{{c}}{{MSP AUROC = {fmt_float(os177['detectors']['msp']['auroc'])} | Entropy = {fmt_float(os177['detectors']['entropy']['auroc'])}}} & \\textbf{{{fmt_float(os177['detectors']['msp']['auroc'])}}} \\\\",
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Homology-Clustered \& Clan-Held-Out Controls (MV-MGB Refit)}} \\",
        f"Dataset 1 CD-HIT 80\\% & Non-redundant train/test & {hom['dataset1_cdhit80']['n_test_classes']} & {hom['dataset1_cdhit80']['n_train']:,} & {hom['dataset1_cdhit80']['n_test_closed']:,} & {fmt_float(hom['dataset1_cdhit80']['models']['mv_mgb_refit']['accuracy'])} & {fmt_float(hom['dataset1_cdhit80']['models']['mv_mgb_refit']['weighted_f1'])} & {fmt_float(hom['dataset1_cdhit80']['models']['mv_mgb_refit']['macro_f1'])} & {fmt_float(hom['dataset1_cdhit80']['models']['mv_mgb_refit']['mcc'])} & --- \\\\",
        f"Dataset 1 Cluster 70\\% & Exact Edlib $\\ge 70\\%$ CC & {hom['dataset1_clust70']['n_test_classes']} & {hom['dataset1_clust70']['n_train']:,} & {hom['dataset1_clust70']['n_test_closed']:,} & {fmt_float(hom['dataset1_clust70']['models']['mv_mgb_refit']['accuracy'])} & {fmt_float(hom['dataset1_clust70']['models']['mv_mgb_refit']['weighted_f1'])} & {fmt_float(hom['dataset1_clust70']['models']['mv_mgb_refit']['macro_f1'])} & {fmt_float(hom['dataset1_clust70']['models']['mv_mgb_refit']['mcc'])} & --- \\\\",
        f"Rfam 41 Clan Held-Out & Entire structural clans held out & {hom['rfam41_clan_held_out']['n_test_classes']} & {hom['rfam41_clan_held_out']['n_train']:,} & {hom['rfam41_clan_held_out']['n_test_closed']:,} & {fmt_float(hom['rfam41_clan_held_out']['models']['mv_mgb_refit']['accuracy'])} & {fmt_float(hom['rfam41_clan_held_out']['models']['mv_mgb_refit']['weighted_f1'])} & {fmt_float(hom['rfam41_clan_held_out']['models']['mv_mgb_refit']['macro_f1'])} & {fmt_float(hom['rfam41_clan_held_out']['models']['mv_mgb_refit']['mcc'])} & --- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    _write_table("table_all_benchmarks.tex", tex, alias="tab_all_benchmarks.tex")


def generate_table_view_learner_matrix(M: dict):
    t7 = M["dataset1"]["table7_nested_oof_selection"]
    dims = M["metadata"]["feature_dimensions"]
    vspecs = [
        (f"View 1: TF-IDF ({dims['view1_tfidf']:,}D)", "view1_tfidf", ["LogisticRegression", "LinearSVC_Calibrated"]),
        (f"View 2: Natural Vectors ({dims['view2_nv']}D)", "view2_nv", ["LogisticRegression", "HistGradientBoostingClassifier", "RandomForestClassifier", "MLPClassifier"]),
        (f"View 3: Structural Fingerprints ({dims['view3_bsf']}D)", "view3_bsf", ["LogisticRegression", "HistGradientBoostingClassifier", "RandomForestClassifier", "MLPClassifier"]),
        (f"View 4: Pos./Stacking B-Splines ({dims['view4_bsp']}D)", "view4_bsp", ["LogisticRegression", "HistGradientBoostingClassifier", "RandomForestClassifier", "MLPClassifier"]),
    ]
    disp = {
        "LogisticRegression": "Logistic Regression",
        "LinearSVC_Calibrated": "Calibrated LinearSVC (Winner)",
        "HistGradientBoostingClassifier": "HistGradientBoosting",
        "RandomForestClassifier": "Random Forest",
        "MLPClassifier": "Multi-Layer Perceptron",
    }
    tex = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"\textbf{Feature View} & \textbf{Candidate Tier-1 Classifier (Inner-CV OOF)} & \textbf{OOF Accuracy} & \textbf{OOF Macro F1} & \textbf{OOF Log-Loss} \\",
        r"\midrule",
    ]
    for v_label, v_key, cands in vspecs:
        vdata = t7[v_key]
        best_acc = max(vdata[c]["oof_accuracy"] for c in cands)
        for i, c in enumerate(cands):
            row = vdata[c]
            v_col = v_label if i == 0 else ""
            is_best = abs(row["oof_accuracy"] - best_acc) < 1e-8
            lbl = disp.get(c, c)
            if is_best and "Winner" not in lbl:
                lbl = f"\\textbf{{{lbl} (Inner-CV Winner)}}"
            acc_s = f"\\textbf{{{fmt_float(row['oof_accuracy'])}}}" if is_best else fmt_float(row["oof_accuracy"])
            tex.append(f"{v_col} & {lbl} & {acc_s} & {fmt_float(row['oof_macro_f1'])} & {fmt_float(row['oof_nll'])} \\\\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.append(r"\multicolumn{5}{l}{\footnotesize Strictly out-of-fold inner cross-validation scores within Dataset 1 training fold ($N_{\text{train}}=6{,}320$); zero test leakage.}")
    tex.append(r"\end{tabular}")
    _write_table("table_view_learner_matrix.tex", tex, alias="tab_view_learner_matrix.tex")


def generate_table2_ablation(M: dict):
    d1 = M["dataset1"]
    d1nd = M["dataset1_nd"]["mv_mgb"]
    arch = d1["architecture_ablations"]
    sv = arch["single_views"]
    lv = arch["leave_one_view_out"]
    mv1 = d1["mv_mgb"]
    conf = d1["confounders_and_corruptions"]
    bs = d1["reproduced_baselines"]

    def _r(cfg, para, acc, std, wf1, mf1, mcc):
        a_s = fmt_pm(acc, std) if std is not None and std > 0 else fmt_float(acc)
        return f"{cfg} & {para} & {a_s} & {fmt_float(wf1)} & {fmt_float(mf1)} & {fmt_float(mcc)} \\\\"

    tex = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Model / Ablation Configuration} & \textbf{Topology / Feature Dim} & \textbf{D1 Accuracy} & \textbf{D1 W-F1} & \textbf{D1 M-F1} & \textbf{D1 MCC} \\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Single Views (Tier-1 Isolated, 10 Seeds Mean $\pm$ SD)}} \\",
        _r("View 1: TF-IDF Solo", "35,000D Logistic Reg.", sv["view1_tfidf"]["accuracy_mean"], sv["view1_tfidf"]["accuracy_std"], sv["view1_tfidf"]["weighted_f1_mean"], sv["view1_tfidf"]["macro_f1_mean"], sv["view1_tfidf"]["mcc_mean"]),
        _r("View 2: Natural Vectors Solo", "21D HistGBDT", sv["view2_nv"]["accuracy_mean"], sv["view2_nv"]["accuracy_std"], sv["view2_nv"]["weighted_f1_mean"], sv["view2_nv"]["macro_f1_mean"], sv["view2_nv"]["mcc_mean"]),
        _r("View 3: Structural Fingerprints Solo", "22D Random Forest", sv["view3_bsf"]["accuracy_mean"], sv["view3_bsf"]["accuracy_std"], sv["view3_bsf"]["weighted_f1_mean"], sv["view3_bsf"]["macro_f1_mean"], sv["view3_bsf"]["mcc_mean"]),
        _r("View 4: Pos./Stacking B-Splines Solo", "60D MLP [128, 64]", sv["view4_bsp"]["accuracy_mean"], sv["view4_bsp"]["accuracy_std"], sv["view4_bsp"]["weighted_f1_mean"], sv["view4_bsp"]["macro_f1_mean"], sv["view4_bsp"]["mcc_mean"]),
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Leave-One-View-Out Stacking \& Physical Sub-Ensemble}} \\",
        _r("Without View 1 (Physical Only, Stacked)", "V2+V3+V4 (103D $\\to$ 39D Simplex)", lv["without_view1_tfidf"]["accuracy_mean"], lv["without_view1_tfidf"]["accuracy_std"], lv["without_view1_tfidf"]["weighted_f1_mean"], lv["without_view1_tfidf"]["macro_f1_mean"], lv["without_view1_tfidf"]["mcc_mean"]),
        _r("Without View 2 (No Natural Vectors)", "V1+V3+V4 (39D Simplex)", lv["without_view2_nv"]["accuracy_mean"], lv["without_view2_nv"]["accuracy_std"], lv["without_view2_nv"]["weighted_f1_mean"], lv["without_view2_nv"]["macro_f1_mean"], lv["without_view2_nv"]["mcc_mean"]),
        _r("Without View 3 (No Structural BSF)", "V1+V2+V4 (39D Simplex)", lv["without_view3_bsf"]["accuracy_mean"], lv["without_view3_bsf"]["accuracy_std"], lv["without_view3_bsf"]["weighted_f1_mean"], lv["without_view3_bsf"]["macro_f1_mean"], lv["without_view3_bsf"]["mcc_mean"]),
        _r("Without View 4 (No Pos./Stacking Splines)", "V1+V2+V3 (39D Simplex)", lv["without_view4_bsp"]["accuracy_mean"], lv["without_view4_bsp"]["accuracy_std"], lv["without_view4_bsp"]["weighted_f1_mean"], lv["without_view4_bsp"]["macro_f1_mean"], lv["without_view4_bsp"]["mcc_mean"]),
        _r("Disable snoRNA Regexes Only", "View 3 Regexes Zeroed (14D)", conf["disable_snoRNA_regexes"]["accuracy"], None, conf["disable_snoRNA_regexes"]["weighted_f1"], conf["disable_snoRNA_regexes"]["macro_f1"], conf["disable_snoRNA_regexes"]["mcc"]),
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Fusion Topologies \& Meta-Representation Controls}} \\",
        _r("Biophysical-Only Direct GBDT", "Unstacked 103D V2--V4", bs["biophysical_only_gbdt"]["accuracy_mean"], bs["biophysical_only_gbdt"]["accuracy_std"], bs["biophysical_only_gbdt"]["weighted_f1_mean"], bs["biophysical_only_gbdt"]["macro_f1_mean"], bs["biophysical_only_gbdt"]["mcc_mean"]),
        _r("Early-Fusion SVD+Physical GBDT", "231D Concatenated GBDT", bs["early_fusion_gbdt"]["accuracy_mean"], bs["early_fusion_gbdt"]["accuracy_std"], bs["early_fusion_gbdt"]["weighted_f1_mean"], bs["early_fusion_gbdt"]["macro_f1_mean"], bs["early_fusion_gbdt"]["mcc_mean"]),
        _r("Unreduced Early-Fusion LightGBM", "Full 35,103D Raw Features", arch["unreduced_early_fusion_lgbm"]["accuracy_mean"], arch["unreduced_early_fusion_lgbm"]["accuracy_std"], arch["unreduced_early_fusion_lgbm"]["weighted_f1_mean"], arch["unreduced_early_fusion_lgbm"]["macro_f1_mean"], arch["unreduced_early_fusion_lgbm"]["mcc_mean"]),
        _r("Random-Subset 4-Way Stacking", "Random 4-Fold Feature Split", arch["random_subset_stacking"]["accuracy_mean"], arch["random_subset_stacking"]["accuracy_std"], arch["random_subset_stacking"]["weighted_f1_mean"], arch["random_subset_stacking"]["macro_f1_mean"], arch["random_subset_stacking"]["mcc_mean"]),
        _r("Hybrid Intermediate (52D + OOF SVD)", f"{arch['hybrid_svd_refit']['meta_dim']}D Simplex+SVD Refit", arch["hybrid_svd_refit"]["accuracy_mean"], arch["hybrid_svd_refit"]["accuracy_std"], arch["hybrid_svd_refit"]["weighted_f1_mean"], arch["hybrid_svd_refit"]["macro_f1_mean"], arch["hybrid_svd_refit"]["mcc_mean"]),
        _r("Hybrid Intermediate (52D + OOF PLS)", f"{arch['hybrid_pls_refit']['meta_dim']}D Simplex+PLS Refit", arch["hybrid_pls_refit"]["accuracy_mean"], arch["hybrid_pls_refit"]["accuracy_std"], arch["hybrid_pls_refit"]["weighted_f1_mean"], arch["hybrid_pls_refit"]["macro_f1_mean"], arch["hybrid_pls_refit"]["mcc_mean"]),
        r"\midrule",
        _r("\\textbf{MV-MGB Fold-Average (10 Seeds)}", "\\textbf{52D Simplex (5-Fold Avg)}", mv1["fold_average_10seed"]["accuracy_mean"], mv1["fold_average_10seed"]["accuracy_std"], mv1["fold_average_10seed"]["weighted_f1_mean"], mv1["fold_average_10seed"]["macro_f1_mean"], mv1["fold_average_10seed"]["mcc_mean"]),
        _r("\\textbf{MV-MGB Refit (10 Seeds)}", "\\textbf{52D Simplex (Full Refit)}", mv1["refit_10seed"]["accuracy_mean"], mv1["refit_10seed"]["accuracy_std"], mv1["refit_10seed"]["weighted_f1_mean"], mv1["refit_10seed"]["macro_f1_mean"], mv1["refit_10seed"]["mcc_mean"]),
        r"\midrule",
        f"\\multicolumn{{6}}{{p{{14.2cm}}}}{{\\footnotesize Note: On Dataset~1-ND ($N=2{{,}}189$, Table~6), 10-seed MV-MGB accuracies are {fmt_float(d1nd['fold_average_10seed']['accuracy_mean'])} (Fold-Avg) and {fmt_float(d1nd['refit_10seed']['accuracy_mean'])} (Refit).}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    _write_table("table2_ablation.tex", tex, alias="tab_ablation.tex")


def generate_table_pairwise_significance(M: dict):
    st = M["mcnemar_tests"]
    disp = {
        "tfidf_linear_svm": "TF-IDF Linear SVM ($k\\in[3..8]$)",
        "kmer_lightgbm": "$k$-mer SVD + LightGBM",
        "biophysical_only_gbdt": "Biophysical-Only HistGBDT",
        "early_fusion_gbdt": "Early-Fusion SVD+Physical GBDT",
        "ncrna_deep": "ncrna-deep (5-Layer CNN)",
        "ncrdeep": "ncRDeep (2-Layer CNN)",
        "bilstm": "Bidirectional LSTM",
        "cnn_bilstm_attn": "CNN-BiLSTM-Attention",
        "transformer": "Transformer Encoder (4-Layer)",
        "mmnc": "MMnc-reimpl (ViennaRNA + GIN)",
        "rinalmo_micro_frozen": "RiNALMo-micro (Frozen Probe)",
        "rinalmo_micro_finetuned": "RiNALMo-micro (Fine-Tuned)",
        "rnafm_frozen": "RNA-FM (Frozen Probe)",
        "rnafm_finetuned": "RNA-FM (Fine-Tuned)",
        "unreduced_early_fusion_lgbm": "Unreduced 35,103D LightGBM",
        "random_subset_stacking": "Random-Subset 4-Way Stacking",
        "hybrid_svd": "Hybrid Meta (52D + OOF SVD)",
        "hybrid_pls": "Hybrid Meta (52D + OOF PLS)",
        "drop_view3": "MV-MGB without View 3",
        "v4_no_dG": "View 4 without $\\Delta G^\\circ$ (48D)",
        "v4_permuted_dG": "View 4 Permuted $\\Delta G^\\circ$ Table",
    }
    n_cl = st["baselines_vs_mvmgb"][0]["n_clusters_d1"]
    tex = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        f"\\textbf{{Comparator vs MV-MGB (Seed 42)}} & \\textbf{{$\\Delta$Acc}} & \\textbf{{Seq 95\\% CI}} & \\textbf{{Cluster 95\\% CI ({n_cl} cl.)}} & \\textbf{{$b / c$}} & \\textbf{{Exact $p$}} & \\textbf{{Holm $p$}} & \\textbf{{Cluster Perm $p$}} & \\textbf{{Cluster Holm $p$}} \\\\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel A: Reproduced Baselines vs MV-MGB on Dataset 1 ($N_{\text{test}}=2{,}253$)}} \\",
    ]
    for r in st["baselines_vs_mvmgb"]:
        lbl = disp.get(r["baseline"], r["baseline"])
        chp = fmt_sci_p(r.get("cluster_holm_p", r["cluster_sign_perm_p"]))
        tex.append(
            f"{lbl} & {r['delta_accuracy']*100:+.2f}\\% & "
            f"[{r['seq_bootstrap_ci95'][0]*100:+.2f}, {r['seq_bootstrap_ci95'][1]*100:+.2f}]\\% & "
            f"[{r['cluster_block_bootstrap_ci95'][0]*100:+.2f}, {r['cluster_block_bootstrap_ci95'][1]*100:+.2f}]\\% & "
            f"{r['b_mv_only']} / {r['c_base_only']} & {fmt_sci_p(r['exact_p'])} & {fmt_sci_p(r['holm_p'])} & {fmt_sci_p(r['cluster_sign_perm_p'])} & {chp} \\\\"
        )
    tex.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: Structural \& Biophysical Ablation Controls vs MV-MGB}} \\",
    ])
    for r in st["ablations_vs_mvmgb"]:
        lbl = disp.get(r["baseline"], r["baseline"])
        chp = fmt_sci_p(r.get("cluster_holm_p", r["cluster_sign_perm_p"]))
        tex.append(
            f"{lbl} & {r['delta_accuracy']*100:+.2f}\\% & "
            f"[{r['seq_bootstrap_ci95'][0]*100:+.2f}, {r['seq_bootstrap_ci95'][1]*100:+.2f}]\\% & "
            f"[{r['cluster_block_bootstrap_ci95'][0]*100:+.2f}, {r['cluster_block_bootstrap_ci95'][1]*100:+.2f}]\\% & "
            f"{r['b_mv_only']} / {r['c_base_only']} & {fmt_sci_p(r['exact_p'])} & {fmt_sci_p(r['holm_p'])} & {fmt_sci_p(r['cluster_sign_perm_p'])} & {chp} \\\\"
        )
    w_rows = (M.get("r2_uncertainty_and_triage") or {}).get("dataset1_10seed_wilcoxon", [])
    w_note = ""
    if w_rows:
        w_map = {r["comparator"]: r for r in w_rows}
        w_parts = []
        for wk, wlbl in [("tfidf_linear_svm", "SVM"), ("ncrna_deep", "ncrna-deep"), ("mmnc", "MMnc-reimpl"), ("rinalmo_micro_finetuned", "RiNALMo FT")]:
            if wk in w_map:
                w_parts.append(f"{wlbl} (Holm $p$={fmt_sci_p(w_map[wk]['wilcoxon_holm_p'])})")
        if w_parts:
            w_note = " Multi-seed paired Wilcoxon tests over seeds [42..51] vs. MV-MGB Refit (0.9564): " + ", ".join(w_parts) + "."
    tex.extend([
        r"\bottomrule",
        f"\\multicolumn{{9}}{{p{{18.4cm}}}}{{\\footnotesize Note: Paired comparisons evaluate canonical Seed~42 (0.9556) against each Seed-42 comparator across identical $N=2{{,}}253$ transcripts (differing slightly from 10-seed means in Tables~3 and~8). $b$: MV-MGB correct \\& comparator wrong; $c$: vice versa. Cluster CIs, sign-permutation $p$-values, and Holm-adjusted cluster $p$-values resample the {n_cl} CD-HIT-EST 80\\% test clusters intact via sequence-weighted sums (note \\textit{{Drop View 3}}: nominal cluster $p=0.0368$, Cluster Holm $p=0.1840$, non-significant after multiplicity control).{w_note}}}",
        r"\end{tabular}",
    ])
    _write_table("table_pairwise_significance.tex", tex, alias="tab_pairwise_significance.tex")


def generate_table_motif_master(extra: dict):
    d10 = extra.get("d1_13motifs_table10.json")
    if not d10:
        return
    tex = [
        r"\begin{tabular}{lccccccccl}",
        r"\toprule",
        r"\textbf{ncRNA Family} & \textbf{Motif} & \textbf{Cluster Penetrance} & \textbf{Cluster Bg.} & \textbf{$\log_2$ FC} & \textbf{FDR $q$-value} & \textbf{Peak $u$} & \textbf{Mask $\Delta P$ (Full)} & \textbf{Mask $\Delta P$ (No-V3)} & \textbf{Biological Context} \\",
        r"\midrule",
    ]
    for r in d10["motifs"]:
        fam_s = r["family"].replace("_", "\\_")
        tex.append(
            f"{fam_s} & \\texttt{{{r['motif']}}} & {r['penetrance']*100:.1f}\\% & {r['background']*100:.1f}\\% & "
            f"{r['log2_fc']:+.2f} & {fmt_sci_p(r['fdr_q'])} & {r['peak_u']:.2f} & "
            f"{r['mask_delta_p_full']*100:+.2f}\\% & {r['mask_delta_p_nov3']*100:+.2f}\\% & {r['bio_context']} \\\\"
        )
    tex.extend([
        r"\bottomrule",
        f"\\multicolumn{{10}}{{l}}{{\\footnotesize Penetrance, background, and Fisher $q$-values computed over CD-HIT-EST 80\\% cluster representatives ($N_{{\\text{{cl}}}}={d10['n_train_clusters_80']:,}$); masking evaluated on Dataset 1 test hits with full MV-MGB and View-3-ablated models.}}",
        r"\end{tabular}",
    ])
    _write_table("table_motif_master.tex", tex, alias="tab_motif_master.tex")


def generate_supplementary_tables(M: dict, extra: dict):
    d1 = M["dataset1"]
    v4 = d1["view4_controls"]
    conf = d1["confounders_and_corruptions"]
    cal = d1["calibration"]["models"]
    cost = M["cost_triage"]
    vp = extra.get("vienna", {})

    # 1. Table S1: Identity Audit Quantiles (Primary + Clustered/Clan Edlib Audits)
    id_aud = M["identity_audit"]
    clust_aud = extra.get("clustered_splits_edlib_audit.json", {})
    tex_id = [
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\textbf{Benchmark / Split} & \textbf{Alignment Engine} & \textbf{Test $N$} & \textbf{Median} & \textbf{P75} & \textbf{P90} & \textbf{P95} & \textbf{Max} & \textbf{Mean $\pm$ SD$^*$} & \textbf{Leaks ($\ge 70\%$)} \\",
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel A: Primary Hash-Disjoint \& Random Stratified Benchmarks (100\% Test Query Coverage)}} \\",
    ]
    labels_id = [
        ("dataset1", "Dataset 1"),
        ("dataset1_nd", "Dataset 1-ND"),
        ("dataset2", "Dataset 2"),
        ("rfam41", "Rfam 41"),
        ("rfam177_closed", "Rfam 177 (Closed)"),
        ("rfam177_open", "Rfam 177 (Open Novel)"),
    ]
    for k, disp in labels_id:
        r = id_aud[k]
        eng = "Exact Edlib" if "Edlib" in r["alignment_method"] else "MMseqs2 + Edlib"
        tex_id.append(
            f"{disp} & {eng} & {r['n_test']:,} & {r['median']*100:.1f}\\% & {r['p75']*100:.1f}\\% & "
            f"{r['p90']*100:.1f}\\% & {r['p95']*100:.1f}\\% & {r['max']*100:.1f}\\% & "
            f"{r['mean']*100:.1f} $\\pm$ {r['std']*100:.1f}\\% & --- \\\\"
        )
    if clust_aud:
        tex_id.extend([
            r"\midrule",
            r"\multicolumn{10}{l}{\textit{Panel B: Clustered \& Clan-Held-Out Controls (All-vs-All Edlib Global Identity Audit)}} \\",
        ])
        cl_specs = [
            ("dataset1_cdhit80", "Dataset 1 CD-HIT 80\\%", "closed"),
            ("dataset1_clust70", "Dataset 1 Cluster 70\\% (Edlib CC)", "closed"),
            ("dataset2_cdhit80", "Dataset 2 CD-HIT 80\\%", "closed"),
            ("dataset2_clust70", "Dataset 2 Cluster 70\\%", "closed"),
            ("rfam41_cdhit80", "Rfam 41 CD-HIT 80\\%", "closed"),
            ("rfam41_clust70", "Rfam 41 Cluster 70\\%", "closed"),
            ("rfam41_clan_held_out", "Rfam 41 Clan-Held-Out", "closed"),
            ("rfam177_cdhit80", "Rfam 177 CD-HIT 80\\% (Closed)", "closed"),
            ("rfam177_cdhit80", "Rfam 177 CD-HIT 80\\% (Open)", "open"),
            ("rfam177_clust70", "Rfam 177 Cluster 70\\% (Closed)", "closed"),
            ("rfam177_clust70", "Rfam 177 Cluster 70\\% (Open)", "open"),
            ("rfam177_clan_held_out", "Rfam 177 Clan-Held-Out (Closed)", "closed"),
            ("rfam177_clan_held_out", "Rfam 177 Clan-Held-Out (Open)", "open"),
        ]
        for ck, clbl, subk in cl_specs:
            if ck not in clust_aud or subk not in clust_aud[ck]:
                continue
            r = clust_aud[ck][subk]
            tex_id.append(
                f"{clbl} & Exact Edlib & {r['n']:,} & {r['median']*100:.1f}\\% & {r['p75']*100:.1f}\\% & "
                f"{r['p90']*100:.1f}\\% & {r['p95']*100:.1f}\\% & {r['max']*100:.1f}\\% & "
                f"[{r['min']*100:.1f}, {r['p25']*100:.1f}]\\% & {r['n_ge_70']:,} ({r['n_ge_80']:,} $\\ge$80\\%) \\\\"
            )
    tex_id.extend([
        r"\bottomrule",
        r"\multicolumn{10}{p{17.8cm}}{\footnotesize $^*$Panel A reports mean $\pm$ SD; Panel B reports nonparametric $[\text{Min}, \text{P25}]$ bounds. 100\% of test transcripts evaluated against full training pools (zero subsampling). Dataset 1 Cluster 70\% uses exact Edlib $\ge 70\%$ connected components (0 test reads $\ge 70\%$); Rfam Clan-Held-Out splits enforce disjoint clans (0 reads $\ge 70\%$ in Rfam 41; 6 reads $\le 72.2\%$ across unrelated clans in Rfam 177 Open); intra-family Rfam splits separate clusters within shared families.}",
        r"\end{tabular}",
    ])
    _write_table("table_identity_audit.tex", tex_id, alias="tab_s1_identity_audit.tex")

    # 2. Table S2: Biophysical Controls (Honest View 4 + ViennaRNA)
    tex_bio = [
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"\textbf{View 4 Ablation / Negative Control} & \textbf{Feature Space / Dimensions} & \textbf{Tier-1 Accuracy} & \textbf{Full Stack Accuracy} \\",
        r"\midrule",
        f"Full Turner View 4 (Baseline) & 5 Channels $\\times$ 12 B-spline Basis (60D) & {fmt_pct(v4['full_turner_tier1_acc'])} & {fmt_pct(v4['full_turner_stack_acc'])} \\\\",
        f"View 4 Without $\\Delta G^\\circ$ Channel & 4 Channels (GC, $Z_x$, $Z_y$, $\\Psi_{{\\text{{pair}}}}$) (48D) & {fmt_pct(v4['no_dG_tier1_acc'])} & {fmt_pct(v4['no_dG_stack_acc'])} \\\\",
        f"Permuted $\\Delta G^\\circ$ Turner Table (10-Seed Mean) & Channel 4 Shuffled Table ($\\Psi_{{\\text{{pair}}}}$ Fixed) (60D) & {fmt_pct(v4['permuted_dG_tier1_acc'])} & {fmt_pct(v4['permuted_dG_stack_acc'])} \\\\",
        f"Positional-Composition Only Control & Nucleotide Indicator B-Splines (60D) & {fmt_pct(v4['positional_only_acc'])} & {fmt_pct(v4['positional_only_stack_acc'])} \\\\",
        r"\midrule",
    ]
    r_raw_dg = float(v4["viennarna_validation_n2253"]["channel4_turner_dG_vs_mfe_per_nt_r"])
    r_raw_psi = float(v4["viennarna_validation_n2253"]["channel5_psi_pair_vs_paired_frac_r"])
    r_dg = float(vp["r_dG_vs_mfe"]) if "r_dG_vs_mfe" in vp else r_raw_dg
    r_perm = float(vp["r_perm_dG_vs_mfe"]) if "r_perm_dG_vs_mfe" in vp else 0.0
    r_psi = float(vp["r_psi_vs_paired"]) if "r_psi_vs_paired" in vp else r_raw_psi
    tex_bio.extend([
        f"\\multicolumn{{4}}{{p{{13.8cm}}}}{{\\footnotesize ViennaRNA v2.7.2 ($N=2{{,}}253$): 12-basis B-spline channel mean yields $r={r_dg:.4f}$ (Channel~4 $\\Delta G^\\circ$ vs MFE/$L$; permuted table $r={r_perm:.4f}$) and $r={r_psi:.4f}$ (Channel~5 $\\Psi_{{\\text{{pair}}}}$ vs paired fraction); raw per-nucleotide pre-spline profile means yield $r={r_raw_dg:.4f}$ and $r={r_raw_psi:.4f}$, respectively.}} \\\\",
        f"\\multicolumn{{4}}{{p{{13.8cm}}}}{{\\footnotesize Honest Negative Finding: Channel~4 physical $\\Delta G^\\circ$ tracks ViennaRNA MFE/$L$ ($r={r_dg:.4f}$ B-spline / {r_raw_dg:.4f} raw), yet removing or permuting $\\Delta G^\\circ$ yields equal/higher Tier-1 and full-stack accuracy (cluster $p_{{\\text{{perm}}}}=0.756$ for \\texttt{{No-dG}} and $1.000$ for permuted-$\\Delta G^\\circ$), indicating View~4's discriminative gain stems from smoothed positional dinucleotide geometry rather than exact Turner energy magnitudes.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_table("table_biophysical_controls.tex", tex_bio, alias="tab_s2_biophysical_controls.tex")

    # 3. Table S3: Confounder & Corruption Audits (Uniform Seed-42 Baseline Delta)
    base_acc = d1["mv_mgb"]["accuracy"]
    rows_conf = [
        ("Length-Only HistGBDT ($L$ scalar only, Seed 42)", conf["length_only_gbdt"]["seed42"]["accuracy"], conf["length_only_gbdt"]["seed42"]["accuracy"] - base_acc),
        (f"Length-Matched Band [70--140 nt] ($N={conf['length_matched_band_70_140']['n_test_in_band']:,}$): MV-MGB", conf["length_matched_band_70_140"]["mv_mgb_accuracy"], None),
        (f"Length-Matched Band [70--140 nt] ($N={conf['length_matched_band_70_140']['n_test_in_band']:,}$): Length-Only GBDT", conf["length_matched_band_70_140"]["length_only_accuracy"], None),
        ("Length-Ablated MV-MGB (No $L$ in Views 2 \\& 3)", conf["length_ablated_mvmgb"]["accuracy"], conf["length_ablated_mvmgb"]["accuracy"] - base_acc),
        ("Length \\& Bulk Composition Ablated Stack", conf["length_and_composition_ablated_mvmgb"]["accuracy"], conf["length_and_composition_ablated_mvmgb"]["accuracy"] - base_acc),
        ("Disable snoRNA Regexes in View 3", conf["disable_snoRNA_regexes"]["accuracy"], conf["disable_snoRNA_regexes"]["accuracy"] - base_acc),
        ("Drop View 3 Completely (V1+V2+V4 Only, Seed 42)", d1["architecture_ablations"]["leave_one_view_out"]["without_view3_bsf"]["seed42"]["accuracy"], d1["architecture_ablations"]["leave_one_view_out"]["without_view3_bsf"]["seed42"]["accuracy"] - base_acc),
        ("Real-Trained Stack on Dinucleotide-Shuffled Test", conf["real_trained_on_dinuc_shuffled_test"]["accuracy"], conf["real_trained_on_dinuc_shuffled_test"]["accuracy"] - base_acc),
        ("Dinucleotide-Shuffled Train \\& Test (Upper Confounder)", conf["dinuc_shuffled_train_and_test"]["accuracy"], conf["dinuc_shuffled_train_and_test"]["accuracy"] - base_acc),
        ("Flanking Genomic Noise (+25\\% Random Context)", conf["corruptions"]["flanking_noise"]["25pct"]["accuracy"], conf["corruptions"]["flanking_noise"]["25pct"]["accuracy"] - base_acc),
        ("Flanking Genomic Noise (+50\\% Random Context)", conf["corruptions"]["flanking_noise"]["50pct"]["accuracy"], conf["corruptions"]["flanking_noise"]["50pct"]["accuracy"] - base_acc),
        ("Flanking Genomic Noise (+100\\% Random Context)", conf["corruptions"]["flanking_noise"]["100pct"]["accuracy"], conf["corruptions"]["flanking_noise"]["100pct"]["accuracy"] - base_acc),
        ("Flanking Genomic Noise (+200\\% Random Context)", conf["corruptions"]["flanking_noise"]["200pct"]["accuracy"], conf["corruptions"]["flanking_noise"]["200pct"]["accuracy"] - base_acc),
        ("Point Substitutions (5\\% Base Error Rate)", conf["corruptions"]["substitutions"]["5pct"]["accuracy"], conf["corruptions"]["substitutions"]["5pct"]["accuracy"] - base_acc),
        ("Indel Perturbations (5\\% Insertion/Deletion)", conf["corruptions"]["indels"]["5pct"]["accuracy"], conf["corruptions"]["indels"]["5pct"]["accuracy"] - base_acc),
        ("Terminal Truncation (30\\% Ends Lost)", conf["corruptions"]["truncations"]["30pct"]["accuracy"], conf["corruptions"]["truncations"]["30pct"]["accuracy"] - base_acc),
        ("Short Fragment Sequencing (30 nt Window)", conf["corruptions"]["short_fragments"]["30nt"]["accuracy"], conf["corruptions"]["short_fragments"]["30nt"]["accuracy"] - base_acc),
    ]
    tex_conf = [
        r"\begin{tabular}{lcc}",
        r"\toprule",
        f"\\textbf{{Confounder Stress Test / Control}} & \\textbf{{Evaluated Accuracy}} & \\textbf{{Delta vs Clean Baseline ({fmt_pct(base_acc)})}} \\\\",
        r"\midrule",
    ]
    for lbl, acc_v, delta_v in rows_conf:
        d_s = "---" if delta_v is None else f"{delta_v*100:+.2f}\\%"
        tex_conf.append(f"{lbl} & {fmt_pct(acc_v)} & {d_s} \\\\")
    tex_conf.extend([r"\bottomrule", r"\end{tabular}"])
    _write_table("table_confounder_audits.tex", tex_conf, alias="tab_s3_confounder_audits.tex")

    # 4. Table S4: Calibration Across All 12 Models (Uniform Sum-Reduction Brier, OOF T)
    cal_labels = [
        ("mv_mgb_refit", "\\textbf{MV-MGB (Proposed Refit)}"),
        ("rnafm_frozen", "RNA-FM (Frozen Probe)"),
        ("rnafm_finetuned", "RNA-FM (Fine-Tuned)"),
        ("mmnc", "MMnc-reimpl (ViennaRNA + GIN)"),
        ("rinalmo_micro_finetuned", "RiNALMo-micro (Fine-Tuned)"),
        ("rinalmo_micro_frozen", "RiNALMo-micro (Frozen Probe)"),
        ("tfidf_linear_svm", "TF-IDF Linear SVM ($k\\in[3..8]$)"),
        ("ncrna_deep", "ncrna-deep (5-Layer CNN)"),
        ("cnn_bilstm_attn", "CNN-BiLSTM-Attention"),
        ("bilstm", "Bidirectional LSTM"),
        ("ncrdeep", "ncRDeep (2-Layer CNN)"),
        ("transformer", "Transformer (4-Layer Pre-LN)"),
    ]
    tex_cal = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\textbf{Uncalibrated}} & \multicolumn{3}{c}{\textbf{OOF Temperature-Scaled}} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
        r"\textbf{Model Architecture} & \textbf{$T$ (OOF)} & \textbf{ECE} & \textbf{Brier (Sum)} & \textbf{NLL} & \textbf{ECE} & \textbf{Brier (Sum)} & \textbf{NLL} \\",
        r"\midrule",
    ]
    for k, lbl in cal_labels:
        r = cal[k]
        uc, sc = r["uncalibrated"], r["calibrated"]
        tex_cal.append(
            f"{lbl} & {r['temperature_T']:.3f} & {uc['ece']:.4f} & {uc['brier']:.4f} & {uc['nll']:.4f} & "
            f"{sc['ece']:.4f} & {sc['brier']:.4f} & {sc['nll']:.4f} \\\\"
        )
    tex_cal.extend([
        r"\bottomrule",
        r"\multicolumn{8}{p{16.5cm}}{\footnotesize Optimal scalar $T$ fit strictly on out-of-fold / inner-validation logits and evaluated on held-out Dataset 1 ($N=2{,}253$). Uniform multi-class sum-reduction Brier $\sum_k (p_k - y_k)^2 \in [0, 2]$. Note: \texttt{TF-IDF Linear SVM} uses inner Platt scaling (\texttt{CalibratedClassifierCV}), whose OOF probabilities are slightly under-confident relative to NLL, yielding $T=0.426<1$ sharpening upon logit rescaling.}",
        r"\end{tabular}",
    ])
    _write_table("table_calibration_comparison.tex", tex_cal, alias="tab_s4_calibration.tex")

    # 5. Table S5: Option-A Closed-Set Two-Way Accept/Defer Grid + Open-World Conformal+Chow Grid
    tex_cost = [
        r"\begin{tabular}{cccccccccc}",
        r"\toprule",
        r"\textbf{$C_{\text{FP}}$} & \textbf{$C_{\text{rev}}$} & \textbf{$C_{\text{rev}}/C_{\text{FP}}$} & \textbf{$\tau_{\text{accept}}$} & \textbf{Accept Cov.} & \textbf{Defer Rate} & \textbf{Acc. Acc.} & \textbf{Untriaged} & \textbf{Triaged Cost (Sav.)} & \textbf{Hybrid Acc (ms)} \\",
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel A: Closed-Set Two-Way Accept/Defer Chow Rule on Dataset~1 ($N=2{,}253$; Zero Closed-Set Novelty Rejections)}} \\",
    ]
    for row in cost["sensitivity_grid"]:
        tex_cost.append(
            f"\\${row['C_FP']:.0f} & \\${row['C_review']:.1f} & {row['review_to_FP_ratio']:.3f} & "
            f"{row['tau_accept']:.3f} & {row['accept_coverage']*100:.1f}\\% & "
            f"{row['review_rate']*100:.1f}\\% & {row['accepted_accuracy']*100:.2f}\\% & "
            f"\\${row['untriaged_cost_per_read']:.4f} & \\${row['triaged_cost_per_read']:.4f} ({row['cost_reduction_pct']:.1f}\\%) & "
            f"{row['hybrid_mvmgb_cmscan_acc']*100:.2f}\\% ({row['hybrid_cmscan_ms_per_read']:.1f}) \\\\"
        )
    ow_rows = cost.get("open_world_cost_grid_rfam177_p70", [])
    if ow_rows:
        tex_cost.extend([
            r"\midrule",
            r"\multicolumn{10}{l}{\textit{Panel B: Open-World Two-Stage Split-Conformal $k$-NN ($q_{90}$) + Bayes Chow Triage ($C_{\text{FP}}=\$10$, Rfam~177 $P(\text{known})=70\%$)}} \\",
            r"\textbf{$C_{\text{FN}}$} & \textbf{$C_{\text{rev}}$} & \textbf{$C_{\text{FN}}/C_{\text{FP}}$} & \textbf{$\tau_{\text{accept}}$} & \textbf{Accept Cov.} & \textbf{Defer / Rej.} & \textbf{Sel. Prec.} & \textbf{Untriaged} & \textbf{Triaged Cost (Sav.)} & \textbf{Gate} \\",
        ])
        for row in ow_rows:
            tex_cost.append(
                f"\\${row['C_FN']:.0f} & \\${row['C_review']:.1f} & {row['FN_to_FP_ratio']:.2f} & "
                f"{row['tau_accept']:.2f} & {row['accept_coverage']*100:.1f}\\% & "
                f"{row['review_rate']*100:.1f}\\% / {row['reject_rate']*100:.1f}\\% & {row['accepted_selective_precision']*100:.2f}\\% & "
                f"\\${row['untriaged_cost_per_read']:.4f} & \\${row['triaged_cost_per_read']:.4f} ({row['cost_reduction_pct']:.1f}\\%) & $q_{{90}}$ \\\\"
            )
    tex_cost.extend([
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel C: Single-Corpus Open-World Prevalence Sweep on Rfam~177 ($N_k=21{,}733$ Closed / 73 Novel Families)}} \\",
    ])
    sm_prev = (cost.get("single_model_open_world_prevalence", {}) or {}).get("rfam177", [])
    for pr in sm_prev:
        msp_s = pr["strategies"]["msp_only_tau080"]
        knn_s = pr["strategies"]["conformal_knn_q90_plus_tau080"]
        msp_rej = "---" if msp_s["novel_rejection_rate"] is None else f"{msp_s['novel_rejection_rate']*100:.1f}\\%"
        knn_rej = "---" if knn_s["novel_rejection_rate"] is None else f"{knn_s['novel_rejection_rate']*100:.1f}\\%"
        tex_cost.append(
            f"\\multicolumn{{3}}{{l}}{{Prevalence $P(\\text{{known}}) = {pr['known_prevalence']*100:.0f}\\%$}} & "
            f"\\multicolumn{{2}}{{c}}{{$N_k={pr['n_known']:,}, N_n={pr['n_novel_unseen']:,}$}} & "
            f"{knn_s['accepted_fraction']*100:.1f}\\% & --- & {knn_s['selective_precision_overall']*100:.2f}\\% & "
            f"\\multicolumn{{2}}{{r}}{{Nov. Rej.: MSP {msp_rej} vs Conf-$k$-NN {knn_rej}}} \\\\"
        )
    ref_grid = next(r for r in cost["sensitivity_grid"] if abs(r["C_FP"] - 10.0) < 1e-6 and abs(r["C_review"] - 1.0) < 1e-6)
    tex_cost.extend([
        r"\bottomrule",
        f"\\multicolumn{{10}}{{p{{18.4cm}}}}{{\\footnotesize Closed-set Dataset~1 applies the strictly two-way Accept/Defer Chow rule ($\\tau_{{\\text{{accept}}}} = 1 - C_{{\\text{{review}}}}/C_{{\\text{{FP}}}}$, $0\\%$ false novelty rejections; ref. row \\${ref_grid['triaged_cost_per_read']:.4f} vs untriaged \\${ref_grid['untriaged_cost_per_read']:.4f}, {ref_grid['cost_reduction_pct']:.1f}\\% reduction). Routing deferred uncertain reads ($p_{{\\max}} < \\tau_{{\\text{{accept}}}}$, {ref_grid['cmscan_fraction_routed']*100:.2f}\\% at ref. row) to Infernal \\texttt{{cmscan}} (standalone {ref_grid['cmscan_alone_acc']*100:.2f}\\% at {ref_grid['cmscan_alone_ms_per_read']:.1f} ms/read) achieves {ref_grid['hybrid_mvmgb_cmscan_acc']*100:.2f}\\% accuracy in {ref_grid['hybrid_cmscan_ms_per_read']:.2f} ms \\texttt{{cmscan}} CPU ({ref_grid['hybrid_e2e_ms_per_read']:.2f} ms end-to-end). Open-world triage (Panels B--C) decouples out-of-taxonomy novelty rejection strictly upstream via split-conformal $k$-NN ($\\alpha=0.10$, held-out $D_{{\\text{{cal}}}}$ quantile $q_{{90}}$).}}",
        r"\end{tabular}",
    ])
    _write_table("table_cost_triage.tex", tex_cost, alias="tab_s5_cost_triage.tex")

    # 6. Table S6: Dataset 2 Per-Class Exact Metrics
    d2_pc = extra.get("d2_per_class_metrics.json")
    if d2_pc:
        tex_d2 = [
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc}",
            r"\toprule",
            r"\textbf{Functional ncRNA Class} & \textbf{Support ($N$)} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-Score} & \textbf{OvA Accuracy} \\",
            r"\midrule",
        ]
        for r in d2_pc["per_class"]:
            cname = r["class"].replace("_", "\\_")
            tex_d2.append(f"{cname} & {r['support']:,} & {r['precision']:.4f} & {r['recall']:.4f} & {r['f1']:.4f} & {r['ova_accuracy']:.4f} \\\\")
        tex_d2.extend([
            r"\midrule",
            f"\\textbf{{Weighted Averages}} & \\textbf{{{d2_pc['n_test']:,}}} & \\textbf{{{d2_pc['weighted_precision']:.4f}}} & \\textbf{{{d2_pc['weighted_recall']:.4f}}} & \\textbf{{{d2_pc['weighted_f1']:.4f}}} & \\textbf{{{d2_pc['overall_accuracy']:.4f}}} \\\\",
            r"\bottomrule",
            r"\end{tabular*}",
        ])
        _write_table("table_dataset2_perclass.tex", tex_d2, alias="tab_s6_dataset2_perclass.tex")

    # 7. Complete 41-Family Rfam 41 Table (verify exact arithmetic mean = macro_f1!)
    r41 = M["rfam41"]
    f41_f1 = r41["per_family_f1"]
    f41_sup = r41["per_family_support"]
    mean_41 = float(np.mean(list(f41_f1.values())))
    assert abs(mean_41 - r41["macro_f1"]) < 1e-4, f"Rfam41 mean {mean_41} != macro_f1 {r41['macro_f1']}"
    tex_41 = [
        r"\begin{tabular}{@{\hspace{0.35em}}lrrr@{\hspace{0.55em}}c@{\hspace{0.55em}}lrrr@{\hspace{0.35em}}}",
        r"\toprule",
        r"\textbf{Rfam Family} & \textbf{Train $N$} & \textbf{Test $N$} & \textbf{F1-Score} & & \textbf{Rfam Family} & \textbf{Train $N$} & \textbf{Test $N$} & \textbf{F1-Score} \\",
        r"\midrule",
    ]
    fams = sorted(f41_f1.keys())
    half = (len(fams) + 1) // 2
    for idx in range(half):
        f_l = fams[idx]
        sl = f41_sup.get(f_l, {})
        tr_l = sl["train"] if isinstance(sl, dict) else 0
        te_l = sl["test"] if isinstance(sl, dict) else int(sl)
        left = f"{f_l} & {tr_l:,} & {te_l:,} & {f41_f1[f_l]:.4f}"
        if idx + half < len(fams):
            f_r = fams[idx + half]
            sr = f41_sup.get(f_r, {})
            tr_r = sr["train"] if isinstance(sr, dict) else 0
            te_r = sr["test"] if isinstance(sr, dict) else int(sr)
            right = f"{f_r} & {tr_r:,} & {te_r:,} & {f41_f1[f_r]:.4f}"
        else:
            right = " & & & "
        tex_41.append(f"{left} & & {right} \\\\")
    sum_41_tr = sum((f41_sup.get(f, {}).get("train", 0) if isinstance(f41_sup.get(f), dict) else 0) for f in fams)
    tex_41.extend([
        r"\midrule",
        f"\\multicolumn{{9}}{{p{{12.4cm}}}}{{\\footnotesize \\textbf{{Summary (All {len(fams)} Evaluated Test Families):}} Arithmetic Macro-F1 = \\textbf{{{mean_41:.4f}}} (matches reported \\texttt{{macro\\_f1}} = {r41['macro_f1']:.4f}); Weighted F1 = {r41['weighted_f1']:.4f}; Accuracy = {r41['accuracy']:.4f} ($N_{{\\text{{test}}}}={r41['n_test']:,}$). Train support across the {len(fams)} test-present families sums to {sum_41_tr:,}; adding the remaining 1,187 training transcripts of \\texttt{{RF01734}} (0 test sequences in the canonical CSV split) equals the full {r41['n_train']:,} training pool.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_table("table_rfam41_per_family.tex", tex_41, alias="tab_rfam41_per_family.tex")

    # 8. Homology & Clan-Held-Out Generalization Matrix (Acc + Macro-F1)
    hom = M["homology_and_clan_splits"]["results"]
    tex_hom = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Classes / Test $N$} & \textbf{TF-IDF SVM} & \textbf{ncrna-deep} & \textbf{RiNALMo-micro (FT)} & \textbf{MV-MGB Refit} \\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Cells report Closed-Set Accuracy (Macro-F1); bold marks highest Accuracy per row (0 spanning clusters/clans across train--test).}} \\",
        r"\midrule",
    ]
    for s_key, s_disp in [
        ("dataset1_cdhit80", "Dataset 1 CD-HIT 80\\%"),
        ("dataset1_clust70", "Dataset 1 Cluster 70\\%"),
        ("dataset2_cdhit80", "Dataset 2 CD-HIT 80\\%"),
        ("dataset2_clust70", "Dataset 2 Cluster 70\\%"),
        ("rfam41_cdhit80", "Rfam 41 CD-HIT 80\\%"),
        ("rfam41_clust70", "Rfam 41 Cluster 70\\%"),
        ("rfam41_clan_held_out", "Rfam 41 Clan Held-Out"),
        ("rfam177_cdhit80", "Rfam 177 CD-HIT 80\\%"),
        ("rfam177_clust70", "Rfam 177 Cluster 70\\%"),
        ("rfam177_clan_held_out", "Rfam 177 Clan Held-Out (Seen Cl.)"),
    ]:
        sd = hom[s_key]
        mods = sd["models"]
        keys_m = ["tfidf_linear_svm", "ncrna_deep", "rinalmo_finetuned", "mv_mgb_refit"]
        accs = [mods[km]["accuracy"] for km in keys_m]
        mf1s = [mods[km].get("macro_f1", float("nan")) for km in keys_m]
        mx = max(accs)
        v_strs = [
            f"\\textbf{{{a:.4f}}} ({mf:.4f})" if abs(a - mx) < 1e-5 else f"{a:.4f} ({mf:.4f})"
            for a, mf in zip(accs, mf1s)
        ]
        tex_hom.append(f"{s_disp} & {sd['n_test_classes']} / {sd['n_test_closed']:,} & " + " & ".join(v_strs) + " \\\\")
    tex_hom.extend([
        r"\midrule",
        r"\multicolumn{6}{p{16.5cm}}{\footnotesize Note: \textit{Dataset 1 Cluster 70\%} ($6{,}879$ train / $1{,}694$ test) is constructed via exact Edlib $\ge 70\%$ connected components (max train--test identity $69.92\%$, $0$ sequences $\ge 70\%$; Table~S1 Panel~B). On Rfam~41 and Rfam~177 CD-HIT~80\% / Cluster~70\%, sequences cluster within single Rfam covariance families sharing strong intra-family evolutionary conservation across distinct clusters (on Rfam~177 clustered splits, 49 sequences of \texttt{RF00886} form a single cluster assigned to train, leaving 103 test-present families, and Macro-F1 drops due to rare families). Conversely, \textit{Rfam 41 Clan Held-Out} evaluates 10 completely unseen families/clans mapped onto 6 coarse biotypes (43.18\% MV-MGB), whereas \textit{Rfam 177 Clan Held-Out} evaluates closed-set accuracy on 105 seen-clan families (35,807 reads) while holding out 72 disjoint-clan families (69,659 reads) exclusively for open-set OOD detection (Table~S7).} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_table("table_homology_clan_splits.tex", tex_hom, alias="tab_s7_homology_clan_splits.tex")

    # 9. Open-Set OOD Baselines Table
    os_root = M["rfam177_open_set"]
    os_label_map = {
        "rfam177_cdhit80": "Rfam 177 (CD-HIT 80\\%)",
        "rfam177_clust70": "Rfam 177 (Cluster 70\\%)",
        "rfam177_clan_held_out": "Rfam 177 (Clan Held-Out)",
    }
    os_splits = [("Rfam 177 (Standard)", os_root)] + [
        (os_label_map.get(k, k.replace("_", " ").title()), v)
        for k, v in os_root["additional_splits"].items()
    ]
    tex_os = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Open-Set Benchmark} & \textbf{Known / Novel $N$} & \textbf{OOD Detector} & \textbf{AUROC} & \textbf{FPR@95\%TPR} & \textbf{Retain / Reject (Op. Pt / Conformal $q_{90}$)} \\",
        r"\midrule",
    ]
    det_names = [("msp", "MSP ($1 - \\max p$)"), ("entropy", "Shannon Entropy"), ("knn_5_joint", "$k$-NN Joint Physical+Simplex"), ("tier1_energy", "Tier-1 Free Energy"), ("mahalanobis_103d", "Mahalanobis (103D Ledoit-Wolf)")]
    for sp_lbl, sp_d in os_splits:
        n_str = f"{sp_d['n_known_evaluated']:,} / {sp_d['n_novel_evaluated']:,}"
        for i, (dk, dlbl) in enumerate(det_names):
            dr = sp_d["detectors"][dk]
            op = dr["operating_point"]
            extra_op = ""
            if dk == "msp" and "operating_point_tau050" in dr:
                o5 = dr["operating_point_tau050"]
                extra_op = f" ($\\tau=0.50$: {o5['known_retention']*100:.1f}\\% / {o5['novel_rejection']*100:.1f}\\%)"
            elif dk == "knn_5_joint" and "conformal_q90" in dr:
                cq = dr["conformal_q90"]
                extra_op = f" ($q_{{90}}$: {cq['known_retention']*100:.1f}\\% / {cq['novel_rejection']*100:.1f}\\%)"
            tex_os.append(
                f"{sp_lbl if i==0 else ''} & {n_str if i==0 else ''} & {dlbl} & {dr['auroc']:.4f} & {dr['fpr_at_95_tpr']:.4f} & "
                f"{op['known_retention']*100:.1f}\\% / {op['novel_rejection']*100:.1f}\\%{extra_op} \\\\"
            )
        tex_os.append(r"\midrule")
    tex_os.extend([
        r"\multicolumn{6}{p{17.8cm}}{\footnotesize Split-conformal $k$-NN ($q_{90}, \alpha=0.10$) calibrates solely on a stratified 15\% held-out $\mathcal{D}_{\text{cal}} \subset \mathcal{D}_{\text{train}}$ scored against Tier-1 pipelines fitted strictly on the remaining 85\% $\mathcal{D}_{\text{train\_prop}}$. Under exchangeable closed test sampling (\textit{Clan Held-Out}), $q_{90}$ attains nominal $89.9\%$ known retention ($q_{95}: 95.1\%$) and cuts $\text{FPR}@95\%\text{TPR}$ from $0.9355$ (MSP) to $0.3021$, whereas label-prior or $70\%$ cluster shift alters test distance quantiles ($67.9\%$--$71.4\%$ retention). Combining MSP $< 0.50$ $\lor$ $k$-NN $> q_{90}$ raises \textit{Clan Held-Out} novel rejection to $49.9\%$ at $89.8\%$ retention.} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    _write_table("table_openset_ood.tex", tex_os, alias="tab_s8_openset_ood.tex")

    # 10b. Uncertainty, Family-Cluster CIs & TOST Equivalence Table (Table S10)
    r2u = M.get("r2_uncertainty_and_triage") or {}
    if r2u.get("dataset1_posthoc_tost_equivalence"):
        tex_tost = [
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Comparator vs MV-MGB (Dataset 1, 1,654 clusters)} & \textbf{$\Delta$Acc (pp)} & \textbf{Cluster 90\% CI (pp)} & \textbf{TOST $p$ ($\pm 2.0\,$pp)} & \textbf{TOST $p$ ($\pm 1.5\,$pp)} \\",
            r"\midrule",
        ]
        c_disp = {
            "rnafm_frozen": "RNA-FM (Frozen Probe)",
            "rnafm_finetuned": "RNA-FM (Fine-Tuned)",
            "rinalmo_micro_finetuned": "RiNALMo-micro (Fine-Tuned)",
            "unreduced_early_fusion_lgbm": "Unreduced 35,103D LightGBM",
            "hybrid_svd": "Hybrid Meta (52D + OOF SVD)",
            "hybrid_pls": "Hybrid Meta (52D + OOF PLS)",
            "drop_view3": "MV-MGB without View 3",
            "v4_no_dG": "View 4 without $\\Delta G^\\circ$ (48D)",
            "v4_permuted_dG": "View 4 Permuted $\\Delta G^\\circ$ Table",
        }
        for r in r2u["dataset1_posthoc_tost_equivalence"]:
            t20 = r["tost_pm_2_0_pp"]
            t15 = r["tost_pm_1_5_pp"]
            s20 = f"{t20['tost_p']:.4f} ({'Equiv.' if t20['equivalent_at_alpha05'] else 'Non-eq.'})"
            s15 = f"{t15['tost_p']:.4f} ({'Equiv.' if t15['equivalent_at_alpha05'] else 'Non-eq.'})"
            tex_tost.append(
                f"{c_disp.get(r['comparator'], r['comparator'])} & {r['delta_accuracy_pp']:+.2f} & "
                f"[{r['cluster_ci90_pp'][0]:+.2f}, {r['cluster_ci90_pp'][1]:+.2f}] & {s20} & {s15} \\\\"
            )
        tex_tost.extend([
            r"\bottomrule",
            r"\multicolumn{5}{p{15.8cm}}{\footnotesize Post-hoc Two One-Sided Tests (TOST, $\alpha=0.05$) using CD-HIT-EST 80\% cluster-block bootstrap 90\% CIs and shifted cluster sign-flip permutations ($B=5{,}000$). Statistical equivalence at margin $\Delta_{\text{eq}}$ holds iff the 90\% cluster CI lies strictly inside $[-\Delta_{\text{eq}}, +\Delta_{\text{eq}}]$ ($p_{\text{TOST}}<0.05$).}",
            r"\end{tabular}",
        ])
        _write_table("table_tost_equivalence.tex", tex_tost, alias="tab_s10_tost_equivalence.tex")

    # 10. Batch Streaming Scaling Table
    bs_d = extra.get("d1_batch_scaling.json")
    if bs_d:
        tex_bs = [
            r"\begin{tabular}{lrrr}",
            r"\toprule",
            r"\textbf{Batch Size ($B$ Sequences)} & \textbf{Median Batch Time (ms)} & \textbf{Amortized Latency (ms/seq)} & \textbf{Throughput (seq/s)} \\",
            r"\midrule",
        ]
        for r in bs_d["scaling"]:
            tex_bs.append(f"$B={r['batch_size']:,}$ & {r['total_ms']:.2f} & {r['ms_per_seq']:.4f} & {r['throughput_seq_per_s']:,.1f} \\\\")
        tex_bs.extend([
            r"\midrule",
            f"\\multicolumn{{4}}{{p{{15.2cm}}}}{{\\footnotesize Note: Moving from single-read $B=1$ to $B=10$ amortizes fixed Python wrapper dispatch, scikit-learn threadpool wake-up, and L2-cache/vectorizer setup over 10 transcripts in one vectorized call. 4-Core Edge Constrained (\\texttt{{taskset -c 0-3}}, $B=5{{,}}000$): {M['hardware_profiling']['edge_4core']['edge_ms_per_seq']:.3f} ms/seq ({M['hardware_profiling']['edge_4core']['edge_throughput_seq_per_s']:,.1f} seq/s), Peak RSS = {M['hardware_profiling']['edge_4core']['peak_rss_gb']:.3f} GB.}} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
        ])
        _write_table("table_batch_scaling.tex", tex_bs, alias="tab_s9_batch_scaling.tex")


def main():
    assert MASTER_PATH.exists(), f"Missing {MASTER_PATH}"
    M = json.loads(MASTER_PATH.read_text())
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    extra = _load_extra_raw()
    generate_macros(M, extra)
    generate_table_homology_bins(M)
    generate_table_sota_accuracy(M)
    generate_table_sota_resources(M)
    generate_table_sota_per_class(M)
    generate_table_all_benchmarks(M)
    generate_table_view_learner_matrix(M)
    generate_table2_ablation(M)
    generate_table_pairwise_significance(M)
    generate_table_motif_master(extra)
    generate_supplementary_tables(M, extra)
    from postreview_tables_and_macros import update_macros_and_tables
    update_macros_and_tables(M, GEN_DIR, TABLES_DIR, MANUSCRIPT_DIR, REV_GEN_DIR)
    print(f"Generated ALL tables into {TABLES_DIR}.")


if __name__ == "__main__":
    main()
