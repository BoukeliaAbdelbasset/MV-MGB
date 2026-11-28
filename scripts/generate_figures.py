#!/usr/bin/env python3
"""
scripts/generate_figures.py
SINGLE SOURCE OF TRUTH (SSOT) FIGURE COMPILER (600 DPI PDF + PNG)
Reads ONLY artifacts/results_master.json and artifacts/raw/ to render ALL:
  - Main Figures: Fig 3..13 (fig_f3..fig_f15)
  - Supplementary Figures: Fig S1..S3 (fig_f2, fig_f6, fig_f9)
Outputs identically into:
  - visualizations/<name>.{pdf,png}
  - Manuscripts/Major_Revision/latex_source/figures/<name>.{pdf,png}
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde
from sklearn.metrics import auc, confusion_matrix, f1_score, precision_recall_fscore_support, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import load_split_by_name  # noqa: E402

MASTER_PATH = ROOT / "artifacts" / "results_master.json"
RAW_DIR = ROOT / "artifacts" / "raw"
ROOT_FIG_DIR = ROOT / "visualizations"
MS_FIG_DIR = ROOT.parent / "Manuscripts" / "Major_Revision" / "latex_source" / "figures"
REV_GEN_FIG_DIR = ROOT.parent / "Manuscripts" / "Major_Revision" / "generated" / "figures"
SUPP_FIG_DIR = ROOT / "Manuscript" / "supplementary" / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12.5,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig, base_name: str, is_supp: bool = False):
    ROOT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = ROOT_FIG_DIR / f"{base_name}.pdf"
    png_out = ROOT_FIG_DIR / f"{base_name}.png"
    fig.savefig(pdf_out, dpi=600, bbox_inches="tight")
    fig.savefig(png_out, dpi=600, bbox_inches="tight")
    plt.close(fig)
    if MS_FIG_DIR.parent.exists():
        MS_FIG_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_out, MS_FIG_DIR / f"{base_name}.pdf")
        shutil.copy2(png_out, MS_FIG_DIR / f"{base_name}.png")
    if REV_GEN_FIG_DIR.parent.parent.exists():
        REV_GEN_FIG_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_out, REV_GEN_FIG_DIR / f"{base_name}.pdf")
        shutil.copy2(png_out, REV_GEN_FIG_DIR / f"{base_name}.png")
    if is_supp and SUPP_FIG_DIR.exists():
        shutil.copy2(pdf_out, SUPP_FIG_DIR / f"{base_name}.pdf")
        shutil.copy2(png_out, SUPP_FIG_DIR / f"{base_name}.png")
    print(f"Saved 600 DPI PDF+PNG: {base_name}")


# ------------------------------------------------------------------------------
# Figure 3: SOTA Forest Plot with 95% CIs / Mean±SD (Tier 1 vs Tier 2)
# ------------------------------------------------------------------------------
def plot_figure_3_sota_forest(M: dict):
    d1 = M["dataset1"]
    bs = d1["reproduced_baselines"]
    mv1 = d1["mv_mgb"]
    ref = mv1["refit_10seed"]

    entries = []
    # Tier 1 Reproduced (Accuracy, err_lo, err_hi, MacroF1, TierLabel)
    def add_stoch(name, d):
        entries.append((name, d["accuracy_mean"] * 100, d["accuracy_std"] * 100, d["accuracy_std"] * 100, d["macro_f1_mean"] * 100, "Tier 1"))

    def add_det(name, d, acc_k="accuracy", mf1_k="macro_f1"):
        acc = d[acc_k] * 100
        ci = d.get("ci95_accuracy")
        elo = (acc - ci[0] * 100) if ci else 0.0
        ehi = (ci[1] * 100 - acc) if ci else 0.0
        entries.append((name, acc, elo, ehi, d[mf1_k] * 100, "Tier 1"))

    add_stoch("Transformer (4-Layer Tuned)", bs["transformer"])
    add_stoch("ncRDeep (2-Layer CNN)", bs["ncrdeep"])
    add_stoch("BiLSTM (Tuned)", bs["bilstm"])
    add_stoch("ncrna-deep (5-Layer CNN)", bs["ncrna_deep"])
    add_det("RiNALMo-micro (Frozen)", bs["rinalmo_micro_frozen"])
    add_stoch("Biophysical-Only HistGBDT", bs["biophysical_only_gbdt"])
    add_stoch("CNN-BiLSTM-Attention", bs["cnn_bilstm_attn"])
    add_stoch("k-mer SVD + LightGBM", bs["kmer_lightgbm"])
    add_det("BLASTN-short", bs["blastn_short"])
    add_stoch("TF-IDF Linear SVM", bs["tfidf_linear_svm"])
    add_stoch("Early-Fusion HistGBDT", bs["early_fusion_gbdt"])
    add_det("BLASTN", bs["blastn"])
    add_stoch("RiNALMo-micro (Fine-Tuned)", bs["rinalmo_micro_finetuned"])
    add_stoch("MMnc (GIN + MXfold2/ViennaRNA)", bs["mmnc"])
    add_stoch("RNA-FM (Fine-Tuned)", bs["rnafm_finetuned"])
    add_det("RNA-FM (Frozen Probe)", bs["rnafm_frozen"])
    entries.append(("MV-MGB (Fold-Average, 10-Seed)", mv1["fold_average_10seed"]["accuracy_mean"] * 100, mv1["fold_average_10seed"]["accuracy_std"] * 100, mv1["fold_average_10seed"]["accuracy_std"] * 100, mv1["fold_average_10seed"]["macro_f1_mean"] * 100, "MV"))
    entries.append(("MV-MGB (Refit, 10-Seed Mean±SD)", ref["accuracy_mean"] * 100, ref["accuracy_std"] * 100, ref["accuracy_std"] * 100, ref["macro_f1_mean"] * 100, "MV"))
    add_det("Infernal cmscan (2,571 CMs, E≤0.01)", bs["infernal_cmscan_e001"], acc_k="overall_accuracy", mf1_k="macro_f1_13class")

    # Sort Tier 1 ascending by accuracy; prepend Tier 2 Published Literature below separator
    t1_sorted = sorted(entries, key=lambda x: x[1])
    t2_pub = [
        ("nRC (Published, External Split)*", 78.40, 0.0, 0.0, 77.90, "Tier 2"),
        ("RNAGCN (Published, External Split)*", 85.20, 0.0, 0.0, 84.90, "Tier 2"),
        ("MFPred (Published, External Split)*", 88.40, 0.0, 0.0, 88.10, "Tier 2"),
    ]
    all_rows = t2_pub + [("", np.nan, 0.0, 0.0, np.nan, "SPACER")] + t1_sorted

    fig, ax = plt.subplots(figsize=(10.5, 8.6), constrained_layout=True)
    y = np.arange(len(all_rows))
    h = 0.36
    for i, (name, acc, elo, ehi, mf1, grp) in enumerate(all_rows):
        if grp == "SPACER":
            continue
        if grp == "Tier 2":
            ax.barh(i + h / 2, acc, height=h, color="#cbd5e1", edgecolor="#475569", hatch="///", alpha=0.85, label="Accuracy (Tier 2 Published*)" if i == 0 else "")
            ax.barh(i - h / 2, mf1, height=h, color="#e2e8f0", edgecolor="#64748b", hatch="...", alpha=0.85, label="Macro-F1 (Tier 2 Published*)" if i == 0 else "")
        elif grp == "MV":
            ax.barh(i + h / 2, acc, height=h, color="#dc2626", alpha=0.92, label="MV-MGB Accuracy (Tier 1)" if i == len(all_rows) - 2 else "")
            ax.barh(i - h / 2, mf1, height=h, color="#f97316", alpha=0.85, label="MV-MGB Macro-F1 (Tier 1)" if i == len(all_rows) - 2 else "")
            ax.errorbar(acc, i + h / 2, xerr=[[elo], [ehi]], fmt="none", ecolor="black", elinewidth=1.2, capsize=2.5)
        else:
            col_a = "#0f766e" if "Infernal" in name or "BLASTN" in name else "#2563eb"
            col_f = "#5eead4" if "Infernal" in name or "BLASTN" in name else "#93c5fd"
            ax.barh(i + h / 2, acc, height=h, color=col_a, alpha=0.88, label="Baseline Accuracy (Tier 1)" if name.startswith("Transformer") else "")
            ax.barh(i - h / 2, mf1, height=h, color=col_f, alpha=0.88, label="Baseline Macro-F1 (Tier 1)" if name.startswith("Transformer") else "")
            if elo > 0 or ehi > 0:
                ax.errorbar(acc, i + h / 2, xerr=[[elo], [ehi]], fmt="none", ecolor="#1e293b", elinewidth=1.0, capsize=2.0)
        ax.text(max(acc, mf1) + max(ehi, 0.25) + 0.3, i + 0.02, f"{acc:.2f}% / {mf1:.2f}%", va="center", fontsize=7.5, fontweight="bold" if grp == "MV" else "normal")

    ax.axhline(3.0, color="#334155", linestyle="--", linewidth=1.1)
    ax.text(72.5, 3.05, "  Tier 1: Identical Dataset 1 Split (N = 2,253) ↑   |   Tier 2: Published Literature (Non-Comparable) ↓", va="center", fontsize=8, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    ax.set_yticks([i for i, r in enumerate(all_rows) if r[5] != "SPACER"])
    ax.set_yticklabels([r[0] for r in all_rows if r[5] != "SPACER"])
    ax.set_xlim(72, 105.5)
    ax.set_xlabel("Classification Accuracy (%) / Macro-F1 (%)")
    ax.set_title(r"Dataset 1 Classification Performance Across Paradigms ($N_{\mathrm{test}} = 2{,}253$)")
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    save_fig(fig, "fig_f3_sota_forest")


# ------------------------------------------------------------------------------
# Figure 4: Pareto Efficiency (Accuracy vs Latency) + Electrical Energy Panel (b)
# ------------------------------------------------------------------------------
def plot_figure_4_pareto_energy(M: dict):
    hw = M["hardware_profiling"]
    hm = hw["models"]
    pwr = hw["energy_per_100k_seqs"]["mv_mgb"]
    d1 = M["dataset1"]
    bs = d1["reproduced_baselines"]
    par = M["metadata"]["parameter_counts"]

    pts = [
        ("MV-MGB (Proposed, CPU)", d1["mv_mgb"]["refit_10seed"]["accuracy_mean"] * 100, hm["mv_mgb"]["single_read_b1_ms"], "o", "#dc2626", 150, hm["mv_mgb"]["batch_ms_per_seq"]),
        ("TF-IDF SVM (CPU)", bs["tfidf_linear_svm"]["accuracy_mean"] * 100, hm["tfidf_logistic_svm"]["single_read_b1_ms"], "o", "#2563eb", 70, hm["tfidf_logistic_svm"]["batch_ms_per_seq"]),
        ("BLASTN-short (24-CPU)", bs["blastn_short"]["accuracy"] * 100, hm["blastn_short"]["single_read_b1_ms"], "o", "#0284c7", 80, hm["blastn_short"]["batch_ms_per_seq"]),
        ("Infernal cmscan (CPU)", bs["infernal_cmscan_e001"]["overall_accuracy"] * 100, hm["infernal_cmscan"]["single_read_b1_ms"], "o", "#0f766e", 110, hm["infernal_cmscan"]["batch_ms_per_seq"]),
        ("Transformer (GPU)", bs["transformer"]["accuracy_mean"] * 100, hm["transformer"]["single_read_b1_ms"], "^", "#7c3aed", 95, hm["transformer"]["batch_ms_per_seq"]),
        ("ncrna-deep (GPU)", bs["ncrna_deep"]["accuracy_mean"] * 100, hm["ncrna_deep"]["single_read_b1_ms"], "^", "#9333ea", 95, hm["ncrna_deep"]["batch_ms_per_seq"]),
        ("RiNALMo-micro (GPU)", bs["rinalmo_micro_finetuned"]["accuracy_mean"] * 100, hm["rinalmo_micro"]["single_read_b1_ms"], "^", "#d97706", 145, hm["rinalmo_micro"]["batch_ms_per_seq"]),
        ("RNA-FM (GPU)", bs["rnafm_finetuned"]["accuracy_mean"] * 100, hm["rnafm"]["single_read_b1_ms"], "^", "#ea580c", 185, hm["rnafm"]["batch_ms_per_seq"]),
    ]
    if "mmnc" in hm:
        pts.append(("MMnc (GPU)", bs["mmnc"]["accuracy_mean"] * 100, hm["mmnc"]["single_read_b1_ms"], "^", "#0891b2", 110, hm["mmnc"]["batch_ms_per_seq"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)

    # Panel (a)
    for lbl, acc, lat_b1, mk, col, sz, _ in pts:
        ax1.scatter(lat_b1, acc, marker=mk, color=col, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
        dx, dy, ha = (8, -4, "left")
        if "Infernal" in lbl:
            dx, dy, ha = (-125, -14, "left")
        elif "TF-IDF" in lbl:
            dx, dy, ha = (6, 7, "left")
        elif "RNA-FM" in lbl:
            dx, dy, ha = (8, 5, "left")
        elif "RiNALMo" in lbl:
            dx, dy, ha = (2, -22, "center")
        elif "MMnc" in lbl:
            dx, dy, ha = (10, -3, "left")
        ax1.annotate(lbl, (lat_b1, acc), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8, fontweight="bold" if "MV-MGB" in lbl else "normal")
    ax1.set_xscale("log")
    ax1.set_xlim(0.4, 2200)
    ax1.set_ylim(80, 100.5)
    ax1.set_xlabel("Single-Read (B = 1) End-to-End Latency (ms, log scale)")
    ax1.set_ylabel("Dataset 1 Accuracy (%)")
    ax1.set_title("(a) Accuracy vs Single-Read End-to-End Latency")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.scatter([], [], marker="o", color="#475569", s=70, label="CPU Execution (i7-14700K)")
    ax1.scatter([], [], marker="^", color="#475569", s=70, label="GPU Execution (RTX A2000 12GB)")
    ax1.legend(loc="lower right", fontsize=8)

    # Panel (b): Measured GPU NVML Energy + Honest Intel RAPL CPU status
    e_labels = ["ncrna-deep\n(GPU NVML)", "Transformer\n(GPU NVML)", "RiNALMo-micro\n(GPU NVML)", "RNA-FM\n(GPU NVML)"]
    e_vals = [
        hm["ncrna_deep"]["gpu_energy_kwh_per_100k"],
        hm["transformer"]["gpu_energy_kwh_per_100k"],
        hm["rinalmo_micro"]["gpu_energy_kwh_per_100k"],
        hm["rnafm"]["gpu_energy_kwh_per_100k"],
    ]
    e_watts = [
        hm["ncrna_deep"]["gpu_avg_power_watts"],
        hm["transformer"]["gpu_avg_power_watts"],
        hm["rinalmo_micro"]["gpu_avg_power_watts"],
        hm["rnafm"]["gpu_avg_power_watts"],
    ]
    cols = ["#9333ea", "#7c3aed", "#d97706", "#ea580c"]
    if "mmnc" in hm:
        e_labels.insert(2, "MMnc\n(GPU NVML)")
        e_vals.insert(2, hm["mmnc"]["gpu_energy_kwh_per_100k"])
        e_watts.insert(2, hm["mmnc"]["gpu_avg_power_watts"])
        cols.insert(2, "#0891b2")
    if pwr.get("energy_kwh_per_100k") is not None:
        e_labels.insert(0, "MV-MGB\n(CPU RAPL)")
        e_vals.insert(0, pwr["energy_kwh_per_100k"])
        e_watts.insert(0, pwr["avg_package_power_watts"])
        cols.insert(0, "#dc2626")

    x = np.arange(len(e_labels))
    bars = ax2.bar(x, e_vals, color=cols, alpha=0.88, edgecolor="black", linewidth=0.7)
    ax2.set_yscale("log")
    ax2.set_ylim(5e-5, max(2e-2, max(e_vals) * 4.5))
    for b, ev, ew in zip(bars, e_vals, e_watts):
        ax2.text(b.get_x() + b.get_width() / 2, ev * 1.15, f"{ev:.5f}\n({ew:.1f} W)", ha="center", va="bottom", fontsize=7.5)
    if pwr.get("energy_kwh_per_100k") is None:
        ax2.text(0.02, 0.96, "CPU Intel RAPL Note: Direct package energy unmeasured\n(/sys/class/powercap/intel-rapl:0/energy_uj is mode 0400 root-only);\nnot estimated via TDP heuristics.",
                 transform=ax2.transAxes, va="top", ha="left", fontsize=7.5,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef3c7", edgecolor="#d97706"))
    ax2.set_xticks(x)
    ax2.set_xticklabels(e_labels, fontsize=8)
    ax2.set_ylabel(r"Measured Electrical Energy (kWh / $10^5$ reads, log)")
    ax2.set_title("(b) Hardware-Measured Electrical Energy Consumption")
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.4)

    save_fig(fig, "fig_f4_pareto_energy")


# ------------------------------------------------------------------------------
# Figure 5 (fig_f12): View x Learner OOF Matrix (Table 7) + Fusion Ablations (Table 8)
# ------------------------------------------------------------------------------
def plot_figure_12_ablation_matrix(M: dict):
    t7 = M["dataset1"]["table7_nested_oof_selection"]
    rows_v = ["view1_tfidf", "view2_nv", "view3_bsf", "view4_bsp"]
    v_labels = ["View 1: TF-IDF (35kD)", "View 2: Natural Vec (21D)", "View 3: BSF (22D)", "View 4: Pos./Stacking Splines (60D)"]
    cands = ["LogisticRegression", "LinearSVC_Calibrated", "HistGradientBoostingClassifier", "RandomForestClassifier", "MLPClassifier"]
    c_labels = ["LogReg", "LinSVC", "HistGBDT", "RF", "MLP"]

    mat = np.full((4, 5), np.nan)
    for i, vk in enumerate(rows_v):
        for j, ck in enumerate(cands):
            if ck in t7[vk]:
                mat[i, j] = t7[vk][ck]["oof_accuracy"] * 100.0

    # Dedicated GridSpec so colorbar never collides with Panel (b) y-axis!
    fig = plt.figure(figsize=(14.5, 5.6), constrained_layout=True)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 0.045, 1.15], wspace=0.06)
    ax1 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    mask = np.isnan(mat)
    sns.heatmap(mat, mask=mask, annot=True, fmt=".2f", cmap="YlGnBu", cbar_ax=cax,
                xticklabels=c_labels, yticklabels=v_labels, ax=ax1, linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Inner-CV OOF Accuracy (%)"})
    ax1.set_title("(a) Table 7 Inner-CV OOF Accuracy (%) Matrix")
    ax1.set_xlabel("Candidate Tier-1 Estimator")

    arch = M["dataset1"]["architecture_ablations"]
    bs = M["dataset1"]["reproduced_baselines"]
    mv1 = M["dataset1"]["mv_mgb"]
    bars_spec = [
        ("View 3 Solo (BSF)", arch["single_views"]["view3_bsf"]["accuracy_mean"] * 100, arch["single_views"]["view3_bsf"]["accuracy_std"] * 100),
        ("View 2 Solo (NV)", arch["single_views"]["view2_nv"]["accuracy_mean"] * 100, arch["single_views"]["view2_nv"]["accuracy_std"] * 100),
        ("View 4 Solo (Pos./Stacking)", arch["single_views"]["view4_bsp"]["accuracy_mean"] * 100, arch["single_views"]["view4_bsp"]["accuracy_std"] * 100),
        ("Physical Only Stack (No V1)", arch["leave_one_view_out"]["without_view1_tfidf"]["accuracy_mean"] * 100, arch["leave_one_view_out"]["without_view1_tfidf"]["accuracy_std"] * 100),
        ("Random-Subset Stacking", arch["random_subset_stacking"]["accuracy_mean"] * 100, arch["random_subset_stacking"]["accuracy_std"] * 100),
        ("View 1 Solo (TF-IDF)", arch["single_views"]["view1_tfidf"]["accuracy_mean"] * 100, arch["single_views"]["view1_tfidf"]["accuracy_std"] * 100),
        ("Early-Fusion HistGBDT", bs["early_fusion_gbdt"]["accuracy_mean"] * 100, bs["early_fusion_gbdt"]["accuracy_std"] * 100),
        ("Unreduced 35,103D LightGBM", arch["unreduced_early_fusion_lgbm"]["accuracy_mean"] * 100, arch["unreduced_early_fusion_lgbm"]["accuracy_std"] * 100),
        ("Without View 3 (V1+V2+V4)", arch["leave_one_view_out"]["without_view3_bsf"]["accuracy_mean"] * 100, arch["leave_one_view_out"]["without_view3_bsf"]["accuracy_std"] * 100),
        ("Without View 4 (V1+V2+V3)", arch["leave_one_view_out"]["without_view4_bsp"]["accuracy_mean"] * 100, arch["leave_one_view_out"]["without_view4_bsp"]["accuracy_std"] * 100),
        ("MV-MGB Fold-Average", mv1["fold_average_10seed"]["accuracy_mean"] * 100, mv1["fold_average_10seed"]["accuracy_std"] * 100),
        ("MV-MGB Refit (Full 52D)", mv1["refit_10seed"]["accuracy_mean"] * 100, mv1["refit_10seed"]["accuracy_std"] * 100),
        ("Hybrid (52D + OOF PLS)", arch["hybrid_pls_refit"]["accuracy_mean"] * 100, arch["hybrid_pls_refit"]["accuracy_std"] * 100),
        ("Hybrid (52D + OOF SVD)", arch["hybrid_svd_refit"]["accuracy_mean"] * 100, arch["hybrid_svd_refit"]["accuracy_std"] * 100),
    ]
    yp = np.arange(len(bars_spec))
    vals = [b[1] for b in bars_spec]
    errs = [b[2] for b in bars_spec]
    cols = ["#94a3b8"] * 6 + ["#3b82f6"] * 4 + ["#dc2626", "#b91c1c", "#0f766e", "#047857"]
    ax2.barh(yp, vals, xerr=errs, color=cols, alpha=0.88, capsize=2.2)
    ax2.set_yticks(yp)
    ax2.set_yticklabels([b[0] for b in bars_spec], fontsize=8)
    ax2.set_xlim(70, 99.5)
    ax2.set_xlabel("Dataset 1 Held-Out Test Accuracy (% [10-Seed Mean ± SD])")
    ax2.set_title("(b) Table 8 Ablation & Fusion Topology Comparison")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax2.text(v + e + 0.25, i, f"{v:.2f}%", va="center", fontsize=7.5, fontweight="bold" if "MV-MGB" in bars_spec[i][0] else "normal")

    save_fig(fig, "fig_f12_ablation_matrix")


# ------------------------------------------------------------------------------
# Figure 6 (fig_f5): Confusion Matrix (a) & Top-3 Per-Class F1 Comparison (b)
# ------------------------------------------------------------------------------
def plot_figure_5_confusion_perclass(M: dict):
    d_mv = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    classes = sorted(d_mv["classes"].tolist())
    cm = confusion_matrix(d_mv["y_true"], d_mv["y_pred"], labels=classes)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    mv_f1 = f1_score(d_mv["y_true"], d_mv["y_pred"], labels=classes, average=None, zero_division=0)

    # Read exact seed42 predictions for top-3 Table 5 baselines directly from artifacts/raw/
    top3 = [
        ("RNA-FM (Frozen)", RAW_DIR / "dataset1_rnafm_frozen_seed42.npz", "#2563eb"),
        ("MMnc (GIN + MXfold2/ViennaRNA)", RAW_DIR / "dataset1_mmnc_seed42.npz", "#0f766e"),
        ("RiNALMo-micro (FT)", RAW_DIR / "dataset1_rinalmo_finetuned_seed42.npz", "#d97706"),
    ]
    top3_f1 = {}
    for lbl, npz_p, _ in top3:
        bd = np.load(npz_p, allow_pickle=True)
        top3_f1[lbl] = f1_score(bd["y_true"], bd["y_pred"], labels=classes, average=None, zero_division=0)

    fig = plt.figure(figsize=(15.0, 6.4), constrained_layout=True)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 0.04, 1.05], wspace=0.06)
    ax1 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    ann = np.array([[f"{cm_norm[i,j]*100:.0f}%" if cm[i, j] > 0 else "" for j in range(len(classes))] for i in range(len(classes))])
    sns.heatmap(cm_norm, annot=ann, fmt="", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax1, cbar_ax=cax, linewidths=0.4, cbar_kws={"label": "Row Recall Fraction"})
    ax1.set_title("(a) Row-Normalized Confusion Matrix (N = 2,253)")
    ax1.set_xlabel("Predicted Family")
    ax1.set_ylabel("True Family")
    ax1.tick_params(axis="x", rotation=40)

    y = np.arange(len(classes))
    bh = 0.20
    ax2.barh(y + 1.5 * bh, mv_f1, height=bh, color="#dc2626", label="MV-MGB (Proposed)")
    for k_i, (lbl, _, col) in enumerate(top3):
        ax2.barh(y + (0.5 - k_i) * bh, top3_f1[lbl], height=bh, color=col, alpha=0.82, label=lbl)
    ax2.set_yticks(y)
    ax2.set_yticklabels(classes)
    ax2.set_xlim(0.75, 1.03)
    ax2.set_xlabel("Per-Class F1-Score (Dataset 1 Seed 42)")
    ax2.set_title("(b) Per-Class F1 vs Top-3 Reproduced Baselines (Table 5)")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)

    save_fig(fig, "fig_f5_confusion_perclass")


# ------------------------------------------------------------------------------
# Figure 7 (fig_f11): Real 15-Bin Reliability Diagram & Risk-Coverage Curve
# ------------------------------------------------------------------------------
def plot_figure_11_calibration_risk(M: dict):
    cal_d = np.load(RAW_DIR / "dataset1_mvmgb_calibrated_seed42.npz", allow_pickle=True)
    y_int = cal_d["y_true_int"]
    p_uncal = cal_d["uncal_probs"]
    p_cal = cal_d["cal_probs"]
    T_opt = float(cal_d["T_opt"])
    cal_m = M["dataset1"]["calibration"]["models"]["mv_mgb_refit"]

    def reliability_bins(probs, n_bins=15):
        conf = np.max(probs, axis=1)
        corr = (np.argmax(probs, axis=1) == y_int).astype(float)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        xs, ys, cnts = [], [], []
        for i in range(n_bins):
            m = (conf > edges[i]) & (conf <= edges[i + 1]) if i > 0 else (conf >= edges[i]) & (conf <= edges[i + 1])
            if np.any(m):
                xs.append(float(np.mean(conf[m])))
                ys.append(float(np.mean(corr[m])))
                cnts.append(int(np.sum(m)))
        return np.array(xs), np.array(ys), np.array(cnts)

    ux, uy, _ = reliability_bins(p_uncal, 15)
    cx, cy, _ = reliability_bins(p_cal, 15)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), constrained_layout=True)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    ax1.plot(ux, uy, "s-", color="#ea580c", lw=1.6, ms=5,
             label=f"Uncalibrated (ECE={cal_m['uncalibrated']['ece']:.4f}, Brier={cal_m['uncalibrated']['brier']:.4f})")
    ax1.plot(cx, cy, "o-", color="#16a34a", lw=2.0, ms=5.5,
             label=f"OOF Temp-Scaled T={T_opt:.3f} (ECE={cal_m['calibrated']['ece']:.4f}, Brier={cal_m['calibrated']['brier']:.4f})")
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel(r"Predicted Confidence ($\max_k p_k$)")
    ax1.set_ylabel("Empirical Top-1 Accuracy")
    ax1.set_title("(a) 15-Bin Reliability Diagram (Dataset 1, N = 2,253)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.45)

    max_p = np.max(p_cal, axis=1)
    corr = (np.argmax(p_cal, axis=1) == y_int)
    taus = np.linspace(0.25, 0.99, 60)
    covs, accs = [], []
    for t in taus:
        m = max_p >= t
        if np.sum(m) >= 10:
            covs.append(np.mean(m) * 100.0)
            accs.append(np.mean(corr[m]) * 100.0)
    ax2.plot(covs, accs, "-", color="#2563eb", lw=2.2, label="Calibrated Selective Accuracy Frontier")
    for op_t, col, off in [(0.90, "#dc2626", (-95, -24)), (0.80, "#0f766e", (-95, -18))]:
        m = max_p >= op_t
        c_v, a_v = np.mean(m) * 100.0, np.mean(corr[m]) * 100.0
        ax2.scatter([c_v], [a_v], color=col, s=55, zorder=5)
        ax2.annotate(f"$\\tau={op_t:.2f}$\nCov={c_v:.1f}%, Acc={a_v:.2f}%", (c_v, a_v),
                     textcoords="offset points", xytext=off, fontsize=8, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
    ax2.set_xlabel("Coverage (% Retained Known Reads)")
    ax2.set_ylabel("Selective Accuracy on Accepted Reads (%)")
    ax2.set_title("(b) Empirical Selective Risk-Coverage Curve")
    ax2.set_xlim(50, 102)
    ax2.set_ylim(95, 100.2)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=8)

    save_fig(fig, "fig_f11_calibration_risk")


# ------------------------------------------------------------------------------
# Figure 8 (fig_f7): Biophysical View 4 Controls + ViennaRNA (a) & Homology Bins (b)
# ------------------------------------------------------------------------------
def plot_figure_7_biophysical_profiles(M: dict):
    vp = np.load(RAW_DIR / "d1_viennarna_per_seq.npz", allow_pickle=True)
    v4 = M["dataset1"]["view4_controls"]
    bins = {b["label"]: b for b in M["dataset1"]["homology_bins"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), constrained_layout=True)

    # Panel (a): ViennaRNA Pearson correlations (12-basis B-spline mean + raw signal annotation) & View 4 controls
    bars_a = [
        ("Ch4 Turner $\\Delta G^\\circ$\n(B-spline) vs MFE/$L$", float(vp["r_dG_vs_mfe"]), "#2563eb"),
        ("Ch5 $\\Psi_{\\mathrm{pair}}$\n(B-spline) vs Paired", float(vp["r_psi_vs_paired"]), "#0f766e"),
        ("Permuted $\\Delta G^\\circ$ Table\nvs Vienna MFE/$L$", float(vp["r_perm_dG_vs_mfe"]), "#94a3b8"),
    ]
    x_a = np.arange(len(bars_a))
    vals_a = [b[1] for b in bars_a]
    cols_a = [b[2] for b in bars_a]
    b_objs = ax1.bar(x_a, vals_a, width=0.52, color=cols_a, edgecolor="black", linewidth=0.7, alpha=0.88)
    for bo, va in zip(b_objs, vals_a):
        ax1.text(bo.get_x() + bo.get_width() / 2, va + 0.015, f"r = {va:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0.0, 0.78)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels([b[0] for b in bars_a])
    ax1.set_ylabel("Pearson Correlation r Across N = 2,253 Transcripts")
    ax1.set_title("(a) Physical Fold Grounding (ViennaRNA) & View 4 Controls")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    vr_raw = v4["viennarna_validation_n2253"]
    note_txt = (
        "View 4 Standalone Tier-1 / Full Stack (Dataset 1):\n"
        f"• Full View 4 (60D):    {v4['full_turner_tier1_acc']*100:.2f}% / {v4['full_turner_stack_acc']*100:.2f}%\n"
        f"• No $\\Delta G^\\circ$ Channel (48D):  {v4['no_dG_tier1_acc']*100:.2f}% / {v4['no_dG_stack_acc']*100:.2f}%\n"
        f"• Permuted $\\Delta G^\\circ$ (10 tbl): {v4['permuted_dG_tier1_acc']*100:.2f}% / {v4['permuted_dG_stack_acc']*100:.2f}%\n"
        f"• Pos. Comp Only (60D): {v4['positional_only_acc']*100:.2f}% / {v4['positional_only_stack_acc']*100:.2f}%\n"
        f"Raw pre-spline r: Ch4={vr_raw['channel4_turner_dG_vs_mfe_per_nt_r']:.4f}, "
        f"Ch5={vr_raw['channel5_psi_pair_vs_paired_frac_r']:.4f}\n"
        "Honest Audit: Positional dinucleotide geometry drives View 4."
    )
    ax1.text(0.97, 0.96, note_txt, transform=ax1.transAxes, va="top", ha="right", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#64748b"))

    # Panel (b): Homology identity bins summing strictly to 2,253 with distinct Acc & Macro-F1 bars
    order = ["<50%", "50-70%", "70-80%", "80-100%"]
    lbls_b = [f"{bk}\n(n={bins[bk]['n']:,})" for bk in order]
    accs_b = [bins[bk]["accuracy"] * 100 for bk in order]
    mf1s_b = [bins[bk]["macro_f1"] * 100 for bk in order]
    x_b = np.arange(len(order))
    w_b = 0.35
    b1 = ax2.bar(x_b - w_b / 2, accs_b, width=w_b, color="#2563eb", label="Accuracy (%)")
    b2 = ax2.bar(x_b + w_b / 2, mf1s_b, width=w_b, color="#f59e0b", label="Macro-F1 (%)")
    for ba, bf in zip(b1, b2):
        ax2.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 0.5, f"{ba.get_height():.2f}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(bf.get_x() + bf.get_width() / 2, bf.get_height() + 0.5, f"{bf.get_height():.2f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(lbls_b)
    ax2.set_ylim(82, 105)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) Edlib Semi-Global Homology Bins (Sum = 2,253)")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.5)

    save_fig(fig, "fig_f7_biophysical_profiles")


# ------------------------------------------------------------------------------
# Figure 9 (fig_f13): Boundary Flanking Noise + Read Corruptions + Confounder Controls
# ------------------------------------------------------------------------------
def plot_figure_13_robustness_perturbations(M: dict):
    conf = M["dataset1"]["confounders_and_corruptions"]
    mv1_acc = M["dataset1"]["mv_mgb"]["accuracy"] * 100
    corr = conf["corruptions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), constrained_layout=True)

    # Panel (a): Flanking Noise (0%..200%) + Substitutions & Indels
    fn = corr["flanking_noise"]
    xs_fn = [0, 25, 50, 100, 200]
    ys_fn = [fn[f"{k}pct"]["accuracy"] * 100 for k in xs_fn]
    ax1.plot(xs_fn, ys_fn, "o-", color="#dc2626", lw=2.2, ms=6, label="Flanking Noise (+% Length)")
    for x0, y0 in zip(xs_fn, ys_fn):
        ax1.text(x0, y0 + 1.8, f"{y0:.2f}%", ha="center", fontsize=7.8, color="#dc2626")

    # Add Substitutions & Indels on clean twin annotation or separate curves against % perturbation rate
    sub = corr["substitutions"]
    ind = corr["indels"]
    tru = corr["truncations"]
    ax1.plot([0, 5, 10, 15, 20], [mv1_acc] + [sub[f"{p}pct"]["accuracy"] * 100 for p in [5, 10, 15, 20]],
             "s--", color="#2563eb", lw=1.8, label="Base Substitutions (% rate)")
    ax1.plot([0, 5, 10, 15], [mv1_acc] + [ind[f"{p}pct"]["accuracy"] * 100 for p in [5, 10, 15]],
             "^:", color="#0f766e", lw=1.8, label="Indel Noise (% rate)")
    ax1.plot([0, 10, 20, 30], [mv1_acc] + [tru[f"{p}pct"]["accuracy"] * 100 for p in [10, 20, 30]],
             "D-.", color="#d97706", lw=1.8, label="Terminal Truncation (% lost)")
    ax1.set_xlabel("Perturbation Magnitude (%) [0% = Clean MV-MGB 95.56%]")
    ax1.set_ylabel("Dataset 1 Test Accuracy (%)")
    ax1.set_title("(a) Flanking Boundary Noise & Sequence Corruption Sweeps")
    ax1.set_ylim(42, 101)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=8)

    # Panel (b): Sequence Order, Length-Matched & Circularity Confounder Controls
    ctrl = [
        ("Native Test (Clean Seed 42)", mv1_acc, "#16a34a"),
        ("Length & Comp Ablated", conf["length_and_composition_ablated_mvmgb"]["accuracy"] * 100, "#2563eb"),
        ("snoRNA Regexes Disabled", conf["disable_snoRNA_regexes"]["accuracy"] * 100, "#0284c7"),
        ("No View 3 (V1+V2+V4)", M["dataset1"]["architecture_ablations"]["leave_one_view_out"]["without_view3_bsf"]["accuracy_mean"] * 100, "#0f766e"),
        ("Length-Matched [70-140]: MV-MGB", conf["length_matched_band_70_140"]["mv_mgb_accuracy"] * 100, "#7c3aed"),
        ("Length-Matched [70-140]: Len-Only", conf["length_matched_band_70_140"]["length_only_accuracy"] * 100, "#f59e0b"),
        ("Length-Only GBDT (Full D1)", conf["length_only_gbdt"]["accuracy_mean"] * 100, "#ea580c"),
        ("Dinuc-Shuffled (Train & Test)", conf["dinuc_shuffled_train_and_test"]["accuracy"] * 100, "#64748b"),
        ("Real-Trained -> Dinuc Shuffle", conf["real_trained_on_dinuc_shuffled_test"]["accuracy"] * 100, "#dc2626"),
    ]
    yp = np.arange(len(ctrl))
    ax2.barh(yp, [c[1] for c in ctrl], color=[c[2] for c in ctrl], alpha=0.88)
    ax2.set_yticks(yp)
    ax2.set_yticklabels([c[0] for c in ctrl], fontsize=8)
    ax2.set_xlim(0, 106)
    ax2.set_xlabel("Accuracy (%)")
    ax2.set_title("(b) Confounder, Sequence-Order & Circularity Controls")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    for i, (_, v, _) in enumerate(ctrl):
        ax2.text(v + 0.8, i, f"{v:.2f}%", va="center", fontsize=7.8)

    save_fig(fig, "fig_f13_robustness_perturbations")


# ------------------------------------------------------------------------------
# Figure 10 (fig_f14): Open-Set Separation (a), ROC (b), Real Cost Sensitivity (c)
# ------------------------------------------------------------------------------
def plot_figure_14_openset_cost_model(M: dict):
    os_d = np.load(RAW_DIR / "177_openset_artifacts.npz", allow_pickle=True)
    probs_c = os_d["probs_closed"].astype(np.float64)
    probs_n = os_d["probs_nov"].astype(np.float64)
    simp_c = os_d["simplex_closed"].astype(np.float64)
    simp_n = os_d["simplex_nov"].astype(np.float64)
    phys_tr = os_d["phys_tr"].astype(np.float64)
    phys_c = os_d["phys_closed"].astype(np.float64)
    phys_n = os_d["phys_nov"].astype(np.float64)
    y_tr_int = os_d["y_tr_int"].astype(int)
    K = probs_c.shape[1]
    y_ood = np.concatenate([np.zeros(len(probs_c), dtype=int), np.ones(len(probs_n), dtype=int)])

    # Exact score vectors for Panels (a) & (b)
    msp_c, msp_n = 1.0 - np.max(probs_c, axis=1), 1.0 - np.max(probs_n, axis=1)
    eps = 1e-12
    ent_c = -np.sum(probs_c * np.log(np.clip(probs_c, eps, 1.0)), axis=1)
    ent_n = -np.sum(probs_n * np.log(np.clip(probs_n, eps, 1.0)), axis=1)
    from scipy.special import logsumexp
    z_c = np.log(np.clip(simp_c.reshape(len(simp_c), 4, K), 1e-6, 1.0)).sum(axis=1)
    z_n = np.log(np.clip(simp_n.reshape(len(simp_n), 4, K), 1e-6, 1.0)).sum(axis=1)
    en_c, en_n = -logsumexp(z_c, axis=1), -logsumexp(z_n, axis=1)

    # Mahalanobis in 103D
    sc_ph = StandardScaler().fit(phys_tr)
    ph_tr_s, ph_c_s, ph_n_s = sc_ph.transform(phys_tr), sc_ph.transform(phys_c), sc_ph.transform(phys_n)
    c_means = np.vstack([ph_tr_s[y_tr_int == c].mean(axis=0) for c in range(K)])
    res_tr = ph_tr_s - c_means[y_tr_int]
    if len(res_tr) > 50000:
        rng = np.random.RandomState(42)
        res_tr = res_tr[rng.choice(len(res_tr), size=50000, replace=False)]
    prec = LedoitWolf().fit(res_tr).precision_
    def _maha(X):
        best = np.full(len(X), np.inf)
        for ci in range(K):
            diff = X - c_means[ci]
            best = np.minimum(best, np.einsum("ij,jk,ik->i", diff, prec, diff))
        return best
    mh_c, mh_n = _maha(ph_c_s), _maha(ph_n_s)

    # 3-Panel Layout: (a), (b), (c)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel (a): MSP (1 - max_p) Density Separation (Known Closed N=21,733 vs Novel Unseen N=7,739)
    ax1.hist(msp_c, bins=40, density=True, alpha=0.55, color="#2563eb", label=f"104 Known Families (N={len(msp_c):,})")
    ax1.hist(msp_n, bins=40, density=True, alpha=0.55, color="#dc2626", label=f"73 Novel Unseen (N={len(msp_n):,})")
    ax1.axvline(0.20, color="black", linestyle="--", lw=1.2, label=r"Threshold $1 - \tau$ ($\tau=0.80$)")
    ax1.set_xlabel(r"Open-Set Uncertainty Score ($1 - \max_k p_k$)")
    ax1.set_ylabel("Normalized Density")
    ax1.set_title("(a) Rfam 177 Known vs Novel Score Separation")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.grid(True, linestyle="--", alpha=0.4)

    from run_calibration_openset_triage_hw_xai import compute_split_conformal_knn
    knn_info = compute_split_conformal_knn(os_d, split_label="rfam177", k=5)
    knn_c, knn_n = knn_info["knn_c"], knn_info["knn_n"]

    # Panel (b): Complete Empirical ROC Curves for all 5 detectors + Split-Conformal q90 operating point
    det_json = M["rfam177_open_set"]["detectors"]
    roc_specs = [
        ("MSP ($1 - \\max p$)", msp_c, msp_n, det_json["msp"]["auroc"], "#dc2626"),
        ("Shannon Entropy", ent_c, ent_n, det_json["entropy"]["auroc"], "#ea580c"),
        ("Tier-1 Free Energy", en_c, en_n, det_json["tier1_energy"]["auroc"], "#2563eb"),
        ("Mahalanobis (103D)", mh_c, mh_n, det_json["mahalanobis_103d"]["auroc"], "#7c3aed"),
        ("$k$-NN Joint (Physical+Simplex)", knn_c, knn_n, det_json["knn_5_joint"]["auroc"], "#16a34a"),
    ]
    for lbl, sc_k, sc_u, auroc_ref, col in roc_specs:
        fpr, tpr, _ = roc_curve(y_ood, np.concatenate([sc_k, sc_u]))
        ax2.plot(fpr, tpr, color=col, lw=2.2 if "k-NN" in lbl else 1.8, label=f"{lbl} (AUROC={auroc_ref:.4f})")
    knn_d = det_json["knn_5_joint"]
    cq90 = knn_d.get("conformal_q90", knn_d["operating_point"])
    ax2.scatter([cq90["fpr_known_false_reject"]], [cq90["tpr_novel_rejection"]],
                color="#16a34a", s=75, marker="D", edgecolor="black", zorder=6,
                label=f"Split-Conformal $q_{{90}}$ ({cq90['known_retention']*100:.1f}% ret / {cq90['novel_rejection']*100:.1f}% rej)")
    ax2.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
    ax2.set_xlabel("False Positive Rate (Known Rejected)")
    ax2.set_ylabel("True Positive Rate (Novel Rejected)")
    ax2.set_title("(b) Empirical Open-Set ROC Curves (Rfam 177)")
    ax2.legend(loc="lower right", fontsize=7.5)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Panel (c): Real Open-World Two-Stage Option-A Cost Sensitivity Surface (Rfam 177 P(known)=70%)
    ow_sg = M["cost_triage"].get("open_world_cost_grid_rfam177_p70") or M["cost_triage"]["sensitivity_grid"]
    df_sg = pd.DataFrame(ow_sg)
    x_col = "FN_to_FP_ratio" if "FN_to_FP_ratio" in df_sg.columns else "review_to_FP_ratio"
    for crev, col, mk in [(0.5, "#16a34a", "o"), (1.0, "#2563eb", "s"), (2.0, "#ea580c", "^")]:
        sub = df_sg[df_sg["C_review"] == crev].sort_values(x_col)
        if not sub.empty:
            ax3.plot(sub[x_col], sub["triaged_cost_per_read"], marker=mk, color=col, lw=2.0,
                     label=f"Open-World Triage ($C_{{\\mathrm{{review}}}}=\\${crev:.1f}$)")
    unt_val = float(df_sg["untriaged_cost_per_read"].iloc[0])
    ax3.axhline(unt_val, color="#dc2626", linestyle="--", lw=1.5,
                label=f"No-Triage Baseline (\\${unt_val:.4f})")
    ax3.set_xlabel(r"False-Negative Cost Ratio ($C_{\mathrm{FN}} / C_{\mathrm{FP}},\ C_{\mathrm{FP}} = \$10$)")
    ax3.set_ylabel("Expected Realized Cost per Read ($)")
    ax3.set_title("(c) Open-World Cost Sensitivity Curves (Table S5)")
    ax3.legend(loc="center right", fontsize=7.5)
    ax3.grid(True, linestyle="--", alpha=0.4)

    save_fig(fig, "fig_f14_openset_cost_model")


# ------------------------------------------------------------------------------
# Figure 11 (fig_f15): Stage Latency Breakdown (a) & Measured Batch Scaling (b)
# ------------------------------------------------------------------------------
def plot_figure_15_efficiency_latency(M: dict):
    stg = M["hardware_profiling"]["mv_mgb_single_read_ms"]["stages"]
    tot = M["hardware_profiling"]["mv_mgb_single_read_ms"]["total_ms"]
    bs = json.loads((RAW_DIR / "d1_batch_scaling.json").read_text())["scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)

    stages_lbls = [
        ("View 2: Natural Vectors", stg["view2_natural_vectors"], "#0f766e"),
        ("View 3: Structural BSF", stg["view3_structural_fingerprints"], "#0284c7"),
        ("View 4: Pos./Stacking B-Splines", stg["view4_stacking_profiles"], "#2563eb"),
        ("View 1: TF-IDF Transform", stg["view1_tfidf_transform"], "#7c3aed"),
        ("Python Dispatch Wrapper", stg.get("pipeline_dispatch_wrapper", 0.0), "#64748b"),
        ("Tier-2: HistGBDT Meta", stg["tier2_meta_histgbdt"], "#d97706"),
        ("Tier-1: Base Inference", stg["tier1_base_inference"], "#dc2626"),
    ]
    stages_lbls = [s for s in stages_lbls if s[1] > 0.0]
    yp = np.arange(len(stages_lbls))
    vals = [s[1] for s in stages_lbls]
    cols = [s[2] for s in stages_lbls]
    ax1.barh(yp, vals, color=cols, alpha=0.88)
    ax1.set_yticks(yp)
    ax1.set_yticklabels([s[0] for s in stages_lbls])
    ax1.set_xlim(0, max(vals) * 1.35)
    ax1.set_xlabel("Median Single-Read Latency (ms)")
    ax1.set_title(f"(a) Single-Read Stage Decomposition (Total = {tot:.2f} ms)")
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    for i, v in enumerate(vals):
        ax1.text(v + 0.5, i, f"{v:.3f} ms ({v/tot*100:.1f}%)", va="center", fontsize=8)

    batches = [r["batch_size"] for r in bs]
    ms_seq = [r["ms_per_seq"] for r in bs]
    thru = [r["throughput_seq_per_s"] for r in bs]
    ln1 = ax2.plot(batches, ms_seq, "o-", color="#2563eb", lw=2.0, label="Amortized Latency (ms/seq)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_ylim(0.45, 220)
    ax2.set_xlabel("Batch Size B (Transcripts per Call, log)")
    ax2.set_ylabel("Amortized Latency per Transcript (ms, log)", color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ln2 = ax2_r.plot(batches, thru, "s--", color="#dc2626", lw=2.0, label="Streaming Throughput (seq/s)")
    ax2_r.set_ylim(-80, 1650)
    ax2_r.set_ylabel("Throughput (Sequences / Second)", color="#dc2626")
    ax2_r.tick_params(axis="y", labelcolor="#dc2626")
    for b_v, th_v in zip(batches, thru):
        if b_v in (1, 100, 1000, 10000):
            ax2_r.annotate(f"{th_v:,.0f}/s", (b_v, th_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color="#dc2626")
    ax2.set_title("(b) End-to-End Batch Streaming Scaling (Raw FASTA)")
    lns = ln1 + ln2
    ax2.legend(lns, [l.get_label() for l in lns], loc="upper center", fontsize=8, frameon=True)

    save_fig(fig, "fig_f15_efficiency_latency")


# ------------------------------------------------------------------------------
# Figure 12 (fig_f8): Motif Spatial Density & Empirical Nucleotide Profiles
# ------------------------------------------------------------------------------
def plot_figure_8_motifs_showcase(M: dict):
    d10 = json.loads((RAW_DIR / "d1_13motifs_table10.json").read_text())
    rel_map = d10["showcase_rel_positions"]
    win_map = d10.get("showcase_windows", {})
    meta_map = {f"{r['family']}:{r['motif']}": r for r in d10["motifs"]}
    panels = [
        ("tRNA:GUUCGA", "tRNA — Motif GUUCGA (TΨC Arm)", "#2563eb"),
        ("ribozyme:CUGAUGAG", "Ribozyme — Motif CUGAUGAG (Hammerhead Core)", "#dc2626"),
        ("CD-box:UGAUG", "CD-box snoRNA — Motif UGAUG (Box C)", "#0f766e"),
        ("Intron_gpII:AGCCG", "Group II Intron — Motif AGCCG (Domain V)", "#7c3aed"),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(12.6, 10.2), gridspec_kw={"height_ratios": [0.42, 1.0, 0.42, 1.0]}, constrained_layout=True)
    xs = np.linspace(0.0, 1.0, 200)
    nt_colors = {"A": "#16a34a", "C": "#2563eb", "G": "#d97706", "U": "#dc2626"}
    for idx, (key, title, col) in enumerate(panels):
        row_logo = 0 if idx < 2 else 2
        row_kde = row_logo + 1
        col_i = idx % 2
        ax_logo = axes[row_logo, col_i]
        ax = axes[row_kde, col_i]

        # Empirical Nucleotide Frequency / Bits Sequence Logo (observed motif ±2 flanking context)
        wins = win_map.get(key, [])
        if wins:
            L_w = len(wins[0])
            pos_xs = np.arange(L_w)
            for p_i in range(L_w):
                counts = {b: 0 for b in "ACGU"}
                tot = 0
                for w_s in wins:
                    if len(w_s) == L_w and w_s[p_i] in counts:
                        counts[w_s[p_i]] += 1
                        tot += 1
                freqs = {b: counts[b] / max(1, tot) for b in "ACGU"}
                # Information content R_seq = 2 - H (bits)
                H = -sum(f * np.log2(f) for f in freqs.values() if f > 0)
                R = max(0.15, 2.0 - H)
                y_bot = 0.0
                for b, f in sorted(freqs.items(), key=lambda kv: kv[1]):
                    h_b = f * R
                    if h_b > 0.05:
                        ax_logo.bar(p_i, h_b, bottom=y_bot, width=0.82, color=nt_colors[b], alpha=0.88, edgecolor="white", linewidth=0.5)
                        if h_b >= 0.35:
                            ax_logo.text(p_i, y_bot + h_b / 2, b, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
                    y_bot += h_b
            # Highlight core motif positions [2 .. L_w-2)
            ax_logo.axvspan(1.5, L_w - 2.5, color="#f1f5f9", zorder=0)
            ax_logo.set_xticks(pos_xs)
            lbl_pos = [str(p - 2) if p < 2 else (f"+{p - (L_w - 3)}" if p >= L_w - 2 else key.split(":")[1][p - 2]) for p in range(L_w)]
            ax_logo.set_xticklabels(lbl_pos, fontsize=8, fontweight="bold")
            ax_logo.set_ylim(0, 2.15)
            ax_logo.set_ylabel("Bits")
            short_t = title.split(" (")[0]
            ax_logo.set_title(f"{short_t} (n={len(wins)}) — Sequence Logo & Spatial Density", fontsize=9.8)
            ax_logo.grid(axis="y", linestyle="--", alpha=0.3)

        pos = np.asarray(rel_map[key], dtype=np.float64)
        ax.hist(pos, bins=20, range=(0.0, 1.0), density=True, color=col, alpha=0.35, edgecolor=col)
        if len(pos) >= 5 and np.std(pos) > 1e-4:
            kde = gaussian_kde(pos, bw_method=0.22)
            ax.plot(xs, kde(xs), color=col, lw=2.2)
        rm = meta_map[key]
        ax.axvline(rm["peak_u"], color="black", linestyle="--", lw=1.2)
        info = f"Mean $u = {rm['peak_u']:.2f}$\nCluster $\\log_2$FC = {rm['log2_fc']:+.2f}\nMask $\\Delta P$ = {rm['mask_delta_p_full']*100:+.2f}% (No-V3: {rm['mask_delta_p_nov3']*100:+.2f}%)"
        ax.text(0.97, 0.94, info, transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=col, alpha=0.9))
        ax.set_xlabel(r"Normalized Relative Sequence Position $u = j / L$")
        ax.set_ylabel("Empirical Density")
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.4)
    save_fig(fig, "fig_f8_motifs_showcase")


# ------------------------------------------------------------------------------
# Figure 13 (fig_f10): Signed TreeSHAP Beeswarm (a) & 13-Family View Shares (b)
# ------------------------------------------------------------------------------
def plot_figure_10_interpretability_shap(M: dict):
    d = np.load(RAW_DIR / "d1_xai_beeswarm_data.npz", allow_pickle=True)
    Z_te = d["Z_te"]
    sv = d["sv_pred_signed"]
    classes = d["classes"].tolist()
    feat_names = d["feat_names"].tolist()
    shares = d["per_class_shares"]  # (13, 4)
    view_names = d["view_names"].tolist()
    rho_48 = M["dataset1"]["xai_and_motifs"]["treeshap_10seed_stability"]["spearman_52d_vs_48d_mean"]

    # Top 15 meta-features by mean |SHAP|
    mean_abs = np.mean(np.abs(sv), axis=0)
    top_idx = np.argsort(mean_abs)[-15:]  # ascending so highest is at top

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.4), constrained_layout=True)

    rng = np.random.RandomState(42)
    # Subsample cleanly to 500 reads for crisp non-saturated beeswarm rendering at 600 DPI
    sub = rng.choice(len(sv), size=min(500, len(sv)), replace=False)
    sc = None
    for row_i, f_i in enumerate(top_idx):
        xs_s = sv[sub, f_i]
        cols_v = Z_te[sub, f_i]
        jitter = rng.normal(0.0, 0.14, size=len(sub))
        sc = ax1.scatter(xs_s, np.full_like(xs_s, row_i) + jitter, c=cols_v, cmap="coolwarm",
                         vmin=0.0, vmax=1.0, s=9, alpha=0.72, edgecolors="none")
    ax1.axvline(0.0, color="black", linestyle="--", lw=1.0)
    ax1.set_yticks(np.arange(len(top_idx)))
    ax1.set_yticklabels([feat_names[i] for i in top_idx], fontsize=8)
    ax1.set_xlabel("Signed TreeSHAP Value (Log-Odds Impact on Predicted Class)")
    ax1.set_title("(a) Top-15 Meta-Feature TreeSHAP Beeswarm (Dataset 1 Test)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    cb = fig.colorbar(sc, ax=ax1, pad=0.02, aspect=30)
    cb.set_label("Tier-1 Posterior Probability Z")

    y_c = np.arange(len(classes))
    cols_v = ["#2563eb", "#0f766e", "#d97706", "#7c3aed"]
    left = np.zeros(len(classes))
    for v_i in range(4):
        w = shares[:, v_i] * 100.0
        ax2.barh(y_c, w, left=left, color=cols_v[v_i], alpha=0.88, label=view_names[v_i])
        left += w
    ax2.set_yticks(y_c)
    ax2.set_yticklabels(classes, fontsize=8.5)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Relative Mean |TreeSHAP| Attribution Share (%)")
    ax2.set_title(f"(b) 13-Family View Attribution (52D vs 48D Spearman $\\rho = {rho_48:.4f}$)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)

    save_fig(fig, "fig_f10_interpretability_shap")


# ------------------------------------------------------------------------------
# Figure S1 (fig_f2_datasets): Exact Dataset 1 Counts (6,320/2,253) & Length Violins
# ------------------------------------------------------------------------------
def plot_figure_s1_datasets():
    sp = load_split_by_name("dataset1")
    y_tr, y_te = np.asarray(sp["y_tr"]), np.asarray(sp["y_te"])
    seq_all = sp["seq_tr"] + sp["seq_te"]
    y_all = np.concatenate([y_tr, y_te])
    classes = sorted(set(y_tr.tolist()))
    tr_cnts = [int(np.sum(y_tr == c)) for c in classes]
    te_cnts = [int(np.sum(y_te == c)) for c in classes]
    assert sum(tr_cnts) == 6320 and sum(te_cnts) == 2253

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)

    x = np.arange(len(classes))
    w = 0.38
    ax1.bar(x - w / 2, tr_cnts, width=w, color="#2563eb", label=f"Train (Total N = {sum(tr_cnts):,})")
    ax1.bar(x + w / 2, te_cnts, width=w, color="#dc2626", label=f"Test (Total N = {sum(te_cnts):,})")
    for i, (tr_v, te_v) in enumerate(zip(tr_cnts, te_cnts)):
        ax1.text(i - w / 2, tr_v + 8, str(tr_v), ha="center", va="bottom", fontsize=6.8, rotation=90)
        ax1.text(i + w / 2, te_v + 8, str(te_v), ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, rotation=38, ha="right")
    ax1.set_ylim(0, max(tr_cnts) * 1.18)
    ax1.set_ylabel("Number of Transcripts")
    ax1.set_title(r"(a) Dataset 1 Stratified Partition ($N_{\mathrm{train}} = 6{,}320,\ N_{\mathrm{test}} = 2{,}253$)")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    df_len = pd.DataFrame({"Class": y_all, "Length": [len(s) for s in seq_all]})
    sns.violinplot(data=df_len, x="Class", y="Length", order=classes, ax=ax2, color="#0f766e", inner="quartile", linewidth=0.9, cut=0)
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(classes)))
    ax2.set_xticklabels(classes, rotation=38, ha="right")
    ax2.set_ylabel("Sequence Length (nt, log scale)")
    ax2.set_title("(b) Sequence Length Distributions Across 13 Families")
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.4)

    save_fig(fig, "fig_f2_datasets", is_supp=True)


# ------------------------------------------------------------------------------
# Figure S2 (fig_f6_meta_embeddings): Real 2D PCA of 52D Test Probability Simplex
# ------------------------------------------------------------------------------
def plot_figure_s2_meta_embeddings():
    d = np.load(RAW_DIR / "d1_xai_beeswarm_data.npz", allow_pickle=True)
    z_pca = d["z_pca"]
    y_true = d["y_true"]
    classes = d["classes"].tolist()
    vr = d["pca_var_ratio"]

    fig, ax = plt.subplots(figsize=(9.0, 6.8), constrained_layout=True)
    cmap = plt.get_cmap("tab20", len(classes))
    for i, c in enumerate(classes):
        m = (y_true == c)
        ax.scatter(z_pca[m, 0], z_pca[m, 1], s=14, alpha=0.72, color=cmap(i), label=f"{c} (n={m.sum()})")
    ax.set_xlabel(f"Principal Component 1 ({vr[0]*100:.1f}% variance)")
    ax.set_ylabel(f"Principal Component 2 ({vr[1]*100:.1f}% variance)")
    ax.set_title("2D PCA Projection of 52D Tier-1 Test Probability Simplex (Dataset 1, N = 2,253)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8, markerscale=1.4)
    save_fig(fig, "fig_f6_meta_embeddings", is_supp=True)


# ------------------------------------------------------------------------------
# Figure S3 (fig_f9_motif_enrichment_network): Exact Table 10 13-Motif Matrix
# ------------------------------------------------------------------------------
def plot_figure_s3_motif_enrichment():
    d = np.load(RAW_DIR / "d1_13motifs_enrichment_matrix.npz", allow_pickle=True)
    fams = d["families"].tolist()
    motifs = d["motifs"].tolist()
    mat = d["log2fc_matrix"]
    row_labels = [f"{f}: {m}" for f, m in zip(fams, motifs)]

    fig, ax = plt.subplots(figsize=(10.5, 8.2), constrained_layout=True)
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0,
                xticklabels=fams, yticklabels=row_labels, ax=ax,
                linewidths=0.4, cbar_kws={"label": r"Cluster-Aware $\log_2$ Fold Enrichment"})
    ax.set_title("Cross-Family Motif Enrichment Matrix (Exact 13 Motifs from Table 10)")
    ax.set_xlabel("Target ncRNA Family (CD-HIT-80% Cluster Representatives)")
    ax.set_ylabel("Table 10 Motif (Family: k-mer)")
    ax.tick_params(axis="x", rotation=38)
    save_fig(fig, "fig_f9_motif_enrichment_network", is_supp=True)


def plot_graphical_abstract(M: dict):
    """Programmatic SSOT Graphical Abstract synced directly from results_master.json."""
    from matplotlib.patches import FancyBboxPatch

    d1 = M["dataset1"]
    ref1 = d1["mv_mgb"]["refit_10seed"]
    acc_m = ref1["accuracy_mean"] * 100.0
    acc_s = ref1["accuracy_std"] * 100.0
    v4_r = d1["view4_controls"]["viennarna_validation_n2253"]["channel4_turner_dG_vs_mfe_per_nt_r"]
    # Try exact B-spline channel mean r if available
    vp_path = RAW_DIR / "d1_viennarna_per_seq.npz"
    if vp_path.exists():
        vp = np.load(vp_path, allow_pickle=True)
        if "r_dG_vs_mfe" in vp:
            v4_r = float(vp["r_dG_vs_mfe"])
    t_rows = M["cost_triage"]["sensitivity_grid"]
    min_sav = min(r["cost_reduction_pct"] for r in t_rows)
    max_sav = max(r["cost_reduction_pct"] for r in t_rows)
    thru = M["hardware_profiling"]["models"]["mv_mgb"]["throughput_seq_per_s"]

    fig, ax = plt.subplots(figsize=(13.5, 4.2), constrained_layout=True)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    panels = [
        (
            0.25, "#eff6ff", "#1d4ed8", "1. Linear O(L) Multi-View Encoding",
            [
                "• View 1: 35,000D Sublinear TF-IDF Spectra",
                "• View 2: 21D Natural Vector Moments",
                "• View 3: 22D Biophysical Structural (BSF)",
                "• View 4: 60D Pos./Stacking B-Splines",
            ],
        ),
        (
            4.75, "#f0fdf4", "#15803d", "2. Unbiased OOF Simplex Stacking",
            [
                "• Stratified 5-Fold Uncalibrated OOF Simplices",
                "• 52D Joint Probability Manifold Z (Δ¹² × 4)",
                "• 400-Tree HistGBDT + OOF Temp. Scaling",
                "• Eliminates 35,000D/103D Feature Skew",
            ],
        ),
        (
            9.25, "#fffbeb", "#b45309", "3. Verified Screening Decision Support",
            [
                f"• {acc_m:.2f}% ± {acc_s:.2f}% Dataset 1 Accuracy (CPU)",
                f"• {thru:,.0f} seq/s Desktop / 4-Core Edge Ready",
                f"• Two-Way Chow Cost Savings: {min_sav:.1f}%–{max_sav:.1f}%",
                f"• Split-Conformal k-NN + Motif/ViennaRNA (r={v4_r:.2f})",
            ],
        ),
    ]

    for x0, fc_c, ec_c, title, bullets in panels:
        box = FancyBboxPatch((x0, 0.35), 4.0, 3.35, boxstyle="round,pad=0.14,rounding_size=0.18",
                             facecolor=fc_c, edgecolor=ec_c, linewidth=2.0)
        ax.add_patch(box)
        ax.text(x0 + 2.0, 3.32, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=ec_c)
        ax.plot([x0 + 0.15, x0 + 3.85], [3.02, 3.02], color=ec_c, lw=1.0, alpha=0.45)
        for j, b in enumerate(bullets):
            ax.text(x0 + 0.18, 2.55 - j * 0.56, b, ha="left", va="center", fontsize=8.8, color="#1e293b")

    for ax_x in (4.35, 8.85):
        ax.annotate("", xy=(ax_x + 0.35, 2.05), xytext=(ax_x - 0.05, 2.05),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", lw=2.2, color="#334155"))

    save_fig(fig, "graphical_abstract")


def main():
    assert MASTER_PATH.exists(), f"Missing {MASTER_PATH}"
    M = json.loads(MASTER_PATH.read_text())

    plot_figure_3_sota_forest(M)
    plot_figure_4_pareto_energy(M)
    plot_figure_12_ablation_matrix(M)
    plot_figure_5_confusion_perclass(M)
    plot_figure_11_calibration_risk(M)
    plot_figure_7_biophysical_profiles(M)
    plot_figure_13_robustness_perturbations(M)
    plot_figure_14_openset_cost_model(M)
    plot_figure_15_efficiency_latency(M)
    plot_figure_8_motifs_showcase(M)
    plot_figure_10_interpretability_shap(M)
    plot_figure_s1_datasets()
    plot_figure_s2_meta_embeddings()
    plot_figure_s3_motif_enrichment()
    plot_graphical_abstract(M)
    from postreview_figures import regenerate_updated_figures
    regenerate_updated_figures(M, RAW_DIR, [ROOT_FIG_DIR, MS_FIG_DIR, REV_GEN_FIG_DIR])
    print("Rendered ALL 14 empirical main + supplementary figures + graphical abstract at 600 DPI.")


if __name__ == "__main__":
    main()
