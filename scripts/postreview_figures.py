"""
Post-review 600 DPI figures updater (SSOT from results_master.json).
Regenerates updated Fig. 7 (partial corr given GC), Fig. 12 (M4 + V4 controls),
Fig. 14 (Edlib max-id + matched MSP + zero-replication analytical Chow/MSP-Chow
+ non-oracle closed cost), and Graphical Abstract (honest non-oracle savings).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, base_name: str, dirs: list[Path]) -> None:
    fig.tight_layout()
    first = dirs[0]
    first.mkdir(parents=True, exist_ok=True)
    pdf_p = first / f"{base_name}.pdf"
    png_p = first / f"{base_name}.png"
    fig.savefig(pdf_p, dpi=600, bbox_inches="tight")
    fig.savefig(png_p, dpi=600, bbox_inches="tight")
    plt.close(fig)
    for d in dirs[1:]:
        if d.parent.parent.exists():
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pdf_p, d / f"{base_name}.pdf")
            shutil.copy2(png_p, d / f"{base_name}.png")


def regenerate_updated_figures(M: dict, RAW_DIR: Path, dirs: list[Path]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
    })
    pr = M["postreview"]
    cm4 = pr["calib_m4_v4"]
    oset = pr["openset_and_triage"]

    # ------------------------------------------------------------------
    # 1. fig_f7_biophysical_profiles (Marginal vs GC-Partial + Extended V4 Controls)
    # ------------------------------------------------------------------
    vp = np.load(RAW_DIR / "d1_viennarna_per_seq.npz", allow_pickle=True)
    v4p = cm4["view4_partial_correlations"]
    v4e = cm4["view4_extended_controls"]
    hb = M["dataset1"]["homology_bins"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    # Panel (a): Disentangled correlation + control accuracies
    ax = axes[0]
    labels_a = [
        "Marginal $r$\n(Ch4 vs MFE/L)",
        "Partial $r|\\mathrm{GC}$\n(Ch4 vs MFE/L)",
        "Marginal $r$\n(GC vs MFE/L)",
        "Partial $r|\\mathrm{GC}$\n(Ch5 vs Paired)",
    ]
    vals_a = [
        float(v4p["r_ch4_vs_mfe_per_nt"]),
        float(v4p["partial_r_ch4_vs_mfe_given_gc"]),
        float(v4p["r_gc_vs_mfe_per_nt"]),
        float(v4p["partial_r_ch5_vs_paired_given_gc"]),
    ]
    cols_a = ["#94a3b8", "#dc2626", "#475569", "#0f766e"]
    bars = ax.barh(labels_a, vals_a, color=cols_a, height=0.56, edgecolor="#1e293b", linewidth=0.6)
    ax.axvline(0.0, color="#0f172a", linewidth=0.9)
    ax.set_xlim(-0.82, 0.82)
    ax.set_xlabel("Pearson / Partial Correlation ($N=2{,}253$ Dataset 1 Test)")
    ax.set_title("(a) Partial-Correlation Disentanglement Beyond GC Content")
    for b, val in zip(bars, vals_a):
        ha = "left" if val >= 0 else "right"
        off = 0.025 if val >= 0 else -0.025
        tag = f"{val:+.3f}" + (" (NS)" if abs(val) < 0.05 else "")
        ax.text(val + off, b.get_y() + b.get_height() / 2, tag, va="center", ha=ha, fontsize=8.3, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel (b): Homology Bins + View 4 Extended Stack Accuracies
    ax2 = axes[1]
    bx_lbls = [
        "50-70% Ident.\n(N=767)", "70-80% Ident.\n(N=1,100)", "80-100% Ident.\n(N=385)",
        "V4 Perm dG\n(Stack)", "V4 Const dG\n(Stack)", "Real ViennaRNA\n(Stack)",
    ]
    bins_map = {str(x.get("label", x.get("bin", x.get("identity_bin")))): float(x["accuracy"]) * 100 for x in hb}
    b50 = bins_map["50-70%"]
    b70 = bins_map["70-80%"]
    b80 = bins_map["80-100%"]
    bx_vals = [
        b50, b70, b80,
        M["dataset1"]["view4_controls"]["permuted_dG_stack_acc"] * 100,
        v4e["v4_constant_dG_60d"]["stack"]["accuracy_mean"] * 100,
        v4e["v4_real_viennarna_60d"]["stack"]["accuracy_mean"] * 100,
    ]
    bx_cols = ["#f59e0b", "#0284c7", "#0f766e", "#6366f1", "#8b5cf6", "#10b981"]
    b2 = ax2.bar(range(len(bx_lbls)), bx_vals, color=bx_cols, width=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_xticks(range(len(bx_lbls)))
    ax2.set_xticklabels(bx_lbls, fontsize=8.0)
    ax2.set_ylim(85.0, 101.2)
    ax2.set_ylabel("Dataset 1 Accuracy (%)")
    ax2.set_title("(b) Homology Identity Gradient & View-4 Negative Controls")
    for rect, v in zip(b2, bx_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    _save(fig, "fig_f7_biophysical_profiles", dirs)

    # ------------------------------------------------------------------
    # 2. fig_f12_ablation_matrix (Table 7 OOF matrix + LOVO + M4 Controls)
    # ------------------------------------------------------------------
    t7 = M["dataset1"]["table7_nested_oof_selection"]
    aa = M["dataset1"]["architecture_ablations"]
    m4c = cm4["m4_hetero_ensembling_controls"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    ax = axes[0]
    views = ["view1_tfidf", "view2_nv", "view3_bsf", "view4_bsp"]
    learners = ["LogisticRegression", "HistGradientBoostingClassifier", "RandomForestClassifier", "MLPClassifier"]
    mat = np.full((4, 4), np.nan)
    for r_i, v_k in enumerate(views):
        for c_i, l_k in enumerate(learners):
            if l_k in t7[v_k]:
                mat[r_i, c_i] = t7[v_k][l_k]["oof_accuracy"] * 100
    im = ax.imshow(mat, cmap="YlGnBu", vmin=50.0, vmax=92.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["LogReg", "HistGBDT", "RandForest", "MLP"], rotation=15, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(["View 1 (TF-IDF)", "View 2 (NV)", "View 3 (BSF)", "View 4 (Spline)"])
    ax.set_title("(a) Inner-CV OOF View x Learner Matrix")
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}%", ha="center", va="center", color="white" if val > 76 else "#0f172a", fontsize=8.5, fontweight="bold")
            else:
                ax.text(j, i, "n/a", ha="center", va="center", color="#64748b", fontsize=8.0)

    ax2 = axes[1]
    abl_items = [
        ("Drop View 1 (Physical)", aa["leave_one_view_out"]["without_view1_tfidf"]["accuracy_mean"] * 100, "#dc2626"),
        ("Random 4-Subset Stack", aa["random_subset_stacking"]["accuracy_mean"] * 100, "#e11d48"),
        ("View-1-Only 4-Learner (M4)", m4c["view1_only_4learner_stack"]["accuracy_mean"] * 100, "#f97316"),
        ("Random 4-Way Hetero (M4)", m4c["random_4way_hetero_stack"]["accuracy_mean"] * 100, "#f59e0b"),
        ("Unified Full 4-Learner (M4)", m4c["unified_full_4learner_stack"]["accuracy_mean"] * 100, "#eab308"),
        ("Unreduced 35,103D LGBM", aa["unreduced_early_fusion_lgbm"]["accuracy_mean"] * 100, "#64748b"),
        ("Drop View 3 (No BSF)", aa["leave_one_view_out"]["without_view3_bsf"]["accuracy_mean"] * 100, "#3b82f6"),
        ("Drop View 4 (No Splines)", aa["leave_one_view_out"]["without_view4_bsp"]["accuracy_mean"] * 100, "#3b82f6"),
        ("Drop View 2 (No NV)", aa["leave_one_view_out"]["without_view2_nv"]["accuracy_mean"] * 100, "#0284c7"),
        ("MV-MGB Refit (Canonical)", M["dataset1"]["mv_mgb"]["refit_10seed"]["accuracy_mean"] * 100, "#0f766e"),
        ("Hybrid 52D+SVD (Refit)", aa["hybrid_svd_refit"]["accuracy_mean"] * 100, "#059669"),
    ]
    yl = [x[0] for x in abl_items]
    yv = [x[1] for x in abl_items]
    yc = [x[2] for x in abl_items]
    b_ab = ax2.barh(yl, yv, color=yc, height=0.64, edgecolor="#1e293b", linewidth=0.5)
    ax2.set_xlim(84.0, 97.6)
    ax2.set_xlabel("Dataset 1 10-Seed Mean Accuracy (%)")
    ax2.set_title("(b) Leave-One-View-Out, Early Fusion & M4 Orthogonal Controls")
    for rect, v in zip(b_ab, yv):
        ax2.text(v + 0.12, rect.get_y() + rect.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    _save(fig, "fig_f12_ablation_matrix", dirs)

    # ------------------------------------------------------------------
    # 3. fig_f14_openset_cost_model (Open-Set AUROC + Matched + Analytical + Non-Oracle)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    # Panel (a): OOD AUROC comparison across 4 Rfam 177 splits incl Edlib max-identity
    ax = axes[0]
    splits = ["rfam177", "rfam177_cdhit80", "rfam177_clust70", "rfam177_clan_held_out"]
    s_lbls = ["Std", "CD-HIT80", "Clust70", "Clan-Held"]
    ed_auroc = [oset["openset_identity_and_matched"][s]["max_identity"]["auroc"] for s in splits]
    msp_auroc = [M["rfam177_open_set"]["detectors"]["msp"]["auroc"]] + [M["rfam177_open_set"]["additional_splits"][s]["detectors"]["msp"]["auroc"] for s in splits[1:]]
    knn_auroc = [M["rfam177_open_set"]["detectors"]["knn_5_joint"]["auroc"]] + [M["rfam177_open_set"]["additional_splits"][s]["detectors"]["knn_5_joint"]["auroc"] for s in splits[1:]]
    x = np.arange(4)
    w = 0.25
    ax.bar(x - w, ed_auroc, w, label="Edlib Max-Id (0.994-0.999)", color="#334155")
    ax.bar(x, msp_auroc, w, label="MSP (0.920-0.954)", color="#0f766e")
    ax.bar(x + w, knn_auroc, w, label="Conformal k-NN (0.864-0.923)", color="#0284c7")
    ax.set_xticks(x)
    ax.set_xticklabels(s_lbls)
    ax.set_ylim(0.75, 1.03)
    ax.set_ylabel("Novel Family Detection AUROC")
    ax.set_title("(a) Rfam 177 Open-Set AUROC (Incl. Max-Id)")
    ax.legend(loc="lower left", fontsize=7.6)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Matched-Retention Rejection Rate (MSP vs Conformal k-NN q90)
    ax2 = axes[1]
    knn_rej = [oset["openset_identity_and_matched"][s]["matched_operating_points"]["knn_q90_novel_rejection"] * 100 for s in splits]
    msp_matched_rej = [oset["openset_identity_and_matched"][s]["matched_operating_points"]["msp_at_matched_retention"]["novel_rejection"] * 100 for s in splits]
    ax2.bar(x - 0.17, msp_matched_rej, 0.34, label="MSP @ Matched Retain", color="#0f766e")
    ax2.bar(x + 0.17, knn_rej, 0.34, label="Conformal k-NN (q90)", color="#f59e0b")
    for xi, (mr, kr) in enumerate(zip(msp_matched_rej, knn_rej)):
        ax2.text(xi - 0.17, mr + 1.2, f"{mr:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(xi + 0.17, kr + 1.2, f"{kr:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(s_lbls)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Novel Rejection Rate (%) at Equal Known Retain")
    ax2.set_title("(b) Matched-Retention Rejection Comparison")
    ax2.legend(loc="lower left", fontsize=7.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (c): Analytical Open-World Cost Comparator + Non-Oracle Closed Savings
    ax3 = axes[2]
    comp_std = [r for r in oset["analytical_open_world_triage"]["rfam177"]["open_world_cost_comparator_p70"] if r["C_review"] == 1.0 or r["C_FN"] == 1.0]
    cfns = [r["C_FN"] for r in comp_std]
    ax3.plot(cfns, [r["untriaged_cost"] for r in comp_std], "k--", lw=1.6, label="Untriaged (3.20 USD)")
    ax3.plot(cfns, [r["msp_chow_cost_eps36"] for r in comp_std], "s-", color="#e11d48", lw=1.8, label="MSP-Chow (non-oracle 3.6%)")
    ax3.plot(cfns, [r["knn_chow_cost_eps36"] for r in comp_std], "o-", color="#0f766e", lw=2.0, label="kNN+Chow (non-oracle 3.6%)")
    ax3.set_xlabel(r"False-Reject Known Penalty $C_{\mathrm{FN}}$ (USD)")
    ax3.set_ylabel("Expected Open-World Cost / Read (USD)")
    ax3.set_title("(c) Zero-Replication Cost ($P(\\mathrm{known})=70\\%$) & Non-Oracle")
    ax3.legend(loc="upper left", fontsize=7.6)
    ax3.grid(True, linestyle="--", alpha=0.35)
    # Inset note for closed-set non-oracle savings
    non_or = [r for r in oset["closed_set_non_oracle_cost"] if r["C_FP"] == 10.0 and r["C_review"] == 1.0][0]["cost_by_reviewer_error"]
    ax3.text(
        0.96, 0.05,
        f"Closed D1 (10/1 USD):\nOracle: {non_or['oracle_0pct']['savings_pct']:.1f}%\n"
        f"Emp. cmscan (3.6%): {non_or['empirical_cmscan']['savings_pct']:.1f}%\n"
        f"10% err stress: {non_or['non_oracle_10pct']['savings_pct']:.1f}%",
        transform=ax3.transAxes, ha="right", va="bottom", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"),
    )
    _save(fig, "fig_f14_openset_cost_model", dirs)

    # ------------------------------------------------------------------
    # 4. graphical_abstract (Clean, Verified Post-Review Numbers Only)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    ax.axis("off")
    boxes = [
        (0.02, 0.16, 0.21, 0.72, "#eff6ff", "#1d4ed8", "Four Linear O(L) Views",
         "• View 1: 35,000D TF-IDF (k=3..8)\n• View 2: 21D Natural Vectors\n• View 3: 22D Biophysical BSF\n• View 4: 60D Positional B-Splines\n  (disentangled beyond GC)"),
        (0.27, 0.16, 0.21, 0.72, "#f0fdf4", "#15803d", "Two-Tier OOF Stacking",
         "• Heterogeneous Tier-1 Experts\n  [LogReg, HistGBDT, RF, MLP]\n• Strictly OOF 52D Simplex\n• Tier-2 HistGBDT (400 trees)\n• Nested OOF Calib. T = 1.80–1.81\n  (ECE = 0.0110–0.0113)"),
        (0.52, 0.16, 0.22, 0.72, "#fefce8", "#b45309", "Benchmark & Homology Scope",
         "• D1 Hash-Disjoint: 95.56%\n  (10-seed 95.64%; CPU 1,460 seq/s)\n• 4 Phys P-Cores: 0.732 ms, 1.09 GB\n• Edlib Clust-70%: 91.15%\n  (RNA-FM FT leads at 93.27%)\n• 5-Fold Edlib-70% CV: 89.28%"),
        (0.78, 0.16, 0.20, 0.72, "#fdf2f8", "#be185d", "Triage & Explanations",
         "• Two-Way Closed Chow (tau=0.90):\n  54.6% Emp. cmscan Savings\n  (62.6% oracle; 98.98% acc)\n• Conformal k-NN + MSP Gates\n• TreeSHAP + TF-IDF Local Motifs\n  (40,377 global BH-FDR hits)"),
    ]
    for x0, y0, bw, bh, fc, ec, title, body in boxes:
        patch = matplotlib.patches.FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.018", facecolor=fc, edgecolor=ec, linewidth=1.6, transform=ax.transAxes)
        ax.add_patch(patch)
        ax.text(x0 + bw / 2, y0 + bh - 0.06, title, transform=ax.transAxes, ha="center", va="top", fontsize=9.8, fontweight="bold", color=ec)
        ax.text(x0 + 0.012, y0 + bh - 0.14, body, transform=ax.transAxes, ha="left", va="top", fontsize=8.0, color="#1e293b", linespacing=1.35)
    for x_arr in (0.235, 0.485, 0.745):
        ax.annotate("", xy=(x_arr + 0.03, 0.52), xytext=(x_arr, 0.52), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", lw=2.0, color="#475569"))
    ax.text(0.5, 0.96, "MV-MGB: Explainable CPU Multi-View Decision Support for Non-Coding RNA Classification",
            transform=ax.transAxes, ha="center", va="top", fontsize=11.5, fontweight="bold", color="#0f172a")
    _save(fig, "graphical_abstract", dirs)
