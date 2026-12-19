#!/usr/bin/env python3
"""Regenerate Figure 4 (fig_f4_pareto_energy.pdf) using real hardware-measured Intel RAPL CPU energy bars."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[3]
SRC_ROOT = WORKSPACE / "RevisedVersion" / "MV-MGB"
M = json.loads((SRC_ROOT / "artifacts" / "results_master.json").read_text())
RAPL = json.loads((SRC_ROOT / "results" / "cpu_rapl_energy_measurement.json").read_text())

hw = M["hardware_profiling"]
hm = hw["models"]
d1 = M["dataset1"]
bs = d1["reproduced_baselines"]

unc = RAPL["benchmarks"]["unconstrained_cpu_10k"]
p4 = RAPL["benchmarks"]["four_pcore_phys_5k"]

pts = [
    ("MV-MGB (Proposed, CPU)", d1["mv_mgb"]["refit_10seed"]["accuracy_mean"] * 100, hm["mv_mgb"]["single_read_b1_ms"], "o", "#dc2626", 150),
    ("TF-IDF SVM (CPU)", bs["tfidf_linear_svm"]["accuracy_mean"] * 100, hm["tfidf_logistic_svm"]["single_read_b1_ms"], "o", "#2563eb", 70),
    ("BLASTN-short (24-CPU)", bs["blastn_short"]["accuracy"] * 100, hm["blastn_short"]["single_read_b1_ms"], "o", "#0284c7", 80),
    ("Infernal cmscan (CPU)", bs["infernal_cmscan_e001"]["overall_accuracy"] * 100, hm["infernal_cmscan"]["single_read_b1_ms"], "o", "#0f766e", 110),
    ("Transformer (GPU)", bs["transformer"]["accuracy_mean"] * 100, hm["transformer"]["single_read_b1_ms"], "^", "#7c3aed", 95),
    ("ncrna-deep (GPU)", bs["ncrna_deep"]["accuracy_mean"] * 100, hm["ncrna_deep"]["single_read_b1_ms"], "^", "#9333ea", 95),
    ("RiNALMo-micro (GPU)", bs["rinalmo_micro_finetuned"]["accuracy_mean"] * 100, hm["rinalmo_micro"]["single_read_b1_ms"], "^", "#d97706", 145),
    ("RNA-FM (GPU)", bs["rnafm_finetuned"]["accuracy_mean"] * 100, hm["rnafm"]["single_read_b1_ms"], "^", "#ea580c", 185),
    ("MMnc (GPU)", bs["mmnc"]["accuracy_mean"] * 100, hm["mmnc"]["single_read_b1_ms"], "^", "#0891b2", 110),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), constrained_layout=True)

# Panel (a): Accuracy vs B=1 Latency
for lbl, acc, lat_b1, mk, col, sz in pts:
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
    ax1.annotate(lbl, (lat_b1, acc), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8,
                 fontweight="bold" if "MV-MGB" in lbl else "normal")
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

# Panel (b): Measured CPU RAPL (total package) + GPU NVML (board-only) electrical energy
e_labels = [
    "MV-MGB\n(4 P-Cores,\nCPU RAPL)",
    "MV-MGB\n(Unconstr.,\nCPU RAPL)",
    "ncrna-deep\n(GPU NVML)",
    "Transformer\n(GPU NVML)",
    "MMnc\n(GPU NVML)",
    "RiNALMo-micro\n(GPU NVML)",
    "RNA-FM\n(GPU NVML)",
]
e_vals = [
    p4["total_energy_kwh_per_100k_seqs"],
    unc["total_energy_kwh_per_100k_seqs"],
    hm["ncrna_deep"]["gpu_energy_kwh_per_100k"],
    hm["transformer"]["gpu_energy_kwh_per_100k"],
    hm["mmnc"]["gpu_energy_kwh_per_100k"],
    hm["rinalmo_micro"]["gpu_energy_kwh_per_100k"],
    hm["rnafm"]["gpu_energy_kwh_per_100k"],
]
e_watts = [
    p4["mean_package_power_watts"],
    unc["mean_package_power_watts"],
    hm["ncrna_deep"]["gpu_avg_power_watts"],
    hm["transformer"]["gpu_avg_power_watts"],
    hm["mmnc"]["gpu_avg_power_watts"],
    hm["rinalmo_micro"]["gpu_avg_power_watts"],
    hm["rnafm"]["gpu_avg_power_watts"],
]
cols = ["#b91c1c", "#dc2626", "#9333ea", "#7c3aed", "#0891b2", "#d97706", "#ea580c"]

x = np.arange(len(e_labels))
bars = ax2.bar(x, e_vals, color=cols, alpha=0.88, edgecolor="black", linewidth=0.7)
ax2.set_yscale("log")
ax2.set_ylim(5e-5, max(2e-2, max(e_vals) * 5.0))
for i, (b, ev, ew) in enumerate(zip(bars, e_vals, e_watts)):
    ax2.text(b.get_x() + b.get_width() / 2, ev * 1.15, f"{ev:.6f}\n({ew:.1f} W)",
             ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i < 2 else "normal")
ax2.set_xticks(x)
ax2.set_xticklabels(e_labels, fontsize=7.5)
ax2.set_ylabel(r"Measured Electrical Energy (kWh / $10^5$ reads, log)")
ax2.set_title("(b) Hardware-Measured Energy (CPU RAPL* vs GPU NVML)")
ax2.grid(axis="y", which="both", linestyle="--", alpha=0.4)
ax2.text(0.5, -0.22,
         "*Scope note: CPU RAPL measures full package power (incl. 33.8 W idle baseline); "
         "GPU NVML measures discrete board only (excl. host CPU/DRAM/PCIe).",
         transform=ax2.transAxes, ha="center", va="top", fontsize=6.8, color="#475569", style="italic")

out_dirs = [
    WORKSPACE / "FinalRevision_Ready" / "submission_package" / "latex_source" / "figures",
    WORKSPACE / "FinalRevision_Ready" / "github_repo" / "visualizations",
]
for od in out_dirs:
    od.mkdir(parents=True, exist_ok=True)
    fig.savefig(od / "fig_f4_pareto_energy.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(od / "fig_f4_pareto_energy.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved regenerated fig_f4_pareto_energy.{pdf,png} with real Intel RAPL bars (no mode 0400 box).")
