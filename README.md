# MV-MGB: Multi-View Meta-Gradient Boosting for Explainable, Alignment-Free ncRNA Classification

**Manuscript:** *An Explainable Multi-View Expert Decision Support System for Alignment-Free Non-Coding RNA Classification Using Sequence-Derived Structural and Geometric Feature Spaces*  
**Journal:** *Knowledge-Based Systems* (Elsevier) — KNOSYS-D-26-26414  
**Authors:** Rabah Lebsir & Abdelbasset Boukelia

---

## Overview

MV-MGB is a CPU-native, two-tier stacking system that maps non-coding RNA (ncRNA) sequences across four complementary views:

| View | Representation | Dimension | Tier-1 Learner |
|:---|:---|:---:|:---|
| **View 1** | Sublinear TF-IDF $k$-mers ($k \in [3, 8]$) | 35,000 | Logistic Regression ($C=1.0$) |
| **View 2** | Natural Vector spatial coordinate moments | 21 | HistGradientBoostingClassifier |
| **View 3** | Sequence-derived structural fingerprints | 22 | Random Forest (200 trees) |
| **View 4** | B-spline positional & stacking profiles | 60 | MLP $(128, 64)$ |

Out-of-fold probability simplices $\mathbf{Z} \in [0, 1]^{N \times 4K}$ ($52$D for $K=13$) are fused by a Tier-2 `HistGradientBoostingClassifier` ($400$ boosting rounds). All reported metrics, statistical tests, and ablation controls are archived directly in `results/master_metrics_manifest.json`.

---

## Key Verified Results

- **Hash-Disjoint Dataset 1 ($N_{\text{test}}=2{,}253$, median Edlib identity 73.8%):** `95.56%` Seed-42 accuracy (`95.64% ± 0.22%` 10-seed Refit mean; `95.55% ± 0.16%` Fold-Average)
- **Strict Edlib Cluster-70% ($\max < 70\%$ identity):** `91.15%` accuracy (`0` cross-split reads $\ge 70\%$)
- **5-Fold Grouped Edlib-70% CV (4,234 components):** `89.28%` Refit accuracy
- **Efficiency vs. Unreduced 35,103D LightGBM:** `3.67x` faster CPU training (`64.2 s` vs. `235.8 s`); accuracy difference is non-significant (Seed-42 `+0.84 pp`, McNemar `p = 0.0586`)
- **Direct Hardware Energy (Intel Core i7-14700K, Intel RAPL):** `64.4 W` mean package power (`30.6 W` dynamic above `33.8 W` idle), `0.001266 kWh / 10^5` reads unconstrained (`0.001230 kWh` / `62.5 W` on 4 physical P-cores)
- **Calibration (Nested OOF Temperature Scaling):** `0.0110` ECE, lowest Brier (`0.0655`) and NLL (`0.1463`) across 12 compared parametric models (MMnc GIN `0.0098` and RNA-FM Frozen `0.0112` achieve slightly lower post-TS ECE)
- **Closed-Set Bayes Chow Triage ($C_{\text{FP}}=\$10, C_{\text{review}}=\$1$ illustrative):** `$0.2015/read` non-oracle (`54.6%` savings vs. forced-choice MV-MGB `$0.4439`; `82.2%` savings vs. standalone `cmscan` `$1.1332`)

---

## Repository Layout

```text
.
├── config/                    # Canonical YAML model configuration
├── src/
│   ├── canonicalization.py    # RNA sequence normalization
│   ├── data_loader.py         # Benchmark dataset loaders
│   ├── pipeline.py            # MVMGBClassifier API (incl. explain_instance)
│   ├── views/                 # Views 1-4 feature encoders
│   └── models/                # Tier-1/2 stacking, calibration, Bayes Chow rule
├── scripts/                   # Reproducible experiment & forensic audit runners
│   ├── task21_mmnc_graphsage_mxfold2.py
│   ├── task22_paired_10seed_and_tost.py
│   ├── task23_random_4split_audit_and_matched.py
│   ├── task24_svd_pls_alignment_audit.py
│   ├── task25_view1_motif_and_calibration.py
│   ├── task26_ood_reconciliation_and_cost_sweep.py
│   ├── task27_faithfulness_cis_and_rfam_audit.py
│   ├── task28_build_manifest.py
│   └── generate_fig4_rapl.py
├── results/                   # Verified JSON/CSV artifacts + master_metrics_manifest.json
├── visualizations/            # Regenerated publication figures
├── tests/                     # Automated pytest smoke & manifest-integrity suite
├── requirements.txt           # Pinned dependencies (Python 3.13.7)
└── LICENSE
```

---

## Quick Verification & Reproduction

```bash
# Install pinned dependencies
pip install -r requirements.txt

# Run automated smoke & manifest-integrity tests
pytest -v tests/

# Rebuild consolidated metrics manifest
python3 scripts/task28_build_manifest.py

# Regenerate Figure 4 with Intel RAPL CPU energy bars
python3 scripts/generate_fig4_rapl.py
```

---

## Environment & Hardware Notes

- Verified on Ubuntu 24.04 LTS, Intel Core i7-14700K (28 threads), 128 GB DDR5 RAM, dual NVIDIA RTX A2000 12GB GPUs, Python 3.13.7.
- Note on energy telemetry boundaries: Linux Intel RAPL measures full CPU package power (including the 33.8 W idle baseline), whereas `PyNVML` measures discrete GPU board power only (omitting host CPU, DRAM, and PCIe overhead).
- `mxfold2==1.0.0` runs directly on GPU for secondary-structure prediction in the MMnc GraphSAGE benchmark.

---

## Datasets & License

Benchmark datasets (Dataset 1, Dataset 1-ND, Dataset 2, Rfam 41, Rfam 177) are archived externally via Zenodo (`https://zenodo.org/records/23724491`). Code is released under the terms specified in `LICENSE`.

