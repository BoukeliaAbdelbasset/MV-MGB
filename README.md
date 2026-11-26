<div align="center">

# MV-MGB: Multi-View Meta-Gradient Boosting for Non-Coding RNA Classification

[![Python 3.9+](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Journal: Knowledge-Based Systems](https://img.shields.io/badge/Journal-Knowledge--Based%20Systems%20(Elsevier)-orange.svg)](https://www.sciencedirect.com/journal/knowledge-based-systems)
[![Hardware: CPU-Native](https://img.shields.io/badge/hardware-CPU--Native%20(No%20GPU%20Required)-blueviolet.svg)]()
[![Dataset 1 10-Seed Accuracy](https://img.shields.io/badge/Dataset%201%20(10--Seed%20Refit)-95.64%25%20%C2%B1%200.22%25-success.svg)]()
[![GitHub Repo](https://img.shields.io/badge/GitHub-BoukeliaAbdelbasset%2FMV--MGB-181717?logo=github)](https://github.com/BoukeliaAbdelbasset/MV-MGB)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23724491-blue.svg)](https://zenodo.org/records/23724491)

**An Explainable Multi-View Expert Decision Support System for Alignment-Free Non-Coding RNA Classification Using Biophysical and Geometric Feature Spaces**

*Rabah Lebsir<sup>1</sup> and Abdelbasset Boukelia<sup>2,*</sup>*  
<sup>1</sup>Department of Computer Science, Université 8 Mai 1945 Guelma, Algeria  
<sup>2</sup>Centre de Recherche en Biotechnologie (CRBt), Constantine, Algeria  
<sup>*</sup>Corresponding authors: `rabah.lebsir@univ-guelma.dz` | `a.boukelia@crbt.dz`

</div>

---

## Highlights (Verified Revision R2 Metrics)

- **Alignment-Free CPU Accuracy:** Achieves **`95.64% ± 0.22%`** 10-seed Refit accuracy (`0.9572 ± 0.0022` Macro-F1; **`95.56%`** canonical Seed 42, 95% BCa CI `[94.72%, 96.36%]`; Fold-Average 10-seed **`95.55% ± 0.16%`**) on Dataset 1 ($N_{\text{test}} = 2{,}253$), statistically outperforming all 12 non-RNA-FM reproduced baselines and proving post-hoc non-inferiority ($-2.0\text{ pp}$ lower bound, 90% cluster CI `[-0.09, +2.01] pp`, $p_{\text{TOST}} = 0.0570$ vs. fine-tuned `RNA-FM`; cluster-permutation $p_{\text{perm}} = 0.6615$ vs. `95.16%` Frozen `RNA-FM`) without GPUs.
- **Homology-Clustered, Clan-Held-Out & Conformal Open-Set Generalization:** Maintains **`93.91%`** on Dataset 1 CD-HIT-EST 80% ($N_{\text{test}} = 1{,}709$), **`95.08%`** on Cluster 70% ($N_{\text{test}} = 1{,}747$), and **`43.18%`** on Rfam 41 Clan-Held-Out ($N_{\text{test}} = 12{,}122$, zero shared clans). On held-out Rfam 177 clans ($35{,}807$ closed / $69{,}659$ novel), decoupled training-calibrated conformal $k$-NN ($q_{90}$) rejects **`89.75%`** of unseen clans at **`88.13%`** known retention (`0.9268` AUROC).
- **Two-Tier Out-of-Fold Simplex Stacking (`35,103D -> 52D`):** Resolves 35,000D sparse oligonucleotide spectra (`View 1`), 21D Natural Vectors (`View 2`), 22D Biophysical Structural Fingerprints (`View 3`), and 60D continuous Turner B-splines (`View 4`) into strictly out-of-fold 52D probability simplices fused by a 400-tree `HistGradientBoostingClassifier`.
- **Linear $\mathcal{O}(L)$ Feature Extraction & Desktop CPU Throughput:** Extracts linear-time features and delivers **`1,400.6 seq/s`** (`0.7140 ms/seq` amortized batch throughput at $B=10{,}000$; `94.27 ms` end-to-end single-read dispatch at $B=1$ from raw FASTA; `1,298.5 seq/s` under 4-core `taskset -c 0-3` constraints in `3.261 GB` peak RSS).
- **Calibrated Posteriors & Three-Way Chow Triage:** Strictly out-of-fold scalar temperature scaling ($T = 1.8143$) lowers ECE from `0.0276` to **`0.0113`** (`0.0655` Brier, `0.1463` NLL). Derived three-way Bayes thresholds ($\tau_{\text{accept}} = 0.90$, $\tau_{\text{reject}} = 0.50$ under $C_{\text{FP}} = \$10, C_{\text{FN}} = \$2, C_{\text{review}} = \$1$, charging full $1.0\times C_{\text{FN}}$ on known closed-set rejections) cut closed-set expected cost by **`58.2%`** (`$0.1855` vs. `$0.4439` untriaged; grid range **`41.4%–78.0%`**) and achieve hybrid `MV-MGB -> Infernal cmscan` accuracy of **`98.98%`** at **`51.26 ms` `cmscan` CPU (`51.97 ms` end-to-end)** vs. `515.6 ms/read` standalone `cmscan`.
- **Honest Biophysical Control Disclosure:** Against ViennaRNA v2.7.2 ($N = 2{,}253$), Channel 4 ($\Delta G^\circ$) B-spline 12-basis channel means correlate with normalized MFE/$L$ at $r = 0.5756$ ($r = 0.6105$ pre-spline raw means) and Channel 5 ($\Psi_{\text{pair}}$) tracks paired fraction at $r = 0.3976$ ($r = 0.4332$ pre-spline), yet removing or permuting Turner $\Delta G^\circ$ performs statistically equivalent ($\pm 2.0\text{ pp}$, $p_{\text{TOST}} = 0.0002$) to full View 4 (`claims_turner_improves_tier1: false`).

---

## System Architecture

```
                  Primary Ribonucleotide Transcript S ∈ {A, C, G, U, N}^L
                                           │
                      [Canonicalisation] (T -> U, Ambiguous -> N, 128-bit MD5 + 256-bit SHA-256)
                                           │
           ┌───────────────────────┬───────┴───────────────────────┬──────────────────────┐
           ▼                       ▼                               ▼                      ▼
    [ View 1: Motif ]      [ View 2: Topology ]          [ View 3: Structure ]   [ View 4: Splines ]
  Sublinear TF-IDF 3–8     Natural Vector Moments        Biophysical Structural    Turner & Positional
   k-mers (35,000D)          (21 Dimensions)             Fingerprints (22D)      B-Splines (60D)
           │                       │                               │                      │
           ▼                       ▼                               ▼                      ▼
    [ Tier-1 Learner ]      [ Tier-1 Learner ]            [ Tier-1 Learner ]      [ Tier-1 Learner ]
    L2-Logistic Reg.       HistGradientBoosting             Random Forest           MLP (128 x 64)
           │                       │                               │                      │
           └───────────────────────┴───────┬───────────────────────┴──────────────────────┘
                                           ▼
                  Concatenated Out-of-Fold Probability Simplex Z ∈ Δ^51 (52D)
                                           │
                                           ▼
                  [ Tier-2 Meta-Learner: 400-Tree HistGradientBoosting ] + [OOF Temperature T=1.8143]
                                           │
                                           ▼
                      Calibrated Posterior Class Probabilities P ∈ Δ^12
                                           │
                                           ▼
                  [ Three-Way Bayes Chow Diagnostic Triage (C_FP=10, C_FN=2, C_rev=1) ]
                        /                   |                   \
             p_max >= 0.90      0.50 <= p_max < 0.90        p_max < 0.50
                  ▼                         ▼                      ▼
             [ ACCEPT ]              [ HUMAN_REVIEW ]       [ REJECT_NOVEL ]
       Automated Prediction       Secondary Verification     Novel Family /
         (e.g. direct call)        (e.g. Infernal CM)        Genomic Decoy
```

---

## Repository Structure

```text
MV-MGB/
├── config/
│   └── model_config.yaml               # Locked canonical dimensions, seeds [42..51], and hyperparameters
├── src/                                # Core Python library (`mvmgb`)
│   ├── canonicalization.py             # RNA standardization + 128-bit MD5 & 256-bit SHA-256 hashing
│   ├── config.py                       # YAML loader & deterministic dataset path discovery
│   ├── data_loader.py                  # FASTA/CSV sequence parsers
│   ├── pipeline.py                     # MVMGBClassifier API (fit, predict, predict_triage, save/load)
│   ├── views/                          # View 1 (TF-IDF), View 2 (21D NV), View 3 (22D BSF), View 4 (60D B-Splines)
│   └── models/                         # Stacking engine, nested CV tuning, OOF calibration, Bayes Chow triage
├── datasets/                           # All 7 benchmark & demo corpora bundled locally
│   ├── dataset1/, dataset1-nd/, dataset2/, 41/, 177/, nRC-public/, demo/
├── splits/                             # 21 deterministic manifests & Edlib/CD-HIT-80/Cluster-70/Clan-held-out splits
├── models/
│   ├── mvmgb_dataset1.joblib           # Serialized canonical Seed-42 calibrated Dataset 1 model
│   └── model_metadata.json             # Registered R2 SSOT model metadata
├── artifacts/
│   ├── results_master.json             # Canonical Single Source of Truth (SSOT) registry
│   ├── phase1_identity_audit.json      # All-vs-all train/test identity audit summaries
│   ├── verified_refs_audit.json        # Crossref API citation provenance
│   └── raw/                            # Raw per-run JSON summaries & prediction arrays (.npz)
├── results/                            # Human-readable CSV/Markdown benchmark tables & CLI evaluation outputs
├── generated/                          # Programmatically generated LaTeX macros & 20 benchmark tables
├── visualizations/                     # 600 DPI publication PDF/PNG figures (`fig_f2..fig_f15`, architecture diagrams)
├── scripts/                            # CLI inference/train/eval tools + full Phase 1–3 pipeline (`archive_r0/` quarantined)
├── tests/                              # Unit, leakage, architecture upgrade, inference & invariant audits
├── run_all.sh                          # Master end-to-end verification, training, eval, demo & summary export
├── run_training.sh                     # Train MV-MGB on built-in benchmarks or custom FASTA/CSV
├── run_predict.sh                      # Classify sequences & run Bayes Chow triage (tau_accept=0.90, tau_reject=0.50)
├── run_evaluate.sh                     # Evaluate saved models on held-out benchmarks
├── run_benchmarks.sh                   # Verify SSOT, regenerate tables/visualizations, or re-run Phase 1–2 suites
├── run_tests.sh                        # Execute unit, leakage & SSOT invariant test suites
└── Makefile                            # Convenience targets (`make test`, `make demo`, `make benchmarks`, etc.)
```

---

## Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
pip install -e .
```
*(Or create the Conda environment with `conda env create -f environment.yml && conda activate mvmgb`.)*

### 2. Instant CLI Prediction & Chow Triage (`./run_predict.sh`)
```bash
# Run on bundled 14-family demonstration FASTA (using calibrated tau_accept=0.90, tau_reject=0.50)
./run_predict.sh --demo --tau-accept 0.90 --output results/predictions_demo.csv

# Screen a single transcript
./run_predict.sh --sequence "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA"

# Screen any custom FASTA or CSV file
./run_predict.sh --fasta path/to/reads.fasta --output results/custom_predictions.csv
```

### 3. Python API (3 Lines)
```python
from src.pipeline import MVMGBClassifier

model = MVMGBClassifier.load("models/mvmgb_dataset1.joblib")
seq = "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA"
print(model.predict([seq])[0], model.predict_triage([seq]))
```

### 4. Ready-to-Use Bash Scripts
| Script | Purpose | Example |
| :--- | :--- | :--- |
| `./run_tests.sh` | Unit, leakage & SSOT invariant checks | `./run_tests.sh` |
| `./run_training.sh` | Train & serialize a calibrated MV-MGB model | `./run_training.sh --dataset dataset1 --seed 42` |
| `./run_evaluate.sh` | Held-out evaluation & Chow triage breakdown | `./run_evaluate.sh --dataset dataset1 --output results/eval_dataset1.csv` |
| `./run_predict.sh` | FASTA/CSV/single-read classification & triage | `./run_predict.sh --demo --tau-accept 0.90` |
| `./run_benchmarks.sh` | Re-export CSV/MD summaries, LaTeX tables & 600 DPI figures (or re-run full suites) | `./run_benchmarks.sh --verify` |
| `./run_all.sh` | End-to-end verification + train/check + eval + demo | `./run_all.sh` or `./run_all.sh --quick` |

> **Note on Large Binary Artifacts & GitHub Limits:** All core code, datasets (all 7 corpora bundled under `datasets/`, max single file 25 MB), deterministic split JSON manifests (`splits/`), SSOT JSON metrics (`artifacts/results_master.json`), CSV/Markdown summaries (`results/`), generated tables (`generated/`), and 600 DPI visualizations (`visualizations/`) fit under GitHub limits. The four ~370 MB open-set matrix caches (`artifacts/raw/*openset_artifacts.npz`) and serialized `.joblib` model snapshots (`models/*.joblib`) are listed in `.gitignore` to respect GitHub's 100 MB per-file push cap while remaining ready locally or regenerable via `./run_training.sh` and `./run_benchmarks.sh`.
> **Hardware Telemetry Disclosure:** See [`BLOCKERS.md`](BLOCKERS.md) regarding host OS `mode 0400 root:root` permissions on Intel RAPL (`CPU energy` is honestly reported as `Unmeasured (RAPL 0400)`).

---

## Primary Dataset 1 Verification Summary ($N_{\text{test}} = 2{,}253$)

| Mode / Comparator | Accuracy | Weighted F1 | Macro F1 | MCC |
| :--- | :---: | :---: | :---: | :---: |
| **MV-MGB (Fold-Average, 10 Seeds)** | `0.9555 ± 0.0016` | `0.9553 ± 0.0016` | `0.9563 ± 0.0016` | `0.9517 ± 0.0017` |
| **MV-MGB (Refit, 10 Seeds)** | **`0.9564 ± 0.0022`** | **`0.9562 ± 0.0022`** | **`0.9572 ± 0.0022`** | **`0.9527 ± 0.0023`** |
| **MV-MGB (Refit, Canonical Seed 42)** | `0.9556` | `0.9555` | `0.9568` | `0.9518` |
| **RNA-FM (Frozen Probe, 99.5M GPU)** | `0.9516` | `0.9515` | `0.9459` | `0.9475` |
| **RNA-FM (End-to-End FT, 10 Seeds GPU)** | `0.9466 ± 0.0026` | `0.9463 ± 0.0027` | `0.9420 ± 0.0032` | `0.9421 ± 0.0028` |
| **MMnc (Sequence + Folding GNN, 10 Seeds)** | `0.9383 ± 0.0086` | `0.9383 ± 0.0087` | `0.9386 ± 0.0090` | `0.9330 ± 0.0093` |
| **RiNALMo-micro (End-to-End FT, 10 Seeds GPU)** | `0.9379 ± 0.0047` | `0.9375 ± 0.0048` | `0.9362 ± 0.0051` | `0.9328 ± 0.0050` |
| **Infernal `cmscan` (2,571 CMs, Tier 1A Reference)** | `0.9867` | `0.9911` | `0.9918` | `0.9856` |

Full cross-corpus results across Dataset 1-ND, Dataset 2, Rfam 41, Rfam 177, CD-HIT-EST 80%, MMseqs2 70%, and Rfam Clan-Held-Out splits are archived in [`artifacts/results_master.json`](artifacts/results_master.json) and summarized in [`results/benchmark_summary.md`](results/benchmark_summary.md).

---

## License
Apache License 2.0 — see [`LICENSE`](LICENSE).
