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

## Key Methodological & Experimental Highlights

- **Alignment-Free CPU Accuracy & Statistical Rigor:** Achieves **`95.64% ± 0.22%`** 10-seed Refit accuracy (`0.9572 ± 0.0022` Macro-F1; **`95.56%`** canonical Seed 42, 95% BCa CI `[94.72%, 96.36%]`; Fold-Average 10-seed **`95.55% ± 0.16%`**) on Dataset 1 ($N_{\text{test}} = 2{,}253$). Outperforms `MMnc` ($93.83\% \pm 0.86\%$, paired Wilcoxon Holm $p = 0.0332$) and `RiNALMo-micro` ($93.79\% \pm 0.47\%$, Holm $p = 0.0332$), matches `RNA-FM` (`95.16%` frozen probe, cluster-permutation $p_{\text{perm}} = 0.6615$; vs. `94.66%` fine-tuned `RNA-FM` post-hoc 90% cluster CI `[-0.09, +2.06]%`, $\pm 2.0\text{ pp}$ $p_{\text{TOST}} = 0.0606$) without GPUs.
- **Homology-Clustered, Clan-Held-Out & Split-Conformal Open-Set Screening:** Maintains **`93.91%`** on Dataset 1 CD-HIT-EST 80% ($N_{\text{test}} = 1{,}709$), **`91.15%`** on Exact Edlib 70% connected-component Cluster 70% ($N_{\text{test}} = 1{,}694$, $0$ sequences $\ge 70\%$, max $69.92\%$), and **`43.18%`** on Rfam 41 Clan-Held-Out ($N_{\text{test}} = 12{,}122$, zero shared clans). Under exchangeable `Rfam 177 Clan-Held-Out` ($35{,}807$ closed / $69{,}659$ novel), decoupled split-conformal $k$-NN ($q_{90}$, calibrated strictly on 15% held-out training data) achieves nominal **`89.87%`** known retention (`95.08%` at $q_{95}$) and reduces `FPR@95%TPR` $3\times$ vs. MSP (`0.3021` vs. `0.9355`; combined MSP $< 0.50 \lor k$-NN $> q_{90}$ rejects `49.91%` novel at `89.84%` retention; `85.23%` novel rejection at `71.38%` retention on label-shifted `Rfam 177`).
- **Two-Tier Out-of-Fold Simplex Stacking (`35,103D -> 52D`):** Resolves 35,000D sparse oligonucleotide spectra (`View 1`), 21D Natural Vectors (`View 2`), 22D Biophysical Structural Fingerprints (`View 3`), and 60D continuous Turner & positional B-splines (`View 4`) into strictly out-of-fold 52D probability simplices fused by a 400-tree `HistGradientBoostingClassifier`.
- **Linear $\mathcal{O}(L)$ Feature Extraction & Desktop CPU Throughput:** Extracts linear-time features and delivers **`1,460.3 seq/s`** (`0.6848 ms/seq` amortized batch throughput at $B=10{,}000$; `72.79 ms` single-read dispatch at $B=1$ from raw FASTA; `64.15 s` Seed-42 raw-to-refit training; `1,298 seq/s` under 4-core `taskset -c 0-3` constraints in `3.26 GB` peak RSS).
- **Calibrated Posteriors & Bayesian Chow Triage:** Strictly out-of-fold scalar temperature scaling ($T = 1.8143$) lowers ECE from `0.0276` to **`0.0113`** (`0.0655` Brier, `0.1463` NLL). On closed sets, the two-way Bayes Chow rule ($\tau_{\text{accept}} = 1 - C_{\text{review}}/C_{\text{FP}} = 0.90$ for `ACCEPT` vs. `HUMAN_REVIEW`, zero false closed-set novelty rejections) cuts expected cost by **`62.6%`** (`$0.1660` vs. `$0.4439` untriaged; grid range `9.0%–87.4%`) and achieves hybrid `MV-MGB -> Infernal cmscan` accuracy of **`98.98%`** in **`51.26 ms` `cmscan` CPU (`51.97 ms` end-to-end)** vs. `515.6 ms/read` standalone `cmscan`. Under open-world contamination ($P(\text{known})=70\%$, $C_{\text{FN}}=\$2$) paired with upstream split-conformal $k$-NN gating, cost drops **`78.1%`** (`$0.7014` vs. `$3.1964`, `93.66%` selective precision).
- **Biophysical Control Disclosure & Faithful In-Manifold XAI:** Against ViennaRNA v2.7.2 ($N = 2{,}253$), Channel 4 ($\Delta G^\circ$) B-spline means correlate with MFE/$L$ at $r = 0.5756$ ($r = 0.6105$ pre-spline raw means) and Channel 5 ($\Psi_{\text{pair}}$) tracks paired fraction at $r = 0.3976$ ($r = 0.4332$ pre-spline raw means), while removing $\Delta G^\circ$ (`48D`) performs statistically equivalent ($p_{\text{TOST}} = 0.0002$ at $\pm 2.0\text{ pp}$). `explain_instance()` provides View-1 motif $\times$ TreeSHAP explanations (`66.91% / 9.46% / 10.74% / 12.88%`, $\rho = 0.9800$, validated by In-Manifold conditional imputation `AU-DEL = 0.2515 vs. 0.5201`, `AU-INS = 0.7936 vs. 0.5189`).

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
  Sublinear TF-IDF 3–8     Natural Vector Moments        Biophysical Structural    Positional & Stacking
   k-mers (35,000D)          (21 Dimensions)             Fingerprints (22D)         B-Splines (60D)
           │                       │                               │                      │
           ▼                       ▼                               ▼                      ▼
    [ Tier-1 Learner ]      [ Tier-1 Learner ]            [ Tier-1 Learner ]      [ Tier-1 Learner ]
    L2-Logistic Reg.       HistGradientBoosting             Random Forest           MLP (128 x 64)
           │                       │                               │                      │
           └───────────────────────┴───────┬───────────────────────┴──────────────────────┘
                                           ▼
                  Concatenated Out-of-Fold Probability Simplex Z ∈ Δ^51 (52D)
                                           │
                      ┌────────────────────┴────────────────────┐
                      ▼                                         ▼
     [ Upstream Open-Set Gate (Optional) ]     [ Tier-2 Meta-Learner: 400-Tree HistGBDT ]
     Split-Conformal k-NN (q_90 distance)                + [OOF Temperature T = 1.8143]
                      │                                         │
                      ▼                                         ▼
           OOD flag -> REJECT_NOVEL               Calibrated Posterior P ∈ Δ^12
                                                                │
                                            [ Two-Way Closed-Set Bayes Chow Triage ]
                                              (tau_accept = 1 - C_review / C_FP = 0.90)
                                                        /               \
                                             p_max >= 0.90          p_max < 0.90
                                                  ▼                       ▼
                                             [ ACCEPT ]            [ HUMAN_REVIEW ]
                                       Automated Prediction       Secondary Alignment
                                         (direct output)         (e.g. Infernal cmscan)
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
│   ├── pipeline.py                     # MVMGBClassifier API (fit, predict, predict_triage, explain_instance)
│   ├── views/                          # View 1 (TF-IDF), View 2 (21D NV), View 3 (22D BSF), View 4 (60D B-Splines)
│   └── models/                         # Stacking engine, nested CV tuning, OOF calibration, Bayes Chow triage
├── datasets/                           # All 7 benchmark & demo corpora bundled locally
│   ├── dataset1/, dataset1-nd/, dataset2/, 41/, 177/, nRC-public/, demo/
├── splits/                             # Deterministic manifests & Edlib/CD-HIT-80/Cluster-70/Clan-held-out splits
├── models/
│   ├── mvmgb_dataset1.joblib           # Serialized canonical Seed-42 calibrated Dataset 1 model
│   └── model_metadata.json             # Registered SSOT model metadata
├── artifacts/
│   ├── results_master.json             # Canonical Single Source of Truth (SSOT) registry
│   ├── phase1_identity_audit.json      # All-vs-all train/test identity audit summaries
│   ├── verified_refs_audit.json        # Crossref API citation provenance
│   └── raw/                            # Raw per-run JSON summaries & prediction arrays (.npz)
├── results/                            # Human-readable CSV/Markdown benchmark tables & CLI evaluation outputs
├── generated/                          # Programmatically generated LaTeX macros & benchmark tables
├── visualizations/                     # 600 DPI publication PDF/PNG figures (`fig_f2..fig_f15`, `graphical_abstract`)
├── scripts/                            # CLI inference/train/eval tools + full benchmarking & plotting scripts
├── tests/                              # Unit, leakage, architecture, inference & SSOT invariant test suites
├── run_all.sh                          # Master end-to-end verification, training, eval, demo & summary export
├── run_training.sh                     # Train MV-MGB on built-in benchmarks or custom FASTA/CSV
├── run_predict.sh                      # Classify sequences & run two-way Bayes Chow triage (tau_accept=0.90)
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

### 2. Instant CLI Prediction & Bayes Chow Triage (`./run_predict.sh`)
```bash
# Run on bundled demonstration FASTA (two-way closed-set triage, tau_accept=0.90)
./run_predict.sh --demo --tau-accept 0.90 --output results/predictions_demo.csv

# Screen a single transcript
./run_predict.sh --sequence "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA"

# Screen any custom FASTA or CSV file
./run_predict.sh --fasta path/to/reads.fasta --output results/custom_predictions.csv
```

### 3. Python API & Per-Transcript Explanation
```python
from src.pipeline import MVMGBClassifier

model = MVMGBClassifier.load("models/mvmgb_dataset1.joblib")
seq = "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA"

triage = model.predict_triage([seq], tau_accept=0.90)[0]
exp = model.explain_instance(seq, top_k=5)
print(triage.action, triage.predicted_class, round(triage.confidence, 4))
print("View TreeSHAP shares:", exp["view_shap_shares"])
print("Top motifs:", exp["top_motifs"])
```

### 4. Ready-to-Use Bash Scripts
| Script | Purpose | Example |
| :--- | :--- | :--- |
| `./run_tests.sh` | Unit, leakage & SSOT invariant checks | `./run_tests.sh` |
| `./run_training.sh` | Train & serialize a calibrated MV-MGB model | `./run_training.sh --dataset dataset1 --seed 42` |
| `./run_evaluate.sh` | Held-out evaluation & Chow triage breakdown | `./run_evaluate.sh --dataset dataset1 --output results/eval_dataset1.csv` |
| `./run_predict.sh` | FASTA/CSV/single-read classification & triage | `./run_predict.sh --demo --tau-accept 0.90` |
| `./run_benchmarks.sh` | Re-export CSV/MD summaries, LaTeX tables & 600 DPI figures | `./run_benchmarks.sh --verify` |
| `./run_all.sh` | End-to-end verification + train/check + eval + demo | `./run_all.sh` or `./run_all.sh --quick` |

> **Note on Large Binary Artifacts & GitHub Limits:** All core source code, datasets (under `datasets/`, max single file 25 MB), deterministic split manifests (`splits/`), SSOT JSON metrics (`artifacts/results_master.json`), CSV/Markdown summaries (`results/`), generated tables (`generated/`), and 600 DPI visualizations (`visualizations/`) fit within GitHub file limits. Large open-set artifact bundles (`*.npz`) and serialized `.joblib` checkpoints are listed in `.gitignore` to stay well below GitHub's 100 MB push limit and can be reproduced anytime via `./run_training.sh` and `./run_benchmarks.sh`.
> **Hardware Telemetry Disclosure:** On this workstation, Linux kernel Intel RAPL sysfs telemetry (`/sys/class/powercap/intel-rapl:0/energy_uj`) enforces `mode 0400 root:root` permissions with `/proc/sys/kernel/perf_event_paranoid = 4`. Direct CPU electrical wattage and energy are therefore reported transparently as `Unmeasured (RAPL 0400)` without TDP estimation, while all GPU models are directly profiled via `pynvml` on NVIDIA RTX A2000 12GB.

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

Full cross-corpus results across Dataset 1-ND, Dataset 2, Rfam 41, Rfam 177, CD-HIT-EST 80%, Exact Edlib Cluster 70%, and Rfam Clan-Held-Out splits are archived in [`artifacts/results_master.json`](artifacts/results_master.json) and [`results/benchmark_summary.md`](results/benchmark_summary.md).

---

## License
Apache License 2.0 — see [`LICENSE`](LICENSE).
