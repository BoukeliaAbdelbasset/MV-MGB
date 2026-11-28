# MV-MGB User Guide & Tutorial
*An Explainable Multi-View Expert Decision Support System for Alignment-Free Non-Coding RNA Classification*

**Authors:** Rabah Lebsir (`rabah.lebsir@univ-guelma.dz`) and Abdelbasset Boukelia (`a.boukelia@crbt.dz`)  
**Affiliations:** Université 8 Mai 1945 Guelma & Centre de Recherche en Biotechnologie (CRBt), Constantine, Algeria  
**Repository:** [https://github.com/BoukeliaAbdelbasset/MV-MGB](https://github.com/BoukeliaAbdelbasset/MV-MGB)  
**Zenodo Dataset Archive (`datasets.zip`):** [https://zenodo.org/records/23724491](https://zenodo.org/records/23724491)  
**Target Journal:** *Knowledge-Based Systems*, Elsevier Science  

---

## Table of Contents
1. [Overview](#1-overview)
2. [Installation & Setup](#2-installation--setup)
3. [Quick Start (30-Second Example)](#3-quick-start-30-second-example)
4. [Using the Pre-Trained Model](#4-using-the-pre-trained-model)
5. [The Four Biophysical Feature Spaces](#5-the-four-biophysical-feature-spaces)
6. [Chow-Type Bayesian Diagnostic Triage & Open-Set Gating](#6-chow-type-bayesian-diagnostic-triage--open-set-gating)
7. [Per-Sequence Interpretability (`explain_instance`)](#7-per-sequence-interpretability-explain_instance)
8. [Command-Line Interface (CLI)](#8-command-line-interface-cli)
9. [Training on Custom FASTA Corpora](#9-training-on-custom-fasta-corpora)
10. [Reproducing Benchmark Metrics](#10-reproducing-benchmark-metrics)

---

## 1. Overview
Non-coding RNA (ncRNA) functional annotation is foundational for precision medicine, molecular biology, and transcriptomics. Existing algorithms frequently rely on slow structural alignment or GPU transformer foundation models that create computational bottlenecks and uncalibrated predictions.

**MV-MGB** (Multi-View Meta-Gradient Boosting) is a lightweight, CPU-native expert decision support system operating in strictly linear $\mathcal{O}(L)$ extraction time (`0.6848 ms/seq` amortized at `1,460.3 seq/s`, `72.79 ms` single-read dispatch). It maps primary sequences across four complementary biophysical and geometric spaces:
- **View 1:** Sublinear TF-IDF Oligonucleotide Spectra (35,000D)
- **View 2:** Topological Natural Vector Moments (21D)
- **View 3:** Biophysical Structural Fingerprints (22D)
- **View 4:** Positional & Stacking B-Splines (60D)

Tier-1 base estimators project these spaces into out-of-fold probability simplices ($\Delta^{12}$), which a Tier-2 Histogram Gradient Boosted Decision Tree (HistGBDT) integrates without leakage, reaching **95.64% ± 0.22% accuracy** across 10 seeds (**95.56%** canonical Seed 42) on Dataset 1.

---

## 2. Installation & Setup

### Prerequisites
- Python $\ge$ 3.9 (tested up to Python 3.13)
- Linux / macOS / Windows WSL2

### Standard Installation
```bash
cd MV-MGB
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Conda Environment (Alternative)
```bash
conda env create -f environment.yml
conda activate mvmgb
```

---

## 3. Quick Start (30-Second Example)

Classify an RNA sequence in three lines of Python:

```python
from src.pipeline import MVMGBClassifier

# 1. Load the pre-trained model
model = MVMGBClassifier.load("models/mvmgb_dataset1.joblib")

# 2. Query sequence (e.g., Transfer RNA)
rna_seq = "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA"

# 3. Predict functional class & calibrated posterior confidence
pred_class = model.predict([rna_seq])[0]
confidence = model.predict_proba([rna_seq]).max()

print(f"Predicted Family: {pred_class} (Confidence: {confidence*100:.2f}%)")
```

---

## 4. Using the Pre-Trained Model

The pre-trained canonical Seed-42 Dataset 1 model is serialized at:
```
models/mvmgb_dataset1.joblib
```
Trained on 6,320 canonical non-coding transcripts across 13 functional ncRNA families (`5S_rRNA`, `5_8S_rRNA`, `CD-box`, `HACA-box`, `IRES`, `Intron_gpI`, `Intron_gpII`, `leader`, `miRNA`, `riboswitch`, `ribozyme`, `scaRNA`, `tRNA`), with registered metrics in `models/model_metadata.json`.

---

## 5. The Four Biophysical Feature Spaces

You can extract and inspect any individual feature view directly:

```python
from src.views.view2_natural_vectors import NaturalVectorEncoder
from src.views.view3_structural_fingerprints import BSFEncoder
from src.views.view4_stacking_profiles import StackingPropensityEncoder

seqs = ["GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA"]

# View 2: Topological Moments (21 dimensions)
X_nv = NaturalVectorEncoder().encode_dataset(seqs)   # shape: (1, 21)

# View 3: Biophysical Structural Fingerprints (22 dimensions)
X_bsf = BSFEncoder().encode_dataset(seqs)            # shape: (1, 22)

# View 4: Positional & Turner Stacking B-Splines (60 dimensions)
X_bsp = StackingPropensityEncoder().encode_dataset(seqs)  # shape: (1, 60)
```

---

## 6. Chow-Type Bayesian Diagnostic Triage & Open-Set Gating

Under closed-taxonomy screening, MV-MGB applies the cost-derived two-way Chow decision rule ($\tau_{\text{accept}} = 1 - C_{\text{review}} / C_{\text{FP}} = 0.90$ under $C_{\text{FP}} = \$10, C_{\text{review}} = \$1$), ensuring zero closed-set false novelty rejections and cutting closed-set expected error/review cost by **62.6%** (`$0.1660` vs. `$0.4439` untriaged):

```python
# Closed-set two-way Bayes Chow triage (ACCEPT vs. HUMAN_REVIEW)
triage = model.predict_triage([rna_seq], tau_accept=0.90)[0]
print(f"Action:     {triage.action}")
print(f"Prediction: {triage.predicted_class}")
print(f"Confidence: {triage.confidence:.4f}")

# With an upstream out-of-distribution flag vector (e.g., from split-conformal k-NN)
# flagged reads route directly to REJECT_NOVEL prior to closed-set triage:
triage_open = model.predict_triage([rna_seq], tau_accept=0.90, ood_flags=[False])[0]
```

### Decision Rules:
| Action | Condition | Interpretation |
| :--- | :--- | :--- |
| **`ACCEPT`** | `not ood_flag` and $p_{\max} \ge \tau_{\text{accept}}$ (`0.90`) | High-confidence automated family assignment. |
| **`HUMAN_REVIEW`** | `not ood_flag` and $p_{\max} < \tau_{\text{accept}}$ | Ambiguous transcript; routed to secondary verification (e.g., `cmscan`). |
| **`REJECT_NOVEL`** | `ood_flag = True` (upstream conformal $k$-NN $> q_\alpha$) | Candidate out-of-taxonomy family or genomic decoy. |

---

## 7. Per-Sequence Interpretability (`explain_instance`)

Inspect exact per-view TreeSHAP shares ($66.91\% / 9.46\% / 10.74\% / 12.88\%$ corpus average across Views 1–4) and View-1 multinomial log-odds motif contributions for any transcript:

```python
exp = model.explain_instance(rna_seq, top_k=5)
print("Predicted class:", exp["predicted_class"])
print("View TreeSHAP shares:", exp["view_treeshap_shares"])
for m in exp["top_positive_motifs"]:
    print(f"  {m['motif']:>8s} | score={m['treeshap_scaled_contrib']:+.4f} | tfidf={m['tfidf_weight']:.4f} | pos={m['positions_0based']}")
```

---

## 8. Command-Line Interface (CLI)

MV-MGB includes a high-throughput CLI (`scripts/predict_cli.py` and `./run_predict.sh`):

```bash
# Single transcript classification
python3 scripts/predict_cli.py \
  --sequence "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA"

# Batch FASTA screening with two-way Chow triage (tau_accept = 0.90)
python3 scripts/predict_cli.py \
  --fasta datasets/demo/demo_transcripts.fasta \
  --output results/predictions.csv \
  --tau-accept 0.90
```

Output columns in `predictions.csv`: `Sequence_ID`, `Length`, `Predicted_Class`, `Confidence`, `Triage_Action`, followed by all 13 calibrated posterior class probabilities.

---

## 9. Training on Custom FASTA Corpora

```bash
python3 scripts/train_mvmgb.py \
  --train datasets/dataset1/train.fasta \
  --test datasets/dataset1/test.fasta \
  --output models/my_custom_model.joblib \
  --folds 5 \
  --seed 42
```

---

## 10. Reproducing Benchmark Metrics

```bash
# Run unit, leakage & SSOT invariant tests
./run_tests.sh

# Evaluate Dataset 1 held-out split
./run_evaluate.sh --dataset dataset1 --tau-accept 0.90

# Re-export benchmark CSV/MD summaries, LaTeX tables & 600 DPI figures
./run_benchmarks.sh --verify
```

---

## Citation
If you use MV-MGB in your research, please cite:

```bibtex
@article{lebsir2026mvmgb,
  title={An Explainable Multi-View Expert Decision Support System for Alignment-Free Non-Coding RNA Classification Using Biophysical and Geometric Feature Spaces},
  author={Lebsir, Rabah and Boukelia, Abdelbasset},
  journal={Knowledge-Based Systems},
  year={2026},
  publisher={Elsevier}
}
```
