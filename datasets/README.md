# Benchmark Non-Coding RNA Datasets

This directory contains benchmark and demonstration datasets for non-coding RNA functional classification and open-set diagnostic triage, bundled and pre-configured for instant reproduction.

---

## 1. Summary of Bundled Datasets

| Dataset Key | Format | Training Transcripts | Test Transcripts | Classes / Families | Description |
|:---|:---:|:---:|:---:|:---:|:---|
| **`dataset1`** | FASTA | 6,320 | 2,253 | 13 ncRNA classes | Creux Canonical benchmark (80% CD-HIT sequence similarity ceiling) |
| **`dataset1-nd`** | FASTA | 6,161 | 2,189 | 13 ncRNA classes | Non-degenerate variant strictly filtered for IUPAC ambiguity codes |
| **`dataset2`** | FASTA | 31,801 | 13,646 | 13 ncRNA classes | Extended 13-class ncRNA benchmark |
| **`41`** | CSV | 166,048 | 16,521 | 42 train / 41 test | Rfam multi-class family benchmark (`RF01734` absent in test CSV; `val_data.csv`: 16,541) |
| **`177`** | CSV | 219,221 | 29,472 | 104 known / 73 novel | Large-scale open-set screening (21,733 closed + 7,739 unseen-family test transcripts) |
| **`nrc`** (`nRC-public`) | FASTA | 6,160 | 2,185 | 13 ncRNA classes | Public benchmark corpus used by nRC architecture |
| **`demo`** | FASTA | — | 14 | 13 classes + 1 OOD | Representative curated sample for quick inference & Bayesian triage test |

---

## 2. Dataset Descriptions & Layout

### 1. `dataset1/` (Creux Canonical 13-Class Benchmark)
- **Source:** Creux et al. (2024), *PLOS Computational Biology*
- **Files:**
  - `train.fasta` (6,320 transcripts)
  - `test.fasta` (2,253 transcripts)
  - `train_test.fasta` (8,573 combined transcripts)
  - `structures.dot` (Secondary structure dot-bracket annotations)
  - `foldings.pkl` (Serialized thermodynamic foldings)
- **Zero Sequence Leakage:** Formally verified via 128-bit MD5 and 256-bit SHA-256 hashing ($\text{SHA256}(\mathcal{S}_{\text{train}}) \cap \text{SHA256}(\mathcal{S}_{\text{test}}) = \emptyset$).
- **Functional Classes (13):** `5S_rRNA`, `5_8S_rRNA`, `CD-box`, `HACA-box`, `IRES`, `Intron_gpI`, `Intron_gpII`, `leader`, `miRNA`, `riboswitch`, `ribozyme`, `scaRNA`, `tRNA`.

### 2. `dataset1-nd/` (No-Degenerate Variant)
- Identical classes to Dataset 1, strictly filtered for ambiguous IUPAC nucleotides (`N`, `R`, `Y`, `S`, `W`, `K`, `M`, `B`, `D`, `H`, `V`).
- **Files:** `train.fasta`, `test.fasta`, `train_test.fasta`, `structures.dot`, `foldings.pkl`.

### 3. `dataset2/` (Extended Benchmark)
- Extended ncRNA benchmark with 45,447 total transcripts across 13 classes.
- **Files:** `train.fasta` (31,801), `test.fasta` (13,646), `train_test.fasta`, `structures.dot`, `foldings.pkl`.

### 4. `41/` (Rfam 41-Family Benchmark)
- Multi-class Rfam functional families.
- **Files:** `train_data.csv`, `test_data.csv`, `val_data.csv`.
- **Columns:** `Sequence`, `Class`.

### 5. `177/` (Rfam 177 Open-Set Screening)
- Open-world screening benchmark evaluating Bayesian Chow rejection on unseen functional ncRNA families.
- **Files:** `train_data.csv`, `test_data.csv`, `val_data.csv`.
- **Columns:** `Sequence`, `Class`.

### 6. `nRC-public/` (nRC Benchmark Corpus)
- Standard comparative dataset used across convolutional RNA classification literature.
- **Files:** `dataset_nRC_train.fasta`, `dataset_nRC_test.fasta`.

### 7. `demo/` (`demo_transcripts.fasta`)
- Curated set of 14 transcripts: 1 representative sequence from each known functional class, plus 1 synthetic out-of-distribution decoy (`Synthetic_OOD_Decoy`, $\tau_{\text{accept}}=0.90$ closed-set demonstration; upstream split-conformal $k$-NN evaluates $p=0.5205 > \alpha=0.10$, illustrating single-decoy geometric overlap and empirical review triage boundaries).

---

## 3. Usage via Python API and Bash Scripts

### Using the Python Loader:
```python
from src.data_loader import load_dataset

# Load any dataset by key:
seq_tr, y_tr, seq_te, y_te = load_dataset("dataset1")
seq_tr2, y_tr2, seq_te2, y_te2 = load_dataset("dataset2")
seq_tr41, y_tr41, seq_te41, y_te41 = load_dataset("41", max_train=5000)
```

### Running via Bash Scripts:
```bash
# Train on Dataset 1
./run_training.sh --dataset dataset1

# Train on Dataset 2
./run_training.sh --dataset dataset2

# Evaluate on Dataset 1
./run_evaluate.sh --dataset dataset1

# Predict on demo
./run_predict.sh --demo
```
