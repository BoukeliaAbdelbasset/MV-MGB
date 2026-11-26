# Combined Reviewer Audit Checklist — KNOSYS-D-26-26414 (Major Revision R1)

**Sources Parsed & Cross-Checked**:
- `Reviews/review.docx` (Reviewer 1 full un-wrapped narrative, 13 paragraphs: P0 summary + P1–P12 itemized audit)
- `Reviews/KNOSYS-D-26-26414-reviews.pdf` (Reviewer 1 Points 1–12 + Reviewer 2 Points 1–6)

Verification: `review.docx` matches Reviewer 1 Points 1–12 of `KNOSYS-D-26-26414-reviews.pdf` verbatim (with PDF wrapping resolved cleanly), and `KNOSYS-D-26-26414-reviews.pdf` additionally supplies Reviewer 2 Points 1–6.

---

## Reviewer 1 Audit Checklist (R1-1 to R1-12)

### R1-1: Cryptographic Hashing, Data Provenance & Homology Audits (`Phase 1` + `Phase 2`)
- [ ] Correct "64-bit MD5" -> **128-bit MD5** (and add **256-bit SHA-256**) in code, cryptographic manifests (`splits/*.json`), Eq. (1), and text (`Phase 1`).
- [ ] Explicitly document provenance of Dataset 1 & Dataset 1-ND (taken from Creux et al., 2024, independently verified for hash disjointness) vs actual on-disk Dataset 2, Rfam 41, and Rfam 177 splits (`Phase 1`).
- [ ] Remove any "leak-free" claim on unclustered stratified splits (Dataset 2, Rfam 41, Rfam 177) (`Phase 3/Manuscript`).
- [ ] Compute **all-vs-all train-to-test maximum pairwise identity distributions** (`min`, `p25`, `median`, `p75`, `p90`, `p95`, `max`) across **100% of test sequences** (zero subsampling, zero hardcoded fallbacks) on all 5 benchmarks: Dataset 1, Dataset 1-ND, Dataset 2, Rfam 41, Rfam 177 (`Phase 1`).
- [ ] Generate **80% and 70% global-identity homology-clustered splits** (CD-HIT-EST at 80%; MMseqs2 global-identity clustered + cluster-disjoint partition at 70%, since CD-HIT-EST v4.8.1 enforces hard floor `-c >= 0.8`) across Dataset 1, Dataset 2, Rfam 41, and Rfam 177 with zero cluster overlap across train/test (`Phase 1`).
- [ ] Construct **official Rfam clan/family-held-out split** using EMBL-EBI Rfam Stockholm `#=GF CL` clan annotations so entire clans are disjoint between train and test (`Phase 1`).
- [ ] Fix Dataset 1 homology bin breakdown so counts sum strictly to $N_{\text{test}} = 2{,}253$, compute independent Accuracy, Macro-F1, Weighted-F1, and MCC per bin, and analyze non-monotonicity via per-bin class composition (`Phase 2`).

### R1-2: Deep Baseline Tuning Budgets, Foundation Model Fine-Tuning & Reference Bounds (`Phase 2`)
- [ ] Re-train Transformer, BiLSTM, ncRDeep, and ncrna-deep with documented hyperparameter grids, LR schedules, warmup, and regularization across full training lengths (`Phase 2`).
- [ ] Fine-tune RiNALMo-micro (verifying exact 24.0M encoder / 33.5M total parameter count) without artificial 150 nt cap alongside frozen baseline probe (`Phase 2`).
- [ ] Execute Infernal `cmscan` on 100% of Dataset 1 test set ($N = 2{,}253$) and BLASTN 1-NN (`Phase 2`).
- [ ] Reconcile RNA-FM consistently across Table 2 and Fig. 3, qualifying "leads all evaluated systems" honestly (`Phase 3`).

### R1-3: Nested Validation Protocol & Inference Modes (`Phase 1` + `Phase 2`)
- [ ] Move all preprocessors (TF-IDF, StandardScaler, SVD), Tier-1 model/learner selection, Tier-2 HistGBDT hyperparameters (syncing exact `max_iter=400` in config & code), temperature scalar $T$, and Chow thresholds strictly inside training/OOF CV folds (`Phase 1`).
- [ ] Report strictly out-of-fold validation accuracies in View $\times$ Learner selection table (`Phase 2`).
- [ ] Expose and evaluate both `inference_mode="refit"` and `inference_mode="fold_average"` cleanly with identical seeds (`Phase 1` + `Phase 2`).

### R1-4: Statistical Testing & Multi-Dataset Benchmarks (`Phase 2` + `Phase 3`)
- [ ] Standardize 10 identical seeds (42–51) across MV-MGB and reproduced stochastic baselines; report seed mean $\pm$ SD alongside canonical seed-42 headline (`Phase 2`).
- [ ] Implement cluster-aware paired bootstrap / permutation tests alongside McNemar and pairwise tests against key ablations (`Phase 2`).
- [ ] Benchmark strong baselines on Rfam 41 & Rfam 177 and emit full 41-family per-class F1 breakdown explaining exact arithmetic Macro-F1 (`Phase 2`).
- [ ] Remove invalid "positive sample efficiency" comparison across Dataset 1 vs Dataset 2 (differing class taxonomies) (`Phase 3`).

### R1-5: Cross-Artifact Equivalence & Single Source of Truth (`Phase 1`–`Phase 3`)
- [ ] Lock Natural Vectors = **21D**, View 3 BSF = **22D**, View 4 B-splines = **60D**, View 1 TF-IDF = **35,000D** across `config/model_config.yaml` and `src/` (`Phase 1`).
- [ ] Enforce 100% SSOT equality across `results_master.json`, tables, figures, and macros; verify honest class-win count (e.g., 10/13 instead of 12/13), per-family F1s, and clean vs noise-sweep accuracy (`Phase 2`–`Phase 3`).

### R1-6: Open-Set Detection & OOD Baselines (`Phase 2`)
- [ ] Evaluate on 100% of Rfam 177 test cohort cleanly, define positive class and ROC direction explicitly, verify $\text{AUROC} \ge \text{TPR}(1-\text{FPR})$, compare MSP against Energy, Mahalanobis, and k-NN OOD detectors, and reconcile $\tau=0.80$ operating points (`Phase 2`).

### R1-7: Like-for-Like Latency & Hardware Power Physics (`Phase 2`)
- [ ] Time end-to-end single-read ($B=1$) and batch inference from raw FASTA string to posterior for ALL models including TF-IDF LR/SVM (`Phase 2`).
- [ ] Enforce component additivity ($\sum \text{stages} \le \text{total}$) and Intel RAPL measured power bounds ($0 < P \le 253\text{ W}$ CPU TDP, $\le 140\text{ W}$ GPU) (`Phase 2`).
- [ ] Benchmark resource-capped edge configuration (e.g., 4 threads / 8 GB RAM) and remove untested MinION/hospital workstation claims (`Phase 2`–`Phase 3`).

### R1-8: View 4 Biophysical Controls (`Phase 1` + `Phase 2`)
- [ ] Implement modular View 4 toggles in `src/`: (a) `drop_dG=True` (48D), (b) `permute_dG=True` (permuting ONLY the 16 dinucleotide $\Delta G^\circ$ lookup values, invariant $\Psi_{pair}$), (c) `positional_composition_only=True` (60D nucleotide indicator B-splines) (`Phase 1`).
- [ ] Evaluate all controls cleanly and qualify thermodynamic claims honestly (`Phase 2`–`Phase 3`).

### R1-9: Confounder Audits & Sequence Corruptions (`Phase 1` + `Phase 2`)
- [ ] Add modular flags `disable_snoRNA_regexes=True` and `drop_length_and_composition=True` in `src/` (`Phase 1`).
- [ ] Benchmark length-only GBDT, length-matched cohorts, length/composition ablations, train+test dinucleotide shuffle, substitution/indel/truncation/fragment-length stress tests (`Phase 2`).

### R1-10: Bayesian 3-Way Cost Triage, Temperature Calibration & Pre-Clinical Scope (`Phase 1`–`Phase 3`)
- [ ] Implement full Bayesian 3-way Chow risk depending explicitly on $C_{FP}, C_{FN}, C_{review}, C_{accept}$ (`Phase 1`).
- [ ] Fit temperature $T$ strictly out-of-fold (`meta` inner-CV OOF logits), compare hybrid pipeline vs `cmscan` alone across cost ratios and prevalence (`Phase 2`).
- [ ] Replace "clinical transcriptomic interpretation" / "CLIA/CAP" / "calibrated probability simplices" with accurate research triage terminology (`Phase 3`).

### R1-11: XAI Faithfulness, Cluster-Aware Motifs & Stockholm Structural Grounding (`Phase 2`)
- [ ] Define attribution share formally; add insertion/deletion faithfulness (AU-DEL / AU-INS); evaluate TreeSHAP collinearity stability ($4K$ vs $4(K-1)$) across seeds (`Phase 2`).
- [ ] Re-run motif statistics with cluster-aware Fisher/permutation tests; map k-mers against Rfam Stockholm `#=GC SS_cons`; correct miRNA `UCAC` description and decoy p-value phrasing (`Phase 2`–`Phase 3`).

### R1-12: Related Work Narrative, Reproducibility Artifacts & 2026 Citations (`Phase 1`–`Phase 3`)
- [ ] Save deterministic split manifests + hashes (`splits/`), per-sample predictions, seeds, configs (`Phase 1`–`Phase 2`).
- [ ] Rewrite Related Work narrative and integrate verified 2026 DOIs (`li2026identity`, `li2026latency`, `ahmed2026xai`, `nayanajith2026edge`, `manzoor2026temporal`, `hou2026diffusion`) + Rfam holdout/version justification (`Phase 3`).

---

## Reviewer 2 Audit Checklist (R2-1 to R2-6)

- [ ] **R2-1 (MMnc Baseline)**: Integrate/benchmark Creux et al. (Bioinformatics 2025, `10.1093/bioinformatics/btaf051`) MMnc on Dataset 1 & 1-ND and compare thoroughly (`Phase 2`–`Phase 3`).
- [ ] **R2-2 (Simplex Fusion vs Ensembling)**: Benchmark unreduced early-fusion GBDT + random-feature-subset stacking controls (`Phase 2`).
- [ ] **R2-3 (SnoRNA Regex Circularity)**: Expose `disable_snoRNA_regexes=True` and `drop_view3=True` (`Phase 1`); re-run motif enrichment and masking without View 3 (`Phase 2`).
- [ ] **R2-4 (Simplex Information Bottleneck)**: Implement `meta_representation_mode="hybrid"` concatenating $4K$ probability simplex with in-fold intermediate SVD/PLS projections per view (`Phase 1`); benchmark empirically (`Phase 2`).
- [ ] **R2-5 (TreeSHAP Collinearity)**: Verify grouped Shapley and $4(K-1)$ non-collinear simplex attributions across 10 seeds (`Phase 2`).
- [ ] **R2-6 (Fair Baseline Calibration)**: Apply out-of-fold temperature scaling uniformly to all deep baselines and report uncalibrated/calibrated ECE, Brier, and NLL side by side (`Phase 2`).

