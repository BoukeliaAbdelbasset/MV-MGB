# MV-MGB Benchmark Summary (Verified SSOT)

Source: `artifacts/results_master.json` (Dataset 1 N_train = 6,320, N_test = 2,253)

## Primary Dataset 1 Headline Results
- **MV-MGB Refit (10 Seeds [42..51]):** Accuracy = `95.64% ± 0.22%`, Macro-F1 = `0.9572 ± 0.0022`, MCC = `0.9527 ± 0.0023`
- **MV-MGB Fold-Average (10 Seeds):** Accuracy = `95.55% ± 0.16%`, Macro-F1 = `0.9563 ± 0.0016`, MCC = `0.9517 ± 0.0017`
- **MV-MGB Refit (Canonical Seed 42):** Accuracy = `95.56%`, Weighted-F1 = `0.9555`, Macro-F1 = `0.9568`, MCC = `0.9518`
- **CPU Throughput & Latency:** `1,460.3 seq/s` (`0.6848 ms/seq` amortized; `72.79 ms` single-read B=1)

## Per-Class F1 Scores (Dataset 1, Seed 42)
| Family | F1-Score |
| :--- | :---: |
| `5S_rRNA` | 0.9924 |
| `5_8S_rRNA` | 0.9973 |
| `CD-box` | 0.9059 |
| `HACA-box` | 0.9191 |
| `IRES` | 0.9717 |
| `Intron_gpI` | 1.0000 |
| `Intron_gpII` | 0.9938 |
| `leader` | 0.9338 |
| `miRNA` | 0.8684 |
| `riboswitch` | 0.9354 |
| `ribozyme` | 0.9733 |
| `scaRNA` | 0.9623 |
| `tRNA` | 0.9850 |

## Exported CSV Tables
- `results/table_dataset1_sota.csv`
- `results/table_per_class_f1.csv`
- `results/table_hardware_resources.csv`
- `results/table_homology_clan_splits.csv`
- `results/table_triage_sensitivity.csv`
- `results/table_d1_grouped_cv.csv`
- `results/table_homology_comparators.csv`
- `results/table_non_oracle_triage.csv`
- `results/table_cpu_affinity_benchmarks.csv`
