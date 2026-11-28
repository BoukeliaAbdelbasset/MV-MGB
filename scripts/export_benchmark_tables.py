#!/usr/bin/env python3
"""
Export clean CSV and Markdown benchmark summary tables into results/ strictly from
artifacts/results_master.json (Single Source of Truth, zero hardcoded metrics).
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = ROOT / "artifacts" / "results_master.json"
RESULTS_DIR = ROOT / "results"


def _fmt(v, dec: int = 4) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{dec}f}"


def main() -> None:
    assert MASTER_PATH.exists(), f"Missing canonical registry: {MASTER_PATH}"
    M = json.loads(MASTER_PATH.read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    d1 = M["dataset1"]
    mv1 = d1["mv_mgb"]
    ref = mv1["refit_10seed"]
    fa = mv1["fold_average_10seed"]

    # 1. Dataset 1 Primary Benchmarks CSV
    sota_rows = []
    for k, r in d1["reproduced_baselines"].items():
        if r.get("stochastic"):
            sota_rows.append({
                "Model": k,
                "Tier": r.get("tier", "Tier 1B"),
                "Seeds": r.get("n_seeds", 10),
                "Accuracy_Mean": r["accuracy_mean"],
                "Accuracy_SD": r["accuracy_std"],
                "Weighted_F1_Mean": r["weighted_f1_mean"],
                "Weighted_F1_SD": r["weighted_f1_std"],
                "Macro_F1_Mean": r["macro_f1_mean"],
                "Macro_F1_SD": r["macro_f1_std"],
                "MCC_Mean": r["mcc_mean"],
                "MCC_SD": r["mcc_std"],
            })
        else:
            sota_rows.append({
                "Model": k,
                "Tier": "Tier 1A (Alignment/CM)" if ("blast" in k or "infernal" in k) else r.get("tier", "Tier 1B"),
                "Seeds": 1,
                "Accuracy_Mean": r.get("accuracy", r.get("overall_accuracy")),
                "Accuracy_SD": 0.0,
                "Weighted_F1_Mean": r["weighted_f1"],
                "Weighted_F1_SD": 0.0,
                "Macro_F1_Mean": r.get("macro_f1", r.get("macro_f1_13class")),
                "Macro_F1_SD": 0.0,
                "MCC_Mean": r["mcc"],
                "MCC_SD": 0.0,
            })
    sota_rows.append({
        "Model": "mv_mgb_fold_average_10seed",
        "Tier": "Tier 1B (Proposed)",
        "Seeds": fa["n_seeds"],
        "Accuracy_Mean": fa["accuracy_mean"],
        "Accuracy_SD": fa["accuracy_std"],
        "Weighted_F1_Mean": fa["weighted_f1_mean"],
        "Weighted_F1_SD": fa["weighted_f1_std"],
        "Macro_F1_Mean": fa["macro_f1_mean"],
        "Macro_F1_SD": fa["macro_f1_std"],
        "MCC_Mean": fa["mcc_mean"],
        "MCC_SD": fa["mcc_std"],
    })
    sota_rows.append({
        "Model": "mv_mgb_refit_10seed",
        "Tier": "Tier 1B (Proposed)",
        "Seeds": ref["n_seeds"],
        "Accuracy_Mean": ref["accuracy_mean"],
        "Accuracy_SD": ref["accuracy_std"],
        "Weighted_F1_Mean": ref["weighted_f1_mean"],
        "Weighted_F1_SD": ref["weighted_f1_std"],
        "Macro_F1_Mean": ref["macro_f1_mean"],
        "Macro_F1_SD": ref["macro_f1_std"],
        "MCC_Mean": ref["mcc_mean"],
        "MCC_SD": ref["mcc_std"],
    })
    sota_rows.append({
        "Model": "mv_mgb_refit_seed42",
        "Tier": "Tier 1B (Proposed)",
        "Seeds": 1,
        "Accuracy_Mean": mv1["accuracy"],
        "Accuracy_SD": 0.0,
        "Weighted_F1_Mean": mv1["weighted_f1"],
        "Weighted_F1_SD": 0.0,
        "Macro_F1_Mean": mv1["macro_f1"],
        "Macro_F1_SD": 0.0,
        "MCC_Mean": mv1["mcc"],
        "MCC_SD": 0.0,
    })
    pd.DataFrame(sota_rows).to_csv(RESULTS_DIR / "table_dataset1_sota.csv", index=False)

    # 2. Per-Class F1 Table CSV (MV-MGB Seed 42)
    pc_rows = [
        {"Family": fam, "F1_Score": score}
        for fam, score in sorted(ref["seed42"]["per_class_f1"].items())
    ]
    pd.DataFrame(pc_rows).to_csv(RESULTS_DIR / "table_per_class_f1.csv", index=False)

    # 3. Hardware Profiling CSV
    hw_rows = []
    pwr_map = M["hardware_profiling"].get("energy_per_100k_seqs", {})
    for mkey, hv in M["hardware_profiling"]["models"].items():
        pw = pwr_map.get(mkey, {})
        hw_rows.append({
            "Model": mkey,
            "Device": hv["device"],
            "End_To_End_From_FASTA": hv["end_to_end_from_fasta"],
            "Train_D1_Seconds": hv.get("train_d1_s"),
            "Single_Read_B1_ms": hv.get("single_read_b1_ms"),
            "Batch_ms_per_seq": hv.get("batch_ms_per_seq"),
            "Throughput_seq_per_s": hv.get("throughput_seq_per_s"),
            "Avg_Power_Watts": pw.get("avg_package_power_watts"),
            "Energy_kWh_per_100k": pw.get("energy_kwh_per_100k"),
            "Power_Status": pw.get("status", "measured"),
        })
    pd.DataFrame(hw_rows).to_csv(RESULTS_DIR / "table_hardware_resources.csv", index=False)

    # 4. Homology & Clan Splits CSV
    hom_rows = []
    for skey, sdata in M["homology_and_clan_splits"]["results"].items():
        for mkey, mv in sdata["models"].items():
            hom_rows.append({
                "Split": skey,
                "N_Test_Closed": sdata["n_test_closed"],
                "N_Classes": sdata["n_test_classes"],
                "Model": mkey,
                "Accuracy": mv["accuracy"],
                "Macro_F1": mv.get("macro_f1"),
            })
    pd.DataFrame(hom_rows).to_csv(RESULTS_DIR / "table_homology_clan_splits.csv", index=False)

    # 5. Bayesian Triage Sensitivity Grid CSV
    pd.DataFrame(M["cost_triage"]["sensitivity_grid"]).to_csv(
        RESULTS_DIR / "table_triage_sensitivity.csv", index=False
    )

    # 6. Human-readable Markdown Summary
    md = [
        "# MV-MGB Benchmark Summary (Verified SSOT)",
        "",
        f"Source: `artifacts/results_master.json` (Dataset 1 N_train = {M['datasets']['dataset1']['n_train']:,}, N_test = {M['datasets']['dataset1']['n_test']:,})",
        "",
        "## Primary Dataset 1 Headline Results",
        f"- **MV-MGB Refit (10 Seeds [42..51]):** Accuracy = `{ref['accuracy_mean']*100:.2f}% ± {ref['accuracy_std']*100:.2f}%`, Macro-F1 = `{ref['macro_f1_mean']:.4f} ± {ref['macro_f1_std']:.4f}`, MCC = `{ref['mcc_mean']:.4f} ± {ref['mcc_std']:.4f}`",
        f"- **MV-MGB Fold-Average (10 Seeds):** Accuracy = `{fa['accuracy_mean']*100:.2f}% ± {fa['accuracy_std']*100:.2f}%`, Macro-F1 = `{fa['macro_f1_mean']:.4f} ± {fa['macro_f1_std']:.4f}`, MCC = `{fa['mcc_mean']:.4f} ± {fa['mcc_std']:.4f}`",
        f"- **MV-MGB Refit (Canonical Seed 42):** Accuracy = `{mv1['accuracy']*100:.2f}%`, Weighted-F1 = `{mv1['weighted_f1']:.4f}`, Macro-F1 = `{mv1['macro_f1']:.4f}`, MCC = `{mv1['mcc']:.4f}`",
        f"- **CPU Throughput & Latency:** `{M['hardware_profiling']['models']['mv_mgb']['throughput_seq_per_s']:,.1f} seq/s` (`{M['hardware_profiling']['models']['mv_mgb']['batch_ms_per_seq']:.4f} ms/seq` amortized; `{M['hardware_profiling']['models']['mv_mgb']['single_read_b1_ms']:.2f} ms` single-read B=1)",
        "",
        "## Per-Class F1 Scores (Dataset 1, Seed 42)",
        "| Family | F1-Score |",
        "| :--- | :---: |",
    ]
    for fam, sc in sorted(ref["seed42"]["per_class_f1"].items()):
        md.append(f"| `{fam}` | {sc:.4f} |")

    md.extend([
        "",
        "## Exported CSV Tables",
        "- `results/table_dataset1_sota.csv`",
        "- `results/table_per_class_f1.csv`",
        "- `results/table_hardware_resources.csv`",
        "- `results/table_homology_clan_splits.csv`",
        "- `results/table_triage_sensitivity.csv`",
    ])
    # 7. Post-review extended CSV exports (Grouped CV, Homology Comparators, Non-Oracle Cost, CPU Affinity)
    pr = M.get("postreview", {})
    if pr:
        gcv = pr["d1_grouped_cv"]
        gcv_rows = [
            {
                "Model": mk,
                "N_Sequences": gcv["n_sequences"],
                "N_Edlib70_Components": gcv["n_edlib70_components"],
                "Acc_Mean": mv["acc_mean"],
                "Acc_SD": mv["acc_std"],
                "Macro_F1_Mean": mv["macro_f1_mean"],
                "MCC_Mean": mv["mcc_mean"],
                "Pooled_OOF_Acc": mv["pooled_oof_accuracy"],
            }
            for mk, mv in gcv["models"].items()
        ]
        pd.DataFrame(gcv_rows).to_csv(RESULTS_DIR / "table_d1_grouped_cv.csv", index=False)

        hc_rows = []
        for sp, sd in pr["homology_comparators"].items():
            for mk, mv in sd["models"].items():
                hc_rows.append({
                    "Split": sp,
                    "Model": mk,
                    "N_Train": sd["n_train"],
                    "N_Test": sd["n_test"],
                    "Accuracy": mv["accuracy"],
                    "Weighted_F1": mv.get("weighted_f1"),
                    "Macro_F1": mv.get("macro_f1"),
                    "MCC": mv.get("mcc"),
                })
        pd.DataFrame(hc_rows).to_csv(RESULTS_DIR / "table_homology_comparators.csv", index=False)

        no_rows = []
        for crow in pr["openset_and_triage"]["closed_set_non_oracle_cost"]:
            for err_k, err_v in crow["cost_by_reviewer_error"].items():
                no_rows.append({
                    "C_FP": crow["C_FP"],
                    "C_review": crow["C_review"],
                    "Tau_Accept": crow["tau_accept"],
                    "Error_Mode": err_k,
                    "Reviewer_Error_Rate": err_v["eps_rev"],
                    "Untriaged_Cost": crow["untriaged_cost"],
                    "Triaged_Cost_Per_Read": err_v["cost_per_read"],
                    "Savings_Pct": err_v["savings_pct"],
                })
        pd.DataFrame(no_rows).to_csv(RESULTS_DIR / "table_non_oracle_triage.csv", index=False)

        aff_rows = [
            {"Config": k, **v}
            for k, v in pr["hardware_benchmarks"]["cpu_affinity_scaling"].items()
        ]
        pd.DataFrame(aff_rows).to_csv(RESULTS_DIR / "table_cpu_affinity_benchmarks.csv", index=False)

        md.extend([
            "- `results/table_d1_grouped_cv.csv`",
            "- `results/table_homology_comparators.csv`",
            "- `results/table_non_oracle_triage.csv`",
            "- `results/table_cpu_affinity_benchmarks.csv`",
        ])

    (RESULTS_DIR / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Exported CSV & Markdown benchmark summaries into {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
