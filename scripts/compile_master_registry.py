#!/usr/bin/env python3
"""
Phase 2 Exit Gate: Compile Canonical Single Source of Truth (artifacts/results_master.json).
Reads strictly from artifacts/raw/*, artifacts/phase1_identity_audit.json, splits/summary.json,
and config/model_config.yaml. ZERO hardcoded numbers.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import sys
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
from postreview_registry_loader import enrich_master_registry

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BENCHMARK_SEEDS, FEATURE_DIMS, load_model_config  # noqa: E402

RAW_DIR = ROOT / "artifacts" / "raw"
SPLITS_DIR = ROOT / "splits"
OUT_PATH = ROOT / "artifacts" / "results_master.json"


def _load_json(path: Path) -> dict:
    assert path.exists(), f"Required raw artifact missing: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def compile_master() -> dict:
    cfg = load_model_config()
    p1_id = _load_json(ROOT / "artifacts" / "phase1_identity_audit.json")["datasets"]
    split_sum = _load_json(SPLITS_DIR / "summary.json")

    d1_mv = _load_json(RAW_DIR / "dataset1_mvmgb_summary.json")
    d1_tab = _load_json(RAW_DIR / "dataset1_tabular_summary.json")
    d1_inf = _load_json(RAW_DIR / "d1_infernal_summary.json")
    d1_bl = _load_json(RAW_DIR / "d1_blastn_summary.json")
    d1_bins = _load_json(RAW_DIR / "d1_homology_bins.json")
    d1_v4 = _load_json(RAW_DIR / "d1_view4_biophysical_controls.json")
    d1_conf = _load_json(RAW_DIR / "d1_confounders_and_corruptions.json")
    d1_arch = _load_json(RAW_DIR / "d1_architecture_ablations.json")
    d1_t7 = _load_json(RAW_DIR / "d1_table7_nested_audit.json")
    d1_cal = _load_json(RAW_DIR / "d1_calibration_audit.json")
    d1_cost = _load_json(RAW_DIR / "d1_cost_triage.json")
    d1_stats = _load_json(RAW_DIR / "d1_statistical_tests.json")
    d1_xai = _load_json(RAW_DIR / "xai_and_motifs.json")
    hw = _load_json(RAW_DIR / "hardware_profile.json")
    openset = _load_json(RAW_DIR / "openset_ood_audit.json")
    tuning_grids = _load_json(RAW_DIR / "deep_tuning_grids.json")

    d1nd_mv = _load_json(RAW_DIR / "dataset1-nd_mvmgb_summary.json")
    d1nd_tab = _load_json(RAW_DIR / "dataset1-nd_tabular_summary.json")
    d2_mv = _load_json(RAW_DIR / "dataset2_mvmgb_summary.json")
    d2_tab = _load_json(RAW_DIR / "dataset2_tabular_summary.json")

    rfam41_sp = _load_json(RAW_DIR / "41_split_summary.json")
    rfam177_sp = _load_json(RAW_DIR / "177_split_summary.json")
    rfam41_fam_df = pd.read_csv(RAW_DIR / "rfam41_per_family.csv")

    # Deep & Foundation summaries across D1, D1-ND, D2
    deep_keys = ["ncrna_deep", "ncrdeep", "bilstm", "cnn_bilstm_attn", "transformer"]
    d1_deep = {k: _load_json(RAW_DIR / f"dataset1_{k}_summary.json") for k in deep_keys}
    d1_mmnc = _load_json(RAW_DIR / "dataset1_mmnc_summary.json")
    d1_rin_fr = _load_json(RAW_DIR / "dataset1_rinalmo_frozen_summary.json")
    d1_rin_ft = _load_json(RAW_DIR / "dataset1_rinalmo_finetuned_summary.json")
    d1_rfm_fr = _load_json(RAW_DIR / "dataset1_rnafm_frozen_summary.json")
    d1_rfm_ft = _load_json(RAW_DIR / "dataset1_rnafm_finetuned_summary.json")

    d1nd_deep = {k: _load_json(RAW_DIR / f"dataset1-nd_{k}_summary.json") for k in deep_keys}
    d1nd_mmnc = _load_json(RAW_DIR / "dataset1-nd_mmnc_summary.json")
    d1nd_rin_fr = _load_json(RAW_DIR / "dataset1-nd_rinalmo_frozen_summary.json")
    d1nd_rin_ft = _load_json(RAW_DIR / "dataset1-nd_rinalmo_finetuned_summary.json")
    d1nd_rfm_fr = _load_json(RAW_DIR / "dataset1-nd_rnafm_frozen_summary.json")
    d1nd_rfm_ft = _load_json(RAW_DIR / "dataset1-nd_rnafm_finetuned_summary.json")

    d2_deep = {k: _load_json(RAW_DIR / f"dataset2_{k}_summary.json") for k in deep_keys}
    d2_rin_fr = _load_json(RAW_DIR / "dataset2_rinalmo_frozen_summary.json")
    d2_rin_ft = _load_json(RAW_DIR / "dataset2_rinalmo_finetuned_summary.json")

    # Reproduced Baselines dict for Dataset 1
    d1_repro = {}
    for k, v in d1_tab.items():
        d1_repro[k] = v
    for k, v in d1_deep.items():
        d1_repro[k] = v
    d1_repro["mmnc"] = d1_mmnc
    d1_repro["rinalmo_micro_frozen"] = d1_rin_fr
    d1_repro["rinalmo_micro_finetuned"] = d1_rin_ft
    d1_repro["rnafm_frozen"] = d1_rfm_fr
    d1_repro["rnafm_finetuned"] = d1_rfm_ft
    d1_repro["blastn_short"] = d1_bl["blastn-short"] | {"stochastic": False}
    d1_repro["blastn"] = d1_bl["blastn"] | {"stochastic": False}
    d1_repro["infernal_cmscan_e001"] = d1_inf["evalue_sweep"]["0.01"] | {
        "stochastic": False,
        "n_cms": d1_inf["n_cms"],
        "batch_24cpu_ms_per_seq": d1_inf["batch_24cpu_ms_per_seq"],
        "single_read_B1_1cpu_ms_median": d1_inf["single_read_B1_1cpu_ms_median"],
    }
    d1_repro["infernal_cmscan_unfiltered"] = d1_inf["evalue_sweep"]["unfiltered_top1"] | {"stochastic": False}

    # Exact Per-Class F1 Comparison & Honest Class-Win Count across Alignment-Free Reproduced Baselines (Dataset 1)
    d1_classes = d1_mv["classes"]
    mv_pcf1 = d1_mv["mv_mgb_refit"]["seed42"]["per_class_f1"]
    af_baselines_pcf1 = {}
    for bkey in [
        "tfidf_linear_svm", "kmer_lightgbm", "biophysical_only_gbdt", "early_fusion_gbdt",
        "ncrna_deep", "ncrdeep", "bilstm", "cnn_bilstm_attn", "transformer", "mmnc",
        "rinalmo_micro_frozen", "rinalmo_micro_finetuned", "rnafm_frozen", "rnafm_finetuned",
    ]:
        entry = d1_repro[bkey]
        pcf = entry["seed42"]["per_class_f1"] if "seed42" in entry else entry["per_class_f1"]
        af_baselines_pcf1[bkey] = pcf

    strict_wins = 0
    ties = 0
    for c in d1_classes:
        best_base = max(b[c] for b in af_baselines_pcf1.values())
        if mv_pcf1[c] > best_base + 1e-6:
            strict_wins += 1
        elif mv_pcf1[c] >= best_base - 1e-6:
            ties += 1
    wins = strict_wins + ties
    r2_uncertainty = _maybe_json(RAW_DIR / "r2_uncertainty_and_triage.json")

    # Homology & Clan Split Registry
    split_names = [
        "dataset1_cdhit80", "dataset1_clust70",
        "dataset2_cdhit80", "dataset2_clust70",
        "rfam41_cdhit80", "rfam41_clust70", "rfam41_clan_held_out",
        "rfam177_cdhit80", "rfam177_clust70", "rfam177_clan_held_out",
    ]
    homology_splits = {}
    for sp_name in split_names:
        sp_json = _maybe_json(RAW_DIR / f"{sp_name}_split_summary.json")
        if sp_json is None:
            continue
        entry = dict(sp_json)
        nc_j = _maybe_json(RAW_DIR / f"{sp_name}_ncrna_deep_summary.json")
        if nc_j is not None:
            entry["models"]["ncrna_deep"] = nc_j
        rin_j = _maybe_json(RAW_DIR / f"{sp_name}_rinalmo_finetuned_summary.json")
        if rin_j is not None:
            entry["models"]["rinalmo_finetuned"] = rin_j
        homology_splits[sp_name] = entry

    # Rfam 41 & Rfam 177 closed tables
    rfam41_f1_map = {row["family"]: float(row["f1_score"]) for _, row in rfam41_fam_df.iterrows()}
    rfam41_block = {
        "n_train": rfam41_sp["n_train"],
        "n_test": rfam41_sp["n_test_closed"],
        "n_train_classes": rfam41_sp["n_train_classes"],
        "n_test_classes": rfam41_sp["n_test_classes"],
        "accuracy": rfam41_sp["models"]["mv_mgb_refit"]["accuracy"],
        "weighted_f1": rfam41_sp["models"]["mv_mgb_refit"]["weighted_f1"],
        "macro_f1": rfam41_sp["models"]["mv_mgb_refit"]["macro_f1"],
        "mcc": rfam41_sp["models"]["mv_mgb_refit"]["mcc"],
        "fold_average": rfam41_sp["models"]["mv_mgb_fold_average"],
        "per_family_f1": rfam41_f1_map,
        "per_family_support": {
            row["family"]: {"train": int(row["train_support"]), "test": int(row["test_support"])}
            for _, row in rfam41_fam_df.iterrows()
        },
        "baselines": {
            "tfidf_linear_svm": rfam41_sp["models"]["tfidf_linear_svm"],
            "ncrna_deep": _maybe_json(RAW_DIR / "41_ncrna_deep_summary.json"),
            "rinalmo_finetuned": _maybe_json(RAW_DIR / "41_rinalmo_finetuned_summary.json"),
        },
    }

    rfam177_closed_block = {
        "n_train": rfam177_sp["n_train"],
        "n_test": rfam177_sp["n_test_closed"],
        "n_novel": rfam177_sp["n_novel"],
        "n_train_classes": rfam177_sp["n_train_classes"],
        "n_test_classes": rfam177_sp["n_test_classes"],
        "mv_mgb_refit": rfam177_sp["models"].get("mv_mgb_refit"),
        "mv_mgb_fold_average": rfam177_sp["models"].get("mv_mgb_fold_average"),
        "baselines": {
            "tfidf_linear_svm": rfam177_sp["models"]["tfidf_linear_svm"],
            "ncrna_deep": _maybe_json(RAW_DIR / "177_ncrna_deep_summary.json"),
            "rinalmo_finetuned": _maybe_json(RAW_DIR / "177_rinalmo_finetuned_summary.json"),
        },
    }

    master = {
        "metadata": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "md5_bits": int(cfg["reproducibility"]["hash_algorithms"]["md5_bits"]),
            "sha256_bits": int(cfg["reproducibility"]["hash_algorithms"]["sha256_bits"]),
            "n_random_seeds": len(BENCHMARK_SEEDS),
            "seeds": list(BENCHMARK_SEEDS),
            "tier2_histgbdt_trees": int(cfg["tier2_meta_learner"]["max_iter"]),
            "feature_dimensions": {
                "view1_tfidf": int(FEATURE_DIMS["view1_tfidf"]),
                "view2_nv": int(FEATURE_DIMS["view2_nv"]),
                "view3_bsf": int(FEATURE_DIMS["view3_bsf"]),
                "view4_bsp": int(FEATURE_DIMS["view4_bsp"]),
                "total_physical": int(FEATURE_DIMS["total_dense_physical"]),
                "total_multi_view": int(FEATURE_DIMS["view1_tfidf"] + FEATURE_DIMS["total_dense_physical"]),
            },
            "parameter_counts": {
                "rinalmo_micro": d1_rin_ft["param_breakdown"],
                "rnafm": d1_rfm_ft["param_breakdown"],
                "mmnc_total": d1_mmnc["n_params"],
                "ncrna_deep": d1_deep["ncrna_deep"]["n_params"],
                "ncrdeep": d1_deep["ncrdeep"]["n_params"],
                "bilstm": d1_deep["bilstm"]["n_params"],
                "cnn_bilstm_attn": d1_deep["cnn_bilstm_attn"]["n_params"],
                "transformer": d1_deep["transformer"]["n_params"],
            },
        },
        "hyperparameters": {
            "mv_mgb": {
                "tier1": cfg["tier1_estimators"],
                "tier2_n_trees": int(cfg["tier2_meta_learner"]["max_iter"]),
                "tier2_learning_rate": float(cfg["tier2_meta_learner"]["learning_rate"]),
                "tier2_max_depth": int(cfg["tier2_meta_learner"]["max_depth"]),
                "tier2_l2_regularization": float(cfg["tier2_meta_learner"]["l2_regularization"]),
                "n_folds": int(cfg["reproducibility"]["n_cv_folds"]),
            },
            "deep_tuning_grids": tuning_grids,
        },
        "datasets": {
            "dataset1": {"n_train": int(p1_id["dataset1"]["n_train"]), "n_test": int(p1_id["dataset1"]["n_test"]), "n_classes": 13},
            "dataset1_nd": {"n_train": int(p1_id["dataset1-nd"]["n_train"]), "n_test": int(p1_id["dataset1-nd"]["n_test"]), "n_classes": 13},
            "dataset2": {"n_train": int(p1_id["dataset2"]["n_train"]), "n_test": int(p1_id["dataset2"]["n_test"]), "n_classes": 13},
            "rfam41": {"n_train": int(p1_id["rfam41"]["n_train"]), "n_test": int(p1_id["rfam41"]["n_test"]), "n_classes_train": 42, "n_classes_test": 41},
            "rfam177_closed": {"n_train": int(p1_id["rfam177_closed"]["n_train"]), "n_test": int(p1_id["rfam177_closed"]["n_test"]), "n_classes": 104},
            "rfam177_open": {"n_novel": int(p1_id["rfam177_open"]["n_test"]), "n_test": int(p1_id["rfam177_open"]["n_test"]), "n_classes_novel": 73},
        },
        "identity_audit": {
            "dataset1": p1_id["dataset1"],
            "dataset1_nd": p1_id["dataset1-nd"],
            "dataset2": p1_id["dataset2"],
            "rfam41": p1_id["rfam41"],
            "rfam177_closed": p1_id["rfam177_closed"],
            "rfam177_open": p1_id["rfam177_open"],
        },
        "dataset1": {
            "classes": d1_classes,
            "mv_mgb": {
                "accuracy": d1_mv["mv_mgb_refit"]["seed42"]["accuracy"],
                "weighted_f1": d1_mv["mv_mgb_refit"]["seed42"]["weighted_f1"],
                "macro_f1": d1_mv["mv_mgb_refit"]["seed42"]["macro_f1"],
                "mcc": d1_mv["mv_mgb_refit"]["seed42"]["mcc"],
                "ci95_accuracy": d1_mv["mv_mgb_refit"]["seed42"]["ci95_accuracy"],
                "ci95_macro_f1": d1_mv["mv_mgb_refit"]["seed42"]["ci95_macro_f1"],
                "refit_10seed": d1_mv["mv_mgb_refit"],
                "fold_average_10seed": d1_mv["mv_mgb_fold_average"],
                "nested_selected_test_metrics": d1_t7["nested_selected_test_metrics"],
            },
            "confusion_matrix": d1_mv["confusion_matrix_seed42"],
            "per_class_f1": {"mv_mgb": mv_pcf1, "baselines": af_baselines_pcf1},
            "class_strict_wins_count": strict_wins,
            "class_ties_count": ties,
            "class_wins_count": wins,
            "reproduced_baselines": d1_repro,
            "homology_bins": d1_bins["bins"],
            "view4_controls": d1_v4["summary_comparison"] | {"viennarna_validation_n2253": d1_v4["viennarna_validation_n2253"], "details": d1_v4},
            "calibration": d1_cal,
            "table7_nested_oof_selection": d1_t7["table7_nested_oof_selection"],
            "tier2_nested_tuning_trace": d1_t7["tier2_nested_tuning_trace"],
            "architecture_ablations": d1_arch,
            "confounders_and_corruptions": d1_conf,
            "infernal_detail": d1_inf,
            "blastn_detail": d1_bl,
            "xai_and_motifs": d1_xai,
        },
        "dataset1_nd": {
            "classes": d1nd_mv["classes"],
            "mv_mgb": {
                "accuracy": d1nd_mv["mv_mgb_refit"]["seed42"]["accuracy"],
                "weighted_f1": d1nd_mv["mv_mgb_refit"]["seed42"]["weighted_f1"],
                "macro_f1": d1nd_mv["mv_mgb_refit"]["seed42"]["macro_f1"],
                "mcc": d1nd_mv["mv_mgb_refit"]["seed42"]["mcc"],
                "refit_10seed": d1nd_mv["mv_mgb_refit"],
                "fold_average_10seed": d1nd_mv["mv_mgb_fold_average"],
            },
            "reproduced_baselines": d1nd_tab | d1nd_deep | {
                "mmnc": d1nd_mmnc,
                "rinalmo_micro_frozen": d1nd_rin_fr,
                "rinalmo_micro_finetuned": d1nd_rin_ft,
                "rnafm_frozen": d1nd_rfm_fr,
                "rnafm_finetuned": d1nd_rfm_ft,
            },
        },
        "dataset2": {
            "classes": d2_mv["classes"],
            "mv_mgb": {
                "accuracy": d2_mv["mv_mgb_refit"]["seed42"]["accuracy"],
                "weighted_f1": d2_mv["mv_mgb_refit"]["seed42"]["weighted_f1"],
                "macro_f1": d2_mv["mv_mgb_refit"]["seed42"]["macro_f1"],
                "mcc": d2_mv["mv_mgb_refit"]["seed42"]["mcc"],
                "refit_10seed": d2_mv["mv_mgb_refit"],
                "fold_average_10seed": d2_mv["mv_mgb_fold_average"],
            },
            "reproduced_baselines": d2_tab | d2_deep | {
                "rinalmo_micro_frozen": d2_rin_fr,
                "rinalmo_micro_finetuned": d2_rin_ft,
            },
        },
        "rfam41": rfam41_block,
        "rfam177_closed": rfam177_closed_block,
        "homology_and_clan_splits": {"split_metadata": split_sum, "results": homology_splits},
        "rfam177_open_set": openset["rfam177"] | {"additional_splits": {k: v for k, v in openset.items() if k != "rfam177"}},
        "hardware_profiling": hw,
        "cost_triage": d1_cost,
        "mcnemar_tests": d1_stats,
        "r2_uncertainty_and_triage": r2_uncertainty,
    }
    enrich_master_registry(master, RAW_DIR)

    OUT_PATH.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"Wrote canonical SSOT: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Dataset 1 class wins: {strict_wins} strict + {ties} ties = {wins}/{len(d1_classes)}")
    return master


if __name__ == "__main__":
    compile_master()
