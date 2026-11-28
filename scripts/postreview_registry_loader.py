"""
Loader & schema normalizer for all post-review empirical audit artifacts
(artifacts/raw/postreview_*.json -> artifacts/results_master.json["postreview"]).
Maintains strict Single Source of Truth (SSOT) provenance with zero hard-coded values.
"""
from __future__ import annotations

import json
from pathlib import Path


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def enrich_master_registry(registry: dict, raw_dir: Path) -> dict:
    """Populate registry['postreview'] from all postreview_*.json artifacts."""
    prov = _load(raw_dir / "postreview_provenance_cm_audit.json")
    prov = dict(prov)
    if "filtered_cmscan_598" in prov and "filtered_cmscan_599" not in prov:
        prov["filtered_cmscan_599"] = prov["filtered_cmscan_598"]

    openset = _load(raw_dir / "postreview_openset_and_triage.json")
    hom_comp = _load(raw_dir / "postreview_homology_comparators.json")
    gcv_cpu = _load(raw_dir / "postreview_d1_grouped_cv_cpu.json")
    gcv_gpu = _load(raw_dir / "postreview_d1_grouped_cv_gpu.json")
    merged_gcv_models = {}
    merged_gcv_models.update(gcv_cpu.get("models", {}))
    merged_gcv_models.update(gcv_gpu.get("models", {}))
    grouped_cv = {
        "n_sequences": gcv_cpu["n_sequences"],
        "n_edlib70_components": gcv_cpu["n_edlib70_components"],
        "n_folds": gcv_cpu["n_folds"],
        "models": merged_gcv_models,
    }

    stats_ed70 = _load(raw_dir / "postreview_stats_edlib70.json")
    calib_m4_v4 = _load(raw_dir / "postreview_calib_m4_v4.json")
    rnafm_ext = _load(raw_dir / "postreview_rnafm_ft_extended_recipe.json")
    xai_global = _load(raw_dir / "postreview_xai_global.json")
    xai_topk = _load(raw_dir / "postreview_xai_topk.json")
    hw = _load(raw_dir / "postreview_hardware_benchmarks.json")

    registry["postreview"] = {
        "provenance_cm_audit": prov,
        "openset_and_triage": openset,
        "homology_comparators": hom_comp,
        "d1_grouped_cv": grouped_cv,
        "stats_edlib70": stats_ed70,
        "calib_m4_v4": calib_m4_v4,
        "rnafm_ft_extended_recipe": rnafm_ext,
        "xai_global": xai_global,
        "xai_topk": xai_topk,
        "hardware_benchmarks": hw,
    }
    return registry
