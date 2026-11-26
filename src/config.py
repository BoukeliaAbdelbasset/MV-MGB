"""
Global configuration, YAML parameter loading, random seeds, and dataset path discovery for MV-MGB.
Single source of truth synced with config/model_config.yaml.
"""
from __future__ import annotations
import os
import random
from functools import lru_cache
from typing import Any
import numpy as np
import yaml


def _resolve_repo_root() -> str:
    """Resolve MV-MGB repository root."""
    here = os.path.abspath(__file__)
    candidate = os.path.dirname(os.path.dirname(here))
    if os.path.exists(os.path.join(candidate, "config", "model_config.yaml")):
        return candidate
    return candidate


REPO_ROOT = _resolve_repo_root()
CONFIG_PATH = os.path.join(REPO_ROOT, "config", "model_config.yaml")
LOCAL_DATA_DIR = os.path.join(REPO_ROOT, "datasets")
EXTERNAL_DATA_DIR = os.environ.get("MVMGB_EXTERNAL_DATA_DIR", LOCAL_DATA_DIR)


@lru_cache(maxsize=1)
def load_model_config(config_path: str = CONFIG_PATH) -> dict[str, Any]:
    """Load canonical YAML configuration defining dimensions, seeds, and hyperparameters."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Canonical model config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_feature_dimensions() -> dict[str, int]:
    """Return locked canonical feature space dimensions from model_config.yaml."""
    cfg = load_model_config()["features"]
    return {
        "view1_tfidf": int(cfg["view1_tfidf"]["dim"]),
        "view2_nv": int(cfg["view2_natural_vectors"]["dim"]),
        "view3_bsf": int(cfg["view3_bsf"]["dim"]),
        "view3_bsf_no_snorna": int(cfg["view3_bsf"]["dim_without_snoRNA_regexes"]),
        "view4_bsp": int(cfg["view4_stacking_profiles"]["dim"]),
        "view4_bsp_no_dg": int(cfg["view4_stacking_profiles"]["dim_drop_dG"]),
        "total_dense_physical": int(cfg["total_dense_physical_dim"]),
        "total_multi_view": int(cfg["total_multi_view_dim"]),
    }


def _resolve_data_file(rel_path: str) -> str:
    local_p = os.path.join(LOCAL_DATA_DIR, rel_path)
    if os.path.exists(local_p):
        return local_p
    ext_p = os.path.join(EXTERNAL_DATA_DIR, rel_path)
    if os.path.exists(ext_p):
        return ext_p
    return local_p


_CFG = load_model_config()
GLOBAL_SEED = int(_CFG["reproducibility"]["global_seed"])
BENCHMARK_SEEDS = [int(s) for s in _CFG["reproducibility"]["benchmark_seeds"]]
N_CV_FOLDS = int(_CFG["reproducibility"]["n_cv_folds"])
FEATURE_DIMS = get_feature_dimensions()
N_JOBS = int(os.environ.get("N_JOBS", 4))

DATASET_PATHS = {
    "dataset1": {
        "train": _resolve_data_file("dataset1/train.fasta"),
        "test": _resolve_data_file("dataset1/test.fasta"),
        "type": "fasta",
    },
    "dataset1-nd": {
        "train": _resolve_data_file("dataset1-nd/train.fasta"),
        "test": _resolve_data_file("dataset1-nd/test.fasta"),
        "type": "fasta",
    },
    "dataset2": {
        "train": _resolve_data_file("dataset2/train.fasta"),
        "test": _resolve_data_file("dataset2/test.fasta"),
        "type": "fasta",
    },
    "41": {
        "train": _resolve_data_file("41/train_data.csv"),
        "test": _resolve_data_file("41/test_data.csv"),
        "val": _resolve_data_file("41/val_data.csv"),
        "type": "csv",
    },
    "177": {
        "train": _resolve_data_file("177/train_data.csv"),
        "test": _resolve_data_file("177/test_data.csv"),
        "val": _resolve_data_file("177/val_data.csv"),
        "type": "csv",
    },
    "nrc": {
        "train": _resolve_data_file("nRC-public/dataset_nRC_train.fasta"),
        "test": _resolve_data_file("nRC-public/dataset_nRC_test.fasta"),
        "type": "fasta",
    },
    "demo": {
        "test": _resolve_data_file("demo/demo_transcripts.fasta"),
        "type": "fasta",
    },
}


def set_seed(seed: int = GLOBAL_SEED) -> None:
    """Enforce deterministic behavior across Python, NumPy, and PyTorch if installed."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
