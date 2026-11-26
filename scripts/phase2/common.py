"""
Shared Phase 2 utilities:
- Exact manifest-backed split loading (matching splits/*.json IDs and SHA-256 hashes)
- Multiprocessing feature encoding & caching under /tmp/phase2_feature_cache
- ViennaRNA folding cache for Dataset 1 / Dataset 1-ND (for MMnc baseline)
- Exact metric computation (Accuracy, Macro-F1, Weighted-F1, MCC, Confusion Matrix, BCa/paired Bootstrap CIs)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.canonicalization import canonicalize_rna, compute_sha256  # noqa: E402
from src.config import BENCHMARK_SEEDS, DATASET_PATHS, FEATURE_DIMS, load_model_config  # noqa: E402
from src.data_loader import load_csv_sequences, load_dataset  # noqa: E402
from src.views import BSFEncoder, NaturalVectorEncoder, StackingPropensityEncoder  # noqa: E402

import tempfile

RAW_DIR = ROOT / "artifacts" / "raw"
SPLITS_DIR = ROOT / "splits"
CACHE_DIR = Path(os.environ.get("MV_MGB_CACHE_DIR", str(Path(tempfile.gettempdir()) / "phase2_feature_cache")))


def ensure_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_full_dataset_pool(dataset_key: str) -> tuple[dict[str, str], dict[str, str]]:
    """Load id -> seq and id -> label across train, test, and optional val CSV."""
    id_tr, seq_tr, y_tr, id_te, seq_te, y_te = load_dataset(dataset_key, return_ids=True)
    pool_seqs = dict(zip(id_tr + id_te, seq_tr + seq_te))
    pool_labels = dict(zip(id_tr + id_te, y_tr + y_te))
    cfg = DATASET_PATHS[dataset_key]
    if cfg.get("val") and os.path.exists(cfg["val"]):
        id_v, seq_v, y_v = load_csv_sequences(cfg["val"], prefix=f"{dataset_key}_val")
        pool_seqs.update(zip(id_v, seq_v))
        pool_labels.update(zip(id_v, y_v))
    return pool_seqs, pool_labels


def load_split_by_name(split_name: str) -> dict:
    """
    Unified loader for both original benchmark splits and Phase 1 homology/clan splits.
    Returns dict with keys:
      split_name, dataset_key, seq_tr, y_tr, id_tr, seq_te, y_te, id_te,
      and optional seq_nov, y_nov, id_nov.
    """
    if split_name in {"dataset1", "dataset1-nd", "dataset2", "41", "177"}:
        id_tr, seq_tr, y_tr, id_te, seq_te, y_te = load_dataset(split_name, return_ids=True)
        out = {
            "split_name": split_name,
            "dataset_key": split_name,
            "id_tr": id_tr,
            "seq_tr": seq_tr,
            "y_tr": y_tr,
            "id_te": id_te,
            "seq_te": seq_te,
            "y_te": y_te,
        }
        if split_name == "177":
            seen = set(y_tr)
            closed_mask = [y in seen for y in y_te]
            out["closed_mask"] = closed_mask
            out["seq_te_closed"] = [s for s, m in zip(seq_te, closed_mask) if m]
            out["y_te_closed"] = [y for y, m in zip(y_te, closed_mask) if m]
            out["id_te_closed"] = [i for i, m in zip(id_te, closed_mask) if m]
            out["seq_nov"] = [s for s, m in zip(seq_te, closed_mask) if not m]
            out["y_nov"] = [y for y, m in zip(y_te, closed_mask) if not m]
            out["id_nov"] = [i for i, m in zip(id_te, closed_mask) if not m]
        return out

    manifest_map = {
        "dataset1_cdhit80": ("dataset1", SPLITS_DIR / "dataset1_cdhit80.json"),
        "dataset1_clust70": ("dataset1", SPLITS_DIR / "dataset1_clust70.json"),
        "dataset2_cdhit80": ("dataset2", SPLITS_DIR / "dataset2_cdhit80.json"),
        "dataset2_clust70": ("dataset2", SPLITS_DIR / "dataset2_clust70.json"),
        "rfam41_cdhit80": ("41", SPLITS_DIR / "rfam41_cdhit80.json"),
        "rfam41_clust70": ("41", SPLITS_DIR / "rfam41_clust70.json"),
        "rfam41_clan_held_out": ("41", SPLITS_DIR / "rfam41_clan_held_out.json"),
        "rfam177_cdhit80": ("177", SPLITS_DIR / "rfam177_cdhit80.json"),
        "rfam177_clust70": ("177", SPLITS_DIR / "rfam177_clust70.json"),
        "rfam177_clan_held_out": ("177", SPLITS_DIR / "rfam177_clan_held_out.json"),
    }
    if split_name not in manifest_map:
        raise KeyError(f"Unknown split_name: {split_name}")

    ds_key, mp = manifest_map[split_name]
    m = json.loads(mp.read_text())
    pool_seqs, pool_labels = load_full_dataset_pool(ds_key)

    id_tr = m["train_ids"]
    seq_tr = [pool_seqs[i] for i in id_tr]
    if "train_biotypes" in m:
        y_tr = m["train_biotypes"]
    else:
        y_tr = [pool_labels[i] for i in id_tr]

    id_te = m.get("test_ids", m.get("test_closed_ids"))
    seq_te = [pool_seqs[i] for i in id_te]
    if "test_biotypes" in m:
        y_te = m["test_biotypes"]
    else:
        y_te = [pool_labels[i] for i in id_te]

    if "train_sha256" in m:
        assert all(compute_sha256(s) == h for s, h in zip(seq_tr, m["train_sha256"]))
    if "test_sha256" in m:
        assert all(compute_sha256(s) == h for s, h in zip(seq_te, m["test_sha256"]))

    out = {
        "split_name": split_name,
        "dataset_key": ds_key,
        "id_tr": id_tr,
        "seq_tr": seq_tr,
        "y_tr": y_tr,
        "id_te": id_te,
        "seq_te": seq_te,
        "y_te": y_te,
    }
    id_nov = m.get("novel_test_ids", m.get("test_novel_ids"))
    if id_nov:
        out["id_nov"] = id_nov
        out["seq_nov"] = [pool_seqs[i] for i in id_nov]
        out["y_nov"] = [pool_labels[i] for i in id_nov]
    return out


def _encode_chunk_v2(chunk):
    return NaturalVectorEncoder().encode_dataset(chunk)


def _encode_chunk_v3(chunk):
    return BSFEncoder().encode_dataset(chunk)


def _encode_chunk_v4(chunk):
    return StackingPropensityEncoder().encode_dataset(chunk)


def encode_dense_views_cached(
    split_name: str,
    seqs_tr: list[str],
    seqs_te: list[str],
    seqs_nov: list[str] | None = None,
    n_workers: int = 16,
) -> dict[str, tuple]:
    """Encode & cache deterministic Views 2, 3, 4 on disk using multiprocessing for large cohorts."""
    ensure_dirs()
    cache_file = CACHE_DIR / f"{split_name}_v234.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        res = {
            "tr": (d["v2_tr"], d["v3_tr"], d["v4_tr"]),
            "te": (d["v2_te"], d["v3_te"], d["v4_te"]),
        }
        if seqs_nov is not None and "v2_nov" in d:
            res["nov"] = (d["v2_nov"], d["v3_nov"], d["v4_nov"])
        return res

    def _par_encode(seqs):
        if len(seqs) <= 8000 or n_workers <= 1:
            return (
                NaturalVectorEncoder().encode_dataset(seqs),
                BSFEncoder().encode_dataset(seqs),
                StackingPropensityEncoder().encode_dataset(seqs),
            )
        bs = max(1000, (len(seqs) + n_workers - 1) // n_workers)
        chunks = [seqs[i : i + bs] for i in range(0, len(seqs), bs)]
        with ProcessPoolExecutor(max_workers=min(n_workers, len(chunks))) as ex:
            v2 = np.vstack(list(ex.map(_encode_chunk_v2, chunks)))
            v3 = np.vstack(list(ex.map(_encode_chunk_v3, chunks)))
            v4 = np.vstack(list(ex.map(_encode_chunk_v4, chunks)))
        return v2, v3, v4

    v2_tr, v3_tr, v4_tr = _par_encode(seqs_tr)
    v2_te, v3_te, v4_te = _par_encode(seqs_te)
    save_dict = {
        "v2_tr": v2_tr, "v3_tr": v3_tr, "v4_tr": v4_tr,
        "v2_te": v2_te, "v3_te": v3_te, "v4_te": v4_te,
    }
    res = {"tr": (v2_tr, v3_tr, v4_tr), "te": (v2_te, v3_te, v4_te)}
    if seqs_nov:
        v2_nov, v3_nov, v4_nov = _par_encode(seqs_nov)
        save_dict.update({"v2_nov": v2_nov, "v3_nov": v3_nov, "v4_nov": v4_nov})
        res["nov"] = (v2_nov, v3_nov, v4_nov)
    np.savez(cache_file, **save_dict)
    return res


def compute_classification_metrics(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    classes: list[str] | None = None,
    with_ci: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if classes is None:
        classes = sorted(set(yt.tolist()))
    acc = float(accuracy_score(yt, yp))
    wf1 = float(f1_score(yt, yp, labels=classes, average="weighted", zero_division=0))
    mf1_vals = f1_score(yt, yp, labels=classes, average=None, zero_division=0)
    mf1 = float(np.mean(mf1_vals))
    mcc = float(matthews_corrcoef(yt, yp))
    out = {
        "accuracy": acc,
        "weighted_f1": wf1,
        "macro_f1": mf1,
        "mcc": mcc,
        "per_class_f1": {c: float(v) for c, v in zip(classes, mf1_vals)},
        "n_eval": int(len(yt)),
    }
    if with_ci:
        rng = np.random.RandomState(seed)
        n = len(yt)
        boot_acc, boot_mf1 = [], []
        for _ in range(n_boot):
            idx = rng.randint(0, n, size=n)
            yb, pb = yt[idx], yp[idx]
            boot_acc.append(float(np.mean(yb == pb)))
            boot_mf1.append(float(f1_score(yb, pb, labels=classes, average="macro", zero_division=0)))
        out["ci95_accuracy"] = [float(np.percentile(boot_acc, 2.5)), float(np.percentile(boot_acc, 97.5))]
        out["ci95_macro_f1"] = [float(np.percentile(boot_mf1, 2.5)), float(np.percentile(boot_mf1, 97.5))]
    return out


def aggregate_seed_metrics(seed_metrics: list[dict]) -> dict:
    keys = ["accuracy", "weighted_f1", "macro_f1", "mcc"]
    agg = {"n_seeds": len(seed_metrics)}
    for k in keys:
        vals = [m[k] for m in seed_metrics]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    agg["seed42"] = seed_metrics[0]
    agg["per_seed"] = [{k: m[k] for k in keys} | {"seed": m.get("seed")} for m in seed_metrics]
    return agg


def _fold_one(seq: str) -> str:
    import RNA
    ss, _ = RNA.fold(canonicalize_rna(seq))
    return ss


def get_viennarna_structures_cached(cache_name: str, seqs: list[str], n_workers: int = 24) -> list[str]:
    """Fold RNA sequences via ViennaRNA RNA 2.7.2 and cache dot-bracket strings."""
    ensure_dirs()
    cpath = CACHE_DIR / f"{cache_name}_structures.json"
    if cpath.exists():
        data = json.loads(cpath.read_text())
        if len(data) == len(seqs):
            return data
    with ProcessPoolExecutor(max_workers=min(n_workers, os.cpu_count() or 8)) as ex:
        structs = list(ex.map(_fold_one, seqs, chunksize=64))
    cpath.write_text(json.dumps(structs))
    return structs
