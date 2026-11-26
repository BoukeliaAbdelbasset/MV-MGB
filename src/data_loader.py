"""
Dataset loader for FASTA, CSV, and JSON cluster-partitioned RNA benchmarks.
"""
from __future__ import annotations
import json
import os
import pandas as pd
from Bio import SeqIO
from .canonicalization import canonicalize_rna, compute_sha256
from .config import DATASET_PATHS

_KNOWN_NRC_CLASSES = [
    "5S_rRNA", "5_8S_rRNA", "tRNA", "riboswitch", "ribozyme",
    "miRNA", "leader", "HACA-box", "CD-box", "scaRNA",
    "Intron_gpI", "Intron_gpII", "IRES", "Y_RNA", "Y_RNA_like",
]


def load_fasta_sequences(path: str) -> tuple[list[str], list[str], list[str]]:
    """
    Parse a FASTA file and return (ids, canonicalized_sequences, labels).
    Supports header labels as the last space-delimited token or known class prefix.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"FASTA file not found: {path}")

    records = list(SeqIO.parse(path, "fasta"))
    ids = [r.id for r in records]
    seqs = [canonicalize_rna(str(r.seq)) for r in records]

    labels = []
    for r in records:
        parts = r.description.strip().split()
        if len(parts) > 1 and not parts[-1].startswith(">"):
            labels.append(parts[-1].replace("[Class:", "").replace("]", "").strip())
        else:
            matched = None
            for c in _KNOWN_NRC_CLASSES:
                if r.id.startswith(c):
                    matched = c
                    break
            labels.append(matched if matched is not None else "unknown")
    return ids, seqs, labels


def load_csv_sequences(path: str, prefix: str = "seq") -> tuple[list[str], list[str], list[str]]:
    """
    Parse a CSV file and return (ids, canonicalized_sequences, labels).
    Assigns deterministic row IDs alongside class labels.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    seq_col = cols.get("sequence", cols.get("seq", "Sequence"))
    class_col = cols.get("class", cols.get("label", cols.get("family", "Class")))
    id_col = cols.get("id", cols.get("seq_id", None))

    if id_col is not None:
        ids = [str(x).strip() for x in df[id_col]]
    else:
        ids = [f"{prefix}_{i+1}" for i in range(len(df))]
    seqs = [canonicalize_rna(str(s)) for s in df[seq_col]]
    labels = [str(c).strip() for c in df[class_col]]
    return ids, seqs, labels


def load_dataset(
    name: str = "dataset1",
    max_train: int | None = None,
    max_test: int | None = None,
    seed: int = 42,
    return_ids: bool = False,
):
    """
    Load train and test splits for a benchmark dataset.
    Supports FASTA (dataset1, dataset1-nd, dataset2, nrc, demo) and CSV (41, 177).
    """
    if name not in DATASET_PATHS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASET_PATHS.keys())}")

    cfg = DATASET_PATHS[name]
    dtype = cfg.get("type", "fasta")

    tr_path = cfg.get("train")
    te_path = cfg.get("test")

    id_tr, seq_tr, y_tr = [], [], []
    if tr_path and os.path.exists(tr_path):
        if dtype == "csv":
            id_tr, seq_tr, y_tr = load_csv_sequences(tr_path, prefix=f"{name}_tr")
        else:
            id_tr, seq_tr, y_tr = load_fasta_sequences(tr_path)
        if max_train is not None and len(seq_tr) > max_train:
            import numpy as np
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(seq_tr), size=max_train, replace=False)
            id_tr = [id_tr[i] for i in idx]
            seq_tr = [seq_tr[i] for i in idx]
            y_tr = [y_tr[i] for i in idx]

    id_te, seq_te, y_te = [], [], []
    if te_path and os.path.exists(te_path):
        if dtype == "csv":
            id_te, seq_te, y_te = load_csv_sequences(te_path, prefix=f"{name}_te")
        else:
            id_te, seq_te, y_te = load_fasta_sequences(te_path)
        if max_test is not None and len(seq_te) > max_test:
            import numpy as np
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(seq_te), size=max_test, replace=False)
            id_te = [id_te[i] for i in idx]
            seq_te = [seq_te[i] for i in idx]
            y_te = [y_te[i] for i in idx]

    if return_ids:
        return id_tr, seq_tr, y_tr, id_te, seq_te, y_te
    return seq_tr, y_tr, seq_te, y_te


def load_cluster_split_from_manifest(
    manifest_path: str,
    dataset_key: str,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Reconstruct (seq_tr, y_tr, seq_te, y_te) deterministically from a saved homology-clustered
    or clan-held-out split manifest JSON by matching exact sequence IDs/SHA-256 hashes.
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)

    id_tr_raw, seq_tr_raw, y_tr_raw, id_te_raw, seq_te_raw, y_te_raw = load_dataset(
        dataset_key, return_ids=True
    )
    pool_seqs = {}
    pool_labels = {}
    for sid, seq, lbl in zip(id_tr_raw + id_te_raw, seq_tr_raw + seq_te_raw, y_tr_raw + y_te_raw):
        pool_seqs[sid] = seq
        pool_labels[sid] = lbl

    # Also support loading val_data.csv if dataset has val split
    cfg = DATASET_PATHS[dataset_key]
    if cfg.get("val") and os.path.exists(cfg["val"]):
        id_v, seq_v, y_v = load_csv_sequences(cfg["val"], prefix=f"{dataset_key}_val")
        for sid, seq, lbl in zip(id_v, seq_v, y_v):
            pool_seqs[sid] = seq
            pool_labels[sid] = lbl

    tr_ids = m["train_ids"]
    te_ids = m["test_ids"]
    seq_tr = [pool_seqs[i] for i in tr_ids]
    y_tr = [pool_labels[i] for i in tr_ids]
    seq_te = [pool_seqs[i] for i in te_ids]
    y_te = [pool_labels[i] for i in te_ids]

    # Integrity verification if hashes present
    if "train_sha256" in m:
        assert all(compute_sha256(s) == h for s, h in zip(seq_tr, m["train_sha256"]))
    return seq_tr, y_tr, seq_te, y_te
