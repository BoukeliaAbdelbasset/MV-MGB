"""
Sequence canonicalization and cryptographic hashing utilities (128-bit MD5 and 256-bit SHA-256).
"""
from __future__ import annotations
import json
import os
import re
import hashlib
from typing import Sequence

_COMPLEMENT = {"A": "U", "U": "A", "G": "C", "C": "G", "N": "N"}


def canonicalize_rna(seq: str) -> str:
    """
    Standardize RNA sequences:
      1. Convert to uppercase
      2. Map Thymine (T) to Uracil (U)
      3. Map any non-canonical character outside {A, C, G, U} to 'N'
    """
    if not isinstance(seq, str):
        seq = str(seq)
    seq = seq.upper().replace("T", "U")
    seq = re.sub(r"[^ACGU]", "N", seq)
    return seq


def reverse_complement(seq: str) -> str:
    """Return reverse-complement of a canonicalized RNA sequence."""
    seq = canonicalize_rna(seq)
    return "".join(_COMPLEMENT.get(base, "N") for base in reversed(seq))


def compute_md5_128bit(seq: str, canonicalize: bool = True) -> str:
    """Compute standard 128-bit MD5 hexadecimal digest (32 hex characters)."""
    if canonicalize:
        seq = canonicalize_rna(seq)
    return hashlib.md5(seq.encode("utf-8")).hexdigest()


def compute_sha256(seq: str, canonicalize: bool = True) -> str:
    """Compute 256-bit SHA-256 hexadecimal digest (64 hex characters)."""
    if canonicalize:
        seq = canonicalize_rna(seq)
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def sequence_hash(seq: str, canonicalize: bool = True, algorithm: str = "sha256") -> str:
    """Compute deterministic cryptographic hash ('sha256' or 'md5_128bit') of a sequence."""
    algo = algorithm.lower()
    if algo in ("sha256", "sha-256"):
        return compute_sha256(seq, canonicalize=canonicalize)
    if algo in ("md5", "md5_128bit", "128bit_md5"):
        return compute_md5_128bit(seq, canonicalize=canonicalize)
    raise ValueError(f"Unsupported hash algorithm: {algorithm}")


def sequence_canonical_hash_pair(seq: str) -> tuple[str, str]:
    """Compute SHA-256 hashes for both forward and reverse-complement orientations."""
    fwd = canonicalize_rna(seq)
    rev = reverse_complement(fwd)
    return compute_sha256(fwd, canonicalize=False), compute_sha256(rev, canonicalize=False)


def compute_file_digests(filepath: str) -> dict[str, str]:
    """Compute both 128-bit MD5 and 256-bit SHA-256 digests of an input file."""
    h_md5 = hashlib.md5()
    h_sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h_md5.update(chunk)
            h_sha.update(chunk)
    return {
        "md5_128bit": h_md5.hexdigest(),
        "sha256_256bit": h_sha.hexdigest(),
    }


def verify_hash_disjointness(
    train_seqs: Sequence[str],
    test_seqs: Sequence[str],
) -> dict[str, object]:
    """Verify strict 128-bit MD5 and 256-bit SHA-256 hash disjointness between partitions."""
    tr_md5 = {compute_md5_128bit(s) for s in train_seqs}
    te_md5 = {compute_md5_128bit(s) for s in test_seqs}
    tr_sha = {compute_sha256(s) for s in train_seqs}
    te_sha = {compute_sha256(s) for s in test_seqs}

    overlap_md5 = sorted(tr_md5 & te_md5)
    overlap_sha = sorted(tr_sha & te_sha)
    return {
        "md5_bits": 128,
        "sha256_bits": 256,
        "n_train_unique_md5": len(tr_md5),
        "n_test_unique_md5": len(te_md5),
        "n_train_unique_sha256": len(tr_sha),
        "n_test_unique_sha256": len(te_sha),
        "n_overlap_md5_128bit": len(overlap_md5),
        "n_overlap_sha256": len(overlap_sha),
        "is_strictly_hash_disjoint": (len(overlap_md5) == 0 and len(overlap_sha) == 0),
    }


def export_split_manifest(
    out_path: str,
    dataset_name: str,
    split_protocol: str,
    train_ids: Sequence[str],
    train_seqs: Sequence[str],
    train_labels: Sequence[str],
    test_ids: Sequence[str],
    test_seqs: Sequence[str],
    test_labels: Sequence[str],
    val_ids: Sequence[str] | None = None,
    val_seqs: Sequence[str] | None = None,
    val_labels: Sequence[str] | None = None,
    source_files: dict[str, str] | None = None,
    extra_metadata: dict | None = None,
) -> dict:
    """
    Export deterministic split manifest JSON containing sequence IDs, 128-bit MD5,
    256-bit SHA-256 sequence hashes, source file digests, and disjointness status.
    """
    disjoint = verify_hash_disjointness(train_seqs, test_seqs)

    file_hashes = {}
    if source_files:
        for role, fp in source_files.items():
            if fp and os.path.exists(fp):
                file_hashes[role] = {
                    "path": fp,
                    **compute_file_digests(fp),
                }

    train_records = [
        {
            "id": str(sid),
            "label": str(lbl),
            "length": len(canonicalize_rna(seq)),
            "md5_128bit": compute_md5_128bit(seq),
            "sha256": compute_sha256(seq),
        }
        for sid, seq, lbl in zip(train_ids, train_seqs, train_labels)
    ]
    test_records = [
        {
            "id": str(sid),
            "label": str(lbl),
            "length": len(canonicalize_rna(seq)),
            "md5_128bit": compute_md5_128bit(seq),
            "sha256": compute_sha256(seq),
        }
        for sid, seq, lbl in zip(test_ids, test_seqs, test_labels)
    ]

    manifest = {
        "dataset": dataset_name,
        "split_protocol": split_protocol,
        "hash_specification": "128-bit MD5 (32-hex) and 256-bit SHA-256 (64-hex)",
        "source_file_digests": file_hashes,
        "counts": {
            "n_train": len(train_records),
            "n_test": len(test_records),
            "n_val": len(val_ids) if val_ids is not None else 0,
            "n_train_classes": len(set(train_labels)),
            "n_test_classes": len(set(test_labels)),
        },
        "disjointness_audit": disjoint,
        "train_ids": [r["id"] for r in train_records],
        "test_ids": [r["id"] for r in test_records],
        "train_entries": train_records,
        "test_entries": test_records,
    }
    if val_ids is not None and val_seqs is not None and val_labels is not None:
        manifest["val_ids"] = [str(sid) for sid in val_ids]
        manifest["val_entries"] = [
            {
                "id": str(sid),
                "label": str(lbl),
                "length": len(canonicalize_rna(seq)),
                "md5_128bit": compute_md5_128bit(seq),
                "sha256": compute_sha256(seq),
            }
            for sid, seq, lbl in zip(val_ids, val_seqs, val_labels)
        ]
    if extra_metadata:
        manifest["metadata"] = extra_metadata

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
