"""
Test zero sequence contamination between train and test partitions
using both 128-bit MD5 and 256-bit SHA-256 cryptographic hashes.
"""
from src.data_loader import load_dataset
from src.canonicalization import verify_hash_disjointness


def test_zero_dataset1_train_test_overlap():
    seq_tr, _, seq_te, _ = load_dataset("dataset1")
    audit = verify_hash_disjointness(seq_tr, seq_te)
    assert audit["md5_bits"] == 128
    assert audit["sha256_bits"] == 256
    assert audit["is_strictly_hash_disjoint"], (
        f"Found MD5={audit['n_overlap_md5_128bit']} / SHA256={audit['n_overlap_sha256']} overlap!"
    )
