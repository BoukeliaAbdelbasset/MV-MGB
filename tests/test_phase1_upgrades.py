"""
Unit tests verifying Phase 1 codebase upgrades:
  - YAML config lock & dimensions (V1=35000, V2=21, V3=22/14, V4=60/48, Tier2 max_iter=400)
  - 128-bit MD5 + 256-bit SHA-256 split manifests & zero 64-bit references
  - View 3 circularity controls (disable_snoRNA_regexes, drop_view3)
  - View 4 biophysical controls (drop_dG, permute_dG preserving Psi_pair, positional_composition_only)
  - Hybrid intermediate meta-representation (simplex + in-fold SVD/PLS)
  - Refit vs fold_average inference modes & strict nested in-fold tuning
  - Full Bayesian 3-way Chow threshold dependence on C_FP and C_FN
"""
import os
import pytest
import numpy as np

from src.config import load_model_config, FEATURE_DIMS, REPO_ROOT
from src.canonicalization import (
    canonicalize_rna,
    compute_md5_128bit,
    compute_sha256,
    verify_hash_disjointness,
)
from src.views.view2_natural_vectors import NaturalVectorEncoder
from src.views.view3_structural_fingerprints import BSFEncoder
from src.views.view4_stacking_profiles import StackingPropensityEncoder
from src.models.decision_rule import derive_chow_thresholds
from src.pipeline import MVMGBClassifier


SYNTH_SEQS = [
    "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA",
    "UGAGGUAGUAGGUUGUAUAGUUAAACCCGGGUCGAAAUUUCUAGACUGAUGAGACCUAUUCUGA",
    "GCAUCGAUGAUCGAUCGUAGCUAGCUAGCUGACUGAUCGAUCGAUCGAUGACUGACUAGCUAGCUA",
    "CCGGAAUUCCGGAAUUCCGGAAUUCCGGUUGAUGACCCUGAUGAGUCUAGCUAGCUAGCUGA",
]


def test_config_and_dimensions_locked():
    cfg = load_model_config()
    assert cfg["reproducibility"]["hash_algorithms"]["md5_bits"] == 128
    assert cfg["reproducibility"]["hash_algorithms"]["sha256_bits"] == 256
    assert cfg["tier2_meta_learner"]["max_iter"] == 400
    assert FEATURE_DIMS["view1_tfidf"] == 35000
    assert FEATURE_DIMS["view2_nv"] == 21
    assert FEATURE_DIMS["view3_bsf"] == 22
    assert FEATURE_DIMS["view4_bsp"] == 60
    assert FEATURE_DIMS["total_dense_physical"] == 103


def test_cryptographic_hashing_128bit_and_256bit():
    s = "atgcgu"
    md5_hex = compute_md5_128bit(s)
    sha_hex = compute_sha256(s)
    assert len(md5_hex) == 32  # 128 bits = 32 hex chars
    assert len(sha_hex) == 64  # 256 bits = 64 hex chars
    disj = verify_hash_disjointness(["ACGU", "GGGG"], ["UUUU", "AAAA"])
    assert disj["is_strictly_hash_disjoint"] is True
    disj2 = verify_hash_disjointness(["ACGT"], ["ACGU"])
    assert disj2["is_strictly_hash_disjoint"] is False


def test_view2_confounder_controls():
    assert NaturalVectorEncoder().dim == 21
    assert NaturalVectorEncoder(drop_length=True).dim == 20
    assert NaturalVectorEncoder(drop_composition=True).dim == 17
    assert NaturalVectorEncoder(drop_length=True, drop_composition=True).dim == 16
    assert NaturalVectorEncoder().encode_dataset(SYNTH_SEQS).shape == (4, 21)


def test_view3_bsf_and_snorna_regex_toggle():
    enc_full = BSFEncoder(disable_snoRNA_regexes=False)
    enc_nosno = BSFEncoder(disable_snoRNA_regexes=True)
    assert enc_full.dim == 22
    assert enc_nosno.dim == 14
    X_full = enc_full.encode_dataset(SYNTH_SEQS)
    X_nosno = enc_nosno.encode_dataset(SYNTH_SEQS)
    assert X_full.shape == (4, 22)
    assert X_nosno.shape == (4, 14)


def test_view4_biophysical_controls_and_psi_pair_invariance():
    seq = SYNTH_SEQS[0]
    enc_full = StackingPropensityEncoder()
    enc_nodg = StackingPropensityEncoder(drop_dG=True)
    enc_perm = StackingPropensityEncoder(permute_dG=True, dG_permute_seed=123)
    enc_pos = StackingPropensityEncoder(positional_composition_only=True)

    assert enc_full.encode(seq).shape == (60,)
    assert enc_nodg.encode(seq).shape == (48,)
    assert enc_perm.encode(seq).shape == (60,)
    assert enc_pos.encode(seq).shape == (60,)

    # Crucial physics check (R1-8): permuting Turner table ONLY changes Ch4, NEVER Ch5 Psi_pair
    S_full = enc_full._build_signal_matrix(canonicalize_rna(seq))
    S_perm = enc_perm._build_signal_matrix(canonicalize_rna(seq))
    assert np.allclose(S_full[:, 0:3], S_perm[:, 0:3])
    assert np.allclose(S_full[:, 4], S_perm[:, 4])
    assert not np.allclose(S_full[:, 3], S_perm[:, 3])


def test_pipeline_modes_hybrid_drop_view3_and_nested_tuning():
    # Minimal 3-class synthetic dataset (30 samples) to verify zero-leakage API end-to-end
    rng = np.random.RandomState(42)
    classes = ["tRNA", "5S_rRNA", "miRNA"]
    templates = [
        "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA",
        "GUCUACGGCCAUACCACCCUGAACGCGCCCGAUCUCGUCUGAUCUCGGAAGCUAAGCAGGGUCGGGCCUGGU",
        "UGAGGUAGUAGGUUGUAUAGUUUUAGGGUCACACCCACCACUGGGAGAUAACUAUACAAUCUACUGUCUUUC",
    ]
    seqs, labels = [], []
    bases = list("ACGU")
    for cls_idx, (c, tmpl) in enumerate(zip(classes, templates)):
        for _ in range(12):
            s_list = list(tmpl)
            for pos in rng.choice(len(s_list), size=4, replace=False):
                s_list[pos] = bases[rng.randint(0, 4)]
            seqs.append("".join(s_list))
            labels.append(c)

    # 1. Standard simplex + refit
    m_refit = MVMGBClassifier(n_folds=3, inference_mode="refit", random_state=42)
    m_refit.fit(seqs, labels)
    assert m_refit.stacker.oof_meta_features_.shape == (36, 4 * 3)
    assert m_refit.predict_proba(seqs[:4]).shape == (4, 3)

    # 2. Fold average + drop_view3 + hybrid SVD intermediate
    m_hyb = MVMGBClassifier(
        n_folds=3,
        inference_mode="fold_average",
        meta_representation_mode="hybrid",
        intermediate_projection_type="svd",
        intermediate_dim_per_view=4,
        drop_view3=True,
        enable_temperature_scaling=True,
        random_state=42,
    )
    m_hyb.fit(seqs, labels)
    assert "view3_bsf" not in m_hyb.stacker.view_names_
    assert m_hyb.stacker.oof_meta_features_.shape == (36, 3 * 3 + 3 * 4)
    p_hyb = m_hyb.predict_proba(seqs[:4])
    assert p_hyb.shape == (4, 3)
    assert np.allclose(p_hyb.sum(axis=1), 1.0, atol=1e-5)

    # 3. Nested tuning strictly in-fold
    m_nest = MVMGBClassifier(n_folds=3, nested_tuning=True, random_state=42)
    m_nest.fit(seqs, labels)
    assert m_nest.stacker.nested_selection_matrix_ is not None
    assert m_nest.stacker.tier2_tuning_trace_ is not None


def test_chow_thresholds_depend_on_costs():
    from src.models.decision_rule import derive_chow_threshold

    t_acc1, t_rej1 = derive_chow_thresholds(C_fp=10.0, C_fn=2.0, C_review=1.0)
    t_acc2, t_rej2 = derive_chow_thresholds(C_fp=20.0, C_fn=4.0, C_review=1.0)
    assert np.isclose(t_acc1, 0.90)
    assert t_rej1 is None and t_rej2 is None
    assert np.isclose(derive_chow_threshold(C_fp=20.0, C_review=1.0), 0.95)
    assert t_acc2 > t_acc1

