"""Automated smoke & manifest-integrity tests for standalone MV-MGB repository."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def test_canonicalization_and_view_dimensions():
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from src.canonicalization import canonicalize_rna
    from src.views.view1_tfidf import make_tfidf_vectorizer
    from src.views.view2_natural_vectors import NaturalVectorEncoder
    from src.views.view3_structural_fingerprints import BSFEncoder
    from src.views.view4_stacking_profiles import StackingPropensityEncoder

    seqs = [
        "gggcggauagcucagucgguagagcauuagacuuuuaaucuagggguccuggguucgaaucccagucugccca",
        "GGAGCCUGAGAGGGCAGCAUGGGCUUGUGCUUGCUUCUGUUUCAUGCUUGAUUCAUGAUCUUGGCU",
        "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT",
    ]
    c_seqs = [canonicalize_rna(s) for s in seqs]
    assert all("T" not in s and s == s.upper() for s in c_seqs)

    vec = make_tfidf_vectorizer(max_features=128)
    v1 = vec.fit_transform(c_seqs)
    assert v1.shape[0] == 3 and v1.shape[1] <= 128

    v2 = NaturalVectorEncoder().encode_dataset(c_seqs)
    v3 = BSFEncoder().encode_dataset(c_seqs)
    v4 = StackingPropensityEncoder().encode_dataset(c_seqs)
    assert v2.shape == (3, 21), f"Expected (3, 21), got {v2.shape}"
    assert v3.shape == (3, 22), f"Expected (3, 22), got {v3.shape}"
    assert v4.shape == (3, 60), f"Expected (3, 60), got {v4.shape}"
    assert np.isfinite(v2).all() and np.isfinite(v3).all() and np.isfinite(v4).all()


def test_no_leaked_local_absolute_paths_in_repo_code():
    bad_markers = ["/home/abdelbasset", "/Users/", "/media/abdelbasset"]
    checked = 0
    for p in list((REPO_ROOT / "src").rglob("*.py")) + [REPO_ROOT / "README.md"]:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        checked += 1
        for bm in bad_markers:
            assert bm not in txt, f"Leaked absolute path '{bm}' found in {p}"
    assert checked > 0


def test_master_metrics_manifest_integrity():
    mp = RESULTS_DIR / "master_metrics_manifest.json"
    if not mp.exists():
        pytest.skip("master_metrics_manifest.json not yet generated")
    m = json.loads(mp.read_text())
    assert "headline_metrics" in m
    assert "dataset1" in m["headline_metrics"]
    assert 0.90 < m["headline_metrics"]["dataset1"]["mv_mgb_seed42_acc"] < 1.0
    assert 0.85 < m["headline_metrics"]["dataset1"]["edlib_cluster70_acc"] < 1.0
    assert 0.85 < m["headline_metrics"]["dataset1"]["grouped_cv_5fold_refit_acc"] < 1.0
    assert "energy_rapl" in m
    assert m["energy_rapl"]["unconstrained_10k"]["total_energy_kwh_per_100k_seqs"] == pytest.approx(0.001266, abs=1e-6)
    assert m["energy_rapl"]["unconstrained_10k"]["mean_package_power_watts"] == pytest.approx(64.39, abs=0.05)


def test_calibration_temperature_scaling_deterministic():
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from src.models.calibration import apply_temperature_scaling, probs_to_logits

    rng = np.random.RandomState(42)
    raw = rng.dirichlet(np.ones(5), size=20)
    logits = probs_to_logits(raw)
    p1 = apply_temperature_scaling(logits, temperature=1.8)
    p2 = apply_temperature_scaling(logits, temperature=1.8)
    assert np.allclose(p1, p2)
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-6)

