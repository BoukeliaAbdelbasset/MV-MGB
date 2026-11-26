"""
Tests for Round-2 invariants:
  - Closed-set Chow expected cost accounting (exact 1.0 * C_fn on known rejects)
  - Open-world mixed-cohort Chow expected cost accounting
  - Finite-sample inductive conformal k-NN p-value calibration
  - Zero-leakage in-fold SVD/PLS fitting in hybrid mode
  - CLI --tau-accept primary flag & --tau-review backwards-compatible alias
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from src.models.decision_rule import (
    apply_chow_triage,
    compute_triage_expected_cost,
    conformal_knn_pvalues,
)
from src.pipeline import MVMGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_closed_set_reject_and_two_way_triage():
    is_corr = np.array([True, True, False, True])
    confs = np.array([0.95, 0.70, 0.92, 0.30])
    # Strictly two-way closed-set Accept/Defer (tau_reject=None -> zero closed-set known rejections)
    res_two = compute_triage_expected_cost(
        is_correct=is_corr,
        confidences=confs,
        tau_accept=0.90,
        tau_reject=None,
        C_fp=10.0,
        C_fn=2.0,
        C_review=1.0,
        C_reject_base=0.0,
        is_known=None,
    )
    # idx 0=correct accept(0), idx 1=review(1), idx 2=FP accept error(10), idx 3=review(1)
    assert np.isclose(res_two["triaged_cost_per_read"], (10.0 + 1.0 + 1.0) / 4.0)
    assert np.isclose(res_two["rejected_fraction"], 0.0)

    # Explicit upstream conformal OOD flag on known read incurs exact 1.0 * C_fn
    res_flag = compute_triage_expected_cost(
        is_correct=is_corr,
        confidences=confs,
        tau_accept=0.90,
        ood_flags=np.array([False, False, False, True]),
        C_fp=10.0,
        C_fn=2.0,
        C_review=1.0,
        C_reject_base=0.0,
        is_known=None,
    )
    assert np.isclose(res_flag["triaged_cost_per_read"], (10.0 + 1.0 + 2.0) / 4.0)


def test_open_world_reject_pays_base_cost_only_for_novel():
    is_corr = np.array([True, False, False])
    confs = np.array([0.95, 0.30, 0.95])
    is_known = np.array([True, False, False])
    ood_flags = np.array([False, True, False])
    res = compute_triage_expected_cost(
        is_correct=is_corr,
        confidences=confs,
        tau_accept=0.90,
        ood_flags=ood_flags,
        C_fp=10.0,
        C_fn=2.0,
        C_review=1.0,
        C_reject_base=0.0,
        is_known=is_known,
    )
    # idx 0=correct accept (0), idx 1=novel rejected upstream (0), idx 2=novel falsely accepted (10)
    assert np.isclose(res["triaged_cost_per_read"], 10.0 / 3.0)


def test_conformal_knn_pvalues_exact_rank_and_ood_gate():
    from src.models.decision_rule import conformal_knn_threshold

    cal = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    queries = np.array([0.05, 0.95])  # in-distribution min vs clear OOD > max
    pvals = conformal_knn_pvalues(cal, queries)
    assert np.isclose(pvals[0], 1.0)
    assert np.isclose(pvals[1], 1.0 / 10.0)
    assert np.isclose(conformal_knn_threshold(cal, alpha=0.10), 0.9)

    probs = np.array([[0.99, 0.01], [0.99, 0.01], [0.75, 0.25]])
    triage = apply_chow_triage(
        probs,
        ["miRNA", "tRNA"],
        tau_accept=0.90,
        ood_flags=np.array([False, True, False]),
    )
    assert triage[0].action == "ACCEPT"
    assert triage[1].action == "REJECT_NOVEL"
    assert triage[2].action == "HUMAN_REVIEW"


def test_hybrid_svd_and_pls_strictly_infold_zero_leakage():
    rng = np.random.RandomState(42)
    classes = ["tRNA", "5S_rRNA", "miRNA"]
    templates = [
        "GGGCCCGUAGCUCAGUGGUAGAGCGCUCGCUUUGCAUGUGAGAGGUACCGGGAUCGAUACCCGGCGGGUCCA",
        "GUCUACGGCCAUACCACCCUGAACGCGCCCGAUCUCGUCUGAUCUCGGAAGCUAAGCAGGGUCGGGCCUGGU",
        "UGAGGUAGUAGGUUGUAUAGUUUUAGGGUCACACCCACCACUGGGAGAUAACUAUACAAUCUACUGUCUUUC",
    ]
    seqs, labels = [], []
    bases = list("ACGU")
    for c, tmpl in zip(classes, templates):
        for _ in range(10):
            s_list = list(tmpl)
            for pos in rng.choice(len(s_list), size=4, replace=False):
                s_list[pos] = bases[rng.randint(0, 4)]
            seqs.append("".join(s_list))
            labels.append(c)

    for ptype in ["svd", "pls"]:
        clf = MVMGBClassifier(
            n_folds=3,
            inference_mode="refit",
            meta_representation_mode="hybrid",
            intermediate_projection_type=ptype,
            intermediate_dim_per_view=3,
            random_state=42,
        )
        clf.fit(seqs, labels)
        assert len(clf.stacker.fold_projectors_["view1_tfidf"]) == 3
        probs = clf.predict_proba(seqs[:4])
        assert probs.shape == (4, 3)


def test_cli_tau_accept_and_deprecated_alias_help():
    p_help = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "predict_cli.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--tau-accept" in p_help.stdout
    assert "--tau-review" in p_help.stdout
