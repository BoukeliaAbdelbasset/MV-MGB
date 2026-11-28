"""
KNOSYS-D-26-26414 — Mandatory Forensic Invariant Gate (Checkpoint 1 & 2)
Run either:
  pytest tests/audit_invariants.py -v
or standalone:
  python tests/audit_invariants.py --master artifacts/results_master.json
Fails with non-zero exit code on ANY numerical, physical, statistical, or cross-artifact bug.
"""
import argparse
import json
import sys
from pathlib import Path

try:
    import pytest
except ImportError:
    pytest = None

MASTER_PATH = Path("artifacts/results_master.json")


def load_master(path: Path = MASTER_PATH) -> dict:
    assert path.exists(), f"Missing canonical SSOT file: {path}"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# 1. METADATA, HASHING & DIMENSION CONSISTENCY
# ==============================================================================
def check_metadata_and_dimensions(M: dict):
    meta = M["metadata"]
    assert meta["md5_bits"] == 128, "MD5 is strictly 128-bit (not 64-bit)."
    assert meta["sha256_bits"] == 256
    dims = meta["feature_dimensions"]
    assert dims["view1_tfidf"] == 35000
    assert dims["view2_nv"] == 21, "Natural Vectors must be 21D everywhere (not 16D)."
    assert dims["view3_bsf"] == 22, f"BSF must be 22D (got {dims['view3_bsf']})."
    assert dims["view4_bsp"] == 60
    expected_phys = dims["view2_nv"] + dims["view3_bsf"] + dims["view4_bsp"]
    assert dims["total_physical"] == expected_phys, (
        f"total_physical ({dims['total_physical']}) != V2+V3+V4 ({expected_phys})"
    )
    assert meta["tier2_histgbdt_trees"] == M["hyperparameters"]["mv_mgb"]["tier2_n_trees"], (
        "Tier-2 tree count mismatch between main tables and Table S7."
    )
    n_seeds = meta["n_random_seeds"]
    assert n_seeds >= 5
    for name, b in M["dataset1"]["reproduced_baselines"].items():
        if b.get("stochastic", False):
            assert b["n_seeds"] == n_seeds, (
                f"Seed asymmetry: {name} uses {b['n_seeds']} seeds vs MV-MGB {n_seeds}."
            )


# ==============================================================================
# 2. HOMOLOGY IDENTITY BINS & DATA PROVENANCE CONSERVATION
# ==============================================================================
def check_homology_bins_and_identity_distributions(M: dict):
    d1_n_test = M["datasets"]["dataset1"]["n_test"]
    assert d1_n_test == 2253

    bins = M["dataset1"]["homology_bins"]
    total_n = sum(b["n"] for b in bins)
    assert total_n == d1_n_test, f"Homology bin counts sum to {total_n}, expected {d1_n_test}."

    # Catch placeholder constant MCC (e.g., 0.9500 repeated in every bin)
    valid_mccs = [b["mcc"] for b in bins if b["mcc"] is not None]
    assert len(set(round(x, 6) for x in valid_mccs)) > 1, (
        f"Placeholder constant MCC detected across homology bins: {valid_mccs}"
    )
    for b in bins:
        if b["n"] <= 1 or b.get("n_classes_present", 2) < 2:
            assert b["mcc"] is None, f"MCC is undefined for bin {b['label']} with n={b['n']}."

    # Catch identical Accuracy == Macro-F1 copy bug across multi-sample bins
    multi_bins = [b for b in bins if b["n"] >= 50]
    identical_count = sum(1 for b in multi_bins if abs(b["accuracy"] - b["macro_f1"]) < 1e-6)
    assert identical_count < len(multi_bins), (
        "Accuracy and Macro-F1 are identical across all multi-sample bins."
    )

    # Table S1 must audit 100% of test set for every dataset & reject flat 30% quantiles
    for ds_key, ds_info in M["datasets"].items():
        if ds_key not in M["identity_audit"]:
            raise AssertionError(f"Missing identity_audit entry for {ds_key}.")
        id_stats = M["identity_audit"][ds_key]
        assert id_stats["n_test_evaluated"] == ds_info["n_test"], (
            f"Table S1 evaluated {id_stats['n_test_evaluated']} != {ds_info['n_test']} for {ds_key}."
        )
        assert not (
            id_stats["min"] == id_stats["p25"] == id_stats["median"] == id_stats["p75"]
        ), f"Degenerate flat identity quantiles in {ds_key}: {id_stats}"


# ==============================================================================
# 3. CONFUSION MATRIX <-> PER-CLASS F1 <-> CLASS-WIN COUNT CONSISTENCY
# ==============================================================================
def check_confusion_matrix_and_per_class_f1(M: dict):
    cm = M["dataset1"]["confusion_matrix"]
    classes = M["dataset1"]["classes"]
    n_classes = len(classes)
    assert len(cm) == n_classes and all(len(r) == n_classes for r in cm)
    total = sum(sum(r) for r in cm)
    assert total == M["datasets"]["dataset1"]["n_test"]

    computed_acc = sum(cm[i][i] for i in range(n_classes)) / total
    assert abs(computed_acc - M["dataset1"]["mv_mgb"]["accuracy"]) < 5e-4, (
        f"CM accuracy {computed_acc:.4f} != headline {M['dataset1']['mv_mgb']['accuracy']:.4f}"
    )

    f1_from_cm = {}
    for i, c in enumerate(classes):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n_classes)) - tp
        fn = sum(cm[i][k] for k in range(n_classes)) - tp
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1_from_cm[c] = f1
        reported = M["dataset1"]["per_class_f1"]["mv_mgb"][c]
        assert abs(f1 - reported) < 5e-4, (
            f"Per-class F1 mismatch for {c}: CM gives {f1:.4f}, Table 5 gives {reported:.4f}"
        )

    macro_f1 = sum(f1_from_cm.values()) / n_classes
    assert abs(macro_f1 - M["dataset1"]["mv_mgb"]["macro_f1"]) < 5e-4

    # Verify honest class-win & tie count against reproduced baselines in Table 5
    baselines = M["dataset1"]["per_class_f1"]["baselines"]
    strict_wins = 0
    ties = 0
    for c in classes:
        best_base = max(b_dict[c] for b_dict in baselines.values())
        mv_val = M["dataset1"]["per_class_f1"]["mv_mgb"][c]
        if mv_val > best_base + 1e-6:
            strict_wins += 1
        elif mv_val >= best_base - 1e-6:
            ties += 1
    wins = strict_wins + ties
    assert M["dataset1"]["class_wins_count"] == wins, (
        f"Claimed {M['dataset1']['class_wins_count']} class wins, actual is {wins}/{n_classes}."
    )
    if "class_strict_wins_count" in M["dataset1"]:
        assert M["dataset1"]["class_strict_wins_count"] == strict_wins
        assert M["dataset1"]["class_ties_count"] == ties


# ==============================================================================
# 4. OPEN-SET ROC & OPERATING-POINT MATHEMATICAL BOUNDS
# ==============================================================================
def check_open_set_roc_mathematics(M: dict):
    oset = M["rfam177_open_set"]
    assert oset["positive_class"] == "novel_unseen_family"
    assert oset["n_known_evaluated"] == M["datasets"]["rfam177_closed"]["n_test"]
    assert oset["n_novel_evaluated"] == M["datasets"]["rfam177_open"]["n_novel"]

    for det_name, det in oset["detectors"].items():
        auroc = det["auroc"]
        tpr = det["operating_point"]["tpr_novel_rejection"]
        fpr = det["operating_point"]["fpr_known_false_reject"]
        known_ret = det["operating_point"]["known_retention"]
        novel_rej = det["operating_point"]["novel_rejection"]

        assert abs(novel_rej - tpr) < 1e-4, (
            f"{det_name}: novel_rejection ({novel_rej}) != TPR ({tpr})"
        )
        assert abs(known_ret - (1.0 - fpr)) < 1e-4, (
            f"{det_name}: known_retention ({known_ret}) != 1 - FPR ({1.0 - fpr})"
        )
        lower_bound = tpr * (1.0 - fpr)
        upper_bound = 1.0 - (1.0 - tpr) * fpr
        assert lower_bound - 1e-4 <= auroc <= upper_bound + 1e-4, (
            f"{det_name}: AUROC={auroc:.4f} violates exact ROC bounds "
            f"[{lower_bound:.4f}, {upper_bound:.4f}] for (FPR={fpr}, TPR={tpr})."
        )


# ==============================================================================
# 5. END-TO-END LATENCY ADDITIVITY & HARDWARE POWER/ENERGY PHYSICS
# ==============================================================================
def check_latency_additivity_and_energy_physics(M: dict):
    lat = M["hardware_profiling"]["mv_mgb_single_read_ms"]
    stages = lat["stages"]
    total_ms = lat["total_ms"]
    for stage_name, val in stages.items():
        assert 0 < val < total_ms, f"Stage {stage_name}={val}ms invalid vs total={total_ms}ms."
    assert abs(sum(stages.values()) - total_ms) <= 0.05, (
        f"Stage sum {sum(stages.values()):.3f}ms != total {total_ms:.3f}ms."
    )

    for model_name, row in M["hardware_profiling"]["models"].items():
        assert row["end_to_end_from_fasta"] is True, (
            f"{model_name} latency excludes feature extraction (not like-for-like)."
        )

    pwr = M["hardware_profiling"]["energy_per_100k_seqs"]["mv_mgb"]
    throughput = pwr["measured_throughput_seq_per_s"]
    assert throughput > 0
    if pwr.get("sensor") == "intel_rapl_blocked_permission_denied":
        assert pwr.get("avg_package_power_watts") is None
        assert pwr.get("energy_kwh_per_100k") is None
        assert pwr.get("energy_uJ_per_seq") is None
    else:
        avg_watts = pwr["avg_package_power_watts"]
        kwh_100k = pwr["energy_kwh_per_100k"]
        uj_per_seq = pwr["energy_uJ_per_seq"]
        assert 0 < avg_watts <= 253.0, f"CPU power {avg_watts}W exceeds i7-14700K 253W TDP."
        elapsed_sec = 100_000.0 / throughput
        expected_kwh = (avg_watts * elapsed_sec) / 3_600_000.0
        rel_err = abs(kwh_100k - expected_kwh) / expected_kwh
        assert rel_err < 0.03, (
            f"Energy/throughput physics mismatch: {avg_watts}W at {throughput} seq/s -> "
            f"{expected_kwh:.6f} kWh, but reported {kwh_100k:.6f} kWh."
        )
        expected_uj = (kwh_100k * 3.6e12) / 100_000.0
        assert abs(uj_per_seq - expected_uj) / expected_uj < 0.03, (
            f"uJ/seq mismatch: expected {expected_uj:.2f}, reported {uj_per_seq:.2f}."
        )
        assert pwr["sensor"] == "intel_rapl"


# ==============================================================================
# 6. CALIBRATION, BRIER SCALE & BAYES COST-TRIAGE CONSISTENCY
# ==============================================================================
def check_calibration_and_cost_triage(M: dict):
    calib = M["dataset1"]["calibration"]
    assert calib["temperature_fit_split"] == "oof_validation_only"
    reductions = set(v["brier_reduction"] for v in calib["models"].values())
    assert len(reductions) == 1, (
        f"Mixed Brier score scales across models: {reductions} (13x scale mismatch!)."
    )

    cost = M["cost_triage"]
    c_fp = cost["reference_costs"]["C_FP"]
    c_rev = cost["reference_costs"]["C_review"]
    assert 0 < c_rev <= c_fp, "Boundary constraint C_review <= C_FP violated."
    expected_tau = 1.0 - (c_rev / c_fp)
    assert abs(cost["reference_tau_star"] - expected_tau) < 1e-4, (
        f"Chow Accept Eq. mismatch: 1 - {c_rev}/{c_fp} = {expected_tau:.4f}, "
        f"but reported tau* = {cost['reference_tau_star']}."
    )

    grid = cost["sensitivity_grid"]
    assert len(grid) >= 8
    triaged_costs = set(round(r["triaged_cost_per_read"], 6) for r in grid)
    assert len(triaged_costs) > 1, (
        "Table S5 sensitivity grid has identical triaged_cost_per_read across all rows (placeholder bug)."
    )
    ow_grid = cost.get("open_world_cost_grid_rfam177_p70", [])
    assert len(ow_grid) >= 8, f"Expected >= 8 open-world triage rows, got {len(ow_grid)}"
    assert len(set(round(r["triaged_cost_per_read"], 6) for r in ow_grid)) > 1
    fc = M["dataset1"]["xai_and_motifs"]["faithfulness_curves"]
    assert fc["au_del_treeshap_inmanifold"] < fc["au_del_random_inmanifold"], (
        "In-manifold AU-DEL failed to beat random baseline."
    )
    assert fc["au_ins_treeshap_inmanifold"] > fc["au_ins_random_inmanifold"], (
        "In-manifold AU-INS failed to beat random baseline."
    )


# ==============================================================================
# 7. STATISTICAL TESTS, RFAM 41 MACRO-F1 & HONEST VIEW-4 CHECK
# ==============================================================================
def check_stats_rfam41_and_view4_honesty(M: dict):
    for panel_name, rows in M["mcnemar_tests"].items():
        for r in rows:
            assert 0.0 <= r["exact_p"] <= 1.0
            assert 0.0 <= r["holm_p"] <= 1.0
            assert r["holm_p"] >= r["exact_p"] - 1e-300, (
                f"Holm p ({r['holm_p']}) < exact p ({r['exact_p']}) in {panel_name}/{r['baseline']}."
            )
            if "cluster_holm_p" in r and "cluster_sign_perm_p" in r:
                assert r["cluster_holm_p"] >= r["cluster_sign_perm_p"] - 1e-300, (
                    f"Cluster Holm p ({r['cluster_holm_p']}) < cluster perm p ({r['cluster_sign_perm_p']})."
                )

    rfam41_f1s = M["rfam41"]["per_family_f1"]
    assert len(rfam41_f1s) == 41, f"Expected 41 family F1 scores, got {len(rfam41_f1s)}."
    calc_macro = sum(rfam41_f1s.values()) / 41.0
    assert abs(calc_macro - M["rfam41"]["macro_f1"]) < 5e-4, (
        f"Rfam 41 arithmetic macro-F1 ({calc_macro:.4f}) != reported ({M['rfam41']['macro_f1']:.4f})."
    )

    v4 = M["dataset1"]["view4_controls"]
    if v4["claims_turner_improves_tier1"]:
        assert v4["full_turner_tier1_acc"] > v4["no_dG_tier1_acc"], (
            "Claimed Turner dG improves Tier-1, but removing dG scored higher!"
        )
        assert v4["full_turner_tier1_acc"] > v4["permuted_dG_tier1_acc"], (
            "Claimed Turner dG improves Tier-1, but permuting dG scored higher!"
        )


def check_postreview_forensic_wrapper(M: dict):
    from pathlib import Path
    import sys
    _repo = str(Path(__file__).resolve().parents[1])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)
    from tests.postreview_invariants import check_postreview_forensic_invariants
    check_postreview_forensic_invariants(M)


ALL_CHECKS = [
    check_metadata_and_dimensions,
    check_homology_bins_and_identity_distributions,
    check_confusion_matrix_and_per_class_f1,
    check_open_set_roc_mathematics,
    check_latency_additivity_and_energy_physics,
    check_calibration_and_cost_triage,
    check_stats_rfam41_and_view4_honesty,
    check_postreview_forensic_wrapper,
]

# Pytest wrappers
if pytest is not None:
    @pytest.fixture(scope="module")
    def M():
        return load_master(MASTER_PATH)

    def test_1_metadata(M): check_metadata_and_dimensions(M)
    def test_2_homology(M): check_homology_bins_and_identity_distributions(M)
    def test_3_cm_f1(M): check_confusion_matrix_and_per_class_f1(M)
    def test_4_openset(M): check_open_set_roc_mathematics(M)
    def test_5_hardware(M): check_latency_additivity_and_energy_physics(M)
    def test_6_calib_cost(M): check_calibration_and_cost_triage(M)
    def test_7_stats_v4(M): check_stats_rfam41_and_view4_honesty(M)
    def test_8_postreview(M): check_postreview_forensic_wrapper(M)


def run_all(path: Path) -> int:
    M = load_master(path)
    failed = 0
    for fn in ALL_CHECKS:
        try:
            fn(M)
            print(f"[PASS] {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {e}")
    print(f"\nSummary: {len(ALL_CHECKS) - failed}/{len(ALL_CHECKS)} invariant checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", type=Path, default=MASTER_PATH)
    args = parser.parse_args()
    sys.exit(run_all(args.master))
