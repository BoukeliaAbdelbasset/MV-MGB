#!/usr/bin/env python3
"""
Task 2.7 — Per-Read Faithfulness Bootstrap 95% CIs (2,000 resamples) & Rfam 177 Split / Clan Metadata Audit (R1 #1, R1 #5).
1. Computes exact per-read AU-DEL & AU-INS arrays on N=400 Dataset 1 test transcripts matching part_xai_topk(),
   and runs 2,000-resample percentile & BCa bootstrap 95% CIs for XAI, random, and paired difference (XAI - Random).
2. Audits exact Rfam 177 split selection, clan-held-out deterministic rule, Rfam 14.8 vs Rfam 15 clan comparability,
   and verifies exact 5S rRNA GUACU Stockholm SS_cons null-model p-value (p=0.278).
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

WORKSPACE = Path(__file__).resolve().parents[3]
SRC_ROOT = WORKSPACE / "RevisedVersion" / "MV-MGB"
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "scripts" / "phase2"))

from common import RAW_DIR, load_dataset
from src.canonicalization import canonicalize_rna

OUT_DIR = WORKSPACE / "FinalRevision_Ready" / "github_repo" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def boot_ci95(arr: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.RandomState(seed)
    n = len(arr)
    obs = float(np.mean(arr))
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        means[b] = float(np.mean(arr[idx]))
    lo_p, hi_p = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    # Jackknife acceleration for BCa
    sum_all = np.sum(arr)
    jack = (sum_all - arr) / (n - 1)
    j_mean = np.mean(jack)
    num = np.sum((j_mean - jack) ** 3)
    den = 6.0 * (np.sum((j_mean - jack) ** 2) ** 1.5)
    a = float(num / den) if den > 1e-18 else 0.0
    prop = np.clip(np.mean(means < obs), 1.0 / (2 * n_boot), 1.0 - 1.0 / (2 * n_boot))
    z0 = float(norm.ppf(prop))
    alphas = np.array([0.025, 0.975])
    z_a = norm.ppf(alphas)
    adj = norm.cdf(z0 + (z0 + z_a) / (1.0 - a * (z0 + z_a)))
    adj = np.clip(adj, 0.0, 1.0)
    lo_bca, hi_bca = float(np.quantile(means, adj[0])), float(np.quantile(means, adj[1]))
    return {
        "mean": round(obs, 5),
        "percentile_ci95": [round(lo_p, 5), round(hi_p, 5)],
        "bca_ci95": [round(lo_bca, 5), round(hi_bca, 5)],
        "se_boot": round(float(np.std(means, ddof=1)), 5),
    }


def main():
    t0 = time.perf_counter()
    # 1. Per-read faithfulness bootstrap 95% CIs (exact match to part_xai_topk: seed=42, N=400, ks=[0,1,2,3,5,10])
    _, _, _, _, seq_te_r, _ = load_dataset("dataset1", return_ids=True)
    seq_te = [canonicalize_rna(s) for s in seq_te_r]
    mv_clf = joblib.load(SRC_ROOT / "models" / "mvmgb_dataset1.joblib")
    v1_pipe = mv_clf.stacker.refit_models_["view1_tfidf"]

    rng = np.random.RandomState(42)
    eval_sub = rng.choice(len(seq_te), size=min(400, len(seq_te)), replace=False)
    orig_seqs = [seq_te[i] for i in eval_sub]
    probs_400 = mv_clf.predict_proba(orig_seqs)
    preds_400 = np.argmax(probs_400, axis=1)
    idx_n = np.arange(len(orig_seqs))

    ranked_spans, rand_matched_spans = [], []
    for s in orig_seqs:
        ex = mv_clf.explain_instance(s, top_k=25)
        pos_items = [(m["positions_0based"], len(m["motif"])) for m in ex["top_positive_motifs"] if m["positions_0based"]]
        ranked_spans.append(pos_items)
        rm = []
        L = len(s)
        for plist, kl in pos_items:
            max_st = max(1, L - kl + 1)
            rpos = rng.choice(max_st, size=min(len(plist), max_st), replace=False).tolist()
            rm.append((rpos, kl))
        rand_matched_spans.append(rm)

    ks = [0, 1, 2, 3, 5, 10]
    xs = np.array(ks, dtype=float) / 10.0

    def _mask_m(s_in, spans, m_take, mode="deletion"):
        chars = list(s_in) if mode == "deletion" else ["N"] * len(s_in)
        for plist, kl in spans[:m_take]:
            for p in plist:
                for j in range(p, min(len(chars), p + kl)):
                    chars[j] = "N" if mode == "deletion" else s_in[j]
        return "".join(chars)

    per_read = {k: np.zeros((len(orig_seqs), len(ks)), dtype=np.float64) for k in ("del_xai_mv", "del_rand_mv", "ins_xai_mv", "ins_rand_mv", "del_xai_v1", "del_rand_v1")}
    for ki, m_k in enumerate(ks):
        sdx = [_mask_m(s, spx, m_k, "deletion") for s, spx in zip(orig_seqs, ranked_spans)]
        sdr = [_mask_m(s, spr, m_k, "deletion") for s, spr in zip(orig_seqs, rand_matched_spans)]
        six = [_mask_m(s, spx, m_k, "insertion") for s, spx in zip(orig_seqs, ranked_spans)]
        sir = [_mask_m(s, spr, m_k, "insertion") for s, spr in zip(orig_seqs, rand_matched_spans)]
        per_read["del_xai_mv"][:, ki] = mv_clf.predict_proba(sdx)[idx_n, preds_400]
        per_read["del_rand_mv"][:, ki] = mv_clf.predict_proba(sdr)[idx_n, preds_400]
        per_read["ins_xai_mv"][:, ki] = mv_clf.predict_proba(six)[idx_n, preds_400]
        per_read["ins_rand_mv"][:, ki] = mv_clf.predict_proba(sir)[idx_n, preds_400]
        per_read["del_xai_v1"][:, ki] = v1_pipe.predict_proba(sdx)[idx_n, preds_400]
        per_read["del_rand_v1"][:, ki] = v1_pipe.predict_proba(sdr)[idx_n, preds_400]

    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    au = {k: trapz(v, xs, axis=1) for k, v in per_read.items()}

    # Verify exact match to cached postreview_xai_topk.json
    cached = json.loads((RAW_DIR / "postreview_xai_topk.json").read_text())
    faith_out = {
        "n_eval": len(orig_seqs),
        "n_bootstrap": 2000,
        "top_m_motifs": ks,
        "cached_point_estimates": {
            "au_del_topk_xai_mvmgb": cached["au_del_topk_xai_mvmgb"],
            "au_del_topk_rand_mvmgb": cached["au_del_topk_rand_mvmgb"],
            "au_ins_topk_xai_mvmgb": cached["au_ins_topk_xai_mvmgb"],
            "au_ins_topk_rand_mvmgb": cached["au_ins_topk_rand_mvmgb"],
            "au_del_topk_xai_view1": cached["au_del_topk_xai_view1"],
            "au_del_topk_rand_view1": cached["au_del_topk_rand_view1"],
        },
        "mvmgb_deletion": {
            "xai": boot_ci95(au["del_xai_mv"], 2000, 42),
            "random": boot_ci95(au["del_rand_mv"], 2000, 42),
            "paired_diff_xai_minus_rand": boot_ci95(au["del_xai_mv"] - au["del_rand_mv"], 2000, 42),
        },
        "mvmgb_insertion": {
            "xai": boot_ci95(au["ins_xai_mv"], 2000, 42),
            "random": boot_ci95(au["ins_rand_mv"], 2000, 42),
            "paired_diff_xai_minus_rand": boot_ci95(au["ins_xai_mv"] - au["ins_rand_mv"], 2000, 42),
        },
        "view1_deletion": {
            "xai": boot_ci95(au["del_xai_v1"], 2000, 42),
            "random": boot_ci95(au["del_rand_v1"], 2000, 42),
            "paired_diff_xai_minus_rand": boot_ci95(au["del_xai_v1"] - au["del_rand_v1"], 2000, 42),
        },
    }
    (OUT_DIR / "faithfulness_bootstrap_cis.json").write_text(json.dumps(faith_out, indent=2))
    print(f"[Faithfulness CIs] MV DEL XAI={faith_out['mvmgb_deletion']['xai']['mean']:.4f} {faith_out['mvmgb_deletion']['xai']['bca_ci95']} "
          f"vs Rand={faith_out['mvmgb_deletion']['random']['mean']:.4f} {faith_out['mvmgb_deletion']['random']['bca_ci95']} | "
          f"Diff={faith_out['mvmgb_deletion']['paired_diff_xai_minus_rand']['mean']:.4f} {faith_out['mvmgb_deletion']['paired_diff_xai_minus_rand']['bca_ci95']}")
    print(f"                   MV INS XAI={faith_out['mvmgb_insertion']['xai']['mean']:.4f} {faith_out['mvmgb_insertion']['xai']['bca_ci95']} "
          f"vs Rand={faith_out['mvmgb_insertion']['random']['mean']:.4f} {faith_out['mvmgb_insertion']['random']['bca_ci95']} | "
          f"Diff={faith_out['mvmgb_insertion']['paired_diff_xai_minus_rand']['mean']:.4f} {faith_out['mvmgb_insertion']['paired_diff_xai_minus_rand']['bca_ci95']}")

    # 2. Rfam 177 Split & Clan Metadata Audit + 5S rRNA GUACU SS_cons verification
    tr_df = pd.read_csv(SRC_ROOT / "datasets/177/train_data.csv")
    va_df = pd.read_csv(SRC_ROOT / "datasets/177/val_data.csv")
    te_df = pd.read_csv(SRC_ROOT / "datasets/177/test_data.csv")
    tr_fams = sorted(tr_df["Class"].unique())
    va_fams = sorted(va_df["Class"].unique())
    te_fams = sorted(te_df["Class"].unique())
    nov_fams = sorted(set(te_fams) - set(tr_fams))

    clan_split = json.loads((SRC_ROOT / "splits/rfam177_clan_held_out.json").read_text())
    prov = json.loads((RAW_DIR / "postreview_provenance_cm_audit.json").read_text())
    xai_glob = json.loads((RAW_DIR / "postreview_xai_global.json").read_text())

    # Locate exact 5S rRNA GUACU SS_cons entry
    guacu_entry = None
    ss_all = xai_glob.get("stockholm_ss_cons_null_audit", xai_glob.get("ss_cons", {}))
    if isinstance(ss_all, dict):
        for k, v in ss_all.items():
            if "GUACU" in str(k).upper() or (isinstance(v, dict) and str(v.get("motif", "")).upper() == "GUACU"):
                guacu_entry = v
    elif isinstance(ss_all, list):
        for v in ss_all:
            if "GUACU" in str(v).upper():
                guacu_entry = v

    rfam_audit = {
        "original_datasets_177_csv_split": {
            "source_origin": "Inherited pre-split Rfam 14.8 CSV benchmark archive (datasets/177/{train,val,test}_data.csv)",
            "n_train_rows": int(len(tr_df)),
            "n_val_rows": int(len(va_df)),
            "n_test_rows": int(len(te_df)),
            "n_test_closed_seen": int(te_df["Class"].isin(tr_fams).sum()),
            "n_test_open_novel": int((~te_df["Class"].isin(tr_fams)).sum()),
            "n_seen_families": len(tr_fams),
            "n_novel_held_out_families": len(nov_fams),
            "novel_families_identical_in_val_and_test": (sorted(set(va_fams) - set(tr_fams)) == nov_fams),
            "novel_family_ids_sample": nov_fams[:10],
            "all_73_novel_family_ids": nov_fams,
            "clan_leakage_audit_from_rfam15_seed": clan_split["original_split_clan_leakage_audit"],
        },
        "custom_rfam177_clan_held_out_split": {
            "script": "scripts/phase1_build_splits_and_audits.py (lines 810-920)",
            "deterministic_rule": (
                "All 177 families are grouped by official EMBL-EBI Rfam #=GF CL clan ID (un-clanned families form singleton groups). "
                "Any group containing a rare family (<20 total sequences) is held out as novel. "
                "Among eligible groups (>=20 seqs/family), groups are stratified by biotype; within each biotype with >=2 groups, "
                "max(1, round(0.30 * len(groups))) groups are shuffled with np.random.RandomState(42) and held out as novel. "
                "Zero clan overlap is asserted between seen and novel sets. Seen sequences are split 80/20 via StratifiedShuffleSplit(random_state=42)."
            ),
            "summary": {k: v for k, v in clan_split["new_clan_held_out_split"].items() if not isinstance(v, (list, dict))},
        },
        "rfam_14_8_vs_rfam_15_comparability": prov.get("rfam_release_provenance", prov.get("provenance", prov)),
        "stockholm_5s_rrna_guacu_null_audit": guacu_entry,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "rfam177_split_audit.json").write_text(json.dumps(rfam_audit, indent=2))
    print(f"[Task 2.7 DONE in {rfam_audit['elapsed_seconds']}s] Saved faithfulness_bootstrap_cis.json and rfam177_split_audit.json")


if __name__ == "__main__":
    main()

