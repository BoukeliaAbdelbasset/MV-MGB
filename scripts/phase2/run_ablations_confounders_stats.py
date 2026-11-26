#!/usr/bin/env python3
"""
Phase 2 Step 3: Ablations, View 4 Biophysical Controls, Confounder/Corruption Audits, Homology Bins & Stats.
Saves all outputs cleanly under artifacts/raw/:
  - d1_homology_bins.json
  - d1_architecture_ablations.json (unreduced 35,103D LightGBM, random-subset stacking, hybrid SVD/PLS, view ablations)
  - d1_view4_biophysical_controls.json (60D full, 48D no_dG, 10-seed permuted_dG, 60D pos_comp + ViennaRNA MFE/P_pair corr)
  - d1_confounders_and_corruptions.json (length-only, length-matched, no-len/no-comp, no-snoRNA, drop-V3, dinuc shuffle, stress curves)
  - d1_statistical_tests.json (exact McNemar + Holm-Bonferroni, paired bootstrap, cluster-aware block bootstrap & ablations)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import RNA
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import (  # noqa: E402
    RAW_DIR,
    aggregate_seed_metrics,
    compute_classification_metrics,
    encode_dense_views_cached,
    ensure_dirs,
    load_split_by_name,
)
from src.canonicalization import canonicalize_rna  # noqa: E402
from src.config import BENCHMARK_SEEDS, load_model_config  # noqa: E402
from src.models.stacking import MultiViewStacking, make_tier1_estimators  # noqa: E402
from src.views import BSFEncoder, NaturalVectorEncoder, StackingPropensityEncoder  # noqa: E402
from src.views.view1_tfidf import make_tfidf_vectorizer  # noqa: E402


def dinucleotide_shuffle(seq: str, seed: int) -> str:
    """Altschul-Erickson Eulerian dinucleotide-preserving shuffle via hierarchical edge walk."""
    rng = np.random.RandomState(seed)
    s = canonicalize_rna(seq)
    n = len(s)
    if n <= 2:
        return s
    # Exact Altschul-Erickson algorithm
    adj: dict[str, list[str]] = defaultdict(list)
    for a, b in zip(s[:-1], s[1:]):
        adj[a].append(b)
    last_char = s[-1]
    nodes = sorted(adj.keys())
    # Construct random spanning tree into last_char
    for attempt in range(50):
        edges_copy = {k: list(v) for k, v in adj.items()}
        tree_edge = {}
        ok = True
        for node in nodes:
            if node == last_char:
                continue
            cand = [nxt for nxt in set(edges_copy[node]) if nxt != node]
            if not cand:
                ok = False
                break
            tree_edge[node] = cand[int(rng.randint(len(cand)))]
        if not ok:
            # fallback swap
            break
        # Verify tree reaches last_char for every node
        reach = True
        for node in nodes:
            if node == last_char:
                continue
            cur = node
            seen = {cur}
            while cur != last_char:
                cur = tree_edge.get(cur)
                if cur is None or cur in seen:
                    reach = False
                    break
                seen.add(cur)
            if not reach:
                break
        if not reach:
            continue
        # Shuffle non-tree outgoing lists and place tree_edge last
        stacks = {}
        for node in nodes:
            lst = list(adj[node])
            if node in tree_edge:
                lst.remove(tree_edge[node])
                rng.shuffle(lst)
                lst.append(tree_edge[node])
            else:
                rng.shuffle(lst)
            stacks[node] = lst
        out = [s[0]]
        cur = s[0]
        while stacks.get(cur):
            nxt = stacks[cur].pop(0)
            out.append(nxt)
            cur = nxt
        if len(out) == n:
            return "".join(out)
    # Fallback Eulerian Hierholzer preserving all dinucleotides
    edges = {k: list(v) for k, v in adj.items()}
    for k in edges:
        rng.shuffle(edges[k])
    stack = [s[0]]
    circuit = []
    while stack:
        v = stack[-1]
        if edges.get(v):
            stack.append(edges[v].pop())
        else:
            circuit.append(stack.pop())
    res = "".join(reversed(circuit))
    return res if len(res) == n else "".join(rng.permutation(list(s)))


# =====================================================================
# 1. HOMOLOGY-STRATIFIED IDENTITY BINS (Dataset 1, N_test = 2,253)
# =====================================================================
def compute_d1_homology_bins():
    print("\n=== [1/5] Dataset 1 Homology-Stratified Identity Bins ===")
    id_df = pd.read_csv(ROOT / "splits" / "identity_dataset1.csv")
    pred_npz = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    y_true = pred_npz["y_true"]
    y_pred = pred_npz["y_pred"]
    assert len(id_df) == len(y_true) == 2253, f"Length mismatch: {len(id_df)} vs {len(y_true)}"

    if "max_train_test_identity_nw" in id_df.columns:
        max_id = id_df["max_train_test_identity_nw"].to_numpy()
    elif "max_identity_pct" in id_df.columns:
        max_id = id_df["max_identity_pct"].to_numpy()
    else:
        max_id = id_df.iloc[:, -1].to_numpy()
    # Confirm percentage scale (0..100 vs 0..1)
    if np.max(max_id) <= 1.0 + 1e-6:
        max_id = max_id * 100.0

    bin_specs = [
        ("<50%", lambda x: x < 50.0),
        ("50-70%", lambda x: (x >= 50.0) & (x < 70.0)),
        ("70-80%", lambda x: (x >= 70.0) & (x < 80.0)),
        ("80-100%", lambda x: x >= 80.0),
    ]

    bins_out = []
    total_count = 0
    for label, mask_fn in bin_specs:
        m = mask_fn(max_id)
        n = int(np.sum(m))
        total_count += n
        yt_b = y_true[m]
        yp_b = y_pred[m]
        present_cls = sorted(set(yt_b.tolist()))
        n_cls = len(present_cls)
        acc = float(accuracy_score(yt_b, yp_b)) if n > 0 else 0.0
        # Compute macro_f1 strictly over classes present in this bin (and also global 13-class weighted)
        mf1 = float(f1_score(yt_b, yp_b, labels=present_cls, average="macro", zero_division=0)) if n > 0 else 0.0
        wf1 = float(f1_score(yt_b, yp_b, labels=present_cls, average="weighted", zero_division=0)) if n > 0 else 0.0
        mcc = float(matthews_corrcoef(yt_b, yp_b)) if (n > 1 and n_cls >= 2) else None
        cls_counts = {c: int(np.sum(yt_b == c)) for c in present_cls}
        bins_out.append({
            "label": label,
            "n": n,
            "n_classes_present": n_cls,
            "accuracy": acc,
            "macro_f1": mf1,
            "weighted_f1": wf1,
            "mcc": mcc,
            "class_composition": cls_counts,
        })
        print(f"  Bin {label:8s}: n={n:4d}, cls={n_cls:2d}, acc={acc:.4f}, mf1={mf1:.4f}, mcc={mcc}")

    assert total_count == 2253
    (RAW_DIR / "d1_homology_bins.json").write_text(json.dumps({"n_total": total_count, "bins": bins_out}, indent=2))
    return bins_out


# =====================================================================
# 2. ARCHITECTURE ABLATIONS & ENSEMBLING / BOTTLENECK CONTROLS (R2-2, R2-4)
# =====================================================================
def compute_architecture_ablations():
    print("\n=== [2/5] Architecture Ablations, Unreduced Early Fusion & Hybrid Meta Controls ===")
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)

    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    v2_tr, v3_tr, v4_tr = feats["tr"]
    v2_te, v3_te, v4_te = feats["te"]

    out = {}

    # A. Unreduced Early-Fusion LightGBM (35,103D full concatenation without SVD!)
    part_a_cache = RAW_DIR / "d1_arch_partA_unred.json"
    if part_a_cache.exists():
        out["unreduced_early_fusion_lgbm"] = json.loads(part_a_cache.read_text())
    else:
        print("  [A] Unreduced Early-Fusion LightGBM (35,000D TF-IDF + 103D Physical = 35,103D)...")
        vec = make_tfidf_vectorizer()
        X_sp_tr = vec.fit_transform(seq_tr).astype(np.float32)
        X_sp_te = vec.transform(seq_te).astype(np.float32)
        X_phys_tr = np.hstack([v2_tr, v3_tr, v4_tr]).astype(np.float32)
        X_phys_te = np.hstack([v2_te, v3_te, v4_te]).astype(np.float32)
        X_unred_tr = hstack([X_sp_tr, csr_matrix(X_phys_tr)], format="csr")
        X_unred_te = hstack([X_sp_te, csr_matrix(X_phys_te)], format="csr")

        unred_seeds = []
        for seed in BENCHMARK_SEEDS:
            clf = lgb.LGBMClassifier(
                n_estimators=400, learning_rate=0.05, num_leaves=31,
                subsample=0.8, colsample_bytree=0.5, random_state=seed, n_jobs=20, verbose=-1,
            )
            clf.fit(X_unred_tr, y_tr_int)
            probs = clf.predict_proba(X_unred_te)
            preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
            m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
            m["seed"] = seed
            unred_seeds.append(m)
            if seed == 42:
                np.savez_compressed(RAW_DIR / "dataset1_unreduced_early_fusion_lgbm_seed42.npz", y_true=y_te, y_pred=preds, probs=probs.astype(np.float32), classes=np.asarray(classes))
        out["unreduced_early_fusion_lgbm"] = aggregate_seed_metrics(unred_seeds) | {"n_features": int(X_unred_tr.shape[1]), "stochastic": True}
        part_a_cache.write_text(json.dumps(out["unreduced_early_fusion_lgbm"], indent=2))
        print(f"    Unreduced 35,103D Early-Fusion LightGBM: {out['unreduced_early_fusion_lgbm']['accuracy_mean']:.4f}±{out['unreduced_early_fusion_lgbm']['accuracy_std']:.4f}")

    # Ensure sparse/dense matrices exist for Part B if Part A was cached
    vec = make_tfidf_vectorizer()
    X_sp_tr = vec.fit_transform(seq_tr).astype(np.float32)
    X_sp_te = vec.transform(seq_te).astype(np.float32)
    X_phys_tr = np.hstack([v2_tr, v3_tr, v4_tr]).astype(np.float32)
    X_phys_te = np.hstack([v2_te, v3_te, v4_te]).astype(np.float32)

    # B. Random-Feature-Subset Stacking Control (R2-2: 4 random shards of full 35,103D features -> identical Tier-1 & Tier-2)
    part_b_cache = RAW_DIR / "d1_arch_partB_rand.json"
    if part_b_cache.exists():
        out["random_subset_stacking"] = json.loads(part_b_cache.read_text())
    else:
        print("  [B] Random-Feature-Subset Stacking Control (10 seeds)...")
        rand_seeds = []
        X_tfidf_dense_tr = X_sp_tr  # Keep sparse slicing fast cleanly
        n_tf = X_tfidf_dense_tr.shape[1]
        n_ph = X_phys_tr.shape[1]
        for seed in BENCHMARK_SEEDS:
            rng = np.random.RandomState(seed)
            tf_perm = rng.permutation(n_tf)
            ph_perm = rng.permutation(n_ph)
            tf_shards = np.array_split(tf_perm, 4)
            ph_shards = np.array_split(ph_perm, 4)
            rand_tr_views = {}
            rand_te_views = {}
            ests = {}
            for s_i in range(4):
                vname = f"rand_shard_{s_i+1}"
                sc = StandardScaler()
                p_tr_s = sc.fit_transform(X_phys_tr[:, ph_shards[s_i]])
                p_te_s = sc.transform(X_phys_te[:, ph_shards[s_i]])
                rand_tr_views[vname] = hstack([X_tfidf_dense_tr[:, tf_shards[s_i]], csr_matrix(p_tr_s)], format="csr")
                rand_te_views[vname] = hstack([X_sp_te[:, tf_shards[s_i]], csr_matrix(p_te_s)], format="csr")
                ests[vname] = LogisticRegression(C=1.0, max_iter=500, tol=1e-3, random_state=seed, n_jobs=1)
            st_rand = MultiViewStacking(tier1_estimators=ests, inference_mode="refit", random_state=seed)
            st_rand.fit(rand_tr_views, y_tr)
            preds = st_rand.predict(rand_te_views)
            m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
            m["seed"] = seed
            rand_seeds.append(m)
            if seed == 42:
                np.savez_compressed(RAW_DIR / "dataset1_random_subset_stacking_seed42.npz", y_true=y_te, y_pred=preds, probs=st_rand.predict_proba(rand_te_views).astype(np.float32), classes=np.asarray(classes))
        out["random_subset_stacking"] = aggregate_seed_metrics(rand_seeds) | {"stochastic": True}
        part_b_cache.write_text(json.dumps(out["random_subset_stacking"], indent=2))
        print(f"    Random-Subset Stacking: {out['random_subset_stacking']['accuracy_mean']:.4f}±{out['random_subset_stacking']['accuracy_std']:.4f}")

    # C. Hybrid Intermediate Representation Z_hybrid (R2-4): Simplex + SVD(8)/PLS(8) across 10 seeds
    for proj_type in ["svd", "pls"]:
        part_c_cache = RAW_DIR / f"d1_arch_partC_{proj_type}.json"
        if part_c_cache.exists():
            c_d = json.loads(part_c_cache.read_text())
            out[f"hybrid_{proj_type}_refit"] = c_d["refit"]
            out[f"hybrid_{proj_type}_fold_average"] = c_d["fold_average"]
            continue
        print(f"  [C] Hybrid Intermediate Meta-Representation ({proj_type.upper()}-8/view, 10 seeds)...")
        hyb_refit, hyb_fa = [], []
        for seed in BENCHMARK_SEEDS:
            tr_v = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": v4_tr}
            te_v = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": v4_te}
            st = MultiViewStacking(
                inference_mode="refit",
                meta_representation_mode="hybrid",
                intermediate_projection_type=proj_type,
                intermediate_dim_per_view=8,
                random_state=seed,
            )
            st.fit(tr_v, y_tr)
            p_ref = st.predict_proba(te_v)
            pr_ref = np.asarray([classes[i] for i in np.argmax(p_ref, axis=1)])
            mr = compute_classification_metrics(y_te, pr_ref, classes=classes, with_ci=(seed == 42), seed=seed)
            mr["seed"] = seed
            hyb_refit.append(mr)
            st.inference_mode = "fold_average"
            p_fa = st.predict_proba(te_v)
            pr_fa = np.asarray([classes[i] for i in np.argmax(p_fa, axis=1)])
            mf = compute_classification_metrics(y_te, pr_fa, classes=classes, with_ci=(seed == 42), seed=seed)
            mf["seed"] = seed
            hyb_fa.append(mf)
            if seed == 42:
                np.savez_compressed(RAW_DIR / f"dataset1_hybrid_{proj_type}_seed42.npz", y_true=y_te, y_pred=pr_ref, probs=p_ref.astype(np.float32), meta_dim=st.oof_meta_features_.shape[1], classes=np.asarray(classes))
        out[f"hybrid_{proj_type}_refit"] = aggregate_seed_metrics(hyb_refit) | {"meta_dim": 84, "stochastic": True}
        out[f"hybrid_{proj_type}_fold_average"] = aggregate_seed_metrics(hyb_fa) | {"meta_dim": 84, "stochastic": True}
        part_c_cache.write_text(json.dumps({"refit": out[f"hybrid_{proj_type}_refit"], "fold_average": out[f"hybrid_{proj_type}_fold_average"]}, indent=2))
        print(f"    Hybrid-{proj_type.upper()} Refit: {out[f'hybrid_{proj_type}_refit']['accuracy_mean']:.4f}±{out[f'hybrid_{proj_type}_refit']['accuracy_std']:.4f}")

    # D. View Ablations (Single-View Tier-1 & Leave-One-View-Out Stack)
    part_d_single = RAW_DIR / "d1_arch_partD_single.json"
    if part_d_single.exists():
        out["single_views"] = json.loads(part_d_single.read_text())
    else:
        print("  [D] Single-View Tier-1 & Leave-One-View-Out Stack Ablations...")
        single_views = {}
        for vname, Xtr, Xte in [
            ("view1_tfidf", seq_tr, seq_te),
            ("view2_nv", v2_tr, v2_te),
            ("view3_bsf", v3_tr, v3_te),
            ("view4_bsp", v4_tr, v4_te),
        ]:
            sv_seeds = []
            for seed in BENCHMARK_SEEDS:
                e = make_tier1_estimators(random_state=seed)[vname]
                e.fit(Xtr, y_tr_int)
                preds_i = e.predict(Xte)
                preds = np.asarray([classes[i] for i in preds_i])
                m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
                m["seed"] = seed
                sv_seeds.append(m)
            single_views[vname] = aggregate_seed_metrics(sv_seeds)
            print(f"    Single {vname}: {single_views[vname]['accuracy_mean']:.4f}±{single_views[vname]['accuracy_std']:.4f}")
        out["single_views"] = single_views
        part_d_single.write_text(json.dumps(single_views, indent=2))

    lovo = {}
    all_tr = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": v4_tr}
    all_te = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": v4_te}
    for drop_v in ["view1_tfidf", "view2_nv", "view3_bsf", "view4_bsp"]:
        sub_seeds = []
        for seed in BENCHMARK_SEEDS:
            tr_sub = {k: v for k, v in all_tr.items() if k != drop_v}
            te_sub = {k: v for k, v in all_te.items() if k != drop_v}
            t1_sub = {k: v for k, v in make_tier1_estimators(random_state=seed).items() if k != drop_v}
            st = MultiViewStacking(tier1_estimators=t1_sub, drop_view3=(drop_v == "view3_bsf"), random_state=seed)
            st.fit(tr_sub, y_tr)
            preds = st.predict(te_sub)
            m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
            m["seed"] = seed
            sub_seeds.append(m)
            if seed == 42 and drop_v == "view3_bsf":
                np.savez_compressed(RAW_DIR / "dataset1_drop_view3_seed42.npz", y_true=y_te, y_pred=preds, probs=st.predict_proba(te_sub).astype(np.float32), classes=np.asarray(classes))
        lovo[f"without_{drop_v}"] = aggregate_seed_metrics(sub_seeds)
        print(f"    Stack without {drop_v}: {lovo[f'without_{drop_v}']['accuracy_mean']:.4f}±{lovo[f'without_{drop_v}']['accuracy_std']:.4f}")
    out["leave_one_view_out"] = lovo

    (RAW_DIR / "d1_architecture_ablations.json").write_text(json.dumps(out, indent=2))
    return out


# =====================================================================
# 3. VIEW 4 BIOPHYSICAL & THERMODYNAMIC CONTROLS (R1-8, HONESTY GATE)
# =====================================================================
def compute_view4_controls():
    print("\n=== [3/5] View 4 Biophysical & Thermodynamic Controls (Strict 10-seed + ViennaRNA Corr) ===")
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)

    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    v2_tr, v3_tr, _ = feats["tr"]
    v2_te, v3_te, _ = feats["te"]

    def _run_v4_variant(name: str, enc_tr: np.ndarray, enc_te: np.ndarray, run_stack: bool = True) -> dict:
        t1_seeds, stk_seeds = [], []
        for seed in BENCHMARK_SEEDS:
            clf = make_tier1_estimators(random_state=seed)["view4_bsp"]
            clf.fit(enc_tr, y_tr_int)
            pr_t1 = np.asarray([classes[i] for i in clf.predict(enc_te)])
            m1 = compute_classification_metrics(y_te, pr_t1, classes=classes, with_ci=(seed == 42), seed=seed)
            m1["seed"] = seed
            t1_seeds.append(m1)

            if run_stack:
                tr_v = {"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": enc_tr}
                te_v = {"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_te, "view4_bsp": enc_te}
                st = MultiViewStacking(random_state=seed)
                st.fit(tr_v, y_tr)
                pr_stk = st.predict(te_v)
                ms = compute_classification_metrics(y_te, pr_stk, classes=classes, with_ci=(seed == 42), seed=seed)
                ms["seed"] = seed
                stk_seeds.append(ms)
                if seed == 42:
                    np.savez_compressed(RAW_DIR / f"dataset1_v4_{name}_seed42.npz", y_true=y_te, y_pred=pr_stk, probs=st.predict_proba(te_v).astype(np.float32), classes=np.asarray(classes))
        res = {"dim": int(enc_tr.shape[1]), "tier1": aggregate_seed_metrics(t1_seeds)}
        if run_stack:
            res["stack"] = aggregate_seed_metrics(stk_seeds)
        return res

    # Variant 1: Full Turner 60D
    enc_full = StackingPropensityEncoder(drop_dG=False, permute_dG=False, positional_composition_only=False)
    v4_full_tr, v4_full_te = enc_full.encode_dataset(seq_tr), enc_full.encode_dataset(seq_te)
    res_full = _run_v4_variant("full_turner_60d", v4_full_tr, v4_full_te)

    # Variant 2: Drop dG (48D, keeps Ch0..2 base ratios + Ch4 Psi_pair)
    enc_nodg = StackingPropensityEncoder(drop_dG=True)
    v4_nodg_tr, v4_nodg_te = enc_nodg.encode_dataset(seq_tr), enc_nodg.encode_dataset(seq_te)
    res_nodg = _run_v4_variant("no_dG_48d", v4_nodg_tr, v4_nodg_te)

    # Variant 3: Permuted Turner dG table (60D, ONLY Ch3 permuted, Ch4 Psi_pair identical!)
    # Evaluate 10 distinct random Turner permutations (seeds 42..51) AND seed42 full 10-seed stack!
    perm_t1_across_tables = []
    for p_seed in BENCHMARK_SEEDS:
        enc_p = StackingPropensityEncoder(permute_dG=True, dG_permute_seed=p_seed)
        Xp_tr, Xp_te = enc_p.encode_dataset(seq_tr), enc_p.encode_dataset(seq_te)
        clf_p = make_tier1_estimators(random_state=p_seed)["view4_bsp"]
        clf_p.fit(Xp_tr, y_tr_int)
        pr_p = np.asarray([classes[i] for i in clf_p.predict(Xp_te)])
        mp = compute_classification_metrics(y_te, pr_p, classes=classes)
        mp["seed"] = p_seed
        perm_t1_across_tables.append(mp)
    enc_perm42 = StackingPropensityEncoder(permute_dG=True, dG_permute_seed=42)
    v4_perm_tr, v4_perm_te = enc_perm42.encode_dataset(seq_tr), enc_perm42.encode_dataset(seq_te)
    res_perm42 = _run_v4_variant("permuted_dG_60d", v4_perm_tr, v4_perm_te)
    res_perm42["across_10_table_permutations_tier1"] = aggregate_seed_metrics(perm_t1_across_tables)

    # Variant 4: 60D Positional Composition Only (nucleotide indicators only, NO dG and NO Psi_pair)
    enc_pos = StackingPropensityEncoder(positional_composition_only=True)
    v4_pos_tr, v4_pos_te = enc_pos.encode_dataset(seq_tr), enc_pos.encode_dataset(seq_te)
    res_pos = _run_v4_variant("positional_comp_60d", v4_pos_tr, v4_pos_te)

    # ViennaRNA MFE & pairing probability validation across ALL 2,253 Dataset 1 test sequences
    ch3_turner_means, ch4_psi_means, mfe_per_nt, vienna_paired_frac = [], [], [], []
    for s in seq_te:
        mat = enc_full._build_signal_matrix(s)  # (L, 5): ch0..2 GC/AU/GU proxies or base, ch3=dG, ch4=Psi_pair
        # Wait: verify channel indices directly via mean of ch3 and ch4!
        ch3_turner_means.append(float(np.mean(mat[:, 3])))
        ch4_psi_means.append(float(np.mean(mat[:, 4])))
        ss, mfe = RNA.fold(canonicalize_rna(s))
        mfe_per_nt.append(float(mfe) / max(1, len(s)))
        vienna_paired_frac.append(float(sum(1 for c in ss if c != ".")) / max(1, len(s)))

    corr_ch3_mfe = pearsonr(ch3_turner_means, mfe_per_nt)
    corr_ch3_pair = pearsonr(ch3_turner_means, vienna_paired_frac)
    corr_ch4_pair = pearsonr(ch4_psi_means, vienna_paired_frac)
    corr_ch4_mfe = pearsonr(ch4_psi_means, mfe_per_nt)

    full_t1 = res_full["tier1"]["accuracy_mean"]
    nodg_t1 = res_nodg["tier1"]["accuracy_mean"]
    perm_t1 = res_perm42["across_10_table_permutations_tier1"]["accuracy_mean"]
    pos_t1 = res_pos["tier1"]["accuracy_mean"]
    # Strict scientific honesty check
    claims_turner_improves = bool((full_t1 > nodg_t1) and (full_t1 > perm_t1))

    out = {
        "full_turner_60d": res_full,
        "no_dG_48d": res_nodg,
        "permuted_dG_60d": res_perm42,
        "positional_composition_only_60d": res_pos,
        "summary_comparison": {
            "full_turner_tier1_acc": full_t1,
            "no_dG_tier1_acc": nodg_t1,
            "permuted_dG_tier1_acc": perm_t1,
            "permuted_dG_seed42_tier1_acc": res_perm42["tier1"]["accuracy_mean"],
            "positional_only_acc": pos_t1,
            "full_turner_stack_acc": res_full["stack"]["accuracy_mean"],
            "no_dG_stack_acc": res_nodg["stack"]["accuracy_mean"],
            "permuted_dG_stack_acc": res_perm42["stack"]["accuracy_mean"],
            "positional_only_stack_acc": res_pos["stack"]["accuracy_mean"],
            "claims_turner_improves_tier1": claims_turner_improves,
        },
        "viennarna_validation_n2253": {
            "channel4_turner_dG_vs_mfe_per_nt_r": float(corr_ch3_mfe.statistic),
            "channel4_turner_dG_vs_mfe_per_nt_p": float(corr_ch3_mfe.pvalue),
            "channel4_turner_dG_vs_paired_frac_r": float(corr_ch3_pair.statistic),
            "channel5_psi_pair_vs_paired_frac_r": float(corr_ch4_pair.statistic),
            "channel5_psi_pair_vs_paired_frac_p": float(corr_ch4_pair.pvalue),
            "channel5_psi_pair_vs_mfe_per_nt_r": float(corr_ch4_mfe.statistic),
        },
    }
    print(f"  View4 Tier1 acc: Full={full_t1:.4f}, No-dG={nodg_t1:.4f}, Perm-dG(10tbl)={perm_t1:.4f}, PosComp={pos_t1:.4f} -> claims_turner_improves={claims_turner_improves}")
    print(f"  ViennaRNA corr (N=2,253): Ch4(dG) vs MFE/L r={corr_ch3_mfe.statistic:.4f} | Ch5(Psi) vs paired_frac r={corr_ch4_pair.statistic:.4f}")
    (RAW_DIR / "d1_view4_biophysical_controls.json").write_text(json.dumps(out, indent=2))
    return out


# =====================================================================
# 4. CONFOUNDER AUDITS & SEQUENCE CORRUPTION SUITE (R1-9, R2-3)
# =====================================================================
def compute_confounders_and_corruptions():
    print("\n=== [4/5] Confounder Audits & Sequence Corruption Stress Suite ===")
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)

    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    v2_tr, v3_tr, v4_tr = feats["tr"]
    v2_te, v3_te, v4_te = feats["te"]

    out = {}

    # A. Length-Only GBDT (10 seeds)
    L_tr = np.array([[float(len(s))] for s in seq_tr])
    L_te = np.array([[float(len(s))] for s in seq_te])
    len_seeds = []
    for seed in BENCHMARK_SEEDS:
        clf = HistGradientBoostingClassifier(random_state=seed).fit(L_tr, y_tr_int)
        pr = np.asarray([classes[i] for i in clf.predict(L_te)])
        m = compute_classification_metrics(y_te, pr, classes=classes, with_ci=(seed == 42), seed=seed)
        m["seed"] = seed
        len_seeds.append(m)
    out["length_only_gbdt"] = aggregate_seed_metrics(len_seeds)
    print(f"  Length-Only GBDT: {out['length_only_gbdt']['accuracy_mean']:.4f}±{out['length_only_gbdt']['accuracy_std']:.4f}")

    # B. Length-Matched Cohort Evaluation ([70, 140] nt band across both Length-Only GBDT & MV-MGB seed42)
    mv_pred_npz = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    mv_pr42 = mv_pred_npz["y_pred"]
    len_clf42 = HistGradientBoostingClassifier(random_state=42).fit(L_tr, y_tr_int)
    len_pr42 = np.asarray([classes[i] for i in len_clf42.predict(L_te)])
    len_arr = np.array([len(s) for s in seq_te])
    band_mask = (len_arr >= 70) & (len_arr <= 140)
    # Within [70, 140] nt band, check class counts and evaluate both full band & equal-length-bin matched subset
    band_cls = sorted(set(y_te[band_mask].tolist()))
    out["length_matched_band_70_140"] = {
        "n_test_in_band": int(np.sum(band_mask)),
        "n_classes_in_band": len(band_cls),
        "mv_mgb_accuracy": float(accuracy_score(y_te[band_mask], mv_pr42[band_mask])),
        "mv_mgb_macro_f1": float(f1_score(y_te[band_mask], mv_pr42[band_mask], labels=band_cls, average="macro", zero_division=0)),
        "length_only_accuracy": float(accuracy_score(y_te[band_mask], len_pr42[band_mask])),
        "length_only_macro_f1": float(f1_score(y_te[band_mask], len_pr42[band_mask], labels=band_cls, average="macro", zero_division=0)),
    }
    print(f"  Length-Matched [70-140nt] (n={out['length_matched_band_70_140']['n_test_in_band']}): MV-MGB={out['length_matched_band_70_140']['mv_mgb_accuracy']:.4f} vs LengthOnly={out['length_matched_band_70_140']['length_only_accuracy']:.4f}")

    # C. Length/Composition/snoRNA-Regex Ablated MV-MGB Controls
    # C1: disable_snoRNA_regexes=True (14D View 3)
    bsf_nosno = BSFEncoder(disable_snoRNA_regexes=True)
    v3_ns_tr, v3_ns_te = bsf_nosno.encode_dataset(seq_tr), bsf_nosno.encode_dataset(seq_te)
    st_ns = MultiViewStacking(random_state=42).fit({"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_ns_tr, "view4_bsp": v4_tr}, y_tr)
    pr_ns = st_ns.predict({"view1_tfidf": seq_te, "view2_nv": v2_te, "view3_bsf": v3_ns_te, "view4_bsp": v4_te})
    out["disable_snoRNA_regexes"] = compute_classification_metrics(y_te, pr_ns, classes=classes, with_ci=True)

    # C2: drop_length=True in V2 (20D) & V3 (no L, log1p(L))
    nv_nolen = NaturalVectorEncoder(drop_length=True)
    bsf_nolen = BSFEncoder(drop_length=True)
    st_nl = MultiViewStacking(random_state=42).fit(
        {"view1_tfidf": seq_tr, "view2_nv": nv_nolen.encode_dataset(seq_tr), "view3_bsf": bsf_nolen.encode_dataset(seq_tr), "view4_bsp": v4_tr},
        y_tr,
    )
    pr_nl = st_nl.predict(
        {"view1_tfidf": seq_te, "view2_nv": nv_nolen.encode_dataset(seq_te), "view3_bsf": bsf_nolen.encode_dataset(seq_te), "view4_bsp": v4_te}
    )
    out["length_ablated_mvmgb"] = compute_classification_metrics(y_te, pr_nl, classes=classes, with_ci=True)

    # C3: Full length + bulk-composition + snoRNA-regex ablated (16D moments-only V2 + 8D struct-only V3 + V1 + V4)
    nv_nolc = NaturalVectorEncoder(drop_length=True, drop_composition=True)
    bsf_nolc = BSFEncoder(disable_snoRNA_regexes=True, drop_length=True, drop_composition=True)
    st_nolc = MultiViewStacking(random_state=42).fit(
        {"view1_tfidf": seq_tr, "view2_nv": nv_nolc.encode_dataset(seq_tr), "view3_bsf": bsf_nolc.encode_dataset(seq_tr), "view4_bsp": v4_tr},
        y_tr,
    )
    pr_nolc = st_nolc.predict(
        {"view1_tfidf": seq_te, "view2_nv": nv_nolc.encode_dataset(seq_te), "view3_bsf": bsf_nolc.encode_dataset(seq_te), "view4_bsp": v4_te}
    )
    out["length_and_composition_ablated_mvmgb"] = compute_classification_metrics(y_te, pr_nolc, classes=classes, with_ci=True)
    print(f"  Confounder ablations (seed42): noSnoRNA={out['disable_snoRNA_regexes']['accuracy']:.4f}, noLen={out['length_ablated_mvmgb']['accuracy']:.4f}, noLenCompNoSno={out['length_and_composition_ablated_mvmgb']['accuracy']:.4f}")

    # D. Dinucleotide-Shuffled Controls (Real-trained on Shuffled-Test & Shuffled-Train -> Shuffled-Test)
    seq_tr_shuf = [dinucleotide_shuffle(s, seed=10000 + i) for i, s in enumerate(seq_tr)]
    seq_te_shuf = [dinucleotide_shuffle(s, seed=20000 + i) for i, s in enumerate(seq_te)]

    st_real = MultiViewStacking(random_state=42).fit({"view1_tfidf": seq_tr, "view2_nv": v2_tr, "view3_bsf": v3_tr, "view4_bsp": v4_tr}, y_tr)
    v2_ts, v3_ts, v4_ts = NaturalVectorEncoder().encode_dataset(seq_te_shuf), BSFEncoder().encode_dataset(seq_te_shuf), StackingPropensityEncoder().encode_dataset(seq_te_shuf)
    pr_real_on_shuf = st_real.predict({"view1_tfidf": seq_te_shuf, "view2_nv": v2_ts, "view3_bsf": v3_ts, "view4_bsp": v4_ts})
    out["real_trained_on_dinuc_shuffled_test"] = compute_classification_metrics(y_te, pr_real_on_shuf, classes=classes, with_ci=True)

    v2_trs, v3_trs, v4_trs = NaturalVectorEncoder().encode_dataset(seq_tr_shuf), BSFEncoder().encode_dataset(seq_tr_shuf), StackingPropensityEncoder().encode_dataset(seq_tr_shuf)
    st_shuf = MultiViewStacking(random_state=42).fit({"view1_tfidf": seq_tr_shuf, "view2_nv": v2_trs, "view3_bsf": v3_trs, "view4_bsp": v4_trs}, y_tr)
    pr_shuf_on_shuf = st_shuf.predict({"view1_tfidf": seq_te_shuf, "view2_nv": v2_ts, "view3_bsf": v3_ts, "view4_bsp": v4_ts})
    out["dinuc_shuffled_train_and_test"] = compute_classification_metrics(y_te, pr_shuf_on_shuf, classes=classes, with_ci=True)
    print(f"  Dinuc Shuffle: Real->Shuf={out['real_trained_on_dinuc_shuffled_test']['accuracy']:.4f}, Shuf->Shuf={out['dinuc_shuffled_train_and_test']['accuracy']:.4f}")

    # E. Sequence Corruption Stress Suite (using seed-42 fitted st_real cleanly across all regimes)
    def eval_corrupted(tag: str, mod_seqs: list[str]) -> dict:
        mv2 = NaturalVectorEncoder().encode_dataset(mod_seqs)
        mv3 = BSFEncoder().encode_dataset(mod_seqs)
        mv4 = StackingPropensityEncoder().encode_dataset(mod_seqs)
        preds = st_real.predict({"view1_tfidf": mod_seqs, "view2_nv": mv2, "view3_bsf": mv3, "view4_bsp": mv4})
        m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=False)
        print(f"    [{tag}] acc={m['accuracy']:.4f}, mf1={m['macro_f1']:.4f}")
        return m

    rng_c = np.random.RandomState(42)
    flanking_noise = {}
    for pct in [0, 25, 50, 100, 200]:
        if pct == 0:
            mod = seq_te
        else:
            mod = []
            for s in seq_te:
                tot = max(1, int(round(len(s) * pct / 100.0)))
                left = "".join(rng_c.choice(["A", "C", "G", "U"], size=tot // 2))
                right = "".join(rng_c.choice(["A", "C", "G", "U"], size=tot - tot // 2))
                mod.append(left + s + right)
        flanking_noise[f"{pct}pct"] = eval_corrupted(f"flank_{pct}pct", mod)

    substitutions = {}
    for rate in [0.05, 0.10, 0.15, 0.20]:
        mod = []
        for s in seq_te:
            arr = list(canonicalize_rna(s))
            n_mut = max(1, int(round(len(arr) * rate)))
            pos = rng_c.choice(len(arr), size=min(len(arr), n_mut), replace=False)
            for p in pos:
                alts = [b for b in ["A", "C", "G", "U"] if b != arr[p]]
                arr[p] = alts[int(rng_c.randint(3))]
            mod.append("".join(arr))
        substitutions[f"{int(rate*100)}pct"] = eval_corrupted(f"sub_{int(rate*100)}pct", mod)

    indels = {}
    for rate in [0.05, 0.10, 0.15]:
        mod = []
        for s in seq_te:
            out_s = []
            for ch in canonicalize_rna(s):
                u = rng_c.random()
                if u < rate * 0.5:
                    continue  # delete
                out_s.append(ch)
                if u > 1.0 - rate * 0.5:
                    out_s.append(["A", "C", "G", "U"][int(rng_c.randint(4))])  # insert
            if len(out_s) < 10:
                out_s = list(s[:10])
            mod.append("".join(out_s))
        indels[f"{int(rate*100)}pct"] = eval_corrupted(f"indel_{int(rate*100)}pct", mod)

    truncations = {}
    for rate in [0.10, 0.20, 0.30]:
        mod = []
        for s in seq_te:
            keep = max(15, int(round(len(s) * (1.0 - rate))))
            trim_left = (len(s) - keep) // 2
            mod.append(s[trim_left : trim_left + keep])
        truncations[f"{int(rate*100)}pct"] = eval_corrupted(f"trunc_{int(rate*100)}pct", mod)

    short_fragments = {}
    for frag_len in [30, 50, 80, 100]:
        mod = [s[:frag_len] if len(s) > frag_len else s for s in seq_te]
        short_fragments[f"{frag_len}nt"] = eval_corrupted(f"frag_{frag_len}nt", mod)

    out["corruptions"] = {
        "flanking_noise": flanking_noise,
        "substitutions": substitutions,
        "indels": indels,
        "truncations": truncations,
        "short_fragments": short_fragments,
    }
    (RAW_DIR / "d1_confounders_and_corruptions.json").write_text(json.dumps(out, indent=2))
    return out


# =====================================================================
# 5. STATISTICAL SIGNIFICANCE: MCNEMAR, HOLM-BONFERRONI, CLUSTER BOOTSTRAP
# =====================================================================
def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, p_vals[idx] * (m - rank))
        running_max = max(running_max, scaled)
        # Strict invariant: holm_p >= exact_p
        adj[idx] = max(p_vals[idx], running_max)
    return adj.tolist()


def exact_mcnemar_and_paired_stats(y_true: np.ndarray, y_mv: np.ndarray, y_base: np.ndarray, cluster_ids: np.ndarray, seed: int = 42) -> dict:
    cm = (y_mv == y_true)
    cb = (y_base == y_true)
    b = int(np.sum(cm & (~cb)))  # MV-MGB right, base wrong
    c = int(np.sum((~cm) & cb))  # MV-MGB wrong, base right
    n_disc = b + c
    exact_p = float(binomtest(min(b, c), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    acc_diff = float(np.mean(cm) - np.mean(cb))

    # Sequence-level paired bootstrap (B=2000)
    rng = np.random.RandomState(seed)
    n = len(y_true)
    diff_seq = cm.astype(float) - cb.astype(float)
    boot_seq = [float(np.mean(diff_seq[rng.randint(0, n, size=n)])) for _ in range(2000)]

    # Sequence-weighted cluster-aware block bootstrap + cluster-sum paired permutation test (CD-HIT 80% clusters)
    uniq_cl = sorted(set(cluster_ids.tolist()))
    cl_to_idx = {cid: np.where(cluster_ids == cid)[0] for cid in uniq_cl}
    cl_sums = np.array([np.sum(diff_seq[idx]) for idx in cl_to_idx.values()], dtype=np.float64)
    cl_sizes = np.array([len(idx) for idx in cl_to_idx.values()], dtype=np.float64)
    n_cl = len(uniq_cl)
    boot_cl = [float(np.sum(cl_sums[draw]) / np.sum(cl_sizes[draw])) for draw in (rng.randint(0, n_cl, size=n_cl) for _ in range(2000))]
    obs_cl_diff = float(np.sum(cl_sums) / np.sum(cl_sizes))
    # Paired sign-flip permutation of cluster difference sums over independent homology clusters
    n_perm = 5000
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_cl))
    perm_diffs = (signs @ cl_sums) / np.sum(cl_sizes)
    cl_perm_p = float((np.sum(np.abs(perm_diffs) >= abs(obs_cl_diff)) + 1.0) / (n_perm + 1.0))

    return {
        "b_mv_only": b,
        "c_base_only": c,
        "delta_accuracy": acc_diff,
        "exact_p": exact_p,
        "seq_bootstrap_ci95": [float(np.percentile(boot_seq, 2.5)), float(np.percentile(boot_seq, 97.5))],
        "cluster_block_bootstrap_ci95": [float(np.percentile(boot_cl, 2.5)), float(np.percentile(boot_cl, 97.5))],
        "cluster_sign_perm_p": cl_perm_p,
        "n_clusters_d1": n_cl,
    }


def compute_statistical_tests():
    print("\n=== [5/5] Statistical Tests (McNemar + Holm-Bonferroni + Cluster-Aware Bootstrap/Permutation) ===")
    mv_npz = np.load(RAW_DIR / "dataset1_mvmgb_refit_seed42.npz", allow_pickle=True)
    y_true = mv_npz["y_true"]
    y_mv = mv_npz["y_pred"]

    # Derive real MMseqs2 / CD-HIT cluster IDs for Dataset 1 test sequences on the fly via CD-HIT 80% on test set
    import subprocess
    import tempfile
    work_tmp = Path(tempfile.gettempdir())
    fa = work_tmp / "phase2_d1_test_clusters.fasta"
    out_cl = work_tmp / "phase2_d1_test_80"
    _, _, _, ids_te, seq_te, _ = __import__("src.data_loader", fromlist=["load_dataset"]).load_dataset("dataset1", return_ids=True)
    with open(fa, "w") as f:
        for sid, s in zip(ids_te, seq_te):
            f.write(f">{sid}\n{canonicalize_rna(s)}\n")
    subprocess.run(["cd-hit-est", "-i", str(fa), "-o", str(out_cl), "-c", "0.80", "-n", "5", "-d", "0", "-M", "4000", "-T", "4"], check=True, stdout=subprocess.DEVNULL)
    id_to_cluster = {}
    cur_cid = -1
    with open(str(out_cl) + ".clstr") as f:
        for line in f:
            if line.startswith(">Cluster"):
                cur_cid = int(line.split()[1])
            else:
                sid = line.split(">")[1].split("...")[0]
                id_to_cluster[sid] = cur_cid
    cluster_ids = np.array([id_to_cluster[sid] for sid in ids_te])
    print(f"  Clustered D1 test (2,253) into {len(set(cluster_ids))} CD-HIT-EST 80% clusters.")

    candidates = [
        ("tfidf_linear_svm", RAW_DIR / "dataset1_tfidf_svm_seed42.npz"),
        ("kmer_lightgbm", RAW_DIR / "dataset1_kmer_lightgbm_seed42.npz"),
        ("biophysical_only_gbdt", RAW_DIR / "dataset1_biophysical_only_gbdt_seed42.npz"),
        ("early_fusion_gbdt", RAW_DIR / "dataset1_early_fusion_gbdt_seed42.npz"),
        ("unreduced_early_fusion_lgbm", RAW_DIR / "dataset1_unreduced_early_fusion_lgbm_seed42.npz"),
        ("random_subset_stacking", RAW_DIR / "dataset1_random_subset_stacking_seed42.npz"),
        ("hybrid_svd", RAW_DIR / "dataset1_hybrid_svd_seed42.npz"),
        ("hybrid_pls", RAW_DIR / "dataset1_hybrid_pls_seed42.npz"),
        ("drop_view3", RAW_DIR / "dataset1_drop_view3_seed42.npz"),
        ("v4_no_dG", RAW_DIR / "dataset1_v4_no_dG_48d_seed42.npz"),
        ("v4_permuted_dG", RAW_DIR / "dataset1_v4_permuted_dG_60d_seed42.npz"),
        ("ncrna_deep", RAW_DIR / "dataset1_ncrna_deep_seed42.npz"),
        ("ncrdeep", RAW_DIR / "dataset1_ncrdeep_seed42.npz"),
        ("bilstm", RAW_DIR / "dataset1_bilstm_seed42.npz"),
        ("cnn_bilstm_attn", RAW_DIR / "dataset1_cnn_bilstm_attn_seed42.npz"),
        ("transformer", RAW_DIR / "dataset1_transformer_seed42.npz"),
        ("mmnc", RAW_DIR / "dataset1_mmnc_seed42.npz"),
        ("rinalmo_micro_frozen", RAW_DIR / "dataset1_rinalmo_frozen_seed42.npz"),
        ("rinalmo_micro_finetuned", RAW_DIR / "dataset1_rinalmo_finetuned_seed42.npz"),
        ("rnafm_frozen", RAW_DIR / "dataset1_rnafm_frozen_seed42.npz"),
        ("rnafm_finetuned", RAW_DIR / "dataset1_rnafm_finetuned_seed42.npz"),
    ]

    baselines_panel, ablations_panel = [], []
    ablation_keys = {"unreduced_early_fusion_lgbm", "random_subset_stacking", "hybrid_svd", "hybrid_pls", "drop_view3", "v4_no_dG", "v4_permuted_dG"}
    for name, npz_path in candidates:
        if not npz_path.exists():
            print(f"  [WARN] Missing prediction file for {name}: {npz_path}")
            continue
        d = np.load(npz_path, allow_pickle=True)
        row = {"baseline": name} | exact_mcnemar_and_paired_stats(y_true, y_mv, d["y_pred"], cluster_ids)
        if name in ablation_keys:
            ablations_panel.append(row)
        else:
            baselines_panel.append(row)

    for panel in (baselines_panel, ablations_panel):
        if panel:
            exact_ps = [r["exact_p"] for r in panel]
            holms = holm_bonferroni(exact_ps)
            cl_ps = [r["cluster_sign_perm_p"] for r in panel]
            cl_holms = holm_bonferroni(cl_ps)
            for r, hp, chp in zip(panel, holms, cl_holms):
                r["holm_p"] = hp
                r["cluster_holm_p"] = chp

    out = {"baselines_vs_mvmgb": baselines_panel, "ablations_vs_mvmgb": ablations_panel}
    (RAW_DIR / "d1_statistical_tests.json").write_text(json.dumps(out, indent=2))
    print(f"Saved d1_statistical_tests.json ({len(baselines_panel)} baselines, {len(ablations_panel)} ablations).")
    return out


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["bins", "ablations", "view4", "confounders", "stats", "all_except_stats", "all"], default="all")
    args = parser.parse_args()

    if args.part in ("bins", "all_except_stats", "all"):
        compute_d1_homology_bins()
    if args.part in ("ablations", "all_except_stats", "all"):
        compute_architecture_ablations()
    if args.part in ("view4", "all_except_stats", "all"):
        compute_view4_controls()
    if args.part in ("confounders", "all_except_stats", "all"):
        compute_confounders_and_corruptions()
    if args.part in ("stats", "all"):
        compute_statistical_tests()


if __name__ == "__main__":
    main()

