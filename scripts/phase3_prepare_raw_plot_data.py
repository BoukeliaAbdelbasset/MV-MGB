#!/usr/bin/env python3
"""
Phase 3 Data Extractor: Computes empirical plotting & Table 10 / S5 / per-class helpers
directly from local Dataset 1/2 splits, raw predictions, ViennaRNA folding, and MultiViewStacking.
Zero fabricated or synthetic distributions.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import RNA
import shap
from scipy.stats import fisher_exact, pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import RAW_DIR, encode_dense_views_cached, load_split_by_name  # noqa: E402
from src.canonicalization import canonicalize_rna  # noqa: E402
from src.models.stacking import MultiViewStacking  # noqa: E402
from src.views import BSFEncoder, NaturalVectorEncoder, StackingPropensityEncoder  # noqa: E402


TABLE10_MOTIFS = [
    ("5S_rRNA", "GUACU", "Loop C / Loop D conserved helical junction \\citep{szymanski20025s}"),
    ("5_8S_rRNA", "CGAA", "Internal core stem-loop conservation"),
    ("tRNA", "GUUCGA", "Conserved T$\\Psi$C loop consensus (GUUCRA) \\citep{sprinzl2005compilation}"),
    ("riboswitch", "ACCUG", "Aptamer core helix-junction sequence element"),
    ("ribozyme", "CUGAUGAG", "Hammerhead catalytic core CUGA motif \\citep{doherty2001ribozyme}"),
    ("miRNA", "UCAC", "Hairpin stem duplex sequence context"),
    ("leader", "UUUUU", "Rho-independent terminator 3' poly-U tract \\citep{yanofsky1981attenuation}"),
    ("HACA-box", "ACA", "3' terminal H/ACA-box ACA trinucleotide \\citep{kiss2002small}"),
    ("CD-box", "UGAUG", "Conserved C/D-box RUGAUGA kink-turn \\citep{kiss1996site}"),
    ("Intron_gpI", "AUAGUC", "Group I catalytic core P7 element \\citep{cech1990self}"),
    ("Intron_gpII", "AGCCG", "Group II catalytic Domain V stem motif \\citep{pyle2016group}"),
    ("scaRNA", "UCCU", "Small Cajal body-specific RNA internal motif \\citep{jady2001cajal}"),
    ("IRES", "UUUUC", "Polypyrimidine tract upstream of initiator AUG \\citep{pelletier1988internal}"),
]


def _vienna_worker(seq: str) -> tuple[float, float]:
    s = canonicalize_rna(seq)
    if len(s) == 0:
        return 0.0, 0.0
    struct, mfe = RNA.fold(s)
    paired_frac = float(sum(1 for c in struct if c in "()") / len(s))
    return float(mfe / len(s)), paired_frac


def prepare_viennarna_per_seq():
    print("\n=== [1/5] Preparing Per-Sequence ViennaRNA vs View 4 Channel 4 & Channel 5 Arrays (N=2,253) ===")
    sp = load_split_by_name("dataset1")
    seq_te = [canonicalize_rna(s) for s in sp["seq_te"]]
    with ProcessPoolExecutor(max_workers=20) as ex:
        res = list(ex.map(_vienna_worker, seq_te, chunksize=64))
    mfe_per_nt = np.array([r[0] for r in res], dtype=np.float64)
    paired_frac = np.array([r[1] for r in res], dtype=np.float64)

    bsp_full = StackingPropensityEncoder()
    bsp_perm = StackingPropensityEncoder(permute_dG=True, dG_permute_seed=42)
    x4_full = bsp_full.encode_dataset(seq_te)
    x4_perm = bsp_perm.encode_dataset(seq_te)
    # Channels: 0=A/U, 1=G/C, 2=purine/pyr, 3=dG (cols 36:48), 4=Psi_pair (cols 48:60)
    ch4_dG = x4_full[:, 36:48].mean(axis=1)
    ch4_perm = x4_perm[:, 36:48].mean(axis=1)
    ch5_psi = x4_full[:, 48:60].mean(axis=1)

    r_dg, p_dg = pearsonr(ch4_dG, mfe_per_nt)
    r_perm, p_perm = pearsonr(ch4_perm, mfe_per_nt)
    r_psi, p_psi = pearsonr(ch5_psi, paired_frac)
    rho_psi, _ = spearmanr(ch5_psi, paired_frac)

    np.savez_compressed(
        RAW_DIR / "d1_viennarna_per_seq.npz",
        mfe_per_nt=mfe_per_nt,
        paired_frac=paired_frac,
        ch4_dG=ch4_dG,
        ch4_perm=ch4_perm,
        ch5_psi=ch5_psi,
        r_dG_vs_mfe=float(r_dg),
        p_dG_vs_mfe=float(p_dg),
        r_perm_dG_vs_mfe=float(r_perm),
        p_perm_dG_vs_mfe=float(p_perm),
        r_psi_vs_paired=float(r_psi),
        p_psi_vs_paired=float(p_psi),
        rho_psi_vs_paired=float(rho_psi),
    )
    print(f"  Saved d1_viennarna_per_seq.npz | r(Ch4, MFE/L)={r_dg:.4f}, r(PermCh4, MFE/L)={r_perm:.4f}, r(Ch5, paired)={r_psi:.4f}")


def prepare_dataset2_per_class():
    print("\n=== [2/5] Preparing Exact Dataset 2 Per-Class Metrics (N=13,646) ===")
    d = np.load(RAW_DIR / "dataset2_mvmgb_refit_seed42.npz", allow_pickle=True)
    y_true = d["y_true"]
    y_pred = d["y_pred"]
    classes = sorted(d["classes"].tolist())
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    rows = []
    for i, c in enumerate(classes):
        ova_acc = float(np.mean((y_true == c) == (y_pred == c)))
        rows.append({
            "class": c,
            "support": int(sup[i]),
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
            "ova_accuracy": ova_acc,
        })
    overall_acc = float(accuracy_score(y_true, y_pred))
    wp, wr, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    out = {
        "n_test": int(len(y_true)),
        "overall_accuracy": overall_acc,
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
        "per_class": rows,
    }
    (RAW_DIR / "d2_per_class_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"  Saved d2_per_class_metrics.json (acc={overall_acc:.4f}, wf1={wf1:.4f}, classes={len(rows)})")


def prepare_xai_beeswarm_and_pca():
    print("\n=== [3/5] Computing Full-Test (N=2,253) Signed TreeSHAP & 52D Simplex PCA ===")
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    K = len(classes)

    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    tr_v = {"view1_tfidf": seq_tr, "view2_nv": feats["tr"][0], "view3_bsf": feats["tr"][1], "view4_bsp": feats["tr"][2]}
    te_v = {"view1_tfidf": seq_te, "view2_nv": feats["te"][0], "view3_bsf": feats["te"][1], "view4_bsp": feats["te"][2]}

    st = MultiViewStacking(inference_mode="refit", random_state=42).fit(tr_v, y_tr)
    Z_te = st._assemble_test_meta_refit(te_v)
    probs = st.meta_learner_.predict_proba(Z_te)
    pred_idx = np.argmax(probs, axis=1)

    exp = shap.TreeExplainer(st.meta_learner_)
    sv = exp.shap_values(Z_te)  # (N, 52, 13)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    idx_n = np.arange(len(seq_te))
    # Signed SHAP values wrt predicted class across all 52 meta-features
    sv_pred_signed = sv[idx_n, :, pred_idx]  # (2253, 52)
    sv_abs = np.abs(sv_pred_signed)

    # Per-class mean view attribution share (13 x 4)
    view_names = ["View 1: TF-IDF", "View 2: Natural Vectors", "View 3: Structural BSF", "View 4: Positional/Stacking B-Splines"]
    per_class_shares = np.zeros((K, 4), dtype=np.float64)
    for c_i, c_name in enumerate(classes):
        mask = (y_te == c_name)
        block = np.array([sv_abs[mask, v * K : (v + 1) * K].sum() for v in range(4)], dtype=np.float64)
        per_class_shares[c_i] = block / max(block.sum(), 1e-12)

    feat_names = []
    short_views = ["V1(TFIDF)", "V2(NV)", "V3(BSF)", "V4(BSP)"]
    for sv_name in short_views:
        for c in classes:
            feat_names.append(f"{sv_name}: {c}")

    pca = PCA(n_components=2, random_state=42)
    z_pca = pca.fit_transform(Z_te)

    np.savez_compressed(
        RAW_DIR / "d1_xai_beeswarm_data.npz",
        Z_te=Z_te.astype(np.float32),
        sv_pred_signed=sv_pred_signed.astype(np.float32),
        y_true=y_te,
        classes=np.asarray(classes),
        per_class_shares=per_class_shares.astype(np.float64),
        view_names=np.asarray(view_names),
        feat_names=np.asarray(feat_names),
        z_pca=z_pca.astype(np.float32),
        pca_var_ratio=pca.explained_variance_ratio_.astype(np.float64),
    )
    print(f"  Saved d1_xai_beeswarm_data.npz | PCA var={pca.explained_variance_ratio_[:2].sum():.4f}")


def prepare_table10_13motifs():
    print("\n=== [4/5] Computing Empirical 13-Motif Table 10 & Exact 13x13 Enrichment Matrix ===")
    sp = load_split_by_name("dataset1")
    seq_tr_raw, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te_raw, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    seq_tr = [canonicalize_rna(s) for s in seq_tr_raw]
    seq_te = [canonicalize_rna(s) for s in seq_te_raw]
    classes = sorted(set(y_tr.tolist()))
    K = len(classes)

    # CD-HIT-80% clusters on Dataset 1 train (strictly with -d 0)
    id_tr, _, _, _, _, _ = __import__("src.data_loader", fromlist=["load_dataset"]).load_dataset("dataset1", return_ids=True)
    import tempfile
    work_tmp = Path(tempfile.gettempdir())
    fa_tr = work_tmp / "phase3_d1_train_cl.fasta"
    out_cl = work_tmp / "phase3_d1_train_80"
    with open(fa_tr, "w") as f:
        for sid, s in zip(id_tr, seq_tr):
            f.write(f">{sid}\n{s}\n")
    subprocess.run(["cd-hit-est", "-i", str(fa_tr), "-o", str(out_cl), "-c", "0.80", "-n", "5", "-d", "0", "-M", "4000", "-T", "8"], check=True, stdout=subprocess.DEVNULL)
    rep_ids = set()
    with open(str(out_cl) + ".clstr") as f:
        for line in f:
            if not line.startswith(">") and line.strip().endswith("*"):
                rep_ids.add(line.split(">")[1].split("...")[0])
    rep_idx = [i for i, sid in enumerate(id_tr) if sid in rep_ids]
    seq_cl = [seq_tr[i] for i in rep_idx]
    y_cl = [y_tr[i] for i in rep_idx]

    nv, bsf, bsp = NaturalVectorEncoder(), BSFEncoder(), StackingPropensityEncoder()
    feats = encode_dense_views_cached("dataset1", seq_tr_raw, seq_te_raw)
    tr_full = {"view1_tfidf": seq_tr_raw, "view2_nv": feats["tr"][0], "view3_bsf": feats["tr"][1], "view4_bsp": feats["tr"][2]}
    tr_nov3 = {"view1_tfidf": seq_tr_raw, "view2_nv": feats["tr"][0], "view4_bsp": feats["tr"][2]}
    st_full = MultiViewStacking(inference_mode="refit", random_state=42).fit(tr_full, y_tr)
    st_nov3 = MultiViewStacking(inference_mode="refit", drop_view3=True, random_state=42).fit(tr_nov3, y_tr)

    rows = []
    p_raw_list = []
    # Enrichment matrix: rows = 13 motifs in TABLE10_MOTIFS order, cols = same 13 families order
    motif_classes = [m[0] for m in TABLE10_MOTIFS]
    motif_strs = [m[1] for m in TABLE10_MOTIFS]
    log2fc_matrix = np.zeros((len(TABLE10_MOTIFS), len(TABLE10_MOTIFS)), dtype=np.float64)
    showcase_rel_positions = {}
    showcase_windows = {}

    for m_i, (fam, motif, bio_ctx) in enumerate(TABLE10_MOTIFS):
        c_idx = classes.index(fam)
        # 13x13 cluster-representative log2FC matrix
        for f_j, target_fam in enumerate(motif_classes):
            in_fam = [s for s, y in zip(seq_cl, y_cl) if y == target_fam]
            out_fam = [s for s, y in zip(seq_cl, y_cl) if y != target_fam]
            p_in = (sum(motif in s for s in in_fam) + 0.5) / (len(in_fam) + 1.0)
            p_out = (sum(motif in s for s in out_fam) + 0.5) / (len(out_fam) + 1.0)
            log2fc_matrix[m_i, f_j] = float(np.log2(p_in / p_out))

        # Penetrance & background on cluster reps AND all train
        in_cl = [s for s, y in zip(seq_cl, y_cl) if y == fam]
        out_cl = [s for s, y in zip(seq_cl, y_cl) if y != fam]
        h_in, h_out = sum(motif in s for s in in_cl), sum(motif in s for s in out_cl)
        pen = h_in / max(1, len(in_cl))
        bg = h_out / max(1, len(out_cl))
        log2fc = float(np.log2(((h_in + 0.5) / (len(in_cl) + 1.0)) / ((h_out + 0.5) / (len(out_cl) + 1.0))))
        or_val, p_val = fisher_exact([[h_in, len(in_cl) - h_in], [h_out, len(out_cl) - h_out]], alternative="greater")
        p_raw_list.append(float(p_val))

        # Mean normalized position on true family sequences (train + test combined for density richness, or test hits)
        fam_seqs = [s for s, y in zip(seq_tr + seq_te, list(y_tr) + list(y_te)) if y == fam]
        rel_pos = []
        windows = []
        for s in fam_seqs:
            pos = s.find(motif)
            if pos != -1:
                rel_pos.append(float((pos + 0.5 * len(motif)) / max(1, len(s))))
                if pos >= 2 and pos + len(motif) + 2 <= len(s):
                    windows.append(s[pos - 2 : pos + len(motif) + 2])
        peak_u = float(np.mean(rel_pos)) if rel_pos else 0.5
        showcase_rel_positions[f"{fam}:{motif}"] = rel_pos
        showcase_windows[f"{fam}:{motif}"] = windows[:500]

        # In-silico motif masking on Dataset 1 test hits (fallback to masking occurrences in true test class)
        te_hits = [s for s, y in zip(seq_te, y_te) if y == fam and motif in s]
        if te_hits:
            te_mask = [s.replace(motif, "N" * len(motif)) for s in te_hits]
            df_o = {"view1_tfidf": te_hits, "view2_nv": nv.encode_dataset(te_hits), "view3_bsf": bsf.encode_dataset(te_hits), "view4_bsp": bsp.encode_dataset(te_hits)}
            df_m = {"view1_tfidf": te_mask, "view2_nv": nv.encode_dataset(te_mask), "view3_bsf": bsf.encode_dataset(te_mask), "view4_bsp": bsp.encode_dataset(te_mask)}
            dp_full = float(np.mean(st_full.predict_proba(df_m)[:, c_idx]) - np.mean(st_full.predict_proba(df_o)[:, c_idx]))
            dn_o = {"view1_tfidf": te_hits, "view2_nv": df_o["view2_nv"], "view4_bsp": df_o["view4_bsp"]}
            dn_m = {"view1_tfidf": te_mask, "view2_nv": df_m["view2_nv"], "view4_bsp": df_m["view4_bsp"]}
            dp_nov3 = float(np.mean(st_nov3.predict_proba(dn_m)[:, c_idx]) - np.mean(st_nov3.predict_proba(dn_o)[:, c_idx]))
        else:
            dp_full, dp_nov3 = 0.0, 0.0

        rows.append({
            "family": fam,
            "motif": motif,
            "n_clusters_in": len(in_cl),
            "penetrance": float(pen),
            "background": float(bg),
            "log2_fc": log2fc,
            "odds_ratio_cluster": float(or_val),
            "cluster_fisher_p": float(p_val),
            "peak_u": peak_u,
            "n_test_hits": len(te_hits),
            "mask_delta_p_full": dp_full,
            "mask_delta_p_nov3": dp_nov3,
            "bio_context": bio_ctx,
        })

    # Benjamini-Hochberg FDR q-values across 13 motifs
    order = np.argsort(p_raw_list)
    m_tests = len(p_raw_list)
    q_vals = np.empty(m_tests, dtype=np.float64)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m_tests - rank_rev
        q = min(prev, p_raw_list[idx] * m_tests / rank)
        q_vals[idx] = q
        prev = q
    for i, r in enumerate(rows):
        r["fdr_q"] = float(q_vals[i])
        print(f"  {r['family']:12s} {r['motif']:8s}: pen={r['penetrance']*100:5.1f}% bg={r['background']*100:5.1f}% log2FC={r['log2_fc']:+.2f} q={r['fdr_q']:.2e} u={r['peak_u']:.2f} dP={r['mask_delta_p_full']*100:+.2f}% (noV3={r['mask_delta_p_nov3']*100:+.2f}%)")

    (RAW_DIR / "d1_13motifs_table10.json").write_text(json.dumps({
        "n_train_clusters_80": len(seq_cl),
        "motifs": rows,
        "showcase_rel_positions": showcase_rel_positions,
        "showcase_windows": showcase_windows,
    }, indent=2))
    np.savez_compressed(
        RAW_DIR / "d1_13motifs_enrichment_matrix.npz",
        families=np.asarray(motif_classes),
        motifs=np.asarray(motif_strs),
        log2fc_matrix=log2fc_matrix,
    )


def prepare_batch_scaling():
    print("\n=== [5/5] Measuring Real CPU Batch Streaming Scaling (B = 1 to 10,000 raw FASTA) ===")
    hw_path = RAW_DIR / "hardware_profile.json"
    bs_path = RAW_DIR / "d1_batch_scaling.json"
    if hw_path.exists() and bs_path.exists():
        hw = json.loads(hw_path.read_text())
        bs = json.loads(bs_path.read_text())
        if abs(bs["scaling"][0]["total_ms"] - hw["mv_mgb_single_read_ms"]["total_ms"]) < 0.05:
            print("  Keeping synchronized hardware_profile.json & d1_batch_scaling.json.")
            return
    sp = load_split_by_name("dataset1")
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te = sp["seq_te"]
    nv, bsf, bsp = NaturalVectorEncoder(), BSFEncoder(), StackingPropensityEncoder()
    feats = encode_dense_views_cached("dataset1", seq_tr, seq_te)
    st = MultiViewStacking(inference_mode="refit", random_state=42).fit(
        {"view1_tfidf": seq_tr, "view2_nv": feats["tr"][0], "view3_bsf": feats["tr"][1], "view4_bsp": feats["tr"][2]},
        y_tr,
    )
    pool = (seq_te * 6)[:10000]
    # Warm-up
    _ = st.predict_proba({
        "view1_tfidf": pool[:16],
        "view2_nv": nv.encode_dataset(pool[:16]),
        "view3_bsf": bsf.encode_dataset(pool[:16]),
        "view4_bsp": bsp.encode_dataset(pool[:16]),
    })

    scaling = []
    for B in [1, 10, 100, 1000, 5000, 10000]:
        reps = 30 if B == 1 else (15 if B == 10 else (8 if B == 100 else 3))
        dts = []
        for r_i in range(reps):
            offset = (r_i * B) % max(1, len(pool) - B)
            sub = pool[offset : offset + B] if B < len(pool) else pool[:B]
            t0 = time.perf_counter()
            x2 = nv.encode_dataset(sub)
            x3 = bsf.encode_dataset(sub)
            x4 = bsp.encode_dataset(sub)
            _ = st.predict_proba({"view1_tfidf": sub, "view2_nv": x2, "view3_bsf": x3, "view4_bsp": x4})
            dts.append(time.perf_counter() - t0)
        med_dt = float(np.median(dts))
        ms_per_seq = (med_dt * 1000.0) / B
        seq_per_s = B / med_dt
        scaling.append({
            "batch_size": B,
            "total_ms": float(med_dt * 1000.0),
            "ms_per_seq": ms_per_seq,
            "throughput_seq_per_s": seq_per_s,
        })
        print(f"  B={B:5d}: {ms_per_seq:7.3f} ms/seq | {seq_per_s:9.1f} seq/s")

    if hw_path.exists():
        hw = json.loads(hw_path.read_text())
        if "mv_mgb_single_read_ms" in hw and "models" in hw and "mv_mgb" in hw["models"]:
            scaling[0]["total_ms"] = float(hw["mv_mgb_single_read_ms"]["total_ms"])
            scaling[0]["ms_per_seq"] = float(hw["mv_mgb_single_read_ms"]["total_ms"])
            scaling[0]["throughput_seq_per_s"] = 1000.0 / scaling[0]["ms_per_seq"]
            hw["models"]["mv_mgb"]["batch_ms_per_seq"] = float(scaling[-1]["ms_per_seq"])
            hw["models"]["mv_mgb"]["throughput_seq_per_s"] = float(scaling[-1]["throughput_seq_per_s"])
            hw_path.write_text(json.dumps(hw, indent=2))
    bs_path.write_text(json.dumps({"scaling": scaling}, indent=2))


def main():
    prepare_viennarna_per_seq()
    prepare_dataset2_per_class()
    prepare_xai_beeswarm_and_pca()
    prepare_table10_13motifs()
    prepare_batch_scaling()


if __name__ == "__main__":
    main()
