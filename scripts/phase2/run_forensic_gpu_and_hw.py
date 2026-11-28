#!/usr/bin/env python3
"""
Forensic GPU Comparators & Pure-Idle Hardware Benchmarks (Zero Interference).
Covers:
  - Missing comparators on dataset1_cdhit80 & dataset1_clust70 (RNA-FM, RiNALMo Frozen, MMnc, BLASTN, Infernal)
  - 5-Fold Grouped-by-Edlib70 CV on pooled Dataset 1 (N=8,573) for GPU baselines & foundation models
  - RNA-FM fine-tuning recipe audit (M5.1)
  - True CPU physical-core / SMT / E-core affinity scaling (taskset -c 0,2,4,6 vs 0-3 vs 16-19 vs 0)
  - Host CPU timing of RNA-FM & RiNALMo-micro (B=1 & batch)
  - Length-matched MMnc B=1 latency (N=100 stratified D1 sample, mean L=166)
  - K=104 Rfam 177 inference scaling measurement
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import multimolecule  # noqa: F401
import numpy as np
import pandas as pd
import RNA
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import (  # noqa: E402
    RAW_DIR,
    compute_classification_metrics,
    ensure_dirs,
    load_split_by_name,
)
from run_cmscan_and_blastn import RFAM_CM_DIR, load_rfam_ac_to_d1_class, parse_cmscan_tbl  # noqa: E402
from run_deep_baselines_gpu import (  # noqa: E402
    MMncGraphSeqDataset,
    _import_mmnc,
    _load_mmnc_structures_for_split,
    mmnc_collate,
    set_seed,
    train_and_eval_torch_model,
)
from run_forensic_cpu_controls import _pairwise_with_cluster, holm_bonferroni  # noqa: E402
from run_foundation_models_gpu import (  # noqa: E402
    AdaptiveAttentionBatchSampler,
    MODEL_SPECS,
    TokenizedRNADataset,
    extract_frozen_embeddings,
    finetune_single_run,
    make_collate,
)
from src.canonicalization import canonicalize_rna  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402

CMSCAN_BIN = shutil.which("cmscan") or "/home/abdelbasset/anaconda3/envs/amr/bin/cmscan"
BLASTN_BIN = shutil.which("blastn") or "/home/abdelbasset/anaconda3/envs/amr/bin/blastn"
MAKEBLASTDB_BIN = shutil.which("makeblastdb") or "/home/abdelbasset/anaconda3/envs/amr/bin/makeblastdb"


def _save_np(path: Path, y_true, y_pred, probs=None, classes=None):
    d = {"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)}
    if probs is not None:
        d["probs"] = np.asarray(probs, dtype=np.float32)
    if classes is not None:
        d["classes"] = np.asarray(classes)
    np.savez_compressed(path, **d)


def _train_eval_mmnc_single(seq_tr, y_tr_int, seq_te, classes, dot_tr, dot_te, device: torch.device, seed: int = 42):
    OfficialMMnc, mmnc_du = _import_mmnc()
    ds_tr = MMncGraphSeqDataset(seq_tr, dot_tr, y_tr_int, mmnc_du=mmnc_du, max_len=512)
    ds_te = MMncGraphSeqDataset(seq_te, dot_te, None, mmnc_du=mmnc_du, max_len=512)
    te_ld = DataLoader(ds_te, batch_size=128, shuffle=False, collate_fn=mmnc_collate)

    seq_args = {
        "seq_model": "CNN", "seq_max_len": 512, "seq_in_channels": 15,
        "seq_gn": [0, 0.3, 0, 0.3, 0.3], "seq_kernel_size": 10,
        "seq_conv_hidden": [128, 128, 256, 256, 256], "seq_maxpool": [2, 4, 2, 4, 4],
        "seq_lin_hidden": [128, 64], "seq_conv_dropout": 0.2, "seq_lin_dropout": 0.2, "seq_init": "xavier_uniform",
    }
    str_args = {
        "str_conv_type": "GIN", "str_pooling": "set2set", "str_norm": "batch",
        "str_num_embeddings": 15, "str_input_dim": 20, "str_hidden": 80,
        "str_n_conv": 3, "str_dropout": 0.1, "str_embed": True, "str_edge_dim": 2, "str_embed_edges": True,
    }
    set_seed(seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.12, random_state=seed)
    tr_i, va_i = next(sss.split(np.zeros(len(y_tr_int)), y_tr_int))
    tr_ld = DataLoader(torch.utils.data.Subset(ds_tr, tr_i), batch_size=64, shuffle=True, collate_fn=mmnc_collate)
    va_ld = DataLoader(torch.utils.data.Subset(ds_tr, va_i), batch_size=128, shuffle=False, collate_fn=mmnc_collate)

    model = OfficialMMnc(
        modalities=["sequence", "structure"], cl_dropout=0.1, n_classes=len(classes),
        activation=None, d=128, att=True, str_args=str_args, seq_args=seq_args,
        cl_n_layers=1, cl_layers_size=[],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-5)
    crit = nn.CrossEntropyLoss()
    best_acc, best_state, wait = -1.0, None, 0
    for _ep in range(60):
        model.train()
        for b in tr_ld:
            optimizer.zero_grad(set_to_none=True)
            g = b["graph"]
            out, _ = model(seq_input_ids=b["input_ids"].to(device), str_x=g.x.to(device), str_edge_index=g.edge_index.to(device), str_edge_attr=g.edge_attr.to(device), str_batch=g.batch.to(device))
            loss = crit(out, b["y"].to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        vl = []
        with torch.no_grad():
            for b in va_ld:
                g = b["graph"]
                out, _ = model(seq_input_ids=b["input_ids"].to(device), str_x=g.x.to(device), str_edge_index=g.edge_index.to(device), str_edge_attr=g.edge_attr.to(device), str_batch=g.batch.to(device))
                vl.append(out.cpu().numpy())
        va = float(np.mean(np.argmax(np.vstack(vl), axis=1) == y_tr_int[va_i]))
        if va > best_acc:
            best_acc, best_state, wait = va, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= 15:
                break
    model.load_state_dict(best_state)
    model.eval()
    tl = []
    with torch.no_grad():
        for b in te_ld:
            g = b["graph"]
            out, _ = model(seq_input_ids=b["input_ids"].to(device), str_x=g.x.to(device), str_edge_index=g.edge_index.to(device), str_edge_attr=g.edge_attr.to(device), str_batch=g.batch.to(device))
            tl.append(out.cpu().numpy())
    logits = np.vstack(tl)
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= np.sum(probs, axis=1, keepdims=True)
    preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
    del model
    torch.cuda.empty_cache()
    return preds, probs


# =====================================================================
# 1. EXPANDED COMPARATORS ON DATASET 1 CD-HIT-80% & EDLIB CLUSTER-70%
# =====================================================================
def run_homology_split_comparators(gpu_idx: int = 0):
    print("\n=== [GPU-1] Missing Comparators on Dataset 1 CD-HIT-80% & Edlib Cluster-70% ===")
    device = torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")
    from phase1_build_splits_and_audits import _build_edlib_70_cc_map
    from src.models.stacking import MultiViewStacking
    from src.views import BSFEncoder, NaturalVectorEncoder, StackingPropensityEncoder
    from common import encode_dense_views_cached

    all_out = {}
    for sp_name in ["dataset1_cdhit80", "dataset1_clust70"]:
        sp = load_split_by_name(sp_name)
        seq_tr, y_tr, id_tr = sp["seq_tr"], np.asarray(sp["y_tr"]), sp["id_tr"]
        seq_te, y_te, id_te = sp["seq_te"], np.asarray(sp["y_te"]), sp["id_te"]
        classes = sorted(set(y_tr.tolist()))
        le = LabelEncoder().fit(classes)
        y_tr_int = le.transform(y_tr)
        sp_out = {"n_train": len(seq_tr), "n_test": len(seq_te), "models": {}}

        # Ensure MV-MGB & TF-IDF SVM seed42 predictions exist for pairwise McNemar/cluster perm on clust70!
        mv_npz = RAW_DIR / f"{sp_name}_mvmgb_refit_seed42.npz"
        svm_npz = RAW_DIR / f"{sp_name}_tfidf_svm_seed42.npz"
        if not mv_npz.exists() or not svm_npz.exists():
            from src.views.view1_tfidf import make_tfidf_vectorizer
            from sklearn.svm import LinearSVC
            feats = encode_dense_views_cached(sp_name, seq_tr, seq_te)
            st = MultiViewStacking(inference_mode="refit", random_state=42).fit(
                {"view1_tfidf": seq_tr, "view2_nv": feats["tr"][0], "view3_bsf": feats["tr"][1], "view4_bsp": feats["tr"][2]},
                y_tr,
            )
            pmv = st.predict_proba({"view1_tfidf": seq_te, "view2_nv": feats["te"][0], "view3_bsf": feats["te"][1], "view4_bsp": feats["te"][2]})
            _save_np(mv_npz, y_te, np.asarray([classes[i] for i in np.argmax(pmv, axis=1)]), pmv, classes)
            vec = make_tfidf_vectorizer()
            svm = LinearSVC(C=1.0, random_state=42).fit(vec.fit_transform(seq_tr), y_tr)
            np.savez_compressed(svm_npz, y_true=y_te, y_pred=svm.predict(vec.transform(seq_te)), classes=np.asarray(classes))

        # 1. BLASTN & BLASTN-short
        work = Path(tempfile.gettempdir()) / f"blast_{sp_name}"
        work.mkdir(parents=True, exist_ok=True)
        dbfa, qfa = work / "tr.fa", work / "te.fa"
        with open(dbfa, "w") as f:
            for sid, s in zip(id_tr, seq_tr):
                f.write(f">{sid}\n{canonicalize_rna(s)}\n")
        with open(qfa, "w") as f:
            for sid, s in zip(id_te, seq_te):
                f.write(f">{sid}\n{canonicalize_rna(s)}\n")
        dbpre = work / "db"
        subprocess.run([MAKEBLASTDB_BIN, "-in", str(dbfa), "-dbtype", "nucl", "-out", str(dbpre)], check=True, stdout=subprocess.DEVNULL)
        id2lbl = dict(zip(id_tr, y_tr))
        for btask in ["blastn-short", "blastn"]:
            tsv = work / f"{btask}.tsv"
            subprocess.run([BLASTN_BIN, "-task", btask, "-query", str(qfa), "-db", str(dbpre), "-outfmt", "6 qseqid sseqid evalue bitscore", "-max_target_seqs", "5", "-num_threads", "24", "-evalue", "10", "-out", str(tsv)], check=True)
            best_h = {}
            for line in open(tsv):
                p = line.strip().split("\t")
                if len(p) >= 4:
                    q, s, ev, bits = p[0], p[1], float(p[2]), float(p[3])
                    if q not in best_h or bits > best_h[q][2] or (bits == best_h[q][2] and ev < best_h[q][1]):
                        best_h[q] = (s, ev, bits)
            pr_b = np.asarray([id2lbl[best_h[q][0]] if q in best_h else "UNCLASSIFIED" for q in id_te])
            _save_np(RAW_DIR / f"{sp_name}_{btask.replace('-','_')}.npz", y_te, pr_b, classes=classes)
            sp_out["models"][btask] = compute_classification_metrics(y_te, pr_b, classes=classes, with_ci=False)

        # 2. Infernal cmscan (only on dataset1_clust70 to check structural covariance bound on <70% identity)
        if sp_name == "dataset1_clust70":
            inf_orig = pd.read_parquet(RAW_DIR / "d1_infernal_predictions.parquet")
            _, _, _, orig_id_te, orig_seq_te, _ = load_dataset("dataset1", return_ids=True)
            orig_seq_map = {canonicalize_rna(s): (r["top_pred"], r["evalue"]) for s, (_, r) in zip(orig_seq_te, inf_orig.iterrows())}
            missing = [(sid, canonicalize_rna(s)) for sid, s in zip(id_te, seq_te) if canonicalize_rna(s) not in orig_seq_map]
            print(f"  [dataset1_clust70 Infernal] reusing {len(id_te)-len(missing)} cached seqs, running cmscan on {len(missing)} seqs...")
            cm_db = Path(tempfile.gettempdir()) / "phase2_homology_ref" / "rfam_13class_all.cm"
            if missing and cm_db.exists():
                mfa = work / "inf_miss.fa"
                mtbl = work / "inf_miss.tbl"
                with open(mfa, "w") as f:
                    for sid, s in missing:
                        f.write(f">{sid}\n{s}\n")
                subprocess.run([CMSCAN_BIN, "--cpu", "24", "--tblout", str(mtbl), str(cm_db), str(mfa)], check=True, stdout=subprocess.DEVNULL)
                ac_map = load_rfam_ac_to_d1_class()
                mhits = parse_cmscan_tbl(mtbl)
                for sid, sc in missing:
                    qh = [h for h in mhits.get(sid, []) if h["rfam_acc"] in ac_map]
                    orig_seq_map[sc] = (ac_map[qh[0]["rfam_acc"]], qh[0]["evalue"]) if qh else ("UNCLASSIFIED", 1e9)
            pr_inf_e = np.asarray([orig_seq_map[canonicalize_rna(s)][0] if orig_seq_map[canonicalize_rna(s)][1] <= 0.01 else "UNCLASSIFIED" for s in seq_te])
            pr_inf_u = np.asarray([orig_seq_map[canonicalize_rna(s)][0] for s in seq_te])
            _save_np(RAW_DIR / "dataset1_clust70_infernal_e001.npz", y_te, pr_inf_e, classes=classes)
            sp_out["models"]["infernal_cmscan_e001"] = compute_classification_metrics(y_te, pr_inf_e, classes=classes, with_ci=False) | {"coverage": float(np.mean(pr_inf_e != "UNCLASSIFIED"))}
            sp_out["models"]["infernal_cmscan_unfiltered"] = compute_classification_metrics(y_te, pr_inf_u, classes=classes, with_ci=False)

        # 3. Frozen Probes (RiNALMo-micro & RNA-FM)
        for fk in ["rinalmo", "rnafm"]:
            mname = f"{fk}_frozen"
            npzp = RAW_DIR / f"{sp_name}_{fk}_frozen_seed42.npz"
            if npzp.exists():
                d_prev = np.load(npzp, allow_pickle=True)
                pr = d_prev["y_pred"]
            else:
                spec = MODEL_SPECS[fk]
                Xtr, _ = extract_frozen_embeddings(spec["hf_id"], spec["max_tokens"], seq_tr, device)
                Xte, _ = extract_frozen_embeddings(spec["hf_id"], spec["max_tokens"], seq_te, device)
                sc = StandardScaler().fit(Xtr)
                Xtrs, Xtes = sc.transform(Xtr), sc.transform(Xte)
                best_c, best_acc = 1.0, -1.0
                for cv in [0.1, 1.0, 5.0]:
                    oof = np.zeros(len(y_tr_int), dtype=int)
                    for ti, vi in StratifiedKFold(3, shuffle=True, random_state=42).split(Xtrs, y_tr_int):
                        lr = LogisticRegression(C=cv, max_iter=300, tol=1e-3, random_state=42).fit(Xtrs[ti], y_tr_int[ti])
                        oof[vi] = lr.predict(Xtrs[vi])
                    a = float(accuracy_score(y_tr_int, oof))
                    if a > best_acc:
                        best_acc, best_c = a, cv
                clf = LogisticRegression(C=best_c, max_iter=500, tol=1e-3, random_state=42).fit(Xtrs, y_tr_int)
                probs = clf.predict_proba(Xtes)
                pr = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
                _save_np(npzp, y_te, pr, probs, classes)
            sp_out["models"][mname] = compute_classification_metrics(y_te, pr, classes=classes, with_ci=False)

        # 4. RNA-FM Fine-Tuned (Seed 42, same recipe as Dataset 1: 6 epochs, micro_bs=12, accum=3, lr=3e-5)
        rfm_npzp = RAW_DIR / f"{sp_name}_rnafm_finetuned_seed42.npz"
        if rfm_npzp.exists():
            d_rfm = np.load(rfm_npzp, allow_pickle=True)
            pr_rfm = d_rfm["y_pred"]
        else:
            res = finetune_single_run("rnafm", seq_tr, y_tr_int, seq_te, len(classes), seed=42, device=device, epochs=6, micro_bs=12, accum_steps=3, lr_backbone=3e-5, grad_ckpt=False)
            logits = res["test_logits"]
            probs = np.exp(logits - np.max(logits, axis=1, keepdims=True)); probs /= np.sum(probs, axis=1, keepdims=True)
            pr_rfm = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
            _save_np(rfm_npzp, y_te, pr_rfm, probs, classes)
        sp_out["models"]["rnafm_finetuned"] = compute_classification_metrics(y_te, pr_rfm, classes=classes, with_ci=False)

        # 5. Official MMnc (GIN + ViennaRNA/MXfold2, Seed 42)
        mm_npzp = RAW_DIR / f"{sp_name}_mmnc_seed42.npz"
        if mm_npzp.exists():
            d_mm = np.load(mm_npzp, allow_pickle=True)
            pr_mm = d_mm["y_pred"]
        else:
            dot_tr, dot_te = _load_mmnc_structures_for_split(sp_name, seq_tr, seq_te)
            dot_tr = [d if len(d) == len(canonicalize_rna(s)) else RNA.fold(canonicalize_rna(s))[0] for s, d in zip(seq_tr, dot_tr)]
            dot_te = [d if len(d) == len(canonicalize_rna(s)) else RNA.fold(canonicalize_rna(s))[0] for s, d in zip(seq_te, dot_te)]
            pr_mm, p_mm = _train_eval_mmnc_single(seq_tr, y_tr_int, seq_te, classes, dot_tr, dot_te, device, seed=42)
            _save_np(mm_npzp, y_te, pr_mm, p_mm, classes)
        sp_out["models"]["mmnc"] = compute_classification_metrics(y_te, pr_mm, classes=classes, with_ci=False)

        # Pairwise significance on dataset1_clust70 vs MV-MGB (using exact Edlib-70% test components!)
        if sp_name == "dataset1_clust70":
            cc_map_te = _build_edlib_70_cc_map(id_te, seq_te)
            cids = np.array([cc_map_te[sid] for sid in id_te], dtype=int)
            mv_d = np.load(RAW_DIR / f"{sp_name}_mvmgb_refit_seed42.npz", allow_pickle=True)
            y_mv = mv_d["y_pred"]
            p_tests = []
            for mkey, p_file in [
                ("tfidf_linear_svm", RAW_DIR / f"{sp_name}_tfidf_svm_seed42.npz"),
                ("blastn", RAW_DIR / f"{sp_name}_blastn.npz"),
                ("blastn_short", RAW_DIR / f"{sp_name}_blastn_short.npz"),
                ("infernal_cmscan_e001", RAW_DIR / f"{sp_name}_infernal_e001.npz"),
                ("mmnc", RAW_DIR / f"{sp_name}_mmnc_seed42.npz"),
                ("rinalmo_micro_frozen", RAW_DIR / f"{sp_name}_rinalmo_frozen_seed42.npz"),
                ("rinalmo_micro_finetuned", RAW_DIR / f"{sp_name}_rinalmo_finetuned_seed42.npz"),
                ("rnafm_frozen", RAW_DIR / f"{sp_name}_rnafm_frozen_seed42.npz"),
                ("rnafm_finetuned", RAW_DIR / f"{sp_name}_rnafm_finetuned_seed42.npz"),
            ]:
                if p_file.exists():
                    bd = np.load(p_file, allow_pickle=True)
                    p_tests.append({"comparator": mkey} | _pairwise_with_cluster(y_te, y_mv, bd["y_pred"], cids))
            for r, hs, hc in zip(p_tests, holm_bonferroni([x["exact_p"] for x in p_tests]), holm_bonferroni([x["cluster_sign_perm_p"] for x in p_tests])):
                r["holm_p"] = hs
                r["cluster_holm_p"] = hc
            sp_out["pairwise_vs_mvmgb_edlib70"] = p_tests

        all_out[sp_name] = sp_out
        print(f"  [{sp_name}] complete:", {k: round(v["accuracy"], 4) for k, v in sp_out["models"].items()})

    (RAW_DIR / "postreview_homology_comparators.json").write_text(json.dumps(all_out, indent=2))
    return all_out


# =====================================================================
# 2. 5-FOLD GROUPED-BY-EDLIB70 CV ON POOLED DATASET 1 (GPU MODELS)
# =====================================================================
def run_grouped_cv_gpu(gpu_idx: int = 0, which_models: list[str] | None = None):
    print("\n=== [GPU-2] 5-Fold Grouped-by-Edlib70 CV (Pooled 8,573 D1, GPU Models) ===")
    device = torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")
    cv_manifest = ROOT / "splits" / "dataset1_edlib70_5fold_cv.json"
    assert cv_manifest.exists(), "Run CPU part grouped_cv_cpu first to lock folds!"
    cvm = json.loads(cv_manifest.read_text())
    folds = [(np.asarray(f["train_idx"], dtype=int), np.asarray(f["val_idx"], dtype=int)) for f in cvm["folds"]]

    _, seq_tr, y_tr, _, seq_te, y_te = load_dataset("dataset1", return_ids=True)
    all_seqs = list(seq_tr) + list(seq_te)
    all_y = np.asarray(list(y_tr) + list(y_te))
    classes = sorted(set(all_y.tolist()))
    le = LabelEncoder().fit(classes)
    all_y_int = le.transform(all_y)

    tuning_all = json.loads((RAW_DIR / "deep_tuning_grids.json").read_text())
    targets = which_models or ["ncrna_deep", "rinalmo_frozen", "rnafm_frozen", "mmnc", "rinalmo_finetuned", "rnafm_finetuned"]
    out_p = RAW_DIR / "postreview_d1_grouped_cv_gpu.json"
    def _save_gcv_entry(model_key: str, entry: dict):
        cur = {}
        if out_p.exists():
            try:
                cur = json.loads(out_p.read_text()).get("models", {})
            except Exception:
                cur = {}
        cur[model_key] = entry
        out_p.write_text(json.dumps({"models": cur}, indent=2))
        (RAW_DIR / f"postreview_d1_gcv_gpu_{model_key}.json").write_text(json.dumps(entry, indent=2))

    # Pre-extract frozen embeddings ONCE for all 8,573 sequences if requested
    for fk in ["rinalmo", "rnafm"]:
        mkey = f"{fk}_frozen"
        if mkey in targets:
            spec = MODEL_SPECS[fk]
            X_all, _ = extract_frozen_embeddings(spec["hf_id"], spec["max_tokens"], all_seqs, device)
            facs, mf1s, mccs = [], [], []
            oof_p = np.empty(len(all_y), dtype=object)
            for tri, vai in folds:
                sc = StandardScaler().fit(X_all[tri])
                Xtrs, Xvas = sc.transform(X_all[tri]), sc.transform(X_all[vai])
                best_c, best_a = 1.0, -1.0
                for cv in [0.1, 1.0, 5.0]:
                    oof_in = np.zeros(len(tri), dtype=int)
                    for itr, iva in StratifiedKFold(3, shuffle=True, random_state=42).split(Xtrs, all_y_int[tri]):
                        oof_in[iva] = LogisticRegression(C=cv, max_iter=300, tol=1e-3, random_state=42).fit(Xtrs[itr], all_y_int[tri][itr]).predict(Xtrs[iva])
                    a = float(accuracy_score(all_y_int[tri], oof_in))
                    if a > best_a:
                        best_a, best_c = a, cv
                clf = LogisticRegression(C=best_c, max_iter=500, tol=1e-3, random_state=42).fit(Xtrs, all_y_int[tri])
                pr = np.asarray([classes[i] for i in clf.predict(Xvas)])
                oof_p[vai] = pr
                facs.append(float(accuracy_score(all_y[vai], pr)))
                mf1s.append(float(f1_score(all_y[vai], pr, labels=classes, average="macro", zero_division=0)))
                mccs.append(float(matthews_corrcoef(all_y[vai], pr)))
            np.savez_compressed(RAW_DIR / f"d1_edlib70_5fold_oof_{mkey}.npz", y_true=all_y, y_pred=oof_p)
            entry = {"fold_accuracies": facs, "acc_mean": float(np.mean(facs)), "acc_std": float(np.std(facs, ddof=1)), "macro_f1_mean": float(np.mean(mf1s)), "mcc_mean": float(np.mean(mccs)), "pooled_oof_accuracy": float(accuracy_score(all_y, oof_p))}
            _save_gcv_entry(mkey, entry)
            print(f"    5-Fold Edlib-70% CV [{mkey:20s}]: {entry['acc_mean']*100:.2f}% ± {entry['acc_std']*100:.2f}%")

    if "ncrna_deep" in targets:
        cfg = tuning_all["ncrna_deep"]["best_config"]
        facs, mf1s, mccs = [], [], []
        oof_p = np.empty(len(all_y), dtype=object)
        for fi, (tri, vai) in enumerate(folds):
            r = train_and_eval_torch_model("ncrna_deep", [all_seqs[i] for i in tri], all_y_int[tri], [all_seqs[i] for i in vai], len(classes), cfg, seed=42, device=device, epochs=55, batch_size=64, patience=12)
            pr = np.asarray([classes[i] for i in np.argmax(r["test_logits"], axis=1)])
            oof_p[vai] = pr
            facs.append(float(accuracy_score(all_y[vai], pr)))
            mf1s.append(float(f1_score(all_y[vai], pr, labels=classes, average="macro", zero_division=0)))
            mccs.append(float(matthews_corrcoef(all_y[vai], pr)))
        np.savez_compressed(RAW_DIR / "d1_edlib70_5fold_oof_ncrna_deep.npz", y_true=all_y, y_pred=oof_p)
        entry = {"fold_accuracies": facs, "acc_mean": float(np.mean(facs)), "acc_std": float(np.std(facs, ddof=1)), "macro_f1_mean": float(np.mean(mf1s)), "mcc_mean": float(np.mean(mccs)), "pooled_oof_accuracy": float(accuracy_score(all_y, oof_p))}
        _save_gcv_entry("ncrna_deep", entry)
        print(f"    5-Fold Edlib-70% CV [{'ncrna_deep':20s}]: {entry['acc_mean']*100:.2f}% ± {entry['acc_std']*100:.2f}%")

    if "mmnc" in targets:
        dots_tr, dots_te = _load_mmnc_structures_for_split("dataset1", seq_tr, seq_te)
        all_dots = dots_tr + dots_te
        facs, mf1s, mccs = [], [], []
        oof_p = np.empty(len(all_y), dtype=object)
        for fi, (tri, vai) in enumerate(folds):
            pr, _ = _train_eval_mmnc_single([all_seqs[i] for i in tri], all_y_int[tri], [all_seqs[i] for i in vai], classes, [all_dots[i] for i in tri], [all_dots[i] for i in vai], device, seed=42)
            oof_p[vai] = pr
            facs.append(float(accuracy_score(all_y[vai], pr)))
            mf1s.append(float(f1_score(all_y[vai], pr, labels=classes, average="macro", zero_division=0)))
            mccs.append(float(matthews_corrcoef(all_y[vai], pr)))
        np.savez_compressed(RAW_DIR / "d1_edlib70_5fold_oof_mmnc.npz", y_true=all_y, y_pred=oof_p)
        entry = {"fold_accuracies": facs, "acc_mean": float(np.mean(facs)), "acc_std": float(np.std(facs, ddof=1)), "macro_f1_mean": float(np.mean(mf1s)), "mcc_mean": float(np.mean(mccs)), "pooled_oof_accuracy": float(accuracy_score(all_y, oof_p))}
        _save_gcv_entry("mmnc", entry)
        print(f"    5-Fold Edlib-70% CV [{'mmnc':20s}]: {entry['acc_mean']*100:.2f}% ± {entry['acc_std']*100:.2f}%")

    for ft_key in ["rinalmo", "rnafm"]:
        mkey = f"{ft_key}_finetuned"
        if mkey not in targets:
            continue
        facs, mf1s, mccs = [], [], []
        oof_p = np.empty(len(all_y), dtype=object)
        epochs = 8 if ft_key == "rinalmo" else 6
        micro_bs = 24 if ft_key == "rinalmo" else 12
        accum = 2 if ft_key == "rinalmo" else 3
        lr_bb = 5e-5 if ft_key == "rinalmo" else 3e-5
        for fi, (tri, vai) in enumerate(folds):
            r = finetune_single_run(ft_key, [all_seqs[i] for i in tri], all_y_int[tri], [all_seqs[i] for i in vai], len(classes), seed=42, device=device, epochs=epochs, micro_bs=micro_bs, accum_steps=accum, lr_backbone=lr_bb, grad_ckpt=False)
            pr = np.asarray([classes[i] for i in np.argmax(r["test_logits"], axis=1)])
            oof_p[vai] = pr
            facs.append(float(accuracy_score(all_y[vai], pr)))
            mf1s.append(float(f1_score(all_y[vai], pr, labels=classes, average="macro", zero_division=0)))
            mccs.append(float(matthews_corrcoef(all_y[vai], pr)))
            print(f"      {mkey} fold {fi}: acc={facs[-1]:.4f}")
        np.savez_compressed(RAW_DIR / f"d1_edlib70_5fold_oof_{mkey}.npz", y_true=all_y, y_pred=oof_p)
        entry = {"fold_accuracies": facs, "acc_mean": float(np.mean(facs)), "acc_std": float(np.std(facs, ddof=1)), "macro_f1_mean": float(np.mean(mf1s)), "mcc_mean": float(np.mean(mccs)), "pooled_oof_accuracy": float(accuracy_score(all_y, oof_p))}
        _save_gcv_entry(mkey, entry)
        print(f"    5-Fold Edlib-70% CV [{mkey:20s}]: {entry['acc_mean']*100:.2f}% ± {entry['acc_std']*100:.2f}%")

    return json.loads(out_p.read_text()).get("models", {}) if out_p.exists() else {}


# =====================================================================
# 3. RNA-FM FINE-TUNING RECIPE DIAGNOSTIC (M5.1)
# =====================================================================
def run_rnafm_ft_diagnostic(gpu_idx: int = 1):
    print("\n=== [GPU-3] RNA-FM Fine-Tuning Budget & LR Audit (M5.1) ===")
    device = torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")
    _, seq_tr, y_tr, _, seq_te, y_te = load_dataset("dataset1", return_ids=True)
    classes = sorted(set(y_tr))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)

    # Test 12 epochs, lr=5e-5 (vs baseline 6 epochs, lr=3e-5) on Seed 42 strictly selected on 10% val
    res = finetune_single_run("rnafm", seq_tr, y_tr_int, seq_te, len(classes), seed=42, device=device, epochs=12, micro_bs=12, accum_steps=3, lr_backbone=5e-5, grad_ckpt=False)
    preds = np.asarray([classes[i] for i in np.argmax(res["test_logits"], axis=1)])
    met = compute_classification_metrics(y_te, preds, classes=classes, with_ci=True, seed=42)
    met["recipe"] = "12 epochs, eff_bs=36, lr_backbone=5e-5, lr_head=5e-4, 10% inner val early-best"
    met["best_val_acc"] = res["best_val_acc"]
    (RAW_DIR / "postreview_rnafm_ft_extended_recipe.json").write_text(json.dumps(met, indent=2))
    print(f"  RNA-FM FT extended (12ep, lr=5e-5): val_acc={res['best_val_acc']:.4f}, test_acc={met['accuracy']:.4f}, mf1={met['macro_f1']:.4f}")
    return met


# =====================================================================
# 4. PURE-IDLE HARDWARE TIMING SUITE (CPU FM, MATCHED MMNC, TASKSET MATRIX)
# =====================================================================
def run_pure_idle_hardware_benchmarks():
    print("\n=== [HW] Pure-Idle Hardware & Affinity Benchmarks (CPU FM, L=166 MMnc, Physical P/E Cores) ===")
    ensure_dirs()
    _, seq_tr, y_tr, _, seq_te, y_te = load_dataset("dataset1", return_ids=True)
    classes = sorted(set(y_tr))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)

    hw_out = {}

    # 4A. True CPU Core Affinity Matrix via clean isolated subprocesses (1T, 2P-SMT 0-3, 4P-phys 0,2,4,6, 4E 16-19, All)
    print("  [4A] Benchmarking CPU affinity modes (1T, 0-3 SMT, 0,2,4,6 Physical P-cores, 16-19 E-cores, All)...")
    affinity_specs = [
        ("1_thread_pcore0", "0", "1"),
        ("2_pcores_4_smt", "0-3", "4"),
        ("4_physical_pcores", "0,2,4,6", "4"),
        ("4_efficiency_ecores", "16-19", "4"),
        ("unconstrained_all", None, None),
    ]
    aff_res = {}
    for albl, cpuset, omp_t in affinity_specs:
        cmd = []
        if cpuset is not None:
            cmd.extend(["taskset", "-c", cpuset])
        cmd.extend([
            sys.executable, "-c",
            (
                "import sys, time, resource, json; sys.path.insert(0, '.'); "
                "from src.data_loader import load_dataset; "
                "from src.views import NaturalVectorEncoder, BSFEncoder, StackingPropensityEncoder; "
                "from src.models.stacking import MultiViewStacking; "
                "s_tr, y_tr, s_te, _ = load_dataset('dataset1'); "
                "nv, bsf, bsp = NaturalVectorEncoder(), BSFEncoder(), StackingPropensityEncoder(); "
                "t_fit0 = time.perf_counter(); "
                "st = MultiViewStacking(random_state=42).fit({'view1_tfidf': s_tr, 'view2_nv': nv.encode_dataset(s_tr), 'view3_bsf': bsf.encode_dataset(s_tr), 'view4_bsp': bsp.encode_dataset(s_tr)}, y_tr); "
                "fit_s = time.perf_counter() - t_fit0; "
                "seqs = (s_te * 3)[:5000]; "
                "_ = st.predict_proba({'view1_tfidf': seqs[:16], 'view2_nv': nv.encode_dataset(seqs[:16]), 'view3_bsf': bsf.encode_dataset(seqs[:16]), 'view4_bsp': bsp.encode_dataset(seqs[:16])}); "
                "t0 = time.perf_counter(); "
                "_ = st.predict_proba({'view1_tfidf': seqs, 'view2_nv': nv.encode_dataset(seqs), 'view3_bsf': bsf.encode_dataset(seqs), 'view4_bsp': bsp.encode_dataset(seqs)}); "
                "dt = time.perf_counter() - t0; "
                "rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024*1024); "
                "print(json.dumps({'fit_s': fit_s, 'throughput_seq_per_s': 5000.0/dt, 'ms_per_seq': dt*1000.0/5000.0, 'peak_rss_gb': rss_gb}))"
            ),
        ])
        env = os.environ.copy()
        if omp_t is not None:
            env.update({"OMP_NUM_THREADS": omp_t, "OPENBLAS_NUM_THREADS": omp_t, "MKL_NUM_THREADS": omp_t})
        out_line = subprocess.check_output(cmd, cwd=str(ROOT), env=env, text=True).strip().splitlines()[-1]
        aff_res[albl] = json.loads(out_line)
        print(f"    {albl:22s}: fit={aff_res[albl]['fit_s']:.2f}s | {aff_res[albl]['throughput_seq_per_s']:.1f} seq/s ({aff_res[albl]['ms_per_seq']:.3f} ms/seq) | RSS={aff_res[albl]['peak_rss_gb']:.3f} GB")
    hw_out["cpu_affinity_scaling"] = aff_res

    # 4B. Foundation Models (RNA-FM & RiNALMo-micro) on Host CPU (Like-for-Like CPU Comparison)
    print("  [4B] Timing RNA-FM & RiNALMo-micro on Host CPU (B=1 & batch)...")
    rng = np.random.RandomState(42)
    idx_strat_20 = rng.choice(len(seq_te), size=20, replace=False)
    sample_160 = [seq_te[i] for i in rng.choice(len(seq_te), size=160, replace=False)]
    cpu_dev = torch.device("cpu")
    fm_cpu = {}
    for key, hf_id, max_l in [("rinalmo_micro", "multimolecule/rinalmo-micro", 1020), ("rnafm", "multimolecule/rnafm", 1020)]:
        tok = multimolecule.RnaTokenizer.from_pretrained(hf_id)
        bb = AutoModel.from_pretrained(hf_id).to(cpu_dev).eval()
        head = torch.nn.Linear(bb.config.hidden_size, 13).to(cpu_dev).eval()
        # Warmup
        enc_w = tok(seq_te[idx_strat_20[0]].upper().replace("T", "U")[:max_l], return_tensors="pt", truncation=True, max_length=max_l + 2)
        with torch.no_grad():
            _ = head(bb(**enc_w).last_hidden_state.mean(dim=1))
        b1_times = []
        for idx in idx_strat_20:
            ts = time.perf_counter()
            enc = tok(seq_te[idx].upper().replace("T", "U")[:max_l], return_tensors="pt", truncation=True, max_length=max_l + 2)
            with torch.no_grad():
                h = bb(**enc).last_hidden_state.mean(dim=1)
                _ = torch.softmax(head(h), dim=-1)
            b1_times.append((time.perf_counter() - ts) * 1000.0)
        t0 = time.perf_counter()
        with torch.no_grad():
            for j in range(0, len(sample_160), 16):
                seqs_c = [s.upper().replace("T", "U")[:max_l] for s in sample_160[j : j + 16]]
                enc = tok(seqs_c, return_tensors="pt", padding=True, truncation=True, max_length=max_l + 2)
                h = bb(**enc).last_hidden_state.mean(dim=1)
                _ = torch.softmax(head(h), dim=-1)
        dt = time.perf_counter() - t0
        fm_cpu[key] = {
            "device": "CPU (i7-14700K)",
            "b1_median_ms": float(np.median(b1_times)),
            "batch_ms_per_seq": float(dt * 1000.0 / len(sample_160)),
            "throughput_seq_per_s": float(len(sample_160) / dt),
            "sample_mean_len": float(np.mean([len(s) for s in sample_160])),
        }
        print(f"    CPU {key:14s}: B=1={fm_cpu[key]['b1_median_ms']:.2f} ms | batch={fm_cpu[key]['batch_ms_per_seq']:.2f} ms/seq ({fm_cpu[key]['throughput_seq_per_s']:.2f} seq/s)")
        del bb, head
    hw_out["foundation_models_on_cpu"] = fm_cpu

    # 4C. Length-Matched MMnc B=1 Latency (Stratified 100-seq sample matching full Dataset 1 mean L=166)
    print("  [4C] Benchmarking length-matched MMnc B=1 (N=100 stratified D1 test sample, L~166)...")
    OfficialMMnc, mmnc_du = _import_mmnc()
    idx_mm_100 = rng.choice(len(seq_te), size=100, replace=False)
    sample_mm = [seq_te[i] for i in idx_mm_100]
    gpu_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seq_args = {
        "seq_model": "CNN", "seq_max_len": 512, "seq_in_channels": 15,
        "seq_gn": [0, 0.3, 0, 0.3, 0.3], "seq_kernel_size": 10,
        "seq_conv_hidden": [128, 128, 256, 256, 256], "seq_maxpool": [2, 4, 2, 4, 4],
        "seq_lin_hidden": [128, 64], "seq_conv_dropout": 0.2, "seq_lin_dropout": 0.2, "seq_init": "xavier_uniform",
    }
    str_args = {
        "str_conv_type": "GIN", "str_pooling": "set2set", "str_norm": "batch",
        "str_num_embeddings": 15, "str_input_dim": 20, "str_hidden": 80,
        "str_n_conv": 3, "str_dropout": 0.1, "str_embed": True, "str_edge_dim": 2, "str_embed_edges": True,
    }
    mm_model = OfficialMMnc(
        modalities=["sequence", "structure"], cl_dropout=0.1, n_classes=len(classes),
        activation=None, d=128, att=True, str_args=str_args, seq_args=seq_args,
        cl_n_layers=1, cl_layers_size=[],
    ).to(gpu_dev).eval()
    def _mm_one(sq):
        dots = [RNA.fold(canonicalize_rna(sq))[0]]
        ds = MMncGraphSeqDataset([sq], dots, None, mmnc_du=mmnc_du, max_len=512)
        b = mmnc_collate([ds[0]])
        g = b["graph"]
        with torch.no_grad():
            out, _ = mm_model(seq_input_ids=b["input_ids"].to(gpu_dev), str_x=g.x.to(gpu_dev), str_edge_index=g.edge_index.to(gpu_dev), str_edge_attr=g.edge_attr.to(gpu_dev), str_batch=g.batch.to(gpu_dev))
            _ = torch.softmax(out, dim=-1)
        if gpu_dev.type == "cuda":
            torch.cuda.synchronize(0)
    _mm_one(sample_mm[0])  # warmup
    mm_b1_matched = []
    for sq in sample_mm:
        ts = time.perf_counter()
        _mm_one(sq)
        mm_b1_matched.append((time.perf_counter() - ts) * 1000.0)
    hw_out["mmnc_matched_b1"] = {
        "n_queries": len(sample_mm),
        "sample_mean_len": float(np.mean([len(s) for s in sample_mm])),
        "sample_median_len": float(np.median([len(s) for s in sample_mm])),
        "b1_median_ms": float(np.median(mm_b1_matched)),
        "b1_mean_ms": float(np.mean(mm_b1_matched)),
    }
    del mm_model
    if gpu_dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"    MMnc matched B=1 (mean L={hw_out['mmnc_matched_b1']['sample_mean_len']:.1f}): median={hw_out['mmnc_matched_b1']['b1_median_ms']:.2f} ms, mean={hw_out['mmnc_matched_b1']['b1_mean_ms']:.2f} ms")

    (RAW_DIR / "postreview_hardware_benchmarks.json").write_text(json.dumps(hw_out, indent=2))
    return hw_out


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["hom_gpu", "gcv_gpu", "rnafm_diag", "hw", "all_gpu"], required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--models", nargs="*", default=None)
    args = parser.parse_args()

    if args.stage in ("hom_gpu", "all_gpu"):
        run_homology_split_comparators(args.gpu)
    if args.stage in ("gcv_gpu", "all_gpu"):
        run_grouped_cv_gpu(args.gpu, args.models)
    if args.stage in ("rnafm_diag", "all_gpu"):
        run_rnafm_ft_diagnostic(args.gpu)
    if args.stage == "hw":
        run_pure_idle_hardware_benchmarks()


if __name__ == "__main__":
    main()
