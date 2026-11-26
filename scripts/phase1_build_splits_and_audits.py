#!/usr/bin/env python3
"""
PHASE 1: Cryptographic Split Manifests, Real All-vs-All Train-to-Test Identity Audits,
Strict Homology-Clustered Splits (80% CD-HIT-EST & 70% MMseqs2), and Official Rfam Clan Splits.

Outputs:
  - splits/manifest_{dataset}.json
  - splits/{dataset}_cdhit80.json
  - splits/{dataset}_clust70.json
  - splits/rfam177_clan_held_out.json
  - splits/rfam41_clan_held_out.json
  - splits/summary.json
  - splits/identity_{dataset}.csv
  - artifacts/phase1_identity_audit.json
"""
from __future__ import annotations
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import edlib
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.canonicalization import (
    canonicalize_rna,
    compute_file_digests,
    compute_md5_128bit,
    compute_sha256,
    verify_hash_disjointness,
)
from src.config import DATASET_PATHS, GLOBAL_SEED
from src.data_loader import load_csv_sequences, load_dataset, load_fasta_sequences

import tempfile

SPLITS_DIR = os.path.join(REPO_ROOT, "splits")
ARTIFACTS_DIR = os.path.join(REPO_ROOT, "artifacts")
WORK_DIR = os.environ.get("MV_MGB_WORK_DIR", os.path.join(tempfile.gettempdir(), "phase1_work"))
MMSEQS_BIN = (
    os.environ.get("MMSEQS_BIN")
    or shutil.which("mmseqs")
    or "/home/abdelbasset/.cache/rattler/cache/pkgs/mmseqs2-18.8cc5c-hd6d6fdc_0/bin/mmseqs"
)
CDHIT_EST_BIN = os.environ.get("CDHIT_EST_BIN", "/usr/bin/cd-hit-est")
RFAM_SEED_GZ = os.environ.get("MV_MGB_RFAM_SEED", "/home/abdelbasset/Downloads/Rfam.seed.gz")

os.makedirs(SPLITS_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(WORK_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Multiprocessing globals & workers for exact Edlib alignments
# ---------------------------------------------------------------------------
_GLOBAL_TR_SEQS: list[str] = []
_GLOBAL_TR_LENS: np.ndarray | None = None
_GLOBAL_TE_SEQS: list[str] = []
_GLOBAL_CAND_MAP: dict[int, list[int]] = {}
_GLOBAL_CC_SEQS: list[str] = []
_GLOBAL_CC_LENS: np.ndarray | None = None


def _worker_edlib_cc_edges(i_range: range) -> list[tuple[int, int]]:
    """Find all pairs (i < j) with exact Edlib NW global identity >= 0.70."""
    seqs = _GLOBAL_CC_SEQS
    lens = _GLOBAL_CC_LENS
    n = len(seqs)
    edges = []
    for i in i_range:
        si = seqs[i]
        li = int(lens[i])
        min_l = int(np.ceil(0.70 * li))
        max_l = int(np.floor(li / 0.70))
        for j in range(i + 1, n):
            lj = int(lens[j])
            if lj < min_l or lj > max_l:
                continue
            mx = li if li >= lj else lj
            max_ed = int(np.floor(0.30 * mx))
            d = edlib.align(si, seqs[j], mode="NW", task="distance", k=max_ed)["editDistance"]
            if d != -1 and (1.0 - d / float(mx)) >= 0.70:
                edges.append((i, j))
    return edges


def _build_edlib_70_cc_map(uids: list[str], all_seqs: list[str]) -> dict[str, int]:
    """Exact connected-component clustering under global Edlib NW identity >= 0.70."""
    global _GLOBAL_CC_SEQS, _GLOBAL_CC_LENS
    _GLOBAL_CC_SEQS = [canonicalize_rna(s) for s in all_seqs]
    _GLOBAL_CC_LENS = np.array([len(s) for s in _GLOBAL_CC_SEQS], dtype=np.int32)
    n = len(_GLOBAL_CC_SEQS)
    chunks = [range(k, min(n, k + 200)) for k in range(0, n, 200)]
    edges = []
    with ProcessPoolExecutor(max_workers=24) as exc:
        for res_e in exc.map(_worker_edlib_cc_edges, chunks):
            edges.extend(res_e)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv
    comps = np.array([find(i) for i in range(n)], dtype=np.int64)
    _, inv = np.unique(comps, return_inverse=True)
    return {uid: int(cid) for uid, cid in zip(uids, inv.tolist())}


def _worker_exact_all_vs_all_nw(args: tuple[int, list[int] | None]) -> float:
    """
    Compute exact maximum global Needleman-Wunsch identity:
      identity = 1 - editDistance / max(L_q, L_t)
    Uses triangle-inequality pruning min(L_q, L_t)/max(L_q, L_t) <= best_id.
    When cand_indices is given first, seeds best_id from candidates before exhaustive scan.
    """
    qi, cand_indices = args
    q = _GLOBAL_TE_SEQS[qi]
    lq = len(q)
    best = 0.0

    # 1. Seed tight lower bound via MMseqs2 candidate hits if available
    if cand_indices:
        for ti in cand_indices:
            t = _GLOBAL_TR_SEQS[ti]
            lt = len(t)
            mx = lq if lq >= lt else lt
            mn = lt if lq >= lt else lq
            if mn / mx <= best:
                continue
            d = edlib.align(q, t, mode="NW", task="distance")["editDistance"]
            ident = 1.0 - (d / float(mx))
            if ident > best:
                best = ident
                if best >= 0.9999:
                    return 1.0

    # 2. Exhaustive triangle-inequality pruned pass over all training sequences
    tr_seqs = _GLOBAL_TR_SEQS
    tr_lens = _GLOBAL_TR_LENS
    for ti in range(len(tr_seqs)):
        lt = int(tr_lens[ti])
        mx = lq if lq >= lt else lt
        mn = lt if lq >= lt else lq
        if mn / mx <= best:
            continue
        t = tr_seqs[ti]
        d = edlib.align(q, t, mode="NW", task="distance")["editDistance"]
        ident = 1.0 - (d / float(mx))
        if ident > best:
            best = ident
            if best >= 0.9999:
                return 1.0
    return float(best)


def _worker_refine_candidates_nw(args: tuple[int, list[int]]) -> float:
    """Exact Edlib NW refinement over MMseqs2 candidate hits + fallback scan if weak."""
    qi, cand_indices = args
    q = _GLOBAL_TE_SEQS[qi]
    lq = len(q)
    best = 0.0
    for ti in cand_indices:
        t = _GLOBAL_TR_SEQS[ti]
        lt = len(t)
        mx = lq if lq >= lt else lt
        mn = lt if lq >= lt else lq
        if mn / mx <= best:
            continue
        d = edlib.align(q, t, mode="NW", task="distance")["editDistance"]
        ident = 1.0 - (d / float(mx))
        if ident > best:
            best = ident
            if best >= 0.9999:
                return 1.0
    # Guarantee no zero fallback: if best == 0.0 (should not happen when mmseqs hits), scan closest lengths
    if best == 0.0 and len(_GLOBAL_TR_SEQS) > 0:
        len_diff = np.abs(_GLOBAL_TR_LENS - lq)
        nearest = np.argsort(len_diff)[:200]
        for ti in nearest:
            t = _GLOBAL_TR_SEQS[int(ti)]
            mx = max(lq, len(t))
            d = edlib.align(q, t, mode="NW", task="distance")["editDistance"]
            ident = 1.0 - (d / float(mx))
            if ident > best:
                best = ident
    return float(best)


def _compute_stats_dict(arr: np.ndarray) -> dict:
    hist_counts, hist_edges = np.histogram(arr, bins=20, range=(0.0, 1.0))
    return {
        "n_test_evaluated": int(len(arr)),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "histogram_20bins": {
            "counts": [int(c) for c in hist_counts],
            "edges": [float(e) for e in hist_edges],
        },
    }


def _export_fasta(path: str, ids: list[str], seqs: list[str], labels: list[str] | None = None):
    with open(path, "w", encoding="utf-8") as f:
        if labels is None:
            for sid, s in zip(ids, seqs):
                f.write(f">{sid}\n{s}\n")
        else:
            for sid, s, lbl in zip(ids, seqs, labels):
                f.write(f">{sid} {lbl}\n{s}\n")


def _run_mmseqs_search(
    name: str,
    tr_seqs: list[str],
    te_seqs: list[str],
    threads: int = 24,
    max_seqs: int = 150,
) -> tuple[dict[int, list[int]], np.ndarray]:
    work = os.path.join(WORK_DIR, f"mmsearch_{name}")
    os.makedirs(work, exist_ok=True)
    tr_fa = os.path.join(work, "tr.fa")
    te_fa = os.path.join(work, "te.fa")
    out_tsv = os.path.join(work, "hits.tsv")
    tmp_dir = os.path.join(work, "tmp")

    tr_ids = [f"tr_{i}" for i in range(len(tr_seqs))]
    te_ids = [f"te_{i}" for i in range(len(te_seqs))]
    _export_fasta(tr_fa, tr_ids, tr_seqs)
    _export_fasta(te_fa, te_ids, te_seqs)

    cmd = [
        MMSEQS_BIN, "easy-search", te_fa, tr_fa, out_tsv, tmp_dir,
        "--search-type", "3",
        "-s", "7.5",
        "-k", "7",
        "-e", "1000",
        "--mask", "0",
        "--min-ungapped-score", "8",
        "--max-seqs", str(max_seqs),
        "--threads", str(threads),
        "-v", "1",
        "--format-output", "query,target,fident,alnlen,qlen,tlen",
    ]
    subprocess.run(cmd, check=True)

    cand_map: dict[int, list[int]] = {}
    max_fident = np.zeros(len(te_seqs), dtype=np.float64)
    df = pd.read_csv(out_tsv, sep="\t", names=["query", "target", "fident", "alnlen", "qlen", "tlen"])
    for q_str, t_str, fid in zip(df["query"].values, df["target"].values, df["fident"].values):
        qi = int(str(q_str)[3:])
        ti = int(str(t_str)[3:])
        cand_map.setdefault(qi, []).append(ti)
        if float(fid) > max_fident[qi]:
            max_fident[qi] = float(fid)
    return cand_map, max_fident


def step1_manifests_and_step2_identities(reuse_identities: bool = False) -> tuple[dict, dict, dict]:
    print("\n" + "=" * 80)
    print("STEP 1 & 2: CRYPTOGRAPHIC SPLIT MANIFESTS & 100% IDENTITY AUDITS")
    print("=" * 80)

    datasets_cfg = [
        ("dataset1", "dataset1", "Creux et al. (2024) nRC benchmark partition, independently hash-verified"),
        ("dataset1-nd", "dataset1-nd", "Creux et al. (2024) non-degenerate IUPAC-filtered partition, independently hash-verified"),
        ("dataset2", "dataset2", "Lima et al. (2023) extended 13-class partition (~70/30 unclustered split)"),
        ("rfam41", "41", "Rfam 14.8 41/42-family CSV split on disk (166,048 train / 16,541 val / 16,521 test)"),
        ("rfam177", "177", "Rfam 14.8 177-family CSV split on disk (219,221 train / 29,560 val / 29,472 test: 21,733 seen + 7,739 novel)"),
    ]

    existing_audit_path = os.path.join(ARTIFACTS_DIR, "phase1_identity_audit.json")
    existing_audit = {}
    if reuse_identities and os.path.exists(existing_audit_path):
        with open(existing_audit_path, "r", encoding="utf-8") as f:
            existing_audit = json.load(f).get("datasets", {})

    all_datasets_data = {}
    manifest_summaries = {}
    identity_audit = {}

    for ds_name, ds_key, provenance in datasets_cfg:
        t0 = time.time()
        id_tr, seq_tr, y_tr, id_te, seq_te, y_te = load_dataset(ds_key, return_ids=True)
        cfg = DATASET_PATHS[ds_key]
        manifest_path = os.path.join(SPLITS_DIR, f"manifest_{ds_name}.json")

        all_datasets_data[ds_name] = {
            "id_tr": id_tr, "seq_tr": seq_tr, "y_tr": y_tr,
            "id_te": id_te, "seq_te": seq_te, "y_te": y_te,
        }

        if reuse_identities and os.path.exists(manifest_path) and ds_name in existing_audit:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                m_prev = json.load(mf)
            cnt = m_prev["counts"]
            disj = m_prev["disjointness_audit"]
            manifest_summaries[ds_name] = {
                "manifest_file": f"splits/manifest_{ds_name}.json",
                "n_train": cnt["n_train"],
                "n_test": cnt["n_test"],
                "n_val": cnt["n_val"],
                "n_train_classes": cnt["n_train_classes"],
                "n_test_classes": cnt["n_test_classes"],
                "is_strictly_hash_disjoint": disj["is_strictly_hash_disjoint"],
                "n_overlap_md5_128bit": disj["n_overlap_md5_128bit"],
                "n_overlap_sha256": disj["n_overlap_sha256"],
            }
            identity_audit[ds_name] = existing_audit[ds_name]
            if ds_name == "rfam177":
                identity_audit["rfam177_closed"] = existing_audit["rfam177_closed"]
                identity_audit["rfam177_open"] = existing_audit["rfam177_open"]
            print(f"[{ds_name}] Reused verified manifest & identity audit.")
            continue

        # Normalize unique IDs cleanly for FASTA/clustering safety while preserving original IDs
        tr_md5 = [compute_md5_128bit(s) for s in seq_tr]
        te_md5 = [compute_md5_128bit(s) for s in seq_te]
        tr_sha = [compute_sha256(s) for s in seq_tr]
        te_sha = [compute_sha256(s) for s in seq_te]
        disjoint = verify_hash_disjointness(seq_tr, seq_te)

        file_digests = {
            "train": {"path": cfg["train"], **compute_file_digests(cfg["train"])},
            "test": {"path": cfg["test"], **compute_file_digests(cfg["test"])},
        }
        val_count = 0
        if cfg.get("val") and os.path.exists(cfg["val"]):
            id_va, seq_va, y_va = load_csv_sequences(cfg["val"], prefix=f"{ds_name}_val")
            val_count = len(seq_va)
            file_digests["val"] = {"path": cfg["val"], **compute_file_digests(cfg["val"])}

        all_datasets_data[ds_name] = {
            "id_tr": id_tr, "seq_tr": seq_tr, "y_tr": y_tr,
            "id_te": id_te, "seq_te": seq_te, "y_te": y_te,
        }

        manifest = {
            "dataset": ds_name,
            "provenance": provenance,
            "hash_specification": "128-bit MD5 (32-hex) and 256-bit SHA-256 (64-hex)",
            "file_digests": file_digests,
            "counts": {
                "n_train": len(seq_tr),
                "n_test": len(seq_te),
                "n_val": val_count,
                "n_train_classes": len(set(y_tr)),
                "n_test_classes": len(set(y_te)),
            },
            "disjointness_audit": disjoint,
            "train_ids": id_tr,
            "test_ids": id_te,
            "train_md5_128bit": tr_md5,
            "test_md5_128bit": te_md5,
            "train_sha256": tr_sha,
            "test_sha256": te_sha,
        }
        manifest_path = os.path.join(SPLITS_DIR, f"manifest_{ds_name}.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, separators=(",", ":"))

        manifest_summaries[ds_name] = {
            "manifest_file": f"splits/manifest_{ds_name}.json",
            "n_train": len(seq_tr),
            "n_test": len(seq_te),
            "n_val": val_count,
            "n_train_classes": len(set(y_tr)),
            "n_test_classes": len(set(y_te)),
            "is_strictly_hash_disjoint": disjoint["is_strictly_hash_disjoint"],
            "n_overlap_md5_128bit": disjoint["n_overlap_md5_128bit"],
            "n_overlap_sha256": disjoint["n_overlap_sha256"],
        }

        # Step 2: Pairwise Identity Audit across 100% of test set
        global _GLOBAL_TR_SEQS, _GLOBAL_TR_LENS, _GLOBAL_TE_SEQS
        _GLOBAL_TR_SEQS = seq_tr
        _GLOBAL_TR_LENS = np.array([len(s) for s in seq_tr], dtype=np.int32)
        _GLOBAL_TE_SEQS = seq_te

        if ds_name in ("dataset1", "dataset1-nd", "dataset2"):
            cand_map, _ = _run_mmseqs_search(ds_name, seq_tr, seq_te, threads=24, max_seqs=100)
            args = [(qi, cand_map.get(qi)) for qi in range(len(seq_te))]
            with ProcessPoolExecutor(max_workers=24) as exc:
                max_nw_ids = np.array(list(exc.map(_worker_exact_all_vs_all_nw, args, chunksize=64)))
            method = "Exact 100% all-vs-all Edlib Needleman-Wunsch (triangle-inequality pruned & MMseqs2-seeded)"
        else:
            cand_map, max_local = _run_mmseqs_search(ds_name, seq_tr, seq_te, threads=24, max_seqs=150)
            args = [(qi, cand_map.get(qi, [])) for qi in range(len(seq_te))]
            with ProcessPoolExecutor(max_workers=24) as exc:
                max_nw_ids = np.array(list(exc.map(_worker_refine_candidates_nw, args, chunksize=128)))
            method = "MMseqs2 (--search-type 3 -s 7.5 -k 7 --max-seqs 150) 100% test query coverage + exact Edlib Needleman-Wunsch global refinement"

        stats = _compute_stats_dict(max_nw_ids)
        assert stats["n_test_evaluated"] == len(seq_te), "Did not evaluate 100% of test split!"
        assert not (stats["min"] == stats["p25"] == stats["median"] == stats["p75"]), (
            f"Degenerate flat quantiles detected on {ds_name}: {stats}"
        )

        # Save per-sequence CSV
        pd.DataFrame({
            "test_index": np.arange(len(seq_te)),
            "test_id": id_te,
            "label": y_te,
            "max_train_test_identity_nw": max_nw_ids,
        }).to_csv(os.path.join(SPLITS_DIR, f"identity_{ds_name}.csv"), index=False)

        identity_audit[ds_name] = {
            "dataset": ds_name,
            "n_train": len(seq_tr),
            "n_test": len(seq_te),
            "alignment_method": method,
            **stats,
        }
        print(
            f"[{ds_name}] N_tr={len(seq_tr)}, N_te={len(seq_te)} | Disjoint={disjoint['is_strictly_hash_disjoint']} | "
            f"ID min={stats['min']*100:.1f}%, p25={stats['p25']*100:.1f}%, med={stats['median']*100:.1f}%, "
            f"p75={stats['p75']*100:.1f}%, p95={stats['p95']*100:.1f}%, max={stats['max']*100:.1f}% ({time.time()-t0:.1f}s)"
        )

        # Disaggregate Rfam 177 closed (104 seen families) vs open (73 novel families)
        if ds_name == "rfam177":
            seen_set = set(y_tr)
            is_seen = np.array([lbl in seen_set for lbl in y_te])
            closed_stats = _compute_stats_dict(max_nw_ids[is_seen])
            open_stats = _compute_stats_dict(max_nw_ids[~is_seen])
            identity_audit["rfam177_closed"] = {
                "dataset": "rfam177_closed",
                "n_train": len(seq_tr),
                "n_test": int(np.sum(is_seen)),
                "alignment_method": method,
                **closed_stats,
            }
            identity_audit["rfam177_open"] = {
                "dataset": "rfam177_open",
                "n_train": len(seq_tr),
                "n_test": int(np.sum(~is_seen)),
                "alignment_method": method,
                **open_stats,
            }
            print(
                f"  -> rfam177_closed (N={closed_stats['n_test_evaluated']}): "
                f"med={closed_stats['median']*100:.1f}%, p25={closed_stats['p25']*100:.1f}%, max={closed_stats['max']*100:.1f}%"
            )
            print(
                f"  -> rfam177_open   (N={open_stats['n_test_evaluated']}): "
                f"med={open_stats['median']*100:.1f}%, p25={open_stats['p25']*100:.1f}%, max={open_stats['max']*100:.1f}%"
            )

    audit_payload = {
        "audit_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance_notes": {
            "dataset1_and_1nd": "Canonical benchmark splits from Creux et al. (2024), independently verified 128-bit MD5 and 256-bit SHA-256 disjoint.",
            "rfam41_counts": "Actual canonical CSVs on disk contain 166,048 train (42 classes), 16,541 val (42 classes), and 16,521 test (41 classes; RF01734 has 0 test samples); 100% of 16,521 test sequences evaluated (correcting stale R0 manuscript text of 36,549).",
            "rfam177_counts": "Actual canonical CSVs on disk contain 219,221 train (104 seen classes), 29,560 val, and 29,472 test (21,733 seen + 7,739 novel across 73 unseen families); 100% of all 29,472 test sequences evaluated (correcting R0 max_test=2500 subsample that produced 1,856 / 644).",
        },
        "datasets": identity_audit,
    }
    with open(os.path.join(ARTIFACTS_DIR, "phase1_identity_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    return all_datasets_data, manifest_summaries, audit_payload


def _parse_cdhit_clstr(clstr_path: str) -> dict[str, int]:
    """Map unique fasta sequence header -> integer cluster ID."""
    seq_to_cluster = {}
    curr = -1
    with open(clstr_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(">Cluster"):
                curr = int(line.strip().split()[1])
            elif ">" in line:
                sid = line.split(">")[1].split("...")[0].strip()
                seq_to_cluster[sid] = curr
    return seq_to_cluster


def _parse_mmseqs_cluster_tsv(tsv_path: str) -> dict[str, int]:
    """Map sequence header -> integer cluster ID from MMseqs2 rep/mem TSV."""
    rep_to_cid: dict[str, int] = {}
    seq_to_cluster: dict[str, int] = {}
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            rep, mem = line.rstrip("\n").split("\t")[:2]
            if rep not in rep_to_cid:
                rep_to_cid[rep] = len(rep_to_cid)
            seq_to_cluster[mem] = rep_to_cid[rep]
    return seq_to_cluster


def _partition_clusters_stratified_80_20(
    uids: list[str],
    orig_ids: list[str],
    seqs: list[str],
    labels: list[str],
    seq_to_cluster: dict[str, int],
    seed: int = GLOBAL_SEED,
) -> tuple[list[int], list[int], np.ndarray]:
    """
    Partition strictly by cluster (zero clusters cross train/test) into ~80% train / ~20% test
    via StratifiedGroupKFold(n_splits=5).
    """
    clusters = np.array([seq_to_cluster[u] for u in uids], dtype=np.int64)
    y_arr = np.array(labels)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    # Pick fold whose train/test ratio is closest to 80/20 while maximizing test class coverage
    best_split = None
    best_score = -1e9
    n_total = len(uids)
    for tr_idx, te_idx in sgkf.split(np.zeros(n_total), y_arr, groups=clusters):
        n_tr_cls = len(set(y_arr[tr_idx]))
        n_te_cls = len(set(y_arr[te_idx]))
        ratio_err = abs((len(te_idx) / n_total) - 0.20)
        score = (n_tr_cls + n_te_cls) * 100.0 - ratio_err * 10.0
        if score > best_score:
            best_score = score
            best_split = (tr_idx, te_idx)
    return [int(i) for i in best_split[0]], [int(i) for i in best_split[1]], clusters


def step3_homology_clustered_splits(all_datasets_data: dict) -> dict:
    print("\n" + "=" * 80)
    print("STEP 3: HOMOLOGY-CLUSTERED SPLITS (80% CD-HIT-EST & 70% MMseqs2)")
    print("=" * 80)

    target_datasets = ["dataset1", "dataset2", "rfam41", "rfam177"]
    split_summaries = {}

    for ds_name in target_datasets:
        d = all_datasets_data[ds_name]
        # Combine train + test sequences cleanly with unambiguous unique IDs
        # For rfam177, closed-set clustering uses seen families in tr + te, and checks full train+test novel isolation
        tr_seqs, tr_lbls, tr_orig_ids = d["seq_tr"], d["y_tr"], d["id_tr"]
        te_seqs, te_lbls, te_orig_ids = d["seq_te"], d["y_te"], d["id_te"]

        uids = [f"tr_{i}" for i in range(len(tr_seqs))] + [f"te_{i}" for i in range(len(te_seqs))]
        orig_ids = tr_orig_ids + te_orig_ids
        all_seqs = tr_seqs + te_seqs
        all_lbls = tr_lbls + te_lbls
        is_orig_train = np.array([True] * len(tr_seqs) + [False] * len(te_seqs))

        fa_path = os.path.join(WORK_DIR, f"{ds_name}_combined.fa")
        _export_fasta(fa_path, uids, all_seqs)

        # --- A. 80% CD-HIT-EST ---
        clstr_80_out = os.path.join(WORK_DIR, f"{ds_name}_cdhit80")
        clstr_80_file = clstr_80_out + ".clstr"
        reuse_41 = "/tmp/test_c70/41_cdhit80.clstr"
        reuse_d2 = "/tmp/d2_cdhit80.clstr"

        if ds_name == "rfam41" and os.path.exists(reuse_41):
            shutil.copy2(reuse_41, clstr_80_file)
            print(f"[{ds_name}] Reused completed CD-HIT-EST 80% clustering: {reuse_41}")
            c80_map = _parse_cdhit_clstr(clstr_80_file)
        elif ds_name == "dataset2" and os.path.exists(reuse_d2):
            raw_map = _parse_cdhit_clstr(reuse_d2)
            orig_to_uid = {oid: uid for oid, uid in zip(orig_ids, uids)}
            if len(raw_map) == len(uids) and set(raw_map.keys()) == set(orig_to_uid.keys()):
                print(f"[{ds_name}] Reused completed CD-HIT-EST 80% clustering: {reuse_d2}")
                c80_map = {orig_to_uid[k]: v for k, v in raw_map.items()}
            else:
                c80_map = None
        else:
            c80_map = None

        if c80_map is None:
            if not os.path.exists(clstr_80_file):
                t0 = time.time()
                print(f"[{ds_name}] Running CD-HIT-EST -c 0.80 -n 5 on {len(all_seqs)} sequences...")
                subprocess.run(
                    [CDHIT_EST_BIN, "-i", fa_path, "-o", clstr_80_out, "-c", "0.80", "-n", "5", "-M", "64000", "-T", "28", "-d", "0"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                print(f"  Completed CD-HIT-EST 80% in {time.time() - t0:.1f}s")
            c80_map = _parse_cdhit_clstr(clstr_80_file)
        assert len(c80_map) == len(uids), f"80% cluster map mismatch {len(c80_map)} != {len(uids)}"

        # --- B. 70% Connected Component Clustering ---
        if ds_name == "dataset1":
            t0 = time.time()
            print(f"[{ds_name}] Running exact all-vs-all Edlib NW >= 0.70 connected-component clustering...")
            c70_map = _build_edlib_70_cc_map(uids, all_seqs)
            c70_tool_desc = (
                "Exact all-vs-all Edlib Needleman-Wunsch global identity >= 0.70 "
                "connected-component clustering (eliminating star-clustering homolog leakage)"
            )
            print(f"  Completed exact Edlib 70% CC ({len(set(c70_map.values()))} clusters) in {time.time() - t0:.1f}s")
        else:
            c70_prefix = os.path.join(WORK_DIR, f"{ds_name}_clust70")
            c70_tsv = c70_prefix + "_cluster.tsv"
            c70_tmp = os.path.join(WORK_DIR, f"tmp_c70_{ds_name}")
            if not os.path.exists(c70_tsv):
                t0 = time.time()
                print(f"[{ds_name}] Running MMseqs2 70% clustering (--min-seq-id 0.70 --seq-id-mode 2 --cov-mode 0 -c 0.70 --cluster-mode 1)...")
                subprocess.run(
                    [
                        MMSEQS_BIN, "easy-cluster", fa_path, c70_prefix, c70_tmp,
                        "--min-seq-id", "0.70",
                        "--seq-id-mode", "2",
                        "--cov-mode", "0",
                        "-c", "0.70",
                        "-k", "7",
                        "-s", "7.5",
                        "--cluster-mode", "1",
                        "--threads", "24",
                        "-v", "1",
                    ],
                    check=True,
                )
                print(f"  Completed MMseqs2 70% in {time.time() - t0:.1f}s")
            else:
                print(f"[{ds_name}] Reused completed MMseqs2 70% clustering: {c70_tsv}")
            c70_map = _parse_mmseqs_cluster_tsv(c70_tsv)
            c70_tool_desc = (
                "MMseqs2 v18.8cc5c easy-cluster (--min-seq-id 0.70 --seq-id-mode 2 "
                "--cov-mode 0 -c 0.70 --cluster-mode 1); used because CD-HIT-EST v4.8.1 "
                "enforces hard compile minimum c >= 0.80"
            )
        assert len(c70_map) == len(uids), f"70% cluster map mismatch {len(c70_map)} != {len(uids)}"

        # Partition & export splits for BOTH 80% and 70%
        for thresh_tag, thresh_val, tool_desc, cl_map in [
            ("cdhit80", 0.80, "CD-HIT-EST v4.8.1 (-c 0.80 -n 5)", c80_map),
            ("clust70", 0.70, c70_tool_desc, c70_map),
        ]:
            # Check original split cluster leakage
            orig_clusters = np.array([cl_map[u] for u in uids], dtype=np.int64)
            orig_tr_cl = set(orig_clusters[is_orig_train])
            orig_te_cl = set(orig_clusters[~is_orig_train])
            orig_spanning = orig_tr_cl & orig_te_cl

            if ds_name == "rfam177":
                # Keep closed-set evaluation cleanly over seen families (train families), partitioning by cluster
                seen_fams = set(tr_lbls)
                closed_mask = np.array([lbl in seen_fams for lbl in all_lbls])
                closed_indices = np.where(closed_mask)[0]
                novel_indices = np.where(~closed_mask)[0]

                c_uids = [uids[i] for i in closed_indices]
                c_orig = [orig_ids[i] for i in closed_indices]
                c_seqs = [all_seqs[i] for i in closed_indices]
                c_lbls = [all_lbls[i] for i in closed_indices]
                tr_sub, te_sub, c_clusters = _partition_clusters_stratified_80_20(
                    c_uids, c_orig, c_seqs, c_lbls, cl_map, seed=GLOBAL_SEED
                )
                tr_idx = [int(closed_indices[i]) for i in tr_sub]
                te_idx = [int(closed_indices[i]) for i in te_sub]
                # Also filter novel indices to zero cluster overlap with tr_idx
                tr_cl_set = {orig_clusters[i] for i in tr_idx}
                te_novel_idx = [int(i) for i in novel_indices if orig_clusters[i] not in tr_cl_set]
            else:
                tr_idx, te_idx, _ = _partition_clusters_stratified_80_20(
                    uids, orig_ids, all_seqs, all_lbls, cl_map, seed=GLOBAL_SEED
                )
                te_novel_idx = []

            tr_cl_set = {int(orig_clusters[i]) for i in tr_idx}
            te_cl_set = {int(orig_clusters[i]) for i in te_idx}
            assert len(tr_cl_set & te_cl_set) == 0, f"Spanning cluster leakage detected in {ds_name}_{thresh_tag}!"

            s_tr = [all_seqs[i] for i in tr_idx]
            s_te = [all_seqs[i] for i in te_idx]
            y_tr_sp = [all_lbls[i] for i in tr_idx]
            y_te_sp = [all_lbls[i] for i in te_idx]
            id_tr_sp = [orig_ids[i] for i in tr_idx]
            id_te_sp = [orig_ids[i] for i in te_idx]

            disjoint = verify_hash_disjointness(s_tr, s_te)
            assert disjoint["is_strictly_hash_disjoint"], f"Hash overlap in {ds_name}_{thresh_tag}!"

            out_name = f"{ds_name}_{thresh_tag}.json"
            payload = {
                "dataset": ds_name,
                "split_name": f"{ds_name}_{thresh_tag}",
                "clustering_tool": tool_desc,
                "identity_threshold": thresh_val,
                "n_total_sequences": len(all_seqs),
                "n_total_clusters": len(set(orig_clusters.tolist())),
                "n_train_clusters": len(tr_cl_set),
                "n_test_clusters": len(te_cl_set),
                "n_spanning_clusters_new_split": 0,
                "n_spanning_clusters_original_split": len(orig_spanning),
                "n_train": len(tr_idx),
                "n_test": len(te_idx),
                "n_train_classes": len(set(y_tr_sp)),
                "n_test_classes": len(set(y_te_sp)),
                "disjointness_audit": disjoint,
                "train_ids": id_tr_sp,
                "test_ids": id_te_sp,
                "train_indices_combined": tr_idx,
                "test_indices_combined": te_idx,
                "train_sha256": [compute_sha256(s) for s in s_tr],
                "test_sha256": [compute_sha256(s) for s in s_te],
            }
            if te_novel_idx:
                payload["n_novel_cluster_disjoint_test"] = len(te_novel_idx)
                payload["novel_test_ids"] = [orig_ids[i] for i in te_novel_idx]
                payload["novel_test_indices_combined"] = te_novel_idx

            with open(os.path.join(SPLITS_DIR, out_name), "w", encoding="utf-8") as f:
                json.dump(payload, f, separators=(",", ":"))

            split_summaries[f"{ds_name}_{thresh_tag}"] = {
                "split_file": f"splits/{out_name}",
                "clustering_tool": tool_desc,
                "identity_threshold": thresh_val,
                "n_train": len(tr_idx),
                "n_test": len(te_idx),
                "n_train_classes": len(set(y_tr_sp)),
                "n_test_classes": len(set(y_te_sp)),
                "n_total_clusters": len(set(orig_clusters.tolist())),
                "n_train_clusters": len(tr_cl_set),
                "n_test_clusters": len(te_cl_set),
                "n_spanning_clusters": 0,
                "n_spanning_clusters_original_split": len(orig_spanning),
                "is_strictly_hash_disjoint": disjoint["is_strictly_hash_disjoint"],
                "is_strictly_cluster_disjoint": True,
            }
            if te_novel_idx:
                split_summaries[f"{ds_name}_{thresh_tag}"]["n_novel_cluster_disjoint_test"] = len(te_novel_idx)
            print(
                f"  -> {out_name}: N_tr={len(tr_idx)}, N_te={len(te_idx)}, "
                f"spanning_new=0, spanning_orig={len(orig_spanning)}, hash_disjoint={disjoint['is_strictly_hash_disjoint']}"
            )

    return split_summaries


def _parse_rfam_seed_metadata() -> dict[str, dict]:
    rfam_meta = {}
    curr_ac = curr_id = curr_cl = curr_tp = None
    with gzip.open(RFAM_SEED_GZ, "rt", encoding="latin-1") as f:
        for line in f:
            if line.startswith("#=GF AC"):
                curr_ac = line.split()[2].strip()
            elif line.startswith("#=GF ID"):
                curr_id = line.split()[2].strip()
            elif line.startswith("#=GF TP"):
                curr_tp = line[7:].strip()
            elif line.startswith("#=GF CL"):
                curr_cl = line.split()[2].strip()
            elif line.startswith("//"):
                if curr_ac:
                    rfam_meta[curr_ac] = {"id": curr_id, "tp": curr_tp, "clan": curr_cl}
                curr_ac = curr_id = curr_cl = curr_tp = None
    return rfam_meta


def _map_biotype(tp_str: str | None) -> str:
    if not tp_str:
        return "other_ncRNA"
    t = tp_str.lower()
    if "trna" in t:
        return "tRNA"
    if "rrna" in t:
        return "rRNA"
    if "cd-box" in t or "haca-box" in t or "snorna" in t or "scarna" in t:
        return "snoRNA"
    if "snrna" in t or "splicing" in t:
        return "snRNA"
    if "mirna" in t:
        return "miRNA"
    if "riboswitch" in t:
        return "riboswitch"
    if "ribozyme" in t:
        return "ribozyme"
    if "leader" in t or "thermoregulator" in t or "cis-reg" in t or "ires" in t:
        return "cis_reg"
    if "srna" in t or "antisense" in t:
        return "sRNA"
    return "other_ncRNA"


def step4_rfam_clan_held_out_splits(all_datasets_data: dict) -> dict:
    print("\n" + "=" * 80)
    print("STEP 4: OFFICIAL RFAM FAMILY / CLAN-HELD-OUT SPLITS")
    print("=" * 80)

    rfam_meta = _parse_rfam_seed_metadata()
    clan_summaries = {}

    # 1. Rfam 177: Zero-Clan-Leakage Open-Set Split & Audit of Original 104/73 Split
    d177 = all_datasets_data["rfam177"]
    all_ids = d177["id_tr"] + d177["id_te"]
    all_seqs = d177["seq_tr"] + d177["seq_te"]
    all_fams = d177["y_tr"] + d177["y_te"]

    orig_tr_fams = set(d177["y_tr"])
    orig_nov_fams = set(d177["y_te"]) - orig_tr_fams
    orig_tr_clans = {rfam_meta[f]["clan"] for f in orig_tr_fams if f in rfam_meta and rfam_meta[f]["clan"]}
    orig_nov_clans = {rfam_meta[f]["clan"] for f in orig_nov_fams if f in rfam_meta and rfam_meta[f]["clan"]}
    orig_leaked_clans = sorted(orig_tr_clans & orig_nov_clans)

    # Group all 177 families by official Rfam Clan ID (un-clanned families form singleton groups)
    unique_fams = sorted(set(all_fams))
    fam_to_group = {}
    group_to_fams: dict[str, list[str]] = {}
    for fam in unique_fams:
        cl = rfam_meta.get(fam, {}).get("clan")
        grp = f"CLAN:{cl}" if cl else f"FAM:{fam}"
        fam_to_group[fam] = grp
        group_to_fams.setdefault(grp, []).append(fam)

    # Compute sequence count per family so rare families (<20 seqs) are held out as novel,
    # guaranteeing every seen family cleanly stratifies across train (80%) and closed test (20%).
    fam_counts = pd.Series(all_fams).value_counts().to_dict()

    all_groups = sorted(group_to_fams.keys())
    eligible_seen_groups = [
        g for g in all_groups if all(fam_counts.get(f, 0) >= 20 for f in group_to_fams[g])
    ]
    rare_only_groups = [g for g in all_groups if g not in set(eligible_seen_groups)]

    rng = np.random.RandomState(GLOBAL_SEED)
    seen_groups = set()
    novel_groups = set(rare_only_groups)
    by_bt: dict[str, list[str]] = {}
    for g in eligible_seen_groups:
        bt = _map_biotype(rfam_meta.get(group_to_fams[g][0], {}).get("tp"))
        by_bt.setdefault(bt, []).append(g)
    for bt, grps in sorted(by_bt.items()):
        grps_shuf = list(grps)
        rng.shuffle(grps_shuf)
        if len(grps_shuf) >= 2:
            n_novel = max(1, int(round(0.30 * len(grps_shuf))))
            novel_groups.update(grps_shuf[:n_novel])
            seen_groups.update(grps_shuf[n_novel:])
        else:
            seen_groups.update(grps_shuf)

    seen_fams_new = sorted(f for g in seen_groups for f in group_to_fams[g])
    novel_fams_new = sorted(f for g in novel_groups for f in group_to_fams[g])

    seen_clans_new = {rfam_meta[f]["clan"] for f in seen_fams_new if f in rfam_meta and rfam_meta[f]["clan"]}
    novel_clans_new = {rfam_meta[f]["clan"] for f in novel_fams_new if f in rfam_meta and rfam_meta[f]["clan"]}
    assert len(seen_clans_new & novel_clans_new) == 0, "Clan leakage in new Rfam 177 clan-held-out split!"
    assert len(set(seen_fams_new) & set(novel_fams_new)) == 0, "Family leakage!"

    # Within seen families, split 80/20 stratified by family into train vs closed seen-test
    seen_mask = np.array([fam_to_group[f] in seen_groups for f in all_fams])
    seen_indices = np.where(seen_mask)[0]
    novel_indices = np.where(~seen_mask)[0]

    # Stratified split on seen_indices (hash-disjoint check)
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=GLOBAL_SEED)
    y_seen = np.array([all_fams[i] for i in seen_indices])
    tr_rel, te_closed_rel = next(sss.split(seen_indices, y_seen))
    tr_idx_177 = [int(seen_indices[i]) for i in tr_rel]
    te_closed_idx_177 = [int(seen_indices[i]) for i in te_closed_rel]
    te_novel_idx_177 = [int(i) for i in novel_indices]

    disj_177 = verify_hash_disjointness(
        [all_seqs[i] for i in tr_idx_177],
        [all_seqs[i] for i in te_closed_idx_177 + te_novel_idx_177],
    )

    payload_177 = {
        "dataset": "rfam177",
        "split_name": "rfam177_clan_held_out",
        "provenance": "Official EMBL-EBI Rfam.seed.gz #=GF CL clan mapping",
        "original_split_clan_leakage_audit": {
            "n_leaked_clans_between_orig_train_and_novel": len(orig_leaked_clans),
            "leaked_clans": orig_leaked_clans,
        },
        "new_clan_held_out_split": {
            "n_seen_clan_groups": len(seen_groups),
            "n_held_out_clan_groups": len(novel_groups),
            "n_seen_families": len(seen_fams_new),
            "n_novel_held_out_families": len(novel_fams_new),
            "n_seen_clans": len(seen_clans_new),
            "n_novel_clans": len(novel_clans_new),
            "n_shared_clans": 0,
            "n_train": len(tr_idx_177),
            "n_test_closed_seen": len(te_closed_idx_177),
            "n_test_open_novel_clan_held_out": len(te_novel_idx_177),
            "seen_families": seen_fams_new,
            "novel_held_out_families": novel_fams_new,
            "seen_clans": sorted(seen_clans_new),
            "novel_held_out_clans": sorted(novel_clans_new),
            "family_to_clan_group": fam_to_group,
        },
        "disjointness_audit": disj_177,
        "train_ids": [all_ids[i] for i in tr_idx_177],
        "test_closed_ids": [all_ids[i] for i in te_closed_idx_177],
        "test_novel_ids": [all_ids[i] for i in te_novel_idx_177],
        "train_indices_combined": tr_idx_177,
        "test_closed_indices_combined": te_closed_idx_177,
        "test_novel_indices_combined": te_novel_idx_177,
    }
    with open(os.path.join(SPLITS_DIR, "rfam177_clan_held_out.json"), "w", encoding="utf-8") as f:
        json.dump(payload_177, f, separators=(",", ":"))

    clan_summaries["rfam177_clan_held_out"] = {
        "split_file": "splits/rfam177_clan_held_out.json",
        "n_train": len(tr_idx_177),
        "n_test": len(te_closed_idx_177) + len(te_novel_idx_177),
        "n_test_closed_seen": len(te_closed_idx_177),
        "n_test_open_novel": len(te_novel_idx_177),
        "n_seen_families": len(seen_fams_new),
        "n_novel_held_out_families": len(novel_fams_new),
        "n_shared_clans": 0,
        "original_split_shared_clans": orig_leaked_clans,
        "is_strictly_clan_disjoint": True,
        "is_strictly_hash_disjoint": disj_177["is_strictly_hash_disjoint"],
    }
    print(
        f"[rfam177_clan_held_out] Original split leaked {len(orig_leaked_clans)} clans ({orig_leaked_clans}). "
        f"New split: {len(seen_fams_new)} seen fams ({len(tr_idx_177)} tr / {len(te_closed_idx_177)} closed te) vs "
        f"{len(novel_fams_new)} novel fams ({len(te_novel_idx_177)} novel te), 0 shared clans!"
    )

    # 2. Rfam 41: Closed-Set Biotype Generalization Across Held-Out Rfam Clans/Families
    d41 = all_datasets_data["rfam41"]
    ids41 = d41["id_tr"] + d41["id_te"]
    seqs41 = d41["seq_tr"] + d41["seq_te"]
    fams41 = d41["y_tr"] + d41["y_te"]

    groups41 = np.array([
        f"CLAN:{rfam_meta[f]['clan']}" if (f in rfam_meta and rfam_meta[f]["clan"]) else f"FAM:{f}"
        for f in fams41
    ])
    biotypes41 = np.array([_map_biotype(rfam_meta.get(f, {}).get("tp")) for f in fams41])

    # Keep only biotypes spanned by >= 2 distinct clan groups so StratifiedGroupKFold can hold out entire clans/families
    bt_grp_counts = pd.Series(groups41).groupby(biotypes41).nunique()
    valid_bt = set(bt_grp_counts[bt_grp_counts >= 2].index)
    valid_mask = np.array([bt in valid_bt for bt in biotypes41])
    v_idx = np.where(valid_mask)[0]

    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=GLOBAL_SEED)
    best_split41 = None
    best_cov = -1
    for tr_sub, te_sub in sgkf.split(np.zeros(len(v_idx)), biotypes41[v_idx], groups=groups41[v_idx]):
        n_cov = len(set(biotypes41[v_idx][tr_sub]) & set(biotypes41[v_idx][te_sub]))
        if n_cov > best_cov:
            best_cov = n_cov
            best_split41 = (tr_sub, te_sub)

    tr_idx_41 = [int(v_idx[i]) for i in best_split41[0]]
    te_idx_41 = [int(v_idx[i]) for i in best_split41[1]]
    tr_grps_41 = {groups41[i] for i in tr_idx_41}
    te_grps_41 = {groups41[i] for i in te_idx_41}
    tr_fams_41 = {fams41[i] for i in tr_idx_41}
    te_fams_41 = {fams41[i] for i in te_idx_41}
    assert len(tr_grps_41 & te_grps_41) == 0
    assert len(tr_fams_41 & te_fams_41) == 0

    disj_41 = verify_hash_disjointness([seqs41[i] for i in tr_idx_41], [seqs41[i] for i in te_idx_41])
    payload_41 = {
        "dataset": "rfam41",
        "split_name": "rfam41_clan_held_out",
        "task": "Closed-set RNA biotype classification across completely held-out Rfam families & clans",
        "provenance": "Official EMBL-EBI Rfam.seed.gz #=GF CL and #=GF TP",
        "biotypes_evaluated": sorted(set(biotypes41[v_idx].tolist())),
        "n_train": len(tr_idx_41),
        "n_test": len(te_idx_41),
        "n_train_families": len(tr_fams_41),
        "n_test_families": len(te_fams_41),
        "n_train_clan_groups": len(tr_grps_41),
        "n_test_clan_groups": len(te_grps_41),
        "n_shared_clans_or_families": 0,
        "train_families": sorted(tr_fams_41),
        "test_families": sorted(te_fams_41),
        "disjointness_audit": disj_41,
        "train_ids": [ids41[i] for i in tr_idx_41],
        "test_ids": [ids41[i] for i in te_idx_41],
        "train_biotypes": [str(biotypes41[i]) for i in tr_idx_41],
        "test_biotypes": [str(biotypes41[i]) for i in te_idx_41],
        "train_indices_combined": tr_idx_41,
        "test_indices_combined": te_idx_41,
    }
    with open(os.path.join(SPLITS_DIR, "rfam41_clan_held_out.json"), "w", encoding="utf-8") as f:
        json.dump(payload_41, f, separators=(",", ":"))

    clan_summaries["rfam41_clan_held_out"] = {
        "split_file": "splits/rfam41_clan_held_out.json",
        "n_train": len(tr_idx_41),
        "n_test": len(te_idx_41),
        "n_classes": len(set(biotypes41[v_idx].tolist())),
        "n_train_families": len(tr_fams_41),
        "n_test_families": len(te_fams_41),
        "n_shared_clans": 0,
        "is_strictly_clan_disjoint": True,
        "is_strictly_hash_disjoint": disj_41["is_strictly_hash_disjoint"],
    }
    print(
        f"[rfam41_clan_held_out] {len(valid_bt)} biotypes | N_tr={len(tr_idx_41)} ({len(tr_fams_41)} fams), "
        f"N_te={len(te_idx_41)} ({len(te_fams_41)} held-out fams), 0 shared clans/families!"
    )

    return clan_summaries


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-identities", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    all_datasets_data, manifest_summaries, audit_payload = step1_manifests_and_step2_identities(
        reuse_identities=args.reuse_identities
    )
    clust_summaries = step3_homology_clustered_splits(all_datasets_data)
    clan_summaries = step4_rfam_clan_held_out_splits(all_datasets_data)

    summary = {
        "generated_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hash_specification": "128-bit MD5 and 256-bit SHA-256",
        "original_manifests": manifest_summaries,
        "homology_clustered_splits": clust_summaries,
        "clan_held_out_splits": clan_summaries,
    }
    with open(os.path.join(SPLITS_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print(f"[PHASE 1 COMPLETE] Executed end-to-end in {time.time()-t0:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
