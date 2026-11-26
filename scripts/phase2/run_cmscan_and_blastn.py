#!/usr/bin/env python3
"""
Phase 2: Infernal (cmscan v1.1.4) and BLASTN (v2.12+ / amr env) Evaluation on Dataset 1 (N_test = 2,253).
- Evaluates Infernal cmscan against the unbiased 2,571-CM Rfam database spanning all 13 Dataset 1 classes
  (plus comparison vs the 304-CM subset if needed), mapping strictly via EMBL-EBI Rfam.seed.gz #=GF AC/TP/DE.
- Measures both 24-thread batch latency and single-read (B=1, 20-query median) end-to-end latency.
- Evaluates BLASTN 1-NN (blastn-short & blastn) on Dataset 1 train (6,320) -> test (2,253).
- Saves all raw predictions, E-values, bitscores, confusion metrics, and timings to artifacts/raw/.
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_dataset  # noqa: E402

import tempfile

CMSCAN_BIN = os.environ.get("CMSCAN_BIN", "cmscan")
CMPRESS_BIN = os.environ.get("CMPRESS_BIN", "cmpress")
BLASTN_BIN = os.environ.get("BLASTN_BIN", "blastn")
MAKEBLASTDB_BIN = os.environ.get("MAKEBLASTDB_BIN", "makeblastdb")
RFAM_SEED_GZ = os.environ.get("MV_MGB_RFAM_SEED", "/home/abdelbasset/Downloads/Rfam.seed.gz")
RFAM_CM_DIR = os.environ.get("MV_MGB_RFAM_CM_DIR", "/media/abdelbasset/New Volume/Precision Medicine Project/Abdelbasset/Validated/RFAM Database/Rfam")

OUT_DIR = ROOT / "artifacts" / "raw"
WORK_DIR = Path(os.environ.get("MV_MGB_WORK_DIR", str(Path(tempfile.gettempdir()) / "phase2_homology_ref")))


def load_rfam_ac_to_d1_class() -> dict[str, str]:
    rfam_meta: dict[str, tuple[str, str, str]] = {}
    with gzip.open(RFAM_SEED_GZ, "rt", errors="replace") as f:
        ac = id_ = tp = desc = ""
        for line in f:
            if line.startswith("#=GF AC"):
                ac = line.split()[2].strip()
            elif line.startswith("#=GF ID"):
                id_ = line.split()[2].strip()
            elif line.startswith("#=GF DE"):
                desc = line[10:].strip()
            elif line.startswith("#=GF TP"):
                tp = line[10:].strip()
            elif line.startswith("//"):
                if ac:
                    rfam_meta[ac] = (id_, tp, desc)
                ac = id_ = tp = desc = ""

    mapping: dict[str, str] = {}
    for ac, (id_, tp, desc) in rfam_meta.items():
        low_id, low_de = id_.lower(), desc.lower()
        if ac == "RF00001" or ("5s" in low_id and "rrna" in low_id):
            mapping[ac] = "5S_rRNA"
        elif ac == "RF00002" or "5_8s" in low_id or "5.8s" in low_id:
            mapping[ac] = "5_8S_rRNA"
        elif "tRNA" in tp:
            mapping[ac] = "tRNA"
        elif "miRNA" in tp:
            mapping[ac] = "miRNA"
        elif "CD-box" in tp:
            mapping[ac] = "CD-box"
        elif "HACA-box" in tp:
            mapping[ac] = "HACA-box"
        elif "scaRNA" in tp:
            mapping[ac] = "scaRNA"
        elif "ribozyme" in tp:
            mapping[ac] = "ribozyme"
        elif "riboswitch" in tp:
            mapping[ac] = "riboswitch"
        elif "leader" in tp:
            mapping[ac] = "leader"
        elif "IRES" in tp:
            mapping[ac] = "IRES"
        elif "Intron" in tp:
            if "group ii" in low_de or "gpii" in low_id or "intron_gpii" in low_id:
                mapping[ac] = "Intron_gpII"
            elif "group i" in low_de or "gpi" in low_id or "intron_gpi" in low_id:
                mapping[ac] = "Intron_gpI"
    return mapping


def parse_cmscan_tbl(tbl_path: Path) -> dict[str, list[dict]]:
    hits_by_q: dict[str, list[dict]] = {}
    with open(tbl_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 16:
                continue
            rec = {
                "target_name": parts[0],
                "rfam_acc": parts[1],
                "query_name": parts[2],
                "score": float(parts[14]),
                "evalue": float(parts[15]),
            }
            hits_by_q.setdefault(rec["query_name"], []).append(rec)
    for q in hits_by_q:
        hits_by_q[q].sort(key=lambda r: (r["evalue"], -r["score"]))
    return hits_by_q


def run_infernal():
    print("=== [1/2] Infernal cmscan (v1.1.4) on Dataset 1 (N_test = 2,253) ===")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    _, _, _, ids_te, seq_te, y_te = load_dataset("dataset1", return_ids=True)
    # Use Dataset 1 official test.fasta headers when matched, or canonical ids_te
    # Wait: writing test.fasta from seq_te with ids_te guarantees 1:1 row alignment with load_dataset('dataset1')!
    q_fasta = WORK_DIR / "d1_test_canonical.fasta"
    with open(q_fasta, "w") as f:
        for sid, seq in zip(ids_te, seq_te):
            f.write(f">{sid}\n{seq}\n")

    ac_map = load_rfam_ac_to_d1_class()
    cm_db = WORK_DIR / "rfam_13class_all.cm"
    cm_count = 0
    with open(cm_db, "wb") as out_f:
        for fn in sorted(os.listdir(RFAM_CM_DIR)):
            if fn.endswith(".cm") and fn[:-3] in ac_map:
                cm_count += 1
                with open(Path(RFAM_CM_DIR) / fn, "rb") as in_f:
                    out_f.write(in_f.read())

    print(f"Built unbiased 13-class Rfam CM database with {cm_count} CMs. Running cmpress...")
    t0 = time.perf_counter()
    subprocess.run([CMPRESS_BIN, "-F", str(cm_db)], check=True, stdout=subprocess.DEVNULL)
    cmpress_s = time.perf_counter() - t0

    tbl_out = WORK_DIR / "d1_test_2571.tbl"
    log_out = WORK_DIR / "d1_test_2571.cmscan.log"
    print(f"Running cmscan --cpu 24 on {len(seq_te)} queries against {cm_count} CMs...")
    t1 = time.perf_counter()
    with open(log_out, "w") as lf:
        subprocess.run(
            [CMSCAN_BIN, "--cpu", "24", "--tblout", str(tbl_out), str(cm_db), str(q_fasta)],
            check=True,
            stdout=lf,
        )
    batch_s = time.perf_counter() - t1
    print(f"cmscan 24-thread total elapsed: {batch_s:.2f}s ({batch_s * 1000.0 / len(seq_te):.2f} ms/seq)")

    # Single-read latency B=1 (20 stratified reads, --cpu 1 AND --cpu 24)
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(seq_te), size=20, replace=False)
    lat_1cpu, lat_24cpu = [], []
    for idx in sample_idx:
        qf = WORK_DIR / "single_q.fasta"
        tf = WORK_DIR / "single_q.tbl"
        qf.write_text(f">{ids_te[idx]}\n{seq_te[idx]}\n")
        ts = time.perf_counter()
        subprocess.run(
            [CMSCAN_BIN, "--cpu", "1", "--tblout", str(tf), str(cm_db), str(qf)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        lat_1cpu.append((time.perf_counter() - ts) * 1000.0)
        ts2 = time.perf_counter()
        subprocess.run(
            [CMSCAN_BIN, "--cpu", "24", "--tblout", str(tf), str(cm_db), str(qf)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        lat_24cpu.append((time.perf_counter() - ts2) * 1000.0)

    hits_by_q = parse_cmscan_tbl(tbl_out)
    classes = sorted(set(y_te))

    rows = []
    for sid, true_cls in zip(ids_te, y_te):
        qhits = hits_by_q.get(sid, [])
        mapped_hits = [h for h in qhits if h["rfam_acc"] in ac_map]
        if mapped_hits:
            top = mapped_hits[0]
            rows.append({
                "id": sid,
                "y_true": true_cls,
                "top_pred": ac_map[top["rfam_acc"]],
                "rfam_acc": top["rfam_acc"],
                "target_name": top["target_name"],
                "evalue": top["evalue"],
                "bitscore": top["score"],
            })
        else:
            rows.append({
                "id": sid,
                "y_true": true_cls,
                "top_pred": "UNCLASSIFIED",
                "rfam_acc": "",
                "target_name": "",
                "evalue": 1e9,
                "bitscore": 0.0,
            })

    df = pd.DataFrame(rows)
    df.to_parquet(OUT_DIR / "d1_infernal_predictions.parquet", index=False)

    evalue_sweep = {}
    for eth_label, eth in [("1e-5", 1e-5), ("1e-3", 1e-3), ("0.01", 0.01), ("0.1", 0.1), ("1.0", 1.0), ("10.0", 10.0), ("unfiltered_top1", 1e9)]:
        pred = [r["top_pred"] if r["evalue"] <= eth else "UNCLASSIFIED" for r in rows]
        cov_mask = [p != "UNCLASSIFIED" for p in pred]
        n_cov = int(sum(cov_mask))
        acc_overall = float(accuracy_score(y_te, pred))
        acc_cov = float(accuracy_score([y for y, m in zip(y_te, cov_mask) if m], [p for p, m in zip(pred, cov_mask) if m])) if n_cov else 0.0
        # Strict 13-class macro F1 treating UNCLASSIFIED as error (zero TP added outside 13 classes)
        f1_per_cls = []
        for c in classes:
            tp = sum(1 for yt, yp in zip(y_te, pred) if yt == c and yp == c)
            fp = sum(1 for yt, yp in zip(y_te, pred) if yt != c and yp == c)
            fn = sum(1 for yt, yp in zip(y_te, pred) if yt == c and yp != c)
            f1_per_cls.append((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        wf1 = float(f1_score(y_te, pred, labels=classes, average="weighted", zero_division=0))
        mcc = float(matthews_corrcoef(y_te, pred))
        evalue_sweep[eth_label] = {
            "evalue_threshold": eth if eth < 1e9 else None,
            "coverage": n_cov / len(y_te),
            "n_classified": n_cov,
            "n_unclassified": len(y_te) - n_cov,
            "accuracy_on_classified": acc_cov,
            "overall_accuracy": acc_overall,
            "macro_f1_13class": float(np.mean(f1_per_cls)),
            "weighted_f1": wf1,
            "mcc": mcc,
        }

    summary = {
        "tool": "Infernal cmscan 1.1.4",
        "cm_database": str(cm_db),
        "n_cms": cm_count,
        "n_test": len(y_te),
        "cmpress_seconds": cmpress_s,
        "batch_24cpu_seconds": batch_s,
        "batch_24cpu_ms_per_seq": batch_s * 1000.0 / len(y_te),
        "single_read_B1_1cpu_ms_median": float(np.median(lat_1cpu)),
        "single_read_B1_24cpu_ms_median": float(np.median(lat_24cpu)),
        "evalue_sweep": evalue_sweep,
    }
    (OUT_DIR / "d1_infernal_summary.json").write_text(json.dumps(summary, indent=2))
    print("Infernal summary:", json.dumps({k: v["overall_accuracy"] for k, v in evalue_sweep.items()}, indent=2))


def run_blastn():
    print("\n=== [2/2] BLASTN 1-NN Baseline on Dataset 1 (train=6,320, test=2,253) ===")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ids_tr, seq_tr, y_tr, ids_te, seq_te, y_te = load_dataset("dataset1", return_ids=True)
    db_fasta = WORK_DIR / "d1_train_db.fasta"
    q_fasta = WORK_DIR / "d1_test_canonical.fasta"
    with open(db_fasta, "w") as f:
        for sid, seq in zip(ids_tr, seq_tr):
            f.write(f">{sid}\n{seq}\n")
    if not q_fasta.exists():
        with open(q_fasta, "w") as f:
            for sid, seq in zip(ids_te, seq_te):
                f.write(f">{sid}\n{seq}\n")

    id_to_label = dict(zip(ids_tr, y_tr))
    db_prefix = WORK_DIR / "d1_train_blastdb"
    subprocess.run(
        [MAKEBLASTDB_BIN, "-in", str(db_fasta), "-dbtype", "nucl", "-out", str(db_prefix)],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    classes = sorted(set(y_te))
    results = {}
    for task_name in ["blastn-short", "blastn"]:
        out_tsv = WORK_DIR / f"d1_test_{task_name}.tsv"
        t0 = time.perf_counter()
        subprocess.run(
            [
                BLASTN_BIN,
                "-task", task_name,
                "-query", str(q_fasta),
                "-db", str(db_prefix),
                "-outfmt", "6 qseqid sseqid pident length evalue bitscore",
                "-max_target_seqs", "5",
                "-num_threads", "24",
                "-evalue", "10",
                "-out", str(out_tsv),
            ],
            check=True,
        )
        batch_s = time.perf_counter() - t0

        # Measure single-read B=1 median over 50 queries
        rng = np.random.RandomState(42)
        s_idx = rng.choice(len(seq_te), size=50, replace=False)
        lats = []
        for idx in s_idx:
            qf = WORK_DIR / "single_blast_q.fasta"
            qf.write_text(f">{ids_te[idx]}\n{seq_te[idx]}\n")
            ts = time.perf_counter()
            subprocess.run(
                [
                    BLASTN_BIN,
                    "-task", task_name,
                    "-query", str(qf),
                    "-db", str(db_prefix),
                    "-outfmt", "6 qseqid sseqid evalue bitscore",
                    "-max_target_seqs", "1",
                    "-num_threads", "1",
                    "-evalue", "10",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            lats.append((time.perf_counter() - ts) * 1000.0)

        best_hit: dict[str, tuple[str, float, float, float]] = {}
        with open(out_tsv) as f:
            for line in f:
                p = line.strip().split("\t")
                if len(p) < 6:
                    continue
                qid, sid, pident, _aln_len, ev, bits = p[0], p[1], float(p[2]), int(p[3]), float(p[4]), float(p[5])
                if qid not in best_hit or bits > best_hit[qid][3] or (bits == best_hit[qid][3] and ev < best_hit[qid][2]):
                    best_hit[qid] = (sid, pident, ev, bits)

        preds, evs, bits_list, pids = [], [], [], []
        for qid in ids_te:
            if qid in best_hit:
                sid, pident, ev, bits = best_hit[qid]
                preds.append(id_to_label[sid])
                evs.append(ev)
                bits_list.append(bits)
                pids.append(pident)
            else:
                preds.append("UNCLASSIFIED")
                evs.append(1e9)
                bits_list.append(0.0)
                pids.append(0.0)

        n_hit = sum(1 for p in preds if p != "UNCLASSIFIED")
        acc = float(accuracy_score(y_te, preds))
        f1_per_cls = []
        for c in classes:
            tp = sum(1 for yt, yp in zip(y_te, preds) if yt == c and yp == c)
            fp = sum(1 for yt, yp in zip(y_te, preds) if yt != c and yp == c)
            fn = sum(1 for yt, yp in zip(y_te, preds) if yt == c and yp != c)
            f1_per_cls.append((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        wf1 = float(f1_score(y_te, preds, labels=classes, average="weighted", zero_division=0))
        mcc = float(matthews_corrcoef(y_te, preds))

        results[task_name] = {
            "n_test": len(y_te),
            "n_hits": n_hit,
            "coverage": n_hit / len(y_te),
            "accuracy": acc,
            "macro_f1": float(np.mean(f1_per_cls)),
            "weighted_f1": wf1,
            "mcc": mcc,
            "batch_24cpu_seconds": batch_s,
            "batch_24cpu_ms_per_seq": batch_s * 1000.0 / len(y_te),
            "single_read_B1_1cpu_ms_median": float(np.median(lats)),
        }
        pd.DataFrame({
            "id": ids_te,
            "y_true": y_te,
            "y_pred": preds,
            "evalue": evs,
            "bitscore": bits_list,
            "pident": pids,
        }).to_parquet(OUT_DIR / f"d1_blastn_{task_name.replace('-', '_')}_predictions.parquet", index=False)

    (OUT_DIR / "d1_blastn_summary.json").write_text(json.dumps(results, indent=2))
    print("BLASTN summary:", json.dumps(results, indent=2))


if __name__ == "__main__":
    run_infernal()
    run_blastn()
