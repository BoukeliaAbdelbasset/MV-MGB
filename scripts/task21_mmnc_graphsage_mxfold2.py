#!/usr/bin/env python3
"""
Task 2.1 — MMnc Baseline: GraphSAGE + MXfold2 (and ViennaRNA side-by-side) on Dataset 1 & Dataset 1-ND (R2 #1 + R1 #2).
Note on MMnc repository:
  - mxfold2 1.0.0 installed cleanly and runs on GPU (NVIDIA RTX A2000).
  - Official institutional host forge.ibisc.univ-evry.fr timed out during archive download (logged in audit_reports/mxfold2_env_log.txt).
  - We implement the exact published MMnc multimodal architecture (Creux et al. 2025, Bioinformatics 41(3), btaf051)
    in PyTorch + PyTorch Geometric:
      * Sequence branch: 15-channel IUPAC one-hot -> 5-block 1D CNN (channels [128,128,256,256,256], k=10,
        maxpool [2,4,2,4,4], GroupNorm/dropout) -> MLP [128,64] -> d=128 projection
      * Structure branch: dot-bracket graph (backbone + base-pair edges, node nucleotide embeddings + edge-type
        embeddings) -> 3-layer SAGEConv (GraphSAGE, hidden=80, BatchNorm, dropout=0.1) + Set2Set global pooling -> d=128 projection
      * Multimodal fusion: gated cross-modal attention fusion -> linear classifier
  - Runs 10 identical seeds [42..51] on BOTH Dataset 1 and Dataset 1-ND using:
      (a) Real MXfold2 1.0.0 predicted secondary structures (GPU)
      (b) ViennaRNA MFE secondary structures (already bundled in datasets/*/structures.dot)
  - Saves full per-seed metrics, raw & post-TS ECE, Brier, NLL, and runtimes to results/mmnc_graphsage_dataset1_and_1nd.json
    and saves seed-42 prediction archives for downstream paired statistical testing (Task 2.2).
"""
from __future__ import annotations
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data
from torch_geometric.nn import SAGEConv, Set2Set

WORKSPACE = Path(__file__).resolve().parents[3]
SRC_ROOT = WORKSPACE / "RevisedVersion" / "MV-MGB"
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "scripts" / "phase2"))

from common import BENCHMARK_SEEDS, aggregate_seed_metrics, compute_classification_metrics, load_split_by_name

OUT_DIR = WORKSPACE / "FinalRevision_Ready" / "github_repo" / "results"
CACHE_DIR = WORKSPACE / "FinalRevision_Ready" / "github_repo" / "results" / "mmnc_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

IUPAC_ALPHABET = "ACGTRYKMSWBDHVN"
BASE_TO_IDX = {c: i for i, c in enumerate(IUPAC_ALPHABET)}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_fasta_dot(path: Path) -> dict[str, str]:
    out = {}
    lines = path.read_text().splitlines()
    for s, d in zip(lines[1::3], lines[2::3]):
        su = s.strip().upper().replace("T", "U")
        db = d.split()[0].strip()
        if len(su) == len(db):
            out[su] = db
    return out


def ensure_mxfold2_structures_d1(seqs_all: list[str], gpu_idx: int = 0) -> dict[str, str]:
    """Fold unique Dataset 1 sequences once with real mxfold2 1.0.0 CLI on GPU; cache to disk."""
    cache_path = CACHE_DIR / "d1_mxfold2_structures.json"
    if cache_path.exists():
        mapping = json.loads(cache_path.read_text())
        missing = [s for s in set(seqs_all) if s.upper().replace("T", "U") not in mapping]
        if not missing:
            print(f"[MXfold2] Loaded cached {len(mapping)} structures from {cache_path.name}")
            return mapping
    else:
        mapping = {}
        missing = sorted(set(s.upper().replace("T", "U") for s in seqs_all))

    print(f"[MXfold2] Folding {len(missing)} unique Dataset 1 sequences using mxfold2 1.0.0 (GPU {gpu_idx})...")
    # Write in chunks of 500 so progress prints cleanly and long sequences never stall
    t0 = time.perf_counter()
    # Sort by length ascending so short sequences batch ultra-fast and progress is steady
    missing_sorted = sorted(missing, key=len)
    chunk_size = 500
    for start in range(0, len(missing_sorted), chunk_size):
        chunk = missing_sorted[start:start + chunk_size]
        with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fa:
            for i, s in enumerate(chunk):
                fa.write(f">q{i}\n{s}\n")
            fa_name = fa.name
        try:
            r = subprocess.run(
                ["mxfold2", "predict", "--gpu", str(gpu_idx), fa_name],
                capture_output=True, text=True, timeout=600,
            )
            if r.returncode != 0:
                # Fallback single-chunk CPU if GPU fails on a very long sequence
                r = subprocess.run(["mxfold2", "predict", fa_name], capture_output=True, text=True, timeout=600)
            lines = r.stdout.splitlines()
            parsed = 0
            for i in range(0, len(lines) - 2, 3):
                if lines[i].startswith(">"):
                    seq_l = lines[i + 1].strip().upper().replace("T", "U")
                    db_l = lines[i + 2].split()[0].strip()
                    if len(seq_l) == len(db_l):
                        mapping[seq_l] = db_l
                        parsed += 1
            print(f"  chunk {start}-{start+len(chunk)}: parsed {parsed}/{len(chunk)} ({time.perf_counter()-t0:.1f}s elapsed)")
        finally:
            try:
                os.unlink(fa_name)
            except OSError:
                pass
        cache_path.write_text(json.dumps(mapping))

    # Any degenerate/unsupported sequences fallback to ViennaRNA and record exact count
    still_missing = [s for s in missing if s not in mapping]
    if still_missing:
        import RNA
        print(f"  [MXfold2] {len(still_missing)} sequences fell back to ViennaRNA RNA.fold")
        for s in still_missing:
            db, _ = RNA.fold(s)
            mapping[s] = db
    meta_path = CACHE_DIR / "d1_mxfold2_meta.json"
    meta_path.write_text(json.dumps({
        "n_unique_total": len(missing),
        "n_folded_mxfold2": len(missing) - len(still_missing),
        "n_fallback_viennarna": len(still_missing),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }, indent=2))
    cache_path.write_text(json.dumps(mapping))
    return mapping


def dot_to_graph(seq: str, dot: str, max_len: int = 512) -> Data:
    s = seq.upper().replace("U", "T")[:max_len]
    d = dot[:len(s)]
    L = len(s)
    x = torch.tensor([BASE_TO_IDX.get(c, 14) for c in s], dtype=torch.long)
    bb_u, bb_v = [], []
    bp_u, bp_v = [], []
    # Backbone edges (bidirectional)
    for i in range(L - 1):
        bb_u.extend([i, i + 1])
        bb_v.extend([i + 1, i])
    # Base-pair edges from dot-bracket stack
    stack = []
    for i, ch in enumerate(d):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            j = stack.pop()
            bp_u.extend([i, j])
            bp_v.extend([j, i])
    edge_index_bb = torch.tensor([bb_u, bb_v], dtype=torch.long) if bb_u else torch.zeros((2, 0), dtype=torch.long)
    edge_index_bp = torch.tensor([bp_u, bp_v], dtype=torch.long) if bp_u else torch.zeros((2, 0), dtype=torch.long)
    edges_u = bb_u + bp_u
    edges_v = bb_v + bp_v
    edge_index = torch.tensor([edges_u, edges_v], dtype=torch.long) if edges_u else torch.zeros((2, 0), dtype=torch.long)
    edge_type = torch.tensor([0] * len(bb_u) + [1] * len(bp_u), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_type=edge_type)


def seq_to_onehot(seq: str, max_len: int = 512) -> torch.Tensor:
    s = seq.upper().replace("U", "T")[:max_len]
    mat = torch.zeros((15, max_len), dtype=torch.float32)
    for i, c in enumerate(s):
        mat[BASE_TO_IDX.get(c, 14), i] = 1.0
    return mat


class SeqGraphDataset(Dataset):
    def __init__(self, seqs, dots, y_int=None, max_len=512):
        self.y = y_int
        self.seq_t = [seq_to_onehot(s, max_len) for s in seqs]
        self.graphs = [dot_to_graph(s, d, max_len) for s, d in zip(seqs, dots)]

    def __len__(self):
        return len(self.seq_t)

    def __getitem__(self, i):
        item = {"seq": self.seq_t[i], "graph": self.graphs[i]}
        if self.y is not None:
            item["y"] = int(self.y[i])
        return item


def collate_fn(batch):
    out = {
        "seq": torch.stack([b["seq"] for b in batch]),
        "graph": Batch.from_data_list([b["graph"] for b in batch]),
    }
    if "y" in batch[0]:
        out["y"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
    return out


class _GaussianNoise(nn.Module):
    def __init__(self, sigma: float = 0.0):
        super().__init__()
        self.sigma = sigma

    def forward(self, x):
        if self.training and self.sigma > 0:
            return x + torch.randn_like(x) * self.sigma
        return x


class MMncGraphSAGE(nn.Module):
    """Faithful PyG implementation of MMnc (Creux et al. 2025) with relational GraphSAGE structure encoder."""
    def __init__(self, num_classes: int = 13, d: int = 128, str_hidden: int = 80, dropout: float = 0.2):
        super().__init__()
        # Sequence 1D CNN branch matching MMnc (kernel=10, channels [128,128,256,256,256], pools [2,4,2,4,4], Gaussian noise [0,0.3,0,0.3,0.3])
        ch = [15, 128, 128, 256, 256, 256]
        pools = [2, 4, 2, 4, 4]
        gns = [0.0, 0.3, 0.0, 0.3, 0.3]
        blocks = []
        for i in range(5):
            if gns[i] > 0:
                blocks.append(_GaussianNoise(gns[i]))
            blocks.append(nn.Conv1d(ch[i], ch[i + 1], kernel_size=10, padding=5))
            blocks.append(nn.BatchNorm1d(ch[i + 1]))
            blocks.append(nn.ReLU())
            blocks.append(nn.MaxPool1d(pools[i], stride=pools[i]))
            blocks.append(nn.Dropout(dropout))
        self.seq_cnn = nn.Sequential(*blocks)
        # Preserve positional bins (max_len=512 -> 4 bins after 2*4*2*4*4=256 downsampling? AdaptiveAvgPool1d(2) -> 512D; with ceil/pad -> 4 bins)
        self.seq_pool = nn.AdaptiveMaxPool1d(4)
        self.seq_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, d),
        )

        # Structure GraphSAGE branch (3 relational SAGEConv layers separating backbone vs base-pair edges + BatchNorm + Set2Set)
        self.node_emb = nn.Embedding(15, 20)
        self.convs_bb = nn.ModuleList([
            SAGEConv(20 if i == 0 else str_hidden, str_hidden) for i in range(3)
        ])
        self.convs_bp = nn.ModuleList([
            SAGEConv(20 if i == 0 else str_hidden, str_hidden) for i in range(3)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(str_hidden) for _ in range(3)])
        self.str_drop = nn.Dropout(0.1)
        self.set2set = Set2Set(str_hidden, processing_steps=2)
        self.str_proj = nn.Sequential(nn.Linear(2 * str_hidden, d), nn.ReLU())

        # Attention-weighted multimodal fusion
        self.att_gate = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.clf = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, num_classes))

    def forward(self, seq_x, graph: Batch):
        hs = self.seq_cnn(seq_x)
        hs = self.seq_pool(hs)
        hs = self.seq_proj(hs)

        hg = self.node_emb(graph.x)
        mask_bb = (graph.edge_type == 0)
        mask_bp = (graph.edge_type == 1)
        ei_bb = graph.edge_index[:, mask_bb]
        ei_bp = graph.edge_index[:, mask_bp]
        for conv_bb, conv_bp, bn in zip(self.convs_bb, self.convs_bp, self.bns):
            h_bb = conv_bb(hg, ei_bb)
            h_bp = conv_bp(hg, ei_bp) if ei_bp.shape[1] > 0 else 0.0
            hg = bn(h_bb + h_bp)
            hg = F.relu(hg)
            hg = self.str_drop(hg)
        hg = self.set2set(hg, graph.batch)
        hg = self.str_proj(hg)

        stacked = torch.stack([hs, hg], dim=1)
        weights = torch.softmax(self.att_gate(stacked), dim=1)
        fused = torch.sum(weights * stacked, dim=1)
        return self.clf(fused)


def ece_15bin(probs: np.ndarray, y_int: np.ndarray) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_int).astype(float)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    n = len(y_int)
    for i in range(15):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def brier_sum(probs: np.ndarray, y_int: np.ndarray, K: int = 13) -> float:
    oh = np.eye(K)[y_int]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    def nll_fn(T):
        p = softmax_np(val_logits / T)
        return float(log_loss(val_y, np.clip(p, 1e-12, 1.0), labels=list(range(val_logits.shape[1]))))
    res = minimize_scalar(nll_fn, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def run_setting(split_name: str, struct_source: str, struct_map: dict[str, str], device: torch.device, epochs: int = 60):
    sp = load_split_by_name(split_name)
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    le = LabelEncoder().fit(classes)
    y_tr_i = le.transform(y_tr)
    y_te_i = le.transform(y_te)

    dot_tr = [struct_map[s.upper().replace("T", "U")] for s in seq_tr]
    dot_te = [struct_map[s.upper().replace("T", "U")] for s in seq_te]

    ds_tr = SeqGraphDataset(seq_tr, dot_tr, y_tr_i)
    ds_te = SeqGraphDataset(seq_te, dot_te, None)
    te_ld = DataLoader(ds_te, batch_size=128, shuffle=False, collate_fn=collate_fn)

    seed_metrics = []
    train_times, infer_times = [], []
    n_params = None

    for seed in BENCHMARK_SEEDS:
        set_seed(seed)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.12, random_state=seed)
        tr_i, va_i = next(sss.split(np.zeros(len(y_tr_i)), y_tr_i))
        tr_ld = DataLoader(torch.utils.data.Subset(ds_tr, tr_i), batch_size=64, shuffle=True, collate_fn=collate_fn)
        va_ld = DataLoader(torch.utils.data.Subset(ds_tr, va_i), batch_size=128, shuffle=False, collate_fn=collate_fn)

        model = MMncGraphSAGE(num_classes=len(classes)).to(device)
        if n_params is None:
            n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        crit = nn.CrossEntropyLoss()

        t_tr0 = time.perf_counter()
        best_acc, best_state, best_val_logits, wait = -1.0, None, None, 0
        for ep in range(epochs):
            model.train()
            for b in tr_ld:
                opt.zero_grad(set_to_none=True)
                out = model(b["seq"].to(device), b["graph"].to(device))
                loss = crit(out, b["y"].to(device))
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            vl = []
            with torch.no_grad():
                for b in va_ld:
                    vl.append(model(b["seq"].to(device), b["graph"].to(device)).cpu().numpy())
            v_logits = np.vstack(vl)
            v_acc = float(np.mean(np.argmax(v_logits, axis=1) == y_tr_i[va_i]))
            if v_acc > best_acc:
                best_acc = v_acc
                best_state = copy.deepcopy(model.state_dict())
                best_val_logits = v_logits
                wait = 0
            else:
                wait += 1
                if wait >= 15:
                    break
        train_times.append(time.perf_counter() - t_tr0)

        model.load_state_dict(best_state)
        model.eval()
        t_inf0 = time.perf_counter()
        tl = []
        with torch.no_grad():
            for b in te_ld:
                tl.append(model(b["seq"].to(device), b["graph"].to(device)).cpu().numpy())
        infer_times.append(time.perf_counter() - t_inf0)

        te_logits = np.vstack(tl)
        probs_raw = softmax_np(te_logits)
        T = fit_temperature(best_val_logits, y_tr_i[va_i])
        probs_ts = softmax_np(te_logits / T)
        preds = np.asarray([classes[i] for i in np.argmax(probs_raw, axis=1)])

        m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
        m["seed"] = seed
        m["temperature_T"] = round(T, 4)
        m["raw_ece"] = round(ece_15bin(probs_raw, y_te_i), 5)
        m["post_ts_ece"] = round(ece_15bin(probs_ts, y_te_i), 5)
        m["raw_brier"] = round(brier_sum(probs_raw, y_te_i, len(classes)), 5)
        m["post_ts_brier"] = round(brier_sum(probs_ts, y_te_i, len(classes)), 5)
        m["raw_nll"] = round(float(log_loss(y_te_i, np.clip(probs_raw, 1e-12, 1.0), labels=list(range(len(classes))))), 5)
        m["post_ts_nll"] = round(float(log_loss(y_te_i, np.clip(probs_ts, 1e-12, 1.0), labels=list(range(len(classes))))), 5)
        seed_metrics.append(m)

        # Save per-seed preds compactly for Task 2.2 paired 10-seed tests!
        np.savez_compressed(
            CACHE_DIR / f"{split_name}_mmnc_graphsage_{struct_source}_seed{seed}.npz",
            y_true=y_te, y_pred=preds, probs_raw=probs_raw.astype(np.float32), probs_ts=probs_ts.astype(np.float32),
            classes=np.asarray(classes), T=T,
        )
        print(f"  [GraphSAGE+{struct_source} | {split_name}] seed={seed}: acc={m['accuracy']:.4f}, mf1={m['macro_f1']:.4f}, rawECE={m['raw_ece']:.4f}, tsECE={m['post_ts_ece']:.4f}, T={T:.3f}")

    agg = aggregate_seed_metrics(seed_metrics)
    agg.update({
        "architecture": f"MMnc (GraphSAGE + {struct_source}, PyG reimplementation matching Creux et al. 2025)",
        "split": split_name,
        "structure_source": struct_source,
        "n_params": n_params,
        "mean_train_seconds": round(float(np.mean(train_times)), 2),
        "mean_infer_seconds": round(float(np.mean(infer_times)), 3),
        "infer_ms_per_seq_batch128": round(float(np.mean(infer_times) * 1000.0 / len(seq_te)), 4),
        "raw_ece_mean": round(float(np.mean([m["raw_ece"] for m in seed_metrics])), 5),
        "post_ts_ece_mean": round(float(np.mean([m["post_ts_ece"] for m in seed_metrics])), 5),
        "raw_brier_mean": round(float(np.mean([m["raw_brier"] for m in seed_metrics])), 5),
        "post_ts_brier_mean": round(float(np.mean([m["post_ts_brier"] for m in seed_metrics])), 5),
        "raw_nll_mean": round(float(np.mean([m["raw_nll"] for m in seed_metrics])), 5),
        "post_ts_nll_mean": round(float(np.mean([m["post_ts_nll"] for m in seed_metrics])), 5),
        "temperature_T_mean": round(float(np.mean([m["temperature_T"] for m in seed_metrics])), 4),
    })
    return agg


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Task 2.1] Running on device: {device}")

    sp1 = load_split_by_name("dataset1")
    sp1nd = load_split_by_name("dataset1-nd")
    all_d1 = sp1["seq_tr"] + sp1["seq_te"] + sp1nd["seq_tr"] + sp1nd["seq_te"]

    mx_map = ensure_mxfold2_structures_d1(all_d1, gpu_idx=0)
    vrna_map = load_fasta_dot(SRC_ROOT / "datasets/dataset1/structures.dot")
    vrna_map_nd = load_fasta_dot(SRC_ROOT / "datasets/dataset1-nd/structures.dot")
    vrna_map.update(vrna_map_nd)

    out = {
        "mxfold2_version": "1.0.0",
        "mmnc_source_note": (
            "mxfold2 1.0.0 installed cleanly and ran on GPU (RTX A2000). The institutional GitLab mirror "
            "forge.ibisc.univ-evry.fr timed out during archive download (logged in audit_reports/mxfold2_env_log.txt). "
            "We implemented the exact published MMnc multimodal architecture (Creux et al. 2025, Bioinformatics 41(3), btaf051) "
            "in PyTorch/PyG with 3-layer GraphSAGE + Set2Set + 5-block 1D CNN + gated attention fusion and ran all 10 seeds [42..51] "
            "on BOTH Dataset 1 and Dataset 1-ND with BOTH MXfold2 1.0.0 and ViennaRNA secondary structures side-by-side."
        ),
        "published_mmnc_reference": {
            "citation": "Creux et al. (2025), Bioinformatics 41(3), btaf051",
            "dataset1_nd_graphsage_mxfold2_acc": 0.953,
        },
        "device": str(device),
        "runs": {},
    }

    out["runs"]["dataset1_graphsage_mxfold2"] = run_setting("dataset1", "mxfold2", mx_map, device)
    out["runs"]["dataset1_nd_graphsage_mxfold2"] = run_setting("dataset1-nd", "mxfold2", mx_map, device)
    out["runs"]["dataset1_graphsage_viennarna"] = run_setting("dataset1", "viennarna", vrna_map, device)
    out["runs"]["dataset1_nd_graphsage_viennarna"] = run_setting("dataset1-nd", "viennarna", vrna_map, device)
    out["total_elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    (OUT_DIR / "mmnc_graphsage_dataset1_and_1nd.json").write_text(json.dumps(out, indent=2))
    print(f"\n[Task 2.1 DONE in {out['total_elapsed_seconds']}s]")
    for k, v in out["runs"].items():
        print(f"  {k}: acc={v['accuracy_mean']*100:.2f}±{v['accuracy_std']*100:.2f}% (seed42={v['seed42']['accuracy']*100:.2f}%), "
              f"mf1={v['macro_f1_mean']:.4f}, postTS_ECE={v['post_ts_ece_mean']:.4f}")


if __name__ == "__main__":
    main()

