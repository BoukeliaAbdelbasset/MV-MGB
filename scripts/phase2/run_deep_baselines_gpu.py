#!/usr/bin/env python3
"""
Phase 2: Properly Tuned Deep Learning Baselines + MMnc (Creux et al. 2025) on GPU.
Models:
  - ncrna_deep (5-layer 1D CNN)
  - ncrdeep (2-layer 1D CNN + Dense)
  - bilstm (Embedding + BiLSTM + Masked Mean Pooling)
  - cnn_bilstm_attn (1D CNN + BiLSTM + Masked Attention Pooling)
  - transformer (Pre-LN 4-layer Transformer + Sinusoidal PosEnc + Masked Mean Pooling + Warmup+Cosine)
  - mmnc (Official Creux et al. 2025 CNN + GIN Sequence+Structure Multimodal GNN)
All hyperparameter tuning happens strictly inside an inner 15% stratified validation split of train.
Runs all 10 seeds (42..51) on dataset1, dataset1-nd, dataset2, and ncrna_deep across Rfam41/177 + homology/clan splits.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))


def _import_mmnc():
    """Import official MMnc modules without colliding with MV-MGB's src/ package."""
    import importlib
    import tempfile
    mmnc_dir = os.environ.get("MV_MGB_MMNC_DIR", os.path.join(tempfile.gettempdir(), "MMnc"))
    saved_src = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "src" or k.startswith("src.")}
    saved_utils = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "utils" or k.startswith("utils.")}
    saved_path = sys.path[:]
    sys.path = [mmnc_dir] + [p for p in saved_path if p not in ("", str(ROOT), str(ROOT))]
    importlib.invalidate_caches()
    try:
        import src.MMnc as mmnc_mod  # noqa
        import utils.data_utils as mmnc_du  # noqa
        return mmnc_mod.MMnc, mmnc_du
    finally:
        sys.path = saved_path
        for k in [k for k in list(sys.modules) if k == "src" or k.startswith("src.")]:
            sys.modules.pop(k, None)
        for k in [k for k in list(sys.modules) if k == "utils" or k.startswith("utils.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_src)
        sys.modules.update(saved_utils)
        importlib.invalidate_caches()

from common import (  # noqa: E402
    RAW_DIR,
    aggregate_seed_metrics,
    compute_classification_metrics,
    ensure_dirs,
    get_viennarna_structures_cached,
    load_split_by_name,
)
from src.config import BENCHMARK_SEEDS  # noqa: E402

CHAR_MAP = {"A": 1, "C": 2, "G": 3, "U": 4, "T": 4, "N": 5}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_onehot(seq: str) -> torch.Tensor:
    s = seq.upper().replace("T", "U")
    idx = [CHAR_MAP.get(c, 5) - 1 for c in s]
    t = torch.zeros((5, len(idx)), dtype=torch.float32)
    for pos, ch_i in enumerate(idx):
        t[ch_i, pos] = 1.0
    return t


def encode_tokens(seq: str) -> torch.Tensor:
    s = seq.upper().replace("T", "U")
    return torch.tensor([CHAR_MAP.get(c, 5) for c in s], dtype=torch.long)


class SeqDataset(Dataset):
    def __init__(self, seqs: list[str], labels: np.ndarray | None, mode: str = "onehot"):
        fn = encode_onehot if mode == "onehot" else encode_tokens
        self.items = [fn(s) for s in seqs]
        self.lengths = [len(s) for s in seqs]
        self.labels = labels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        x = self.items[idx]
        if self.labels is None:
            return x
        return x, int(self.labels[idx])


class LengthBucketBatchSampler(torch.utils.data.Sampler):
    """Length-bucketed sampler so sequences aren't all padded to max dataset length (1,182 nt)."""
    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, shuffle: bool = True):
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def _make_batches(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        order = np.argsort(self.lengths + (rng.uniform(-10.0, 10.0, len(self.lengths)) if self.shuffle else 0.0))
        batches = [order[i : i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        self.epoch += 1
        for b in self._make_batches():
            yield b

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_onehot(batch):
    has_y = isinstance(batch[0], tuple)
    xs = [b[0] if has_y else b for b in batch]
    max_l = max(x.shape[1] for x in xs)
    # Pad at least to 16 so multi-stride maxpool in 5-layer CNN never hits len 0
    max_l = max(max_l, 32)
    out = torch.zeros((len(xs), 5, max_l), dtype=torch.float32)
    lengths = torch.tensor([x.shape[1] for x in xs], dtype=torch.long)
    for i, x in enumerate(xs):
        out[i, :, : x.shape[1]] = x
    if not has_y:
        return out, lengths
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return out, lengths, ys


def collate_tokens(batch):
    has_y = isinstance(batch[0], tuple)
    xs = [b[0] if has_y else b for b in batch]
    max_l = max(len(x) for x in xs)
    out = torch.zeros((len(xs), max_l), dtype=torch.long)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    for i, x in enumerate(xs):
        out[i, : len(x)] = x
    if not has_y:
        return out, lengths
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return out, lengths, ys


class NCRNADeepCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(5, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=5, padding=2), nn.BatchNorm1d(256), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(256, 256, kernel_size=3, padding=1), nn.BatchNorm1d(256), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(256, 512, kernel_size=3, padding=1), nn.BatchNorm1d(512), nn.GELU(), nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 128), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(128, num_classes))

    def forward(self, x, lengths=None):
        return self.fc(self.conv(x).squeeze(-1))


class NCRDeepCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(5, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(4),
        )
        self.fc = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, x, lengths=None):
        return self.fc(self.conv(x).flatten(1))


class BiLSTMClassifier(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int = 64, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embed = nn.Embedding(6, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, 128), nn.GELU(), nn.Linear(128, num_classes))

    def forward(self, x, lengths=None):
        emb = self.embed(x)
        out, _ = self.lstm(emb)
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(pooled)


class CNNBiLSTMAttention(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int = 64, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embed = nn.Embedding(6, embed_dim, padding_idx=0)
        self.conv = nn.Sequential(nn.Conv1d(embed_dim, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.GELU())
        self.lstm = nn.LSTM(128, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, 128), nn.GELU(), nn.Linear(128, num_classes))

    def forward(self, x, lengths=None):
        emb = self.embed(x).transpose(1, 2)
        c = self.conv(emb).transpose(1, 2)
        out, _ = self.lstm(c)
        scores = self.attn(out).squeeze(-1)
        scores = scores.masked_fill(x == 0, -1e9)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = torch.sum(w * out, dim=1)
        return self.fc(context)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class ProperTransformer(nn.Module):
    """Properly engineered Pre-LN 4-layer Transformer with masked pooling and sinusoidal positional encoding."""
    def __init__(self, num_classes: int, d_model: int = 128, nhead: int = 4, num_layers: int = 4, dropout: float = 0.15):
        super().__init__()
        self.embed = nn.Embedding(6, d_model, padding_idx=0)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=2048)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x, lengths=None):
        h = self.drop(self.pos(self.embed(x)))
        pad_mask = (x == 0)
        h = self.norm(self.encoder(h, src_key_padding_mask=pad_mask))
        valid = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


def build_model_and_mode(name: str, num_classes: int, cfg: dict) -> tuple[nn.Module, str]:
    dp = float(cfg.get("dropout", 0.2))
    if name == "ncrna_deep":
        return NCRNADeepCNN(num_classes, dropout=dp), "onehot"
    if name == "ncrdeep":
        return NCRDeepCNN(num_classes, dropout=dp), "onehot"
    if name == "bilstm":
        return BiLSTMClassifier(num_classes, hidden_dim=int(cfg.get("hidden_dim", 128)), dropout=dp), "tokens"
    if name == "cnn_bilstm_attn":
        return CNNBiLSTMAttention(num_classes, hidden_dim=int(cfg.get("hidden_dim", 128)), dropout=dp), "tokens"
    if name == "transformer":
        return ProperTransformer(num_classes, d_model=int(cfg.get("d_model", 128)), dropout=dp), "tokens"
    raise ValueError(name)


def train_and_eval_torch_model(
    model_name: str,
    seq_tr: list[str],
    y_tr_int: np.ndarray,
    seq_te: list[str],
    num_classes: int,
    cfg: dict,
    seed: int,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 64,
    val_frac: float = 0.12,
    patience: int = 8,
) -> dict:
    set_seed(seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, va_idx = next(sss.split(np.zeros(len(y_tr_int)), y_tr_int))

    model, mode = build_model_and_mode(model_name, num_classes, cfg)
    model = model.to(device)
    collate_fn = collate_onehot if mode == "onehot" else collate_tokens

    tr_ds = SeqDataset([seq_tr[i] for i in tr_idx], y_tr_int[tr_idx], mode=mode)
    va_ds = SeqDataset([seq_tr[i] for i in va_idx], y_tr_int[va_idx], mode=mode)
    te_ds = SeqDataset(seq_te, None, mode=mode)

    tr_sampler = LengthBucketBatchSampler(tr_ds.lengths, batch_size=batch_size, seed=seed, shuffle=True)
    va_batches = LengthBucketBatchSampler(va_ds.lengths, batch_size=128, shuffle=False)._make_batches()
    te_batches = LengthBucketBatchSampler(te_ds.lengths, batch_size=128, shuffle=False)._make_batches()
    va_order = [i for b in va_batches for i in b]
    te_order = [i for b in te_batches for i in b]

    tr_ld = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate_fn, num_workers=0)
    va_ld = DataLoader(va_ds, batch_sampler=va_batches, collate_fn=collate_fn, num_workers=0)
    te_ld = DataLoader(te_ds, batch_sampler=te_batches, collate_fn=collate_fn, num_workers=0)

    lr = float(cfg["lr"])
    wd = float(cfg["weight_decay"])
    opt_name = cfg.get("optimizer", "adamw")
    if opt_name == "amsgrad":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd, amsgrad=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    total_steps = max(1, epochs * len(tr_ld))
    warmup_steps = max(1, int(0.10 * total_steps))

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None
    best_val_logits = None
    wait = 0

    for ep in range(epochs):
        model.train()
        for xb, lb, yb in tr_ld:
            xb, lb, yb = xb.to(device), lb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb, lb)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        model.eval()
        val_logits_l = []
        with torch.no_grad():
            for xb, lb, _ in va_ld:
                xb, lb = xb.to(device), lb.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    val_logits_l.append(model(xb, lb).float().cpu().numpy())
        v_cat = np.vstack(val_logits_l)
        v_logits = np.empty_like(v_cat)
        v_logits[va_order] = v_cat
        v_acc = float(np.mean(np.argmax(v_logits, axis=1) == y_tr_int[va_idx]))
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_state = copy.deepcopy(model.state_dict())
            best_val_logits = v_logits
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    te_logits_l = []
    with torch.no_grad():
        for xb, lb in te_ld:
            xb, lb = xb.to(device), lb.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                te_logits_l.append(model(xb, lb).float().cpu().numpy())
    te_cat = np.vstack(te_logits_l)
    te_logits = np.empty_like(te_cat)
    te_logits[te_order] = te_cat
    n_params = int(sum(p.numel() for p in model.parameters()))
    return {
        "n_params": n_params,
        "best_val_acc": best_val_acc,
        "val_logits": best_val_logits,
        "val_y_int": y_tr_int[va_idx],
        "test_logits": te_logits,
    }


def tune_model_on_dataset(model_name: str, seq_tr: list[str], y_tr_int: np.ndarray, num_classes: int, device: torch.device) -> tuple[dict, list[dict]]:
    grids = {
        "ncrna_deep": [
            {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-4, "optimizer": "amsgrad"},
            {"lr": 2e-3, "dropout": 0.3, "weight_decay": 1e-3, "optimizer": "adamw"},
            {"lr": 5e-4, "dropout": 0.2, "weight_decay": 1e-3, "optimizer": "adamw"},
        ],
        "ncrdeep": [
            {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-4, "optimizer": "adamw"},
            {"lr": 2e-3, "dropout": 0.3, "weight_decay": 1e-3, "optimizer": "adamw"},
            {"lr": 5e-4, "dropout": 0.2, "weight_decay": 1e-4, "optimizer": "adamw"},
        ],
        "bilstm": [
            {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-4, "hidden_dim": 128},
            {"lr": 2e-3, "dropout": 0.25, "weight_decay": 1e-3, "hidden_dim": 128},
            {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-3, "hidden_dim": 192},
        ],
        "cnn_bilstm_attn": [
            {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-4, "hidden_dim": 128},
            {"lr": 2e-3, "dropout": 0.25, "weight_decay": 1e-3, "hidden_dim": 128},
            {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-3, "hidden_dim": 192},
        ],
        "transformer": [
            {"lr": 5e-4, "dropout": 0.1, "weight_decay": 1e-3, "d_model": 128},
            {"lr": 1e-3, "dropout": 0.15, "weight_decay": 1e-2, "d_model": 128},
            {"lr": 1.5e-3, "dropout": 0.2, "weight_decay": 1e-2, "d_model": 192},
        ],
    }
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_sub_i, va_sub_i = next(sss.split(np.zeros(len(y_tr_int)), y_tr_int))
    sub_seqs = [seq_tr[i] for i in tr_sub_i]
    sub_y = y_tr_int[tr_sub_i]
    hold_seqs = [seq_tr[i] for i in va_sub_i]
    hold_y = y_tr_int[va_sub_i]

    best_cfg, best_acc, trace = None, -1.0, []
    for cfg in grids[model_name]:
        out = train_and_eval_torch_model(model_name, sub_seqs, sub_y, hold_seqs, num_classes, cfg, seed=42, device=device, epochs=45, patience=10)
        acc = float(np.mean(np.argmax(out["test_logits"], axis=1) == hold_y))
        trace.append({"config": cfg, "inner_val_accuracy": acc})
        print(f"    [Tune {model_name}] {cfg} -> val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
    return best_cfg, trace


# ================= MMnc (Creux et al. 2025, Sequence+Structure) =================
def _load_mmnc_structures_for_split(split_name: str, seq_tr: list[str], seq_te: list[str]) -> tuple[list[str], list[str]]:
    """Use MMnc/data/D1 MXfold2 dot-bracket structures where matched and ViennaRNA RNA.fold for any remaining."""
    import tempfile
    mmnc_dir = Path(os.environ.get("MV_MGB_MMNC_DIR", str(Path(tempfile.gettempdir()) / "MMnc")))
    seq_to_dot = {}
    for pdot in [mmnc_dir / "data/D1/train_structure.dot", mmnc_dir / "data/D1/test_structure.dot"]:
        if pdot.exists():
            lines = pdot.read_text().splitlines()
            for s, d in zip(lines[1::3], lines[2::3]):
                s_u = s.strip().upper().replace("T", "U")
                db = d.split()[0].strip()
                if len(s_u) == len(db):
                    seq_to_dot[s_u] = db

    all_seqs = seq_tr + seq_te
    missing_idx = [i for i, s in enumerate(all_seqs) if s.upper().replace("T", "U") not in seq_to_dot]
    if missing_idx:
        folded = get_viennarna_structures_cached(f"{split_name}_mmnc_missing", [all_seqs[i] for i in missing_idx])
        for i, db in zip(missing_idx, folded):
            seq_to_dot[all_seqs[i].upper().replace("T", "U")] = db

    dot_tr = [seq_to_dot[s.upper().replace("T", "U")] for s in seq_tr]
    dot_te = [seq_to_dot[s.upper().replace("T", "U")] for s in seq_te]
    return dot_tr, dot_te


class MMncGraphSeqDataset(Dataset):
    def __init__(self, seqs: list[str], dots: list[str], y_int: np.ndarray | None, mmnc_du, max_len: int = 512):
        self.y = y_int
        self.seq_tensors = [mmnc_du.cnn_tokenizer(s, max_len=max_len) for s in seqs]
        self.graphs = []
        for idx, (s, d) in enumerate(zip(seqs, dots)):
            s_t = s.upper().replace("U", "T")
            s_t = "".join(c if c in "ACGTRYKMSWBDHVN" else "N" for c in s_t)
            g = mmnc_du.create_graph(s_t, d, identifier=str(idx), str_nodes="emb", str_edges="emb")
            self.graphs.append(mmnc_du.graph_to_pyg(g, x_type="long"))

    def __len__(self):
        return len(self.seq_tensors)

    def __getitem__(self, idx):
        item = {"seq": self.seq_tensors[idx], "str": self.graphs[idx]}
        if self.y is not None:
            item["y"] = int(self.y[idx])
        return item


def mmnc_collate(batch):
    from torch_geometric.data import Batch
    out = {
        "input_ids": torch.stack([b["seq"] for b in batch]),
        "graph": Batch.from_data_list([b["str"] for b in batch]),
    }
    if "y" in batch[0]:
        out["y"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
    return out


def run_mmnc_10seeds(split_name: str, device: torch.device):
    OfficialMMnc, mmnc_du = _import_mmnc()
    print(f"\n=== Running Official MMnc (Creux et al. 2025, Sequence+Structure) 10-seed on {split_name} ===")
    sp = load_split_by_name(split_name)
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)

    dot_tr, dot_te = _load_mmnc_structures_for_split(split_name, seq_tr, seq_te)

    # Pre-build graphs once (graph encoding is deterministic)
    t0 = time.perf_counter()
    ds_tr_all = MMncGraphSeqDataset(seq_tr, dot_tr, y_tr_int, mmnc_du=mmnc_du, max_len=512)
    ds_te = MMncGraphSeqDataset(seq_te, dot_te, None, mmnc_du=mmnc_du, max_len=512)
    te_ld = DataLoader(ds_te, batch_size=128, shuffle=False, collate_fn=mmnc_collate)
    print(f"  Built MMnc graphs (tr={len(ds_tr_all)}, te={len(ds_te)}) in {time.perf_counter()-t0:.1f}s")

    seq_args = {
        "seq_model": "CNN",
        "seq_max_len": 512,
        "seq_in_channels": 15,
        "seq_gn": [0, 0.3, 0, 0.3, 0.3],
        "seq_kernel_size": 10,
        "seq_conv_hidden": [128, 128, 256, 256, 256],
        "seq_maxpool": [2, 4, 2, 4, 4],
        "seq_lin_hidden": [128, 64],
        "seq_conv_dropout": 0.2,
        "seq_lin_dropout": 0.2,
        "seq_init": "xavier_uniform",
    }
    str_args = {
        "str_conv_type": "GIN",
        "str_pooling": "set2set",
        "str_norm": "batch",
        "str_num_embeddings": 15,
        "str_input_dim": 20,
        "str_hidden": 80,
        "str_n_conv": 3,
        "str_dropout": 0.1,
        "str_embed": True,
        "str_edge_dim": 2,
        "str_embed_edges": True,
    }

    seed_metrics = []
    n_params = None
    for seed in BENCHMARK_SEEDS:
        set_seed(seed)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.12, random_state=seed)
        tr_i, va_i = next(sss.split(np.zeros(len(y_tr_int)), y_tr_int))
        tr_sub = torch.utils.data.Subset(ds_tr_all, tr_i)
        va_sub = torch.utils.data.Subset(ds_tr_all, va_i)
        tr_ld = DataLoader(tr_sub, batch_size=64, shuffle=True, collate_fn=mmnc_collate)
        va_ld = DataLoader(va_sub, batch_size=128, shuffle=False, collate_fn=mmnc_collate)

        model = OfficialMMnc(
            modalities=["sequence", "structure"],
            cl_dropout=0.1,
            n_classes=len(classes),
            activation=None,
            d=128,
            att=True,
            str_args=str_args,
            seq_args=seq_args,
            cl_n_layers=1,
            cl_layers_size=[],
        ).to(device)
        if n_params is None:
            n_params = int(sum(p.numel() for p in model.parameters()))

        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-5)
        crit = nn.CrossEntropyLoss()

        best_val_acc, best_state, best_val_logits, wait = -1.0, None, None, 0
        for ep in range(60):
            model.train()
            for b in tr_ld:
                optimizer.zero_grad(set_to_none=True)
                g = b["graph"]
                out, _ = model(
                    seq_input_ids=b["input_ids"].to(device),
                    str_x=g.x.to(device),
                    str_edge_index=g.edge_index.to(device),
                    str_edge_attr=g.edge_attr.to(device),
                    str_batch=g.batch.to(device),
                )
                loss = crit(out, b["y"].to(device))
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            v_l = []
            with torch.no_grad():
                for b in va_ld:
                    g = b["graph"]
                    out, _ = model(
                        seq_input_ids=b["input_ids"].to(device),
                        str_x=g.x.to(device),
                        str_edge_index=g.edge_index.to(device),
                        str_edge_attr=g.edge_attr.to(device),
                        str_batch=g.batch.to(device),
                    )
                    v_l.append(out.cpu().numpy())
            v_logits = np.vstack(v_l)
            v_acc = float(np.mean(np.argmax(v_logits, axis=1) == y_tr_int[va_i]))
            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_state = copy.deepcopy(model.state_dict())
                best_val_logits = v_logits
                wait = 0
            else:
                wait += 1
                if wait >= 15:
                    break

        model.load_state_dict(best_state)
        model.eval()
        te_l = []
        with torch.no_grad():
            for b in te_ld:
                g = b["graph"]
                out, _ = model(
                    seq_input_ids=b["input_ids"].to(device),
                    str_x=g.x.to(device),
                    str_edge_index=g.edge_index.to(device),
                    str_edge_attr=g.edge_attr.to(device),
                    str_batch=g.batch.to(device),
                )
                te_l.append(out.cpu().numpy())
        te_logits = np.vstack(te_l)
        probs = np.exp(te_logits - np.max(te_logits, axis=1, keepdims=True))
        probs /= np.sum(probs, axis=1, keepdims=True)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        m = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
        m["seed"] = seed
        seed_metrics.append(m)
        if seed == 42:
            np.savez_compressed(
                RAW_DIR / f"{split_name}_mmnc_seed42.npz",
                y_true=y_te,
                y_pred=preds,
                probs=probs.astype(np.float32),
                logits=te_logits.astype(np.float32),
                val_logits=best_val_logits.astype(np.float32),
                val_y_int=y_tr_int[va_i].astype(np.int32),
                classes=np.asarray(classes),
            )
        print(f"  [MMnc {split_name}] seed={seed}: acc={m['accuracy']:.4f}, mf1={m['macro_f1']:.4f}")

    agg = aggregate_seed_metrics(seed_metrics) | {"n_params": n_params, "stochastic": True}
    (RAW_DIR / f"{split_name}_mmnc_summary.json").write_text(json.dumps(agg, indent=2))
    return agg


def run_primary_deep(models: list[str], datasets: list[str], device: torch.device):
    # Tune on dataset1 first cleanly per model
    sp1 = load_split_by_name("dataset1")
    le1 = LabelEncoder().fit(sorted(set(sp1["y_tr"])))
    y1_int = le1.transform(sp1["y_tr"])

    tuning_file = RAW_DIR / "deep_tuning_grids.json"
    tuning_all = json.loads(tuning_file.read_text()) if tuning_file.exists() else {}

    best_cfgs = {}
    for m in models:
        if m == "mmnc":
            continue
        if m in tuning_all:
            best_cfgs[m] = tuning_all[m]["best_config"]
        else:
            print(f"\n=== Tuning {m} on Dataset 1 inner validation fold ===")
            bcfg, trace = tune_model_on_dataset(m, sp1["seq_tr"], y1_int, len(le1.classes_), device)
            best_cfgs[m] = bcfg
            tuning_all[m] = {"best_config": bcfg, "grid": trace}
            tuning_file.write_text(json.dumps(tuning_all, indent=2))

    for ds in datasets:
        if "mmnc" in models and ds in ("dataset1", "dataset1-nd"):
            run_mmnc_10seeds(ds, device)

        sp = load_split_by_name(ds)
        seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
        seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
        classes = sorted(set(y_tr.tolist()))
        le = LabelEncoder().fit(classes)
        y_tr_int = le.transform(y_tr)

        epochs = 55 if ds != "dataset2" else 35
        bs = 64 if ds != "dataset2" else 128

        for m in models:
            if m == "mmnc":
                continue
            out_json = RAW_DIR / f"{ds}_{m}_summary.json"
            if out_json.exists():
                print(f"Skipping existing {out_json.name}")
                continue
            print(f"\n=== Training 10 seeds of tuned {m} on {ds} ===")
            seed_metrics = []
            n_params = None
            for seed in BENCHMARK_SEEDS:
                res = train_and_eval_torch_model(
                    m, seq_tr, y_tr_int, seq_te, len(classes), best_cfgs[m],
                    seed=seed, device=device, epochs=epochs, batch_size=bs, patience=12,
                )
                n_params = res["n_params"]
                logits = res["test_logits"]
                probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
                probs /= np.sum(probs, axis=1, keepdims=True)
                preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
                met = compute_classification_metrics(y_te, preds, classes=classes, with_ci=(seed == 42), seed=seed)
                met["seed"] = seed
                seed_metrics.append(met)
                if seed == 42:
                    np.savez_compressed(
                        RAW_DIR / f"{ds}_{m}_seed42.npz",
                        y_true=y_te,
                        y_pred=preds,
                        probs=probs.astype(np.float32),
                        logits=logits.astype(np.float32),
                        val_logits=res["val_logits"].astype(np.float32),
                        val_y_int=res["val_y_int"].astype(np.int32),
                        classes=np.asarray(classes),
                    )
                print(f"  [{ds} | {m}] seed={seed}: acc={met['accuracy']:.4f}, mf1={met['macro_f1']:.4f}")
            agg = aggregate_seed_metrics(seed_metrics) | {"n_params": n_params, "best_config": best_cfgs[m], "stochastic": True}
            out_json.write_text(json.dumps(agg, indent=2))


def run_ncrna_deep_large_splits(splits: list[str], device: torch.device):
    tuning_file = RAW_DIR / "deep_tuning_grids.json"
    tuning_all = json.loads(tuning_file.read_text()) if tuning_file.exists() else {}
    cfg = tuning_all.get("ncrna_deep", {}).get("best_config", {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-4, "optimizer": "amsgrad"})

    for split_name in splits:
        print(f"\n=== Running tuned ncrna_deep on {split_name} ===")
        sp = load_split_by_name(split_name)
        seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
        if split_name == "177":
            seq_te, y_te = sp["seq_te_closed"], np.asarray(sp["y_te_closed"])
        else:
            seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
        classes = sorted(set(y_tr.tolist()))
        te_classes = sorted(set(y_te.tolist()))
        le = LabelEncoder().fit(classes)
        y_tr_int = le.transform(y_tr)

        epochs = 22 if len(seq_tr) > 100000 else 30
        bs = 256 if len(seq_tr) > 100000 else 64
        res = train_and_eval_torch_model("ncrna_deep", seq_tr, y_tr_int, seq_te, len(classes), cfg, seed=42, device=device, epochs=epochs, batch_size=bs)
        logits = res["test_logits"]
        probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs /= np.sum(probs, axis=1, keepdims=True)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        met = compute_classification_metrics(y_te, preds, classes=te_classes, with_ci=False)
        met["n_params"] = res["n_params"]
        (RAW_DIR / f"{split_name}_ncrna_deep_summary.json").write_text(json.dumps(met, indent=2))
        print(f"  [{split_name} | ncrna_deep] acc={met['accuracy']:.4f}, mf1={met['macro_f1']:.4f}")


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--models", nargs="*", default=["ncrna_deep", "ncrdeep", "bilstm", "cnn_bilstm_attn", "transformer", "mmnc"])
    parser.add_argument("--datasets", nargs="*", default=["dataset1", "dataset1-nd", "dataset2"])
    parser.add_argument("--splits", nargs="*", default=[])
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | models={args.models} | datasets={args.datasets} | splits={args.splits}")

    if args.datasets:
        run_primary_deep(args.models, args.datasets, device)
    if args.splits:
        run_ncrna_deep_large_splits(args.splits, device)


if __name__ == "__main__":
    main()
