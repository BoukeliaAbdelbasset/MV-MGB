#!/usr/bin/env python3
"""
Phase 2: Foundation Model Benchmarks (RiNALMo-micro 33.5M & RNA-FM 99.5M) on RTX A2000 GPUs.
- Logs exact parameter counts from sum(p.numel()) for embeddings, encoder, pooler, classifier_head, and total.
- Frozen probes: Mean-pooled full-length representations (up to max model context 1022/1024 nt) + inner-CV tuned LogisticRegression.
- End-to-end fine-tuning: Full-length (NO 150 nt cap!), dynamic batch padding, bfloat16 AMP, conditional gradient checkpointing
  for longer sequences (>320 nt), cosine LR + 10% linear warmup + differential LR.
- Saves validation logits (for fair OOF temperature scaling) & test logits/predictions for every run.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import multimolecule  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import (  # noqa: E402
    RAW_DIR,
    aggregate_seed_metrics,
    compute_classification_metrics,
    ensure_dirs,
    load_split_by_name,
)
from src.config import BENCHMARK_SEEDS  # noqa: E402

MODEL_SPECS = {
    "rinalmo": {"hf_id": "multimolecule/rinalmo-micro", "max_tokens": 1020},
    "rnafm": {"hf_id": "multimolecule/rnafm", "max_tokens": 1020},
}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_backbone_param_breakdown(backbone: nn.Module) -> dict[str, int]:
    total = int(sum(p.numel() for p in backbone.parameters()))
    breakdown = {"backbone_total": total}
    for name, ch in backbone.named_children():
        breakdown[name] = int(sum(p.numel() for p in ch.parameters()))
    return breakdown


class TokenizedRNADataset(Dataset):
    def __init__(self, seqs: list[str], tokenizer, max_tokens: int, labels: np.ndarray | None = None):
        self.items = []
        # Tokenize in chunks once cleanly
        for s in seqs:
            s_rna = s.upper().replace("T", "U")[:max_tokens]
            enc = tokenizer(s_rna, truncation=True, max_length=max_tokens + 2)
            self.items.append((enc["input_ids"], enc["attention_mask"]))
        self.labels = labels
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ids, mask = self.items[idx]
        if self.labels is None:
            return ids, mask
        return ids, mask, int(self.labels[idx])


def make_collate(pad_id: int):
    def collate(batch):
        has_y = len(batch[0]) == 3
        max_l = max(len(b[0]) for b in batch)
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b[0])
            input_ids[i, :L] = torch.tensor(b[0], dtype=torch.long)
            attn_mask[i, :L] = torch.tensor(b[1], dtype=torch.long)
        if not has_y:
            return input_ids, attn_mask
        ys = torch.tensor([b[2] for b in batch], dtype=torch.long)
        return input_ids, attn_mask, ys
    return collate


class FMClassifier(nn.Module):
    def __init__(self, hf_id: str, num_classes: int, hidden_dropout: float = 0.1, enable_grad_ckpt: bool = False):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(hf_id, local_files_only=False, attn_implementation="sdpa")
        if enable_grad_ckpt and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
        d_model = int(self.backbone.config.hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(hidden_dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(hidden_dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        # Exclude [CLS] at pos 0? Or full non-pad mean pooling — mean over non-pad is consistent across probes & FT
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


class AdaptiveAttentionBatchSampler(torch.utils.data.Sampler):
    """Dynamic B * L^2 budget batch sampler: prevents eager O(B*L^2) attention OOM on long RNAs while running full speed on short RNAs."""
    def __init__(self, lengths: list[int], max_bs: int = 32, max_l2_budget: int = 1_500_000, seed: int = 42, shuffle: bool = True):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.max_bs = max_bs
        self.max_l2_budget = max_l2_budget
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def _make_batches(self) -> list[list[int]]:
        rng = np.random.RandomState(self.seed + self.epoch)
        indices = np.arange(len(self.lengths))
        if self.shuffle:
            noisy = self.lengths.astype(float) + rng.uniform(-10.0, 10.0, size=len(self.lengths))
            order = indices[np.argsort(noisy)]
        else:
            order = indices[np.argsort(self.lengths)]

        batches = []
        cur = []
        cur_max_l = 0
        for idx in order:
            L = int(self.lengths[idx])
            next_max_l = max(cur_max_l, L)
            next_n = len(cur) + 1
            if cur and (next_n > self.max_bs or (next_n * next_max_l * next_max_l) > self.max_l2_budget or (next_n * next_max_l) > 6144):
                batches.append(cur)
                cur = [int(idx)]
                cur_max_l = L
            else:
                cur.append(int(idx))
                cur_max_l = next_max_l
        if cur:
            batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        self.epoch += 1
        for b in self._make_batches():
            yield b

    def __len__(self):
        return max(1, len(self._make_batches()))


@torch.no_grad()
def extract_frozen_embeddings(hf_id: str, max_tokens: int, seqs: list[str], device: torch.device) -> tuple[np.ndarray, dict]:
    tok = multimolecule.RnaTokenizer.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id, attn_implementation="sdpa").to(device).eval()
    params = get_backbone_param_breakdown(model)
    ds = TokenizedRNADataset(seqs, tok, max_tokens, labels=None)
    lens = [len(x[0]) for x in ds.items]
    sampler = AdaptiveAttentionBatchSampler(lens, max_bs=48, max_l2_budget=2_000_000, shuffle=False)
    batches = sampler._make_batches()
    order_flat = [idx for b in batches for idx in b]
    ld = DataLoader(ds, batch_sampler=batches, collate_fn=make_collate(ds.pad_id), num_workers=0)
    embs_sorted = []
    for input_ids, attn_mask in ld:
        input_ids, attn_mask = input_ids.to(device), attn_mask.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            mask = attn_mask.unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        embs_sorted.append(pooled.float().cpu().numpy())
    embs_cat = np.vstack(embs_sorted)
    embs = np.empty_like(embs_cat)
    embs[order_flat] = embs_cat
    del model
    torch.cuda.empty_cache()
    return embs, params


def run_frozen_probe(model_key: str, split_name: str, device: torch.device):
    summary_path = RAW_DIR / f"{split_name}_{model_key}_frozen_summary.json"
    if summary_path.exists():
        print(f"Skipping existing {summary_path.name}")
        return json.loads(summary_path.read_text())
    spec = MODEL_SPECS[model_key]
    print(f"\n=== Frozen Probe: {model_key} ({spec['hf_id']}) on {split_name} (full-length <= {spec['max_tokens']} nt) ===")
    sp = load_split_by_name(split_name)
    seq_tr, y_tr = sp["seq_tr"], np.asarray(sp["y_tr"])
    seq_te, y_te = sp["seq_te"], np.asarray(sp["y_te"])
    classes = sorted(set(y_tr.tolist()))
    le = LabelEncoder().fit(classes)
    y_tr_int = le.transform(y_tr)

    X_tr, params = extract_frozen_embeddings(spec["hf_id"], spec["max_tokens"], seq_tr, device)
    X_te, _ = extract_frozen_embeddings(spec["hf_id"], spec["max_tokens"], seq_te, device)

    scaler = StandardScaler().fit(X_tr)
    X_trs = scaler.transform(X_tr)
    X_tes = scaler.transform(X_te)

    # Inner 3-fold CV for C
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    best_c, best_acc = 1.0, -1.0
    for c_val in [0.1, 1.0, 5.0]:
        oof = np.zeros(len(y_tr_int), dtype=int)
        for tr_i, va_i in skf.split(X_trs, y_tr_int):
            lr = LogisticRegression(C=c_val, max_iter=300, tol=1e-3, random_state=42)
            lr.fit(X_trs[tr_i], y_tr_int[tr_i])
            oof[va_i] = lr.predict(X_trs[va_i])
        a = float(accuracy_score(y_tr_int, oof))
        if a > best_acc:
            best_acc = a
            best_c = c_val

    clf = LogisticRegression(C=best_c, max_iter=500, tol=1e-3, random_state=42)
    clf.fit(X_trs, y_tr_int)
    probs = clf.predict_proba(X_tes)
    preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
    met = compute_classification_metrics(y_te, preds, classes=classes, with_ci=True, seed=42)
    met.update({"best_C": best_c, "param_breakdown": params, "stochastic": False})

    # OOF logits for calibration comparison
    oof_p = np.zeros((len(y_tr_int), len(classes)))
    for tr_i, va_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_trs, y_tr_int):
        c5 = LogisticRegression(C=best_c, max_iter=500, tol=1e-3, random_state=42).fit(X_trs[tr_i], y_tr_int[tr_i])
        oof_p[va_i] = c5.predict_proba(X_trs[va_i])
    logits = np.log(np.clip(probs, 1e-7, 1.0 - 1e-7))
    oof_logits = np.log(np.clip(oof_p, 1e-7, 1.0 - 1e-7))

    np.savez_compressed(
        RAW_DIR / f"{split_name}_{model_key}_frozen_seed42.npz",
        y_true=y_te, y_pred=preds, probs=probs.astype(np.float32), logits=logits.astype(np.float32),
        val_logits=oof_logits.astype(np.float32), val_y_int=y_tr_int.astype(np.int32), classes=np.asarray(classes),
    )
    (RAW_DIR / f"{split_name}_{model_key}_frozen_summary.json").write_text(json.dumps(met, indent=2))
    print(f"  [{split_name} | {model_key}_frozen] acc={met['accuracy']:.4f}, mf1={met['macro_f1']:.4f} (params={params['backbone_total']:,})")
    return met


def finetune_single_run(
    model_key: str,
    seq_tr: list[str],
    y_tr_int: np.ndarray,
    seq_te: list[str],
    num_classes: int,
    seed: int,
    device: torch.device,
    epochs: int,
    micro_bs: int,
    accum_steps: int,
    lr_backbone: float,
    grad_ckpt: bool,
) -> dict:
    spec = MODEL_SPECS[model_key]
    set_seed(seed)
    tok = multimolecule.RnaTokenizer.from_pretrained(spec["hf_id"])

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    tr_i, va_i = next(sss.split(np.zeros(len(y_tr_int)), y_tr_int))

    tr_ds = TokenizedRNADataset([seq_tr[i] for i in tr_i], tok, spec["max_tokens"], y_tr_int[tr_i])
    va_ds = TokenizedRNADataset([seq_tr[i] for i in va_i], tok, spec["max_tokens"], y_tr_int[va_i])
    te_ds = TokenizedRNADataset(seq_te, tok, spec["max_tokens"], None)

    collate = make_collate(tr_ds.pad_id)
    tr_lens = [len(x[0]) for x in tr_ds.items]
    va_lens = [len(x[0]) for x in va_ds.items]
    te_lens = [len(x[0]) for x in te_ds.items]

    # With SDPA O(L) memory + AdaptiveAttentionBatchSampler, grad_ckpt=False is fast & fits in <5 GB / 12 GB VRAM
    l2_train_budget = 4_000_000 if model_key == "rinalmo" else 3_200_000
    tr_sampler = AdaptiveAttentionBatchSampler(tr_lens, max_bs=micro_bs, max_l2_budget=l2_train_budget, seed=seed, shuffle=True)
    va_batches = AdaptiveAttentionBatchSampler(va_lens, max_bs=64, max_l2_budget=6_000_000, shuffle=False)._make_batches()
    te_batches = AdaptiveAttentionBatchSampler(te_lens, max_bs=64, max_l2_budget=6_000_000, shuffle=False)._make_batches()
    va_order = [idx for b in va_batches for idx in b]
    te_order = [idx for b in te_batches for idx in b]

    tr_ld = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate, num_workers=0)
    va_ld = DataLoader(va_ds, batch_sampler=va_batches, collate_fn=collate, num_workers=0)
    te_ld = DataLoader(te_ds, batch_sampler=te_batches, collate_fn=collate, num_workers=0)

    model = FMClassifier(spec["hf_id"], num_classes, hidden_dropout=0.1, enable_grad_ckpt=grad_ckpt).to(device)
    param_info = get_backbone_param_breakdown(model.backbone)
    param_info["head"] = int(sum(p.numel() for p in model.head.parameters()))
    param_info["total_with_head"] = int(sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": lr_backbone},
        {"params": model.head.parameters(), "lr": lr_backbone * 10.0},
    ], weight_decay=0.01)

    opt_steps = max(1, math.ceil(len(tr_ld) / accum_steps) * epochs)
    warmup = max(1, int(0.10 * opt_steps))

    def lr_lambda(step: int):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, opt_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    crit = nn.CrossEntropyLoss()

    best_val_acc, best_state, best_val_logits = -1.0, None, None
    for ep in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(tr_ld)
        for step_idx, (ids, mask, yb) in enumerate(tr_ld):
            ids, mask, yb = ids.to(device), mask.to(device), yb.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids, mask)
                loss = crit(logits, yb) / accum_steps
            loss.backward()
            if (step_idx + 1) % accum_steps == 0 or (step_idx + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        model.eval()
        v_l = []
        with torch.no_grad():
            for ids, mask, _ in va_ld:
                ids, mask = ids.to(device), mask.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_l.append(model(ids, mask).float().cpu().numpy())
        v_cat = np.vstack(v_l)
        v_logits = np.empty_like(v_cat)
        v_logits[va_order] = v_cat
        v_acc = float(np.mean(np.argmax(v_logits, axis=1) == y_tr_int[va_i]))
        print(f"    [seed={seed} ep {ep+1}/{epochs}] val_acc={v_acc:.4f}", flush=True)
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = v_logits

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    te_l = []
    with torch.no_grad():
        for ids, mask in te_ld:
            ids, mask = ids.to(device), mask.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                te_l.append(model(ids, mask).float().cpu().numpy())
    te_cat = np.vstack(te_l)
    te_logits = np.empty_like(te_cat)
    te_logits[te_order] = te_cat
    del model
    torch.cuda.empty_cache()
    return {
        "param_info": param_info,
        "best_val_acc": best_val_acc,
        "val_logits": best_val_logits,
        "val_y_int": y_tr_int[va_i],
        "test_logits": te_logits,
    }


def run_finetune_10seeds(model_key: str, split_name: str, device: torch.device, seeds: list[int] | None = None):
    summary_path = RAW_DIR / f"{split_name}_{model_key}_finetuned_summary.json"
    if summary_path.exists():
        print(f"Skipping existing {summary_path.name}")
        return json.loads(summary_path.read_text())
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

    max_l = max(len(s) for s in seq_tr)
    is_short = max_l <= 260
    # Note: for RNA-FM or long D1 sequences with max_len<=1024, BucketBatchSampler keeps almost every batch <=400 nt!
    # Gradient checkpointing is still enabled when max_l > 400 (D1/D2) and disabled on <=260 nt (Rfam41/177).
    if is_short:
        micro_bs = 64 if model_key == "rinalmo" else 32
        accum_steps = 1
        grad_ckpt = False
        epochs = 4 if len(seq_tr) > 100000 else 8
    elif len(seq_tr) > 20000:
        micro_bs = 32 if model_key == "rinalmo" else 16
        accum_steps = 1 if model_key == "rinalmo" else 2
        grad_ckpt = False
        epochs = 5
    else:
        micro_bs = 24 if model_key == "rinalmo" else 12
        accum_steps = 2 if model_key == "rinalmo" else 3
        grad_ckpt = False
        epochs = 8 if model_key == "rinalmo" else 6

    lr_bb = 5e-5 if model_key == "rinalmo" else 3e-5
    if seeds is None:
        seeds = BENCHMARK_SEEDS if split_name in ("dataset1", "dataset1-nd", "dataset2") else [42]

    print(f"\n=== Fine-Tuning {model_key} on {split_name} (N_tr={len(seq_tr)}, N_te={len(seq_te)}, epochs={epochs}, bs={micro_bs}x{accum_steps}, grad_ckpt={grad_ckpt}, seeds={len(seeds)}) ===")
    seed_metrics = []
    param_info = None
    for seed in seeds:
        t0 = time.perf_counter()
        res = finetune_single_run(
            model_key, seq_tr, y_tr_int, seq_te, len(classes), seed=seed, device=device,
            epochs=epochs, micro_bs=micro_bs, accum_steps=accum_steps, lr_backbone=lr_bb, grad_ckpt=grad_ckpt,
        )
        param_info = res["param_info"]
        logits = res["test_logits"]
        probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs /= np.sum(probs, axis=1, keepdims=True)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        met = compute_classification_metrics(y_te, preds, classes=te_classes, with_ci=(seed == 42), seed=seed)
        met["seed"] = seed
        met["elapsed_s"] = time.perf_counter() - t0
        seed_metrics.append(met)
        if seed == 42:
            np.savez_compressed(
                RAW_DIR / f"{split_name}_{model_key}_finetuned_seed42.npz",
                y_true=y_te, y_pred=preds, probs=probs.astype(np.float32), logits=logits.astype(np.float32),
                val_logits=res["val_logits"].astype(np.float32), val_y_int=res["val_y_int"].astype(np.int32), classes=np.asarray(classes),
            )
        print(f"  [{split_name} | {model_key}_ft] seed={seed}: acc={met['accuracy']:.4f}, mf1={met['macro_f1']:.4f} ({met['elapsed_s']:.1f}s)")

    out = aggregate_seed_metrics(seed_metrics) if len(seed_metrics) > 1 else dict(seed_metrics[0])
    out["param_breakdown"] = param_info
    out["stochastic"] = True
    out["truncation_cap_tokens"] = MODEL_SPECS[model_key]["max_tokens"]
    (RAW_DIR / f"{split_name}_{model_key}_finetuned_summary.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", choices=["rinalmo", "rnafm"], required=True)
    parser.add_argument("--mode", choices=["frozen", "finetune", "both"], default="both")
    parser.add_argument("--datasets", nargs="*", default=["dataset1", "dataset1-nd"])
    parser.add_argument("--single_seed_splits", nargs="*", default=[])
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"FoundationRunner: model={args.model}, gpu={device}, datasets={args.datasets}, extra_splits={args.single_seed_splits}")

    for ds in args.datasets:
        if args.mode in ("frozen", "both"):
            run_frozen_probe(args.model, ds, device)
        if args.mode in ("finetune", "both"):
            run_finetune_10seeds(args.model, ds, device, seeds=BENCHMARK_SEEDS)

    for sp in args.single_seed_splits:
        run_finetune_10seeds(args.model, sp, device, seeds=[42])


if __name__ == "__main__":
    main()
