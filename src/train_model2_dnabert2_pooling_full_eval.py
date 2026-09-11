#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Model 2 pooling ablation for ORI prediction.

Supported models:
    1. DNABERT2 + max pooling + linear classifier
    2. DNABERT2 + first-token / CLS pooling + linear classifier
    3. DNABERT2 + attention pooling + linear classifier
    4. DNABERT2 + MultiPool + linear classifier
    5. DNABERT2 + LoRA + MultiPool + linear classifier

Recommended experimental design:
    A. Pooling-only ablation, no LoRA:
        mean pooling: existing Model 0
        max pooling
        first-token / CLS pooling
        attention pooling
        multipool

    B. True Model 2:
        DNABERT2 + LoRA + MultiPool

Expected data_dir:
    train.csv
    dev.csv or val.csv
    test.csv

CSV columns:
    sequence column: sequence / seq / dna / text
    label column: label / y / target
"""

import os
import json
import math
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix,
)

from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)

try:
    from peft import LoraConfig, get_peft_model
except Exception:
    LoraConfig = None
    get_peft_model = None


os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ============================================================
# 1. Reproducibility
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. Data
# ============================================================

def find_existing_file(data_dir: Path, names):
    for name in names:
        fp = data_dir / name
        if fp.exists():
            return fp
    raise FileNotFoundError(f"Cannot find any of {names} in {data_dir}")


def infer_column(df: pd.DataFrame, candidates):
    lower_map = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    raise ValueError(
        f"Cannot infer column from candidates={candidates}. "
        f"Available columns={list(df.columns)}"
    )


class ORIDataset(Dataset):
    def __init__(self, csv_path):
        csv_path = Path(csv_path)
        self.csv_path = csv_path

        df = pd.read_csv(csv_path)

        seq_col = infer_column(df, ["sequence", "seq", "dna", "text"])
        label_col = infer_column(df, ["label", "y", "target"])

        self.seqs = df[seq_col].astype(str).tolist()
        self.labels = df[label_col].astype(float).tolist()

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return {
            "sequence": self.seqs[idx],
            "label": float(self.labels[idx]),
        }


class Collator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __call__(self, batch):
        seqs = [x["sequence"] for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.float32)

        enc = self.tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        enc["labels"] = labels
        return enc


# ============================================================
# 3. Metrics
# ============================================================

def safe_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def safe_auprc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def compute_metrics(y_true, y_prob, threshold=0.5, loss=None):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    out = {
        "auc": safe_auc(y_true, y_prob),
        "auprc": safe_auprc(y_true, y_prob),
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "threshold": float(threshold),
    }

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        out["specificity"] = float(specificity)
        out["sensitivity"] = float(sensitivity)
    except Exception:
        out["specificity"] = float("nan")
        out["sensitivity"] = float("nan")

    if loss is not None:
        out["loss"] = float(loss)

    return out


def select_best_threshold_by_val_mcc(y_true, y_prob):
    best_t = 0.5
    best_mcc = -999.0

    for t in np.linspace(0.05, 0.95, 181):
        y_pred = (np.asarray(y_prob) >= t).astype(int)
        mcc = matthews_corrcoef(y_true, y_pred)
        if mcc > best_mcc:
            best_mcc = mcc
            best_t = float(t)

    return best_t


def json_sanitize(obj):
    if isinstance(obj, dict):
        return {k: json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, tuple):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_sanitize(obj.tolist())
    if isinstance(obj, (np.float32, np.float64, np.float16)):
        obj = float(obj)
    if isinstance(obj, (np.int32, np.int64, np.int16, np.int8)):
        obj = int(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


# ============================================================
# 4. Pooling modules
# ============================================================

def masked_mean_pooling(hidden, attention_mask):
    """
    hidden: [B, L, H]
    attention_mask: [B, L]
    """
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


def masked_max_pooling(hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).bool()
    hidden_masked = hidden.masked_fill(~mask, -1e4)
    return hidden_masked.max(dim=1).values


class AttentionPooling(nn.Module):
    """
    Trainable attention pooling over token-level hidden states.
    This is a lightweight pooling head, not encoder self-attention.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1)

    def forward(self, hidden, attention_mask):
        scores = self.score(hidden).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), hidden).squeeze(1)
        return pooled


class MultiPool(nn.Module):
    """
    Concatenate:
        mean pooling
        max pooling
        attention pooling
        first-token / CLS hidden state
    Output dimension = 4 * hidden_size
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.attn_pool = AttentionPooling(hidden_size)

    def forward(self, hidden, attention_mask):
        mean_vec = masked_mean_pooling(hidden, attention_mask)
        max_vec = masked_max_pooling(hidden, attention_mask)
        attn_vec = self.attn_pool(hidden, attention_mask)
        first_vec = hidden[:, 0, :]
        return torch.cat([mean_vec, max_vec, attn_vec, first_vec], dim=-1)


# ============================================================
# 5. LoRA helpers
# ============================================================

def resolve_lora_targets(model, lora_targets):
    """
    lora_targets:
        auto
        all-linear
        comma list, e.g. Wqkv,out_proj
    """
    lora_targets = str(lora_targets).strip()

    linear_leaf_names = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            linear_leaf_names.append(name.split(".")[-1])

    linear_leaf_names = sorted(set(linear_leaf_names))

    if lora_targets == "all-linear":
        if not linear_leaf_names:
            raise RuntimeError("No Linear modules found for all-linear LoRA.")
        return linear_leaf_names

    if lora_targets == "auto":
        priority = [
            "Wqkv",
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "out_proj",
            "query",
            "key",
            "value",
        ]

        found = [x for x in priority if x in linear_leaf_names]

        if found:
            # Keep auto conservative.
            # In your previous logs, auto often resolved to Wqkv.
            if "Wqkv" in found:
                return ["Wqkv"]
            return found

        raise RuntimeError(
            "LoRA auto target failed. Available Linear leaf names: "
            + ", ".join(linear_leaf_names[:100])
        )

    targets = [x.strip() for x in lora_targets.split(",") if x.strip()]
    if not targets:
        raise ValueError(f"Invalid lora_targets: {lora_targets}")

    return targets


def print_trainable_parameters(model, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    trainable = 0
    trainable_names = []

    for name, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
            trainable_names.append({
                "name": name,
                "shape": list(p.shape),
                "numel": int(p.numel()),
            })

    ratio = trainable / total if total > 0 else 0.0

    diag = {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_ratio": float(ratio),
        "n_trainable_tensors": len(trainable_names),
        "trainable_names": trainable_names,
    }

    with open(output_dir / "trainable_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2, ensure_ascii=False)

    print(f"[DIAG] total params     : {total:,}")
    print(f"[DIAG] trainable params : {trainable:,}")
    print(f"[DIAG] trainable ratio  : {ratio:.6f}")
    print(f"[DIAG] wrote            : {output_dir / 'trainable_diagnostics.json'}")


# ============================================================
# 6. Model
# ============================================================

class DNABERT2PoolingClassifier(nn.Module):
    def __init__(
        self,
        model_path,
        pooling="mean",
        dropout=0.1,
        use_lora=False,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_targets="Wqkv",
        freeze_encoder=False,
        gradient_checkpointing=False,
    ):
        super().__init__()

        self.pooling = pooling.lower().strip()
        if self.pooling == "cls":
            self.pooling = "first"

        valid_poolings = {"mean", "max", "first", "attention", "multipool"}
        if self.pooling not in valid_poolings:
            raise ValueError(f"Unknown pooling={pooling}. Valid: {valid_poolings}")

        self.encoder = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        if hasattr(self.encoder.config, "use_cache"):
            self.encoder.config.use_cache = False

        hidden_size = int(self.encoder.config.hidden_size)

        if freeze_encoder and not use_lora:
            for p in self.encoder.parameters():
                p.requires_grad = False

        if use_lora:
            if LoraConfig is None or get_peft_model is None:
                raise ImportError("peft is not available. Please install peft first.")

            target_modules = resolve_lora_targets(self.encoder, lora_targets)

            print("[INFO] LoRA enabled")
            print("[INFO] LoRA target modules:")
            for t in target_modules:
                print(f"   {t}")

            lora_config = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                target_modules=target_modules,
                lora_dropout=float(lora_dropout),
                bias="none",
            )

            self.encoder = get_peft_model(self.encoder, lora_config)

        if self.pooling == "attention":
            self.pooler = AttentionPooling(hidden_size)
            classifier_in = hidden_size
        elif self.pooling == "multipool":
            self.pooler = MultiPool(hidden_size)
            classifier_in = hidden_size * 4
        else:
            self.pooler = None
            classifier_in = hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(classifier_in, 1)

    def encode(self, input_ids, attention_mask):
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        if hasattr(out, "last_hidden_state"):
            hidden = out.last_hidden_state
        else:
            hidden = out[0]

        return hidden

    def pool(self, hidden, attention_mask):
        if self.pooling == "mean":
            return masked_mean_pooling(hidden, attention_mask)

        if self.pooling == "max":
            return masked_max_pooling(hidden, attention_mask)

        if self.pooling == "first":
            return hidden[:, 0, :]

        if self.pooling == "attention":
            return self.pooler(hidden, attention_mask)

        if self.pooling == "multipool":
            return self.pooler(hidden, attention_mask)

        raise RuntimeError(f"Unknown pooling={self.pooling}")

    def forward(self, input_ids, attention_mask, **kwargs):
        hidden = self.encode(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pool(hidden, attention_mask)
        logits = self.classifier(self.dropout(pooled)).squeeze(-1)
        return logits


# ============================================================
# 7. Train / eval
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()

    criterion = nn.BCEWithLogitsLoss()

    all_probs = []
    all_labels = []
    loss_sum = 0.0
    n_total = 0

    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        logits = model(**batch)
        loss = criterion(logits, labels)

        probs = torch.sigmoid(logits).detach().cpu().numpy()
        labs = labels.detach().cpu().numpy()

        all_probs.extend(probs.tolist())
        all_labels.extend(labs.tolist())

        bs = labels.size(0)
        loss_sum += loss.item() * bs
        n_total += bs

    avg_loss = loss_sum / max(n_total, 1)
    metrics = compute_metrics(all_labels, all_probs, threshold=threshold, loss=avg_loss)

    return metrics, np.asarray(all_labels), np.asarray(all_probs)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, args):
    model.train()

    criterion = nn.BCEWithLogitsLoss()
    optimizer.zero_grad(set_to_none=True)

    loss_sum = 0.0
    n_total = 0

    use_amp = bool(args.fp16 and device.type == "cuda")

    for step, batch in enumerate(loader):
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(**batch)
            loss = criterion(logits, labels)
            loss = loss / args.grad_accum_steps

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if ((step + 1) % args.grad_accum_steps == 0) or ((step + 1) == len(loader)):
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        bs = labels.size(0)
        loss_sum += loss.item() * args.grad_accum_steps * bs
        n_total += bs

    return loss_sum / max(n_total, 1)


def save_predictions(path, y_true, y_prob, threshold, split):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    df = pd.DataFrame({
        "split": split,
        "label": np.asarray(y_true).astype(int),
        "prob": np.asarray(y_prob).astype(float),
        "pred": y_pred.astype(int),
    })
    df.to_csv(path, index=False)


# ============================================================
# 8. Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output_dir", required=True)

    ap.add_argument("--species", required=True)
    ap.add_argument("--length", required=True, type=int)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--neg_strategy", default="near_only")

    ap.add_argument("--pooling", default="multipool",
                    choices=["mean", "max", "first", "cls", "attention", "multipool"])

    ap.add_argument("--use_lora", action="store_true")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_targets", default="Wqkv")

    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--eval_batch_size", type=int, default=4)
    ap.add_argument("--grad_accum_steps", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=-1.0)
    ap.add_argument("--num_workers", type=int, default=2)

    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--freeze_encoder", action="store_true")
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--no_save_best_model", action="store_true")

    args = ap.parse_args()

    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    train_csv = find_existing_file(data_dir, ["train.csv"])
    dev_csv = find_existing_file(data_dir, ["dev.csv", "val.csv", "valid.csv"])
    test_csv = find_existing_file(data_dir, ["test.csv"])

    print("[INFO] device       :", "cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] model_path   :", args.model_path)
    print("[INFO] data_dir     :", data_dir)
    print("[INFO] output_dir   :", output_dir)
    print("[INFO] species      :", args.species)
    print("[INFO] length       :", args.length)
    print("[INFO] seed         :", args.seed)
    print("[INFO] neg_strategy :", args.neg_strategy)
    print("[INFO] pooling      :", args.pooling)
    print("[INFO] use_lora     :", args.use_lora)
    print("[INFO] max_length   :", args.max_length)
    print("[INFO] lr           :", args.lr)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    if hasattr(tokenizer, "model_max_length"):
        tokenizer.model_max_length = args.max_length

    train_ds = ORIDataset(train_csv)
    dev_ds = ORIDataset(dev_csv)
    test_ds = ORIDataset(test_csv)

    collator = Collator(tokenizer, max_length=args.max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    model = DNABERT2PoolingClassifier(
        model_path=args.model_path,
        pooling=args.pooling,
        dropout=args.dropout,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=args.lora_targets,
        freeze_encoder=args.freeze_encoder,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    print_trainable_parameters(model, output_dir)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    update_steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_steps = max(1, update_steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.fp16 and device.type == "cuda"))

    history = []
    best_val_auc = -999.0
    best_val_mcc = -999.0
    best_epoch = -1
    best_path = output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            args=args,
        )

        val_metrics_tmp, val_y, val_p = evaluate(model, dev_loader, device, threshold=0.5)
        epoch_threshold = select_best_threshold_by_val_mcc(val_y, val_p)
        val_metrics, _, _ = evaluate(model, dev_loader, device, threshold=epoch_threshold)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val_metrics["auc"],
            "val_mcc": val_metrics["mcc"],
            "val_f1": val_metrics["f1"],
            "val_loss": val_metrics["loss"],
            "val_threshold": epoch_threshold,
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(row)

        print(
            f"[EPOCH {epoch:03d}] "
            f"train_loss={train_loss:.5f} "
            f"val_auc={val_metrics['auc']:.5f} "
            f"val_mcc={val_metrics['mcc']:.5f} "
            f"val_f1={val_metrics['f1']:.5f} "
            f"thr={epoch_threshold:.3f}"
        )

        improved = False
        if val_metrics["auc"] is not None and val_metrics["auc"] > best_val_auc:
            improved = True
        elif np.isclose(val_metrics["auc"], best_val_auc, equal_nan=False) and val_metrics["mcc"] > best_val_mcc:
            improved = True

        if improved:
            best_val_auc = val_metrics["auc"]
            best_val_mcc = val_metrics["mcc"]
            best_epoch = epoch

            if not args.no_save_best_model:
                torch.save(model.state_dict(), best_path)

            print(f"[BEST] epoch={epoch}, val_auc={best_val_auc:.5f}, val_mcc={best_val_mcc:.5f}")

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))

    val_metrics_05, val_y, val_p = evaluate(model, dev_loader, device, threshold=0.5)

    if args.threshold >= 0:
        best_threshold = float(args.threshold)
    else:
        best_threshold = select_best_threshold_by_val_mcc(val_y, val_p)

    val_metrics, val_y, val_p = evaluate(model, dev_loader, device, threshold=best_threshold)
    test_metrics, test_y, test_p = evaluate(model, test_loader, device, threshold=best_threshold)
    train_metrics, train_y, train_p = evaluate(model, train_loader, device, threshold=best_threshold)

    save_predictions(output_dir / "predictions_train.csv", train_y, train_p, best_threshold, "train")
    save_predictions(output_dir / "predictions_val.csv", val_y, val_p, best_threshold, "val")
    save_predictions(output_dir / "predictions_test.csv", test_y, test_p, best_threshold, "test")

    final = {
        "best_epoch": int(best_epoch),
        "best_threshold": float(best_threshold),
        "pooling": args.pooling,
        "use_lora": bool(args.use_lora),
        "lora_r": int(args.lora_r) if args.use_lora else None,
        "lora_alpha": int(args.lora_alpha) if args.use_lora else None,
        "lora_dropout": float(args.lora_dropout) if args.use_lora else None,
        "lora_targets": args.lora_targets if args.use_lora else None,
        "model_max_length": int(args.max_length),
        "species": args.species,
        "length": int(args.length),
        "seed": int(args.seed),
        "neg_strategy": args.neg_strategy,
        "data_dir": str(data_dir),
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }

    with open(output_dir / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(json_sanitize(final), f, indent=2, ensure_ascii=False)

    flat = {
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "pooling": args.pooling,
        "use_lora": args.use_lora,
        "model_max_length": args.max_length,
        "species": args.species,
        "length": args.length,
        "seed": args.seed,
        "val_auc": val_metrics["auc"],
        "val_mcc": val_metrics["mcc"],
        "val_f1": val_metrics["f1"],
        "test_auc": test_metrics["auc"],
        "test_mcc": test_metrics["mcc"],
        "test_f1": test_metrics["f1"],
        "test_auprc": test_metrics["auprc"],
        "test_sensitivity": test_metrics["sensitivity"],
        "test_specificity": test_metrics["specificity"],
    }

    pd.DataFrame([flat]).to_csv(output_dir / "final_metrics_flat.csv", index=False)

    print("\n[OK] Finished.")
    print("[OK] final_metrics.json:", output_dir / "final_metrics.json")
    print("[OK] test_auc:", test_metrics["auc"])
    print("[OK] test_mcc:", test_metrics["mcc"])


if __name__ == "__main__":
    main()