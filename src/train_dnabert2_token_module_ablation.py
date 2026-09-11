#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    AdamW,
    get_linear_schedule_with_warmup,
)


# ============================================================
# Basic utils
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def json_sanitize(x):
    if isinstance(x, dict):
        return {k: json_sanitize(v) for k, v in x.items()}
    if isinstance(x, list):
        return [json_sanitize(v) for v in x]
    if isinstance(x, tuple):
        return [json_sanitize(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.int32, np.int64)):
        return int(x)
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if pd.isna(x) if not isinstance(x, (str, bool, int, float)) else False:
        return None
    return x


def reverse_complement(seq: str) -> str:
    table = str.maketrans(
        "ACGTNacgtn",
        "TGCANtgcan"
    )
    return str(seq).translate(table)[::-1]


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


# ============================================================
# Metrics
# ============================================================

def compute_all_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    out = {}

    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["auc"] = float("nan")

    try:
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["auprc"] = float("nan")

    try:
        out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        out["mcc"] = float("nan")

    try:
        out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    except Exception:
        out["f1"] = float("nan")

    try:
        out["acc"] = float(accuracy_score(y_true, y_pred))
    except Exception:
        out["acc"] = float("nan")

    try:
        out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    except Exception:
        out["precision"] = float("nan")

    try:
        out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    except Exception:
        out["recall"] = float("nan")

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["specificity"] = float(tn / (tn + fp + 1e-8))
        out["sensitivity"] = out["recall"]
    except Exception:
        out["specificity"] = float("nan")
        out["sensitivity"] = out["recall"]

    return out


def select_best_threshold_by_val_mcc(y_true, y_prob):
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t = 0.5
    best_mcc = -999

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        try:
            mcc = matthews_corrcoef(y_true, y_pred)
        except Exception:
            mcc = -999

        if mcc > best_mcc:
            best_mcc = mcc
            best_t = float(t)

    return best_t


def save_predictions(path, y_true, y_prob, threshold, split_name):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    df = pd.DataFrame({
        "split": split_name,
        "y_true": np.asarray(y_true).astype(int),
        "y_prob": np.asarray(y_prob).astype(float),
        "y_pred": y_pred.astype(int),
        "threshold": float(threshold),
    })

    df.to_csv(path, index=False)


# ============================================================
# Data
# ============================================================

def find_split_file(data_dir: Path, split: str):
    if split == "train":
        candidates = ["train.csv", "train.tsv"]
    elif split == "val":
        candidates = ["val.csv", "valid.csv", "dev.csv", "validation.csv",
                      "val.tsv", "valid.tsv", "dev.tsv"]
    elif split == "test":
        candidates = ["test.csv", "test.tsv"]
    else:
        raise ValueError(split)

    for name in candidates:
        p = data_dir / name
        if p.exists():
            return p

    raise FileNotFoundError(
        f"Cannot find {split} file in {data_dir}. Tried: {candidates}"
    )


def read_table(path: Path):
    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def infer_sequence_column(df: pd.DataFrame):
    candidates = [
        "sequence", "seq", "dna", "text", "input", "input_seq",
        "window", "kmer", "kmer_seq"
    ]

    for c in candidates:
        if c in df.columns:
            return c

    object_cols = [
        c for c in df.columns
        if df[c].dtype == "object" and c.lower() not in {"label", "labels", "target", "y"}
    ]

    if object_cols:
        return object_cols[0]

    raise ValueError(f"Cannot infer sequence column. Columns: {list(df.columns)}")


def infer_label_column(df: pd.DataFrame):
    candidates = ["label", "labels", "target", "y", "class"]

    for c in candidates:
        if c in df.columns:
            return c

    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
    ]

    for c in numeric_cols:
        vals = set(pd.Series(df[c]).dropna().unique().tolist())
        if vals.issubset({0, 1, 0.0, 1.0}):
            return c

    raise ValueError(f"Cannot infer label column. Columns: {list(df.columns)}")


class DNADataset(Dataset):
    def __init__(self, df, seq_col, label_col):
        self.seqs = df[seq_col].astype(str).tolist()
        self.labels = pd.to_numeric(df[label_col], errors="coerce").astype(int).tolist()

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        return {
            "seq": seq,
            "rc_seq": reverse_complement(seq),
            "label": self.labels[idx],
        }


def make_collate_fn(tokenizer, max_length, use_rc=False):
    def collate(batch):
        seqs = [x["seq"] for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.float)

        enc = tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        if use_rc:
            rc_seqs = [x["rc_seq"] for x in batch]
            enc_rc = tokenizer(
                rc_seqs,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        else:
            enc_rc = None

        return enc, labels, enc_rc

    return collate


# ============================================================
# Model modules
# ============================================================

class IdentityTokenModule(nn.Module):
    def forward(self, x, attention_mask=None):
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).float()
        return x


class LightConvBlock(nn.Module):
    def __init__(self, hidden_size, kernel_size=7, dropout=0.1, dilation=1):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2

        self.norm = nn.LayerNorm(hidden_size)
        self.depthwise = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=hidden_size,
        )
        self.pointwise = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        residual = x
        h = self.norm(x)
        h = h.transpose(1, 2)
        h = self.depthwise(h)
        h = self.pointwise(h)
        h = h.transpose(1, 2)
        h = F.gelu(h)
        h = self.dropout(h)

        out = residual + h

        if attention_mask is not None:
            out = out * attention_mask.unsqueeze(-1).float()

        return out


class MultiScaleCNNBlock(nn.Module):
    def __init__(self, hidden_size, kernels=(3, 5, 7, 11), dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.kernels = kernels

        branch_dim = max(16, hidden_size // len(kernels))

        self.branches = nn.ModuleList([
            nn.Conv1d(
                hidden_size,
                branch_dim,
                kernel_size=k,
                padding=k // 2,
            )
            for k in kernels
        ])

        self.project = nn.Linear(branch_dim * len(kernels), hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        residual = x
        h = self.norm(x)
        h_t = h.transpose(1, 2)

        outs = []
        for conv in self.branches:
            outs.append(F.gelu(conv(h_t)))

        h = torch.cat(outs, dim=1).transpose(1, 2)
        h = self.project(h)
        h = self.dropout(h)

        out = residual + h

        if attention_mask is not None:
            out = out * attention_mask.unsqueeze(-1).float()

        return out


class DilatedTCNBlock(nn.Module):
    def __init__(self, hidden_size, kernel_size=5, dropout=0.1, dilations=(1, 2, 4)):
        super().__init__()
        self.blocks = nn.ModuleList([
            LightConvBlock(
                hidden_size=hidden_size,
                kernel_size=kernel_size,
                dropout=dropout,
                dilation=d,
            )
            for d in dilations
        ])

    def forward(self, x, attention_mask=None):
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        return x


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, x, attention_mask=None):
        scores = self.attn(x).squeeze(-1)

        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e4)

        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)

        return pooled


class MeanPooling(nn.Module):
    def forward(self, x, attention_mask=None):
        if attention_mask is None:
            return x.mean(dim=1)

        mask = attention_mask.unsqueeze(-1).float()
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


class ResidualMLPHead(nn.Module):
    def __init__(self, hidden_size, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(hidden_size, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x0 = self.in_proj(x)
        h = self.norm(x0)
        h = F.gelu(self.fc1(h))
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.dropout(h)
        h = x0 + h
        h = F.gelu(h)
        return self.out(h).squeeze(-1)


class MLPHead(nn.Module):
    def __init__(self, hidden_size, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LinearHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


class DNABERT2TokenModuleClassifier(nn.Module):
    def __init__(
        self,
        model_name_or_path,
        token_module="none",
        pooling="attention",
        head_type="residual_mlp",
        head_hidden_dim=256,
        dropout=0.1,
        gradient_checkpointing=False,
    ):
        super().__init__()

        self.token_module_name = token_module

        self.encoder = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        hidden_size = self.encoder.config.hidden_size

        if token_module == "none":
            self.token_module = IdentityTokenModule()
        elif token_module == "lightconv":
            self.token_module = LightConvBlock(hidden_size, kernel_size=7, dropout=dropout)
        elif token_module == "multiscale_cnn":
            self.token_module = MultiScaleCNNBlock(hidden_size, kernels=(3, 5, 7, 11), dropout=dropout)
        elif token_module == "dilated_tcn":
            self.token_module = DilatedTCNBlock(hidden_size, kernel_size=5, dropout=dropout, dilations=(1, 2, 4))
        elif token_module == "rc_lightconv":
            self.token_module = LightConvBlock(hidden_size, kernel_size=7, dropout=dropout)
        else:
            raise ValueError(f"Unknown token_module: {token_module}")

        if pooling == "attention":
            self.pooling = AttentionPooling(hidden_size)
        elif pooling == "mean":
            self.pooling = MeanPooling()
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        if head_type == "residual_mlp":
            self.head = ResidualMLPHead(
                hidden_size,
                hidden_dim=head_hidden_dim,
                dropout=dropout
            )
        elif head_type == "mlp":
            self.head = MLPHead(
                hidden_size,
                hidden_dim=head_hidden_dim,
                dropout=dropout
            )
        elif head_type == "linear":
            self.head = LinearHead(hidden_size)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def encode_once(self, enc):
        outputs = self.encoder(**enc)

        # DNABERT2 / MosaicBERT may return either:
        # 1. ModelOutput with .last_hidden_state
        # 2. tuple, where outputs[0] is last_hidden_state
        # 3. dict-like output
        if hasattr(outputs, "last_hidden_state"):
            x = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)):
            x = outputs[0]
        elif isinstance(outputs, dict):
            if "last_hidden_state" in outputs:
                x = outputs["last_hidden_state"]
            elif 0 in outputs:
                x = outputs[0]
            else:
                raise ValueError(f"Cannot find last_hidden_state in encoder outputs keys: {outputs.keys()}")
        else:
            raise TypeError(f"Unsupported encoder output type: {type(outputs)}")

        attention_mask = enc.get("attention_mask", None)

        x = self.token_module(x, attention_mask=attention_mask)
        pooled = self.pooling(x, attention_mask=attention_mask)
        logits = self.head(pooled)

        return logits

    def forward(self, enc, enc_rc=None):
        logits = self.encode_once(enc)

        if self.token_module_name == "rc_lightconv":
            if enc_rc is None:
                raise ValueError("rc_lightconv requires reverse-complement input.")
            logits_rc = self.encode_once(enc_rc)
            logits = 0.5 * (logits + logits_rc)

        return logits


# ============================================================
# Train / eval
# ============================================================

def move_enc_to_device(enc, device):
    return {k: v.to(device) for k, v in enc.items()}


def evaluate(model, loader, device, threshold=0.5):
    model.eval()

    all_y = []
    all_prob = []
    total_loss = 0.0
    n_batches = 0

    criterion = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for enc, labels, enc_rc in loader:
            enc = move_enc_to_device(enc, device)
            labels = labels.to(device)

            if enc_rc is not None:
                enc_rc = move_enc_to_device(enc_rc, device)

            logits = model(enc, enc_rc=enc_rc)
            loss = criterion(logits, labels)

            probs = torch.sigmoid(logits).detach().cpu().numpy()

            all_y.append(labels.detach().cpu().numpy())
            all_prob.append(probs)

            total_loss += float(loss.item())
            n_batches += 1

    y = np.concatenate(all_y)
    p = np.concatenate(all_prob)

    metrics = compute_all_metrics(y, p, threshold=threshold)
    metrics["loss"] = total_loss / max(n_batches, 1)

    return metrics, y, p


def train_one_epoch(model, loader, optimizer, scheduler, device, scaler=None, grad_accum_steps=1):
    model.train()

    criterion = nn.BCEWithLogitsLoss()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    n_batches = 0

    for step, (enc, labels, enc_rc) in enumerate(loader):
        enc = move_enc_to_device(enc, device)
        labels = labels.to(device)

        if enc_rc is not None:
            enc_rc = move_enc_to_device(enc_rc, device)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(enc, enc_rc=enc_rc)
                loss = criterion(logits, labels)
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
        else:
            logits = model(enc, enc_rc=enc_rc)
            loss = criterion(logits, labels)
            loss = loss / grad_accum_steps
            loss.backward()

            if (step + 1) % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        total_loss += float(loss.item()) * grad_accum_steps
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--cfg", required=True)
    parser.add_argument("--token_module", required=True,
                        choices=["none", "lightconv", "multiscale_cnn", "dilated_tcn", "rc_lightconv"])
    parser.add_argument("--pooling", default="attention", choices=["attention", "mean"])
    parser.add_argument("--head_type", default="residual_mlp", choices=["residual_mlp", "mlp", "linear"])

    parser.add_argument("--species", required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neg_strategy", default="near_only")

    parser.add_argument("--max_length", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head_hidden_dim", type=int, default=256)
    parser.add_argument("--grad_accum_steps", type=int, default=1)

    parser.add_argument("--threshold", type=float, default=-1.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0)

    args = parser.parse_args()

    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n========== TOKEN MODULE ABLATION TRAINING ==========")
    print(f"[INFO] device       : {device}")
    print(f"[INFO] model_path   : {args.model_name_or_path}")
    print(f"[INFO] data_dir     : {data_dir}")
    print(f"[INFO] output_dir   : {output_dir}")
    print(f"[INFO] cfg          : {args.cfg}")
    print(f"[INFO] token_module : {args.token_module}")
    print(f"[INFO] pooling      : {args.pooling}")
    print(f"[INFO] head_type    : {args.head_type}")
    print(f"[INFO] species      : {args.species}")
    print(f"[INFO] length       : {args.length}")
    print(f"[INFO] seed         : {args.seed}")
    print(f"[INFO] max_length   : {args.max_length}")
    print(f"[INFO] lr           : {args.lr}")

    train_file = find_split_file(data_dir, "train")
    val_file = find_split_file(data_dir, "val")
    test_file = find_split_file(data_dir, "test")

    train_df = read_table(train_file)
    val_df = read_table(val_file)
    test_df = read_table(test_file)

    seq_col = infer_sequence_column(train_df)
    label_col = infer_label_column(train_df)

    print(f"[INFO] train_file   : {train_file}")
    print(f"[INFO] val_file     : {val_file}")
    print(f"[INFO] test_file    : {test_file}")
    print(f"[INFO] seq_col      : {seq_col}")
    print(f"[INFO] label_col    : {label_col}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
    )

    use_rc = args.token_module == "rc_lightconv"

    collate_fn = make_collate_fn(
        tokenizer=tokenizer,
        max_length=args.max_length,
        use_rc=use_rc,
    )

    train_loader = DataLoader(
        DNADataset(train_df, seq_col, label_col),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        DNADataset(val_df, seq_col, label_col),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        DNADataset(test_df, seq_col, label_col),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    model = DNABERT2TokenModuleClassifier(
        model_name_or_path=args.model_name_or_path,
        token_module=args.token_module,
        pooling=args.pooling,
        head_type=args.head_type,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    if args.freeze_backbone:
        for p in model.encoder.parameters():
            p.requires_grad = False
        print("[INFO] Backbone frozen.")

    model.to(device)

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps = math.ceil(len(train_loader) / args.grad_accum_steps) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    scaler = torch.cuda.amp.GradScaler() if args.fp16 and device.type == "cuda" else None

    best_auc = -999
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            scaler=scaler,
            grad_accum_steps=args.grad_accum_steps,
        )

        val_metrics_tmp, _, _ = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            threshold=0.5,
        )

        val_auc = val_metrics_tmp["auc"]
        val_mcc = val_metrics_tmp["mcc"]

        print(
            f"[EPOCH {epoch:03d}] "
            f"train_loss={train_loss:.6f} "
            f"val_auc={val_auc:.6f} "
            f"val_mcc={val_mcc:.6f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val_auc,
            "val_mcc": val_mcc,
            "val_f1": val_metrics_tmp["f1"],
            "val_auprc": val_metrics_tmp["auprc"],
        })

        score = val_auc if not np.isnan(val_auc) else -999

        if score > best_auc:
            best_auc = score
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= args.patience:
            print(f"[INFO] Early stopping at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

    val_metrics_for_threshold, val_y, val_p = evaluate(
        model=model,
        loader=val_loader,
        device=device,
        threshold=0.5,
    )

    if args.threshold >= 0:
        best_threshold = float(args.threshold)
    else:
        best_threshold = select_best_threshold_by_val_mcc(val_y, val_p)

    train_metrics, train_y, train_p = evaluate(
        model=model,
        loader=train_loader,
        device=device,
        threshold=best_threshold,
    )

    val_metrics, val_y, val_p = evaluate(
        model=model,
        loader=val_loader,
        device=device,
        threshold=best_threshold,
    )

    test_metrics, test_y, test_p = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        threshold=best_threshold,
    )

    save_predictions(output_dir / "predictions_train.csv", train_y, train_p, best_threshold, "train")
    save_predictions(output_dir / "predictions_val.csv", val_y, val_p, best_threshold, "val")
    save_predictions(output_dir / "predictions_test.csv", test_y, test_p, best_threshold, "test")

    final = {
        "cfg": args.cfg,
        "best_epoch": int(best_epoch),
        "best_threshold": float(best_threshold),
        "token_module": args.token_module,
        "pooling": args.pooling,
        "head_type": args.head_type,
        "use_lora": False,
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
        "cfg": args.cfg,
        "species": args.species,
        "length": int(args.length),
        "seed": int(args.seed),
        "path": str(output_dir),
        "token_module": args.token_module,
        "pooling": args.pooling,
        "head_type": args.head_type,
        "use_lora": False,
        "best_epoch": int(best_epoch),
        "best_threshold": float(best_threshold),

        "val_auc": val_metrics["auc"],
        "val_auprc": val_metrics["auprc"],
        "val_mcc": val_metrics["mcc"],
        "val_f1": val_metrics["f1"],
        "val_acc": val_metrics["acc"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_specificity": val_metrics["specificity"],

        "test_auc": test_metrics["auc"],
        "test_auprc": test_metrics["auprc"],
        "test_mcc": test_metrics["mcc"],
        "test_f1": test_metrics["f1"],
        "test_acc": test_metrics["acc"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_sensitivity": test_metrics["sensitivity"],
        "test_specificity": test_metrics["specificity"],
    }

    pd.DataFrame([flat]).to_csv(output_dir / "final_metrics_flat.csv", index=False)

    print("\n[OK] Finished.")
    print(f"[OK] final_metrics.json: {output_dir / 'final_metrics.json'}")
    print(f"[OK] final_metrics_flat.csv: {output_dir / 'final_metrics_flat.csv'}")
    print(f"[OK] test_auc: {test_metrics['auc']}")
    print(f"[OK] test_mcc: {test_metrics['mcc']}")


if __name__ == "__main__":
    main()
