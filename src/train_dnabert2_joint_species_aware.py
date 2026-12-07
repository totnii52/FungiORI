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
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup


# ============================================================
# Constants
# ============================================================

SPECIES_LIST = [
    "GR00070001",
    "GR00070002",
    "GR00070003",
    "GR00070004",
    "GR00070005",
]

LENGTHS = {
    "GR00070001": 1000,
    "GR00070002": 1000,
    "GR00070003": 200,
    "GR00070004": 800,
    "GR00070005": 400,
}


# ============================================================
# Utils
# ============================================================

def set_seed(seed):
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
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, (np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.int32, np.int64)):
        return int(x)
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    return x


def reverse_complement(seq):
    table = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return str(seq).translate(table)[::-1]


def find_split_file(data_dir: Path, split: str):
    if split == "train":
        names = ["train.csv", "train.tsv"]
    elif split == "val":
        names = ["dev.csv", "val.csv", "valid.csv", "validation.csv", "dev.tsv", "val.tsv"]
    elif split == "test":
        names = ["test.csv", "test.tsv"]
    else:
        raise ValueError(split)

    for n in names:
        p = data_dir / n
        if p.exists():
            return p

    raise FileNotFoundError(f"Cannot find {split} file in {data_dir}")


def read_table(path: Path):
    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def infer_sequence_column(df):
    candidates = [
        "sequence", "seq", "dna", "text", "input", "input_seq",
        "window", "kmer", "kmer_seq"
    ]
    for c in candidates:
        if c in df.columns:
            return c

    object_cols = [c for c in df.columns if df[c].dtype == "object"]
    if object_cols:
        return object_cols[0]

    raise ValueError(f"Cannot infer sequence column. Columns: {list(df.columns)}")


def infer_label_column(df):
    candidates = ["label", "labels", "target", "y", "class"]
    for c in candidates:
        if c in df.columns:
            return c

    for c in df.columns:
        vals = set(pd.Series(df[c]).dropna().unique().tolist())
        if vals.issubset({0, 1, 0.0, 1.0}):
            return c

    raise ValueError(f"Cannot infer label column. Columns: {list(df.columns)}")


def load_joint_split(data_root, neg_strategy, split):
    rows = []

    for sid, sp in enumerate(SPECIES_LIST):
        length = LENGTHS[sp]
        data_dir = Path(data_root) / neg_strategy / sp / f"L{length}" / "seed2026"
        split_file = find_split_file(data_dir, split)
        df = read_table(split_file)

        seq_col = infer_sequence_column(df)
        label_col = infer_label_column(df)

        tmp = pd.DataFrame({
            "sequence": df[seq_col].astype(str),
            "label": pd.to_numeric(df[label_col], errors="coerce").astype(int),
            "species": sp,
            "species_id": sid,
            "length": length,
            "source_file": str(split_file),
        })

        rows.append(tmp)

    out = pd.concat(rows, ignore_index=True)
    return out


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

    out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["acc"] = float(accuracy_score(y_true, y_pred))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["specificity"] = float(tn / (tn + fp + 1e-8))
    except Exception:
        out["specificity"] = float("nan")

    return out


def compute_metrics_by_species(y_true, y_prob, species, threshold):
    result = {}
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    species = np.asarray(species)

    for sp in SPECIES_LIST:
        mask = species == sp
        if mask.sum() == 0:
            continue
        result[sp] = compute_all_metrics(y_true[mask], y_prob[mask], threshold=threshold)

    return result


def select_best_threshold_by_val_mcc(y_true, y_prob):
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t = 0.5
    best_mcc = -999

    for t in thresholds:
        y_pred = (np.asarray(y_prob) >= t).astype(int)
        try:
            mcc = matthews_corrcoef(y_true, y_pred)
        except Exception:
            mcc = -999

        if mcc > best_mcc:
            best_mcc = mcc
            best_t = float(t)

    return best_t


# ============================================================
# Dataset
# ============================================================

class JointDNADataset(Dataset):
    def __init__(self, df):
        self.seqs = df["sequence"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.species = df["species"].astype(str).tolist()
        self.species_ids = df["species_id"].astype(int).tolist()

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        return {
            "seq": seq,
            "rc_seq": reverse_complement(seq),
            "label": self.labels[idx],
            "species": self.species[idx],
            "species_id": self.species_ids[idx],
        }


def make_collate_fn(tokenizer, max_length, use_rc=False):
    def collate(batch):
        seqs = [x["seq"] for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.float)
        species_ids = torch.tensor([x["species_id"] for x in batch], dtype=torch.long)
        species = [x["species"] for x in batch]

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

        return enc, labels, species_ids, species, enc_rc

    return collate


# ============================================================
# Modules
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


class MultiScaleCNNBlock(nn.Module):
    def __init__(self, hidden_size, kernels=(3, 5, 7, 11), dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        branch_dim = max(16, hidden_size // len(kernels))
        self.branches = nn.ModuleList([
            nn.Conv1d(hidden_size, branch_dim, kernel_size=k, padding=k // 2)
            for k in kernels
        ])
        self.project = nn.Linear(branch_dim * len(kernels), hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        residual = x
        h = self.norm(x).transpose(1, 2)
        outs = [F.gelu(conv(h)) for conv in self.branches]
        h = torch.cat(outs, dim=1).transpose(1, 2)
        h = self.project(h)
        h = self.dropout(h)
        out = residual + h

        if attention_mask is not None:
            out = out * attention_mask.unsqueeze(-1).float()

        return out


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, x, attention_mask=None):
        scores = self.attn(x).squeeze(-1)
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)


class MeanPooling(nn.Module):
    def forward(self, x, attention_mask=None):
        if attention_mask is None:
            return x.mean(dim=1)
        mask = attention_mask.unsqueeze(-1).float()
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


class ResidualMLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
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
        h = F.gelu(x0 + h)
        return self.out(h).squeeze(-1)


class SharedLinearHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, pooled, species_ids=None):
        return self.classifier(pooled).squeeze(-1)


class SharedResidualMLPHead(nn.Module):
    def __init__(self, hidden_size, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = ResidualMLPBlock(hidden_size, hidden_dim, dropout)

    def forward(self, pooled, species_ids=None):
        return self.net(pooled)


class SpeciesEmbeddingHead(nn.Module):
    def __init__(self, hidden_size, n_species, species_emb_dim=32, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(n_species, species_emb_dim)
        self.net = ResidualMLPBlock(hidden_size + species_emb_dim, hidden_dim, dropout)

    def forward(self, pooled, species_ids):
        sp = self.emb(species_ids)
        x = torch.cat([pooled, sp], dim=-1)
        return self.net(x)


class SpeciesBiasHead(nn.Module):
    def __init__(self, hidden_size, n_species, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.base = ResidualMLPBlock(hidden_size, hidden_dim, dropout)
        self.bias = nn.Embedding(n_species, 1)

    def forward(self, pooled, species_ids):
        return self.base(pooled) + self.bias(species_ids).squeeze(-1)


class SpeciesSpecificHead(nn.Module):
    def __init__(self, hidden_size, n_species, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.heads = nn.ModuleList([
            ResidualMLPBlock(hidden_size, hidden_dim, dropout)
            for _ in range(n_species)
        ])

    def forward(self, pooled, species_ids):
        # Important for fp16:
        # Under autocast, each species-specific head may output float16,
        # while the preallocated tensor may be float32.
        # Therefore, cast head output to logits.dtype before indexed assignment.
        logits = torch.empty(
            pooled.size(0),
            device=pooled.device,
            dtype=pooled.dtype
        )

        for sid in torch.unique(species_ids):
            mask = species_ids == sid
            sid_int = int(sid.item())
            out = self.heads[sid_int](pooled[mask])
            logits[mask] = out.to(dtype=logits.dtype)

        return logits


class DNABERT2JointSpeciesAwareClassifier(nn.Module):
    def __init__(
        self,
        model_name_or_path,
        token_module="none",
        pooling="attention",
        head_type="shared_residual_mlp",
        n_species=5,
        species_emb_dim=32,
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

        if head_type == "shared_linear":
            self.head = SharedLinearHead(hidden_size)
        elif head_type == "shared_residual_mlp":
            self.head = SharedResidualMLPHead(hidden_size, head_hidden_dim, dropout)
        elif head_type == "species_embedding":
            self.head = SpeciesEmbeddingHead(
                hidden_size,
                n_species=n_species,
                species_emb_dim=species_emb_dim,
                hidden_dim=head_hidden_dim,
                dropout=dropout,
            )
        elif head_type == "species_bias":
            self.head = SpeciesBiasHead(hidden_size, n_species, head_hidden_dim, dropout)
        elif head_type == "species_head":
            self.head = SpeciesSpecificHead(hidden_size, n_species, head_hidden_dim, dropout)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def _get_last_hidden(self, outputs):
        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        if isinstance(outputs, (tuple, list)):
            return outputs[0]
        if isinstance(outputs, dict):
            if "last_hidden_state" in outputs:
                return outputs["last_hidden_state"]
            return outputs[0]
        raise TypeError(f"Unsupported encoder output type: {type(outputs)}")

    def encode_once(self, enc, species_ids):
        outputs = self.encoder(**enc)
        x = self._get_last_hidden(outputs)
        attention_mask = enc.get("attention_mask", None)

        x = self.token_module(x, attention_mask=attention_mask)
        pooled = self.pooling(x, attention_mask=attention_mask)
        logits = self.head(pooled, species_ids)

        return logits

    def forward(self, enc, species_ids, enc_rc=None):
        logits = self.encode_once(enc, species_ids)

        if self.token_module_name == "rc_lightconv":
            if enc_rc is None:
                raise ValueError("rc_lightconv requires enc_rc")
            logits_rc = self.encode_once(enc_rc, species_ids)
            logits = 0.5 * (logits + logits_rc)

        return logits


# ============================================================
# Training helpers
# ============================================================

def move_enc_to_device(enc, device):
    return {k: v.to(device) for k, v in enc.items()}


def evaluate(model, loader, device, threshold=0.5):
    model.eval()

    criterion = nn.BCEWithLogitsLoss()

    all_y = []
    all_p = []
    all_species = []
    all_species_id = []

    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for enc, labels, species_ids, species, enc_rc in loader:
            enc = move_enc_to_device(enc, device)
            labels = labels.to(device)
            species_ids = species_ids.to(device)

            if enc_rc is not None:
                enc_rc = move_enc_to_device(enc_rc, device)

            logits = model(enc, species_ids=species_ids, enc_rc=enc_rc)
            loss = criterion(logits, labels)

            prob = torch.sigmoid(logits).detach().cpu().numpy()

            all_y.append(labels.detach().cpu().numpy())
            all_p.append(prob)
            all_species.extend(species)
            all_species_id.append(species_ids.detach().cpu().numpy())

            total_loss += float(loss.item())
            n_batches += 1

    y = np.concatenate(all_y)
    p = np.concatenate(all_p)
    species_id = np.concatenate(all_species_id)
    species = np.asarray(all_species)

    metrics = compute_all_metrics(y, p, threshold=threshold)
    metrics["loss"] = total_loss / max(n_batches, 1)

    by_species = compute_metrics_by_species(y, p, species, threshold=threshold)

    return metrics, by_species, y, p, species, species_id


def train_one_epoch(model, loader, optimizer, scheduler, device, scaler=None, grad_accum_steps=1):
    model.train()

    criterion = nn.BCEWithLogitsLoss()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    n_batches = 0

    for step, (enc, labels, species_ids, species, enc_rc) in enumerate(loader):
        enc = move_enc_to_device(enc, device)
        labels = labels.to(device)
        species_ids = species_ids.to(device)

        if enc_rc is not None:
            enc_rc = move_enc_to_device(enc_rc, device)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(enc, species_ids=species_ids, enc_rc=enc_rc)
                loss = criterion(logits, labels) / grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
        else:
            logits = model(enc, species_ids=species_ids, enc_rc=enc_rc)
            loss = criterion(logits, labels) / grad_accum_steps
            loss.backward()

            if (step + 1) % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        total_loss += float(loss.item()) * grad_accum_steps
        n_batches += 1

    return total_loss / max(n_batches, 1)


def save_predictions(path, y, p, species, species_id, threshold, split):
    pred = (np.asarray(p) >= threshold).astype(int)

    df = pd.DataFrame({
        "split": split,
        "species": species,
        "species_id": species_id.astype(int),
        "y_true": y.astype(int),
        "y_prob": p.astype(float),
        "y_pred": pred.astype(int),
        "threshold": float(threshold),
    })

    df.to_csv(path, index=False)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--data_root", default="outputs_stage2_dnabert2_baseline_custom_windows/data")
    parser.add_argument("--neg_strategy", default="near_only")
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--cfg", required=True)
    parser.add_argument("--token_module", default="none", choices=["none", "lightconv", "multiscale_cnn", "dilated_tcn", "rc_lightconv"])
    parser.add_argument("--pooling", default="attention", choices=["attention", "mean"])
    parser.add_argument("--head_type", required=True, choices=[
        "shared_linear",
        "shared_residual_mlp",
        "species_embedding",
        "species_bias",
        "species_head",
    ])

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head_hidden_dim", type=int, default=256)
    parser.add_argument("--species_emb_dim", type=int, default=32)
    parser.add_argument("--grad_accum_steps", type=int, default=4)

    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0)

    args = parser.parse_args()

    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n========== JOINT SPECIES-AWARE TRAINING ==========")
    print(f"[INFO] device       : {device}")
    print(f"[INFO] cfg          : {args.cfg}")
    print(f"[INFO] token_module : {args.token_module}")
    print(f"[INFO] pooling      : {args.pooling}")
    print(f"[INFO] head_type    : {args.head_type}")
    print(f"[INFO] data_root    : {args.data_root}")
    print(f"[INFO] output_dir   : {output_dir}")
    print(f"[INFO] seed         : {args.seed}")

    train_df = load_joint_split(args.data_root, args.neg_strategy, "train")
    val_df = load_joint_split(args.data_root, args.neg_strategy, "val")
    test_df = load_joint_split(args.data_root, args.neg_strategy, "test")

    print(f"[INFO] train shape: {train_df.shape}")
    print(f"[INFO] val shape  : {val_df.shape}")
    print(f"[INFO] test shape : {test_df.shape}")
    print("[INFO] species counts train:")
    print(train_df["species"].value_counts().to_string())

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)

    use_rc = args.token_module == "rc_lightconv"

    collate_fn = make_collate_fn(
        tokenizer=tokenizer,
        max_length=args.max_length,
        use_rc=use_rc,
    )

    train_loader = DataLoader(
        JointDNADataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        JointDNADataset(val_df),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        JointDNADataset(test_df),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    model = DNABERT2JointSpeciesAwareClassifier(
        model_name_or_path=args.model_name_or_path,
        token_module=args.token_module,
        pooling=args.pooling,
        head_type=args.head_type,
        n_species=len(SPECIES_LIST),
        species_emb_dim=args.species_emb_dim,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    if args.freeze_backbone:
        for p in model.encoder.parameters():
            p.requires_grad = False
        print("[INFO] Backbone frozen.")

    model.to(device)

    optimizer = torch.optim.AdamW(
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

    best_score = -999
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            scaler=scaler,
            grad_accum_steps=args.grad_accum_steps,
        )

        val_metrics_tmp, _, _, _, _, _ = evaluate(
            model,
            val_loader,
            device,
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

        score = val_auc if not np.isnan(val_auc) else val_mcc

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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

    val_metrics_for_t, _, val_y, val_p, val_species, val_species_id = evaluate(
        model,
        val_loader,
        device,
        threshold=0.5,
    )

    best_threshold = select_best_threshold_by_val_mcc(val_y, val_p)

    train_metrics, train_by_species, train_y, train_p, train_species, train_species_id = evaluate(
        model,
        train_loader,
        device,
        threshold=best_threshold,
    )

    val_metrics, val_by_species, val_y, val_p, val_species, val_species_id = evaluate(
        model,
        val_loader,
        device,
        threshold=best_threshold,
    )

    test_metrics, test_by_species, test_y, test_p, test_species, test_species_id = evaluate(
        model,
        test_loader,
        device,
        threshold=best_threshold,
    )

    save_predictions(output_dir / "predictions_train.csv", train_y, train_p, train_species, train_species_id, best_threshold, "train")
    save_predictions(output_dir / "predictions_val.csv", val_y, val_p, val_species, val_species_id, best_threshold, "val")
    save_predictions(output_dir / "predictions_test.csv", test_y, test_p, test_species, test_species_id, best_threshold, "test")

    final = {
        "cfg": args.cfg,
        "seed": int(args.seed),
        "token_module": args.token_module,
        "pooling": args.pooling,
        "head_type": args.head_type,
        "use_lora": False,
        "best_epoch": int(best_epoch),
        "best_threshold": float(best_threshold),
        "species_list": SPECIES_LIST,
        "species_to_id": {sp: i for i, sp in enumerate(SPECIES_LIST)},
        "data_root": args.data_root,
        "neg_strategy": args.neg_strategy,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "train_by_species": train_by_species,
        "val_by_species": val_by_species,
        "test_by_species": test_by_species,
    }

    with open(output_dir / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(json_sanitize(final), f, indent=2, ensure_ascii=False)

    flat = {
        "cfg": args.cfg,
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
        "test_specificity": test_metrics["specificity"],
    }

    pd.DataFrame([flat]).to_csv(output_dir / "final_metrics_flat.csv", index=False)

    print("\n[OK] Finished joint species-aware training.")
    print(f"[OK] final_metrics.json: {output_dir / 'final_metrics.json'}")
    print(f"[OK] test_auc={test_metrics['auc']:.6f}")
    print(f"[OK] test_mcc={test_metrics['mcc']:.6f}")
    print(f"[OK] best_threshold={best_threshold:.4f}")


if __name__ == "__main__":
    main()
