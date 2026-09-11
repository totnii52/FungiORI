#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Model 0: DNABERT2-only baseline with full evaluation output.

Model structure:
    DNA sequence
    -> DNABERT2 encoder
    -> attention-mask mean pooling
    -> dropout
    -> linear classifier
    -> ORI / non-ORI

This script saves:
    1. best checkpoint
    2. training_history.csv
    3. final_metrics.json
    4. final_metrics_flat.csv
    5. predictions_train.csv
    6. predictions_val.csv
    7. predictions_test.csv

Expected data_dir:
    train.csv
    dev.csv
    test.csv

CSV should contain:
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

from tqdm import tqdm

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    balanced_accuracy_score,
)

from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)


os.environ["TOKENIZERS_PARALLELISM"] = "false"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def find_column(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(
        f"Cannot find column from candidates={candidates}. "
        f"Available columns={df.columns.tolist()}"
    )


class DNADataset(Dataset):
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)

        self.seq_col = find_column(
            self.df,
            ["sequence", "seq", "dna", "text", "input", "input_seq"]
        )
        self.label_col = find_column(
            self.df,
            ["label", "y", "target", "class"]
        )

        self.df[self.seq_col] = self.df[self.seq_col].astype(str).str.upper()
        self.df[self.label_col] = self.df[self.label_col].astype(int)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            "idx": idx,
            "sequence": row[self.seq_col],
            "label": int(row[self.label_col]),
        }


class Collator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        sequences = [x["sequence"] for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        indices = torch.tensor([x["idx"] for x in batch], dtype=torch.long)

        encoded = self.tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "encoded": encoded,
            "labels": labels,
            "indices": indices,
        }


class DNABERT2MeanPoolClassifier(nn.Module):
    def __init__(self, model_path, dropout=0.1, freeze_encoder=False):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        hidden_size = getattr(self.encoder.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(self.encoder.config, "d_model", None)
        if hidden_size is None:
            raise ValueError("Cannot infer encoder hidden size.")

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 2)

    def mean_pool(self, hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
        summed = (hidden_states * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(self, encoded):
        model_inputs = {}
        for k, v in encoded.items():
            if k in ["input_ids", "attention_mask", "token_type_ids"]:
                model_inputs[k] = v

        outputs = self.encoder(**model_inputs)

        if hasattr(outputs, "last_hidden_state"):
            hidden = outputs.last_hidden_state
        else:
            hidden = outputs[0]

        pooled = self.mean_pool(hidden, model_inputs["attention_mask"])
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits


def compute_metrics(y_true, prob_1, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    prob_1 = np.asarray(prob_1).astype(float)
    pred = (prob_1 >= threshold).astype(int)

    out = {}

    # AUC / AUPRC need both classes
    if len(np.unique(y_true)) == 2:
        out["auc"] = float(roc_auc_score(y_true, prob_1))
        out["auprc"] = float(average_precision_score(y_true, prob_1))
    else:
        out["auc"] = float("nan")
        out["auprc"] = float("nan")

    out["accuracy"] = float(accuracy_score(y_true, pred))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, pred))
    out["precision"] = float(precision_score(y_true, pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, pred, zero_division=0))
    out["sensitivity"] = out["recall"]
    out["f1"] = float(f1_score(y_true, pred, zero_division=0))
    out["mcc"] = float(matthews_corrcoef(y_true, pred))

    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=labels).ravel()

    out["tn"] = int(tn)
    out["fp"] = int(fp)
    out["fn"] = int(fn)
    out["tp"] = int(tp)

    out["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    out["npv"] = float(tn / (tn + fn)) if (tn + fn) > 0 else float("nan")
    out["threshold"] = float(threshold)
    out["n"] = int(len(y_true))
    out["n_pos"] = int((y_true == 1).sum())
    out["n_neg"] = int((y_true == 0).sum())

    return out, pred


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, max_grad_norm):
    model.train()
    loss_fn = nn.CrossEntropyLoss()

    total_loss = 0.0
    n = 0

    pbar = tqdm(loader, desc="train", leave=False)

    for batch in pbar:
        encoded = {k: v.to(device) for k, v in batch["encoded"].items()}
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(encoded)
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

        else:
            logits = model(encoded)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        scheduler.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        n += bs

        pbar.set_postfix(loss=total_loss / max(n, 1))

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    all_indices = []
    all_labels = []
    all_logits = []
    all_probs = []

    total_loss = 0.0
    n = 0

    for batch in tqdm(loader, desc="eval", leave=False):
        encoded = {k: v.to(device) for k, v in batch["encoded"].items()}
        labels = batch["labels"].to(device)
        indices = batch["indices"].cpu().numpy()

        logits = model(encoded)
        loss = loss_fn(logits, labels)

        probs = torch.softmax(logits, dim=-1)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        n += bs

        all_indices.extend(indices.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_logits.extend(logits.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())

    all_labels = np.asarray(all_labels).astype(int)
    all_probs = np.asarray(all_probs)
    all_logits = np.asarray(all_logits)

    prob_0 = all_probs[:, 0]
    prob_1 = all_probs[:, 1]
    logit_0 = all_logits[:, 0]
    logit_1 = all_logits[:, 1]

    metrics, pred = compute_metrics(all_labels, prob_1, threshold=threshold)
    metrics["loss"] = float(total_loss / max(n, 1))

    pred_df = pd.DataFrame({
        "row_index": all_indices,
        "true_label": all_labels,
        "pred_label": pred,
        "prob_0": prob_0,
        "prob_1": prob_1,
        "logit_0": logit_0,
        "logit_1": logit_1,
    })

    return metrics, pred_df


def select_score(val_metrics):
    auc = val_metrics.get("auc", float("nan"))
    mcc = val_metrics.get("mcc", float("nan"))

    if not math.isnan(auc):
        return auc, mcc
    return mcc, auc


def save_predictions_with_metadata(dataset, pred_df, out_path, split_name):
    meta = dataset.df.copy()
    meta = meta.reset_index(drop=False).rename(columns={"index": "row_index"})
    merged = meta.merge(pred_df, on="row_index", how="left")
    merged.insert(0, "split", split_name)
    merged.to_csv(out_path, index=False)


def flatten_final_metrics(final_metrics):
    flat = {}

    for split in ["train", "val", "test"]:
        for k, v in final_metrics[split].items():
            flat[f"{split}_{k}"] = v

    flat["best_epoch"] = final_metrics["best_epoch"]
    flat["best_val_auc"] = final_metrics["val"].get("auc", float("nan"))
    flat["best_val_mcc"] = final_metrics["val"].get("mcc", float("nan"))
    flat["best_test_auc"] = final_metrics["test"].get("auc", float("nan"))
    flat["best_test_mcc"] = final_metrics["test"].get("mcc", float("nan"))

    for k in ["species", "length", "seed", "neg_strategy", "data_dir", "model_path"]:
        flat[k] = final_metrics.get(k, None)

    return flat


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--species", type=str, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--neg_strategy", type=str, default="near_only")

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=1)

    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--freeze_encoder", action="store_true")

    args = parser.parse_args()

    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_csv = data_dir / "train.csv"
    val_csv = data_dir / "dev.csv"
    test_csv = data_dir / "test.csv"

    for fp in [train_csv, val_csv, test_csv]:
        if not fp.exists():
            raise FileNotFoundError(f"Missing file: {fp}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] device       : {device}")
    print(f"[INFO] model_path   : {args.model_path}")
    print(f"[INFO] data_dir     : {data_dir}")
    print(f"[INFO] output_dir   : {output_dir}")
    print(f"[INFO] species      : {args.species}")
    print(f"[INFO] length       : {args.length}")
    print(f"[INFO] seed         : {args.seed}")
    print(f"[INFO] neg_strategy : {args.neg_strategy}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    train_ds = DNADataset(train_csv)
    val_ds = DNADataset(val_csv)
    test_ds = DNADataset(test_csv)

    collator = Collator(tokenizer, max_length=args.max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    model = DNABERT2MeanPoolClassifier(
        model_path=args.model_path,
        dropout=args.dropout,
        freeze_encoder=args.freeze_encoder,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_update_steps = math.ceil(len(train_loader) / args.grad_accum_steps) * args.epochs
    warmup_steps = int(total_update_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )

    scaler = torch.cuda.amp.GradScaler() if (args.fp16 and device.type == "cuda") else None

    best_score = -1e18
    best_mcc_tie = -1e18
    best_epoch = -1

    history = []
    best_ckpt = output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        print(f"\n===== Epoch {epoch}/{args.epochs} =====")

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            max_grad_norm=args.max_grad_norm,
        )

        val_metrics, _ = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            threshold=args.threshold,
        )

        score, tie = select_score(val_metrics)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
        }
        for k, v in val_metrics.items():
            row[f"val_{k}"] = v
        history.append(row)

        print(
            f"[Epoch {epoch}] "
            f"train_loss={train_loss:.5f} "
            f"val_auc={val_metrics.get('auc', float('nan')):.5f} "
            f"val_auprc={val_metrics.get('auprc', float('nan')):.5f} "
            f"val_mcc={val_metrics.get('mcc', float('nan')):.5f} "
            f"val_f1={val_metrics.get('f1', float('nan')):.5f}"
        )

        improved = False
        if score > best_score:
            improved = True
        elif score == best_score and tie > best_mcc_tie:
            improved = True

        if improved:
            best_score = score
            best_mcc_tie = tie
            best_epoch = epoch

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "best_mcc_tie": best_mcc_tie,
                },
                best_ckpt,
            )

            print(f"[OK] saved best checkpoint: {best_ckpt}")

        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

    print("\n===== Load best checkpoint and evaluate train/val/test =====")

    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    train_metrics, train_pred = evaluate(model, train_loader, device, threshold=args.threshold)
    val_metrics, val_pred = evaluate(model, val_loader, device, threshold=args.threshold)
    test_metrics, test_pred = evaluate(model, test_loader, device, threshold=args.threshold)

    save_predictions_with_metadata(
        train_ds,
        train_pred,
        output_dir / "predictions_train.csv",
        "train",
    )
    save_predictions_with_metadata(
        val_ds,
        val_pred,
        output_dir / "predictions_val.csv",
        "val",
    )
    save_predictions_with_metadata(
        test_ds,
        test_pred,
        output_dir / "predictions_test.csv",
        "test",
    )

    final_metrics = {
        "model": "Model0_DNABERT2_only_mean_pool_linear",
        "species": args.species,
        "length": args.length,
        "seed": args.seed,
        "neg_strategy": args.neg_strategy,
        "data_dir": str(data_dir),
        "model_path": str(args.model_path),
        "best_epoch": best_epoch,
        "selection_rule": "best validation AUC; validation MCC as tie-breaker",
        "threshold": args.threshold,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }

    with open(output_dir / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)

    flat = flatten_final_metrics(final_metrics)
    pd.DataFrame([flat]).to_csv(output_dir / "final_metrics_flat.csv", index=False)

    print("\n===== FINAL METRICS =====")
    print(json.dumps(final_metrics, indent=2, ensure_ascii=False))

    print(f"\n[OK] all outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
