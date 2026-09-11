#!/usr/bin/env python3
"""Retrain only the S. pombe branch of the final gated-fusion model.

The encoder, local module, pooling layers, gate network, and the other four
species heads remain frozen.  Only the S. pombe species-specific head and its
fusion embedding row receive gradients.  Model selection uses the chromosome-2
validation split; chromosome 3 and the external set are evaluated once after
selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer


def reverse_complement(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


class SequenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return str(row.sequence).upper(), float(row.label), str(row.get("sample_id", index))


def make_collator(tokenizer, max_length: int, use_rc: bool):
    def collate(batch):
        seqs, labels, ids = zip(*batch)
        kwargs = dict(padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = tokenizer(list(seqs), **kwargs)
        enc_rc = tokenizer([reverse_complement(s) for s in seqs], **kwargs) if use_rc else None
        return enc, torch.tensor(labels, dtype=torch.float32), list(ids), enc_rc
    return collate


def to_device(enc, device):
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def predict(model, loader, device, species_id: int):
    model.eval()
    ys, ps, ids = [], [], []
    for enc, labels, sample_ids, enc_rc in loader:
        enc = to_device(enc, device)
        enc_rc = to_device(enc_rc, device) if enc_rc is not None else None
        species = torch.full((labels.numel(),), species_id, dtype=torch.long, device=device)
        logits = model(enc, species, enc_rc=enc_rc)
        ys.extend(labels.numpy().tolist())
        ps.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
        ids.extend(sample_ids)
    return np.asarray(ys, int), np.asarray(ps, float), ids


def threshold_by_mcc(y, p):
    best = (0.5, -2.0)
    for threshold in np.unique(np.r_[0.01, np.linspace(0.02, 0.98, 97), 0.99, p]):
        score = matthews_corrcoef(y, p >= threshold)
        if score > best[1]:
            best = (float(threshold), float(score))
    return best


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "n": int(len(y)), "positive_n": int(y.sum()), "negative_n": int((y == 0).sum()),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "mcc": float(matthews_corrcoef(y, pred)), "threshold": float(threshold),
        "positive_probability_median": float(np.median(p[y == 1])),
        "negative_probability_median": float(np.median(p[y == 0])),
    }


def tokenizer_audit(tokenizer, frame, max_length):
    lengths = []
    for sequence in frame.sequence.astype(str):
        lengths.append(len(tokenizer(sequence, add_special_tokens=True, truncation=False)["input_ids"]))
    values = np.asarray(lengths)
    return {
        "max_length": int(max_length), "token_length_min": int(values.min()),
        "token_length_median": float(np.median(values)), "token_length_max": int(values.max()),
        "truncated_n": int((values > max_length).sum()),
        "truncated_fraction": float((values > max_length).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--external-csv", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = checkpoint.get("args", {})
    architecture = checkpoint.get("architecture", {})
    species_to_id = checkpoint.get("species_to_id", {})
    species_id = int(species_to_id.get("GR00070004", 3))
    if architecture.get("head_type", ckpt_args.get("head_type")) != "species_head":
        raise ValueError("Branch-only retraining requires the species_head checkpoint.")

    sys.path.insert(0, str(args.project_root / "src"))
    import train_dnabert2_gatedfusion_joint_species as gated

    model_path = checkpoint.get("model_name_or_path", ckpt_args.get("model_name_or_path"))
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = gated.GatedFusionDNABERT2JointSpeciesClassifier(
        model_name_or_path=model_path,
        local_module=architecture.get("local_module", ckpt_args.get("local_module", "rc_lightconv")),
        pooling=architecture.get("pooling", ckpt_args.get("pooling", "attention")),
        head_type="species_head", n_species=len(checkpoint.get("species_list", range(5))),
        species_emb_dim=int(ckpt_args.get("species_emb_dim", 32)),
        head_hidden_dim=int(ckpt_args.get("head_hidden_dim", 256)),
        gate_hidden_dim=int(ckpt_args.get("gate_hidden_dim", 256)),
        gate_type=architecture.get("gate_type", ckpt_args.get("gate_type", "vector")),
        dropout=float(ckpt_args.get("dropout", 0.1)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.head.heads[species_id].parameters():
        parameter.requires_grad = True
    model.fusion.species_emb.weight.requires_grad = True
    # Only row 3 is used in this single-species run; zero weight decay prevents
    # untouched species rows from changing.
    trainable_head = list(model.head.heads[species_id].parameters())
    optimizer = torch.optim.AdamW([
        {"params": trainable_head, "weight_decay": 0.01},
        {"params": [model.fusion.species_emb.weight], "weight_decay": 0.0},
    ], lr=args.lr)
    model.to(device)

    frames = {name: pd.read_csv(args.data_dir / f"{name}.csv") for name in ["train", "dev", "test"]}
    frames["external"] = pd.read_csv(args.external_csv)
    use_rc = architecture.get("local_module", ckpt_args.get("local_module")) == "rc_lightconv"
    collator = make_collator(tokenizer, args.max_length, use_rc)
    loaders = {
        name: DataLoader(SequenceDataset(frame), batch_size=args.batch_size,
                         shuffle=(name == "train"), collate_fn=collator)
        for name, frame in frames.items()
    }
    token_audit = {name: tokenizer_audit(tokenizer, frame, args.max_length)
                   for name, frame in frames.items()}
    (args.output_dir / "tokenization_audit.json").write_text(json.dumps(token_audit, indent=2))

    loss_fn = torch.nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16 and device.type == "cuda")
    best_state, best_auc, best_epoch, bad_epochs, history = None, -math.inf, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        # Keep the frozen representation deterministic while retaining dropout
        # inside the trainable S. pombe head.
        model.eval()
        model.head.heads[species_id].train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for step, (enc, labels, _, enc_rc) in enumerate(loaders["train"], 1):
            enc = to_device(enc, device)
            enc_rc = to_device(enc_rc, device) if enc_rc is not None else None
            labels = labels.to(device)
            species = torch.full((labels.numel(),), species_id, dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=args.fp16 and device.type == "cuda"):
                logits = model(enc, species, enc_rc=enc_rc)
                loss = loss_fn(logits, labels) / args.grad_accum
            scaler.scale(loss).backward()
            total_loss += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(loaders["train"]):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        val_y, val_p, _ = predict(model, loaders["dev"], device, species_id)
        val_auc = float(roc_auc_score(val_y, val_p))
        history.append({"epoch": epoch, "train_loss": total_loss / len(loaders["train"]),
                        "val_roc_auc": val_auc, "val_average_precision": average_precision_score(val_y, val_p)})
        print(json.dumps(history[-1]))
        if val_auc > best_auc:
            best_auc, best_epoch, bad_epochs = val_auc, epoch, 0
            best_state = {
                "head": copy.deepcopy(model.head.heads[species_id].state_dict()),
                "species_embedding_row": model.fusion.species_emb.weight[species_id].detach().cpu().clone(),
            }
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    model.head.heads[species_id].load_state_dict(best_state["head"])
    with torch.no_grad():
        model.fusion.species_emb.weight[species_id].copy_(best_state["species_embedding_row"].to(device))
    pd.DataFrame(history).to_csv(args.output_dir / "training_history.csv", index=False)

    val_y, val_p, _ = predict(model, loaders["dev"], device, species_id)
    threshold, _ = threshold_by_mcc(val_y, val_p)
    results = {"best_epoch": best_epoch, "best_validation_auc": best_auc,
               "selected_threshold": threshold, "metrics": {}, "tokenization": token_audit}
    for name in ["train", "dev", "test", "external"]:
        y, p, ids = predict(model, loaders[name], device, species_id)
        results["metrics"][name] = metrics(y, p, threshold)
        pd.DataFrame({"sample_id": ids, "label": y, "probability": p}).to_csv(
            args.output_dir / f"predictions_{name}.csv", index=False)
    torch.save({"species_id": species_id, "window_bp": int(frames["train"].target_len.iloc[0]),
                "head_state_dict": best_state["head"],
                "species_embedding_row": best_state["species_embedding_row"],
                "base_checkpoint": str(args.checkpoint), "max_length": args.max_length},
               args.output_dir / "spombe_branch.pt")
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()
