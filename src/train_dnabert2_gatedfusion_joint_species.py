#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GatedFusion joint species-aware training.

Architecture:
  DNABERT2 token embeddings
    ├── global branch: AttentionPooling(H)
    ├── local branch : TokenModule(H) -> AttentionPooling
    └── species-conditioned gate:
            gate = sigmoid(MLP([h_global, h_local, species_embedding]))
            h_fused = gate * h_global + (1 - gate) * h_local
       -> species-specific head

This script reuses utilities from:
  src/train_dnabert2_joint_species_aware.py

Outputs are compatible with previous visualization / summary scripts:
  final_metrics.json
  final_metrics_flat.csv
  predictions_train.csv
  predictions_val.csv
  predictions_test.csv
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

# Import previous joint-training utilities/classes
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_dnabert2_joint_species_aware as base  # noqa: E402


# ============================================================
# Extra modules
# ============================================================

class GatedFusion(nn.Module):
    def __init__(
        self,
        hidden_size,
        n_species,
        species_emb_dim=32,
        gate_hidden_dim=256,
        dropout=0.1,
        gate_type="vector",
    ):
        super().__init__()

        self.gate_type = gate_type
        self.species_emb = nn.Embedding(n_species, species_emb_dim)

        gate_out_dim = hidden_size if gate_type == "vector" else 1

        self.gate_net = nn.Sequential(
            nn.Linear(hidden_size * 2 + species_emb_dim, gate_hidden_dim),
            nn.LayerNorm(gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden_dim, gate_out_dim),
        )

    def forward(self, h_global, h_local, species_ids):
        sp = self.species_emb(species_ids)
        x = torch.cat([h_global, h_local, sp], dim=-1)
        gate = torch.sigmoid(self.gate_net(x))

        if self.gate_type == "scalar":
            gate = gate.expand_as(h_global)

        h_fused = gate * h_global + (1.0 - gate) * h_local

        return h_fused, gate


class GatedFusionDNABERT2JointSpeciesClassifier(nn.Module):
    def __init__(
        self,
        model_name_or_path,
        local_module="multiscale_cnn",
        pooling="attention",
        head_type="species_head",
        n_species=5,
        species_emb_dim=32,
        head_hidden_dim=256,
        gate_hidden_dim=256,
        gate_type="vector",
        dropout=0.1,
        gradient_checkpointing=False,
    ):
        super().__init__()

        self.local_module_name = local_module

        self.encoder = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        hidden_size = self.encoder.config.hidden_size

        # Local branch
        if local_module == "lightconv":
            self.local_module = base.LightConvBlock(
                hidden_size,
                kernel_size=7,
                dropout=dropout,
            )
        elif local_module == "multiscale_cnn":
            self.local_module = base.MultiScaleCNNBlock(
                hidden_size,
                kernels=(3, 5, 7, 11),
                dropout=dropout,
            )
        elif local_module == "rc_lightconv":
            self.local_module = base.LightConvBlock(
                hidden_size,
                kernel_size=7,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown local_module: {local_module}")

        # Pooling
        if pooling == "attention":
            self.global_pooling = base.AttentionPooling(hidden_size)
            self.local_pooling = base.AttentionPooling(hidden_size)
        elif pooling == "mean":
            self.global_pooling = base.MeanPooling()
            self.local_pooling = base.MeanPooling()
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        # Gated fusion
        self.fusion = GatedFusion(
            hidden_size=hidden_size,
            n_species=n_species,
            species_emb_dim=species_emb_dim,
            gate_hidden_dim=gate_hidden_dim,
            dropout=dropout,
            gate_type=gate_type,
        )

        # Head
        if head_type == "species_head":
            self.head = base.SpeciesSpecificHead(
                hidden_size,
                n_species=n_species,
                hidden_dim=head_hidden_dim,
                dropout=dropout,
            )
        elif head_type == "species_bias":
            self.head = base.SpeciesBiasHead(
                hidden_size,
                n_species=n_species,
                hidden_dim=head_hidden_dim,
                dropout=dropout,
            )
        elif head_type == "species_embedding":
            self.head = base.SpeciesEmbeddingHead(
                hidden_size,
                n_species=n_species,
                species_emb_dim=species_emb_dim,
                hidden_dim=head_hidden_dim,
                dropout=dropout,
            )
        elif head_type == "shared_residual_mlp":
            self.head = base.SharedResidualMLPHead(
                hidden_size,
                hidden_dim=head_hidden_dim,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

        self.last_gate_mean = None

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

        # Global branch: directly pool DNABERT2 token embeddings
        h_global = self.global_pooling(x, attention_mask=attention_mask)

        # Local branch: token module then pool
        x_local = self.local_module(x, attention_mask=attention_mask)
        h_local = self.local_pooling(x_local, attention_mask=attention_mask)

        # Species-conditioned gated fusion
        h_fused, gate = self.fusion(h_global, h_local, species_ids)

        # Store for optional inspection
        try:
            self.last_gate_mean = float(gate.detach().float().mean().cpu().item())
        except Exception:
            self.last_gate_mean = None

        logits = self.head(h_fused, species_ids)

        return logits

    def forward(self, enc, species_ids, enc_rc=None):
        logits = self.encode_once(enc, species_ids)

        if self.local_module_name == "rc_lightconv":
            if enc_rc is None:
                raise ValueError("rc_lightconv requires reverse-complement input.")
            logits_rc = self.encode_once(enc_rc, species_ids)
            logits = 0.5 * (logits + logits_rc)

        return logits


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
    parser.add_argument(
        "--local_module",
        required=True,
        choices=["lightconv", "multiscale_cnn", "rc_lightconv"],
    )
    parser.add_argument("--pooling", default="attention", choices=["attention", "mean"])
    parser.add_argument(
        "--head_type",
        default="species_head",
        choices=["species_head", "species_bias", "species_embedding", "shared_residual_mlp"],
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head_hidden_dim", type=int, default=256)
    parser.add_argument("--species_emb_dim", type=int, default=32)
    parser.add_argument("--gate_hidden_dim", type=int, default=256)
    parser.add_argument("--gate_type", default="vector", choices=["vector", "scalar"])
    parser.add_argument("--grad_accum_steps", type=int, default=4)

    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0)

    args = parser.parse_args()

    base.set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n========== GATEDFUSION JOINT SPECIES-AWARE TRAINING ==========")
    print(f"[INFO] device       : {device}")
    print(f"[INFO] cfg          : {args.cfg}")
    print(f"[INFO] local_module : {args.local_module}")
    print(f"[INFO] pooling      : {args.pooling}")
    print(f"[INFO] head_type    : {args.head_type}")
    print(f"[INFO] gate_type    : {args.gate_type}")
    print(f"[INFO] data_root    : {args.data_root}")
    print(f"[INFO] output_dir   : {output_dir}")
    print(f"[INFO] seed         : {args.seed}")

    train_df = base.load_joint_split(args.data_root, args.neg_strategy, "train")
    val_df = base.load_joint_split(args.data_root, args.neg_strategy, "val")
    test_df = base.load_joint_split(args.data_root, args.neg_strategy, "test")

    print(f"[INFO] train shape: {train_df.shape}")
    print(f"[INFO] val shape  : {val_df.shape}")
    print(f"[INFO] test shape : {test_df.shape}")
    print("[INFO] species counts train:")
    print(train_df["species"].value_counts().to_string())

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
    )

    use_rc = args.local_module == "rc_lightconv"

    collate_fn = base.make_collate_fn(
        tokenizer=tokenizer,
        max_length=args.max_length,
        use_rc=use_rc,
    )

    train_loader = torch.utils.data.DataLoader(
        base.JointDNADataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    val_loader = torch.utils.data.DataLoader(
        base.JointDNADataset(val_df),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    test_loader = torch.utils.data.DataLoader(
        base.JointDNADataset(test_df),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    model = GatedFusionDNABERT2JointSpeciesClassifier(
        model_name_or_path=args.model_name_or_path,
        local_module=args.local_module,
        pooling=args.pooling,
        head_type=args.head_type,
        n_species=len(base.SPECIES_LIST),
        species_emb_dim=args.species_emb_dim,
        head_hidden_dim=args.head_hidden_dim,
        gate_hidden_dim=args.gate_hidden_dim,
        gate_type=args.gate_type,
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
        train_loss = base.train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            scaler=scaler,
            grad_accum_steps=args.grad_accum_steps,
        )

        val_metrics_tmp, _, _, _, _, _ = base.evaluate(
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
            f"val_mcc={val_mcc:.6f} "
            f"gate_mean={model.last_gate_mean}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val_auc,
            "val_mcc": val_mcc,
            "val_f1": val_metrics_tmp["f1"],
            "val_auprc": val_metrics_tmp["auprc"],
            "gate_mean": model.last_gate_mean,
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

    # Validation predictions for threshold search
    _, _, val_y, val_p, val_species, val_species_id = base.evaluate(
        model,
        val_loader,
        device,
        threshold=0.5,
    )

    best_threshold = base.select_best_threshold_by_val_mcc(val_y, val_p)

    # --------------------------------------------------------
    # Persist the selected best model.
    # best_state has already been loaded back into `model`.
    # --------------------------------------------------------
    checkpoint_path = output_dir / "best_model.pt"

    checkpoint = {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "args": vars(args),
        "model_name_or_path": args.model_name_or_path,
        "max_length": int(args.max_length),
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "best_threshold": float(best_threshold),
        "species_list": list(base.SPECIES_LIST),
        "species_to_id": {
            species: index
            for index, species in enumerate(base.SPECIES_LIST)
        },
        "architecture": {
            "encoder": "DNABERT2_full_finetuning",
            "local_module": args.local_module,
            "pooling": args.pooling,
            "head_type": args.head_type,
            "fusion": "species_conditioned_gated_fusion",
            "gate_type": args.gate_type,
            "reverse_complement_mode": (
                "shared_model_forward_and_reverse_complement_logit_average"
                if args.local_module == "rc_lightconv"
                else "none"
            ),
            "use_lora": False,
        },
    }

    torch.save(checkpoint, checkpoint_path)
    print(f"[OK] Saved best checkpoint: {checkpoint_path}")

    train_metrics, train_by_species, train_y, train_p, train_species, train_species_id = base.evaluate(
        model,
        train_loader,
        device,
        threshold=best_threshold,
    )

    val_metrics, val_by_species, val_y, val_p, val_species, val_species_id = base.evaluate(
        model,
        val_loader,
        device,
        threshold=best_threshold,
    )

    test_metrics, test_by_species, test_y, test_p, test_species, test_species_id = base.evaluate(
        model,
        test_loader,
        device,
        threshold=best_threshold,
    )

    base.save_predictions(
        output_dir / "predictions_train.csv",
        train_y,
        train_p,
        train_species,
        train_species_id,
        best_threshold,
        "train",
    )

    base.save_predictions(
        output_dir / "predictions_val.csv",
        val_y,
        val_p,
        val_species,
        val_species_id,
        best_threshold,
        "val",
    )

    base.save_predictions(
        output_dir / "predictions_test.csv",
        test_y,
        test_p,
        test_species,
        test_species_id,
        best_threshold,
        "test",
    )

    final = {
        "cfg": args.cfg,
        "seed": int(args.seed),
        "token_module": f"gatedfusion_{args.local_module}",
        "local_module": args.local_module,
        "pooling": args.pooling,
        "head_type": args.head_type,
        "fusion": "species_conditioned_gated_fusion",
        "gate_type": args.gate_type,
        "use_lora": False,
        "best_epoch": int(best_epoch),
        "best_threshold": float(best_threshold),
        "species_list": base.SPECIES_LIST,
        "species_to_id": {sp: i for i, sp in enumerate(base.SPECIES_LIST)},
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
        json.dump(base.json_sanitize(final), f, indent=2, ensure_ascii=False)

    flat = {
        "cfg": args.cfg,
        "seed": int(args.seed),
        "path": str(output_dir),
        "token_module": f"gatedfusion_{args.local_module}",
        "local_module": args.local_module,
        "pooling": args.pooling,
        "head_type": args.head_type,
        "fusion": "species_conditioned_gated_fusion",
        "gate_type": args.gate_type,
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

    print("\n[OK] Finished GatedFusion training.")
    print(f"[OK] final_metrics.json: {output_dir / 'final_metrics.json'}")
    print(f"[OK] final_metrics_flat.csv: {output_dir / 'final_metrics_flat.csv'}")
    print(f"[OK] test_auc={test_metrics['auc']:.6f}")
    print(f"[OK] test_mcc={test_metrics['mcc']:.6f}")
    print(f"[OK] test_f1={test_metrics['f1']:.6f}")
    print(f"[OK] best_threshold={best_threshold:.4f}")


if __name__ == "__main__":
    main()
