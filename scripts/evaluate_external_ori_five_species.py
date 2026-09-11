#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Species-aware external validation for the final DNABERT2 ORI model.

External source-to-route mapping
--------------------------------
P_pastoris  -> GR00070001
S_cerevisiae -> GR00070002
C_glabrata   -> GR00070003
S_pombe      -> GR00070004
K_lactis     -> GR00070005

For every sample, the model uses the species-conditioned GatedFusion route and
species-specific classification head corresponding to its known external source.
The task output remains binary: ORI (1) versus non-ORI (0).

The script supports:
* forward/reverse-complement consensus already implemented by the final model;
* one or more compatible checkpoints;
* overall and species-wise metrics;
* stratified bootstrap confidence intervals;
* optional output of probabilities from all species routes for route auditing.

Expected input CSV columns
--------------------------
sequence, label, source
Optional: sample_id and any metadata columns.

Default accepted source values
------------------------------
P_pastoris
S_cerevisiae
C_glabrata
S_pombe
K_lactis

Python 3.8+.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from transformers import AutoTokenizer


RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")

DEFAULT_SOURCE_TO_MODEL_SPECIES = {
    "P_pastoris": "GR00070001",
    "S_cerevisiae": "GR00070002",
    "C_glabrata": "GR00070003",
    "S_pombe": "GR00070004",
    "K_lactis": "GR00070005",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Species-aware external validation of the final ORI model. "
            "Known external species select the corresponding model route/head."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        nargs="+",
        default=[
            Path("outputs_final_rc_gatedfusion_checkpoint/seed_42/best_model.pt")
        ],
        help="One or more compatible checkpoints; probabilities are averaged.",
    )
    parser.add_argument("--data-csv", type=Path, required=True)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("external_validation_results_species_aware"),
    )
    parser.add_argument("--source-column", default="source")
    parser.add_argument(
        "--species-map",
        nargs="+",
        default=[
            "P_pastoris=GR00070001",
            "S_cerevisiae=GR00070002",
            "C_glabrata=GR00070003",
            "S_pombe=GR00070004",
            "K_lactis=GR00070005",
        ],
        help=(
            "External-source to checkpoint-species mapping, written as "
            "SOURCE=MODEL_SPECIES."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument(
        "--model-name-or-path",
        default=None,
        help="Optional override for the DNABERT2 directory stored in checkpoint.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Tokenizer token length. Default: value stored in checkpoint.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold. Default: checkpoint best_threshold.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="Number of stratified bootstrap replicates.",
    )
    parser.add_argument(
        "--bootstrap-by-source",
        action="store_true",
        help="Also calculate bootstrap confidence intervals separately by species.",
    )
    parser.add_argument(
        "--save-all-route-probs",
        action="store_true",
        help=(
            "Additionally evaluate every sample under all checkpoint routes and "
            "save route probabilities for auditing. This is slower."
        ),
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def resolve_path(path: Path, root: Path) -> Path:
    return (path if path.is_absolute() else root / path).resolve()


def parse_species_map(values: Sequence[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(
                "Invalid --species-map entry {!r}; expected SOURCE=MODEL_SPECIES".format(
                    value
                )
            )
        source, model_species = value.split("=", 1)
        source = source.strip()
        model_species = model_species.strip()
        if not source or not model_species:
            raise ValueError("Invalid --species-map entry: {!r}".format(value))
        mapping[source] = model_species
    return mapping


def reverse_complement(sequence: str) -> str:
    return sequence.translate(RC_TABLE)[::-1]


def clean_sequence(value: Any) -> str:
    sequence = re.sub(r"\s+", "", str(value).upper())
    return re.sub(r"[^ACGTN]", "N", sequence)


def load_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary: {}".format(path))
    return checkpoint


def checkpoint_args(checkpoint: Mapping[str, Any]) -> Dict[str, Any]:
    value = checkpoint.get("args", {})
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return {}


def extract_state_dict(
    checkpoint: Mapping[str, Any]
) -> Mapping[str, torch.Tensor]:
    for key in ("model_state_dict", "state_dict", "model", "model_state"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return value
    raise KeyError("Cannot find model state dict")


def strip_module_prefix(
    state_dict: Mapping[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    keys = list(state_dict.keys())
    if keys and all(key.startswith("module.") for key in keys):
        return {
            key[len("module."):]: value
            for key, value in state_dict.items()
        }
    return dict(state_dict)


def import_training_modules(project_root: Path):
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    try:
        import train_dnabert2_joint_species_aware as base
        import train_dnabert2_gatedfusion_joint_species as gated
    except ImportError as exc:
        raise ImportError(
            "Could not import final model code from {}. Verify that "
            "train_dnabert2_joint_species_aware.py and "
            "train_dnabert2_gatedfusion_joint_species.py exist.".format(src_dir)
        ) from exc
    return base, gated


def ordered_species_list(
    checkpoint: Mapping[str, Any]
) -> List[str]:
    species_list = list(checkpoint.get("species_list", []) or [])
    if species_list:
        return [str(x) for x in species_list]

    mapping = checkpoint.get("species_to_id", {}) or {}
    if mapping:
        return [
            str(species)
            for species, _ in sorted(
                mapping.items(),
                key=lambda item: int(item[1]),
            )
        ]
    raise ValueError("Checkpoint has no species_list/species_to_id")


def build_exact_model(
    checkpoint: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor],
    gated,
    override_model_path: Optional[str],
):
    args = checkpoint_args(checkpoint)
    architecture = checkpoint.get("architecture", {}) or {}

    model_name = (
        override_model_path
        or checkpoint.get("model_name_or_path")
        or args.get("model_name_or_path")
    )
    if not model_name:
        raise ValueError("model_name_or_path missing from checkpoint")

    species_list = ordered_species_list(checkpoint)
    n_species = len(species_list)

    local_module = architecture.get(
        "local_module",
        args.get("local_module", "rc_lightconv"),
    )
    pooling = architecture.get(
        "pooling",
        args.get("pooling", "attention"),
    )
    head_type = architecture.get(
        "head_type",
        args.get("head_type", "species_head"),
    )
    gate_type = architecture.get(
        "gate_type",
        args.get("gate_type", "vector"),
    )

    model = gated.GatedFusionDNABERT2JointSpeciesClassifier(
        model_name_or_path=str(model_name),
        local_module=str(local_module),
        pooling=str(pooling),
        head_type=str(head_type),
        n_species=n_species,
        species_emb_dim=int(args.get("species_emb_dim", 32)),
        head_hidden_dim=int(args.get("head_hidden_dim", 256)),
        gate_hidden_dim=int(args.get("gate_hidden_dim", 256)),
        gate_type=str(gate_type),
        dropout=float(args.get("dropout", 0.1)),
        gradient_checkpointing=False,
    )

    normalized = strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(normalized, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint mismatch\nMissing: {}\nUnexpected: {}".format(
                missing[:50],
                unexpected[:50],
            )
        )

    return model, args, species_list, str(model_name)


def prepare_dataframe(
    path: Path,
    source_column: str,
    source_to_species: Mapping[str, str],
    limit: Optional[int],
) -> pd.DataFrame:
    df = pd.read_csv(path)

    for required in ("sequence", "label", source_column):
        if required not in df.columns:
            raise ValueError(
                "Input CSV missing required column: {}".format(required)
            )

    if "sample_id" not in df.columns:
        df["sample_id"] = [
            "external_{:06d}".format(i + 1)
            for i in range(len(df))
        ]

    df = df.copy()
    df["sequence"] = df["sequence"].map(clean_sequence)
    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)
    df[source_column] = df[source_column].astype(str).str.strip()

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1")

    df = df[df["sequence"].str.len() > 0].reset_index(drop=True)

    unknown_sources = sorted(
        set(df[source_column].unique()) - set(source_to_species)
    )
    if unknown_sources:
        raise ValueError(
            "Unmapped external sources: {}. Add them using --species-map "
            "SOURCE=MODEL_SPECIES.".format(unknown_sources)
        )

    df["model_species"] = df[source_column].map(source_to_species)

    if limit is not None:
        df = df.head(limit).copy()

    return df


def move_encoding(
    encoding: Mapping[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device)
        for key, value in encoding.items()
    }


def sigmoid_numpy(logits: np.ndarray) -> np.ndarray:
    logits = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-logits))


def predict_species_aware(
    model,
    tokenizer,
    sequences: Sequence[str],
    species_ids: np.ndarray,
    max_length: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    probabilities: List[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            stop = min(start + batch_size, len(sequences))
            batch_sequences = list(sequences[start:stop])
            batch_rc = [
                reverse_complement(sequence)
                for sequence in batch_sequences
            ]
            batch_species_ids = torch.as_tensor(
                species_ids[start:stop],
                dtype=torch.long,
                device=device,
            )

            encoding = tokenizer(
                batch_sequences,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoding_rc = tokenizer(
                batch_rc,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoding = move_encoding(encoding, device)
            encoding_rc = move_encoding(encoding_rc, device)

            amp_context = (
                torch.cuda.amp.autocast(enabled=True)
                if use_amp
                else nullcontext()
            )
            with amp_context:
                logits = model(
                    encoding,
                    species_ids=batch_species_ids,
                    enc_rc=encoding_rc,
                )

            if isinstance(logits, Mapping):
                logits = logits.get("logits")
            logits_np = (
                logits.detach()
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )
            probabilities.append(sigmoid_numpy(logits_np))

    return np.concatenate(probabilities)


def predict_all_routes(
    model,
    tokenizer,
    sequences: Sequence[str],
    n_species: int,
    max_length: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    all_route_probs: List[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch_sequences = list(
                sequences[start:start + batch_size]
            )
            batch_rc = [
                reverse_complement(sequence)
                for sequence in batch_sequences
            ]

            encoding = tokenizer(
                batch_sequences,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoding_rc = tokenizer(
                batch_rc,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoding = move_encoding(encoding, device)
            encoding_rc = move_encoding(encoding_rc, device)

            route_probs = []
            for species_id in range(n_species):
                ids = torch.full(
                    (len(batch_sequences),),
                    species_id,
                    dtype=torch.long,
                    device=device,
                )
                amp_context = (
                    torch.cuda.amp.autocast(enabled=True)
                    if use_amp
                    else nullcontext()
                )
                with amp_context:
                    logits = model(
                        encoding,
                        species_ids=ids,
                        enc_rc=encoding_rc,
                    )
                if isinstance(logits, Mapping):
                    logits = logits.get("logits")
                route_probs.append(
                    sigmoid_numpy(
                        logits.detach()
                        .float()
                        .cpu()
                        .numpy()
                        .reshape(-1)
                    )
                )

            all_route_probs.append(
                np.stack(route_probs, axis=1)
            )

    return np.concatenate(all_route_probs, axis=0)


def safe_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    if len(np.unique(y_true)) != 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = tn / max(tn + fp, 1)

    return {
        "n": int(len(y_true)),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
        "threshold": float(threshold),
        "roc_auc": safe_auc(y_true, y_prob),
        "auprc": float(
            average_precision_score(y_true, y_prob)
        ),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "specificity": float(specificity),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def stratified_bootstrap(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    positive_indices = np.flatnonzero(y_true == 1)
    negative_indices = np.flatnonzero(y_true == 0)

    if not len(positive_indices) or not len(negative_indices):
        return pd.DataFrame()

    rows = []
    for replicate in range(n_bootstrap):
        sampled = np.concatenate(
            [
                rng.choice(
                    positive_indices,
                    size=len(positive_indices),
                    replace=True,
                ),
                rng.choice(
                    negative_indices,
                    size=len(negative_indices),
                    replace=True,
                ),
            ]
        )
        rng.shuffle(sampled)

        sampled_y = y_true[sampled]
        sampled_prob = y_prob[sampled]

        rows.append(
            {
                "replicate": replicate + 1,
                "roc_auc": roc_auc_score(
                    sampled_y,
                    sampled_prob,
                ),
                "auprc": average_precision_score(
                    sampled_y,
                    sampled_prob,
                ),
            }
        )

    return pd.DataFrame(rows)


def ci_summary(
    bootstrap_df: pd.DataFrame,
    group_name: str,
) -> pd.DataFrame:
    if bootstrap_df.empty:
        return pd.DataFrame()

    rows = []
    for metric in ("roc_auc", "auprc"):
        values = (
            bootstrap_df[metric]
            .dropna()
            .to_numpy()
        )
        if len(values) == 0:
            continue
        rows.append(
            {
                "group": group_name,
                "metric": metric,
                "bootstrap_mean": float(
                    np.mean(values)
                ),
                "ci_2.5%": float(
                    np.percentile(values, 2.5)
                ),
                "ci_97.5%": float(
                    np.percentile(values, 97.5)
                ),
                "n_bootstrap": int(len(values)),
            }
        )
    return pd.DataFrame(rows)


def plot_roc_pr(
    predictions: pd.DataFrame,
    source_column: str,
    outdir: Path,
) -> None:
    y_true = predictions["label"].to_numpy(dtype=int)
    y_prob = predictions["probability"].to_numpy(dtype=float)

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 12,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 1.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.8, 4.2),
    )

    groups = [("Overall", predictions)]
    groups.extend(
        [
            (str(source), group)
            for source, group in predictions.groupby(
                source_column,
                sort=False,
            )
        ]
    )

    for group_name, group in groups:
        if group["label"].nunique() < 2:
            continue

        group_y = group["label"].to_numpy(dtype=int)
        group_prob = group["probability"].to_numpy(dtype=float)

        fpr, tpr, _ = roc_curve(
            group_y,
            group_prob,
        )
        precision, recall, _ = precision_recall_curve(
            group_y,
            group_prob,
        )

        auc = roc_auc_score(
            group_y,
            group_prob,
        )
        ap = average_precision_score(
            group_y,
            group_prob,
        )

        axes[0].plot(
            fpr,
            tpr,
            linewidth=2.1,
            label="{} (AUC={:.3f})".format(
                group_name,
                auc,
            ),
        )
        axes[1].plot(
            recall,
            precision,
            linewidth=2.1,
            label="{} (AP={:.3f})".format(
                group_name,
                ap,
            ),
        )

    axes[0].plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.1,
    )
    axes[0].set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title="ROC curve",
    )
    axes[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision–recall curve",
    )

    for axis in axes:
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(width=1.1)
        axis.legend(
            frameon=False,
            fontsize=9,
        )

    fig.suptitle(
        "External species-aware ORI validation",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        outdir / "external_species_aware_roc_pr.png",
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(
        outdir / "external_species_aware_roc_pr.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    data_path = resolve_path(
        args.data_csv,
        project_root,
    )
    outdir = resolve_path(
        args.outdir,
        project_root,
    )
    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_to_species = parse_species_map(
        args.species_map
    )
    dataframe = prepare_dataframe(
        data_path,
        args.source_column,
        source_to_species,
        args.limit,
    )

    y_true = dataframe["label"].to_numpy(dtype=int)
    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "External dataset must contain both ORI and non-ORI labels"
        )

    checkpoint_paths = [
        resolve_path(path, project_root)
        for path in args.checkpoint
    ]

    base, gated = import_training_modules(
        project_root
    )
    device = torch.device(
        args.device
        if torch.cuda.is_available()
        else "cpu"
    )
    use_amp = (
        device.type == "cuda"
        and not args.no_fp16
    )

    ensemble_prob = np.zeros(
        len(dataframe),
        dtype=np.float64,
    )
    all_route_prob_accumulator = None
    checkpoint_metadata = []
    thresholds = []
    tokenizer = None
    tokenizer_model_name = None
    final_species_list = None

    for checkpoint_index, checkpoint_path in enumerate(
        checkpoint_paths,
        start=1,
    ):
        print(
            "[Checkpoint {}/{}] {}".format(
                checkpoint_index,
                len(checkpoint_paths),
                checkpoint_path,
            )
        )

        checkpoint = load_checkpoint(
            checkpoint_path
        )
        state_dict = extract_state_dict(
            checkpoint
        )
        model, model_args, species_list, model_name = build_exact_model(
            checkpoint,
            state_dict,
            gated,
            args.model_name_or_path,
        )
        final_species_list = species_list

        missing_model_species = sorted(
            set(source_to_species.values())
            - set(species_list)
        )
        if missing_model_species:
            raise ValueError(
                "Mapped model species are absent from checkpoint: {}. "
                "Checkpoint routes are: {}".format(
                    missing_model_species,
                    species_list,
                )
            )

        species_to_id = {
            species: index
            for index, species in enumerate(species_list)
        }
        sample_species_ids = (
            dataframe["model_species"]
            .map(species_to_id)
            .to_numpy(dtype=np.int64)
        )

        max_length = int(
            args.max_length
            if args.max_length is not None
            else checkpoint.get(
                "max_length",
                model_args.get("max_length", 320),
            )
        )

        checkpoint_threshold = float(
            checkpoint.get("best_threshold", 0.5)
        )
        thresholds.append(
            checkpoint_threshold
        )

        if (
            tokenizer is None
            or tokenizer_model_name != model_name
        ):
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True,
            )
            tokenizer_model_name = model_name

        model.to(device)
        model.eval()

        probability = predict_species_aware(
            model=model,
            tokenizer=tokenizer,
            sequences=dataframe["sequence"].tolist(),
            species_ids=sample_species_ids,
            max_length=max_length,
            batch_size=args.batch_size,
            device=device,
            use_amp=use_amp,
        )
        ensemble_prob += (
            probability / len(checkpoint_paths)
        )

        if args.save_all_route_probs:
            route_probs = predict_all_routes(
                model=model,
                tokenizer=tokenizer,
                sequences=dataframe["sequence"].tolist(),
                n_species=len(species_list),
                max_length=max_length,
                batch_size=args.batch_size,
                device=device,
                use_amp=use_amp,
            )
            if all_route_prob_accumulator is None:
                all_route_prob_accumulator = (
                    route_probs / len(checkpoint_paths)
                )
            else:
                all_route_prob_accumulator += (
                    route_probs / len(checkpoint_paths)
                )

        checkpoint_metadata.append(
            {
                "checkpoint": str(checkpoint_path),
                "model_name_or_path": model_name,
                "species_routes": species_list,
                "max_length": max_length,
                "best_threshold": checkpoint_threshold,
                "architecture": checkpoint.get(
                    "architecture",
                    {},
                ),
            }
        )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    threshold = float(
        args.threshold
        if args.threshold is not None
        else np.mean(thresholds)
    )

    predictions = dataframe.copy()
    predictions["probability"] = ensemble_prob
    predictions["prediction"] = (
        ensemble_prob >= threshold
    ).astype(int)
    predictions["correct"] = (
        predictions["prediction"]
        == predictions["label"]
    ).astype(int)

    if (
        args.save_all_route_probs
        and all_route_prob_accumulator is not None
        and final_species_list is not None
    ):
        for route_index, species in enumerate(
            final_species_list
        ):
            predictions[
                "route_prob_{}".format(species)
            ] = all_route_prob_accumulator[
                :,
                route_index,
            ]

    predictions.to_csv(
        outdir / "predictions_external_species_aware.csv",
        index=False,
    )

    overall_metrics = compute_metrics(
        y_true,
        ensemble_prob,
        threshold,
    )
    overall_metrics["evaluation_mode"] = "species_aware"
    overall_metrics["n_checkpoints"] = len(
        checkpoint_paths
    )

    with (
        outdir / "metrics_overall_species_aware.json"
    ).open("w") as handle:
        json.dump(
            overall_metrics,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    pd.DataFrame(
        [overall_metrics]
    ).to_csv(
        outdir / "metrics_overall_species_aware.csv",
        index=False,
    )

    species_metric_rows = []
    for source, group in predictions.groupby(
        args.source_column,
        sort=False,
    ):
        if group["label"].nunique() < 2:
            continue

        row = compute_metrics(
            group["label"].to_numpy(dtype=int),
            group["probability"].to_numpy(dtype=float),
            threshold,
        )
        row[args.source_column] = source
        row["model_species"] = group[
            "model_species"
        ].iloc[0]
        species_metric_rows.append(row)

    pd.DataFrame(
        species_metric_rows
    ).to_csv(
        outdir / "metrics_by_species.csv",
        index=False,
    )

    bootstrap_frames = []
    overall_bootstrap = stratified_bootstrap(
        y_true,
        ensemble_prob,
        args.bootstrap,
        args.seed,
    )
    if not overall_bootstrap.empty:
        overall_bootstrap["group"] = "Overall"
        bootstrap_frames.append(
            overall_bootstrap
        )

    ci_frames = [
        ci_summary(
            overall_bootstrap,
            "Overall",
        )
    ]

    if args.bootstrap_by_source:
        for source, group in predictions.groupby(
            args.source_column,
            sort=False,
        ):
            if group["label"].nunique() < 2:
                continue
            group_bootstrap = stratified_bootstrap(
                group["label"].to_numpy(dtype=int),
                group["probability"].to_numpy(dtype=float),
                args.bootstrap,
                args.seed,
            )
            if not group_bootstrap.empty:
                group_bootstrap["group"] = str(source)
                bootstrap_frames.append(
                    group_bootstrap
                )
                ci_frames.append(
                    ci_summary(
                        group_bootstrap,
                        str(source),
                    )
                )

    if bootstrap_frames:
        pd.concat(
            bootstrap_frames,
            ignore_index=True,
        ).to_csv(
            outdir / "bootstrap_replicates_species_aware.csv",
            index=False,
        )

    nonempty_ci = [
        frame
        for frame in ci_frames
        if not frame.empty
    ]
    if nonempty_ci:
        confidence_intervals = pd.concat(
            nonempty_ci,
            ignore_index=True,
        )
    else:
        confidence_intervals = pd.DataFrame()

    confidence_intervals.to_csv(
        outdir / "bootstrap_ci_species_aware.csv",
        index=False,
    )

    plot_roc_pr(
        predictions,
        args.source_column,
        outdir,
    )

    run_metadata = {
        "data_csv": str(data_path),
        "checkpoint_metadata": checkpoint_metadata,
        "species_identity_used_for_prediction": True,
        "source_column": args.source_column,
        "source_to_model_species": source_to_species,
        "routing_strategy": (
            "Each sample uses the species-conditioned GatedFusion route and "
            "species-specific classification head mapped from its external source."
        ),
        "threshold": threshold,
        "fp16": use_amp,
        "device": str(device),
        "save_all_route_probs": bool(
            args.save_all_route_probs
        ),
    }

    with (
        outdir / "run_metadata_species_aware.json"
    ).open("w") as handle:
        json.dump(
            run_metadata,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print("\n===== EXTERNAL SPECIES-AWARE VALIDATION =====")
    print(
        "Source-to-route mapping: {}".format(
            source_to_species
        )
    )
    for key in (
        "n",
        "n_positive",
        "n_negative",
        "roc_auc",
        "auprc",
        "mcc",
        "f1",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "threshold",
    ):
        print(
            "{:<28} {}".format(
                key,
                overall_metrics[key],
            )
        )

    print("\nPer-species metrics:")
    if species_metric_rows:
        print(
            pd.DataFrame(
                species_metric_rows
            ).to_string(index=False)
        )

    if not confidence_intervals.empty:
        print("\nBootstrap 95% confidence intervals:")
        print(
            confidence_intervals.to_string(
                index=False
            )
        )

    print(
        "\n[OK] Results written to:",
        outdir,
    )


if __name__ == "__main__":
    main()
