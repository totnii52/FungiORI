#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Species-specific threshold calibration.

This script does NOT retrain the model.

It uses:
  predictions_val.csv
  predictions_test.csv

For each species:
  1. Search the best threshold on validation set.
  2. Apply that threshold to test set.
  3. Recompute 8 metrics.

Default target model:
  outputs_joint_species_head_token_module_ablation/joint_species_head_none/seed_42

Main outputs:
  figures_threshold_calibration/<cfg>/species_thresholds_by_val_mcc.csv
  figures_threshold_calibration/<cfg>/test_metrics_species_specific_threshold.csv
  figures_threshold_calibration/<cfg>/overall_comparison.csv
  figures_threshold_calibration/<cfg>/predictions_test_species_threshold.csv
"""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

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


METRICS = [
    "auc",
    "auprc",
    "mcc",
    "f1",
    "acc",
    "precision",
    "recall",
    "specificity",
]


def compute_metrics(y_true, y_prob, threshold):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    out = {}

    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["auc"] = np.nan

    try:
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["auprc"] = np.nan

    out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["acc"] = float(accuracy_score(y_true, y_pred))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["specificity"] = float(tn / (tn + fp + 1e-8))
    except Exception:
        out["specificity"] = np.nan

    return out


def threshold_score(metrics, optimize_metric):
    if optimize_metric == "mcc":
        return metrics["mcc"]
    if optimize_metric == "f1":
        return metrics["f1"]
    if optimize_metric == "acc":
        return metrics["acc"]
    if optimize_metric == "balanced_acc":
        return 0.5 * (metrics["recall"] + metrics["specificity"])
    if optimize_metric == "youden":
        return metrics["recall"] + metrics["specificity"] - 1.0

    raise ValueError(f"Unsupported optimize_metric: {optimize_metric}")


def find_best_threshold(y_true, y_prob, optimize_metric="mcc", min_threshold=0.05, max_threshold=0.95, n_steps=181):
    thresholds = np.linspace(min_threshold, max_threshold, n_steps)

    best_threshold = 0.5
    best_score = -1e18
    best_metrics = None

    for t in thresholds:
        m = compute_metrics(y_true, y_prob, threshold=t)
        s = threshold_score(m, optimize_metric)

        if np.isnan(s):
            continue

        if s > best_score:
            best_score = s
            best_threshold = float(t)
            best_metrics = m

    if best_metrics is None:
        best_threshold = 0.5
        best_metrics = compute_metrics(y_true, y_prob, threshold=best_threshold)
        best_score = threshold_score(best_metrics, optimize_metric)

    return best_threshold, best_score, best_metrics


def load_json(path):
    if not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_cfg_from_run_dir(run_dir):
    run_dir = Path(run_dir)
    final_json = run_dir / "final_metrics.json"

    if final_json.exists():
        obj = load_json(final_json)
        if "cfg" in obj:
            return str(obj["cfg"])

    return run_dir.parent.name


def check_prediction_df(df, name):
    required = ["species", "y_true", "y_prob"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")

    df = df.copy()
    df["species"] = df["species"].astype(str)
    df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce").astype(int)
    df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce")

    df = df.dropna(subset=["y_prob"]).reset_index(drop=True)

    return df


def metrics_to_prefixed_row(metrics, prefix):
    row = {}
    for k, v in metrics.items():
        row[f"{prefix}_{k}"] = v
    return row


def apply_species_thresholds(test_df, thresholds_df):
    th_map = dict(zip(thresholds_df["species"], thresholds_df["species_threshold"]))

    out = test_df.copy()
    out["species_threshold"] = out["species"].map(th_map)

    if out["species_threshold"].isna().any():
        missing_species = sorted(out.loc[out["species_threshold"].isna(), "species"].unique())
        raise ValueError(f"Missing threshold for species: {missing_species}")

    out["y_pred_species_threshold"] = (
        out["y_prob"].values >= out["species_threshold"].values
    ).astype(int)

    return out


def evaluate_with_precomputed_pred(df, pred_col):
    y_true = np.asarray(df["y_true"]).astype(int)
    y_prob = np.asarray(df["y_prob"]).astype(float)
    y_pred = np.asarray(df[pred_col]).astype(int)

    out = {}

    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["auc"] = np.nan

    try:
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["auprc"] = np.nan

    out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["acc"] = float(accuracy_score(y_true, y_pred))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["specificity"] = float(tn / (tn + fp + 1e-8))
    except Exception:
        out["specificity"] = np.nan

    return out


def evaluate_by_species_with_precomputed_pred(df, pred_col):
    rows = []

    for sp, sub in df.groupby("species"):
        m = evaluate_with_precomputed_pred(sub, pred_col=pred_col)
        row = {"species": sp, "n_test": len(sub)}
        row.update(m)
        rows.append(row)

    return pd.DataFrame(rows).sort_values("species")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run_dir",
        default="outputs_joint_species_head_token_module_ablation/joint_species_head_none/seed_42",
        help="Directory containing predictions_val.csv, predictions_test.csv and final_metrics.json.",
    )

    parser.add_argument(
        "--out_root",
        default="figures_threshold_calibration",
        help="Output root directory.",
    )

    parser.add_argument(
        "--optimize_metric",
        default="mcc",
        choices=["mcc", "f1", "acc", "balanced_acc", "youden"],
        help="Metric used to choose best threshold on validation set.",
    )

    parser.add_argument("--min_threshold", type=float, default=0.05)
    parser.add_argument("--max_threshold", type=float, default=0.95)
    parser.add_argument("--n_steps", type=int, default=181)

    args = parser.parse_args()

    run_dir = Path(args.run_dir)

    val_path = run_dir / "predictions_val.csv"
    test_path = run_dir / "predictions_test.csv"
    json_path = run_dir / "final_metrics.json"

    if not val_path.exists():
        raise FileNotFoundError(f"Cannot find: {val_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Cannot find: {test_path}")

    cfg = infer_cfg_from_run_dir(run_dir)

    out_dir = Path(args.out_root) / cfg / f"select_by_val_{args.optimize_metric}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== SPECIES-SPECIFIC THRESHOLD CALIBRATION ==========")
    print(f"[INFO] run_dir         : {run_dir}")
    print(f"[INFO] cfg             : {cfg}")
    print(f"[INFO] optimize_metric : {args.optimize_metric}")
    print(f"[INFO] val_path        : {val_path}")
    print(f"[INFO] test_path       : {test_path}")
    print(f"[INFO] out_dir         : {out_dir}")

    val_df = check_prediction_df(pd.read_csv(val_path), "predictions_val.csv")
    test_df = check_prediction_df(pd.read_csv(test_path), "predictions_test.csv")

    final_obj = load_json(json_path)

    original_threshold = final_obj.get("best_threshold", None)
    try:
        original_threshold = float(original_threshold)
    except Exception:
        original_threshold = 0.5

    # 1. Original global threshold from training
    original_test_metrics = compute_metrics(
        test_df["y_true"].values,
        test_df["y_prob"].values,
        threshold=original_threshold,
    )

    original_val_metrics = compute_metrics(
        val_df["y_true"].values,
        val_df["y_prob"].values,
        threshold=original_threshold,
    )

    # 2. Recalibrated global threshold selected on all validation samples
    global_threshold, global_score, global_val_metrics = find_best_threshold(
        val_df["y_true"].values,
        val_df["y_prob"].values,
        optimize_metric=args.optimize_metric,
        min_threshold=args.min_threshold,
        max_threshold=args.max_threshold,
        n_steps=args.n_steps,
    )

    global_test_metrics = compute_metrics(
        test_df["y_true"].values,
        test_df["y_prob"].values,
        threshold=global_threshold,
    )

    # 3. Species-specific threshold selected on validation samples per species
    threshold_rows = []

    for sp, sub in val_df.groupby("species"):
        # If validation set has too few samples, fallback to global threshold
        if len(sub) < 3 or sub["y_true"].nunique() < 2:
            sp_threshold = global_threshold
            sp_score = np.nan
            sp_val_metrics = compute_metrics(
                sub["y_true"].values,
                sub["y_prob"].values,
                threshold=sp_threshold,
            )
            fallback = True
        else:
            sp_threshold, sp_score, sp_val_metrics = find_best_threshold(
                sub["y_true"].values,
                sub["y_prob"].values,
                optimize_metric=args.optimize_metric,
                min_threshold=args.min_threshold,
                max_threshold=args.max_threshold,
                n_steps=args.n_steps,
            )
            fallback = False

        row = {
            "cfg": cfg,
            "species": sp,
            "n_val": len(sub),
            "selection_metric": args.optimize_metric,
            "species_threshold": sp_threshold,
            "selection_score": sp_score,
            "fallback_to_global_threshold": fallback,
        }
        row.update(metrics_to_prefixed_row(sp_val_metrics, "val"))
        threshold_rows.append(row)

    thresholds_df = pd.DataFrame(threshold_rows).sort_values("species")

    # Apply species-specific thresholds to test
    test_calibrated = apply_species_thresholds(test_df, thresholds_df)

    species_test_metrics = evaluate_by_species_with_precomputed_pred(
        test_calibrated,
        pred_col="y_pred_species_threshold",
    )

    species_test_metrics.insert(0, "cfg", cfg)
    species_test_metrics.insert(1, "selection_metric", args.optimize_metric)

    # Overall species-threshold metrics
    species_threshold_test_metrics = evaluate_with_precomputed_pred(
        test_calibrated,
        pred_col="y_pred_species_threshold",
    )

    # For validation under species-specific thresholds
    val_calibrated = apply_species_thresholds(val_df, thresholds_df)

    val_calibrated["y_pred_species_threshold"] = (
        val_calibrated["y_prob"].values >= val_calibrated["species_threshold"].values
    ).astype(int)

    species_threshold_val_metrics = evaluate_with_precomputed_pred(
        val_calibrated,
        pred_col="y_pred_species_threshold",
    )

    # Output comparison
    comparison_rows = []

    comparison_rows.append({
        "cfg": cfg,
        "strategy": "original_global_threshold_from_training",
        "threshold_type": "global",
        "threshold": original_threshold,
        **metrics_to_prefixed_row(original_val_metrics, "val"),
        **metrics_to_prefixed_row(original_test_metrics, "test"),
        "val_test_auc_gap": original_val_metrics["auc"] - original_test_metrics["auc"],
    })

    comparison_rows.append({
        "cfg": cfg,
        "strategy": f"global_threshold_selected_by_val_{args.optimize_metric}",
        "threshold_type": "global",
        "threshold": global_threshold,
        **metrics_to_prefixed_row(global_val_metrics, "val"),
        **metrics_to_prefixed_row(global_test_metrics, "test"),
        "val_test_auc_gap": global_val_metrics["auc"] - global_test_metrics["auc"],
    })

    comparison_rows.append({
        "cfg": cfg,
        "strategy": f"species_specific_threshold_selected_by_val_{args.optimize_metric}",
        "threshold_type": "species_specific",
        "threshold": np.nan,
        **metrics_to_prefixed_row(species_threshold_val_metrics, "val"),
        **metrics_to_prefixed_row(species_threshold_test_metrics, "test"),
        "val_test_auc_gap": species_threshold_val_metrics["auc"] - species_threshold_test_metrics["auc"],
    })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df["abs_val_test_auc_gap"] = comparison_df["val_test_auc_gap"].abs()

    # Save files
    thresholds_path = out_dir / f"species_thresholds_by_val_{args.optimize_metric}.csv"
    species_test_path = out_dir / f"test_metrics_by_species_species_threshold_by_val_{args.optimize_metric}.csv"
    comparison_path = out_dir / f"overall_comparison_by_val_{args.optimize_metric}.csv"
    pred_test_path = out_dir / f"predictions_test_species_threshold_by_val_{args.optimize_metric}.csv"
    pred_val_path = out_dir / f"predictions_val_species_threshold_by_val_{args.optimize_metric}.csv"

    thresholds_df.to_csv(thresholds_path, index=False)
    species_test_metrics.to_csv(species_test_path, index=False)
    comparison_df.to_csv(comparison_path, index=False)
    test_calibrated.to_csv(pred_test_path, index=False)
    val_calibrated.to_csv(pred_val_path, index=False)

    print("\n===== Species-specific thresholds selected on validation =====")
    show_threshold_cols = [
        "species",
        "n_val",
        "species_threshold",
        "selection_score",
        "val_auc",
        "val_mcc",
        "val_f1",
        "val_precision",
        "val_recall",
        "val_specificity",
        "fallback_to_global_threshold",
    ]
    print(thresholds_df[show_threshold_cols].to_string(index=False))

    print("\n===== Test metrics by species after species-specific threshold calibration =====")
    print(species_test_metrics.to_string(index=False))

    print("\n===== Overall comparison =====")
    show_comp_cols = [
        "strategy",
        "threshold_type",
        "threshold",
        "test_auc",
        "test_auprc",
        "test_mcc",
        "test_f1",
        "test_acc",
        "test_precision",
        "test_recall",
        "test_specificity",
        "val_test_auc_gap",
        "abs_val_test_auc_gap",
    ]
    print(comparison_df[show_comp_cols].to_string(index=False))

    print("\n[OK] Saved:")
    print(f"  {thresholds_path}")
    print(f"  {species_test_path}")
    print(f"  {comparison_path}")
    print(f"  {pred_test_path}")
    print(f"  {pred_val_path}")


if __name__ == "__main__":
    main()
