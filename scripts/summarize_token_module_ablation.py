#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Summarize token-module ablation results.

Input:
  outputs_token_module_ablation/**/final_metrics.json

Output:
  figures_token_module_ablation/token_module_all_runs.csv
  figures_token_module_ablation/token_module_cfg_summary.csv
  figures_token_module_ablation/token_module_species_summary.csv
  figures_token_module_ablation/best_per_species_by_auc.csv
  figures_token_module_ablation/best_per_species_by_mcc.csv
"""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


METRICS = [
    "test_auc",
    "test_auprc",
    "test_mcc",
    "test_f1",
    "test_acc",
    "test_precision",
    "test_recall",
    "test_specificity",
]


VAL_METRICS = [
    "val_auc",
    "val_auprc",
    "val_mcc",
    "val_f1",
    "val_acc",
    "val_precision",
    "val_recall",
    "val_specificity",
]


def safe_get(d, *keys, default=np.nan):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        if k not in cur:
            return default
        cur = cur[k]
    return cur


def infer_from_path(path: Path):
    """
    Expected:
    outputs_token_module_ablation/cfg/near_only/species/L1000/seed_42/final_metrics.json
    """
    parts = path.parts

    info = {
        "cfg": None,
        "neg_strategy": None,
        "species": None,
        "length": None,
        "seed": None,
    }

    try:
        idx = parts.index("outputs_token_module_ablation")
        info["cfg"] = parts[idx + 1]
        info["neg_strategy"] = parts[idx + 2]
        info["species"] = parts[idx + 3]

        length_part = parts[idx + 4]
        if str(length_part).startswith("L"):
            info["length"] = int(str(length_part).replace("L", ""))

        seed_part = parts[idx + 5]
        if str(seed_part).startswith("seed_"):
            info["seed"] = int(str(seed_part).replace("seed_", ""))
        elif str(seed_part).startswith("seed"):
            info["seed"] = int(str(seed_part).replace("seed", ""))

    except Exception:
        pass

    return info


def load_one_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    path_info = infer_from_path(path)
    out_dir = path.parent

    cfg = obj.get("cfg", path_info["cfg"])
    species = obj.get("species", path_info["species"])
    length = obj.get("length", path_info["length"])
    seed = obj.get("seed", path_info["seed"])

    row = {
        "cfg": cfg,
        "species": species,
        "length": length,
        "seed": seed,
        "path": str(out_dir),

        "token_module": obj.get("token_module", cfg),
        "pooling": obj.get("pooling", None),
        "head_type": obj.get("head_type", None),
        "use_lora": obj.get("use_lora", False),
        "best_epoch": obj.get("best_epoch", None),
        "best_threshold": obj.get("best_threshold", None),
        "neg_strategy": obj.get("neg_strategy", path_info["neg_strategy"]),
        "data_dir": obj.get("data_dir", None),
    }

    # validation metrics
    row["val_auc"] = safe_get(obj, "val", "auc")
    row["val_auprc"] = safe_get(obj, "val", "auprc")
    row["val_mcc"] = safe_get(obj, "val", "mcc")
    row["val_f1"] = safe_get(obj, "val", "f1")
    row["val_acc"] = safe_get(obj, "val", "acc")
    row["val_precision"] = safe_get(obj, "val", "precision")
    row["val_recall"] = safe_get(obj, "val", "recall")
    row["val_specificity"] = safe_get(obj, "val", "specificity")

    # test metrics
    row["test_auc"] = safe_get(obj, "test", "auc")
    row["test_auprc"] = safe_get(obj, "test", "auprc")
    row["test_mcc"] = safe_get(obj, "test", "mcc")
    row["test_f1"] = safe_get(obj, "test", "f1")
    row["test_acc"] = safe_get(obj, "test", "acc")
    row["test_precision"] = safe_get(obj, "test", "precision")
    row["test_recall"] = safe_get(obj, "test", "recall")
    row["test_specificity"] = safe_get(obj, "test", "specificity")

    return row


def load_one_flat_csv(path: Path):
    df = pd.read_csv(path)
    if df.empty:
        return None

    row = df.iloc[0].to_dict()

    if "path" not in row or pd.isna(row.get("path")):
        row["path"] = str(path.parent)

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out_root",
        default="outputs_token_module_ablation",
        help="Root directory containing token-module ablation outputs.",
    )
    parser.add_argument(
        "--fig_dir",
        default="figures_token_module_ablation",
        help="Directory to save summary CSV files.",
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== TOKEN MODULE ABLATION SUMMARY ==========")
    print(f"[INFO] out_root: {out_root}")
    print(f"[INFO] fig_dir : {fig_dir}")

    json_files = sorted(out_root.glob("*/**/final_metrics.json"))
    flat_files = sorted(out_root.glob("*/**/final_metrics_flat.csv"))

    print(f"[INFO] Found final_metrics.json     : {len(json_files)}")
    print(f"[INFO] Found final_metrics_flat.csv : {len(flat_files)}")

    rows = []

    if len(json_files) > 0:
        for f in json_files:
            try:
                rows.append(load_one_json(f))
            except Exception as e:
                print(f"[WARNING] Failed to read JSON: {f}")
                print(f"          {e}")

    elif len(flat_files) > 0:
        print("[INFO] No final_metrics.json found. Falling back to final_metrics_flat.csv.")
        for f in flat_files:
            try:
                row = load_one_flat_csv(f)
                if row is not None:
                    rows.append(row)
            except Exception as e:
                print(f"[WARNING] Failed to read flat CSV: {f}")
                print(f"          {e}")

    else:
        raise FileNotFoundError(
            f"No final_metrics.json or final_metrics_flat.csv found under {out_root}"
        )

    if len(rows) == 0:
        raise RuntimeError("No valid result rows loaded.")

    df = pd.DataFrame(rows)

    # Ensure important columns exist
    base_cols = [
        "cfg",
        "species",
        "length",
        "seed",
        "path",
        "token_module",
        "pooling",
        "head_type",
        "use_lora",
        "best_epoch",
        "best_threshold",
    ]

    for c in base_cols + VAL_METRICS + METRICS:
        if c not in df.columns:
            df[c] = np.nan

    # Numeric conversion
    for c in ["length", "seed", "best_epoch", "best_threshold"] + VAL_METRICS + METRICS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Gap metrics
    df["val_test_auc_gap"] = df["val_auc"] - df["test_auc"]
    df["abs_val_test_auc_gap"] = (df["val_auc"] - df["test_auc"]).abs()

    # Sort rows
    sort_cols = [c for c in ["species", "cfg", "seed"] if c in df.columns]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    all_runs_path = fig_dir / "token_module_all_runs.csv"
    df.to_csv(all_runs_path, index=False)

    # Config-level summary
    cfg_summary = (
        df.groupby("cfg", dropna=False)
        .agg(
            n_species=("species", "nunique"),
            n_runs=("cfg", "size"),

            mean_test_auc=("test_auc", "mean"),
            std_test_auc=("test_auc", "std"),

            mean_test_auprc=("test_auprc", "mean"),
            std_test_auprc=("test_auprc", "std"),

            mean_test_mcc=("test_mcc", "mean"),
            std_test_mcc=("test_mcc", "std"),

            mean_test_f1=("test_f1", "mean"),
            mean_test_acc=("test_acc", "mean"),
            mean_test_precision=("test_precision", "mean"),
            mean_test_recall=("test_recall", "mean"),
            mean_test_specificity=("test_specificity", "mean"),

            mean_val_auc=("val_auc", "mean"),
            mean_val_test_auc_gap=("val_test_auc_gap", "mean"),
            mean_abs_val_test_auc_gap=("abs_val_test_auc_gap", "mean"),
        )
        .reset_index()
        .sort_values("mean_test_auc", ascending=False)
    )

    cfg_summary_path = fig_dir / "token_module_cfg_summary.csv"
    cfg_summary.to_csv(cfg_summary_path, index=False)

    # Species × model summary
    species_summary = (
        df.groupby(["species", "cfg"], dropna=False)
        .agg(
            n_runs=("cfg", "size"),

            test_auc=("test_auc", "mean"),
            test_auprc=("test_auprc", "mean"),
            test_mcc=("test_mcc", "mean"),
            test_f1=("test_f1", "mean"),
            test_acc=("test_acc", "mean"),
            test_precision=("test_precision", "mean"),
            test_recall=("test_recall", "mean"),
            test_specificity=("test_specificity", "mean"),

            val_auc=("val_auc", "mean"),
            val_test_auc_gap=("val_test_auc_gap", "mean"),
            abs_val_test_auc_gap=("abs_val_test_auc_gap", "mean"),
        )
        .reset_index()
        .sort_values(["species", "test_auc"], ascending=[True, False])
    )

    species_summary_path = fig_dir / "token_module_species_summary.csv"
    species_summary.to_csv(species_summary_path, index=False)

    # Best per species
    best_auc = (
        species_summary.sort_values(["species", "test_auc"], ascending=[True, False])
        .groupby("species", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    best_mcc = (
        species_summary.sort_values(["species", "test_mcc"], ascending=[True, False])
        .groupby("species", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    best_auc_path = fig_dir / "best_per_species_by_auc.csv"
    best_mcc_path = fig_dir / "best_per_species_by_mcc.csv"

    best_auc.to_csv(best_auc_path, index=False)
    best_mcc.to_csv(best_mcc_path, index=False)

    # Print reports
    print("\n===== OVERALL MODEL RANKING BY MEAN TEST AUC =====")
    print(
        cfg_summary[
            [
                "cfg",
                "n_species",
                "n_runs",
                "mean_test_auc",
                "mean_test_auprc",
                "mean_test_mcc",
                "mean_test_f1",
                "mean_test_acc",
                "mean_test_precision",
                "mean_test_recall",
                "mean_test_specificity",
                "mean_abs_val_test_auc_gap",
            ]
        ].to_string(index=False)
    )

    print("\n===== BEST MODEL PER SPECIES BY TEST AUC =====")
    print(
        best_auc[
            [
                "species",
                "cfg",
                "test_auc",
                "test_auprc",
                "test_mcc",
                "test_f1",
                "test_acc",
                "test_precision",
                "test_recall",
                "test_specificity",
            ]
        ].to_string(index=False)
    )

    print("\n===== BEST MODEL PER SPECIES BY TEST MCC =====")
    print(
        best_mcc[
            [
                "species",
                "cfg",
                "test_auc",
                "test_auprc",
                "test_mcc",
                "test_f1",
                "test_acc",
                "test_precision",
                "test_recall",
                "test_specificity",
            ]
        ].to_string(index=False)
    )

    # Metric check
    missing_metrics = [
        m for m in METRICS
        if m not in df.columns or df[m].isna().all()
    ]

    print("\n===== METRIC CHECK =====")
    print(f"Rows loaded: {len(df)}")
    print(f"Configs: {sorted(df['cfg'].dropna().unique().tolist())}")
    print(f"Species: {sorted(df['species'].dropna().unique().tolist())}")
    print(f"Missing/all-NaN metrics: {missing_metrics}")
    print("\nNaN count per metric:")
    print(df[METRICS].isna().sum().to_string())

    print("\n[OK] Summary files saved:")
    print(f"  {all_runs_path}")
    print(f"  {cfg_summary_path}")
    print(f"  {species_summary_path}")
    print(f"  {best_auc_path}")
    print(f"  {best_mcc_path}")

    if missing_metrics:
        print("\n[WARNING] Some metrics are missing or all-NaN. Check final_metrics.json files.")
    else:
        print("\n[OK] All 8 test metrics are available for visualization.")


if __name__ == "__main__":
    main()
