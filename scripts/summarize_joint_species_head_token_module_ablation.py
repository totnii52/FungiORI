#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

RAW_KEYS = {
    "test_auc": "auc",
    "test_auprc": "auprc",
    "test_mcc": "mcc",
    "test_f1": "f1",
    "test_acc": "acc",
    "test_precision": "precision",
    "test_recall": "recall",
    "test_specificity": "specificity",
}


def safe_get(d, *keys, default=np.nan):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_one(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    out_dir = path.parent

    overall = {
        "cfg": obj.get("cfg"),
        "seed": obj.get("seed"),
        "path": str(out_dir),
        "token_module": obj.get("token_module"),
        "pooling": obj.get("pooling"),
        "head_type": obj.get("head_type"),
        "use_lora": obj.get("use_lora", False),
        "best_epoch": obj.get("best_epoch"),
        "best_threshold": obj.get("best_threshold"),
    }

    for out_key, raw_key in RAW_KEYS.items():
        overall[out_key] = safe_get(obj, "test", raw_key)
        overall[out_key.replace("test_", "val_")] = safe_get(obj, "val", raw_key)

    test_by_species = obj.get("test_by_species", {})
    species_rows = []

    for sp, mobj in test_by_species.items():
        row = {
            "cfg": obj.get("cfg"),
            "species": sp,
            "seed": obj.get("seed"),
            "path": str(out_dir),
            "token_module": obj.get("token_module"),
            "pooling": obj.get("pooling"),
            "head_type": obj.get("head_type"),
            "use_lora": obj.get("use_lora", False),
            "best_epoch": obj.get("best_epoch"),
            "best_threshold": obj.get("best_threshold"),
        }

        for out_key, raw_key in RAW_KEYS.items():
            row[out_key] = mobj.get(raw_key, np.nan)

        species_rows.append(row)

    return overall, species_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out_root",
        default="outputs_joint_species_head_token_module_ablation"
    )
    parser.add_argument(
        "--fig_dir",
        default="figures_joint_species_head_token_module_ablation"
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(out_root.glob("*/**/final_metrics.json"))

    print("\n========== JOINT SPECIES-HEAD TOKEN-MODULE SUMMARY ==========")
    print(f"[INFO] out_root: {out_root}")
    print(f"[INFO] fig_dir : {fig_dir}")
    print(f"[INFO] found final_metrics.json: {len(files)}")

    if len(files) == 0:
        raise FileNotFoundError(f"No final_metrics.json found under {out_root}")

    overall_rows = []
    species_rows = []

    for f in files:
        try:
            overall, sp_rows = load_one(f)
            overall_rows.append(overall)
            species_rows.extend(sp_rows)
        except Exception as e:
            print(f"[WARNING] Failed to read {f}: {e}")

    overall_df = pd.DataFrame(overall_rows)
    species_df = pd.DataFrame(species_rows)

    for df in [overall_df, species_df]:
        for m in METRICS:
            if m not in df.columns:
                df[m] = np.nan
            df[m] = pd.to_numeric(df[m], errors="coerce")

    for c in ["val_auc", "test_auc"]:
        if c not in overall_df.columns:
            overall_df[c] = np.nan

    overall_df["val_test_auc_gap"] = overall_df["val_auc"] - overall_df["test_auc"]
    overall_df["abs_val_test_auc_gap"] = overall_df["val_test_auc_gap"].abs()

    # Save raw overall and species-level tables
    overall_path = fig_dir / "joint_species_head_token_module_overall_summary.csv"
    species_path = fig_dir / "joint_species_head_token_module_all_species_runs.csv"

    overall_df.to_csv(overall_path, index=False)
    species_df.to_csv(species_path, index=False)

    # Config-level summary
    cfg_summary = (
        overall_df.groupby("cfg", dropna=False)
        .agg(
            n_runs=("cfg", "size"),
            mean_test_auc=("test_auc", "mean"),
            mean_test_auprc=("test_auprc", "mean"),
            mean_test_mcc=("test_mcc", "mean"),
            mean_test_f1=("test_f1", "mean"),
            mean_test_acc=("test_acc", "mean"),
            mean_test_precision=("test_precision", "mean"),
            mean_test_recall=("test_recall", "mean"),
            mean_test_specificity=("test_specificity", "mean"),
            mean_val_test_auc_gap=("val_test_auc_gap", "mean"),
            mean_abs_val_test_auc_gap=("abs_val_test_auc_gap", "mean"),
        )
        .reset_index()
        .sort_values("mean_test_auc", ascending=False)
    )

    cfg_summary_path = fig_dir / "joint_species_head_token_module_cfg_summary.csv"
    cfg_summary.to_csv(cfg_summary_path, index=False)

    # Species × config table
    species_summary = (
        species_df.groupby(["species", "cfg"], dropna=False)[METRICS]
        .mean()
        .reset_index()
        .sort_values(["species", "test_auc"], ascending=[True, False])
    )

    species_summary_path = fig_dir / "joint_species_head_token_module_species_summary.csv"
    species_summary.to_csv(species_summary_path, index=False)

    # Best per species
    best_auc = (
        species_summary.sort_values(["species", "test_auc"], ascending=[True, False])
        .groupby("species")
        .head(1)
        .reset_index(drop=True)
    )

    best_mcc = (
        species_summary.sort_values(["species", "test_mcc"], ascending=[True, False])
        .groupby("species")
        .head(1)
        .reset_index(drop=True)
    )

    best_auc_path = fig_dir / "best_per_species_by_auc.csv"
    best_mcc_path = fig_dir / "best_per_species_by_mcc.csv"

    best_auc.to_csv(best_auc_path, index=False)
    best_mcc.to_csv(best_mcc_path, index=False)

    print("\n===== OVERALL CFG SUMMARY =====")
    print(cfg_summary.to_string(index=False))

    print("\n===== BEST PER SPECIES BY AUC =====")
    print(best_auc.to_string(index=False))

    print("\n===== BEST PER SPECIES BY MCC =====")
    print(best_mcc.to_string(index=False))

    print("\n===== METRIC CHECK =====")
    print(f"Overall rows: {len(overall_df)}")
    print(f"Species rows: {len(species_df)}")
    print("Configs:", sorted(overall_df["cfg"].dropna().unique().tolist()))

    missing = [m for m in METRICS if m not in species_df.columns or species_df[m].isna().all()]
    print("Missing/all-NaN metrics:", missing)

    print("\nNaN count per metric in species-level table:")
    print(species_df[METRICS].isna().sum().to_string())

    print("\n[OK] Saved:")
    print(f"  {overall_path}")
    print(f"  {species_path}")
    print(f"  {cfg_summary_path}")
    print(f"  {species_summary_path}")
    print(f"  {best_auc_path}")
    print(f"  {best_mcc_path}")

    if not missing:
        print("\n[OK] All 8 metrics are available for visualization.")


if __name__ == "__main__":
    main()
