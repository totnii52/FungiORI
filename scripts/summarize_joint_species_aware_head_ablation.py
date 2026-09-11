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

    species_rows = []

    test_by_species = obj.get("test_by_species", {})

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
    parser.add_argument("--out_root", default="outputs_joint_species_aware_head_ablation")
    parser.add_argument("--fig_dir", default="figures_joint_species_aware_head_ablation")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(out_root.glob("*/**/final_metrics.json"))

    print("\n========== JOINT SPECIES-AWARE SUMMARY ==========")
    print(f"[INFO] out_root: {out_root}")
    print(f"[INFO] found final_metrics.json: {len(files)}")

    if len(files) == 0:
        raise FileNotFoundError(f"No final_metrics.json found under {out_root}")

    overall_rows = []
    species_rows = []

    for f in files:
        overall, species_part = load_one(f)
        overall_rows.append(overall)
        species_rows.extend(species_part)

    overall_df = pd.DataFrame(overall_rows)
    species_df = pd.DataFrame(species_rows)

    for df in [overall_df, species_df]:
        for m in METRICS:
            if m not in df.columns:
                df[m] = np.nan
            df[m] = pd.to_numeric(df[m], errors="coerce")

    overall_df["val_test_auc_gap"] = overall_df["val_auc"] - overall_df["test_auc"]

    overall_path = fig_dir / "joint_overall_summary.csv"
    species_path = fig_dir / "joint_all_species_runs.csv"

    overall_df.to_csv(overall_path, index=False)
    species_df.to_csv(species_path, index=False)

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
        )
        .reset_index()
        .sort_values("mean_test_auc", ascending=False)
    )

    cfg_summary_path = fig_dir / "joint_cfg_summary.csv"
    cfg_summary.to_csv(cfg_summary_path, index=False)

    species_summary = (
        species_df.groupby(["species", "cfg"], dropna=False)[METRICS]
        .mean()
        .reset_index()
        .sort_values(["species", "test_auc"], ascending=[True, False])
    )

    species_summary_path = fig_dir / "joint_species_summary.csv"
    species_summary.to_csv(species_summary_path, index=False)

    print("\n===== JOINT CFG SUMMARY =====")
    print(cfg_summary.to_string(index=False))

    print("\n===== JOINT SPECIES SUMMARY =====")
    print(species_summary.to_string(index=False))

    print("\n[OK] Saved:")
    print(overall_path)
    print(species_path)
    print(cfg_summary_path)
    print(species_summary_path)

    missing = [m for m in METRICS if m not in species_df.columns or species_df[m].isna().all()]
    print("\nMetric check:", missing)
    if not missing:
        print("[OK] All 8 metrics available for species-level visualization.")


if __name__ == "__main__":
    main()
