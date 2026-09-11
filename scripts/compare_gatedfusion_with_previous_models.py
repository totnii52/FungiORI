#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import numpy as np

PREV = Path("figures_joint_species_head_token_module_ablation/joint_species_head_token_module_cfg_summary.csv")
GATED = Path("figures_joint_species_head_gatedfusion_ablation/joint_species_head_token_module_cfg_summary.csv")
OUTDIR = Path("figures_joint_species_head_gatedfusion_ablation")
OUTDIR.mkdir(parents=True, exist_ok=True)

if not PREV.exists():
    raise FileNotFoundError(f"Cannot find previous summary: {PREV}")

if not GATED.exists():
    raise FileNotFoundError(f"Cannot find gated summary: {GATED}")

prev = pd.read_csv(PREV)
gated = pd.read_csv(GATED)

prev["model_family"] = "previous_token_module"
gated["model_family"] = "gatedfusion"

df = pd.concat([prev, gated], ignore_index=True)

metrics = [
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

for m in metrics:
    if m not in df.columns:
        df[m] = np.nan

# Baseline: current main model
base_rows = df[df["cfg"].astype(str).str.contains("joint_species_head_none", regex=False)]

if base_rows.empty:
    print("[WARNING] Cannot find joint_species_head_none baseline.")
    base = None
else:
    base = base_rows.iloc[0]

rows = []
for _, r in df.iterrows():
    row = r.to_dict()
    if base is not None:
        for m in metrics:
            row["delta_" + m.replace("mean_", "")] = r[m] - base[m]
    rows.append(row)

out = pd.DataFrame(rows)

out = out.sort_values(["mean_test_auc", "mean_test_mcc"], ascending=[False, False])

out_path = OUTDIR / "compare_gatedfusion_with_previous_models.csv"
out.to_csv(out_path, index=False)

show_cols = [
    "model_family",
    "cfg",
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

delta_cols = [
    "delta_test_auc",
    "delta_test_auprc",
    "delta_test_mcc",
    "delta_test_f1",
    "delta_test_acc",
    "delta_test_precision",
    "delta_test_recall",
    "delta_test_specificity",
]

delta_cols = [c for c in delta_cols if c in out.columns]

print("\n===== Combined ranking by AUC then MCC =====")
print(out[show_cols].to_string(index=False))

if delta_cols:
    print("\n===== Delta vs joint_species_head_none =====")
    print(out[["model_family", "cfg"] + delta_cols].to_string(index=False))

print("\n[OK] Saved:")
print(out_path)
