#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd

GATED = Path("figures_joint_species_head_gatedfusion_ablation/joint_species_head_token_module_species_summary.csv")
PREV = Path("figures_joint_species_head_token_module_ablation/joint_species_head_token_module_species_summary.csv")

OUTDIR = Path("figures_joint_species_head_gatedfusion_ablation")
OUTDIR.mkdir(parents=True, exist_ok=True)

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

if not GATED.exists():
    raise FileNotFoundError(f"Cannot find GatedFusion species summary: {GATED}")

if not PREV.exists():
    raise FileNotFoundError(f"Cannot find previous token-module species summary: {PREV}")

gated = pd.read_csv(GATED)
prev = pd.read_csv(PREV)

gated = gated[gated["cfg"].astype(str).str.contains("gatedfusion", case=False, regex=False)].copy()

baseline = prev[prev["cfg"] == "joint_species_head_none"].copy()

if baseline.empty:
    raise ValueError("Cannot find baseline cfg: joint_species_head_none")

baseline = baseline[["species"] + METRICS].copy()
baseline = baseline.rename(columns={m: f"baseline_{m}" for m in METRICS})

merged = gated.merge(baseline, on="species", how="left")

for m in METRICS:
    merged[f"delta_{m}"] = merged[m] - merged[f"baseline_{m}"]

# Save full table
full_path = OUTDIR / "gatedfusion_per_species_delta_vs_none.csv"
merged.to_csv(full_path, index=False)

# Best GatedFusion per species by different metrics
best_auc = (
    merged.sort_values(["species", "test_auc"], ascending=[True, False])
          .groupby("species")
          .head(1)
          .reset_index(drop=True)
)

best_mcc = (
    merged.sort_values(["species", "test_mcc"], ascending=[True, False])
          .groupby("species")
          .head(1)
          .reset_index(drop=True)
)

best_f1 = (
    merged.sort_values(["species", "test_f1"], ascending=[True, False])
          .groupby("species")
          .head(1)
          .reset_index(drop=True)
)

best_auc.to_csv(OUTDIR / "best_gatedfusion_per_species_by_auc.csv", index=False)
best_mcc.to_csv(OUTDIR / "best_gatedfusion_per_species_by_mcc.csv", index=False)
best_f1.to_csv(OUTDIR / "best_gatedfusion_per_species_by_f1.csv", index=False)

show_cols = [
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
    "delta_test_auc",
    "delta_test_auprc",
    "delta_test_mcc",
    "delta_test_f1",
    "delta_test_acc",
    "delta_test_precision",
    "delta_test_recall",
    "delta_test_specificity",
]

print("\n===== Full GatedFusion per-species table with delta vs none =====")
print(
    merged[show_cols]
    .sort_values(["species", "test_auc"], ascending=[True, False])
    .to_string(index=False)
)

print("\n===== Best GatedFusion per species by AUC =====")
print(best_auc[show_cols].to_string(index=False))

print("\n===== Best GatedFusion per species by MCC =====")
print(best_mcc[show_cols].to_string(index=False))

print("\n===== Best GatedFusion per species by F1 =====")
print(best_f1[show_cols].to_string(index=False))

print("\n[OK] Saved:")
print(full_path)
print(OUTDIR / "best_gatedfusion_per_species_by_auc.csv")
print(OUTDIR / "best_gatedfusion_per_species_by_mcc.csv")
print(OUTDIR / "best_gatedfusion_per_species_by_f1.csv")
