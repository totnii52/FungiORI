#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Nature/Cell-style visualization for pooling ablation.

Input:
    figures_model2_pooling_ablation/model2_pooling_all_runs.csv

Output:
    figures_model1_pooling_metric_portrait/
        fullft_only/
            pooling_metric_portrait_OVERALL.png/pdf/svg
            pooling_metric_portrait_GR00070001.png/pdf/svg
            ...
        all_configs/
            pooling_metric_portrait_OVERALL.png/pdf/svg
            pooling_metric_portrait_GR00070001.png/pdf/svg
            ...

Main idea:
    Row    = pooling configuration
    Column = performance metric
    Color  = metric value
    Border = best pooling for each metric
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap


# ============================================================
# 1. Path settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = PROJECT_ROOT / "results" / "figure_source_tables" / "pooling_upstream" / "model2_pooling_all_runs.csv"

OUT_ROOT = PROJECT_ROOT / "figures" / "reproduced" / "pooling_ablation"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Plot mode
# ============================================================
# "fullft_only": only compare full fine-tuning pooling methods.
#                This is cleaner and scientifically fairer for pooling comparison.
#
# "all_configs": include fullft and LoRA pooling variants together.
#                This shows all pooling-related model configurations.
#
# The script will generate both automatically.

PLOT_MODES = ["fullft_only", "all_configs"]


# ============================================================
# 3. Global visual style
# ============================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 15,
    "font.weight": "bold",

    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.8,

    "xtick.labelsize": 13,
    "ytick.labelsize": 13,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    "figure.dpi": 150,
    "savefig.dpi": 600,
})


# Nature/Cell-like restrained colormap:
# light background -> blue-green -> deep navy
NATURE_CMAP = LinearSegmentedColormap.from_list(
    "nature_bluegreen",
    ["#f7fbff", "#dbe9f6", "#9ecae1", "#41b6c4", "#225ea8", "#08306b"]
)

# A second restrained colormap for all-config plots
NATURE_CMAP_2 = LinearSegmentedColormap.from_list(
    "nature_purple_orange",
    ["#fff7ec", "#fee8c8", "#fdbb84", "#e34a33", "#7f0000"]
)


# ============================================================
# 4. Helper functions
# ============================================================

def standardize_metric_name(col):
    """Convert raw metric column names to display names."""
    mapping = {
        "test_auc": "AUC",
        "test_auprc": "AUPRC",
        "test_mcc": "MCC",
        "test_f1": "F1",
        "test_acc": "ACC",
        "test_accuracy": "ACC",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_specificity": "Specificity",

        "auc": "AUC",
        "auprc": "AUPRC",
        "mcc": "MCC",
        "f1": "F1",
        "acc": "ACC",
        "accuracy": "ACC",
        "precision": "Precision",
        "recall": "Recall",
        "specificity": "Specificity",
    }
    return mapping.get(col, col)


def detect_metric_columns(df):
    """Detect available test metrics in the result table."""
    preferred = [
        "test_auc",
        "test_auprc",
        "test_mcc",
        "test_f1",
        "test_acc",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_specificity",
    ]

    metric_cols = [c for c in preferred if c in df.columns]

    # In case some files use simplified names
    if not metric_cols:
        fallback = [
            "auc", "auprc", "mcc", "f1", "acc", "accuracy",
            "precision", "recall", "specificity"
        ]
        metric_cols = [c for c in fallback if c in df.columns]

    if not metric_cols:
        raise ValueError(
            "No metric columns found. Please check whether the CSV contains "
            "columns such as test_auc, test_auprc, test_mcc, test_f1, etc."
        )

    return metric_cols


def clean_cfg_label(cfg):
    """
    Convert raw cfg names into readable pooling labels.
    Examples:
        mean_fullft_Model0 -> Mean
        attention_fullft -> Attention
        multipool_lora_Wqkv_lr1e-4_r16_a32_d005 -> MultiPool-LoRA
    """
    s = str(cfg)

    if "multipool" in s.lower():
        base = "MultiPool"
    elif "attention" in s.lower():
        base = "Attention"
    elif re.search(r"(^|_)mean(_|$)", s.lower()):
        base = "Mean"
    elif re.search(r"(^|_)max(_|$)", s.lower()):
        base = "Max"
    elif re.search(r"(^|_)first(_|$)", s.lower()):
        base = "First-token"
    else:
        base = s

    if "lora" in s.lower():
        return base + " + LoRA"
    if "fullft" in s.lower() or "model0" in s.lower():
        return base + " full-FT"

    return base


def pooling_order_key(label):
    """Manual ordering for clearer biological presentation."""
    order = {
        "Mean full-FT": 0,
        "Max full-FT": 1,
        "First-token full-FT": 2,
        "Attention full-FT": 3,
        "MultiPool full-FT": 4,

        "Mean + LoRA": 5,
        "Max + LoRA": 6,
        "First-token + LoRA": 7,
        "Attention + LoRA": 8,
        "MultiPool + LoRA": 9,
    }
    return order.get(label, 99)


def prepare_table(df, metric_cols, species=None, mode="fullft_only"):
    """
    Build plotting table:
        rows    = pooling cfg
        columns = metrics
        values  = mean performance
    """
    sub = df.copy()

    if species is not None:
        sub = sub[sub["species"].astype(str) == str(species)].copy()

    if mode == "fullft_only":
        # Keep only full fine-tuning configs.
        # This avoids mixing pooling effect with LoRA effect.
        sub = sub[
            sub["cfg"].astype(str).str.contains("fullft|Model0", case=False, regex=True)
        ].copy()

    elif mode == "all_configs":
        sub = sub.copy()

    else:
        raise ValueError(f"Unknown mode: {mode}")

    if sub.empty:
        return None

    sub["pooling_label"] = sub["cfg"].apply(clean_cfg_label)

    # Average across seeds/runs if multiple records exist
    table = (
        sub.groupby("pooling_label")[metric_cols]
        .mean()
        .sort_index()
    )

    # Reorder rows
    table = table.loc[
        sorted(table.index, key=pooling_order_key)
    ]

    # Add a compact mean-score column
    table["Mean score"] = table[metric_cols].mean(axis=1)

    display_cols = [standardize_metric_name(c) for c in metric_cols] + ["Mean score"]
    table.columns = display_cols

    return table


def plot_metric_portrait(table, title, out_prefix, cmap=NATURE_CMAP):
    """
    Draw one Nature/Cell-style metric portrait heatmap.
    """
    values = table.values.astype(float)
    row_labels = list(table.index)
    col_labels = list(table.columns)

    n_rows, n_cols = values.shape

    # Figure size scales with row/column count
    fig_w = max(8.5, 1.25 * n_cols)
    fig_h = max(4.8, 0.65 * n_rows + 1.8)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # For these metrics, most values are 0-1.
    # If MCC contains negative values, keep lower bound slightly below min.
    vmin = min(0.0, np.nanmin(values))
    vmax = 1.0

    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    # Ticks and labels
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))

    ax.set_xticklabels(col_labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(row_labels)

    for label in ax.get_xticklabels():
        label.set_fontweight("bold")
    for label in ax.get_yticklabels():
        label.set_fontweight("bold")

    # Minor gridlines between cells
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Annotate cell values
    for i in range(n_rows):
        for j in range(n_cols):
            val = values[i, j]
            if np.isnan(val):
                text = "NA"
                color = "#222222"
            else:
                text = f"{val:.3f}"
                color = "white" if val >= 0.72 else "#1a1a1a"

            ax.text(
                j, i, text,
                ha="center", va="center",
                fontsize=11.5,
                fontweight="bold",
                color=color
            )

    # Highlight best model for each metric column
    for j in range(n_cols):
        col = values[:, j]
        if np.all(np.isnan(col)):
            continue

        best_i = int(np.nanargmax(col))

        rect = patches.Rectangle(
            (j - 0.5, best_i - 0.5),
            1, 1,
            linewidth=3.0,
            edgecolor="#111111",
            facecolor="none"
        )
        ax.add_patch(rect)

        # Add a small best marker
        ax.text(
            j + 0.34,
            best_i - 0.34,
            "★",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="#111111"
        )

    # Titles
    ax.set_title(title, fontsize=18, fontweight="bold", pad=18)

    ax.set_xlabel("Performance metrics", fontsize=15, fontweight="bold", labelpad=10)
    ax.set_ylabel("Pooling strategy", fontsize=15, fontweight="bold", labelpad=10)

    # Clean frame
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.ax.tick_params(labelsize=11, width=1.5)
    cbar.set_label("Metric value", fontsize=13, fontweight="bold", labelpad=10)

    for label in cbar.ax.get_yticklabels():
        label.set_fontweight("bold")

    # Footnote
    fig.text(
        0.01, 0.01,
        "Black border and star indicate the best pooling strategy for each metric.",
        fontsize=10.5,
        fontweight="bold",
        color="#333333"
    )

    plt.tight_layout(rect=[0, 0.035, 1, 1])

    for ext in ["png", "pdf", "svg"]:
        out_path = f"{out_prefix}.{ext}"
        plt.savefig(out_path, bbox_inches="tight")

    plt.close(fig)


# ============================================================
# 5. Main
# ============================================================

def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    required_cols = {"cfg", "species"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    metric_cols = detect_metric_columns(df)

    print("=" * 80)
    print("[INFO] Input CSV:", INPUT_CSV)
    print("[INFO] Detected metric columns:", metric_cols)
    print("[INFO] Number of rows:", len(df))
    print("=" * 80)

    species_list = sorted(df["species"].astype(str).unique())

    for mode in PLOT_MODES:
        mode_out = OUT_ROOT / mode
        mode_out.mkdir(parents=True, exist_ok=True)

        cmap = NATURE_CMAP if mode == "fullft_only" else NATURE_CMAP_2

        # ----------------------------------------------------
        # Overall figure
        # ----------------------------------------------------
        overall_table = prepare_table(
            df=df,
            metric_cols=metric_cols,
            species=None,
            mode=mode
        )

        if overall_table is not None and not overall_table.empty:
            overall_prefix = mode_out / "pooling_metric_portrait_OVERALL"

            plot_metric_portrait(
                table=overall_table,
                title=f"Overall pooling comparison ({mode.replace('_', ' ')})",
                out_prefix=str(overall_prefix),
                cmap=cmap
            )

            overall_table.to_csv(mode_out / "pooling_metric_table_OVERALL.csv")

        # ----------------------------------------------------
        # Per-species figures
        # ----------------------------------------------------
        for sp in species_list:
            sp_table = prepare_table(
                df=df,
                metric_cols=metric_cols,
                species=sp,
                mode=mode
            )

            if sp_table is None or sp_table.empty:
                print(f"[WARN] No data for species={sp}, mode={mode}")
                continue

            sp_prefix = mode_out / f"pooling_metric_portrait_{sp}"

            plot_metric_portrait(
                table=sp_table,
                title=f"Pooling comparison in {sp} ({mode.replace('_', ' ')})",
                out_prefix=str(sp_prefix),
                cmap=cmap
            )

            sp_table.to_csv(mode_out / f"pooling_metric_table_{sp}.csv")

    print("\n[OK] All figures saved to:")
    print(OUT_ROOT)
    print("\nRecommended PPT figures:")
    print("  1) fullft_only/pooling_metric_portrait_OVERALL.pdf")
    print("  2) fullft_only/pooling_metric_portrait_GR00070001.pdf")
    print("  3) fullft_only/pooling_metric_portrait_GR00070002.pdf")
    print("  4) fullft_only/pooling_metric_portrait_GR00070003.pdf")
    print("  5) fullft_only/pooling_metric_portrait_GR00070004.pdf")
    print("  6) fullft_only/pooling_metric_portrait_GR00070005.pdf")


if __name__ == "__main__":
    main()
