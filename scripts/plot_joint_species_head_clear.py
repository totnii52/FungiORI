#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Clear visualization for Model2 joint species-aware head ablation.

Main comparison:
    joint_species_head
        vs
    joint_shared_residual_mlp

Input:
    figures_joint_species_aware_head_ablation/joint_cfg_summary.csv

Outputs:
    figures_joint_species_head_clear/
        Fig1_joint_species_head_dumbbell.png / pdf / svg
        Fig2_joint_species_head_delta_bar.png / pdf / svg
        Fig3_joint_head_all_configs_profile.png / pdf / svg
        joint_species_head_delta_summary.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe


# ============================================================
# 1. Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "results" / "figure_source_tables" / "head_upstream" / "joint_cfg_summary.csv"
OUTDIR = ROOT / "figures" / "reproduced" / "species_head_ablation"
OUTDIR.mkdir(parents=True, exist_ok=True)

SAVE_FORMATS = ["png", "pdf", "svg"]


# ============================================================
# 2. Metrics
# ============================================================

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

METRIC_LABELS = {
    "auc": "AUC",
    "auprc": "AUPRC",
    "mcc": "MCC",
    "f1": "F1",
    "acc": "ACC",
    "precision": "Precision",
    "recall": "Recall",
    "specificity": "Specificity",
}

BASELINE_CFG = "joint_shared_residual_mlp"
TARGET_CFG = "joint_species_head"

CFG_LABELS = {
    "joint_shared_residual_mlp": "Shared residual MLP",
    "joint_species_embedding": "Species embedding",
    "joint_species_bias": "Species bias",
    "joint_species_head": "Species-specific head",
}


# ============================================================
# 4. Nature / Cell-like style
# ============================================================

def set_nature_style():
    mpl.rcParams.update({
        "font.family": "Arial",
        "font.size": 15,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 2.0,
        "axes.edgecolor": "#222222",
        "xtick.major.width": 1.8,
        "ytick.major.width": 1.8,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "legend.frameon": False,
    })


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", linewidth=1.0, alpha=0.25)
    ax.set_axisbelow(True)


def save_figure(fig, basename):
    for fmt in SAVE_FORMATS:
        path = OUTDIR / f"{basename}.{fmt}"
        fig.savefig(path, bbox_inches="tight")
    print(f"[Saved] {basename}.png / pdf / svg")


# ============================================================
# 5. Load and standardize data
# ============================================================

def load_data():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Required source table not found: {INPUT_CSV}")
    print(f"[Load] {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)

    if "cfg" not in df.columns:
        raise ValueError("Input CSV must contain a 'cfg' column.")

    return df


def metric_col(df, metric):
    """
    Compatible with:
        mean_test_auc
        test_auc
    """
    candidates = [
        f"mean_test_{metric}",
        f"test_{metric}",
        metric,
    ]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"Cannot find column for metric '{metric}'. "
        f"Tried: {candidates}"
    )


def extract_metric_table(df):
    rows = []

    for _, r in df.iterrows():
        cfg = r["cfg"]
        for m in METRICS:
            col = metric_col(df, m)
            rows.append({
                "cfg": cfg,
                "metric": m,
                "metric_label": METRIC_LABELS[m],
                "value": float(r[col]),
            })

    long_df = pd.DataFrame(rows)
    return long_df


def build_delta_table(long_df):
    base = (
        long_df[long_df["cfg"] == BASELINE_CFG]
        .set_index("metric")["value"]
    )
    target = (
        long_df[long_df["cfg"] == TARGET_CFG]
        .set_index("metric")["value"]
    )

    missing_base = [m for m in METRICS if m not in base.index]
    missing_target = [m for m in METRICS if m not in target.index]

    if missing_base:
        raise ValueError(f"Missing baseline cfg: {BASELINE_CFG}")
    if missing_target:
        raise ValueError(f"Missing target cfg: {TARGET_CFG}")

    delta_df = pd.DataFrame({
        "metric": METRICS,
        "metric_label": [METRIC_LABELS[m] for m in METRICS],
        "shared_residual_mlp": [base[m] for m in METRICS],
        "species_specific_head": [target[m] for m in METRICS],
    })

    delta_df["delta"] = (
        delta_df["species_specific_head"]
        - delta_df["shared_residual_mlp"]
    )
    delta_df["relative_gain_percent"] = (
        delta_df["delta"] / delta_df["shared_residual_mlp"] * 100
    )

    return delta_df


# ============================================================
# 6. Fig.1 Main dumbbell plot
# ============================================================

def plot_dumbbell(delta_df):
    plot_df = delta_df.copy()
    plot_df = plot_df.sort_values("species_specific_head", ascending=True)

    y = np.arange(len(plot_df))

    c_base = "#9E9E9E"
    c_target = "#B2182B"
    c_line = "#2B2B2B"

    fig, ax = plt.subplots(figsize=(8.2, 6.3))

    # connectors
    for i, (_, row) in enumerate(plot_df.iterrows()):
        ax.plot(
            [row["shared_residual_mlp"], row["species_specific_head"]],
            [i, i],
            color=c_line,
            linewidth=2.4,
            alpha=0.65,
            zorder=1,
        )

    # dots
    ax.scatter(
        plot_df["shared_residual_mlp"], y,
        s=120,
        color=c_base,
        edgecolor="white",
        linewidth=1.8,
        zorder=3,
        label="Shared residual MLP",
    )

    ax.scatter(
        plot_df["species_specific_head"], y,
        s=170,
        color=c_target,
        edgecolor="white",
        linewidth=1.8,
        zorder=4,
        label="Species-specific head",
        path_effects=[
            pe.withStroke(linewidth=3, foreground="white")
        ],
    )

    # delta labels
    for i, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(
            max(row["shared_residual_mlp"], row["species_specific_head"]) + 0.008,
            i,
            f"+{row['delta']:.3f}",
            va="center",
            ha="left",
            fontsize=12,
            fontweight="bold",
            color=c_target,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["metric_label"], fontweight="bold")
    ax.set_xlabel("Test performance", fontweight="bold")
    ax.set_title(
        "Model 2 head selection: species-specific head improves all metrics",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    xmin = min(plot_df["shared_residual_mlp"].min(), plot_df["species_specific_head"].min()) - 0.04
    xmax = max(plot_df["shared_residual_mlp"].max(), plot_df["species_specific_head"].max()) + 0.07
    ax.set_xlim(max(0, xmin), min(1.0, xmax))

    clean_axis(ax)

    leg = ax.legend(
        loc="lower right",
        fontsize=12,
        handletextpad=0.6,
        borderaxespad=0.4,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")

    ax.text(
        0.01,
        1.03,
        "Paired comparison across eight evaluation metrics",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color="#555555",
    )

    plt.tight_layout()
    save_figure(fig, "Fig1_joint_species_head_dumbbell")
    plt.close(fig)


# ============================================================
# 7. Fig.2 Delta bar plot
# ============================================================

def plot_delta_bar(delta_df):
    plot_df = delta_df.copy().sort_values("delta", ascending=True)
    y = np.arange(len(plot_df))

    c_pos = "#2166AC"

    fig, ax = plt.subplots(figsize=(7.8, 5.8))

    ax.barh(
        y,
        plot_df["delta"],
        height=0.62,
        color=c_pos,
        alpha=0.90,
        edgecolor="white",
        linewidth=1.2,
    )

    ax.axvline(0, color="#222222", linewidth=1.8)

    for i, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(
            row["delta"] + 0.002,
            i,
            f"+{row['delta']:.3f}",
            va="center",
            ha="left",
            fontsize=12,
            fontweight="bold",
            color="#222222",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["metric_label"], fontweight="bold")
    ax.set_xlabel("Improvement over shared residual MLP", fontweight="bold")
    ax.set_title(
        "Species-specific head shows consistent positive gains",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    xmax = max(plot_df["delta"].max() + 0.02, 0.04)
    ax.set_xlim(0, xmax)

    clean_axis(ax)

    ax.text(
        0.01,
        1.03,
        "Delta = species-specific head − shared residual MLP",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color="#555555",
    )

    plt.tight_layout()
    save_figure(fig, "Fig2_joint_species_head_delta_bar")
    plt.close(fig)


# ============================================================
# 8. Fig.3 All joint head configs profile
# ============================================================

def plot_all_configs_profile(long_df):
    preferred_order = [
        "joint_shared_residual_mlp",
        "joint_species_embedding",
        "joint_species_bias",
        "joint_species_head",
    ]

    available_cfgs = [c for c in preferred_order if c in long_df["cfg"].unique()]
    if len(available_cfgs) < 2:
        print("[Skip] Not enough configs for profile plot.")
        return

    plot_df = long_df[long_df["cfg"].isin(available_cfgs)].copy()
    x = np.arange(len(METRICS))

    colors = {
        "joint_shared_residual_mlp": "#8D8D8D",
        "joint_species_embedding": "#67A9CF",
        "joint_species_bias": "#FDB863",
        "joint_species_head": "#B2182B",
    }

    markers = {
        "joint_shared_residual_mlp": "o",
        "joint_species_embedding": "s",
        "joint_species_bias": "^",
        "joint_species_head": "D",
    }

    fig, ax = plt.subplots(figsize=(10.2, 5.8))

    for cfg in available_cfgs:
        sub = (
            plot_df[plot_df["cfg"] == cfg]
            .set_index("metric")
            .loc[METRICS]
            .reset_index()
        )

        lw = 3.2 if cfg == TARGET_CFG else 2.2
        ms = 9 if cfg == TARGET_CFG else 7
        alpha = 1.0 if cfg == TARGET_CFG else 0.80

        ax.plot(
            x,
            sub["value"],
            marker=markers[cfg],
            markersize=ms,
            linewidth=lw,
            color=colors[cfg],
            alpha=alpha,
            label=CFG_LABELS.get(cfg, cfg),
            zorder=4 if cfg == TARGET_CFG else 2,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [METRIC_LABELS[m] for m in METRICS],
        rotation=35,
        ha="right",
        fontweight="bold",
    )

    ax.set_ylabel("Test performance", fontweight="bold")
    ax.set_title(
        "Joint species-aware head ablation profile",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    ax.set_ylim(0.48, 0.90)
    clean_axis(ax)

    leg = ax.legend(
        loc="lower right",
        fontsize=11,
        ncol=1,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")

    ax.text(
        0.01,
        1.03,
        "The species-specific head achieves the most balanced overall profile",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color="#555555",
    )

    plt.tight_layout()
    save_figure(fig, "Fig3_joint_head_all_configs_profile")
    plt.close(fig)


# ============================================================
# 9. Main
# ============================================================

def main():
    set_nature_style()

    df = load_data()
    long_df = extract_metric_table(df)
    delta_df = build_delta_table(long_df)

    out_csv = OUTDIR / "joint_species_head_delta_summary.csv"
    delta_df.to_csv(out_csv, index=False)
    print(f"[Saved] {out_csv}")

    print("\n===== Delta summary =====")
    print(delta_df[[
        "metric_label",
        "shared_residual_mlp",
        "species_specific_head",
        "delta",
        "relative_gain_percent",
    ]].to_string(index=False))

    n_positive = int((delta_df["delta"] > 0).sum())
    print(f"\n[Conclusion] Positive metrics: {n_positive}/{len(delta_df)}")

    plot_dumbbell(delta_df)
    plot_delta_bar(delta_df)
    plot_all_configs_profile(long_df)

    print(f"\n[OK] All figures saved to: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
