#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Nature/Cell-style visualization for:

Model3:
    Token-level local network ablation
    none / lightconv / multiscale_cnn / dilated_tcn / rc_lightconv

Model4:
    GatedFusion ablation
    gatedfusion_lightconv / gatedfusion_multiscale_cnn / gatedfusion_rc_lightconv

Inputs:
    figures_joint_species_head_token_module_ablation/
        joint_species_head_token_module_cfg_summary.csv
        joint_species_head_token_module_species_summary.csv

    figures_joint_species_head_gatedfusion_ablation/
        joint_species_head_token_module_cfg_summary.csv
        joint_species_head_token_module_species_summary.csv

Optional:
    figures_joint_species_head_gatedfusion_ablation/
        compare_gatedfusion_with_previous_models.csv

Outputs:
    figures_model3_model4_nature_final/
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle


# ============================================================
# 1. Paths
# ============================================================

ROOT = Path(".")

M3_DIR = ROOT / "figures_joint_species_head_token_module_ablation"
M4_DIR = ROOT / "figures_joint_species_head_gatedfusion_ablation"

M3_CFG = M3_DIR / "joint_species_head_token_module_cfg_summary.csv"
M3_SPECIES = M3_DIR / "joint_species_head_token_module_species_summary.csv"

M4_CFG = M4_DIR / "joint_species_head_token_module_cfg_summary.csv"
M4_SPECIES = M4_DIR / "joint_species_head_token_module_species_summary.csv"

M4_COMPARE = M4_DIR / "compare_gatedfusion_with_previous_models.csv"

OUTDIR = ROOT / "figures_model3_model4_nature_final"
OUTDIR.mkdir(parents=True, exist_ok=True)

SAVE_FORMATS = ["png", "pdf", "svg"]


# ============================================================
# 2. Metrics
# ============================================================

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

MEAN_METRICS = [f"mean_{m}" for m in METRICS]

METRIC_LABELS = {
    "test_auc": "AUC",
    "test_auprc": "AUPRC",
    "test_mcc": "MCC",
    "test_f1": "F1",
    "test_acc": "ACC",
    "test_precision": "Precision",
    "test_recall": "Recall",
    "test_specificity": "Specificity",

    "mean_test_auc": "AUC",
    "mean_test_auprc": "AUPRC",
    "mean_test_mcc": "MCC",
    "mean_test_f1": "F1",
    "mean_test_acc": "ACC",
    "mean_test_precision": "Precision",
    "mean_test_recall": "Recall",
    "mean_test_specificity": "Specificity",
}

PRIMARY_METRICS = [
    "mean_test_auc",
    "mean_test_auprc",
    "mean_test_mcc",
    "mean_test_f1",
]

SECONDARY_METRICS = [
    "mean_test_acc",
    "mean_test_precision",
    "mean_test_recall",
    "mean_test_specificity",
]

BASELINE_KEYS = [
    "none",
    "joint_species_head_none",
]


# ============================================================
# 3. Display labels
# ============================================================

CFG_LABELS = {
    "none": "No local module",
    "joint_species_head_none": "No local module",

    "lightconv": "LightConv",
    "joint_species_head_lightconv": "LightConv",

    "multiscale_cnn": "Multi-scale CNN",
    "joint_species_head_multiscale_cnn": "Multi-scale CNN",

    "dilated_tcn": "Dilated TCN",
    "joint_species_head_dilated_tcn": "Dilated TCN",

    "rc_lightconv": "RC-LightConv",
    "joint_species_head_rc_lightconv": "RC-LightConv",

    "gatedfusion_lightconv": "GF-LightConv",
    "joint_species_head_gatedfusion_lightconv": "GF-LightConv",

    "gatedfusion_multiscale_cnn": "GF-Multi-scale CNN",
    "joint_species_head_gatedfusion_multiscale_cnn": "GF-Multi-scale CNN",

    "gatedfusion_rc_lightconv": "GF-RC-LightConv",
    "joint_species_head_gatedfusion_rc_lightconv": "GF-RC-LightConv",
}


ORDER_MODEL3 = [
    "none",
    "joint_species_head_none",
    "lightconv",
    "joint_species_head_lightconv",
    "multiscale_cnn",
    "joint_species_head_multiscale_cnn",
    "dilated_tcn",
    "joint_species_head_dilated_tcn",
    "rc_lightconv",
    "joint_species_head_rc_lightconv",
]

ORDER_MODEL4 = [
    "gatedfusion_lightconv",
    "joint_species_head_gatedfusion_lightconv",
    "gatedfusion_multiscale_cnn",
    "joint_species_head_gatedfusion_multiscale_cnn",
    "gatedfusion_rc_lightconv",
    "joint_species_head_gatedfusion_rc_lightconv",
]


# ============================================================
# 4. Style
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
    ax.tick_params(axis="both", width=1.8, length=6)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")


def save_fig(fig, name):
    for fmt in SAVE_FORMATS:
        fig.savefig(OUTDIR / f"{name}.{fmt}", bbox_inches="tight")
    print(f"[Saved] {name}.png / pdf / svg")


# ============================================================
# 5. Utilities
# ============================================================

def require_file(path: Path, desc: str):
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {desc}: {path}\n"
            f"Please first run the corresponding summary script."
        )


def normalize_cfg_name(x):
    x = str(x)
    x = x.replace("token_", "")
    x = x.replace("module_", "")
    return x


def short_cfg_label(cfg):
    cfg = str(cfg)
    if cfg in CFG_LABELS:
        return CFG_LABELS[cfg]

    # robust fallback
    x = cfg
    x = x.replace("joint_species_head_", "")
    x = x.replace("gatedfusion_", "GF-")
    x = x.replace("multiscale_cnn", "Multi-scale CNN")
    x = x.replace("rc_lightconv", "RC-LightConv")
    x = x.replace("lightconv", "LightConv")
    x = x.replace("dilated_tcn", "Dilated TCN")
    x = x.replace("none", "No local module")
    x = x.replace("_", " ")
    return x


def find_metric_col(df, metric):
    """
    Supports both:
        mean_test_auc
        test_auc_mean
        test_auc
    """
    candidates = [
        metric,
        metric.replace("mean_", "") + "_mean",
        metric.replace("mean_", ""),
    ]

    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(
        f"Cannot find metric column for {metric}. "
        f"Tried {candidates}. Available columns: {list(df.columns)}"
    )


def ensure_mean_metric_columns(df):
    """
    Return a copy that has standard mean_test_* columns.
    """
    df = df.copy()

    for m in MEAN_METRICS:
        if m in df.columns:
            continue

        raw = m.replace("mean_", "")
        alt = raw + "_mean"

        if alt in df.columns:
            df[m] = df[alt]
        elif raw in df.columns:
            df[m] = df[raw]
        else:
            df[m] = np.nan

    return df


def sort_cfgs(df, mode):
    df = df.copy()
    cfgs = list(df["cfg"].astype(str))

    order = ORDER_MODEL3 if mode == "model3" else ORDER_MODEL4

    def rank(c):
        if c in order:
            return order.index(c)
        simplified = c.replace("joint_species_head_", "")
        if simplified in order:
            return order.index(simplified)
        return 999

    df["_rank"] = df["cfg"].map(rank)
    df = df.sort_values(["_rank", "cfg"]).drop(columns="_rank")
    return df


def load_cfg_summary():
    require_file(M3_CFG, "Model3 cfg summary")
    require_file(M4_CFG, "Model4 / GatedFusion cfg summary")

    m3 = pd.read_csv(M3_CFG)
    m4 = pd.read_csv(M4_CFG)

    m3["model_stage"] = "Model3: local network"
    m4["model_stage"] = "Model4: GatedFusion"

    m3 = ensure_mean_metric_columns(m3)
    m4 = ensure_mean_metric_columns(m4)

    return m3, m4


def load_species_summary():
    require_file(M3_SPECIES, "Model3 species summary")
    require_file(M4_SPECIES, "Model4 / GatedFusion species summary")

    m3 = pd.read_csv(M3_SPECIES)
    m4 = pd.read_csv(M4_SPECIES)

    m3["model_stage"] = "Model3: local network"
    m4["model_stage"] = "Model4: GatedFusion"

    return m3, m4


def find_baseline_row(df):
    cfgs = df["cfg"].astype(str)

    for key in BASELINE_KEYS:
        hit = df[cfgs == key]
        if not hit.empty:
            return hit.iloc[0]

    hit = df[cfgs.str.endswith("_none")]
    if not hit.empty:
        return hit.iloc[0]

    hit = df[cfgs.str.contains("none", regex=False)]
    if not hit.empty:
        return hit.iloc[0]

    raise ValueError(
        "Cannot find baseline config. Expected cfg containing 'none'."
    )


def add_delta_vs_baseline(df, baseline_row=None):
    df = ensure_mean_metric_columns(df.copy())

    if baseline_row is None:
        baseline_row = find_baseline_row(df)

    for m in MEAN_METRICS:
        df[f"delta_{m}"] = df[m] - baseline_row[m]

    return df


def make_compare_table(m3, m4):
    """
    Merge Model3 and Model4 cfg summaries and compute delta vs Model3 none.
    """
    base = find_baseline_row(m3)

    m3d = add_delta_vs_baseline(m3, base)
    m4d = add_delta_vs_baseline(m4, base)

    both = pd.concat([m3d, m4d], ignore_index=True)
    both["cfg_label"] = both["cfg"].map(short_cfg_label)

    out_csv = OUTDIR / "model3_model4_combined_delta_summary.csv"
    both.to_csv(out_csv, index=False)
    print(f"[Saved] {out_csv}")

    return both


# ============================================================
# 6. Figure 1: Model3 metric portrait heatmap
# ============================================================

def plot_model3_metric_portrait(m3):
    df = sort_cfgs(m3.copy(), "model3")
    df["cfg_label"] = df["cfg"].map(short_cfg_label)

    data = df[MEAN_METRICS].astype(float).values
    row_labels = df["cfg_label"].tolist()
    col_labels = [METRIC_LABELS[m] for m in MEAN_METRICS]

    fig, ax = plt.subplots(figsize=(10.8, 6.2))

    im = ax.imshow(
        data,
        cmap="RdYlBu_r",
        aspect="auto",
        vmin=np.nanmin(data) - 0.01,
        vmax=np.nanmax(data) + 0.01,
    )

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(
        col_labels,
        rotation=35,
        ha="right",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=13, fontweight="bold")

    # annotate each cell
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isnan(val):
                txt = "NA"
            else:
                txt = f"{val:.3f}"

            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color="black",
                path_effects=[
                    pe.withStroke(linewidth=2.2, foreground="white", alpha=0.75)
                ],
            )

    # mark best per metric
    for j in range(data.shape[1]):
        if np.all(np.isnan(data[:, j])):
            continue
        best_i = int(np.nanargmax(data[:, j]))
        rect = Rectangle(
            (j - 0.5, best_i - 0.5),
            1,
            1,
            fill=False,
            edgecolor="black",
            linewidth=2.7,
        )
        ax.add_patch(rect)

    ax.set_title(
        "Model 3: token-level local network ablation",
        fontsize=17,
        fontweight="bold",
        pad=16,
    )

    ax.text(
        0.0,
        1.04,
        "Cell values are mean test performance across species; black boxes mark the best module for each metric.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Mean test performance", fontweight="bold")
    cbar.ax.tick_params(width=1.6, length=5)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_fig(fig, "Fig1_Model3_local_network_metric_portrait")
    plt.close(fig)


# ============================================================
# 7. Figure 2: Model3 delta lollipop
# ============================================================

def plot_model3_delta_lollipop(m3):
    df = add_delta_vs_baseline(m3)
    df = sort_cfgs(df, "model3")

    # remove baseline itself
    df = df[~df["cfg"].astype(str).str.contains("none", regex=False)].copy()
    df["cfg_label"] = df["cfg"].map(short_cfg_label)

    metrics = PRIMARY_METRICS
    metric_labels = [METRIC_LABELS[m] for m in metrics]

    x = np.arange(len(metrics))
    offsets = np.linspace(-0.27, 0.27, len(df))

    colors = [
        "#2166AC",
        "#4393C3",
        "#B2182B",
        "#762A83",
        "#4D9221",
    ]

    fig, ax = plt.subplots(figsize=(10.2, 5.8))

    ax.axhline(0, color="#222222", linewidth=2.0, zorder=1)

    for idx, (_, row) in enumerate(df.iterrows()):
        y = [row[f"delta_{m}"] for m in metrics]
        xpos = x + offsets[idx]

        ax.vlines(
            xpos,
            0,
            y,
            color=colors[idx % len(colors)],
            linewidth=2.4,
            alpha=0.85,
            zorder=2,
        )

        ax.scatter(
            xpos,
            y,
            s=115,
            color=colors[idx % len(colors)],
            edgecolor="white",
            linewidth=1.6,
            zorder=3,
            label=row["cfg_label"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=13, fontweight="bold")
    ax.set_ylabel("Δ performance vs no local module", fontweight="bold")
    ax.set_title(
        "Model 3: local modules show metric-specific trade-offs",
        fontsize=17,
        fontweight="bold",
        pad=16,
    )

    ax.grid(axis="y", linestyle="--", alpha=0.28, linewidth=1.0)
    clean_axis(ax)

    leg = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        fontsize=11.5,
        handletextpad=0.5,
        columnspacing=1.2,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")

    ax.text(
        0.0,
        1.04,
        "Positive values indicate improvement over the current no-local-module baseline.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    plt.tight_layout()
    save_fig(fig, "Fig2_Model3_local_network_delta_lollipop")
    plt.close(fig)


# ============================================================
# 8. Figure 3: Model4 / GatedFusion overview
# ============================================================

def plot_model4_gatedfusion_delta_heatmap(m3, m4):
    base = find_baseline_row(m3)
    df = add_delta_vs_baseline(m4, base)
    df = sort_cfgs(df, "model4")
    df["cfg_label"] = df["cfg"].map(short_cfg_label)

    delta_cols = [f"delta_{m}" for m in MEAN_METRICS]
    data = df[delta_cols].astype(float).values

    row_labels = df["cfg_label"].tolist()
    col_labels = [METRIC_LABELS[m] for m in MEAN_METRICS]

    vmax = np.nanmax(np.abs(data))
    vmax = max(vmax, 0.03)

    fig, ax = plt.subplots(figsize=(10.8, 5.3))

    im = ax.imshow(
        data,
        cmap="RdBu_r",
        aspect="auto",
        vmin=-vmax,
        vmax=vmax,
    )

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(
        col_labels,
        rotation=35,
        ha="right",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=13, fontweight="bold")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isnan(val):
                txt = "NA"
                color = "black"
            else:
                txt = f"{val:+.3f}"
                color = "black"

            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=color,
                path_effects=[
                    pe.withStroke(linewidth=2.4, foreground="white", alpha=0.75)
                ],
            )

    ax.set_title(
        "Model 4: GatedFusion gain over no local module",
        fontsize=17,
        fontweight="bold",
        pad=16,
    )

    ax.text(
        0.0,
        1.07,
        "Diverging colors show Δ performance relative to Model3 no-local-module baseline.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Δ performance", fontweight="bold")
    cbar.ax.tick_params(width=1.6, length=5)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_fig(fig, "Fig3_Model4_GatedFusion_delta_heatmap")
    plt.close(fig)


# ============================================================
# 9. Figure 4: Model3 + Model4 global trade-off map
# ============================================================

def plot_tradeoff_map(combined):
    df = combined.copy()

    # Keep all available configs
    df["cfg_label"] = df["cfg"].map(short_cfg_label)

    # Visual variables
    xcol = "mean_test_auc"
    ycol = "mean_test_mcc"
    scol = "mean_test_f1"

    for c in [xcol, ycol, scol]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=[xcol, ycol, scol]).copy()

    if df.empty:
        print("[Skip] Trade-off map: no valid data.")
        return

    # Size by F1
    f1_min, f1_max = df[scol].min(), df[scol].max()
    if f1_max > f1_min:
        sizes = 220 + 880 * (df[scol] - f1_min) / (f1_max - f1_min)
    else:
        sizes = np.full(len(df), 500)

    family_colors = {
        "Model3: local network": "#2166AC",
        "Model4: GatedFusion": "#B2182B",
    }

    fig, ax = plt.subplots(figsize=(8.4, 6.8))

    for family, sub in df.groupby("model_stage"):
        idx = sub.index
        ax.scatter(
            sub[xcol],
            sub[ycol],
            s=sizes.loc[idx] if hasattr(sizes, "loc") else sizes,
            color=family_colors.get(family, "#333333"),
            alpha=0.80,
            edgecolor="white",
            linewidth=1.8,
            label=family,
            zorder=3,
        )

    # labels
    for _, row in df.iterrows():
        ax.text(
            row[xcol] + 0.002,
            row[ycol] + 0.002,
            row["cfg_label"],
            fontsize=10.5,
            fontweight="bold",
            color="#222222",
            path_effects=[
                pe.withStroke(linewidth=3, foreground="white", alpha=0.85)
            ],
        )

    ax.set_xlabel("Mean test AUC", fontweight="bold")
    ax.set_ylabel("Mean test MCC", fontweight="bold")
    ax.set_title(
        "Model3–Model4 performance landscape",
        fontsize=17,
        fontweight="bold",
        pad=16,
    )

    ax.grid(axis="both", linestyle="--", alpha=0.25, linewidth=1.0)
    clean_axis(ax)

    leg = ax.legend(
        loc="lower right",
        fontsize=11.5,
        handletextpad=0.5,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")

    ax.text(
        0.0,
        1.04,
        "Bubble size encodes mean F1; upper-right region indicates better balanced performance.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    # padding
    xpad = max(0.01, (df[xcol].max() - df[xcol].min()) * 0.16)
    ypad = max(0.01, (df[ycol].max() - df[ycol].min()) * 0.16)

    ax.set_xlim(df[xcol].min() - xpad, df[xcol].max() + xpad)
    ax.set_ylim(df[ycol].min() - ypad, df[ycol].max() + ypad)

    plt.tight_layout()
    save_fig(fig, "Fig4_Model3_Model4_auc_mcc_tradeoff_bubble")
    plt.close(fig)


# ============================================================
# 10. Figure 5: Per-species GatedFusion response heatmap
# ============================================================

def standardize_species_summary(df):
    """
    Convert species summary to a uniform long table:
        cfg, species, metric, value
    """
    df = df.copy()

    rows = []

    for _, r in df.iterrows():
        cfg = r["cfg"]
        species = r["species"]

        for m in METRICS:
            possible_cols = [
                m,
                f"{m}_mean",
                f"mean_{m}",
            ]

            col = None
            for c in possible_cols:
                if c in df.columns:
                    col = c
                    break

            if col is None:
                continue

            rows.append({
                "cfg": cfg,
                "species": species,
                "metric": m,
                "value": r[col],
            })

    return pd.DataFrame(rows)


def plot_per_species_gatedfusion_delta(m3_species, m4_species):
    m3_long = standardize_species_summary(m3_species)
    m4_long = standardize_species_summary(m4_species)

    if m3_long.empty or m4_long.empty:
        print("[Skip] Per-species GatedFusion heatmap: missing species summary columns.")
        return

    # baseline per species
    base = m3_long[
        m3_long["cfg"].astype(str).str.contains("none", regex=False)
    ].copy()

    if base.empty:
        print("[Skip] Cannot find per-species none baseline.")
        return

    base = base.rename(columns={"value": "baseline_value"})
    base = base[["species", "metric", "baseline_value"]]

    gated = m4_long.copy()
    merged = gated.merge(base, on=["species", "metric"], how="left")
    merged["delta"] = merged["value"] - merged["baseline_value"]

    # summarize each gated cfg by species using balanced metrics
    selected_metrics = ["test_auc", "test_auprc", "test_mcc", "test_f1"]

    sub = merged[merged["metric"].isin(selected_metrics)].copy()
    if sub.empty:
        print("[Skip] No selected metrics for per-species GatedFusion heatmap.")
        return

    sub["cfg_label"] = sub["cfg"].map(short_cfg_label)
    sub["metric_label"] = sub["metric"].map(METRIC_LABELS)

    # Combined score = average delta over AUC/AUPRC/MCC/F1
    score = (
        sub.groupby(["species", "cfg_label"], as_index=False)
        .agg(delta_score=("delta", "mean"))
    )

    pivot = score.pivot(index="species", columns="cfg_label", values="delta_score")
    pivot = pivot.sort_index()

    # Prefer stable column order
    col_order = ["GF-LightConv", "GF-Multi-scale CNN", "GF-RC-LightConv"]
    cols = [c for c in col_order if c in pivot.columns] + [
        c for c in pivot.columns if c not in col_order
    ]
    pivot = pivot[cols]

    data = pivot.values
    vmax = np.nanmax(np.abs(data))
    vmax = max(vmax, 0.02)

    fig, ax = plt.subplots(figsize=(8.8, 5.6))

    im = ax.imshow(
        data,
        cmap="RdBu_r",
        aspect="auto",
        vmin=-vmax,
        vmax=vmax,
    )

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(
        pivot.columns,
        rotation=25,
        ha="right",
        fontsize=12.5,
        fontweight="bold",
    )

    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(
        pivot.index,
        fontsize=12.5,
        fontweight="bold",
    )

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt = "NA" if np.isnan(val) else f"{val:+.3f}"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color="black",
                path_effects=[
                    pe.withStroke(linewidth=2.4, foreground="white", alpha=0.78)
                ],
            )

    # mark best gatedfusion per species
    for i in range(data.shape[0]):
        if np.all(np.isnan(data[i, :])):
            continue
        best_j = int(np.nanargmax(data[i, :]))
        rect = Rectangle(
            (best_j - 0.5, i - 0.5),
            1,
            1,
            fill=False,
            edgecolor="black",
            linewidth=2.8,
        )
        ax.add_patch(rect)

    ax.set_title(
        "Species-dependent response to GatedFusion",
        fontsize=17,
        fontweight="bold",
        pad=16,
    )

    ax.text(
        0.0,
        1.06,
        "Score = mean Δ of AUC, AUPRC, MCC and F1 vs no-local-module baseline.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025)
    cbar.set_label("Mean Δ score", fontweight="bold")
    cbar.ax.tick_params(width=1.6, length=5)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_fig(fig, "Fig5_Model4_GatedFusion_species_response_heatmap")
    plt.close(fig)


# ============================================================
# 11. Figure 6: Model4 paired dumbbell against baseline
# ============================================================

def plot_model4_best_vs_baseline_dumbbell(m3, m4):
    base = find_baseline_row(m3)

    m4 = ensure_mean_metric_columns(m4.copy())
    m4["rank_score"] = (
        m4["mean_test_auc"]
        + m4["mean_test_auprc"]
        + m4["mean_test_mcc"]
        + m4["mean_test_f1"]
    ) / 4.0

    best = m4.sort_values("rank_score", ascending=False).iloc[0]

    metrics = MEAN_METRICS
    labels = [METRIC_LABELS[m] for m in metrics]

    base_vals = np.array([base[m] for m in metrics], dtype=float)
    best_vals = np.array([best[m] for m in metrics], dtype=float)
    delta = best_vals - base_vals

    order = np.argsort(best_vals)
    labels = [labels[i] for i in order]
    base_vals = base_vals[order]
    best_vals = best_vals[order]
    delta = delta[order]

    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.4, 6.2))

    for i in range(len(labels)):
        ax.plot(
            [base_vals[i], best_vals[i]],
            [i, i],
            color="#333333",
            linewidth=2.5,
            alpha=0.70,
            zorder=1,
        )

    ax.scatter(
        base_vals,
        y,
        s=120,
        color="#9E9E9E",
        edgecolor="white",
        linewidth=1.8,
        zorder=3,
        label="No local module",
    )

    ax.scatter(
        best_vals,
        y,
        s=170,
        color="#B2182B",
        edgecolor="white",
        linewidth=1.8,
        zorder=4,
        label=short_cfg_label(best["cfg"]),
    )

    for i, d in enumerate(delta):
        color = "#B2182B" if d >= 0 else "#2166AC"
        ax.text(
            max(base_vals[i], best_vals[i]) + 0.006,
            i,
            f"{d:+.3f}",
            va="center",
            ha="left",
            fontsize=11.5,
            fontweight="bold",
            color=color,
            path_effects=[
                pe.withStroke(linewidth=2.4, foreground="white", alpha=0.9)
            ],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=13, fontweight="bold")

    ax.set_xlabel("Mean test performance", fontweight="bold")
    ax.set_title(
        f"Best GatedFusion variant: {short_cfg_label(best['cfg'])}",
        fontsize=17,
        fontweight="bold",
        pad=16,
    )

    ax.grid(axis="x", linestyle="--", alpha=0.25, linewidth=1.0)
    clean_axis(ax)

    xmin = min(np.nanmin(base_vals), np.nanmin(best_vals)) - 0.04
    xmax = max(np.nanmax(base_vals), np.nanmax(best_vals)) + 0.08
    ax.set_xlim(max(0, xmin), min(1.0, xmax))

    leg = ax.legend(
        loc="lower right",
        fontsize=11.5,
        handletextpad=0.5,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")

    ax.text(
        0.0,
        1.04,
        "Best variant selected by average AUC/AUPRC/MCC/F1 score.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    plt.tight_layout()
    save_fig(fig, "Fig6_Model4_best_GatedFusion_vs_baseline_dumbbell")
    plt.close(fig)


# ============================================================
# 12. Main
# ============================================================

def main():
    set_nature_style()

    print("[Load] Model3 and Model4 summary files")
    m3_cfg, m4_cfg = load_cfg_summary()
    m3_species, m4_species = load_species_summary()

    combined = make_compare_table(m3_cfg, m4_cfg)

    print("[Plot] Model3 metric portrait")
    plot_model3_metric_portrait(m3_cfg)

    print("[Plot] Model3 delta lollipop")
    plot_model3_delta_lollipop(m3_cfg)

    print("[Plot] Model4 GatedFusion delta heatmap")
    plot_model4_gatedfusion_delta_heatmap(m3_cfg, m4_cfg)

    print("[Plot] Model3-Model4 trade-off bubble map")
    plot_tradeoff_map(combined)

    print("[Plot] Per-species GatedFusion response heatmap")
    plot_per_species_gatedfusion_delta(m3_species, m4_species)

    print("[Plot] Best GatedFusion vs baseline dumbbell")
    plot_model4_best_vs_baseline_dumbbell(m3_cfg, m4_cfg)

    print("\n[OK] All figures saved to:")
    print(OUTDIR.resolve())


if __name__ == "__main__":
    main()