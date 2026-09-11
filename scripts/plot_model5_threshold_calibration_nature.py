#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Model5 visualization: species-specific threshold calibration.

Model5 does NOT retrain the model.
It converts predicted ORI probabilities into final labels using
species-specific thresholds selected on the validation set.

Input directory example:
    figures_threshold_calibration/joint_species_head_rc_lightconv/select_by_val_mcc/

Expected files:
    species_thresholds_by_val_mcc.csv
    overall_comparison_by_val_mcc.csv
    predictions_test_species_threshold_by_val_mcc.csv

Optional file:
    test_metrics_by_species_species_threshold_by_val_mcc.csv

Outputs:
    figures_model5_threshold_calibration_nature/
        Fig1_species_specific_thresholds
        Fig2_overall_threshold_dependent_dumbbell
        Fig3_threshold_tradeoff_delta_bar
        Fig4_species_metric_delta_heatmap
        Fig5_precision_recall_shift_by_species
        Fig6_threshold_vs_positive_rate
"""

from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle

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


# ============================================================
# 1. Metrics
# ============================================================

RANKING_METRICS = [
    "test_auc",
    "test_auprc",
]

THRESHOLD_METRICS = [
    "test_mcc",
    "test_f1",
    "test_acc",
    "test_precision",
    "test_recall",
    "test_specificity",
]

ALL_METRICS = RANKING_METRICS + THRESHOLD_METRICS

METRIC_LABELS = {
    "test_auc": "AUC",
    "test_auprc": "AUPRC",
    "test_mcc": "MCC",
    "test_f1": "F1",
    "test_acc": "ACC",
    "test_precision": "Precision",
    "test_recall": "Recall",
    "test_specificity": "Specificity",

    "auc": "AUC",
    "auprc": "AUPRC",
    "mcc": "MCC",
    "f1": "F1",
    "acc": "ACC",
    "precision": "Precision",
    "recall": "Recall",
    "specificity": "Specificity",
}

SAVE_FORMATS = ["png", "pdf", "svg"]


# ============================================================
# 2. Style
# ============================================================

def set_nature_style():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,

        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 15,
        "font.weight": "bold",

        "axes.linewidth": 2.0,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.titlesize": 19,
        "axes.labelsize": 17,

        "xtick.labelsize": 13,
        "ytick.labelsize": 14,
        "xtick.major.width": 1.7,
        "ytick.major.width": 1.7,
        "xtick.major.size": 6,
        "ytick.major.size": 6,

        "legend.fontsize": 12,
        "legend.frameon": False,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", width=1.7, length=6)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")


def save_fig(fig, outdir: Path, name: str):
    for fmt in SAVE_FORMATS:
        fig.savefig(outdir / f"{name}.{fmt}")
    plt.close(fig)
    print(f"[SAVED] {name}.png / pdf / svg")


# ============================================================
# 3. Data helpers
# ============================================================

def find_file(calib_dir: Path, pattern: str):
    hits = sorted(calib_dir.glob(pattern))
    if not hits:
        return None
    return hits[0]


def require_file(path: Path, desc: str):
    if path is None or not path.exists():
        raise FileNotFoundError(f"Cannot find {desc}: {path}")


def detect_column(df, candidates, desc):
    for c in candidates:
        if c in df.columns:
            return c

    lower_map = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]

    raise ValueError(
        f"Cannot find {desc} column. "
        f"Tried {candidates}. Available columns: {list(df.columns)}"
    )


def compute_metrics(y_true, y_prob, threshold):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= float(threshold)).astype(int)

    out = {}

    try:
        out["test_auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["test_auc"] = np.nan

    try:
        out["test_auprc"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["test_auprc"] = np.nan

    out["test_mcc"] = float(matthews_corrcoef(y_true, y_pred))
    out["test_f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["test_acc"] = float(accuracy_score(y_true, y_pred))
    out["test_precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["test_recall"] = float(recall_score(y_true, y_pred, zero_division=0))

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["test_specificity"] = float(tn / (tn + fp + 1e-8))
    except Exception:
        out["test_specificity"] = np.nan

    return out


def get_global_threshold(overall_df):
    """
    Prefer global threshold selected on validation.
    If unavailable, use original global threshold.
    If still unavailable, fall back to 0.5.
    """
    if "strategy" not in overall_df.columns:
        return 0.5

    df = overall_df.copy()
    df["strategy"] = df["strategy"].astype(str)

    candidates = [
        "global_threshold_selected_by_val_mcc",
        "global_threshold_selected_by_val_f1",
        "global_threshold_selected_by_val_acc",
        "original_global_threshold_from_training",
    ]

    for key in candidates:
        hit = df[df["strategy"] == key]
        if not hit.empty and "threshold" in hit.columns:
            val = hit.iloc[0]["threshold"]
            if pd.notna(val):
                return float(val)

    hit = df[
        df["threshold_type"].astype(str).str.contains("global", case=False, na=False)
    ] if "threshold_type" in df.columns else pd.DataFrame()

    if not hit.empty and "threshold" in hit.columns:
        val = hit.iloc[0]["threshold"]
        if pd.notna(val):
            return float(val)

    return 0.5


def get_overall_rows(overall_df):
    """
    Return:
        global row
        species-specific row
    """
    df = overall_df.copy()
    df["strategy"] = df["strategy"].astype(str)

    species_hit = df[
        df["strategy"].str.contains("species_specific", case=False, regex=False)
        | df.get("threshold_type", pd.Series([""] * len(df))).astype(str).str.contains("species", case=False, regex=False)
    ]

    global_hit = df[
        df["strategy"].str.contains("global_threshold_selected", case=False, regex=False)
    ]

    if global_hit.empty:
        global_hit = df[
            df["strategy"].str.contains("original_global", case=False, regex=False)
        ]

    if global_hit.empty:
        global_hit = df[
            df.get("threshold_type", pd.Series([""] * len(df))).astype(str).str.contains("global", case=False, regex=False)
        ]

    if species_hit.empty:
        raise ValueError("Cannot find species-specific threshold row in overall comparison.")
    if global_hit.empty:
        raise ValueError("Cannot find global threshold row in overall comparison.")

    return global_hit.iloc[0], species_hit.iloc[0]


def normalize_species_thresholds(thresholds_df):
    df = thresholds_df.copy()

    if "Species" in df.columns and "species" not in df.columns:
        df = df.rename(columns={"Species": "species"})

    if "species" not in df.columns:
        raise ValueError("thresholds file must contain species column.")
    if "species_threshold" not in df.columns:
        raise ValueError("thresholds file must contain species_threshold column.")

    df["species"] = df["species"].astype(str)
    df["species_threshold"] = pd.to_numeric(df["species_threshold"], errors="coerce")

    return df


def load_model5_data(calib_dir: Path, optimize_metric: str):
    thresholds_path = calib_dir / f"species_thresholds_by_val_{optimize_metric}.csv"
    overall_path = calib_dir / f"overall_comparison_by_val_{optimize_metric}.csv"
    pred_test_path = calib_dir / f"predictions_test_species_threshold_by_val_{optimize_metric}.csv"
    species_metric_path = calib_dir / f"test_metrics_by_species_species_threshold_by_val_{optimize_metric}.csv"

    require_file(thresholds_path, "species thresholds")
    require_file(overall_path, "overall comparison")

    thresholds_df = normalize_species_thresholds(pd.read_csv(thresholds_path))
    overall_df = pd.read_csv(overall_path)

    pred_test_df = None
    if pred_test_path.exists():
        pred_test_df = pd.read_csv(pred_test_path)
    else:
        warnings.warn(f"Predictions file not found, some species-level plots will be skipped: {pred_test_path}")

    species_metric_df = None
    if species_metric_path.exists():
        species_metric_df = pd.read_csv(species_metric_path)

    return thresholds_df, overall_df, pred_test_df, species_metric_df


def build_overall_delta(overall_df):
    global_row, species_row = get_overall_rows(overall_df)

    rows = []
    for m in ALL_METRICS:
        if m not in overall_df.columns:
            continue

        vg = float(global_row[m])
        vs = float(species_row[m])

        rows.append({
            "metric": m,
            "metric_label": METRIC_LABELS[m],
            "global_threshold": vg,
            "species_threshold": vs,
            "delta": vs - vg,
        })

    delta = pd.DataFrame(rows)
    return delta


def build_species_delta_from_predictions(pred_df, thresholds_df, global_threshold):
    """
    Compute per-species global-threshold and species-threshold metrics
    directly from prediction probabilities.
    """
    if pred_df is None:
        return None, None

    df = pred_df.copy()

    if "Species" in df.columns and "species" not in df.columns:
        df = df.rename(columns={"Species": "species"})

    species_col = detect_column(df, ["species", "Species"], "species")
    y_col = detect_column(df, ["y_true", "label", "labels", "target", "true_label"], "true label")
    prob_col = detect_column(df, ["y_prob", "prob", "probability", "pred_prob", "score", "y_score"], "predicted probability")

    df[species_col] = df[species_col].astype(str)

    threshold_map = dict(
        zip(thresholds_df["species"].astype(str), thresholds_df["species_threshold"])
    )

    records = []

    for sp, sub in df.groupby(species_col):
        if sp not in threshold_map:
            continue

        y_true = sub[y_col].astype(int).to_numpy()
        y_prob = sub[prob_col].astype(float).to_numpy()

        m_global = compute_metrics(y_true, y_prob, global_threshold)
        m_species = compute_metrics(y_true, y_prob, threshold_map[sp])

        pos_rate = float(np.mean(y_true))
        n_test = int(len(sub))

        for metric in ALL_METRICS:
            records.append({
                "species": sp,
                "metric": metric,
                "metric_label": METRIC_LABELS[metric],
                "global_threshold_metric": m_global[metric],
                "species_threshold_metric": m_species[metric],
                "delta": m_species[metric] - m_global[metric],
                "species_threshold": threshold_map[sp],
                "global_threshold": global_threshold,
                "positive_rate": pos_rate,
                "n_test": n_test,
            })

    delta_df = pd.DataFrame(records)

    species_summary = (
        delta_df[delta_df["metric"].isin(THRESHOLD_METRICS)]
        .groupby("species", as_index=False)
        .agg(
            mean_delta_threshold_metrics=("delta", "mean"),
            species_threshold=("species_threshold", "first"),
            global_threshold=("global_threshold", "first"),
            positive_rate=("positive_rate", "first"),
            n_test=("n_test", "first"),
        )
    )

    return delta_df, species_summary


# ============================================================
# 4. Fig1: species-specific thresholds
# ============================================================

def plot_species_thresholds(thresholds_df, global_threshold, outdir):
    df = thresholds_df.copy().sort_values("species_threshold", ascending=True)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8.4, 5.4))

    ax.barh(
        y,
        df["species_threshold"],
        height=0.58,
        color="#B2182B",
        alpha=0.92,
        edgecolor="white",
        linewidth=1.4,
    )

    ax.axvline(
        global_threshold,
        color="#222222",
        linestyle="-",
        linewidth=2.0,
        label=f"Global threshold = {global_threshold:.3f}",
    )

    ax.axvline(
        0.5,
        color="#666666",
        linestyle="--",
        linewidth=1.8,
        label="Default 0.5",
    )

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(
            row["species_threshold"] + 0.012,
            i,
            f"{row['species_threshold']:.3f}",
            va="center",
            ha="left",
            fontsize=12,
            fontweight="bold",
            color="#222222",
            path_effects=[pe.withStroke(linewidth=2.3, foreground="white", alpha=0.9)],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["species"], fontweight="bold")
    ax.set_xlabel("Selected probability threshold", fontweight="bold")
    ax.set_title("Model5: species-specific decision thresholds", pad=16)

    ax.text(
        0.0,
        1.04,
        "Thresholds are selected on validation data and then applied to the test set.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    xmax = max(0.55, global_threshold, df["species_threshold"].max()) + 0.08
    ax.set_xlim(0, min(1.0, xmax))

    ax.grid(axis="x", color="#E5E5E5", linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)

    leg = ax.legend(loc="lower right", fontsize=11)
    for t in leg.get_texts():
        t.set_fontweight("bold")

    save_fig(fig, outdir, "Fig1_Model5_species_specific_thresholds")


# ============================================================
# 5. Fig2: overall threshold-dependent dumbbell
# ============================================================

def plot_overall_dumbbell(overall_delta, outdir):
    df = overall_delta[
        overall_delta["metric"].isin(THRESHOLD_METRICS)
    ].copy()

    df = df.sort_values("species_threshold", ascending=True)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8.6, 5.8))

    c_global = "#9E9E9E"
    c_species = "#B2182B"

    for i, (_, row) in enumerate(df.iterrows()):
        ax.plot(
            [row["global_threshold"], row["species_threshold"]],
            [i, i],
            color="#333333",
            linewidth=2.5,
            alpha=0.68,
            zorder=1,
        )

    ax.scatter(
        df["global_threshold"],
        y,
        s=125,
        color=c_global,
        edgecolor="white",
        linewidth=1.7,
        zorder=3,
        label="Global threshold",
    )

    ax.scatter(
        df["species_threshold"],
        y,
        s=175,
        color=c_species,
        edgecolor="white",
        linewidth=1.7,
        zorder=4,
        label="Species-specific threshold",
    )

    for i, (_, row) in enumerate(df.iterrows()):
        d = row["delta"]
        color = "#B2182B" if d >= 0 else "#2166AC"
        sign = "+" if d >= 0 else ""
        ax.text(
            max(row["global_threshold"], row["species_threshold"]) + 0.008,
            i,
            f"{sign}{d:.3f}",
            va="center",
            ha="left",
            fontsize=12,
            fontweight="bold",
            color=color,
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white", alpha=0.9)],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["metric_label"], fontweight="bold")
    ax.set_xlabel("Test performance", fontweight="bold")
    ax.set_title("Model5 changes threshold-dependent metrics", pad=16)

    ax.text(
        0.0,
        1.04,
        "AUC and AUPRC are excluded because they are ranking metrics and do not depend on a fixed threshold.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    xmin = min(df["global_threshold"].min(), df["species_threshold"].min()) - 0.05
    xmax = max(df["global_threshold"].max(), df["species_threshold"].max()) + 0.09
    ax.set_xlim(max(0, xmin), min(1.0, xmax))

    ax.grid(axis="x", color="#E5E5E5", linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)

    leg = ax.legend(loc="lower right")
    for t in leg.get_texts():
        t.set_fontweight("bold")

    save_fig(fig, outdir, "Fig2_Model5_overall_threshold_dependent_dumbbell")


# ============================================================
# 6. Fig3: delta trade-off bar
# ============================================================

def plot_tradeoff_delta_bar(overall_delta, outdir):
    df = overall_delta[
        overall_delta["metric"].isin(THRESHOLD_METRICS)
    ].copy()

    order = [
        "test_recall",
        "test_f1",
        "test_mcc",
        "test_acc",
        "test_precision",
        "test_specificity",
    ]
    df["metric"] = pd.Categorical(df["metric"], categories=order, ordered=True)
    df = df.sort_values("metric")

    x = np.arange(len(df))
    colors = ["#B2182B" if v >= 0 else "#2166AC" for v in df["delta"]]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))

    ax.bar(
        x,
        df["delta"],
        color=colors,
        alpha=0.92,
        edgecolor="white",
        linewidth=1.5,
    )

    ax.axhline(0, color="#222222", linewidth=1.8)

    for i, (_, row) in enumerate(df.iterrows()):
        val = row["delta"]
        sign = "+" if val >= 0 else ""
        va = "bottom" if val >= 0 else "top"
        y = val + 0.004 if val >= 0 else val - 0.004

        ax.text(
            i,
            y,
            f"{sign}{val:.3f}",
            ha="center",
            va=va,
            fontsize=12,
            fontweight="bold",
            color="#222222",
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white", alpha=0.9)],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        df["metric_label"],
        rotation=25,
        ha="right",
        fontweight="bold",
    )

    ax.set_ylabel("Δ performance", fontweight="bold")
    ax.set_title("Model5 threshold calibration trade-off", pad=16)

    ax.text(
        0.0,
        1.04,
        "Delta = species-specific threshold − global threshold.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    ax.grid(axis="y", color="#E5E5E5", linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)

    save_fig(fig, outdir, "Fig3_Model5_threshold_tradeoff_delta_bar")


# ============================================================
# 7. Fig4: species × metric delta heatmap
# ============================================================

def plot_species_metric_delta_heatmap(species_delta, outdir):
    if species_delta is None or species_delta.empty:
        print("[SKIP] Fig4: no species-level delta table.")
        return

    df = species_delta[species_delta["metric"].isin(THRESHOLD_METRICS)].copy()

    species_order = sorted(df["species"].unique())
    metric_order = THRESHOLD_METRICS

    pivot = (
        df.pivot(index="species", columns="metric", values="delta")
        .loc[species_order, metric_order]
    )

    arr = pivot.values
    vmax = np.nanmax(np.abs(arr))
    vmax = max(vmax, 0.05)

    fig, ax = plt.subplots(figsize=(10.8, 6.2))

    im = ax.imshow(
        arr,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        aspect="auto",
    )

    ax.set_xticks(np.arange(len(metric_order)))
    ax.set_xticklabels(
        [METRIC_LABELS[m] for m in metric_order],
        rotation=35,
        ha="right",
        fontweight="bold",
    )

    ax.set_yticks(np.arange(len(species_order)))
    ax.set_yticklabels(species_order, fontweight="bold")

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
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
                path_effects=[pe.withStroke(linewidth=2.3, foreground="white", alpha=0.82)],
            )

    # mark largest positive gain per species
    for i in range(arr.shape[0]):
        if np.all(np.isnan(arr[i])):
            continue
        best_j = int(np.nanargmax(arr[i]))
        ax.add_patch(
            Rectangle(
                (best_j - 0.5, i - 0.5),
                1,
                1,
                fill=False,
                edgecolor="black",
                linewidth=2.8,
            )
        )

    ax.set_title("Species-level effect of threshold calibration", pad=16)

    ax.text(
        0.0,
        1.045,
        "Cell values show species-specific threshold − global threshold. Black boxes mark the largest gain per species.",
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
    save_fig(fig, outdir, "Fig4_Model5_species_metric_delta_heatmap")


# ============================================================
# 8. Fig5: precision-recall shift by species
# ============================================================

def plot_precision_recall_shift(species_delta, outdir):
    if species_delta is None or species_delta.empty:
        print("[SKIP] Fig5: no species-level delta table.")
        return

    precision = species_delta[species_delta["metric"] == "test_precision"].copy()
    recall = species_delta[species_delta["metric"] == "test_recall"].copy()

    merged = precision[[
        "species",
        "global_threshold_metric",
        "species_threshold_metric",
        "species_threshold",
        "positive_rate",
        "n_test",
    ]].rename(columns={
        "global_threshold_metric": "precision_global",
        "species_threshold_metric": "precision_species",
    }).merge(
        recall[[
            "species",
            "global_threshold_metric",
            "species_threshold_metric",
        ]].rename(columns={
            "global_threshold_metric": "recall_global",
            "species_threshold_metric": "recall_species",
        }),
        on="species",
        how="inner",
    )

    if merged.empty:
        print("[SKIP] Fig5: cannot build precision-recall table.")
        return

    fig, ax = plt.subplots(figsize=(7.2, 6.4))

    size = 130 + merged["n_test"] / merged["n_test"].max() * 260

    ax.scatter(
        merged["recall_global"],
        merged["precision_global"],
        s=size,
        color="#9E9E9E",
        edgecolor="white",
        linewidth=1.7,
        alpha=0.95,
        label="Global threshold",
        zorder=3,
    )

    ax.scatter(
        merged["recall_species"],
        merged["precision_species"],
        s=size,
        color="#B2182B",
        edgecolor="white",
        linewidth=1.7,
        alpha=0.95,
        label="Species-specific threshold",
        zorder=4,
    )

    for _, row in merged.iterrows():
        ax.annotate(
            "",
            xy=(row["recall_species"], row["precision_species"]),
            xytext=(row["recall_global"], row["precision_global"]),
            arrowprops=dict(
                arrowstyle="->",
                linewidth=2.0,
                color="#333333",
                alpha=0.75,
            ),
            zorder=2,
        )

        ax.text(
            row["recall_species"] + 0.006,
            row["precision_species"] + 0.006,
            row["species"],
            fontsize=10.5,
            fontweight="bold",
            color="#222222",
            path_effects=[pe.withStroke(linewidth=2.8, foreground="white", alpha=0.9)],
        )

    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")
    ax.set_title("Model5 shifts the precision–recall operating point", pad=16)

    ax.text(
        0.0,
        1.04,
        "Arrows show how each species moves after replacing the global threshold with its calibrated threshold.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    ax.grid(axis="both", color="#E5E5E5", linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)

    leg = ax.legend(loc="lower left")
    for t in leg.get_texts():
        t.set_fontweight("bold")

    xmin = min(merged["recall_global"].min(), merged["recall_species"].min()) - 0.06
    xmax = max(merged["recall_global"].max(), merged["recall_species"].max()) + 0.08
    ymin = min(merged["precision_global"].min(), merged["precision_species"].min()) - 0.06
    ymax = max(merged["precision_global"].max(), merged["precision_species"].max()) + 0.08

    ax.set_xlim(max(0, xmin), min(1, xmax))
    ax.set_ylim(max(0, ymin), min(1, ymax))

    save_fig(fig, outdir, "Fig5_Model5_precision_recall_shift_by_species")


# ============================================================
# 9. Fig6: threshold vs positive rate
# ============================================================

def plot_threshold_vs_positive_rate(species_summary, thresholds_df, outdir):
    if species_summary is None or species_summary.empty:
        print("[SKIP] Fig6: no species summary.")
        return

    df = species_summary.copy()
    df = df.merge(
        thresholds_df[["species", "n_val", "selection_score"]]
        if {"n_val", "selection_score"}.issubset(thresholds_df.columns)
        else thresholds_df[["species"]],
        on="species",
        how="left",
    )

    fig, ax = plt.subplots(figsize=(7.6, 5.8))

    sizes = 180
    if "n_val" in df.columns:
        sizes = 130 + df["n_val"] / df["n_val"].max() * 420

    sc = ax.scatter(
        df["positive_rate"],
        df["species_threshold"],
        s=sizes,
        c=df["mean_delta_threshold_metrics"],
        cmap="RdBu_r",
        edgecolor="white",
        linewidth=1.8,
        alpha=0.95,
        zorder=3,
    )

    for _, row in df.iterrows():
        ax.text(
            row["positive_rate"] + 0.006,
            row["species_threshold"] + 0.006,
            row["species"],
            fontsize=10.5,
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2.8, foreground="white", alpha=0.9)],
        )

    ax.set_xlabel("Test positive rate", fontweight="bold")
    ax.set_ylabel("Selected threshold", fontweight="bold")
    ax.set_title("Species-specific thresholds reflect different operating points", pad=16)

    ax.text(
        0.0,
        1.04,
        "Color encodes mean Δ across threshold-dependent metrics.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    ax.grid(axis="both", color="#E5E5E5", linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Mean Δ", fontweight="bold")
    cbar.ax.tick_params(width=1.6, length=5)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    ax.set_xlim(0, min(1.0, df["positive_rate"].max() + 0.12))
    ax.set_ylim(0, min(1.0, df["species_threshold"].max() + 0.12))

    save_fig(fig, outdir, "Fig6_Model5_threshold_vs_positive_rate")


# ============================================================
# 10. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calib_dir",
        type=str,
        default="figures_threshold_calibration/joint_species_head_rc_lightconv/select_by_val_mcc",
        help="Directory containing Model5 threshold calibration CSV files.",
    )
    parser.add_argument(
        "--optimize_metric",
        type=str,
        default="mcc",
        choices=["mcc", "f1", "acc", "balanced_acc", "youden"],
        help="Validation metric used to select species-specific thresholds.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="figures_model5_threshold_calibration_nature",
        help="Output directory for figures.",
    )
    args = parser.parse_args()

    set_nature_style()

    calib_dir = Path(args.calib_dir)
    outdir = Path(args.out_dir) / calib_dir.parent.name / calib_dir.name
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Calibration dir: {calib_dir}")
    print(f"[INFO] Output dir:      {outdir}")

    thresholds_df, overall_df, pred_test_df, species_metric_df = load_model5_data(
        calib_dir,
        args.optimize_metric,
    )

    global_threshold = get_global_threshold(overall_df)
    print(f"[INFO] Global threshold: {global_threshold:.4f}")

    overall_delta = build_overall_delta(overall_df)
    overall_delta.to_csv(outdir / "model5_overall_delta_species_vs_global.csv", index=False)

    species_delta, species_summary = build_species_delta_from_predictions(
        pred_test_df,
        thresholds_df,
        global_threshold,
    )

    if species_delta is not None:
        species_delta.to_csv(outdir / "model5_species_metric_delta_vs_global.csv", index=False)

    if species_summary is not None:
        species_summary.to_csv(outdir / "model5_species_summary_delta_vs_global.csv", index=False)

    print("\n===== Overall delta: species-specific threshold vs global threshold =====")
    show_cols = [
        "metric_label",
        "global_threshold",
        "species_threshold",
        "delta",
    ]
    print(overall_delta[show_cols].to_string(index=False))

    print("\n[PLOT] Fig1 species-specific thresholds")
    plot_species_thresholds(thresholds_df, global_threshold, outdir)

    print("[PLOT] Fig2 overall threshold-dependent dumbbell")
    plot_overall_dumbbell(overall_delta, outdir)

    print("[PLOT] Fig3 threshold calibration trade-off")
    plot_tradeoff_delta_bar(overall_delta, outdir)

    print("[PLOT] Fig4 species metric delta heatmap")
    plot_species_metric_delta_heatmap(species_delta, outdir)

    print("[PLOT] Fig5 precision-recall shift")
    plot_precision_recall_shift(species_delta, outdir)

    print("[PLOT] Fig6 threshold vs positive rate")
    plot_threshold_vs_positive_rate(species_summary, thresholds_df, outdir)

    print("\n[DONE] All Model5 threshold calibration figures saved to:")
    print(outdir.resolve())


if __name__ == "__main__":
    main()