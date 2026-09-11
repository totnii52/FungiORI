#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Model5 final visualization.

Model5:
    DNABERT2 global branch
    + RC-LightConv local branch
    + species-conditioned GatedFusion
    + joint species-specific head

Main comparison:
    Baseline:
        joint_species_head_none
    Model5:
        joint_species_head_gatedfusion_rc_lightconv

Input:
    figures_joint_species_head_token_module_ablation/
        joint_species_head_token_module_cfg_summary.csv
        joint_species_head_token_module_species_summary.csv

    figures_joint_species_head_gatedfusion_ablation/
        joint_species_head_token_module_cfg_summary.csv
        joint_species_head_token_module_species_summary.csv

Output:
    figures_model5_final_gatedfusion_nature/
"""

from pathlib import Path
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

BASELINE_DIR = ROOT / "figures_joint_species_head_token_module_ablation"
MODEL5_DIR = ROOT / "figures_joint_species_head_gatedfusion_ablation"

BASELINE_CFG_CSV = BASELINE_DIR / "joint_species_head_token_module_cfg_summary.csv"
BASELINE_SPECIES_CSV = BASELINE_DIR / "joint_species_head_token_module_species_summary.csv"

MODEL5_CFG_CSV = MODEL5_DIR / "joint_species_head_token_module_cfg_summary.csv"
MODEL5_SPECIES_CSV = MODEL5_DIR / "joint_species_head_token_module_species_summary.csv"

OUTDIR = ROOT / "figures_model5_final_gatedfusion_nature"
OUTDIR.mkdir(parents=True, exist_ok=True)

SAVE_FORMATS = ["png", "pdf", "svg"]


# ============================================================
# 2. Configs and metrics
# ============================================================

BASELINE_CANDIDATES = [
    "joint_species_head_none",
    "none",
]

MODEL5_CANDIDATES = [
    "joint_species_head_gatedfusion_rc_lightconv",
    "gatedfusion_rc_lightconv",
    "GF-RC-LightConv",
]

BASELINE_NAME = "No local module"
MODEL5_NAME = "Model5: GF-RC-LightConv"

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

CORE_METRICS = [
    "mean_test_auc",
    "mean_test_auprc",
    "mean_test_mcc",
    "mean_test_f1",
]

CONFIDENCE_METRICS = [
    "mean_test_mcc",
    "mean_test_precision",
    "mean_test_specificity",
    "mean_test_auprc",
]


# ============================================================
# 3. Style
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


def save_fig(fig, name):
    for fmt in SAVE_FORMATS:
        fig.savefig(OUTDIR / f"{name}.{fmt}")
    plt.close(fig)
    print(f"[SAVED] {name}.png / pdf / svg")


# ============================================================
# 4. Data loading helpers
# ============================================================

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find file:\n  {path}\n\n"
            "Please first run the corresponding summary scripts."
        )


def normalize_metric_columns(df):
    """
    Make sure the dataframe contains:
        mean_test_auc / mean_test_auprc / ...
    or:
        test_auc / test_auprc / ...
    """
    df = df.copy()

    for m in METRICS:
        mean_m = f"mean_{m}"

        if mean_m in df.columns:
            continue

        candidates = [
            m,
            f"{m}_mean",
        ]

        for c in candidates:
            if c in df.columns:
                df[mean_m] = df[c]
                break

    missing = [m for m in MEAN_METRICS if m not in df.columns]
    if missing:
        raise ValueError(
            f"Missing metric columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    for m in MEAN_METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")

    return df


def find_cfg_row(df, candidates, desc):
    cfgs = df["cfg"].astype(str)

    for c in candidates:
        hit = df[cfgs == c]
        if not hit.empty:
            return hit.iloc[0], c

    # fallback: contains all important tokens
    if "baseline" in desc.lower():
        hit = df[cfgs.str.contains("none", case=False, regex=False)]
        if not hit.empty:
            return hit.iloc[0], str(hit.iloc[0]["cfg"])

    if "model5" in desc.lower():
        hit = df[
            cfgs.str.contains("gatedfusion", case=False, regex=False)
            & cfgs.str.contains("rc", case=False, regex=False)
            & cfgs.str.contains("lightconv", case=False, regex=False)
        ]
        if not hit.empty:
            return hit.iloc[0], str(hit.iloc[0]["cfg"])

    raise ValueError(
        f"Cannot find {desc} cfg.\n"
        f"Tried: {candidates}\n"
        f"Available cfgs:\n{sorted(df['cfg'].astype(str).unique())}"
    )


def load_cfg_data():
    require_file(BASELINE_CFG_CSV)
    require_file(MODEL5_CFG_CSV)

    base_df = pd.read_csv(BASELINE_CFG_CSV)
    m5_df = pd.read_csv(MODEL5_CFG_CSV)

    if "cfg" not in base_df.columns:
        raise ValueError(f"Missing cfg column in {BASELINE_CFG_CSV}")
    if "cfg" not in m5_df.columns:
        raise ValueError(f"Missing cfg column in {MODEL5_CFG_CSV}")

    base_df = normalize_metric_columns(base_df)
    m5_df = normalize_metric_columns(m5_df)

    base_row, base_cfg = find_cfg_row(base_df, BASELINE_CANDIDATES, "baseline")
    m5_row, m5_cfg = find_cfg_row(m5_df, MODEL5_CANDIDATES, "Model5")

    print(f"[INFO] Baseline cfg: {base_cfg}")
    print(f"[INFO] Model5 cfg:   {m5_cfg}")

    return base_row, m5_row, base_cfg, m5_cfg


def standardize_species_df(df):
    """
    Species-level summary should contain:
        cfg
        species
        test_auc / test_auprc / ...
    or:
        mean_test_auc / ...
    """
    df = df.copy()

    if "Species" in df.columns and "species" not in df.columns:
        df = df.rename(columns={"Species": "species"})

    if "species" not in df.columns:
        raise ValueError("Species summary must contain species column.")
    if "cfg" not in df.columns:
        raise ValueError("Species summary must contain cfg column.")

    # species summary is usually already per species,
    # but column names may be test_auc, not mean_test_auc.
    for m in METRICS:
        if m not in df.columns:
            mean_m = f"mean_{m}"
            alt = f"{m}_mean"
            if mean_m in df.columns:
                df[m] = df[mean_m]
            elif alt in df.columns:
                df[m] = df[alt]

    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        raise ValueError(
            f"Missing species metric columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")

    df["species"] = df["species"].astype(str)
    df["cfg"] = df["cfg"].astype(str)

    return df


def pick_species_cfg(df, candidates, desc):
    cfgs = df["cfg"].astype(str)

    for c in candidates:
        hit = df[cfgs == c]
        if not hit.empty:
            return hit.copy(), c

    if "baseline" in desc.lower():
        hit = df[cfgs.str.contains("none", case=False, regex=False)]
        if not hit.empty:
            return hit.copy(), str(hit.iloc[0]["cfg"])

    if "model5" in desc.lower():
        hit = df[
            cfgs.str.contains("gatedfusion", case=False, regex=False)
            & cfgs.str.contains("rc", case=False, regex=False)
            & cfgs.str.contains("lightconv", case=False, regex=False)
        ]
        if not hit.empty:
            return hit.copy(), str(hit.iloc[0]["cfg"])

    raise ValueError(
        f"Cannot find {desc} cfg in species summary.\n"
        f"Available cfgs:\n{sorted(df['cfg'].unique())}"
    )


def load_species_data():
    require_file(BASELINE_SPECIES_CSV)
    require_file(MODEL5_SPECIES_CSV)

    base_species = standardize_species_df(pd.read_csv(BASELINE_SPECIES_CSV))
    m5_species = standardize_species_df(pd.read_csv(MODEL5_SPECIES_CSV))

    base_pick, base_cfg = pick_species_cfg(base_species, BASELINE_CANDIDATES, "baseline")
    m5_pick, m5_cfg = pick_species_cfg(m5_species, MODEL5_CANDIDATES, "Model5")

    species_common = sorted(set(base_pick["species"]) & set(m5_pick["species"]))

    base_pick = base_pick[base_pick["species"].isin(species_common)].copy()
    m5_pick = m5_pick[m5_pick["species"].isin(species_common)].copy()

    if len(species_common) == 0:
        raise ValueError("No common species between baseline and Model5.")

    return base_pick, m5_pick, base_cfg, m5_cfg


def build_metric_delta_table(base_row, m5_row):
    rows = []

    for m in MEAN_METRICS:
        v0 = float(base_row[m])
        v1 = float(m5_row[m])
        rows.append({
            "metric": m,
            "metric_label": METRIC_LABELS[m],
            "baseline": v0,
            "model5": v1,
            "delta": v1 - v0,
            "relative_gain_percent": (v1 - v0) / v0 * 100 if abs(v0) > 1e-12 else np.nan,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTDIR / "model5_vs_baseline_metric_delta.csv", index=False)
    return df


def build_species_delta_table(base_species, m5_species):
    base_idx = base_species.set_index("species")
    m5_idx = m5_species.set_index("species")

    rows = []

    for sp in sorted(set(base_idx.index) & set(m5_idx.index)):
        for m in METRICS:
            v0 = float(base_idx.loc[sp, m])
            v1 = float(m5_idx.loc[sp, m])
            rows.append({
                "species": sp,
                "metric": m,
                "metric_label": METRIC_LABELS[m],
                "baseline": v0,
                "model5": v1,
                "delta": v1 - v0,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUTDIR / "model5_vs_baseline_species_metric_delta.csv", index=False)
    return df


# ============================================================
# 5. Fig1: overall paired dumbbell
# ============================================================

def plot_overall_dumbbell(delta_df):
    plot_df = delta_df.copy().sort_values("model5", ascending=True)
    y = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(8.5, 6.4))

    c_base = "#9E9E9E"
    c_model5 = "#B2182B"

    for i, row in plot_df.iterrows():
        yy = list(plot_df.index).index(i)
        ax.plot(
            [row["baseline"], row["model5"]],
            [yy, yy],
            color="#333333",
            linewidth=2.6,
            alpha=0.68,
            zorder=1,
        )

    ax.scatter(
        plot_df["baseline"],
        y,
        s=135,
        color=c_base,
        edgecolor="white",
        linewidth=1.8,
        zorder=3,
        label=BASELINE_NAME,
    )

    ax.scatter(
        plot_df["model5"],
        y,
        s=185,
        color=c_model5,
        edgecolor="white",
        linewidth=1.8,
        zorder=4,
        label=MODEL5_NAME,
    )

    for i, row in plot_df.iterrows():
        yy = list(plot_df.index).index(i)
        d = row["delta"]
        color = "#B2182B" if d >= 0 else "#2166AC"
        sign = "+" if d >= 0 else ""
        ax.text(
            max(row["baseline"], row["model5"]) + 0.006,
            yy,
            f"{sign}{d:.3f}",
            ha="left",
            va="center",
            fontsize=12,
            fontweight="bold",
            color=color,
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white", alpha=0.9)],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["metric_label"], fontweight="bold")
    ax.set_xlabel("Mean test performance", fontweight="bold")
    ax.set_title("Model5 final enhanced model vs robust baseline", pad=14)

    ax.text(
        0.0,
        1.04,
        "Model5 = species-conditioned GatedFusion with RC-LightConv local branch.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    xmin = min(plot_df["baseline"].min(), plot_df["model5"].min()) - 0.04
    xmax = max(plot_df["baseline"].max(), plot_df["model5"].max()) + 0.08
    ax.set_xlim(max(0, xmin), min(1.0, xmax))

    ax.grid(axis="x", color="#E5E5E5", linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)

    leg = ax.legend(loc="lower right", handletextpad=0.5)
    for t in leg.get_texts():
        t.set_fontweight("bold")

    save_fig(fig, "Fig1_Model5_vs_baseline_overall_dumbbell")


# ============================================================
# 6. Fig2: delta heatmap across species and metrics
# ============================================================

def plot_species_metric_delta_heatmap(species_delta):
    species = sorted(species_delta["species"].unique())

    data = (
        species_delta
        .pivot(index="species", columns="metric", values="delta")
        .loc[species, METRICS]
    )

    arr = data.values
    vmax = np.nanmax(np.abs(arr))
    vmax = max(vmax, 0.05)

    fig, ax = plt.subplots(figsize=(11.5, 6.2))

    im = ax.imshow(
        arr,
        cmap="RdBu_r",
        aspect="auto",
        vmin=-vmax,
        vmax=vmax,
    )

    ax.set_xticks(np.arange(len(METRICS)))
    ax.set_xticklabels(
        [METRIC_LABELS[m] for m in METRICS],
        rotation=35,
        ha="right",
        fontweight="bold",
    )

    ax.set_yticks(np.arange(len(species)))
    ax.set_yticklabels(species, fontweight="bold")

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
                fontsize=10.2,
                fontweight="bold",
                color="black",
                path_effects=[pe.withStroke(linewidth=2.3, foreground="white", alpha=0.82)],
            )

    # mark best positive metric per species
    for i in range(arr.shape[0]):
        if np.all(np.isnan(arr[i])):
            continue
        j = int(np.nanargmax(arr[i]))
        rect = Rectangle(
            (j - 0.5, i - 0.5),
            1,
            1,
            fill=False,
            edgecolor="black",
            linewidth=2.8,
        )
        ax.add_patch(rect)

    ax.set_title("Species-level response to Model5", pad=14)

    ax.text(
        0.0,
        1.045,
        "Cell values show Model5 − baseline. Black boxes mark the largest gain within each species.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Δ performance", fontweight="bold")
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")
    cbar.ax.tick_params(width=1.6, length=5)

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_fig(fig, "Fig2_Model5_species_metric_delta_heatmap")


# ============================================================
# 7. Fig3: species balanced score bar
# ============================================================

def plot_species_balanced_score(species_delta):
    df = species_delta.copy()

    core_raw = [m.replace("mean_", "") for m in CORE_METRICS]
    conf_raw = [m.replace("mean_", "") for m in CONFIDENCE_METRICS]

    score_core = (
        df[df["metric"].isin(core_raw)]
        .groupby("species", as_index=False)
        .agg(core_delta=("delta", "mean"))
    )

    score_conf = (
        df[df["metric"].isin(conf_raw)]
        .groupby("species", as_index=False)
        .agg(confidence_delta=("delta", "mean"))
    )

    score = score_core.merge(score_conf, on="species", how="left")
    score = score.sort_values("core_delta", ascending=True)

    score.to_csv(OUTDIR / "model5_species_balanced_score.csv", index=False)

    y = np.arange(len(score))

    fig, ax = plt.subplots(figsize=(8.2, 5.2))

    colors = [
        "#B2182B" if v >= 0 else "#2166AC"
        for v in score["core_delta"]
    ]

    ax.barh(
        y,
        score["core_delta"],
        height=0.58,
        color=colors,
        edgecolor="white",
        linewidth=1.5,
        alpha=0.92,
    )

    ax.axvline(0, color="#222222", linewidth=1.8)

    for i, row in score.iterrows():
        yy = list(score.index).index(i)
        val = row["core_delta"]
        sign = "+" if val >= 0 else ""
        ha = "left" if val >= 0 else "right"
        x = val + 0.002 if val >= 0 else val - 0.002
        ax.text(
            x,
            yy,
            f"{sign}{val:.3f}",
            va="center",
            ha=ha,
            fontsize=12,
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2.3, foreground="white", alpha=0.9)],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(score["species"], fontweight="bold")
    ax.set_xlabel("Mean Δ of AUC / AUPRC / MCC / F1", fontweight="bold")
    ax.set_title("Model5 balanced gain by species", pad=14)

    ax.text(
        0.0,
        1.04,
        "Positive values indicate species-level improvement over the no-local-module baseline.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    ax.grid(axis="x", color="#E5E5E5", linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)

    max_abs = max(abs(score["core_delta"].min()), abs(score["core_delta"].max()))
    max_abs = max(max_abs, 0.03)
    ax.set_xlim(-max_abs * 1.25, max_abs * 1.25)

    save_fig(fig, "Fig3_Model5_species_balanced_score_bar")


# ============================================================
# 8. Fig4: precision-recall-specificity trade-off
# ============================================================

def plot_confidence_tradeoff(delta_df):
    plot_metrics = [
        "mean_test_mcc",
        "mean_test_precision",
        "mean_test_specificity",
        "mean_test_recall",
        "mean_test_f1",
    ]

    sub = delta_df[delta_df["metric"].isin(plot_metrics)].copy()
    sub["metric"] = pd.Categorical(sub["metric"], categories=plot_metrics, ordered=True)
    sub = sub.sort_values("metric")

    x = np.arange(len(sub))

    fig, ax = plt.subplots(figsize=(8.6, 5.2))

    colors = [
        "#B2182B" if v >= 0 else "#2166AC"
        for v in sub["delta"]
    ]

    ax.bar(
        x,
        sub["delta"],
        color=colors,
        edgecolor="white",
        linewidth=1.5,
        alpha=0.92,
    )

    ax.axhline(0, color="#222222", linewidth=1.8)

    for i, row in enumerate(sub.itertuples()):
        val = row.delta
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
            path_effects=[pe.withStroke(linewidth=2.3, foreground="white", alpha=0.9)],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [METRIC_LABELS[m] for m in sub["metric"]],
        rotation=25,
        ha="right",
        fontweight="bold",
    )

    ax.set_ylabel("Δ performance", fontweight="bold")
    ax.set_title("Model5 shifts toward high-confidence discrimination", pad=14)

    ax.text(
        0.0,
        1.04,
        "Model5 improves reliability-related metrics while recall may decline.",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#555555",
    )

    ax.grid(axis="y", color="#E5E5E5", linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)

    save_fig(fig, "Fig4_Model5_confidence_tradeoff_bar")


# ============================================================
# 9. Fig5: radar chart
# ============================================================

def plot_model5_radar(delta_df):
    df = delta_df.copy()

    labels = df["metric_label"].tolist()
    baseline = df["baseline"].to_numpy(dtype=float)
    model5 = df["model5"].to_numpy(dtype=float)

    # close polygon
    labels_closed = labels + [labels[0]]
    baseline_closed = np.concatenate([baseline, [baseline[0]]])
    model5_closed = np.concatenate([model5, [model5[0]]])

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])

    fig = plt.figure(figsize=(7.2, 7.2))
    ax = plt.subplot(111, polar=True)

    ax.plot(
        angles_closed,
        baseline_closed,
        linewidth=2.5,
        color="#9E9E9E",
        label=BASELINE_NAME,
    )
    ax.fill(
        angles_closed,
        baseline_closed,
        color="#9E9E9E",
        alpha=0.13,
    )

    ax.plot(
        angles_closed,
        model5_closed,
        linewidth=3.0,
        color="#B2182B",
        label=MODEL5_NAME,
    )
    ax.fill(
        angles_closed,
        model5_closed,
        color="#B2182B",
        alpha=0.15,
    )

    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=12.5, fontweight="bold")

    ymin = max(0.45, min(baseline.min(), model5.min()) - 0.05)
    ymax = min(1.0, max(baseline.max(), model5.max()) + 0.06)
    ax.set_ylim(ymin, ymax)

    ax.set_yticklabels([])
    ax.grid(linewidth=1.0, alpha=0.35)

    ax.set_title(
        "Model5 performance profile",
        fontsize=19,
        fontweight="bold",
        pad=25,
    )

    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        fontsize=12,
        frameon=False,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")

    save_fig(fig, "Fig5_Model5_radar_profile")


# ============================================================
# 10. Main
# ============================================================

def main():
    set_nature_style()

    print("[LOAD] cfg-level summaries")
    base_row, m5_row, base_cfg, m5_cfg = load_cfg_data()

    print("[LOAD] species-level summaries")
    base_species, m5_species, _, _ = load_species_data()

    metric_delta = build_metric_delta_table(base_row, m5_row)
    species_delta = build_species_delta_table(base_species, m5_species)

    print("\n===== Model5 vs baseline metric delta =====")
    print(metric_delta[[
        "metric_label",
        "baseline",
        "model5",
        "delta",
        "relative_gain_percent",
    ]].to_string(index=False))

    print("\n[PLOT] Fig1 overall dumbbell")
    plot_overall_dumbbell(metric_delta)

    print("[PLOT] Fig2 species-metric delta heatmap")
    plot_species_metric_delta_heatmap(species_delta)

    print("[PLOT] Fig3 species balanced score")
    plot_species_balanced_score(species_delta)

    print("[PLOT] Fig4 confidence trade-off")
    plot_confidence_tradeoff(metric_delta)

    print("[PLOT] Fig5 radar profile")
    plot_model5_radar(metric_delta)

    print("\n[DONE] All Model5 figures saved to:")
    print(OUTDIR.resolve())


if __name__ == "__main__":
    main()