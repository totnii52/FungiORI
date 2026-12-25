#!/usr/bin/env python3
"""Replot Supplementary Fig. S1c from the archived 44-window scan.

The stars identify inputs in the final model configuration. Neither the
validation curve nor the test curve determines the positions of the stars.
"""
import yaml
import matplotlib
matplotlib.use("Agg")
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager


# ============================================================
# Basic settings
# ============================================================
SPECIES_ORDER = [
    "GR00070001",
    "GR00070002",
    "GR00070003",
    "GR00070004",
    "GR00070005",
]

ROOT = Path(__file__).resolve().parents[1]
SCAN = ROOT / "results/figure_source_tables/window_scan"
SPECIES_NAME_MAP = dict(zip(SPECIES_ORDER, [
    "P. pastoris", "S. cerevisiae", "C. glabrata", "S. pombe", "K. lactis"
]))
NEG_STRATEGY = "near_only"

# ============================================================
# Publication style
# ============================================================
def choose_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]:
        if font in available:
            return font
    return "DejaVu Sans"


def set_nature_style():
    plt.rcParams.update({
        "font.family": choose_font(),
        "font.size": 16,
        "font.weight": "bold",

        "axes.labelsize": 19,
        "axes.labelweight": "bold",
        "axes.titlesize": 20,
        "axes.titleweight": "bold",
        "axes.linewidth": 1.9,

        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "xtick.major.size": 6.0,
        "ytick.major.size": 6.0,

        "legend.fontsize": 14,
        "figure.titlesize": 23,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
    })


def pretty_species(sp):
    return SPECIES_NAME_MAP.get(sp, sp)


# ============================================================
# Data loading
# ============================================================
def load_summary(summary_csv):
    df = pd.read_csv(summary_csv)

    required_cols = [
        "neg_strategy",
        "species",
        "length",
        "train_auc_mean",
        "val_auc_mean",
        "test_auc_mean",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df = df[df["neg_strategy"].astype(str) == NEG_STRATEGY].copy()
    df = df[df["species"].isin(SPECIES_ORDER)].copy()

    if df.empty:
        raise RuntimeError(f"No records found for neg_strategy={NEG_STRATEGY}")

    df["length"] = df["length"].astype(int)
    df["species_order"] = df["species"].map({s: i for i, s in enumerate(SPECIES_ORDER)})
    df = df.sort_values(["species_order", "length"]).reset_index(drop=True)

    for col in ["train_auc_std", "val_auc_std", "test_auc_std"]:
        if col not in df.columns:
            df[col] = np.nan

    if "val_mcc_mean" not in df.columns:
        df["val_mcc_mean"] = np.nan

    return df

def inputs_used(df):
    """Require the complete grid and exactly one recorded point per input."""
    grid = pd.read_csv(ROOT / "configs/model0_custom_windows_near_only.tsv", sep="\t")
    key = ["species", "length"]
    if (df.duplicated(key).any() or len(df) != len(grid) or
            len(df.merge(grid, on=key, validate="one_to_one")) != len(grid)):
        raise ValueError("Expected one row per candidate in the released window grid")
    for metric in ("train_auc_mean", "val_auc_mean", "test_auc_mean"):
        if not df[metric].between(0, 1).all():
            raise ValueError(f"Missing or invalid {metric}")
    with (ROOT / "configs/final_model.yaml").open(encoding="utf-8") as src:
        lengths = yaml.safe_load(src)["species_windows_bp"]
    if set(lengths) != set(SPECIES_ORDER):
        raise ValueError("Species mismatch in final_model.yaml")
    used = df[df.length == df.species.map(lengths)].copy()
    if len(used) != len(lengths):
        raise ValueError("A configured length is missing from the scan")
    return used


def add_used_window_band(ax, x_values, used_len):
    x = np.asarray(x_values)

    if used_len not in x:
        return

    if len(x) == 1:
        ax.axvline(used_len, color="#BDBDBD", linewidth=2.0, alpha=0.25, zorder=0)
        return

    idx = np.where(x == used_len)[0][0]

    if idx == 0:
        half_width = abs(x[1] - x[0]) * 0.35
    elif idx == len(x) - 1:
        half_width = abs(x[-1] - x[-2]) * 0.35
    else:
        half_width = min(
            abs(x[idx] - x[idx - 1]),
            abs(x[idx + 1] - x[idx]),
        ) * 0.35

    ax.axvspan(
        used_len - half_width,
        used_len + half_width,
        color="#BDBDBD",
        alpha=0.18,
        zorder=0,
    )


def plot_auc_lines_on_axis(ax, sub, used_row, title=None, show_legend=False):
    colors = {
        "train": "#2E4057",   # deep slate blue
        "val": "#2166AC",     # Nature-like blue
        "test": "#D55E00",    # orange-red
    }

    markers = {
        "train": "^",
        "val": "o",
        "test": "s",
    }

    labels = {
        "train": "Train AUC",
        "val": "Validation AUC",
        "test": "Test AUC",
    }

    x = sub["length"].to_numpy(dtype=int)
    used_len = int(used_row["length"])

    add_used_window_band(ax, x, used_len)

    for split in ["train", "val", "test"]:
        y_col = f"{split}_auc_mean"
        e_col = f"{split}_auc_std"

        y = sub[y_col].to_numpy(dtype=float)
        e = sub[e_col].fillna(0).to_numpy(dtype=float)

        ax.plot(
            x,
            y,
            color=colors[split],
            marker=markers[split],
            markersize=9.0,
            linewidth=3.2,
            label=labels[split],
            zorder=3,
        )

        if np.any(e > 0):
            ax.errorbar(
                x,
                y,
                yerr=e,
                fmt="none",
                ecolor=colors[split],
                elinewidth=1.3,
                capsize=3.5,
                alpha=0.85,
                zorder=2,
            )

    # Star on validation AUC at input length used
    row_used = sub[sub["length"] == used_len]

    if not row_used.empty:
        y_used = float(row_used.iloc[0]["val_auc_mean"])

        ax.scatter(
            [used_len],
            [y_used],
            s=360,
            marker="*",
            label="Input length used",
            color="#F6C85F",
            edgecolor="black",
            linewidth=1.3,
            zorder=6,
        )

        ax.text(
            used_len,
            (y_used + 0.044 if sub.iloc[0]["species"] in ("GR00070002", "GR00070003") else y_used - 0.082),
            f"L={used_len}",
            ha="center",
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.83, pad=0.6),
            fontsize=13,
            fontweight="bold",
            zorder=7,
        )

    ax.set_xlabel("Candidate window length (bp)")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.45, 1.02)

    if title is not None:
        ax.set_title(title, pad=12, fontweight="bold", fontstyle="italic")

    ax.grid(axis="y", linestyle="--", linewidth=0.85, alpha=0.32)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if show_legend:
        ax.legend(
            frameon=False,
            loc="lower right",
            handlelength=2.2,
            borderaxespad=0.2,
        )


# ============================================================
# Per-species figures
# ============================================================
def plot_each_species(df, used, output_dir):
    set_nature_style()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for sp in SPECIES_ORDER:
        sub = df[df["species"] == sp].sort_values("length").copy()
        used_row_df = used[used["species"] == sp]

        if sub.empty or used_row_df.empty:
            print(f"[WARN] Missing data for {sp}; skipped.")
            continue

        used_row = used_row_df.iloc[0]

        fig, ax = plt.subplots(figsize=(10.8, 7.4))

        title = pretty_species(sp)

        plot_auc_lines_on_axis(
            ax=ax,
            sub=sub,
            used_row=used_row,
            title=title,
            show_legend=True,
        )

        fig.tight_layout()

        out_base = output_dir / f"{sp}_AUC_window_scan"

        fig.savefig(f"{out_base}.png", dpi=350, bbox_inches="tight")
        fig.savefig(f"{out_base}.pdf", bbox_inches="tight")

        plt.close(fig)

        print(f"[OK] saved: {out_base}.png")
        print(f"[OK] saved: {out_base}.pdf")


# ============================================================
# Combined overview figure
# ============================================================
def plot_overview(df, used, output_dir):
    set_nature_style()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.5))
    axes = axes.flatten()

    for i, sp in enumerate(SPECIES_ORDER):
        ax = axes[i]

        sub = df[df["species"] == sp].sort_values("length").copy()
        used_row_df = used[used["species"] == sp]

        if sub.empty or used_row_df.empty:
            ax.axis("off")
            continue

        plot_auc_lines_on_axis(
            ax=ax,
            sub=sub,
            used_row=used_row_df.iloc[0],
            title=pretty_species(sp),
            show_legend=False,
        )

    # legend panel
    axes[-1].axis("off")

    handles = [
        Line2D([0], [0], color="#2E4057", marker="^", linewidth=3.2, markersize=9.0, label="Train AUC"),
        Line2D([0], [0], color="#2166AC", marker="o", linewidth=3.2, markersize=9.0, label="Validation AUC"),
        Line2D([0], [0], color="#D55E00", marker="s", linewidth=3.2, markersize=9.0, label="Test AUC"),
        Line2D([0], [0], color="#F6C85F", marker="*", linewidth=0, markersize=18,
               markeredgecolor="black", label="Input length used"),
    ]

    axes[-1].legend(
        handles=handles,
        frameon=False,
        loc="center",
        fontsize=15,
    )

    fig.tight_layout()

    out_base = output_dir / "All_species_AUC_window_scan_overview"

    fig.savefig(f"{out_base}.png", dpi=350, bbox_inches="tight")
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight")

    plt.close(fig)

    print(f"[OK] saved: {out_base}.png")
    print(f"[OK] saved: {out_base}.pdf")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--summary_csv",
        type=str,
        default=str(SCAN / "model0_window_scan_summary_by_window.csv"),
        help="Summary-by-window CSV from custom-window Model0 full evaluation.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="figures/reproduced/S1c",
        help="Output directory for AUC figures.",
    )

    parser.add_argument(
        "--no_overview",
        action="store_true",
        help="Do not generate all-species overview figure.",
    )

    parser.add_argument("--overview-only", action="store_true", help="Only render the S1c composite.")
    args = parser.parse_args()
    if args.overview_only and args.no_overview:
        parser.error("Choose either --overview-only or --no_overview")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_summary(args.summary_csv)
    used = inputs_used(df)

    used_csv = output_dir / "input_lengths_used.csv"
    used.to_csv(used_csv, index=False)

    print("\n===== INPUT LENGTHS USED IN THE JOINT MODELS =====")
    show_cols = [
        "species",
        "length",
        "n",
        "train_auc_mean",
        "val_auc_mean",
        "test_auc_mean",
        "val_mcc_mean",
        "test_mcc_mean",
    ]
    show_cols = [c for c in show_cols if c in used.columns]
    print(used[show_cols].to_string(index=False))
    print(f"\n[OK] wrote: {used_csv}")

    if not args.overview_only:
        plot_each_species(df, used, output_dir)

    if not args.no_overview:
        plot_overview(df, used, output_dir)

    print(f"\n[OK] All AUC figures saved under: {output_dir}")


if __name__ == "__main__":
    main()