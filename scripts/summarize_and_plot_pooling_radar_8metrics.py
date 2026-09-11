#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Summarize pooling ablation results and plot 8-metric radar charts.

Metrics:
    AUC
    AUPRC
    MCC
    F1
    ACC
    Precision
    Recall / Sensitivity
    Specificity

Example:
    python scripts/summarize_and_plot_pooling_radar_8metrics.py \
        --model0_root outputs_model0_dnabert2_custom_windows_full_eval \
        --ablation_root outputs_model2_pooling_ablation \
        --output_dir figures_pooling_ablation_8metrics
"""

import re
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Species-specific best window lengths
# Make sure these lengths were selected by validation results,
# not by test-set performance.
# ============================================================

MANUAL_BEST_OVERRIDE = {
    "GR00070001": 1000,
    "GR00070002": 1000,
    "GR00070003": 200,
    "GR00070004": 800,
    "GR00070005": 400,
}

SPECIES_ORDER = list(MANUAL_BEST_OVERRIDE.keys())


# ============================================================
# Figure style: clean, high-resolution, journal-like
# ============================================================

def set_nature_cell_style():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],

        "font.size": 17,
        "font.weight": "bold",

        "axes.labelsize": 20,
        "axes.labelweight": "bold",
        "axes.titlesize": 22,
        "axes.titleweight": "bold",
        "axes.linewidth": 2.0,

        "xtick.labelsize": 15,
        "ytick.labelsize": 14,

        "legend.fontsize": 14,
        "legend.frameon": False,

        "lines.linewidth": 3.0,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",

        "savefig.dpi": 600,
        "savefig.bbox": "tight",
    })


# Colorblind-friendly colors
PALETTE = {
    "Mean pooling": "#4D4D4D",
    "Max pooling": "#0072B2",
    "First-token pooling": "#E69F00",
    "Attention pooling": "#D55E00",
    "MultiPool": "#009E73",

    "Attention + LoRA": "#CC79A7",
    "MultiPool + LoRA": "#56B4E9",
    "First-token + LoRA": "#999999",
    "Max + LoRA": "#332288",
}


# ============================================================
# Config display order
# ============================================================

FULLFT_POOLING_ORDER = [
    "mean_fullft_Model0",
    "max_fullft",
    "first_fullft",
    "attention_fullft",
    "multipool_fullft",
]

FULLFT_LABEL_MAP = {
    "mean_fullft_Model0": "Mean pooling",
    "max_fullft": "Max pooling",
    "first_fullft": "First-token pooling",
    "attention_fullft": "Attention pooling",
    "multipool_fullft": "MultiPool",
}

LORA_ORDER = [
    "max_lora_Wqkv_lr1e-4_r16_a32_d005",
    "first_lora_Wqkv_lr1e-4_r16_a32_d005",
    "attention_lora_Wqkv_lr1e-4_r16_a32_d005",
    "multipool_lora_Wqkv_lr1e-4_r16_a32_d005",
]

LORA_LABEL_MAP = {
    "max_lora_Wqkv_lr1e-4_r16_a32_d005": "Max + LoRA",
    "first_lora_Wqkv_lr1e-4_r16_a32_d005": "First-token + LoRA",
    "attention_lora_Wqkv_lr1e-4_r16_a32_d005": "Attention + LoRA",
    "multipool_lora_Wqkv_lr1e-4_r16_a32_d005": "MultiPool + LoRA",
}


# ============================================================
# Eight radar metrics
# ============================================================

RADAR_METRIC_COLS = [
    "mean_test_auc",
    "mean_test_auprc",
    "mean_test_mcc",
    "mean_test_f1",
    "mean_test_acc",
    "mean_test_precision",
    "mean_test_recall",
    "mean_test_specificity",
]

RADAR_METRIC_LABELS = {
    "mean_test_auc": "AUC",
    "mean_test_auprc": "AUPRC",
    "mean_test_mcc": "MCC",
    "mean_test_f1": "F1",
    "mean_test_acc": "ACC",
    "mean_test_precision": "Precision",
    "mean_test_recall": "Recall /\nSensitivity",
    "mean_test_specificity": "Specificity",
}


# ============================================================
# Utility functions
# ============================================================

def flatten_dict(d, parent=""):
    out = {}
    if not isinstance(d, dict):
        return out

    for k, v in d.items():
        nk = f"{parent}.{k}" if parent else str(k)
        if isinstance(v, dict):
            out.update(flatten_dict(v, nk))
        else:
            out[nk] = v

    return out


def norm(x):
    return str(x).lower().replace("-", "_").replace(".", "_").replace(" ", "_")


def get_metric(flat, names):
    """
    Flexible metric extraction from flattened final_metrics.json.
    It first tries exact normalized key matching, then substring matching.
    """
    tmp = {norm(k): v for k, v in flat.items()}

    for n in names:
        nn = norm(n)
        if nn in tmp:
            return tmp[nn]

    for k, v in tmp.items():
        for n in names:
            nn = norm(n)
            if nn in k:
                return v

    return np.nan


def safe_float(x):
    try:
        if pd.isna(x):
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def safe_div(a, b):
    a = safe_float(a)
    b = safe_float(b)

    if pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan

    return a / b


def parse_species_length_seed(path):
    text = str(path)

    sp = None
    L = None
    seed = None

    m = re.search(r"(GR\d+)", text)
    if m:
        sp = m.group(1)

    m = re.search(r"(?:^|[/_])L(\d+)(?:[/_]|$)", text)
    if m:
        L = int(m.group(1))

    m = re.search(r"(?:^|[/_])seed[_-]?(\d+)(?:[/_]|$)", text)
    if m:
        seed = int(m.group(1))

    return sp, L, seed


# ============================================================
# Read metrics
# ============================================================

def read_metrics(fp, cfg):
    fp = Path(fp)

    with open(fp, "r", encoding="utf-8") as f:
        m = json.load(f)

    flat = flatten_dict(m)
    sp, L, seed = parse_species_length_seed(fp)

    # ---- Basic metrics ----
    test_auc = get_metric(flat, [
        "test.auc", "test_auc", "auc",
        "test.roc_auc", "test_roc_auc", "roc_auc",
    ])

    test_auprc = get_metric(flat, [
        "test.auprc", "test_auprc", "auprc",
        "test.pr_auc", "test_pr_auc", "pr_auc",
        "test.average_precision", "test_average_precision",
        "average_precision",
    ])

    test_mcc = get_metric(flat, [
        "test.mcc", "test_mcc", "mcc",
        "test.matthews_corrcoef", "test_matthews_corrcoef",
    ])

    test_f1 = get_metric(flat, [
        "test.f1", "test_f1", "f1",
        "test.f1_score", "test_f1_score",
    ])

    test_acc = get_metric(flat, [
        "test.acc", "test_acc", "acc",
        "test.accuracy", "test_accuracy", "accuracy",
    ])

    test_precision = get_metric(flat, [
        "test.precision", "test_precision", "precision",
        "test.prec", "test_prec", "prec",
        "test.ppv", "test_ppv", "ppv",
    ])

    test_recall = get_metric(flat, [
        "test.recall", "test_recall", "recall",
        "test.sensitivity", "test_sensitivity", "sensitivity",
        "test.tpr", "test_tpr", "tpr",
    ])

    test_specificity = get_metric(flat, [
        "test.specificity", "test_specificity", "specificity",
        "test.tnr", "test_tnr", "tnr",
    ])

    # ---- Confusion matrix values, if available ----
    tp = get_metric(flat, [
        "test.tp", "test_tp", "tp",
        "test.confusion_matrix.tp", "confusion_matrix.tp",
    ])

    tn = get_metric(flat, [
        "test.tn", "test_tn", "tn",
        "test.confusion_matrix.tn", "confusion_matrix.tn",
    ])

    fp_ = get_metric(flat, [
        "test.fp", "test_fp", "fp",
        "test.confusion_matrix.fp", "confusion_matrix.fp",
    ])

    fn = get_metric(flat, [
        "test.fn", "test_fn", "fn",
        "test.confusion_matrix.fn", "confusion_matrix.fn",
    ])

    tp = safe_float(tp)
    tn = safe_float(tn)
    fp_ = safe_float(fp_)
    fn = safe_float(fn)

    has_cm = all(pd.notna(x) for x in [tp, tn, fp_, fn])

    # ---- Derive threshold-based metrics if not directly saved ----
    if has_cm:
        if pd.isna(safe_float(test_acc)):
            test_acc = safe_div(tp + tn, tp + tn + fp_ + fn)

        if pd.isna(safe_float(test_precision)):
            test_precision = safe_div(tp, tp + fp_)

        if pd.isna(safe_float(test_recall)):
            test_recall = safe_div(tp, tp + fn)

        if pd.isna(safe_float(test_specificity)):
            test_specificity = safe_div(tn, tn + fp_)

        if pd.isna(safe_float(test_f1)):
            precision = safe_float(test_precision)
            recall = safe_float(test_recall)
            test_f1 = safe_div(2 * precision * recall, precision + recall)

        if pd.isna(safe_float(test_mcc)):
            numerator = tp * tn - fp_ * fn
            denominator = np.sqrt((tp + fp_) * (tp + fn) * (tn + fp_) * (tn + fn))
            test_mcc = safe_div(numerator, denominator)

    return {
        "cfg": cfg,
        "species": sp if sp is not None else m.get("species"),
        "length": L if L is not None else m.get("length"),
        "seed": seed if seed is not None else m.get("seed"),
        "path": str(fp),
        "pooling": m.get("pooling", cfg),
        "use_lora": m.get("use_lora", False),

        "best_epoch": m.get("best_epoch"),
        "best_threshold": m.get("best_threshold"),

        "val_auc": get_metric(flat, ["val.auc", "val_auc"]),
        "val_mcc": get_metric(flat, ["val.mcc", "val_mcc"]),
        "val_f1": get_metric(flat, ["val.f1", "val_f1"]),

        "test_auc": test_auc,
        "test_auprc": test_auprc,
        "test_mcc": test_mcc,
        "test_f1": test_f1,
        "test_acc": test_acc,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_specificity": test_specificity,

        "test_tp": tp,
        "test_tn": tn,
        "test_fp": fp_,
        "test_fn": fn,
    }


def collect_model0(model0_root):
    rows = []
    root = Path(model0_root)

    for fp in sorted(root.glob("**/final_metrics.json")):
        rows.append(read_metrics(fp, cfg="mean_fullft_Model0"))

    return pd.DataFrame(rows)


def collect_ablation(ablation_root):
    rows = []
    root = Path(ablation_root)

    for fp in sorted(root.glob("**/final_metrics.json")):
        try:
            rel = fp.relative_to(root)
            cfg = rel.parts[0]
        except Exception:
            cfg = "unknown"

        rows.append(read_metrics(fp, cfg=cfg))

    return pd.DataFrame(rows)


def filter_manual_best(df):
    keep = []

    for _, r in df.iterrows():
        sp = str(r["species"])
        L = r["length"]

        if sp not in MANUAL_BEST_OVERRIDE:
            continue

        if pd.isna(L):
            continue

        if int(L) != int(MANUAL_BEST_OVERRIDE[sp]):
            continue

        keep.append(r)

    return pd.DataFrame(keep)


# ============================================================
# Summarization
# ============================================================

def summarize(df):
    df = df.copy()

    numeric_cols = [
        "val_auc",
        "val_mcc",
        "val_f1",
        "test_auc",
        "test_auprc",
        "test_mcc",
        "test_f1",
        "test_acc",
        "test_precision",
        "test_recall",
        "test_specificity",
    ]

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["val_test_auc_gap"] = (df["val_auc"] - df["test_auc"]).abs()
    df["val_test_mcc_gap"] = (df["val_mcc"] - df["test_mcc"]).abs()

    species_summary = (
        df.groupby(["cfg", "species", "length"], as_index=False)
        .agg(
            n=("test_auc", "count"),

            val_auc_mean=("val_auc", "mean"),
            val_auc_std=("val_auc", "std"),
            val_mcc_mean=("val_mcc", "mean"),
            val_mcc_std=("val_mcc", "std"),
            val_f1_mean=("val_f1", "mean"),
            val_f1_std=("val_f1", "std"),

            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),

            test_auprc_mean=("test_auprc", "mean"),
            test_auprc_std=("test_auprc", "std"),

            test_mcc_mean=("test_mcc", "mean"),
            test_mcc_std=("test_mcc", "std"),

            test_f1_mean=("test_f1", "mean"),
            test_f1_std=("test_f1", "std"),

            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),

            test_precision_mean=("test_precision", "mean"),
            test_precision_std=("test_precision", "std"),

            test_recall_mean=("test_recall", "mean"),
            test_recall_std=("test_recall", "std"),

            test_specificity_mean=("test_specificity", "mean"),
            test_specificity_std=("test_specificity", "std"),

            val_test_auc_gap_mean=("val_test_auc_gap", "mean"),
            val_test_auc_gap_std=("val_test_auc_gap", "std"),
            val_test_mcc_gap_mean=("val_test_mcc_gap", "mean"),
            val_test_mcc_gap_std=("val_test_mcc_gap", "std"),
        )
    )

    cfg_summary = (
        species_summary.groupby("cfg", as_index=False)
        .agg(
            n_species=("species", "count"),

            mean_test_auc=("test_auc_mean", "mean"),
            std_species_test_auc=("test_auc_mean", "std"),

            mean_test_auprc=("test_auprc_mean", "mean"),
            std_species_test_auprc=("test_auprc_mean", "std"),

            mean_test_mcc=("test_mcc_mean", "mean"),
            std_species_test_mcc=("test_mcc_mean", "std"),

            mean_test_f1=("test_f1_mean", "mean"),
            std_species_test_f1=("test_f1_mean", "std"),

            mean_test_acc=("test_acc_mean", "mean"),
            std_species_test_acc=("test_acc_mean", "std"),

            mean_test_precision=("test_precision_mean", "mean"),
            std_species_test_precision=("test_precision_mean", "std"),

            mean_test_recall=("test_recall_mean", "mean"),
            std_species_test_recall=("test_recall_mean", "std"),

            mean_test_specificity=("test_specificity_mean", "mean"),
            std_species_test_specificity=("test_specificity_mean", "std"),

            mean_val_test_auc_gap=("val_test_auc_gap_mean", "mean"),
            mean_val_test_mcc_gap=("val_test_mcc_gap_mean", "mean"),
        )
    )

    return species_summary, cfg_summary


# ============================================================
# Radar plotting
# ============================================================

def prepare_radar_df(cfg_summary, include_lora=False):
    cfg_summary = cfg_summary.copy()

    order = FULLFT_POOLING_ORDER.copy()
    label_map = FULLFT_LABEL_MAP.copy()

    if include_lora:
        order += LORA_ORDER
        label_map.update(LORA_LABEL_MAP)

    rows = []

    for cfg in order:
        sub = cfg_summary[cfg_summary["cfg"] == cfg]

        if sub.empty:
            print(f"[WARN] Missing config in cfg_summary: {cfg}")
            continue

        r = sub.iloc[0].copy()
        r["plot_label"] = label_map.get(cfg, cfg)
        rows.append(r)

    if not rows:
        raise RuntimeError("No selected configs found for radar plot.")

    radar_df = pd.DataFrame(rows)

    missing_cols = [c for c in RADAR_METRIC_COLS if c not in radar_df.columns]
    if missing_cols:
        raise RuntimeError(
            "Missing required radar metric columns: "
            + ", ".join(missing_cols)
        )

    for c in RADAR_METRIC_COLS:
        radar_df[c] = pd.to_numeric(radar_df[c], errors="coerce")

    bad = radar_df[["plot_label"] + RADAR_METRIC_COLS].copy()
    bad_mask = bad[RADAR_METRIC_COLS].isna().any(axis=1)

    if bad_mask.any():
        print("\n[ERROR] Some selected configs have missing metrics:")
        print(bad.loc[bad_mask].to_string(index=False))
        raise RuntimeError(
            "Missing values found in radar metrics. "
            "Please check whether ACC, Precision, Recall, and Specificity "
            "were saved in final_metrics.json or can be derived from TP/TN/FP/FN."
        )

    return radar_df


def plot_radar(
    radar_df,
    out_base,
    title,
    rmin=0.45,
    rmax=1.00,
    rticks=None,
):
    metric_cols = RADAR_METRIC_COLS
    labels = [RADAR_METRIC_LABELS[c] for c in metric_cols]

    n_metrics = len(metric_cols)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(
        figsize=(9.2, 8.8),
        subplot_kw={"polar": True},
    )

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)

    for tick in ax.get_xticklabels():
        tick.set_fontsize(16)
        tick.set_fontweight("bold")

    ax.set_ylim(rmin, rmax)

    if rticks is None:
        rticks = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]

    ax.set_yticks(rticks)
    ax.set_yticklabels([f"{x:.2f}" for x in rticks])

    for tick in ax.get_yticklabels():
        tick.set_fontsize(12)
        tick.set_fontweight("bold")

    ax.yaxis.grid(True, linewidth=1.25, alpha=0.45)
    ax.xaxis.grid(True, linewidth=1.25, alpha=0.45)
    ax.spines["polar"].set_linewidth(2.0)

    for _, row in radar_df.iterrows():
        name = row["plot_label"]
        values = [float(row[c]) for c in metric_cols]
        values += values[:1]

        color = PALETTE.get(name, "#333333")

        is_attention = name == "Attention pooling"

        ax.plot(
            angles,
            values,
            color=color,
            linewidth=4.0 if is_attention else 2.8,
            marker="o",
            markersize=8.0 if is_attention else 6.5,
            markeredgecolor="black",
            markeredgewidth=0.8,
            label=name,
            zorder=5 if is_attention else 3,
        )

        ax.fill(
            angles,
            values,
            color=color,
            alpha=0.10 if is_attention else 0.06,
            zorder=2,
        )

    ax.set_title(title, pad=30, fontsize=22, fontweight="bold")

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
        handlelength=2.4,
        columnspacing=1.5,
    )

    for text in legend.get_texts():
        text.set_fontweight("bold")

    fig.tight_layout()

    out_base = Path(out_base)
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png")
    fig.savefig(f"{out_base}.svg")
    plt.close(fig)

    print(f"[OK] Saved radar plot: {out_base}.pdf/.png/.svg")


# ============================================================
# Optional table plotting
# ============================================================

def plot_bar(cfg_summary, y, ylabel, title, out_base, ascending=False):
    df = cfg_summary.sort_values(y, ascending=ascending).copy()

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    x = np.arange(len(df))

    ax.bar(
        x,
        df[y],
        edgecolor="black",
        linewidth=1.4,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        df["cfg"],
        rotation=35,
        ha="right",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.set_ylim(0, max(1.0, float(df[y].max()) * 1.08))

    ax.tick_params(axis="both", width=1.7, length=6)

    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png")
    fig.savefig(f"{out_base}.svg")
    plt.close(fig)


def write_decision_note(cfg_summary, out_dir):
    out_dir = Path(out_dir)

    ranked = cfg_summary.sort_values("mean_test_auc", ascending=False).copy()
    best = ranked.iloc[0]

    out_txt = out_dir / "pooling_ablation_8metrics_decision.txt"

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("Primary metric: mean_test_auc\n")
        f.write(f"Best config: {best['cfg']}\n")
        f.write(f"Mean test AUC: {best['mean_test_auc']:.6f}\n")
        f.write(f"Mean test AUPRC: {best['mean_test_auprc']:.6f}\n")
        f.write(f"Mean test MCC: {best['mean_test_mcc']:.6f}\n")
        f.write(f"Mean test F1: {best['mean_test_f1']:.6f}\n")
        f.write(f"Mean test ACC: {best['mean_test_acc']:.6f}\n")
        f.write(f"Mean test Precision: {best['mean_test_precision']:.6f}\n")
        f.write(f"Mean test Recall/Sensitivity: {best['mean_test_recall']:.6f}\n")
        f.write(f"Mean test Specificity: {best['mean_test_specificity']:.6f}\n")

        f.write("\nConclusion:\n")
        if best["cfg"] == "attention_fullft":
            f.write(
                "DNABERT2 full fine-tuning + attention pooling is selected "
                "as the pooling-enhanced model.\n"
            )
        else:
            f.write(
                "The best config is not attention_fullft. Please inspect "
                "both primary and secondary metrics before finalizing the model.\n"
            )

        f.write("\nFull ranking by mean_test_auc:\n")
        for _, r in ranked.iterrows():
            f.write(
                f"{r['cfg']}\tAUC={r['mean_test_auc']:.6f}\t"
                f"AUPRC={r['mean_test_auprc']:.6f}\t"
                f"MCC={r['mean_test_mcc']:.6f}\n"
            )

    print(f"[OK] Decision note written to: {out_txt}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model0_root",
        default="outputs_model0_dnabert2_custom_windows_full_eval",
    )

    parser.add_argument(
        "--ablation_root",
        default="outputs_model2_pooling_ablation",
    )

    parser.add_argument(
        "--output_dir",
        default="figures_pooling_ablation_8metrics",
    )

    parser.add_argument(
        "--include_lora",
        action="store_true",
        help="Also draw a supplementary radar plot including LoRA variants.",
    )

    parser.add_argument(
        "--rmin",
        type=float,
        default=0.45,
        help="Minimum radial value for radar chart.",
    )

    parser.add_argument(
        "--rmax",
        type=float,
        default=1.00,
        help="Maximum radial value for radar chart.",
    )

    args = parser.parse_args()

    set_nature_cell_style()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("[INFO] Collecting Model 0 results...")
    df0 = collect_model0(args.model0_root)

    print("[INFO] Collecting pooling ablation results...")
    df2 = collect_ablation(args.ablation_root)

    df = pd.concat([df0, df2], ignore_index=True)
    df = filter_manual_best(df)

    if df.empty:
        raise RuntimeError("No matched runs found after filtering manual best windows.")

    all_runs_path = out / "pooling_ablation_8metrics_all_runs.csv"
    df.to_csv(all_runs_path, index=False)
    print(f"[OK] All runs written to: {all_runs_path}")

    species_summary, cfg_summary = summarize(df)

    species_summary_path = out / "pooling_ablation_8metrics_species_summary.csv"
    cfg_summary_path = out / "pooling_ablation_8metrics_cfg_summary.csv"

    species_summary.to_csv(species_summary_path, index=False)
    cfg_summary.to_csv(cfg_summary_path, index=False)

    print(f"[OK] Species summary written to: {species_summary_path}")
    print(f"[OK] Config summary written to: {cfg_summary_path}")

    print("\n===== CFG SUMMARY: ranked by mean_test_auc =====")
    print(
        cfg_summary.sort_values("mean_test_auc", ascending=False)
        .to_string(index=False)
    )

    # Main radar: full fine-tuning pooling variants only
    radar_df = prepare_radar_df(cfg_summary, include_lora=False)

    plot_radar(
        radar_df,
        out_base=out / "radar_8metrics_fullft_pooling",
        title="Pooling strategy comparison",
        rmin=args.rmin,
        rmax=args.rmax,
        rticks=[0.50, 0.60, 0.70, 0.80, 0.90, 1.00],
    )

    # Supplementary radar: include LoRA variants if requested
    if args.include_lora:
        radar_df_lora = prepare_radar_df(cfg_summary, include_lora=True)

        plot_radar(
            radar_df_lora,
            out_base=out / "radar_8metrics_pooling_with_lora",
            title="Pooling and LoRA ablation",
            rmin=args.rmin,
            rmax=args.rmax,
            rticks=[0.50, 0.60, 0.70, 0.80, 0.90, 1.00],
        )

    # Optional bar plots for primary metrics
    plot_bar(
        cfg_summary,
        y="mean_test_auc",
        ylabel="Mean test AUC",
        title="Mean test AUC across species",
        out_base=out / "bar_mean_test_auc",
        ascending=False,
    )

    plot_bar(
        cfg_summary,
        y="mean_test_auprc",
        ylabel="Mean test AUPRC",
        title="Mean test AUPRC across species",
        out_base=out / "bar_mean_test_auprc",
        ascending=False,
    )

    plot_bar(
        cfg_summary,
        y="mean_test_mcc",
        ylabel="Mean test MCC",
        title="Mean test MCC across species",
        out_base=out / "bar_mean_test_mcc",
        ascending=False,
    )

    write_decision_note(cfg_summary, out)

    print("\n[OK] Outputs written to:", out.resolve())

    print("\nDecision logic:")
    print("1. Model 0 = DNABERT2-FT + mean pooling + linear classifier.")
    print("2. Compare full fine-tuning pooling strategies: mean, max, first-token, attention, MultiPool.")
    print("3. Use mean test AUC as the primary selection metric.")
    print("4. Use AUPRC, MCC, F1, ACC, Precision, Recall/Sensitivity, and Specificity as secondary metrics.")
    print("5. If attention_fullft ranks best or most stable, select attention pooling for the next-stage model.")
    print("6. LoRA variants are auxiliary ablations; do not use LoRA in the main model unless it outperforms full fine-tuning attention pooling.")


if __name__ == "__main__":
    main()
