#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MANUAL_BEST_OVERRIDE = {
    "GR00070001": 1000,
    "GR00070002": 1000,
    "GR00070003": 200,
    "GR00070004": 800,
    "GR00070005": 400,
}

SPECIES_ORDER = list(MANUAL_BEST_OVERRIDE.keys())


def set_style():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 15,
        "font.weight": "bold",
        "axes.labelsize": 18,
        "axes.labelweight": "bold",
        "axes.titlesize": 20,
        "axes.titleweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
        "axes.linewidth": 1.8,
        "xtick.major.width": 1.6,
        "ytick.major.width": 1.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
    })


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
    tmp = {norm(k): v for k, v in flat.items()}
    for n in names:
        if norm(n) in tmp:
            return tmp[norm(n)]
    for k, v in tmp.items():
        for n in names:
            if norm(n) in k:
                return v
    return np.nan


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


def read_metrics(fp, cfg):
    fp = Path(fp)
    m = json.load(open(fp, "r", encoding="utf-8"))
    flat = flatten_dict(m)

    sp, L, seed = parse_species_length_seed(fp)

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

        "test_auc": get_metric(flat, ["test.auc", "test_auc"]),
        "test_mcc": get_metric(flat, ["test.mcc", "test_mcc"]),
        "test_f1": get_metric(flat, ["test.f1", "test_f1"]),
        "test_auprc": get_metric(flat, ["test.auprc", "test_auprc"]),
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


def summarize(df):
    df = df.copy()

    for c in ["val_auc", "val_mcc", "test_auc", "test_mcc", "test_f1", "test_auprc"]:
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
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            test_mcc_mean=("test_mcc", "mean"),
            test_mcc_std=("test_mcc", "std"),
            test_f1_mean=("test_f1", "mean"),
            test_f1_std=("test_f1", "std"),
            test_auprc_mean=("test_auprc", "mean"),
            test_auprc_std=("test_auprc", "std"),
            val_test_auc_gap_mean=("val_test_auc_gap", "mean"),
            val_test_auc_gap_std=("val_test_auc_gap", "std"),
        )
    )

    cfg_summary = (
        species_summary.groupby("cfg", as_index=False)
        .agg(
            n_species=("species", "count"),
            mean_test_auc=("test_auc_mean", "mean"),
            std_species_test_auc=("test_auc_mean", "std"),
            mean_test_mcc=("test_mcc_mean", "mean"),
            std_species_test_mcc=("test_mcc_mean", "std"),
            mean_test_f1=("test_f1_mean", "mean"),
            mean_test_auprc=("test_auprc_mean", "mean"),
            mean_val_test_auc_gap=("val_test_auc_gap_mean", "mean"),
        )
    )

    return species_summary, cfg_summary


def plot_bar(cfg_summary, y, ylabel, title, out_base, ascending=False):
    df = cfg_summary.sort_values(y, ascending=ascending).copy()

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    x = np.arange(len(df))

    ax.bar(
        x,
        df[y],
        edgecolor="black",
        linewidth=1.2,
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

    if "auc" in y or "mcc" in y or "f1" in y:
        ax.set_ylim(0, max(1.0, float(df[y].max()) * 1.08))

    ax.tick_params(axis="both", width=1.6, length=6)

    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png")
    fig.savefig(f"{out_base}.svg")
    plt.close(fig)


def plot_heatmap(species_summary, value_col, title, out_base, vmin=None, vmax=None):
    mat = species_summary.pivot_table(
        index="species",
        columns="cfg",
        values=value_col,
        aggfunc="mean",
    )

    mat = mat.reindex(SPECIES_ORDER)

    preferred_order = [
        "mean_fullft_Model0",
        "max_fullft",
        "first_fullft",
        "attention_fullft",
        "multipool_fullft",
        "multipool_lora_Wqkv_lr1e-4_r16_a32_d005",
    ]

    cols = [c for c in preferred_order if c in mat.columns]
    cols += [c for c in mat.columns if c not in cols]
    mat = mat[cols]

    fig, ax = plt.subplots(figsize=(max(10, 1.45 * len(mat.columns)), 5.8))

    im = ax.imshow(
        mat.values,
        aspect="auto",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=12, width=1.4)

    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels(
        mat.columns,
        rotation=35,
        ha="right",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels(
        mat.index,
        fontsize=13,
        fontweight="bold",
    )

    mean_val = np.nanmean(mat.values)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.values[i, j]
            if pd.notna(val):
                ax.text(
                    j,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="white" if val < mean_val else "black",
                )

    ax.set_title(title)
    fig.tight_layout()

    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png")
    fig.savefig(f"{out_base}.svg")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model0_root",
        default="outputs_model0_dnabert2_custom_windows_full_eval",
    )

    ap.add_argument(
        "--ablation_root",
        default="outputs_model2_pooling_ablation",
    )

    ap.add_argument(
        "--output_dir",
        default="figures_model2_pooling_ablation",
    )

    args = ap.parse_args()

    set_style()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df0 = collect_model0(args.model0_root)
    df2 = collect_ablation(args.ablation_root)

    df = pd.concat([df0, df2], ignore_index=True)
    df = filter_manual_best(df)

    if df.empty:
        raise RuntimeError("No matched runs found after filtering manual best windows.")

    df.to_csv(out / "model2_pooling_all_runs.csv", index=False)

    species_summary, cfg_summary = summarize(df)

    species_summary.to_csv(out / "model2_pooling_species_summary.csv", index=False)
    cfg_summary.to_csv(out / "model2_pooling_cfg_summary.csv", index=False)

    print("\n===== CFG SUMMARY =====")
    print(
        cfg_summary.sort_values("mean_test_auc", ascending=False)
        .to_string(index=False)
    )

    plot_bar(
        cfg_summary,
        y="mean_test_auc",
        ylabel="Mean test AUC",
        title="Mean test AUC across species",
        out_base=out / "cfg_mean_test_auc",
        ascending=False,
    )

    plot_bar(
        cfg_summary,
        y="mean_test_mcc",
        ylabel="Mean test MCC",
        title="Mean test MCC across species",
        out_base=out / "cfg_mean_test_mcc",
        ascending=False,
    )

    plot_bar(
        cfg_summary,
        y="mean_val_test_auc_gap",
        ylabel="Mean |val AUC - test AUC|",
        title="Mean val-test AUC gap across species",
        out_base=out / "cfg_mean_val_test_auc_gap",
        ascending=True,
    )

    plot_heatmap(
        species_summary,
        value_col="test_auc_mean",
        title="Per-species test AUC",
        out_base=out / "per_species_test_auc_heatmap",
        vmin=0.5,
        vmax=1.0,
    )

    plot_heatmap(
        species_summary,
        value_col="test_mcc_mean",
        title="Per-species test MCC",
        out_base=out / "per_species_test_mcc_heatmap",
        vmin=0.0,
        vmax=1.0,
    )

    print("\n[OK] Outputs written to:", out.resolve())
    print("\nDecision rule:")
    print("1. If multipool_fullft > mean_fullft_Model0, MultiPool itself is useful.")
    print("2. If multipool_lora > multipool_fullft, LoRA helps MultiPool.")
    print("3. If multipool_lora < multipool_fullft, keep MultiPool but do not force LoRA.")
    print("4. If only attention/max/first improves specific species, report species-dependent pooling effects.")


if __name__ == "__main__":
    main()
