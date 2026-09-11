#!/usr/bin/env python3
"""Summarize 800/1600/2000/2400-bp S. pombe branch experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, roc_auc_score, roc_curve


COLORS = {800: "#7A7A7A", 1600: "#4C78A8", 2000: "#E45756", 2400: "#54A24B"}


def bootstrap_auc(y, p, seed=2026, iterations=2000):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        idx = rng.integers(0, len(y), len(y))
        if np.unique(y[idx]).size == 2:
            values.append(roc_auc_score(y[idx], p[idx]))
    return np.quantile(values, [0.025, 0.975]).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.linewidth": 1.0})

    rows, predictions = [], {}
    for length in [800, 1600, 2000, 2400]:
        run = args.results_root / f"L{length}"
        metrics = json.loads((run / "metrics.json").read_text())
        pred = pd.read_csv(run / "predictions_external.csv")
        y, p = pred.label.to_numpy(int), pred.probability.to_numpy(float)
        ci_low, ci_high = bootstrap_auc(y, p, seed=2026 + length)
        rows.append({
            "window_bp": length,
            "internal_chr3_auc": metrics["metrics"]["test"]["roc_auc"],
            "external_auc": roc_auc_score(y, p), "external_auc_ci_low": ci_low,
            "external_auc_ci_high": ci_high,
            "external_average_precision": average_precision_score(y, p),
            "external_n": len(y), "external_positive_n": int(y.sum()),
            "token_truncated_fraction": metrics["tokenization"]["external"]["truncated_fraction"],
        })
        predictions[length] = (y, p)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out_dir / "window_comparison_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    ax = axes[0]
    for length, (y, p) in predictions.items():
        fpr, tpr, _ = roc_curve(y, p)
        value = summary.loc[summary.window_bp == length, "external_auc"].iloc[0]
        ax.plot(fpr, tpr, lw=2.2, color=COLORS[length], label=f"{length} bp (AUC={value:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="a  External validation")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    x = np.arange(len(summary))
    y = summary.external_auc.to_numpy()
    lower = y - summary.external_auc_ci_low.to_numpy()
    upper = summary.external_auc_ci_high.to_numpy() - y
    ax.errorbar(x, y, yerr=np.vstack([lower, upper]), fmt="none", ecolor="#333333", capsize=4, lw=1.2)
    ax.scatter(x, y, s=70, c=[COLORS[v] for v in summary.window_bp], zorder=3)
    ax.axhline(0.5, ls="--", lw=1, color="#999999")
    ax.set_xticks(x, [str(v) for v in summary.window_bp])
    ax.set(xlabel="Window length (bp)", ylabel="External ROC-AUC", ylim=(0.35, 1.0),
           title="b  Window-length comparison")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.out_dir / "spombe_long_window_external_roc.png", dpi=600, bbox_inches="tight")
    fig.savefig(args.out_dir / "spombe_long_window_external_roc.pdf", bbox_inches="tight")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
