#!/usr/bin/env python3
"""Create manuscript-style external-generalization panels from cleaned predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


ORDER = ["P_pastoris", "S_cerevisiae", "C_glabrata", "S_pombe", "K_lactis"]
DISPLAY = {
    "P_pastoris": "P. pastoris",
    "S_cerevisiae": "S. cerevisiae",
    "C_glabrata": "C. glabrata",
    "S_pombe": "S. pombe",
    "K_lactis": "K. lactis",
}
# Palette matched to the species colors used in the manuscript's length-distribution panel.
COLORS = {
    "P_pastoris": "#7F8BAE",
    "S_cerevisiae": "#60989A",
    "C_glabrata": "#D59D5C",
    "S_pombe": "#9A7EA2",
    "K_lactis": "#BE766F",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def stratified_bootstrap(
    y: np.ndarray,
    probability: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    roc_values, pr_values = [], []
    for _ in range(n_bootstrap):
        selected = np.r_[
            rng.choice(positive, len(positive), replace=True),
            rng.choice(negative, len(negative), replace=True),
        ]
        roc_values.append(roc_auc_score(y[selected], probability[selected]))
        pr_values.append(average_precision_score(y[selected], probability[selected]))
    return {
        "roc_auc": tuple(np.percentile(roc_values, [2.5, 97.5])),
        "auprc": tuple(np.percentile(pr_values, [2.5, 97.5])),
    }


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.15,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=24,
        fontweight="bold",
        va="top",
        ha="left",
    )


def main() -> None:
    args = parse_args()
    results = args.results_dir.resolve()
    audit = pd.read_csv(results / "internal_overlap_audit_all_samples.csv")
    clean = pd.read_csv(results / "predictions_five_species_no_internal_overlap.csv")

    summary_rows = []
    curves = {}
    for number, source in enumerate(ORDER):
        frame = clean[clean["source"] == source]
        y = frame["label"].astype(int).to_numpy()
        probability = frame["probability"].astype(float).to_numpy()
        auc = roc_auc_score(y, probability)
        auprc = average_precision_score(y, probability)
        ci = stratified_bootstrap(y, probability, args.bootstrap, args.seed + number)
        fpr, tpr, _ = roc_curve(y, probability)
        precision, recall, _ = precision_recall_curve(y, probability)
        curves[source] = (fpr, tpr, recall, precision)
        original = audit[audit["source"] == source]
        summary_rows.append(
            {
                "source": source,
                "display_name": DISPLAY[source],
                "n_original": len(original),
                "n_removed": int(original["remove_internal_overlap"].sum()),
                "n_retained": len(frame),
                "n_positive": int((y == 1).sum()),
                "n_negative": int((y == 0).sum()),
                "positive_prevalence": float(y.mean()),
                "roc_auc": auc,
                "roc_auc_ci95_low": ci["roc_auc"][0],
                "roc_auc_ci95_high": ci["roc_auc"][1],
                "auprc": auprc,
                "auprc_ci95_low": ci["auprc"][0],
                "auprc_ci95_high": ci["auprc"][1],
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(results / "generalization_metrics_with_ci.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.6))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # A: audit retention, mirroring the manuscript's horizontal comparison panels.
    ypos = np.arange(len(ORDER))
    ax_a.barh(ypos, summary["n_original"], height=0.58, color="#D0D0D0", label="Original")
    ax_a.barh(
        ypos,
        summary["n_retained"],
        height=0.34,
        color=[COLORS[source] for source in ORDER],
        label="Retained",
    )
    for y_pos, row in enumerate(summary.itertuples()):
        percentage = 100 * row.n_removed / row.n_original
        ax_a.text(
            row.n_original + summary["n_original"].max() * 0.018,
            y_pos,
            f"removed {row.n_removed} ({percentage:.1f}%)",
            va="center",
            fontsize=8.4,
        )
    ax_a.set_yticks(ypos, summary["display_name"])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, summary["n_original"].max() * 1.42)
    ax_a.set_xlabel("Number of external samples")
    ax_a.set_title("External-set retention after overlap removal")
    ax_a.legend(frameon=False, loc="lower right")
    ax_a.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    panel_label(ax_a, "A")

    # B: ROC curves.
    for source in ORDER:
        row = summary[summary["source"] == source].iloc[0]
        fpr, tpr, _, _ = curves[source]
        ax_b.plot(
            fpr,
            tpr,
            color=COLORS[source],
            linewidth=2.0,
            label=f"{DISPLAY[source]}  AUC={row.roc_auc:.3f}",
        )
    ax_b.plot([0, 1], [0, 1], "--", color="#777777", linewidth=1.1, label="Chance")
    ax_b.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate")
    ax_b.set_title("ROC curves across five species")
    ax_b.grid(linestyle="--", linewidth=0.6, alpha=0.35)
    ax_b.legend(frameon=False, loc="lower right")
    panel_label(ax_b, "B")

    # C: precision-recall curves; these are essential after class balance changes.
    for source in ORDER:
        row = summary[summary["source"] == source].iloc[0]
        _, _, recall, precision = curves[source]
        ax_c.step(
            recall,
            precision,
            where="post",
            color=COLORS[source],
            linewidth=2.0,
            label=f"{DISPLAY[source]}  AP={row.auprc:.3f}",
        )
    ax_c.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Recall", ylabel="Precision")
    ax_c.set_title("Precision-recall curves across five species")
    ax_c.grid(linestyle="--", linewidth=0.6, alpha=0.35)
    ax_c.legend(frameon=False, loc="lower left")
    panel_label(ax_c, "C")

    # D: forest-style ranking-metric summary, following the manuscript's dot-range comparisons.
    positions = np.arange(len(ORDER))
    for offset, metric, label, marker, color in (
        (-0.12, "roc_auc", "ROC-AUC", "o", "#274C77"),
        (0.12, "auprc", "AUPRC", "D", "#B5262E"),
    ):
        estimates = summary[metric].to_numpy()
        lows = summary[f"{metric}_ci95_low"].to_numpy()
        highs = summary[f"{metric}_ci95_high"].to_numpy()
        ax_d.errorbar(
            estimates,
            positions + offset,
            xerr=np.vstack([estimates - lows, highs - estimates]),
            fmt=marker,
            markersize=6,
            color=color,
            ecolor=color,
            elinewidth=1.3,
            capsize=3,
            label=label,
        )
    ax_d.axvline(0.5, color="#888888", linestyle="--", linewidth=1.0)
    ax_d.set_yticks(positions, summary["display_name"])
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 1.02)
    ax_d.set_xlabel("Metric value")
    ax_d.set_title("Discrimination estimates with 95% CIs")
    ax_d.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    ax_d.legend(frameon=False, loc="upper left")
    panel_label(ax_d, "D")

    fig.subplots_adjust(left=0.09, right=0.98, top=0.94, bottom=0.08, wspace=0.30, hspace=0.32)
    fig.savefig(results / "external_generalization_four_panel.png", dpi=400, bbox_inches="tight")
    fig.savefig(results / "external_generalization_four_panel.pdf", bbox_inches="tight")
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
