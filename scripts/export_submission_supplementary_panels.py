from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUPP = ROOT / "figures" / "supplementary"
OUT = ROOT / "figures" / "supplementary" / "panels"

SPECIES = ["GR00070001", "GR00070002", "GR00070003", "GR00070004", "GR00070005"]
LABELS = {
    "GR00070001": "P. pastoris", "GR00070002": "S. cerevisiae", "GR00070003": "C. glabrata",
    "GR00070004": "S. pombe", "GR00070005": "K. lactis",
}
COLORS = dict(zip(SPECIES, sns.color_palette("colorblind", 5)))

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "axes.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def clean(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def figure_s1() -> None:
    lengths = [800, 1600, 2000, 2400]
    base = RESULTS / "spombe_generalization_revision"
    frames = []
    for length in lengths:
        frame = pd.read_csv(base / "02_gc_chromosome_split" / f"L{length}" / "all.csv")
        frame["window_bp"] = length
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    external = pd.read_csv(base / "03_external_candidates" / "expanded_set" / "independent_positive_metadata.csv")

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    positions, values, colors = [], [], []
    for i, length in enumerate(lengths):
        for j, label in enumerate([1, 0]):
            positions.append(i * 3 + j)
            values.append(data[(data.window_bp == length) & (data.label == label)].gc.to_numpy())
            colors.append("#D95F59" if label == 1 else "#4C78A8")
    parts = ax.violinplot(values, positions=positions, widths=0.8, showmeans=True, showextrema=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color); body.set_edgecolor("none"); body.set_alpha(0.65)
    parts["cmeans"].set_color("#222222"); parts["cmeans"].set_linewidth(1)
    ax.set_xticks([i * 3 + 0.5 for i in range(4)], [str(v) for v in lengths])
    ax.set(xlabel="Window length (bp)", ylabel="GC fraction", title="A  Strict GC matching")
    ax.plot([], [], color="#D95F59", lw=6, alpha=.65, label="Positive")
    ax.plot([], [], color="#4C78A8", lw=6, alpha=.65, label="Negative")
    ax.legend(frameon=False, ncol=2, loc="upper left"); clean(ax)
    finish(fig, OUT / "S1" / "S1A.pdf")

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    for split, marker in {"train": "o", "dev": "s", "test": "^"}.items():
        diffs = []
        for length in lengths:
            sub = data[(data.window_bp == length) & (data.split == split)]
            diffs.append(abs(sub[sub.label == 1].gc.mean() - sub[sub.label == 0].gc.mean()))
        ax.plot(lengths, diffs, marker=marker, lw=1.8, label=split.capitalize())
    ax.axhline(.01, ls="--", color="#999999", lw=1, label="1% bin width")
    ax.set(xlabel="Window length (bp)", ylabel="Absolute mean GC difference", title="B  Residual GC difference")
    ax.legend(frameon=False); clean(ax)
    finish(fig, OUT / "S1" / "S1B.pdf")

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    x = np.arange(len(lengths)); width = .24
    for j, split in enumerate(["train", "dev", "test"]):
        counts = [int(((data.window_bp == length) & (data.split == split) & (data.label == 1)).sum()) for length in lengths]
        ax.bar(x + (j - 1) * width, counts, width=width, label=split.capitalize())
    ax.set_xticks(x, [str(v) for v in lengths])
    ax.set(xlabel="Window length (bp)", ylabel="Positive samples", title="C  Chromosome-disjoint splits")
    ax.legend(frameon=False); clean(ax)
    finish(fig, OUT / "S1" / "S1C.pdf")

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    order = ["NC_003424.3", "NC_003423.3", "NC_003421.2"]
    labels = ["Chromosome 1", "Chromosome 2", "Chromosome 3"]
    counts = external.accession.value_counts().reindex(order, fill_value=0)
    bars = ax.bar(labels, counts.values, color=["#4C78A8", "#F2CF5B", "#54A24B"])
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, str(value), ha="center", va="bottom")
    ax.set(ylabel="Retained external positives", title="D  Multi-study external positives")
    ax.tick_params(axis="x", rotation=15); clean(ax)
    finish(fig, OUT / "S1" / "S1D.pdf")


def figure_s2() -> None:
    summary = pd.read_csv(SUPP / "Supplementary_Table_S1_spombe_window_metrics.csv")
    lengths = summary.window_bp.to_numpy()
    palette = ["#355C8A", "#4C78A8", "#E9A23B", "#5B9F92"]

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot(lengths, summary.internal_chr3_auc, marker="o", lw=2.0, color="#355C8A", label="Internal chromosome 3")
    ax.plot(lengths, summary.external_auc, marker="s", lw=2.0, color="#C94B4B", label="Expanded external set")
    ax.axhline(0.5, ls="--", color="#888888", lw=1)
    ax.set(xlabel="Window length (bp)", ylabel="ROC-AUC", ylim=(0.4, 0.7), title="A  Internal and external discrimination")
    ax.legend(frameon=False); clean(ax)
    finish(fig, OUT / "S2" / "S2A.pdf")

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    y = summary.external_auc.to_numpy()
    lower = y - summary.external_auc_ci_low.to_numpy()
    upper = summary.external_auc_ci_high.to_numpy() - y
    ax.errorbar(lengths, y, yerr=np.vstack([lower, upper]), fmt="none", ecolor="#333333", capsize=4, lw=1.2)
    ax.scatter(lengths, y, s=60, c=palette, zorder=3)
    ax.axhline(0.5, ls="--", color="#888888", lw=1)
    ax.set(xlabel="Window length (bp)", ylabel="External ROC-AUC (95% CI)", ylim=(0.4, 0.7), title="B  External uncertainty")
    clean(ax); finish(fig, OUT / "S2" / "S2B.pdf")


def figure_s3() -> None:
    test = pd.read_csv(RESULTS / "predictions_test.csv")
    metrics = pd.read_csv(SUPP / "Supplementary_Table_S2_internal_species_metrics.csv")
    history = pd.read_csv(RESULTS / "training_history.csv")

    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    for species in SPECIES:
        sub = test.loc[test.species == species]
        fpr, tpr, _ = roc_curve(sub.y_true, sub.y_prob)
        value = metrics.loc[metrics.species == species, "AUC"].iloc[0]
        ax.plot(fpr, tpr, lw=2, color=COLORS[species], label=f"{LABELS[species]}  {value:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="0.55", lw=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="A  Internal test ROC curves")
    ax.legend(title="Species  AUC", loc="lower right"); clean(ax)
    finish(fig, OUT / "S3" / "S3A.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    for species in SPECIES:
        sub = test.loc[test.species == species]
        precision, recall, _ = precision_recall_curve(sub.y_true, sub.y_prob)
        value = metrics.loc[metrics.species == species, "AUPRC"].iloc[0]
        ax.plot(recall, precision, lw=2, color=COLORS[species], label=f"{LABELS[species]}  {value:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), title="B  Internal test precision-recall curves")
    ax.legend(title="Species  AUPRC", loc="lower left"); clean(ax)
    finish(fig, OUT / "S3" / "S3B.pdf")

    fig, ax = plt.subplots(figsize=(6.1, 4.3))
    heat = metrics.set_index("display_name")[["AUC", "AUPRC", "MCC", "F1", "Precision", "Recall", "Specificity"]]
    sns.heatmap(heat, vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f", cbar_kws={"label": "Metric value"}, ax=ax)
    ax.set(xlabel="", ylabel="", title="C  Species-level internal test metrics")
    ax.tick_params(axis="x", rotation=35); ax.tick_params(axis="y", rotation=0)
    finish(fig, OUT / "S3" / "S3C.pdf")

    fig, ax = plt.subplots(figsize=(5.5, 4.3))
    ax.plot(history.epoch, history.val_auc, marker="o", label="Validation AUC")
    ax.plot(history.epoch, history.val_auprc, marker="s", label="Validation AUPRC")
    ax.plot(history.epoch, history.val_mcc, marker="^", label="Validation MCC")
    ax.set(xlabel="Epoch", ylabel="Validation metric", ylim=(0.45, 0.95), title="D  Final-model training history")
    ax2 = ax.twinx(); ax2.plot(history.epoch, history.train_loss, color="0.25", ls="--", lw=1.5, label="Training loss")
    ax2.set_ylabel("Training loss")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right"); clean(ax); ax2.spines["top"].set_visible(False)
    finish(fig, OUT / "S3" / "S3D.pdf")


figure_s1()
figure_s2()
figure_s3()
print(f"Exported 10 clean vector panel PDFs to {OUT}")
