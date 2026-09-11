#!/usr/bin/env python
"""Create a compact audit figure for the revised S. pombe datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--internal-root", type=Path, required=True)
    ap.add_argument("--external-metadata", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lengths = [800, 1600, 2000, 2400]
    frames = []
    for length in lengths:
        frame = pd.read_csv(args.internal_root / f"L{length}" / "all.csv")
        frame["window_bp"] = length
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    external = pd.read_csv(args.external_metadata)
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2), constrained_layout=True)

    ax = axes[0, 0]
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
    ax.set(xlabel="Window length (bp)", ylabel="GC fraction", title="a  Strict GC matching")
    ax.plot([], [], color="#D95F59", lw=6, alpha=.65, label="Positive")
    ax.plot([], [], color="#4C78A8", lw=6, alpha=.65, label="Negative")
    ax.legend(frameon=False, ncol=2, loc="upper left")

    ax = axes[0, 1]
    markers = {"train": "o", "dev": "s", "test": "^"}
    for split, marker in markers.items():
        diffs = []
        for length in lengths:
            sub = data[(data.window_bp == length) & (data.split == split)]
            diffs.append(abs(sub[sub.label == 1].gc.mean() - sub[sub.label == 0].gc.mean()))
        ax.plot(lengths, diffs, marker=marker, lw=1.8, label=split.capitalize())
    ax.axhline(.01, ls="--", color="#999999", lw=1, label="1% bin width")
    ax.set(xlabel="Window length (bp)", ylabel="Absolute mean GC difference",
           title="b  Residual GC difference")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    x = np.arange(len(lengths)); width = .24
    for j, split in enumerate(["train", "dev", "test"]):
        counts = [int(((data.window_bp == length) & (data.split == split) & (data.label == 1)).sum())
                  for length in lengths]
        ax.bar(x + (j - 1) * width, counts, width=width, label=split.capitalize())
    ax.set_xticks(x, [str(v) for v in lengths])
    ax.set(xlabel="Window length (bp)", ylabel="Positive samples",
           title="c  Chromosome-disjoint splits")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    order = ["NC_003424.3", "NC_003423.3", "NC_003421.2"]
    labels = ["Chromosome 1", "Chromosome 2", "Chromosome 3"]
    counts = external.accession.value_counts().reindex(order, fill_value=0)
    bars = ax.bar(labels, counts.values, color=["#4C78A8", "#F2CF5B", "#54A24B"])
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, str(value), ha="center", va="bottom")
    ax.set(ylabel="Retained external positives", title="d  Multi-study external positives")
    ax.tick_params(axis="x", rotation=15)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.out_dir / "spombe_dataset_revision_audit.png", dpi=600, bbox_inches="tight")
    fig.savefig(args.out_dir / "spombe_dataset_revision_audit.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
