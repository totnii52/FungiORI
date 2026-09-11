#!/usr/bin/env python3
"""Generate supplementary figures for the FungiORI manuscript audit.

The script uses only archived prediction tables and benchmark CSV files. It does
not retrain the model or alter the GPU5 project.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
DATA = REPO_ROOT / "data" / "internal_benchmark_near_only"
OUT = REPO_ROOT / "figures" / "supplementary"

SPECIES_ORDER = [
    "GR00070001",
    "GR00070002",
    "GR00070003",
    "GR00070004",
    "GR00070005",
]
SPECIES_LABELS = {
    "GR00070001": "P. pastoris",
    "GR00070002": "S. cerevisiae",
    "GR00070003": "C. glabrata",
    "GR00070004": "S. pombe",
    "GR00070005": "K. lactis",
}
SPECIES_LENGTHS = {
    "GR00070001": 1000,
    "GR00070002": 1000,
    "GR00070003": 200,
    "GR00070004": 800,
    "GR00070005": 400,
}
COLORS = dict(zip(SPECIES_ORDER, sns.color_palette("colorblind", 5)))
METRIC_ORDER = ["AUC", "AUPRC", "MCC", "F1", "Precision", "Recall", "Specificity"]


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
        }
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600)
    plt.close(fig)


def specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) else np.nan


def metric_row(df: pd.DataFrame, threshold: float) -> dict[str, float]:
    y_true = df["y_true"].to_numpy(dtype=int)
    y_prob = df["y_prob"].to_numpy(dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AUC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": specificity(y_true, y_pred),
    }


def bootstrap_ci(df: pd.DataFrame, n_boot: int = 3000, seed: int = 20260911) -> dict[str, float]:
    positives = df.loc[df["y_true"] == 1]
    negatives = df.loc[df["y_true"] == 0]
    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    aps: list[float] = []
    for _ in range(n_boot):
        pos = positives.iloc[rng.integers(0, len(positives), len(positives))]
        neg = negatives.iloc[rng.integers(0, len(negatives), len(negatives))]
        sample = pd.concat([pos, neg], ignore_index=True)
        aucs.append(roc_auc_score(sample["y_true"], sample["y_prob"]))
        aps.append(average_precision_score(sample["y_true"], sample["y_prob"]))
    return {
        "AUC_CI95_low": float(np.quantile(aucs, 0.025)),
        "AUC_CI95_high": float(np.quantile(aucs, 0.975)),
        "AUPRC_CI95_low": float(np.quantile(aps, 0.025)),
        "AUPRC_CI95_high": float(np.quantile(aps, 0.975)),
    }


def best_mcc_threshold(df: pd.DataFrame) -> tuple[float, float]:
    y_true = df["y_true"].to_numpy(dtype=int)
    y_prob = df["y_prob"].to_numpy(dtype=float)
    candidates = np.linspace(0.05, 0.95, 181)
    scored = [(float(t), matthews_corrcoef(y_true, (y_prob >= t).astype(int))) for t in candidates]
    return max(scored, key=lambda item: item[1])


def build_internal_metrics(test: pd.DataFrame, global_threshold: float) -> pd.DataFrame:
    rows = []
    for species in SPECIES_ORDER:
        sub = test.loc[test["species"] == species]
        row = {
            "species": species,
            "display_name": SPECIES_LABELS[species],
            "n_test": len(sub),
            "n_positive": int(sub["y_true"].sum()),
            "n_negative": int((1 - sub["y_true"]).sum()),
            "positive_prevalence": float(sub["y_true"].mean()),
            "global_threshold": global_threshold,
        }
        row.update(metric_row(sub, global_threshold))
        row.update(bootstrap_ci(sub, seed=20260911 + SPECIES_ORDER.index(species)))
        rows.append(row)
    return pd.DataFrame(rows)


def figure_s3(test: pd.DataFrame, history: pd.DataFrame, metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2), constrained_layout=True)
    ax = axes[0, 0]
    for species in SPECIES_ORDER:
        sub = test.loc[test["species"] == species]
        fpr, tpr, _ = roc_curve(sub["y_true"], sub["y_prob"])
        m = metrics.loc[metrics["species"] == species].iloc[0]
        ax.plot(fpr, tpr, lw=2, color=COLORS[species], label=f"{SPECIES_LABELS[species]}  {m.AUC:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="0.55", lw=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="A  Internal test ROC curves")
    ax.legend(title="Species  AUC", loc="lower right")

    ax = axes[0, 1]
    for species in SPECIES_ORDER:
        sub = test.loc[test["species"] == species]
        precision, recall, _ = precision_recall_curve(sub["y_true"], sub["y_prob"])
        m = metrics.loc[metrics["species"] == species].iloc[0]
        ax.plot(recall, precision, lw=2, color=COLORS[species], label=f"{SPECIES_LABELS[species]}  {m.AUPRC:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), title="B  Internal test precision-recall curves")
    ax.legend(title="Species  AUPRC", loc="lower left")

    ax = axes[1, 0]
    heat = metrics.set_index("display_name")[METRIC_ORDER]
    sns.heatmap(heat, vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f", cbar_kws={"label": "Metric value"}, ax=ax)
    ax.set(xlabel="", ylabel="", title="C  Species-level internal test metrics")
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", rotation=0)

    ax = axes[1, 1]
    ax.plot(history["epoch"], history["val_auc"], marker="o", label="Validation AUC")
    ax.plot(history["epoch"], history["val_auprc"], marker="s", label="Validation AUPRC")
    ax.plot(history["epoch"], history["val_mcc"], marker="^", label="Validation MCC")
    ax.set(xlabel="Epoch", ylabel="Validation metric", ylim=(0.45, 0.95), title="D  Final-model training history")
    ax2 = ax.twinx()
    ax2.plot(history["epoch"], history["train_loss"], color="0.25", ls="--", lw=1.5, label="Training loss")
    ax2.set_ylabel("Training loss")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="lower right")

    fig.suptitle("Supplementary Figure S3  Internal species-level performance of the final GF-RC-LightConv checkpoint", fontsize=13, fontweight="bold")
    save_all(fig, "Supplementary_Figure_S3_internal_species_performance")


def load_benchmark() -> pd.DataFrame:
    frames = []
    for path in DATA.rglob("*.csv"):
        if path.name not in {"train.csv", "dev.csv", "test.csv"}:
            continue
        frame = pd.read_csv(path)
        species = str(frame["deori_id"].iloc[0])
        if species not in SPECIES_LENGTHS:
            continue
        if int(frame["target_len"].iloc[0]) != SPECIES_LENGTHS[species]:
            continue
        frame["species"] = frame["deori_id"].astype(str)
        frame["split"] = path.name.replace(".csv", "").replace("dev", "validation")
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No benchmark split CSV files found under {DATA}")
    return pd.concat(frames, ignore_index=True)


def calibration_tables(val: pd.DataFrame, test: pd.DataFrame, global_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold_rows = []
    comparison_rows = []
    for species in SPECIES_ORDER:
        val_sub = val.loc[val["species"] == species]
        test_sub = test.loc[test["species"] == species]
        threshold, score = best_mcc_threshold(val_sub)
        threshold_rows.append(
            {
                "species": species,
                "display_name": SPECIES_LABELS[species],
                "n_validation": len(val_sub),
                "global_threshold": global_threshold,
                "species_threshold": threshold,
                "validation_mcc_at_species_threshold": score,
            }
        )
        for strategy, used_threshold in (("Global threshold", global_threshold), ("Species threshold", threshold)):
            row = {
                "species": species,
                "display_name": SPECIES_LABELS[species],
                "strategy": strategy,
                "threshold": used_threshold,
            }
            row.update(metric_row(test_sub, used_threshold))
            comparison_rows.append(row)
    return pd.DataFrame(threshold_rows), pd.DataFrame(comparison_rows)


def figure_s4(benchmark: pd.DataFrame, val: pd.DataFrame, comparison: pd.DataFrame, thresholds: pd.DataFrame, global_threshold: float) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), constrained_layout=True)

    ax = axes[0, 0]
    counts = benchmark.groupby(["species", "split", "label"]).size().unstack(fill_value=0).reset_index()
    split_order = ["train", "validation", "test"]
    width = 0.23
    x = np.arange(len(SPECIES_ORDER))
    split_colors = {"train": "#4C78A8", "validation": "#F58518", "test": "#54A24B"}
    for j, split in enumerate(split_order):
        sub = counts.loc[counts["split"] == split].set_index("species").reindex(SPECIES_ORDER).fillna(0)
        neg = sub.get(0, pd.Series(0, index=sub.index)).to_numpy()
        pos = sub.get(1, pd.Series(0, index=sub.index)).to_numpy()
        xpos = x + (j - 1) * width
        ax.bar(xpos, neg, width=width, color=split_colors[split], alpha=0.45)
        ax.bar(xpos, pos, bottom=neg, width=width, color=split_colors[split], label=split.capitalize())
    ax.set_xticks(x, [SPECIES_LABELS[s] for s in SPECIES_ORDER], rotation=25, ha="right")
    ax.set(ylabel="Number of samples", title="A  Benchmark composition by split and class")
    ax.legend(title="Split")
    ax.text(0.01, 0.98, "Pale = negatives; solid = positives", transform=ax.transAxes, va="top", fontsize=8)

    ax = axes[0, 1]
    plot_df = benchmark.copy()
    plot_df["Species"] = plot_df["species"].map(SPECIES_LABELS)
    plot_df["Class"] = plot_df["label"].map({0: "Negative", 1: "Positive"})
    sns.boxplot(data=plot_df, x="Species", y="gc", hue="Class", order=[SPECIES_LABELS[s] for s in SPECIES_ORDER], showfliers=False, ax=ax)
    ax.set(xlabel="", ylabel="GC fraction", title="B  GC matching in the archived benchmark")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Class")

    ax = axes[1, 0]
    grid = np.linspace(0.05, 0.95, 181)
    for species in SPECIES_ORDER:
        sub = val.loc[val["species"] == species]
        scores = [matthews_corrcoef(sub["y_true"], (sub["y_prob"] >= t).astype(int)) for t in grid]
        selected = thresholds.loc[thresholds["species"] == species].iloc[0]
        ax.plot(grid, scores, color=COLORS[species], lw=1.8, label=f"{SPECIES_LABELS[species]}  {selected.species_threshold:.2f}")
        ax.scatter([selected.species_threshold], [selected.validation_mcc_at_species_threshold], color=COLORS[species], s=30, zorder=3)
    ax.axvline(global_threshold, color="0.2", ls="--", lw=1.2, label=f"Global  {global_threshold:.2f}")
    ax.set(xlabel="Probability threshold", ylabel="Validation MCC", title="C  Final-model validation threshold profiles")
    ax.legend(title="Selected threshold", ncol=2)

    ax = axes[1, 1]
    for idx, species in enumerate(SPECIES_ORDER):
        sub = comparison.loc[comparison["species"] == species].set_index("strategy")
        x0, y0 = sub.loc["Global threshold", ["Recall", "Precision"]]
        x1, y1 = sub.loc["Species threshold", ["Recall", "Precision"]]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "lw": 1.8, "color": COLORS[species]})
        ax.scatter([x0], [y0], facecolors="white", edgecolors=[COLORS[species]], s=70, linewidths=1.6)
        ax.scatter([x1], [y1], color=COLORS[species], s=70)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0.35, 1.02), ylim=(0.35, 1.02), title="D  Final-model test operating-point shifts")
    legend_species = [Line2D([0], [0], color=COLORS[s], lw=2, label=SPECIES_LABELS[s]) for s in SPECIES_ORDER]
    legend_style = [
        Line2D([0], [0], marker="o", color="0.3", markerfacecolor="white", lw=0, label="Global threshold"),
        Line2D([0], [0], marker="o", color="0.3", markerfacecolor="0.3", lw=0, label="Species threshold"),
    ]
    ax.legend(handles=legend_species + legend_style, ncol=2, loc="lower left")

    fig.suptitle("Supplementary Figure S4  Benchmark and final-model calibration audit", fontsize=13, fontweight="bold")
    save_all(fig, "Supplementary_Figure_S4_benchmark_and_final_model_calibration")


def write_captions(global_threshold: float) -> None:
    caption_s3 = (
        "Supplementary Figure S3. Internal species-level performance of the final "
        "GF-RC-LightConv checkpoint (seed 42). (A) ROC curves and (B) precision-recall "
        "curves on the randomly stratified internal test partition. (C) Species-level "
        "metrics calculated with the validation-selected global threshold. (D) Training "
        "history for the final checkpoint. Confidence intervals in Supplementary Table S2 "
        "were estimated with 3,000 class-stratified bootstrap resamples."
    )
    caption_s4 = (
        "Supplementary Figure S4. Benchmark and final-model calibration audit. "
        "(A) Positive and negative sample counts across train, validation and test splits. "
        "(B) GC-fraction distributions for positive and negative samples. (C) Validation "
        "MCC across candidate thresholds for the final GF-RC-LightConv checkpoint; points "
        f"mark per-species optima and the dashed line marks the global threshold ({global_threshold:.2f}). "
        "(D) Precision-recall operating-point shifts on the test set after applying the "
        "final model's species-specific validation thresholds."
    )
    (OUT / "Supplementary_Figure_S3_caption.txt").write_text(caption_s3, encoding="utf-8")
    (OUT / "Supplementary_Figure_S4_caption.txt").write_text(caption_s4, encoding="utf-8")


def main() -> None:
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(RESULTS / "predictions_test.csv")
    val = pd.read_csv(RESULTS / "predictions_val.csv")
    history = pd.read_csv(RESULTS / "training_history.csv")
    final_metrics = pd.read_csv(RESULTS / "final_metrics_flat.csv").iloc[0]
    global_threshold = float(final_metrics["best_threshold"])

    metrics = build_internal_metrics(test, global_threshold)
    metrics.to_csv(OUT / "Supplementary_Table_S2_internal_species_metrics.csv", index=False)
    figure_s3(test, history, metrics)

    benchmark = load_benchmark()
    benchmark_summary = (
        benchmark.groupby(["species", "split", "label"])
        .agg(n=("label", "size"), mean_gc=("gc", "mean"), sd_gc=("gc", "std"))
        .reset_index()
    )
    benchmark_summary.to_csv(OUT / "Supplementary_Table_S3_benchmark_composition_gc.csv", index=False)
    thresholds, comparison = calibration_tables(val, test, global_threshold)
    thresholds.to_csv(OUT / "Supplementary_Table_S4_final_model_species_thresholds.csv", index=False)
    comparison.to_csv(OUT / "Supplementary_Table_S5_final_model_threshold_comparison.csv", index=False)
    figure_s4(benchmark, val, comparison, thresholds, global_threshold)
    write_captions(global_threshold)

    metadata = {
        "source_checkpoint": "best_model.pt",
        "source_checkpoint_sha256": "739b5c6b6373b0dcec3840b6e8101461eaf0e65a0189b0091b6102799228b5b6",
        "configuration": str(final_metrics["cfg"]),
        "seed": int(final_metrics["seed"]),
        "global_threshold": global_threshold,
        "bootstrap_resamples": 3000,
        "bootstrap_seed": 20260911,
        "benchmark_root": "data/internal_benchmark_near_only",
    }
    (OUT / "supplementary_generation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
