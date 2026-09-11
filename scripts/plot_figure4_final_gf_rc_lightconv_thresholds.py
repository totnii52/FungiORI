#!/usr/bin/env python3
"""Draw Figure 4C-D from the final GF-RC-LightConv checkpoint predictions.

Species thresholds are selected independently on the validation partition by
maximizing MCC over 0.05--0.95 (step 0.005). The selected thresholds and the
validation-selected global threshold are then applied to the held-out test
partition to obtain the precision-recall operating points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, precision_score, recall_score


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO_ROOT / "results"
DEFAULT_OUT = REPO_ROOT / "figures" / "figure4_final"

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

RED = "#B2182B"
DARK = "#222222"
MID_GREY = "#929292"
LIGHT_GREY = "#BDBDBD"
GRID = "#E5E5E5"
SAVE_FORMATS = ("png", "pdf", "svg")


def set_nature_style() -> None:
    mpl.rcParams.update(
        {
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
            "legend.fontsize": 11.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", width=1.7, length=6)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for suffix in SAVE_FORMATS:
        fig.savefig(out_dir / f"{stem}.{suffix}", facecolor="white")
    plt.close(fig)


def check_predictions(df: pd.DataFrame, label: str) -> pd.DataFrame:
    required = {"species", "y_true", "y_prob"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")
    out = df.copy()
    out["species"] = out["species"].astype(str)
    out["y_true"] = pd.to_numeric(out["y_true"], errors="raise").astype(int)
    out["y_prob"] = pd.to_numeric(out["y_prob"], errors="raise").astype(float)
    unknown = sorted(set(out["species"]).difference(SPECIES_ORDER))
    if unknown:
        raise ValueError(f"{label} contains unexpected species: {unknown}")
    return out


def select_species_thresholds(val: pd.DataFrame, global_threshold: float) -> pd.DataFrame:
    candidates = np.linspace(0.05, 0.95, 181)
    rows: list[dict[str, float | int | str]] = []
    for species in SPECIES_ORDER:
        sub = val.loc[val["species"] == species]
        if sub.empty or sub["y_true"].nunique() < 2:
            raise ValueError(f"Validation data are insufficient for {species}")
        y_true = sub["y_true"].to_numpy(dtype=int)
        y_prob = sub["y_prob"].to_numpy(dtype=float)
        scores = np.array(
            [matthews_corrcoef(y_true, (y_prob >= threshold).astype(int)) for threshold in candidates],
            dtype=float,
        )
        best_index = int(np.nanargmax(scores))
        rows.append(
            {
                "species": species,
                "display_name": SPECIES_LABELS[species],
                "n_validation": len(sub),
                "global_threshold": global_threshold,
                "species_threshold": float(candidates[best_index]),
                "validation_mcc_at_species_threshold": float(scores[best_index]),
            }
        )
    return pd.DataFrame(rows)


def build_operating_points(
    test: pd.DataFrame, thresholds: pd.DataFrame, global_threshold: float
) -> pd.DataFrame:
    threshold_map = thresholds.set_index("species")["species_threshold"].to_dict()
    rows: list[dict[str, float | int | str]] = []
    for species in SPECIES_ORDER:
        sub = test.loc[test["species"] == species]
        y_true = sub["y_true"].to_numpy(dtype=int)
        y_prob = sub["y_prob"].to_numpy(dtype=float)
        for strategy, threshold in (
            ("Global threshold", global_threshold),
            ("Species-specific threshold", float(threshold_map[species])),
        ):
            y_pred = (y_prob >= threshold).astype(int)
            rows.append(
                {
                    "species": species,
                    "display_name": SPECIES_LABELS[species],
                    "strategy": strategy,
                    "threshold": threshold,
                    "n_test": len(sub),
                    "n_positive": int(y_true.sum()),
                    "n_negative": int((1 - y_true).sum()),
                    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                    "mcc": float(matthews_corrcoef(y_true, y_pred)),
                }
            )
    return pd.DataFrame(rows)


def plot_species_thresholds(
    thresholds: pd.DataFrame, global_threshold: float, out_dir: Path
) -> None:
    df = thresholds.sort_values("species_threshold", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8.4, 5.4))

    ax.barh(
        y,
        df["species_threshold"],
        height=0.58,
        color=RED,
        alpha=0.92,
        edgecolor="white",
        linewidth=1.4,
    )
    ax.axvline(
        global_threshold,
        color=DARK,
        linestyle="-",
        linewidth=2.1,
        label=f"Global threshold = {global_threshold:.2f}",
    )
    ax.axvline(
        0.5,
        color=MID_GREY,
        linestyle="--",
        linewidth=1.9,
        label="Default threshold = 0.50",
    )

    for index, row in df.iterrows():
        ax.text(
            min(float(row["species_threshold"]) + 0.014, 0.965),
            index,
            f"{row['species_threshold']:.3f}",
            va="center",
            ha="left",
            fontsize=12,
            fontweight="bold",
            color=DARK,
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white", alpha=0.9)],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["display_name"], fontstyle="italic", fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Selected probability threshold")
    ax.set_title("GF-RC-LightConv species-specific thresholds", pad=16)
    ax.grid(axis="x", color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)
    legend = ax.legend(loc="lower right")
    for text in legend.get_texts():
        text.set_fontweight("bold")

    fig.tight_layout()
    save_figure(fig, out_dir, "Figure4C_final_GF_RC_LightConv_species_thresholds")


def plot_precision_recall_shift(points: pd.DataFrame, out_dir: Path) -> None:
    wide = points.pivot(index="species", columns="strategy", values=["precision", "recall", "n_test"])
    fig, ax = plt.subplots(figsize=(7.2, 6.4))

    max_n = float(points["n_test"].max())
    label_offsets = {
        "GR00070001": (0.009, 0.008),
        "GR00070002": (0.009, 0.006),
        "GR00070003": (0.009, -0.020),
        "GR00070004": (0.009, 0.010),
        "GR00070005": (-0.018, -0.022),
    }

    for species in SPECIES_ORDER:
        row = wide.loc[species]
        recall_global = float(row[("recall", "Global threshold")])
        precision_global = float(row[("precision", "Global threshold")])
        recall_species = float(row[("recall", "Species-specific threshold")])
        precision_species = float(row[("precision", "Species-specific threshold")])
        n_test = float(row[("n_test", "Global threshold")])
        size = 135 + n_test / max_n * 255

        ax.annotate(
            "",
            xy=(recall_species, precision_species),
            xytext=(recall_global, precision_global),
            arrowprops={"arrowstyle": "->", "linewidth": 2.0, "color": "#555555", "alpha": 0.75},
            zorder=2,
        )
        ax.scatter(
            recall_global,
            precision_global,
            s=size,
            color=LIGHT_GREY,
            edgecolor="white",
            linewidth=1.7,
            alpha=0.98,
            zorder=3,
        )
        ax.scatter(
            recall_species,
            precision_species,
            s=size,
            color=RED,
            edgecolor="white",
            linewidth=1.7,
            alpha=0.98,
            zorder=4,
        )

        dx, dy = label_offsets[species]
        ax.text(
            recall_species + dx,
            precision_species + dy,
            SPECIES_LABELS[species],
            fontsize=10.3,
            fontweight="bold",
            fontstyle="italic",
            color=DARK,
            ha="right" if species == "GR00070005" else "left",
            path_effects=[pe.withStroke(linewidth=2.8, foreground="white", alpha=0.95)],
            zorder=5,
        )

    ax.scatter([], [], s=180, color=LIGHT_GREY, edgecolor="white", linewidth=1.5, label="Global threshold")
    ax.scatter([], [], s=180, color=RED, edgecolor="white", linewidth=1.5, label="Species-specific threshold")
    ax.set_xlim(0.40, 1.00)
    ax.set_ylim(0.74, 0.97)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("GF-RC-LightConv precision-recall shifts", pad=16)
    ax.grid(axis="both", color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    clean_axis(ax)
    legend = ax.legend(loc="lower left")
    for text in legend.get_texts():
        text.set_fontweight("bold")

    fig.tight_layout()
    save_figure(fig, out_dir, "Figure4D_final_GF_RC_LightConv_PR_operating_point_shift")


def write_caption(out_dir: Path, global_threshold: float) -> None:
    caption = (
        "Figure 4C-D. Species-specific threshold calibration for the final GF-RC-LightConv model "
        "(seed 42). (C) Decision thresholds selected independently for each species by maximizing "
        "the Matthews correlation coefficient on the validation set (candidate range 0.05-0.95, "
        f"step 0.005). The solid line marks the validation-selected global threshold ({global_threshold:.2f}), "
        "and the dashed line marks the conventional 0.50 threshold. (D) Precision-recall operating "
        "points on the held-out internal test set. Arrows connect each species' global-threshold point "
        "to the point obtained using its fixed validation-selected species threshold. Marker size is "
        "proportional to the species test-set sample size."
    )
    (out_dir / "Figure4C-D_final_GF_RC_LightConv_caption.txt").write_text(caption, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    set_nature_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val = check_predictions(pd.read_csv(args.results_dir / "predictions_val.csv"), "predictions_val.csv")
    test = check_predictions(pd.read_csv(args.results_dir / "predictions_test.csv"), "predictions_test.csv")
    final_metrics = pd.read_csv(args.results_dir / "final_metrics_flat.csv").iloc[0]
    expected_cfg = "joint_species_head_gatedfusion_rc_lightconv"
    if str(final_metrics["cfg"]) != expected_cfg:
        raise ValueError(f"Expected final config {expected_cfg}, found {final_metrics['cfg']}")
    global_threshold = float(final_metrics["best_threshold"])

    thresholds = select_species_thresholds(val, global_threshold)
    operating_points = build_operating_points(test, thresholds, global_threshold)

    thresholds.to_csv(args.out_dir / "Figure4C_final_GF_RC_LightConv_thresholds.csv", index=False)
    operating_points.to_csv(args.out_dir / "Figure4D_final_GF_RC_LightConv_PR_operating_points.csv", index=False)
    plot_species_thresholds(thresholds, global_threshold, args.out_dir)
    plot_precision_recall_shift(operating_points, args.out_dir)
    write_caption(args.out_dir, global_threshold)

    metadata = {
        "model_configuration": expected_cfg,
        "checkpoint_filename": "best_model.pt",
        "checkpoint_sha256": "739b5c6b6373b0dcec3840b6e8101461eaf0e65a0189b0091b6102799228b5b6",
        "source_validation_predictions": str(args.results_dir / "predictions_val.csv"),
        "source_test_predictions": str(args.results_dir / "predictions_test.csv"),
        "seed": int(final_metrics["seed"]),
        "global_threshold": global_threshold,
        "species_threshold_selection": "maximum validation MCC",
        "threshold_grid": {"minimum": 0.05, "maximum": 0.95, "step": 0.005},
    }
    (args.out_dir / "Figure4C-D_final_GF_RC_LightConv_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(thresholds.to_string(index=False))
    print()
    print(operating_points.to_string(index=False))
    print(f"\nSaved to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
