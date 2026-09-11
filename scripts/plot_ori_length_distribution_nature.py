#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Nature/Cell-style visualization of ORI sequence length distributions by species.

Input:
    DeOri.zip

The script recursively reads FASTA-like files in the zip archive and groups sequences by:
    GR00070001, GR00070002, GR00070003, GR00070004, GR00070005

Outputs:
    figures_ori_length_distribution/
        Fig_ORI_length_distribution_violin_box_jitter.png/pdf
        Fig_ORI_length_distribution_histograms.png/pdf
        ori_length_distribution_by_species.csv
        ori_length_summary_by_species.csv
"""

import re
import zipfile
import argparse
from pathlib import Path
from io import TextIOWrapper

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SPECIES_ORDER = [
    "GR00070001",
    "GR00070002",
    "GR00070003",
    "GR00070004",
    "GR00070005",
]

SPECIES_NAME_MAP = {
    "GR00070001": "GR00070001\nP. pastoris",
    "GR00070002": "GR00070002\nS. cerevisiae",
    "GR00070003": "GR00070003\nC. glabrata",
    "GR00070004": "GR00070004\nS. pombe",
    "GR00070005": "GR00070005\nK. lactis",
}

# Nature/Cell-like muted color palette
SPECIES_COLORS = {
    "GR00070001": "#3B5B92",
    "GR00070002": "#008B8B",
    "GR00070003": "#C77C2C",
    "GR00070004": "#8E5EA2",
    "GR00070005": "#B23A48",
}


def set_nature_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "font.weight": "bold",

        "axes.labelsize": 18,
        "axes.labelweight": "bold",
        "axes.titlesize": 19,
        "axes.titleweight": "bold",
        "axes.linewidth": 1.8,

        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "xtick.major.size": 6,
        "ytick.major.size": 6,

        "legend.fontsize": 13,
        "figure.titlesize": 22,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
    })


def pretty_species(sp):
    return SPECIES_NAME_MAP.get(sp, sp)


def infer_species_from_path(path_str):
    m = re.search(r"GR\d{8}", path_str)
    if m:
        return m.group(0)
    return None


def is_fasta_like(filename):
    name = filename.lower()
    return name.endswith((
        ".fa", ".fasta", ".fas", ".fna", ".ffn", ".txt", ".seq"
    ))


def parse_fasta_stream(handle):
    """
    Yield (header, sequence) from a FASTA-like text stream.
    """
    header = None
    seq_parts = []

    for raw_line in handle:
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith(">"):
            if header is not None:
                yield header, "".join(seq_parts)
            header = line[1:].strip()
            seq_parts = []
        else:
            if header is not None:
                seq_parts.append(line)

    if header is not None:
        yield header, "".join(seq_parts)


def load_lengths_from_deori_zip(deori_zip):
    deori_zip = Path(deori_zip)

    if not deori_zip.exists():
        raise FileNotFoundError(f"Cannot find DeOri zip: {deori_zip}")

    records = []

    with zipfile.ZipFile(deori_zip, "r") as zf:
        names = zf.namelist()

        fasta_files = [
            n for n in names
            if (not n.endswith("/")) and is_fasta_like(n)
        ]

        if not fasta_files:
            raise RuntimeError(
                f"No FASTA-like files found in {deori_zip}. "
                f"Please check file extensions."
            )

        print(f"[INFO] Found {len(fasta_files)} FASTA-like files in {deori_zip}")

        for member in fasta_files:
            sp = infer_species_from_path(member)

            if sp is None or sp not in SPECIES_ORDER:
                continue

            try:
                with zf.open(member, "r") as raw:
                    handle = TextIOWrapper(raw, encoding="utf-8", errors="ignore")

                    n_seq = 0
                    for header, seq in parse_fasta_stream(handle):
                        seq = re.sub(r"\s+", "", seq).upper()
                        seq = re.sub(r"[^ACGTN]", "", seq)

                        if len(seq) == 0:
                            continue

                        records.append({
                            "species": sp,
                            "source_file": member,
                            "header": header,
                            "length": len(seq),
                            "n_count": seq.count("N"),
                            "n_fraction": seq.count("N") / len(seq),
                            "gc_fraction": (seq.count("G") + seq.count("C")) / len(seq),
                        })
                        n_seq += 1

                    print(f"[INFO] {sp}: {member} -> {n_seq} sequences")

            except Exception as e:
                print(f"[WARN] Failed to parse {member}: {e}")

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError(
            "No valid ORI sequences parsed. "
            "Please check whether GR IDs exist in file paths/names."
        )

    df["species_order"] = df["species"].map({s: i for i, s in enumerate(SPECIES_ORDER)})
    df = df.sort_values(["species_order", "length"]).reset_index(drop=True)

    return df


def summarize_lengths(df):
    summary = (
        df.groupby("species")
        .agg(
            n=("length", "count"),
            min_len=("length", "min"),
            q1_len=("length", lambda x: np.percentile(x, 25)),
            median_len=("length", "median"),
            mean_len=("length", "mean"),
            q3_len=("length", lambda x: np.percentile(x, 75)),
            max_len=("length", "max"),
            std_len=("length", "std"),
            mean_gc=("gc_fraction", "mean"),
            mean_n_fraction=("n_fraction", "mean"),
        )
        .reset_index()
    )

    summary["species_order"] = summary["species"].map({s: i for i, s in enumerate(SPECIES_ORDER)})
    summary = summary.sort_values("species_order").drop(columns=["species_order"])

    return summary


def plot_violin_box_jitter(df, summary, output_dir):
    set_nature_style()

    fig, ax = plt.subplots(figsize=(12.8, 7.8))

    data = [
        df[df["species"] == sp]["length"].to_numpy()
        for sp in SPECIES_ORDER
        if sp in df["species"].unique()
    ]

    species_present = [
        sp for sp in SPECIES_ORDER
        if sp in df["species"].unique()
    ]

    positions = np.arange(1, len(species_present) + 1)

    # Violin plot
    vp = ax.violinplot(
        data,
        positions=positions,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )

    for body, sp in zip(vp["bodies"], species_present):
        body.set_facecolor(SPECIES_COLORS[sp])
        body.set_edgecolor("black")
        body.set_alpha(0.55)
        body.set_linewidth(1.2)

    # Boxplot overlay
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.22,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=2.0),
        boxprops=dict(facecolor="white", color="black", linewidth=1.5),
        whiskerprops=dict(color="black", linewidth=1.4),
        capprops=dict(color="black", linewidth=1.4),
    )

    # Jitter points
    rng = np.random.default_rng(2026)

    for pos, sp, arr in zip(positions, species_present, data):
        n = len(arr)

        # avoid too many points overwhelming the figure
        if n > 600:
            arr_plot = rng.choice(arr, size=600, replace=False)
        else:
            arr_plot = arr

        jitter = rng.normal(loc=0.0, scale=0.055, size=len(arr_plot))

        ax.scatter(
            np.full(len(arr_plot), pos) + jitter,
            arr_plot,
            s=20,
            color=SPECIES_COLORS[sp],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.72,
            zorder=3,
        )

    # Median labels
    for pos, sp in zip(positions, species_present):
        med = float(summary.loc[summary["species"] == sp, "median_len"].iloc[0])
        n = int(summary.loc[summary["species"] == sp, "n"].iloc[0])

        ax.text(
            pos,
            med,
            f"Median={med:.0f}\nn={n}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor="none",
                alpha=0.78,
            ),
            zorder=6,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        [pretty_species(sp) for sp in species_present],
        fontweight="bold",
    )

    ax.set_ylabel("ORI sequence length (bp)")
    ax.set_xlabel("Species")
    ax.set_title(
        "ORI sequence length distribution across five fungal species",
        pad=16,
        fontweight="bold",
    )

    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    out_png = Path(output_dir) / "Fig_ORI_length_distribution_violin_box_jitter.png"
    out_pdf = Path(output_dir) / "Fig_ORI_length_distribution_violin_box_jitter.pdf"

    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] saved: {out_png}")
    print(f"[OK] saved: {out_pdf}")


def plot_histograms(df, output_dir):
    set_nature_style()

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8))
    axes = axes.flatten()

    for i, sp in enumerate(SPECIES_ORDER):
        ax = axes[i]
        sub = df[df["species"] == sp]

        if sub.empty:
            ax.axis("off")
            continue

        lengths = sub["length"].to_numpy()

        # robust bins
        n_bins = min(35, max(10, int(np.sqrt(len(lengths)))))

        ax.hist(
            lengths,
            bins=n_bins,
            density=True,
            color=SPECIES_COLORS[sp],
            edgecolor="black",
            linewidth=0.7,
            alpha=0.72,
        )

        med = np.median(lengths)
        mean = np.mean(lengths)

        ax.axvline(
            med,
            color="black",
            linewidth=2.2,
            linestyle="-",
            label=f"Median={med:.0f} bp",
        )

        ax.axvline(
            mean,
            color="black",
            linewidth=2.0,
            linestyle="--",
            label=f"Mean={mean:.0f} bp",
        )

        ax.set_title(pretty_species(sp), pad=10)
        ax.set_xlabel("ORI length (bp)")
        ax.set_ylabel("Density")

        ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.30)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.legend(frameon=False, fontsize=10.5)

    axes[-1].axis("off")

    fig.suptitle(
        "Species-specific ORI length density distributions",
        y=1.02,
        fontweight="bold",
    )

    fig.tight_layout()

    out_png = Path(output_dir) / "Fig_ORI_length_distribution_histograms.png"
    out_pdf = Path(output_dir) / "Fig_ORI_length_distribution_histograms.pdf"

    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] saved: {out_png}")
    print(f"[OK] saved: {out_pdf}")


def plot_ecdf(df, output_dir):
    set_nature_style()

    fig, ax = plt.subplots(figsize=(10.8, 7.4))

    for sp in SPECIES_ORDER:
        sub = df[df["species"] == sp]
        if sub.empty:
            continue

        lengths = np.sort(sub["length"].to_numpy())
        y = np.arange(1, len(lengths) + 1) / len(lengths)

        ax.step(
            lengths,
            y,
            where="post",
            linewidth=3.0,
            color=SPECIES_COLORS[sp],
            label=pretty_species(sp).replace("\n", " "),
        )

    ax.set_xlabel("ORI sequence length (bp)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title(
        "Empirical cumulative distribution of ORI lengths",
        pad=16,
        fontweight="bold",
    )

    ax.set_ylim(0, 1.02)
    ax.grid(axis="both", linestyle="--", linewidth=0.8, alpha=0.32)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()

    out_png = Path(output_dir) / "Fig_ORI_length_distribution_ECDF.png"
    out_pdf = Path(output_dir) / "Fig_ORI_length_distribution_ECDF.pdf"

    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] saved: {out_png}")
    print(f"[OK] saved: {out_pdf}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--deori_zip",
        type=str,
        default="DeOri.zip",
        help="Path to DeOri.zip containing original ORI FASTA files.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="figures_ori_length_distribution",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_lengths_from_deori_zip(args.deori_zip)
    summary = summarize_lengths(df)

    df.to_csv(output_dir / "ori_length_distribution_by_species.csv", index=False)
    summary.to_csv(output_dir / "ori_length_summary_by_species.csv", index=False)

    print("\n===== ORI LENGTH SUMMARY BY SPECIES =====")
    print(summary.to_string(index=False))

    plot_violin_box_jitter(df, summary, output_dir)
    plot_histograms(df, output_dir)
    plot_ecdf(df, output_dir)

    print(f"\n[OK] All figures and tables saved in: {output_dir}")


if __name__ == "__main__":
    main()