#!/usr/bin/env python3
"""Audit external ORI predictions against internal splits and plot five ROC curves."""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


ROUTES = {
    "P_pastoris": ("GR00070001", 1000),
    "S_cerevisiae": ("GR00070002", 1000),
    "C_glabrata": ("GR00070003", 200),
    "S_pombe": ("GR00070004", 800),
    "K_lactis": ("GR00070005", 400),
}
DISPLAY = {
    "S_cerevisiae": "S. cerevisiae",
    "S_pombe": "S. pombe",
    "C_glabrata": "C. glabrata",
    "P_pastoris": "P. pastoris",
    "K_lactis": "K. lactis",
}
ORDER = ["S_cerevisiae", "S_pombe", "C_glabrata", "P_pastoris", "K_lactis"]
COLORS = {
    "S_cerevisiae": "#4477AA",
    "S_pombe": "#EE6677",
    "C_glabrata": "#228833",
    "P_pastoris": "#CCBB44",
    "K_lactis": "#AA3377",
}
S_CEREVISIAE_CHROMS = {
    f"chr{i}": accession for i, accession in enumerate(
        [
            "NC_001133.9", "NC_001134.8", "NC_001135.5", "NC_001136.10",
            "NC_001137.3", "NC_001138.5", "NC_001139.9", "NC_001140.6",
            "NC_001141.2", "NC_001142.9", "NC_001143.9", "NC_001144.5",
            "NC_001145.3", "NC_001146.8", "NC_001147.6", "NC_001148.4",
        ], start=1
    )
}
S_POMBE_CHROMS = {
    "chr1": "NC_003424.3", "chr2": "NC_003423.3", "chr3": "NC_003421.2",
}
RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--kmer-k", type=int, default=15)
    parser.add_argument("--containment-threshold", type=float, default=0.80)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def clean_sequence(value: object) -> str:
    return re.sub(r"[^ACGTN]", "", str(value).upper())


def reverse_complement(sequence: str) -> str:
    return sequence.translate(RC_TABLE)[::-1]


def canonical_sequence(sequence: str) -> str:
    sequence = clean_sequence(sequence)
    return min(sequence, reverse_complement(sequence))


def canonical_kmers(sequence: str, k: int) -> set[str]:
    sequence = clean_sequence(sequence)
    if len(sequence) < k:
        return {canonical_sequence(sequence)} if sequence else set()
    return {
        min(sequence[i:i + k], reverse_complement(sequence[i:i + k]))
        for i in range(len(sequence) - k + 1)
    }


def normalize_external_chrom(row: pd.Series) -> str:
    source = row["source"]
    if source in ("C_glabrata", "P_pastoris", "K_lactis"):
        return str(row.get("fasta_id", row.get("chrom", "")))
    chrom = str(row.get("chrom", "")).strip().lower().replace("chromosome", "chr")
    chrom = re.sub(r"^chr0+", "chr", chrom)
    if source == "S_cerevisiae":
        return chrom
    return S_POMBE_CHROMS.get(chrom, str(row.get("chrom", "")))


def load_external(root: Path) -> pd.DataFrame:
    inputs = [
        root / "external_validation_results_species_aware" / "predictions_external_species_aware.csv",
        root / "external_validation_three_species_results" / "predictions_external_species_aware.csv",
    ]
    frames = []
    for path in inputs:
        frame = pd.read_csv(path)
        frame["prediction_source_file"] = str(path)
        frames.append(frame)
    external = pd.concat(frames, ignore_index=True, sort=False)
    external["sequence"] = external["sequence"].map(clean_sequence)
    external["canonical_sequence"] = external["sequence"].map(canonical_sequence)
    external["chrom_key"] = external.apply(normalize_external_chrom, axis=1)
    external["window_start"] = pd.to_numeric(
        external["window_start_0"].combine_first(external["start"]), errors="coerce"
    )
    external["window_end"] = pd.to_numeric(
        external["window_end_0"].combine_first(external["end"]), errors="coerce"
    )
    return external


def load_internal(root: Path) -> pd.DataFrame:
    data_root = root / "outputs_stage2_dnabert2_baseline_custom_windows" / "data" / "near_only"
    frames = []
    for source, (route, length) in ROUTES.items():
        folder = data_root / route / f"L{length}" / "seed2026"
        for split, filename in (("train", "train.csv"), ("validation", "dev.csv"), ("test", "test.csv")):
            frame = pd.read_csv(folder / filename)
            frame = frame.copy()
            frame["internal_split"] = split
            frame["external_source"] = source
            frame["internal_source_file"] = str(folder / filename)
            frame["sequence"] = frame["sequence"].map(clean_sequence)
            frame["canonical_sequence"] = frame["sequence"].map(canonical_sequence)
            frame["chrom_key"] = frame["chrom_resolved"].fillna(frame["chrom"]).astype(str)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False)


def interval_match(external: pd.DataFrame, internal: pd.DataFrame) -> dict[int, dict]:
    result = {}
    grouped = {}
    for key, frame in internal.groupby(["external_source", "chrom_key"], sort=False):
        records = sorted(
            ((int(r.start), int(r.end), r.internal_split, r.sample_id) for r in frame.itertuples()),
            key=lambda x: x[0],
        )
        grouped[key] = (records, [record[0] for record in records])
    for idx, row in external.iterrows():
        if pd.isna(row["window_start"]) or pd.isna(row["window_end"]):
            continue
        records, starts = grouped.get((row["source"], row["chrom_key"]), ([], []))
        start, end = int(row["window_start"]), int(row["window_end"])
        stop = bisect_left(starts, end)
        hits = [record for record in records[:stop] if record[1] > start]
        if hits:
            result[idx] = {
                "coordinate_overlap": True,
                "coordinate_overlap_splits": ";".join(sorted({hit[2] for hit in hits})),
                "coordinate_overlap_internal_ids": ";".join(str(hit[3]) for hit in hits[:20]),
                "coordinate_overlap_count": len(hits),
            }
    return result


def sequence_match(external: pd.DataFrame, internal: pd.DataFrame, k: int) -> dict[int, dict]:
    result = {}
    for source in ORDER:
        query = external[external["source"] == source]
        reference = internal[internal["external_source"] == source].reset_index(drop=True)
        exact_index = defaultdict(list)
        kmer_sets = []
        inverted = defaultdict(list)
        for ref_idx, row in reference.iterrows():
            exact_index[row["canonical_sequence"]].append(ref_idx)
            tokens = canonical_kmers(row["sequence"], k)
            kmer_sets.append(tokens)
            for token in tokens:
                inverted[token].append(ref_idx)
        for ext_idx, row in query.iterrows():
            exact_hits = exact_index.get(row["canonical_sequence"], [])
            tokens = canonical_kmers(row["sequence"], k)
            counts = Counter()
            for token in tokens:
                counts.update(inverted.get(token, ()))
            best_idx, best_score = None, 0.0
            for ref_idx, shared in counts.items():
                score = shared / max(1, min(len(tokens), len(kmer_sets[ref_idx])))
                if score > best_score:
                    best_idx, best_score = ref_idx, score
            match_idx = exact_hits[0] if exact_hits else best_idx
            match = reference.iloc[match_idx] if match_idx is not None else None
            result[ext_idx] = {
                "exact_or_rc_overlap": bool(exact_hits),
                "max_internal_kmer_containment": float(1.0 if exact_hits else best_score),
                "sequence_match_internal_split": "" if match is None else match["internal_split"],
                "sequence_match_internal_id": "" if match is None else match["sample_id"],
            }
    return result


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n_bootstrap: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(n_bootstrap):
        selected = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        values.append(roc_auc_score(y[selected], p[selected]))
    return tuple(np.percentile(values, [2.5, 97.5]))


def main() -> None:
    args = parse_args()
    root, outdir = args.project_root.resolve(), args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    external, internal = load_external(root), load_internal(root)

    coordinate = interval_match(external, internal)
    sequence = sequence_match(external, internal, args.kmer_k)
    for idx in external.index:
        for key, value in {
            "coordinate_overlap": False,
            "coordinate_overlap_splits": "",
            "coordinate_overlap_internal_ids": "",
            "coordinate_overlap_count": 0,
            "exact_or_rc_overlap": False,
            "max_internal_kmer_containment": 0.0,
            "sequence_match_internal_split": "",
            "sequence_match_internal_id": "",
        }.items():
            external.at[idx, key] = coordinate.get(idx, {}).get(key, sequence.get(idx, {}).get(key, value))
    external["high_sequence_containment"] = external["max_internal_kmer_containment"] >= args.containment_threshold
    external["remove_internal_overlap"] = (
        external["coordinate_overlap"].astype(bool)
        | external["exact_or_rc_overlap"].astype(bool)
        | external["high_sequence_containment"].astype(bool)
    )
    external["overlap_reason"] = external.apply(
        lambda row: ";".join([
            reason for flag, reason in (
                (row["coordinate_overlap"], "genomic_interval"),
                (row["exact_or_rc_overlap"], "exact_or_reverse_complement"),
                (row["high_sequence_containment"], f"kmer_containment_ge_{args.containment_threshold:.2f}"),
            ) if bool(flag)
        ]), axis=1,
    )

    cleaned = external.loc[~external["remove_internal_overlap"]].copy()
    metrics = []
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    for number, source in enumerate(ORDER):
        frame = cleaned[cleaned["source"] == source]
        y = frame["label"].astype(int).to_numpy()
        p = frame["probability"].astype(float).to_numpy()
        if len(np.unique(y)) != 2:
            raise RuntimeError(f"{source} has fewer than two classes after overlap removal")
        auc = roc_auc_score(y, p)
        low, high = bootstrap_ci(y, p, args.bootstrap, args.seed + number)
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=2.2, color=COLORS[source], label=f"{DISPLAY[source]} (AUC = {auc:.3f})")
        original = external[external["source"] == source]
        metrics.append({
            "source": source,
            "display_name": DISPLAY[source],
            "n_original": len(original),
            "n_removed": int(original["remove_internal_overlap"].sum()),
            "n_retained": len(frame),
            "n_positive": int((y == 1).sum()),
            "n_negative": int((y == 0).sum()),
            "roc_auc": auc,
            "roc_auc_ci95_low": low,
            "roc_auc_ci95_high": high,
        })
    ax.plot([0, 1], [0, 1], linestyle="--", lw=1.2, color="#777777", label="Chance")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title("External validation across five yeast species", pad=12)
    ax.grid(True, color="#DDDDDD", linewidth=0.7, alpha=0.7)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(outdir / "external_five_species_roc_auc.png", dpi=400, bbox_inches="tight")
    fig.savefig(outdir / "external_five_species_roc_auc.pdf", bbox_inches="tight")
    plt.close(fig)

    external.to_csv(outdir / "internal_overlap_audit_all_samples.csv", index=False)
    external.loc[external["remove_internal_overlap"]].to_csv(outdir / "removed_internal_overlaps.csv", index=False)
    cleaned.to_csv(outdir / "predictions_five_species_no_internal_overlap.csv", index=False)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(outdir / "metrics_by_species_roc_auc.csv", index=False)
    summary = {
        "input_prediction_files": sorted(external["prediction_source_file"].unique().tolist()),
        "internal_data_root": str(root / "outputs_stage2_dnabert2_baseline_custom_windows/data/near_only"),
        "internal_splits_checked": ["train", "validation", "test"],
        "overlap_rules": [
            "same-species genomic window intersection on normalized reference sequence IDs",
            "exact forward or reverse-complement sequence match",
            f"canonical {args.kmer_k}-mer containment >= {args.containment_threshold:.2f} using every offset",
        ],
        "counts": metrics,
    }
    (outdir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = metrics_df.copy()
    table["roc_auc"] = table["roc_auc"].map(lambda value: f"{value:.3f}")
    table["roc_auc_95_ci"] = metrics_df.apply(
        lambda row: f"{row.roc_auc_ci95_low:.3f}-{row.roc_auc_ci95_high:.3f}", axis=1
    )
    rows = "\n".join(
        f"| {row.display_name} | {row.n_original} | {row.n_removed} | {row.n_retained} | "
        f"{row.n_positive} | {row.n_negative} | {row.roc_auc} | {row.roc_auc_95_ci} |"
        for row in table.itertuples()
    )
    readme = f"""# Five-species external validation after internal-overlap audit

This directory combines the species-aware predictions from the two-species and
three-species evaluations into one ROC figure. Original prediction and result
files are preserved in their existing directories.

## Source data and code

- `external_validation_dataset/external_ori_binary.csv` was prepared from the
  S. cerevisiae and S. pombe archives by `scripts/prepare_external_ori_binary.py`.
- `external_validation_three_species_dataset/external_ori_three_species.csv`
  was prepared from the P. pastoris spreadsheet, C. glabrata PDF, K. lactis CSV,
  and matching reference FASTA files by `scripts/prepare_external_three_species_v2.py`.
- Predictions were generated with the species-aware evaluators
  `scripts/evaluate_external_ori_species_aware.py` and
  `scripts/evaluate_external_ori_five_species.py` using
  `outputs_final_rc_gatedfusion_checkpoint/seed_42/best_model.pt`.
- The internal comparison data are the exact train, validation, and test files
  loaded by the model from
  `outputs_stage2_dnabert2_baseline_custom_windows/data/near_only`.

## Audit and removal rules

An external sample is removed when any same-species internal sample satisfies at
least one rule: overlapping genomic windows after chromosome normalization; an
exact forward or reverse-complement sequence match; or canonical {args.kmer_k}-mer
containment of at least {args.containment_threshold:.2f}, calculated at every sequence offset.

| Species | Original | Removed | Retained | Positive | Negative | ROC-AUC | Bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
{rows}

The cleaned P. pastoris, C. glabrata, and K. lactis sets retain only 6, 10, and
3 positive samples, respectively. Their ROC estimates therefore have substantial
uncertainty and should not be presented as strong independent-generalization
evidence without collecting additional non-overlapping positives.

## Outputs

- `external_five_species_roc_auc.png` and `.pdf`: combined ROC figure.
- `metrics_by_species_roc_auc.csv`: ROC-AUC and stratified-bootstrap confidence intervals.
- `predictions_five_species_no_internal_overlap.csv`: retained predictions.
- `removed_internal_overlaps.csv`: removed samples and reasons.
- `internal_overlap_audit_all_samples.csv`: complete sample-level audit.
- `audit_summary.json`: machine-readable inputs, rules, and counts.

Reproduce from the project root:

```bash
python3 scripts/audit_and_plot_external_five_species.py \\
  --project-root . \\
  --outdir external_validation_five_species_results_clean
```
"""
    (outdir / "README.md").write_text(readme, encoding="utf-8")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
