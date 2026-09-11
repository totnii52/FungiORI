#!/usr/bin/env python
"""Build S. pombe long-window datasets with strict GC matching and chromosome splits."""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ACCESSION_TO_FASTA = {
    "NC_003424.3": "chr1",
    "NC_003423.3": "chr2",
    "NC_003421.2": "chr3",
}
SPLIT_BY_ACCESSION = {
    "NC_003424.3": "train",
    "NC_003423.3": "dev",
    "NC_003421.2": "test",
}


def read_genome(archive: Path):
    genome = {}
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not name.endswith(".fa") or "/._" in name:
                continue
            lines = zf.read(name).decode("ascii").splitlines()
            genome[Path(name).stem] = "".join(lines[1:]).upper()
    return genome


def gc_fraction(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq)


def center_bounds(center: int, length: int, chrom_len: int):
    start = center - length // 2
    end = start + length
    if start < 0:
        start, end = 0, length
    if end > chrom_len:
        end, start = chrom_len, chrom_len - length
    return start, end


def overlaps(start: int, end: int, intervals):
    return any(start < b and a < end for a, b in intervals)


def candidate_pool(chrom: str, sequence: str, length: int, forbidden, rng, n_candidates: int):
    rows = []
    # A fixed genomic sweep is essential for rare low-GC windows; purely random
    # draws can miss the tails even when suitable windows exist.
    offset = rng.randrange(0, 100)
    for start in range(offset, len(sequence) - length + 1, 100):
        end = start + length
        if overlaps(start, end, forbidden):
            continue
        seq = sequence[start:end]
        if set(seq) - set("ACGT"):
            continue
        rows.append({"chrom": chrom, "window_start": start, "window_end": end,
                     "gc": gc_fraction(seq)})
    attempts = 0
    max_attempts = n_candidates * 100
    while len(rows) < n_candidates and attempts < max_attempts:
        attempts += 1
        start = rng.randrange(0, len(sequence) - length + 1)
        end = start + length
        if overlaps(start, end, forbidden):
            continue
        seq = sequence[start:end]
        if set(seq) - set("ACGT"):
            continue
        rows.append({"chrom": chrom, "window_start": start, "window_end": end,
                     "gc": gc_fraction(seq)})
    return rows


def strict_match(positives: pd.DataFrame, candidates: list[dict], reference: str,
                 bin_width: float, rng):
    bins = defaultdict(list)
    for candidate in candidates:
        key = int(np.floor(candidate["gc"] / bin_width + 1e-12))
        bins[key].append(candidate)
    for values in bins.values():
        rng.shuffle(values)

    used_starts = set()
    negatives = []
    matched_indices = []
    unmatched_ids = []
    order = list(positives.index)
    rng.shuffle(order)
    for idx in order:
        pos = positives.loc[idx]
        key = int(np.floor(float(pos.gc) / bin_width + 1e-12))
        chosen = None
        while bins[key]:
            candidate = bins[key].pop()
            if candidate["window_start"] not in used_starts:
                chosen = candidate
                break
        if chosen is None:
            unmatched_ids.append(str(pos.sample_id))
            continue
        used_starts.add(chosen["window_start"])
        chosen = dict(chosen)
        chosen["sequence"] = reference[chosen["window_start"]:chosen["window_end"]]
        chosen.update({
            "sample_id": str(pos.sample_id).replace("_pos_", "_neg_"),
            "label": 0,
            "accession": pos.accession,
            "ori_start": -1,
            "ori_end": -1,
            "target_len": int(pos.target_len),
            "source": "negative_same_chrom_strict_gc_bin",
            "matched_positive_id": pos.sample_id,
            "gc_bin": key,
        })
        negatives.append(chosen)
        matched_indices.append(idx)
    return pd.DataFrame(negatives), matched_indices, unmatched_ids


def validate_and_summarize(all_df: pd.DataFrame, bin_width: float):
    summary = {"gc_bin_width": bin_width, "splits": {}, "validation": {}}
    for split, sdf in all_df.groupby("split"):
        pos = sdf[sdf.label == 1]
        neg = sdf[sdf.label == 0]
        pos_bins = pos.gc_bin.value_counts().sort_index()
        neg_bins = neg.gc_bin.value_counts().sort_index()
        summary["splits"][split] = {
            "chromosome": sorted(sdf.accession.unique().tolist()),
            "positive_n": int(len(pos)), "negative_n": int(len(neg)),
            "positive_gc_mean": float(pos.gc.mean()),
            "negative_gc_mean": float(neg.gc.mean()),
            "absolute_mean_gc_difference": float(abs(pos.gc.mean() - neg.gc.mean())),
            "gc_bin_counts_identical": bool(pos_bins.equals(neg_bins)),
        }
    split_sets = {s: set(g.sequence) for s, g in all_df.groupby("split")}
    pairs = [("train", "dev"), ("train", "test"), ("dev", "test")]
    summary["validation"] = {
        "all_sequences_exact_length": bool((all_df.sequence.str.len() == all_df.target_len).all()),
        "all_sequences_acgt_only": bool(all_df.sequence.map(lambda s: not (set(s) - set("ACGT"))).all()),
        "duplicate_sequences": int(all_df.sequence.duplicated().sum()),
        "cross_split_exact_overlaps": {
            f"{a}_vs_{b}": len(split_sets[a] & split_sets[b]) for a, b in pairs
        },
        "chromosomes_disjoint": all(
            set(all_df.loc[all_df.split == a, "accession"]).isdisjoint(
                set(all_df.loc[all_df.split == b, "accession"])) for a, b in pairs
        ),
    }
    return summary


def build_length(coords: pd.DataFrame, genome, length: int, out_dir: Path,
                 bin_width: float, seed: int, candidate_multiplier: int,
                 exclusion_flank: int):
    rng = random.Random(seed + length)
    positive_rows = []
    forbidden_by_chrom = defaultdict(list)
    for i, row in coords.iterrows():
        accession = str(row.accession)
        chrom = ACCESSION_TO_FASTA[accession]
        center = (int(row.start) + int(row.end)) // 2
        start, end = center_bounds(center, length, len(genome[chrom]))
        sequence = genome[chrom][start:end]
        positive_rows.append({
            "sample_id": f"GR00070004_L{length}_pos_{i + 1:04d}",
            "sequence": sequence, "label": 1, "accession": accession,
            "chrom": chrom, "ori_start": int(row.start), "ori_end": int(row.end),
            "window_start": start, "window_end": end, "target_len": length,
            "gc": gc_fraction(sequence), "source": "internal_positive_centered",
            "matched_positive_id": "", "gc_bin": int(np.floor(gc_fraction(sequence) / bin_width + 1e-12)),
        })
        forbidden_by_chrom[chrom].append((max(0, start - exclusion_flank),
                                          min(len(genome[chrom]), end + exclusion_flank)))
    positives = pd.DataFrame(positive_rows)

    negative_parts = []
    matched_positive_indices = []
    unmatched_positive_ids = []
    for accession, pos_chr in positives.groupby("accession"):
        chrom = ACCESSION_TO_FASTA[accession]
        pool = candidate_pool(
            chrom, genome[chrom], length, forbidden_by_chrom[chrom], rng,
            max(len(pos_chr) * candidate_multiplier, 2000),
        )
        neg_chr, matched_chr, unmatched_chr = strict_match(
            pos_chr, pool, genome[chrom], bin_width, rng)
        negative_parts.append(neg_chr)
        matched_positive_indices.extend(matched_chr)
        unmatched_positive_ids.extend(unmatched_chr)
    positives = positives.loc[sorted(matched_positive_indices)].copy()
    negatives = pd.concat(negative_parts, ignore_index=True)
    all_df = pd.concat([positives, negatives], ignore_index=True)
    all_df["split"] = all_df.accession.map(SPLIT_BY_ACCESSION)
    all_df["genomic_block_250kb"] = all_df.apply(
        lambda r: f"{r.accession}_block_{int(r.window_start) // 250_000:03d}", axis=1)
    all_df = all_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "sequence", "label", "sample_id", "accession", "chrom", "ori_start", "ori_end",
        "window_start", "window_end", "target_len", "gc", "gc_bin", "source",
        "matched_positive_id", "genomic_block_250kb", "split",
    ]
    for split in ["train", "dev", "test"]:
        all_df.loc[all_df.split == split, columns].to_csv(out_dir / f"{split}.csv", index=False)
    all_df[columns].to_csv(out_dir / "all.csv", index=False)
    summary = validate_and_summarize(all_df, bin_width)
    summary.update({
        "window_bp": length, "seed": seed,
        "original_positive_n": int(len(positive_rows)),
        "unmatched_positive_n": int(len(unmatched_positive_ids)),
        "unmatched_positive_ids": unmatched_positive_ids,
        "split_definition": SPLIT_BY_ACCESSION,
        "negative_exclusion_flank_bp": exclusion_flank,
        "negative_sampling": "same chromosome and exact 1%-wide GC bin as its paired positive",
    })
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--positive-bed", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[1600, 2000, 2400])
    ap.add_argument("--gc-bin-width", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--candidate-multiplier", type=int, default=80)
    ap.add_argument("--exclusion-flank", type=int, default=2400)
    args = ap.parse_args()

    genome = read_genome(args.archive)
    coords = pd.read_csv(args.positive_bed, sep="\t", header=None,
                         names=["accession", "start", "end", "source_id"])
    results = {}
    for length in args.lengths:
        results[str(length)] = build_length(
            coords, genome, length, args.out_root / f"L{length}", args.gc_bin_width,
            args.seed, args.candidate_multiplier, args.exclusion_flank)
        print(f"[OK] L{length}: {json.dumps(results[str(length)]['splits'], ensure_ascii=False)}")
    (args.out_root / "all_lengths_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
