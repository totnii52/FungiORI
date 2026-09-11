#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare a leakage-aware external binary ORI benchmark from the uploaded
S. cerevisiae and S. pombe OriDB archives.

Primary design
--------------
* Positive samples: centred fixed-length windows around high-confidence
  OriDB annotations (Confirmed by default).
* Negative samples: length-matched, chromosome-matched near-origin windows
  that do not overlap any annotated origin (Confirmed/Likely/Dubious).
* The two sources are merged into one binary task. ``source`` is retained only
  for audit and is not required by the classifier.
* Exact/RC duplicates are removed. Optionally, sequences highly similar to the
  original training set are removed using k-mer containment.

The defaults match the final model's training windows:
  S. cerevisiae -> 1000 bp (GR00070002)
  S. pombe      ->  800 bp (GR00070004)

Python 3.8+.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

DNA_RE = re.compile(r"[^ACGTN]")
RC_TABLE = str.maketrans("ACGTN", "TGCAN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a combined external ORI/non-ORI benchmark."
    )
    parser.add_argument("--cerevisiae-zip", type=Path, required=True)
    parser.add_argument("--pombe-zip", type=Path, required=True)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("external_validation_dataset"),
    )
    parser.add_argument("--window-cerevisiae", type=int, default=1000)
    parser.add_argument("--window-pombe", type=int, default=800)
    parser.add_argument(
        "--positive-status",
        nargs="+",
        default=["Confirmed"],
        help=(
            "OriDB statuses treated as positives. Primary analysis should use "
            "Confirmed. A sensitivity analysis may add Likely."
        ),
    )
    parser.add_argument(
        "--negative-ratio",
        type=float,
        default=1.0,
        help="Number of negatives per retained positive.",
    )
    parser.add_argument(
        "--negative-mode",
        choices=["near", "genome"],
        default="near",
        help="near mimics the final model's hard near-origin negative design.",
    )
    parser.add_argument(
        "--near-min-multiplier",
        type=float,
        default=1.0,
        help="Minimum centre-to-centre distance in units of window length.",
    )
    parser.add_argument(
        "--near-max-multiplier",
        type=float,
        default=5.0,
        help="Maximum centre-to-centre distance in units of window length.",
    )
    parser.add_argument(
        "--origin-exclusion-buffer",
        type=int,
        default=200,
        help="Extra bp excluded around every annotated OriDB interval.",
    )
    parser.add_argument("--gc-tolerance", type=float, default=0.10)
    parser.add_argument("--max-negative-attempts", type=int, default=1500)
    parser.add_argument("--max-n-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--train-csv",
        type=Path,
        nargs="+",
        default=None,
        help=(
            "Optional original training CSV. External sequences with exact/RC "
            "matches or high k-mer containment against training sequences are removed."
        ),
    )
    parser.add_argument("--train-sequence-column", default=None)
    parser.add_argument("--leakage-k", type=int, default=15)
    parser.add_argument("--leakage-kmer-stride", type=int, default=3)
    parser.add_argument(
        "--leakage-containment",
        type=float,
        default=0.80,
        help="Maximum permitted query k-mer containment in a training sequence.",
    )
    return parser.parse_args()


def clean_sequence(value: object) -> str:
    seq = re.sub(r"\s+", "", str(value).upper())
    return DNA_RE.sub("N", seq)


def reverse_complement(seq: str) -> str:
    return seq.translate(RC_TABLE)[::-1]


def canonical_sequence(seq: str) -> str:
    rc = reverse_complement(seq)
    return min(seq, rc)


def gc_fraction(seq: str) -> float:
    valid = [b for b in seq if b in "ACGT"]
    if not valid:
        return float("nan")
    return float(sum(b in "GC" for b in valid) / len(valid))


def n_fraction(seq: str) -> float:
    return float(seq.count("N") / max(len(seq), 1))


def normalize_chrom(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"^chromosome", "", text)
    text = re.sub(r"^chr", "", text)
    text = text.lstrip("0") or "0"
    return "chr{}".format(text)


def parse_fasta_text(text: str) -> Dict[str, str]:
    genomes: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            token = line[1:].split()[0]
            current = normalize_chrom(token)
            genomes.setdefault(current, [])
        elif current is not None:
            genomes[current].append(clean_sequence(line))
    return {chrom: "".join(parts) for chrom, parts in genomes.items()}


def load_archive(path: Path, source: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)

    with zipfile.ZipFile(str(path), "r") as archive:
        names = archive.namelist()
        tab_candidates = [n for n in names if n.endswith("Tab-delimited.txt")]
        if not tab_candidates:
            tab_candidates = [n for n in names if n.endswith("Comma-delimited.txt")]
        if not tab_candidates:
            raise FileNotFoundError("No OriDB table found in {}".format(path))

        table_name = tab_candidates[0]
        raw = archive.read(table_name)
        if table_name.endswith("Tab-delimited.txt"):
            table = pd.read_csv(io.BytesIO(raw), sep="\t")
        else:
            table = pd.read_csv(io.BytesIO(raw))

        genomes: Dict[str, str] = {}
        fasta_members = [
            n
            for n in names
            if n.lower().endswith((".fa", ".fasta", ".fna"))
            and "/._" not in n
            and not Path(n).name.startswith("._")
        ]
        if not fasta_members:
            raise FileNotFoundError("No chromosome FASTA files found in {}".format(path))

        for member in fasta_members:
            text = archive.read(member).decode("utf-8", errors="replace")
            parsed = parse_fasta_text(text)
            for chrom, seq in parsed.items():
                if chrom in genomes and genomes[chrom] != seq:
                    raise ValueError("Duplicate chromosome with conflicting sequence: {}".format(chrom))
                genomes[chrom] = seq

    required = {"chr", "start", "end", "status"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError("{} missing columns {}".format(path, sorted(missing)))

    table = table.copy()
    table["chrom"] = table["chr"].map(normalize_chrom)
    table["start"] = pd.to_numeric(table["start"], errors="coerce").astype("Int64")
    table["end"] = pd.to_numeric(table["end"], errors="coerce").astype("Int64")
    table = table.dropna(subset=["start", "end", "status"]).copy()
    table["start"] = table["start"].astype(int)
    table["end"] = table["end"].astype(int)
    table["source"] = source
    table["name"] = table.get("name", "").fillna("").astype(str)

    missing_chrom = sorted(set(table["chrom"]) - set(genomes))
    if missing_chrom:
        raise ValueError(
            "Chromosomes in table not found in FASTA for {}: {}".format(
                source, missing_chrom
            )
        )
    return table, genomes


def exact_window_bounds(center: int, length: int, chromosome_length: int) -> Tuple[int, int]:
    if length <= 0:
        raise ValueError("Window length must be > 0")
    if chromosome_length < length:
        raise ValueError("Chromosome shorter than requested window")
    start = int(center - length // 2)
    start = max(0, min(start, chromosome_length - length))
    return start, start + length


def interval_overlaps(start: int, end: int, intervals: Sequence[Tuple[int, int]]) -> bool:
    # Number of annotations is small enough that a sorted linear scan with early exit is safe.
    for a, b in intervals:
        if b <= start:
            continue
        if a >= end:
            break
        return True
    return False


def build_exclusion_intervals(
    table: pd.DataFrame,
    genomes: Mapping[str, str],
    buffer_bp: int,
) -> Dict[str, List[Tuple[int, int]]]:
    result: Dict[str, List[Tuple[int, int]]] = {}
    for chrom, group in table.groupby("chrom", sort=False):
        chrom_len = len(genomes[chrom])
        intervals = []
        for row in group.itertuples(index=False):
            start = max(0, min(int(row.start), int(row.end)) - buffer_bp)
            end = min(chrom_len, max(int(row.start), int(row.end)) + buffer_bp)
            if end > start:
                intervals.append((start, end))
        intervals.sort()
        # Merge intervals to speed overlap checks.
        merged: List[Tuple[int, int]] = []
        for start, end in intervals:
            if not merged or start > merged[-1][1]:
                merged.append((start, end))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        result[chrom] = merged
    return result


def make_positive_records(
    table: pd.DataFrame,
    genomes: Mapping[str, str],
    statuses: Set[str],
    window_bp: int,
    max_n: float,
) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    selected = table[table["status"].astype(str).isin(statuses)].copy()
    selected = selected.sort_values(["chrom", "start", "end"]).reset_index(drop=True)

    for index, row in selected.iterrows():
        chrom = str(row["chrom"])
        genome = genomes[chrom]
        interval_start = min(int(row["start"]), int(row["end"]))
        interval_end = max(int(row["start"]), int(row["end"]))
        center = (interval_start + interval_end) // 2
        start, end = exact_window_bounds(center, window_bp, len(genome))
        sequence = genome[start:end]
        if len(sequence) != window_bp or n_fraction(sequence) > max_n:
            continue
        name = str(row.get("name", "")).strip()
        records.append(
            {
                "sample_id": "{}_ORI_{:06d}".format(row["source"], index + 1),
                "sequence": sequence,
                "label": 1,
                "source": str(row["source"]),
                "chrom": chrom,
                "start": start,
                "end": end,
                "annotation_start": interval_start,
                "annotation_end": interval_end,
                "annotation_status": str(row["status"]),
                "annotation_name": name,
                "window_bp": window_bp,
                "gc": gc_fraction(sequence),
                "negative_mode": "",
            }
        )
    return records


def candidate_negative_start(
    rng: random.Random,
    positive: Mapping[str, object],
    chromosome_length: int,
    length: int,
    mode: str,
    near_min: float,
    near_max: float,
) -> int:
    if mode == "genome":
        return rng.randint(0, chromosome_length - length)

    pos_center = (int(positive["start"]) + int(positive["end"])) // 2
    distance = rng.randint(
        max(length, int(round(near_min * length))),
        max(length + 1, int(round(near_max * length))),
    )
    direction = -1 if rng.random() < 0.5 else 1
    center = pos_center + direction * distance
    start, _ = exact_window_bounds(center, length, chromosome_length)
    return start


def sample_negatives(
    positives: Sequence[Mapping[str, object]],
    genomes_by_source: Mapping[str, Mapping[str, str]],
    exclusions_by_source: Mapping[str, Mapping[str, Sequence[Tuple[int, int]]]],
    ratio: float,
    mode: str,
    near_min: float,
    near_max: float,
    gc_tolerance: float,
    max_attempts: int,
    max_n: float,
    seed: int,
) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    target_count = int(round(len(positives) * ratio))
    if target_count <= 0:
        return []

    # Sample positives cyclically when ratio > 1.
    anchors = [positives[i % len(positives)] for i in range(target_count)]
    rng.shuffle(anchors)

    negatives: List[Dict[str, object]] = []
    used_intervals: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    used_sequences: Set[str] = set()

    for neg_index, positive in enumerate(anchors, start=1):
        source = str(positive["source"])
        chrom = str(positive["chrom"])
        length = int(positive["window_bp"])
        genome = genomes_by_source[source][chrom]
        excluded = exclusions_by_source[source].get(chrom, [])
        target_gc = float(positive["gc"])
        accepted = None

        # First try requested strategy. If near sampling fails, fall back to genome-wide.
        for strategy in (mode, "genome") if mode == "near" else ("genome",):
            for _ in range(max_attempts):
                start = candidate_negative_start(
                    rng,
                    positive,
                    len(genome),
                    length,
                    strategy,
                    near_min,
                    near_max,
                )
                end = start + length
                if interval_overlaps(start, end, excluded):
                    continue
                if interval_overlaps(start, end, sorted(used_intervals[(source, chrom)])):
                    continue
                sequence = genome[start:end]
                if len(sequence) != length or n_fraction(sequence) > max_n:
                    continue
                key = canonical_sequence(sequence)
                if key in used_sequences:
                    continue
                candidate_gc = gc_fraction(sequence)
                if np.isfinite(target_gc) and np.isfinite(candidate_gc):
                    if abs(candidate_gc - target_gc) > gc_tolerance:
                        continue
                accepted = (start, end, sequence, candidate_gc, strategy)
                break
            if accepted is not None:
                break

        if accepted is None:
            raise RuntimeError(
                "Could not sample a valid negative for {} after {} attempts. "
                "Try increasing --gc-tolerance or reducing --origin-exclusion-buffer."
                .format(positive["sample_id"], max_attempts)
            )

        start, end, sequence, candidate_gc, strategy = accepted
        used_intervals[(source, chrom)].append((start, end))
        used_intervals[(source, chrom)].sort()
        used_sequences.add(canonical_sequence(sequence))
        negatives.append(
            {
                "sample_id": "{}_NEG_{:06d}".format(source, neg_index),
                "sequence": sequence,
                "label": 0,
                "source": source,
                "chrom": chrom,
                "start": start,
                "end": end,
                "annotation_start": "",
                "annotation_end": "",
                "annotation_status": "",
                "annotation_name": "",
                "window_bp": length,
                "gc": candidate_gc,
                "negative_mode": strategy,
            }
        )
    return negatives


def detect_sequence_column(df: pd.DataFrame, override: Optional[str]) -> str:
    if override:
        if override not in df.columns:
            raise ValueError("Training sequence column not found: {}".format(override))
        return override
    for name in ("sequence", "seq", "dna", "Sequence"):
        if name in df.columns:
            return name
    raise ValueError("Could not detect sequence column in training CSV")


def kmers(seq: str, k: int, stride: int) -> Set[str]:
    if len(seq) < k:
        return {canonical_sequence(seq)} if seq else set()
    values = set()
    for i in range(0, len(seq) - k + 1, max(stride, 1)):
        token = seq[i : i + k]
        values.add(min(token, reverse_complement(token)))
    return values


def build_training_kmer_index(
    train_sequences: Sequence[str],
    k: int,
    stride: int,
) -> Tuple[List[Set[str]], Mapping[str, Set[int]], Set[str]]:
    train_sets: List[Set[str]] = []
    index: Dict[str, Set[int]] = defaultdict(set)
    exact: Set[str] = set()
    for idx, sequence in enumerate(train_sequences):
        exact.add(canonical_sequence(sequence))
        values = kmers(sequence, k, stride)
        train_sets.append(values)
        for token in values:
            index[token].add(idx)
    return train_sets, index, exact


def leakage_score(
    sequence: str,
    train_sets: Sequence[Set[str]],
    index: Mapping[str, Set[int]],
    k: int,
    stride: int,
) -> float:
    query = kmers(sequence, k, stride)
    if not query:
        return 0.0
    counts: Counter = Counter()
    for token in query:
        for train_idx in index.get(token, ()):
            counts[train_idx] += 1
    best = 0.0
    for train_idx, shared in counts.items():
        denominator = max(1, min(len(query), len(train_sets[train_idx])))
        best = max(best, shared / denominator)
    return float(best)


def remove_internal_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    seen: Set[str] = set()
    keep = []
    for row in df.itertuples(index=False):
        key = canonical_sequence(str(row.sequence))
        keep.append(key not in seen)
        seen.add(key)
    result = df.loc[keep].copy().reset_index(drop=True)
    return result, int(len(df) - len(result))


def filter_training_leakage(
    df: pd.DataFrame,
    train_csvs: Sequence[Path],
    sequence_column: Optional[str],
    k: int,
    stride: int,
    threshold: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for train_csv in train_csvs:
        frame = pd.read_csv(train_csv)
        column = detect_sequence_column(frame, sequence_column)
        frames.append(frame[[column]].rename(columns={column: "sequence"}))
    train_df = pd.concat(frames, ignore_index=True)
    train_sequences = [
        clean_sequence(value)
        for value in train_df["sequence"].tolist()
        if clean_sequence(value)
    ]
    train_sets, index, exact = build_training_kmer_index(train_sequences, k, stride)

    audit = []
    keep = []
    for row in df.itertuples(index=False):
        sequence = str(row.sequence)
        canonical = canonical_sequence(sequence)
        exact_match = canonical in exact
        containment = 1.0 if exact_match else leakage_score(
            sequence, train_sets, index, k, stride
        )
        leaked = exact_match or containment >= threshold
        keep.append(not leaked)
        audit.append(
            {
                "sample_id": row.sample_id,
                "exact_or_rc_training_match": bool(exact_match),
                "max_training_kmer_containment": containment,
                "removed": bool(leaked),
            }
        )
    return df.loc[keep].copy().reset_index(drop=True), pd.DataFrame(audit)


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    with path.open("w") as handle:
        for row in df.itertuples(index=False):
            handle.write(
                ">{} label={} source={} {}:{}-{}\n".format(
                    row.sample_id,
                    row.label,
                    row.source,
                    row.chrom,
                    row.start,
                    row.end,
                )
            )
            sequence = str(row.sequence)
            for i in range(0, len(sequence), 80):
                handle.write(sequence[i : i + 80] + "\n")


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    configs = [
        (args.cerevisiae_zip, "S_cerevisiae", args.window_cerevisiae),
        (args.pombe_zip, "S_pombe", args.window_pombe),
    ]

    all_positive: List[Dict[str, object]] = []
    genomes_by_source: Dict[str, Dict[str, str]] = {}
    exclusions_by_source: Dict[str, Dict[str, List[Tuple[int, int]]]] = {}
    archive_qc = {}

    statuses = set(args.positive_status)
    for archive_path, source, window_bp in configs:
        table, genomes = load_archive(archive_path, source)
        genomes_by_source[source] = genomes
        exclusions_by_source[source] = build_exclusion_intervals(
            table, genomes, args.origin_exclusion_buffer
        )
        positives = make_positive_records(
            table,
            genomes,
            statuses,
            window_bp,
            args.max_n_fraction,
        )
        all_positive.extend(positives)
        archive_qc[source] = {
            "annotations_total": int(len(table)),
            "status_counts": {
                str(k): int(v) for k, v in table["status"].value_counts().items()
            },
            "positive_windows_before_dedup": int(len(positives)),
            "window_bp": int(window_bp),
            "chromosomes": int(len(genomes)),
        }

    positives_df, positive_dup_removed = remove_internal_duplicates(
        pd.DataFrame(all_positive)
    )
    positives = positives_df.to_dict("records")

    negatives = sample_negatives(
        positives=positives,
        genomes_by_source=genomes_by_source,
        exclusions_by_source=exclusions_by_source,
        ratio=args.negative_ratio,
        mode=args.negative_mode,
        near_min=args.near_min_multiplier,
        near_max=args.near_max_multiplier,
        gc_tolerance=args.gc_tolerance,
        max_attempts=args.max_negative_attempts,
        max_n=args.max_n_fraction,
        seed=args.seed,
    )

    combined = pd.concat(
        [pd.DataFrame(positives), pd.DataFrame(negatives)],
        ignore_index=True,
    )
    combined, all_dup_removed = remove_internal_duplicates(combined)

    leakage_audit = pd.DataFrame()
    before_leakage = len(combined)
    if args.train_csv is not None:
        combined, leakage_audit = filter_training_leakage(
            combined,
            args.train_csv,
            args.train_sequence_column,
            args.leakage_k,
            args.leakage_kmer_stride,
            args.leakage_containment,
        )
        leakage_audit.to_csv(
            args.outdir / "training_leakage_audit.csv", index=False
        )

    # Preserve a deterministic row order but mix labels/sources to avoid accidental batching bias.
    combined = combined.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    combined["sample_id"] = ["external_{:06d}".format(i + 1) for i in range(len(combined))]

    output_csv = args.outdir / "external_ori_binary.csv"
    combined.to_csv(output_csv, index=False)
    write_fasta(combined, args.outdir / "external_ori_binary.fasta")

    summary = {
        "positive_status": sorted(statuses),
        "negative_mode": args.negative_mode,
        "negative_ratio_requested": args.negative_ratio,
        "seed": args.seed,
        "archive_qc": archive_qc,
        "positive_duplicates_removed": positive_dup_removed,
        "all_duplicates_removed_after_negative_sampling": all_dup_removed,
        "training_leakage_filter_used": args.train_csv is not None,
        "rows_before_training_leakage_filter": before_leakage,
        "rows_after_training_leakage_filter": int(len(combined)),
        "label_counts": {
            str(k): int(v) for k, v in combined["label"].value_counts().sort_index().items()
        },
        "source_counts": {
            str(k): int(v) for k, v in combined["source"].value_counts().items()
        },
        "source_label_counts": {
            "{}|{}".format(source, label): int(count)
            for (source, label), count in combined.groupby(["source", "label"]).size().items()
        },
        "sequence_length_counts": {
            str(k): int(v)
            for k, v in combined["sequence"].str.len().value_counts().sort_index().items()
        },
        "mean_gc_by_label": {
            str(k): float(v)
            for k, v in combined.groupby("label")["gc"].mean().items()
        },
    }
    with (args.outdir / "dataset_qc.json").open("w") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("[OK] External binary benchmark written to:", output_csv)
    print(combined.groupby(["source", "label"]).size().unstack(fill_value=0))
    print("\nSequence lengths:")
    print(combined["sequence"].str.len().value_counts().sort_index())
    print("\nMean GC by label:")
    print(combined.groupby("label")["gc"].mean())
    if args.train_csv is None:
        print(
            "\n[IMPORTANT] No --train-csv was supplied. Exact/high-similarity "
            "leakage against the model training set has NOT been excluded."
        )


if __name__ == "__main__":
    main()