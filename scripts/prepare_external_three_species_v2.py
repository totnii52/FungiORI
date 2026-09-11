#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare external ORI/non-ORI validation data for three yeast species.

Inputs
------
1. P. pastoris ARS coordinate XLSX.
2. C. glabrata ARS coordinate PDF.
3. K. lactis ARS coordinate CSV.
4. Reference genome FASTA for each species, from the SAME assembly/version
   used to produce the uploaded coordinates.

Outputs
-------
* external_ori_three_species.csv
* one CSV per species
* positive_coordinates_normalized.csv
* leakage_audit.csv (when training CSVs are supplied)
* dataset_qc.json

Species/model-route mapping
---------------------------
P_pastoris  -> GR00070001, 1000 bp
C_glabrata  -> GR00070003,  200 bp
K_lactis    -> GR00070005,  400 bp

Coordinates are interpreted as 1-based inclusive and converted internally to
0-based half-open coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")

SPECIES_CONFIG = {
    "P_pastoris": {"model_species": "GR00070001", "window_bp": 1000},
    "C_glabrata": {"model_species": "GR00070003", "window_bp": 200},
    "K_lactis": {"model_species": "GR00070005", "window_bp": 400},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p-pastoris-xlsx", type=Path, required=True)
    parser.add_argument("--c-glabrata-pdf", type=Path, required=True)
    parser.add_argument("--k-lactis-csv", type=Path, required=True)

    parser.add_argument("--p-pastoris-fasta", type=Path, required=True)
    parser.add_argument("--c-glabrata-fasta", type=Path, required=True)
    parser.add_argument("--k-lactis-fasta", type=Path, required=True)

    parser.add_argument(
        "--p-pastoris-mode",
        choices=["all", "manual", "mini"],
        default="all",
        help=(
            "all: all 311 ARSs; manual: manually confirmed subset; "
            "mini: only loci narrowed by miniARS-seq."
        ),
    )
    parser.add_argument(
        "--negative-mode",
        choices=["near", "random"],
        default="near",
    )
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    parser.add_argument("--exclusion-buffer", type=int, default=200)
    parser.add_argument("--gc-tolerance", type=float, default=0.05)
    parser.add_argument("--max-n-fraction", type=float, default=0.01)
    parser.add_argument("--max-negative-attempts", type=int, default=5000)
    parser.add_argument(
        "--fallback-gc-tolerance",
        type=float,
        default=0.15,
        help=(
            "GC tolerance used when near-window matching fails and the script "
            "falls back to chromosome-wide sampling."
        ),
    )
    parser.add_argument(
        "--fallback-negative-attempts",
        type=int,
        default=30000,
        help="Maximum chromosome-wide random attempts after near sampling fails.",
    )
    parser.add_argument(
        "--fallback-scan-step",
        type=int,
        default=0,
        help=(
            "Step size for the final deterministic chromosome scan. "
            "0 means max(1, window_bp // 4)."
        ),
    )

    parser.add_argument(
        "--p-pastoris-chrom-map",
        default=None,
        help="Optional JSON string or JSON file mapping table chromosome -> FASTA ID.",
    )
    parser.add_argument(
        "--c-glabrata-chrom-map",
        default=None,
        help="Optional JSON string or JSON file mapping table chromosome -> FASTA ID.",
    )
    parser.add_argument(
        "--k-lactis-chrom-map",
        default=None,
        help="Optional JSON string or JSON file mapping table chromosome -> FASTA ID.",
    )

    parser.add_argument(
        "--train-csv",
        type=Path,
        nargs="*",
        default=[],
        help="Optional training CSVs containing a sequence column for leakage removal.",
    )
    parser.add_argument("--leakage-k", type=int, default=15)
    parser.add_argument("--leakage-kmer-stride", type=int, default=3)
    parser.add_argument("--leakage-containment", type=float, default=0.80)

    parser.add_argument(
        "--existing-two-species-csv",
        type=Path,
        default=None,
        help=(
            "Optional existing S_cerevisiae/S_pombe external binary dataset. "
            "When supplied, it is appended to create a five-species dataset."
        ),
    )
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def reverse_complement(sequence: str) -> str:
    return sequence.translate(RC_TABLE)[::-1]


def canonical_sequence(sequence: str) -> str:
    sequence = sequence.upper()
    return min(sequence, reverse_complement(sequence))


def gc_fraction(sequence: str) -> float:
    sequence = sequence.upper()
    valid = [base for base in sequence if base in "ACGT"]
    if not valid:
        return float("nan")
    return (valid.count("G") + valid.count("C")) / len(valid)


def n_fraction(sequence: str) -> float:
    return sequence.upper().count("N") / max(len(sequence), 1)


def read_fasta(path: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    records: Dict[str, List[str]] = {}
    descriptions: Dict[str, str] = {}
    current_id: Optional[str] = None

    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                description = line[1:].strip()
                current_id = description.split()[0]
                if current_id in records:
                    raise ValueError("Duplicate FASTA ID: {}".format(current_id))
                records[current_id] = []
                descriptions[current_id] = description
            else:
                if current_id is None:
                    raise ValueError("FASTA sequence encountered before header")
                records[current_id].append(re.sub(r"[^ACGTNacgtn]", "N", line))

    sequences = {
        seq_id: "".join(parts).upper()
        for seq_id, parts in records.items()
    }
    if not sequences:
        raise ValueError("No sequences found in FASTA: {}".format(path))
    return sequences, descriptions


def normalize_alias(value: str) -> str:
    value = str(value).strip().upper()
    value = re.sub(r"\.\d+$", "", value)
    value = re.sub(r"^(CHROMOSOME|CHROM|CHR)[_\-\s]*", "", value)
    value = re.sub(r"[^A-Z0-9]", "", value)
    return value


def aliases_for_record(seq_id: str, description: str) -> Set[str]:
    aliases = {
        normalize_alias(seq_id),
        normalize_alias(description),
    }

    patterns = [
        r"\bchromosome\s+([A-Za-z0-9]+)\b",
        r"\bchromosome[_-]([A-Za-z0-9]+)\b",
        r"\bchr[_-]?([A-Za-z0-9]+)\b",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, description, flags=re.IGNORECASE):
            aliases.add(normalize_alias(match.group(1)))

    # Also retain accession without version and the first token.
    aliases.add(normalize_alias(seq_id.split(".")[0]))
    return {alias for alias in aliases if alias}


def load_mapping(value: Optional[str]) -> Dict[str, str]:
    if not value:
        return {}
    candidate = Path(value)
    if candidate.exists():
        data = json.loads(candidate.read_text())
    else:
        data = json.loads(value)
    return {str(key): str(val) for key, val in data.items()}


def resolve_chromosomes(
    expected_chroms: Iterable[str],
    sequences: Mapping[str, str],
    descriptions: Mapping[str, str],
    manual_mapping: Mapping[str, str],
    species_name: str,
) -> Dict[str, str]:
    alias_to_ids: Dict[str, List[str]] = defaultdict(list)
    for seq_id in sequences:
        for alias in aliases_for_record(seq_id, descriptions.get(seq_id, seq_id)):
            alias_to_ids[alias].append(seq_id)

    resolved: Dict[str, str] = {}
    for chrom in sorted({str(value) for value in expected_chroms}):
        if chrom in manual_mapping:
            seq_id = manual_mapping[chrom]
            if seq_id not in sequences:
                raise ValueError(
                    "{} chromosome map points to missing FASTA ID: {} -> {}".format(
                        species_name, chrom, seq_id
                    )
                )
            resolved[chrom] = seq_id
            continue

        aliases = {
            normalize_alias(chrom),
            normalize_alias("chr{}".format(chrom)),
            normalize_alias("chromosome{}".format(chrom)),
        }

        candidates: Set[str] = set()
        for alias in aliases:
            candidates.update(alias_to_ids.get(alias, []))

        if len(candidates) == 1:
            resolved[chrom] = next(iter(candidates))
        elif len(candidates) == 0:
            headers = [
                "{} | {}".format(seq_id, descriptions.get(seq_id, ""))
                for seq_id in sequences
            ]
            raise ValueError(
                "Cannot map {} chromosome {!r} to FASTA. "
                "Use the corresponding --*-chrom-map option.\nAvailable FASTA records:\n{}".format(
                    species_name,
                    chrom,
                    "\n".join(headers[:30]),
                )
            )
        else:
            raise ValueError(
                "Ambiguous FASTA mapping for {} chromosome {!r}: {}. "
                "Provide an explicit chromosome map.".format(
                    species_name, chrom, sorted(candidates)
                )
            )

    return resolved


def extract_pdf_text(path: Path) -> str:
    # The uploaded C. glabrata PDF is a layout-sensitive table. pdftotext
    # or pdfplumber preserves row separators; pypdf alone concatenates fields.
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        try:
            subprocess.run(
                ["pdftotext", "-layout", str(path), str(temp_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            text = temp_path.read_text(errors="replace")
            if len(re.findall(r"(?m)^\s*ARS_[A-M]\d+\s+\d+\s+\d+", text)) >= 200:
                return text
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass

        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                text = "\n".join(page.extract_text() or "" for page in pdf.pages)
            if len(re.findall(r"(?m)^\s*ARS_[A-M]\d+\s+\d+\s+\d+", text)) >= 200:
                return text
        except Exception:
            pass

        raise RuntimeError(
            "Could not preserve the C. glabrata PDF table layout. Install "
            "Poppler (pdftotext) or pdfplumber, or convert the PDF table to CSV."
        )
    finally:
        temp_path.unlink(missing_ok=True)


def parse_p_pastoris(path: Path, mode: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Sheet1", header=1)

    for column in (
        "chrom", "start", "end",
        "ARSseq_core_start", "ARSseq_core_end",
        "miniARS_core_start", "miniARS_core_end",
    ):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    raw = raw.dropna(
        subset=["ARS_name", "chrom", "ARSseq_core_start", "ARSseq_core_end"]
    ).copy()

    raw["manual_flag"] = (
        raw["manually_confirmed"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("YES")
    )
    raw["mini_flag"] = (
        raw["miniARS_core_start"].notna()
        & raw["miniARS_core_end"].notna()
    )

    if mode == "manual":
        raw = raw[raw["manual_flag"]].copy()
    elif mode == "mini":
        raw = raw[raw["mini_flag"]].copy()

    raw["anchor_start"] = raw["miniARS_core_start"].fillna(raw["ARSseq_core_start"])
    raw["anchor_end"] = raw["miniARS_core_end"].fillna(raw["ARSseq_core_end"])

    return pd.DataFrame({
        "sample_id": "PpARS_" + raw["ARS_name"].astype(str),
        "source": "P_pastoris",
        "model_species": "GR00070001",
        "chrom": raw["chrom"].astype(int).astype(str),
        "annotation_start": raw["start"].astype(int),
        "annotation_end": raw["end"].astype(int),
        "anchor_start": raw["anchor_start"].astype(int),
        "anchor_end": raw["anchor_end"].astype(int),
        "evidence": np.where(
            raw["manual_flag"], "manually_confirmed",
            np.where(raw["mini_flag"], "miniARS_core", "ARSseq_core")
        ),
        "window_bp": 1000,
    })


def parse_c_glabrata(path: Path) -> pd.DataFrame:
    text = extract_pdf_text(path)
    rows = []
    for line in text.splitlines():
        match = re.match(
            r"^(ARS_([A-M])\d+)\s+(\d+)\s+(\d+)\s+(\d+)\b",
            line.strip(),
        )
        if not match:
            continue
        name, chrom, start, end, size = match.groups()
        rows.append({
            "sample_id": name,
            "source": "C_glabrata",
            "model_species": "GR00070003",
            "chrom": chrom,
            "annotation_start": int(start),
            "annotation_end": int(end),
            "anchor_start": int(start),
            "anchor_end": int(end),
            "evidence": "ARS_capture",
            "reported_size": int(size),
            "window_bp": 200,
        })

    result = pd.DataFrame(rows).drop_duplicates("sample_id")
    if len(result) != 275:
        raise ValueError(
            "Expected 275 C. glabrata ARS rows, parsed {}".format(len(result))
        )
    return result


def parse_k_lactis(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    for column in ("start", "end", "ACS_start", "ACS_end"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["name", "chromosome", "start", "end"]).copy()

    raw["anchor_start"] = raw["ACS_start"].fillna(raw["start"])
    raw["anchor_end"] = raw["ACS_end"].fillna(raw["end"])

    result = pd.DataFrame({
        "sample_id": raw["name"].astype(str),
        "source": "K_lactis",
        "model_species": "GR00070005",
        "chrom": raw["chromosome"].astype(str),
        "annotation_start": raw["start"].astype(int),
        "annotation_end": raw["end"].astype(int),
        "anchor_start": raw["anchor_start"].astype(int),
        "anchor_end": raw["anchor_end"].astype(int),
        "evidence": np.where(
            raw["ACS_start"].notna(), "ACS_centered", "ARS_interval_centered"
        ),
        "window_bp": 400,
    })
    if len(result) != 148:
        raise ValueError(
            "Expected 148 K. lactis ARS rows, parsed {}".format(len(result))
        )
    return result


def centered_window(
    sequence_length: int,
    center_0: int,
    window_bp: int,
) -> Tuple[int, int]:
    if sequence_length < window_bp:
        raise ValueError(
            "Contig length {} is shorter than requested window {}".format(
                sequence_length, window_bp
            )
        )

    start = center_0 - window_bp // 2
    end = start + window_bp

    if start < 0:
        start = 0
        end = window_bp
    if end > sequence_length:
        end = sequence_length
        start = end - window_bp

    return start, end


def interval_overlaps(
    start: int,
    end: int,
    intervals: Sequence[Tuple[int, int]],
) -> bool:
    for old_start, old_end in intervals:
        if start < old_end and end > old_start:
            return True
    return False


def build_positive_sequences(
    coordinates: pd.DataFrame,
    sequences: Mapping[str, str],
    chrom_mapping: Mapping[str, str],
    max_n_fraction: float,
) -> pd.DataFrame:
    rows = []

    for record in coordinates.itertuples(index=False):
        seq_id = chrom_mapping[str(record.chrom)]
        chromosome_sequence = sequences[seq_id]

        # Coordinates are interpreted as 1-based inclusive.
        anchor_start_0 = int(record.anchor_start) - 1
        anchor_end_0 = int(record.anchor_end)
        center_0 = (anchor_start_0 + anchor_end_0) // 2

        window_start_0, window_end_0 = centered_window(
            len(chromosome_sequence),
            center_0,
            int(record.window_bp),
        )
        extracted = chromosome_sequence[window_start_0:window_end_0]

        if len(extracted) != int(record.window_bp):
            raise RuntimeError("Unexpected positive sequence length")
        if n_fraction(extracted) > max_n_fraction:
            continue

        row = record._asdict()
        row.update({
            "fasta_id": seq_id,
            "window_start_0": window_start_0,
            "window_end_0": window_end_0,
            "sequence": extracted,
            "label": 1,
            "gc": gc_fraction(extracted),
            "n_fraction": n_fraction(extracted),
        })
        rows.append(row)

    return pd.DataFrame(rows)


def make_negative_record(
    positive_row,
    chromosome_sequence: str,
    start: int,
    end: int,
    evidence: str,
) -> Dict[str, object]:
    sequence = chromosome_sequence[start:end]
    candidate_gc = gc_fraction(sequence)
    target_gc = float(positive_row.gc)
    return {
        "sample_id": "{}_NEG".format(positive_row.sample_id),
        "source": positive_row.source,
        "model_species": positive_row.model_species,
        "chrom": str(positive_row.chrom),
        "annotation_start": pd.NA,
        "annotation_end": pd.NA,
        "anchor_start": pd.NA,
        "anchor_end": pd.NA,
        "evidence": evidence,
        "window_bp": int(positive_row.window_bp),
        "fasta_id": positive_row.fasta_id,
        "window_start_0": start,
        "window_end_0": end,
        "sequence": sequence,
        "label": 0,
        "gc": candidate_gc,
        "n_fraction": n_fraction(sequence),
        "matched_positive": positive_row.sample_id,
        "gc_difference": abs(candidate_gc - target_gc),
    }


def find_best_available_negative(
    positive_row,
    chromosome_sequence: str,
    forbidden_intervals: Sequence[Tuple[int, int]],
    existing_negative_intervals: List[Tuple[int, int]],
    max_n_fraction: float,
    scan_step: int,
) -> Optional[Dict[str, object]]:
    """Return the valid chromosome window whose GC is closest to the positive."""
    window_bp = int(positive_row.window_bp)
    sequence_length = len(chromosome_sequence)
    if sequence_length < window_bp:
        return None

    step = scan_step if scan_step > 0 else max(1, window_bp // 4)
    target_gc = float(positive_row.gc)
    sequence_upper = chromosome_sequence.upper()

    gc_mask = np.fromiter(
        (1 if base in "GC" else 0 for base in sequence_upper),
        dtype=np.int32,
        count=sequence_length,
    )
    n_mask = np.fromiter(
        (1 if base == "N" else 0 for base in sequence_upper),
        dtype=np.int32,
        count=sequence_length,
    )
    gc_prefix = np.concatenate(([0], np.cumsum(gc_mask)))
    n_prefix = np.concatenate(([0], np.cumsum(n_mask)))

    starts = list(range(0, sequence_length - window_bp + 1, step))
    final_start = sequence_length - window_bp
    if not starts or starts[-1] != final_start:
        starts.append(final_start)

    best = None
    best_difference = float("inf")

    for start in starts:
        end = start + window_bp
        if interval_overlaps(start, end, forbidden_intervals):
            continue
        if interval_overlaps(start, end, existing_negative_intervals):
            continue

        n_count = int(n_prefix[end] - n_prefix[start])
        if n_count / float(window_bp) > max_n_fraction:
            continue

        valid_count = window_bp - n_count
        if valid_count <= 0:
            continue
        gc_count = int(gc_prefix[end] - gc_prefix[start])
        candidate_gc = gc_count / float(valid_count)
        difference = abs(candidate_gc - target_gc)

        if difference < best_difference:
            best_difference = difference
            best = (start, end)
            if difference == 0.0:
                break

    if best is None:
        return None

    start, end = best
    existing_negative_intervals.append((start, end))
    return make_negative_record(
        positive_row=positive_row,
        chromosome_sequence=chromosome_sequence,
        start=start,
        end=end,
        evidence="matched_best_available_negative",
    )


def sample_negative_for_positive(
    positive_row,
    chromosome_sequence: str,
    forbidden_intervals: Sequence[Tuple[int, int]],
    existing_negative_intervals: List[Tuple[int, int]],
    rng: np.random.RandomState,
    mode: str,
    exclusion_buffer: int,
    gc_tolerance: float,
    max_n_fraction: float,
    max_attempts: int,
) -> Optional[Dict[str, object]]:
    window_bp = int(positive_row.window_bp)
    sequence_length = len(chromosome_sequence)
    positive_center = (
        int(positive_row.window_start_0) + int(positive_row.window_end_0)
    ) // 2
    target_gc = float(positive_row.gc)

    min_distance = window_bp + exclusion_buffer
    max_distance = max(min_distance + 1, 10 * window_bp)

    for attempt in range(max_attempts):
        if mode == "near":
            distance = rng.randint(min_distance, max_distance + 1)
            direction = -1 if rng.rand() < 0.5 else 1
            candidate_center = positive_center + direction * distance
        else:
            candidate_center = rng.randint(0, sequence_length)

        try:
            start, end = centered_window(
                sequence_length,
                candidate_center,
                window_bp,
            )
        except ValueError:
            continue

        if interval_overlaps(start, end, forbidden_intervals):
            continue
        if interval_overlaps(start, end, existing_negative_intervals):
            continue

        sequence = chromosome_sequence[start:end]
        if len(sequence) != window_bp:
            continue
        if n_fraction(sequence) > max_n_fraction:
            continue

        candidate_gc = gc_fraction(sequence)
        # Allow a mild relaxation only near the end of the search.
        tolerance = gc_tolerance if attempt < int(max_attempts * 0.8) else 2 * gc_tolerance
        if abs(candidate_gc - target_gc) > tolerance:
            continue

        existing_negative_intervals.append((start, end))
        return make_negative_record(
            positive_row=positive_row,
            chromosome_sequence=chromosome_sequence,
            start=start,
            end=end,
            evidence="matched_{}_negative".format(mode),
        )

    return None


def generate_negatives(
    positives: pd.DataFrame,
    sequences: Mapping[str, str],
    ratio: float,
    mode: str,
    exclusion_buffer: int,
    gc_tolerance: float,
    max_n_fraction: float,
    max_attempts: int,
    fallback_gc_tolerance: float,
    fallback_max_attempts: int,
    fallback_scan_step: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)

    forbidden_by_fasta: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for row in positives.itertuples(index=False):
        start = max(0, int(row.window_start_0) - exclusion_buffer)
        end = min(
            len(sequences[row.fasta_id]),
            int(row.window_end_0) + exclusion_buffer,
        )
        forbidden_by_fasta[row.fasta_id].append((start, end))

    negatives_by_fasta: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    negative_rows = []

    copies_per_positive = max(1, int(math.ceil(ratio)))
    for row in positives.itertuples(index=False):
        for copy_index in range(copies_per_positive):
            if rng.rand() > min(ratio, 1.0) and ratio < 1.0:
                continue

            candidate = sample_negative_for_positive(
                positive_row=row,
                chromosome_sequence=sequences[row.fasta_id],
                forbidden_intervals=forbidden_by_fasta[row.fasta_id],
                existing_negative_intervals=negatives_by_fasta[row.fasta_id],
                rng=rng,
                mode=mode,
                exclusion_buffer=exclusion_buffer,
                gc_tolerance=gc_tolerance,
                max_n_fraction=max_n_fraction,
                max_attempts=max_attempts,
            )
            if candidate is None and mode == "near":
                print(
                    "[WARN] Near GC-matched negative failed for {} after {} attempts; "
                    "retrying chromosome-wide random sampling with GC tolerance {:.3f}.".format(
                        row.sample_id, max_attempts, fallback_gc_tolerance
                    )
                )
                candidate = sample_negative_for_positive(
                    positive_row=row,
                    chromosome_sequence=sequences[row.fasta_id],
                    forbidden_intervals=forbidden_by_fasta[row.fasta_id],
                    existing_negative_intervals=negatives_by_fasta[row.fasta_id],
                    rng=rng,
                    mode="random",
                    exclusion_buffer=exclusion_buffer,
                    gc_tolerance=max(gc_tolerance, fallback_gc_tolerance),
                    max_n_fraction=max_n_fraction,
                    max_attempts=fallback_max_attempts,
                )

            if candidate is None:
                print(
                    "[WARN] Random fallback also failed for {}; scanning the chromosome "
                    "for the closest available GC-matched window.".format(row.sample_id)
                )
                candidate = find_best_available_negative(
                    positive_row=row,
                    chromosome_sequence=sequences[row.fasta_id],
                    forbidden_intervals=forbidden_by_fasta[row.fasta_id],
                    existing_negative_intervals=negatives_by_fasta[row.fasta_id],
                    max_n_fraction=max_n_fraction,
                    scan_step=fallback_scan_step,
                )

            if candidate is None:
                raise RuntimeError(
                    "No non-overlapping negative window exists for {} on FASTA record {}. "
                    "Reduce --exclusion-buffer, reduce --negative-ratio, or inspect the "
                    "chromosome/FASTA coordinate mapping.".format(
                        row.sample_id, row.fasta_id
                    )
                )

            if float(candidate.get("gc_difference", 0.0)) > fallback_gc_tolerance:
                print(
                    "[WARN] {} accepted with GC difference {:.4f}, above fallback "
                    "tolerance {:.4f}; this value is recorded in the output QC columns.".format(
                        row.sample_id,
                        float(candidate["gc_difference"]),
                        fallback_gc_tolerance,
                    )
                )
            if copies_per_positive > 1:
                candidate["sample_id"] = "{}_{}".format(
                    candidate["sample_id"], copy_index + 1
                )
            negative_rows.append(candidate)

    return pd.DataFrame(negative_rows)


def kmer_set(sequence: str, k: int, stride: int) -> Set[str]:
    sequence = sequence.upper()
    if len(sequence) < k:
        return {canonical_sequence(sequence)}
    return {
        canonical_sequence(sequence[index:index + k])
        for index in range(0, len(sequence) - k + 1, stride)
        if "N" not in sequence[index:index + k]
    }


def leakage_audit(
    external: pd.DataFrame,
    training_csvs: Sequence[Path],
    k: int,
    stride: int,
    threshold: float,
) -> pd.DataFrame:
    if not training_csvs:
        result = external.copy()
        result["exact_training_duplicate"] = False
        result["max_training_kmer_containment"] = np.nan
        result["leakage_flag"] = False
        return result

    training_sequences: List[str] = []
    for path in training_csvs:
        frame = pd.read_csv(path)
        if "sequence" not in frame.columns:
            raise ValueError("Training CSV lacks sequence column: {}".format(path))
        training_sequences.extend(
            frame["sequence"].dropna().astype(str).str.upper().tolist()
        )

    training_canonical = {
        canonical_sequence(sequence)
        for sequence in training_sequences
    }

    training_sets: List[Set[str]] = []
    inverted: Dict[str, List[int]] = defaultdict(list)
    for index, sequence in enumerate(training_sequences):
        kmers = kmer_set(sequence, k, stride)
        training_sets.append(kmers)
        for kmer in kmers:
            inverted[kmer].append(index)

    exact_flags = []
    max_containments = []

    for sequence in external["sequence"].astype(str):
        exact_flags.append(
            canonical_sequence(sequence) in training_canonical
        )

        ext_kmers = kmer_set(sequence, k, stride)
        if not ext_kmers:
            max_containments.append(0.0)
            continue

        candidate_shared: Dict[int, int] = defaultdict(int)
        for kmer in ext_kmers:
            for train_index in inverted.get(kmer, []):
                candidate_shared[train_index] += 1

        if candidate_shared:
            best_shared = max(candidate_shared.values())
            max_containments.append(best_shared / len(ext_kmers))
        else:
            max_containments.append(0.0)

    result = external.copy()
    result["exact_training_duplicate"] = exact_flags
    result["max_training_kmer_containment"] = max_containments
    result["leakage_flag"] = (
        result["exact_training_duplicate"]
        | (result["max_training_kmer_containment"] >= threshold)
    )
    return result


def prepare_one_species(
    coordinates: pd.DataFrame,
    fasta_path: Path,
    manual_mapping: Mapping[str, str],
    args: argparse.Namespace,
    seed_offset: int,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    source = coordinates["source"].iloc[0]
    sequences, descriptions = read_fasta(fasta_path)
    chrom_mapping = resolve_chromosomes(
        expected_chroms=coordinates["chrom"],
        sequences=sequences,
        descriptions=descriptions,
        manual_mapping=manual_mapping,
        species_name=source,
    )

    positives = build_positive_sequences(
        coordinates,
        sequences,
        chrom_mapping,
        args.max_n_fraction,
    )
    negatives = generate_negatives(
        positives=positives,
        sequences=sequences,
        ratio=args.negative_ratio,
        mode=args.negative_mode,
        exclusion_buffer=args.exclusion_buffer,
        gc_tolerance=args.gc_tolerance,
        max_n_fraction=args.max_n_fraction,
        max_attempts=args.max_negative_attempts,
        fallback_gc_tolerance=args.fallback_gc_tolerance,
        fallback_max_attempts=args.fallback_negative_attempts,
        fallback_scan_step=args.fallback_scan_step,
        seed=args.seed + seed_offset,
    )

    combined = pd.concat(
        [positives, negatives],
        ignore_index=True,
        sort=False,
    )
    combined["sequence_length"] = combined["sequence"].str.len()
    return combined, chrom_mapping


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    coordinates_by_source = {
        "P_pastoris": parse_p_pastoris(
            args.p_pastoris_xlsx,
            args.p_pastoris_mode,
        ),
        "C_glabrata": parse_c_glabrata(args.c_glabrata_pdf),
        "K_lactis": parse_k_lactis(args.k_lactis_csv),
    }

    chrom_maps = {
        "P_pastoris": load_mapping(args.p_pastoris_chrom_map),
        "C_glabrata": load_mapping(args.c_glabrata_chrom_map),
        "K_lactis": load_mapping(args.k_lactis_chrom_map),
    }
    fasta_paths = {
        "P_pastoris": args.p_pastoris_fasta,
        "C_glabrata": args.c_glabrata_fasta,
        "K_lactis": args.k_lactis_fasta,
    }

    prepared_frames = []
    resolved_chromosome_maps = {}

    for index, source in enumerate(("P_pastoris", "C_glabrata", "K_lactis")):
        coordinates = coordinates_by_source[source]
        coordinates.to_csv(
            args.outdir / "{}_positive_coordinates_normalized.csv".format(source),
            index=False,
        )

        prepared, resolved_map = prepare_one_species(
            coordinates=coordinates,
            fasta_path=fasta_paths[source],
            manual_mapping=chrom_maps[source],
            args=args,
            seed_offset=1000 * index,
        )
        resolved_chromosome_maps[source] = resolved_map

        prepared.to_csv(
            args.outdir / "{}_external_binary.csv".format(source),
            index=False,
        )
        prepared_frames.append(prepared)

        print(
            "[{}] positives={}, negatives={}, FASTA mapping={}".format(
                source,
                int((prepared["label"] == 1).sum()),
                int((prepared["label"] == 0).sum()),
                resolved_map,
            )
        )

    combined = pd.concat(prepared_frames, ignore_index=True, sort=False)

    audited = leakage_audit(
        external=combined,
        training_csvs=args.train_csv,
        k=args.leakage_k,
        stride=args.leakage_kmer_stride,
        threshold=args.leakage_containment,
    )
    audited.to_csv(args.outdir / "leakage_audit.csv", index=False)

    filtered = audited[~audited["leakage_flag"]].copy()

    if args.existing_two_species_csv is not None:
        existing = pd.read_csv(args.existing_two_species_csv)
        required = {"sequence", "label", "source"}
        missing = required - set(existing.columns)
        if missing:
            raise ValueError(
                "Existing two-species CSV missing columns: {}".format(sorted(missing))
            )

        existing_mapping = {
            "S_cerevisiae": "GR00070002",
            "S_pombe": "GR00070004",
        }
        if "model_species" not in existing.columns:
            existing["model_species"] = existing["source"].map(existing_mapping)

        unknown = existing.loc[
            existing["model_species"].isna(), "source"
        ].unique()
        if len(unknown):
            raise ValueError(
                "Unknown sources in existing dataset: {}".format(list(unknown))
            )

        filtered = pd.concat(
            [filtered, existing],
            ignore_index=True,
            sort=False,
        )

    filtered = filtered.sample(
        frac=1.0,
        random_state=args.seed,
    ).reset_index(drop=True)

    output_name = (
        "external_ori_five_species.csv"
        if args.existing_two_species_csv is not None
        else "external_ori_three_species.csv"
    )
    filtered.to_csv(args.outdir / output_name, index=False)

    qc = {
        "output_csv": output_name,
        "p_pastoris_mode": args.p_pastoris_mode,
        "negative_mode": args.negative_mode,
        "negative_ratio": args.negative_ratio,
        "leakage_filter_applied": bool(args.train_csv),
        "leakage_containment_threshold": args.leakage_containment,
        "n_removed_for_leakage": int(audited["leakage_flag"].sum()),
        "resolved_chromosome_maps": resolved_chromosome_maps,
        "counts": (
            filtered.groupby(["source", "label"])
            .size()
            .rename("n")
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    (args.outdir / "dataset_qc.json").write_text(
        json.dumps(qc, indent=2, ensure_ascii=False)
    )

    print("\n[OK] Dataset written to:", args.outdir / output_name)
    print(
        filtered.groupby(["source", "label"])
        .size()
        .rename("n")
        .reset_index()
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()