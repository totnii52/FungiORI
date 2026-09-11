from __future__ import annotations

import gzip
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

DNA_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def open_text(path: str | Path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


def read_fasta(path: str | Path) -> Dict[str, str]:
    records: Dict[str, List[str]] = {}
    name = None
    with open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].split()[0]
                records[name] = []
            else:
                if name is None:
                    raise ValueError(f"FASTA sequence before header in {path}")
                records[name].append(line.strip())
    return {k: "".join(v).upper() for k, v in records.items()}


def read_fasta_with_headers(path: str | Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    seqs: Dict[str, List[str]] = {}
    headers: Dict[str, str] = {}
    name = None
    with open_text(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                full = line[1:].strip()
                name = full.split()[0]
                headers[name] = full
                seqs[name] = []
            else:
                if name is None:
                    raise ValueError(f"FASTA sequence before header in {path}")
                seqs[name].append(line.strip())
    return {k: "".join(v).upper() for k, v in seqs.items()}, headers


def write_fasta(records: Iterable[Tuple[str, str]], path: str | Path, line_width: int = 80) -> None:
    with open(path, "w") as out:
        for rid, seq in records:
            out.write(f">{rid}\n")
            seq = seq.upper()
            for i in range(0, len(seq), line_width):
                out.write(seq[i : i + line_width] + "\n")


def clean_dna(seq: str) -> str:
    seq = seq.upper().replace("U", "T")
    return re.sub(r"[^ACGTN]", "N", seq)


def gc_fraction(seq: str) -> float:
    seq = seq.upper()
    acgt = sum(1 for c in seq if c in "ACGT")
    if acgt == 0:
        return 0.0
    return (seq.count("G") + seq.count("C")) / acgt


def n_fraction(seq: str) -> float:
    if not seq:
        return 1.0
    return seq.upper().count("N") / len(seq)


def revcomp(seq: str) -> str:
    return seq.translate(DNA_TABLE)[::-1].upper()


def center_window(start: int, end: int, target_len: int, chrom_len: int) -> Tuple[int, int] | None:
    """Return a 0-based half-open window of target_len centered on [start, end)."""
    if target_len <= 0 or chrom_len < target_len:
        return None
    center = (int(start) + int(end)) // 2
    w_start = center - target_len // 2
    w_end = w_start + target_len
    if w_start < 0:
        w_start = 0
        w_end = target_len
    if w_end > chrom_len:
        w_end = chrom_len
        w_start = chrom_len - target_len
    if w_start < 0 or w_end > chrom_len or (w_end - w_start) != target_len:
        return None
    return w_start, w_end


def overlaps_any(start: int, end: int, intervals: List[Tuple[int, int]]) -> bool:
    # intervals should be sorted by start. This linear scan is OK for small yeast genomes.
    for s, e in intervals:
        if e <= start:
            continue
        if s >= end:
            break
        return True
    return False


def merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    intervals = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    merged: List[Tuple[int, int]] = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])  # type: ignore[arg-type]
        else:
            merged[-1][1] = max(merged[-1][1], e)  # type: ignore[index]
    return [(int(s), int(e)) for s, e in merged]


def chromosome_aliases(headers: Dict[str, str]) -> Dict[str, str]:
    """Build aliases like chr1, chrA, chrI for NCBI/SGD chromosome headers."""
    aliases: Dict[str, str] = {}
    roman = {
        "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8,
        "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15, "XVI": 16,
    }
    for rid, header in headers.items():
        low = header.lower()
        aliases[rid] = rid
        aliases[rid.split()[0]] = rid
        if rid.startswith("chr"):
            aliases[rid] = rid
        # NCBI headers: chromosome 1, chromosome A, chromosome: I, chromosome: II
        m = re.search(r"chromosome[: ]+([a-z0-9ivx]+)\b", low, re.IGNORECASE)
        if m:
            token = m.group(1).upper()
            aliases[f"chr{token}"] = rid
            if token in roman:
                aliases[f"chr{roman[token]}"] = rid
            if token.isdigit():
                inv = {v: k for k, v in roman.items()}
                n = int(token)
                if n in inv:
                    aliases[f"chr{inv[n]}"] = rid
        # Pichia header: chromosome 1, complete sequence
        m2 = re.search(r"chromosome\s+([0-9]+)", low)
        if m2:
            aliases[f"chr{int(m2.group(1))}"] = rid
    return aliases


def parse_bed(path: str | Path) -> List[dict]:
    rows: List[dict] = []
    with open_text(path) as fh:
        header = None
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#"):
                header = line[1:].split("\t")
                continue
            parts = line.split("\t")
            if header and len(parts) >= len(header):
                row = {h: parts[i] for i, h in enumerate(header)}
            else:
                row = {"chrom": parts[0], "start": parts[1], "end": parts[2]}
                if len(parts) > 3:
                    row["seq_id"] = parts[3]
            row["start"] = int(row["start"])
            row["end"] = int(row["end"])
            row["size"] = int(row.get("size", row["end"] - row["start"]))
            rows.append(row)
    return rows
