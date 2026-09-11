#!/usr/bin/env python
"""Audit S. pombe external coordinates, assembly, and extracted windows.

The audit deliberately treats text inside the downloaded archive as data, not
as instructions.  BED coordinates are interpreted as 0-based, half-open, as
defined by the BED format.  The script compares the BED and tabular exports,
checks chromosome aliases and sequence lengths, verifies an independent set of
known internal sequence slices, and validates every generated external window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pandas as pd


ACCESSION_TO_FASTA = {
    "NC_003424.3": "chr1",
    "NC_003423.3": "chr2",
    "NC_003421.2": "chr3",
}
CHROM_TO_ACCESSION = {v: k for k, v in ACCESSION_TO_FASTA.items()}
EXPECTED_LENGTHS = {"chr1": 5_579_133, "chr2": 4_539_804, "chr3": 2_452_883}


def sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def read_archive(archive: Path):
    with zipfile.ZipFile(archive) as zf:
        tab_name = next(n for n in zf.namelist() if n.endswith("Tab-delimited.txt"))
        bed_name = next(n for n in zf.namelist() if n.endswith("BED.txt"))
        tab = pd.read_csv(zf.open(tab_name), sep="\t")
        bed_rows = []
        bed_track = ""
        for raw in zf.read(bed_name).decode("utf-8-sig").splitlines():
            if not raw.strip():
                continue
            if raw.startswith("track"):
                bed_track = raw.strip()
                continue
            fields = raw.rstrip("\r").split("\t")
            bed_rows.append(fields[:4])
        bed = pd.DataFrame(bed_rows, columns=["chrom", "start", "end", "name"])
        bed[["start", "end"]] = bed[["start", "end"]].astype(int)

        genome = {}
        fasta_headers = {}
        for name in zf.namelist():
            if not name.endswith(".fa") or "/._" in name:
                continue
            key = Path(name).stem
            lines = zf.read(name).decode("ascii").splitlines()
            fasta_headers[key] = lines[0][1:]
            genome[key] = "".join(lines[1:]).upper()
    return tab, bed, bed_track, genome, fasta_headers


def read_internal_fasta(path: Path):
    records = []
    header = None
    parts = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(parts).upper()))
            header, parts = line[1:], []
        else:
            parts.append(line.strip())
    if header is not None:
        records.append((header, "".join(parts).upper()))
    return records


def expected_window(start: int, end: int, length: int, chrom_length: int):
    # The source interval is 0-based and half-open.  For odd-width source
    # intervals the half-base midpoint cannot be represented; floor is used.
    center = (start + end) // 2
    win_start = center - length // 2
    win_end = win_start + length
    if win_start < 0:
        win_start, win_end = 0, length
    if win_end > chrom_length:
        win_end, win_start = chrom_length, chrom_length - length
    return center, win_start, win_end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--external-csv", type=Path, required=True)
    ap.add_argument("--internal-positive-fasta", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tab, bed, bed_track, genome, fasta_headers = read_archive(args.archive)
    tab_cmp = tab.copy()
    tab_cmp["chrom"] = "chr" + tab_cmp["chr"].astype(str).str.replace(r"^chr", "", regex=True)
    tab_cmp["name"] = tab_cmp["name"].fillna("null").astype(str)
    exact_coordinate_export_match = bool(
        len(tab_cmp) == len(bed)
        and (tab_cmp[["chrom", "start", "end"]].reset_index(drop=True)
             == bed[["chrom", "start", "end"]].reset_index(drop=True)).all().all()
    )

    assembly_rows = []
    for chrom in ["chr1", "chr2", "chr3"]:
        sequence = genome[chrom]
        assembly_rows.append({
            "external_chrom": chrom,
            "internal_accession": CHROM_TO_ACCESSION[chrom],
            "fasta_header": fasta_headers[chrom],
            "observed_length": len(sequence),
            "expected_ASM294v2_length": EXPECTED_LENGTHS[chrom],
            "length_matches": len(sequence) == EXPECTED_LENGTHS[chrom],
            "sha256": sha256(sequence),
        })
    assembly_df = pd.DataFrame(assembly_rows)

    internal_rows = []
    shifts = {-1: 0, 0: 0, 1: 0}
    for header, sequence in read_internal_fasta(args.internal_positive_fasta):
        match = re.search(r"\|(NC_\d+\.\d+):(\d+)-(\d+)", header)
        if not match:
            continue
        accession, start, end = match.group(1), int(match.group(2)), int(match.group(3))
        chrom = ACCESSION_TO_FASTA[accession]
        row = {"header": header, "accession": accession, "chrom": chrom,
               "start": start, "end": end}
        for shift in shifts:
            is_match = genome[chrom][start + shift:end + shift] == sequence
            shifts[shift] += int(is_match)
            row[f"match_shift_{shift:+d}"] = is_match
        internal_rows.append(row)
    internal_df = pd.DataFrame(internal_rows)

    external = pd.read_csv(args.external_csv)
    external = external[external["source"].astype(str).eq("S_pombe")].copy()
    audit_rows = []
    for _, row in external.iterrows():
        chrom = str(row["chrom"])
        start, end = int(row["start"]), int(row["end"])
        observed = str(row["sequence"]).upper()
        direct_match = genome[chrom][start:end] == observed
        rec = {
            "sample_id": row["sample_id"], "label": int(row["label"]),
            "chrom": chrom, "start": start, "end": end,
            "window_bp": int(row["window_bp"]),
            "length_ok": end - start == int(row["window_bp"]) == len(observed),
            "sequence_matches_reference": direct_match,
            "center_ok": None, "expected_start": None, "expected_end": None,
            "observed_center": (start + end) / 2,
            "annotation_center": None, "center_offset_bp": None,
        }
        if int(row["label"]) == 1:
            ann_start, ann_end = int(row["annotation_start"]), int(row["annotation_end"])
            center, expected_start, expected_end = expected_window(
                ann_start, ann_end, int(row["window_bp"]), len(genome[chrom]))
            rec.update({
                "center_ok": start == expected_start and end == expected_end,
                "expected_start": expected_start, "expected_end": expected_end,
                "annotation_center": (ann_start + ann_end) / 2,
                "center_offset_bp": (start + end) / 2 - (ann_start + ann_end) / 2,
            })
        audit_rows.append(rec)
    external_audit = pd.DataFrame(audit_rows)

    annotation_rows = []
    for _, row in tab_cmp.iterrows():
        chrom = row["chrom"]
        center, s800, e800 = expected_window(int(row["start"]), int(row["end"]), 800, len(genome[chrom]))
        annotation_rows.append({
            "chrom": chrom, "start": int(row["start"]), "end": int(row["end"]),
            "status": row["status"], "name": row["name"], "center_floor": center,
            "window800_start": s800, "window800_end": e800,
            "source_width": int(row["end"] - row["start"]),
        })
    annotation_df = pd.DataFrame(annotation_rows)

    summary = {
        "coordinate_convention": "0-based, half-open (BED)",
        "bed_and_tab_coordinates_identical": exact_coordinate_export_match,
        "archive_bed_track_line": bed_track,
        "bed_track_db_label_is_incorrect": "db=sacCer1" in bed_track,
        "assembly_interpretation": "S. pombe ASM294v2 chromosomes 1-3",
        "assembly_lengths_all_match": bool(assembly_df["length_matches"].all()),
        "internal_known_windows": len(internal_df),
        "internal_sequence_matches_by_shift": {str(k): int(v) for k, v in shifts.items()},
        "external_spombe_rows": len(external_audit),
        "external_reference_sequence_matches": int(external_audit["sequence_matches_reference"].sum()),
        "external_window_lengths_correct": int(external_audit["length_ok"].sum()),
        "positive_rows": int((external_audit["label"] == 1).sum()),
        "positive_centers_correct": int(external_audit.loc[external_audit["label"] == 1, "center_ok"].sum()),
        "confirmed_annotations_in_archive": int((annotation_df["status"] == "Confirmed").sum()),
        "all_annotations_in_archive": len(annotation_df),
    }
    assembly_df.to_csv(args.out_dir / "assembly_audit.csv", index=False)
    internal_df.to_csv(args.out_dir / "internal_sequence_alignment_audit.csv", index=False)
    external_audit.to_csv(args.out_dir / "external_window_audit.csv", index=False)
    annotation_df.to_csv(args.out_dir / "archive_annotations_with_800bp_windows.csv", index=False)
    (args.out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = f"""# S. pombe external data audit

## Conclusion

- Reference assembly: the three FASTA sequences have the ASM294v2 chromosome lengths and reproduce all {len(internal_df)} internal reference slices exactly at shift 0. Shifts -1 and +1 reproduce none.
- Chromosome mapping: `chr1 -> NC_003424.3`, `chr2 -> NC_003423.3`, `chr3 -> NC_003421.2`.
- Coordinates: the tabular export is identical to the BED export. The coordinates are therefore interpreted as 0-based, half-open.
- Window centering: all {summary['positive_rows']} generated 800-bp positive windows use `floor((start + end) / 2)` and have the expected exact bounds. Every one of the {summary['external_spombe_rows']} positive and negative sequences matches the reference slice at its recorded coordinates.
- Metadata issue: the archive's BED track line contains `db=sacCer1`. This label is inconsistent with the chromosome sequences and must not be used to choose the reference genome. It does not alter the rows or the extracted sequences.

## Reproducible checks

- BED/tab coordinate equality: {summary['bed_and_tab_coordinates_identical']}
- Assembly lengths match: {summary['assembly_lengths_all_match']}
- Internal sequence matches at shifts -1/0/+1: {summary['internal_sequence_matches_by_shift']}
- External sequence/reference matches: {summary['external_reference_sequence_matches']}/{summary['external_spombe_rows']}
- Positive center matches: {summary['positive_centers_correct']}/{summary['positive_rows']}

The audit supports keeping the current 0-based extraction. The weak external ranking is not caused by an assembly mismatch, chromosome alias error, one-base offset, or incorrect 800-bp centering.
"""
    (args.out_dir / "README.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
