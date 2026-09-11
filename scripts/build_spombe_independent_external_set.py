#!/usr/bin/env python
"""Build spatially independent, multi-study S. pombe external positives.

Candidate sites must be supported by at least two OriDB-listed experiments and
must remain disjoint from every internal positive at the largest requested
window size.  A 31-mer containment filter removes candidates highly similar to
an internal positive even when coordinates do not overlap.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from build_spombe_gc_chromosome_split import (
    ACCESSION_TO_FASTA, center_bounds, gc_fraction, read_genome,
)


CHR_TO_ACCESSION = {1: "NC_003424.3", 2: "NC_003423.3", 3: "NC_003421.2"}


def read_study_html(path: Path):
    body = path.read_text(encoding="utf-8")
    match = re.search(r"<textarea[^>]*>(.*?)</textarea>", body, re.S)
    if not match:
        raise ValueError(f"No data textarea found in {path}")
    table = pd.read_csv(io.StringIO(html.unescape(match.group(1))), sep="\t")
    table["study"] = path.stem.replace("_ori", "").replace("_sp", "")
    table["reported_center"] = ((table.start.astype(int) + table.end.astype(int)) // 2)
    table["accession"] = table.chr.astype(int).map(CHR_TO_ACCESSION)
    return table


def cluster_study_sites(sites: pd.DataFrame, radius: int):
    clusters = []
    for accession, chrom_sites in sites.sort_values(["accession", "reported_center"]).groupby("accession"):
        current = []
        anchor = None
        for row in chrom_sites.to_dict("records"):
            position = int(row["reported_center"])
            if anchor is None or position - anchor <= radius:
                current.append(row)
                anchor = int(np.median([r["reported_center"] for r in current]))
            else:
                clusters.append(current)
                current = [row]
                anchor = position
        if current:
            clusters.append(current)
    rows = []
    for i, cluster in enumerate(clusters, 1):
        positions = [int(r["reported_center"]) for r in cluster]
        studies = sorted(set(str(r["study"]) for r in cluster))
        rows.append({
            "candidate_id": f"spombe_multistudy_{i:04d}",
            "accession": cluster[0]["accession"],
            "reported_center": int(round(float(np.median(positions)))),
            "cluster_min": min(positions), "cluster_max": max(positions),
            "study_support_n": len(studies), "studies": ";".join(studies),
            "records_in_cluster": len(cluster),
        })
    return pd.DataFrame(rows)


def max_31mer_containment(sequence: str, internal_kmers: list[set[str]], k: int = 31):
    query = {sequence[i:i + k] for i in range(len(sequence) - k + 1)}
    if not query:
        return 0.0
    return max((len(query & ref) / len(query) for ref in internal_kmers), default=0.0)


def exact_gc_matched_negatives(positives, genome, forbidden, length, bin_width, seed):
    rng = np.random.default_rng(seed + length)
    pools = defaultdict(list)
    # Sweep the genome every 50 bp so rare GC bins are represented.
    for accession in positives.accession.unique():
        chrom = ACCESSION_TO_FASTA[accession]
        sequence = genome[chrom]
        offset = int(rng.integers(0, 50))
        for start in range(offset, len(sequence) - length + 1, 50):
            end = start + length
            if any(start < b and a < end for a, b in forbidden[accession]):
                continue
            seq = sequence[start:end]
            if set(seq) - set("ACGT"):
                continue
            gc = gc_fraction(seq)
            key = (accession, int(np.floor(gc / bin_width + 1e-12)))
            pools[key].append((start, end, gc))
    for values in pools.values():
        rng.shuffle(values)

    rows, used = [], set()
    for row in positives.sample(frac=1.0, random_state=seed).itertuples():
        key = (row.accession, int(np.floor(row.gc / bin_width + 1e-12)))
        choice = None
        while pools[key]:
            value = pools[key].pop()
            if (row.accession, value[0]) not in used:
                choice = value
                break
        if choice is None:
            raise RuntimeError(f"No strict GC-bin negative for {row.candidate_id}, key={key}")
        start, end, gc = choice
        used.add((row.accession, start))
        chrom = ACCESSION_TO_FASTA[row.accession]
        rows.append({
            "sample_id": row.candidate_id.replace("multistudy", "negative"),
            "sequence": genome[chrom][start:end], "label": 0,
            "accession": row.accession, "chrom": chrom,
            "window_start": start, "window_end": end, "target_len": length,
            "gc": gc, "gc_bin": key[1],
            "source": "external_negative_same_chrom_strict_gc_bin",
            "matched_positive_id": row.candidate_id,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--internal-positive-bed", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[800, 1600, 2000, 2400])
    ap.add_argument("--cluster-radius", type=int, default=2000)
    ap.add_argument("--min-study-support", type=int, default=2)
    ap.add_argument("--gc-bin-width", type=float, default=0.01)
    ap.add_argument("--max-kmer-containment", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    html_files = sorted(args.study_dir.glob("*.html"))
    studies = pd.concat([read_study_html(p) for p in html_files], ignore_index=True)
    clusters = cluster_study_sites(studies, args.cluster_radius)
    clusters = clusters[clusters.study_support_n >= args.min_study_support].copy()

    internal = pd.read_csv(args.internal_positive_bed, sep="\t", header=None,
                           names=["accession", "start", "end", "internal_id"])
    internal["center"] = ((internal.start + internal.end) // 2).astype(int)
    internal_centers = {a: g.center.astype(int).tolist() for a, g in internal.groupby("accession")}
    max_length = max(args.lengths)
    clusters["nearest_internal_center_bp"] = clusters.apply(
        lambda r: min(abs(int(r.reported_center) - x) for x in internal_centers[r.accession]), axis=1)
    clusters["passes_coordinate_nonoverlap"] = clusters.nearest_internal_center_bp >= max_length

    genome = read_genome(args.archive)
    internal_kmers = []
    for row in internal.itertuples():
        chrom = ACCESSION_TO_FASTA[row.accession]
        start, end = center_bounds(int(row.center), max_length, len(genome[chrom]))
        seq = genome[chrom][start:end]
        internal_kmers.append({seq[i:i + 31] for i in range(len(seq) - 30)})
    containments = []
    for row in clusters.itertuples():
        chrom = ACCESSION_TO_FASTA[row.accession]
        start, end = center_bounds(int(row.reported_center), max_length, len(genome[chrom]))
        containments.append(max_31mer_containment(genome[chrom][start:end], internal_kmers))
    clusters["max_internal_31mer_containment"] = containments
    clusters["passes_homology_filter"] = clusters.max_internal_31mer_containment < args.max_kmer_containment
    clusters["keep"] = clusters.passes_coordinate_nonoverlap & clusters.passes_homology_filter
    kept = clusters[clusters.keep].copy().reset_index(drop=True)
    kept["candidate_id"] = [f"spombe_independent_{i + 1:04d}" for i in range(len(kept))]

    forbidden = defaultdict(list)
    for row in internal.itertuples():
        for length in [max_length]:
            start, end = center_bounds(int(row.center), length, len(genome[ACCESSION_TO_FASTA[row.accession]]))
            forbidden[row.accession].append((start, end))
    for row in kept.itertuples():
        start, end = center_bounds(int(row.reported_center), max_length,
                                   len(genome[ACCESSION_TO_FASTA[row.accession]]))
        forbidden[row.accession].append((start, end))

    for length in args.lengths:
        pos_rows = []
        for row in kept.itertuples():
            chrom = ACCESSION_TO_FASTA[row.accession]
            start, end = center_bounds(int(row.reported_center), length, len(genome[chrom]))
            seq = genome[chrom][start:end]
            pos_rows.append({
                "candidate_id": row.candidate_id, "sample_id": row.candidate_id,
                "sequence": seq, "label": 1, "accession": row.accession, "chrom": chrom,
                "window_start": start, "window_end": end, "target_len": length,
                "gc": gc_fraction(seq),
                "gc_bin": int(np.floor(gc_fraction(seq) / args.gc_bin_width + 1e-12)),
                "source": "external_multistudy_supported_spatially_independent",
                "matched_positive_id": "", "study_support_n": row.study_support_n,
                "studies": row.studies,
            })
        positives = pd.DataFrame(pos_rows)
        negatives = exact_gc_matched_negatives(
            positives, genome, forbidden, length, args.gc_bin_width, args.seed)
        dataset = pd.concat([positives, negatives], ignore_index=True).sample(
            frac=1.0, random_state=args.seed).reset_index(drop=True)
        length_dir = args.out_dir / f"L{length}"
        length_dir.mkdir(parents=True, exist_ok=True)
        positives.to_csv(length_dir / "positive_samples.csv", index=False)
        negatives.to_csv(length_dir / "negative_samples.csv", index=False)
        dataset.to_csv(length_dir / "external_validation.csv", index=False)

    clusters.to_csv(args.out_dir / "all_cluster_candidates_audit.csv", index=False)
    kept.to_csv(args.out_dir / "independent_positive_metadata.csv", index=False)
    summary = {
        "source_studies": sorted(studies.study.unique().tolist()),
        "source_records": int(len(studies)),
        "cluster_radius_bp": args.cluster_radius,
        "minimum_independent_study_support": args.min_study_support,
        "supported_clusters_before_overlap_filter": int(len(clusters)),
        "retained_positive_sites": int(len(kept)),
        "maximum_evaluation_window_bp": max_length,
        "coordinate_rule": f"candidate center must be at least {max_length} bp from every internal center",
        "homology_rule": f"maximum 31-mer containment against an internal {max_length}-bp positive < {args.max_kmer_containment}",
        "max_retained_internal_31mer_containment": float(kept.max_internal_31mer_containment.max()) if len(kept) else None,
        "counts_by_chromosome": kept.accession.value_counts().sort_index().to_dict(),
        "datasets": {str(length): str((args.out_dir / f'L{length}' / 'external_validation.csv').resolve())
                     for length in args.lengths},
        "limitations": "The sites are spatially and sequence-filtered, and supported by at least two experiments. Some source studies may also contribute to upstream databases; preserve study provenance when describing independence.",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "README.md").write_text(
        "# Expanded S. pombe external validation candidates\n\n"
        f"Retained {len(kept)} positive sites supported by at least {args.min_study_support} studies. "
        f"Every {max_length}-bp positive window is coordinate-disjoint from the internal positives "
        f"and has <{args.max_kmer_containment:.0%} maximum 31-mer containment with them. "
        "Each window-specific set contains one same-chromosome, exact 1%-GC-bin matched negative per positive.\n\n"
        "The study-specific tables are public data from the OriDB S. pombe download page. "
        "Their point positions are retained as reported; the one-base display convention cannot "
        "materially affect the non-overlap decision because the exclusion distance is 2400 bp.\n",
        encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
