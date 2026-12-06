"""Make five chromosome-disjoint data splits from the archived near-only benchmark."""
import argparse
import csv
import hashlib
import itertools
import random
from collections import Counter, defaultdict
from pathlib import Path

LENGTHS = (1000, 1000, 200, 800, 400)
SPLITS = ("train", "dev", "test")
TARGET = (.7, .1, .2)

def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def allocate(counts, seed):
    chroms = sorted(counts)
    totals = [sum(counts[c][y] for c in chroms) for y in (0, 1)]
    rng = random.Random(seed)
    if len(chroms) <= 8:
        candidates = itertools.product(range(3), repeat=len(chroms))
    else:
        candidates = (rng.choices(range(3), weights=TARGET, k=len(chroms)) for _ in range(40000))
    best = None
    for candidate in candidates:
        if len(set(candidate)) < 3:
            continue
        n = [[0, 0] for _ in SPLITS]
        for chrom, part in zip(chroms, candidate):
            for y in (0, 1):
                n[part][y] += counts[chrom][y]
        if any(min(pair) == 0 for pair in n):
            continue
        score = sum((n[i][y]/totals[y] - TARGET[i])**2 for i in range(3) for y in (0, 1))
        key = (score, tuple(candidate))
        if best is None or key < best:
            best = key
    if best is None:
        raise ValueError("No class-valid partition for this species")
    return dict(zip(chroms, (SPLITS[i] for i in best[1])))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="directory containing GR00070001 etc.")
    p.add_argument("output", type=Path, help="output for split manifest and audits")
    p.add_argument("training_data", type=Path, help="private training root")
    args = p.parse_args()
    manifest, summary, audits = [], [], []
    for i, length in enumerate(LENGTHS, 1):
        species = f"GR0007000{i}"
        folder = Path(species)/f"L{length}"/"seed2026"
        rows = []
        counts = defaultdict(Counter)
        for original in SPLITS:
            with (args.source/folder/f"{original}.csv").open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    chrom = row["chrom_resolved"].strip() or row["chrom"].strip()
                    if not chrom or len(row["sequence"]) != length or int(row["end"])-int(row["start"]) != length:
                        raise ValueError(f"Invalid coordinates or length: {row['sample_id']}")
                    y = int(row["label"])
                    counts[chrom][y] += 1
                    rows.append((original, chrom, y, row))
        assign = allocate(counts, 2026+i)
        partitions = defaultdict(list)
        groups = defaultdict(list)
        intervals = defaultdict(list)
        sequence_splits = defaultdict(set)
        for original, chrom, y, row in rows:
            part = assign[chrom]
            pair = row["sample_id"]
            if not pair:
                raise ValueError("Missing source ID")
            groups[pair].append((original, part, y))
            intervals[chrom].append((int(row["start"]), int(row["end"]), part))
            sequence = row["sequence"].upper()
            reverse = sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]
            sequence_splits[min(sequence, reverse)].add(part)
            partitions[part].append(row)
            manifest.append(dict(species=species, origin_id=pair, label=y, chromosome=chrom,
                                 start=row["start"], end=row["end"], window_bp=length,
                                 sequence_sha256=hashlib.sha256(row["sequence"].encode()).hexdigest(),
                                 original_split=original, split=part))
        complete = [g for g in groups.values() if {r[2] for r in g} == {0,1}]
        crossed = sum(len({r[1] for r in group})>1 for group in groups.values())
        overlaps = 0
        for values in intervals.values():
            active = []
            for start,end,part in sorted(values):
                active = [(e,s) for e,s in active if e>start]
                overlaps += sum(s!=part for e,s in active)
                active.append((end,part))
        shared = sum(len({part for _, _, part in windows}) > 1 for windows in intervals.values())
        identical = sum(len(parts) > 1 for parts in sequence_splits.values())
        if crossed or overlaps or shared:
            raise ValueError(f"Cross-partition dependencies in {species}")
        audits.append(dict(species=species, windows=len(rows), complete_groups=len(complete),
                           singleton_groups=sum(len(g)==1 for g in groups.values()),
                           original_cross_split_pairs=sum(len({r[0] for r in g})>1 for g in complete),
                           cross_split_origin_groups=crossed, cross_split_overlapping_window_pairs=overlaps,
                           shared_chromosomes=shared,
                           cross_split_exact_or_rc_sequences=identical))
        for chrom in sorted(counts):
            summary.append(dict(species=species, chromosome=chrom, split=assign[chrom],
                                positive=counts[chrom][1], negative=counts[chrom][0]))
        for part in SPLITS:
            save_csv(args.training_data/"near_only"/folder/f"{part}.csv", partitions[part])
    for name, values in [("manifest",manifest),("chromosomes",summary),("audit",audits)]:
        save_csv(args.output/f"{name}.csv",values)

if __name__ == "__main__":
    main()
