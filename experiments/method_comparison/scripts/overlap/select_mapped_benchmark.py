"""Apply coordinate and sequence eligibility rules before inspecting performance."""
import gzip
from collections import defaultdict
from pathlib import Path

import pandas as pd
from audit_windows import HERE, RC, fasta

PAF = "name qlen qs qe strand chrom clen start end matches alen mapq".split()


def load_paf(stem):
    df = pd.read_csv(HERE / (stem + ".paf"), sep="\t", header=None, names=PAF,
                     usecols=range(len(PAF)))
    # Extend partial mappings by their unaligned query overhang on the correct strand.
    left = df.qs.where(df.strand == "+", df.qlen-df.qe)
    right = (df.qlen-df.qe).where(df.strand == "+", df.qs)
    df["outer_start"] = (df.start-left).clip(lower=0)
    df["outer_end"] = (df.end+right).clip(upper=df.clen)
    return df


def genome():
    chroms = defaultdict(list)
    with gzip.open(HERE / "sacCer1.fa.gz", "rt") as f:
        for line in f:
            if line.startswith(">"):
                chrom = line[1:].split()[0]
            else:
                chroms[chrom].append(line.strip().upper())
    return {chrom:"".join(parts) for chrom, parts in chroms.items()}


def intersects(chrom, start, end, intervals):
    return any(start < right and left < end for left,right in intervals[chrom])


def main():
    ref = genome()
    yori = defaultdict(list)
    trained = load_paf("SC")
    assert trained.name.nunique() == len(list(fasta(HERE/"SC.txt")))
    for r in trained.itertuples():
        yori[r.chrom].append((r.outer_start,r.outer_end))
    internal = defaultdict(list)
    for file in sorted((HERE.parent / "data/near_only/GR00070002").rglob("*.csv")):
        for row in pd.read_csv(file).itertuples():
            start,end = row.start,row.end
            assert ref[row.chrom_resolved][start:end] in (row.sequence, row.sequence.translate(RC)[::-1])
            internal[row.chrom_resolved].append((start,end))
            if row.label == 1:
                internal[row.chrom_resolved].append((row.ori_start,row.ori_end))
    audit = pd.read_csv(HERE / "public_independent_SC_screen.csv")
    query = load_paf("Ind-yORIpred")
    seqs = list(fasta(HERE / "Ind-yORIpred.txt"))
    out = []
    prediction_input = []
    for r,seq in zip(audit.itertuples(),seqs):
        align = query[query.name == r.record]
        perfect = align[(align.qs == 0) & (align.qe == align.qlen) &
                        (align.matches == align.qlen) & (align.alen == align.qlen)]
        unique = len(perfect) == 1 and int(perfect.iloc[0].mapq) >= 30
        valid = 200 <= len(seq) <= 2000 and set(seq) <= set("ACGT")
        row = dict(record=r.record, label=r.label, length=len(seq), accepted_input=int(valid),
                   passes_sequence=int(r.passes_all_50bp_screens), unique_perfect=int(unique),
                   chrom=None,start=None,end=None,yori_locus_overlap=None,fungi_locus_overlap=None,
                   eligible=0)
        if unique:
            a = perfect.iloc[0]
            assert ref[a.chrom][a.start:a.end] in (seq,seq.translate(RC)[::-1])
            y = intersects(a.chrom,a.start,a.end,yori)
            f = intersects(a.chrom,a.start,a.end,internal)
            row.update(chrom=a.chrom,start=a.start,end=a.end,yori_locus_overlap=int(y),
                       fungi_locus_overlap=int(f),eligible=int(valid and r.passes_all_50bp_screens and not (y or f)))
        out.append(row)
        if row["eligible"]:
            prediction_input.append(dict(sample_id=r.record,sequence=seq,label=r.label,source="S_cerevisiae"))
    table = pd.DataFrame(out)
    table.to_csv(HERE/"public_SC_locus_audit.csv",index=False)
    pd.DataFrame(prediction_input).to_csv(HERE/"public_SC_eligible.csv",index=False)
    print(table.groupby(["eligible","label"]).size().to_string())


if __name__ == "__main__":
    main()
