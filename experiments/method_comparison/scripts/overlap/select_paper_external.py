"""Retain exactly mapped loci outside FungiORI partitions and yORIpred training loci."""
from collections import defaultdict
from pathlib import Path

import pandas as pd
from audit_windows import HERE, RC, fasta
from paper_external_queries import SPECIES, anonymous
from select_mapped_benchmark import genome, intersects, load_paf

import os
PAPER = Path(os.environ['FUNGIORI_EXTERNAL_PREDICTIONS'])


def main():
    paper = pd.read_csv(PAPER)
    screen = pd.read_csv(HERE/"paper_external_50bp_screen.csv")
    fna = HERE/"GCF_000002945.1_ASM294v2_genomic.fna"
    names = [line[1:].split()[0] for line in fna.read_text().splitlines() if line.startswith(">")]
    refs = {"SC":genome(),"SP":dict(zip(names, fasta(fna)))}
    all_rows = []
    inputs = []
    for code, sp in SPECIES.items():
        ref = refs[code]
        official = load_paf(code)
        assert official.name.nunique()==len(list(fasta(HERE/(code+".txt"))))
        yori, internal = defaultdict(list), defaultdict(list)
        for r in official.itertuples():
            yori[r.chrom].append((r.outer_start,r.outer_end))
        for path in (HERE.parent/"data/near_only"/sp).rglob("*.csv"):
            for r in pd.read_csv(path).itertuples():
                assert ref[r.chrom_resolved][r.start:r.end] in (r.sequence,r.sequence.translate(RC)[::-1])
                internal[r.chrom_resolved].append((r.start,r.end))
                if r.label==1:
                    internal[r.chrom_resolved].append((r.ori_start,r.ori_end))
        aligns = load_paf("paper_"+code)
        raw = paper[paper.model_species==sp].merge(
            screen[screen.species==sp][["sample_id","label","exact_50bp"]],
            on=["sample_id","label"],validate="one_to_one")
        assert len(raw)==len(paper[paper.model_species==sp])
        for r in raw.itertuples():
            query_id = anonymous(code,r.sample_id)
            a = aligns[aligns.name==query_id]
            perfect = a[(a.qs==0)&(a.qe==a.qlen)&(a.matches==a.qlen)&(a.alen==a.qlen)]
            unique = len(perfect)==1 and int(perfect.iloc[0].mapq)>=30
            sequence = r.sequence.upper()
            lo,hi = (200,2000) if code=="SC" else (500,5000)
            valid = lo <= len(sequence) <= hi and set(sequence)<=set("ACGT")
            row = dict(code=code,id=query_id,sample_id=r.sample_id,label=r.label,accepted_input=int(valid),
                       exact_50bp=r.exact_50bp,unique_perfect=int(unique),chrom=None,start=None,end=None,
                       yori_locus_overlap=None,fungi_locus_overlap=None,eligible=0)
            if unique:
                hit = perfect.iloc[0]
                assert ref[hit.chrom][hit.start:hit.end] in (sequence,sequence.translate(RC)[::-1])
                y = intersects(hit.chrom,hit.start,hit.end,yori)
                f = intersects(hit.chrom,hit.start,hit.end,internal)
                row.update(chrom=hit.chrom,start=hit.start,end=hit.end,yori_locus_overlap=int(y),
                           fungi_locus_overlap=int(f),eligible=int(valid and not (r.exact_50bp or y or f)))
            all_rows.append(row)
            if row["eligible"]:
                inputs.append(dict(**row,sequence=sequence,fungiori_prob=r.probability,fungiori_call=r.prediction))
    pd.DataFrame(all_rows).to_csv(HERE/"paper_external_locus_audit.csv",index=False)
    eligible = pd.DataFrame(inputs)
    eligible.to_csv(HERE/"paper_external_eligible.csv",index=False)
    print(eligible.groupby(["code","label"]).size())


if __name__ == "__main__":
    main()
