"""Screen retained external manuscript windows against the four public training FASTAs."""
import csv
import sys
from audit_public_benchmark import shared_windows
from audit_windows import HERE, SPECIES, fasta

if __name__=="__main__":
    with open(sys.argv[1],encoding="utf-8-sig",newline="") as f:
        external=list(csv.DictReader(f))
    with (HERE/"paper_external_50bp_screen.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["species","sample_id","label","exact_50bp"])
        for code,sp in SPECIES.items():
            rows=[r for r in external if r["model_species"]==sp]
            hits=shared_windows([r["sequence"].upper() for r in rows],list(fasta(HERE/(code+".txt"))))
            out.writerows((sp,r["sample_id"],r["label"],int(i in hits)) for i,r in enumerate(rows))
