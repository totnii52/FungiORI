"""Build anonymous FASTA IDs for coordinate audit of the two authorized paper cohorts."""
import csv
import hashlib
import sys
from pathlib import Path

SPECIES = {"SC": "GR00070002", "SP":"GR00070004"}


def anonymous(code, sample_id):
    return "q"+hashlib.sha256((code+"|"+sample_id).encode()).hexdigest()[:18]


def main(source, directory):
    with Path(source).open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    for code, sp in SPECIES.items():
        records = sorted((anonymous(code,r["sample_id"]),r["sequence"].upper()) for r in rows if r["model_species"]==sp)
        assert len(records)==len({id_ for id_,_ in records})
        contents = "".join(">"+name+"\n"+seq+"\n" for name,seq in records).encode()
        (Path(directory)/("paper_"+code+".fa")).write_bytes(contents)
        print(code,len(records),hashlib.sha256(contents).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
