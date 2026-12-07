"""Screen the original test windows for sequence shared with the public yORIpred training FASTAs."""
import csv
from collections import defaultdict
from pathlib import Path

import os
HERE = Path(os.environ.get('AUDIT_DIR', '.')).resolve()
SPECIES = {"PP": "GR00070001", "SC": "GR00070002", "SP": "GR00070004", "KL": "GR00070005"}
RC = str.maketrans("ACGT", "TGCA")
K = 50


def fasta(path):
    seq = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if seq:
                yield "".join(seq).upper()
            seq = []
        elif line:
            seq.append(line)
    if seq:
        yield "".join(seq).upper()


def screen(code, species):
    train = list(fasta(HERE / (code + ".txt")))
    path, = (HERE.parent / "data/near_only" / species).rglob("test.csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        tests = list(csv.DictReader(f))
    index = defaultdict(set)
    for i, test in enumerate(tests):
        seq = test["sequence"].upper()
        for j in range(len(seq) - K + 1):
            word = seq[j:j + K]
            if set(word) <= set("ACGT"):
                index[word].add(i)
    hits = set()
    full = set()
    for seq in train:
        for oriented in (seq, seq.translate(RC)[::-1]):
            candidates = set()
            for j in range(len(oriented) - K + 1):
                candidates.update(index.get(oriented[j:j + K], ()))
            hits.update(candidates)
            for i in candidates:
                test = tests[i]["sequence"].upper()
                if test in oriented or oriented in test:
                    full.add(i)
    for i, row in enumerate(tests):
        yield dict(species=species, sample_id=row["sample_id"], label=row["label"],
                   n_yoripred_train=len(train), exact_50bp=int(i in hits),
                   shorter_fully_contained=int(i in full))


if __name__ == "__main__":
    rows = [row for code, sp in SPECIES.items() for row in screen(code, sp)]
    with (HERE / "test_window_overlap.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    for code, sp in SPECIES.items():
        for label in ("1", "0"):
            group = [r for r in rows if r["species"] == sp and r["label"] == label]
            print(code, label, len(group), sum(r["exact_50bp"] for r in group),
                  sum(r["shorter_fully_contained"] for r in group))
