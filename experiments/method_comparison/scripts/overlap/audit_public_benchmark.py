"""Screen the authors' public S. cerevisiae benchmark against both training collections."""
import csv
from collections import defaultdict

from audit_windows import HERE, K, RC, fasta


def shared_windows(queries, subjects):
    index = defaultdict(list)
    for i, query in enumerate(queries):
        for word in {query[j:j+K] for j in range(len(query)-K+1)}:
            if set(word) <= set("ACGT"):
                index[word].append(i)
    hits = set()
    for seq in subjects:
        for strand in (seq, seq.translate(RC)[::-1]):
            for j in range(len(strand)-K+1):
                hits.update(index.get(strand[j:j+K], ()))
    return hits


def main():
    path = HERE / "Ind-yORIpred.txt"
    queries = list(fasta(path))
    ids = [s[1:].strip() for s in path.read_text().splitlines() if s.startswith(">")]
    assert len(ids) == len(queries) == len(set(ids))
    train = list(fasta(HERE / "SC.txt"))
    yori_hits = shared_windows(queries, train)
    internal_hits = {}
    for split in ("train", "dev", "test"):
        path, = (HERE.parent / "data/near_only/GR00070002").rglob(split + ".csv")
        with path.open(newline="", encoding="utf-8-sig") as f:
            internal_hits[split] = shared_windows(queries, [r["sequence"].upper() for r in csv.DictReader(f)])
    with (HERE / "public_independent_SC_screen.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["record", "label", "length", "yori_train_match", "fungi_train_match",
                      "fungi_val_match", "fungi_test_match", "passes_all_50bp_screens"])
        for i, (name, seq) in enumerate(zip(ids, queries)):
            flags = [i in coll for coll in [yori_hits, *internal_hits.values()]]
            out.writerow([name, int(name.lower().startswith("positive")), len(seq),
                          *map(int, flags), int(not any(flags))])


if __name__ == "__main__":
    main()
