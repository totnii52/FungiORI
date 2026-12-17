"""Reproduce the external class counts (S7) and positive-omission ranges (S17c)."""
import argparse
import csv
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
METRICS = HERE.parents[3] / "results/external_validation/generalization_metrics_with_ci.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def audit_counts(path):
    """Read only the class, source and removal flag from each local audit record."""
    counts = Counter()
    for row in read(path):
        label, removed = int(row["label"]), row["remove_internal_overlap"].lower()
        if label not in (0, 1) or removed not in ("true", "false"):
            raise ValueError("Invalid class or removal flag in audit")
        counts[row["source"], label, removed == "true"] += 1
    return counts


def scores(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def compute(audit=None):
    original = {r["species"]: (int(r["original_pos"]), int(r["original_neg"]))
                for r in read(METRICS.with_name("external_original_counts.csv"))}
    retained = defaultdict(list)
    for row in read(HERE / "data/window_summary.csv"):
        if row["cohort"] == "External":
            retained[row["species"]].append((int(row["label"]), float(row["score"])))
    reference = list(read(METRICS))
    if set(original) != set(retained) or list(original) != [r["display_name"] for r in reference]:
        raise ValueError("External species or order differs from Table S7")

    counts, ranges, expected = [], [], Counter()
    for ref in reference:
        name = ref["display_name"]
        pos0, neg0 = original[name]
        y, p = map(np.asarray, zip(*retained[name]))
        pos, neg = int(sum(y == 1)), int(sum(y == 0))
        if pos < 2 or neg < 1 or pos + neg != len(y) or pos > pos0 or neg > neg0:
            raise ValueError(f"{name}: invalid class counts for single-positive omission")
        n0, n = pos0 + neg0, pos + neg
        keys = ("n_original", "n_removed", "n_retained", "n_positive", "n_negative")
        if [n0, n0-n, n, pos, neg] != [int(ref[k]) for k in keys]:
            raise ValueError(f"{name}: counts differ from Table S7")
        for label, before, after in [(1, pos0, pos), (0, neg0, neg)]:
            expected[ref["source"], label, False] = after
            expected[ref["source"], label, True] = before - after
        counts.append([name, n0, pos0, neg0, n0-n, pos0-pos, neg0-neg, n, pos, neg,
                       100*pos/n, 100*neg/n])

        auc, ap = scores(y, p)
        for key, value in [("roc_auc", auc), ("auprc", ap), ("positive_prevalence", pos/n)]:
            if not isclose(float(ref[key]), value, rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"{name}: {key} differs from Table S7")
        # Each deletion starts from the full cohort. Controls and all other scores stay fixed.
        omitted = np.array([scores(np.delete(y, i), np.delete(p, i)) for i in np.flatnonzero(y)])
        lo, hi = omitted.min(axis=0), omitted.max(axis=0)
        ranges.append([name, pos, neg, len(omitted), auc, lo[0], hi[0], ap, lo[1], hi[1]])
    if audit is not None and audit_counts(audit) != expected:
        raise ValueError("The original audit disagrees with the per-class counts")
    return counts, ranges


def output(name, fields, rows, check):
    path = HERE / "results" / name
    table = [fields.split(",")] + [[f"{x:.12g}" if isinstance(x, float) else str(x)
                                   for x in row] for row in rows]
    if check:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            if list(csv.reader(handle)) != table:
                raise ValueError(f"Results differ from {name}")
    else:
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the published CSVs without writing")
    parser.add_argument("--audit", type=Path, help="Optional local internal_overlap_audit_all_samples.csv")
    args = parser.parse_args()
    counts, ranges = compute(args.audit)
    output("external_class_counts.csv",
           "species,original_n,original_pos,original_neg,removed_n,removed_pos,removed_neg,"
           "retained_n,retained_pos,retained_neg,retained_pos_pct,retained_neg_pct",
           counts, args.check)
    output("positive_omission.csv",
           "species,retained_pos,retained_neg,omissions,roc_auc,roc_auc_min,roc_auc_max,ap,ap_min,ap_max",
           ranges, args.check)
    print(f"{len(counts)} species, {sum(r[7] for r in counts)} windows, {sum(r[3] for r in ranges)} omissions")
