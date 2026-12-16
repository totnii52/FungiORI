"""Check all score-based summaries independently of analyze.py. No files are changed."""
import csv
from collections import defaultdict
from math import ceil, isclose
from pathlib import Path
from statistics import mean

from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent


def records(path):
    with (HERE / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def same(a, b):
    return isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def main():
    data = defaultdict(list)
    for r in records('data/window_summary.csv'):
        data[(r['species'], r['cohort'])].append(r)
    for r in records('results/ranking_summary.csv'):
        rows = data[r['species'], r['cohort']]
        label = [int(d['label']) for d in rows]
        scores = [float(d['score']) for d in rows]
        assert len(rows) == int(r['n']) and sum(label) == int(r['positives'])
        assert int(r['n']) == int(r['positives']) + int(r['controls'])
        assert same(r['positive_pct'], 100 * mean(label))
        assert same(r['roc_auc'], roc_auc_score(label, scores))
        assert same(r['ap'], average_precision_score(label, scores))
        assert same(r['ap_over_prevalence'], average_precision_score(label, scores) / mean(label))
    for r in records('results/class_contrasts.csv'):
        rows = data[r['species'], r['cohort']]
        pos, neg = [mean(100 * float(d['gc']) for d in rows if d['label']==label) for label in ('1','0')]
        assert same(r['positive_gc_pct'], pos)
        assert same(r['control_gc_pct'], neg)
        assert same(r['difference_pp'], pos-neg)
    top = records('results/top_ranked.csv')
    ties = []
    for r in top:
        rows = data[r['species'], r['cohort']]
        k = ceil(len(rows) * int(r['target_pct']) / 100)
        q = sorted([float(d['score']) for d in rows], reverse=True)[k-1]
        chosen = [d for d in rows if float(d['score']) >= q]
        hits = sum(int(d['label']) for d in chosen)
        total = sum(int(d['label']) for d in rows)
        assert hits == int(r['hits']) and len(chosen) == int(r['selected'])
        assert k == int(r['minimum_k'])
        assert same(r['precision'], hits / len(chosen))
        assert same(r['recall'], hits / total)
        assert same(r['enrichment'], (hits / len(chosen)) / (total / len(rows)))
        if len(chosen)>k:
            ties.append((r['species'], r['cohort'], k, len(chosen)))
    assert len(data)==15 and len(top)==30
    print('Verified 15 cohort-level AUCs, APs and GC differences and 30 top-ranked evaluations.')
    print('Ties expanding the budget:', ties)


if __name__ == '__main__':
    main()
