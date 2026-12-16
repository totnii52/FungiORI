"""Recompute Tables S14 and S17 from reusable sequence-free, coordinate-free summaries."""
import argparse
import csv
import json
from pathlib import Path
import hashlib
from collections import defaultdict

import numpy as np


HERE = Path(__file__).resolve().parent
SPECIES = ['P. pastoris', 'S. cerevisiae', 'C. glabrata', 'S. pombe', 'K. lactis']
COHORTS = ('Original test', 'Chromosome test', 'External')
LABELS = {0: 'Control', 1: 'ORI'}
FEATURES = {
    'gc': ('GC (%)', 100.),
    'pp_core_per_kb': ('GC-ACS cores/kb', 1.),
    'max_at_50': ('Peak AT, 50 bp (%)', 100.),
    'acs_best': ('Best ACS match', 1.),
    'acs_near_per_kb': ('Near ACS hits/kb', 1.),
    'max_at_17': ('Peak AT, 17 bp (%)', 100.),
    'at_tract_fraction': ('AT-tract coverage (%)', 100.),
    'kl_pwm_best': ('Best ACS matrix score', 1.),
}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    def value(x):
        if isinstance(x, (float, np.floating)):
            return f'{x:.12g}' if np.isfinite(x) else ''
        return x

    with path.open('w', encoding='utf8', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows({k: value(v) for k, v in row.items()} for row in rows)


def interval(x):
    return np.quantile(x, [0.025, 0.975])


def resampling_weights(y, blocks, rng, count):
    """Resample linked windows together within positive-only, control-only or mixed blocks."""
    _, inv = np.unique(blocks, return_inverse=True)
    n = int(inv.max()) + 1
    kind = (np.bincount(inv[y == 0], minlength=n) > 0).astype(int)
    kind += 2 * (np.bincount(inv[y == 1], minlength=n) > 0).astype(int)
    draw = np.zeros((count + 1, n), dtype=np.int32)
    draw[0, :] = 1
    for k in [1, 2, 3]:
        where = np.flatnonzero(kind == k)
        if len(where):
            draw[1:, where] = rng.multinomial(len(where), np.repeat(1 / len(where), len(where)), size=count)
    return draw[:, inv], n


def rank_metrics(name, cohort, y, score, weights, nblocks):
    """A score tie always enters or leaves the ranking as one set, including at k."""
    order = np.argsort(-score, kind='stable')
    edges = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(order)-1]
    ctot = np.cumsum(weights[:, order], axis=1)[:, edges]
    cpos = np.cumsum(weights[:, order] * y[order], axis=1)[:, edges]
    n, npos = ctot[:, -1], cpos[:, -1]
    prevalence = npos / n
    assert (npos > 0).all() and (npos < n).all()
    precision = cpos[0] / ctot[0]
    recall = cpos[0] / npos[0]
    tpr = np.r_[0., recall]
    fpr = np.r_[0., (ctot[0] - cpos[0]) / (n[0]-npos[0])]
    auc = float(np.dot(np.diff(fpr), (tpr[:-1] + tpr[1:]) / 2))
    ap = float(np.dot(np.diff(tpr), precision))
    summary = dict(species=name, cohort=cohort, n=n[0], positives=npos[0],
                   controls=n[0]-npos[0], positive_pct=100*prevalence[0],
                   control_pct=100*(1-prevalence[0]), roc_auc=auc, ap=ap,
                   ap_over_prevalence=ap / prevalence[0], blocks=nblocks)
    curve = []
    for k, i in enumerate(edges):
        curve.append(dict(species=name, cohort=cohort, threshold=score[order[i]],
                          selected=ctot[0, k], hits=cpos[0, k], recall=recall[k], precision=precision[k]))
    rows = []
    for target in [5, 10]:
        budget = (n * target + 99) // 100
        cutoff = (ctot >= budget[:, None]).argmax(axis=1)
        ix = np.arange(len(weights)), cutoff
        selected, hits = ctot[ix], cpos[ix]
        assert (selected >= budget).all() and (hits <= selected).all()
        ef = (hits / selected) / prevalence
        ci = interval(ef[1:])
        # A degenerate percentile interval does not establish zero uncertainty.
        if np.isclose(ci[0], ci[1], rtol=0, atol=1e-12):
            ci = [np.nan, np.nan]
        rows.append(dict(species=name, cohort=cohort, target_pct=target, n=n[0],
                         positives=npos[0], minimum_k=budget[0], selected=selected[0],
                         hits=hits[0], precision=hits[0] / selected[0], recall=hits[0] / npos[0],
                         enrichment=ef[0], ef_lo=ci[0], ef_hi=ci[1]))
    return summary, rows, curve


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE / 'data')
    parser.add_argument('--results', type=Path, default=HERE / 'results')
    parser.add_argument('--reps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261216)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    args.results.mkdir(exist_ok=True, parents=True)

    groups = defaultdict(list)
    for row in read(args.data / 'window_summary.csv'):
        groups[row['species'], row['cohort']].append(row)
    checks = {(x['species'], x['cohort']): x for x in read(args.data / 'legacy_checks.csv')}
    assert len(groups) == 15 and groups.keys() == checks.keys()
    classes, shifts, differences, summary, top, curves = [], [], [], [], [], []
    for name in SPECIES:
        means, sd, size = {}, {}, {}
        for cohort in COHORTS:
            rows = groups[name, cohort]
            labels = np.array([int(x['label']) for x in rows])
            score = np.array([float(x['score']) for x in rows])
            blocks = np.array([int(x['block']) for x in rows])
            weights, block_count = resampling_weights(labels, blocks, rng, args.reps)
            metrics, ranked, curve = rank_metrics(name, cohort, labels, score, weights, block_count)
            check = checks[name, cohort]
            for a, b in [('n', 'n'), ('positives', 'positives'), ('roc_auc', 'auc'), ('ap', 'ap')]:
                if not np.isclose(metrics[a], float(check[b]), rtol=0, atol=1e-10):
                    raise ValueError((name, cohort, a, metrics[a], check[b]))
            summary.append(metrics)
            top.extend(ranked)
            curves.extend(curve)
            for feature, (description, scale) in FEATURES.items():
                if not any(x[feature] for x in rows):
                    continue
                vector = np.array([float(x[feature]) for x in rows]) * scale
                assert np.isfinite(vector).all()
                for y in [1, 0]:
                    mask = (labels == y)
                    samples = vector[mask]
                    mult = weights[:, mask]
                    key = cohort, y, feature
                    means[key] = (mult @ samples) / mult.sum(axis=1)
                    sd[key] = np.std(samples, ddof=1)
                    size[key] = len(samples)
                    q = np.quantile(samples, [.25, .5, .75])
                    classes.append(dict(species=name, cohort=cohort, label=LABELS[y],
                                        feature=description, n=len(samples),
                                        mean=means[key][0], sd=sd[key], q1=q[0], median=q[1], q3=q[2]))
            pos, neg = (cohort, 1, 'gc'), (cohort, 0, 'gc')
            diff = means[pos] - means[neg]
            lo, hi = interval(diff[1:])
            differences.append(dict(species=name, cohort=cohort, positives=size[pos], controls=size[neg],
                                    positive_gc_pct=means[pos][0], control_gc_pct=means[neg][0],
                                    difference_pp=diff[0], lo_pp=lo, hi_pp=hi))

        for cohort in COHORTS[:2]:
            for feature, (description, _) in FEATURES.items():
                for y in [1, 0]:
                    internal, external = (cohort, y, feature), (COHORTS[2], y, feature)
                    if internal not in means or external not in means:
                        continue
                    delta = means[external] - means[internal]
                    denom = np.sqrt((sd[external]**2 + sd[internal]**2)/2)
                    lo, hi = interval(delta[1:])
                    shifts.append(dict(species=name, internal=cohort, label=LABELS[y],
                                       feature=description, n_internal=size[internal], n_external=size[external],
                                       mean_change=delta[0], lo=lo, hi=hi, standardized_change=(
                                           delta[0]/denom if denom else np.nan)))
    sources = {'composition_by_class': classes, 'composition_shift': shifts, 'class_contrasts': differences,
               'ranking_summary': summary, 'top_ranked': top, 'pr_curves': curves}
    for filename, records in sources.items():
        write(args.results / (filename+'.csv'), records)
    details = dict(bootstrap_replicates=args.reps, bootstrap_seed=args.seed,
                   bootstrap_unit='Connected source/overlap block within class-composition stratum',
                   software=dict(numpy=np.__version__),
                   inputs_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                  for f in sorted(args.data.glob('*.csv'))},
                   rows={k: len(v) for k, v in sources.items()})
    (args.results / 'run.json').write_text(json.dumps(details, indent=2)+'\n', encoding='utf8')
    print('15/15 cohort sizes, positive counts, ROC-AUC and AP match archived S7 and S9 values.')
    print(details['rows'])


if __name__ == '__main__':
    run()
