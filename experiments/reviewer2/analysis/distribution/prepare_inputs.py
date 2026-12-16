"""Make the de-identified distribution/ranking inputs from the archived predictions.

The original and chromosome data are read from the public FungiORI repository.
The external export is a private input. The derivative files under data/ are sufficient
to reproduce all new numerical and graphical outputs without redistributing sequence.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict, Counter

HERE = Path(__file__).resolve().parent
SP = ['P. pastoris', 'S. cerevisiae', 'C. glabrata', 'S. pombe', 'K. lactis']
FEATURES = ['gc', 'pp_core_per_kb', 'max_at_50', 'acs_best', 'acs_near_per_kb',
            'max_at_17', 'at_tract_fraction', 'kl_pwm_best']
ORIGINAL, CHR, EXT = 'Original test', 'Chromosome test', 'External'


def groups(rows):
    """Connected components of shared source or overlapping [start,end) on one contig."""
    roots = list(range(len(rows)))
    def find(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i
    def union(i, j):
        roots[find(j)] = find(i)

    anchors, spans = {}, defaultdict(list)
    for i, row in enumerate(rows):
        tag = row['_anchor']
        if tag:
            union(anchors.setdefault(tag, i), i)
        chrom = row['_chrom']
        assert chrom and row['_end'] > row['_start'] >= 0
        spans[chrom].append((row['_start'], row['_end'], i))
    for ranges in spans.values():
        previous, edge = None, -1
        for start, end, i in sorted(ranges):
            if start < edge:
                union(previous, i)
            if end > edge:
                previous, edge = i, end

    numbers = {}
    return [numbers.setdefault(find(i), len(numbers) + 1) for i in range(len(rows))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository', type=Path, required=True)
    p.add_argument('--external', type=Path, required=True,
                   help='predictions_five_species_no_internal_overlap.csv used in Table S7')
    p.add_argument('--destination', type=Path, default=HERE/'data')
    args = p.parse_args()
    dest = args.destination
    dest.mkdir(exist_ok=True, parents=True)
    assets = {}
    def read(path):
        path = Path(path)
        if not path.is_absolute():
            path = args.repository / path
        with path.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        name = (path.name if path.name.startswith('predictions_five_') else
                path.relative_to(args.repository).as_posix())
        assets[name] = dict(rows=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return rows
    def write(name, data):
        with (dest / name).open('w', encoding='utf-8', newline='') as f:
            output = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            output.writeheader()
            output.writerows(data)

    feature_folder = Path('experiments/origin_features/results')
    original_features = read(feature_folder / 'original_head_scores.csv')
    chromosome_features = read(feature_folder / 'chromosome_test_scores.csv')
    external_features = read(feature_folder / 'external_feature_scores.csv')
    ext = read(args.external.resolve())
    clean = lambda q: (q['deori_id'], q['sample_id'], int(q['label']))
    orig = [x for x in read('experiments/method_comparison/results/window_predictions.csv')
            if x['split'] == 'test' and x['model'] == 'full' and int(x['seed']) == 42]
    manifest = [x for x in read('experiments/method_comparison/data/split_manifest.csv') if x['split'] == 'test']
    chrom = read('results/chromosome_holdout/test_windows_scored.csv')
    assert len(original_features) == len(orig) == len(manifest) == 563
    assert len(chromosome_features) == len(chrom) == 677
    assert len(ext) == len(external_features) == 1131
    # Require the same row identity and label in every source. The external archive
    # reuses one identifier on two controls, so do not join on the identifier alone.
    by_group = defaultdict(list)
    def collect(feat, cohort, pred, contig, start, end, anchor):
        species, _, y = clean(feat)
        assert 0 <= float(pred) <= 1 and y in [0,1]
        name = SP[int(species[-2:])-1]
        row = dict(species=name, cohort=cohort, label=y, score=pred)
        for k in FEATURES:
            row[k] = feat[k]
        if name == 'K. lactis' and cohort == ORIGINAL:
            # PWM estimated on a different training partition, so omit this contrast.
            row['kl_pwm_best'] = ''
        row.update(_chrom=contig, _start=int(float(start)), _end=int(float(end)), _anchor=anchor)
        if cohort != EXT:
            assert row['_start'] == int(feat['start']) and row['_end'] == int(feat['end'])
        by_group[cohort, name].append(row)

    for feat, pred, coords in zip(original_features, orig, manifest):
        assert clean(feat) == (pred['species'], pred['sample_id'], int(pred['y_true']))
        assert clean(feat) == (coords['species'], coords['sample_id'], int(coords['label']))
        assert int(coords['row_in_species_split']) == int(pred['row_in_species_split'])
        collect(feat, ORIGINAL, pred['y_prob'], coords['chrom_resolved'], coords['start'],
                coords['end'], coords['sample_id'])
    for feat, pred in zip(chromosome_features, chrom):
        assert clean(feat) == (pred['species'], pred['origin_id'], int(pred['label']))
        collect(feat, CHR, pred['y_prob'], pred['chromosome'], pred['start'], pred['end'], pred['origin_id'])
    order = sorted(ext, key=lambda q: q['model_species'])
    for feat, pred in zip(external_features, order):
        assert clean(feat) == (pred['model_species'], pred['sample_id'], int(pred['label']))
        s = pred['sequence'].upper()
        assert math.isclose(float(feat['gc']), (s.count('C') + s.count('G'))/len(s))
        matched = pred['matched_positive'] if not int(pred['label']) else pred['sample_id']
        collect(feat, EXT, pred['probability'], pred['chrom_key'], pred['window_start'],
                pred['window_end'], matched)

    inputs = []
    for name in SP:
        for cohort in (ORIGINAL, CHR, EXT):
            rows = by_group[cohort, name]
            blocks = groups(rows)
            for row, block in zip(rows, blocks):
                record = {k: val for k, val in row.items() if not k.startswith('_')}
                inputs.append({**record, 'block': block})
    write('window_summary.csv', inputs)

    # The legacy estimates provide independent checks on row/score alignment and
    # AP tie handling without requiring input FASTAs, coordinates or checkpoints.
    legacy = []
    for d in read('results/chromosome_holdout/test_metrics.csv'):
        if d['species'] not in SP:
            continue
        cohort = ORIGINAL if d['design'] == 'Original stratified' else CHR
        legacy.append(dict(species=d['species'], cohort=cohort, n=d['n'],
                           positives=d['positive'], auc=d['auc'], ap=d['ap']))
    for d in read('results/external_validation/generalization_metrics_with_ci.csv'):
        legacy.append(dict(species=d['display_name'], cohort=EXT, n=d['n_retained'],
                           positives=d['n_positive'], auc=d['roc_auc'], ap=d['auprc']))
    assert len(legacy) == 15
    write('legacy_checks.csv', legacy)
    (dest/'provenance.json').write_text(json.dumps(assets, indent=2, sort_keys=True)+'\n', encoding='utf8')
    print(len(inputs), 'retained scored windows. Counts include repeated use across test designs.')


if __name__ == '__main__':
    main()
