"""Summarise reference, split, interval and sequence checks for the archived yeast benchmark."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from pathlib import Path
import re
import numpy as np

from verify_inputs import SPECIES, load_rows, rev, sha256
from similarity import distances, selftest, slow_distance


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def bed_rows(bed, headers, code):
    genus = {'01': 'phaffii', '03': 'glabrata', '04': 'pombe', '05': 'lactis'}.get(code[-2:])
    aliases = {}
    for line in headers.read_text(encoding='utf-8-sig').splitlines():
        m = re.search(r'chromosome[: ]+([A-Za-z0-9]+)\b', line, re.I)
        if genus and genus in line.lower() and m:
            aliases['chr'+m[1].upper()] = line.split()[0].lstrip('>')
        if not genus and line.startswith('>chr'):
            key = line.split()[0].lstrip('>')
            aliases[key] = key
    with gzip.open(bed, 'rt', encoding='utf-8-sig') as stream:
        return [(aliases[row['#chrom']], int(row['start']), int(row['end']))
                for row in csv.DictReader(stream, delimiter='\t')]


def span(record):
    return (record['chrom_resolved'] or record['chrom'], int(record['start']), int(record['end']))


def overlap(a, b):
    if a[0] != b[0]:
        return 0
    return max(0, min(a[2], b[2])-max(a[1], b[1]))


def source_check(name, length, data, bed, detail):
    pos = {row['sample_id']: span(row) for row in data if int(row['label'])}
    neg = {row['sample_id']: span(row) for row in data if not int(row['label'])}
    assert len(pos) == len(neg) == len(data)//2
    gap = []
    cover = []
    lengths = []
    strict = 0
    midpoint = 0
    for row in data:
        if row['label'] != '1':
            continue
        chrom, left, right = span(row)
        source = bed[int(row['sample_id'].split('_')[-1])-1]
        assert source == (chrom, int(row['ori_start']), int(row['ori_end']))
        width = source[2]-source[1]
        center = (source[1]+source[2])//2
        retained = overlap(source, span(row))
        assert retained > 0 and right-left == length
        strict += (left == center-length//2)
        midpoint += int(left <= center < right)
        lengths.append(width)
        cover.append(retained*100/width)
        detail.append(dict(species=name, source_row=int(row['sample_id'].split('_')[-1]),
                           source_bp=width, window_bp=length, retained_bp=retained,
                           coverage_pct=round(cover[-1], 8)))
    long = sum(x > length for x in lengths)
    a = dict(species=name, window_bp=length, source_records=len(bed),
             source_median_bp=float(np.median([r-l for _, l, r in bed])),
             retained_positive_n=len(pos), exact_bed_match_n=len(pos),
             centered_n=strict, midpoint_included_n=midpoint,
             source_longer_n=long, source_longer_pct=round(long*100/len(pos), 5),
             median_covered_pct=round(float(np.median(cover)), 5),
             full_coverage_n=sum(v == 100 for v in cover))

    exclusion = [(c, max(0, l-length), r+length) for c, l, r in pos.values()]
    paired = set(pos).intersection(neg)
    for sid in paired:
        c1, s1, e1 = pos[sid]
        c2, s2, e2 = neg[sid]
        assert c1 == c2 and e2-s2 == e1-s1 == length
        gap.append(max(0, s1-e2, s2-e1))
    b = dict(species=name, control_n=len(neg), complete_pairs=len(paired),
             same_chr_and_length_n=len(gap), min_pair_gap_bp=min(gap),
             median_pair_gap_bp=float(np.median(gap)), max_pair_gap_bp=max(gap),
             overlap_positive_window_n=sum(any(overlap(n,p) for p in pos.values()) for n in neg.values()),
             overlap_positive_plus_1L_n=sum(any(overlap(n,p) for p in exclusion) for n in neg.values()),
             overlap_full_source_n=sum(any(overlap(n,s) for s in bed) for n in neg.values()))
    return a, b


def sequence_and_split_checks(name, data, length, tables):
    n = len(data)
    seqs = [row['sequence'].upper() for row in data]
    chr_id, starts, ends = [np.array(col) for col in zip(*(span(r) for r in data))]
    assert np.all(ends-starts == length)
    pair = np.array([row['sample_id'] for row in data])
    canon = [min(s, rev(s)) for s in seqs]
    datasets = {
        'Original stratified': np.array([r['partition'] for r in data]),
        'Chromosome holdout': np.array([r['split'] for r in data])
    }
    # Every unordered cross-partition pair in at least one design is scored once.
    i, j = np.triu_indices(n, k=1)
    need = np.logical_or.reduce([p[i] != p[j] for p in datasets.values()])
    i, j = i[need], j[need]
    dist = distances(seqs, (i, j))
    for design, parts in datasets.items():
        cross = parts[i] != parts[j]
        a, b = i[cross], j[cross]
        pair_distance = dist[cross]
        same_chr = chr_id[a] == chr_id[b]
        gaps = np.maximum(starts[a], starts[b])-np.minimum(ends[a], ends[b])
        overlaps = same_chr & (gaps < 0)
        groups = Counter(tuple(sorted(pair_)) for pair_ in zip(parts[a[overlaps]], parts[b[overlaps]]))
        shared = defaultdict(set)
        for dna, part in zip(canon, parts):
            shared[dna].add(part)
        shared_seq = sum(len(x)>1 for x in shared.values())
        best = np.full(n, length+1)
        nearest = np.full(n, np.iinfo(np.int32).max)
        for left, right in ((a,b),(b,a)):
            np.minimum.at(best, left, pair_distance)
            np.minimum.at(nearest, left[same_chr], np.maximum(gaps[same_chr],0))
        test = (parts == 'test')
        assert all(best[test] <= length)
        median_dist = nearest[test & (nearest < np.iinfo(np.int32).max)]
        tables['S9d_split_integrity'].append(dict(
            design=design, species=name, test_n=int(test.sum()), cross_partition_pairs=len(a),
            separated_matched_pairs=int(np.count_nonzero(pair[a] == pair[b])),
            overlapping_pairs=int(overlaps.sum()), train_test_pairs=groups['test','train'],
            train_dev_pairs=groups['dev','train'], dev_test_pairs=groups['dev','test'],
            test_with_overlap_n=int(np.count_nonzero(test & (nearest == 0) & np.isin(np.arange(n),np.r_[a[overlaps],b[overlaps]]))),
            exact_or_RC_groups=shared_seq))
        summaries = np.percentile((length-best[test])*100/length,[50,95,100])
        tables['S9e_sequence_similarity'].append(dict(
            design=design, species=name,
            median_best_pct=round(float(summaries[0]), 4), p95_best_pct=round(float(summaries[1]), 4),
            max_similarity_pct=round(float(summaries[2]), 4),
            test_ge80_n=int(np.count_nonzero(best[test]*5 <= length)),
            cross_pairs_ge80_n=int(np.count_nonzero(pair_distance*5 <= length)),
            cross_pairs_ge90_n=int(np.count_nonzero(pair_distance*10 <= length)),
            test_same_chr_neighbor_n=len(median_dist),
            test_gap_le_1L_n=int((median_dist<=length).sum()),
            median_gap_bp=float(np.median(median_dist)) if len(median_dist) else '',
            max_cross_pair_pct=round((length-int(pair_distance.min()))*100/length, 4)))
        if not shared_seq:
            assert int(pair_distance.min()) > 0
        # Verify each high-similarity pair using direct dynamic programming.
        for idx in np.flatnonzero(pair_distance*5 <= length):
            u, v = a[idx], b[idx]
            direct = min(slow_distance(seqs[u], seqs[v]), slow_distance(seqs[u], rev(seqs[v])))
            assert direct == pair_distance[idx]
            tables['high_similarity_pairs'].append(dict(
                design=design, species=name, first=pair[u], first_label=data[u]['label'],
                first_set=parts[u], second=pair[v], second_label=data[v]['label'],
                second_set=parts[v], overlap_bp=overlap(span(data[u]), span(data[v])),
                edit_similarity_pct=round((length-direct)*100/length, 4)))
        for h in np.flatnonzero(test):
            tables['test_nearest'].append(dict(
                design=design, species=name, sample_id=pair[h], label=data[h]['label'],
                window_bp=length, min_edit_distance=best[h], max_similarity_pct=round((length-best[h])*100/length,6),
                nearest_gap_bp=nearest[h] if nearest[h]<np.iinfo(np.int32).max else ''))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--verification', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    headers = args.input_dir/'reference_headers.txt'
    inputs = {'reference_headers.txt': headers, 'manifest.csv': args.manifest}
    roster = {(r['species'], r['origin_id'], r['label']): r for r in load(args.manifest)}
    assert len(roster) == 2794
    checks = {item['species']:item for item in load(args.verification)}
    selftest()
    for code, name, length, ref in SPECIES:
        print(name, flush=True)
        rows = list(load_rows(args.original, code, length))
        for r in rows:
            m = roster.pop((code,r['sample_id'],r['label']))
            assert r['partition'] == m['original_split']
            assert span(r) == (m['chromosome'],int(m['start']),int(m['end']))
            assert hashlib.sha256(r['sequence'].encode('ascii')).hexdigest() == m['sequence_sha256']
            r['split'] = m['split']
        item = checks[name]
        joined = '\n'.join(r['sequence'].upper() for r in rows)
        assert hashlib.sha256(joined.encode('ascii')).hexdigest() == item['sequence_set_sha256']
        assert int(item['n_windows']) == len(rows) == int(item['ref_exact_n'])
        assert item['reference'] in (ref, ref+'.gz')
        assert int(item['window_bp']) == length and int(item['token_limit']) == 320
        tables['S12g_reference_tokens'].append({k:v for k,v in item.items()
                                                if k not in ['reference','either_truncated_pct','tokenizers_version'] and not k.endswith('_sha256')})
        bed = args.input_dir/(code+'.bed.gz')
        inputs[bed.name] = bed
        lengths, exclusions = source_check(name, length, rows, bed_rows(bed, headers, code), tables['source_coverage'])
        tables['S12e_window_coverage'].append(lengths)
        tables['S12f_control_exclusions'].append(exclusions)
        sequence_and_split_checks(name, rows, length, tables)
    assert not roster
    for title, records in tables.items():
        save(args.output/(title+'.csv'), records)
    save(args.output/'source_sha256.csv', [dict(file=key,sha256=sha256(val)) for key,val in inputs.items()])


if __name__ == '__main__':
    main()
