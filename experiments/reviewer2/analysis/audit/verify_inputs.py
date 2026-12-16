"""Check reference extraction and input lengths using local study artefacts.
No model training, network calls or sequence exports. Emit aggregate CSV to stdout.
"""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import os
import sys

SPECIES = [
    ('GR00070001', 'P. pastoris', 1000, 'GCF_000027005.1_ASM2700v1_genomic.fna'),
    ('GR00070002', 'S. cerevisiae', 1000, 'sacCer1.fa'),
    ('GR00070003', 'C. glabrata', 200, 'GCF_000002545.3_ASM254v2_genomic.fna'),
    ('GR00070004', 'S. pombe', 800, 'GCF_000002945.1_ASM294v2_genomic.fna'),
    ('GR00070005', 'K. lactis', 400, 'GCF_000002515.2_ASM251v1_genomic.fna')
]
REV = str.maketrans('ACGTN', 'TGCAN')


def rev(seq):
    return seq.translate(REV)[::-1]


def sha256(path):
    m = hashlib.sha256()
    with path.open('rb') as f:
        for line in iter(lambda: f.read(1024 * 1024), b''):
            m.update(line)
    return m.hexdigest()


def read_fasta(path):
    op = gzip.open if path.name.endswith('.gz') else open
    genome = {}
    with op(path, 'rt', encoding='ascii') as stream:
        for line in stream:
            if line.startswith('>'):
                name = line[1:].split()[0]
                if name in genome:
                    raise ValueError('Duplicate reference sequence: ' + name)
                genome[name] = []
            elif line.strip():
                genome[name].append(line.strip().upper())
    return {name: ''.join(rows) for name, rows in genome.items()}


def load_rows(root, code, length):
    if (root / 'near_only').exists():
        root = root / 'near_only'
    sub = root / code / ('L%d' % length) / 'seed2026'
    for split in ('train', 'dev', 'test'):
        with (sub / (split + '.csv')).open(encoding='utf-8-sig', newline='') as handle:
            for item in csv.DictReader(handle):
                if len(item['sequence']) != length or item['deori_id'] != code:
                    raise ValueError('Unexpected window or species')
                item['partition'] = split
                yield item


def summary(rows, name, length, reference, tokenize, cutoff):
    genome = read_fasta(reference)
    matches = []
    for r in rows:
        chromosome = r['chrom_resolved'] or r['chrom']
        a, b = int(r['start']), int(r['end'])
        match = (chromosome in genome and a >= 0 and b <= len(genome[chromosome])
                 and b - a == length and genome[chromosome][a:b] == r['sequence'].upper())
        matches.append(int(match))
    seqs = [r['sequence'].upper() for r in rows]
    fwd = tokenize(seqs)
    rc = tokenize([rev(s) for s in seqs])
    if not len(seqs) == len(fwd) == len(rc):
        raise ValueError('Tokenizer row count mismatch')
    high = [max(a, b) for a, b in zip(fwd, rc)]
    return dict(species=name, window_bp=length, reference=reference.name,
                n_windows=len(rows), ref_exact_n=sum(matches),
                ref_mismatch_n=len(rows)-sum(matches),
                fwd_max_tokens=max(fwd), rc_max_tokens=max(rc), token_limit=cutoff,
                fwd_truncated_n=sum(x > cutoff for x in fwd),
                rc_truncated_n=sum(x > cutoff for x in rc),
                either_truncated_n=sum(x > cutoff for x in high),
                either_truncated_pct=round(sum(x > cutoff for x in high) * 100 / len(high), 5),
                sequence_set_sha256=hashlib.sha256('\n'.join(seqs).encode('ascii')).hexdigest(),
                reference_sha256=sha256(reference))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--original', type=Path, required=True)
    ap.add_argument('--genomes', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--max-length', type=int, default=320)
    args = ap.parse_args()
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    # DNABERT-2 has a self-contained fast BPE tokenizer. Use its original
    # tokenizer and postprocessor without requiring any encoder weights.
    from tokenizers import Tokenizer, __version__ as tok_version
    tokenizer_path = args.tokenizer / 'tokenizer.json'
    t = Tokenizer.from_file(str(tokenizer_path))
    t.no_truncation()
    t.no_padding()

    def lengths(seqs):
        return [len(enc.ids) for enc in t.encode_batch(seqs, add_special_tokens=True)]

    output = []
    for code, name, length, filename in SPECIES:
        ref = args.genomes / filename
        if not ref.exists():
            ref = ref.with_name(ref.name + '.gz')
        rows = list(load_rows(args.original, code, length))
        result = summary(rows, name, length, ref, lengths, args.max_length)
        result['tokenizer_sha256'] = sha256(tokenizer_path)
        result['tokenizers_version'] = tok_version
        output.append(result)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(output[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(output)


if __name__ == '__main__':
    main()
