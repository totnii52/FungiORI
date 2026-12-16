"""Exact equal-length, both-strand, normalized global edit similarity.
Myers' bit-vector edit distance with explicit carry propagation over 64-bit words.
Reference: Myers G (1999), J ACM 46:395–415, doi:10.1145/316542.316550.
All windows are unambiguous and of the same length within each study species.
"""
import numpy as np
from numba import njit, prange
from verify_inputs import rev


def encode(seqs):
    n, size = len(seqs), len(seqs[0])
    if not all(len(x) == size and set(x) <= set('ACGT') for x in seqs):
        raise ValueError('Expected same-length ACGT windows')
    conversion = bytes.maketrans(b'ACGT', bytes([0, 1, 2, 3]))
    s = np.frombuffer(''.join(seqs).encode('ascii').translate(conversion),
                      dtype=np.uint8).reshape(n, size)
    masks = np.zeros((n, 4, 64*((size+63)//64)), dtype=np.uint8)
    for j in range(4):
        masks[:, j, :size] = s == j
    return s, np.packbits(masks, axis=-1, bitorder='little').view('<u8')


@njit
def distance(eq_by_base, text, plus, minus):
    one = np.uint64(1)
    zero = np.uint64(0)
    high = one << np.uint64((len(text)-1) % 64)
    plus[:] = ~zero
    minus[:] = zero
    score = len(text)
    for letter in text:
        add, pos, neg = zero, one, zero
        for k in range(len(plus)):
            v, m = plus[k], minus[k]
            eq = eq_by_base[letter, k]
            xv = eq | m
            partial = (eq & v) + v
            new = partial + add
            add = one if partial < v or new < partial else zero
            xh = (new ^ v) | eq
            ph, mh = m | ~(xh | v), v & xh
            if k == len(plus)-1:
                if ph & high:
                    score += 1
                if mh & high:
                    score -= 1
            p, q = (ph << one) | pos, (mh << one) | neg
            pos, neg = ph >> np.uint64(63), mh >> np.uint64(63)
            plus[k], minus[k] = q | ~(xv | p), p & xv
    return score


@njit(parallel=True)
def pair_distances(mask, fwd, backward, ii, jj):
    result = np.zeros(len(ii), dtype=np.int32)
    for i in prange(len(ii)):
        plus = np.empty(mask.shape[2], dtype=np.uint64)
        minus = np.empty(mask.shape[2], dtype=np.uint64)
        eq = mask[ii[i]]
        a = distance(eq, fwd[jj[i]], plus, minus)
        b = distance(eq, backward[jj[i]], plus, minus)
        result[i] = min(a, b)
    return result


def distances(sequences, indices):
    fwd, mask = encode(sequences)
    backward, _ = encode([rev(s) for s in sequences])
    return pair_distances(mask, fwd, backward, *indices)


def slow_distance(x, y):
    old = list(range(len(y)+1))
    for i, a in enumerate(x, 1):
        new = [i]
        for j, b in enumerate(y, 1):
            new.append(min(old[j]+1, new[-1]+1, old[j-1]+(a != b)))
        old = new
    return old[-1]


def selftest():
    rng = np.random.default_rng(123)
    for n in (1, 16, 63, 64, 65, 127, 128, 129, 200, 400, 800, 1000):
        x, y = [''.join(rng.choice(list('ACGT'), n)) for _ in range(2)]
        seqs = [x, y, rev(x), x[1:]+x[:1], 'A'*n, 'C'*n]
        pairs = np.array([(0, 0), (0, 1), (0, 2), (0, 3), (4, 5)]).T
        got = distances(seqs, pairs)
        expected = [0, min(slow_distance(x, y), slow_distance(x, rev(y))), 0,
                    slow_distance(x, seqs[3]), n]
        if list(got) != expected:
            raise AssertionError((n, list(got), expected))


if __name__ == '__main__':
    selftest()
    print('Distance checks passed.')
