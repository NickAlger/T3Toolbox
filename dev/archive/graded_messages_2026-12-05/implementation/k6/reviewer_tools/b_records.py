"""K6, build reviewer (Claude), 2026-12-04: the comparisons k6_today.py's `compare` does not make.

    python3 b_records.py old BASE_PREFIX NEW_PREFIX     # k6_today records: every row that is NOT a `.new` row
    python3 b_records.py member BASE.npz NEW.npz        # k6_member records: every array

`old`: part A's bar "nothing that ran before changes": every row of today's names (`.old`) and of the functions not
renamed (check_coordinate_scales, the unscale functions, K1's carried rows), its verdict and whole words in the .txt
(RUN with its summary, or RAISE <type> <words>) identical, and every array of the .npz bitwise and dtype-equal
(object arrays, a PackedVectors returned as given, by type and repr). `member`: the members' first three elements
(k6_member.py) bitwise. Prints each difference and a total.
"""
import sys

import numpy as np


def rows(path):
    out = {}
    for line in open(path):
        rid, rest = line.rstrip('\n').split('\t', 1)
        out[rid] = rest
    return out


def same(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype == object:
        return [type(x).__name__ for x in a.ravel()] == [type(x).__name__ for x in b.ravel()]
    return np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc')


def old(pa, pb):
    ra, rb = rows(pa + '.txt'), rows(pb + '.txt')
    keep = [r for r in ra if '.new' not in r]
    n_rows = differ = 0
    for r in keep:
        n_rows += 1
        if rb.get(r) != ra[r]:
            differ += 1
            print('ROW %s\n   was %s\n   now %s' % (r, ra[r][:300], str(rb.get(r))[:300]))
    A, B = np.load(pa + '.npz', allow_pickle=True), np.load(pb + '.npz', allow_pickle=True)
    n_arr = adiff = 0
    for k in A.files:
        if '.new#' in k:
            continue
        n_arr += 1
        if k not in B.files or not same(A[k], B[k]):
            adiff += 1
            print('ARRAY %s differs' % k)
    print('rows (not .new): %d, differ %d; arrays: %d, differ %d' % (n_rows, differ, n_arr, adiff))


def member(pa, pb):
    A, B = np.load(pa), np.load(pb)
    d = [k for k in A.files if k not in B.files or not same(A[k], B[k])]
    for k in d:
        print('DIFFER', k)
    print('member arrays: %d, differ %d, only in NEW %d' % (len(A.files), len(d), len(set(B.files) - set(A.files))))


if __name__ == '__main__':
    {'old': old, 'member': member}[sys.argv[1]](sys.argv[2], sys.argv[3])
