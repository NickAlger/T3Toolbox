#!/usr/bin/env python3
"""K3 part A: the entries paths at an index given as one array (the tree before K3) and as tuple(array) (a part-A
tree), recorded and compared bitwise. A first version of the note's battery (§7.3), for the design; the build
extends it (jax, the fits).

    PYTHONPATH=TREE python -B partA_battery.py --form {array,tuple} OUT.npz
    python partA_battery.py --compare A.npz B.npz
"""
import sys

import numpy as np

if sys.argv[1] == '--compare':
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    keys = sorted(set(a) | set(b))
    diff = [k for k in keys if k not in a or k not in b or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
    print('%d records, %d differ' % (len(keys), len(diff)))
    for k in diff[:20]:
        print('  DIFFERS', k)
    sys.exit(1 if diff else 0)

import t3toolbox as t3
from t3toolbox.backend import entries, jets, sampling_variables as sv
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.t3_constructors import t3_corewise_randn

form, out = sys.argv[2], sys.argv[3]
rec = {}


def put(name, value):
    if isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            put('%s.%d' % (name, i), v)
    else:
        rec[name] = np.asarray(value)


shape = (4, 5, 6)
for C in ((), (2,)):
    np.random.seed(1)
    x = t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
    frame, var = t3_orthogonal_representations(x)
    for W in ((), (5,), (2, 3)):
        rows = np.stack([np.random.randint(-n, n, size=W) for n in shape])             # (d,)+W, negatives too
        index = rows if form == 'array' else tuple(rows)
        c = np.random.randn(*(W + C))
        tag = 'C%s_W%s' % (C, W)
        put(tag + '/t3_entries', entries.t3_entries(x, index))
        put(tag + '/tv_entries', entries.tv_entries(frame, var, index))
        for s in (True, False):
            put(tag + '/tv_entries_transpose_%s' % s, entries.tv_entries_transpose(frame, index, c, sum_over_samples=s))
            put(tag + '/corewise_transpose_%s' % s, entries.t3_entries_corewise_transpose(x, index, c, sum_over_samples=s))
            put(tag + '/corewise_hessian_%s' % s, entries.t3_entries_corewise_hessian(x, index, c, x, sum_over_samples=s))
        put(tag + '/corewise_tangent', entries.t3_entries_corewise_tangent(x, index, x))
        put(tag + '/sv_w_z_xi', sv.sampling_variables('entries', frame, index, ('w', 'z', 'xi')))
        put(tag + '/index_to_one_hot', jets.index_to_one_hot(index, shape))
        if C == ():
            T = t3.TuckerTensorTrain(*x).to_dense()
            put(tag + '/dense_entries', entries.dense_entries(T, index))
            for s in (True, False):
                put(tag + '/ambient_%s' % s, entries.t3_entries_ambient_transpose(index, shape, c, sum_over_samples=s))
np.savez(out, **rec)
print('%d records written to %s' % (len(rec), out))
