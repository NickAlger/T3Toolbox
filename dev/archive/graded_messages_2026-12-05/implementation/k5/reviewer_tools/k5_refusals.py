# K5 reviewer (Claude), 2026-12-03: the refusals K5 owes, as I expect them, written before the design note.
#
#   PYTHONPATH=<tree> python -B k5_refusals.py [-v]
#
# Each row: a call, the exception type I expect (the layer's rule, decision 85(c): a wrong container a TypeError; a
# wrong count, shape, size or dtype a ValueError; a removed name an AttributeError), and the words the message must
# contain to name its fix (regexes; the design note's exact wording will replace these, rows added where it refuses
# more).  On today's tree most rows FAIL: that is the list of what K5 must add.  ACCEPT rows must run (and give the
# packed call's numbers: the check is that they run).
import re
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import k5_common as kc

import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.ut3_sampling as ut3s
import t3toolbox.backend.utv_sampling as utvs
import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.ut3_operations as uo
import t3toolbox.backend.uniform_fitting as uf
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle

cs = kc.build(0)
O = kc.ORDER
fr_r, fr_u = cs['frame'], cs['uframe']
x_r, x_u = cs['x'].data, cs['ux'].data
w_r, w_u = cs['w']
i_r, i_u = cs['index']
y_r, y_u = cs['y_probe']
f_r, f_u = cs['fw_probe']
c_r, c_u = cs['c_probe']
V, H = cs['V'], cs['H']
DD, LD = cs['D_dot'], cs['L_dot']
BD, GD = cs['B_dot'], cs['G_dot']


class FakePackedVectors:                                   # the frontend class, recognised by its name in the backend
    def __init__(self, a):
        self.array = a
        self.mode_sizes = kc.SHAPE
FakePackedVectors.__name__ = 'PackedVectors'
pv = FakePackedVectors(w_u)

held_mu_r = sv.sampling_variables('probe', fr_r, w_r, ('mu',), order=O)[0]
g_r = sv.sampling_variables('probe', fr_r, w_r, ('g',), order=O, y=y_r)[0]
E = sv.sampling_variables
PACK = r'pack_vectors'
ROWS = [
    # --- the engine, uniform frame: a ragged per-mode argument
    ('E1  probe sample tuple', lambda: E('probe', fr_u, tuple(w_r), ('z',), order=O), TypeError, [PACK]),
    ('E2  apply sample list', lambda: E('apply', fr_u, list(w_r), ('z',), order=O), TypeError, [PACK]),
    ('E3  entries index tuple', lambda: E('entries', fr_u, i_r, ('z',)), TypeError, [r'pack_index']),
    ('E4  entries index list of lists', lambda: E('entries', fr_u, [list(m) for m in i_r], ('z',)), TypeError,
     [r'pack_index']),
    ('E5  entries index (True, 0, 1)-like sequence', lambda: E('entries', fr_u, (np.array([True, False, True]),
                                                                              i_r[1], i_r[2]), ('z',)), TypeError,
     [r'pack_index']),
    ('E6  probe y tuple', lambda: E('probe', fr_u, w_u, ('f',), order=O, y=tuple(y_r)), TypeError, [PACK]),
    ('E7  probe full weight list', lambda: E('probe', fr_u, w_u, ('f',), order=O, y=y_u, full_weight=list(f_r)),
     TypeError, [PACK]),
    ('E8  held z (probe) tuple', lambda: E('probe', fr_u, w_u, ('r',), order=O, y=y_u,
                                           held=sv.HeldVariables(z=tuple(y_r))), TypeError, [PACK]),
    ('E9  held Jp (probe) tuple, the transposes route', lambda: E('probe', fr_u, w_u, ('JtJp',), order=O,
                                                                  held=sv.HeldVariables(Jp=tuple(c_r))),
     TypeError, [PACK]),
    ('E10 held mu (a bond variable) tuple', lambda: E('probe', fr_u, w_u, ('z',), order=O,
                                                      held=sv.HeldVariables(mu=held_mu_r)), TypeError, [r'array']),
    ('E11 held g, a pair of tuples', lambda: E('probe', fr_u, w_u, ('f',), order=O, y=y_u,
                                               held=sv.HeldVariables(g=g_r)), TypeError, [r'array|supercore']),
    ('E12 variations as tuples of d cores', lambda: E('probe', fr_u, w_u, ('Jp',), order=O,
                                                      variations=(tuple(V[0]), tuple(H[0]))), TypeError,
     [r'supercore|one array']),
    ('E13 core_directions as tuples of d cores', lambda: E('probe', fr_u, w_u, ('Kp',), order=O, y=y_u,
                                                           core_directions=(tuple(DD[0]), tuple(LD[0]))), TypeError,
     [r'supercore|one array']),
    ('E14 Vc as a tuple of d arrays', lambda: E('probe', fr_u, w_u, ('z',), order=O, Vc=tuple(cs['Vc'][0])),
     TypeError, [r'supercore|one array']),
    ('E15 variations: a tuple of d PADDED cores (numpy reads it as the supercore today)',
     lambda: E('probe', fr_u, w_u, ('Jp',), order=O, variations=(tuple(V[1]), tuple(H[1]))), TypeError,
     [r'supercore|one array']),
    ('E16 a PackedVectors as the sample', lambda: E('probe', fr_u, pv, ('z',), order=O), TypeError, [r'\.array']),
    ('E17 sample: list of d PADDED-width arrays (accepted and masked today)',
     lambda: E('probe', fr_u, list(w_u), ('z',), order=O), TypeError, [PACK]),
    # --- the engine, uniform: structural refusals that stay
    ('E20 packed sample of another N', lambda: E('probe', fr_u, w_u[..., :6], ('z',), order=O), ValueError, [r'N']),
    ('E21 packed sample of another d', lambda: E('probe', fr_u, w_u[:2], ('z',), order=O), ValueError, [r'd']),
    ('E22 bool index array', lambda: E('entries', fr_u, i_u.astype(bool), ('z',)), ValueError, [r'integer']),
    ('E23 apply y a tuple', lambda: E('apply', fr_u, w_u, ('f',), order=O, y=(cs['y_apply'],)), TypeError, [r'one array']),
    # --- the twins: the layer fixed (each names its ragged twin)
] + [
    ('T-%s on a ragged object' % name, (lambda name=name, args=args: getattr(ut3s, name)(*args)), TypeError,
     [re.escape(twin)])
    for name, args, twin in [
        ('ut3_probe', (x_r, w_r, O), 't3_probe'), ('ut3_apply', (x_r, w_r, O), 't3_apply'),
        ('ut3_entries', (x_r, i_r), 't3_entries'),
        ('ut3_probe_corewise_tangent', (x_r, w_r, (BD[0], GD[0]), O), 't3_probe_corewise_tangent'),
        ('ut3_apply_corewise_tangent', (x_r, w_r, (BD[0], GD[0]), O), 't3_apply_corewise_tangent'),
        ('ut3_entries_corewise_tangent', (x_r, i_r, (BD[0], GD[0])), 't3_entries_corewise_tangent'),
        ('ut3_probe_corewise_transpose', (x_r, w_r, c_r, O), 't3_probe_corewise_transpose'),
        ('ut3_apply_corewise_transpose', (x_r, w_r, cs['y_apply'], O), 't3_apply_corewise_transpose'),
        ('ut3_entries_corewise_transpose', (x_r, i_r, cs['y_entries']), 't3_entries_corewise_transpose'),
        ('ut3_probe_corewise_hessian', (x_r, w_r, c_r, (BD[0], GD[0]), O), 't3_probe_corewise_hessian'),
        ('ut3_apply_corewise_hessian', (x_r, w_r, cs['y_apply'], (BD[0], GD[0]), O), 't3_apply_corewise_hessian'),
        ('ut3_entries_corewise_hessian', (x_r, i_r, cs['y_entries'], (BD[0], GD[0])), 't3_entries_corewise_hessian'),
    ]
] + [
    ('T-%s on a ragged frame' % name, (lambda name=name, args=args: getattr(utvs, name)(*args)), TypeError,
     [re.escape(twin)])
    for name, args, twin in [
        ('utv_probe', (fr_r, (V[0], H[0]), w_r, O), 'tv_probe'), ('utv_apply', (fr_r, (V[0], H[0]), w_r, O), 'tv_apply'),
        ('utv_entries', (fr_r, (V[0], H[0]), i_r), 'tv_entries'),
        ('utv_probe_transpose', (fr_r, w_r, c_r, O), 'tv_probe_transpose'),
        ('utv_apply_transpose', (fr_r, w_r, cs['y_apply'], O), 'tv_apply_transpose'),
        ('utv_entries_transpose', (fr_r, i_r, cs['y_entries']), 'tv_entries_transpose'),
    ]
] + [
    # --- the twins: a ragged per-mode argument on a uniform object
    ('U1  ut3_probe ww ragged (mirrored today)', lambda: ut3s.ut3_probe(x_u, w_r, O), TypeError, [PACK]),
    ('U2  ut3_probe_corewise_tangent ww ragged', lambda: ut3s.ut3_probe_corewise_tangent(x_u, w_r, (BD[1], GD[1]), O),
     TypeError, [PACK]),
    ('U3  ut3_probe_corewise_transpose c ragged', lambda: ut3s.ut3_probe_corewise_transpose(x_u, w_u, c_r, O),
     TypeError, [PACK]),
    ('U4  ut3_probe_corewise_hessian c ragged', lambda: ut3s.ut3_probe_corewise_hessian(x_u, w_u, c_r, (BD[1], GD[1]), O),
     TypeError, [PACK]),
    ('U5  utv_probe ww ragged', lambda: utvs.utv_probe(fr_u, (V[1], H[1]), w_r, O), TypeError, [PACK]),
    ('U6  utv_probe_transpose c ragged', lambda: utvs.utv_probe_transpose(fr_u, w_u, c_r, O), TypeError, [PACK]),
    ('U7  ut3_entries index tuple', lambda: ut3s.ut3_entries(x_u, i_r), TypeError, [r'pack_index']),
    ('U8  ut3_apply ww ragged', lambda: ut3s.ut3_apply(x_u, w_r, O), TypeError, [PACK]),
    ('U9  ut3_unscale_coordinates scales ragged', lambda: prep.ut3_unscale_coordinates(x_u, cs['scales'][0]),
     TypeError, [PACK]),
    ('U10 ut3_unscale_coordinates on a ragged point', lambda: prep.ut3_unscale_coordinates(x_r, cs['scales'][1]),
     TypeError, [r't3_unscale_coordinates']),
    # --- the oracle on a uniform frame, a ragged batch
    ('Q1  query f, ragged probe batch', lambda: LeastSquaresOracle().query(
        fr_u, LeastSquaresBatch('probe', O, w_r, y_r), ('f',)), TypeError, [r'pack_batch|pack_vectors']),
    ('Q2  query y_block_sumsq alone, ragged probe y (no engine call)', lambda: LeastSquaresOracle().query(
        fr_u, LeastSquaresBatch('probe', O, w_u, y_r), ('y_block_sumsq',)), TypeError, [r'pack_batch|pack_vectors']),
    ('Q3  query f, ragged entries index', lambda: LeastSquaresOracle().query(
        fr_u, LeastSquaresBatch('entries', (), i_r, cs['y_entries']), ('f',)), TypeError, [r'pack_batch|pack_index']),
    # --- removed names (AttributeError on access)
    ('D1  ut3_operations.is_packed', lambda: uo.is_packed, AttributeError, []),
    ('D2  ut3_operations.pack_if_ragged', lambda: uo.pack_if_ragged, AttributeError, []),
    ('D3  ut3_operations.pack_vectors (re-export)', lambda: uo.pack_vectors, AttributeError, []),
    ('D4  ut3_operations.unpack_vectors (re-export)', lambda: uo.unpack_vectors, AttributeError, []),
    ('D5  uniform_fitting.pack_sample', lambda: uf.pack_sample, AttributeError, []),
    # --- K4's leftover: pack_batch on a probe batch with no sample, N=None
    ('P1  pack_batch probe y only, N=None', lambda: uf.pack_batch(LeastSquaresBatch('probe', (), None, [a[0] for a in y_r])),
     'ACCEPT-or-ValueError', []),
]

ACCEPT = [
    ('A1  engine packed sample', lambda: E('probe', fr_u, w_u, ('z',), order=O)),
    ('A2  engine packed index', lambda: E('entries', fr_u, i_u, ('z',))),
    ('A3  engine held g as the pair of supercores', lambda: E('probe', fr_u, w_u, ('f',), order=O, y=y_u,
        held=sv.HeldVariables(g=E('probe', fr_u, w_u, ('g',), order=O, y=y_u)[0]))),
    ('A4  ut3_probe_corewise_transpose packed', lambda: ut3s.ut3_probe_corewise_transpose(x_u, w_u, c_u, O)),
    ('A5  ut3_unscale_coordinates packed', lambda: prep.ut3_unscale_coordinates(x_u, cs['scales'][1])),
    ('A6  query packed batch', lambda: LeastSquaresOracle().query(fr_u, LeastSquaresBatch('probe', O, w_u, y_u),
                                                                  ('f', 'g', 'y_block_sumsq'))),
    ('A7  pack_batch ragged batch', lambda: uf.pack_batch(LeastSquaresBatch('probe', O, w_r, y_r), kc.NPAD)),
]


def main(verbose):
    n_pass = n_fail = 0
    for label, fn, exc, words in ROWS:
        try:
            fn()
            got, msg = None, ''
        except Exception as e:                                   # noqa
            got, msg = type(e), str(e)
        if exc == 'ACCEPT-or-ValueError':
            ok = got in (None, ValueError)
        else:
            ok = got is exc and all(re.search(w, msg) for w in words)
        n_pass += ok
        n_fail += not ok
        if verbose or not ok:
            print('%s %-62s expected %s, got %s%s' % ('PASS' if ok else 'FAIL', label,
                                                      getattr(exc, '__name__', exc),
                                                      'nothing (ran)' if got is None else got.__name__,
                                                      '' if not msg else ': ' + msg[:150]))
    for label, fn in ACCEPT:
        try:
            fn()
            ok = True
            msg = ''
        except Exception as e:                                   # noqa
            ok, msg = False, '%s: %s' % (type(e).__name__, str(e)[:150])
        n_pass += ok
        n_fail += not ok
        if verbose or not ok:
            print('%s %-62s %s' % ('PASS' if ok else 'FAIL', label, msg))
    print('%d PASS, %d FAIL of %d rows' % (n_pass, n_fail, len(ROWS) + len(ACCEPT)))


if __name__ == '__main__':
    import warnings
    warnings.simplefilter('ignore')
    main('-v' in sys.argv)
