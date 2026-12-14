#!/usr/bin/env python3
"""K3, fifth reviewer: the rows r4_partA.py does not have, from the rulings made after it was written (decisions 107,
110 (b), 111), plus two recorded cases. Read it before relying on it; it prints every row and exits 1 on a failure.

    PYTHONPATH=<tree> python -B r5_partA_extra.py [-v]

H  decision 107, row E5: EVERY held slot of HeldVariables, for each kind (probe, apply, entries), on a ragged point
   (x.data) and a ragged frame (with variations), given as one array: a TypeError (never a KeyError or another type)
   whose count is the length of the variable as the engine itself returns it (an independent count), and whose words
   are by what its tuple runs over: 'one per mode' plus the unpack_vectors clause ONLY for a per-mode object of the
   type of z; 'one per bond (the two ends included)' only for a length d + 1; 'tuples (the blocks ...)' only for the
   pair; 'one per core' otherwise. A slot the engine cannot compute for the call is SKIPPED (listed). One level down:
   g[1], JtJp[0] as one array: 'one per core'.
F  decision 110 (b), row C1 on the frontend ambient transposes: one packed array, None, a generator give a TypeError
   whose words state no count ('a tuple or a list of d arrays, one per mode'), never '0 arrays'.
O  decision 111: one rule for the oracle's own sums on a ragged frame. Each bad batch (an entries index as one array,
   d - 1 and d + 1 members, an uneven member, a bool member; probe input jets as one packed array) is queried for
   'f', 'y_block_sumsq' and 'f_resolution' (where the batch has y): the three must give the same exception type,
   and the first two the same message up to the prefix (the members are read by the batch's reader on the sums
   path, 'LeastSquaresBatch: ', by the engine's on the other, 'sampling_variables: '; prose rev 6 §5.7 (h)). Good
   batches: the sums equal a dense sum written here.
M  recorded, never failing: a member LIST mixing bools and integers on the ragged layer ([True, 0] is read by
   numpy as an integer array), the ragged twin of F1 (decision 106).
"""
import dataclasses
import sys
import traceback

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.frame_variations_format as bvf
import t3toolbox.backend.sampling_variables as sv
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle

VERBOSE = '-v' in sys.argv
SHAPE = (4, 5, 6)
d = len(SHAPE)
np.random.seed(0)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
frame, variations = bvf.t3_orthogonal_representations(x)
rng = np.random.default_rng(1)
IDX = tuple(rng.integers(0, N, 7) for N in SHAPE)
WW = [rng.standard_normal((7, N)) for N in SHAPE]
X = x.to_dense()
fails, oks = [], 0


def check(label, ok, detail=''):
    global oks
    if ok:
        oks += 1
        if VERBOSE:
            print('   ok    %s %s' % (label, detail))
    else:
        fails.append(label)
        print('   FAIL  %s %s' % (label, detail))


def raised(call):
    try:
        call()
    except Exception as e:                       # noqa: BLE001 -- the type is the subject
        return type(e).__name__, str(e)
    return None, None


SECTIONS = 'HFOM'
for a in sys.argv[1:]:
    if a.startswith('--section='):
        SECTIONS = a.split('=')[1]

# ----------------------------------------------------------------------------------------------------------------- H
if 'H' in SECTIONS:
    print('== H: every held slot as one array on a ragged frame (decision 107)')
    PER_MODE = {'Jp', 'r', 'z', 'w_tilde'}         # the per-mode objects of the type of z the ruling names (c is Jp)
    names = [f.name for f in dataclasses.fields(sv.HeldVariables)]
    skipped = []
    for kind, sample, y in (('probe', WW, [np.zeros((7, N)) for N in SHAPE]), ('apply', WW, np.zeros(7)),
                            ('entries', IDX, np.zeros(7))):
        for call, fr, kw in (('point', x.data, {}), ('frame', frame.data, {'variations': variations.data})):
            for name in names:
                try:
                    value, = sv.sampling_variables(kind, fr, sample, (name,), y=y, **kw)
                except Exception:                    # noqa: BLE001 -- not computable for this call: skipped
                    skipped.append((kind, call, name))
                    continue
                if not isinstance(value, (tuple, list)):
                    continue                         # held as one array: E5 does not apply
                tp, msg = raised(lambda: sv.sampling_variables(kind, fr, sample, ('f',), y=y,
                                                               held=sv.HeldVariables(**{name: np.zeros(3)}), **kw))
                label = 'E5 %s %s held %s' % (kind, call, name)
                n = len(value)
                if name in ('g', 'JtJp', 'Kp'):
                    words = 'is a tuple or a list of 2 tuples (the blocks of the Tucker cores, those of the TT cores)'
                elif name in PER_MODE:
                    words = 'is a tuple or a list of %d arrays, one per mode; for one packed array use' % n
                elif n == d + 1:
                    words = 'is a tuple or a list of %d arrays, one per bond (the two ends included); got' % n
                else:
                    words = 'is a tuple or a list of %d arrays, one per core; got' % n
                head = 'sampling_variables: on a ragged frame the held %s ' % name
                ok = tp == 'TypeError' and msg.startswith(head) and words in msg
                ok = ok and (('unpack_vectors' in msg) == (name in PER_MODE)) and msg.endswith('got one array (packed)')
                check(label, ok, '%s: %s' % (tp, msg))
                if name in ('g', 'JtJp') and ok:     # one level down: a block given as one array
                    blocks = (value[0], np.zeros(3))
                    tp, msg = raised(lambda: sv.sampling_variables(kind, fr, sample, ('f',), y=y,
                                                                   held=sv.HeldVariables(**{name: blocks}), **kw))
                    check(label + '[1]', tp == 'TypeError' and ('held %s[1] is a tuple or a list of %d arrays, one '
                                                               'per core; got one array (packed)' % (name, d)) in msg,
                          '%s: %s' % (tp, msg))
    print('   skipped (not computable for the call, by the engine): %d, e.g. %s' % (len(skipped), skipped[:4]))

# ----------------------------------------------------------------------------------------------------------------- F
if 'F' in SECTIONS:
    print('== F: the frontend ambient transposes refuse the form with no count (decision 110 (b))')
    for name in ('probe_ambient_transpose', 'apply_ambient_transpose'):
        method = getattr(t3.TuckerTensorTrain, name)
        for label, ww in (('one packed array', np.ones((3, 7, 6))), ('None', None), ('a generator', (w for w in ()))):
            tp, msg = raised(lambda: method(ww, np.ones(7)))
            ok = (tp == 'TypeError' and msg.startswith('vectors must be a tuple or a list of d arrays, one per mode, ')
                  and '0 arrays' not in msg and 'unpack_vectors' in msg)
            check('C1 %s(%s)' % (name, label), ok, '%s: %s' % (tp, msg))

# ----------------------------------------------------------------------------------------------------------------- O
if 'O' in SECTIONS:
    print("== O: the oracle's own sums read a batch by the engine's rule (decision 111)")
    oracle = LeastSquaresOracle()
    bad = [
        ('entries index as one array', LeastSquaresBatch('entries', (), np.stack(IDX), np.zeros(7))),
        ('entries index d - 1 members', LeastSquaresBatch('entries', (), IDX[:2], np.zeros(7))),
        ('entries index d + 1 members', LeastSquaresBatch('entries', (), IDX + IDX[:1], np.zeros(7))),
        ('entries index a bool member', LeastSquaresBatch('entries', (), (IDX[0], IDX[1] > 2, IDX[2]), np.zeros(7))),
        ('entries index uneven member', LeastSquaresBatch('entries', (), ([[1, 2], [3]], IDX[1], IDX[2]),
                                                          np.zeros(7))),
        ('entries index members of two shapes', LeastSquaresBatch('entries', (), (IDX[0], IDX[1][:1], IDX[2]),
                                                                  np.zeros(7))),
        ('probe jets as one packed array', LeastSquaresBatch('probe', (), np.zeros((3, 7, 6)),
                                                             [np.zeros((7, N)) for N in SHAPE])),
        ('apply jets as one packed array', LeastSquaresBatch('apply', (), np.zeros((3, 7, 6)), np.zeros(7))),
    ]
    for fr_label, fr in (('point', x.data), ('frame', frame.data)):
        for label, batch in bad:
            got = {want: raised(lambda: oracle.query(fr, batch, (want,)))
                   for want in ('f', 'y_block_sumsq', 'f_resolution')}
            tf, ts, tr = (got[w][0] for w in ('f', 'y_block_sumsq', 'f_resolution'))
            strip = lambda m: (m or '').replace('LeastSquaresBatch: ', '').replace('sampling_variables: ', '', 1)
            ok = tf is not None and tf == ts == tr and strip(got['f'][1]) == strip(got['y_block_sumsq'][1])
            check('one rule, %s, %s' % (fr_label, label), ok,
                  ' | '.join('%s -> %s: %s' % (w, t, (m or '')[:110]) for w, (t, m) in got.items()))
    # good batches: y_block_sumsq is sum(y**2) (no weights), written here
    for label, batch, y in (('entries, tuple index', LeastSquaresBatch('entries', (), IDX, X[IDX]), X[IDX]),
                            ('entries, list members', LeastSquaresBatch('entries', (), [m.tolist() for m in IDX],
                                                                        X[IDX]), X[IDX])):
        tp, msg = raised(lambda: oracle.query(frame.data, batch, ('y_block_sumsq',)))
        if tp is not None:
            check('sums of a good batch: %s' % label, False, '%s: %s' % (tp, msg))
            continue
        (out,), _ = oracle.query(frame.data, batch, ('y_block_sumsq',))
        check('sums of a good batch: %s' % label, bool(np.isclose(float(np.sum(out)), float(np.sum(y ** 2)))),
              '%s vs %s' % (np.sum(out), np.sum(y ** 2)))

# ----------------------------------------------------------------------------------------------------------------- M
if 'M' in SECTIONS:
    print('== M: recorded, never failing: a member list mixing bools and integers (the ragged twin of F1)')
    for label, call in (('x.entries(([True, 0], [0, 1], [1, 2]))', lambda: x.entries(([True, 0], [0, 1], [1, 2]))),
                        ('x.entries(([np.True_, 0], [0, 1], [1, 2]))',
                         lambda: x.entries(([np.True_, 0], [0, 1], [1, 2])))):
        try:
            out = x.entries(([True, 0], [0, 1], [1, 2])) if 'np.True_' not in label else call()
            print('   %-48s ACCEPT %s (X[1,0,1], X[0,1,2] = %s)' % (label, np.round(np.asarray(out), 6),
                                                                    np.round([X[1, 0, 1], X[0, 1, 2]], 6)))
        except Exception as e:                       # noqa: BLE001
            print('   %-48s %s: %s' % (label, type(e).__name__, str(e)[:100]))

print('checks: %d ok, %d failed' % (oks, len(fails)))
print('RESULT: %s' % ('PASS' if not fails else 'FAIL'))
sys.exit(1 if fails else 0)
