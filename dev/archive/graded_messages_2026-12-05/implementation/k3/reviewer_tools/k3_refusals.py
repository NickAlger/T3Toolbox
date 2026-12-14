#!/usr/bin/env python3
"""K3 reviewer: every refusal K3 owes, with its exception type, and every acceptance it owes, with its value against
the dense truth. Written from the plan (§1.1, §1.5, §3.2, §3.3, §4.2, §7 K3) and the notes (§4), before the design.

    PYTHONPATH=<tree> python -B k3_refusals.py [--mode today|k3] [--jax] [--only SUBSTR] [-v]

--mode today  prints what today's tree does for each row, and classes it: OWED (today already gives what K3 owes),
              CHANGE (K3 must change it: the row is part of K3's work), or for an acceptance row its value check.
--mode k3     the check of the build: exit 1 on any row whose outcome is not the owed one.
--jax         adds the jax rows (eager and under jit).

The rule of exception types (K_ARC_DECISIONS 85c): a wrong container is a TypeError; a wrong count, shape, size or
dtype a ValueError. An index out of range on numpy is numpy's IndexError (values are not checked by the checkers).
A row's `fix` is a word the message must contain (the plan: a refusal names what converts it).
Rows marked OPEN are questions for the design (the owed outcome is my view, not the plan's); they never fail.
"""
import argparse
import math
import sys
import types

import numpy as np

import t3toolbox as t3
import t3toolbox.manifold as t3m
import t3toolbox.frame_variations_format as bvf
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.backend.entries as bentries
import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.apply as bapply
import t3toolbox.backend.jets as jets
import t3toolbox.backend.fitting as bfit
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.sampling_definitions as sdef
import t3toolbox.backend.uniform_fitting as ufit

ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='today', choices=('today', 'k3'))
ap.add_argument('--jax', action='store_true')
ap.add_argument('--only', default='')
ap.add_argument('-v', action='store_true')
args = ap.parse_args()

np.random.seed(0)
SHAPE = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
T = x.to_dense()
frame, variations = bvf.t3_orthogonal_representations(x)
v = t3m.T3Tangent(frame, variations)
Tv = v.to_dense()
ux = t3.UniformTuckerTensorTrain.from_t3(x)
uframe, uvariations = ubv.ut3_orthogonal_representations(ux)
W = (7,)
ww = [np.random.randn(*W, N) for N in SHAPE]
packed_ww = np.stack([np.pad(w, ((0, 0), (0, max(SHAPE) - w.shape[-1]))) for w in ww])
IDX = tuple(np.random.randint(0, N, size=W) for N in SHAPE)          # the ragged index, W = (7,)
IDX_ARRAY = np.stack(IDX)                                            # the 2026.5.0 form, (d,)+W
c_W = np.random.randn(*W)
y_probe = [np.random.randn(*W, N) for N in SHAPE]


class PackedStandIn:
    '''What K4's PackedVectors will be (an array and its mode sizes); K3's ragged layer must refuse it.'''
    def __init__(self, array, mode_sizes):
        self.array, self.mode_sizes = array, mode_sizes


def outcome(fn):
    try:
        value = fn()
        return 'ACCEPT', value
    except Exception as e:                                  # noqa: BLE001 -- the type is the outcome
        return type(e).__name__, str(e)


rows = []         # (name, fn, owed_type, fix_word or None, open_flag)


def refuse(name, fn, owed, fix=None, open_=False):
    rows.append(('refuse', name, fn, owed, fix, open_, None))


def accept(name, fn, truth, open_=False):
    rows.append(('accept', name, fn, 'ACCEPT', None, open_, truth))


def gone(name, module, attr):
    rows.append(('gone', name, lambda: getattr(module, attr), 'AttributeError', None, False, None))


def _c_for(i):
    '''c of the index's W (an empty index: a number, so the call itself refuses the index).'''
    try:
        return np.ones(np.shape(np.asarray(i[0])))
    except Exception:                                       # noqa: BLE001
        return np.ones(())


# ------------------------------------------------------------------- the entries index at the ragged frontend
FRONT = [
    ('x.entries', lambda i: x.entries(i), lambda i: T[tuple(np.asarray(m) for m in i)]),
    ('x.entries_corewise_tangent', lambda i: x.entries_corewise_tangent(i, x.data), None),
    ('x.entries_corewise_transpose', lambda i: x.entries_corewise_transpose(i, _c_for(i)),
     None),
    ('x.entries_corewise_hessian', lambda i: x.entries_corewise_hessian(i, _c_for(i),
                                                                       x.data), None),
    ('TuckerTensorTrain.entries_ambient_transpose',
     lambda i: t3.TuckerTensorTrain.entries_ambient_transpose(i, SHAPE, _c_for(i)), None),
    ('v.entries', lambda i: v.entries(i), lambda i: Tv[tuple(np.asarray(m) for m in i)]),
    ('T3Tangent.entries_transpose', lambda i: t3m.T3Tangent.entries_transpose(frame, i,
                                                                               _c_for(i)),
     None),
]
for name, call, truth in FRONT:
    refuse('%s(one array (d,)+W)' % name, lambda c=call: c(IDX_ARRAY), 'TypeError', 'tuple(index)')
    refuse('%s(a (d,) array, one point)' % name, lambda c=call: c(np.array([1, 2, 3])), 'TypeError', 'tuple(index)')
    refuse('%s(a PackedVectors stand-in)' % name, lambda c=call: c(PackedStandIn(IDX_ARRAY, SHAPE)), 'TypeError')
    refuse('%s(a generator)' % name, lambda c=call: c(m for m in IDX), 'TypeError')
    refuse('%s(None)' % name, lambda c=call: c(None), 'TypeError')
    refuse('%s(d-1 members)' % name, lambda c=call: c(IDX[:2]), 'ValueError')
    refuse('%s(d+1 members)' % name, lambda c=call: c(IDX + (IDX[0],)), 'ValueError')
    refuse('%s(no member)' % name, lambda c=call: c(()), 'ValueError')
    refuse('%s(int beside arrays: numpy broadcasts)' % name, lambda c=call: c((1, IDX[1], IDX[2])), 'ValueError')
    refuse('%s(W (7,) beside (1,): numpy broadcasts)' % name,
           lambda c=call: c((IDX[0], IDX[1][:1], IDX[2])), 'ValueError')
    refuse('%s(float member)' % name, lambda c=call: c((IDX[0].astype(float), IDX[1], IDX[2])), 'ValueError')
    refuse('%s(Python bools (True, 0, 1))' % name, lambda c=call: c((True, 0, 1)), 'ValueError')
    refuse('%s(bool array members)' % name,
           lambda c=call: c(tuple(np.ones(W, dtype=bool) for _ in SHAPE)), 'ValueError')
    refuse('%s(uneven nested list member)' % name, lambda c=call: c(([1, 2], [3], [4, 5])), 'ValueError')
    refuse('%s(a slice member)' % name, lambda c=call: c((slice(None), 1, 2)), 'ValueError', open_=True)
    refuse('%s(out of range, numpy)' % name, lambda c=call: c((4, 0, 0)), 'IndexError')
    if truth is not None:
        accept('%s(tuple of arrays)' % name, lambda c=call: c(IDX), truth(IDX))
        accept('%s(list of arrays)' % name, lambda c=call: c(list(IDX)), truth(IDX))
        accept('%s((1, 2, 3))' % name, lambda c=call: c((1, 2, 3)), truth((1, 2, 3)))
        accept('%s([1, 2, 3])' % name, lambda c=call: c([1, 2, 3]), truth((1, 2, 3)))
        accept('%s(numpy int scalars)' % name, lambda c=call: c(tuple(np.int64(k) for k in (1, 2, 3))),
               truth((1, 2, 3)))
        accept('%s(0-d arrays)' % name, lambda c=call: c(tuple(np.array(k) for k in (1, 2, 3))), truth((1, 2, 3)))
        accept('%s(nested lists, W=(2,))' % name, lambda c=call: c([[1, 2], [0, 4], [5, 5]]),
               truth(([1, 2], [0, 4], [5, 5])))
        accept('%s(negative, wraps)' % name, lambda c=call: c((-1, -5, 0)), truth((-1, -5, 0)))
        accept('%s(np.nonzero)' % name, lambda c=call: c(np.nonzero(np.abs(T) > 1.5)),
               truth(np.nonzero(np.abs(T) > 1.5)))
        accept('%s(np.unravel_index)' % name, lambda c=call: c(np.unravel_index([0, 7, 119], SHAPE)),
               truth(np.unravel_index([0, 7, 119], SHAPE)))
        accept('%s(uint8 members)' % name, lambda c=call: c(tuple(m.astype(np.uint8) for m in IDX)), truth(IDX))
        accept('%s(W=(0,))' % name, lambda c=call: c(tuple(np.zeros((0,), int) for _ in SHAPE)),
               truth(tuple(np.zeros((0,), int) for _ in SHAPE)))
        accept('%s(W=(2, 3))' % name, lambda c=call: c(tuple(np.random.randint(0, N, (2, 3)) for N in SHAPE)),
               None)
    else:
        accept('%s(tuple of arrays)' % name, lambda c=call: c(IDX), None)
        accept('%s((1, 2, 3))' % name, lambda c=call: c((1, 2, 3)), None)

# ------------------------------------------------------------------- probe/apply samples at the ragged frontend
for name, call in [('x.probe', lambda s: x.probe(s)), ('x.apply', lambda s: x.apply(s)),
                   ('v.probe', lambda s: v.probe(s)), ('v.apply', lambda s: v.apply(s)),
                   ('x.probe_corewise_transpose', lambda s: x.probe_corewise_transpose(s, y_probe)),
                   ('TuckerTensorTrain.probe_ambient_transpose',
                    lambda s: t3.TuckerTensorTrain.probe_ambient_transpose(s, y_probe)),
                   ('TuckerTensorTrain.apply_ambient_transpose',
                    lambda s: t3.TuckerTensorTrain.apply_ambient_transpose(s, c_W))]:
    refuse('%s(packed sample)' % name, lambda c=call: c(packed_ww), 'TypeError', 'unpack_vectors')
    refuse('%s(PackedVectors stand-in)' % name, lambda c=call: c(PackedStandIn(packed_ww, SHAPE)), 'TypeError')
    refuse('%s(a generator)' % name, lambda c=call: c(w for w in ww), 'TypeError')
    refuse('%s(list members)' % name, lambda c=call: c([w.tolist() for w in ww]), 'TypeError')
    if 'ambient' not in name:                                   # no object: d is read off the vectors
        refuse('%s(d-1 vectors)' % name, lambda c=call: c(ww[:2]), 'ValueError')
    accept('%s(list of arrays)' % name, lambda c=call: c(ww), None)
packed_y = np.stack([np.pad(a, ((0, 0), (0, max(SHAPE) - a.shape[-1]))) for a in y_probe])
refuse('x.probe_corewise_transpose(ww, packed c)', lambda: x.probe_corewise_transpose(ww, packed_y), 'TypeError',
       'unpack_vectors')
refuse('v.probe_transpose-like: T3Tangent.probe_transpose(frame, ww, packed c)',
       lambda: t3m.T3Tangent.probe_transpose(frame, ww, packed_y), 'TypeError', 'unpack_vectors')
refuse('sdef.z(probe) (the dense reference)(packed sample)', lambda: sdef.z('probe', frame.data, packed_ww), 'TypeError',
       'unpack_vectors')
refuse('LeastSquaresBatch(probe, ragged sample, packed y).check',
       lambda: bfit.LeastSquaresBatch('probe', (), ww, packed_y).check(SHAPE), 'TypeError', 'unpack_vectors')

# ------------------------------------------------------------------- the backend ragged functions
B_ENTRIES = [
    ('entries.t3_entries', lambda i: bentries.t3_entries(x.data, i)),
    ('entries.tv_entries', lambda i: bentries.tv_entries(frame.data, variations.data, i)),
    ('entries.tv_entries_transpose', lambda i: bentries.tv_entries_transpose(frame.data, i, c_W)),
    ('entries.t3_entries_corewise_transpose', lambda i: bentries.t3_entries_corewise_transpose(x.data, i, c_W)),
    ('entries.t3_entries_corewise_tangent', lambda i: bentries.t3_entries_corewise_tangent(x.data, i, x.data)),
    ('entries.t3_entries_ambient_transpose', lambda i: bentries.t3_entries_ambient_transpose(i, SHAPE, c_W)),
    ('jets.index_to_one_hot', lambda i: jets.index_to_one_hot(i, SHAPE)),
    ('sampling_variables(entries, ragged)', lambda i: sv.sampling_variables('entries', x.data, i, ('z',))),
    ('sdef.z(entries) (the dense reference)', lambda i: sdef.z('entries', frame.data, i)),
]
for name, call in B_ENTRIES:
    refuse('%s(one array (d,)+W)' % name, lambda c=call: c(IDX_ARRAY), 'TypeError', 'tuple(index)')
    refuse('%s(W (7,) beside (1,))' % name, lambda c=call: c((IDX[0], IDX[1][:1], IDX[2])), 'ValueError')
    refuse('%s(Python bools)' % name, lambda c=call: c((True, 0, 1)), 'ValueError')
    refuse('%s(bool array members)' % name, lambda c=call: c(tuple(np.ones(W, dtype=bool) for _ in SHAPE)),
           'ValueError')
    refuse('%s(float members)' % name, lambda c=call: c(tuple(m.astype(float) for m in IDX)), 'ValueError')
    accept('%s(tuple of arrays)' % name, lambda c=call: c(IDX), None)
    accept('%s(list with ints and lists)' % name, lambda c=call: c([[1] * 7, list(range(5)) + [0, 1], IDX[2]]),
           None)
refuse('entries.dense_entries(T, one array)', lambda: bentries.dense_entries(T, IDX_ARRAY), 'TypeError',
       'tuple(index)', open_=True)
accept('entries.dense_entries(T, tuple)', lambda: bentries.dense_entries(T, IDX), T[IDX], open_=True)

UNIFORM = [   # a ragged function given a uniform object: refused, naming its twin (plan §1.5)
    ('probing.t3_probe', lambda: bprobing.t3_probe(ux.data, ww), 'ut3_probe'),
    ('apply.t3_apply', lambda: bapply.t3_apply(ux.data, ww), 'ut3_apply'),
    ('entries.t3_entries', lambda: bentries.t3_entries(ux.data, IDX), 'ut3_entries'),
    ('entries.t3_entries (array index)', lambda: bentries.t3_entries(ux.data, IDX_ARRAY), 'ut3_entries'),
    ('probing.tv_probe', lambda: bprobing.tv_probe(uframe.data, uvariations.data, ww), 'utv_probe'),
    ('entries.tv_entries', lambda: bentries.tv_entries(uframe.data, uvariations.data, IDX_ARRAY), 'utv_entries'),
    ('probing.t3_probe_corewise_transpose', lambda: bprobing.t3_probe_corewise_transpose(ux.data, ww, y_probe),
     'ut3_probe_corewise_transpose'),
    ('entries.t3_entries_corewise_transpose', lambda: bentries.t3_entries_corewise_transpose(ux.data, IDX_ARRAY,
                                                                                               c_W),
     'ut3_entries_corewise_transpose'),
]
for name, call, twin in UNIFORM:
    refuse('%s(a uniform object)' % name, call, 'TypeError', twin)
for name, call in [('probing.t3_probe', lambda s: bprobing.t3_probe(x.data, s)),
                   ('apply.t3_apply', lambda s: bapply.t3_apply(x.data, s)),
                   ('sampling_variables(probe, ragged)', lambda s: sv.sampling_variables('probe', x.data, s, ('z',)))]:
    refuse('%s(packed sample)' % name, lambda c=call: c(packed_ww), 'TypeError', 'unpack_vectors')
    refuse('%s(packed sample, every N_i equal)' % name,
           lambda c=call: c(np.stack([np.random.randn(*W, 4) for _ in SHAPE])), 'TypeError', 'unpack_vectors')
refuse('sampling_variables(probe, ragged frame, packed y)',
       lambda: sv.sampling_variables('probe', x.data, ww, ('f',), y=np.stack([np.pad(a, ((0, 0), (0, 6 - a.shape[-1])))
                                                                             for a in y_probe])),
       'TypeError', 'unpack_vectors')
refuse('sampling_variables(probe, ragged frame, y mode-leading, all N_i equal)',
       lambda: sv.sampling_variables('probe', (lambda z: z.data)(t3.TuckerTensorTrain.randn((4, 4, 4), (2, 3, 2),
                                                                                           (1, 2, 2, 1))),
                                     [np.random.randn(*W, 4) for _ in range(3)], ('f',),
                                     y=np.random.randn(3, *W, 4)),
       'TypeError', 'unpack_vectors')

# ------------------------------------------------------------------- the old checkers, gone; the batch
gone('jets.check_sample deleted', jets, 'check_sample')
gone('jets.check_data deleted', jets, 'check_data')
gone('jets._check_of_type_of_z deleted', jets, '_check_of_type_of_z')
gone('tucker_tensor_train._as_index (deleted in K4, not K3: owed present)', types.SimpleNamespace(), '_as_index')
rows[-1] = ('present', 'tucker_tensor_train._as_index kept until K4 (the uniform frontend calls it)',
            lambda: __import__('t3toolbox.tucker_tensor_train', fromlist=['x'])._as_index, 'ACCEPT', None, False, None)

y_entries = np.random.randn(*W)
refuse('LeastSquaresBatch(entries, one array).check', lambda: bfit.LeastSquaresBatch(
    'entries', (), IDX_ARRAY, y_entries).check(SHAPE), 'TypeError', 'tuple(index)')
accept('LeastSquaresBatch(entries, tuple).check', lambda: bfit.LeastSquaresBatch(
    'entries', (), IDX, y_entries).check(SHAPE), None)
accept('LeastSquaresBatch(entries, tuple).n_measurements == 7',
       lambda: bfit.LeastSquaresBatch('entries', (), IDX, y_entries).n_measurements, 7)
accept('LeastSquaresBatch(entries, list of lists).n_measurements == 2',
       lambda: bfit.LeastSquaresBatch('entries', (), [[1, 2], [0, 4], [5, 5]], np.zeros(2)).n_measurements, 2)
accept('LeastSquaresBatch(entries, tuple).take keeps the form, each member drawn',
       lambda: (lambda b: (type(b.sample).__name__, [np.asarray(m).tolist() for m in b.sample]))(
           bfit.LeastSquaresBatch('entries', (), IDX, y_entries).take(np.array([0, 3]))),
       ('tuple', [[int(m[0]), int(m[3])] for m in IDX]))
accept('LeastSquaresBatch(entries, list of lists W=(2,)).take',
       lambda: [np.asarray(m).tolist() for m in bfit.LeastSquaresBatch(
           'entries', (), [[1, 2], [0, 4], [5, 5]], np.zeros(2)).take(np.array([1])).sample],
       [[2], [4], [5]])
accept('LeastSquaresBatch(entries, ints W=()).n_measurements == 1',
       lambda: bfit.LeastSquaresBatch('entries', (), (1, 2, 3), np.float64(0.5)).n_measurements, 1)
accept('pack_batch(entries, tuple) -> (d,)+W array',
       lambda: np.asarray(ufit.pack_batch(bfit.LeastSquaresBatch('entries', (), IDX, y_entries)).sample).tolist(),
       IDX_ARRAY.tolist())
refuse('pack_batch(entries, already an array) [K3 to K5: refuse or keep?]',
       lambda: ufit.pack_batch(bfit.LeastSquaresBatch('entries', (), IDX_ARRAY, y_entries)), 'TypeError',
       open_=True)
accept('packed entries batch: n_measurements (the default draw on a uniform fit)',
       lambda: ufit.pack_batch(bfit.LeastSquaresBatch('entries', (), IDX, y_entries)).n_measurements, 7)
accept('packed entries batch: take keeps one array',
       lambda: np.asarray(ufit.pack_batch(bfit.LeastSquaresBatch('entries', (), IDX, y_entries)).take(
           np.array([0, 3])).sample).tolist(), [[int(m[0]), int(m[3])] for m in IDX])
refuse('LeastSquaresBatch(probe, packed).check', lambda: bfit.LeastSquaresBatch(
    'probe', (), packed_ww, y_probe).check(SHAPE), 'TypeError', 'unpack_vectors')

# ------------------------------------------------------------------- the seam: the uniform layer, unchanged by K3
accept('ux.entries(one array) [K4 changes it]', lambda: ux.entries(IDX_ARRAY), T[IDX])
accept('ux.entries(tuple) [K4 refuses it]', lambda: ux.entries(IDX), T[IDX])
accept('ut3_entries(ux.data, one array) [K5 keeps it]',
       lambda: __import__('t3toolbox.backend.ut3_sampling', fromlist=['x']).ut3_entries(ux.data, IDX_ARRAY), T[IDX])

# ------------------------------------------------------------------- the old call form (the translation)
def old_form_entries(sample):
    import t3toolbox.optimizers as opt
    import io
    import contextlib
    y_all = T[tuple(sample)] if not isinstance(sample, np.ndarray) else T[tuple(sample)]
    with contextlib.redirect_stdout(io.StringIO()):
        out, _ = opt.gradient_descent(t3.MANIFOLD, 'entries', sample, y_all, x, n_iter=1)
    return out
accept('gradient_descent(old form, entries, one array)', lambda: old_form_entries(IDX_ARRAY) is not None, True,
       open_=True)
accept('gradient_descent(old form, entries, tuple)', lambda: old_form_entries(IDX) is not None, True, open_=True)

# ------------------------------------------------------------------- jax
if args.jax:
    import jax
    import jax.numpy as jnp
    xj = x.to_jax()
    jIDX = tuple(jnp.asarray(m) for m in IDX)
    accept('jax: x.entries(tuple of jax arrays)', lambda: xj.entries(jIDX), T[IDX])
    accept('jax: jit(x.entries)(tuple of traced arrays)', lambda: jax.jit(lambda a, i: a.entries(i))(xj, jIDX), T[IDX])
    accept('jax: jit(t3_entries)(tuple of traced arrays)',
           lambda: jax.jit(lambda a, i: bentries.t3_entries(a, i))(xj.data, jIDX), T[IDX])
    accept('jax: jit(batch.take) on a tuple index',
           lambda: [np.asarray(m).tolist() for m in jax.jit(lambda b: b.take(jnp.array([0, 3])))(
               bfit.LeastSquaresBatch('entries', (), jIDX, jnp.asarray(y_entries))).sample],
           [[int(m[0]), int(m[3])] for m in IDX])
    refuse('jax: x.entries(one jax array)', lambda: xj.entries(jnp.asarray(IDX_ARRAY)), 'TypeError', 'tuple(index)')
    refuse('jax: jit(x.entries)(one traced array)', lambda: jax.jit(lambda a, i: a.entries(i))(
        xj, jnp.asarray(IDX_ARRAY)), 'TypeError', 'tuple(index)')


# ------------------------------------------------------------------- run
def close(a, b):
    rtol, atol = 1e-10, 1e-12
    if getattr(a, 'dtype', None) is not None and np.dtype(a.dtype) == np.float32:
        rtol, atol = 1e-5, 1e-6                                   # jax's default float32
    try:
        if isinstance(b, (bool, int, str, tuple, list)) and not isinstance(b, np.ndarray):
            return (a == b) if not isinstance(a, np.ndarray) else np.array_equal(a, b)
        return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rtol, atol=atol))
    except Exception:
        return False


counts = {'OWED': 0, 'CHANGE': 0, 'OPEN': 0, 'FAIL': 0, 'PASS': 0}
for kind, name, fn, owed, fix, open_, truth in rows:
    if args.only and args.only not in name:
        continue
    got, value = outcome(fn)
    if kind in ('accept', 'present'):
        ok = got == 'ACCEPT' and (truth is None or close(value, truth))
        detail = '' if got == 'ACCEPT' else '%s: %s' % (got, value[:100])
        if got == 'ACCEPT' and truth is not None and not ok:
            detail = 'WRONG VALUE'
    elif kind == 'gone':
        ok = got == 'AttributeError'
        detail = 'still present' if not ok else ''
    else:
        ok = got == owed and (fix is None or fix in str(value))
        detail = '%s: %s' % (got, str(value)[:110]) if got != 'ACCEPT' else 'ACCEPTED'
    if args.mode == 'today':
        label = 'OPEN' if open_ else ('OWED' if ok else 'CHANGE')
    else:
        label = 'OPEN' if open_ and not ok else ('PASS' if ok else 'FAIL')
    counts[label] += 1
    if args.v or label in ('CHANGE', 'FAIL', 'OPEN'):
        print('%-6s %-7s %-78s owed %-10s %s' % (label, kind, name[:78], owed + ('/' + fix if fix else ''), detail))
print('rows %d: %s' % (sum(counts.values()), {k: n for k, n in counts.items() if n}))
if args.mode == 'k3':
    print('RESULT:', 'PASS' if counts['FAIL'] == 0 else 'FAIL')
    sys.exit(1 if counts['FAIL'] else 0)
