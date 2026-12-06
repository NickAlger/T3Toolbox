"""K4 reviewer: every refusal K4 owes, with the exception type I expect, written before the design note.

    PYTHONPATH=<tree> python -B k4_refusals.py [-v]

Each row: (id, the call, the expected exception type, words the message must hold). A row PASSes when the call
raises that type with those words; ACCEPT rows pass when the call returns. On a tree without PackedVectors or the
frontend batch (today) the rows that need them print N/A and the others show today's behaviour (most FAIL: K4 is not
built). The expected TYPES are mine, by the layer's rule (K2, K_ARC_DECISIONS 85 (c)): a wrong container (a tuple
where a PackedVectors is due, a bare array, a PackedVectors on the ragged layer, the backend's batch at a frontend
entry) is a TypeError; a wrong count, size, width or N a ValueError. The WORDS are the fix each message should name.
A design that chooses otherwise must say why; this table is compared with the design's, row by row.
"""
import dataclasses as dc
import sys
import warnings

import numpy as np

import t3toolbox
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as optimizers
import t3toolbox.backend.fitting as bfit

warnings.simplefilter('ignore')
VERBOSE = '-v' in sys.argv
PV = getattr(t3toolbox, 'PackedVectors', None) or getattr(ut3, 'PackedVectors', None)
FB = fitting.LeastSquaresBatch
FRONT_BATCH = FB is not bfit.LeastSquaresBatch          # K4 built: the frontend has its own class

np.random.seed(0)
SHAPE = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
ux8 = ut3.UniformTuckerTensorTrain.from_t3(x, N=8)
frame = ut3m.UNIFORM_MANIFOLD.frame(ux)
v = ut3m.UNIFORM_MANIFOLD.randn(frame)
rframe = t3m.MANIFOLD.frame(x)
rv = t3m.MANIFOLD.randn(rframe)
ww = tuple(np.random.randn(3, n) for n in SHAPE)
cc = tuple(np.random.randn(3, n) for n in SHAPE)
ca = np.random.randn(3)
index_t = (np.array([0, 3, 1]), np.array([4, 1, 2]), np.array([5, 0, 3]))
index_a = np.stack(index_t)
cdir = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))).data[:2]


def pad(vs, N):
    return np.stack([np.concatenate([v, np.zeros(v.shape[:-1] + (N - v.shape[-1],))], -1) for v in vs])


def pv(vs, N=None, sizes=None):
    if PV is None:
        raise LookupError('no PackedVectors')
    if sizes is not None:
        return PV(pad(vs, N or max(sizes)), sizes)
    return PV.pack(vs, N=N)


W_OTHER = tuple(np.random.randn(3, n) for n in (6, 5, 4))
rows = []


def row(rid, fn, etype, words=(), accept=False):
    rows.append((rid, fn, etype, words, accept))


S = lambda: pv(ww)                    # noqa: E731  the right sample
C = lambda: pv(cc)                    # noqa: E731
# ---------------------------------------------------------------- the uniform frontend's per-mode argument
uniform_calls = {
    'UT3.probe': lambda s: ux.probe(s),
    'UT3.apply': lambda s: ux.apply(s),
    'UT3.probe_corewise_tangent': lambda s: ux.probe_corewise_tangent(s, cdir),
    'UT3.apply_corewise_tangent': lambda s: ux.apply_corewise_tangent(s, cdir),
    'UT3.apply_corewise_transpose': lambda s: ux.apply_corewise_transpose(s, ca),
    'UT3.apply_corewise_hessian': lambda s: ux.apply_corewise_hessian(s, ca, cdir),
    'UT3.probe_corewise_transpose': lambda s: ux.probe_corewise_transpose(s, C()),
    'UT3.probe_corewise_hessian': lambda s: ux.probe_corewise_hessian(s, C(), cdir),
    'UT3Tangent.probe': lambda s: v.probe(s),
    'UT3Tangent.apply': lambda s: v.apply(s),
    'UT3Tangent.probe_transpose': lambda s: ut3m.UT3Tangent.probe_transpose(frame, s, C()),
    'UT3Tangent.apply_transpose': lambda s: ut3m.UT3Tangent.apply_transpose(frame, s, ca),
}
for name, f in uniform_calls.items():
    row(name + ' ACCEPT PackedVectors', lambda f=f: f(S()), None, accept=True)
    row(name + ' tuple', lambda f=f: f(ww), TypeError, ('PackedVectors.pack',))
    row(name + ' list', lambda f=f: f(list(ww)), TypeError, ('PackedVectors.pack',))
    row(name + ' bare array', lambda f=f: f(pad(ww, 6)), TypeError, ('PackedVectors',))
    row(name + ' widths (6,5,4) at N', lambda f=f: f(pv(W_OTHER)), ValueError, ('mode', '(4, 5, 6)'))
    row(name + ' N+2', lambda f=f: f(pv(ww, N=8)), ValueError, ('N',))
    row(name + ' d = 2', lambda f=f: f(pv(ww[:2])), ValueError, ())
for name, f in (('UT3.probe_corewise_transpose', lambda c: ux.probe_corewise_transpose(S(), c)),
                ('UT3.probe_corewise_hessian', lambda c: ux.probe_corewise_hessian(S(), c, cdir)),
                ('UT3Tangent.probe_transpose', lambda c: ut3m.UT3Tangent.probe_transpose(frame, S(), c))):
    row(name + ' c tuple', lambda f=f: f(cc), TypeError, ('PackedVectors',))
    row(name + ' c bare array', lambda f=f: f(pad(cc, 6)), TypeError, ('PackedVectors',))
    row(name + ' c widths (6,5,4)', lambda f=f: f(pv(tuple(np.random.randn(3, n) for n in (6, 5, 4)))), ValueError,
        ('mode',))
    row(name + ' c N+2', lambda f=f: f(pv(cc, N=8)), ValueError, ('N',))
row('UT3.apply_corewise_transpose c PackedVectors', lambda: ux.apply_corewise_transpose(S(), pv(cc)), TypeError, ())
row('UT3.probe on ux8 ACCEPT PackedVectors.pack(N=8)', lambda: ux8.probe(pv(ww, N=8)), None, accept=True)
row('UT3.probe on ux8, PackedVectors at default N', lambda: ux8.probe(pv(ww)), ValueError, ('N',))
row('UT3.probe ACCEPT jets, order=(1,)', lambda: ux.probe(PV.pack(tuple(np.stack([w, w]) for w in ww), order=(1,)),
                                                         (1,)), None, accept=True)
# ---------------------------------------------------------------- the uniform entries index: one array, (d,)+W
entries_calls = {
    'UT3.entries': lambda i: ux.entries(i),
    'UT3.entries_corewise_tangent': lambda i: ux.entries_corewise_tangent(i, cdir),
    'UT3.entries_corewise_transpose': lambda i: ux.entries_corewise_transpose(i, ca),
    'UT3.entries_corewise_hessian': lambda i: ux.entries_corewise_hessian(i, ca, cdir),
    'UT3Tangent.entries': lambda i: v.entries(i),
    'UT3Tangent.entries_transpose': lambda i: ut3m.UT3Tangent.entries_transpose(frame, i, ca),
}
for name, f in entries_calls.items():
    row(name + ' ACCEPT (d,)+W array', lambda f=f: f(index_a), None, accept=True)
    row(name + ' tuple of arrays', lambda f=f: f(index_t), TypeError, ('pack_index',))
    row(name + ' tuple of ints', lambda f=f: f((1, 2, 3)), TypeError, ('pack_index',))
    row(name + ' list of lists', lambda f=f: f([list(m) for m in index_t]), TypeError, ('pack_index',))
    row(name + ' (True, 0, 1)', lambda f=f: f((True, 0, 1)), TypeError, ())
    row(name + ' bool array', lambda f=f: f(np.array([[True], [False], [True]])), ValueError, ('bool',))
    row(name + ' float array', lambda f=f: f(index_a.astype(float)), ValueError, ('integer',))
    row(name + ' d = 2 rows', lambda f=f: f(index_a[:2]), ValueError, ())
    row(name + ' a PackedVectors', lambda f=f: f(PV(index_a, (3, 3, 3)) if PV else pv(())), TypeError, ())
# ---------------------------------------------------------------- the ragged frontend given a PackedVectors
for name, f in (('t3.probe', lambda s: x.probe(s)), ('t3.apply', lambda s: x.apply(s)),
                ('T3Tangent.probe', lambda s: rv.probe(s)),
                ('t3.probe_corewise_transpose c', lambda s: x.probe_corewise_transpose(ww, s)),
                ('T3Tangent.probe_transpose', lambda s: t3m.T3Tangent.probe_transpose(rframe, s, cc)),
                ('t3.probe_ambient_transpose', lambda s: t3.TuckerTensorTrain.probe_ambient_transpose(s, cc))):
    row(name + ' PackedVectors', lambda f=f: f(S()), TypeError, ('unpack',))
row('t3.entries PackedVectors', lambda: x.entries(PV(index_a, SHAPE) if PV else pv(())), TypeError, ())
# ---------------------------------------------------------------- unscale_coordinates
scales = tuple(10.0 ** np.random.randn(n) for n in SHAPE)
row('UT3.unscale_coordinates ACCEPT PackedVectors', lambda: ux.unscale_coordinates(pv(scales)), None, accept=True)
row('UT3.unscale_coordinates tuple', lambda: ux.unscale_coordinates(scales), TypeError, ('PackedVectors',))
row('UT3.unscale_coordinates widths', lambda: ux.unscale_coordinates(pv(tuple(np.ones(n) for n in (6, 5, 4)))),
    ValueError, ('mode',))
row('UT3.unscale_coordinates a lead axis (d, 2, N)',
    lambda: ux.unscale_coordinates(pv(tuple(np.ones((2, n)) for n in SHAPE))), ValueError, ())
row('t3.unscale_coordinates PackedVectors', lambda: x.unscale_coordinates(pv(scales)), TypeError, ())
# ---------------------------------------------------------------- the frontend batch: construction
y_p = tuple(np.random.randn(3, n) for n in SHAPE)
row('batch ACCEPT probe ragged', lambda: FB('probe', (), ww, y_p), None, accept=True)
row('batch ACCEPT probe packed', lambda: FB('probe', (), S(), pv(y_p)), None, accept=True)
row('batch ACCEPT apply packed', lambda: FB('apply', (), S(), ca), None, accept=True)
row('batch ACCEPT entries packed', lambda: FB('entries', (), index_a, ca), None, accept=True)
row('batch probe sample packed, y tuple', lambda: FB('probe', (), S(), y_p), TypeError, ())
row('batch probe sample tuple, y packed', lambda: FB('probe', (), ww, pv(y_p)), TypeError, ())
row('batch probe y of other mode sizes', lambda: FB('probe', (), S(), pv(tuple(np.random.randn(3, n)
                                                                               for n in (6, 5, 4)))), ValueError, ())
row('batch probe y of other N', lambda: FB('probe', (), S(), pv(y_p, N=8)), ValueError, ('N',))
row('batch probe full weight of other mode sizes',
    lambda: FB('probe', (), S(), pv(y_p), full_weight=pv(tuple(np.ones((1, n)) for n in (6, 5, 4)))), ValueError, ())
row('batch apply sample bare array', lambda: FB('apply', (), pad(ww, 6), ca), TypeError, ('PackedVectors',))
row('batch probe sample bare array', lambda: FB('probe', (), pad(ww, 6), pad(y_p, 6)), TypeError, ('PackedVectors',))
row('batch entries sample a PackedVectors', lambda: FB('entries', (), PV(index_a, (3, 3, 3)) if PV else pv(()), ca),
    TypeError, ())
row('batch apply y a PackedVectors', lambda: FB('apply', (), S(), PV(pad([ca[None]] * 3, 3), (3, 3, 3))
                                               if PV else pv(())), TypeError, ())
row('batch unknown kind', lambda: FB('probes', (), ww, y_p), ValueError, ())
row('batch pack() on a packed batch', lambda: FB('probe', (), S(), pv(y_p)).pack(), (TypeError, ValueError), ())
row('batch pack() members disagree', lambda: FB('probe', (), ww, tuple(np.random.randn(3, n) for n in (6, 5, 4)))
    .pack(), ValueError, ())
row('batch pack(N) below the widths', lambda: FB('probe', (), ww, y_p).pack(N=5), ValueError, ('N',))
row('batch repr names the frontend module', lambda: (_ for _ in ()).throw(AssertionError(repr(FB('apply', (), ww, ca))))
    if 't3toolbox.fitting.LeastSquaresBatch' not in repr(FB('apply', (), ww, ca)) else None, None, accept=True)
row('backend batch repr names the backend module', lambda: None if 't3toolbox.backend.fitting.LeastSquaresBatch' in
    repr(bfit.LeastSquaresBatch('apply', (), ww, ca)) else (_ for _ in ()).throw(AssertionError('repr')), None,
    accept=True)
row('PackedVectors == raises', lambda: S() == S(), TypeError, ())
row('PackedVectors ndim 1', lambda: PV(np.zeros(3), (1, 1, 1)), ValueError, ())
row('PackedVectors mode_sizes count != array.shape[0]', lambda: PV(np.zeros((3, 2, 6)), (4, 5)), ValueError, ())
row('PackedVectors a width above N', lambda: PV(np.zeros((3, 2, 6)), (4, 7, 6)), ValueError, ())
row('PackedVectors a negative width', lambda: PV(np.zeros((3, 2, 6)), (4, -1, 6)), ValueError, ())
row('PackedVectors ACCEPT mode_sizes normalized to ints',
    lambda: None if PV(np.zeros((3, 2, 6)), np.array([4, 5, 6])).mode_sizes == (4, 5, 6)
    and all(type(n) is int for n in PV(np.zeros((3, 2, 6)), np.array([4, 5, 6])).mode_sizes)
    else (_ for _ in ()).throw(AssertionError('not ints')), None, accept=True)
row('PackedVectors.pack ACCEPT unpack round trip',
    lambda: None if all(np.array_equal(a, b) for a, b in zip(S().unpack(), ww)) else
    (_ for _ in ()).throw(AssertionError('round trip')), None, accept=True)
# ---------------------------------------------------------------- the frontend entries
oracle = fitting.LeastSquaresOracle()
yt = tuple(np.random.randn(3, n) for n in SHAPE)
packed_b = lambda: FB('probe', (), S(), pv(yt))                     # noqa: E731
ragged_b = lambda: FB('probe', (), ww, yt)                         # noqa: E731
row('local_model ACCEPT uniform + packed batch', lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle,
                                                                             packed_b(), ux), None, accept=True)
row('local_model uniform + ragged batch', lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, ragged_b(), ux),
    TypeError, ('pack',))
row('local_model uniform + packed batch of other mode sizes',
    lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, FB('probe', (), pv(W_OTHER),
                                                                  pv(tuple(np.random.randn(3, n) for n in (6, 5, 4)))),
                                ux), ValueError, ('mode',))
row('local_model uniform + packed batch of other N',
    lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, packed_b(), ux8), ValueError, ('N',))
row('local_model ragged + packed batch', lambda: fitting.local_model(t3m.MANIFOLD, oracle, packed_b(), x), TypeError,
    ())
row('local_model ragged + backend batch', lambda: fitting.local_model(t3m.MANIFOLD, oracle,
                                                                      bfit.LeastSquaresBatch('probe', (), ww, yt), x),
    TypeError, ('t3toolbox.fitting.LeastSquaresBatch',))
row('local_model uniform + backend packed batch',
    lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, bfit.LeastSquaresBatch('probe', (), pad(ww, 6),
                                                                                       pad(yt, 6)), ux),
    TypeError, ('t3toolbox.fitting.LeastSquaresBatch',))
for name in ('gradient_descent', 'newton_cg'):
    fn = getattr(optimizers, name)
    stop = {'max_newton': 1} if 'newton' in name else {'n_iter': 1}
    row(name + ' backend batch', lambda fn=fn, stop=stop: fn(t3m.MANIFOLD, oracle,
                                                             bfit.LeastSquaresBatch('probe', (), ww, yt), x, **stop),
        TypeError, ('t3toolbox.fitting.LeastSquaresBatch',))
    row(name + ' uniform + ragged batch', lambda fn=fn, stop=stop: fn(ut3m.UNIFORM_MANIFOLD, oracle, ragged_b(), ux,
                                                                      **stop), TypeError, ('pack',))
row('newton_cg val_batch of other mode sizes (uniform)',
    lambda: optimizers.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, packed_b(), ux, max_newton=1,
                                 val_batch=FB('probe', (), pv(W_OTHER), pv(W_OTHER))), ValueError, ('mode',))
row('newton_cg val_batch a backend batch (ragged)',
    lambda: optimizers.newton_cg(t3m.MANIFOLD, oracle, ragged_b(), x, max_newton=1,
                                 val_batch=bfit.LeastSquaresBatch('probe', (), ww, yt)), TypeError,
    ('t3toolbox.fitting.LeastSquaresBatch',))
rng = np.random.default_rng(0)
row('mc_sgd draw returns a backend batch', lambda: optimizers.mc_sgd(
    t3m.MANIFOLD, oracle, ragged_b(), x, rng, 2, draw=lambda r: bfit.LeastSquaresBatch('probe', (), ww, yt),
    max_iter=1), TypeError, ('t3toolbox.fitting.LeastSquaresBatch',))
row('mc_sgd draw returns a ragged batch (uniform)', lambda: optimizers.mc_sgd(
    ut3m.UNIFORM_MANIFOLD, oracle, packed_b(), ux, rng, 2, draw=lambda r: ragged_b(), max_iter=1), TypeError,
    ('pack',))
row('mc_sgd draw returns other mode sizes (uniform)  [my proposal]', lambda: optimizers.mc_sgd(
    ut3m.UNIFORM_MANIFOLD, oracle, packed_b(), ux, rng, 2,
    draw=lambda r: FB('probe', (), pv(W_OTHER), pv(W_OTHER)), max_iter=1), ValueError, ('mode',))
row('batch.data_metric ACCEPT PackedVectors', lambda: packed_b().data_metric(pv(yt)), None, accept=True)
row('batch.data_metric tuple on a packed batch', lambda: packed_b().data_metric(yt), TypeError, ())
row('batch.data_metric other mode sizes', lambda: packed_b().data_metric(pv(W_OTHER)), ValueError, ('mode',))
row('batch.take ACCEPT packed', lambda: packed_b().take(np.array([0, 2])), None, accept=True)
row('model.residual ACCEPT is a PackedVectors', lambda: None if isinstance(
    fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, packed_b(), ux).residual, PV) else
    (_ for _ in ()).throw(AssertionError('residual not PackedVectors')), None, accept=True)
# ---------------------------------------------------------------- the old call form (2026.5.0): accepted, translated
for form, s, y in (('ragged', ww, yt), ('packed sample', pad(ww, 6), yt), ('packed data', ww, pad(yt, 6)),
                   ('packed both', pad(ww, 6), pad(yt, 6))):
    row('old newton_cg probe uniform ACCEPT ' + form, lambda s=s, y=y: optimizers.newton_cg(
        ut3m.UNIFORM_MANIFOLD, 'probe', s, y, ux, max_newton=1), None, accept=True)
row('old newton_cg entries uniform ACCEPT (d,)+W array', lambda: optimizers.newton_cg(
    ut3m.UNIFORM_MANIFOLD, 'entries', index_a, ca, ux, max_newton=1), None, accept=True)
row('old newton_cg probe uniform ACCEPT packed val_sample', lambda: optimizers.newton_cg(
    ut3m.UNIFORM_MANIFOLD, 'probe', ww, yt, ux, max_newton=1, val_sample=pad(ww, 6), val_data=pad(yt, 6)), None,
    accept=True)


def run():
    counts = {'PASS': 0, 'FAIL': 0, 'N/A': 0}
    for rid, fn, etype, words, accept in rows:
        try:
            fn()
            raised = None
        except LookupError:
            print('N/A   %s' % rid) if VERBOSE else None
            counts['N/A'] += 1
            continue
        except Exception as e:                                          # noqa: BLE001
            raised = e
            if PV is None and 'NoneType' in str(e):                     # a row that needs the class
                counts['N/A'] += 1
                continue
        if accept:
            ok = raised is None
            got = 'returned' if ok else '%s: %s' % (type(raised).__name__, str(raised)[:100])
        else:
            ok = raised is not None and isinstance(raised, etype) and all(w in str(raised) for w in words)
            got = 'returned (accepted)' if raised is None else '%s: %s' % (type(raised).__name__,
                                                                         str(raised)[:110].replace('\n', ' '))
        counts['PASS' if ok else 'FAIL'] += 1
        if VERBOSE or not ok:
            exp = 'accept' if accept else '%s %s' % (getattr(etype, '__name__', etype), list(words))
            print('%-5s %-62s expect %-40s got %s' % ('PASS' if ok else 'FAIL', rid, exp, got))
    print('rows: %d; %s; PackedVectors %s; frontend batch class %s' % (len(rows), counts,
                                                                      'present' if PV else 'absent',
                                                                      'separate' if FRONT_BATCH else 'the backend\'s'))


run()
