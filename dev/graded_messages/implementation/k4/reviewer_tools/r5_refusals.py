#!/usr/bin/env python3
"""K4, fifth reviewer: the refusal table of prose §0 as the contract, on a built tree, row by row and site by site:
the exception type and the EXACT words (the whole message), written from the prose, not from the tests. It completes
`k4_refusals.py` (219 rows, written before the design) with what was added since: U1 to U3 and U7 at every site with
the table's words; I1 to I3 at the six index methods; E1 to E5 at each entry; B7n; T1 to T4; O5a to O5d; the order of
the checks; and FIX rows: the call the message names as the fix, run, and its value checked (dense or ragged).
    PYTHONPATH=<tree> python -B r5_refusals.py [-v]
Each row prints PASS / FAIL (with what was raised). The rulings since `k4_refusals.py` was written, applied to its
three rows that FAIL on part R (listed in REVIEWER5_PLAN.md): its fixture `PV(index_a, SHAPE)` was malformed; the
ragged `unscale_coordinates` keeps its ValueError (O7, K6's); P4 refuses an array of mode sizes (the design).
"""
import re
import sys
import warnings

import numpy as np

warnings.simplefilter('ignore')
import t3toolbox as t3t                                                  # noqa: E402
import t3toolbox.fitting as fit                                          # noqa: E402
import t3toolbox.optimizers as topt                                      # noqa: E402
import t3toolbox.tucker_tensor_train as t3                               # noqa: E402
import t3toolbox.uniform_tucker_tensor_train as ut3                      # noqa: E402
import t3toolbox.uniform_manifold as ut3m                                # noqa: E402
import t3toolbox.manifold as t3m                                         # noqa: E402
import t3toolbox.backend.fitting as bfit                                 # noqa: E402
import t3toolbox.backend.packing as packing                              # noqa: E402

V = '-v' in sys.argv
PV = ut3.PackedVectors
res = {'PASS': 0, 'FAIL': 0}


def row(label, call, error, words):
    '''words: the whole message (exact), or a compiled regex.'''
    try:
        out = call()
    except Exception as e:
        ok = isinstance(e, error) if error is not None else False
        msg = str(e)
        if ok:
            ok = bool(words.search(msg)) if hasattr(words, 'search') else msg == words
        tag = 'PASS' if ok else 'FAIL'
        res[tag] += 1
        if tag == 'FAIL' or V:
            print('%s  %-70s %s: %s' % (tag, label[:70], type(e).__name__, msg[:300]))
            if tag == 'FAIL' and not hasattr(words, 'search'):
                print('      expected %s: %s' % (getattr(error, '__name__', error), words[:300]))
        return None
    if error is None:
        ok = words(out) if callable(words) else True
        tag = 'PASS' if ok else 'FAIL'
        res[tag] += 1
        if tag == 'FAIL' or V:
            print('%s  %-70s returned %s' % (tag, label[:70], type(out).__name__))
        return out
    res['FAIL'] += 1
    print('FAIL  %-70s returned %s (expected %s)' % (label[:70], type(out).__name__, error.__name__))


np.random.seed(0)
SHAPE = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
ux8 = ut3.UniformTuckerTensorTrain.from_t3(x, N=8)
D = x.to_dense()
v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(ux))
fr = v.frame
rng = np.random.default_rng(0)
ww = [rng.standard_normal((3, n)) for n in SHAPE]
cc = [rng.standard_normal((3, n)) for n in SHAPE]
pw, pc = PV.pack(ww), PV.pack(cc)
ca = rng.standard_normal(3)
dirs = ux.data[:2]
index = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
scales = [np.ones(n) for n in SHAPE]
UT, T = 'UniformTuckerTensorTrain.', ut3m.UT3Tangent
HEAD = '%s: %s is a PackedVectors, the packed array with the mode sizes it was packed from; got '

# ---------------------------------------------------------------- U1 to U3, U4, U5 at every per-mode parameter
per_mode = [(UT + 'apply', 'ww', 'this tensor', lambda a: ux.apply(a)),
            (UT + 'probe', 'ww', 'this tensor', lambda a: ux.probe(a)),
            (UT + 'apply_corewise_transpose', 'ww', 'this tensor', lambda a: ux.apply_corewise_transpose(a, ca)),
            (UT + 'probe_corewise_transpose', 'ww', 'this tensor', lambda a: ux.probe_corewise_transpose(a, pc)),
            (UT + 'probe_corewise_transpose', 'c', 'this tensor', lambda a: ux.probe_corewise_transpose(pw, a)),
            (UT + 'probe_corewise_tangent', 'ww', 'this tensor', lambda a: ux.probe_corewise_tangent(a, dirs)),
            (UT + 'probe_corewise_hessian', 'ww', 'this tensor', lambda a: ux.probe_corewise_hessian(a, pc, dirs)),
            (UT + 'probe_corewise_hessian', 'c', 'this tensor', lambda a: ux.probe_corewise_hessian(pw, a, dirs)),
            (UT + 'apply_corewise_tangent', 'ww', 'this tensor', lambda a: ux.apply_corewise_tangent(a, dirs)),
            (UT + 'apply_corewise_hessian', 'ww', 'this tensor', lambda a: ux.apply_corewise_hessian(a, ca, dirs)),
            (UT + 'unscale_coordinates', 'scales', 'this tensor', lambda a: ux.unscale_coordinates(a)),
            ('UT3Tangent.probe', 'ww', 'this tangent', lambda a: v.probe(a)),
            ('UT3Tangent.apply', 'ww', 'this tangent', lambda a: v.apply(a)),
            ('UT3Tangent.probe_transpose', 'ww', 'the frame', lambda a: T.probe_transpose(fr, a, pc)),
            ('UT3Tangent.probe_transpose', 'c', 'the frame', lambda a: T.probe_transpose(fr, pw, a)),
            ('UT3Tangent.apply_transpose', 'ww', 'the frame', lambda a: T.apply_transpose(fr, a, ca))]
for who, name, noun, call in per_mode:
    good = PV.pack(scales) if name == 'scales' else (pc if name == 'c' else pw)
    rag = [np.ones(n) for n in SHAPE] if name == 'scales' else (cc if name == 'c' else ww)
    fix = 'pack it once with PackedVectors.pack(%s, N=6)' % name
    row('U1 tuple %s %s' % (who, name), lambda: call(tuple(rag)), TypeError, HEAD % (who, name) + 'a tuple (ragged); ' + fix)
    row('U1 list %s %s' % (who, name), lambda: call(list(rag)), TypeError, HEAD % (who, name) + 'a list (ragged); ' + fix)
    row('U2 %s %s' % (who, name), lambda: call(good.array), TypeError, HEAD % (who, name)
        + 'one bare array; wrap a packed array with its mode sizes, PackedVectors(array, (4, 5, 6))')
    row('U3 %s %s' % (who, name), lambda: call({}), TypeError, HEAD % (who, name)
        + 'a dict; make it with PackedVectors.pack(%s, N=6)' % name)
    row('U3 None %s %s' % (who, name), lambda: call(None), TypeError, HEAD % (who, name)
        + 'a NoneType; make it with PackedVectors.pack(%s, N=6)' % name)
    other = PV.pack([a[..., :n] for a, n in zip(rag, (4, 5, 5))], N=6)
    row('U4 %s %s' % (who, name), lambda: call(other), ValueError,
        '%s: %s has the mode sizes (4, 5, 5), where %s has the shape (4, 5, 6); data of other widths are not data of %s'
        % (who, name, noun, noun))
    row('U5 %s %s' % (who, name), lambda: call(PV.pack(rag, N=8)), ValueError,
        '%s: %s is packed to N = 8, where %s is padded to N = 6; repack it with PackedVectors.pack(%s.unpack(), N=6)'
        % (who, name, noun, name))
    row('ACCEPT %s %s' % (who, name), lambda: call(good), None, None)
row('U6 unscale (3, 1, 6)', lambda: ux.unscale_coordinates(PV(np.ones((3, 1, 6)), SHAPE)), ValueError,
    'UniformTuckerTensorTrain.unscale_coordinates: scales has shape (3, 1, 6); one scale per coordinate, packed (d, N)')
row('U1 jets name the order', lambda: ux.probe([np.ones((2, 3, n)) for n in SHAPE], (1,)), TypeError,
    HEAD % (UT + 'probe', 'ww') + 'a list (ragged); pack it once with PackedVectors.pack(ww, N=6, order=(1,))')
row('U1 on a padded point names its N', lambda: ux8.probe(ww), TypeError,
    HEAD % (UT + 'probe', 'ww') + 'a list (ragged); pack it once with PackedVectors.pack(ww, N=8)')

# ---------------------------------------------------------------- U7 at every c with no edge
for who, call in [(UT + 'apply_corewise_transpose', lambda c: ux.apply_corewise_transpose(pw, c)),
                  (UT + 'entries_corewise_transpose', lambda c: ux.entries_corewise_transpose(index, c)),
                  (UT + 'apply_corewise_hessian', lambda c: ux.apply_corewise_hessian(pw, c, dirs)),
                  (UT + 'entries_corewise_hessian', lambda c: ux.entries_corewise_hessian(index, c, dirs)),
                  ('UT3Tangent.apply_transpose', lambda c: T.apply_transpose(fr, pw, c)),
                  ('UT3Tangent.entries_transpose', lambda c: T.entries_transpose(fr, index, c))]:
    row('U7 %s' % who, lambda: call(pc), TypeError,
        '%s: c is one array (it has no mode axis); got a PackedVectors; its .array is the packed array' % who)
    row('ACCEPT U7 site %s' % who, lambda: call(ca), None, None)

# ---------------------------------------------------------------- I1 to I3 at the six index methods
IFIX = "; pack numpy's multi-index (a tuple of d integer arrays) with t3toolbox.backend.packing.pack_index(index)"
for who, call in [(UT + 'entries', lambda i: ux.entries(i)),
                  (UT + 'entries_corewise_transpose', lambda i: ux.entries_corewise_transpose(i, ca)),
                  (UT + 'entries_corewise_tangent', lambda i: ux.entries_corewise_tangent(i, dirs)),
                  (UT + 'entries_corewise_hessian', lambda i: ux.entries_corewise_hessian(i, ca, dirs)),
                  ('UT3Tangent.entries', lambda i: v.entries(i)),
                  ('UT3Tangent.entries_transpose', lambda i: T.entries_transpose(fr, i, ca))]:
    head = '%s: index is one integer array of shape (d,)+W on the uniform layer; got ' % who
    for lab, given, g in (('tuple', tuple(index), 'a tuple (ragged)'), ('list', index.tolist(), 'a list (ragged)'),
                          ('ints', (3, 1, 2), 'a tuple (ragged)'), ('bool-mix', (True, 0, 1), 'a tuple (ragged)'),
                          ('PV', PV(index, (3, 3, 3)), 'a PackedVectors (an index has no edge: it is one bare integer '
                                                       'array)'),
                          ('dict', {}, 'a dict'), ('None', None, 'a NoneType'), ('int', 3, 'a int')):
        row('I %s %s' % (lab, who), lambda: call(given), TypeError, head + g + IFIX)
    row('engine bool dtype %s' % who, lambda: call(index > 1), ValueError,
        re.compile(r'^sampling_variables: the entries index must be an integer array; got dtype bool'))
    row('ACCEPT index %s' % who, lambda: call(index), None, None)

# ---------------------------------------------------------------- E1 to E5 at each entry
ww20 = [rng.standard_normal((20, n)) for n in SHAPE]
rb = fit.LeastSquaresBatch('apply', (), ww20, x.apply(ww20))
pb = rb.pack()
o = fit.LeastSquaresOracle()
E1 = ("%s: %s is a t3toolbox.backend.fitting.LeastSquaresBatch, the backend's; the frontend takes a "
      't3toolbox.fitting.LeastSquaresBatch, made with the same arguments (a packed per-mode member wrapped with its '
      'mode sizes, PackedVectors(array, mode_sizes)), and hands the backend its .data')
E2 = '%s: a UniformTuckerTensorTrain takes a packed batch; %s is ragged: pack it once with batch.pack(N=%d)'
E3 = '%s: %s has the mode sizes (4, 5, 5), where the point has the shape (4, 5, 6)'
E4 = '%s: %s is packed to N = %d, where the point is padded to N = %d; pack its ragged form with batch.pack(N=%d)'
E5 = ('%s: a TuckerTensorTrain takes a ragged batch; %s is packed (for a UniformTuckerTensorTrain): batch.unpack() is '
      'the ragged batch')
narrow = fit.LeastSquaresBatch('apply', (), [w[:, :n] for w, n in zip(ww20, (4, 5, 5))], np.zeros(20))
G, U, GC, UC = t3m.MANIFOLD, ut3m.UNIFORM_MANIFOLD, t3m.COREWISE, ut3m.UNIFORM_COREWISE
R0 = lambda: np.random.default_rng(0)                                       # noqa: E731
entries = {
    'local_model': lambda g, b, xx: fit.local_model(g, o, b, xx),
    'newton_cg': lambda g, b, xx: topt.newton_cg(g, o, b, xx, max_newton=1),
    'gradient_descent': lambda g, b, xx: topt.gradient_descent(g, o, b, xx, n_iter=1),
    'mc_sgd': lambda g, b, xx: topt.mc_sgd(g, o, b, xx, R0(), 8, max_iter=1),
    'adam': lambda g, b, xx: topt.adam(GC if g is G else UC, o, b, xx, R0(), 8, max_iter=1)}
for who, f in entries.items():
    row('E1 ragged point %s' % who, lambda: f(G, rb.data, x), TypeError, E1 % (who, 'the batch'))
    row('E1 uniform point %s' % who, lambda: f(U, pb.data, ux), TypeError, E1 % (who, 'the batch'))
    row('E2 %s' % who, lambda: f(U, rb, ux), TypeError, E2 % (who, 'the batch', 6))
    row('E2 padded point %s' % who, lambda: f(U, rb, ux8), TypeError, E2 % (who, 'the batch', 8))
    row('E3 %s' % who, lambda: f(U, narrow.pack(N=6), ux), ValueError, E3 % (who, 'the batch'))
    row('E4 %s' % who, lambda: f(U, rb.pack(N=8), ux), ValueError, E4 % (who, 'the batch', 8, 6, 6))
    row('E4 padded point %s' % who, lambda: f(U, pb, ux8), ValueError, E4 % (who, 'the batch', 6, 8, 8))
    row('E5 %s' % who, lambda: f(G, pb, x), TypeError, E5 % (who, 'the batch'))
    row('ACCEPT padded point %s' % who, lambda: f(U, rb.pack(N=8), ux8), None, None)
VB = 'the validation batch'
row('E1 val', lambda: topt.newton_cg(G, o, rb, x, val_batch=rb.data, max_newton=1), TypeError, E1 % ('newton_cg', VB))
row('E2 val', lambda: topt.newton_cg(U, o, pb, ux, val_batch=rb, max_newton=1), TypeError, E2 % ('newton_cg', VB, 6))
row('E4 val', lambda: topt.newton_cg(U, o, pb, ux, val_batch=rb.pack(N=8), max_newton=1), ValueError,
    E4 % ('newton_cg', VB, 8, 6, 6))
row('E5 val', lambda: topt.newton_cg(G, o, rb, x, val_batch=pb, max_newton=1), TypeError, E5 % ('newton_cg', VB))
other = bfit.LeastSquaresBatch('apply', (1,), ww20, np.zeros((2, 20)))
row('ORDER val: E1 before the kind', lambda: topt.newton_cg(G, o, rb, x, val_batch=other, max_newton=1), TypeError,
    E1 % ('newton_cg', VB))
DR = 'the batch a draw returned'
for who in ('mc_sgd', 'adam'):
    g = (U if who == 'mc_sgd' else UC)
    f = getattr(topt, who)
    row('E2 draw %s' % who, lambda: f(g, o, pb, ux, R0(), 8, draw=lambda r: rb.take(np.arange(8)), max_iter=1),
        TypeError, E2 % (who, DR, 6))
    row('E1 draw %s' % who, lambda: f(g, o, pb, ux, R0(), 8, draw=lambda r: pb.take(np.arange(8)).data, max_iter=1),
        TypeError, E1 % (who, DR))
    row('ORDER draw: E1 before the kind %s' % who,
        lambda: f(g, o, pb, ux, R0(), 8, draw=lambda r: other, max_iter=1), TypeError, E1 % (who, DR))
    row('ACCEPT draw %s' % who, lambda: f(g, o, pb, ux, R0(), 8, draw=lambda r: pb.take(np.arange(8)), max_iter=1),
        None, None)

# ---------------------------------------------------------------- B7n
empty = fit.LeastSquaresBatch('apply', (), None, np.zeros(3))
row('B7n pack', lambda: empty.pack(), ValueError,
    't3toolbox.fitting.LeastSquaresBatch.pack: this batch has no per-mode member (no sample): there is nothing to pack')
row('B7n unpack', lambda: empty.unpack(), ValueError, 't3toolbox.fitting.LeastSquaresBatch.unpack: this batch has no '
    'per-mode member (no sample): there is nothing to unpack')

# ---------------------------------------------------------------- T1 to T4 (the old call form)
P = lambda vv, N=6: PV.pack(vv, N=N).array                                 # noqa: E731
ya = x.apply(ww20)
yp = list(x.probe(ww20))
T2 = 'newton_cg: the old call form takes a ragged sample on a TuckerTensorTrain, a tuple or a list of d arrays; got '
T3 = ('newton_cg: the old call form takes a sample on a UniformTuckerTensorTrain as a tuple or a list of d arrays, or '
      'one packed array; got ')
T4 = 'newton_cg: the old call form takes the probe data as a tuple or a list of d arrays, or one packed array; got '
PVE = 'a PackedVectors (its .unpack() is the ragged form)'
row('T1', lambda: topt.newton_cg(U, 'apply', P(ww20, 8), ya, ux, max_newton=1), ValueError,
    "newton_cg: the old call form's packed sample has the width 8, where the uniform point is padded to N = 6")
row('T1 narrower on a padded point', lambda: topt.newton_cg(U, 'apply', P(ww20, 6), ya, ux8, max_newton=1), ValueError,
    "newton_cg: the old call form's packed sample has the width 6, where the uniform point is padded to N = 8")
row('T1 val_sample', lambda: topt.newton_cg(U, 'apply', ww20, ya, ux, val_sample=P(ww20, 8), val_data=ya,
                                            max_newton=1), ValueError,
    "newton_cg: the old call form's packed sample has the width 8, where the uniform point is padded to N = 6")
row('T2 array', lambda: topt.newton_cg(G, 'apply', P(ww20), ya, x, max_newton=1), TypeError, T2 + 'one array (packed)')
row('T2 PV', lambda: topt.newton_cg(G, 'apply', PV.pack(ww20), ya, x, max_newton=1), TypeError, T2 + PVE)
row('T3 PV', lambda: topt.newton_cg(U, 'apply', PV.pack(ww20), ya, ux, max_newton=1), TypeError, T3 + PVE)
row('T3 dict', lambda: topt.newton_cg(U, 'apply', {}, ya, ux, max_newton=1), TypeError, T3 + 'a dict')
row('T4 PV ragged', lambda: topt.newton_cg(G, 'probe', ww20, PV.pack(yp), x, max_newton=1), TypeError, T4 + PVE)
row('T4 PV uniform', lambda: topt.newton_cg(U, 'probe', ww20, PV.pack(yp), ux, max_newton=1), TypeError, T4 + PVE)
row('ACCEPT old packed on a padded point', lambda: topt.newton_cg(U, 'apply', P(ww20, 8), ya, ux8, max_newton=1),
    None, None)
row('ACCEPT old ragged on a padded point, mc_sgd with an old draw',
    lambda: topt.mc_sgd(U, 'apply', ww20, ya, ux8, R0(), 8, max_iter=2,
                        draw=lambda r: ([w[:8] for w in ww20], ya[:8])), None, None)

# ---------------------------------------------------------------- O5a to O5d (the ragged layer given a PackedVectors)
VEC = ('vectors must be a tuple or a list of 3 arrays, one per mode, the i-th of shape W+(Ni,) (the ragged form: check '
       'before packing, since a packed array has lost the widths N_i); got ' + PVE)
HELD = ('sampling_variables: on a ragged frame the held %s (the c of a transpose, the r of a Hessian) is a tuple or a '
        'list of 3 arrays, one per mode; got ' + PVE)
vr = v.to_t3tangent()
for lab, call, words in (
        ('O5a x.probe', lambda: x.probe(pw), VEC), ('O5a x.apply', lambda: x.apply(pw), VEC),
        ('O5a x.apply_corewise_tangent', lambda: x.apply_corewise_tangent(pw, x.data), VEC),
        ('O5a vr.apply', lambda: vr.apply(pw), VEC),
        ('O5a T3Tangent.apply_transpose', lambda: t3m.T3Tangent.apply_transpose(vr.frame, pw, ca), VEC),
        ('O5a check_vectors', lambda: packing.check_vectors(pw, (), SHAPE), VEC),
        ('O5b probe_ambient_transpose c', lambda: t3.TuckerTensorTrain.probe_ambient_transpose(ww, pc),
         't3_probe_ambient_transpose: c is a tuple or a list of d arrays, one per mode; got ' + PVE),
        ('O5c probe_corewise_transpose c', lambda: x.probe_corewise_transpose(ww, pc), HELD % 'Jp'),
        ('O5c probe_corewise_hessian c', lambda: x.probe_corewise_hessian(ww, pc, x.data), HELD % 'r'),
        ('O5c T3Tangent.probe_transpose c', lambda: t3m.T3Tangent.probe_transpose(vr.frame, ww, pc), HELD % 'Jp'),
        ('O5d backend batch check y', lambda: bfit.LeastSquaresBatch('probe', (), ww, pc).check(SHAPE),
         'the data y of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form: check before '
         'packing, since a packed array has lost the widths N_i); got ' + PVE)):
    row(lab, call, TypeError, words)

# ---------------------------------------------------------------- FIX rows: the fix each message names, run
row('FIX U1 -> PackedVectors.pack(ww, N=6)', lambda: ux.probe(PV.pack(ww, N=6)), None,
    lambda z: all(np.allclose(a, b) for a, b in zip(z.unpack(), x.probe(ww))))
row('FIX U2 -> PackedVectors(array, (4, 5, 6))', lambda: ux.apply(PV(pw.array, (4, 5, 6))), None,
    lambda z: np.allclose(z, x.apply(ww)))
row('FIX U5 -> PackedVectors.pack(ww.unpack(), N=6)', lambda: ux.probe(PV.pack(PV.pack(ww, N=8).unpack(), N=6)), None,
    lambda z: all(np.allclose(a, b) for a, b in zip(z.unpack(), x.probe(ww))))
for lab, idx in (('ints', (3, 1, 2)), ('lists', [[3, 1], [1, 2], [2, 0]]), ('tuple of arrays', tuple(index))):
    row('FIX I1 -> pack_index(%s)' % lab, lambda: ux.entries(packing.pack_index(idx)), None,
        lambda z: np.allclose(z, D[tuple(np.asarray(i) for i in idx)]))
row('FIX E2 -> batch.pack(N=6)', lambda: fit.local_model(U, o, rb.pack(N=6), ux).objective_value, None,
    lambda f: np.isclose(f, fit.local_model(G, o, rb, x).objective_value))
row('FIX E5 -> batch.unpack()', lambda: fit.local_model(G, o, pb.unpack(), x).objective_value, None,
    lambda f: np.isclose(f, fit.local_model(G, o, rb, x).objective_value))
row('FIX E4 -> its ragged form packed at N=6', lambda: fit.local_model(U, o, rb.pack(N=8).unpack().pack(N=6),
                                                                      ux).objective_value, None, None)
row('FIX O5 -> pv.unpack()', lambda: x.probe(pw.unpack()), None,
    lambda z: all(np.allclose(a, b) for a, b in zip(z, x.probe(ww))))

print('rows: %d; %s' % (sum(res.values()), res))
