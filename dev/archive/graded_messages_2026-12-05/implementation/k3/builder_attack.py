#!/usr/bin/env python3
"""K3 builder's attack on the design's central changes, run on a prototype tree (not the build).

    PYTHONPATH=<tree> python -B builder_attack.py [--section A,B,...]

<tree>: a `git archive` of the K3 starting tree with `k3/proto_edit.py` applied (`proto`), optionally with the engine
patched to the design's D2 (the ragged index kept as a tuple of members, no stacking: `proto_d2`). Each case prints
one line: OK / UNEXPECTED, the section, the label, what happened. Sections:
  A  x.entries(idx) on the frontend against x.to_dense() by an index loop: members of every kind, W, d = 1, jit
  B  the backend face t3_entries called directly (no checker in front): what the engine does with odd members
  C  the batch's readers on a ragged index and on what pack_batch returns
  D  a uniform entries fit through the translation and through the new form
  E  each ragged face given a uniform object: type and message
  F  every refusal's exception type against the layer's rule
"""
import sys
import dataclasses as dc

import numpy as np

import t3toolbox as t3
import t3toolbox.tucker_tensor_train as tt
import t3toolbox.backend.entries as bentries
import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.apply as bapply
import t3toolbox.backend.jets as jets
import t3toolbox.backend.packing as packing
import t3toolbox.backend.fitting as bfit
import t3toolbox.backend.uniform_fitting as ufit

SECTIONS = set(sys.argv[sys.argv.index('--section') + 1].split(',')) if '--section' in sys.argv else set('ABCDEF')
RESULTS = []


def report(section, label, ok, what):
    RESULTS.append(ok)
    print('%-10s %s  %-58s %s' % ('OK' if ok else 'UNEXPECTED', section, label, what))


def outcome(f):
    try:
        return 'ok', f()
    except Exception as e:                                   # noqa: BLE001 -- the attack records every exception
        return type(e).__name__, str(e).splitlines()[0][:150]


def loop_entries(T, idx, W, C):
    '''x.to_dense() read by an index loop, W + C.'''
    out = np.zeros(W + C)
    arrays = [np.broadcast_to(np.asarray(m), W) if np.ndim(m) == len(W) else None for m in idx]
    for w in np.ndindex(*W):
        point = tuple(int(a[w]) for a in arrays)
        out[w] = T[(Ellipsis,) + point]
    return out


np.random.seed(0)
SHAPE, TR, RR = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1)
x = t3.TuckerTensorTrain.randn(SHAPE, TR, RR)
T = x.to_dense()
xs = t3.TuckerTensorTrain.randn(SHAPE, TR, RR, stack_shape=(2,))
Ts = xs.to_dense()

if 'A' in SECTIONS:
    rng = np.random.default_rng(1)
    good = {
        'tuple of ints, W=()': ((3, 1, 2), ()),
        'list of ints, W=()': ([3, 1, 2], ()),
        'negative ints': ((-1, -5, -6), ()),
        'tuple of 0-d arrays': ((np.array(3), np.array(1), np.array(2)), ()),
        'tuple of numpy ints': ((np.int32(3), np.int64(1), np.uint8(2)), ()),
        'list of lists, W=(2,)': ([[0, 3], [1, 4], [5, 0]], (2,)),
        'tuple of arrays, W=(2,3)': (tuple(rng.integers(0, N, (2, 3)) for N in SHAPE), (2, 3)),
        'np.nonzero': (np.nonzero(T > 1.0), None),
        'np.unravel_index': (np.unravel_index(np.arange(7) * 17, SHAPE), (7,)),
        'int32 members': (tuple(np.array([0, 1], dtype=np.int32) for _ in SHAPE), (2,)),
        'W=(0,)': (tuple(np.zeros((0,), int) for _ in SHAPE), (0,)),
    }
    for label, (idx, W) in good.items():
        if W is None:
            W = np.shape(idx[0])
        st, val = outcome(lambda: x.entries(idx))
        ok = st == 'ok' and np.shape(val) == W and np.allclose(val, loop_entries(T, idx, W, ()))
        same_dense = st == 'ok' and np.allclose(val, T[tuple(idx)]) if W != () or True else True
        report('A', label, ok and same_dense, st if st != 'ok' else 'shape %s, equals the loop and T[idx]' % (W,))
    # stacked C
    idx = tuple(rng.integers(0, N, (3,)) for N in SHAPE)
    st, val = outcome(lambda: xs.entries(idx))
    ok = st == 'ok' and val.shape == (3, 2) and np.allclose(val, loop_entries(Ts, idx, (3,), (2,)).reshape(3, 2)
                                                              if False else np.moveaxis(Ts[(Ellipsis,) + idx], 0, -1))
    report('A', 'stacked C=(2,), W=(3,)', ok, st)
    # d = 1
    x1 = t3.TuckerTensorTrain.randn((7,), (3,), (1, 1))
    for label, idx in (('d=1 (5,)', (5,)), ('d=1 [array]', [np.array([0, 6, -1])])):
        st, val = outcome(lambda: x1.entries(idx))
        ok = st == 'ok' and np.allclose(val, x1.to_dense()[tuple(idx)])
        report('A', label, ok, st)
    st, val = outcome(lambda: x1.entries(np.array([5])))
    report('A', 'd=1 one array refused', st == 'TypeError', '%s: %s' % (st, val))
    # refusals at the frontend (check_index first)
    bad = {
        'one array (d,)+W': (np.array([[0, 1], [1, 2], [2, 3]]), 'TypeError'),
        'one array (d,)': (np.array([3, 1, 2]), 'TypeError'),
        'one 0-d array': (np.array(3), 'TypeError'),
        'a generator': ((i for i in (3, 1, 2)), 'TypeError'),
        'd-1 members': ((3, 1), 'ValueError'),
        'd+1 members': ((3, 1, 2, 0), 'ValueError'),
        'a float member': ((3.0, 1, 2), 'ValueError'),
        'a bool member': ((True, 0, 1), 'ValueError'),
        'members of two shapes (3,),(1,)': ((np.array([0, 1, 2]), np.array([1]), np.array([0, 1, 2])), 'ValueError'),
        'members () and (2,)': ((0, np.array([1, 2]), 3), 'ValueError'),
        'out of range (numpy)': ((4, 1, 2), 'IndexError'),
        'below -N (numpy)': ((-5, 1, 2), 'IndexError'),
        'a string member': (('a', 1, 2), 'ValueError'),
        'None': (None, 'TypeError'),
    }
    for label, (idx, want) in bad.items():
        st, msg = outcome(lambda: x.entries(idx))
        report('A', 'refuse: ' + label, st == want, '%s: %s' % (st, msg))
    # jax: jit with a tuple of traced members; a jax array refused; out-of-range clamps (documented)
    try:
        import jax
        import jax.numpy as jnp
        xj = x.to_jax()
        idx = tuple(jnp.asarray(rng.integers(0, N, (4,))) for N in SHAPE)
        st, val = outcome(lambda: jax.jit(lambda a, i: a.entries(i))(xj, idx))
        report('A', 'jit, tuple of traced members', st == 'ok' and np.allclose(val, T[tuple(np.asarray(i) for i in idx)],
                                                                                  atol=1e-5), st)
        st, val = outcome(lambda: jax.jit(lambda a, i: a.entries(i))(xj, list(idx)))
        report('A', 'jit, list of traced members', st == 'ok', st)
        st, msg = outcome(lambda: xj.entries(jnp.stack(idx)))
        report('A', 'refuse: one jax array', st == 'TypeError', '%s: %s' % (st, msg))
        st, val = outcome(lambda: jax.jit(lambda a: a.entries((1, 2, 3)))(xj))
        report('A', 'jit, Python ints (the doctest)', st == 'ok' and np.allclose(val, T[1, 2, 3], atol=1e-5), st)
        g = outcome(lambda: jax.grad(lambda a: a.entries((1, 2, 3)))(xj))
        report('A', 'grad through a tuple of ints', g[0] == 'ok', g[0])
    except ImportError:
        report('A', 'jax', True, 'absent: skipped')

if 'B' in SECTIONS:
    # the backend face, no checker in front: what the engine itself does
    cases = {
        'members of two shapes (3,),(1,)': (np.array([0, 1, 2]), np.array([1]), np.array([0, 1, 2])),
        'members of two shapes (1,),(3,)': (np.array([1]), np.array([0, 1, 2]), np.array([0, 1, 2])),
        'a bool member (True,0,1)': (True, 0, 1),
        'a float member (3.0,1,2)': (3.0, 1, 2),
        'd-1 members': (3, 1),
        'one array (d,)+W': np.array([[0, 1], [1, 2], [2, 3]]),
    }
    for label, idx in cases.items():
        st, val = outcome(lambda: bentries.t3_entries(x.data, idx))
        what = '%s: %s' % (st, val if st != 'ok' else 'shape %s' % (np.shape(val),))
        if st == 'ok':
            try:
                ref = loop_entries(T, idx, np.broadcast_shapes(*[np.shape(m) for m in idx]), ())
                what += ', equals the broadcast loop' if np.allclose(val, ref) else ', NOT the broadcast loop'
            except Exception as e:                              # noqa: BLE001
                what += ' (no loop reference: %s)' % type(e).__name__
        report('B', 't3_entries: ' + label, st != 'ok', what)
    # the frame route and the corewise transpose with a bad member: same engine, same question
    st, val = outcome(lambda: bentries.t3_entries_corewise_transpose(
        x.data, (np.array([0, 1, 2]), np.array([1]), np.array([0, 1, 2])), np.ones(3)))
    report('B', 'corewise_transpose: members of two shapes', st != 'ok', st)
    # the dense twin and the one-hot on the same mixed shapes
    st, val = outcome(lambda: bentries.dense_entries(T, (np.array([0, 1, 2]), np.array([1]), np.array([0, 1, 2]))))
    report('B', 'dense_entries: members of two shapes', st != 'ok', '%s: %s' % (st, val if st != 'ok' else ''))
    st, val = outcome(lambda: bentries.dense_entries(T, (True, 0, 1)))
    report('B', 'dense_entries: a bool member', st != 'ok', '%s: %s' % (st, val if st != 'ok' else np.shape(val)))
    st, val = outcome(lambda: jets.index_to_one_hot((True, 0, 1), SHAPE))
    report('B', 'index_to_one_hot: a bool member', st != 'ok', '%s: %s' % (st, val if st != 'ok' else ''))
    st, val = outcome(lambda: bentries.t3_entries_ambient_transpose((0, np.array([1, 2]), 3), SHAPE, np.ones(2)))
    report('B', 'ambient transpose: members () and (2,)', st != 'ok', '%s: %s' % (st, val if st != 'ok' else ''))

if 'C' in SECTIONS:
    rng = np.random.default_rng(2)
    for W in ((), (4,), (2, 3)):
        idx = tuple(rng.integers(0, N, W) if W else int(rng.integers(0, N)) for N in SHAPE)
        y = np.asarray(loop_entries(T, idx, W, ()))
        for form, sample in (('tuple', idx), ('list', list(idx)), ('lists', [np.asarray(m).tolist() for m in idx]),
                             ('packed', packing.pack_index(idx))):
            b = bfit.LeastSquaresBatch('entries', (), sample, y)
            st, n = outcome(lambda: b.n_measurements)
            report('C', 'n_measurements %s W=%s' % (form, W), st == 'ok' and n == int(np.prod(W)), '%s %s' % (st, n))
            st, msg = outcome(lambda: b.check(SHAPE))
            want = 'TypeError' if form == 'packed' else 'ok'
            report('C', 'check %s W=%s' % (form, W), st == want, '%s %s' % (st, msg if st != 'ok' else ''))
            draw = np.array([0, n - 1, 0]) if isinstance(n, int) and n > 0 else np.array([0])
            st, sub = outcome(lambda: b.take(draw))
            if st == 'ok':
                flat = [np.ravel(np.broadcast_to(np.asarray(m), W)) for m in idx]
                expect = tuple(f[draw] for f in flat)
                got = sub.sample if form != 'packed' else tuple(sub.sample)
                ok = all(np.array_equal(np.asarray(a), b2) for a, b2 in zip(got, expect)) and \
                    np.allclose(sub.y, np.ravel(y)[draw])
                kind = type(sub.sample).__name__
                report('C', 'take %s W=%s' % (form, W), ok and (kind == 'tuple' or form == 'packed'),
                       'returned a %s' % kind)
            else:
                report('C', 'take %s W=%s' % (form, W), False, '%s %s' % (st, sub))
        pb = ufit.pack_batch(bfit.LeastSquaresBatch('entries', (), idx, y))
        report('C', 'pack_batch W=%s' % (W,), np.array_equal(pb.sample, np.stack([np.asarray(m) for m in idx])),
               'shape %s' % (np.shape(pb.sample),))
        pb2 = ufit.pack_batch(pb)
        report('C', 'pack_batch of packed W=%s keeps it' % (W,), pb2.sample is pb.sample, '')
        # take on the packed batch equals take on the ragged one
        if W:
            draw = np.array([1, 0, 1])
            a = bfit.LeastSquaresBatch('entries', (), idx, y).take(draw)
            b2 = pb.take(draw)
            report('C', 'take ragged == take packed W=%s' % (W,),
                   np.array_equal(packing.pack_index(a.sample), b2.sample) and np.allclose(a.y, b2.y), '')

if 'D' in SECTIONS:
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_manifold as ut3m
    import t3toolbox.optimizers as topt
    from t3toolbox.fitting import LeastSquaresOracle, LeastSquaresBatch
    rng = np.random.default_rng(3)
    xt = t3.TuckerTensorTrain.randn(SHAPE, TR, RR)
    W = (60,)
    idx = tuple(rng.integers(0, N, W) for N in SHAPE)
    y = xt.entries(idx)
    x0 = t3.TuckerTensorTrain.randn(SHAPE, TR, RR) * 0.0 if False else t3.TuckerTensorTrain.randn(SHAPE, TR, RR)
    ux0 = t3.UniformTuckerTensorTrain.from_t3(x0)
    res = {}
    for label, geom, start, batch in (
            ('ragged new form, tuple', t3m.MANIFOLD, x0, LeastSquaresBatch('entries', (), idx, y)),
            ('uniform new form, tuple', ut3m.UNIFORM_MANIFOLD, ux0, LeastSquaresBatch('entries', (), idx, y)),
            ('uniform new form, packed', ut3m.UNIFORM_MANIFOLD, ux0,
             LeastSquaresBatch('entries', (), packing.pack_index(idx), y)),
            ('ragged new form, packed (refused)', t3m.MANIFOLD, x0,
             LeastSquaresBatch('entries', (), packing.pack_index(idx), y))):
        st, out = outcome(lambda: topt.gradient_descent(geom, LeastSquaresOracle(), batch, start, n_iter=3))
        res[label] = out
        if 'refused' in label:
            report('D', label, st == 'TypeError', '%s: %s' % (st, out))
        else:
            report('D', label, st == 'ok', st if st != 'ok' else 'f=%s' % (out[1].get('f', out[1].get('history', ''))
                                                                       if False else 'ran'))
    # the translation: old entries sample as an array, a nested list, a tuple; ragged and uniform x0
    old = np.stack(idx)
    for label, start, geom in (('ragged', x0, t3m.MANIFOLD), ('uniform', ux0, ut3m.UNIFORM_MANIFOLD)):
        outs = {}
        for form, sample in (('array', old), ('nested list', old.tolist()), ('tuple', idx)):
            st, out = outcome(lambda: topt.gradient_descent(geom, 'entries', sample, y, start, n_iter=3))
            outs[form] = out if st == 'ok' else None
            report('D', 'translation %s %s' % (label, form), st == 'ok', st if st != 'ok' else '')
        if all(v is not None for v in outs.values()):
            dense = [np.asarray(o[0].to_dense() if hasattr(o[0], 'to_dense') else o[0]) for o in outs.values()]
            report('D', 'translation %s: three forms the same tensor' % label,
                   all(np.array_equal(dense[0], d_) for d_ in dense[1:]), '')
    # new form against the translation, uniform: the same tensor
    a, b = res.get('uniform new form, tuple'), res.get('uniform new form, packed')
    if isinstance(a, tuple) and isinstance(b, tuple):
        report('D', 'uniform tuple == packed (bitwise)', np.array_equal(a[0].to_dense(), b[0].to_dense()), '')
    # entries_derivatives in the old form
    pp = [rng.standard_normal(W + (N,)) for N in SHAPE]
    yd = np.stack([y, rng.standard_normal(W)])
    st, out = outcome(lambda: topt.gradient_descent(t3m.MANIFOLD, 'entries_derivatives', (old, pp), yd, x0,
                                                    order=1, n_iter=2))
    report('D', 'translation entries_derivatives, array index', st == 'ok', st if st != 'ok' else '')

if 'E' in SECTIONS:
    import t3toolbox.manifold as t3m
    ux = t3.UniformTuckerTensorTrain.from_t3(x)
    uframe = t3m.MANIFOLD.frame(x)
    import t3toolbox.uniform_manifold as ut3m
    uf = ut3m.UNIFORM_MANIFOLD.frame(ux).data
    ww_p = packing.pack_vectors([np.ones((2, N)) for N in SHAPE])
    idx_p = np.array([[0, 1], [1, 2], [2, 3]])
    for mod in (bprobing, bapply, bentries):
        for name in mod.__all__:
            if 'ambient' in name or name.startswith('dense_'):
                continue
            f = getattr(mod, name)
            obj = uf if name.startswith('tv_') else ux.data
            sample = idx_p if mod is bentries else ww_p
            st, msg = outcome(lambda: f(obj, sample, *([None] * 0)))
            report('E', '%s(uniform)' % name, st == 'TypeError' and ('u' + name) in msg, '%s: %s' % (st, msg))

if 'F' in SECTIONS:
    ww = [np.ones((2, N)) for N in SHAPE]
    frame = t3.manifold.MANIFOLD.frame(x).data if hasattr(t3, 'manifold') else None
    import t3toolbox.backend.sampling_variables as sv
    rows = [
        ('engine ragged, packed ww', lambda: sv.sampling_variables('probe', x.data, packing.pack_vectors(ww), ('z',)),
         'TypeError'),
        ('engine ragged, array index', lambda: sv.sampling_variables('entries', x.data, np.zeros((3, 2), int), ('z',)),
         'TypeError'),
        ('engine ragged, mode-leading y', lambda: sv.sampling_variables(
            'probe', x.data, ww, ('r',), y=packing.pack_vectors([np.ones((2, N)) for N in SHAPE])), 'TypeError'),
        ('engine ragged, d-1 index members', lambda: sv.sampling_variables('entries', x.data, (1, 2), ('z',)),
         'ValueError'),
        ('engine ragged, apply y a tuple', lambda: sv.sampling_variables('apply', x.data, ww, ('r',),
                                                                         y=(np.ones(2),)), 'TypeError'),
        ('t3_probe_ambient_transpose, packed ww', lambda: bprobing.t3_probe_ambient_transpose(
            packing.pack_vectors(ww), [np.ones((2, N)) for N in SHAPE]), 'TypeError'),
        ('t3_apply_ambient_transpose, packed ww', lambda: bapply.t3_apply_ambient_transpose(
            packing.pack_vectors(ww), np.ones(2)), 'TypeError'),
        ('dense_probe, packed ww', lambda: bprobing.dense_probe(T, packing.pack_vectors(ww)), 'TypeError'),
        ('dense_apply, packed ww', lambda: bapply.dense_apply(T, packing.pack_vectors(ww)), 'TypeError'),
        ('dense_entries, array', lambda: bentries.dense_entries(T, np.zeros((3, 2), int)), 'TypeError'),
        ('index_to_one_hot, array', lambda: jets.index_to_one_hot(np.zeros((3, 2), int), SHAPE), 'TypeError'),
        ('index_to_one_hot, d-1', lambda: jets.index_to_one_hot((0, 1), SHAPE), 'ValueError'),
        ('batch.check, probe y packed', lambda: bfit.LeastSquaresBatch('probe', (), ww, packing.pack_vectors(
            [np.ones((2, N)) for N in SHAPE])).check(SHAPE), 'TypeError'),
        ('x.probe(packed ww)', lambda: x.probe(packing.pack_vectors(ww)), 'TypeError'),
        ('x.apply(packed ww)', lambda: x.apply(packing.pack_vectors(ww)), 'TypeError'),
    ]
    for label, f, want in rows:
        st, msg = outcome(f)
        report('F', label, st == want, '%s: %s' % (st, msg))

print('\n%d cases, %d as expected, %d UNEXPECTED' % (len(RESULTS), sum(RESULTS), len(RESULTS) - sum(RESULTS)))
