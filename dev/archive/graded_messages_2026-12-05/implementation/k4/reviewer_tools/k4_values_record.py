"""K4 reviewer: a record of the numbers K4 claims not to change, taken on today's tree, to compare with the build.

    PYTHONPATH=<tree> python -B k4_values_record.py record OUT.npz --form today|k4
    python3 k4_values_record.py diff A.npz B.npz

--form bare    (today's tree) the caller packs, bare arrays and pack_batch: a check, before K4, that moving the
               packing to the caller changes no number.
--form today   calls the uniform frontend the way today's tree takes it (ragged samples, ragged batches packed by
               the frontend); --form k4 the way K4's takes it (PackedVectors.pack(...), batch.pack()). The same
               numbers must come out: K4 moves the packing from the engine to the caller (bitwise expected), and the
               fits see the same packed arrays. Probe-type outputs are recorded as their d real modes.
Rows: the 18 uniform frontend sampling methods (W = (3,), a jet row at order (1,), a stacked point C = (2,)); a
uniform local model (f, the gradient, gn_hessian and hessian on a fixed step, the residual, jacobian) for each kind;
newton_cg, gradient_descent, mc_sgd (default draw) and adam on uniform starts, new form; the old call form on a
uniform start (probe, apply, entries, probe_derivatives; packed and ragged arguments); a ragged fit (the frontend
batch on the ragged layer). The diff: per key BITWISE / ROUND (allclose 1e-12) / DIFF / missing.
"""
import sys
import warnings

import numpy as np

warnings.simplefilter('ignore')


def record(out, form):
    import t3toolbox
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_manifold as ut3m
    import t3toolbox.fitting as fitting
    import t3toolbox.optimizers as optimizers
    from t3toolbox import safety
    PV = getattr(t3toolbox, 'PackedVectors', None) or getattr(ut3, 'PackedVectors', None)
    rec = {}
    shape = (4, 5, 6)

    def put(key, value):
        if PV is not None and isinstance(value, PV):
            value = tuple(value.unpack())
        probe_type = ((key.startswith(('probe', 'T.probe')) and 'transpose' not in key and 'hessian' not in key)
                      or (key.startswith('model.probe') and key.endswith(('residual', 'jacobian'))))
        if probe_type and '[' not in key and hasattr(value, 'dtype'):     # a bare packed output: its modes
            value = tuple(value[i, ..., :n] for i, n in enumerate(shape))
        if isinstance(value, (tuple, list)):
            for i, v in enumerate(value):
                put('%s[%d]' % (key, i), v)
        elif hasattr(value, 'variations'):                  # a tangent
            put(key + '.dense', value.to_dense())
        elif hasattr(value, 'tucker_supercore'):
            put(key + '.dense', value.to_dense())
        else:
            rec[key] = np.asarray(value)

    from t3toolbox.backend import packing, uniform_fitting

    def S(vs, order=()):                                      # a uniform sample in this form
        if form == 'bare':                                    # today's packed form: the caller packs, bare arrays
            return packing.pack_vectors(vs, len_P=len(order))
        return PV.pack(vs, order=order) if form == 'k4' else vs

    def B(batch):                                             # a batch for a uniform point in this form
        if form == 'bare':
            return uniform_fitting.pack_batch(batch)
        return batch.pack() if form == 'k4' else batch

    np.random.seed(0)
    shape = (4, 5, 6)
    x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
    ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    ww = tuple(np.random.randn(3, n) for n in shape)
    pp = tuple(np.random.randn(3, n) for n in shape)
    cc = tuple(np.random.randn(3, n) for n in shape)
    ca = np.random.randn(3)
    idx = np.stack([np.random.randint(0, n, 3) for n in shape])
    dirs = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))).data[:2]
    jet = fitting.affine_jet(ww, pp)
    put('probe', ux.probe(S(ww)))
    put('probe.jet', ux.probe(S(jet, (1,)), (1,)))
    put('apply', ux.apply(S(ww)))
    put('apply.jet', ux.apply(S(jet, (1,)), (1,)))
    put('entries', ux.entries(idx))
    put('probe_corewise_tangent', ux.probe_corewise_tangent(S(ww), dirs))
    put('apply_corewise_tangent', ux.apply_corewise_tangent(S(ww), dirs))
    put('entries_corewise_tangent', ux.entries_corewise_tangent(idx, dirs))
    put('probe_corewise_transpose', ux.probe_corewise_transpose(S(ww), S(cc)))
    put('apply_corewise_transpose', ux.apply_corewise_transpose(S(ww), ca))
    put('entries_corewise_transpose', ux.entries_corewise_transpose(idx, ca))
    put('probe_corewise_hessian', ux.probe_corewise_hessian(S(ww), S(cc), dirs))
    put('apply_corewise_hessian', ux.apply_corewise_hessian(S(ww), ca, dirs))
    put('entries_corewise_hessian', ux.entries_corewise_hessian(idx, ca, dirs))
    uxs = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1),
                                                                          stack_shape=(2,)))
    put('probe.C2', uxs.probe(S(ww)))
    frame = ut3m.UNIFORM_MANIFOLD.frame(ux)
    v = ut3m.UNIFORM_MANIFOLD.randn(frame)
    put('T.probe', v.probe(S(ww)))
    put('T.apply', v.apply(S(ww)))
    put('T.entries', v.entries(idx))
    put('T.probe_transpose', ut3m.UT3Tangent.probe_transpose(frame, S(ww), S(cc)))
    put('T.apply_transpose', ut3m.UT3Tangent.apply_transpose(frame, S(ww), ca))
    put('T.entries_transpose', ut3m.UT3Tangent.entries_transpose(frame, idx, ca))
    scales = tuple(10.0 ** np.random.randn(n) for n in shape)
    put('unscale', ux.unscale_coordinates(S(scales)) if form == 'k4' else ux.unscale_coordinates(scales))
    # ---- local models and fits
    np.random.seed(1)
    target = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
    x0 = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
    ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0)
    wt = tuple(np.random.randn(40, n) for n in shape)
    pt = tuple(np.random.randn(40, n) for n in shape)
    it = tuple(np.random.randint(0, n, 60) for n in shape)
    jt = fitting.affine_jet(wt, pt)
    FB = fitting.LeastSquaresBatch
    batches = {'probe': FB('probe', (), wt, target.probe(wt), block_weight=np.array([1.0, 2.0, 0.5])),
               'probe.jet': FB('probe', (1,), jt, target.probe(jt, (1,))),
               'apply': FB('apply', (), wt, target.apply(wt)),
               'entries': FB('entries', (), it, target.entries(it))}
    oracle = fitting.LeastSquaresOracle()
    for kind, batch in batches.items():
        m = fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, B(batch), ux0, hessian='exact')
        np.random.seed(7)
        p = ut3m.UNIFORM_MANIFOLD.randn(m.frame)
        put('model.%s.f' % kind, m.objective_value)
        put('model.%s.g' % kind, m.gradient)
        put('model.%s.gn_hessian' % kind, m.gn_hessian(p))
        put('model.%s.hessian' % kind, m.hessian(p))
        put('model.%s.residual' % kind, m.residual)
        put('model.%s.jacobian' % kind, m.jacobian(p))
        _, stats = optimizers.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, B(batch), ux0, max_newton=3)
        put('newton_cg.%s.losses' % kind, stats['losses'])
    _, stats = optimizers.gradient_descent(ut3m.UNIFORM_MANIFOLD, oracle, B(batches['apply']), ux0, n_iter=3)
    put('gradient_descent.losses', stats['losses'])
    _, stats = optimizers.mc_sgd(ut3m.UNIFORM_MANIFOLD, oracle, B(batches['probe']), ux0,
                                 np.random.default_rng(3), 10, max_iter=3)
    put('mc_sgd.losses', stats['losses'])
    _, stats = optimizers.adam(ut3m.UNIFORM_COREWISE, oracle, B(batches['apply']), ux0, np.random.default_rng(3), 10,
                               max_iter=3)
    put('adam.losses', stats['losses'])
    vb = FB('probe', (), tuple(w[:10] for w in wt), tuple(z[:10] for z in target.probe(wt)))
    _, stats = optimizers.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, B(batches['probe']), ux0, max_newton=2,
                                    val_batch=B(vb), verbose=False)
    put('newton_cg.val.losses', stats['losses'])
    # ---- the old call form on a uniform start (the same call in both forms)
    yp = target.probe(wt)
    N = ux0.N
    pad = lambda vs: np.stack([np.pad(v, [(0, 0)] * (v.ndim - 1) + [(0, N - v.shape[-1])]) for v in vs])  # noqa
    for name, args in (('probe', ('probe', wt, yp)), ('probe.packed', ('probe', pad(wt), pad(yp))),
                       ('apply', ('apply', wt, target.apply(wt))), ('entries', ('entries', np.stack(it),
                                                                               target.entries(it)))):
        _, stats = optimizers.newton_cg(ut3m.UNIFORM_MANIFOLD, *args, ux0, max_newton=3)
        put('old.%s.losses' % name, stats['losses'])
    yd = [np.stack([a, a]) for a in yp]
    _, stats = optimizers.newton_cg(ut3m.UNIFORM_MANIFOLD, 'probe_derivatives', (wt, pt), yd, ux0, order=1,
                                    max_newton=2, weight=np.array([1.0, 0.5]))
    put('old.probe_derivatives.losses', stats['losses'])
    # ---- the ragged layer (the frontend batch there)
    _, stats = optimizers.newton_cg(t3m.MANIFOLD, oracle, batches['probe'], x0, max_newton=3)
    put('ragged.newton_cg.losses', stats['losses'])
    m = fitting.local_model(t3m.MANIFOLD, oracle, batches['probe'], x0)
    put('ragged.model.g', m.gradient)
    np.savez_compressed(out, **rec)
    print('%d arrays recorded to %s (form %s)' % (len(rec), out, form))


def diff(a, b):
    A, Bz = np.load(a), np.load(b)
    keys = sorted(set(A.files) | set(Bz.files))
    counts = {'BITWISE': 0, 'ROUND': 0, 'DIFF': 0, 'MISSING': 0}
    for k in keys:
        if k not in A.files or k not in Bz.files:
            counts['MISSING'] += 1
            print('MISSING %s (in %s only)' % (k, 'A' if k in A.files else 'B'))
            continue
        u, w = A[k], Bz[k]
        if u.shape == w.shape and u.dtype == w.dtype and np.array_equal(u, w, equal_nan=True):
            counts['BITWISE'] += 1
        elif u.shape == w.shape and np.allclose(u, w, rtol=1e-12, atol=1e-14, equal_nan=True):
            counts['ROUND'] += 1
            print('ROUND   %s  max |d| %.1e' % (k, float(np.max(np.abs(u - w)))))
        else:
            counts['DIFF'] += 1
            print('DIFF    %s  %s %s vs %s %s' % (k, u.shape, u.dtype, w.shape, w.dtype))
    print(counts)


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        record(sys.argv[2], sys.argv[sys.argv.index('--form') + 1] if '--form' in sys.argv else 'today')
    else:
        diff(sys.argv[2], sys.argv[3])
