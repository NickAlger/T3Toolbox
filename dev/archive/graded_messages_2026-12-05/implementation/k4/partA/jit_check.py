"""K4 part A: each uniform method given PackedVectors, under jax.jit (traced operands: a stray numpy call on a tracer
would raise), against the eager numpy call (float32 under jit: rtol 1e-4). Also the frontend batch's pack/unpack,
take, data_metric and check paths under jit where they are traceable.

    PYTHONPATH=<tree> python -B jit_check.py
"""
import numpy as np
import jax
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.fitting as fitting
from t3toolbox import PackedVectors

rng = np.random.default_rng(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7)
v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(ux))
dx = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(x.shape, x.tucker_ranks, x.tt_ranks), N=7)
dirs = (dx.data[0], dx.data[1])
ww = PackedVectors.pack([rng.standard_normal((3, n)) for n in x.shape], N=7)
c = PackedVectors.pack([rng.standard_normal((3, n)) for n in x.shape], N=7)
ca = rng.standard_normal(3)
scales = PackedVectors.pack([10.0 ** rng.standard_normal(n) for n in x.shape], N=7)

rows = {
    'probe': lambda u, w, c: u.probe(w),
    'apply': lambda u, w, c: u.apply(w),
    'probe_corewise_transpose': lambda u, w, c: u.probe_corewise_transpose(w, c),
    'apply_corewise_transpose': lambda u, w, c: u.apply_corewise_transpose(w, ca),
    'probe_corewise_tangent': lambda u, w, c: u.probe_corewise_tangent(w, dirs),
    'apply_corewise_tangent': lambda u, w, c: u.apply_corewise_tangent(w, dirs),
    'probe_corewise_hessian': lambda u, w, c: u.probe_corewise_hessian(w, c, dirs),
    'apply_corewise_hessian': lambda u, w, c: u.apply_corewise_hessian(w, ca, dirs),
    'unscale_coordinates': lambda u, w, c: u.unscale_coordinates(scales).data,
}
trows = {
    'UT3Tangent.probe': lambda t, w, c: t.probe(w),
    'UT3Tangent.apply': lambda t, w, c: t.apply(w),
    'UT3Tangent.probe_transpose': lambda t, w, c: ut3m.UT3Tangent.probe_transpose(t.frame, w, c).variations.data,
    'UT3Tangent.apply_transpose': lambda t, w, c: ut3m.UT3Tangent.apply_transpose(t.frame, w, ca).variations.data,
}


def leaves(z):
    return [np.asarray(a) for a in jax.tree_util.tree_leaves(z)]


bad = 0
for table, obj in ((rows, ux), (trows, v)):
    for name, f in table.items():
        eager = f(obj, ww, c)
        jitted = jax.jit(f)(obj, ww, c)
        same_type = isinstance(eager, PackedVectors) == isinstance(jitted, PackedVectors)   # numpy in, jax out
        ok = same_type and all(np.allclose(a, b, rtol=1e-4, atol=1e-4 * (1 + np.abs(b).max()))
                               for a, b in zip(leaves(jitted), leaves(eager)))
        if isinstance(eager, PackedVectors):
            ok = ok and jitted.mode_sizes == eager.mode_sizes
        bad += not ok
        print('%-28s %s  (%s)' % (name, 'ok' if ok else 'DIFFERS', type(jitted).__name__))

batch = fitting.LeastSquaresBatch('probe', (), [rng.standard_normal((5, n)) for n in x.shape],
                                  [rng.standard_normal((5, n)) for n in x.shape]).pack(N=7)
for name, f in (('batch.take', lambda b: b.take(np.array([0, 3]))), ('batch.data_metric', lambda b: b.data_metric(b.y)),
                ('batch.unpack', lambda b: b.unpack()), ('batch.data', lambda b: b.data)):
    eager, jitted = f(batch), jax.jit(f)(batch)
    ok = all(np.allclose(a, b, rtol=1e-4) for a, b in zip(leaves(jitted), leaves(eager)))
    bad += not ok
    print('%-28s %s' % (name, 'ok' if ok else 'DIFFERS'))
print('FAILED: %d' % bad)
