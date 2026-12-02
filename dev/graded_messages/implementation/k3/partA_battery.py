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

# The build's extension (plan §4): probe and apply at every public name (backend faces, the dense functions, the
# ambient transposes, the frontend methods of the point and of a tangent), both values of sum_over_samples, a stack C
# and a tangent stack K; the frontend entries methods; jax inputs (eager); the old call form's fits. The probe and
# apply records do not depend on --form (an entries index is the only object K3 changes the form of).
import warnings
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.frame_variations_format as bvf
import t3toolbox.optimizers as topt
from t3toolbox.backend import probing, apply
from t3toolbox.backend.jets import affine_jet

for C in ((), (2,)):
    np.random.seed(2)
    x = t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
    frame, var = t3_orthogonal_representations(x)
    dirs = t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,) + C)      # K = (2,)
    for W in ((), (5,)):
        ww = [np.random.randn(*(W + (n,))) for n in shape]
        pp = [np.random.randn(*(W + (n,))) for n in shape]
        line = affine_jet(ww, pp)
        tag = 'C%s_W%s' % (C, W)
        for name, mod, cz in (('probe', probing, [np.random.randn(*(W + C + (n,))) for n in shape]),
                              ('apply', apply, np.random.randn(*(W + C)))):
            put('%s/t3_%s' % (tag, name), getattr(mod, 't3_' + name)(x, ww))
            put('%s/t3_%s_line' % (tag, name), getattr(mod, 't3_' + name)(x, line, order=(1,)))
            put('%s/tv_%s' % (tag, name), getattr(mod, 'tv_' + name)(frame, var, ww))
            put('%s/%s_corewise_tangent' % (tag, name), getattr(mod, 't3_%s_corewise_tangent' % name)(x, ww, dirs))
            for s in (True, False):
                put('%s/tv_%s_transpose_%s' % (tag, name, s),
                    getattr(mod, 'tv_%s_transpose' % name)(frame, ww, cz, sum_over_samples=s))
                put('%s/%s_corewise_transpose_%s' % (tag, name, s),
                    getattr(mod, 't3_%s_corewise_transpose' % name)(x, ww, cz, sum_over_samples=s))
                put('%s/%s_corewise_hessian_%s' % (tag, name, s),
                    getattr(mod, 't3_%s_corewise_hessian' % name)(x, ww, cz, dirs, sum_over_samples=s))
            if C == ():
                T = t3.TuckerTensorTrain(*x).to_dense()
                put('%s/dense_%s' % (tag, name), getattr(mod, 'dense_' + name)(T, ww))
                for s in (True, False):
                    put('%s/%s_ambient_%s' % (tag, name, s),
                        getattr(mod, 't3_%s_ambient_transpose' % name)(ww, cz, sum_over_samples=s))
        # the frontend methods: the point and a tangent (K = (2,)), probe, apply and entries
        X = t3.TuckerTensorTrain(*x)
        rows = np.stack([np.random.randint(0, n, size=W) for n in shape])
        index = rows if form == 'array' else tuple(rows)
        put(tag + '/x.probe', X.probe(ww))
        put(tag + '/x.apply', X.apply(ww))
        put(tag + '/x.entries', X.entries(index))
        v = t3m.T3Tangent(bvf.T3Frame(*frame), bvf.T3Variations(*var))
        put(tag + '/v.probe', v.probe(ww))
        put(tag + '/v.apply', v.apply(ww))
        put(tag + '/v.entries', v.entries(index))
        if C == ():
            put(tag + '/x.probe_ambient_transpose', t3.TuckerTensorTrain.probe_ambient_transpose(
                ww, [np.random.randn(*(W + (n,))) for n in shape]))
            put(tag + '/x.apply_ambient_transpose', t3.TuckerTensorTrain.apply_ambient_transpose(
                ww, np.random.randn(*W)))
            put(tag + '/x.entries_ambient_transpose', t3.TuckerTensorTrain.entries_ambient_transpose(
                index, shape, np.random.randn(*W)))
# jax, eager (float64 inputs as jax arrays; jax's default dtype rules apply on both trees alike)
try:
    import jax.numpy as jnp
    np.random.seed(3)
    x = t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
    xj = tuple(tuple(jnp.asarray(c) for c in part) for part in x)
    ww = [jnp.asarray(np.random.randn(5, n)) for n in shape]
    rows = np.stack([np.random.randint(0, n, size=5) for n in shape])
    put('jax/t3_probe', probing.t3_probe(xj, ww))
    put('jax/t3_apply', apply.t3_apply(xj, ww))
    put('jax/t3_entries', entries.t3_entries(xj, rows if form == 'array' else tuple(jnp.asarray(r) for r in rows)))
except ImportError:
    pass
# the old call form (2026.5.0's newton_cg(geometry, kind, sample, data, x0)): its index the released (d,)+W array on
# both trees (the translation turns it into its rows); probe and apply untouched
np.random.seed(4)
target = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
x0 = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
rows = np.stack([np.random.randint(0, n, size=40) for n in shape])
ww = [np.random.randn(40, n) for n in shape]
data = {'entries': (rows, target.to_dense()[tuple(rows)]), 'apply': (ww, target.apply(ww)),
        'probe': (ww, target.probe(ww))}
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    for kind, (sample, y) in data.items():
        for layer, geom, start in (('ragged', t3m.MANIFOLD, x0),
                                   ('uniform', ut3m.UNIFORM_MANIFOLD, ut3.UniformTuckerTensorTrain.from_t3(x0))):
            xf, stats = topt.newton_cg(geom, kind, sample, y, start, max_newton=3)
            put('fit/%s_%s/losses' % (kind, layer), np.asarray(stats['losses']))
            put('fit/%s_%s/x' % (kind, layer), np.asarray(xf.to_dense()))
np.savez(out, **rec)
print('%d records written to %s' % (len(rec), out))
