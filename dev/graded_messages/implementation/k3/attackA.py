"""Part A's attack: what each backend path that reads an index does with the cases decision 100 and round 2 name,
and a few the design does not. PYTHONPATH=<tree> python -B attackA.py"""
import dataclasses as dc
import numpy as np
import jax
import jax.numpy as jnp
import t3toolbox as t3
from t3toolbox.backend import entries, jets, packing
from t3toolbox.backend import sampling_definitions as sdef
from t3toolbox.backend.fitting import LeastSquaresBatch
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations

np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
T = x.to_dense()
frame, var = t3_orthogonal_representations(x.data)


def run(label, f):
    try:
        out = f()
        print('%-58s RAN %s' % (label, getattr(out, 'shape', type(out).__name__)))
    except Exception as e:
        print('%-58s %s: %s' % (label, type(e).__name__, str(e)[:150]))


cases = {'empty ()': (), 'empty []': [], 'd-1': ([0], [1]), 'd+1': ([0], [1], [2], [3]),
         'one array': np.array([[0], [1], [2]]), 'two shapes': ([0, 1], [1], [0, 1]), 'bool': (True, 0, 1),
         'float': (0.5, 1, 2), 'generator': (i for i in [0, 1, 2]), 'None': None}
paths = {
    't3_entries': lambda b: entries.t3_entries(x.data, b),
    'tv_entries_transpose': lambda b: entries.tv_entries_transpose(frame, b, np.ones(())),
    'dense_entries': lambda b: entries.dense_entries(T, b),
    'ambient': lambda b: entries.t3_entries_ambient_transpose(b, x.shape, 1.0),
    'index_to_one_hot': lambda b: jets.index_to_one_hot(b, x.shape),
    'sdef.z': lambda b: sdef.z('entries', frame, b),
    'check_index': lambda b: packing.check_index(b, x.shape),
    'x.entries': lambda b: x.entries(b),
    'batch.n_measurements': lambda b: LeastSquaresBatch('entries', (), b, None).n_measurements,
}
for name, case in cases.items():
    for pname, p in paths.items():
        c = (i for i in [0, 1, 2]) if name == 'generator' else case
        run('%s | %s' % (name, pname), lambda: p(c))

print('--- B3 / minor 1: a list member under jit')
xj = x.to_jax()
run('jit x.entries list members', lambda: jax.jit(lambda a, i: a.entries(i))(xj, [[0, 1], [1, 2], [2, 3]]))
batch = LeastSquaresBatch('entries', (), ([0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]), np.zeros(4))
run('jit batch.take list members', lambda: jax.jit(lambda b, i: b.take(i).sample)(batch, jnp.array([0, 2])))
run('jit batch.n_measurements list members', lambda: jax.jit(lambda b: b.n_measurements + 0 * b.y.sum())(batch))
run('eager take list members', lambda: batch.take(np.array([0, 2])).sample)

print('--- uniform until K4')
ux = t3.UniformTuckerTensorTrain.from_t3(x)
run('ux.entries tuple', lambda: ux.entries((1, 2, 3)))
run('ux.entries array', lambda: ux.entries(np.array([[1, 0], [2, 1], [3, 2]])))
run('ux.entries list of lists', lambda: ux.entries([[1, 0], [2, 1], [3, 2]]))
run('ux.entries ()', lambda: ux.entries(()))
run('ux.entries np.array(5) 0-d', lambda: ux.entries(np.array(5)))
run('w wanted on uniform entries', lambda: __import__('t3toolbox.backend.ut3_sampling', fromlist=['_']))
from t3toolbox.backend import sampling_variables as sv
run("sv uniform entries want w", lambda: sv.sampling_variables('entries', ux.data, np.array([[1, 0], [2, 1], [3, 2]]), ('w',))[0].shape)
run("sv ragged entries want w", lambda: [a.shape for a in sv.sampling_variables('entries', x.data, ([1, 0], [2, 1], [3, 2]), ('w',))[0]])

print('--- the reference: a probe y as one array; a packed sample')
ww = [np.random.randn(3, N) for N in x.shape]
y = [np.random.randn(3, N) for N in x.shape]
run('sdef.r probe, y ragged', lambda: sdef.r('probe', frame, ww, y=y))
yp = np.stack([np.random.randn(3, 6)] * 3)
ww6 = [np.random.randn(3, 6) for N in x.shape]
x6 = t3.TuckerTensorTrain.randn((6, 6, 6), (2, 3, 2), (1, 2, 2, 1))
f6, _ = t3_orthogonal_representations(x6.data)
run('sdef.r probe, y one array (mode-leading)', lambda: sdef.r('probe', f6, ww6, y=yp))
run('engine probe r, y one array, ragged', lambda: sv.sampling_variables('probe', f6, ww6, ('r',), y=yp))
run('sdef.r apply, y tuple', lambda: sdef.r('apply', frame, ww, y=(np.zeros(3),)))
run('engine apply r, y tuple', lambda: sv.sampling_variables('apply', frame, ww, ('r',), y=(np.zeros(3),)))

print('--- old call form (translation)')
from t3toolbox.optimizers import gradient_descent
for label, s in (('array', np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])), ('nested list', [[0, 1, 2], [1, 2, 3], [2, 3, 4]]),
                 ('tuple', (np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([2, 3, 4]))), ('(d,) array W=()', np.array([0, 1, 2]))):
    run('old form entries %s' % label, lambda: gradient_descent(t3.MANIFOLD, 'entries', s, np.zeros(np.shape(s[0])), x, n_iter=1)[0].shape)
