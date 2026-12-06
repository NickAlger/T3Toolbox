"""K4 reviewer: the jit cache key of the frontend's new objects (PackedVectors, the frontend batch).

    PYTHONPATH=<tree> python -B k4_jit_cache.py [--mode today|k4]

Counts traces with a Python side effect inside the jitted function (it runs once per compilation):
  1. ux.probe under jit, a second sample of the same sizes (new object, new values): no new trace;
  2. a PackedVectors of other mode sizes and the same array shape: a new trace (the sizes are the key), and a wrong
     size refused at trace time (the frontend's check of two static tuples runs under jit);
  3. the output of a jitted probe is a PackedVectors carrying the point's mode sizes;
  4. the frontend batch through jit: two packed batches of the same sizes, one trace; a jitted local-model action
     with a second batch of the same sizes, one trace;
  5. jax.grad through a PackedVectors argument returns a PackedVectors whose padding gradient is zero.
--mode today runs 1 with bare arrays (validates the counter); the rest need the class (N/A).
"""
import sys
import warnings

import numpy as np

import t3toolbox
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.fitting as fitting

warnings.simplefilter('ignore')
import jax                                                     # noqa: E402
import jax.numpy as jnp                                        # noqa: E402

MODE = sys.argv[sys.argv.index('--mode') + 1] if '--mode' in sys.argv else 'today'
PV = getattr(t3toolbox, 'PackedVectors', None) or getattr(ut3, 'PackedVectors', None)
np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
ww1 = [np.random.randn(3, n) for n in x.shape]
ww2 = [np.random.randn(3, n) for n in x.shape]
from t3toolbox.backend.packing import pack_vectors           # noqa: E402
results = []


def check(name, ok, detail=''):
    results.append((name, ok))
    print('%-4s %-70s %s' % ('ok' if ok else 'FAIL', name, detail))


traces = [0]


def probe(u, s):
    traces[0] += 1
    return u.probe(s)


jp = jax.jit(probe)
if MODE == 'today':
    jp(ux, pack_vectors(ww1)), jp(ux, pack_vectors(ww2))
    check('1. bare arrays, same shape: one trace (the counter works)', traces[0] == 1, 'traces=%d' % traces[0])
    print('the rest: N/A without PackedVectors')
    sys.exit(0)

p1, p2 = PV.pack(ww1), PV.pack(ww2)
jp(ux, p1)
out = jp(ux, p2)
check('1. a second PackedVectors of the same sizes: no new trace', traces[0] == 1, 'traces=%d' % traces[0])
check('3. the jitted output is a PackedVectors of the point\'s mode sizes',
      isinstance(out, PV) and out.mode_sizes == tuple(ux.shape), repr(type(out)))
seen = [0]


def body(p):
    seen[0] += 1
    return p.array * 2.0


jb = jax.jit(body)
jb(p1)
jb(PV(p1.array, (4, 5, 5)))
check('2. other mode sizes, same array shape: a new trace', seen[0] == 2, 'traces=%d' % seen[0])
try:
    jp(ux, PV(p1.array, (4, 5, 5)))
    check('2. a wrong size refused under jit', False, 'accepted')
except ValueError as e:
    check('2. a wrong size refused under jit (ValueError)', True, str(e)[:60])
FB = fitting.LeastSquaresBatch
y1 = [np.random.randn(3, n) for n in x.shape]
b1, b2 = FB('probe', (), ww1, y1).pack(), FB('probe', (), ww2, y1).pack()
nb = [0]


def bt(b):
    nb[0] += 1
    return b.sample.array.sum() + b.y.array.sum()


jbt = jax.jit(bt)
jbt(b1), jbt(b2)
check('4. two packed frontend batches of the same sizes: one trace', nb[0] == 1, 'traces=%d' % nb[0])
oracle = fitting.LeastSquaresOracle()
m1 = fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, b1, ux)
m2 = fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, b2, ux)
nh = [0]


def hv(m, p):
    nh[0] += 1
    return m.gn_hessian(p)


jh = jax.jit(hv)
p = ut3m.UNIFORM_MANIFOLD.randn(m1.frame)
from t3toolbox import safety                                 # noqa: E402
with safety.unsafe():
    jh(m1, p), jh(m2, p)
check('4. a jitted gn_hessian over two models of same-size batches: one trace', nh[0] == 1, 'traces=%d' % nh[0])
pj = PV(jnp.asarray(p1.array), p1.mode_sizes)
g = jax.grad(lambda q: jnp.sum(ux.probe(q).array ** 2))(pj)
pad_zero = all(not np.any(np.asarray(g.array)[i, ..., n:]) for i, n in enumerate(ux.shape))
check('5. grad through a PackedVectors: a PackedVectors, padding gradient zero', isinstance(g, PV) and pad_zero)
print('%d checks, %d failing' % (len(results), sum(not ok for _, ok in results)))
