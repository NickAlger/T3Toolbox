"""First call of the engine on a ragged frame as the number of modes grows: one compiled program against operation by operation.
python dsweep.py KIND D MODE   (MODE: compiled | eager)."""
import collections, sys, time
import numpy as np, jax, jax.numpy as jnp, jax.monitoring as mon
jax.config.update('jax_enable_x64', True)
import t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m
import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox.backend.sampling.jets import affine_jet
kind, d, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ev = collections.Counter(); sec = collections.Counter()
def L(n, dur, **k): ev[n.rsplit('/', 1)[-1]] += 1; sec[n.rsplit('/', 1)[-1]] += dur
mon.register_event_duration_secs_listener(L)
B = lambda: (sum(v for k, v in ev.items() if 'backend_compile' in k), sum(v for k, v in sec.items() if 'backend_compile' in k),
             sum(v for k, v in sec.items() if 'trac' in k or 'jaxpr' in k))
N, r, W = 20, 4, 500
order = () if kind == 'apply' else (1,)
np.random.seed(0); rng = np.random.default_rng(0)
x = t3.TuckerTensorTrain.randn((N,) * d, (r,) * d, (1,) + (r,) * (d - 1) + (1,))
x = x * (1.0 / float(x.norm()))
ww = [rng.standard_normal((W, N)) / np.sqrt(N) for _ in range(d)]
if order: ww = list(affine_jet(ww, [rng.standard_normal((W, N)) / np.sqrt(N) for _ in range(d)]))
F = tuple(n + 1 for n in order)
y = [rng.standard_normal(F + (W, N)) for _ in range(d)] if kind == 'probe' else rng.standard_normal(F + (W,))
p = t3m.MANIFOLD.base_point(x)
J = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
fr, ce = J(tuple(p.frame.data[:4])), J(tuple(p.centers.data if hasattr(p.centers, 'data') else p.centers))
ww, y = J(tuple(ww)), J(y)
jax.clear_caches()
def call():
    out = sv.sampling_variables(kind, fr, ww, ('f', 'g'), order=order, y=y, centers=ce)
    jax.block_until_ready(jax.tree_util.tree_leaves(out)); return out
def timed():
    b = B(); t = time.perf_counter(); call(); w = time.perf_counter() - t; a = B()
    t = time.perf_counter()
    for _ in range(5): call()
    return a[0] - b[0], a[1] - b[1], w, 1e3 * (time.perf_counter() - t) / 5
if mode == 'eager':
    with jax.disable_jit():
        res = timed()
else:
    res = timed()
print('%-5s d %3d %-8s compiles %4d  compile %7.2f s  first call %7.2f s  warm %8.2f ms' % ((kind, d, mode) + res), flush=True)
