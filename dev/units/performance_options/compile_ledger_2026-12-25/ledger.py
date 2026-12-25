"""python ledger.py LAYOUT [compiled 1/0] [case small|many]"""
import sys, time, re, collections, logging, traceback, os
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting, t3toolbox.optimizers as optimizers
layout, compiled, case = sys.argv[1], bool(int(sys.argv[2])), sys.argv[3]
hess = sys.argv[4] if len(sys.argv) > 4 else 'gauss_newton'
d, N, true, W, lo, hi, mn = dict(small=(6, 40, 6, 20000, 3, 4, 15), many=(32, 12, 3, 2000, 2, 3, 4))[case]
def ranks(r): return (min(r, N),) * d, (1,) + (r,) * (d - 1) + (1,)
np.random.seed(0); rng = np.random.default_rng(0)
x = t3.TuckerTensorTrain.randn((N,) * d, *ranks(true))
if case == 'small': x = t3.TuckerTensorTrain(tuple(B * (1. + np.arange(N)) ** -2 for B in x.data[0]), x.data[1])
x = x * (1. / float(x.norm()))
ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in (rng.standard_normal((W, N)) for _ in range(d))]
y = np.asarray(x.apply(ww)); y = y + 1e-3 * np.sqrt(np.mean(y ** 2)) * rng.standard_normal(W)
batch = fitting.ApplyBatch((), ww, y)
batch = batch.pack() if layout == 'uniform' else batch
batch = jax.tree_util.tree_map(jnp.asarray, batch)
plan = fitting.Plan(compiled=compiled)
n, s = collections.Counter(), collections.Counter(); names = collections.Counter()
class H(logging.Handler):
    def emit(self, r):
        m = re.match(r'Finished XLA compilation of (.*) in ([\d.e-]+) sec', r.getMessage())
        if m:
            st = [f for f in traceback.extract_stack() if '/t3toolbox/' in f.filename and 'type_patterns' not in f.filename]
            fn = [f.name for f in st]
            i = max([k for k, f in enumerate(fn) if f == 'newton_cg'], default=-1)
            lab = ('frontend: ' if 'prepare_fit' in fn else '') + ' > '.join([f for f in fn[i + 1:] if f[0] != '<' ][:3])
            line = [f.lineno for f in st if f.name == 'newton_cg'][-1:]
            n[lab] += 1; s[lab] += float(m[2]); names[m[1]] += 1
log = logging.getLogger('jax'); log.addHandler(H()); log.propagate = False
jax.config.update('jax_log_compiles', True)
sec = collections.Counter()
jax.monitoring.register_event_duration_secs_listener(lambda e, t, **k: sec.update({e.rsplit('/', 1)[-1]: t}) if 'compile' in e else None)
as_layout = lambda z: (ut3.UniformTuckerTensorTrain.from_t3(z) if layout == 'uniform' else z).to_jax()
def fit(x0):
    t = time.perf_counter()
    x, st = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=mn, use_jit=True, plan=plan, hessian=hess)
    jax.block_until_ready(x.data[:2]); return x, st, time.perf_counter() - t
if case == 'small':
    x, _, w0 = fit(as_layout(t3.TuckerTensorTrain.zeros((N,) * d, *ranks(lo))))
    x = x.to_t3() if layout == 'uniform' else x
    print('level %d: %d compiles, %.1f s wall' % (lo, sum(n.values()), w0))
    x0 = x.to_numpy().resize((N,) * d, *ranks(hi))
else:
    x0 = t3.TuckerTensorTrain.randn((N,) * d, *ranks(3)); x0 = x0 * (1. / float(x0.norm()))
n.clear(); s.clear(); sec.clear(); names.clear()
x0 = as_layout(x0); n.clear(); s.clear(); sec.clear(); names.clear()
_, st, w = fit(x0)
print('== %s compiled=%s %s %s: %d compiles, XLA %.1f s, all compile events %.1f s, wall %.1f s, steps %d, losses %.6e' % (layout, compiled, case, hess, sum(n.values()), sum(s.values()), sum(sec.values()), w, st['newton_steps'], st['losses'][-1]))
for k, c in sorted(n.items(), key=lambda t: -s[t[0]]): print('%4d %6.2f s  %s' % (c, s[k], k))
if case == 'small' and compiled: print(names.most_common(60))
n.clear()
_, st, w = fit(x0); print('second run: %d compiles, wall %.2f s, losses %.6e' % (sum(n.values()), w, st['losses'][-1]))
