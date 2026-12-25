"""The previous model is still alive while newton_cg builds the next one (exact Hessian). CPU is enough.

  JAX_PLATFORMS=cpu python repro_two_models.py [exact|gauss_newton] [ragged|uniform] [1|0: compiled] [1|0: use_jit]
With the garbage collector off, it counts the models alive as each new one starts to be built: 0 is what the comment in newton_cg
("... is freed before the next one is built") and plan_within's account say; a growing count is a reference cycle that waits for the collector.
"""
import gc, sys, weakref
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3, t3toolbox.manifold as t3m
import t3toolbox.fitting as fitting, t3toolbox.optimizers as optimizers, t3toolbox.backend.optimization.fitting as bfit
hessian, layout, compiled, use_jit = (sys.argv[1:5] + ['exact', 'ragged', '1', '1'][len(sys.argv[1:5]):])
np.random.seed(0); d, N, r, W = 4, 8, 2, 500
rand = lambda: t3.TuckerTensorTrain.randn((N,) * d, (r,) * d, (1,) + (r,) * (d - 1) + (1,))
x, ww = rand(), [np.random.randn(W, N) for _ in range(d)]
batch, x0 = fitting.ApplyBatch((), ww, x.apply(ww)), rand()
if layout == 'uniform': batch, x0 = batch.pack(), ut3.UniformTuckerTensorTrain.from_t3(x0)
alive, counts, last, plain = [], [], [None], bfit._local_model_phases
def build(*args, **kw):
    counts.append(sum(a() is not None for a in alive))
    lm = plain(*args, **kw)
    alive.append(weakref.ref(jax.tree_util.tree_leaves(lm.held)[0] if use_jit == '1' else lm.held['r'] if not isinstance(lm.held['r'], tuple) else lm.held['r'][0]))
    last[0] = weakref.ref(lm)
    return lm
bfit._local_model_phases = build
gc.collect(); gc.disable()
_, stats = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=6, hessian=hessian, use_jit=use_jit == '1', plan=fitting.Plan(compiled=compiled == '1'))
print(hessian, layout, 'compiled', compiled, 'use_jit', use_jit, ': held values of earlier models alive at each build:', counts)
lm = last[0]()                                                        # the last model, if it is still alive: who holds it?
if len(sys.argv) > 5 and lm is not None:
    def up(o, depth, seen):
        for q in gc.get_referrers(o):
            if id(q) in seen or type(q).__name__ in ('frame', 'list_iterator') or q is globals(): continue
            seen.add(id(q))
            what = getattr(q, '__qualname__', None) or (str(list(q)[:8]) if isinstance(q, dict) else str([type(z).__name__ for z in q][:8]) if isinstance(q, (tuple, list)) else '')
            print('  ' * (7 - depth) + type(q).__name__, getattr(q, '__module__', ''), str(what)[:200])
            if depth: up(q, depth - 1, seen)
    up(lm, 6, {id(alive), id(last)})
