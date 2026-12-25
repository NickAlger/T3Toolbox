"""Which call leaves the model in a cycle: with the collector off, does an object that goes through one compiled call die when its last name does?"""
import gc, weakref, sys
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m, t3toolbox.fitting as fitting
import t3toolbox.backend.optimization.fitting as bfit, t3toolbox.backend.optimization.optimizers as bopt
np.random.seed(0); d, N, r, W = 4, 8, 2, 500
rand = lambda: t3.TuckerTensorTrain.randn((N,) * d, (r,) * d, (1,) + (r,) * (d - 1) + (1,))
x, ww = rand(), [np.random.randn(W, N) for _ in range(d)]
batch = jax.tree_util.tree_map(jnp.asarray, fitting.ApplyBatch((), ww, x.apply(ww))); x0 = rand().to_jax()
def model(): return fitting.local_model(t3m.MANIFOLD, batch, x0).backend
g = model().gradient; r_g = model().riesz(g)
calls = {'nothing': lambda lm: None,
         'gradient, one program': lambda lm: bopt._one_program(True, bopt._model_gradient)(lm),
         'gn_quadratic, one program': lambda lm: bopt._one_program(True, bfit.LocalModel.gn_quadratic)(lm, r_g),
         'CG, use_jit=True': lambda lm: bopt._cg_solve(lm, g, 1e-3, 5, True, 1.0),
         'CG, use_jit=False': lambda lm: bopt._cg_solve(lm, g, 1e-3, 5, False, 1.0)}
for name, call in calls.items():
    out = []
    for time in ('first call', 'later call'):
        gc.collect(); gc.disable()
        lm = model(); leaf = weakref.ref(jax.tree_util.tree_leaves(lm.held)[0]); ref = weakref.ref(lm); call(lm); del lm
        out.append('%s: %s' % (time, 'STILL ALIVE' if leaf() is not None else 'freed'))
        if leaf() is not None and time == 'later call' and len(sys.argv) > 1:
            print([type(q) for q in gc.get_referrers(leaf())], ref() is not None)
        gc.enable()
    print('%-28s %s' % (name, ', '.join(out)))
