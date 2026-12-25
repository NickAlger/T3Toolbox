"""Reproduction: a ragged problem with d = 6 modes on jax arrays fails under a trace, other d do not."""
import traceback
import numpy as np, jax
import t3toolbox.tucker_tensor_train as t3, t3toolbox.fitting as fitting, t3toolbox.manifold as t3m, t3toolbox.optimizers as opt
for d in (3, 4, 5, 6, 7):
    np.random.seed(0)
    x = t3.TuckerTensorTrain.randn((5,) * d, (2,) * d, (1,) + (2,) * (d - 1) + (1,)).to_jax()
    ww = [jax.numpy.asarray(np.random.randn(700, 5)) for _ in range(d)]
    batch = fitting.ApplyBatch((), ww, x.apply(ww) + 1.0)                   # not at the solution, so that CG runs
    for name, f in (('plan_within', lambda: fitting.plan_within(t3m.MANIFOLD, batch, x, memory=1e9)),
                    ('jit(local_model.gradient)', lambda: jax.jit(lambda b, xx: fitting.local_model(t3m.MANIFOLD, b, xx).backend.gradient)(batch, x)),
                    ('newton_cg use_jit', lambda: opt.newton_cg(t3m.MANIFOLD, batch, x, max_newton=2, use_jit=True)),
                    ('jit(x.apply)', lambda: jax.jit(lambda xx, w: xx.apply(w))(x, ww))):
        try:
            f(); print(d, name, 'ok', flush=True)
        except Exception as e:
            print(d, name, 'FAILS', type(e).__name__, flush=True)
            if name == 'plan_within':
                print('\n'.join(l for l in traceback.format_exc().splitlines() if 'File' in l or 'Error' in l)[-1800:])
