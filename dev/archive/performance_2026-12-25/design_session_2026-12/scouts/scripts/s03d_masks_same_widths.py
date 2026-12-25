"""Scout 03d: on the uniform layer, the same padded widths with different masks (ranks): does CG recompile?
Rank 2 padded to widths (n, r) = (4, 4), then rank 3 at the same widths, then rank (2,3,2)/(1,2,3,1) at the same widths.
Counts only."""
import collections
import numpy as np
import jax.monitoring as monitoring
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
import t3toolbox.fitting as fitting
import t3toolbox.backend.optimization.optimizers as bopt

EVENTS = collections.Counter()
monitoring.register_event_duration_secs_listener(lambda e, d, **kw: EVENTS.update([e.rsplit('/', 1)[-1]]))
shape = (5, 6, 5)
rng = np.random.default_rng(0)
np.random.seed(0)
ww = [rng.standard_normal((30, n)) for n in shape]
target = t3.TuckerTensorTrain.randn(shape, (3, 3, 3), (1, 3, 3, 1))
batch = fitting.ProbeBatch((), ww, target.probe(ww)).pack()
cg = lambda: bopt._jitted(bopt._cg_core, (4,))._cache_size()
for tucker, tt in (((2, 2, 2), (1, 2, 2, 1)), ((3, 3, 3), (1, 3, 3, 1)), ((2, 3, 2), (1, 2, 3, 1)), ((2, 2, 2), (1, 2, 2, 1))):
    ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, tucker, tt), n=4, r=4)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, batch, ux, max_newton=2, cg_maxiter=3, use_jit=True)
    print('ranks %s %s at supercore shapes %s %s -> result shapes %s %s | cg programs %d | xla compiles in run %d'
          % (tucker, tt, ux.data[0].shape, ux.data[1].shape, x.data[0].shape, x.data[1].shape, cg(),
             EVENTS['backend_compile_duration']))
    EVENTS.clear()
