"""How do I control the memory and speed of a fit?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/plans.html
(source: docs/howdoi/plans.md). GENERATED from that page; edit the page, not this file.
"""

# --- Run without compiling ---

import jax
jax.config.update('jax_enable_x64', True)

import numpy as np
import t3toolbox as t3t
from t3toolbox.fitting import ApplyBatch, Plan
from t3toolbox.optimizers import newton_cg

np.random.seed(0)
A = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).to_jax()  # the tensor to recover
ww = [jax.numpy.asarray(np.random.randn(400, N)) for N in A.shape]
batch = ApplyBatch((), ww, A.apply(ww))
x0 = t3t.TuckerTensorTrain.zeros((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).to_jax()

x, stats = newton_cg(t3t.MANIFOLD, batch, x0, plan=Plan(compiled=False))
print(np.allclose(x.to_dense(), A.to_dense()))

z = A.apply(ww)
print(np.allclose(A.apply(ww, compiled=False), z))
with jax.disable_jit():
    print(np.allclose(A.apply(ww), z))
