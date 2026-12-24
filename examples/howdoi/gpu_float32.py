"""How do I run on a GPU?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/gpu.html
(source: docs/howdoi/gpu.md). GENERATED from that page; edit the page, not this file.
"""

# --- Float32 on a GPU ---

import jax
jax.config.update('jax_default_matmul_precision', 'highest')

import numpy as np
import t3toolbox as t3t
from t3toolbox.fitting import ApplyBatch
from t3toolbox.optimizers import newton_cg

np.random.seed(0)
A = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))  # the tensor to recover
ww = [np.random.randn(400, N) for N in A.shape]
ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]         # sample vectors of unit norm
batch = ApplyBatch((), ww, A.apply(ww))
x0 = t3t.TuckerTensorTrain.zeros((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

x, stats = newton_cg(t3t.MANIFOLD, batch, x0, use_jit=True)
print(x.contains_jax, x.tucker_cores[0].dtype)
print(np.linalg.norm(x.to_dense() - A.to_dense()) / np.linalg.norm(A.to_dense()) < 1e-4)

print(jax.config.jax_default_matmul_precision, jax.config.jax_enable_x64)
