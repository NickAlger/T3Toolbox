"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- Float32 and float64 ---

import jax
jax.config.update('jax_enable_x64', True)

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()

z = x.to_jax() + y.to_jax()
print(z.tucker_cores[0].dtype)
print(np.linalg.norm(z.to_dense() - (X + Y)) / np.linalg.norm(X + Y) < 1e-13)
