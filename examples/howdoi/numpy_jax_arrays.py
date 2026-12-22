"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- Numpy or jax arrays ---

import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results

xj, yj = x.to_jax(), y.to_jax()
print(x.contains_jax, xj.contains_jax)
z = xj + yj
print(z.contains_jax, isinstance(z.norm(), jax.Array), isinstance(x.norm(), jax.Array))
print(np.linalg.norm(z.to_dense() - (X + Y)) / np.linalg.norm(X + Y) < 1e-5)  # float32 accuracy

w = xj + y  # jax plus numpy
print(w.contains_jax, w.tucker_cores[0].dtype)

zn = z.to_numpy()
print(zn.contains_jax, zn.tucker_cores[0].dtype)

np.random.seed(0)
a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
print(a.contains_jax, np.allclose(a.to_dense(), X, atol=1e-5))  # the same draw as x
