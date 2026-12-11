"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: ragged cores ---

import numpy as np
import jax
from t3toolbox.backend.base.common import tree_to_jax, tree_contains_jax
from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.t3_linalg import t3_add, t3_norm
from t3toolbox.backend.algebra.t3_svd import t3svd

np.random.seed(0)
x = t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
y = tree_to_jax(t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)))
print(tree_contains_jax(x), tree_contains_jax(y))

xn = jax.tree_util.tree_map(np.asarray, x)  # back to numpy
print(tree_contains_jax(xn), type(xn[0][0]).__name__)

z = jax.jit(t3_add)(x, y)
print(np.isclose(jax.jit(t3_norm)(z), np.linalg.norm(t3_to_dense(x) + t3_to_dense(y)), rtol=1e-5))

round_jit = jax.jit(lambda z: t3svd(z, max_tt_ranks=(1, 3, 3, 1))[0])
print([G.shape for G in round_jit(z)[1]])  # the TT cores
