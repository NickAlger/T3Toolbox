"""How do I use NumPy or JAX arrays, and jit-compile my code?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html
(source: docs/howdoi/numpy_jax.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform supercores ---

import numpy as np
import jax
from t3toolbox.backend.base.common import tree_to_jax, tree_contains_jax
from t3toolbox.backend.algebra.ut3_constructors import ut3_corewise_randn
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ufv_conversions import ut3_orthogonal_representations
from t3toolbox.backend.algebra.ut3_linalg import ut3_norm
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
shape = (10, 11, 12)
x, masks = ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
xj = tree_to_jax(x)  # the supercores; the masks stay numpy
print(tree_contains_jax(xj), type(masks[0]).__name__)

xn = tuple(np.asarray(a) for a in xj)  # back to numpy
print(tree_contains_jax(xn))

X = ut3_to_dense(ut3_apply_masks(x, shape, masks), shape)
norm_jit = jax.jit(lambda cores: ut3_norm(ut3_apply_masks(cores, shape, masks), shape))  # the masks are constants
print(np.isclose(norm_jit(xj), np.linalg.norm(X), rtol=1e-5))

traces = []

@jax.jit
def norm_of_any_ranks(cores, masks):  # the masks are data
    traces.append(1)
    return ut3_norm(ut3_apply_masks(cores, shape, masks), shape)

lower = tuple(m & (np.arange(m.shape[-1]) < 2) for m in masks)  # the first two slots of every edge: lower ranks
Y = ut3_to_dense(ut3_apply_masks(x, shape, lower), shape)
print(np.isclose(norm_of_any_ranks(xj, masks), np.linalg.norm(X), rtol=1e-5))
print(np.isclose(norm_of_any_ranks(xj, lower), np.linalg.norm(Y), rtol=1e-5))
print(len(traces))

try:
    jax.jit(ut3_orthogonal_representations)(xj, shape, masks)
except TypeError as e:
    print('TypeError:', str(e).split('  [')[0])
