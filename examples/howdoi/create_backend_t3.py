"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
import t3toolbox.backend.base.corewise as corewise
from t3toolbox.backend.base import common
from t3toolbox.backend.algebra import t3_constructors, t3_conversions, t3_operations, t3_svd

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
z = t3_constructors.t3_zeros((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
o = t3_constructors.t3_ones((10, 11, 12))
X = t3_conversions.t3_to_dense(x)
print(X.shape)
print(np.allclose(t3_conversions.t3_to_dense(z), 0.0), np.allclose(t3_conversions.t3_to_dense(o), 1.0))

tucker_cores, tt_cores = x
shape = tuple(B.shape[-1] for B in tucker_cores)
tucker_ranks = tuple(B.shape[-2] for B in tucker_cores)
tt_ranks = tuple(G.shape[-3] for G in tt_cores) + (tt_cores[-1].shape[-1],)
print(shape, tucker_ranks, tt_ranks)
print(t3_operations.t3_core_shapes(shape, tucker_ranks, tt_ranks))

tt = t3_conversions.t3_to_tensor_train(x)
print(np.allclose(t3_conversions.t3_to_dense(t3_conversions.t3_from_tensor_train(tt)), X))

F = [np.random.randn(4, N) for N in (10, 11, 12)]
c = t3_conversions.t3_from_canonical(F)
print(np.allclose(t3_conversions.t3_to_dense(c), np.einsum('ri,rj,rk->ijk', *F)))

v = t3_conversions.t3_to_vector(x)
x_again = t3_conversions.t3_from_vector(v, shape, tucker_ranks, tt_ranks)
print(v.shape, np.allclose(t3_conversions.t3_to_dense(x_again), X))

(dense_tucker, dense_tt), _, _ = t3_svd.dense_t3svd(X, max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
print(np.allclose(t3_conversions.t3_to_dense((dense_tucker, dense_tt)), X))

x_copy = tuple(tuple(a.copy() for a in f) for f in x)  # a deep copy
x_copy[0][0][0, 0] = 100.0
print(np.allclose(t3_conversions.t3_to_dense(x), X))  # x is unchanged

common.save_core_families('x.npz', x)
x_loaded = common.load_core_families('x.npz')
print(len(x_loaded), corewise.corewise_equal(x_loaded, x))  # the same arrays, exactly
