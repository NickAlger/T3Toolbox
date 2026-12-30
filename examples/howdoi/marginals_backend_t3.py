"""How do I sum, average or marginalize over modes, or integrate against weights?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/marginals.html
(source: docs/howdoi/marginals.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_conversions, t3_linalg, t3_operations, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x_object = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
x = x_object.data  # (tucker_cores, tt_cores)
X = t3_to_dense(x)

m = t3_operations.t3_sum(x, axis=(0, 2))  # (tucker_cores, tt_cores) of mode 1
print(np.allclose(t3_to_dense(m), X.sum(axis=(0, 2))))
print(np.isclose(t3_operations.t3_sum(x), X.sum()))

ws = [np.random.rand(N) for N in X.shape]
xw = (tuple(B * w for B, w in zip(x[0], ws)), x[1])
print(np.isclose(t3_operations.t3_sum(xw), np.einsum('ijk,i,j,k->', X, *ws)))

W = t3_conversions.t3_from_canonical([w[None, :] for w in ws])  # rank-1 weights as raw cores
print(np.isclose(t3_linalg.t3_inner_product(x, W), np.einsum('ijk,i,j,k->', X, *ws)))

point = t3t.MANIFOLD.base_point(x_object).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates)
U = tv_operations.tv_to_dense(frame, u)

z, (left, right) = tv_operations.tv_to_t3(frame, u), tv_operations.tv_to_t3_boundaries(frame, u)
print(np.isclose(t3_operations.t3_sum(z, left_boundary=left, right_boundary=right), U.sum()))
