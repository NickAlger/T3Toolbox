"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: ragged cores and coordinates ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_operations, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_from_vector, t3_to_dense, t3_to_vector

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
shape, tucker_ranks, tt_ranks = (10, 11, 12), (3, 5, 2), (1, 3, 2, 1)

v = t3_to_vector(x)
x_again = t3_from_vector(v, shape, tucker_ranks, tt_ranks)
print(v.shape, np.allclose(t3_to_dense(x_again), t3_to_dense(x)))

point = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain(*x)).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates), gauged
w = t3t.MANIFOLD.randn(point).coordinates
U, W = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, w)

c = t3_to_vector(u)
u_again = fv_operations.fv_coordinates_from_vector(c, fv_operations.fv_coordinate_shapes(frame))
print(c.shape, np.allclose(tv_operations.tv_to_dense(frame, u_again), U))
print(np.isclose(c @ t3_to_vector(w), cw.corewise_dot(u, w)), np.isclose(c @ t3_to_vector(w), np.sum(U * W)))
