"""How do I weight a Tucker tensor train or a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/weights.html
(source: docs/howdoi/weights.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: ragged ---

import numpy as np
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_conversions, fv_operations, t3_constructors, t3_linalg, t3_operations, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3_constructors.t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
w = (tuple(np.random.rand(n) + 0.5 for n in (3, 5, 2)), tuple(np.random.rand(r) + 0.5 for r in (1, 3, 2, 1)))
wy = (tuple(np.random.rand(n) + 0.5 for n in (2, 3, 2)), tuple(np.random.rand(r) + 0.5 for r in (1, 2, 2, 1)))
XW = t3_to_dense(t3w_backend.t3_absorb_weights(x, w))
YW = t3_to_dense(t3w_backend.t3_absorb_weights(y, wy))

try:
    t3w_backend.t3_absorb_weights(y, w)  # w has x's ranks, not y's
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
print(np.isclose(t3w_backend.t3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(t3w_backend.t3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))

inv = tuple(tuple(1 / a for a in f) for f in w)  # the reciprocal
print(np.allclose(t3_to_dense(t3w_backend.t3_absorb_weights(t3w_backend.t3_absorb_weights(x, w), inv)),
                  t3_to_dense(x)))

ws = t3w_backend.t3_concatenate_weights(w, wy)
print(np.allclose(t3_to_dense(t3w_backend.t3_absorb_weights(t3_linalg.t3_direct_sum(x, y), ws)), XW + YW))
wp = t3w_backend.t3_kronecker_weights(w, wy)
print(np.allclose(t3_to_dense(t3w_backend.t3_absorb_weights(t3_linalg.t3_mult(x, y), wp)), XW * YW))

frame = fv_conversions.t3_orthogonal_representations(x)[0]
fw = t3w_backend.t3weights_to_t3frameweights(w)
shapes = fv_operations.fv_coordinate_shapes(frame)
u = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_coordinates_randn(shapes))
v = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_coordinates_randn(shapes))

uw, vw = t3w_backend.fv_absorb_weights(u, fw), t3w_backend.fv_absorb_weights(v, fw)
print(np.isclose(t3w_backend.fv_weighted_norm(u, fw, 0), cw.corewise_norm(uw), atol=0))  # 0: no stack axes
print(np.isclose(t3w_backend.fv_weighted_inner(u, v, fw, 0), cw.corewise_dot(uw, vw), atol=0))
