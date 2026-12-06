"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged variations ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox import safety
from t3toolbox.backend.algebra import fv_operations, tv_operations

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.frame(x)
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).variations.data  # (tucker_variations, tt_variations), gauged
v = t3t.MANIFOLD.randn(point).variations.data
g = t3t.COREWISE.randn(point).variations.data  # not gauged
U, V = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, v)

print(fv_operations.fv_frame_orthogonality_residual(frame) < 1e-12)
print(tv_operations.tv_gauge_residual(frame, u) < 1e-12, tv_operations.tv_gauge_residual(frame, g) < 1e-12)

print(np.isclose(cw.corewise_err(u, v), np.linalg.norm(U - V)))  # gauged: the tangent distance
print(cw.corewise_err(u, v) <= 1e-9 * max(cw.corewise_norm(u), cw.corewise_norm(v)))  # allclose
print(cw.corewise_equal(u, u), cw.corewise_equal(u, v))
print(safety.frames_equal(frame, frame))
