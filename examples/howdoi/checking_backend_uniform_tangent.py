"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform coordinates ---

import numpy as np
import t3toolbox as t3t
from t3toolbox import safety
from t3toolbox.backend.algebra import ufv_masking, ufv_operations, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
point = t3t.MANIFOLD.base_point(x).frame
frame = point.data                                  # (down, up, left, right, shape, masks)
vmasks = ufv_masking.ufv_coordinate_masks(frame[5]) # the coordinates' masks, from the frame's
u = tuple(t3t.MANIFOLD.randn(point).coordinates) + (frame[4], vmasks)  # (tucker_coordinates, tt_coordinates, shape, masks)
v = tuple(t3t.MANIFOLD.randn(point).coordinates) + (frame[4], vmasks)
U = ut3_to_dense(utv_operations.utv_to_ut3(frame, u))
V = ut3_to_dense(utv_operations.utv_to_ut3(frame, v))

print(ufv_operations.ufv_frame_orthogonality_residual(frame) < 1e-12)
print(utv_operations.utv_gauge_residual(frame, u) < 1e-12)

w = (u[0] - v[0], u[1] - v[1]) + u[2:]  # the difference
print(np.isclose(utv_operations.utv_corewise_inner(w, w, 0) ** 0.5, np.linalg.norm(U - V)))  # 0: no stack axes

masked = ufv_masking.ufv_apply_frame_masks(frame)
print(safety.frames_equal(masked, ufv_masking.ufv_apply_frame_masks(point.data)))
