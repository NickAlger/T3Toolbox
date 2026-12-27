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
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
point = t3t.MANIFOLD.base_point(x).frame
frame, shape, frame_masks = point.supercores, point.shape, point.masks.data  # frame: (down, up, left, right)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
u = t3t.MANIFOLD.randn(point).coordinates           # (tucker_coordinates, tt_coordinates)
v = t3t.MANIFOLD.randn(point).coordinates
z_u, z_v = utv_operations.utv_to_ut3(frame, u), utv_operations.utv_to_ut3(frame, v)  # uniform T3s
z_masks = utv_operations.utv_to_ut3_masks(frame_masks)                                # the masks of both
U, V = (ut3_to_dense(ut3_apply_masks(z, shape, z_masks), shape) for z in (z_u, z_v))

print(ufv_operations.ufv_frame_orthogonality_residual(frame, shape, frame_masks) < 1e-12)
print(utv_operations.utv_gauge_residual(frame, u, shape, frame_masks) < 1e-12)

w = (u[0] - v[0], u[1] - v[1])  # the difference
print(np.isclose(utv_operations.utv_corewise_inner(w, w, shape, masks, 0) ** 0.5,  # 0: no stack axes
                 np.linalg.norm(U - V)))

masked = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
print(safety.frames_equal(masked, ufv_masking.ufv_apply_frame_masks(point.supercores, point.shape, point.masks.data)))
