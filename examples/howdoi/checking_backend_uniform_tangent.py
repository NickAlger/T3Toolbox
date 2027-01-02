"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform coordinates ---

import numpy as np
import t3toolbox.uniform as ut3
from t3toolbox import safety
from t3toolbox.backend.algebra import ufv_masking, ufv_operations, utv_operations

np.random.seed(0)
p, p_masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
frame, shape, frame_masks = p.frame.supercores, p.shape, p_masks.data  # frame: (down, up, left, right)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
u = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates   # (tucker_coordinates, tt_coordinates)
v = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates
U, V = (utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, t, shape, frame_masks), shape) for t in (u, v))

print(ufv_operations.ufv_frame_orthogonality_residual(frame, shape, frame_masks) < 1e-12)
print(utv_operations.utv_gauge_residual(frame, u, shape, frame_masks) < 1e-12)

w = (u[0] - v[0], u[1] - v[1])  # the difference
print(np.isclose(utv_operations.utv_corewise_inner(w, w, shape, masks, 0) ** 0.5,  # 0: no stack axes
                 np.linalg.norm(U - V)))

masked = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
print(safety.frames_equal(masked, ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)))
