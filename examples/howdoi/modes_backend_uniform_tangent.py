"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform frame and coordinates ---

import numpy as np
from t3toolbox.backend.algebra import ufv_conversions, ufv_operations, ut3_constructors, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame, _ = ufv_conversions.ut3_orthogonal_representations(x)
g = tuple(np.random.randn(*shape) for shape in ufv_operations.ufv_coordinate_shapes(frame[:4]))
v = utv_operations.utv_orthogonal_gauge_projection(frame[:4], g, frame[4], frame[5])  # a gauged tangent vector

def dense(frame, v):
    cores, masks = utv_operations.utv_to_ut3(frame[:4], v), utv_operations.utv_to_ut3_masks(frame[5])
    return ut3_to_dense(ut3_apply_masks(cores, frame[4], masks), frame[4])

V = dense(frame, v)

frame_r = ufv_operations.ufv_frame_reverse(frame)
v_r = ufv_operations.ufv_coordinates_reverse(v)

v_g = utv_operations.utv_oblique_gauge_projection(frame_r[:4], v_r, frame_r[4], frame_r[5])
print(utv_operations.utv_gauge_residual(frame_r[:4], v_g, frame_r[4], frame_r[5]) < 1e-12)
print(np.allclose(dense(frame_r, v_g), V.transpose(2, 1, 0)))
