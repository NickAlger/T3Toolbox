"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform coordinates ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ufv_masking, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
p = t3t.ut3_orthogonal_representations(x)
point, centers = p.frame, p.centers  # the frame, and the point's centers
frame, shape, frame_masks = point.supercores, point.shape, point.masks.data  # frame: (down, up, left, right)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through

u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates)
v = t3t.MANIFOLD.randn(point).coordinates
g = t3t.MANIFOLD.randn(point, entrywise=True).coordinates  # not gauged
X = x.to_dense()
def dense(t):  # the tensor of coordinates t at frame
    cores, masks = utv_operations.utv_to_ut3(frame, t), utv_operations.utv_to_ut3_masks(frame_masks)
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

U, V, G = (dense(t) for t in (u, v, g))

w = (u[0] + 2.0 * v[0], u[1] + 2.0 * v[1])
print(np.allclose(dense(w), U + 2 * V))
print(np.isclose(utv_operations.utv_corewise_inner(u, v, shape, masks, 0), np.sum(U * V)))  # 0: no stack axes
print(np.isclose(utv_operations.utv_corewise_inner(u, u, shape, masks, 0) ** 0.5, np.linalg.norm(U)))

print(np.isclose(utv_operations.utv_corewise_inner(u, g, shape, masks, 0), np.sum(U * G)))  # not gauged: wrong
g_gauged = utv_operations.utv_oblique_gauge_projection(frame, g, shape, frame_masks)
print(np.isclose(utv_operations.utv_corewise_inner(u, g_gauged, shape, masks, 0), np.sum(U * G)))

Vc, Hc = centers  # x + u: add Hc[d-1] to the last TT slice, a slice (adding supercores is wrong on a stack)
s = (u[0], np.concatenate([u[1][:-1], (u[1][-1] + Hc[-1])[None]]))
print(np.allclose(dense(s), X + U))
