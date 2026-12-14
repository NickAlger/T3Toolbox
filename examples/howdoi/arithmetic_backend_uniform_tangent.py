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

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
p = t3t.ut3_orthogonal_representations(x)
point, centers = p.frame, p.centers  # the frame, and the point's centers
frame = point.data                   # (down, up, left, right, shape, masks)
vmasks = ufv_masking.ufv_coordinate_masks(frame[5]) # the coordinates' masks, from the frame's

def coordinates(t): # (tucker_coordinates, tt_coordinates, shape, masks)
    return tuple(t.coordinates) + (frame[4], vmasks)

u = coordinates(t3t.MANIFOLD.randn(point))
v = coordinates(t3t.MANIFOLD.randn(point))
g = coordinates(t3t.MANIFOLD.randn(point, entrywise=True)) # not gauged
X = x.to_dense()
U, V, G = (ut3_to_dense(utv_operations.utv_to_ut3(frame, t)) for t in (u, v, g))

w = (u[0] + 2.0 * v[0], u[1] + 2.0 * v[1]) + u[2:]
print(np.allclose(ut3_to_dense(utv_operations.utv_to_ut3(frame, w)), U + 2 * V))
print(np.isclose(utv_operations.utv_corewise_inner(u, v, 0), np.sum(U * V)))  # 0: no stack axes
print(np.isclose(utv_operations.utv_corewise_inner(u, u, 0) ** 0.5, np.linalg.norm(U)))

print(np.isclose(utv_operations.utv_corewise_inner(u, g, 0), np.sum(U * G)))  # not gauged: wrong
g_gauged = utv_operations.utv_oblique_gauge_projection(frame, g)
print(np.isclose(utv_operations.utv_corewise_inner(u, g_gauged, 0), np.sum(U * G)))

Vc, Hc = centers  # x + u: add Hc[d-1] to the last TT slice, a slice (adding supercores is wrong on a stack)
s = utv_operations.utv_to_ut3(frame, (u[0], np.concatenate([u[1][:-1], (u[1][-1] + Hc[-1])[None]])) + u[2:])
print(np.allclose(ut3_to_dense(s), X + U))
