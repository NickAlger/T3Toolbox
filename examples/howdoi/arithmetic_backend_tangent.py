"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged coordinates ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.t3_orthogonal_representations(x)
point, centers = p.frame, p.centers  # the frame, and the point's centers
frame = point.data                         # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (V, H), gauged
v = t3t.MANIFOLD.randn(point).coordinates
g = t3t.MANIFOLD.randn(point, entrywise=True).coordinates  # not gauged
X = x.to_dense()
U, V, G = (tv_operations.tv_to_dense(frame, t) for t in (u, v, g))

w = cw.corewise_add(u, cw.corewise_scale(v, 2.0))
print(np.allclose(tv_operations.tv_to_dense(frame, w), U + 2 * V))
print(np.isclose(cw.corewise_dot(u, v), np.sum(U * V)))
print(np.isclose(cw.corewise_norm(u), np.linalg.norm(U)))

print(np.isclose(cw.corewise_dot(u, g), np.sum(U * G)))  # not gauged: wrong
g_gauged = tv_operations.tv_oblique_gauge_projection(frame, g)
print(np.isclose(cw.corewise_dot(u, g_gauged), np.sum(U * G)))

Vc, Hc = centers
s = tv_operations.tv_to_t3(frame, (u[0], u[1][:-1] + (u[1][-1] + Hc[-1],)))
print(np.allclose(t3_to_dense(s, *tv_operations.tv_to_t3_boundaries(frame, u)), X + U))
