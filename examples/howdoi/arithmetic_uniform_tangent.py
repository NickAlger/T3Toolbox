"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
p = t3t.MANIFOLD.base_point(ux)
frame = p.frame
u = t3t.MANIFOLD.randn(frame)
v = t3t.MANIFOLD.randn(frame)
X, U, V = x.to_dense(), u.to_dense(), v.to_dense()

w = u + 2 * v - 0.25 * u
print(np.allclose(w.to_dense(), U + 2 * V - 0.25 * U))
print(np.isclose(t3t.MANIFOLD.inner(u, v), np.sum(U * V)))
print(np.isclose(t3t.MANIFOLD.norm(u), np.linalg.norm(U)))

g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
G = g.to_dense()
g_gauged = g.gauged()
print(g.is_gauged(), g_gauged.is_gauged())
print(np.isclose(t3t.MANIFOLD.inner(u, g), np.sum(U * G)))
print(np.isclose(u.coordinate_dot(g), np.sum(U * G)))  # the bare dot: wrong

s = p.as_tangent() + u  # x + u, as a vector
print(np.allclose(s.to_dense(), X + U))
print(np.allclose(s.to_ut3().to_dense(*s.to_ut3_boundaries()), X + U))  # and as a uniform T3
