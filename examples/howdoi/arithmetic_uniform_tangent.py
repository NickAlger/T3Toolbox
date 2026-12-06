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
frame = t3t.UNIFORM_MANIFOLD.frame(ux)
u = t3t.UNIFORM_MANIFOLD.randn(frame)
v = t3t.UNIFORM_MANIFOLD.randn(frame)
X, U, V = x.to_dense(), u.to_dense(), v.to_dense()

w = u + 2 * v - 0.25 * u
print(np.allclose(w.to_dense(), U + 2 * V - 0.25 * U))
print(np.isclose(t3t.UNIFORM_MANIFOLD.inner(u, v), np.sum(U * V)))
print(np.isclose(t3t.UNIFORM_MANIFOLD.norm(u), np.linalg.norm(U)))

g = t3t.UNIFORM_COREWISE.randn(frame)  # not gauged
g_gauged = t3t.UNIFORM_MANIFOLD.project_oblique(g)
print(g.is_gauged(), g_gauged.is_gauged())
print(np.isclose(t3t.UNIFORM_MANIFOLD.inner(u, g_gauged), np.sum(U * g.to_dense())))

s = u.to_ut3(include_shift=True)  # x + u as a uniform T3
print(np.allclose(s.to_dense(), X + U))
