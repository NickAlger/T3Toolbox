"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Check the gauge ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)   # gauged
g = t3t.COREWISE.randn(frame)   # random coordinates at the same frame: not gauged
U, G = u.to_dense(), g.to_dense()

print(u.is_gauged(), g.is_gauged())
print(u.gauge_residual < 1e-12, g.gauge_residual > 0.1)

# --- Project or project oblique ---

g_oblique = t3t.MANIFOLD.project_oblique(g)
g_project = t3t.MANIFOLD.project(g)
print(g_oblique.is_gauged(), np.allclose(g_oblique.to_dense(), G))
print(g_project.is_gauged(), np.allclose(g_project.to_dense(), G))
print(np.isclose(t3t.MANIFOLD.inner(g_project, u), g.corewise_inner(u)))

print(np.allclose(t3t.MANIFOLD.project(u).to_dense(), U))
print(np.allclose(t3t.MANIFOLD.project_oblique(u).to_dense(), U))

# --- What safe mode checks ---

corewise_frame = t3t.COREWISE.frame(x)
print(corewise_frame.is_orthogonal())
try:
    t3t.MANIFOLD.randn(corewise_frame)
except ValueError as e:
    print('ValueError:', e)
