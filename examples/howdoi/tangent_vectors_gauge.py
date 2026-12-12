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
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)   # gauged
g = t3t.MANIFOLD.randn(frame, entrywise=True)   # random coordinates at the same frame: not gauged
U, G = u.to_dense(), g.to_dense()

print(u.is_gauged(), g.is_gauged())
print(u.gauge_residual() < 1e-12, g.gauge_residual() > 0.1)

# --- Gauge a vector, or represent a covector ---

g_oblique = g.gauged()
c = t3t.T3Cotangent(frame, g.coordinates)  # the same arrays, read as a covector
g_riesz = t3t.MANIFOLD.riesz(c)
print(g_oblique.is_gauged(), np.allclose(g_oblique.to_dense(), G))
print(g_riesz.is_gauged(), np.allclose(g_riesz.to_dense(), G))
print(np.isclose(t3t.MANIFOLD.inner(g_riesz, u), c.pair(u)))

print(np.allclose(t3t.MANIFOLD.riesz(t3t.T3Cotangent(frame, u.coordinates)).to_dense(), U))
print(np.allclose(u.gauged().to_dense(), U))

# --- What safe mode checks ---

scaled_frame = t3t.T3Frame(*[tuple(2.0 * core for core in store) for store in frame.data])
print(scaled_frame.is_orthogonal())
try:
    t3t.MANIFOLD.randn(scaled_frame)
except ValueError as e:
    print('ValueError:', e)
