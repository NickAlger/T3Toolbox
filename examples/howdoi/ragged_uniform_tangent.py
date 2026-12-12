"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame  # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # a tangent vector at x
U = u.to_dense()

uu = t3t.UT3Tangent.from_t3tangent(u)
print(uu.frame)
print(np.allclose(uu.to_dense(), U), uu.is_gauged())

back = uu.to_t3tangent()
print(np.allclose((back + u).to_dense(), 2 * U))

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
other = t3t.UNIFORM_MANIFOLD.randn(t3t.UNIFORM_MANIFOLD.frame(ux))
try:
    uu + other
except ValueError:
    print('uu + other raises ValueError')

v = t3t.UNIFORM_MANIFOLD.randn(uu.frame)
print(np.allclose((uu + v).to_dense(), U + v.to_dense()))

us = t3t.MANIFOLD.randn(frame, stack_shape=(3,))  # 3 tangent vectors at x
tree = t3t.UT3Tangent.from_t3tangent(us).to_t3tangent()
print(len(tree), np.allclose(t3t.T3Tangent.stack_tangents(tree).to_dense(), us.to_dense()))

# --- Frames and variations ---

uf = t3t.UT3Frame.from_t3frame(frame)
uv = t3t.UT3Variations.from_t3variations(u.coordinates)
print(uf)
print(uv)
print(np.allclose(t3t.UT3Tangent(uf, uv).to_dense(), U))
print(type(uf.to_t3frame()).__name__, type(uv.to_t3variations()).__name__)  # the coordinates: a tuple
