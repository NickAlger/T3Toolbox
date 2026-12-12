"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
uy = t3t.UniformTuckerTensorTrain.from_t3(y)

frame = t3t.UNIFORM_MANIFOLD.frame(ux)
print(frame)
print(frame.is_orthogonal(), np.allclose(frame.to_ut3().to_dense(), X))

u = t3t.UNIFORM_MANIFOLD.randn(frame)
U = u.to_dense()
print(u.tangent_space_dimension, u.is_gauged())

p = t3t.UNIFORM_MANIFOLD.project_ambient(frame, uy)
p_ragged = t3t.MANIFOLD.project_ambient(t3t.MANIFOLD.base_point(x).frame, y)
print(np.allclose(p.to_dense(), p_ragged.to_dense()))

g = t3t.UNIFORM_COREWISE.randn(frame)  # not gauged
print(g.is_gauged(), t3t.UNIFORM_MANIFOLD.project_oblique(g).is_gauged())

x_new = t3t.UNIFORM_MANIFOLD.retract(0.1 * u)
u_moved = t3t.UNIFORM_MANIFOLD.transport(u, t3t.UNIFORM_MANIFOLD.frame(x_new))
print(x_new, u_moved.is_gauged())

try:
    t3t.UNIFORM_MANIFOLD.project_ambient(frame, Y)
except TypeError:
    print('a dense array raises TypeError')

p_dense = t3t.UT3Tangent.from_t3tangent(t3t.MANIFOLD.project_ambient(frame.to_t3frame(), Y))
print(np.allclose(p_dense.to_dense(), p.to_dense()))
print(np.allclose((p_dense + u).to_dense(), p.to_dense() + U))
