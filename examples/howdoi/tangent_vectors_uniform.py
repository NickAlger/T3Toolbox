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

p = t3t.MANIFOLD.base_point(ux)
frame = p.frame
print(p)
print(frame.is_orthogonal(), np.allclose(p.to_ut3().to_dense(), X))

u = t3t.MANIFOLD.randn(frame)
U = u.to_dense()
print(frame.tangent_space_dimension(), u.is_gauged())

q = t3t.MANIFOLD.project_ambient(frame, uy)
q_ragged = t3t.MANIFOLD.project_ambient(t3t.MANIFOLD.base_point(x).frame, y)
print(np.allclose(q.to_dense(), q_ragged.to_dense()))

g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
print(g.is_gauged(), g.gauged().is_gauged())

x_new = t3t.MANIFOLD.retract(p, 0.1 * u)
u_moved = t3t.MANIFOLD.transport(u, t3t.MANIFOLD.base_point(x_new).frame)
print(x_new, u_moved.is_gauged())

try:
    t3t.MANIFOLD.project_ambient(frame, Y)
except TypeError:
    print('a dense array raises TypeError')

q_dense = t3t.UT3Tangent.from_t3tangent(t3t.MANIFOLD.project_ambient(frame.to_t3frame(), Y))
print(np.allclose(q_dense.to_dense(), q.to_dense()))
print(np.allclose((q_dense + u).to_dense(), q.to_dense() + U))
