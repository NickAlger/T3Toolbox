"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
frame = t3t.MANIFOLD.frame(x)  # the tangent space at x
p = t3t.MANIFOLD.project_ambient(frame, y)
P, Y = p.to_dense(), y.to_dense()
print(abs(np.sum(P * (Y - P))) < 1e-12 * np.linalg.norm(P) * np.linalg.norm(Y))

# --- Compare two tangent vectors ---

u = t3t.MANIFOLD.randn(frame)  # two gauged tangent vectors at x
v = t3t.MANIFOLD.randn(frame)
U, V = u.to_dense(), v.to_dense()

print(np.isclose(t3t.MANIFOLD.norm(u - v), np.linalg.norm(U - V)))
print(u.allclose(u + 1e-12 * v), u.allclose(v))
print(u.corewise_equal(u), u.corewise_equal(1.0 * u + 0.0 * v))

x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u2 = t3t.MANIFOLD.randn(t3t.MANIFOLD.frame(x2))
try:
    u.allclose(u2)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

g = t3t.COREWISE.randn(frame)                # not gauged
g_gauged = t3t.MANIFOLD.project_oblique(g)  # the same vector, gauged
print(np.allclose(g.to_dense(), g_gauged.to_dense()))
print(g.allclose(g_gauged))                  # compares coordinates
print(g.to_t3().allclose(g_gauged.to_t3()))  # compares tensors
print(u.to_t3().allclose(u2.to_t3()))        # different frames: no error
