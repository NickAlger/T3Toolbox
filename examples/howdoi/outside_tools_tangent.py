"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors as flat vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame  # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # two gauged tangent vectors at x
w = t3t.MANIFOLD.randn(frame)
U, W = u.to_dense(), w.to_dense()

c = u.to_vector()
print(c.shape, u.data_size)

u_again = t3t.T3Tangent.from_vector(c, frame)
print(np.allclose(u_again.to_dense(), U))

u_kept = t3t.T3Tangent.from_vector(c.copy(), frame)
c[0] += 1.0  # something writes into c
print(np.allclose(u_again.to_dense(), U), np.allclose(u_kept.to_dense(), U))
c[0] -= 1.0

print(t3t.manifold.manifold_dim(x.structure), c.size)

us = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))
us_again = t3t.T3Tangent.from_vector(us.to_vector(), frame, tangent_stack_shape=(4,))
print(us.to_vector().shape, np.allclose(us_again.to_dense(), us.to_dense()))

# --- The dot product is right for gauged vectors ---

print(np.isclose(u.to_vector() @ w.to_vector(), np.sum(U * W)))
print(np.isclose(np.linalg.norm(u.to_vector()), np.linalg.norm(U)))

g = t3t.MANIFOLD.randn(frame, entrywise=True)  # a tangent vector at x that is not gauged
G = g.to_dense()
print(np.isclose(u.to_vector() @ g.to_vector(), np.sum(U * G)))  # wrong

g_gauged = g.gauged()
print(np.isclose(u.to_vector() @ g_gauged.to_vector(), np.sum(U * G)))
