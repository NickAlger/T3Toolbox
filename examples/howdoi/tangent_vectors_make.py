"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Random, zero and unit vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
frame = t3t.MANIFOLD.base_point(x).frame

u = t3t.MANIFOLD.randn(frame)
v = t3t.MANIFOLD.randn(u.frame)  # another random vector at u's frame
z = t3t.T3Tangent.zeros(frame)
print(u.is_gauged(), v.is_gauged(), z.is_gauged())
print(np.allclose((u + z).to_dense(), u.to_dense()))

w = t3t.MANIFOLD.randn(t3t.T3Frame.random_orthogonal((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
us = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))  # four vectors at x
print(w.frame, us.tangent_stack_shape)

e = t3t.T3Tangent.unit(frame, (False, 0, (0, 0)))  # Tucker slot 0, entry (0, 0)
print(e.is_gauged())

u2 = t3t.T3Tangent.from_vector(u.to_vector(), frame)
print(np.allclose(u2.to_dense(), u.to_dense()), u2.is_gauged())

# --- Project a tensor onto the tangent space ---

y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
Y = y.to_dense()

p = t3t.MANIFOLD.project_ambient(frame, y)
P = p.to_dense()
print(p.is_gauged())
print(np.isclose(np.sum((Y - P) * u.to_dense()), 0.0))  # the residual is orthogonal to the tangent space
print(np.allclose(t3t.MANIFOLD.project_ambient(frame, P).to_dense(), P))  # projecting twice changes nothing

p_dense = t3t.MANIFOLD.project_ambient(frame, Y)
p_svd = t3t.MANIFOLD.project_ambient(frame, Y, method='t3svd')
print(np.allclose(p_dense.to_dense(), P), np.allclose(p_svd.to_dense(), P))

print(np.allclose(t3t.MANIFOLD.project_ambient(frame, x).to_dense(), X))

ps = t3t.MANIFOLD.project_ambient(frame, np.stack([Y, 2 * Y, 3 * Y]))
print(ps.tangent_stack_shape, np.allclose(ps.to_dense()[2], 3 * P))
