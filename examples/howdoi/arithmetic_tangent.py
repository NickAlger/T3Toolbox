"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.MANIFOLD.base_point(x)  # x at its frame
frame = p.frame                 # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # two tangent vectors at x
v = t3t.MANIFOLD.randn(frame)
X, U, V = x.to_dense(), u.to_dense(), v.to_dense()

w = u + 2 * v - 0.25 * u
print(np.allclose(w.to_dense(), U + 2 * V - 0.25 * U))

x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u2 = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x2).frame)
try:
    u + u2
except ValueError as e:
    print('ValueError:', e)

# --- Inner products and norms ---

print(np.isclose(t3t.MANIFOLD.inner(u, v), np.sum(U * V)))
print(np.isclose(t3t.MANIFOLD.norm(u), np.linalg.norm(U)))

g = t3t.MANIFOLD.randn(frame, entrywise=True)  # a tangent vector at x that is not gauged
G = g.to_dense()
print(g.is_gauged())
print(np.isclose(t3t.MANIFOLD.inner(u, g), np.sum(U * G)))  # gauges first: right
print(np.isclose(u.coordinate_dot(g), np.sum(U * G)))      # the bare dot: wrong

g_gauged = g.gauged()
print(g_gauged.is_gauged(), np.allclose(g_gauged.to_dense(), G))
print(np.isclose(u.coordinate_dot(g_gauged), np.sum(U * G)))

# --- Add a tangent vector to a T3 ---

print(u.to_t3().tucker_ranks, u.to_t3().tt_ranks)

s = (p.as_tangent() + u).to_t3().squash_tails(*u.to_t3_boundaries())
print(s.tucker_ranks, s.tt_ranks)
print(np.allclose(s.to_dense(), X + U))

step = 0.01 * u
x_new = t3t.MANIFOLD.retract(p, step)
print(x_new.tucker_ranks, x_new.tt_ranks)
error = np.linalg.norm(x_new.to_dense() - (X + 0.01 * U))
print(error < 0.01 * t3t.MANIFOLD.norm(step))  # far smaller than the step itself
