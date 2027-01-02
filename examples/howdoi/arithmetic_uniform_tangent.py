"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox.uniform as ut3

np.random.seed(0)
ux, x_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p, masks = ut3.MANIFOLD.base_point(ux, x_masks)
u, v = ut3.MANIFOLD.randn(p.frame, masks), ut3.MANIFOLD.randn(p.frame, masks)
X = ut3.to_dense(ux, x_masks)
U, V = ut3.tangent_to_dense(u, masks), ut3.tangent_to_dense(v, masks)

w = ut3.tangent_add(0.75 * u, 2 * v, masks)
print(np.allclose(ut3.tangent_to_dense(w, masks), 0.75 * U + 2 * V))
print(np.isclose(ut3.MANIFOLD.inner(u, v, masks), np.sum(U * V)))
print(np.isclose(ut3.MANIFOLD.norm(u, masks), np.linalg.norm(U)))

g = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)  # not gauged
G = ut3.tangent_to_dense(g, masks)
print(ut3.is_gauged(g, masks), ut3.is_gauged(ut3.gauged(g, masks), masks))
print(np.isclose(ut3.MANIFOLD.inner(u, g, masks), np.sum(U * G)))
g2 = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)
print(np.isclose(ut3.tangent_coordinate_dot(g, g2, masks), np.sum(G * ut3.tangent_to_dense(g2, masks))))  # the bare dot: wrong

s = ut3.tangent_add(p.as_tangent(), u, masks)  # x + u, as a vector
print(np.allclose(ut3.tangent_to_dense(s, masks), X + U))
z, z_masks = ut3.tangent_to_ut3(s, masks)  # and as a uniform T3
print(np.allclose(ut3.to_dense(z, z_masks, *ut3.tangent_to_ut3_boundaries(s)), X + U))
