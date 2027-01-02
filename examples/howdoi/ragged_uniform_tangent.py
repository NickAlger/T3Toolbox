"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.MANIFOLD.base_point(x)
u = t3t.MANIFOLD.randn(p.frame)  # a tangent vector at x
U = u.to_dense()

uu, masks = ut3.from_t3tangent(u)
print(uu.frame)
print(np.allclose(ut3.tangent_to_dense(uu, masks), U), ut3.is_gauged(uu, masks))

back = ut3.to_t3tangent(uu, masks)
print(np.allclose((back + u).to_dense(), 2 * U))

q, q_masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
other = ut3.MANIFOLD.randn(q.frame, q_masks)
try:
    ut3.tangent_add(uu, other, masks)
except ValueError:
    print('a sum of vectors at two frames raises ValueError')

v = ut3.MANIFOLD.randn(uu.frame, masks)
print(np.allclose(ut3.tangent_to_dense(ut3.tangent_add(uu, v, masks), masks), U + ut3.tangent_to_dense(v, masks)))

us = t3t.MANIFOLD.randn(p.frame, tangent_stack_shape=(3,))  # 3 tangent vectors at x
tree = ut3.to_t3tangent(*ut3.from_t3tangent(us))
print(len(tree), np.allclose(t3t.T3Tangent.stack_tangents(tree).to_dense(), us.to_dense()))

# --- Frames and base points ---

uf, f_masks = ut3.from_t3frame(p.frame)
up, p_masks = ut3.from_t3basepoint(p)
print(uf)
print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(up, p_masks)), x.to_dense()), ut3.base_point_is_consistent(up, p_masks))
print(type(ut3.to_t3frame(uf, f_masks)).__name__, type(ut3.to_t3basepoint(up, p_masks)).__name__)

g = t3t.T3Cotangent(p.frame, u.coordinates)  # some covector at x
print(np.allclose(ut3.to_t3cotangent(*ut3.from_t3cotangent(g)).to_vector(), g.to_vector()))

ux, x_masks = ut3.from_t3(x)
v = t3t.COREWISE.randn(x)                    # a change of the cores of x
uv = ut3.from_t3corewisetangent(v, ux, x_masks)
print(ut3.to_t3corewisetangent(uv, x_masks).allclose(v))
