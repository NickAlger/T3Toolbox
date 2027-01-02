"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()
ux, x_masks = ut3.from_t3(x)
uy, y_masks = ut3.from_t3(y)

p, masks = ut3.MANIFOLD.base_point(ux, x_masks)
print(p)
print(ut3.frame_is_orthogonal(p.frame, masks), np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), X))

u = ut3.MANIFOLD.randn(p.frame, masks)
U = ut3.tangent_to_dense(u, masks)
print(ut3.tangent_space_dimension(p.frame, masks), ut3.is_gauged(u, masks))

q = ut3.MANIFOLD.project_ambient(p.frame, uy, masks, y_masks)
Q = ut3.tangent_to_dense(q, masks)
print(np.isclose(np.sum((Y - Q) * U), 0.0))  # what is left of y is orthogonal to the tangent space

g = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)  # not gauged
print(ut3.is_gauged(g, masks), ut3.is_gauged(ut3.gauged(g, masks), masks))

x_new, new_x_masks = ut3.MANIFOLD.retract(p, 0.1 * u, masks)
p_new, new_masks = ut3.MANIFOLD.base_point(x_new, new_x_masks)
u_moved = ut3.MANIFOLD.transport(u, p_new.frame, masks, new_masks)
print(x_new, ut3.is_gauged(u_moved, new_masks))

try:
    ut3.MANIFOLD.project_ambient(p.frame, Y, masks, None)
except TypeError:
    print('a dense array raises TypeError')

f = p.frame
q_dense, _ = ut3.from_t3tangent(t3t.MANIFOLD.project_ambient(ut3.to_t3frame(f, masks), Y), N=f.N, nD=f.nD, nU=f.nU, rL=f.rL, rR=f.rR)
print(ut3.tangent_allclose(q_dense, q, masks))
print(np.allclose(ut3.tangent_to_dense(ut3.tangent_add(q_dense, u, masks), masks), Q + U))
