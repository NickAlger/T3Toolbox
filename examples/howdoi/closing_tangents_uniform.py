"""How do I close the boundary legs of a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/closing_tangents.html
(source: docs/howdoi/closing_tangents.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
ux, x_masks = ut3.from_t3(x)
print(ux.r)  # every bond, and each leg, is this wide

a, b = np.random.randn(2), np.random.randn(3)
ua, ub = (np.pad(c, (0, ux.r - len(c))) for c in (a, b))
print(np.allclose(ut3.to_dense(ux, x_masks, ua, ub), x.to_dense(a, b)))

p, masks = ut3.MANIFOLD.base_point(ux, x_masks)  # masks: those of the frame, for everything at the point
u = ut3.MANIFOLD.randn(p.frame, masks)
U = ut3.tangent_to_dense(u, masks, ua, ub)
print(U.shape)

z, z_masks = ut3.tangent_to_ut3(u, masks)
left, right = ut3.tangent_to_ut3_boundaries(u, ua, ub)
print(ux.r, z.r)
print(np.allclose(ut3.to_dense(z, z_masks, left, right), U))

r = u.frame.rL
print(np.array_equal(left[:r], ua), np.array_equal(right[r:], ub))
wrong = np.concatenate([ub, np.zeros(r)])
print(np.allclose(ut3.to_dense(z, z_masks, left, wrong), U))
print(np.allclose(ut3.to_dense(z, z_masks), ut3.tangent_to_dense(u, masks)))

# --- Join it to something else ---

E_left, E_right = ut3.tangent_to_ut3_boundaries(u, 'open', 'open')
print(E_left.shape, np.allclose(ua @ E_left, left), np.allclose(ub @ E_right, right))

back = ut3.MANIFOLD.project_ambient(u.frame, z, masks, z_masks, left_boundary=E_left, right_boundary=E_right)
print(ut3.tangent_allclose(back, u, masks))

legs = ('open', 'open')
print(np.isclose(ut3.inner(ux, z, x_masks, z_masks, E_left, E_right),
                 np.sum(ut3.to_dense(ux, x_masks, *legs) * ut3.tangent_to_dense(u, masks, *legs))))
