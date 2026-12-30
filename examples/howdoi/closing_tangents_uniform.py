"""How do I close the boundary legs of a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/closing_tangents.html
(source: docs/howdoi/closing_tangents.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t

MANIFOLD = t3t.MANIFOLD
np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(ux.r)  # every bond, and each leg, is this wide

a, b = np.random.randn(2), np.random.randn(3)
ua, ub = (np.pad(c, (0, ux.r - len(c))) for c in (a, b))
print(np.allclose(ux.to_dense(ua, ub), x.to_dense(a, b)))

u = MANIFOLD.randn(MANIFOLD.base_point(ux).frame)
U = u.to_dense(ua, ub)
print(U.shape)

z = u.to_ut3()
left, right = u.to_ut3_boundaries(ua, ub)
print(ux.r, z.r)
print(np.allclose(z.to_dense(left, right), U))

r = u.frame.rL
print(np.array_equal(left[:r], ua), np.array_equal(right[r:], ub))
wrong = np.concatenate([ub, np.zeros(r)])
print(np.allclose(z.to_dense(left, wrong), U))
print(np.allclose(z.to_dense(), u.to_dense()))

# --- Join it to something else ---

E_left, E_right = u.to_ut3_boundaries('open', 'open')
print(E_left.shape, np.allclose(ua @ E_left, left), np.allclose(ub @ E_right, right))

back = MANIFOLD.project_ambient(u.frame, z, left_boundary=E_left, right_boundary=E_right)
print(back.allclose(u))

legs = ('open', 'open')
print(np.isclose(ux.inner(z, E_left, E_right), np.sum(ux.to_dense(*legs) * u.to_dense(*legs))))
