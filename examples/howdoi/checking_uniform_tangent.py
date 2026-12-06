"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
frame = t3t.UNIFORM_MANIFOLD.frame(ux)
u = t3t.UNIFORM_MANIFOLD.randn(frame)
v = t3t.UNIFORM_MANIFOLD.randn(frame)
U, V = u.to_dense(), v.to_dense()

print(np.isclose(t3t.UNIFORM_MANIFOLD.norm(u - v), np.linalg.norm(U - V)))
print(u.allclose(u + 1e-12 * v), u.allclose(v), u.corewise_equal(u))

t = u.to_ut3()
print(t.masks.tt_edge_mask[0])                                 # the leading boundary mask
print(np.allclose(t.to_dense(), U))
print(np.isclose(t.norm(), np.linalg.norm(U)), t.allclose(t))  # wrong
t = t.squash_tails()
print(t.masks.tt_edge_mask[0])
print(np.isclose(t.norm(), np.linalg.norm(U)), t.allclose(t))  # right
