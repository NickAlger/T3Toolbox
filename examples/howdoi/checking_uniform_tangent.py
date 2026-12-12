"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
frame = t3t.MANIFOLD.base_point(ux).frame
u = t3t.MANIFOLD.randn(frame)
v = t3t.MANIFOLD.randn(frame)
U, V = u.to_dense(), v.to_dense()

print(np.isclose(t3t.MANIFOLD.norm(u - v), np.linalg.norm(U - V)))
print(u.allclose(u + 1e-12 * v), u.allclose(v))
print(cw.corewise_equal(u.data, u.data), cw.corewise_equal(u.data, (1.0 * u + 0.0 * v).data))
