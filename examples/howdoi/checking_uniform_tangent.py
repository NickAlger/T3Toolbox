"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox.uniform as ut3
import t3toolbox.backend.base.corewise as cw

np.random.seed(0)
p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
u, v = ut3.MANIFOLD.randn(p.frame, masks), ut3.MANIFOLD.randn(p.frame, masks)
U, V = ut3.tangent_to_dense(u, masks), ut3.tangent_to_dense(v, masks)

print(np.isclose(ut3.MANIFOLD.norm(ut3.tangent_add(u, -v, masks), masks), np.linalg.norm(U - V)))
print(ut3.tangent_allclose(u, ut3.tangent_add(u, 1e-12 * v, masks), masks), ut3.tangent_allclose(u, v, masks))
print(cw.corewise_equal(u.coordinates, u.coordinates), cw.corewise_equal(u.coordinates, v.coordinates))
