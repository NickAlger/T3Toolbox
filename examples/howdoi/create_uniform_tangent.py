"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox.uniform as ut3

np.random.seed(0)
p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
u = ut3.MANIFOLD.randn(p.frame, masks)
U = ut3.tangent_to_dense(u, masks)
print(u.frame)

z, z_masks = ut3.tangent_to_ut3(u, masks)  # as a uniform T3
print(np.allclose(ut3.to_dense(z, z_masks, *ut3.tangent_to_ut3_boundaries(u)), U))  # with what closes it

ut3.save('u.npz', u, masks)
u_loaded, loaded_masks = ut3.load('u.npz')
print(np.allclose(ut3.tangent_to_dense(u_loaded, loaded_masks), U))
print(np.isclose(ut3.MANIFOLD.inner(u, u_loaded, masks), np.sum(U * U)))
