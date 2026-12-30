"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(ux).frame
u = t3t.MANIFOLD.randn(frame)
U = u.to_dense()
print(u.frame)
print(np.allclose(u.to_ut3().to_dense(*u.to_ut3_boundaries()), U))  # as a uniform T3, with what closes it

u.save('u.npz')
u_loaded = t3t.UT3Tangent.load('u.npz')
print(np.allclose(u_loaded.to_dense(), U))
print(np.isclose(t3t.MANIFOLD.inner(u, u_loaded), np.sum(U * U)))
