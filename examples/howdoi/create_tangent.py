"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame  # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # a random tangent vector at x
print(u)

U = u.to_dense()
print(U.shape, np.allclose(u.to_t3().to_dense(*u.to_t3_boundaries()), U))
print(u.to_t3().ranks)
print(u.frame)

u.save('u.npz')
u_loaded = t3t.T3Tangent.load('u.npz')
print(np.allclose(u_loaded.to_dense(), U))
print(np.isclose(t3t.MANIFOLD.inner(u, u_loaded), np.sum(U * U)))

frame.save('frame.npz')
np.savez('u_coordinates.npz', *u.tucker_coordinates, *u.tt_coordinates)
f = t3t.T3Frame.load('frame.npz')
arrays = list(np.load('u_coordinates.npz').values())
w = t3t.T3Tangent(f, (tuple(arrays[:3]), tuple(arrays[3:])))
print(np.allclose(w.to_dense(), U))
