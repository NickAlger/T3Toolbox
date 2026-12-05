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
frame = t3t.MANIFOLD.frame(x)  # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # a random tangent vector at x
print(u)

U = u.to_dense()
print(U.shape, np.allclose(u.to_t3().to_dense(), U))
print(u.to_t3().ranks)
print(u.frame)

u.save('u.npz')
u_loaded = t3t.T3Tangent.load('u.npz')
print(np.allclose(u_loaded.to_dense(), U))
print(np.isclose(t3t.MANIFOLD.inner(u, u_loaded), np.sum(U * U)))

frame.save('frame.npz')
u.variations.save('u_variations.npz')
f = t3t.T3Frame.load('frame.npz')
w = t3t.T3Tangent(f, t3t.T3Variations.load('u_variations.npz'))
print(np.allclose(w.to_dense(), U))
