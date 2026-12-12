"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- An optax step ---

import numpy as np
import optax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
gx = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # stands in for a gradient

optimizer = optax.adam(1e-2)
state = optimizer.init(x)
updates, state = optimizer.update(gx, state, x)
x_new = optax.apply_updates(x, updates)
print(type(x_new).__name__, x_new.tucker_ranks, x_new.tt_ranks, x_new.contains_jax)

frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)
gu = t3t.MANIFOLD.randn(frame)  # stands in for a gradient

optimizer = optax.sgd(0.1)
state = optimizer.init(u.coordinates)
updates, state = optimizer.update(gu.coordinates, state, u.coordinates)
u_new = t3t.T3Tangent(frame, optax.apply_updates(u.coordinates, updates))
error = np.linalg.norm(u_new.to_dense() - (u.to_dense() - 0.1 * gu.to_dense()))
print(error < 1e-5 * np.linalg.norm(u.to_dense()))
