"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox.uniform as ut3

np.random.seed(0)
tucker_ranks, tt_ranks = np.array([[3, 2], [5, 4], [2, 2]]), np.array([[1, 1], [3, 2], [2, 2], [1, 1]])  # one column per element
p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), tucker_ranks, tt_ranks, stack_shape=(2,)))    # C = (2,)
u = ut3.MANIFOLD.randn(p.frame, masks, (4,))                                                             # K = (4,)
U = ut3.tangent_to_dense(u, masks)

print(u.tangent_stack_shape, u.frame.stack_shape, u.stack_shape, masks.stack_shape)
print(u.tucker_coordinates.shape, U.shape)
print(np.allclose(ut3.MANIFOLD.norm(u, masks), np.linalg.norm(U.reshape(4, 2, -1), axis=-1)))

uu = u.unstack_tangents()  # over K
ff, mm = u.unstack(), masks.unstack()  # over C
print(len(uu), len(ff))
print(np.allclose(ut3.tangent_to_dense(ut3.stack_tangents(uu, masks), masks), U))
print(np.allclose(ut3.tangent_to_dense(ut3.UT3TangentSupercores.stack(ff), ut3.UT3FrameMasks.stack(mm)), U))
print(np.allclose(ut3.tangent_to_dense(u.sum_tangents(), masks), U.sum(axis=0)))
