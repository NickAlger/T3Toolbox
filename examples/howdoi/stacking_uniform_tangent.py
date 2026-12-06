"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 4, 2), (1, 2, 2, 1))
ua = t3t.UniformTuckerTensorTrain.from_t3(a)
uab = t3t.UniformTuckerTensorTrain.stack((ua, t3t.UniformTuckerTensorTrain.from_t3(b, n=ua.n, r=ua.r)))
frame = t3t.UNIFORM_MANIFOLD.frame(uab)                 # C = (2,)
u = t3t.UNIFORM_MANIFOLD.randn(frame, stack_shape=(4,))  # K = (4,)
U = u.to_dense()

print(u.tangent_stack_shape, u.frame_stack_shape, u.stack_shape)
print(u.variations.tucker_variations.shape, U.shape)
print(np.allclose(t3t.UNIFORM_MANIFOLD.norm(u), np.linalg.norm(U.reshape(4, 2, -1), axis=-1)))

uu, ff = u.unstack_tangents(), u.unstack_frame()
print(len(uu), len(ff))
print(np.allclose(t3t.UT3Tangent.stack_tangents(uu).to_dense(), U))
print(np.allclose(t3t.UT3Tangent.stack_frame(ff).to_dense(), U))
print(np.allclose(u.sum_tangents().to_dense(), U.sum(axis=0)))
