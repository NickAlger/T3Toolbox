"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform objects ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux = t3t.UniformTuckerTensorTrain.from_t3(x)

v = ux.to_t3().to_vector()
r = ux.to_t3()
ux_again = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.from_vector(v, r.shape, r.tucker_ranks, r.tt_ranks), N=ux.N, n=ux.n, r=ux.r)
print(v.shape, ux_again)
print(np.allclose(ux_again.to_dense(), ux.to_dense()))

frame = t3t.UNIFORM_MANIFOLD.frame(ux)
u = t3t.UNIFORM_MANIFOLD.randn(frame)
w = t3t.UNIFORM_MANIFOLD.randn(frame)

c = u.to_t3tangent().to_vector()
variations = t3t.T3Variations.from_vector(c, frame.to_t3frame().variation_shapes)
u_again = t3t.UT3Tangent(frame, t3t.UT3Variations.from_t3variations(
    variations, N=frame.N, nD=frame.nD, nU=frame.nU, rL=frame.rL, rR=frame.rR))
print(np.allclose((u_again - u).to_dense(), 0.0))
print(np.isclose(c @ w.to_t3tangent().to_vector(), np.sum(u.to_dense() * w.to_dense())))
