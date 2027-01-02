"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform objects ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
ux, masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))

x = ut3.to_t3(ux, masks)
v = x.to_vector()
ux_again, masks_again = ut3.from_t3(
    t3t.TuckerTensorTrain.from_vector(v, x.shape, x.tucker_ranks, x.tt_ranks), N=ux.N, n=ux.n, r=ux.r)
print(v.shape, ux_again)
print(ut3.allclose(ux_again, ux, masks_again, masks))

p, masks = ut3.MANIFOLD.base_point(ux, masks)  # the masks of the frame
frame = p.frame
u, w = ut3.MANIFOLD.randn(frame, masks), ut3.MANIFOLD.randn(frame, masks)

c = ut3.to_t3tangent(u, masks).to_vector()
u_again, _ = ut3.from_t3tangent(
    t3t.T3Tangent.from_vector(c, ut3.to_t3frame(frame, masks)),
    N=frame.N, nD=frame.nD, nU=frame.nU, rL=frame.rL, rR=frame.rR)
print(ut3.tangent_allclose(u_again, u, masks))
print(np.isclose(c @ ut3.to_t3tangent(w, masks).to_vector(),
                 np.sum(ut3.tangent_to_dense(u, masks) * ut3.tangent_to_dense(w, masks))))
