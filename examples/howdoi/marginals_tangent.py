"""How do I sum, average or marginalize over modes, or integrate against weights?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/marginals.html
(source: docs/howdoi/marginals.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)  # a tangent vector at x
U = u.to_dense()

z = u.to_t3().squash_tails(*u.to_t3_boundaries())
print(np.allclose(z.sum(axis=0).to_dense(), U.sum(axis=0)))
print(np.isclose(z.sum(), U.sum()))

p, masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
uu = ut3.MANIFOLD.randn(p.frame, masks)
UU = ut3.tangent_to_dense(uu, masks)
t, t_masks = ut3.squash_tails(*ut3.tangent_to_ut3(uu, masks), *ut3.tangent_to_ut3_boundaries(uu))  # a uniform T3 with the tensor of uu
print(np.isclose(ut3.sum(t, t_masks), UU.sum()))

ws = [np.random.rand(N) for N in x.shape]
uW, W_masks = ut3.from_t3(t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws]))
integral = np.einsum('ijk,i,j,k->', UU, *ws)
print(np.isclose(ut3.inner(t, uW, t_masks, W_masks), integral))
