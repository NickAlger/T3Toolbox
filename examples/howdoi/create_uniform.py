"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
ux, masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
uz, z_masks = ut3.zeros((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
uo, o_masks = ut3.ones((10, 11, 12))
print(ux)
print(ux.shape, masks.tucker_ranks, masks.tt_ranks)
print(ux.N, ux.n, ux.r)
print(np.allclose(ut3.to_dense(uz, z_masks), 0.0), np.allclose(ut3.to_dense(uo, o_masks), 1.0))

print(ux.tucker_supercore.shape, ux.tt_supercore.shape)  # (d, n, N), (d, r, n, r)
print(masks.tucker_edge_mask.astype(int))                # the real Tucker slots of each mode

F = [np.random.randn(4, N) for N in (10, 11, 12)]
uc, c_masks = ut3.from_t3(t3t.TuckerTensorTrain.from_canonical(F))
print(uc, np.allclose(ut3.to_dense(uc, c_masks), np.einsum('ri,rj,rk->ijk', *F)))

ut3.save('ux.npz', ux, masks)
ux_loaded, loaded_masks = ut3.load('ux.npz')
print(ut3.corewise_equal(ux_loaded, ux, loaded_masks, masks), ux_loaded.shape)
