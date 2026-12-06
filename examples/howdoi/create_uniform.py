"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
uz = t3t.UniformTuckerTensorTrain.zeros((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
uo = t3t.UniformTuckerTensorTrain.ones((10, 11, 12))
print(ux)
print(ux.shape, ux.tucker_ranks, ux.tt_ranks)
print(ux.N, ux.n, ux.r)
print(np.allclose(uz.to_dense(), 0.0), np.allclose(uo.to_dense(), 1.0))

print(ux.tucker_supercore.shape, ux.tt_supercore.shape)  # (d, n, N), (d, r, n, r)
print(ux.masks.tucker_edge_mask.astype(int))             # the real Tucker slots of each mode

F = [np.random.randn(4, N) for N in (10, 11, 12)]
uc = t3t.UniformTuckerTensorTrain.from_t3(t3t.TuckerTensorTrain.from_canonical(F))
print(uc, np.allclose(uc.to_dense(), np.einsum('ri,rj,rk->ijk', *F)))

ux.save('ux.npz')
ux_loaded = t3t.UniformTuckerTensorTrain.load('ux.npz')
print(ux_loaded.corewise_equal(ux), ux_loaded.shape)
