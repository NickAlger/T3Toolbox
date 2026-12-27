"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import math
import t3toolbox.backend.base.corewise as corewise
from t3toolbox.backend.algebra import t3_conversions, ut3_constructors, ut3_conversions, ut3_masking

np.random.seed(0)
x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
z = ut3_constructors.ut3_zeros((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
o = ut3_constructors.ut3_ones((10, 11, 12))
tucker_supercore, tt_supercore, shape, (tucker_mask, tt_mask) = x
print(tucker_supercore.shape, tt_supercore.shape, shape)
print(tucker_mask.sum(-1), tt_mask.sum(-1))  # Tucker ranks, TT ranks
print(math.prod(shape), tucker_supercore.size + tt_supercore.size)  # tensor size, stored numbers

def dense(x):  # the tensor of raw data x
    return ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(x[:2], x[2], x[3]), x[2])

print(np.allclose(dense(z), 0.0), np.allclose(dense(o), 1.0))

F = [np.random.randn(4, N) for N in (10, 11, 12)]
c = ut3_conversions.t3_to_ut3(t3_conversions.t3_from_canonical(F))
print(np.allclose(dense(c), np.einsum('ri,rj,rk->ijk', *F)))

ut3_constructors.ut3_save('ux.npz', x)
x_loaded = ut3_constructors.ut3_load('ux.npz')
print(corewise.corewise_equal(x_loaded, x))  # supercores, shape and masks

X = dense(x)
x_copy = (x[0].copy(), x[1].copy()) + x[2:]  # a deep copy of the supercores
x_copy[0][0, 0, 0] = 100.0
print(np.allclose(dense(x), X))  # x is unchanged
