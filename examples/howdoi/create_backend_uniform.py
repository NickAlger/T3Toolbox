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
shape = (10, 11, 12)
x, x_masks = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
z, z_masks = ut3_constructors.ut3_zeros(shape, (3, 5, 2), (1, 3, 2, 1))
o, o_masks = ut3_constructors.ut3_ones(shape)
(tucker_supercore, tt_supercore), (tucker_mask, tt_mask) = x, x_masks
print(tucker_supercore.shape, tt_supercore.shape)
print(tucker_mask.sum(-1), tt_mask.sum(-1))  # Tucker ranks, TT ranks
print(math.prod(shape), tucker_supercore.size + tt_supercore.size)  # tensor size, stored numbers

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(cores, shape, masks), shape)

print(np.allclose(dense(z, z_masks), 0.0), np.allclose(dense(o, o_masks), 1.0))

F = [np.random.randn(4, N) for N in (10, 11, 12)]
c, _, c_masks = ut3_conversions.t3_to_ut3(t3_conversions.t3_from_canonical(F))
print(np.allclose(dense(c, c_masks), np.einsum('ri,rj,rk->ijk', *F)))

ut3_constructors.ut3_save('ux.npz', x, shape, x_masks)
loaded = ut3_constructors.ut3_load('ux.npz')
print(corewise.corewise_equal(loaded, (x, shape, x_masks)))  # supercores, shape and masks

X = dense(x, x_masks)
x_copy = (x[0].copy(), x[1].copy())  # a deep copy of the supercores
x_copy[0][0, 0, 0] = 100.0
print(np.allclose(dense(x, x_masks), X))  # x is unchanged
