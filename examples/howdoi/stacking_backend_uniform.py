"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
from t3toolbox.backend.algebra import ut3_constructors, ut3_linalg, ut3_masking, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
xs = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
tucker_supercore, tt_supercore, shape, masks = xs

def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x), shape=x[2])

XS = dense(xs)
print(tucker_supercore.shape[1:-2], tucker_supercore.shape, tt_supercore.shape)

xx = ut3_operations.ut3_unstack(xs[:2])
mm = ut3_masking.ut3_unstack_masks((shape, *masks))
print(len(xx), np.allclose(dense((*xx[1], shape, mm[1][1:])), XS[1]))
shape, *masks = ut3_masking.ut3_stack_masks(mm)
print(np.allclose(dense((*ut3_operations.ut3_stack(xx), shape, tuple(masks))), XS))

print(ut3_linalg.ut3_norm(ut3_apply_masks(xs)).shape)
shape, *masks = ut3_masking.ut3_direct_sum_stack_masks((shape, *masks))
s = (*ut3_linalg.ut3_direct_sum_stack(xs[:2]), shape, tuple(masks))
print(np.allclose(dense(s), XS.sum(axis=0)))
shape, *masks = ut3_masking.ut3_squash_tails_masks((shape, *masks))
closed = (*ut3_operations.ut3_squash_tails(ut3_apply_masks(s)), shape, tuple(masks))
print(s[3][1].sum(axis=-1), closed[3][1].sum(axis=-1), np.allclose(dense(closed), dense(s)))
