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
shape = (10, 11, 12)
xs, masks = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
tucker_supercore, tt_supercore = xs

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

XS = dense(xs, masks)
print(tucker_supercore.shape[1:-2], tucker_supercore.shape, tt_supercore.shape)

xx = ut3_operations.ut3_unstack(xs)  # the two supercores of each element
mm = ut3_masking.ut3_unstack_masks(masks)
print(len(xx), np.allclose(dense(xx[1], mm[1]), XS[1]))
back = ut3_operations.ut3_stack(xx)
print(np.allclose(dense(back, ut3_masking.ut3_stack_masks(mm)), XS))

print(ut3_linalg.ut3_norm(ut3_apply_masks(xs, shape, masks), shape).shape)
s, s_masks = ut3_linalg.ut3_direct_sum_stack(xs), ut3_masking.ut3_direct_sum_stack_masks(masks)
print(np.allclose(dense(s, s_masks), XS.sum(axis=0)))
closed = ut3_operations.ut3_squash_tails(ut3_apply_masks(s, shape, s_masks))
closed_masks = ut3_masking.ut3_squash_tails_masks(s_masks)
print(s_masks[1].sum(axis=-1), closed_masks[1].sum(axis=-1), np.allclose(dense(closed, closed_masks), dense(s, s_masks)))
