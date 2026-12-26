"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
from t3toolbox.backend.algebra import ut3_constructors, ut3_linalg, ut3_masking, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense

np.random.seed(0)
xs = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
tucker_supercore, tt_supercore, shape, masks = xs
XS = ut3_to_dense(xs)
print(tucker_supercore.shape[1:-2], tucker_supercore.shape, tt_supercore.shape)

xx = ut3_operations.ut3_unstack(xs[:2])
mm = ut3_masking.ut3_unstack_masks((shape, *masks))
print(len(xx), np.allclose(ut3_to_dense((*xx[1], shape, mm[1][1:])), XS[1]))
shape, *masks = ut3_masking.ut3_stack_masks(mm)
print(np.allclose(ut3_to_dense((*ut3_operations.ut3_stack(xx), shape, tuple(masks))), XS))

print(ut3_linalg.ut3_norm(xs).shape)
s = ut3_linalg.ut3_direct_sum_stack(xs)
print(np.allclose(ut3_to_dense(s), XS.sum(axis=0)))
print(s[3][1].sum(axis=-1), ut3_operations.ut3_squash_tails(s)[3][1].sum(axis=-1))
