"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ut3_conversions, ut3_masking
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
X = t3_to_dense(x)

cores, shape, masks = ut3_conversions.t3_to_ut3(x)
(tucker_supercore, tt_supercore), (tucker_edge_mask, tt_edge_mask) = cores, masks
print(tucker_supercore.shape, tt_supercore.shape, shape)
print(tucker_edge_mask.shape, tt_edge_mask.shape, tucker_edge_mask.dtype)
masked = ut3_masking.ut3_apply_masks(cores, shape, masks)  # the supercores, zero in the padding
print(np.allclose(ut3_conversions.ut3_to_dense(masked, shape), X))

tucker_cores, tt_cores = ut3_conversions.ut3_to_t3(cores, shape, masks)
print([B.shape for B in tucker_cores], [G.shape for G in tt_cores])

(_, wide_tt_supercore), _, _ = ut3_conversions.t3_to_ut3(x, N=16, n=8, r=6)
print(wide_tt_supercore.shape)

xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,)).data
cores, shape, masks = ut3_conversions.t3_to_ut3(xs)
print(cores[0].shape, masks[0].shape)  # stack axes after the core index, in supercores and masks
pairs = ut3_conversions.ut3_to_t3(cores, shape, masks)
print(len(pairs), [G.shape for G in pairs[0][1]])
