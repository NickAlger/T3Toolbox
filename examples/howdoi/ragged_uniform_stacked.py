"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))

uxs, masks = ut3.from_t3(xs)
print(uxs)
print(uxs.tucker_supercore.shape, masks.tucker_ranks.shape)

tree = ut3.to_t3(uxs, masks)
print(type(tree).__name__, len(tree), tree[0].stack_shape)
print(np.allclose(t3t.TuckerTensorTrain.stack(tree).to_dense(), xs.to_dense()))

a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
ua, a_masks = ut3.from_t3(a)
ub, b_masks = ut3.from_t3(b, n=ua.n, r=ua.r)  # pad b like a

uab, ab_masks = ut3.UT3Supercores.stack((ua, ub)), ut3.UT3Masks.stack((a_masks, b_masks))
print(uab)
print(ab_masks.tucker_ranks)  # one column per element
print([t.tucker_ranks for t in ut3.to_t3(uab, ab_masks)])

try:
    ut3.UT3Supercores.stack((ua, ut3.from_t3(b)[0]))
except ValueError:
    print('stacking different padded sizes raises ValueError')
