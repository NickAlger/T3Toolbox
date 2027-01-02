"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
uxs, s_masks = ut3.from_t3(xs)
print(uxs)
print(uxs.tucker_supercore.shape, uxs.tt_supercore.shape)
print(np.allclose(ut3.to_dense(uxs, s_masks), xs.to_dense()))

# --- Ranks may vary across a uniform stack ---

a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 4, 2), (1, 2, 2, 1))
ua, a_masks = ut3.from_t3(a)
ub, b_masks = ut3.from_t3(b, n=ua.n, r=ua.r)  # pad b like a
uab, masks = ut3.UT3Supercores.stack((ua, ub)), ut3.UT3Masks.stack((a_masks, b_masks))
print(uab)
print(masks.tucker_ranks.tolist(), masks.tt_ranks.tolist())
D = ut3.to_dense(uab, masks)
print(np.allclose(D[0], a.to_dense()), np.allclose(D[1], b.to_dense()))

tucker_ranks = np.array([[3, 2], [5, 4], [2, 2]])
tt_ranks = np.array([[1, 1], [3, 2], [2, 2], [1, 1]])
vab, v_masks = ut3.randn((10, 11, 12), tucker_ranks, tt_ranks, stack_shape=(2,))
print(vab, v_masks.tucker_ranks.tolist())

try:
    ut3.UT3Supercores.stack((ua, ut3.from_t3(b)[0]))
except ValueError:
    print('stack raises ValueError')

# --- Unstack, convert back and sum ---

parts, part_masks = uab.unstack(), masks.unstack()
print(parts[1], part_masks[1].tucker_ranks)
ragged = ut3.to_t3(uab, masks)
print(type(ragged).__name__, ragged[1].tucker_ranks, ragged[1].tt_ranks)

print(ut3.norm(uab, masks).shape)

s, sum_masks = uab.direct_sum_stack(), masks.direct_sum_stack()
print(s, np.allclose(ut3.to_dense(s, sum_masks), D.sum(axis=0)))
print(sum_masks.tt_ranks, ut3.squash_tails(s, sum_masks)[1].tt_ranks)
print(uab.direct_sum_stack(axis=0).stack_shape)
