"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux, masks = ut3.from_t3(x)
print(np.allclose(ut3.to_dense(ux.reverse(), masks.reverse()), X.transpose(2, 1, 0)))

print(masks.segment(1, 3).tt_ranks)
w = ut3.UT3Supercores.concatenate([ux.segment(0, 1), ux.segment(1, 3)])
w_masks = ut3.UT3Masks.concatenate([masks.segment(0, 1), masks.segment(1, 3)])
print(ut3.allclose(w, ux, w_masks, masks))

uxs, s_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
print(uxs.segment(1, 3).stack_shape, s_masks.segment(1, 3).tt_ranks[:, 0])
