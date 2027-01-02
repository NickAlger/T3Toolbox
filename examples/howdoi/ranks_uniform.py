"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

ux, masks = ut3.from_t3(x)
print(ux)
uw, w_masks = ux.widened(n=8, r=6), masks.widened(n=8, r=6)  # or ut3.from_t3(x, n=8, r=6)
print(uw)
print(w_masks.tucker_ranks, w_masks.tt_ranks, np.allclose(ut3.to_dense(uw, w_masks), X))
un, n_masks = uw.narrowed(n=5, r=3), w_masks.narrowed(n=5, r=3)  # the masks raise if a real slot would be dropped
print(un)

uy = ut3.apply_masks(uw, w_masks)  # zeros in the padding
y_masks = w_masks.augmented((4, 6, 3), (1, 4, 3, 1))
print(uy)
print(y_masks.tucker_ranks, y_masks.tt_ranks, np.allclose(ut3.to_dense(uy, y_masks), X))

try:
    masks.augmented((4, 6, 3), (1, 4, 3, 1))
except ValueError:
    print('no room for the new slots: ValueError')  # widen first, or give augmented the new sizes, n= and r=

print(ut3.minimal_ranks(uy, y_masks), ut3.has_minimal_ranks(uy, y_masks))
print(ut3.oversampled_ranks(uy, y_masks, 1))
