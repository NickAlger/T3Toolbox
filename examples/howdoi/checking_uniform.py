"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux, masks = ut3.from_t3(x)
ux_wide, wide_masks = ut3.from_t3(x, n=7, r=5)  # the same tensor, padded wider
print(ux)
print(ux_wide)

print(np.allclose(ut3.to_dense(ux_wide, wide_masks), X))
print(ut3.allclose(ux, ux_wide, masks, wide_masks), ut3.corewise_equal(ux, ux_wide, masks, wide_masks))
print(np.isclose(ut3.norm(ux.direct_sum(-ux_wide), masks.direct_sum(wide_masks)), 0.0))

try:
    ut3.allclose(ux, x, masks, None)
except TypeError:
    print('a ragged T3 in ut3.allclose raises TypeError')
print(ut3.to_t3(ux, masks).allclose(x))
