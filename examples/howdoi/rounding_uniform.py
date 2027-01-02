"""How do I round a Tucker tensor train with t3svd?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/rounding.html
(source: docs/howdoi/rounding.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
z = x + y
uz, masks = ut3.from_t3(z)

uc, c_masks, ss_tucker, ss_tt = ut3.t3svd(uz, masks, max_tucker_ranks=4, max_tt_ranks=3)
zc, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(c_masks.tucker_ranks, c_masks.tt_ranks)
print(np.allclose(ut3.to_dense(uc, c_masks), zc.to_dense()))
print(ss_tucker.shape, ss_tt.shape)  # one padded array each: (d, n) and (d + 1, r)

try:
    ut3.t3svd(uz, masks, rtol=1e-3)
except TypeError:
    print('rtol raises TypeError')

small, small_masks = uc.narrowed(n=4, r=3), c_masks.narrowed(n=4, r=3)
print(uc)
print(small)
print(np.allclose(ut3.to_dense(small, small_masks), zc.to_dense()))

um, m_masks = ut3.rank_adjustment_sweep(uc, c_masks, 'right_to_left')
print(m_masks.tucker_ranks, ut3.has_minimal_ranks(um, m_masks), ut3.allclose(um, uc, m_masks, c_masks))

uc2, masks2, _, _ = ut3.t3svd(uz, masks, max_tucker_ranks=(5, 1, 4))
for direction in ['right_to_left', 'left_to_right']:
    w, w_masks = ut3.rank_adjustment_sweep(uc2, masks2, direction)
    print(direction, ut3.allclose(w, uc2, w_masks, masks2), ut3.has_minimal_ranks(w, w_masks))

zz, zz_masks = ut3.from_t3(t3t.TuckerTensorTrain.stack([z, z]))
r2, r2_masks, _, _ = ut3.t3svd(
    zz, zz_masks, max_tucker_ranks=np.array([[2, 4]] * 3), max_tt_ranks=np.array([[2, 4]] * 4))
print(r2_masks.tucker_ranks.tolist(), r2_masks.tt_ranks.tolist())  # rows: edges; columns: stack elements

a, _, _ = z.t3svd(max_tucker_ranks=2, max_tt_ranks=2)
b, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=4)
R2 = ut3.to_dense(r2, r2_masks)
print(np.allclose(R2[0], a.to_dense()), np.allclose(R2[1], b.to_dense()))
