"""How do I round a Tucker tensor train with t3svd?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/rounding.html
(source: docs/howdoi/rounding.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
z = x + y
uz = t3t.UniformTuckerTensorTrain.from_t3(z)

uc, ss_tucker, ss_tt = uz.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
zc, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(uc)
print(uc.tucker_ranks, uc.tt_ranks, np.allclose(uc.to_dense(), zc.to_dense()))
print(ss_tucker.shape, ss_tt.shape)  # one padded array each: (d, n) and (d + 1, r)
print(uc.narrowed(n=4, r=3))         # smaller arrays, the same tensor

try:
    uz.t3svd(rtol=1e-3)
except TypeError:
    print('rtol raises TypeError')

um = uc.rank_adjustment_sweep('right_to_left')
print(um.tucker_ranks, um.has_minimal_ranks(), np.allclose(um.to_dense(), uc.to_dense()))

uc2, _, _ = uz.t3svd(max_tucker_ranks=(5, 1, 4))
right = uc2.rank_adjustment_sweep('right_to_left')
other = uc2.rank_adjustment_sweep('left_to_right')
print(np.allclose(right.to_dense(), uc2.to_dense()), right.has_minimal_ranks())
print(np.allclose(other.to_dense(), uc2.to_dense()), other.has_minimal_ranks())

zz = t3t.UniformTuckerTensorTrain.from_t3(t3t.TuckerTensorTrain.stack([z, z]))
r2, _, _ = zz.t3svd(max_tucker_ranks=np.array([[2, 4]] * 3), max_tt_ranks=np.array([[2, 4]] * 4))
print(r2.tucker_ranks.tolist(), r2.tt_ranks.tolist())  # rows: edges; columns: stack elements

a, _, _ = z.t3svd(max_tucker_ranks=2, max_tt_ranks=2)
b, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=4)
print(np.allclose(r2.to_dense()[0], a.to_dense()), np.allclose(r2.to_dense()[1], b.to_dense()))
