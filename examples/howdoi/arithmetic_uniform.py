"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()
ux, x_masks = ut3.from_t3(x)
uy, y_masks = ut3.from_t3(y)

uz, z_masks = (2 * ux).direct_sum(-uy / 4), x_masks.direct_sum(y_masks)
print(np.allclose(ut3.to_dense(uz, z_masks), 2 * X - Y / 4))
print(np.isclose(ut3.inner(ux, uy, x_masks, y_masks), np.sum(X * Y)), np.isclose(ut3.norm(ux, x_masks), np.linalg.norm(X)))

us, s_masks = ux.direct_sum(uy), x_masks.direct_sum(y_masks)
print(ux)
print(uy)
print(us)
print(s_masks.tucker_ranks, s_masks.tt_ranks)
us, s_masks = ut3.squash_tails(us, s_masks)
print(s_masks.tt_ranks, np.allclose(ut3.to_dense(us, s_masks), X + Y))

try:
    ux + uy
except TypeError as e:
    print('TypeError:', e)

a, b = np.random.randn(ux.r), np.random.randn(ux.r)  # what closes the legs of ux
c, d = np.random.randn(uy.r), np.random.randn(uy.r)  # and of uy; in one environment they are the same vectors
uv, v_masks = ut3.squash_tails(ux.direct_sum(uy), x_masks.direct_sum(y_masks), np.concatenate([a, c]), np.concatenate([b, d]))
print(v_masks.tt_ranks, np.allclose(ut3.to_dense(uv, v_masks), ut3.to_dense(ux, x_masks, a, b) + ut3.to_dense(uy, y_masks, c, d)))

up, p_masks = ux.elementwise_product(uy), x_masks.kronecker(y_masks)
print(np.allclose(ut3.to_dense(up, p_masks), X * Y))
print(up, p_masks.tucker_ranks, p_masks.tt_ranks)

up, p_masks, _, _ = ut3.t3svd(up, p_masks, max_tucker_ranks=4, max_tt_ranks=3)
up, p_masks = up.narrowed(n=4, r=3), p_masks.narrowed(n=4, r=3)
print(up, p_masks.tucker_ranks, p_masks.tt_ranks)
