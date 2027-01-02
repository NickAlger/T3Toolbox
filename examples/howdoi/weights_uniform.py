"""How do I weight a Tucker tensor train or a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/weights.html
(source: docs/howdoi/weights.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
import t3toolbox.experimental.weights as t3w

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
w = t3w.T3Weights(tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
                  tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks))
wy = t3w.T3Weights(tuple(np.random.rand(n) + 0.5 for n in y.tucker_ranks),
                   tuple(np.random.rand(r) + 0.5 for r in y.tt_ranks))

(ux, masks), (uy, y_masks) = ut3.from_t3(x), ut3.from_t3(y)
uw, uwy = t3w.UT3Weights.from_t3weights(w), t3w.UT3Weights.from_t3weights(wy)
print(uw)
print(np.allclose(ut3.to_dense(t3w.ut3_absorb_weights(ux, uw, masks), masks), t3w.t3_absorb_weights(x, w).to_dense()))
print(np.isclose(t3w.ut3_weighted_norm(ux, uw, masks), t3w.t3_weighted_norm(x, w), atol=0))
print(np.isclose(t3w.ut3_weighted_inner(ux, uw, uy, uwy, masks, y_masks), t3w.t3_weighted_inner(x, w, y, wy), atol=0))

us, s_masks = ux.direct_sum(uy), masks.direct_sum(y_masks)
print(uw.concatenate(uwy).tt_ranks.tolist(), s_masks.tt_ranks.tolist())
print(np.allclose(ut3.to_dense(t3w.ut3_absorb_weights(us, uw.concatenate(uwy), s_masks), s_masks),
                  t3w.t3_absorb_weights(x.direct_sum(y), w.concatenate(wy)).to_dense()))

# --- The padding ---

upad, pad_masks = ut3.from_t3(x, n=8, r=6)
print(upad, t3w.UT3Weights.from_t3weights(w))
try:
    t3w.ut3_weighted_norm(upad, t3w.UT3Weights.from_t3weights(w), pad_masks)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

uwpad = t3w.UT3Weights.from_t3weights(w, n=upad.n, r=upad.r)
print(uwpad, np.isclose(t3w.ut3_weighted_norm(upad, uwpad, pad_masks), t3w.t3_weighted_norm(x, w)))

inv = uwpad.reciprocal()
print(np.isfinite(inv.tucker_weight_supercore).all())
with np.errstate(divide='ignore'):
    print(np.isinf(1.0 / uwpad.tucker_weight_supercore).any())
print(np.isclose(t3w.ut3_weighted_norm(upad, inv, pad_masks), t3w.t3_weighted_norm(x, w.reciprocal()), atol=0))

# --- Uniform tangent vectors ---

ufw = t3w.UT3FrameWeights.from_ut3weights(uw)
p, f_masks = ut3.MANIFOLD.base_point(ux, masks)
uu = ut3.MANIFOLD.randn(p.frame, f_masks)
print(ufw)
print(np.isclose(t3w.weighted_norm(uu, ufw, f_masks),
                 ut3.tangent_coordinate_norm(t3w.absorb_weights(uu, ufw, f_masks), f_masks), atol=0))

fw = t3w.T3FrameWeights.from_t3weights(w)  # the same metric, ragged
print(np.isclose(t3w.weighted_norm(uu, ufw, f_masks), t3w.weighted_norm(ut3.to_t3tangent(uu, f_masks), fw), atol=0))
