"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform frames ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
n, r = (4, 6, 3), (1, 4, 3, 1)
ux, masks = ut3.from_t3(x)
widths = ufv_frame_widths(ux.N, max(n), max(r))

p, p_masks = ut3.augmented_base_point(ux, masks, n, r, widths)
print(p_masks.down_mask.sum(axis=-1), p_masks.frame_left_mask.sum(axis=-1), ut3.frame_is_orthogonal(p.frame, p_masks))

ww = [np.random.randn(500, N) for N in x.shape]
samples = ut3.PackedVectors.pack(ww)
residual = x.apply(ww) - y.apply(ww)

def hint_values(frame, masks, hint):  # the gradient of |residual|^2 / 2 at a frame
    samples, residual = hint
    return ut3.tangent_apply_transpose(frame, samples, residual, masks)

hint = samples, residual
old, old_masks = ut3.MANIFOLD.base_point(ux, masks)
frame, frame_masks, movements = ut3.aligned_augmented_frame(old.frame, old_masks, n, r, hint, hint_values, widths)
print(frame.nD, frame.rL, ut3.frame_is_orthogonal(frame, frame_masks))

def captured(frame, masks):  # the size of the gradient on the tangent space
    return ut3.MANIFOLD.norm(ut3.MANIFOLD.riesz(hint_values(frame, masks, hint), masks), masks)

print(captured(frame, frame_masks) > 1.5 * captured(p.frame, p_masks))

q = ut3.base_point_at_augmented_frame(old, frame, old_masks, frame_masks)  # the old point there
z, z_masks = ut3.base_point_to_ut3(q, frame_masks)
print(ut3.allclose(z, ux, z_masks, masks))
