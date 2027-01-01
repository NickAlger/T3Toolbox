"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform frame data ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, ufv_conversions, ufv_masking, ufv_operations, uniform_augmented_frames
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3
from t3toolbox.backend.sampling import utv_sampling

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
ux, shape, ux_masks = t3_to_ut3(x.data)
n, r = (4, 6, 3), (1, 4, 3, 1)
target = ranks.compute_orthogonal_representation_ranks(shape, n, r)  # of the grown point's frame: down, up, left, right
widths = ufv_masking.ufv_frame_widths(12, max(n), max(r))

old_frame, old_masks, _ = ufv_conversions.ut3_orthogonal_representations(ux, shape, ux_masks)
masks = uniform_augmented_frames.ufv_augment_masks(shape, old_masks, *target, *widths)
F, _, _ = uniform_augmented_frames.ufv_augment_frame(old_frame, shape, old_masks, masks)
print(F[0].shape, widths, ufv_operations.ufv_frame_orthogonality_residual(F, shape, masks) < 1e-12)

ww = [np.random.randn(500, N) for N in shape]
residual = x.apply(ww) - y.apply(ww)
hint = np.stack([np.pad(w, [(0, 0), (0, 12 - w.shape[-1])]) for w in ww]), residual

def hint_values(frame, hint, shape, frame_masks):  # the gradient of |residual|^2 / 2 at a frame
    return utv_sampling.utv_apply_transpose(frame, *hint), (None, None)

Fa, Fa_masks, _, _, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(
    old_frame, shape, old_masks, *target, *widths, hint, hint_values)
print(Fa[0].shape, movements.shape, ufv_operations.ufv_frame_orthogonality_residual(Fa, shape, Fa_masks) < 1e-12)

empty, empty_masks = uniform_augmented_frames.ufv_empty_frame(shape, 12)  # the frame of the zero tensor
masks_z = uniform_augmented_frames.ufv_augment_masks(shape, empty_masks, *target, *widths)
Fz, _, _ = uniform_augmented_frames.ufv_augment_frame(empty, shape, empty_masks, masks_z)
print(Fz[0].shape)
