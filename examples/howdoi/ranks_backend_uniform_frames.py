"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform frame data ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ufv_conversions, ufv_masking, ufv_operations, uniform_augmented_frames, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
ux, shape, ux_masks = t3_to_ut3(x.data)
z, _, z_masks = t3_to_ut3((y - x).data)
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame, old_masks, _ = ufv_conversions.ut3_orthogonal_representations(ux, shape, ux_masks)
F, F_masks, split = uniform_augmented_frames.ufv_augmented_frame(old_frame, shape, old_masks, n, r)
print(F[0].shape, split, ufv_operations.ufv_frame_orthogonality_residual(F, shape, F_masks) < 1e-12)

def project(frame, hint, shape, frame_masks):  # the hint, projected onto the tangent space at a frame
    z, z_masks = hint
    return utv_operations.utv_project_ut3_onto_tangent_space(frame, z, shape, frame_masks, z_masks)

hint = z, z_masks
widths = ufv_masking.ufv_frame_widths(12, max(n), max(r))  # widths of the grown point's frame
Fa, Fa_masks, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(
    old_frame, shape, old_masks, n, r, hint, project, widths)
print(Fa[0].shape, widths, ufv_operations.ufv_frame_orthogonality_residual(Fa, shape, Fa_masks) < 1e-12)

v = project(F, hint, shape, F_masks)
F1, F1_masks, movement = uniform_augmented_frames.utv_align_augmented_frame(F, v, shape, F_masks, split)
print(float(movement) > 0.1)

empty, empty_masks = uniform_augmented_frames.ufv_empty_frame(shape)  # the frame of the zero tensor
Fz, _, split_z = uniform_augmented_frames.ufv_augmented_frame(empty, shape, empty_masks, n, r,
                                                              tucker_block=6, tt_block=4)  # no old block to copy
print(Fz[0].shape, split_z)
