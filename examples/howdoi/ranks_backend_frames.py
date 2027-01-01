"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged frame data ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import fv_conversions, fv_operations, augmented_frames, ranks, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
hint = (y - x).data
x = x.data
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame, old_centers = fv_conversions.t3_orthogonal_representations(x)
target = ranks.compute_orthogonal_representation_ranks((10, 11, 12), n, r)  # of a frame: down, up, left, right
F, _, _ = augmented_frames.fv_augment_frame(old_frame, *target)
print([D.shape for D in F[0]], fv_operations.fv_frame_orthogonality_residual(F) < 1e-12)
centers = augmented_frames.fv_augmented_centers(old_centers, F)
print(np.allclose(t3_to_dense(fv_operations.fv_point_cores(F, centers)), t3_to_dense(x)))  # the base point is x

def hint_values(frame, hint):
    return tv_operations.tv_t3_to_cotangent(frame, hint), (None, None)

Fa, _, _, movements = augmented_frames.fv_aligned_augmented_frame(old_frame, *target, hint, hint_values)
print([D.shape for D in Fa[0]], fv_operations.fv_frame_orthogonality_residual(Fa) < 1e-12)

empty = augmented_frames.fv_empty_frame((10, 11, 12))  # the frame of the zero tensor
Fz, _, _ = augmented_frames.fv_augment_frame(empty, *target)
print([D.shape for D in Fz[0]])
