"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged frame data ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import fv_conversions, fv_operations, augmented_frames, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
hint = (y - x).data
x = x.data
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame, old_centers = fv_conversions.t3_orthogonal_representations(x)
F = augmented_frames.fv_augmented_frame(old_frame, n, r)
print([D.shape for D in F[0]], fv_operations.fv_frame_orthogonality_residual(F) < 1e-12)
centers = augmented_frames.fv_augmented_centers(old_centers, F)
print(np.allclose(t3_to_dense(fv_operations.fv_point_cores(F, centers)), t3_to_dense(x)))  # the base point is x

project = tv_operations.tv_project_t3_onto_tangent_space
Fa, movements = augmented_frames.fv_aligned_augmented_frame(old_frame, n, r, hint, project)
print([D.shape for D in Fa[0]], fv_operations.fv_frame_orthogonality_residual(Fa) < 1e-12)

F1, movement = augmented_frames.tv_align_augmented_frame(F, project(F, hint), (3, 5, 2), (1, 3, 2, 1))  # old frame's ranks
print(float(movement) > 0.1)

empty = augmented_frames.fv_empty_frame((10, 11, 12))  # the frame of the zero tensor
Fz = augmented_frames.fv_augmented_frame(empty, n, r)
print([D.shape for D in Fz[0]])
