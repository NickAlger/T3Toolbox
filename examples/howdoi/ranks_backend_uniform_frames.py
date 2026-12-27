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
ux, uhint = t3_to_ut3(x.data), t3_to_ut3((y - x).data)
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame, _ = ufv_conversions.ut3_orthogonal_representations(ux)
F, split = uniform_augmented_frames.ufv_augmented_frame(old_frame, n, r)
print(F[0].shape, split, ufv_operations.ufv_frame_orthogonality_residual(F[:4], F[4], F[5]) < 1e-12)

project = lambda frame, x: utv_operations.utv_project_ut3_onto_tangent_space(frame[:4], x[:2], frame[4], frame[5], x[3])
widths = ufv_masking.ufv_frame_widths(12, max(n), max(r))  # widths of the grown point's frame
Fa, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(old_frame, n, r, uhint, project, widths)
print(Fa[0].shape, widths, ufv_operations.ufv_frame_orthogonality_residual(Fa[:4], Fa[4], Fa[5]) < 1e-12)

F1, movement = uniform_augmented_frames.utv_align_augmented_frame(F, project(F, uhint), split)
print(float(movement) > 0.1)

empty = uniform_augmented_frames.ufv_empty_frame((10, 11, 12))  # the frame of the zero tensor
Fz, split_z = uniform_augmented_frames.ufv_augmented_frame(empty, n, r, tucker_block=6, tt_block=4)  # no old block to copy
print(Fz[0].shape, split_z)
