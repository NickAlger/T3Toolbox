"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores and frames ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import (sharing, ufv_conversions, ufv_masking, ufv_operations, ut3_operations, ut3_svd,
                                       utv_operations)
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
labels = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1))
ux = t3_to_ut3(x.share(labels, max_tucker_ranks=3).data)
groups = sharing.validate_sharing(labels, ux[2])
print(sharing.ut3_tucker_factors_shared(ux[:2], ux[2], ux[3], labels))
*untied, shape, masks = t3_to_ut3(x.data)
print(sharing.ut3_tucker_factors_shared(tuple(untied), shape, masks, labels))
tied = sharing.ut3_tie_tucker_factors(tuple(untied), shape, masks, labels)
print(sharing.ut3_tucker_factors_shared(tied, shape, masks, labels))

uy, uy_masks, ss_tucker, ss_tt = ut3_svd.ut3svd(ux[:2], ux[2], ux[3], sharing=labels, max_tucker_ranks=2)
print(uy_masks[0].sum(axis=-1), np.array_equal(ss_tucker[0], ss_tucker[1]))
uz, uz_masks = ut3_svd.ut3_rank_adjustment_sweep(ux[:2], ux[2], ux[3], 'right_to_left', sharing=labels)
uz = (*uz, ux[2], uz_masks)

def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

print(uz[3][0].sum(axis=-1), np.allclose(dense(uz), dense(ux)))

frame, centers = ufv_conversions.ut3_orthogonal_representations(ux)  # the frame and the point's centers (Vc, Hc)
masks = ufv_masking.ufv_coordinate_masks(frame[5])                   # what the coordinates are read through
sd = sharing.ufv_shared_frame_data(frame[:4], centers, frame[4], frame[5], groups)
g = tuple(np.random.randn(*shape) for shape in ufv_operations.ufv_coordinate_shapes(frame[:4]))  # untied, not gauged
u = utv_operations.utv_orthogonal_gauge_projection(frame[:4], g, frame[4], frame[5], shared_data=sd)
print(sharing.ufv_tied_coordinates_residual(u, frame[4], masks, sd) < 1e-12)

ux_new, new_masks = utv_operations.utv_retract(frame[:4], centers, (0.1 * u[0], 0.1 * u[1]), frame[4], frame[5], shared_data=sd)
print(sharing.ut3_tucker_factors_shared(ux_new, frame[4], new_masks, labels))

gc = (np.random.randn(*ux[0].shape), np.random.randn(*ux[1].shape))
c = sharing.ufv_share_tucker_coordinates_corewise(gc, ux[2], ufv_masking.ufv_corewise_coordinate_masks(ux[3]), groups)
print(np.allclose(c[0][0], c[0][1]))

ux_c = (*ut3_operations.ut3_corewise_add(ux[:2], c), *ux[2:])  # the shape and the masks of ux
print(sharing.ut3_tucker_factors_shared(ux_c[:2], ux_c[2], ux_c[3], labels))
