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
ux, shape, masks = t3_to_ut3(x.share(labels, max_tucker_ranks=3).data)
groups = sharing.validate_sharing(labels, shape)
print(sharing.ut3_tucker_factors_shared(ux, shape, masks, labels))
untied, _, untied_masks = t3_to_ut3(x.data)
print(sharing.ut3_tucker_factors_shared(untied, shape, untied_masks, labels))
tied = sharing.ut3_tie_tucker_factors(untied, shape, untied_masks, labels)
print(sharing.ut3_tucker_factors_shared(tied, shape, untied_masks, labels))

uy, uy_masks, ss_tucker, ss_tt = ut3_svd.ut3svd(ux, shape, masks, sharing=labels, max_tucker_ranks=2)
print(uy_masks[0].sum(axis=-1), np.array_equal(ss_tucker[0], ss_tucker[1]))
uz, uz_masks = ut3_svd.ut3_rank_adjustment_sweep(ux, shape, masks, 'right_to_left', sharing=labels)

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

print(uz_masks[0].sum(axis=-1), np.allclose(dense(uz, uz_masks), dense(ux, masks)))

frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(ux, shape, masks)  # centers: (Vc, Hc)
coordinate_masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
sd = sharing.ufv_shared_frame_data(frame, centers, shape, frame_masks, groups)
g = tuple(np.random.randn(*s) for s in ufv_operations.ufv_coordinate_shapes(frame))  # untied, not gauged
u = utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks, shared_data=sd)
print(sharing.ufv_tied_coordinates_residual(u, shape, coordinate_masks, sd) < 1e-12)

ux_new, new_masks = utv_operations.utv_retract(frame, centers, (0.1 * u[0], 0.1 * u[1]), shape, frame_masks, shared_data=sd)
print(sharing.ut3_tucker_factors_shared(ux_new, shape, new_masks, labels))

gc = (np.random.randn(*ux[0].shape), np.random.randn(*ux[1].shape))
c = sharing.ufv_share_tucker_coordinates_corewise(gc, shape, ufv_masking.ufv_corewise_coordinate_masks(masks), groups)
print(np.allclose(c[0][0], c[0][1]))

ux_c = ut3_operations.ut3_corewise_add(ux, c)  # at the masks of ux
print(sharing.ut3_tucker_factors_shared(ux_c, shape, masks, labels))
