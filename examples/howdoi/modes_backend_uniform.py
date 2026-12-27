"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
from t3toolbox.backend.algebra import t3_operations, ut3_constructors, ut3_conversions, ut3_masking, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x_shape, y_shape = (10, 11, 12), (9, 12)
x, x_masks = ut3_constructors.ut3_corewise_randn(x_shape, (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
y, y_masks = ut3_constructors.ut3_corewise_randn(y_shape, (5, 2), (1, 3, 1), stack_shape=(4,))
def dense(cores, shape, masks):  # the tensor of a uniform T3
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

X, Y = dense(x, x_shape, x_masks), dense(y, y_shape, y_masks)  # shape (4, 10, 11, 12) and (4, 9, 12)

s, s_shape, s_masks = ut3_operations.ut3_segment(x, 1, 3), x_shape[1:3], ut3_masking.ut3_segment_masks(x_masks, 1, 3)
print(s[0].shape, s[1].shape, s_shape)
print(s_masks[1].sum(axis=-1)[:, 0])  # the TT ranks of stack element 0: the open bonds are kept

x_reversed, reversed_masks = ut3_operations.ut3_reverse(x), ut3_masking.ut3_reverse_masks(x_masks)
print(np.allclose(dense(x_reversed, x_shape[::-1], reversed_masks), X.transpose(0, 3, 2, 1)))

squashed = ut3_operations.ut3_squash_tails(ut3_apply_masks(s, s_shape, s_masks))  # masked first: it sums over the legs
squashed_masks = ut3_masking.ut3_squash_tails_masks(s_masks)
print(squashed_masks[1].sum(axis=-1)[:, 0], np.allclose(dense(squashed, s_shape, squashed_masks), dense(s, s_shape, s_masks)))

z, z_masks = ut3_operations.ut3_concatenate([x, y]), ut3_masking.ut3_concatenate_masks([x_masks, y_masks])
z_shape = x_shape + y_shape
print(z_shape, np.allclose(dense(z, z_shape, z_masks), np.einsum('sijk,slm->sijklm', X, Y)))
