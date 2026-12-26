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
x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
y = ut3_constructors.ut3_corewise_randn((9, 12), (5, 2), (1, 3, 1), stack_shape=(4,))
def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x), shape=x[2])

X, Y = dense(x), dense(y)  # shape (4, 10, 11, 12) and (4, 9, 12)

a, b = 1, 3
s = (x[0][a:b], x[1][a:b], x[2][a:b], (x[3][0][a:b], x[3][1][a:b + 1]))
print(s[0].shape, s[1].shape, s[2])
print(s[3][1].sum(axis=-1)[:, 0])  # the TT ranks of stack element 0: the open bonds are kept

shape, *masks = ut3_masking.ut3_reverse_masks((x[2], *x[3]))
x_reversed = (*ut3_operations.ut3_reverse(x[:2]), shape, tuple(masks))
print(np.allclose(dense(x_reversed), X.transpose(0, 3, 2, 1)))

shape, *masks = ut3_masking.ut3_squash_tails_masks((s[2], *s[3]))
squashed = (*ut3_operations.ut3_squash_tails(ut3_apply_masks(s)), shape, tuple(masks))  # masked first: it sums over the legs
print(squashed[3][1].sum(axis=-1)[:, 0], np.allclose(dense(squashed), dense(s)))

z = (np.concatenate([x[0], y[0]]), np.concatenate([x[1], y[1]]), x[2] + y[2],
     (np.concatenate([x[3][0], y[3][0]]), np.concatenate([x[3][1][:-1], y[3][1]])))
print(z[2], np.allclose(dense(z), np.einsum('sijk,slm->sijklm', X, Y)))
