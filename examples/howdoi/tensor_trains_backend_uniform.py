"""How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tensor_trains.html
(source: docs/howdoi/tensor_trains.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform supercores ---

import numpy as np
from t3toolbox.backend.algebra import t3_conversions, t3_operations, ut3_conversions, ut3_linalg, ut3_operations

np.random.seed(0)
wide = [np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 4)]
T = np.einsum('aib,bjc,ckd->ijk', *wide)

x = ut3_conversions.t3_to_ut3(t3_conversions.t3_from_tensor_train(wide))
print(x[3][1].sum(-1), np.allclose(ut3_conversions.ut3_to_dense(x), T))  # TT ranks from the masks

tt_again = t3_conversions.t3_to_tensor_train(ut3_conversions.ut3_to_t3(x))
print([G.shape for G in tt_again])

y = ut3_linalg.ut3_direct_sum(x, x)
print(y[3][1].sum(-1))
y = ut3_operations.ut3_squash_tails(y)
print(y[3][1].sum(-1), np.allclose(ut3_conversions.ut3_to_dense(y), 2 * T))

xs = ut3_conversions.t3_to_ut3(t3_conversions.t3_from_tensor_train([np.random.randn(2, *G.shape) for G in wide]))
tts = t3_conversions.t3_to_tensor_train(t3_operations.t3_stack(ut3_conversions.ut3_to_t3(xs)))
print([G.shape for G in tts])
print(np.allclose(np.einsum('...aib,...bjc,...ckd->...ijk', *tts), ut3_conversions.ut3_to_dense(xs)))
