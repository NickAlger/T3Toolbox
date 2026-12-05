"""How do I orthogonalize a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/orthogonalize.html
(source: docs/howdoi/orthogonalize.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))

ys = xs.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
print(ys.stack_shape, ys.is_left_orthogonal(), np.allclose(ys.to_dense(), xs.to_dense()))

ys = xs.orthogonalize_relative_to_tt_core(1)
G = ys.tt_cores[1]  # shape (4, 3, 5, 2): the stack axis leads
print(np.allclose(np.linalg.norm(G.reshape(4, -1), axis=1), xs.norm()))

try:
    xs.down_svd_tucker_core(1, rtol=0.1)
except ValueError:
    print('rtol on a stack raises ValueError')
print(xs.down_svd_tucker_core(1, max_rank=3)[0].tucker_ranks)
