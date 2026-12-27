"""How do I close the boundary legs of a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/closing_tangents.html
(source: docs/howdoi/closing_tangents.md). GENERATED from that page; edit the page, not this file.
"""

# --- Use code from elsewhere ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
a, b = np.random.randn(2), np.random.randn(3)
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)
z = u.to_t3()
G = z.tt_cores[1]                                      # an interior core: (left bond, Tucker leg, right bond)
i, j = frame.left_ranks[1], frame.left_ranks[2]        # where the second block begins, on its two bonds
print(np.any(G[i:, :, :j]), np.any(G[:i, :, j:]))      # lower left, upper right

def exchange_blocks(tt_cores, sizes):  # sizes: that of the first block, for each interior bond
    tt_cores = list(tt_cores)
    for k, r in enumerate(sizes):
        tt_cores[k] = np.concatenate([tt_cores[k][:, :, r:], tt_cores[k][:, :, :r]], axis=2)
        tt_cores[k + 1] = np.concatenate([tt_cores[k + 1][r:], tt_cores[k + 1][:r]], axis=0)
    return tuple(tt_cores)

other = t3t.TuckerTensorTrain(z.tucker_cores, exchange_blocks(z.tt_cores, frame.left_ranks[1:-1]))
G = other.tt_cores[1]
i, j = frame.right_ranks[1], frame.right_ranks[2]
print(np.any(G[i:, :, :j]), np.any(G[:i, :, j:]))      # now the zeros are at the upper right
print(np.allclose(other.to_dense(a, b), u.to_dense(a, b)))
