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

def exchange(c, axis, r):  # r: the size of the first block
    first, second = np.split(c, [r], axis=axis)
    return np.concatenate([second, first], axis=axis)

r = frame.left_ranks  # the first block of each bond, legs included
other = t3t.TuckerTensorTrain(z.tucker_cores, tuple(exchange(exchange(G, 0, r[k]), 2, r[k + 1]) for k, G in enumerate(z.tt_cores)))
G = other.tt_cores[1]
i, j = frame.right_ranks[1], frame.right_ranks[2]
print(np.any(G[i:, :, :j]), np.any(G[:i, :, j:]))      # now the zeros are at the upper right
left, right = u.to_t3_boundaries(a, b)
print(np.allclose(other.to_dense(exchange(left, 0, r[0]), exchange(right, 0, r[-1])), u.to_dense(a, b)))
