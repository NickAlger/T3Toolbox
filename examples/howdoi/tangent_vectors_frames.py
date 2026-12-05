"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Frames and tangent spaces ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results

frame = t3t.MANIFOLD.frame(x)  # the tangent space at x
print(frame)
print(frame.is_orthogonal(), np.allclose(frame.to_t3().to_dense(), X))

print(t3t.T3Frame.from_t3(x).corewise_equal(frame))

frame_r = t3t.T3Frame.random_orthogonal((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
print(frame_r.is_orthogonal(), frame_r.down_ranks, frame_r.left_ranks)

frame_2, variations = t3t.t3_orthogonal_representations(x)
print(frame_2.corewise_equal(frame))
print(np.allclose(t3t.T3Tangent(frame_2, variations).to_dense(), 6 * X))

# --- Count the dimensions ---

u = t3t.MANIFOLD.randn(frame)
print(u.tangent_space_dimension, t3m.manifold_dim(x.structure))
print(u.to_vector().size)  # number of variation coordinates

big = t3t.T3Frame.random_orthogonal((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))
print(big.down_ranks, big.up_ranks, big.is_orthogonal(), big.has_minimal_ranks)
print(t3m.manifold_dim(((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))), t3m.manifold_dim(((6, 6, 6), (2, 4, 2), (1, 2, 2, 1))))
