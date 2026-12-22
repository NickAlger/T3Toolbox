"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- When sharing fits ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m

sharing = (0, 0, 1)
i, j, k = np.ogrid[0:10, 0:10, 0:12]
T = 1.0 / (1 + i + j + 0.5 * k)  # symmetric in i and j


def error(y, T):  # relative error of a T3 y against a dense T
    return np.linalg.norm(y.to_dense() - T) / np.linalg.norm(T)


x, ss_tucker, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-4)
xs = x.share(sharing, rtol=1e-4)
print(x.ranks, xs.ranks)
print(x.has_minimal_ranks(), t3t.TuckerTensorTrain.get_minimal_ranks(xs.shape, *xs.ranks, sharing=sharing) == xs.ranks)
print(t3m.manifold_dim(x.structure), t3m.manifold_dim(xs.structure, sharing=sharing))
print(np.isclose(error(xs, T), error(x, T), rtol=1e-3))  # the same accuracy

_, ss_shared, _ = xs.t3svd(sharing=sharing)
print(np.allclose(ss_shared[0], np.sqrt(2) * ss_tucker[0][:5], rtol=1e-3))

T2 = 1.0 / (1 + i + 4 * j + 0.5 * k)
x2, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T2, rtol=1e-4)
x2s = x2.share(sharing, rtol=1e-4)
print(x2.ranks, x2s.ranks)
print(t3m.manifold_dim(x2.structure), t3m.manifold_dim(x2s.structure, sharing=sharing))
print(error(x2s, T2) > error(x2, T2))
