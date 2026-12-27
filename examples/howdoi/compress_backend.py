"""How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/compress.html
(source: docs/howdoi/compress.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend ---

import numpy as np
from t3toolbox.backend.base import common
from t3toolbox.backend.algebra import t3_svd
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

axes = [np.linspace(0, 1, N) for N in (20, 21, 22, 23)]
x0, x1, x2, x3 = np.meshgrid(*axes, indexing='ij', sparse=True)
T = 1.0 / np.sqrt(1.0 + x0**2 + x1**2 + x2**2 + x3**2)

x, ss_tucker, ss_tt = t3_svd.dense_t3svd(T, rtol=1e-6)
tucker_cores, tt_cores = x
print([B.shape for B in tucker_cores])
print([G.shape for G in tt_cores])
print(np.linalg.norm(t3_to_dense(x) - T) <= np.sqrt(7) * 1e-6 * np.linalg.norm(T))
print(T.size, sum(a.size for a in tucker_cores + tt_cores))

x_coarse, _, _ = t3_svd.t3svd(x, rtol=1e-2)  # round further
print([B.shape[0] for B in x_coarse[0]])

common.save_core_families('x.npz', x)
print(all(np.array_equal(a, b) for a, b in zip(common.load_core_families('x.npz')[1], tt_cores)))

cores, shape, masks = t3_to_ut3(x)
print(np.allclose(ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape), t3_to_dense(x)))

# --- Other formats ---

for rtol in [1e-4, 1e-8]:
    t3_data, _, _ = t3_svd.dense_t3svd(T, rtol=rtol)
    tt_cores, _ = t3_svd.dense_ttsvd(T, rtol=rtol)
    (bases, core), _ = t3_svd.dense_tucker_svd(T, rtol=rtol)
    sizes = (sum(a.size for a in t3_data[0] + t3_data[1]),
             sum(G.size for G in tt_cores),
             sum(B.size for B in bases) + core.size)
    print(f'{rtol:.0e}', 'T3, TT, Tucker:', sizes)
