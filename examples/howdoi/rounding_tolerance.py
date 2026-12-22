"""How do I round a Tucker tensor train with t3svd?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/rounding.html
(source: docs/howdoi/rounding.md). GENERATED from that page; edit the page, not this file.
"""

# --- Choose ranks from the singular values ---

import numpy as np
import t3toolbox as t3t

i, j, k = np.ogrid[1:11, 1:12, 1:13]
T = 1.0 / (i + j + k)  # shape (10, 11, 12)

x, ss_tucker, ss_tt = t3t.TuckerTensorTrain.t3svd_dense(T)
print(x.ranks, np.allclose(x.to_dense(), T))
print(len(ss_tt), np.allclose(ss_tt[0], np.linalg.norm(T)))  # boundary bonds: the norm
for s in ss_tucker:
    print(' '.join(f'{v:.0e}' for v in s[:6] / np.linalg.norm(T)))

nrm = np.linalg.norm(T)
for rtol in [1e-2, 1e-4, 1e-6]:
    x_round, _, _ = x.t3svd(rtol=rtol)
    error = np.linalg.norm(x_round.to_dense() - T) / nrm
    print(rtol, x_round.ranks, error <= np.sqrt(2 * 3 - 1) * rtol, error <= rtol)

x_abs, _, _ = x.t3svd(atol=1e-4 * nrm)  # an absolute tolerance; here the same cut as rtol=1e-4
print(x_abs.ranks)
