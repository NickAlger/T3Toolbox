"""How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/compress.html
(source: docs/howdoi/compress.md). GENERATED from that page; edit the page, not this file.
"""

# --- When the array does not fit in memory ---

import numpy as np
import t3toolbox as t3t


def f(x0, x1, x2, x3):
    return 1.0 / np.sqrt(1.0 + x0**2 + x1**2 + x2**2 + x3**2)


axes = [np.linspace(0, 1, N) for N in (20, 21, 22, 23)]
rtol = 1e-6
x = None
for rows in np.array_split(np.arange(20), 4):  # 4 slabs of mode 0
    S = f(*np.meshgrid(axes[0][rows], *axes[1:], indexing='ij', sparse=True))  # shape (5, 21, 22, 23)
    s, _, _ = t3t.TuckerTensorTrain.t3svd_dense(S, rtol=rtol)
    B0 = np.zeros((s.tucker_ranks[0], 20))
    B0[:, rows] = s.tucker_cores[0]  # zero outside the slab
    s = t3t.TuckerTensorTrain((B0,) + s.tucker_cores[1:], s.tt_cores)
    x = s if x is None else (x + s).t3svd(rtol=rtol)[0]
    print(x.ranks)

err2, nrm2 = 0.0, 0.0
for rows in np.array_split(np.arange(20), 4):
    S = f(*np.meshgrid(axes[0][rows], *axes[1:], indexing='ij', sparse=True))
    x_rows = t3t.TuckerTensorTrain((x.tucker_cores[0][:, rows],) + x.tucker_cores[1:], x.tt_cores)
    err2 += np.linalg.norm(x_rows.to_dense() - S) ** 2
    nrm2 += np.linalg.norm(S) ** 2
print(np.sqrt(err2 / nrm2) <= np.sqrt(7) * rtol)

y, _, _ = t3t.TuckerTensorTrain.t3svd_dense(f(*np.meshgrid(*axes, indexing='ij', sparse=True)), rtol=rtol)
print(y.ranks == x.ranks)
