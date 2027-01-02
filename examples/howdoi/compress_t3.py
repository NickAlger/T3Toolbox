"""How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/compress.html
(source: docs/howdoi/compress.md). GENERATED from that page; edit the page, not this file.
"""

# --- Compress a function sampled on a grid ---

import numpy as np
import t3toolbox as t3t

axes = [np.linspace(0, 1, N) for N in (20, 21, 22, 23)]
x0, x1, x2, x3 = np.meshgrid(*axes, indexing='ij', sparse=True)
T = 1.0 / np.sqrt(1.0 + x0**2 + x1**2 + x2**2 + x3**2)  # shape (20, 21, 22, 23)

x, ss_tucker, ss_tt = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-6)
error = np.linalg.norm(x.to_dense() - T) / np.linalg.norm(T)
print(x.ranks)
print(error <= np.sqrt(2 * 4 - 1) * 1e-6)
print(x.size, x.data_size, x.size // x.data_size)  # entries, numbers stored, ratio

# --- Smooth and rough data ---

np.random.seed(0)
kink = np.abs(x0 + x1 - x2 - x3)
noisy = T + 1e-3 * np.random.randn(*T.shape)
for name, A in [('smooth', T), ('kink', kink), ('noisy', noisy)]:
    for rtol in [1e-2, 1e-4]:
        a, _, _ = t3t.TuckerTensorTrain.t3svd_dense(A, rtol=rtol)
        print(f'{name:6} {rtol:.0e}', a.ranks, a.data_size < a.size)

# --- Choose the accuracy ---

nrm = np.linalg.norm(T)
for rtol in [1e-2, 1e-4, 1e-6, 1e-8]:
    a, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=rtol)
    error = np.linalg.norm(a.to_dense() - T) / nrm
    print(f'{rtol:.0e}', a.ranks, a.data_size, error <= rtol, error <= np.sqrt(7) * rtol)

fine, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-10)
for rtol in [1e-2, 1e-4, 1e-6]:
    a, _, _ = fine.t3svd(rtol=rtol)
    b, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=rtol)
    print(f'{rtol:.0e}', a.ranks == b.ranks)

# --- Cap the ranks instead ---

print(t3t.TuckerTensorTrain.zeros(T.shape, (3, 3, 3, 3), (1, 3, 3, 3, 1)).data_size)

c, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, max_tucker_ranks=3, max_tt_ranks=3)
error = np.linalg.norm(c.to_dense() - T) / nrm
print(c.ranks, c.data_size, f'relative error {error:.0e}')

c2, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-8, max_tt_ranks=4)
print(c2.ranks, c2.has_minimal_ranks())
c3 = c2.rank_adjustment_sweep('right_to_left')
print(c3.ranks, np.allclose(c3.to_dense(), c2.to_dense()))

# --- After compressing ---

x.save('x.npz')
print(t3t.TuckerTensorTrain.load('x.npz').corewise_equal(x))

import t3toolbox.uniform as ut3

ux, masks = ut3.from_t3(x)
print(ux)
print(np.allclose(ut3.to_dense(ux, masks), x.to_dense()), ux.tucker_supercore.size + ux.tt_supercore.size)
