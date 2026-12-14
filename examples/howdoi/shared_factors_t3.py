"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
sharing = (0, 0, 1)  # modes 0 and 1 share a factor; mode 2 has its own
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results

# --- Enter the shared format ---

xs = x.share(sharing, max_tucker_ranks=3)
print(xs.ranks)
print(xs.tucker_cores[0] is xs.tucker_cores[1])
print(bool(x.has_shared_tucker_factors(sharing)), bool(xs.has_shared_tucker_factors(sharing)))
print(f'relative error {np.linalg.norm(xs.to_dense() - X) / np.linalg.norm(X):.2f}')

xl = x.share(sharing)
print(xl.ranks, xl.allclose(x))

Z = xs.to_dense()
print(np.allclose(Z, Z.transpose(1, 0, 2)))

y = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 4, 2), (1, 2, 2, 1))
try:
    y.has_shared_tucker_factors(sharing)
except ValueError:
    print('unequal Tucker ranks in a group raise ValueError')

# --- Round and read the group spectrum ---

y, _, _ = xs.t3svd(sharing=sharing, max_tucker_ranks=2)
print(y.ranks, y.tucker_cores[0] is y.tucker_cores[1])

untied, _, _ = xs.t3svd()
print(untied.ranks)

_, ss_tucker, ss_tt = xs.t3svd(sharing=sharing)  # lossless: the full spectra
print(np.array_equal(ss_tucker[0], ss_tucker[1]))

Xs = xs.to_dense()
side_by_side = np.concatenate([Xs.reshape(10, -1), Xs.transpose(1, 0, 2).reshape(10, -1)], axis=1)
print(np.allclose(ss_tucker[0], np.linalg.svd(side_by_side, compute_uv=False)[:3]))
print(np.isclose(np.sum(ss_tucker[0] ** 2), 2 * np.sum(Xs ** 2)))

try:
    x.t3svd(sharing=sharing)
except ValueError:
    print('untied factors: t3svd(sharing=...) raises ValueError')

# --- Ranks with shared factors ---

print(xs.minimal_ranks(), xs.has_minimal_ranks())  # per-mode limits: not what you want here
print(t3t.TuckerTensorTrain.get_minimal_ranks(xs.shape, *xs.ranks, sharing=sharing))

a = xs.rank_adjustment_sweep('right_to_left')
b = xs.rank_adjustment_sweep('right_to_left', sharing=sharing)
print(a.ranks, a.allclose(xs))
print(b.ranks, b.allclose(xs), b.tucker_cores[0] is b.tucker_cores[1])

n, r = xs.continuation_ranks(sharing=sharing)
print(n, r)

x0 = xs.resize(xs.shape, n, r, sharing=sharing)
print(x0.allclose(xs), x0.tucker_cores[0] is x0.tucker_cores[1])

z = xs.resize(xs.shape, n, r)  # no sharing=
print(z.tucker_cores[0] is z.tucker_cores[1], bool(z.has_shared_tucker_factors(sharing)))
