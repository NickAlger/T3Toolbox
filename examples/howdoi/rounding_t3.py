"""How do I round a Tucker tensor train with t3svd?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/rounding.html
(source: docs/howdoi/rounding.md). GENERATED from that page; edit the page, not this file.
"""

# --- Round losslessly ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
z = x + y
Z = z.to_dense()  # dense copy, used only to check the results

print(z.ranks, z.has_minimal_ranks())
print(z.minimal_ranks())

z_exact, ss_tucker, ss_tt = z.t3svd()
print(z_exact.ranks, z_exact.has_minimal_ranks())
print(np.allclose(z_exact.to_dense(), Z))

print(z.squash_tails().ranks)

# --- Rank that is redundant only numerically ---

d = (x + x).squash_tails()
print(d.has_minimal_ranks(), d.has_numerically_minimal_ranks())

d_exact, ss_tucker, ss_tt = d.t3svd()
print(d_exact.tucker_ranks, [int(np.sum(s > 1e-10 * d.norm())) for s in ss_tucker])

d_round, _, _ = d.t3svd(rtol=1e-10)
print(d_round.ranks, np.allclose(d_round.to_dense(), 2 * x.to_dense()))

# --- Cap the ranks ---

_, ss_tucker, ss_tt = z.t3svd()  # lossless: the full spectra
print([len(s) for s in ss_tucker], [len(s) for s in ss_tt])

z_capped, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(z_capped.ranks)

tails = [np.linalg.norm(s[n:]) for s, n in zip(ss_tucker, z_capped.tucker_ranks)]
tails += [np.linalg.norm(s[r:]) for s, r in zip(ss_tt, z_capped.tt_ranks)]
error = np.linalg.norm(z_capped.to_dense() - Z)
print(max(tails) <= error <= np.linalg.norm(tails))
print(f'relative error {error / np.linalg.norm(Z):.2f}')

# --- Minimal ranks after a cap ---

print(z_capped.has_minimal_ranks(), z_capped.minimal_ranks())

z_min = z_capped.rank_adjustment_sweep('right_to_left')
print(z_min.ranks, z_min.has_minimal_ranks())
print(np.allclose(z_min.to_dense(), z_capped.to_dense()))
