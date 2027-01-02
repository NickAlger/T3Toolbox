"""How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/compress.html
(source: docs/howdoi/compress.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked arrays ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

axes = [np.linspace(0, 1, N) for N in (20, 21, 22, 23)]
x0, x1, x2, x3 = np.meshgrid(*axes, indexing='ij', sparse=True)
TS = np.stack([1.0 / np.sqrt(a + x0**2 + x1**2 + x2**2 + x3**2) for a in (0.1, 1.0, 10.0)])
print(TS.shape)

xs, _, _ = t3t.TuckerTensorTrain.t3svd_dense(
    TS, stack_shape=(3,), max_tucker_ranks=4, max_tt_ranks=4)
print(xs.stack_shape, xs.ranks)
diff = (xs.to_dense() - TS).reshape(3, -1)
errors = np.linalg.norm(diff, axis=1) / np.linalg.norm(TS.reshape(3, -1), axis=1)
print(errors < 1e-6)

try:
    t3t.TuckerTensorTrain.t3svd_dense(TS, stack_shape=(3,), rtol=1e-6)
except ValueError:
    print('rtol on a stack raises ValueError')

each = [t3t.TuckerTensorTrain.t3svd_dense(A, rtol=1e-6)[0] for A in TS]
print([e.tucker_ranks for e in each])

n = max(max(e.tucker_ranks) for e in each)
r = max(max(e.tt_ranks) for e in each)
arrays, masks = zip(*[ut3.from_t3(e, n=n, r=r) for e in each])
uxs, xs_masks = ut3.UT3Supercores.stack(arrays), ut3.UT3Masks.stack(masks)
print(xs_masks.tucker_ranks.tolist())  # rows: modes; columns: stack elements
print(np.allclose(ut3.to_dense(uxs, xs_masks), np.stack([e.to_dense() for e in each])))
