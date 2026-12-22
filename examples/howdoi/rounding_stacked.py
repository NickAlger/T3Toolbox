"""How do I round a Tucker tensor train with t3svd?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/rounding.html
(source: docs/howdoi/rounding.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
ys = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1), stack_shape=(4,))
zs = xs + ys

rs, ss_tucker, ss_tt = zs.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(rs.stack_shape, rs.ranks)
print([s.shape for s in ss_tucker])
each = [z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)[0] for z in zs.unstack()]
print(all(np.allclose(e.to_dense(), r) for e, r in zip(each, rs.to_dense())))

try:
    zs.t3svd(rtol=1e-3)
except ValueError:
    print('rtol on a stack raises ValueError')
print([z.t3svd(rtol=0.1)[0].tucker_ranks for z in zs.unstack()])
