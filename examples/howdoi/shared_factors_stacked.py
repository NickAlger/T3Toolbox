"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
sharing = (0, 0, 1)
xs = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1), stack_shape=(4,))

ys = xs.share(sharing, max_tucker_ranks=3)
print(ys.stack_shape, ys.ranks)
print(ys.has_shared_tucker_factors(sharing))

try:
    xs.share(sharing, rtol=1e-3)
except ValueError:
    print('rtol on a stack raises ValueError')
