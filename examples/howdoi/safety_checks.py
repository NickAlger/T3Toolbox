"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- What each operation checks ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 3, 2, 1))
X = x.to_dense()
sharing = (0, 0, 1)  # modes 0 and 1 share one Tucker factor

try:
    x.t3svd(sharing=sharing)
except ValueError:
    print('safe: ValueError')
with t3t.unsafe():
    z, _, _ = x.t3svd(sharing=sharing)
print('unsafe, the tensor kept:', np.allclose(z.to_dense(), X))

x_tied = x.share(sharing)  # the same tensor, with tied factors
print(x.has_shared_tucker_factors(sharing), x_tied.has_shared_tucker_factors(sharing))
z, _, _ = x_tied.t3svd(sharing=sharing)
print(np.allclose(z.to_dense(), X))
