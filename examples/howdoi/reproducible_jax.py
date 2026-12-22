"""How do I make my results reproducible?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html
(source: docs/howdoi/reproducible.md). GENERATED from that page; edit the page, not this file.
"""

# --- Jax arrays ---

import numpy as np
import jax  # use_jax=True needs jax installed
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
np.random.seed(0)
xj = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
print(xj.contains_jax)
print(all(np.array_equal(np.asarray(a), b.astype(np.float32))
          for a, b in zip(xj.tucker_cores + xj.tt_cores, x.tucker_cores + x.tt_cores)))
