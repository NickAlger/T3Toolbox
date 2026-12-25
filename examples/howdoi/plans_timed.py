"""How do I control the memory and speed of a fit?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/plans.html
(source: docs/howdoi/plans.md). GENERATED from that page; edit the page, not this file.
"""

# --- The last speed for a long fit ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.fitting import ApplyBatch, measured_plan
from t3toolbox.optimizers import newton_cg

np.random.seed(0)
A = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))  # the tensor to recover
ww = [np.random.randn(1000, N) for N in A.shape]
batch = ApplyBatch((), ww, A.apply(ww))
x0 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

plan, B, table = measured_plan(t3t.MANIFOLD, batch, x0, memory=1e9, pairs=False)
for row in table:
    print(row['setting'], row['value'], row['seconds'] > 0)

chunks = batch if B is None else batch.chunked(B)
x, stats = newton_cg(t3t.MANIFOLD, chunks, x0, plan=plan, max_newton=2)
