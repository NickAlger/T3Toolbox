"""How do I control the memory and speed of a fit?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/plans.html
(source: docs/howdoi/plans.md). GENERATED from that page; edit the page, not this file.
"""

# --- A plan for the memory you have ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.fitting import ApplyBatch, plan_within
from t3toolbox.optimizers import newton_cg

np.random.seed(0)
A = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))  # the tensor to recover
ww = [np.random.randn(20000, N) for N in A.shape]
batch = ApplyBatch((), ww, A.apply(ww))
x0 = t3t.TuckerTensorTrain.zeros((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

plan, B, account = plan_within(t3t.MANIFOLD, batch, x0, memory=12e6)    # 12 MB
print(plan.chunk_ndim, B is not None)
print(account['batch'] + account['held'] + account['working'] == account['total'] <= 12e6)

chunks = batch if B is None else batch.chunked(B)                       # None: the whole batch fits at once
x, stats = newton_cg(t3t.MANIFOLD, chunks, x0, plan=plan)
print(np.allclose(x.to_dense(), A.to_dense()))

try:
    plan_within(t3t.MANIFOLD, batch, x0, memory=1e6)
except ValueError as e:
    print(str(e).split('.')[0])
