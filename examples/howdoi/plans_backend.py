"""How do I control the memory and speed of a fit?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/plans.html
(source: docs/howdoi/plans.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend ---

import numpy as np
from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
from t3toolbox.backend.optimization.fitting import ApplyBatch, Plan, local_model, measured_plan, plan_within, recomputed_names
from t3toolbox.backend.optimization.geometry import ManifoldGeometryOps
from t3toolbox.backend.optimization.optimizers import newton_cg
from t3toolbox.backend.sampling.apply import t3_apply

np.random.seed(0)
geometry = ManifoldGeometryOps()
A, x0 = (t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
ww = [np.random.randn(1000, N) for N in (10, 11, 12)]
batch = ApplyBatch((), ww, t3_apply(A, ww))

plan, B, account = plan_within(geometry, batch, x0, memory=1e9)
print(plan == Plan(), B)                                                # everything fits
plan, B, table = measured_plan(geometry, batch, x0, memory=1e9, pairs=False)
print(table[0]['setting'], len(table))
print(recomputed_names(local_model(geometry, batch, x0, hessian='exact')))

x, stats = newton_cg(geometry, batch.chunked(300), x0, plan=Plan(chunk_ndim=1), max_newton=2)
print([core.shape for core in x[0]])
