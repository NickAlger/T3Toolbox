"""How do I control the memory and speed of a fit?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/plans.html
(source: docs/howdoi/plans.md). GENERATED from that page; edit the page, not this file.
"""

# --- Hold more for an exact Hessian ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.fitting import Plan, ProbeBatch, local_model, recomputed_names
from t3toolbox.optimizers import newton_cg

np.random.seed(0)
A = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))  # the tensor to recover
ww = [np.random.randn(400, N) for N in A.shape]
batch = ProbeBatch((), ww, A.probe(ww))
x0 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

more = recomputed_names(local_model(t3t.MANIFOLD, batch, x0, hessian='exact'))
print(more)
print(8 * batch.n_measurements * sum(more.values()), 'bytes in float64')

plan = Plan(hold=Plan().hold + tuple(more))
print(recomputed_names(local_model(t3t.MANIFOLD, batch, x0, hessian='exact', plan=plan)))

x, stats = newton_cg(t3t.MANIFOLD, batch, x0, hessian='exact', plan=plan, max_newton=3)
