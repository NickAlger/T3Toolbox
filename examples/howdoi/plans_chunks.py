"""How do I control the memory and speed of a fit?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/plans.html
(source: docs/howdoi/plans.md). GENERATED from that page; edit the page, not this file.
"""

# --- More samples than fit at once ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.fitting import ApplyBatch, EntriesBatch, Plan, local_model
from t3toolbox.optimizers import newton_cg

np.random.seed(0)
A = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))  # the tensor to recover
ww = [np.random.randn(1000, N) for N in A.shape]
batch = ApplyBatch((), ww, A.apply(ww))                                 # 1000 samples
x0 = t3t.TuckerTensorTrain.zeros((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

chunks = batch.chunked(300)
print(batch.sample[0].shape, '->', chunks.sample[0].shape)              # 4 chunks of 300

x, stats = newton_cg(t3t.MANIFOLD, chunks, x0, plan=Plan(chunk_ndim=1))
print(np.allclose(x.to_dense(), A.to_dense()))

# --- The padding ---

print(batch.n_measurements, chunks.n_measurements)
r = local_model(t3t.MANIFOLD, chunks, x0).residual
print(r.shape, r.reshape(-1)[:1000].shape)                              # your samples come first

# --- Entries need a size that divides their number ---

index = tuple(np.random.randint(0, N, 1000) for N in A.shape)
entries = EntriesBatch(index, A.entries(index))
try:
    entries.chunked(300)
except ValueError:
    print('300 does not divide 1000')
print(entries.chunked(250).sample[0].shape)
print(entries.take(np.arange(900)).chunked(300).sample[0].shape)

# --- Uniform batches ---

import t3toolbox.uniform as ut3

(ux, masks), stats = newton_cg(ut3.MANIFOLD, batch.pack().chunked(300), ut3.from_t3(x0), plan=Plan(chunk_ndim=1))
print(np.allclose(ut3.to_dense(ux, masks), A.to_dense()))
