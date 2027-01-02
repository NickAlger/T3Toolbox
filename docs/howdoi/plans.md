# How do I control the memory and speed of a fit?

[← All "How do I ...?" pages](index.md)

Give the optimizer a [`Plan`](#t3toolbox.backend.optimization.fitting.Plan): `newton_cg(..., plan=plan)`. A plan says how many samples are worked on at once, what is
kept in memory, and how the arithmetic is run. It never changes what is computed: with any plan the numbers are the same, to rounding.

Most fits need no plan until the samples do not fit in memory. Then let the library choose one for the memory you have, with `plan_within`.

| To | Use |
|---|---|
| [Fit more samples than fit in memory at once](#more-samples-than-fit-at-once) | [`batch.chunked(B)`](#t3toolbox.fitting.ApplyBatch.chunked) with [`Plan(chunk_ndim=1)`](#t3toolbox.backend.optimization.fitting.Plan) |
| [Have the chunk size chosen for a memory budget](#a-plan-for-the-memory-you-have) | [`plan_within(geometry, batch, x0, memory)`](#t3toolbox.fitting.plan_within) |
| [Get the last speed out of a long fit](#the-last-speed-for-a-long-fit) | [`measured_plan(geometry, batch, x0, memory)`](#t3toolbox.fitting.measured_plan) |
| [Speed up exact Hessian products with spare memory](#hold-more-for-an-exact-hessian) | [`recomputed_names(model)`](#t3toolbox.fitting.recomputed_names) and `Plan(hold=...)` |
| [Use several GPUs](#several-gpus) | `Plan(chunk_ndim=1, mesh=mesh)` |
| [Run without compiling each call](#run-without-compiling) | `Plan(compiled=False)` |

The same calls serve ragged and uniform fits (for a uniform one, the geometry and the start are those of `t3toolbox.uniform`), and all four optimizers take `plan=`. Raw data: [Backend](#backend). Every setting, with its default:
[the settings of a plan](../fitting_and_optimization.md#26-the-settings-of-a-plan).

## More samples than fit at once

Complete program: [plans_chunks.py](../../examples/howdoi/plans_chunks.py)

The working memory of a fit grows with the number of samples contracted at once. `batch.chunked(B)` arranges the samples in chunks of `B`, and
`Plan(chunk_ndim=1)` runs one chunk after another:

```python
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
```

```text
(1000, 10) -> (4, 300, 10)
True
```

Both parts are needed. A chunked batch without the plan is the same fit, with all its samples at once.

The batch itself stays in memory, and so does what a model holds for each sample; [`Plan(hold=())`](#hold-more-for-an-exact-hessian) holds nothing.

### The padding

300 does not divide 1000, so the last chunk was filled up with zero samples: zero vectors with zero data. They add zero to the
objective and its derivatives. You see them only in what has one value for each sample, such as the residual:

```python
print(batch.n_measurements, chunks.n_measurements)
r = local_model(t3t.MANIFOLD, chunks, x0).residual
print(r.shape, r.reshape(-1)[:1000].shape)                              # your samples come first
```

```text
1000 1200
(4, 300) (1000,)
```

### Entries need a size that divides their number

An entries index cannot be zero, so there is nothing to pad with. Choose a `B` that divides the number of samples, or leave a few out with
[`take`](#t3toolbox.fitting.EntriesBatch.take). (Probes of a tensor with one mode have the same limitation.)

```python
index = tuple(np.random.randint(0, N, 1000) for N in A.shape)
entries = EntriesBatch(index, A.entries(index))
try:
    entries.chunked(300)
except ValueError:
    print('300 does not divide 1000')
print(entries.chunked(250).sample[0].shape)
print(entries.take(np.arange(900)).chunked(300).sample[0].shape)
```

```text
300 does not divide 1000
(4, 250)
(3, 300)
```

### Uniform batches

Pack first, then chunk. The start is a pair, the padded arrays and their masks, and so is the result:

```python
import t3toolbox.uniform as ut3

(ux, masks), stats = newton_cg(ut3.MANIFOLD, batch.pack().chunked(300), ut3.from_t3(x0), plan=Plan(chunk_ndim=1))
print(np.allclose(ut3.to_dense(ux, masks), A.to_dense()))
```

```text
True
```

## A plan for the memory you have

Complete program: [plans_memory.py](../../examples/howdoi/plans_memory.py)

[`plan_within`](#t3toolbox.fitting.plan_within) takes what the fit will be given, and a budget in bytes. It returns a plan, the chunk size `B`, and an account of the
memory it predicts:

```python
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
```

```text
1 True
True
True
```

In the account, `'batch'` is the chunked batch, `'held'` what a model keeps for every sample, and `'working'` the most that one query takes besides.
`'hold_given_up'` is 1 if there was no room to keep anything. [What it leaves out](../fitting_and_optimization.md#27-the-chunk-size-and-the-hold-list-for-the-memory-you-have)
is worth reading before you give it all the memory of a machine.

- Pass the same `hessian=` and `regularizer=` as to the optimizer.
- For a fit on a GPU, pass a jax start, `x0.to_jax()`: the arrays decide what is measured.

A budget that is too small raises, with the numbers:

```python
try:
    plan_within(t3t.MANIFOLD, batch, x0, memory=1e6)
except ValueError as e:
    print(str(e).split('.')[0])
```

```text
plan_within: no plan fits in 1,000,000 bytes
```

## The last speed for a long fit

Complete program: [plans_timed.py](../../examples/howdoi/plans_timed.py)

The defaults and `plan_within` do well on many problems, and most fits do not need more. For a long fit on one problem,
[`measured_plan`](#t3toolbox.fitting.measured_plan) starts from the answer of `plan_within`, times the fit's own Hessian product under other settings, and returns the
fastest plan it found:

```python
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
```

```text
start None True
chunk 256 True
chunk 512 True
```

Each row of the table is one candidate that was timed: the setting, its value, the seconds of a product, the memory in bytes, and whether it was `'kept'`.
It tries other chunk sizes, and where they apply the way jets are multiplied, the uniform layout's sites all at once, and a longer hold list
([the full list](../fitting_and_optimization.md#27-the-chunk-size-and-the-hold-list-for-the-memory-you-have)).

**Without `pairs=False` it also searches which two operands each step contracts first, and that is slow.** On one GPU (NVIDIA A100), on medium problems:
a fit to applies took 190 seconds to search, and the pairs made its product 1.47 times faster; an exact fit to probes with derivatives was stopped
after 20 minutes, with no gain from the pairs. Without the pairs, eight larger problems took 23 to 197 seconds, and the product became 1.06 to 1.68 times
faster. So search the pairs before a fit of hours, or before many alike.

## Hold more for an exact Hessian

Complete program: [plans_hold.py](../../examples/howdoi/plans_hold.py)

A model computes some variables once, when it is built, and keeps them for every Hessian product: the names in `plan.hold`. The default list is
enough for a Gauss-Newton product. With `hessian='exact'` each product computes a few more again, although they do not change.
[`recomputed_names`](#t3toolbox.fitting.recomputed_names) names them, with the numbers each takes for a sample:

```python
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
```

```text
{'w_tilde': 33, 'xi_tilde': 7, 'mu_tilde': 5, 'nu_L': 5, 'nu_L_tilde': 5}
176000 bytes in float64
```

Add them to the list, if you have the memory:

```python
plan = Plan(hold=Plan().hold + tuple(more))
print(recomputed_names(local_model(t3t.MANIFOLD, batch, x0, hessian='exact', plan=plan)))

x, stats = newton_cg(t3t.MANIFOLD, batch, x0, hessian='exact', plan=plan, max_newton=3)
```

```text
{}
```

Give this plan to `plan_within(..., plan=plan)` to have the chunk chosen with it. If it does not fit there, nothing is held. The other way
round, `Plan(hold=())` holds nothing: less memory, and slower products.

## Several GPUs

Split the samples over the devices yourself, and name the mesh in the plan. This needs several devices, so it is not run on this page:

```text
import dataclasses
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

mesh = Mesh(np.array(jax.devices()), ('w',))                      # say, 4 GPUs
split = NamedSharding(mesh, PartitionSpec('w'))
batch = batch.chunked(1000)                                       # W = (A, 1000): A must be a multiple of 4
batch = dataclasses.replace(batch, sample=[jax.device_put(w, split) for w in batch.sample],
                            y=jax.device_put(batch.y, split))
x, stats = newton_cg(t3t.MANIFOLD, batch, x0, use_jit=True, plan=Plan(chunk_ndim=1, mesh=mesh))
```

This is an `ApplyBatch` without derivatives. For probes, derivatives and packed batches, and for the rules (every batch of the fit is split, no
minibatches), see [a fit on several devices](../fitting_and_optimization.md#28-a-fit-on-several-devices). In two fits on four A100 GPUs a Hessian
product was 3.95 and 4.18 times faster than on one.

`plan_within` and `measured_plan` plan for one device: give them one device's share of the batch and that device's memory, without the mesh, then add
it with `dataclasses.replace(plan, mesh=mesh)`.

## Run without compiling

Complete program: [plans_compiled.py](../../examples/howdoi/plans_compiled.py)

On jax arrays each query of a fit is one compiled program. The first call compiles, and a call with other shapes or ranks compiles again. On the
uniform layer new ranks at the same padded sizes do not. For single
calls on a ragged tensor with many modes, whose shapes keep changing, the compiling can take longer than it saves; in whole fits measured on a GPU it
did not, up to 64 modes. `Plan(compiled=False)` runs operation by operation:

```python
import jax
jax.config.update('jax_enable_x64', True)

import numpy as np
import t3toolbox as t3t
from t3toolbox.fitting import ApplyBatch, Plan
from t3toolbox.optimizers import newton_cg

np.random.seed(0)
A = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).to_jax()  # the tensor to recover
ww = [jax.numpy.asarray(np.random.randn(400, N)) for N in A.shape]
batch = ApplyBatch((), ww, A.apply(ww))
x0 = t3t.TuckerTensorTrain.zeros((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).to_jax()

x, stats = newton_cg(t3t.MANIFOLD, batch, x0, plan=Plan(compiled=False))
print(np.allclose(x.to_dense(), A.to_dense()))
```

```text
True
```

With `use_jit=True`, CG is still one compiled program; the rest of a step then runs operation by operation. A batch in chunks is compiled in either case.

The sampling methods take the same keyword, and `jax.disable_jit()` switches off all compiling inside its block, which helps in a debugger:

```python
z = A.apply(ww)
print(np.allclose(A.apply(ww, compiled=False), z))
with jax.disable_jit():
    print(np.allclose(A.apply(ww), z))
```

```text
True
True
```

When it pays, with measured times: [on jax a call is one compiled program](../sampling_variables.md#on-jax-a-call-is-one-compiled-program).

## Backend

Complete program: [plans_backend.py](../../examples/howdoi/plans_backend.py)

The backend has the same names, in [`backend.optimization.fitting`](#t3toolbox.backend.optimization.fitting), with a backend geometry and the raw cores:

```python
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
```

```text
True None
start 3
{'w_tilde': 1, 'nu_L_tilde': 5}
[(2, 10), (3, 11), (2, 12)]
```

## See also

- [How do I run on a GPU?](gpu.md): precision, and an XLA setting that changes which chunk is fastest for derivatives.
- [How do I use NumPy or JAX arrays, and jit-compile my code?](numpy_jax.md): what recompiles.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md#which-is-faster): which form is faster.
- [Fitting and optimization](../fitting_and_optimization.md#25-many-samples-in-little-memory): the reference for everything here.
- [Many samples: some at once, the rest in sequence](../sampling_variables.md#many-samples-some-at-once-the-rest-in-sequence): chunks without a fit.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

Fitting: [`Plan`](#t3toolbox.backend.optimization.fitting.Plan),
[`plan_within`](#t3toolbox.fitting.plan_within),
[`measured_plan`](#t3toolbox.fitting.measured_plan),
[`recomputed_names`](#t3toolbox.fitting.recomputed_names),
[`local_model`](#t3toolbox.fitting.local_model),
[`ApplyBatch`](#t3toolbox.fitting.ApplyBatch),
[`EntriesBatch`](#t3toolbox.fitting.EntriesBatch),
[`ProbeBatch`](#t3toolbox.fitting.ProbeBatch),
[`newton_cg`](#t3toolbox.optimizers.newton_cg)

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`apply`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply),
[`probe`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe),
[`entries`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries),
[`to_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_jax)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`MANIFOLD`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry),
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense)

Backend: [`plan_within`](#t3toolbox.backend.optimization.fitting.plan_within),
[`measured_plan`](#t3toolbox.backend.optimization.fitting.measured_plan),
[`recomputed_names`](#t3toolbox.backend.optimization.fitting.recomputed_names),
[`local_model`](#t3toolbox.backend.optimization.fitting.local_model),
[`ManifoldGeometryOps`](#t3toolbox.backend.optimization.geometry.ManifoldGeometryOps),
[`newton_cg`](#t3toolbox.backend.optimization.optimizers.newton_cg)
