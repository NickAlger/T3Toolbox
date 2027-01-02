# How do I use NumPy or JAX arrays, and jit-compile my code?

[← All "How do I ...?" pages](index.md)

Every object and every backend function works on numpy arrays or on jax arrays. An operation
follows the arrays it is given, and its result is jax if any input is jax; only the constructors
that take no array (`randn`, `zeros`, `ones`, `load`) have a `use_jax` flag. Convert with
`to_jax()` and `to_numpy()`. The classes are jax pytrees, so `jax.jit` compiles a function of T3s,
frames and tangent vectors directly. The sizes of the arrays are compiled in: new values reuse the compiled program, new
sizes compile a new one. The ranks of a ragged T3 are sizes of its cores, so new ranks compile again. On the uniform layer the sizes are the padded
ones, and the ranks are in the masks: [pass the masks as an argument](#uniform-objects-under-jit), and one program serves every set of ranks.

The tables give each operation in each layer, and each column is run as a complete program in the
section its heading links to. Ragged: `x` is an object of any class (a T3, a frame, a tangent vector).
Uniform: `x` is padded arrays, `masks` says which of their slots are real, and `ut3` is `t3toolbox.uniform`.
Backend: `x` is the raw arrays an object holds (`.data`). Every program on this page needs jax.

**Choose numpy or jax**

| To | [Ragged](#numpy-or-jax-arrays) | [Uniform](#uniform-objects-under-jit) | [Ragged backend](#backend-ragged-cores) | [Uniform backend](#backend-uniform-supercores) |
|---|---|---|---|---|
| Make jax objects from nothing | [`TuckerTensorTrain.randn(..., use_jax=True)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn), also `zeros`, `ones`, `load` | [`ut3.randn(..., use_jax=True)`](#t3toolbox.uniform.tucker_tensor_train.randn), also `zeros`, `ones`, `load`; the masks are numpy | [`t3_corewise_randn(..., use_jax=True)`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn) | [`ut3_corewise_randn(..., use_jax=True)`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn) |
| Convert to jax | [`x.to_jax()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_jax) | [`x.to_jax()`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.to_jax); the masks may stay numpy | [`tree_to_jax(x)`](#t3toolbox.backend.base.common.tree_to_jax) | [`tree_to_jax(x)`](#t3toolbox.backend.base.common.tree_to_jax), `x` the supercores |
| Convert to numpy | [`x.to_numpy()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_numpy) | [`x.to_numpy()`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.to_numpy), [`masks.to_numpy()`](#t3toolbox.uniform.masks.UT3Masks.to_numpy) | `jax.tree_util.tree_map(np.asarray, x)` | `tuple(np.asarray(a) for a in x)` |
| Ask whether it holds jax arrays | [`x.contains_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.contains_jax) | [`x.contains_jax`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.contains_jax) | [`tree_contains_jax(x)`](#t3toolbox.backend.base.common.tree_contains_jax); one array: `is_jax_ndarray(a)` | `tree_contains_jax(x)` |
| Compute in float64 with jax | `jax.config.update('jax_enable_x64', True)` ([below](#float32-and-float64)) | the same | the same | the same |

**Compile with jax.jit**

| To | [Ragged](#jit-compile-a-function) | [Uniform](#uniform-objects-under-jit) | [Ragged backend](#backend-ragged-cores) | [Uniform backend](#backend-uniform-supercores) |
|---|---|---|---|---|
| Compile a function | `jax.jit(f)`, objects as arguments | `jax.jit(f)`, the arrays and the masks as arguments | `jax.jit(f)`, `.data` tuples as arguments | `jax.jit(f)` on the supercores and the masks, closing over `shape` |
| Pass a rank cap | `jax.jit(f, static_argnames='r')` | static, or [as data](#rank-caps-as-data): an array with one cap per edge | the same | the same |
| Round under jit | [`x.t3svd(max_tt_ranks=...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd), caps only, [no tolerance](#rank-caps-and-tolerances) | [`ut3.t3svd(x, masks, max_tt_ranks=...)`](#t3toolbox.uniform.tucker_tensor_train.t3svd) | [`t3svd(x, max_tt_ranks=...)`](#t3toolbox.backend.algebra.t3_svd.t3svd) | [`ut3svd(x, shape, masks, max_tt_ranks=...)`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) |
| Wait for the result, to time it | [`tree_block_until_ready(z)`](#t3toolbox.backend.base.common.tree_block_until_ready) | the same | the same | the same |
| Batch | the stack, or [`jax.vmap` over `.data`](#vmap-and-the-stack) | the stack, or [`jax.vmap`](#vmap-and-the-stack) over the arrays and the masks | `jax.vmap`, or the stack | the stack only |

The sections: [numpy or jax arrays](#numpy-or-jax-arrays), [float32 and float64](#float32-and-float64),
[jit-compile a function](#jit-compile-a-function), [uniform objects under jit](#uniform-objects-under-jit),
[tangent vectors under jit](#tangent-vectors-under-jit), [vmap and the stack](#vmap-and-the-stack),
[GPUs](#gpus), then the backend for [ragged cores](#backend-ragged-cores) and
[uniform supercores](#backend-uniform-supercores).

## Numpy or jax arrays

Complete program: [numpy_jax_arrays.py](../../examples/howdoi/numpy_jax_arrays.py)

[`to_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_jax) converts the cores, and
[`contains_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.contains_jax) says which kind an
object holds. Operations on a jax object return jax: T3s, and jax scalars for `norm` and `inner`.

```python
import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results

xj, yj = x.to_jax(), y.to_jax()
print(x.contains_jax, xj.contains_jax)
z = xj + yj
print(z.contains_jax, isinstance(z.norm(), jax.Array), isinstance(x.norm(), jax.Array))
print(np.linalg.norm(z.to_dense() - (X + Y)) / np.linalg.norm(X + Y) < 1e-5)  # float32 accuracy
```

```text
False True
True True False
True
```

Mixing is allowed: one jax operand makes the result jax, in jax's precision (float32 by default):

```python
w = xj + y  # jax plus numpy
print(w.contains_jax, w.tucker_cores[0].dtype)
```

```text
True float32
```

[`to_numpy`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_numpy) converts back, but keeps
the dtype: a float32 object stays float32.

```python
zn = z.to_numpy()
print(zn.contains_jax, zn.tucker_cores[0].dtype)
```

```text
False float32
```

A constructor has no array to follow, so it takes `use_jax`. It draws from numpy's global random
state either way, so `np.random.seed` makes jax draws reproducible too
([more](reproducible.md#jax-arrays)):

```python
np.random.seed(0)
a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
print(a.contains_jax, np.allclose(a.to_dense(), X, atol=1e-5))  # the same draw as x
```

```text
True True
```

The same holds on every class: `to_jax`, `to_numpy` and `contains_jax` exist on
`T3Frame`, `T3BasePoint`, `T3Tangent`, `T3Cotangent` and on the classes of `t3toolbox.uniform`, and
the constructors with no array input take `use_jax`. Without jax installed, a request for jax
warns and runs on numpy; `t3toolbox.backend.base.common.jax_available` says whether jax is installed.

## Float32 and float64

Complete program: [numpy_jax_float64.py](../../examples/howdoi/numpy_jax_float64.py)

jax computes in float32 unless 64-bit mode is on, so a jax result agrees with a numpy one to a
relative error of about `1e-7` to `1e-5`, depending on the operation, not `1e-15`. [Checking: float32 and jax](checking.md#float32-and-jax)
says what precision to expect and which tolerances to use. For float64, turn on 64-bit mode at the
start of the program, before any jax array is made:

```python
import jax
jax.config.update('jax_enable_x64', True)

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()

z = x.to_jax() + y.to_jax()
print(z.tucker_cores[0].dtype)
print(np.linalg.norm(z.to_dense() - (X + Y)) / np.linalg.norm(X + Y) < 1e-13)
```

```text
float64
True
```

## Jit-compile a function

Complete program: [numpy_jax_jit.py](../../examples/howdoi/numpy_jax_jit.py)

T3s are jax pytrees: their cores are the leaves
([what the leaves of each class are](outside_tools.md#pytrees-for-jax)). Pass them to a jitted function and return them
from it. Here the list `traces` counts how often jax traces (compiles) the function, since the
Python body runs only while tracing:

```python
import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).to_jax()
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).to_jax()

traces = []

@jax.jit
def sum_and_round(x, y):
    traces.append(1)  # runs only while tracing
    z, _, _ = (x + y).t3svd(max_tucker_ranks=3, max_tt_ranks=3)
    return z

z = sum_and_round(x, y)
print(type(z).__name__, z.tucker_ranks, z.tt_ranks)
z_eager, _, _ = (x + y).t3svd(max_tucker_ranks=3, max_tt_ranks=3)  # the same, without jit
print(z.allclose(z_eager))
```

```text
TuckerTensorTrain (3, 3, 3) (1, 3, 3, 1)
True
```

### What recompiles

New values with the same structure reuse the compiled program. New ranks are a new
structure and compile again:

```python
sum_and_round(2.0 * x, y)
print(len(traces))  # new values: still one compilation

x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 5, 2), (1, 2, 2, 1), use_jax=True)
sum_and_round(x2, y)
print(len(traces))  # new ranks: compiled again
```

```text
1
2
```

A jitted function returns jax arrays even when it is given numpy ones, in jax's precision. Numpy
float64 inputs reuse the float32 compilation:

```python
n = len(traces)
np.random.seed(0)
x64 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # numpy float64
y64 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
zn = sum_and_round(x64, y64)
print(zn.contains_jax, zn.tucker_cores[0].dtype, len(traces) == n)
```

```text
True float32 True
```

### Rank caps and tolerances

A rank cap fixes the sizes of a ragged result, so it must be a compile-time constant. Pass it as a static
argument; each new cap compiles once:

```python
def round_to(x, r):
    return x.t3svd(max_tt_ranks=r)[0]

round_jit = jax.jit(round_to, static_argnames='r')
print(round_jit(x, r=2).tt_ranks)

try:
    jax.jit(round_to)(x, 2)  # the cap traced, not static
except TypeError:
    print('a traced cap cannot be jitted')
```

```text
(1, 2, 2, 1)
a traced cap cannot be jitted
```

A tolerance (`rtol`, `atol`) cannot work under jit: the ranks it keeps depend on the singular
values, which jit does not know at compile time. Round to a tolerance outside jit (eager jax is
fine), and pass the ranks it chose as caps:

```python
try:
    jax.jit(lambda x: x.t3svd(rtol=1e-2)[0])(x + y)
except jax.errors.ConcretizationTypeError:
    print('t3svd with a tolerance cannot be jitted')

z_tol, _, _ = (x + y).t3svd(rtol=1e-2)  # eager
r = z_tol.tt_ranks
print(r, round_jit(x + y, r=r).tt_ranks)
```

```text
t3svd with a tolerance cannot be jitted
(1, 5, 3, 1) (1, 5, 3, 1)
```

The uniform `t3svd` has no tolerance at all. Its result keeps the padded sizes whatever the cap, so there a cap
[can be data](#rank-caps-as-data).

### Timing

jax returns before the work is done. To time a call, wait for the result with
[`tree_block_until_ready`](#t3toolbox.backend.base.common.tree_block_until_ready), which takes any
object or tuple of them and does nothing on numpy:

```python
import time
from t3toolbox.backend.base.common import tree_block_until_ready

start = time.perf_counter()
z = sum_and_round(x, y)
tree_block_until_ready(z)
elapsed = time.perf_counter() - start
```

Time the second call: the first one includes the compilation.

## Uniform objects under jit

Complete program: [numpy_jax_uniform.py](../../examples/howdoi/numpy_jax_uniform.py)

### One program for every set of ranks

The ranks of a uniform T3 are in its [masks](#t3toolbox.uniform.masks.UT3Masks), not in the sizes of its arrays. Make the masks an argument of the jitted function, like the
arrays, and they are data: the program is compiled once, and serves every set of ranks at the same padded sizes:

```python
import numpy as np
import jax
import t3toolbox.uniform as ut3

np.random.seed(0)
x, x_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
y, y_masks = ut3.randn((10, 11, 12), (2, 4, 4), (1, 2, 3, 1), use_jax=True)  # other ranks
y, y_masks = y.widened(n=5), y_masks.widened(n=5)                            # at the padded sizes of x
print((x.n, x.r), (y.n, y.r))

traces = []

@jax.jit
def round_to_2(x, masks):
    traces.append(1)  # runs only while jax compiles
    z, z_masks, _, _ = ut3.t3svd(x, masks, max_tucker_ranks=2, max_tt_ranks=2)
    return z, z_masks

for a, masks in ((x, x_masks), (y, y_masks)):
    z, z_masks = round_to_2(a, masks)
    print(z_masks.tucker_ranks, z_masks.tt_ranks, len(traces))
```

```text
(5, 3) (5, 3)
[2 2 2] [1 2 2 1] 1
[2 2 2] [1 2 2 1] 1
```

The masks that a jitted function returns are on jax. They work wherever numpy ones do.

What compiles again is a change of sizes: the shape, the padded sizes, the stack shape, or the dtype. So pad once, with room for the ranks to grow
([Ranks](ranks.md#uniform-tucker-tensor-trains)):

```python
round_to_2(x.widened(n=8, r=6), x_masks.widened(n=8, r=6))
print(len(traces))
```

```text
2
```

[`newton_cg`](#t3toolbox.optimizers.newton_cg) with `use_jit=True` and the pair `(x, masks)` for its start works this
way: the fits of a rank continuation share their programs as long as the ranks fit the padded sizes.

### What needs the values of the masks

Inside a compiled program the values of the masks are not known. What has to read them is done outside, between two calls: choosing new ranks
([`ut3.continuation_ranks`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks)), making masks with more real slots ([`masks.augmented`](#t3toolbox.uniform.masks.UT3Masks.augmented)),
converting to ragged ([`ut3.to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3)), and a dense tensor with an open boundary leg. Under jit they raise:

```python
try:
    jax.jit(ut3.to_t3)(x, x_masks)
except TypeError:
    print('to_t3 under jit raises TypeError')

z, z_masks = round_to_2(x, x_masks)                            # compiled
more = z_masks.augmented((3, 3, 2), (1, 2, 2, 1))              # between two calls: larger ranks, the same padded sizes
z2, z2_masks = round_to_2(ut3.apply_masks(z, z_masks), more)   # compiled, and not again
print(more.tucker_ranks, len(traces))
```

```text
to_t3 under jit raises TypeError
[3 3 2] 2
```

Masks that do not belong to the arrays cannot be noticed there either. They give a wrong number and no error.

### Masks as constants

Masks that the function closes over, or takes as a static argument, are constants of the program. Then each set of ranks is a program of its own. They are
compared by value, so the same ranks built again reuse it:

```python
traces_static = []

def norm(x, masks):
    traces_static.append(1)
    return ut3.norm(x, masks)

norm_jit = jax.jit(norm, static_argnames='masks')
norm_jit(x, masks=x_masks)
norm_jit(x, masks=ut3.UT3Masks(*(m.copy() for m in x_masks.data)))  # the same ranks, built again
print(len(traces_static))
norm_jit(y, masks=y_masks)                                          # other ranks
print(len(traces_static))
```

```text
1
2
```

### Rank caps as data

A cap does not change the sizes of a uniform result, so it can be an argument too: an array of integers, one cap per edge. (A single number has to be
static.)

```python
traces_caps = []

@jax.jit
def round_to(x, masks, max_tt_ranks):
    traces_caps.append(1)
    z, z_masks, _, _ = ut3.t3svd(x, masks, max_tt_ranks=max_tt_ranks)
    return z, z_masks

for caps in ([1, 1, 1, 1], [1, 2, 2, 1], [1, 3, 2, 1]):
    print(round_to(x, x_masks, np.array(caps))[1].tt_ranks, len(traces_caps))
```

```text
[1 1 1 1] 1
[1 2 2 1] 1
[1 3 2 1] 1
```

### Gradients

Differentiate with respect to the arrays. The masks are boolean, and `jax.grad` refuses them as the variable. The gradient comes back in the class of the
arrays:

```python
g = jax.grad(lambda x, masks: ut3.norm(x, masks) ** 2)(x, x_masks)
print(type(g).__name__, g.tt_supercore.shape == x.tt_supercore.shape)
```

```text
UT3Supercores True
```

It holds derivatives with respect to the cores, and is not a T3 to add to `x`
([the three transposes](../transposes.md)).

## Tangent vectors under jit

Complete program: [numpy_jax_tangent.py](../../examples/howdoi/numpy_jax_tangent.py)

A `T3Tangent` passes both its frame and its coordinates as leaves, so a jitted step compiles once
and then runs at every new frame of the same ranks. Here each step builds the frame at a new point
and retracts along a random direction:

```python
import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).to_jax()

traces = []

@jax.jit
def step(p, u):
    traces.append(1)
    return t3t.MANIFOLD.retract(p, 0.1 * u)

for _ in range(3):
    p = t3t.MANIFOLD.base_point(x)  # a new frame each step
    x = step(p, t3t.MANIFOLD.randn(p.frame))
print(len(traces), x.tucker_ranks, x.tt_ranks)
```

```text
1 (3, 5, 2) (1, 3, 2, 1)
```

On the uniform layer, pass the masks of the frame as well. Then the step compiles once for all ranks at the same padded sizes:

```python
import t3toolbox.uniform as ut3

traces = []

@jax.jit
def ustep(p, u, masks):
    traces.append(1)
    return ut3.MANIFOLD.retract(p, 0.1 * u, masks)

for ranks in (((3, 5, 2), (1, 3, 2, 1)), ((2, 4, 2), (1, 2, 2, 1))):
    ux, x_masks = ut3.randn((10, 11, 12), *ranks, use_jax=True)
    ux, x_masks = ux.widened(n=5, r=3), x_masks.widened(n=5, r=3)
    for _ in range(3):
        p, masks = ut3.MANIFOLD.base_point(ux, x_masks)
        ux, x_masks = ustep(p, ut3.MANIFOLD.randn(p.frame, masks), masks)
    print(len(traces), x_masks.tucker_ranks, x_masks.tt_ranks)
```

```text
1 [3 5 2] [1 3 2 1]
1 [2 4 2] [1 2 2 1]
```

### Safe mode is off under jit

In safe mode the manifold operations check their inputs and raise: an orthonormal frame, the same
frame ([what safe mode checks](tangent_vectors.md#what-safe-mode-checks)). Under jit the values are
not known, so the numerical checks are skipped, and an invalid input gives a wrong number instead of
an error. Here `u` and `w` are tangents at two different points, with frames of the same shapes:

```python
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).to_jax()   # another point
w = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(y).frame)
try:
    t3t.MANIFOLD.inner(u, w)
except ValueError:
    print('eager: ValueError')

wrong = jax.jit(t3t.MANIFOLD.inner)(u, w)
print('jit:', bool(np.isclose(wrong, np.sum(u.to_dense() * w.to_dense()), rtol=1e-3)))
```

```text
eager: ValueError
jit: False
```

Run the function once without jit while you develop it, or check inputs eagerly, for example with
[`is_orthogonal`](#t3toolbox.tangent_vectors.T3Frame.is_orthogonal) or
[`allclose`](#t3toolbox.tangent_vectors.T3Frame.allclose) of the two frames.
[Jax arrays and jit](safety.md#jax-arrays-and-jit) says when checks run under `grad` and `vmap`.

## vmap and the stack

Complete program: [numpy_jax_vmap.py](../../examples/howdoi/numpy_jax_vmap.py)

A stacked object (a batch held in one object, [stacking](stacking.md)) already computes over its
stack, so you seldom need `jax.vmap`. To vmap a ragged stack, map over its `.data` and build the
object inside the function. (Mapping over the object itself, `jax.vmap(f)(xs)`, fails on older jax,
such as 0.4.30.)

```python
import numpy as np
import jax
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,)).to_jax()
norms = jax.vmap(lambda d: t3t.TuckerTensorTrain(*d).norm())(xs.data)
print(norms.shape, np.allclose(norms, xs.norm()))
```

```text
(4,) True
```

A uniform stack goes the same way, over the supercores and the masks together. Their stack axes come after the mode axis, so map with `in_axes=1`:

```python
uxs, s_masks = ut3.from_t3(xs)

def norm_of_one(supercores, masks):  # one element of the stack, as raw arrays
    return ut3.norm(ut3.UT3Supercores(*supercores, uxs.shape), ut3.UT3Masks(*masks))

unorms = jax.vmap(norm_of_one, in_axes=1)(uxs.supercores, s_masks.data)
print(unorms.shape, np.allclose(unorms, ut3.norm(uxs, s_masks), rtol=1e-5))
```

```text
(4,) True
```

[Batching and stacking](../batching_and_stacking.md#7-jax-pytrees-and-vmap--how-batching-meets-autodiff)
says more.

A `T3Tangent` holds its frame as data, so a `vmap` over it would map over the frame too. To map
over several ragged tangent vectors at one frame (a tangent stack), close over the frame and map
over the `coordinates`. For a uniform tangent stack the stack axis of the coordinates is axis 1, after
the mode axis, so map with `in_axes=1`.

```python
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
frame = t3t.MANIFOLD.base_point(x).frame
us = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))  # four vectors at one frame
norms = jax.vmap(lambda vd: t3t.MANIFOLD.norm(t3t.T3Tangent(frame, vd)))(us.coordinates)
print(norms.shape, np.allclose(norms, t3t.MANIFOLD.norm(us), rtol=1e-5))

p, masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
uus = ut3.MANIFOLD.randn(p.frame, masks, (4,))
unorms = jax.vmap(lambda vd: ut3.MANIFOLD.norm(ut3.UT3TangentSupercores(p.frame, vd), masks), in_axes=1)(uus.coordinates)
print(unorms.shape, np.allclose(unorms, ut3.MANIFOLD.norm(uus, masks), rtol=1e-5))
```

```text
(4,) True
(4,) True
```

## GPUs

The library has no device logic of its own: jax arrays live where jax puts them, on a GPU when jax
is installed with GPU support. The masks of a uniform object can stay numpy arrays. Given to a jitted function as an argument, such small arrays are copied to the device at each
call; `masks.to_jax()` puts them there once.
[How do I run on a GPU?](gpu.md) covers the settings: some GPUs reduce the precision of float32 unless told not to.

## Backend: ragged cores

Complete program: [numpy_jax_backend.py](../../examples/howdoi/numpy_jax_backend.py)

The backend follows the same rule. [`tree_to_jax`](#t3toolbox.backend.base.common.tree_to_jax) converts
any nest of tuples of arrays, such as a T3's `(tucker_cores, tt_cores)` or a tangent vector's
`(frame.data, coordinates.data)`, and [`tree_contains_jax`](#t3toolbox.backend.base.common.tree_contains_jax) asks
whether one holds jax:

```python
import numpy as np
import jax
from t3toolbox.backend.base.common import tree_to_jax, tree_contains_jax
from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.t3_linalg import t3_add, t3_norm
from t3toolbox.backend.algebra.t3_svd import t3svd

np.random.seed(0)
x = t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
y = tree_to_jax(t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)))
print(tree_contains_jax(x), tree_contains_jax(y))

xn = jax.tree_util.tree_map(np.asarray, x)  # back to numpy
print(tree_contains_jax(xn), type(xn[0][0]).__name__)
```

```text
True True
False ndarray
```

The data tuples are pytrees, so backend functions jit directly. A rank cap goes in a closure or a
static argument:

```python
z = jax.jit(t3_add)(x, y)
print(np.isclose(jax.jit(t3_norm)(z), np.linalg.norm(t3_to_dense(x) + t3_to_dense(y)), rtol=1e-5))

round_jit = jax.jit(lambda z: t3svd(z, max_tt_ranks=(1, 3, 3, 1))[0])
print([G.shape for G in round_jit(z)[1]])  # the TT cores
```

```text
True
[(1, 5, 3), (3, 8, 3), (3, 3, 1)]
```

## Backend: uniform supercores

Complete program: [numpy_jax_backend_uniform.py](../../examples/howdoi/numpy_jax_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`; a frame has
four supercores and four masks. The shape is structure, and stays a tuple of Python integers. The masks can be numpy arrays beside supercores on jax, or be on
jax too.

```python
import numpy as np
import jax
from t3toolbox.backend.base.common import tree_to_jax, tree_contains_jax
from t3toolbox.backend.algebra.ut3_constructors import ut3_corewise_randn
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ufv_conversions import ut3_orthogonal_representations
from t3toolbox.backend.algebra.ut3_linalg import ut3_norm
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
shape = (10, 11, 12)
x, masks = ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
xj = tree_to_jax(x)  # the supercores; the masks stay numpy
print(tree_contains_jax(xj), type(masks[0]).__name__)

xn = tuple(np.asarray(a) for a in xj)  # back to numpy
print(tree_contains_jax(xn))
```

```text
True ndarray
False
```

To jit, close over the shape, and choose what to do with the masks. Close over them too, and they are constants: another set of ranks is another program. Pass
them, and they are data: one program serves every set of ranks at one set of padded widths.

```python
X = ut3_to_dense(ut3_apply_masks(x, shape, masks), shape)
norm_jit = jax.jit(lambda cores: ut3_norm(ut3_apply_masks(cores, shape, masks), shape))  # the masks are constants
print(np.isclose(norm_jit(xj), np.linalg.norm(X), rtol=1e-5))

traces = []

@jax.jit
def norm_of_any_ranks(cores, masks):  # the masks are data
    traces.append(1)
    return ut3_norm(ut3_apply_masks(cores, shape, masks), shape)

lower = tuple(m & (np.arange(m.shape[-1]) < 2) for m in masks)  # the first two slots of every edge: lower ranks
Y = ut3_to_dense(ut3_apply_masks(x, shape, lower), shape)
print(np.isclose(norm_of_any_ranks(xj, masks), np.linalg.norm(X), rtol=1e-5))
print(np.isclose(norm_of_any_ranks(xj, lower), np.linalg.norm(Y), rtol=1e-5))
print(len(traces))
```

```text
True
True
True
1
```

Inside a compiled program the values of traced masks are not known, so masks that do not fit each other are not noticed there; outside, they raise `ValueError`.

Passing the whole data tuple makes the shape traced as well, and the library raises with a message that says what to do:

```python
try:
    jax.jit(ut3_orthogonal_representations)(xj, shape, masks)
except TypeError as e:
    print('TypeError:', str(e).split('  [')[0])
```

```text
TypeError: ut3_orthogonal_representations: shape holds a traced value: under jax.jit a size cannot be traced; close over it as a constant, or pass it as a static argument
```

[Jitting uniform T3s](../uniform_backend_jit_recipe.md) shows a whole optimization step jitted and
compiled once.

## See also

- [How do I create a Tucker tensor train, read it back, and save it?](create.md): the constructors and `use_jax`.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md#float32-and-jax): float32 precision and tolerances.
- [How do I run on a GPU?](gpu.md): true float32, and an XLA setting for jets.
- [How do I control the memory and speed of a fit?](plans.md): compiled or operation by operation, and several GPUs.
- [How do I turn the numerical safety checks on and off?](safety.md#jax-arrays-and-jit): the checks on jax arrays and under jit.
- [How do I hand a T3 or a tangent vector to an outside tool?](outside_tools.md#pytrees-for-jax): the classes as pytrees, and optax.
- [How do I make my results reproducible?](reproducible.md#jax-arrays): random jax arrays.
- [How do I work with stacked objects?](stacking.md): batching without `vmap`.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [How do I work with tangent vectors?](tangent_vectors.md): what safe mode checks.
- [Batching and stacking](../batching_and_stacking.md#7-jax-pytrees-and-vmap--how-batching-meets-autodiff):
  the classes as pytrees, `vmap`, and `jax.grad`.
- [Jitting uniform T3s](../uniform_backend_jit_recipe.md): the backend recipe.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_jax),
[`to_numpy`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_numpy),
[`contains_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.contains_jax),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3),
[`t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd),
[`norm`](#t3toolbox.uniform.tucker_tensor_train.norm),
[`continuation_ranks`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks),
[`apply_masks`](#t3toolbox.uniform.tucker_tensor_train.apply_masks).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`widened`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.widened),
[`to_jax`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.to_jax),
[`to_numpy`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.to_numpy).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`widened`](#t3toolbox.uniform.masks.UT3Masks.widened),
[`augmented`](#t3toolbox.uniform.masks.UT3Masks.augmented),
[`to_jax`](#t3toolbox.uniform.masks.UT3Masks.to_jax),
[`to_numpy`](#t3toolbox.uniform.masks.UT3Masks.to_numpy).
[`ut3.MANIFOLD`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry):
[`base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point),
[`randn`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn),
[`retract`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.retract),
[`norm`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.norm).
[`UT3TangentSupercores`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores)

Tangent vectors:
[`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`MANIFOLD.retract`](#t3toolbox.manifold.ManifoldGeometry.retract),
[`MANIFOLD.inner`](#t3toolbox.manifold.ManifoldGeometry.inner),
[`T3Tangent.is_gauged`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged),
[`T3Frame.is_orthogonal`](#t3toolbox.tangent_vectors.T3Frame.is_orthogonal)

[`backend.base.common`](#t3toolbox.backend.base.common):
[`to_jax`](#t3toolbox.backend.base.common.to_jax),
[`tree_to_jax`](#t3toolbox.backend.base.common.tree_to_jax),
[`tree_contains_jax`](#t3toolbox.backend.base.common.tree_contains_jax),
[`tree_block_until_ready`](#t3toolbox.backend.base.common.tree_block_until_ready).
Ragged backend:
[`t3_corewise_randn`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn),
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense),
[`t3_add`](#t3toolbox.backend.algebra.t3_linalg.t3_add),
[`t3_norm`](#t3toolbox.backend.algebra.t3_linalg.t3_norm),
[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd).
Uniform backend:
[`ut3_corewise_randn`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense),
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_norm`](#t3toolbox.backend.algebra.ut3_linalg.ut3_norm),
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations),
[`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd).
