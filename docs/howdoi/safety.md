# How do I turn the numerical safety checks on and off?

[← All "How do I ...?" pages](index.md)

Some operations are correct only when their inputs have a numerical property:
two tangent vectors at the **same frame**, an **orthogonal frame**, **gauged** variations, or
**tied** Tucker factors when they are shared. In **safe mode**, the default, these operations check
the property and raise `ValueError` if it fails. Inside `with t3t.unsafe():` they skip the check, and a bad
input gives a wrong number instead. Under `jax.jit` the checks are always skipped, and the backend
functions never check. Structural problems (shapes and ranks that do not fit) raise in every mode.

**The controls**

| To | [Write](#turn-the-checks-off-and-on) |
|---|---|
| Skip the checks in a block | [`with t3t.unsafe():`](#t3toolbox.safety.unsafe) |
| Check again inside such a block, or with other tolerances | [`with t3t.safe(rtol_numpy=..., rtol_jax=...):`](#t3toolbox.safety.safe) |
| Skip them for the rest of the script | [`t3t.safety.set_default_safety(None, None)`](#t3toolbox.safety.set_default_safety) |
| Check again, or change the tolerances, for the rest of the script | [`t3t.safety.set_default_safety(rtol_numpy, rtol_jax)`](#t3toolbox.safety.set_default_safety) |
| See the current mode | [`t3t.safety.current_safety()`](#t3toolbox.safety.current_safety): the two tolerances, or `None` when unsafe |
| Ask whether a check would run on some arrays | [`t3t.safety.checks_active(*arrays)`](#t3toolbox.safety.checks_active): safe mode and not under a jax trace |
| Get the tolerance a check on some arrays uses | [`t3t.safety.effective_rtol(*arrays)`](#t3toolbox.safety.effective_rtol) |
| Ask whether code runs under a jax trace | [`t3t.safety.is_tracing(*arrays)`](#t3toolbox.safety.is_tracing) |
| Raise `ValueError` in your own check | [`t3t.safety.require(condition, message)`](#t3toolbox.safety.require) |

**What each operation checks in safe mode.** The spelling is the same on uniform objects, with
`UNIFORM_MANIFOLD` and `UNIFORM_COREWISE` for the geometries and `UT3Frame.padded` for the padded
frame.

| Operation | [Checks](#what-each-operation-checks) |
|---|---|
| [`u + v`](#t3toolbox.manifold.T3Tangent.__add__), [`u - v`](#t3toolbox.manifold.T3Tangent.__sub__), [`u.allclose(v)`](#t3toolbox.manifold.T3Tangent.allclose), [`u.corewise_inner(v)`](#t3toolbox.manifold.T3Tangent.corewise_inner), [`u.weighted_inner(v, w)`](#t3toolbox.manifold.T3Tangent.weighted_inner), [`T3Tangent.stack_tangents`](#t3toolbox.manifold.T3Tangent.stack_tangents) | the same frame |
| [`COREWISE.inner(u, v)`](#t3toolbox.manifold.CorewiseGeometry.inner) | the same frame |
| [`MANIFOLD.inner(u, v)`](#t3toolbox.manifold.ManifoldGeometry.inner) | the same frame, an orthogonal frame, both gauged |
| [`MANIFOLD.norm(u)`](#t3toolbox.manifold.ManifoldGeometry.norm) | an orthogonal frame, gauged |
| [`MANIFOLD.project`](#t3toolbox.manifold.ManifoldGeometry.project), [`project_oblique`](#t3toolbox.manifold.ManifoldGeometry.project_oblique), [`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient), [`retract`](#t3toolbox.manifold.ManifoldGeometry.retract), [`randn`](#t3toolbox.manifold.ManifoldGeometry.randn), [`randn_like`](#t3toolbox.manifold.ManifoldGeometry.randn_like) | an orthogonal frame |
| [`MANIFOLD.transport(u, new_frame)`](#t3toolbox.manifold.ManifoldGeometry.transport) | an orthogonal `new_frame` |
| [`x.t3svd(sharing=...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd), [`x.rank_adjustment_sweep(..., sharing=...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep), [`x.resize(..., sharing=...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize) and [`x.continuation_ranks(..., sharing=...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks) (ragged only), [`T3Frame.padded(x_old, ..., sharing=...)`](#t3toolbox.frame_variations_format.T3Frame.padded) | tied Tucker factors ([Shared Tucker factors](../sharing.md)) |
| [`shared(MANIFOLD, sharing)`](#t3toolbox.shared_geometry.shared): `project`, `project_ambient`, `randn` | an orthogonal frame |
| `shared(MANIFOLD, sharing).retract(u)` | an orthogonal frame, tied frame factors, tied tangent coordinates |
| `shared(MANIFOLD, sharing).transport(u, new_frame)` | an orthogonal `new_frame` with tied factors |
| Everything else: `TuckerTensorTrain` operations, scaling a tangent vector, `to_t3`, `to_dense`, `u.corewise_norm()`, `MANIFOLD.frame`, `COREWISE.norm`, `COREWISE.randn`, `COREWISE.project`, `COREWISE.retract`, `shared(COREWISE, sharing)`, the checkers, the [`corewise`](#t3toolbox.backend.base.corewise) module, every backend function | nothing numerical |

The sections run each part: [turn the checks off and on](#turn-the-checks-off-and-on),
[what each operation checks](#what-each-operation-checks), [tolerances](#tolerances),
[jax arrays and jit](#jax-arrays-and-jit), [when to turn the checks off](#when-to-turn-the-checks-off),
[uniform objects](#uniform-objects), and the backend for [ragged](#backend-check-it-yourself) and
[uniform](#uniform-backend) data.

## Turn the checks off and on

Complete program: [safety_modes.py](../../examples/howdoi/safety_modes.py)

Two tangent vectors can be added only if they are at the same frame. Here `v` is at another point:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.frame(x))  # a tangent vector at x
v = t3t.MANIFOLD.randn(t3t.MANIFOLD.frame(y))  # a tangent vector at y
U, V = u.to_dense(), v.to_dense()

print(t3t.safety.current_safety())  # safe mode: the two tolerances
try:
    u + v
except ValueError as e:
    print('ValueError:', e)
```

```text
SafetyTolerances(rtol_numpy=1e-09, rtol_jax=1e-05)
ValueError: Tangent vectors are in different tangent spaces (their frames are not the same frame).
Linear algebra between tangent vectors requires the same frame; run inside safety.unsafe() to skip this numerical check.
```

Inside [`unsafe()`](#t3toolbox.safety.unsafe) the check is skipped, and the sum adds the
variations of `v` to the frame of `u`. That is not `U + V`, and nothing says so:

```python
with t3t.unsafe():
    print(t3t.safety.current_safety())  # unsafe mode
    w = u + v
print(np.allclose(w.to_dense(), U + V))
```

```text
None
False
```

The fix is to bring `v` to the frame of `u` first, with
[`transport`](#t3toolbox.manifold.ManifoldGeometry.transport). (The sum is then a vector in the
tangent space at `x`, not `U + V`: [Transport](tangent_vectors.md#transport) explains.)

```python
v_at_x = t3t.MANIFOLD.transport(v, u.frame)
w = u + v_at_x
print(np.allclose(w.to_dense(), U + v_at_x.to_dense()))
```

```text
True
```

### Nesting and the code inside a block

The mode is set for everything that runs inside the block, including functions defined elsewhere.
A [`safe()`](#t3toolbox.safety.safe) block inside an `unsafe()` block turns the checks back on, and
leaving a block restores the mode before it, even when the block raises:

```python
def add(a, b):  # knows nothing about the mode
    return a + b

with t3t.unsafe():
    add(u, v)                       # not checked
    with t3t.safe():
        try:
            add(u, v)               # checked again
        except ValueError:
            print('raises inside safe()')
    add(u, v)                       # not checked
print('unsafe after the block:', t3t.safety.current_safety() is None)
```

```text
raises inside safe()
unsafe after the block: False
```

The mode belongs to the current thread (it is a
[`contextvars`](https://docs.python.org/3/library/contextvars.html) variable). A thread started
inside an `unsafe()` block runs in safe mode:

```python
import threading

modes = []
with t3t.unsafe():
    thread = threading.Thread(target=lambda: modes.append(t3t.safety.current_safety() is None))
    thread.start()
    thread.join()
print('unsafe in the thread:', modes[0])
```

```text
unsafe in the thread: False
```

### For a whole script

[`set_default_safety`](#t3toolbox.safety.set_default_safety) sets the mode until it is set again.
`None` for both tolerances is unsafe mode; no arguments is safe mode with the default tolerances.
Call it outside any `with` block: leaving a block undoes it. And `safe(None, None)` is not unsafe
mode (it breaks the first check); use `unsafe()`.

```python
t3t.safety.set_default_safety(None, None)  # unsafe from here on
print(t3t.safety.current_safety())
t3t.safety.set_default_safety()            # safe again
print(t3t.safety.current_safety())
```

```text
None
SafetyTolerances(rtol_numpy=1e-09, rtol_jax=1e-05)
```

### Structural problems always raise

Unsafe mode skips only the numerical checks. Tangent vectors at frames of different ranks, or T3s
of different shapes, still raise:

```python
z = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 4, 2), (1, 2, 2, 1))
u_other_ranks = t3t.MANIFOLD.randn(t3t.MANIFOLD.frame(z))
with t3t.unsafe():
    try:
        u + u_other_ranks
    except ValueError:
        print('different ranks: ValueError')
    try:
        x + t3t.TuckerTensorTrain.randn((10, 11, 13), (3, 5, 2), (1, 3, 2, 1))
    except ValueError:
        print('different shapes: ValueError')
```

```text
different ranks: ValueError
different shapes: ValueError
```

## What each operation checks

Complete program: [safety_checks.py](../../examples/howdoi/safety_checks.py)

The [table above](#how-do-i-turn-the-numerical-safety-checks-on-and-off) lists the operations that
check. [How do I work with tangent vectors?](tangent_vectors.md#what-safe-mode-checks) shows the
orthogonal-frame check, and [the arithmetic page](arithmetic.md#inner-products-and-norms-gauge-first)
the gauge check with the wrong number it prevents. [Numerical contracts](../numerical_contracts.md)
gives the reasons, and lists the checks of the fitting layer.

The tied-factor check guards the operations on [shared Tucker factors](../sharing.md). A grouped
`t3svd` keeps one basis per group, so on factors that are not tied it would silently change the
tensor. [`share`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.share) ties them:

```python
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
```

```text
safe: ValueError
unsafe, the tensor kept: False
False True
True
```

[`has_shared_tucker_factors`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_shared_tucker_factors)
tests the factors yourself, with its own `rtol=1e-9`, not the safety tolerance. The checkers for the
other properties (`is_orthogonal`, `is_gauged`, `frames_equal`) are shown in
[Check the properties operations rely on](checking.md#check-the-properties-operations-rely-on),
and those of the shared geometry in
[What the shared geometry checks](shared_factors.md#what-the-shared-geometry-checks).

## Tolerances

Complete program: [safety_tolerances.py](../../examples/howdoi/safety_tolerances.py)

A check compares a residual with a tolerance: `1e-9` for numpy arrays, and the looser `1e-5` for
jax arrays, because jax computes in float32 unless 64-bit mode is on.
[`effective_rtol`](#t3toolbox.safety.effective_rtol) returns the one a check on some arrays uses:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.frame(x)

print(t3t.safety.DEFAULT_RTOL_NUMPY, t3t.safety.DEFAULT_RTOL_JAX)
print(t3t.safety.effective_rtol(frame.data))
```

```text
1e-09 1e-05
1e-09
```

Loosen a tolerance for data you know is less accurate. Here the Tucker cores of a frame are off by
about `1e-7`, perhaps from a file saved in single precision. The default tolerance refuses the
frame, and [`safe`](#t3toolbox.safety.safe) with a looser `rtol_numpy` accepts it:

```python
D, U, L, R = frame.data
noisy = t3t.T3Frame(tuple(c + 1e-7 * np.random.randn(*c.shape) for c in D), U, L, R)
print(1e-9 < noisy.orthogonality_residual < 1e-6)

try:
    t3t.MANIFOLD.randn(noisy)
except ValueError:
    print('rtol 1e-9: ValueError')
with t3t.safe(rtol_numpy=1e-6):
    u = t3t.MANIFOLD.randn(noisy)
    print('rtol 1e-6: accepted')
```

```text
True
rtol 1e-9: ValueError
rtol 1e-6: accepted
```

The default `rtol` of `allclose` follows the current tolerance
([`comparison_rtol`](#t3toolbox.safety.comparison_rtol)). The checkers `is_orthogonal` and
`is_gauged` do not: their `atol` is `1e-9` unless you pass one. And `safe()` with no arguments
means the default tolerances, not those of an enclosing block:

```python
with t3t.safe(rtol_numpy=1e-6):
    print(t3t.safety.comparison_rtol(frame.data))
    print(noisy.is_orthogonal(), noisy.is_orthogonal(atol=t3t.safety.effective_rtol(noisy.data)))
    with t3t.safe():
        print(t3t.safety.effective_rtol(frame.data))
```

```text
1e-06
False True
1e-09
```

[`set_default_safety(rtol_numpy, rtol_jax)`](#t3toolbox.safety.set_default_safety) changes the
tolerances for the rest of the script. Both must be positive numbers, or both `None`:

```python
try:
    t3t.safety.set_default_safety(1e-6, None)
except ValueError:
    print('one None: ValueError')
```

```text
one None: ValueError
```

## Jax arrays and jit

Complete program: [safety_jax.py](../../examples/howdoi/safety_jax.py)

On jax arrays, outside `jit`, the checks run with the jax tolerance. A frame computed in float32 is
orthogonal only to below `1e-6`, which `1e-5` accepts and the numpy tolerance would refuse:

```python
import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).to_jax()
frame = t3t.MANIFOLD.frame(x)
print(t3t.safety.effective_rtol(frame.data))
print(1e-9 < float(frame.orthogonality_residual) < 1e-5)
u = t3t.MANIFOLD.randn(frame)  # checked, and accepted

with t3t.safe(rtol_jax=1e-9):
    try:
        t3t.MANIFOLD.randn(frame)
    except ValueError:
        print('rtol_jax 1e-9: ValueError')
```

```text
1e-05
True
rtol_jax 1e-9: ValueError
```

Under `jit` the values are not known while the function is traced, so every check is skipped,
whatever the mode. Under `grad` and `vmap` a check is skipped if any of its operands is traced (a
value you differentiate or map over, or anything computed from one), and runs if all of them are
concrete.
[`checks_active`](#t3toolbox.safety.checks_active) says whether checks run, and
[`is_tracing`](#t3toolbox.safety.is_tracing) whether the code is traced:

```python
print('eager:', t3t.safety.checks_active(frame.data))

@jax.jit
def f(a):
    print('under jit:', t3t.safety.checks_active(a), t3t.safety.is_tracing(a))
    return 2 * a

f(frame.data[0][0])
```

```text
eager: True
under jit: False True
```

So under `jit` an invalid input gives a wrong number, as in unsafe mode:
[Safe mode is off under jit](numpy_jax.md#safe-mode-is-off-under-jit) shows one. Run a function
once without `jit` while you develop it, and the checks run.

## When to turn the checks off

Complete program: [safety_loops.py](../../examples/howdoi/safety_loops.py)

Each check costs a pass over the cores: the orthogonality of the frame, the gauge of each
variation, or, when two tangent vectors hold different frame objects, a comparison of the two
frames. In safe mode `+` and `-` of tangent vectors also compute the norms of their operands, for
the gauge check of the result. The residuals are cached on the frame and tangent objects, so
checking the same object twice is cheap, but a loop that builds new tangent vectors pays every
time. At small sizes the checks can cost several times the operation they guard.

Turn them off in an inner loop whose inputs meet the conditions by construction: vectors from
`MANIFOLD.randn`, `project` or `project_ambient` at one frame, combined by `+`, `-` and scaling.
Check once in safe mode before the loop. The results are the same in both modes; only the errors
differ.

One difference is easy to miss. A tangent vector built by `+` or `-` in safe mode remembers the size of its
operands, and its gauge is measured against that. One built in unsafe mode does not, and is
measured against its own norm. The same holds for one built under `jit` or rebuilt from a jax pytree. So a
difference of two nearly equal vectors, built in unsafe mode, can fail the gauge check later in safe
mode. Here they agree to `1e-10`. It starts at about `1e-8`, and by `1e-9` it happens every time:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)
v = t3t.MANIFOLD.randn(frame)
u_near = u + 1e-10 * v

d_safe = u_near - u
with t3t.unsafe():
    d_unsafe = u_near - u
print(d_safe.is_gauged(), d_unsafe.is_gauged())
```

```text
True False
```

[Numerical contracts](../numerical_contracts.md#the-gauge-check-scale-own-norm-or-operand-scale)
explains the yardstick. To use such a difference in safe mode, build it in safe mode.

## Uniform objects

Complete program: [safety_uniform.py](../../examples/howdoi/safety_uniform.py)

The same switches govern the uniform classes, and they check the same things:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
uy = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
u = t3t.UNIFORM_MANIFOLD.randn(t3t.UNIFORM_MANIFOLD.frame(ux))
v = t3t.UNIFORM_MANIFOLD.randn(t3t.UNIFORM_MANIFOLD.frame(uy))
g = t3t.UNIFORM_COREWISE.randn(u.frame)  # at the frame of u, not gauged

try:
    u + v
except ValueError:
    print('u + v raises ValueError')
try:
    t3t.UNIFORM_MANIFOLD.inner(u, g)
except ValueError:
    print('UNIFORM_MANIFOLD.inner(u, g) raises ValueError')
with t3t.unsafe():
    print(np.allclose((u + v).to_dense(), u.to_dense() + v.to_dense()))
    print(np.isclose(t3t.UNIFORM_MANIFOLD.inner(u, g), np.sum(u.to_dense() * g.to_dense())))
```

```text
u + v raises ValueError
UNIFORM_MANIFOLD.inner(u, g) raises ValueError
False
False
```

## Backend: check it yourself

The backend functions never check: they act on raw arrays, and the checks are the frontend's. A
backend user runs the same checks by hand, with the residual functions and the controls of
[`t3toolbox.safety`](#t3toolbox.safety), so the checks follow the mode like the library's own. The
same pattern serves a frontend user who writes a function with a precondition of its own.

Complete program: [safety_backend.py](../../examples/howdoi/safety_backend.py)

Here the backend inner product of a gauged and an ungauged tangent vector is wrong, in either mode,
without a word:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox import safety
from t3toolbox.backend.algebra import fv_operations, tv_operations

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.frame(x)
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).variations.data  # (tucker_variations, tt_variations), gauged
g = t3t.COREWISE.randn(point).variations.data  # not gauged
U, G = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, g)

print(np.isclose(cw.corewise_dot(u, g), np.sum(U * G)))  # wrong, and no error
```

```text
False
```

A checked inner product. [`checks_active`](#t3toolbox.safety.checks_active) skips the work in
unsafe mode and under a trace, [`effective_rtol`](#t3toolbox.safety.effective_rtol) picks the
tolerance for these arrays, and [`require`](#t3toolbox.safety.require) raises:

```python
def checked_inner(frame, u, v):
    if safety.checks_active(frame, u, v):
        tol = safety.effective_rtol(frame, u, v)
        safety.require(fv_operations.fv_frame_orthogonality_residual(frame) <= tol,
                       'the frame is not orthogonal')
        safety.require(tv_operations.tv_gauge_residual(frame, u) <= tol and
                       tv_operations.tv_gauge_residual(frame, v) <= tol,
                       'the variations are not gauged')
    return cw.corewise_dot(u, v)

print(np.isclose(checked_inner(frame, u, u), np.sum(U * U)))
try:
    checked_inner(frame, u, g)
except ValueError as e:
    print('ValueError:', e)
with safety.unsafe():
    checked_inner(frame, u, g)  # not checked
```

```text
True
ValueError: the variations are not gauged
```

On stacked data the residuals have one entry per stack element; reduce with `.all()`. For two
frames, [`frames_equal(frame_1, frame_2)`](#t3toolbox.safety.frames_equal) is the same-frame test,
and it takes the raw arrays:

```python
other = t3t.MANIFOLD.frame(t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))).data
print(safety.frames_equal(frame, frame), safety.frames_equal(frame, other))
```

```text
True False
```

The backend's grouped `t3svd(x, sharing=...)` does not check tied factors either.
[`t3_sharing_residual`](#t3toolbox.backend.algebra.sharing.t3_sharing_residual) is the check (0 when tied),
and [`fv_tied_variations_residual`](#t3toolbox.backend.algebra.sharing.fv_tied_variations_residual) the one
for tangent coordinates:

```python
from t3toolbox.backend.algebra import sharing as backend_sharing

sharing = (0, 0, 1)
y = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 3, 2, 1))
y_tied = y.share(sharing)
if safety.checks_active(y.data, y_tied.data):
    tol = safety.effective_rtol(y.data, y_tied.data)
    print(backend_sharing.t3_sharing_residual(y.data, sharing) <= tol,
          backend_sharing.t3_sharing_residual(y_tied.data, sharing) <= tol)
```

```text
False True
```

### Uniform backend

Complete program: [safety_backend_uniform.py](../../examples/howdoi/safety_backend_uniform.py)

The uniform residuals are
[`ufv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual)
and [`utv_gauge_residual`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual). `frames_equal` takes the
four supercores and compares them padding included (the full frame data raises), so pass it each
frame through [`ufv_apply_frame_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_apply_frame_masks),
which returns the four supercores with the padding zeroed; for tied
factors use [`ut3_sharing_residual`](#t3toolbox.backend.algebra.sharing.ut3_sharing_residual):

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox import safety
from t3toolbox.backend.algebra import ufv_masking, ufv_operations, utv_operations

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
point = t3t.UNIFORM_MANIFOLD.frame(ux)
frame = point.data                                     # (down, up, left, right, shape, masks)
u = t3t.UNIFORM_MANIFOLD.randn(point).variations.data  # (tucker_variations, tt_variations, shape, masks)
g = t3t.UNIFORM_COREWISE.randn(point).variations.data  # not gauged

if safety.checks_active(frame[:4], u[:2], g[:2]):
    tol = safety.effective_rtol(frame[:4], u[:2], g[:2])
    print(ufv_operations.ufv_frame_orthogonality_residual(frame) <= tol)
    print(utv_operations.utv_gauge_residual(frame, u) <= tol,
          utv_operations.utv_gauge_residual(frame, g) <= tol)

masked = ufv_masking.ufv_apply_frame_masks(frame)
print(safety.frames_equal(masked, masked))
```

```text
True
True False
True
```

## See also

- [How do I work with tangent vectors?](tangent_vectors.md): frames, the gauge, transport.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md): the
  checkers.
- [How do I use NumPy or JAX arrays, and jit-compile my code?](numpy_jax.md)
- [How do I use shared Tucker factors?](shared_factors.md#what-the-shared-geometry-checks): the tied-factor checks.
- [How do I fix a shape or rank error?](errors.md): the structural errors, which
  raise in every mode.
- [Numerical contracts](../numerical_contracts.md): every check, with the reasons, and what is
  deliberately not checked.
- [Shared Tucker factors](../sharing.md)
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`safety`](#t3toolbox.safety):
[`safe`](#t3toolbox.safety.safe),
[`unsafe`](#t3toolbox.safety.unsafe),
[`set_default_safety`](#t3toolbox.safety.set_default_safety),
[`current_safety`](#t3toolbox.safety.current_safety),
[`DEFAULT_RTOL_NUMPY`](#t3toolbox.safety.DEFAULT_RTOL_NUMPY),
[`DEFAULT_RTOL_JAX`](#t3toolbox.safety.DEFAULT_RTOL_JAX),
[`effective_rtol`](#t3toolbox.safety.effective_rtol),
[`comparison_rtol`](#t3toolbox.safety.comparison_rtol),
[`checks_active`](#t3toolbox.safety.checks_active),
[`is_tracing`](#t3toolbox.safety.is_tracing),
[`require`](#t3toolbox.safety.require),
[`frames_equal`](#t3toolbox.safety.frames_equal)

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`to_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_jax),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`share`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.share),
[`has_shared_tucker_factors`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_shared_tucker_factors)

[`T3Frame`](#t3toolbox.frame_variations_format.T3Frame):
[`orthogonality_residual`](#t3toolbox.frame_variations_format.T3Frame.orthogonality_residual),
[`is_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.is_orthogonal)

[`T3Tangent`](#t3toolbox.manifold.T3Tangent):
[`+`](#t3toolbox.manifold.T3Tangent.__add__),
[`-`](#t3toolbox.manifold.T3Tangent.__sub__),
[`to_dense`](#t3toolbox.manifold.T3Tangent.to_dense),
[`is_gauged`](#t3toolbox.manifold.T3Tangent.is_gauged),
[`frame`](#t3toolbox.manifold.T3Tangent.frame),
[`variations`](#t3toolbox.manifold.T3Tangent.variations)

Geometries. [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD):
[`frame`](#t3toolbox.manifold.ManifoldGeometry.frame),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`transport`](#t3toolbox.manifold.ManifoldGeometry.transport).
[`COREWISE`](#t3toolbox.manifold.COREWISE):
[`randn`](#t3toolbox.manifold.CorewiseGeometry.randn).
[`UNIFORM_MANIFOLD`](#t3toolbox.uniform_manifold.UNIFORM_MANIFOLD):
[`frame`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.frame),
[`randn`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.randn),
[`inner`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.inner).
[`UNIFORM_COREWISE`](#t3toolbox.uniform_manifold.UNIFORM_COREWISE):
[`randn`](#t3toolbox.uniform_manifold.UniformCorewiseGeometry.randn).
[`UniformTuckerTensorTrain.from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3)

Backend. [`corewise_dot`](#t3toolbox.backend.base.corewise.corewise_dot);
[`fv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual);
[`tv_gauge_residual`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual),
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense);
[`ufv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual);
[`utv_gauge_residual`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual);
[`ufv_apply_frame_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_apply_frame_masks);
[`t3_sharing_residual`](#t3toolbox.backend.algebra.sharing.t3_sharing_residual),
[`ut3_sharing_residual`](#t3toolbox.backend.algebra.sharing.ut3_sharing_residual),
[`fv_tied_variations_residual`](#t3toolbox.backend.algebra.sharing.fv_tied_variations_residual)
