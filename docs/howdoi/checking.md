# How do I check a result against the dense tensor, and compare two objects?

[← All "How do I ...?" pages](index.md)

When the tensor is small enough to form, compare `to_dense()` with a numpy expression you write
yourself, and measure the **relative** error. When it is too large, compare in the compressed form:
`(x - y).norm()` is the distance, and `x.allclose(y)` asks whether two objects represent the same
tensor. `==` raises, by design: say which equality you mean, `allclose` (the represented tensor, to
a tolerance) or `corewise_equal` (the stored arrays, bit for bit).

The tables give each check in each layer, and each column is run as a complete program in the
section its heading links to. Frontend: `x`, `y`, `u`, `v` are objects, and the spelling is the
same for ragged and uniform objects except where marked. Backend: they are the raw arrays the
objects hold (`.data`), `frame` is the frame's raw arrays, and the functions are plain functions.

**Tucker tensor trains**

| To check | [Frontend](#tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|
| The dense tensor | [`x.to_dense()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense) | [`t3_to_dense(x)`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense) | [`ut3_to_dense(x)`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense) |
| Distance `‖x − y‖`, no dense tensor | [`(x - y).norm()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm) | [`t3_norm(t3_add(x, t3_scale(y, -1.0)))`](#t3toolbox.backend.algebra.t3_linalg.t3_norm) | [`ut3_norm(ut3_squash_tails(ut3_add(x, ut3_scale(y, -1.0))))`](#uniform-supercores) |
| Same tensor, to a tolerance | [`x.allclose(y)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose) | `distance <= rtol * max(t3_norm(x), t3_norm(y))` | `distance <= rtol * max(ut3_norm(x), ut3_norm(y))`, each squashed first |
| Same stored arrays | [`x.corewise_equal(y)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal) | [`corewise_equal(x, y)`](#t3toolbox.backend.base.corewise.corewise_equal) | `corewise_equal(x, y)` |

**Tangent vectors**

| To check | [Frontend](#tangent-vectors) | [Ragged backend](#ragged-variations) | [Uniform backend](#uniform-variations) |
|---|---|---|---|
| The dense tensor | [`u.to_dense()`](#t3toolbox.manifold.T3Tangent.to_dense) | [`tv_to_dense(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense) | `ut3_to_dense(utv_to_ut3(frame, u))` |
| Distance (gauged vectors, same frame) | [`MANIFOLD.norm(u - v)`](#t3toolbox.manifold.ManifoldGeometry.norm) | [`corewise_err(u, v)`](#t3toolbox.backend.base.corewise.corewise_err) | `utv_corewise_inner(w, w, 0) ** 0.5`, `w` the difference |
| Same vector, to a tolerance (same frame, same gauge) | [`u.allclose(v)`](#t3toolbox.manifold.T3Tangent.allclose) | `corewise_err(u, v) <= rtol * max(corewise_norm(u), corewise_norm(v))` | as for the distance |
| Same tensor, any gauge or frame | `u.to_t3().allclose(v.to_t3())` | through [`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) | through [`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3), then `ut3_squash_tails` |
| Same stored arrays | [`u.corewise_equal(v)`](#t3toolbox.manifold.T3Tangent.corewise_equal) | `corewise_equal(u, v)` | `corewise_equal(u, v)` |

On uniform objects the geometry is `UNIFORM_MANIFOLD` and the conversion is `u.to_ut3()`, whose
result must be [squashed](#uniform-tangent-vectors) before `norm`, `inner` or `allclose`.

**The properties operations rely on**

| To check | [Frontend](#check-the-properties-operations-rely-on) | Ragged backend ([T3](#ragged-cores), [tangent](#ragged-variations)) | Uniform backend ([T3](#uniform-supercores), [tangent](#uniform-variations)) |
|---|---|---|---|
| T3 in orthogonal form | [`x.is_left_orthogonal()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_left_orthogonal), [`x.is_right_orthogonal()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_right_orthogonal) | [`t3_orthogonality_residual(x, 'left')`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual) | [`ut3_orthogonality_residual(x, 'left')`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_orthogonality_residual) |
| Frame orthogonal | [`frame.is_orthogonal()`](#t3toolbox.frame_variations_format.T3Frame.is_orthogonal), [`frame.orthogonality_residual`](#t3toolbox.frame_variations_format.T3Frame.orthogonality_residual) | [`fv_frame_orthogonality_residual(frame)`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual) | [`ufv_frame_orthogonality_residual(frame)`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual) |
| Tangent vector gauged | [`u.is_gauged()`](#t3toolbox.manifold.T3Tangent.is_gauged), [`u.gauge_residual`](#t3toolbox.manifold.T3Tangent.gauge_residual) | [`tv_gauge_residual(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual) | [`utv_gauge_residual(frame, u)`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual) |
| Same frame | [`frames_equal(f1.data, f2.data)`](#t3toolbox.safety.frames_equal), ragged only (uniform: mask first, as in the uniform backend) | `frames_equal(f1, f2)` | `frames_equal(ufv_apply_frame_masks(f1), ufv_apply_frame_masks(f2))` |
| Minimal ranks | [`x.has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks), [`x.has_numerically_minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_numerically_minimal_ranks) (ragged only) | [`compute_minimal_ranks(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks) | `compute_minimal_ranks(shape, n, r)` |

The sections build up from the simplest case: [Tucker tensor trains](#tucker-tensor-trains), then
[stacked](#stacked-tucker-tensor-trains) and [uniform](#uniform-tucker-tensor-trains) T3s,
[tangent vectors](#tangent-vectors), [float32 and jax](#float32-and-jax),
[the properties operations rely on](#check-the-properties-operations-rely-on), then the backend for
[T3s](#backend-tucker-tensor-trains) and for [tangent vectors](#backend-tangent-vectors).

## Tucker tensor trains

Complete program: [checking_t3.py](../../examples/howdoi/checking_t3.py)

### Check against the dense tensor

The test that trusts nothing in the library is a dense oracle written by hand. A Tucker core has
shape `(n, N)` (rank, mode size) and a TT core has shape `(r, n, r')`, so the represented tensor is
one `einsum`:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

B0, B1, B2 = x.tucker_cores
G0, G1, G2 = x.tt_cores
X = np.einsum('ai,bj,ck,xay,ybz,zcw->ijk', B0, B1, B2, G0, G1, G2)  # x and w are the boundary ranks, 1
print(X.shape, np.allclose(x.to_dense(), X))
```

```text
(10, 11, 12) True
```

With the oracle trusted, [`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense)
is the ground truth for everything else. Check a result by its **relative** error, the norm of the
difference over the norm of the reference:

```python
Y = y.to_dense()
z, _, _ = (x + y).t3svd()  # the result to check

def relerr(A, B):  # relative error of A against the reference B
    return np.linalg.norm(A - B) / np.linalg.norm(B)

print(relerr(z.to_dense(), X + Y) < 1e-12)
```

```text
True
```

### Relative and absolute tolerances

A relative error does not depend on the scale of the tensor. `np.allclose` is an elementwise test
with an absolute floor, `atol=1e-8`, so on a small tensor it passes for anything:

```python
tiny = 1e-12 * x
print(np.allclose(tiny.to_dense(), 1e-12 * Y))  # two different tensors pass
print(relerr(tiny.to_dense(), 1e-12 * Y) < 1e-12)
```

```text
True
False
```

What to expect in float64: an exact operation (sums, products, lossless `t3svd`, conversions)
agrees with its dense oracle to a relative error of about `1e-15` to `1e-13`. In float32 expect
about `1e-7` to `1e-5`; see [Float32 and jax](#float32-and-jax). The `allclose` of T3s and tangent
vectors defaults to a relative tolerance of `1e-9` for numpy arrays and `1e-5` for jax arrays
([`comparison_rtol`](#t3toolbox.safety.comparison_rtol)); the `is_*` checkers default to
`atol=1e-9` whatever the arrays.

### When the dense tensor is too large

A T3 of shape `(100,) * 10` has `1e20` entries, and its dense tensor cannot be formed. Compare in
the compressed form instead: the distance `(x - y).norm()` and the relative distance need no
dense tensor and work for any cores:

```python
w = x + 1e-6 * y  # a result that should be close to x
print(np.isclose((w - x).norm(), 1e-6 * np.linalg.norm(Y)))
print(f'relative distance {(w - x).norm() / x.norm():.0e}')
```

```text
True
relative distance 1e-07
```

Do not expand the distance into norms and inner products,
`‖w‖² − 2⟨w, x⟩ + ‖x‖²`. When `w` is close to `x` the three terms cancel, and the result is
mostly roundoff. `(w - x).norm()` orthogonalizes the difference first and stays accurate:

```python
w = x + 1e-9 * y
exact = 1e-9 * np.linalg.norm(Y)
expanded = np.sqrt(abs(w.norm()**2 - 2 * w.inner(x) + x.norm()**2))
print(f'difference first: {(w - x).norm() / exact:.2f} times the true distance')
print('through inner products: off by more than 2x', not np.isclose(expanded, exact, rtol=0.5))
```

```text
difference first: 1.00 times the true distance
through inner products: off by more than 2x True
```

To test a function that has no closed form at large sizes, test it against the dense oracle at
small sizes, then compare large results with each other through `norm` and `allclose`.

### Compare two T3s

[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose) asks whether two T3s
represent the same tensor: `‖x − y‖ <= atol + rtol · max(‖x‖, ‖y‖)`, computed without the dense
tensor. The ranks and cores may differ.
[`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal) asks whether the
stored arrays are identical, bit for bit:

```python
s = x + y
z, _, _ = s.t3svd()  # the same tensor, other cores and ranks
print(z.allclose(s), z.corewise_equal(s))
print(x.allclose(y), x.corewise_equal(x))
print(x.allclose(x + 1e-6 * y), x.allclose(x + 1e-6 * y, rtol=1e-4))  # default rtol is 1e-9
```

```text
True False
False True
False True
```

`==` raises, and the classes are not hashable, so a T3 cannot be a set member or a dictionary key,
and `x in a_list` raises once it reaches an element that is not `x` itself. The exception is
`x == x`, which is `True` by identity. Key a dictionary by `id(x)` if you need to:

```python
try:
    x == y
except TypeError as e:
    print('TypeError:', str(e).split(':')[0])
try:
    {x}
except TypeError as e:
    print('TypeError:', e)
print(x == x)
```

```text
TypeError: TuckerTensorTrain does not define ==
TypeError: unhashable type: 'TuckerTensorTrain'
True
```

Exact equality of two floating-point representations is not a useful question, so you say which
equality you mean. The rule covers every class that holds cores (T3s, frames, variations, tangent
vectors, weights, and their uniform twins); [Numerical contracts](../numerical_contracts.md#equality-is-explicit)
gives the reasons.

## Stacked Tucker tensor trains

Complete program: [checking_stacked.py](../../examples/howdoi/checking_stacked.py)

On a stack, `allclose` and `norm` give one answer per element. Reduce with `.all()`, or find the
elements that differ. `corewise_equal` gives one answer for the whole stack:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
elements = list(xs.unstack())
elements[2] = 1.001 * elements[2]
ys = t3t.TuckerTensorTrain.stack(elements)  # element 2 differs
XS, YS = xs.to_dense(), ys.to_dense()

close = xs.allclose(ys)
print(close, close.all(), np.flatnonzero(~close))
print((xs - ys).norm().shape)
print(np.allclose((xs - ys).norm(), np.linalg.norm((XS - YS).reshape(4, -1), axis=1)))
print(xs.corewise_equal(ys))
```

```text
[ True  True False  True] False [2]
(4,)
True
False
```

[How do I work with stacked objects?](stacking.md) shows how to make, split and join stacks.

## Uniform Tucker tensor trains

Complete program: [checking_uniform.py](../../examples/howdoi/checking_uniform.py)

A [`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain)
pads its cores to common sizes. Its
[`to_dense`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_dense) and
[`allclose`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.allclose) ignore the
padding, so two uniform T3s padded to different widths can be `allclose`.
[`corewise_equal`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.corewise_equal)
compares everything stored, padding and masks included:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
ux_wide = t3t.UniformTuckerTensorTrain.from_t3(x, n=7, r=5)  # the same tensor, padded wider
print(ux)
print(ux_wide)

print(np.allclose(ux_wide.to_dense(), X))
print(ux.allclose(ux_wide), ux.corewise_equal(ux_wide))
print(np.isclose((ux - ux_wide).norm(), 0.0))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3)
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=7, r=5)
True
True False
True
```

A uniform T3 and a ragged one cannot be compared directly. Convert one of them first:

```python
try:
    ux.allclose(x)
except AttributeError:
    print('ux.allclose(x) raises AttributeError')
print(ux.to_t3().allclose(x), ux.allclose(t3t.UniformTuckerTensorTrain.from_t3(x)))
```

```text
ux.allclose(x) raises AttributeError
True True
```

## Tangent vectors

Complete program: [checking_tangent.py](../../examples/howdoi/checking_tangent.py)

A [`T3Tangent`](#t3toolbox.manifold.T3Tangent) is a tangent vector to the manifold of fixed-rank
T3s at a point `x`: a **frame** (orthogonal cores for the point) plus **variations** (the
coordinates of the vector). Its [`to_dense`](#t3toolbox.manifold.T3Tangent.to_dense) is the ground
truth. Where a result has no closed form, check a property it must have. Here the projection `P` of
`Y` onto the tangent space is orthogonal, so `P` is perpendicular to `Y − P`:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
frame = t3t.MANIFOLD.frame(x)  # the tangent space at x
p = t3t.MANIFOLD.project_ambient(frame, y)
P, Y = p.to_dense(), y.to_dense()
print(abs(np.sum(P * (Y - P))) < 1e-12 * np.linalg.norm(P) * np.linalg.norm(Y))
```

```text
True
```

### Compare two tangent vectors

The distance is [`MANIFOLD.norm(u - v)`](#t3toolbox.manifold.ManifoldGeometry.norm), and
[`allclose`](#t3toolbox.manifold.T3Tangent.allclose) and
[`corewise_equal`](#t3toolbox.manifold.T3Tangent.corewise_equal) work as for T3s:

```python
u = t3t.MANIFOLD.randn(frame)  # two gauged tangent vectors at x
v = t3t.MANIFOLD.randn(frame)
U, V = u.to_dense(), v.to_dense()

print(np.isclose(t3t.MANIFOLD.norm(u - v), np.linalg.norm(U - V)))
print(u.allclose(u + 1e-12 * v), u.allclose(v))
print(u.corewise_equal(u), u.corewise_equal(1.0 * u + 0.0 * v))
```

```text
True
True False
True True
```

Two things differ from T3s. First, both vectors must be at the same frame, as for `u - v`:

```python
x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u2 = t3t.MANIFOLD.randn(t3t.MANIFOLD.frame(x2))
try:
    u.allclose(u2)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
```

```text
ValueError: Tangent vectors are in different tangent spaces (their frames are not the same frame).
```

Second, `allclose` compares the **coordinates**, which equals comparing the tensors for **gauged**
vectors; for vectors in general it does not. Vectors from `MANIFOLD.randn` and `MANIFOLD.project` are gauged; a vector
built another way may not be. The same tangent vector in two gauges is then not `allclose`.
(`MANIFOLD.norm` checks the gauge, and raises on an ungauged difference.) Compare the tensors with
`to_t3()` instead, which works for any gauge and any frame:

```python
g = t3t.COREWISE.randn(frame)                # not gauged
g_gauged = t3t.MANIFOLD.project_oblique(g)  # the same vector, gauged
print(np.allclose(g.to_dense(), g_gauged.to_dense()))
print(g.allclose(g_gauged))                  # compares coordinates
print(g.to_t3().allclose(g_gauged.to_t3()))  # compares tensors
print(u.to_t3().allclose(u2.to_t3()))        # different frames: no error
```

```text
True
False
True
False
```

[How do I do arithmetic with Tucker tensor trains?](arithmetic.md#inner-products-and-norms-gauge-first)
shows the same trap for inner products.

### Uniform tangent vectors

Complete program: [checking_uniform_tangent.py](../../examples/howdoi/checking_uniform_tangent.py)

The uniform twins are [`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent) and
`UNIFORM_MANIFOLD`, with [`to_ut3`](#t3toolbox.uniform_manifold.UT3Tangent.to_ut3) in place of
`to_t3`. Everything above is spelled the same, with one trap at the end:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
frame = t3t.UNIFORM_MANIFOLD.frame(ux)
u = t3t.UNIFORM_MANIFOLD.randn(frame)
v = t3t.UNIFORM_MANIFOLD.randn(frame)
U, V = u.to_dense(), v.to_dense()

print(np.isclose(t3t.UNIFORM_MANIFOLD.norm(u - v), np.linalg.norm(U - V)))
print(u.allclose(u + 1e-12 * v), u.allclose(v), u.corewise_equal(u))
```

```text
True
True False True
```

The uniform T3 that `to_ut3` returns keeps its boundary TT rank in the middle of the padding
instead of in the first slot. On it, `norm` returns zero (up to roundoff) and `inner` is wrong, so `allclose` is
`False` even against itself. Its `to_dense`, `-` and `t3svd` are right. Call
[`squash_tails`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.squash_tails)
first:

```python
t = u.to_ut3()
print(t.masks.tt_edge_mask[0])                                 # the leading boundary mask
print(np.allclose(t.to_dense(), U))
print(np.isclose(t.norm(), np.linalg.norm(U)), t.allclose(t))  # wrong
t = t.squash_tails()
print(t.masks.tt_edge_mask[0])
print(np.isclose(t.norm(), np.linalg.norm(U)), t.allclose(t))  # right
```

```text
[False False False  True False False]
True
False False
[ True False False False False False]
True True
```

## Float32 and jax

Complete program: [checking_jax.py](../../examples/howdoi/checking_jax.py)

jax computes in float32 unless [64-bit mode](numpy_jax.md#float32-and-float64) is enabled. Its results agree with a float64 oracle to
a relative error of about `1e-7` to `1e-5`. But `allclose` computes the distance in compressed
form, and in float32 the roundoff of that computation grows with the number of modes: from about
`1e-6` of the norm at three modes to `1e-3` at six, while the result itself stays correct to a
few `1e-6`. So no fixed float32 tolerance works for every T3. Compare in float64 instead: cast
the cores, and the distance is accurate again. Here, with four modes, a correct result fails
`allclose` at the jax default `rtol=1e-5`, and passes in float64:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((8, 9, 10, 11), (4, 5, 5, 4), (1, 4, 6, 4, 1))
y = t3t.TuckerTensorTrain.randn((8, 9, 10, 11), (3, 3, 3, 3), (1, 3, 3, 3, 1))
s = x + y  # the float64 reference

z, _, _ = (x.to_jax() + y.to_jax()).t3svd()  # the float32 result to check
print(z.allclose(s.to_jax()))                # float32 distance: fails

z64 = t3t.TuckerTensorTrain(*(tuple(np.asarray(c, np.float64) for c in cores) for cores in z.data))
print(z64.allclose(s, rtol=1e-4))            # float64 distance: the true error, about 2e-6
print((z64 - s).norm() / s.norm() < 1e-5)
```

```text
False
True
True
```

The checkers do not compute a distance, and their residuals stay near float32 roundoff, about
`1e-6`. But their default `atol=1e-9` is for float64, so pass `atol=1e-5` to `is_orthogonal`,
`is_gauged` and `is_left_orthogonal` on float32 objects:

```python
frame = t3t.MANIFOLD.frame(x.to_jax())
print(frame.is_orthogonal(), frame.is_orthogonal(atol=1e-5))
```

```text
False True
```

The `allclose` default follows whether the arrays are jax arrays, not their dtype: `1e-5` for jax,
`1e-9` for numpy ([`comparison_rtol`](#t3toolbox.safety.comparison_rtol)). With 64-bit jax, or
with float32 numpy arrays, pass `rtol` yourself. And `np.allclose`, elementwise with an absolute
floor, is no test of a float32 result: use the relative error.

## Check the properties operations rely on

Complete program: [checking_properties.py](../../examples/howdoi/checking_properties.py)

Some operations are correct only on inputs with a numerical property: an orthogonal frame, gauged
variations, two tangent vectors at the same frame. In safe mode (the default) the operations check
these and raise. The checkers below let you test them yourself. On a stack, the residuals, the
`is_*` checkers and `allclose` give one answer per stack element; `frames_equal`, `corewise_equal`
and the ragged `has_minimal_ranks` give one answer (a ragged stack shares its ranks).
[Numerical contracts](../numerical_contracts.md) lists which operation needs what, and
[How do I turn the numerical safety checks on and off?](safety.md#turn-the-checks-off-and-on)
shows how to skip the checks.

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
```

A T3 is in left- or right-orthogonal form when its cores are orthonormal in that direction.
`t3svd` returns the left-orthogonal form:

```python
z, _, _ = x.t3svd()
print(x.is_left_orthogonal(), z.is_left_orthogonal(), z.is_right_orthogonal())
```

```text
False True False
```

A frame must be orthogonal, and the variations of a tangent vector gauged. Each check is a
residual against a tolerance:

```python
frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)
g = t3t.COREWISE.randn(frame)  # not gauged
print(frame.is_orthogonal(), frame.orthogonality_residual < 1e-12)
print(u.is_gauged(), g.is_gauged(), u.gauge_residual < 1e-12, g.gauge_residual > 1e-3)
```

```text
True True
True False True True
```

Two frames can represent the same point in different gauges. Tangent vectors at those two frames
cannot be added ([transport](tangent_vectors.md#transport) moves one to the other's frame). [`frames_equal`](#t3toolbox.safety.frames_equal) asks whether the frames are the
same, which is what `+` needs, and
[`T3Frame.allclose`](#t3toolbox.frame_variations_format.T3Frame.allclose) asks whether they
represent the same point. `frames_equal` takes the raw arrays:

```python
frame_z = t3t.MANIFOLD.frame(z)  # z is x, rounded: the same point
print(t3t.safety.frames_equal(frame.data, t3t.MANIFOLD.frame(x).data))
print(t3t.safety.frames_equal(frame.data, frame_z.data), frame.allclose(frame_z))
```

```text
True
False True
```

Minimal ranks are a property no operation needs;
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks) and
[`has_numerically_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_numerically_minimal_ranks)
are shown on the rounding page, in [Round losslessly](rounding.md#round-losslessly) and
[Rank that is redundant only numerically](rounding.md#rank-that-is-redundant-only-numerically). Structure (shapes and ranks that fit
together) is checked whenever an object is built, so a malformed T3 cannot exist.

## Backend: Tucker tensor trains

Every check above has a plain function on the raw arrays. There is no backend `allclose`: compute
the distance and compare it yourself.

### Ragged cores

Complete program: [checking_backend_t3.py](../../examples/howdoi/checking_backend_t3.py)

The raw data of a T3 is `(tucker_cores, tt_cores)`:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import t3_linalg, t3_svd
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.t3_orthogonalization import t3_orthogonality_residual

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).data
X, Y = t3_to_dense(x), t3_to_dense(y)

s = t3_linalg.t3_add(x, y)
z, _, _ = t3_svd.t3svd(s)
print(np.linalg.norm(t3_to_dense(z) - (X + Y)) / np.linalg.norm(X + Y) < 1e-12)

distance = t3_linalg.t3_norm(t3_linalg.t3_add(z, t3_linalg.t3_scale(s, -1.0)))
print(distance <= 1e-9 * max(t3_linalg.t3_norm(z), t3_linalg.t3_norm(s)))  # allclose
print(cw.corewise_equal(z, s), cw.corewise_equal(x, x))

print(t3_orthogonality_residual(z, 'left') < 1e-12)
```

```text
True
True
False True
True
```

[`corewise_err`](#t3toolbox.backend.base.corewise.corewise_err) and
[`corewise_relerr`](#t3toolbox.backend.base.corewise.corewise_relerr) measure the distance between the
**cores**, not between the tensors. Two representations of one tensor have a large core distance:

```python
print(cw.corewise_relerr(s, z) > 1)  # z and s represent the same tensor
```

```text
True
```

### Uniform supercores

Complete program: [checking_backend_uniform.py](../../examples/howdoi/checking_backend_uniform.py)

The raw data of a uniform T3 is `(tucker_supercore, tt_supercore, shape, masks)`.
`corewise_equal` compares all four, padding included.

[`ut3_add`](#t3toolbox.backend.algebra.ut3_linalg.ut3_add) does not squash the boundary TT ranks to 1, and
[`ut3_norm`](#t3toolbox.backend.algebra.ut3_linalg.ut3_norm) is wrong on a T3 whose boundary TT masks are
not `[True, False, ...]` (gaps on interior edges are harmless);
[`ut3_inner`](#t3toolbox.backend.algebra.ut3_linalg.ut3_inner) is wrong when they are not a prefix. Their
default orthogonalizes first, and that step reads the masks as prefixes; with
`use_orthogonalization=False` they are right, but less stable. `from_t3` and `ut3svd` return
squashed T3s. Apply [`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails)
before every norm: it is cheap, and a no-op on a squashed T3. (The frontend `+` and `-` squash for
you; the frontend `norm` does not.)

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import ut3_linalg, ut3_svd
from t3toolbox.backend.algebra.ut3_operations import ut3_squash_tails
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_orthogonalization import ut3_orthogonality_residual

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))).data
y = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))).data
X, Y = ut3_to_dense(x), ut3_to_dense(y)

s = ut3_linalg.ut3_add(x, y)
z, _, _ = ut3_svd.ut3svd(s)
print(np.linalg.norm(ut3_to_dense(z) - (X + Y)) / np.linalg.norm(X + Y) < 1e-12)
print(cw.corewise_equal(z, s), cw.corewise_equal(x, x))

print(np.isclose(ut3_linalg.ut3_norm(s), np.linalg.norm(X + Y)))  # wrong: s is not squashed
print(s[3][1][0], s[3][1][-1])                                     # the boundary TT masks

def norm(x):  # the norm of a uniform T3, squashed first
    return ut3_linalg.ut3_norm(ut3_squash_tails(x))

print(np.isclose(norm(s), np.linalg.norm(X + Y)))
distance = norm(ut3_linalg.ut3_add(z, ut3_linalg.ut3_scale(s, -1.0)))
print(distance <= 1e-9 * max(norm(z), norm(s)))  # allclose

print(ut3_orthogonality_residual(z, 'left') < 1e-12)
```

```text
True
False True
False
[ True False False  True False] [ True False False  True False]
True
True
True
```

## Backend: tangent vectors

The raw data of a tangent vector is two tuples: the **frame** and the **variations**. For gauged
variations at an orthogonal frame, the coordinate distance is the distance between the tangent
vectors. The backend never checks the gauge, so check it yourself.

### Ragged variations

Complete program: [checking_backend_tangent.py](../../examples/howdoi/checking_backend_tangent.py)

The frame is `(down, up, left, right)` cores and the variations are
`(tucker_variations, tt_variations)`:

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
v = t3t.MANIFOLD.randn(point).variations.data
g = t3t.COREWISE.randn(point).variations.data  # not gauged
U, V = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, v)

print(fv_operations.fv_frame_orthogonality_residual(frame) < 1e-12)
print(tv_operations.tv_gauge_residual(frame, u) < 1e-12, tv_operations.tv_gauge_residual(frame, g) < 1e-12)

print(np.isclose(cw.corewise_err(u, v), np.linalg.norm(U - V)))  # gauged: the tangent distance
print(cw.corewise_err(u, v) <= 1e-9 * max(cw.corewise_norm(u), cw.corewise_norm(v)))  # allclose
print(cw.corewise_equal(u, u), cw.corewise_equal(u, v))
print(safety.frames_equal(frame, frame))
```

```text
True
True False
True
False
True False
True
```

For vectors in different gauges or at different frames, compare tensors: convert with
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) and use the T3 distance above.

`corewise_err`, `corewise_relerr` and `corewise_norm` sum over every axis, stack axes included.
For one distance per stack element, use
`corewise_stack_dot(w, w, n_stack) ** 0.5` with `w = corewise_sub(u, v)`
([`corewise_stack_dot`](#t3toolbox.backend.base.corewise.corewise_stack_dot)).

### Uniform variations

Complete program: [checking_backend_uniform_tangent.py](../../examples/howdoi/checking_backend_uniform_tangent.py)

The frame is `(down, up, left, right, shape, masks)` and the variations
`(tucker_variations, tt_variations, shape, masks)`. There is no uniform `corewise_err`: take the
difference of the two variation supercores and its
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner), which ignores the
padding; its last argument is the number of stack axes to keep, `0` here. `frames_equal` takes the four
supercores and compares them padding included (the full frame data raises), so pass it each
frame through [`ufv_apply_frame_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_apply_frame_masks),
which returns the four supercores with the padding zeroed:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox import safety
from t3toolbox.backend.algebra import ufv_masking, ufv_operations, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
point = t3t.UNIFORM_MANIFOLD.frame(x)
frame = point.data                                     # (down, up, left, right, shape, masks)
u = t3t.UNIFORM_MANIFOLD.randn(point).variations.data  # (tucker_variations, tt_variations, shape, masks)
v = t3t.UNIFORM_MANIFOLD.randn(point).variations.data
U = ut3_to_dense(utv_operations.utv_to_ut3(frame, u))
V = ut3_to_dense(utv_operations.utv_to_ut3(frame, v))

print(ufv_operations.ufv_frame_orthogonality_residual(frame) < 1e-12)
print(utv_operations.utv_gauge_residual(frame, u) < 1e-12)

w = (u[0] - v[0], u[1] - v[1]) + u[2:]  # the difference
print(np.isclose(utv_operations.utv_corewise_inner(w, w, 0) ** 0.5, np.linalg.norm(U - V)))  # 0: no stack axes

masked = ufv_masking.ufv_apply_frame_masks(frame)
print(safety.frames_equal(masked, ufv_masking.ufv_apply_frame_masks(point.data)))
```

```text
True
True
True
True
```

## See also

- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md): norms, inner products, and
  the gauge trap.
- [How do I round a Tucker tensor train with t3svd?](rounding.md): minimal ranks, and error bounds you can check.
- [How do I work with tangent vectors?](tangent_vectors.md): frames, the gauge, and moving a vector
  between frames.
- [How do I turn the numerical safety checks on and off?](safety.md): what each operation checks, the
  tolerances, and how to skip the checks.
- [How do I use NumPy or JAX arrays, and jit-compile my code?](numpy_jax.md#float32-and-float64): computing in
  float64 with jax.
- [How do I work with stacked objects?](stacking.md)
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [Numerical contracts](../numerical_contracts.md): what safe mode checks, and why `==` raises.
- [Frames and variations](../frame_variations.md): the gauge.
- [Uniform equivalence contract](../uniform_equivalence_contract.md): what "equal" means for padded
  objects.
- [Testing strategy](../contributor/testing_strategy.md): how the library itself checks results.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`to_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_jax),
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm),
[`inner`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`is_left_orthogonal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_left_orthogonal),
[`is_right_orthogonal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_right_orthogonal),
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks),
[`has_numerically_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_numerically_minimal_ranks)

[`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain):
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3),
[`to_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_t3),
[`to_dense`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_dense),
[`norm`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.norm),
[`allclose`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.allclose),
[`corewise_equal`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.corewise_equal),
[`is_left_orthogonal`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.is_left_orthogonal),
[`has_minimal_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.has_minimal_ranks),
[`squash_tails`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.squash_tails),
[`masks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.masks)

[`T3Tangent`](#t3toolbox.manifold.T3Tangent):
[`to_dense`](#t3toolbox.manifold.T3Tangent.to_dense),
[`to_t3`](#t3toolbox.manifold.T3Tangent.to_t3),
[`allclose`](#t3toolbox.manifold.T3Tangent.allclose),
[`corewise_equal`](#t3toolbox.manifold.T3Tangent.corewise_equal),
[`is_gauged`](#t3toolbox.manifold.T3Tangent.is_gauged),
[`gauge_residual`](#t3toolbox.manifold.T3Tangent.gauge_residual),
[`variations`](#t3toolbox.manifold.T3Tangent.variations).
[`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent):
[`to_ut3`](#t3toolbox.uniform_manifold.UT3Tangent.to_ut3),
[`allclose`](#t3toolbox.uniform_manifold.UT3Tangent.allclose),
[`corewise_equal`](#t3toolbox.uniform_manifold.UT3Tangent.corewise_equal),
[`is_gauged`](#t3toolbox.uniform_manifold.UT3Tangent.is_gauged),
[`gauge_residual`](#t3toolbox.uniform_manifold.UT3Tangent.gauge_residual)

Frames. [`T3Frame`](#t3toolbox.frame_variations_format.T3Frame):
[`is_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.is_orthogonal),
[`orthogonality_residual`](#t3toolbox.frame_variations_format.T3Frame.orthogonality_residual),
[`allclose`](#t3toolbox.frame_variations_format.T3Frame.allclose).
[`UT3Frame`](#t3toolbox.uniform_frame_variations_format.UT3Frame):
[`is_orthogonal`](#t3toolbox.uniform_frame_variations_format.UT3Frame.is_orthogonal),
[`orthogonality_residual`](#t3toolbox.uniform_frame_variations_format.UT3Frame.orthogonality_residual)

Geometries. [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD):
[`frame`](#t3toolbox.manifold.ManifoldGeometry.frame),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient),
[`project_oblique`](#t3toolbox.manifold.ManifoldGeometry.project_oblique).
[`UNIFORM_MANIFOLD`](#t3toolbox.uniform_manifold.UNIFORM_MANIFOLD):
[`frame`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.frame),
[`randn`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.randn),
[`norm`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.norm),
[`project_oblique`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.project_oblique).
Not gauged: [`COREWISE.randn`](#t3toolbox.manifold.CorewiseGeometry.randn),
[`UNIFORM_COREWISE.randn`](#t3toolbox.uniform_manifold.UniformCorewiseGeometry.randn).
Safety: [`frames_equal`](#t3toolbox.safety.frames_equal),
[`comparison_rtol`](#t3toolbox.safety.comparison_rtol)

Backend, T3s.
[`t3_conversions.t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense),
[`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg): [`t3_add`](#t3toolbox.backend.algebra.t3_linalg.t3_add),
[`t3_scale`](#t3toolbox.backend.algebra.t3_linalg.t3_scale),
[`t3_norm`](#t3toolbox.backend.algebra.t3_linalg.t3_norm).
[`t3_svd.t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd).
[`t3_orthogonality_residual`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual).
[`ut3_conversions.ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense),
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg): [`ut3_add`](#t3toolbox.backend.algebra.ut3_linalg.ut3_add),
[`ut3_scale`](#t3toolbox.backend.algebra.ut3_linalg.ut3_scale),
[`ut3_norm`](#t3toolbox.backend.algebra.ut3_linalg.ut3_norm),
[`ut3_inner`](#t3toolbox.backend.algebra.ut3_linalg.ut3_inner).
[`ut3_operations.ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails).
[`ut3_svd.ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd).
[`ut3_orthogonality_residual`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_orthogonality_residual)

Backend, comparisons. [`corewise`](#t3toolbox.backend.base.corewise):
[`corewise_equal`](#t3toolbox.backend.base.corewise.corewise_equal),
[`corewise_err`](#t3toolbox.backend.base.corewise.corewise_err),
[`corewise_relerr`](#t3toolbox.backend.base.corewise.corewise_relerr),
[`corewise_norm`](#t3toolbox.backend.base.corewise.corewise_norm),
[`corewise_stack_dot`](#t3toolbox.backend.base.corewise.corewise_stack_dot).
[`ranks.compute_minimal_ranks`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks)

Backend, tangent vectors.
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense),
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3),
[`tv_gauge_residual`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual).
[`fv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3),
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner),
[`utv_gauge_residual`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual).
[`ufv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual),
[`ufv_apply_frame_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_apply_frame_masks)
