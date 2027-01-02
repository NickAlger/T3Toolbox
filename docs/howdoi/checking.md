# How do I check a result against the dense tensor, and compare two objects?

[← All "How do I ...?" pages](index.md)

When the tensor is small enough to form, compare `to_dense()` with a numpy expression you write
yourself, and measure the **relative** error. When it is too large, compare in the compressed form:
`(x - y).norm()` is the distance, and `x.allclose(y)` asks whether two objects represent the same
tensor. `==` raises, by design: say which equality you mean, `allclose` (the represented tensor, to
a tolerance) or `corewise_equal` (the stored arrays, bit for bit).

The tables give each check in each layer, and each column is run as a complete program in the
section its heading links to. Ragged: `x`, `y`, `u`, `v` are objects.
Uniform: they are padded arrays, `masks` says which of their slots are real (for `u` and `v`, those of the frame), and `ut3` is `t3toolbox.uniform`. Backend: they are the raw arrays the
objects hold (`.data`), `frame` is the frame's raw arrays, and the functions are plain functions.

**Tucker tensor trains**

| To check | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|---|
| The dense tensor | [`x.to_dense()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense) | [`ut3.to_dense(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.to_dense) | [`t3_to_dense(x)`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense) | [`ut3_to_dense(ut3_apply_masks(x, shape, masks), shape)`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense) |
| Distance `‖x − y‖`, no dense tensor | [`(x - y).norm()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm) | [`ut3.norm`](#t3toolbox.uniform.tucker_tensor_train.norm) of [`x.direct_sum(-y)`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum) with `masks.direct_sum(y_masks)` | [`t3_norm(t3_add(x, t3_scale(y, -1.0)))`](#t3toolbox.backend.algebra.t3_linalg.t3_norm) | [`ut3_norm`](#uniform-supercores) of the direct sum of the masked supercores of `x` and `ut3_scale` of those of `y` by `-1.0` |
| Same tensor, to a tolerance | [`x.allclose(y)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose) | [`ut3.allclose(x, y, masks, y_masks)`](#t3toolbox.uniform.tucker_tensor_train.allclose) | `distance <= rtol * max(t3_norm(x), t3_norm(y))` | the same, with `ut3_norm` of the masked supercores |
| Same stored arrays | [`x.corewise_equal(y)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal) | [`ut3.corewise_equal(x, y, masks, y_masks)`](#t3toolbox.uniform.tucker_tensor_train.corewise_equal) | [`corewise_equal(x, y)`](#t3toolbox.backend.base.corewise.corewise_equal) | `corewise_equal(x, y)` |

**Tangent vectors**

| To check | [Ragged](#tangent-vectors) | [Uniform](#uniform-tangent-vectors) | [Ragged backend](#ragged-coordinates) | [Uniform backend](#uniform-coordinates) |
|---|---|---|---|---|
| The dense tensor | [`u.to_dense()`](#t3toolbox.tangent_vectors.T3Tangent.to_dense) | [`ut3.tangent_to_dense(u, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense) | [`tv_to_dense(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense) | [`utv_to_dense(*utv_apply_masks(frame, u, shape, frame_masks), shape)`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense) |
| Distance (same frame) | [`MANIFOLD.norm(u - v)`](#t3toolbox.manifold.ManifoldGeometry.norm) | [`ut3.MANIFOLD.norm`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.norm) of [`ut3.tangent_add(u, -v, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_add) | [`corewise_err(u, v)`](#t3toolbox.backend.base.corewise.corewise_err) | `utv_corewise_inner(w, w, 0) ** 0.5`, `w` the difference |
| Same vector, to a tolerance (same frame) | [`u.allclose(v)`](#t3toolbox.tangent_vectors.T3Tangent.allclose) | [`ut3.tangent_allclose(u, v, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_allclose) | `corewise_err(u, v) <= rtol * max(corewise_norm(u), corewise_norm(v))` | as for the distance |
| Same tensor, any gauge or frame | [their T3s](#compare-two-tangent-vectors), closed, with `allclose` | their T3s, [`ut3.tangent_to_ut3(u, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3), [closed](#uniform-tangent-vectors), with `ut3.allclose` | through [`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) | through [`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3) |
| Same stored arrays | `corewise_equal(u.data, v.data)` | `corewise_equal(u.coordinates, v.coordinates)` | `corewise_equal(u, v)` | `corewise_equal(u, v)` |

**The properties operations rely on**

| To check | [Ragged](#check-the-properties-operations-rely-on) | Uniform | Ragged backend ([T3](#ragged-cores), [tangent](#ragged-coordinates)) | Uniform backend ([T3](#uniform-supercores), [tangent](#uniform-coordinates)) |
|---|---|---|---|---|
| T3 in orthogonal form | [`x.is_left_orthogonal()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_left_orthogonal), [`x.is_right_orthogonal()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_right_orthogonal) | [`ut3.is_left_orthogonal(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.is_left_orthogonal), [`ut3.is_right_orthogonal(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.is_right_orthogonal) | [`t3_orthogonality_residual(x, 'left')`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual) | [`ut3_orthogonality_residual(x, shape, masks, 'left')`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_orthogonality_residual) |
| Frame orthogonal | [`frame.is_orthogonal()`](#t3toolbox.tangent_vectors.T3Frame.is_orthogonal), [`frame.orthogonality_residual`](#t3toolbox.tangent_vectors.T3Frame.orthogonality_residual) | [`ut3.frame_is_orthogonal(frame, masks)`](#t3toolbox.uniform.tangent_vectors.frame_is_orthogonal), [`ut3.frame_orthogonality_residual(frame, masks)`](#t3toolbox.uniform.tangent_vectors.frame_orthogonality_residual) | [`fv_frame_orthogonality_residual(frame)`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual) | [`ufv_frame_orthogonality_residual(frame, shape, frame_masks)`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual) |
| Tangent vector gauged | [`u.is_gauged()`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged), [`u.gauge_residual`](#t3toolbox.tangent_vectors.T3Tangent.gauge_residual) | [`ut3.is_gauged(u, masks)`](#t3toolbox.uniform.tangent_vectors.is_gauged), [`ut3.gauge_residual(u, masks)`](#t3toolbox.uniform.tangent_vectors.gauge_residual) | [`tv_gauge_residual(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual) | [`utv_gauge_residual(frame, u, shape, frame_masks)`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual) |
| Same frame | [`frames_equal(f1.data, f2.data)`](#t3toolbox.safety.frames_equal) | [`ut3.frame_allclose(f1, f2, masks)`](#t3toolbox.uniform.tangent_vectors.frame_allclose) | `frames_equal(f1, f2)` | `frames_equal(ufv_apply_frame_masks(f1), ufv_apply_frame_masks(f2))` |
| Minimal ranks | [`x.has_minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks), [`x.has_numerically_minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_numerically_minimal_ranks) | [`ut3.has_minimal_ranks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.has_minimal_ranks) | [`compute_minimal_ranks(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks) | `compute_minimal_ranks(shape, n, r)` |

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
vectors defaults to a relative tolerance of `1e-9` for float64 arrays and `1e-5` for float32 arrays
([`comparison_rtol`](#t3toolbox.safety.comparison_rtol)); the `is_*` checkers use the same
numbers.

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
equality you mean. The rule covers every class that holds cores (T3s, frames, coordinates, tangent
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

A uniform T3 is two objects: the cores padded to common sizes, and the [masks](#t3toolbox.uniform.masks.UT3Masks) that say which slots are real.
[`ut3.to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense) and
[`ut3.allclose`](#t3toolbox.uniform.tucker_tensor_train.allclose) read the real slots only, so two uniform T3s padded to different widths can be `allclose`.
[`ut3.corewise_equal`](#t3toolbox.uniform.tucker_tensor_train.corewise_equal)
compares everything stored, padding and masks included:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux, masks = ut3.from_t3(x)
ux_wide, wide_masks = ut3.from_t3(x, n=7, r=5)  # the same tensor, padded wider
print(ux)
print(ux_wide)

print(np.allclose(ut3.to_dense(ux_wide, wide_masks), X))
print(ut3.allclose(ux, ux_wide, masks, wide_masks), ut3.corewise_equal(ux, ux_wide, masks, wide_masks))
print(np.isclose(ut3.norm(ux.direct_sum(-ux_wide), masks.direct_sum(wide_masks)), 0.0))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3)
UT3Supercores(shape=(10, 11, 12), N=12, n=7, r=5)
True
True False
True
```

A uniform T3 and a ragged one cannot be compared directly. Convert one of them first:

```python
try:
    ut3.allclose(ux, x, masks, None)
except TypeError:
    print('a ragged T3 in ut3.allclose raises TypeError')
print(ut3.to_t3(ux, masks).allclose(x))
```

```text
a ragged T3 in ut3.allclose raises TypeError
True
```

## Tangent vectors

Complete program: [checking_tangent.py](../../examples/howdoi/checking_tangent.py)

A [`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent) is a tangent vector to the manifold of fixed-rank
T3s at a point `x`: a **frame** (orthogonal cores for the point) plus **coordinates** (the
coordinates of the vector). Its [`to_dense`](#t3toolbox.tangent_vectors.T3Tangent.to_dense) is the ground
truth. Where a result has no closed form, check a property it must have. Here the projection `P` of
`Y` onto the tangent space is orthogonal, so `P` is perpendicular to `Y − P`:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame  # the tangent space at x
p = t3t.MANIFOLD.project_ambient(frame, y)
P, Y = p.to_dense(), y.to_dense()
print(abs(np.sum(P * (Y - P))) < 1e-12 * np.linalg.norm(P) * np.linalg.norm(Y))
```

```text
True
```

### Compare two tangent vectors

The distance is [`MANIFOLD.norm(u - v)`](#t3toolbox.manifold.ManifoldGeometry.norm), and
[`allclose`](#t3toolbox.tangent_vectors.T3Tangent.allclose) works as for T3s. The stored
arrays compare with [`corewise_equal`](#t3toolbox.backend.base.corewise.corewise_equal) on `.data`:

```python
import t3toolbox.backend.base.corewise as cw

u = t3t.MANIFOLD.randn(frame)  # two gauged tangent vectors at x
v = t3t.MANIFOLD.randn(frame)
U, V = u.to_dense(), v.to_dense()

print(np.isclose(t3t.MANIFOLD.norm(u - v), np.linalg.norm(U - V)))
print(u.allclose(u + 1e-12 * v), u.allclose(v))
print(cw.corewise_equal(u.data, u.data), cw.corewise_equal(u.data, (1.0 * u + 0.0 * v).data))
```

```text
True
True False
True True
```

Two things differ from T3s. First, both vectors must be at the same frame, as for `u - v`:

```python
x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u2 = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x2).frame)
try:
    u.allclose(u2)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
```

```text
ValueError: T3Tangent.allclose: the two are at different frames. Coordinates combine at the same frame; run inside safety.unsafe() to skip this numerical check.
```

Second, `allclose` compares the **vectors**: it gauges both first, so the same tangent vector in
two sets of coordinates is `allclose`. The bare
[`coordinate_dot`](#t3toolbox.tangent_vectors.T3Tangent.coordinate_dot) and
[`coordinate_norm`](#t3toolbox.tangent_vectors.T3Tangent.coordinate_norm) compare coordinates.
For vectors at different frames, compare the tensors, as T3s closed with the vectors of
[`to_t3_boundaries`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries):

```python
g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
g_gauged = g.gauged()  # the same vector, gauged
print(np.allclose(g.to_dense(), g_gauged.to_dense()))
print(g.allclose(g_gauged))                  # compares vectors
print(np.isclose((g - g_gauged).coordinate_norm(), 0.0))   # the coordinates differ
as_t3 = lambda w: w.to_t3().squash_tails(*w.to_t3_boundaries())
print(as_t3(u).allclose(as_t3(u2)))          # different frames: no error
```

```text
True
True
False
False
```

[How do I do arithmetic with Tucker tensor trains?](arithmetic.md#inner-products-and-norms)
shows the same trap for inner products.

### Uniform tangent vectors

Complete program: [checking_uniform_tangent.py](../../examples/howdoi/checking_uniform_tangent.py)

On the uniform layer the functions take the masks of the frame, and the geometry is `ut3.MANIFOLD`. The T3 of a tangent vector,
[`ut3.tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3), has
[closing vectors of its own](closing_tangents.md#uniform-tangent-vectors), so for vectors at different frames compare
`ut3.squash_tails(*ut3.tangent_to_ut3(u, masks), *ut3.tangent_to_ut3_boundaries(u))` with the same of `v`. Like the
ragged `allclose`, [`ut3.tangent_allclose`](#t3toolbox.uniform.tangent_vectors.tangent_allclose) compares vectors, and it reads the real slots only:

```python
import numpy as np
import t3toolbox.uniform as ut3
import t3toolbox.backend.base.corewise as cw

np.random.seed(0)
p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
u, v = ut3.MANIFOLD.randn(p.frame, masks), ut3.MANIFOLD.randn(p.frame, masks)
U, V = ut3.tangent_to_dense(u, masks), ut3.tangent_to_dense(v, masks)

print(np.isclose(ut3.MANIFOLD.norm(ut3.tangent_add(u, -v, masks), masks), np.linalg.norm(U - V)))
print(ut3.tangent_allclose(u, ut3.tangent_add(u, 1e-12 * v, masks), masks), ut3.tangent_allclose(u, v, masks))
print(cw.corewise_equal(u.coordinates, u.coordinates), cw.corewise_equal(u.coordinates, v.coordinates))
```

```text
True
True False
True False
```

## Float32 and jax

Complete program: [checking_jax.py](../../examples/howdoi/checking_jax.py)

jax computes in float32 unless [64-bit mode](numpy_jax.md#float32-and-float64) is enabled. Its results agree with a float64 oracle to
a relative error of about `1e-7` to `1e-5`, and `allclose` with its default `rtol=1e-5` tells whether they do. For the size of the
error, `(z - s).norm()` is accurate, also where the two hold the scale of the tensor in different cores:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((8, 9, 10, 11), (4, 5, 5, 4), (1, 4, 6, 4, 1))
y = t3t.TuckerTensorTrain.randn((8, 9, 10, 11), (3, 3, 3, 3), (1, 3, 3, 3, 1))
s = x + y  # the float64 reference

z, _, _ = (x.to_jax() + y.to_jax()).t3svd()  # the float32 result to check
print(z.allclose(s.to_jax()))

z64 = t3t.TuckerTensorTrain(*(tuple(np.asarray(c, np.float64) for c in cores) for cores in z.data))
print((z64 - s).norm() / s.norm() < 1e-5)    # the true error, about 2e-6
print((z - s.to_jax()).norm() / s.norm() < 1e-5)  # the same distance in float32
```

```text
True
True
True
```

The checkers do not compute a distance, and their residuals stay near float32 roundoff, about
`1e-6`. Their default tolerance follows the precision of the arrays, so `is_orthogonal`, `is_gauged`
and `is_left_orthogonal` need nothing extra on float32 objects; a tolerance meant for float64 fails there:

```python
frame = t3t.MANIFOLD.base_point(x.to_jax()).frame
print(frame.is_orthogonal(), frame.is_orthogonal(atol=1e-9))
```

```text
True False
```

The default of `allclose` follows the precision too: `1e-5` for float32 arrays, `1e-9` for float64,
numpy or jax ([`comparison_rtol`](#t3toolbox.safety.comparison_rtol)). And `np.allclose`, elementwise
with an absolute floor, is no test of a float32 result: use the relative error.

## Check the properties operations rely on

Complete program: [checking_properties.py](../../examples/howdoi/checking_properties.py)

Some operations are correct only on inputs with a numerical property: an orthogonal frame, gauged
coordinates, two tangent vectors at the same frame. In safe mode (the default) the operations check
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

A frame must be orthogonal; the coordinates of a tangent vector may be gauged or not, and some
operations read them as gauged. Each check is a residual against a tolerance:

```python
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)
g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
print(frame.is_orthogonal(), frame.orthogonality_residual < 1e-12)
print(u.is_gauged(), g.is_gauged(), u.gauge_residual() < 1e-12, g.gauge_residual() > 1e-3)
```

```text
True True
True False True True
```

Two frames can belong to the same point in different gauges. Tangent vectors at those two frames
cannot be added ([transport](tangent_vectors.md#transport) moves one to the other's frame).
[`frames_equal`](#t3toolbox.safety.frames_equal) and
[`T3Frame.allclose`](#t3toolbox.tangent_vectors.T3Frame.allclose) ask whether the frames have
the same cores, which is what `+` needs; whether two base points are the same point is
`to_t3().allclose`. `frames_equal` takes the raw arrays:

```python
p_z = t3t.MANIFOLD.base_point(z)  # z is x, rounded: the same point
frame_z = p_z.frame
print(t3t.safety.frames_equal(frame.data, t3t.MANIFOLD.base_point(x).frame.data))
print(t3t.safety.frames_equal(frame.data, frame_z.data), frame.allclose(frame_z), p_z.to_t3().allclose(x))
```

```text
True
False False True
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
from t3toolbox.backend.algebra.t3_orthogonalization import t3_left_orthogonalize, t3_orthogonality_residual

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
**cores**, not between the tensors. The cores must have the same shapes. Two representations of one tensor can be far
apart:

```python
w = t3_left_orthogonalize(x)  # the same tensor and ranks, other cores
print(cw.corewise_relerr(x, w) > 0.5)
```

```text
True
```

### Uniform supercores

Complete program: [checking_backend_uniform.py](../../examples/howdoi/checking_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`. An object's
`.data` is all of these in one tuple, `(tucker_supercore, tt_supercore, shape, masks)`, and `corewise_equal` compares all of it, padding included. The distance is a
[`ut3_norm`](#t3toolbox.backend.algebra.ut3_linalg.ut3_norm) of a difference. It takes `(tucker_supercore, tt_supercore)` and `shape`, no masks, and every slot of the ranks as real, so mask
first, with [`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks):

```python
import numpy as np
import t3toolbox.uniform as ut3
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import ut3_linalg, ut3_masking, ut3_operations, ut3_svd
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks
from t3toolbox.backend.algebra.ut3_orthogonalization import ut3_orthogonality_residual

np.random.seed(0)
x, masks_x = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y, masks_y = ut3.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
shape, masks_x, masks_y = x.shape, masks_x.data, masks_y.data
x, y = ut3_apply_masks(x.supercores, shape, masks_x), ut3_apply_masks(y.supercores, shape, masks_y)  # zero outside the real slots
X, Y = ut3_to_dense(x, shape), ut3_to_dense(y, shape)

s = ut3_linalg.ut3_direct_sum(x, y)
masks = ut3_masking.ut3_squash_tails_masks(ut3_masking.ut3_direct_sum_masks(masks_x, masks_y))
s = ut3_operations.ut3_squash_tails(s)
z, z_masks, _, _ = ut3_svd.ut3svd(s, shape, masks)  # the T3-SVD needs the masks, and makes new ones
s_cores, z_cores = ut3_apply_masks(s, shape, masks), ut3_apply_masks(z, shape, z_masks)
print(np.linalg.norm(ut3_to_dense(z_cores, shape) - (X + Y)) / np.linalg.norm(X + Y) < 1e-12)
print(cw.corewise_equal((*z, shape, z_masks), (*s, shape, masks)), cw.corewise_equal((*s, shape, masks), (*s, shape, masks)))

minus_s = ut3_linalg.ut3_scale(s_cores, -1.0)
distance = ut3_linalg.ut3_norm(ut3_linalg.ut3_direct_sum(z_cores, minus_s), shape)
print(distance <= 1e-9 * max(ut3_linalg.ut3_norm(z_cores, shape), ut3_linalg.ut3_norm(s_cores, shape)))  # allclose

print(ut3_orthogonality_residual(z, shape, z_masks, 'left') < 1e-12)
```

```text
True
False True
True
True
```

## Backend: tangent vectors

The raw data of a tangent vector is two tuples: the **frame** and the **coordinates**. For gauged
coordinates at an orthogonal frame, the coordinate distance is the distance between the tangent
vectors. The backend never checks the gauge, so check it yourself.

### Ragged coordinates

Complete program: [checking_backend_tangent.py](../../examples/howdoi/checking_backend_tangent.py)

The frame is `(down, up, left, right)` cores and the coordinates are
`(tucker_coordinates, tt_coordinates)`:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox import safety
from t3toolbox.backend.algebra import fv_operations, tv_operations

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.base_point(x).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (V, H), gauged
v = t3t.MANIFOLD.randn(point).coordinates
g = t3t.MANIFOLD.randn(point, entrywise=True).coordinates  # not gauged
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

### Uniform coordinates

Complete program: [checking_backend_uniform_tangent.py](../../examples/howdoi/checking_backend_uniform_tangent.py)

A uniform frame in the backend is three values: `frame`, the four supercores `(down, up, left, right)`; its `shape`; and its four masks.
The coordinates are two supercores
`(tucker_coordinates, tt_coordinates)`, read through the frame's masks. There is no uniform `corewise_err`: take
the difference of the two coordinate supercores and its
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner), which ignores the
padding: it takes the masks the coordinates are read through
([`ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks) of the frame's), and its
last argument is the number of stack axes to keep, `0` here. `frames_equal` takes the four
supercores and compares them padding included (the full frame data raises), so pass it each
frame through [`ufv_apply_frame_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_apply_frame_masks),
which returns the four supercores with the padding zeroed:

```python
import numpy as np
import t3toolbox.uniform as ut3
from t3toolbox import safety
from t3toolbox.backend.algebra import ufv_masking, ufv_operations, utv_operations

np.random.seed(0)
p, p_masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
frame, shape, frame_masks = p.frame.supercores, p.shape, p_masks.data  # frame: (down, up, left, right)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
u = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates   # (tucker_coordinates, tt_coordinates)
v = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates
U, V = (utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, t, shape, frame_masks), shape) for t in (u, v))

print(ufv_operations.ufv_frame_orthogonality_residual(frame, shape, frame_masks) < 1e-12)
print(utv_operations.utv_gauge_residual(frame, u, shape, frame_masks) < 1e-12)

w = (u[0] - v[0], u[1] - v[1])  # the difference
print(np.isclose(utv_operations.utv_corewise_inner(w, w, shape, masks, 0) ** 0.5,  # 0: no stack axes
                 np.linalg.norm(U - V)))

masked = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
print(safety.frames_equal(masked, ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)))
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
- [Frames and coordinates](../frame_variations.md): the gauge.
- [Uniform equivalence contract](../uniform_equivalence_contract.md): what "equal" means for padded
  objects.
- [Tests: what we are aiming for](../contributor/test_guidelines.md): how the library itself is tested.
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

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3),
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`norm`](#t3toolbox.uniform.tucker_tensor_train.norm),
[`allclose`](#t3toolbox.uniform.tucker_tensor_train.allclose),
[`corewise_equal`](#t3toolbox.uniform.tucker_tensor_train.corewise_equal),
[`is_left_orthogonal`](#t3toolbox.uniform.tucker_tensor_train.is_left_orthogonal),
[`has_minimal_ranks`](#t3toolbox.uniform.tucker_tensor_train.has_minimal_ranks).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`direct_sum`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`direct_sum`](#t3toolbox.uniform.masks.UT3Masks.direct_sum)

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`to_dense`](#t3toolbox.tangent_vectors.T3Tangent.to_dense),
[`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3),
[`allclose`](#t3toolbox.tangent_vectors.T3Tangent.allclose),
[`allclose`](#t3toolbox.tangent_vectors.T3Tangent.allclose),
[`is_gauged`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged),
[`gauge_residual`](#t3toolbox.tangent_vectors.T3Tangent.gauge_residual),
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates).
[`t3toolbox.uniform`](#t3toolbox.uniform):
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense),
[`tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3),
[`tangent_to_ut3_boundaries`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries),
[`tangent_add`](#t3toolbox.uniform.tangent_vectors.tangent_add),
[`tangent_allclose`](#t3toolbox.uniform.tangent_vectors.tangent_allclose),
[`is_gauged`](#t3toolbox.uniform.tangent_vectors.is_gauged),
[`gauge_residual`](#t3toolbox.uniform.tangent_vectors.gauge_residual)

Frames. [`T3Frame`](#t3toolbox.tangent_vectors.T3Frame):
[`is_orthogonal`](#t3toolbox.tangent_vectors.T3Frame.is_orthogonal),
[`orthogonality_residual`](#t3toolbox.tangent_vectors.T3Frame.orthogonality_residual),
[`allclose`](#t3toolbox.tangent_vectors.T3Frame.allclose).
[`t3toolbox.uniform`](#t3toolbox.uniform):
[`frame_is_orthogonal`](#t3toolbox.uniform.tangent_vectors.frame_is_orthogonal),
[`frame_orthogonality_residual`](#t3toolbox.uniform.tangent_vectors.frame_orthogonality_residual),
[`frame_allclose`](#t3toolbox.uniform.tangent_vectors.frame_allclose)

Geometries. [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient),
[`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged).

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
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_direct_sum_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_masks).
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg): [`ut3_direct_sum`](#t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum),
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
[`utv_to_dense`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense),
[`utv_apply_masks`](#t3toolbox.backend.algebra.utv_operations.utv_apply_masks),
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3),
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner),
[`utv_gauge_residual`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual).
[`ufv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual),
[`ufv_apply_frame_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_apply_frame_masks),
[`ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks)
