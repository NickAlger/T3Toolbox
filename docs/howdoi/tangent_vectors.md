# How do I work with tangent vectors?

[← All "How do I ...?" pages](index.md)

The T3s of fixed ranks form a smooth manifold, and a tangent vector at a point `x` of it is a
[`T3Tangent`](#t3toolbox.frame_variations_format.T3Tangent): a **frame**, orthonormal cores that fix the
tangent space at `x`, plus **coordinates** of the vector in that frame
([Frames and variations](../frame_variations.md) explains both). `MANIFOLD.base_point(x)` gives `x`
with its frame, a [`T3BasePoint`](#t3toolbox.frame_variations_format.T3BasePoint); make vectors with
`MANIFOLD.randn` or by projecting a tensor with `MANIFOLD.project_ambient`, and step back onto the
manifold with `MANIFOLD.retract(x, u)`. Many coordinates give the same vector; the **gauged** ones are
those on which the coordinate dot is the inner product of the tensors.

The table gives every operation in every layer, and each column is run as a complete program in
the sections its heading links to.

- **Frontend**: `x`, `y`, `frame`, `u`, `g` are objects; `Y` is a dense array. The spelling is the
  same for ragged and uniform objects, except where marked. On uniform objects the classes are
  `UT3Frame` and `UT3Tangent` and the geometry is `UNIFORM_MANIFOLD`.
- **Backend**: `x`, `y`, `frame`, `u`, `g` are the raw arrays the objects hold (`.data`), and the
  operations are plain functions.

| To do | [Frontend](#frames-and-tangent-spaces) | [Ragged backend](#backend-ragged-frames-and-variations) | [Uniform backend](#backend-uniform-frames-and-variations) |
|---|---|---|---|
| `x` at its frame | [`MANIFOLD.base_point(x)`](#t3toolbox.manifold.ManifoldGeometry.base_point), [`t3_orthogonal_representations(x)`](#t3toolbox.frame_variations_format.t3_orthogonal_representations) | [`t3_orthogonal_representations(x)[0]`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations) | [`ut3_orthogonal_representations(x)[0]`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations) |
| Frame at a random point | [`T3Frame.random_orthogonal(shape, tucker_ranks, tt_ranks)`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal) | `t3_orthogonal_representations(`[`t3_corewise_randn(shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn)`)[0]` | `ut3_orthogonal_representations(`[`ut3_corewise_randn(shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn)`)[0]` |
| The point of a base point | [`p.to_t3()`](#t3toolbox.frame_variations_format.T3BasePoint.to_t3); uniform: [`frame.to_ut3()`](#t3toolbox.uniform_frame_variations_format.UT3Frame.to_ut3) | [`fv_point_cores(frame, centers)`](#t3toolbox.backend.algebra.fv_operations.fv_point_cores) | `(frame[0], frame[3], frame[4], (frame[5][0], frame[5][3]))` |
| Is the frame orthogonal | [`frame.is_orthogonal()`](#t3toolbox.frame_variations_format.T3Frame.is_orthogonal) | [`fv_frame_orthogonality_residual(frame)`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual) | [`ufv_frame_orthogonality_residual(frame)`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual) |
| Dimension of the tangent space | [`manifold_dim(x.structure)`](#t3toolbox.manifold.manifold_dim) | [`compute_manifold_dim(shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.ranks.compute_manifold_dim) | the same |
| Random vector (gauged) | [`MANIFOLD.randn(frame)`](#t3toolbox.manifold.ManifoldGeometry.randn) | [`fv_variations_randn`](#t3toolbox.backend.algebra.fv_operations.fv_variations_randn), then [`tv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection) | random supercores, then [`utv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection) |
| Zero vector | [`T3Tangent.zeros(frame)`](#t3toolbox.frame_variations_format.T3Tangent.zeros), [`T3Tangent.zeros_like(u)`](#t3toolbox.frame_variations_format.T3Tangent.zeros_like) | [`fv_variations_zeros(fv_variation_shapes(frame))`](#t3toolbox.backend.algebra.fv_operations.fv_variations_zeros) | zero supercores |
| One coordinate set to 1 (not gauged) | [`T3Tangent.unit(frame, index)`](#t3toolbox.frame_variations_format.T3Tangent.unit) | [`fv_variations_unit(shapes, index)`](#t3toolbox.backend.algebra.fv_operations.fv_variations_unit) | zero supercores with one entry set to 1 |
| Project a T3 onto the tangent space | [`MANIFOLD.project_ambient(frame, y)`](#t3toolbox.manifold.ManifoldGeometry.project_ambient) | [`tv_project_t3_onto_tangent_space(frame, y)`](#t3toolbox.backend.algebra.tv_operations.tv_project_t3_onto_tangent_space) | [`utv_project_ut3_onto_tangent_space(frame, y)`](#t3toolbox.backend.algebra.utv_operations.utv_project_ut3_onto_tangent_space) |
| Project a dense tensor | [`MANIFOLD.project_ambient(frame, Y)`](#t3toolbox.manifold.ManifoldGeometry.project_ambient), ragged only | [`tv_project_dense_onto_tangent_space(frame, Y)`](#t3toolbox.backend.algebra.tv_operations.tv_project_dense_onto_tangent_space) | none |
| Is it gauged | [`u.is_gauged()`](#t3toolbox.frame_variations_format.T3Tangent.is_gauged), [`u.gauge_residual`](#t3toolbox.frame_variations_format.T3Tangent.gauge_residual) | [`tv_gauge_residual(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual) | [`utv_gauge_residual(frame, u)`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual) |
| Gauge, keeping the vector | [`g.gauged()`](#t3toolbox.frame_variations_format.T3Tangent.gauged); uniform: [`UNIFORM_MANIFOLD.project_oblique(g)`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.project_oblique) | [`tv_oblique_gauge_projection(frame, g)`](#t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection) | [`utv_oblique_gauge_projection(frame, g)`](#t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection) |
| The vector a covector represents (Riesz map) | [`MANIFOLD.riesz(c)`](#t3toolbox.manifold.ManifoldGeometry.riesz); uniform, on a vector holding the covector's coordinates: [`UNIFORM_MANIFOLD.project(g)`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.project) | [`tv_orthogonal_gauge_projection(frame, g)`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection) | [`utv_orthogonal_gauge_projection(frame, g)`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection) |
| Convert to a T3, or dense | [`u.to_t3()`](#t3toolbox.frame_variations_format.T3Tangent.to_t3) (uniform: [`u.to_ut3()`](#t3toolbox.uniform_manifold.UT3Tangent.to_ut3)), [`u.to_dense()`](#t3toolbox.frame_variations_format.T3Tangent.to_dense) | [`tv_to_t3(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3), [`tv_to_dense(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense) | [`utv_to_ut3(frame, u)`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3), `ut3_to_dense(utv_to_ut3(frame, u))` |
| Step to a new point (retract) | [`MANIFOLD.retract(p, u)`](#t3toolbox.manifold.ManifoldGeometry.retract), `p` the base point; uniform: [`UNIFORM_MANIFOLD.retract(u)`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.retract) | [`tv_retract(frame, centers, u)`](#t3toolbox.backend.algebra.tv_operations.tv_retract) | [`utv_retract(frame, centers, u)`](#t3toolbox.backend.algebra.utv_operations.utv_retract) |
| Move a vector to another tangent space | [`MANIFOLD.transport(u, new_frame)`](#t3toolbox.manifold.ManifoldGeometry.transport) | `tv_project_t3_onto_tangent_space(new_frame, tv_to_t3(frame, u))` | `utv_project_ut3_onto_tangent_space(new_frame, utv_to_ut3(frame, u))` |
| Scale each vector to unit norm | [`u.normalized()`](#t3toolbox.frame_variations_format.T3Tangent.normalized) (uniform: to unit coordinate norm) | [`corewise_stack_scale(u, 1 / corewise_stack_norm(tv_oblique_gauge_projection(frame, u), len(K + C)))`](#t3toolbox.backend.base.corewise.corewise_stack_scale) | `(u[0] / s[..., None, None], u[1] / s[..., None, None, None]) + u[2:]`, `s = utv_corewise_inner(u, u, len(K + C)) ** 0.5` |

The frontend sections are [frames and tangent spaces](#frames-and-tangent-spaces),
[making tangent vectors](#make-tangent-vectors), [the gauge](#the-gauge),
[retract and transport](#retract-and-transport), [the two geometries](#the-two-geometries) and
[uniform tangent vectors](#uniform-tangent-vectors); then the backend for
[ragged](#backend-ragged-frames-and-variations) and
[uniform](#backend-uniform-frames-and-variations) data. Arithmetic, inner products and norms of
tangent vectors are on [the arithmetic page](arithmetic.md#tangent-vectors).

## Frames and tangent spaces

Complete program: [tangent_vectors_frames.py](../../examples/howdoi/tangent_vectors_frames.py)

[`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point) gives `x` with the orthonormal
frame at it. The frame stands for the tangent space at `x`: every tangent vector there is built on it.
The base point holds the point:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results

p = t3t.MANIFOLD.base_point(x)  # x at its frame
frame = p.frame                 # the tangent space at x
print(frame)
print(frame.is_orthogonal(), np.allclose(p.to_t3().to_dense(), X))
```

```text
T3Frame(shape=(10, 11, 12), down_ranks=(3, 5, 2), left_ranks=(1, 3, 2, 1))
True True
```

[`t3_orthogonal_representations`](#t3toolbox.frame_variations_format.t3_orthogonal_representations)
gives the same frame, and
[`T3Frame.random_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal) makes
the frame at a random point of given ranks:

```python
print(t3t.t3_orthogonal_representations(x).frame.allclose(frame))

frame_r = t3t.T3Frame.random_orthogonal((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
print(frame_r.is_orthogonal(), frame_r.down_ranks, frame_r.left_ranks)
```

```text
True
True (3, 5, 2) (1, 3, 2, 1)
```

A base point holds the frame and the point's **centers**: arrays in the frame's slots, each of
which, alone in its slot, is `x`. All of them at once are not a tangent vector you will want: as
coordinates they represent `2d` copies of `x` (here `d = 3`). The point as a vector of its own tangent
space is [`as_tangent`](#t3toolbox.frame_variations_format.T3BasePoint.as_tangent):

```python
print(p.is_consistent())
print(np.allclose(t3t.T3Tangent(frame, p.centers).to_dense(), 6 * X))
print(np.allclose(p.as_tangent().to_dense(), X))
```

```text
True
True
True
```

### Count the dimensions

The tangent space has the dimension of the manifold,
[`manifold_dim`](#t3toolbox.manifold.manifold_dim) from the structure of `x`. The coordinates hold
more numbers than that; [the gauge](#the-gauge) takes up the difference:

```python
u = t3t.MANIFOLD.randn(frame)
print(t3m.manifold_dim(x.structure))
print(u.to_vector().size)  # number of coordinates
```

```text
101
152
```

A frame need not have minimal ranks. Asking for more rank than the TT ranks support gives an
orthogonal frame whose stores disagree (`down_ranks` against `up_ranks`). Every tangent operation on
it is still exact and the dimension is unchanged. Only
[`MANIFOLD.retract`](#t3toolbox.manifold.ManifoldGeometry.retract) differs: it keeps the ranks of
the frame only when they are minimal
([numerical contracts](../numerical_contracts.md#minimal-ranks-the-settled-verdict)).
`manifold_dim` reduces the ranks to minimal ones before counting:

```python
big = t3t.T3Frame.random_orthogonal((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))
print(big.down_ranks, big.up_ranks, big.is_orthogonal(), big.has_minimal_ranks)
print(t3m.manifold_dim(((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))), t3m.manifold_dim(((6, 6, 6), (2, 4, 2), (1, 2, 2, 1))))
```

```text
(4, 4, 4) (2, 4, 2) True False
40 40
```

[Frames and variations](../frame_variations.md) explains the four rank stores.

## Make tangent vectors

Complete program: [tangent_vectors_make.py](../../examples/howdoi/tangent_vectors_make.py)

### Random, zero and unit vectors

[`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn) draws a standard Gaussian on the
tangent space (at another vector's frame: `MANIFOLD.randn(u.frame)`), and
[`zeros`](#t3toolbox.frame_variations_format.T3Tangent.zeros) and
[`zeros_like`](#t3toolbox.frame_variations_format.T3Tangent.zeros_like) make the zero vector:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
frame = t3t.MANIFOLD.base_point(x).frame

u = t3t.MANIFOLD.randn(frame)
v = t3t.MANIFOLD.randn(u.frame)  # another random vector at u's frame
z = t3t.T3Tangent.zeros(frame)
print(u.is_gauged(), v.is_gauged(), z.is_gauged())
print(np.allclose((u + z).to_dense(), u.to_dense()))
```

```text
True True True
True
```

A random vector at a random point is `MANIFOLD.randn` at
[`T3Frame.random_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal).
`stack_shape=` makes several vectors at one frame
([How do I work with stacked objects?](stacking.md#stacked-tangent-vectors)):

```python
w = t3t.MANIFOLD.randn(t3t.T3Frame.random_orthogonal((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
us = t3t.MANIFOLD.randn(frame, stack_shape=(4,))  # four vectors at x
print(w.frame, us.tangent_stack_shape)
```

```text
T3Frame(shape=(10, 11, 12), down_ranks=(3, 5, 2), left_ranks=(1, 3, 2, 1)) (4,)
```

[`T3Tangent.unit`](#t3toolbox.frame_variations_format.T3Tangent.unit) sets one coordinate to 1. The
index is `(use_tt_coordinate, i, within_index)`: which family (Tucker or TT slots), which core,
which entry. Unit vectors span the tangent space but are not gauged.
[`to_vector`](#t3toolbox.frame_variations_format.T3Tangent.to_vector) and
[`from_vector`](#t3toolbox.frame_variations_format.T3Tangent.from_vector) (ragged only; [more](outside_tools.md#tangent-vectors-as-flat-vectors)) flatten the coordinates and
rebuild a vector from them, which is not gauged either unless the coordinates came from a gauged
vector:

```python
e = t3t.T3Tangent.unit(frame, (False, 0, (0, 0)))  # Tucker slot 0, entry (0, 0)
print(e.is_gauged())

u2 = t3t.T3Tangent.from_vector(u.to_vector(), frame)
print(np.allclose(u2.to_dense(), u.to_dense()), u2.is_gauged())
```

```text
False
True True
```

### Project a tensor onto the tangent space

[`MANIFOLD.project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient) takes a T3 or a
dense array of the same shape and returns its orthogonal projection onto the tangent space, as a
gauged tangent vector. The ranks of `y` do not matter:

```python
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
Y = y.to_dense()

p = t3t.MANIFOLD.project_ambient(frame, y)
P = p.to_dense()
print(p.is_gauged())
print(np.isclose(np.sum((Y - P) * u.to_dense()), 0.0))  # the residual is orthogonal to the tangent space
print(np.allclose(t3t.MANIFOLD.project_ambient(frame, P).to_dense(), P))  # projecting twice changes nothing
```

```text
True
True
True
```

A dense array works the same way. `method='contraction'` (the default) contracts the array against
the frame; `method='t3svd'` first converts it to a T3, which costs more and gives the same result:

```python
p_dense = t3t.MANIFOLD.project_ambient(frame, Y)
p_svd = t3t.MANIFOLD.project_ambient(frame, Y, method='t3svd')
print(np.allclose(p_dense.to_dense(), P), np.allclose(p_svd.to_dense(), P))
```

```text
True True
```

A point lies in its own tangent space, so projecting `x` returns `x`. Leading axes of a dense array
beyond the `d` modes become the tangent stack:

```python
print(np.allclose(t3t.MANIFOLD.project_ambient(frame, x).to_dense(), X))

ps = t3t.MANIFOLD.project_ambient(frame, np.stack([Y, 2 * Y, 3 * Y]))
print(ps.tangent_stack_shape, np.allclose(ps.to_dense()[2], 3 * P))
```

```text
True
(3,) True
```

The same projection turns a Euclidean gradient into a Riemannian one; obtaining the gradient is a
topic for another page.

## The gauge

Complete program: [tangent_vectors_gauge.py](../../examples/howdoi/tangent_vectors_gauge.py)

There are more coordinates than the tangent space has dimensions, so many coordinates
represent the same tangent vector. The **gauge conditions** pick one of them. Coordinates that meet
them are **gauged**, and for gauged coordinates the coordinate dot equals the inner product of the
tensors; for coordinates in general it does not. `MANIFOLD.inner` and `MANIFOLD.norm` gauge first, so
they are right on any coordinates. (A
[reversed vector](modes.md#tangent-vectors) meets the mirror image of these conditions, which also
gives the right inner product, but `is_gauged` says `False`.)

Vectors from `MANIFOLD.randn`, `MANIFOLD.riesz` and `MANIFOLD.project_ambient` are gauged, and so
are their sums and multiples. Vectors from `T3Tangent.unit`, `from_vector`,
`MANIFOLD.randn(frame, entrywise=True)` or coordinates you build yourself in general are not.

### Check the gauge

[`is_gauged`](#t3toolbox.frame_variations_format.T3Tangent.is_gauged) answers yes or no, and
[`gauge_residual`](#t3toolbox.frame_variations_format.T3Tangent.gauge_residual) says by how much the conditions
fail, relative to the size of the vector:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)   # gauged
g = t3t.MANIFOLD.randn(frame, entrywise=True)   # random coordinates at the same frame: not gauged
U, G = u.to_dense(), g.to_dense()

print(u.is_gauged(), g.is_gauged())
print(u.gauge_residual < 1e-12, g.gauge_residual > 0.1)
```

```text
True False
True True
```

### Gauge a vector, or represent a covector

Two operations give gauged coordinates, and they answer different needs.

- [`gauged`](#t3toolbox.frame_variations_format.T3Tangent.gauged) keeps the tensor: the result is the
  same tangent vector, in gauged coordinates.
- [`MANIFOLD.riesz`](#t3toolbox.manifold.ManifoldGeometry.riesz) takes a covector, a
  [`T3Cotangent`](#t3toolbox.frame_variations_format.T3Cotangent): coordinates read as the linear
  function `v -> (coordinates) . (gauged coordinates of v)`, such as a derivative with respect to the
  coordinates. It returns the vector that represents it: its inner product with every vector is the
  covector's value there.

```python
g_oblique = g.gauged()
c = t3t.T3Cotangent(frame, g.coordinates)  # the same arrays, read as a covector
g_riesz = t3t.MANIFOLD.riesz(c)
print(g_oblique.is_gauged(), np.allclose(g_oblique.to_dense(), G))
print(g_riesz.is_gauged(), np.allclose(g_riesz.to_dense(), G))
print(np.isclose(t3t.MANIFOLD.inner(g_riesz, u), c.pair(u)))
```

```text
True True
True False
True
```

On the coordinates of a vector that is already gauged, both return it unchanged:

```python
print(np.allclose(t3t.MANIFOLD.riesz(t3t.T3Cotangent(frame, u.coordinates)).to_dense(), U))
print(np.allclose(u.gauged().to_dense(), U))
```

```text
True
True
```

### What safe mode checks

The manifold operations need an orthogonal frame. In safe mode, the default, the library checks
this and raises; inside [`unsafe()`](#t3toolbox.safety.unsafe), or under `jit`, it skips the checks.

| Operation | Needs |
|---|---|
| `MANIFOLD.inner` | the same frame, orthogonal frame |
| `MANIFOLD.norm`, `MANIFOLD.randn`, `riesz`, `gauged`, `normalized`, `project_ambient` | orthogonal frame |
| `MANIFOLD.retract(p, u)` | `u` at the frame of `p` |
| `MANIFOLD.transport(u, new_frame)` | orthogonal `new_frame` |
| `+`, `-` | the same frame |
| `COREWISE.inner` | the same frame |
| `to_t3`, `to_dense`, scaling, `COREWISE.norm` | nothing |

A frame from `MANIFOLD.base_point` or `T3Frame.random_orthogonal` is orthogonal. The frame of the
corewise geometry ([below](#the-two-geometries)) is not, and the manifold operations refuse it:

```python
corewise_frame = t3t.COREWISE.frame(x)
print(corewise_frame.is_orthogonal())
try:
    t3t.MANIFOLD.randn(corewise_frame)
except ValueError as e:
    print('ValueError:', e)
```

```text
False
ValueError: ManifoldGeometry.randn requires an orthonormal frame. Make one with MANIFOLD.base_point(x) or t3_orthogonal_representations(x), or run in unsafe mode (safety.unsafe()).
```

[Numerical contracts](../numerical_contracts.md) lists what every operation checks, and
[the arithmetic page](arithmetic.md#inner-products-and-norms) shows the wrong number the bare
coordinate dot of ungauged vectors gives.
[How do I turn the numerical safety checks on and off?](safety.md) shows how to turn them off and
on.

## Retract and transport

Complete program: [tangent_vectors_move.py](../../examples/howdoi/tangent_vectors_move.py)

[`to_t3`](#t3toolbox.frame_variations_format.T3Tangent.to_t3) and [`to_dense`](#t3toolbox.frame_variations_format.T3Tangent.to_dense)
return the tensor a tangent vector represents, a T3 of doubled ranks. Adding the point as a vector,
[`p.as_tangent()`](#t3toolbox.frame_variations_format.T3BasePoint.as_tangent), gives `x + u` (as on
[the arithmetic page](arithmetic.md#add-a-tangent-vector-to-a-t3)):

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
p = t3t.MANIFOLD.base_point(x)
frame = p.frame
u = t3t.MANIFOLD.randn(frame)
U = u.to_dense()

print(u.to_t3().tucker_ranks, u.to_t3().tt_ranks)
print(np.allclose((p.as_tangent() + u).to_t3().to_dense(), X + U))
```

```text
(6, 10, 4) (1, 6, 4, 1)
True
```

### Retract

[`MANIFOLD.retract`](#t3toolbox.manifold.ManifoldGeometry.retract) steps from `x` along `u` and lands
on the manifold, at the ranks of `x`; `u` must be at the frame of `p`. The result agrees with `x + u` up to an error quadratic in the step: a step ten times shorter has an
error a hundred times smaller.

```python
x_new = t3t.MANIFOLD.retract(p, 0.1 * u)
print(x_new.tucker_ranks, x_new.tt_ranks)

def error(h):
    return np.linalg.norm(t3t.MANIFOLD.retract(p, h * u).to_dense() - (X + h * U))

print(f'{error(0.01) / error(0.1):.2f}')
```

```text
(3, 5, 2) (1, 3, 2, 1)
0.01
```

[How do I round a Tucker tensor train with t3svd?](rounding.md#tangent-vectors) shows that `retract` is `t3svd` of `x + u`.

### Transport

A vector at `x` cannot be added to a vector at `x_new`: they live in different tangent spaces.
[`MANIFOLD.transport`](#t3toolbox.manifold.ManifoldGeometry.transport) moves `u` to the tangent
space at a new frame by projecting it there:

```python
new_frame = t3t.MANIFOLD.base_point(x_new).frame
v = t3t.MANIFOLD.randn(new_frame)
try:
    u + v
except ValueError:
    print('u + v raises ValueError')

u_moved = t3t.MANIFOLD.transport(u, new_frame)
print(np.allclose(u_moved.to_dense(), t3t.MANIFOLD.project_ambient(new_frame, U).to_dense()))
print(np.allclose((u_moved + v).to_dense(), u_moved.to_dense() + v.to_dense()))
```

```text
u + v raises ValueError
True
True
```

Two frames of the same point are different tangent spaces too, because their cores differ. A
vector at `MANIFOLD.base_point(x).frame` does not add to one at the frame of a rounded copy of `x`. Transport
between them leaves the vector unchanged:

```python
other = t3t.MANIFOLD.base_point(x.t3svd()[0])  # the same point, another frame
other_frame = other.frame
print(other.to_t3().allclose(x), other_frame.allclose(frame))       # the same point, other cores
try:
    u + t3t.MANIFOLD.randn(other_frame)
except ValueError:
    print('u + (vector at other_frame) raises ValueError')
print(np.allclose(t3t.MANIFOLD.transport(u, other_frame).to_dense(), U))
```

```text
True False
u + (vector at other_frame) raises ValueError
True
```

[How do I check a result against the dense tensor, and compare two objects?](checking.md#check-the-properties-operations-rely-on)
shows how to test whether two frames are the same.

### Normalize

[`normalized`](#t3toolbox.frame_variations_format.T3Tangent.normalized) scales each vector so that its tensor has
norm 1, whatever its coordinates:

```python
n = (3 * u).normalized()
print(np.isclose(np.linalg.norm(n.to_dense()), 1.0))

g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
print(np.isclose(np.linalg.norm(g.normalized().to_dense()), 1.0))
```

```text
True
True
```

## The two geometries

Complete program: [tangent_vectors_corewise.py](../../examples/howdoi/tangent_vectors_corewise.py)

A geometry bundles a choice of frame, inner product, Riesz map and retraction.
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is the Riemannian geometry of the fixed-rank manifold,
used on everything above. [`COREWISE`](#t3toolbox.manifold.COREWISE) treats the cores of `x` as
plain parameters: a tangent vector is a change of the cores, the inner product is the dot product of
the cores, and a step adds to the cores. It is the geometry of optimizers such as Adam that work on
the raw cores.

| | [`MANIFOLD`](#t3toolbox.manifold.ManifoldGeometry) | [`COREWISE`](#t3toolbox.manifold.CorewiseGeometry) |
|---|---|---|
| Frame | orthonormal: [`MANIFOLD.base_point(x).frame`](#t3toolbox.manifold.ManifoldGeometry.base_point) | the cores of `x`: [`COREWISE.frame(x)`](#t3toolbox.manifold.CorewiseGeometry.frame) |
| Random vector | gauged: [`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn) | raw: [`COREWISE.randn`](#t3toolbox.manifold.CorewiseGeometry.randn) |
| Inner product, norm | of the tensors (gauges first): [`MANIFOLD.inner`](#t3toolbox.manifold.ManifoldGeometry.inner), [`MANIFOLD.norm`](#t3toolbox.manifold.ManifoldGeometry.norm) | of the coordinates: [`COREWISE.inner`](#t3toolbox.manifold.CorewiseGeometry.inner), [`COREWISE.norm`](#t3toolbox.manifold.CorewiseGeometry.norm) |
| Riesz map | [`MANIFOLD.riesz`](#t3toolbox.manifold.ManifoldGeometry.riesz): the orthogonal gauge projection of a covector | [`COREWISE.project`](#t3toolbox.manifold.CorewiseGeometry.project): the identity |
| `retract` | [`MANIFOLD.retract`](#t3toolbox.manifold.ManifoldGeometry.retract): rounds `x + u` back to the ranks of `x` | [`COREWISE.retract`](#t3toolbox.manifold.CorewiseGeometry.retract): adds the coordinates to the cores |
| `project_ambient`, `transport` | [`MANIFOLD.project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient), [`MANIFOLD.transport`](#t3toolbox.manifold.ManifoldGeometry.transport) | none |

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

frame = t3t.COREWISE.frame(x)
g = t3t.COREWISE.randn(frame)
G = g.to_dense()
print(cw.corewise_equal((frame.down_tucker_cores, frame.left_tt_cores), x.data), frame.is_orthogonal())
print(np.isclose(t3t.COREWISE.norm(g), np.linalg.norm(G)))  # a coordinate norm, not the tensor norm

x_new = t3t.COREWISE.retract(g)
print(cw.corewise_equal(x_new.data, cw.corewise_add(x.data, g.coordinates)))
print(np.linalg.norm(t3t.COREWISE.retract(0.001 * g).to_dense() - (X + 0.001 * G)) < 0.01 * np.linalg.norm(0.001 * G))
```

```text
True False
False
True
True
```

Pair each geometry with its own frames. `MANIFOLD.retract` refuses a corewise vector, but
`COREWISE.retract` cannot always tell a manifold vector from a corewise one, and then it returns a
wrong point without raising:

```python
p = t3t.MANIFOLD.base_point(x)
u = t3t.MANIFOLD.randn(p.frame)
U = u.to_dense()
try:
    t3t.MANIFOLD.retract(p, g)
except ValueError:
    print('MANIFOLD.retract(p, g) raises ValueError')

wrong = t3t.COREWISE.retract(0.001 * u)  # no error raised
print(np.linalg.norm(wrong.to_dense() - (X + 0.001 * U)) > 10 * np.linalg.norm(0.001 * U))  # far from x + 0.001 u
```

```text
MANIFOLD.retract(p, g) raises ValueError
True
```

## Uniform tangent vectors

Complete program: [tangent_vectors_uniform.py](../../examples/howdoi/tangent_vectors_uniform.py)

The uniform twins are [`UT3Frame`](#t3toolbox.uniform_frame_variations_format.UT3Frame),
[`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent),
[`UNIFORM_MANIFOLD`](#t3toolbox.uniform_manifold.UNIFORM_MANIFOLD) and
[`UNIFORM_COREWISE`](#t3toolbox.uniform_manifold.UNIFORM_COREWISE). Everything above is spelled the
same, except `to_vector` and `from_vector` (ragged only) and a dense `project_ambient`
([below](#uniform-tangent-vectors)), with [`UT3Frame.from_ut3`](#t3toolbox.uniform_frame_variations_format.UT3Frame.from_ut3) and
[`to_ut3`](#t3toolbox.uniform_manifold.UT3Tangent.to_ut3) in place of `from_t3` and `to_t3`:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
uy = t3t.UniformTuckerTensorTrain.from_t3(y)

frame = t3t.UNIFORM_MANIFOLD.frame(ux)
print(frame)
print(frame.is_orthogonal(), np.allclose(frame.to_ut3().to_dense(), X))

u = t3t.UNIFORM_MANIFOLD.randn(frame)
U = u.to_dense()
print(u.tangent_space_dimension, u.is_gauged())

p = t3t.UNIFORM_MANIFOLD.project_ambient(frame, uy)
p_ragged = t3t.MANIFOLD.project_ambient(t3t.MANIFOLD.base_point(x).frame, y)
print(np.allclose(p.to_dense(), p_ragged.to_dense()))

g = t3t.UNIFORM_COREWISE.randn(frame)  # not gauged
print(g.is_gauged(), t3t.UNIFORM_MANIFOLD.project_oblique(g).is_gauged())

x_new = t3t.UNIFORM_MANIFOLD.retract(0.1 * u)
u_moved = t3t.UNIFORM_MANIFOLD.transport(u, t3t.UNIFORM_MANIFOLD.frame(x_new))
print(x_new, u_moved.is_gauged())
```

```text
UT3Frame(shape=(10, 11, 12), N=12, nD=5, nU=5, rL=3, rR=3)
True True
101 True
True
False True
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3) True
```

The uniform `project_ambient` takes a uniform T3 only. For a dense array, convert the frame to
ragged, project there, and convert the result back. It lands at a frame numerically equal to
`frame`, so it adds to `u`:

```python
try:
    t3t.UNIFORM_MANIFOLD.project_ambient(frame, Y)
except TypeError:
    print('a dense array raises TypeError')

p_dense = t3t.UT3Tangent.from_t3tangent(t3t.MANIFOLD.project_ambient(frame.to_t3frame(), Y))
print(np.allclose(p_dense.to_dense(), p.to_dense()))
print(np.allclose((p_dense + u).to_dense(), p.to_dense() + U))
```

```text
a dense array raises TypeError
True
True
```

[How do I convert between ragged and uniform representations?](ragged_uniform.md#tangent-vectors)
covers `from_t3tangent` and `to_t3frame`.

## Backend: ragged frames and variations

Complete program: [tangent_vectors_backend.py](../../examples/howdoi/tangent_vectors_backend.py)

Every method above delegates to a plain function on raw arrays. A frame is the four tuples of
cores `(down, up, left, right)`, and variations are `(tucker_variations, tt_variations)`. The
functions are in [`fv_conversions`](#t3toolbox.backend.algebra.fv_conversions) (making frames),
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations) (making variations) and
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations) (everything that takes a frame and variations).
They never check the gauge or the orthogonality.

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_conversions, fv_operations, ranks, t3_constructors, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # a random point
y = t3_constructors.t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = t3_to_dense(x), t3_to_dense(y)

frame, centers = fv_conversions.t3_orthogonal_representations(x)  # (down, up, left, right), (Vc, Hc)
print(fv_operations.fv_frame_orthogonality_residual(frame) < 1e-12)
print(np.allclose(t3_to_dense((frame[0], frame[3])), X))  # the point: down and right cores
print(ranks.compute_manifold_dim((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
```

```text
True
True
101
```

Make variations of the shapes the frame asks for, and gauge them:

```python
shapes = fv_operations.fv_variation_shapes(frame)
g = fv_operations.fv_variations_randn(shapes)            # random coordinates, not gauged
u = tv_operations.tv_orthogonal_gauge_projection(frame, g)  # what MANIFOLD.randn returns
z = fv_operations.fv_variations_zeros(shapes)
U, G = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, g)
print(tv_operations.tv_gauge_residual(frame, g) > 0.1, tv_operations.tv_gauge_residual(frame, u) < 1e-12)
print(np.allclose(tv_operations.tv_to_dense(frame, z), 0.0))

g_oblique = tv_operations.tv_oblique_gauge_projection(frame, g)
print(np.allclose(tv_operations.tv_to_dense(frame, g_oblique), G))

e = fv_operations.fv_variations_unit(shapes, (False, 0, (0, 0)))  # one coordinate set to 1
print(tv_operations.tv_gauge_residual(frame, e) > 0.1)
```

```text
True True
True
True
True
```

Project, retract, transport and normalize. Normalize with the `stack` functions of
[`corewise`](#t3toolbox.backend.base.corewise): `corewise_norm` and `corewise_scale` reduce over the stack axes
too, so on a stack they would scale every vector by one common number.

```python
p = tv_operations.tv_project_t3_onto_tangent_space(frame, y)
P = tv_operations.tv_to_dense(frame, p)
print(np.allclose(tv_operations.tv_to_dense(frame, tv_operations.tv_project_dense_onto_tangent_space(frame, Y)), P))
print(np.isclose(np.sum((Y - P) * U), 0.0))

x_new = tv_operations.tv_retract(frame, centers, cw.corewise_scale(u, 0.1))
print([core.shape for core in x_new[1]])  # the TT cores keep the ranks of x

new_frame = fv_conversions.t3_orthogonal_representations(x_new)[0]
u_moved = tv_operations.tv_project_t3_onto_tangent_space(new_frame, tv_operations.tv_to_t3(frame, u))
print(tv_operations.tv_gauge_residual(new_frame, u_moved) < 1e-12)

us = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_variations_randn(shapes, (3,)))
ns = cw.corewise_stack_scale(us, 1.0 / cw.corewise_stack_norm(us, 1))  # 1: one stack axis
print(np.allclose(np.linalg.norm(tv_operations.tv_to_dense(frame, ns).reshape(3, -1), axis=1), 1.0))
```

```text
True
True
[(1, 3, 3), (3, 5, 2), (2, 2, 1)]
True
True
```

The corewise frame is `(B, G, G, G)`, the cores of `x` with the TT cores in three slots, from
[`t3_corewise_frame`](#t3toolbox.backend.algebra.fv_conversions.t3_corewise_frame). The corewise retraction
is [`corewise_add(x, g)`](#t3toolbox.backend.base.corewise.corewise_add):

```python
corewise_frame = fv_conversions.t3_corewise_frame(x)
print(cw.corewise_equal(corewise_frame, (x[0], x[1], x[1], x[1])))
```

```text
True
```

## Backend: uniform frames and variations

Complete program: [tangent_vectors_backend_uniform.py](../../examples/howdoi/tangent_vectors_backend_uniform.py)

A uniform frame is `(down, up, left, right, shape, masks)` with four supercores, and uniform
variations are `(tucker_variations, tt_variations, shape, masks)` with two. The functions are in
[`ufv_conversions`](#t3toolbox.backend.algebra.ufv_conversions),
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations) and
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations). There is no constructor for random
variations: take the variations
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations)
returns for their masks, and fill the supercores. The padded entries are ignored, so random values
there do no harm.

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ufv_conversions, ufv_operations, ut3_constructors, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense

np.random.seed(0)
x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # a random point
y = ut3_constructors.ut3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = ut3_to_dense(x), ut3_to_dense(y)

frame, v = ufv_conversions.ut3_orthogonal_representations(x)
print(ufv_operations.ufv_frame_orthogonality_residual(frame) < 1e-12)
point = (frame[0], frame[3], frame[4], (frame[5][0], frame[5][3]))  # down and right supercores
print(np.allclose(ut3_to_dense(point), X))
print(ufv_operations.ufv_variation_shapes(frame))

def dense(t):  # the dense tensor of variations t at frame
    return ut3_to_dense(utv_operations.utv_to_ut3(frame, t))

g = (np.random.randn(*v[0].shape), np.random.randn(*v[1].shape)) + v[2:]  # not gauged
u = utv_operations.utv_orthogonal_gauge_projection(frame, g)
z = (np.zeros_like(v[0]), np.zeros_like(v[1])) + v[2:]
U, G = dense(u), dense(g)
print(utv_operations.utv_gauge_residual(frame, g) > 0.1, utv_operations.utv_gauge_residual(frame, u) < 1e-12)
print(np.allclose(dense(z), 0.0))

g_oblique = utv_operations.utv_oblique_gauge_projection(frame, g)
print(np.allclose(dense(g_oblique), G))
```

```text
True
True
((3, 5, 12), (3, 3, 5, 3))
True True
True
True
```

Project, retract, transport and normalize:

```python
p = utv_operations.utv_project_ut3_onto_tangent_space(frame, y)
print(np.isclose(np.sum((Y - dense(p)) * U), 0.0))

x_new = utv_operations.utv_retract(frame, v[:2], (0.1 * u[0], 0.1 * u[1]) + u[2:])  # v[:2]: the centers
print(x_new[0].shape, x_new[1].shape)

new_frame, _ = ufv_conversions.ut3_orthogonal_representations(x_new)
u_moved = utv_operations.utv_project_ut3_onto_tangent_space(new_frame, utv_operations.utv_to_ut3(frame, u))
print(utv_operations.utv_gauge_residual(new_frame, u_moved) < 1e-12)

def randn_gauged():
    g = (np.random.randn(*v[0].shape), np.random.randn(*v[1].shape)) + v[2:]
    return utv_operations.utv_orthogonal_gauge_projection(frame, g)

us = utv_operations.utv_stack_tangent_stack([randn_gauged() for _ in range(3)])  # three vectors
s = utv_operations.utv_corewise_inner(us, us, 1) ** 0.5  # one norm per vector; 1: one stack axis
ns = (us[0] / s[..., None, None], us[1] / s[..., None, None, None]) + us[2:]
print(np.allclose(np.linalg.norm(dense(ns).reshape(3, -1), axis=1), 1.0))
```

```text
True
(3, 5, 12) (3, 3, 5, 3)
True
True
```

The uniform corewise frame is
[`ut3_corewise_frame(x)`](#t3toolbox.backend.algebra.ufv_conversions.ut3_corewise_frame), and its
retraction is [`utv_corewise_retract(frame, g)`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_retract).
Its variations have the supercores' shapes, and
[`ufv_variation_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_variation_masks) gives their masks from
the frame's; for brevity this program builds them in the frontend and takes `.data`:

```python
corewise_frame = t3t.UNIFORM_COREWISE.frame(t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))))
g = t3t.UNIFORM_COREWISE.randn(corewise_frame)
x_step = utv_operations.utv_corewise_retract(corewise_frame.data, g.variations.data)
print(np.allclose(ut3_to_dense(x_step), t3t.UNIFORM_COREWISE.retract(g).to_dense()))
```

```text
True
```

## See also

- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md#tangent-vectors): adding,
  scaling, inner products and norms of tangent vectors.
- [How do I work with stacked objects?](stacking.md#stacked-tangent-vectors): the frame stack `C`
  and the tangent stack `K`.
- [How do I turn the numerical safety checks on and off?](safety.md): what each operation checks, and
  how to skip the checks.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md#check-the-properties-operations-rely-on): the checkers for
  orthogonality and the gauge, and comparing frames.
- [How do I round a Tucker tensor train with t3svd?](rounding.md#tangent-vectors): retraction as rounding.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md#tangent-vectors)
- [How do I create a Tucker tensor train, read it back, and save it?](create.md#tangent-vectors): build a tangent vector from
  your own cores, and save and load one.
- [How do I hand a T3 or a tangent vector to an outside tool?](outside_tools.md#tangent-vectors-as-flat-vectors): tangent vectors as flat vectors, for scipy and optax.
- [How do I use shared Tucker factors?](shared_factors.md#tangent-vectors): tied tangent vectors.
- [How do I weight a Tucker tensor train or a tangent vector?](weights.md#tangent-vectors): a metric on the coordinates.
- [Frames and variations](../frame_variations.md): how a tangent vector is stored, the gauge, and
  the four rank stores.
- [Numerical contracts](../numerical_contracts.md): what each operation checks in safe mode.
- [Batching and stacking](../batching_and_stacking.md)
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`T3Frame`](#t3toolbox.frame_variations_format.T3Frame):
[`random_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal),
[`is_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.is_orthogonal),
[`has_minimal_ranks`](#t3toolbox.frame_variations_format.T3Frame.has_minimal_ranks),
[`down_ranks`](#t3toolbox.frame_variations_format.T3Frame.down_ranks),
[`up_ranks`](#t3toolbox.frame_variations_format.T3Frame.up_ranks),
[`left_ranks`](#t3toolbox.frame_variations_format.T3Frame.left_ranks),
[`allclose`](#t3toolbox.frame_variations_format.T3Frame.allclose).
[`t3_orthogonal_representations`](#t3toolbox.frame_variations_format.t3_orthogonal_representations)
[`T3BasePoint`](#t3toolbox.frame_variations_format.T3BasePoint):
[`to_t3`](#t3toolbox.frame_variations_format.T3BasePoint.to_t3),
[`as_tangent`](#t3toolbox.frame_variations_format.T3BasePoint.as_tangent),
[`is_consistent`](#t3toolbox.frame_variations_format.T3BasePoint.is_consistent).
[`T3Cotangent`](#t3toolbox.frame_variations_format.T3Cotangent):
[`pair`](#t3toolbox.frame_variations_format.T3Cotangent.pair)

[`T3Tangent`](#t3toolbox.frame_variations_format.T3Tangent):
[`zeros`](#t3toolbox.frame_variations_format.T3Tangent.zeros),
[`zeros_like`](#t3toolbox.frame_variations_format.T3Tangent.zeros_like),
[`unit`](#t3toolbox.frame_variations_format.T3Tangent.unit),
[`to_vector`](#t3toolbox.frame_variations_format.T3Tangent.to_vector),
[`from_vector`](#t3toolbox.frame_variations_format.T3Tangent.from_vector),
[`to_t3`](#t3toolbox.frame_variations_format.T3Tangent.to_t3),
[`to_dense`](#t3toolbox.frame_variations_format.T3Tangent.to_dense),
[`normalized`](#t3toolbox.frame_variations_format.T3Tangent.normalized),
[`is_gauged`](#t3toolbox.frame_variations_format.T3Tangent.is_gauged),
[`gauge_residual`](#t3toolbox.frame_variations_format.T3Tangent.gauge_residual),
[`gauged`](#t3toolbox.frame_variations_format.T3Tangent.gauged),
[`tangent_stack_shape`](#t3toolbox.frame_variations_format.T3Tangent.tangent_stack_shape),
[`coordinates`](#t3toolbox.frame_variations_format.T3Tangent.coordinates).
[`manifold_dim`](#t3toolbox.manifold.manifold_dim)

Geometries. [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient),
[`riesz`](#t3toolbox.manifold.ManifoldGeometry.riesz),
[`inner`](#t3toolbox.manifold.ManifoldGeometry.inner),
[`retract`](#t3toolbox.manifold.ManifoldGeometry.retract),
[`transport`](#t3toolbox.manifold.ManifoldGeometry.transport).
[`COREWISE`](#t3toolbox.manifold.COREWISE) is a
[`CorewiseGeometry`](#t3toolbox.manifold.CorewiseGeometry):
[`frame`](#t3toolbox.manifold.CorewiseGeometry.frame),
[`randn`](#t3toolbox.manifold.CorewiseGeometry.randn),
[`inner`](#t3toolbox.manifold.CorewiseGeometry.inner),
[`norm`](#t3toolbox.manifold.CorewiseGeometry.norm),
[`project`](#t3toolbox.manifold.CorewiseGeometry.project),
[`retract`](#t3toolbox.manifold.CorewiseGeometry.retract).
Safety: [`unsafe`](#t3toolbox.safety.unsafe)

Uniform. [`UT3Frame`](#t3toolbox.uniform_frame_variations_format.UT3Frame):
[`from_ut3`](#t3toolbox.uniform_frame_variations_format.UT3Frame.from_ut3),
[`to_ut3`](#t3toolbox.uniform_frame_variations_format.UT3Frame.to_ut3),
[`to_t3frame`](#t3toolbox.uniform_frame_variations_format.UT3Frame.to_t3frame).
[`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent):
[`to_ut3`](#t3toolbox.uniform_manifold.UT3Tangent.to_ut3),
[`from_t3tangent`](#t3toolbox.uniform_manifold.UT3Tangent.from_t3tangent).
[`UNIFORM_MANIFOLD`](#t3toolbox.uniform_manifold.UNIFORM_MANIFOLD) is a
[`UniformManifoldGeometry`](#t3toolbox.uniform_manifold.UniformManifoldGeometry):
[`frame`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.frame),
[`randn`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.randn),
[`project_ambient`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.project_ambient),
[`project_oblique`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.project_oblique),
[`retract`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.retract),
[`transport`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.transport).
[`UNIFORM_COREWISE`](#t3toolbox.uniform_manifold.UNIFORM_COREWISE) is a
[`UniformCorewiseGeometry`](#t3toolbox.uniform_manifold.UniformCorewiseGeometry):
[`randn`](#t3toolbox.uniform_manifold.UniformCorewiseGeometry.randn)

Backend, ragged. [`fv_conversions`](#t3toolbox.backend.algebra.fv_conversions):
[`t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations),
[`t3_corewise_frame`](#t3toolbox.backend.algebra.fv_conversions.t3_corewise_frame).
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations):
[`fv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual),
[`fv_variation_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_variation_shapes),
[`fv_variations_randn`](#t3toolbox.backend.algebra.fv_operations.fv_variations_randn),
[`fv_variations_zeros`](#t3toolbox.backend.algebra.fv_operations.fv_variations_zeros),
[`fv_variations_unit`](#t3toolbox.backend.algebra.fv_operations.fv_variations_unit).
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection),
[`tv_oblique_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection),
[`tv_gauge_residual`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual),
[`tv_project_t3_onto_tangent_space`](#t3toolbox.backend.algebra.tv_operations.tv_project_t3_onto_tangent_space),
[`tv_project_dense_onto_tangent_space`](#t3toolbox.backend.algebra.tv_operations.tv_project_dense_onto_tangent_space),
[`tv_retract`](#t3toolbox.backend.algebra.tv_operations.tv_retract),
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3),
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense).
[`ranks`](#t3toolbox.backend.algebra.ranks):
[`compute_manifold_dim`](#t3toolbox.backend.algebra.ranks.compute_manifold_dim).
[`t3_constructors`](#t3toolbox.backend.algebra.t3_constructors):
[`t3_corewise_randn`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn).
[`corewise`](#t3toolbox.backend.base.corewise):
[`corewise_add`](#t3toolbox.backend.base.corewise.corewise_add),
[`corewise_scale`](#t3toolbox.backend.base.corewise.corewise_scale),
[`corewise_stack_scale`](#t3toolbox.backend.base.corewise.corewise_stack_scale),
[`corewise_stack_norm`](#t3toolbox.backend.base.corewise.corewise_stack_norm),
[`corewise_equal`](#t3toolbox.backend.base.corewise.corewise_equal).
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense)

Backend, uniform. [`ufv_conversions`](#t3toolbox.backend.algebra.ufv_conversions):
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations),
[`ut3_corewise_frame`](#t3toolbox.backend.algebra.ufv_conversions.ut3_corewise_frame).
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations):
[`ufv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual),
[`ufv_variation_shapes`](#t3toolbox.backend.algebra.ufv_operations.ufv_variation_shapes).
[`ufv_masking`](#t3toolbox.backend.algebra.ufv_masking):
[`ufv_variation_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_variation_masks).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection),
[`utv_oblique_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection),
[`utv_gauge_residual`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual),
[`utv_project_ut3_onto_tangent_space`](#t3toolbox.backend.algebra.utv_operations.utv_project_ut3_onto_tangent_space),
[`utv_retract`](#t3toolbox.backend.algebra.utv_operations.utv_retract),
[`utv_corewise_retract`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_retract),
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner),
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3),
[`utv_stack_tangent_stack`](#t3toolbox.backend.algebra.utv_operations.utv_stack_tangent_stack).
[`ut3_constructors`](#t3toolbox.backend.algebra.ut3_constructors):
[`ut3_corewise_randn`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense)
