# How do I hand a T3 or a tangent vector to an outside tool?

[← All "How do I ...?" pages](index.md)

Tools like scipy want one flat vector of numbers; tools like jax and optax want a pytree. For a
flat vector, `to_vector` concatenates the entries of all the cores and `from_vector` rebuilds the
object from them. For a pytree, pass the object itself: every class is a registered jax pytree
whose leaves are its cores. Either way the tool sees **coordinates**, not the tensor. The dot
product of two flat vectors is the inner product of the tensors for tangent vectors with gauged
coordinates at an orthogonal frame, not for coordinates in general, and never for the cores of two T3s.

**Flat vectors.** `x`, `y`, `u`, `v` are objects in the first two columns, where `ut3` is `t3toolbox.uniform`, and their raw arrays
(for a tangent vector the coordinates) in the backend columns; `vec` is a flat vector.

| To do | [Ragged](#flat-vectors) | [Uniform](#uniform-objects) | [Ragged backend](#backend-ragged-cores-and-coordinates) | [Uniform backend](#backend-uniform-supercores) |
|---|---|---|---|---|
| T3 to a vector | [`x.to_vector()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_vector) | [`ut3.to_t3(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.to_t3)`.to_vector()` | [`t3_to_vector(x)`](#t3toolbox.backend.algebra.t3_conversions.t3_to_vector) | `t3_to_vector(`[`ut3_to_t3(x, shape, masks)`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3)`)` |
| Vector to a T3 | [`TuckerTensorTrain.from_vector(vec, shape, tucker_ranks, tt_ranks)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_vector) | [`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3)`(TuckerTensorTrain.from_vector(...))` | [`t3_from_vector(vec, shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.t3_conversions.t3_from_vector) | [`t3_to_ut3(`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3)`t3_from_vector(...))` |
| Length of a T3's vector | [`x.data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size) | [`ut3.data_size(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.data_size) | `sum(c.size for c in x[0] + x[1])` | via ragged |
| Tangent vector to a vector | [`u.to_vector()`](#t3toolbox.tangent_vectors.T3Tangent.to_vector) | [`ut3.to_t3tangent(u, masks)`](#t3toolbox.uniform.tangent_vectors.to_t3tangent)`.to_vector()` | `t3_to_vector(u)` | `t3_to_vector(`[`ut3coordinates_to_t3coordinates(u, shape, masks)`](#t3toolbox.backend.algebra.ufv_conversions.ut3coordinates_to_t3coordinates)`)` |
| Vector to a tangent vector | [`T3Tangent.from_vector(vec, frame)`](#t3toolbox.tangent_vectors.T3Tangent.from_vector) | [`ut3.from_t3tangent`](#t3toolbox.uniform.tangent_vectors.from_t3tangent)`(T3Tangent.from_vector(...))` | [`fv_coordinates_from_vector(vec,`](#t3toolbox.backend.algebra.fv_operations.fv_coordinates_from_vector) [`fv_coordinate_shapes(frame))`](#t3toolbox.backend.algebra.fv_operations.fv_coordinate_shapes) | [`t3coordinates_to_ut3coordinates(`](#t3toolbox.backend.algebra.ufv_conversions.t3coordinates_to_ut3coordinates)`fv_coordinates_from_vector(...))` |
| Length of a tangent vector's vector | `u.to_vector().size` (not `u.data_size`) | via ragged | `sum(c.size for c in u[0] + u[1])` | via ragged |
| Coordinate dot product | [`u.coordinate_dot(v)`](#t3toolbox.tangent_vectors.T3Tangent.coordinate_dot), equal to `u.to_vector() @ v.to_vector()` | [`ut3.tangent_coordinate_dot(u, v, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_coordinate_dot) | [`corewise_dot(u, v)`](#t3toolbox.backend.base.corewise.corewise_dot) | [`utv_corewise_inner(u, v, shape, masks, 0)`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner), with `masks = ufv_coordinate_masks(frame_masks)` |

The uniform layer has no flat vectors of its own: [go through the ragged
classes](#uniform-objects).

**Pytrees.** What `jax.tree_util` and optax see, run in [Pytrees for jax](#pytrees-for-jax).

| Object | Leaves | Not leaves |
|---|---|---|
| [`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain) | the `d` Tucker cores, then the `d` TT cores | |
| [`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent) | the frame's cores **and** the coordinates | |
| [`T3Frame`](#t3toolbox.tangent_vectors.T3Frame) | its cores | |
| [`ut3.UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores) | the two supercores | the shape; the masks are another object |
| [`ut3.UT3TangentSupercores`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores) | the frame's four supercores and the coordinates' two | the shape; the masks are another object |
| [`ut3.UT3Masks`](#t3toolbox.uniform.masks.UT3Masks), [`ut3.UT3FrameMasks`](#t3toolbox.uniform.masks.UT3FrameMasks) | the boolean arrays: [not for a `tree_map` of numbers](#uniform-objects-leave-the-masks-out) | |
| Raw ragged data, `x.data` | every core | |
| Raw uniform data: `x.supercores` | the supercores | |

The sections: [flat vectors](#flat-vectors) of T3s and [of tangent
vectors](#tangent-vectors-as-flat-vectors), [a linear solve with scipy](#a-linear-solve-with-scipy),
[uniform objects](#uniform-objects), [pytrees](#pytrees-for-jax), [an optax step](#an-optax-step),
then the backend for [ragged](#backend-ragged-cores-and-coordinates) and
[uniform](#backend-uniform-supercores) data.

## Flat vectors

Complete program: [outside_tools_t3.py](../../examples/howdoi/outside_tools_t3.py)

[`to_vector`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_vector) returns a 1D array of
length [`data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size): the Tucker cores,
then the TT cores, each flattened in C order.
[`from_vector`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_vector) needs the shape and
the ranks to cut it up again:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results

v = x.to_vector()
print(v.shape, x.data_size)
print(np.array_equal(v, np.concatenate([c.ravel() for c in x.tucker_cores + x.tt_cores])))

x_again = t3t.TuckerTensorTrain.from_vector(v, x.shape, x.tucker_ranks, x.tt_ranks)
print(x_again.corewise_equal(x))  # the same cores, exactly
```

```text
(152,) 152
True
True
```

`from_vector` copies the numbers, so changing `v` afterwards leaves `x_again` alone. The
tangent vector's [`from_vector`](#tangent-vectors-as-flat-vectors) does the same.

### The dot product of two vectors is not the inner product

The dot product of two flat vectors adds up products of core entries: the **corewise** dot
product. It is not the inner product of the tensors, which is
[`inner`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner):

```python
print(np.isclose(x.to_vector() @ y.to_vector(), np.sum(X * Y)))  # coordinates: not the tensors
print(np.isclose(x.inner(y), np.sum(X * Y)))
```

```text
False
True
```

Many core vectors represent one tensor. Scaling one core by 2 and another by 1/2 leaves the tensor
alone and changes the vector:

```python
tucker, tt = x.data
z = t3t.TuckerTensorTrain((2 * tucker[0],) + tucker[1:], (tt[0], tt[1] / 2, tt[2]))
print(np.allclose(z.to_dense(), X), np.allclose(z.to_vector(), v))
```

```text
True False
```

So a tool that works on the flat vector, an optimizer say, sees a function of the cores. That is
fine for minimizing a loss of the tensor, but distances, norms and angles it computes are those of
the cores. For tangent vectors there is a fix: [the gauge](#tangent-vectors-as-flat-vectors).

### Stacked T3s

A stacked T3 flattens to one vector too, but core by core, with the stack axes inside each core.
The first 152 entries, one element's worth, are therefore not the first element of the stack.
Give `from_vector` the `stack_shape`. Without it, or with too small a one, the vector is longer than
the cores, and `from_vector` refuses it. `T3Tangent.from_vector` refuses a vector of the wrong length too.

```python
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
vs = xs.to_vector()
print(vs.shape, xs.data_size)

xs_again = t3t.TuckerTensorTrain.from_vector(vs, xs.shape, xs.tucker_ranks, xs.tt_ranks, stack_shape=(4,))
print(xs_again.corewise_equal(xs))

try:
    t3t.TuckerTensorTrain.from_vector(vs, xs.shape, xs.tucker_ranks, xs.tt_ranks)  # no stack_shape
except ValueError as e:
    print('ValueError:', e)
```

```text
(608,) 608
True
ValueError: TuckerTensorTrain.from_vector: x_flat has length 608; it needs length 152, one entry per core entry of this shape, these ranks and this stack.
```

For one row per stack element, flatten each core with the stack axes kept:

```python
rows = np.concatenate([c.reshape(4, -1) for c in xs.tucker_cores + xs.tt_cores], axis=1)
print(rows.shape, np.array_equal(rows[1], xs.unstack()[1].to_vector()))
```

```text
(4, 152) True
```

## Tangent vectors as flat vectors

Complete program: [outside_tools_tangent.py](../../examples/howdoi/outside_tools_tangent.py)

A tangent vector's flat vector holds its **coordinates** only. The frame is fixed, and
[`from_vector`](#t3toolbox.tangent_vectors.T3Tangent.from_vector) takes it back as an
argument. [`u.data_size`](#t3toolbox.tangent_vectors.T3Tangent.data_size) counts the frame
too:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame  # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # two gauged tangent vectors at x
w = t3t.MANIFOLD.randn(frame)
U, W = u.to_dense(), w.to_dense()

c = u.to_vector()
print(c.shape, u.data_size)

u_again = t3t.T3Tangent.from_vector(c, frame)
print(np.allclose(u_again.to_dense(), U))
```

```text
(152,) 390
True
```

`from_vector` copies, so an iterative solver may go on writing into the vector.

There are more coordinates than the tangent space has dimensions; the extra ones are the gauge
freedom ([How do I work with tangent vectors?](tangent_vectors.md#count-the-dimensions)):

```python
print(t3t.manifold.manifold_dim(x.structure), c.size)
```

```text
101 152
```

Several vectors at one frame, a [tangent stack](stacking.md#stacked-tangent-vectors) `K`, flatten like a stacked T3. Pass
`tangent_stack_shape` to rebuild them:

```python
us = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))
us_again = t3t.T3Tangent.from_vector(us.to_vector(), frame, tangent_stack_shape=(4,))
print(us.to_vector().shape, np.allclose(us_again.to_dense(), us.to_dense()))
```

```text
(608,) True
```

### The dot product is right for gauged vectors

At an orthogonal frame (every frame from `MANIFOLD.base_point` is one) and for **gauged** coordinates,
the dot product of two flat vectors is the inner product of the tangent vectors as tensors, and the
Euclidean norm is their norm. That is what makes flat tangent coordinates usable by a linear solver
or an optimizer:

```python
print(np.isclose(u.to_vector() @ w.to_vector(), np.sum(U * W)))
print(np.isclose(np.linalg.norm(u.to_vector()), np.linalg.norm(U)))
```

```text
True
True
```

Coordinates that are not gauged give a wrong number, silently: nothing checks a plain numpy dot.
[`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged) gauges them without changing the
tangent vector:

```python
g = t3t.MANIFOLD.randn(frame, entrywise=True)  # a tangent vector at x that is not gauged
G = g.to_dense()
print(np.isclose(u.to_vector() @ g.to_vector(), np.sum(U * G)))  # wrong

g_gauged = g.gauged()
print(np.isclose(u.to_vector() @ g_gauged.to_vector(), np.sum(U * G)))
```

```text
False
True
```

A vector rebuilt with `from_vector` is gauged only if its numbers came from gauged coordinates.
[The gauge](tangent_vectors.md#the-gauge) explains the conditions.

## A linear solve with scipy

Complete program: [outside_tools_scipy.py](../../examples/howdoi/outside_tools_scipy.py)

To solve a linear system on the tangent space with scipy, wrap the operator as a
`scipy.sparse.linalg.LinearOperator` on flat vectors: rebuild the tangent vector, apply the
operator, flatten the result. Here the operator multiplies by a positive tensor `a`, entrywise, and
projects back onto the tangent space with
[`MANIFOLD.project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient). The right-hand
side is the projection of a tensor `z`. (`cg` takes `rtol` from scipy 1.12; older versions call it
`tol`.)

```python
import numpy as np
import t3toolbox as t3t
from scipy.sparse.linalg import LinearOperator, cg

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
a = y * y + 1.0  # entries at least 1
z = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 2, 2), (1, 2, 2, 1))
A, Z = a.to_dense(), z.to_dense()

def matvec(c):
    u = t3t.T3Tangent.from_vector(c, frame)
    u_t3 = u.to_t3().squash_tails(*u.to_t3_boundaries())
    return t3t.MANIFOLD.project_ambient(frame, a * u_t3).to_vector()

b = t3t.MANIFOLD.project_ambient(frame, z).to_vector()
M = LinearOperator((b.size, b.size), matvec=matvec)
c, info = cg(M, b, rtol=1e-10)
u = t3t.T3Tangent.from_vector(c, frame)
print(info, u.is_gauged())
```

```text
0 True
```

The solution `u` makes the residual `a * u - z` orthogonal to the tangent space. Check it against
the dense tensors and a few tangent vectors:

```python
R = A * u.to_dense() - Z
for _ in range(3):
    V = t3t.MANIFOLD.randn(frame).to_dense()
    print(abs(np.sum(R * V)) < 1e-8 * np.linalg.norm(R) * np.linalg.norm(V))
```

```text
True
True
True
```

Conjugate gradients needs a symmetric positive definite operator. This one is symmetric only on
gauged coordinates, where the dot product is the inner product, and positive because `a` is. Its
output is always gauged, because it ends in `project_ambient`, so from a gauged right-hand side CG
stays in gauged coordinates. The same holds for any operator that ends in a `MANIFOLD` projection.
On coordinates that are not gauged, the symmetry fails:

```python
p = t3t.MANIFOLD.randn(frame).to_vector()  # gauged
q = t3t.MANIFOLD.randn(frame).to_vector()
r = t3t.MANIFOLD.randn(frame, entrywise=True).to_vector()  # not gauged
print(np.isclose(p @ matvec(q), q @ matvec(p)))
print(np.isclose(p @ matvec(r), r @ matvec(p)))
```

```text
True
False
```

A right-hand side that is not gauged is not in the range of the operator, and `cg` does not
converge (`info` is the iteration count). Gauge it first with
[`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged):

```python
g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
_, info = cg(M, g.to_vector(), rtol=1e-10, maxiter=300)
print(info)
_, info = cg(M, g.gauged().to_vector(), rtol=1e-10)
print(info)
```

```text
300
0
```

A starting guess `x0` that is not gauged still gives the right tensor, but its gauge part stays in
the answer's coordinates.

## Uniform objects

Complete program: [outside_tools_uniform.py](../../examples/howdoi/outside_tools_uniform.py)

The uniform layer has no flat-vector functions
([why](../uniform_ranks_and_varieties.md)).
Convert to ragged, flatten, and convert back to the same padded sizes. For a T3:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
ux, masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))

x = ut3.to_t3(ux, masks)
v = x.to_vector()
ux_again, masks_again = ut3.from_t3(
    t3t.TuckerTensorTrain.from_vector(v, x.shape, x.tucker_ranks, x.tt_ranks), N=ux.N, n=ux.n, r=ux.r)
print(v.shape, ux_again)
print(ut3.allclose(ux_again, ux, masks_again, masks))
```

```text
(152,) UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3)
True
```

For a tangent vector, flatten the ragged one and rebuild only the coordinates, padded to the sizes
of the frame, so the result is a tangent vector at the same uniform frame:

```python
p, masks = ut3.MANIFOLD.base_point(ux, masks)  # the masks of the frame
frame = p.frame
u, w = ut3.MANIFOLD.randn(frame, masks), ut3.MANIFOLD.randn(frame, masks)

c = ut3.to_t3tangent(u, masks).to_vector()
u_again, _ = ut3.from_t3tangent(
    t3t.T3Tangent.from_vector(c, ut3.to_t3frame(frame, masks)),
    N=frame.N, nD=frame.nD, nU=frame.nU, rL=frame.rL, rR=frame.rR)
print(ut3.tangent_allclose(u_again, u, masks))
print(np.isclose(c @ ut3.to_t3tangent(w, masks).to_vector(),
                 np.sum(ut3.tangent_to_dense(u, masks) * ut3.tangent_to_dense(w, masks))))
```

```text
True
True
```

A stacked uniform object converts to a tuple of ragged ones, one per element
([How do I convert between ragged and uniform representations?](ragged_uniform.md)). For jax and
optax, skip the flat vector: [the supercores are pytrees](#uniform-objects-leave-the-masks-out).

## Pytrees for jax

Complete program: [outside_tools_jax.py](../../examples/howdoi/outside_tools_jax.py)

Every class is a registered jax pytree, so `jax.tree_util` functions take the objects as they are
and return objects of the same class, and `jax.jit` compiles functions of them
([Jit-compile a function](numpy_jax.md#jit-compile-a-function)). The leaves of a T3 are its cores. Here a made-up gradient
`gx`, a T3 of the same shape and ranks, gives one gradient step:

```python
import numpy as np
import jax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
gx = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # stands in for a gradient

leaves = jax.tree_util.tree_leaves(x)
print([leaf.shape for leaf in leaves])

x_new = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, x, gx)
print(type(x_new).__name__, np.allclose(x_new.to_vector(), x.to_vector() - 0.1 * gx.to_vector()))
```

```text
[(3, 10), (5, 11), (2, 12), (1, 3, 3), (3, 5, 2), (2, 2, 1)]
TuckerTensorTrain True
```

The step is on the cores, like any optimizer's ([the dot-product caveat](#the-dot-product-of-two-vectors-is-not-the-inner-product)
applies). The gradient must have the same shape and ranks as `x`. jax checks only that the trees
have the same number of cores, so other ranks raise only when numpy cannot broadcast them, and a
rank of 1 broadcasts silently:

```python
g1 = t3t.TuckerTensorTrain.randn((10, 11, 12), (1, 5, 2), (1, 3, 2, 1))  # first Tucker rank 1
print(jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, x, g1).tucker_ranks)  # no error
```

```text
(3, 5, 2)
```

How to compute a gradient with `jax.grad` is a topic for another page.

`jax.flatten_util.ravel_pytree` also gives a flat vector, the same as `to_vector` for a T3, but as
a jax array, in float32 unless [64-bit mode](numpy_jax.md#float32-and-float64) is on:

```python
from jax.flatten_util import ravel_pytree

flat, unravel = ravel_pytree(x)
print(flat.dtype, np.allclose(flat, x.to_vector()), type(unravel(flat)).__name__)
```

```text
float32 True TuckerTensorTrain
```

For a tangent vector, ravel `u.coordinates`: `ravel_pytree(u)` includes the frame. For a uniform
object the raveled vector includes the padding.

### Tangent vectors: the frame is a leaf

A `T3Tangent`'s leaves are the frame's cores as well as the coordinates. A `tree_map` over two
tangent vectors therefore maps over their frames too, and moves the frame:

```python
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)
gu = t3t.MANIFOLD.randn(frame)  # stands in for a gradient
print(len(jax.tree_util.tree_leaves(u)), len(jax.tree_util.tree_leaves(u.coordinates)))

moved = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, u, gu)
print(bool(moved.frame.allclose(frame)))
```

```text
18 6
False
```

Map over the coordinates only, and put the result back on the frame:

```python
step = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, u.coordinates, gu.coordinates)
u_new = t3t.T3Tangent(frame, step)
print(np.allclose(u_new.to_dense(), u.to_dense() - 0.1 * gu.to_dense()), u_new.is_gauged())
```

```text
True True
```

### Uniform objects: leave the masks out

The leaves of the padded arrays are the supercores, and the shape is static. The masks are another object, so a `tree_map` over the arrays
does not meet them. The update acts on the padded
supercores and agrees with the ragged one:

```python
import t3toolbox.uniform as ut3

ux, masks = ut3.from_t3(x)
ugx, _ = ut3.from_t3(gx)  # the same ranks, so the same masks
print([leaf.shape for leaf in jax.tree_util.tree_leaves(ux)])

ux_new = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, ux, ugx)
print(type(ux_new).__name__, np.allclose(ut3.to_dense(ux_new, masks), x_new.to_dense()))
```

```text
[(3, 5, 12), (3, 3, 5, 3)]
UT3Supercores True
```

The masks are a pytree too, so that they can be an argument of a jitted function
([NumPy and JAX](numpy_jax.md#one-program-for-every-set-of-ranks)). Their leaves are boolean, and a step on them means nothing. It raises:

```python
try:
    jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, (ux, masks), (ugx, masks))
except ValueError:
    print('a step on the masks raises ValueError')
```

```text
a step on the masks raises ValueError
```

A tangent vector has six leaves, four frame supercores and two coordinate supercores; map over
`u.coordinates`, as on a `T3Tangent`.

### Raw data

The raw ragged data `x.data` is a plain nested tuple of arrays, already a pytree. So are the supercores of a uniform object,
`ux.supercores`, `u.coordinates` or the four of a frame. The raw masks, `masks.data`, and the shape stand beside them in a backend call; leave them out of
the map. Where one tuple holds all of it,
[`partition_static`](#t3toolbox.backend.base.common.partition_static) does the split: the arrays to map
over, and a skeleton that holds the rest (the shape, and masks that are numpy arrays) and is hashable, so it can be static under
`jit`. [`rebuild_static`](#t3toolbox.backend.base.common.rebuild_static) puts the tuple back together:

```python
from t3toolbox.backend.base.common import partition_static, rebuild_static

leaves, skeleton = partition_static((ux.supercores, ux.shape, masks.data))
gleaves, _ = partition_static((ugx.supercores, ugx.shape, masks.data))
print([leaf.shape for leaf in leaves])

stepped = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, leaves, gleaves)
cores, shape, _ = rebuild_static(stepped, skeleton)
print(shape, np.allclose(ut3.to_dense(ut3.UT3Supercores(*cores, shape), masks), x_new.to_dense()))
```

```text
[(3, 5, 12), (3, 3, 5, 3)]
(10, 11, 12) True
```

Without jax, the [`corewise`](#t3toolbox.backend.base.corewise) functions do the same arithmetic on any nested
tuple of arrays in numpy: `corewise_sub(x.data, corewise_scale(gx.data, 0.1))`.

## An optax step

Complete program: [outside_tools_optax.py](../../examples/howdoi/outside_tools_optax.py)

optax updates any pytree, so its optimizers take a T3 as the parameters and a T3 of the same
structure and ranks as the gradient ([other ranks may broadcast silently](#pytrees-for-jax)). The
result is a T3 with jax cores:

```python
import numpy as np
import optax
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
gx = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # stands in for a gradient

optimizer = optax.adam(1e-2)
state = optimizer.init(x)
updates, state = optimizer.update(gx, state, x)
x_new = optax.apply_updates(x, updates)
print(type(x_new).__name__, x_new.tucker_ranks, x_new.tt_ranks, x_new.contains_jax)
```

```text
TuckerTensorTrain (3, 5, 2) (1, 3, 2, 1) True
```

For a tangent vector, optimize its coordinates and keep the frame, [as above](#tangent-vectors-the-frame-is-a-leaf):

```python
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)
gu = t3t.MANIFOLD.randn(frame)  # stands in for a gradient

optimizer = optax.sgd(0.1)
state = optimizer.init(u.coordinates)
updates, state = optimizer.update(gu.coordinates, state, u.coordinates)
u_new = t3t.T3Tangent(frame, optax.apply_updates(u.coordinates, updates))
error = np.linalg.norm(u_new.to_dense() - (u.to_dense() - 0.1 * gu.to_dense()))
print(error < 1e-5 * np.linalg.norm(u.to_dense()))
```

```text
True
```

The new coordinates are jax float32 arrays, so compare in float32 terms:
[Float32 and jax](checking.md#float32-and-jax) gives the tolerances, including the `atol` that
`is_gauged` needs.

## Backend: ragged cores and coordinates

Complete program: [outside_tools_backend.py](../../examples/howdoi/outside_tools_backend.py)

[`t3_to_vector`](#t3toolbox.backend.algebra.t3_conversions.t3_to_vector) flattens any pair of core tuples,
so it serves the coordinates of a tangent vector too.
[`fv_coordinates_from_vector`](#t3toolbox.backend.algebra.fv_operations.fv_coordinates_from_vector) rebuilds
coordinates, as copies, from the shapes [`fv_coordinate_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_coordinate_shapes)
reads off the frame:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_operations, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_from_vector, t3_to_dense, t3_to_vector

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
shape, tucker_ranks, tt_ranks = (10, 11, 12), (3, 5, 2), (1, 3, 2, 1)

v = t3_to_vector(x)
x_again = t3_from_vector(v, shape, tucker_ranks, tt_ranks)
print(v.shape, np.allclose(t3_to_dense(x_again), t3_to_dense(x)))

point = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain(*x)).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates), gauged
w = t3t.MANIFOLD.randn(point).coordinates
U, W = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, w)

c = t3_to_vector(u)
u_again = fv_operations.fv_coordinates_from_vector(c, fv_operations.fv_coordinate_shapes(frame))
print(c.shape, np.allclose(tv_operations.tv_to_dense(frame, u_again), U))
print(np.isclose(c @ t3_to_vector(w), cw.corewise_dot(u, w)), np.isclose(c @ t3_to_vector(w), np.sum(U * W)))
```

```text
(152,) True
(152,) True
True True
```

`t3_from_vector` and `fv_coordinates_from_vector` take `stack_shape=` for stacked data; for
coordinates it is the whole stack `K + C`.

## Backend: uniform supercores

Complete program: [outside_tools_backend_uniform.py](../../examples/howdoi/outside_tools_backend_uniform.py)

Go through the ragged data with the conversions in
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions) and
[`ufv_conversions`](#t3toolbox.backend.algebra.ufv_conversions). Read the padded sizes off the supercores,
so that the round trip returns the same structure, and the ranks off the ragged cores:

```python
import numpy as np
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import fv_operations, ufv_conversions, ufv_masking, utv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_from_vector, t3_to_vector
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense, ut3_to_t3
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
ux, x_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
x, shape, masks = ux.supercores, ux.shape, x_masks.data

xr = ut3_to_t3(x, shape, masks)  # ragged cores
v = t3_to_vector(xr)
tucker_ranks = tuple(B.shape[-2] for B in xr[0])
tt_ranks = tuple(G.shape[-3] for G in xr[1]) + (xr[1][-1].shape[-1],)
n, N = x[0].shape[-2:]  # padded sizes
r = x[1].shape[-1]
x_again, _, masks_again = t3_to_ut3(t3_from_vector(v, shape, tucker_ranks, tt_ranks), N=N, n=n, r=r)

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

print(v.shape, np.allclose(dense(x_again, masks_again), dense(x, masks)))

p, p_masks = ut3.MANIFOLD.base_point(ux, x_masks)
frame, frame_masks = p.frame.supercores, p_masks.data    # frame: (down, up, left, right)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
u = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates   # (tucker_coordinates, tt_coordinates)

c = t3_to_vector(ufv_conversions.ut3coordinates_to_t3coordinates(u, shape, masks))
shapes = fv_operations.fv_coordinate_shapes(ufv_conversions.ut3frame_to_t3frame(frame, shape, frame_masks))
nU, N = u[0].shape[-2:]
rL, nD, rR = u[1].shape[-3:]
u_again = ufv_conversions.t3coordinates_to_ut3coordinates(
    fv_operations.fv_coordinates_from_vector(c, shapes), N=N, nD=nD, nU=nU, rL=rL, rR=rR)
dense_tangent = lambda u: utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, u, shape, frame_masks), shape)
print(c.shape, np.allclose(dense_tangent(u_again), dense_tangent(u)))
print(np.isclose(c @ c, utv_operations.utv_corewise_inner(u, u, shape, masks, 0)))  # 0: no stack axes
```

```text
(152,) True
(152,) True
True
```

## See also

- [How do I create a Tucker tensor train, read it back, and save it?](create.md): sizes and the cores.
- [How do I work with tangent vectors?](tangent_vectors.md): frames, the gauge, `project_ambient`.
- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md#corewise-arithmetic-is-not-tensor-arithmetic):
  corewise arithmetic.
- [How do I use NumPy or JAX arrays, and jit-compile my code?](numpy_jax.md): jax arrays, float64, and `jax.jit`.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md#float32-and-jax): float32 tolerances.
- [How do I work with stacked objects?](stacking.md#stacked-tangent-vectors): the frame stack and the tangent stack.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [Batching and stacking](../batching_and_stacking.md): the frame stack `C` and the tangent stack `K`.
- [Frames and coordinates](../frame_variations.md): how tangent vectors are stored, and the gauge.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_vector`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_vector),
[`from_vector`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_vector),
[`data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`inner`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner),
[`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal),
[`unstack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.unstack),
[`contains_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.contains_jax)

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`to_vector`](#t3toolbox.tangent_vectors.T3Tangent.to_vector),
[`from_vector`](#t3toolbox.tangent_vectors.T3Tangent.from_vector),
[`data_size`](#t3toolbox.tangent_vectors.T3Tangent.data_size),
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates),
[`is_gauged`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged),
[`coordinate_dot`](#t3toolbox.tangent_vectors.T3Tangent.coordinate_dot).
[`manifold_dim`](#t3toolbox.manifold.manifold_dim).

Geometries: [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD)
([`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient),
[`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged))

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3),
[`data_size`](#t3toolbox.uniform.tucker_tensor_train.data_size),
[`allclose`](#t3toolbox.uniform.tucker_tensor_train.allclose),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`to_t3tangent`](#t3toolbox.uniform.tangent_vectors.to_t3tangent),
[`from_t3tangent`](#t3toolbox.uniform.tangent_vectors.from_t3tangent),
[`to_t3frame`](#t3toolbox.uniform.tangent_vectors.to_t3frame),
[`tangent_coordinate_dot`](#t3toolbox.uniform.tangent_vectors.tangent_coordinate_dot),
[`tangent_allclose`](#t3toolbox.uniform.tangent_vectors.tangent_allclose),
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense),
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores),
[`UT3TangentSupercores`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores),
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks).
[`ut3.MANIFOLD`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry):
[`base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point),
[`randn`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn)

Backend: [`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions)
([`t3_to_vector`](#t3toolbox.backend.algebra.t3_conversions.t3_to_vector),
[`t3_from_vector`](#t3toolbox.backend.algebra.t3_conversions.t3_from_vector),
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense)),
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations)
([`fv_coordinate_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_coordinate_shapes),
[`fv_coordinates_from_vector`](#t3toolbox.backend.algebra.fv_operations.fv_coordinates_from_vector)),
[`tv_operations.tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense),
[`corewise`](#t3toolbox.backend.base.corewise)
([`corewise_dot`](#t3toolbox.backend.base.corewise.corewise_dot),
[`corewise_sub`](#t3toolbox.backend.base.corewise.corewise_sub),
[`corewise_scale`](#t3toolbox.backend.base.corewise.corewise_scale)),
[`common`](#t3toolbox.backend.base.common)
([`partition_static`](#t3toolbox.backend.base.common.partition_static),
[`rebuild_static`](#t3toolbox.backend.base.common.rebuild_static)),
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions)
([`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense)),
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking)
([`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks)),
[`ufv_conversions`](#t3toolbox.backend.algebra.ufv_conversions)
([`ut3coordinates_to_t3coordinates`](#t3toolbox.backend.algebra.ufv_conversions.ut3coordinates_to_t3coordinates),
[`t3coordinates_to_ut3coordinates`](#t3toolbox.backend.algebra.ufv_conversions.t3coordinates_to_ut3coordinates),
[`ut3frame_to_t3frame`](#t3toolbox.backend.algebra.ufv_conversions.ut3frame_to_t3frame)),
[`ufv_masking.ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks),
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations)
([`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner),
[`utv_to_dense`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense),
[`utv_apply_masks`](#t3toolbox.backend.algebra.utv_operations.utv_apply_masks))
