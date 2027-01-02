# How do I work with stacked objects?

[← All "How do I ...?" pages](index.md)

A stacked object holds a batch of objects of one kind, with the same shape and ranks, in leading
axes of its arrays: every core has shape `stack_shape + (core shape)`. Make one with the
`stack_shape=` argument of a constructor, or join separate objects with `stack`. `unstack` splits
it back into nested tuples. Operations act on each element separately and return one result per
element.

Tangent vectors carry two stacks, and keeping them apart is the main thing to learn here. The
**frame stack** `C` is a batch of base points. The **tangent stack** `K` is a batch of vectors at
each base point. The coordinate cores carry both, in the order `K + C`.

The tables give every operation in every layer, and each column is run as a complete program in
the section its heading links to.

- **Ragged**: `x`, `u` are objects and `xx`, `tree` are nested tuples of objects.
- **Uniform**: `x`, `u` are padded arrays, `masks` says which of their slots are real (for `u`, those of the frame), and `ut3` is `t3toolbox.uniform`.
  `xx`, `mm` are nested tuples of the arrays and of the masks: what is done to one is done to the other.
- **Backend**: `x`, `u`, `frame` are the raw arrays the objects hold (`.data`), and `xx`, `tree`
  are nested tuples of them.

**Tucker tensor trains**

| To do | [Ragged](#stacked-tucker-tensor-trains) | [Uniform](#stacked-uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|---|
| Make a random stack | [`randn(..., stack_shape=(2, 3))`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn) | [`ut3.randn(..., stack_shape=(2, 3))`](#t3toolbox.uniform.tucker_tensor_train.randn) | [`t3_corewise_randn(..., stack_shape=(2, 3))`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn) | [`ut3_corewise_randn(..., stack_shape=(2, 3))`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn) |
| Read the stack shape | [`x.stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape) | [`x.stack_shape`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack_shape) | `x[0][0].shape[:-2]` | `x[0].shape[1:-2]` |
| Join a nested tuple of T3s | [`TuckerTensorTrain.stack(xx)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack) | [`ut3.UT3Supercores.stack(xx)`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack), [`ut3.UT3Masks.stack(mm)`](#t3toolbox.uniform.masks.UT3Masks.stack) | [`t3_stack(xx)`](#t3toolbox.backend.algebra.t3_operations.t3_stack) | [`ut3_stack(xx)`](#t3toolbox.backend.algebra.ut3_operations.ut3_stack) of the supercores, [`ut3_stack_masks(mm)`](#t3toolbox.backend.algebra.ut3_masking.ut3_stack_masks) of the masks |
| Split into a nested tuple | [`x.unstack()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.unstack) | [`x.unstack()`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.unstack), [`masks.unstack()`](#t3toolbox.uniform.masks.UT3Masks.unstack) | [`t3_unstack(x)`](#t3toolbox.backend.algebra.t3_operations.t3_unstack) | [`ut3_unstack(x)`](#t3toolbox.backend.algebra.ut3_operations.ut3_unstack), [`ut3_unstack_masks(masks)`](#t3toolbox.backend.algebra.ut3_masking.ut3_unstack_masks) |
| Sum the tensors over the stack (ranks grow) | [`x.sum_stack(axis=0)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum_stack) | [`x.direct_sum_stack(axis=0)`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum_stack), [`masks.direct_sum_stack(axis=0)`](#t3toolbox.uniform.masks.UT3Masks.direct_sum_stack) | [`t3_sum_stack(x, axis=0)`](#t3toolbox.backend.algebra.t3_linalg.t3_sum_stack) | [`ut3_direct_sum_stack`](#t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum_stack) of the supercores, [`ut3_direct_sum_stack_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_stack_masks) of the masks |
| Norm of each element | [`x.norm()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm) | [`ut3.norm(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.norm) | [`t3_norm(x)`](#t3toolbox.backend.algebra.t3_linalg.t3_norm) | [`ut3_norm(ut3_apply_masks(x, shape, masks), shape)`](#t3toolbox.backend.algebra.ut3_linalg.ut3_norm) |

**Tangent vectors**

| To do | [Ragged](#stacked-tangent-vectors) | [Uniform](#uniform-tangent-vectors) | [Ragged backend](#ragged-coordinates) | [Uniform backend](#uniform-coordinates) |
|---|---|---|---|---|
| Frame stack `C` | [`MANIFOLD.base_point(x).frame`](#t3toolbox.manifold.ManifoldGeometry.base_point) of a stacked `x` | [`ut3.MANIFOLD.base_point(x, x_masks)`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point) of a stacked `x` | `frame[0][0].shape[:-2]` | `frame[0].shape[1:-2]` |
| Tangent stack `K` at each frame | [`MANIFOLD.randn(frame, tangent_stack_shape=(4,))`](#t3toolbox.manifold.ManifoldGeometry.randn) | [`ut3.MANIFOLD.randn(frame, masks, (4,))`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn) | `u[0][0].shape[:-2]` is `K + C` | `u[0].shape[1:-2]` is `K + C` |
| Read the stack shapes | [`u.tangent_stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.tangent_stack_shape), [`u.frame_stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.frame_stack_shape), [`u.stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.stack_shape) | [`u.tangent_stack_shape`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.tangent_stack_shape), `u.frame.stack_shape`, [`u.stack_shape`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.stack_shape) | as above | as above |
| Split, join `K` | [`u.unstack_tangents()`](#t3toolbox.tangent_vectors.T3Tangent.unstack_tangents), [`T3Tangent.stack_tangents(tree)`](#t3toolbox.tangent_vectors.T3Tangent.stack_tangents) | [`u.unstack_tangents()`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.unstack_tangents), [`ut3.stack_tangents(tree, masks)`](#t3toolbox.uniform.tangent_vectors.stack_tangents) | [`tv_unstack_tangent_stack(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_unstack_tangent_stack), [`tv_stack_tangent_stack(tree)`](#t3toolbox.backend.algebra.tv_operations.tv_stack_tangent_stack) | [`utv_unstack_tangent_stack(frame, u)`](#t3toolbox.backend.algebra.utv_operations.utv_unstack_tangent_stack), [`utv_stack_tangent_stack(tree)`](#t3toolbox.backend.algebra.utv_operations.utv_stack_tangent_stack) |
| Split, join `C` | [`u.unstack_frame()`](#t3toolbox.tangent_vectors.T3Tangent.unstack_frame), [`T3Tangent.stack_frame(tree)`](#t3toolbox.tangent_vectors.T3Tangent.stack_frame) | [`u.unstack()`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.unstack), [`ut3.UT3TangentSupercores.stack(tree)`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.stack); `masks.unstack()`, `ut3.UT3FrameMasks.stack` | [`tv_unstack_frame_stack(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_unstack_frame_stack), [`tv_stack_frame_stack(tree)`](#t3toolbox.backend.algebra.tv_operations.tv_stack_frame_stack) | [`utv_unstack_frame_stack(frame, u)`](#t3toolbox.backend.algebra.utv_operations.utv_unstack_frame_stack), [`utv_stack_frame_stack(tree)`](#t3toolbox.backend.algebra.utv_operations.utv_stack_frame_stack); the masks: [`ufv_unstack_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_unstack_masks), [`ufv_stack_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_stack_masks) |
| Sum over `K` | [`u.sum_tangents()`](#t3toolbox.tangent_vectors.T3Tangent.sum_tangents) | [`u.sum_tangents()`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.sum_tangents) | [`corewise_stack_sum(u, None, len(K))`](#t3toolbox.backend.base.corewise.corewise_stack_sum) | [`utv_sum_tangent_stack(u, len(K))`](#t3toolbox.backend.algebra.utv_operations.utv_sum_tangent_stack) |
| Inner product of each element (gauged) | [`MANIFOLD.inner(u, v)`](#t3toolbox.manifold.ManifoldGeometry.inner) | [`ut3.MANIFOLD.inner(u, v, masks)`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.inner) | [`corewise_stack_dot(u, v, len(K + C))`](#t3toolbox.backend.base.corewise.corewise_stack_dot) | [`utv_corewise_inner(u, v, shape, masks, len(K + C))`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner), with `masks = ufv_coordinate_masks_over_stack(frame_masks, C, K + C)` |
| Norm of each element (gauged) | [`MANIFOLD.norm(u)`](#t3toolbox.manifold.ManifoldGeometry.norm) | [`ut3.MANIFOLD.norm(u, masks)`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.norm) | [`corewise_stack_norm(u, len(K + C))`](#t3toolbox.backend.base.corewise.corewise_stack_norm) | `utv_corewise_inner(u, u, shape, masks, len(K + C)) ** 0.5` |

The sections build up from the simplest case: [stacked T3s](#stacked-tucker-tensor-trains),
[uniform](#stacked-uniform-tucker-tensor-trains) ones, then
[tangent vectors](#stacked-tangent-vectors), then the backend for
[T3s](#backend-tucker-tensor-trains) and for [tangent vectors](#backend-tangent-vectors).

## Stacked Tucker tensor trains

Complete program: [stacking_t3.py](../../examples/howdoi/stacking_t3.py)

`stack_shape=(2, 3)` makes a 2 by 3 grid of independent random T3s. Every core, and the dense
tensor, gets the stack axes in front:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2, 3))
XS = xs.to_dense()  # dense copy, used only to check the results

print(xs.stack_shape, xs.tucker_ranks, xs.tt_ranks)
print([B.shape for B in xs.tucker_cores])
print([G.shape for G in xs.tt_cores])
print(XS.shape)
```

```text
(2, 3) (3, 5, 2) (1, 3, 2, 1)
[(2, 3, 3, 10), (2, 3, 5, 11), (2, 3, 2, 12)]
[(2, 3, 1, 3, 3), (2, 3, 3, 5, 2), (2, 3, 2, 2, 1)]
(2, 3, 10, 11, 12)
```

### Stack and unstack

[`unstack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.unstack) returns nested tuples shaped
like the stack, one tuple level per stack axis, so `[1][2]` is the element at stack index
`(1, 2)`. [`stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack) is the inverse:

```python
xx = xs.unstack()
print(len(xx), len(xx[0]), xx[1][2].stack_shape)
print(np.allclose(xx[1][2].to_dense(), XS[1, 2]))

ys = t3t.TuckerTensorTrain.stack(xx)
print(ys.stack_shape, np.allclose(ys.to_dense(), XS))

try:
    xs[1, 2]
except TypeError:
    print('xs[1, 2] raises TypeError')
```

```text
2 3 ()
True
(2, 3) True
xs[1, 2] raises TypeError
```

That is also how to batch T3s made separately. They must have the same ranks:

```python
a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ab = t3t.TuckerTensorTrain.stack((a, b))
print(ab.stack_shape, np.allclose(ab.to_dense()[1], b.to_dense()))

c = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 5, 2), (1, 3, 2, 1))  # other Tucker ranks
try:
    t3t.TuckerTensorTrain.stack((a, c))
except ValueError:
    print('stack raises ValueError')
```

```text
(2,) True
stack raises ValueError
```

To stack T3s of different ranks, pad them to common ranks first with
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize), which pads with zeros and
leaves the tensor unchanged:

```python
c_padded = c.resize(c.shape, a.tucker_ranks, a.tt_ranks)
ac = t3t.TuckerTensorTrain.stack((a, c_padded))
print(ac.tucker_ranks, np.allclose(ac.to_dense()[1], c.to_dense()))
```

```text
(3, 5, 2) True
```

A [uniform stack](#stacked-uniform-tucker-tensor-trains) keeps each element at its own ranks
instead.

### Slices and reshapes

For anything else, index or reshape the cores, [`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores) and
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores), and build a new T3 from them. Here, row 1 of the
stack, and the whole stack flattened to one axis:

```python
row = t3t.TuckerTensorTrain(tuple(B[1] for B in xs.tucker_cores),
                            tuple(G[1] for G in xs.tt_cores))
print(row.stack_shape, np.allclose(row.to_dense(), XS[1]))

flat = t3t.TuckerTensorTrain(tuple(B.reshape((6,) + B.shape[2:]) for B in xs.tucker_cores),
                             tuple(G.reshape((6,) + G.shape[2:]) for G in xs.tt_cores))
print(flat.stack_shape, np.allclose(flat.to_dense(), XS.reshape(6, 10, 11, 12)))
```

```text
(3,) True
(6,) True
```

### Operations act on each element

Arithmetic, `inner` and `norm` act element by element, and `inner` and `norm` return an array of
shape `stack_shape`. Two stacks must have equal stack shapes; they do not broadcast
([arithmetic on stacks](arithmetic.md#stacked-tucker-tensor-trains) shows both):

```python
print(xs.norm().shape, xs.inner(2 * xs).shape)
print(np.allclose(xs.norm(), np.linalg.norm(XS.reshape(2, 3, -1), axis=-1)))
```

```text
(2, 3) (2, 3)
True
```

Checks such as [`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose) also
return one answer per element; reduce with `.all()` for one verdict:

```python
same = xs.allclose(2 * xs - xs)
print(same.shape, bool(same.all()))
```

```text
(2, 3) True
```

`t3svd` on a stack takes rank caps but
[not tolerances](rounding.md#stacked-tucker-tensor-trains).

### Sum over the stack

[`sum_stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum_stack) adds the tensors of a
stack. It is a sum of `S` tensors, so the ranks grow `S`-fold, all but the two boundary
TT ranks ([boundary legs](../boundary_legs.md)). With `axis` it sums over those stack axes and keeps the
rest:

```python
s0 = xs.sum_stack(axis=0)
print(s0.stack_shape, s0.tucker_ranks, s0.tt_ranks)
print(np.allclose(s0.to_dense(), XS.sum(axis=0)))

s = xs.sum_stack()
print(s.stack_shape, s.tucker_ranks, s.tt_ranks)
print(np.allclose(s.to_dense(), XS.sum(axis=(0, 1))))
```

```text
(3,) (6, 10, 4) (1, 6, 4, 1)
True
() (18, 30, 12) (1, 18, 12, 1)
True
```

Round with [`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) afterwards.
[`sum_stack_corewise`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum_stack_corewise) sums
the core arrays instead, which keeps the ranks but does not sum the tensors:

```python
print(np.allclose(xs.sum_stack_corewise().to_dense(), XS.sum(axis=(0, 1))))
```

```text
False
```

## Stacked uniform Tucker tensor trains

Complete program: [stacking_uniform.py](../../examples/howdoi/stacking_uniform.py)

A uniform T3 holds its cores in two padded supercores, and its [masks](#t3toolbox.uniform.masks.UT3Masks), which say which slots are real, in another object. In all of them the
mode index comes first, then the stack axes. The supercores are
`(d,) + stack_shape + (n, N)` and `(d,) + stack_shape + (r, n, r)`.
[`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3) converts a
stacked T3 as a whole:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
uxs, s_masks = ut3.from_t3(xs)
print(uxs)
print(uxs.tucker_supercore.shape, uxs.tt_supercore.shape)
print(np.allclose(ut3.to_dense(uxs, s_masks), xs.to_dense()))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3, stack_shape=(2,))
(3, 2, 5, 12) (3, 2, 3, 5, 3)
True
```

### Ranks may vary across a uniform stack

The padding, not the ranks, must agree. So a uniform stack can batch T3s of different ranks: pad
them to the same widths `n` and `r` with `from_t3`, then stack the [arrays](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack) and the
[masks](#t3toolbox.uniform.masks.UT3Masks.stack). The ranks are arrays with one column per element:

```python
a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 4, 2), (1, 2, 2, 1))
ua, a_masks = ut3.from_t3(a)
ub, b_masks = ut3.from_t3(b, n=ua.n, r=ua.r)  # pad b like a
uab, masks = ut3.UT3Supercores.stack((ua, ub)), ut3.UT3Masks.stack((a_masks, b_masks))
print(uab)
print(masks.tucker_ranks.tolist(), masks.tt_ranks.tolist())
D = ut3.to_dense(uab, masks)
print(np.allclose(D[0], a.to_dense()), np.allclose(D[1], b.to_dense()))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3, stack_shape=(2,))
[[3, 2], [5, 4], [2, 2]] [[1, 1], [3, 2], [2, 2], [1, 1]]
True True
```

To draw random elements of different ranks directly, give
[`ut3.randn`](#t3toolbox.uniform.tucker_tensor_train.randn) arrays of ranks,
one column per element:

```python
tucker_ranks = np.array([[3, 2], [5, 4], [2, 2]])
tt_ranks = np.array([[1, 1], [3, 2], [2, 2], [1, 1]])
vab, v_masks = ut3.randn((10, 11, 12), tucker_ranks, tt_ranks, stack_shape=(2,))
print(vab, v_masks.tucker_ranks.tolist())
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3, stack_shape=(2,)) [[3, 2], [5, 4], [2, 2]]
```

Without the padding, `stack` raises:

```python
try:
    ut3.UT3Supercores.stack((ua, ut3.from_t3(b)[0]))
except ValueError:
    print('stack raises ValueError')
```

```text
stack raises ValueError
```

### Unstack, convert back and sum

[`unstack`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.unstack), of the arrays and of the masks, returns a nested tuple, each element at the same padded
sizes. [`ut3.to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3) of a stack
returns a nested tuple of ragged T3s, each at its own ranks, since one ragged stack cannot hold
different ranks:

```python
parts, part_masks = uab.unstack(), masks.unstack()
print(parts[1], part_masks[1].tucker_ranks)
ragged = ut3.to_t3(uab, masks)
print(type(ragged).__name__, ragged[1].tucker_ranks, ragged[1].tt_ranks)
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3) [2 4 2]
tuple (2, 4, 2) (1, 2, 2, 1)
```

[How do I convert between ragged and uniform representations?](ragged_uniform.md#stacked-tucker-tensor-trains)
shows how stacks convert.

Norms and inner products are per element, as for ragged stacks. The elements are added with
[`direct_sum_stack`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum_stack), which takes
`axis=` as the ragged `sum_stack` does, also where the ranks differ over the stack. It adds the boundary TT ranks too;
[`ut3.squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails) brings them back to 1
([arithmetic](arithmetic.md#uniform-tucker-tensor-trains)):

```python
print(ut3.norm(uab, masks).shape)

s, sum_masks = uab.direct_sum_stack(), masks.direct_sum_stack()
print(s, np.allclose(ut3.to_dense(s, sum_masks), D.sum(axis=0)))
print(sum_masks.tt_ranks, ut3.squash_tails(s, sum_masks)[1].tt_ranks)
print(uab.direct_sum_stack(axis=0).stack_shape)
```

```text
(2,)
UT3Supercores(shape=(10, 11, 12), N=12, n=10, r=6) True
[2 5 4 2] [1 5 4 1]
()
```

A stacked uniform
T3 cannot be `jax.vmap`ped over its stack;
[Batching and stacking](../batching_and_stacking.md#7-jax-pytrees-and-vmap--how-batching-meets-autodiff)
explains why and what to do instead, and [vmap and the stack](numpy_jax.md#vmap-and-the-stack)
shows the failure and the stack used in its place.

## Stacked tangent vectors

Complete program: [stacking_tangent.py](../../examples/howdoi/stacking_tangent.py)

A tangent vector is a frame (the base point) plus coordinates (the coordinates). The frame of a
stacked T3 is a stack of frames, the **frame stack** `C`. The `stack_shape` of
[`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn) adds a **tangent stack** `K`:
several vectors at each base point. The coordinate cores carry `K + C`, with `K` outermost; the
frame cores carry `C` only:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
frame = t3t.MANIFOLD.base_point(xs).frame                # C = (2,): two base points
u = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))  # K = (4,): four vectors at each
v = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))
U, V = u.to_dense(), v.to_dense()

print(u.tangent_stack_shape, u.frame_stack_shape, u.stack_shape)
print(frame.stack_shape, [V_i.shape for V_i in u.tucker_coordinates])
print(U.shape)
```

```text
(4,) (2,) (4, 2)
(2,) [(4, 2, 3, 10), (4, 2, 5, 11), (4, 2, 2, 12)]
(4, 2, 10, 11, 12)
```

So `U[k, c]` is vector `k` at base point `c`.

### Inner products and norms of each element

[`MANIFOLD.inner`](#t3toolbox.manifold.ManifoldGeometry.inner) and
[`MANIFOLD.norm`](#t3toolbox.manifold.ManifoldGeometry.norm) return an array of shape `K + C`:

```python
print(t3t.MANIFOLD.inner(u, v).shape, t3t.MANIFOLD.norm(u).shape)
print(np.allclose(t3t.MANIFOLD.inner(u, v), np.einsum('kcijl,kcijl->kc', U, V)))
```

```text
(4, 2) (4, 2)
True
```

Both stacks must match. A single vector at each base point (`K = ()`) does not broadcast against
four:

```python
w = t3t.MANIFOLD.randn(frame)
try:
    u + w
except ValueError:
    print(u.stack_shape, '+', w.stack_shape, 'raises ValueError')
```

```text
(4, 2) + (2,) raises ValueError
```

### Split and join the tangent stack

[`unstack_tangents`](#t3toolbox.tangent_vectors.T3Tangent.unstack_tangents) splits off `K`. The pieces
share one frame, so they can be added to each other.
[`stack_tangents`](#t3toolbox.tangent_vectors.T3Tangent.stack_tangents) joins vectors at one frame:

```python
uu = u.unstack_tangents()
print(len(uu), uu[0].stack_shape, uu[0].frame is uu[1].frame)
print(np.allclose((uu[0] + uu[1]).to_dense(), U[0] + U[1]))

u2 = t3t.T3Tangent.stack_tangents(uu)
print(u2.tangent_stack_shape, np.allclose(u2.to_dense(), U))
```

```text
4 (2,) True
True
(4,) True
```

[`sum_tangents`](#t3toolbox.tangent_vectors.T3Tangent.sum_tangents) adds the vectors of the tangent stack
and keeps the frame stack:

```python
s = u.sum_tangents()
print(s.tangent_stack_shape, s.frame_stack_shape, np.allclose(s.to_dense(), U.sum(axis=0)))
```

```text
() (2,) True
```

[`MANIFOLD.retract`](#t3toolbox.manifold.ManifoldGeometry.retract) of a stacked tangent vector
steps each base point along its own vector:

```python
x_new = t3t.MANIFOLD.retract(t3t.MANIFOLD.base_point(xs), 0.01 * s)
print(x_new.stack_shape, x_new.tucker_ranks)
```

```text
(2,) (3, 5, 2)
```

### Split and join the frame stack

[`unstack_frame`](#t3toolbox.tangent_vectors.T3Tangent.unstack_frame) splits off `C`: one tangent per base
point, each still carrying its `K` vectors. They live in different tangent spaces, so they cannot be
added, and `stack_tangents` refuses them.
[`stack_frame`](#t3toolbox.tangent_vectors.T3Tangent.stack_frame) joins them back:

```python
ff = u.unstack_frame()
print(len(ff), ff[1].tangent_stack_shape, ff[1].frame_stack_shape)
print(np.allclose(ff[1].to_dense(), U[:, 1]))

for expr in ['ff[0] + ff[1]', 't3t.T3Tangent.stack_tangents(ff)']:
    try:
        eval(expr)
    except ValueError:
        print(expr, 'raises ValueError')

u3 = t3t.T3Tangent.stack_frame(ff)
print(u3.stack_shape, np.allclose(u3.to_dense(), U))
```

```text
2 (4,) ()
True
ff[0] + ff[1] raises ValueError
t3t.T3Tangent.stack_tangents(ff) raises ValueError
(4, 2) True
```

`stack_frame` is also how to batch tangent vectors made at separate points:

```python
p0 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p1 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
t0 = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(p0).frame)
t1 = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(p1).frame)
tt = t3t.T3Tangent.stack_frame((t0, t1))
print(tt.tangent_stack_shape, tt.frame_stack_shape)
```

```text
() (2,)
```

### Uniform tangent vectors

Complete program: [stacking_uniform_tangent.py](../../examples/howdoi/stacking_uniform_tangent.py)

The coordinate supercores are `(d,) + K + C + (core shape)`, and the frame may stack base points of
different ranks. The masks are those of the frame, so they have the stack `C` and not `K`: splitting and joining `K` leaves them alone, and what is done to
`C` is done to them too:

```python
import numpy as np
import t3toolbox.uniform as ut3

np.random.seed(0)
tucker_ranks, tt_ranks = np.array([[3, 2], [5, 4], [2, 2]]), np.array([[1, 1], [3, 2], [2, 2], [1, 1]])  # one column per element
p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), tucker_ranks, tt_ranks, stack_shape=(2,)))    # C = (2,)
u = ut3.MANIFOLD.randn(p.frame, masks, (4,))                                                             # K = (4,)
U = ut3.tangent_to_dense(u, masks)

print(u.tangent_stack_shape, u.frame.stack_shape, u.stack_shape, masks.stack_shape)
print(u.tucker_coordinates.shape, U.shape)
print(np.allclose(ut3.MANIFOLD.norm(u, masks), np.linalg.norm(U.reshape(4, 2, -1), axis=-1)))

uu = u.unstack_tangents()  # over K
ff, mm = u.unstack(), masks.unstack()  # over C
print(len(uu), len(ff))
print(np.allclose(ut3.tangent_to_dense(ut3.stack_tangents(uu, masks), masks), U))
print(np.allclose(ut3.tangent_to_dense(ut3.UT3TangentSupercores.stack(ff), ut3.UT3FrameMasks.stack(mm)), U))
print(np.allclose(ut3.tangent_to_dense(u.sum_tangents(), masks), U.sum(axis=0)))
```

```text
(4,) (2,) (4, 2) (2,)
(3, 4, 2, 5, 12) (4, 2, 10, 11, 12)
True
4 2
True
True
True
```

## Backend: Tucker tensor trains

Every method above delegates to a plain function on raw arrays. The general tool underneath is
[`t3toolbox.backend.algebra.stacking`](#t3toolbox.backend.algebra.stacking): its
[`stack`](#t3toolbox.backend.algebra.stacking.stack) and [`unstack`](#t3toolbox.backend.algebra.stacking.unstack)
move between a nested tuple of trees of arrays and one tree of stacked arrays, at array axes you
choose.

### Ragged cores

Complete program: [stacking_backend_t3.py](../../examples/howdoi/stacking_backend_t3.py)

The functions are in [`t3_operations`](#t3toolbox.backend.algebra.t3_operations) and
[`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):

```python
import numpy as np
from t3toolbox.backend.algebra import stacking, t3_linalg, t3_operations
from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
xs = t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2, 3))
XS = t3_to_dense(xs)
print(xs[0][0].shape[:-2], XS.shape)  # the stack shape, from a Tucker core

xx = t3_operations.t3_unstack(xs)
print(np.allclose(t3_to_dense(xx[1][2]), XS[1, 2]))
print(np.allclose(t3_to_dense(t3_operations.t3_stack(xx)), XS))

xx = stacking.unstack(xs, axes=(0, 1))  # the same, with the axes explicit
print(np.allclose(t3_to_dense(stacking.stack(xx, axes=(0, 1))), XS))

print(t3_linalg.t3_norm(xs).shape, t3_linalg.t3_inner_product(xs, xs).shape)
s = t3_linalg.t3_sum_stack(xs, axis=1)
print(np.allclose(t3_to_dense(s), XS.sum(axis=1)))
```

```text
(2, 3) (2, 3, 10, 11, 12)
True
True
True
(2, 3) (2, 3)
True
```

[`t3toolbox.backend.base.corewise`](#t3toolbox.backend.base.corewise), the arithmetic on core arrays, needs the number of
stack axes to keep them: [`corewise_dot`](#t3toolbox.backend.base.corewise.corewise_dot) and
[`corewise_norm`](#t3toolbox.backend.base.corewise.corewise_norm) sum over every axis, stack axes included, while
[`corewise_stack_dot`](#t3toolbox.backend.base.corewise.corewise_stack_dot) and
[`corewise_stack_norm`](#t3toolbox.backend.base.corewise.corewise_stack_norm) keep the first `n_stack` axes:

```python
import t3toolbox.backend.base.corewise as cw

print(np.ndim(cw.corewise_dot(xs, xs)), cw.corewise_stack_dot(xs, xs, 2).shape)
print(np.isclose(cw.corewise_stack_dot(xs, xs, 2).sum(), cw.corewise_dot(xs, xs)))
print(cw.corewise_stack_norm(xs, 2).shape)
```

```text
0 (2, 3)
True
(2, 3)
```

### Uniform supercores

Complete program: [stacking_backend_uniform.py](../../examples/howdoi/stacking_backend_uniform.py)

The functions are in [`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations) and
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg). The stack axes start at axis 1 of the supercores and
of the masks. The supercores are stacked and unstacked by one function, and the
masks by its twin in [`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):

```python
import numpy as np
from t3toolbox.backend.algebra import ut3_constructors, ut3_linalg, ut3_masking, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
shape = (10, 11, 12)
xs, masks = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
tucker_supercore, tt_supercore = xs

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

XS = dense(xs, masks)
print(tucker_supercore.shape[1:-2], tucker_supercore.shape, tt_supercore.shape)

xx = ut3_operations.ut3_unstack(xs)  # the two supercores of each element
mm = ut3_masking.ut3_unstack_masks(masks)
print(len(xx), np.allclose(dense(xx[1], mm[1]), XS[1]))
back = ut3_operations.ut3_stack(xx)
print(np.allclose(dense(back, ut3_masking.ut3_stack_masks(mm)), XS))

print(ut3_linalg.ut3_norm(ut3_apply_masks(xs, shape, masks), shape).shape)
s, s_masks = ut3_linalg.ut3_direct_sum_stack(xs), ut3_masking.ut3_direct_sum_stack_masks(masks)
print(np.allclose(dense(s, s_masks), XS.sum(axis=0)))
closed = ut3_operations.ut3_squash_tails(ut3_apply_masks(s, shape, s_masks))
closed_masks = ut3_masking.ut3_squash_tails_masks(s_masks)
print(s_masks[1].sum(axis=-1), closed_masks[1].sum(axis=-1), np.allclose(dense(closed, closed_masks), dense(s, s_masks)))
```

```text
(2,) (3, 2, 5, 12) (3, 2, 3, 5, 3)
2 True
True
(2,)
True
[2 6 4 2] [1 6 4 1] True
```

The TT ranks of the sum, read from its mask, are `S` times the original, the two boundary ranks too, until
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails) closes them.

## Backend: tangent vectors

The frame carries the frame stack `C` and the coordinates carry `K + C`. The backend recovers the
split by comparing the two, so the split functions take the frame as well.

### Ragged coordinates

Complete program: [stacking_backend_tangent.py](../../examples/howdoi/stacking_backend_tangent.py)

The functions are in [`tv_operations`](#t3toolbox.backend.algebra.tv_operations), and the per-element sum,
dot product and norm are the `corewise_stack_*` functions:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import tv_operations

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
point = t3t.MANIFOLD.base_point(xs).frame
frame = point.data                                                 # stack C = (2,)
u = t3t.MANIFOLD.randn(point, tangent_stack_shape=(4,)).coordinates   # stack K + C = (4, 2)
v = t3t.MANIFOLD.randn(point, tangent_stack_shape=(4,)).coordinates
U, V = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, v)
print(frame[0][0].shape[:-2], u[0][0].shape[:-2], U.shape)

uu = tv_operations.tv_unstack_tangent_stack(frame, u)  # K-shaped tree of coordinates
print(len(uu), np.allclose(tv_operations.tv_to_dense(frame, uu[3]), U[3]))
print(np.allclose(tv_operations.tv_to_dense(frame, tv_operations.tv_stack_tangent_stack(uu)), U))

ff = tv_operations.tv_unstack_frame_stack(frame, u)    # C-shaped tree of (frame, coordinates) pairs
frame_1, u_1 = ff[1]
print(len(ff), np.allclose(tv_operations.tv_to_dense(frame_1, u_1), U[:, 1]))
frame_back, u_back = tv_operations.tv_stack_frame_stack(ff)
print(np.allclose(tv_operations.tv_to_dense(frame_back, u_back), U))

s = cw.corewise_stack_sum(u, None, 1)  # sum over K, which has 1 axis
print(np.allclose(tv_operations.tv_to_dense(frame, s), U.sum(axis=0)))
print(np.allclose(cw.corewise_stack_dot(u, v, 2), np.einsum('kcijl,kcijl->kc', U, V)))
print(cw.corewise_stack_norm(u, 2).shape)
```

```text
(2,) (4, 2) (4, 2, 10, 11, 12)
4 True
True
2 True
True
True
True
(4, 2)
```

### Uniform coordinates

Complete program: [stacking_backend_uniform_tangent.py](../../examples/howdoi/stacking_backend_uniform_tangent.py)

The functions are in [`utv_operations`](#t3toolbox.backend.algebra.utv_operations). The stack axes start at
axis 1 of the supercores. The coordinates are two supercores, read through the frame's masks; a reduction that
takes no frame takes those masks over the whole stack `K + C`
([`ufv_coordinate_masks_over_stack`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks_over_stack)):

```python
import numpy as np
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import ufv_masking, utv_operations

np.random.seed(0)
p, p_masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,)))
frame, shape, frame_masks = p.frame.supercores, p.shape, p_masks.data        # stack C = (2,)
u = ut3.MANIFOLD.randn(p.frame, p_masks, (4,)).coordinates                   # stack K + C = (4, 2)
masks = ufv_masking.ufv_coordinate_masks_over_stack(frame_masks, (2,), (4, 2))  # the frame's, over K + C


def dense(frame, u, frame_masks=frame_masks):  # the tensors of the vectors u at frame
    return utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, u, shape, frame_masks), shape)


U = dense(frame, u)
print(frame[0].shape[1:-2], u[0].shape[1:-2], U.shape)

uu = utv_operations.utv_unstack_tangent_stack(frame, u)
print(len(uu), np.allclose(dense(frame, utv_operations.utv_stack_tangent_stack(uu)), U))

ff = utv_operations.utv_unstack_frame_stack(frame, u)
mm = ufv_masking.ufv_unstack_masks(frame_masks)
frame_1, u_1 = ff[1]
print(len(ff), np.allclose(dense(frame_1, u_1, mm[1]), U[:, 1]))
print(np.allclose(dense(*utv_operations.utv_stack_frame_stack(ff), ufv_masking.ufv_stack_masks(mm)), U))

s = utv_operations.utv_sum_tangent_stack(u, 1)  # sum over K, which has 1 axis
print(np.allclose(dense(frame, s), U.sum(axis=0)))
print(np.allclose(utv_operations.utv_corewise_inner(u, u, shape, masks, 2), np.einsum('kcijl,kcijl->kc', U, U)))
```

```text
(2,) (4, 2) (4, 2, 10, 11, 12)
4 True
2 True
True
True
True
```

## See also

- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md#stacked-tucker-tensor-trains): operations on stacks, element by element.
- [How do I round a Tucker tensor train with t3svd?](rounding.md#stacked-tucker-tensor-trains): rounding a stack with `t3svd`.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md#stacked-tucker-tensor-trains): how stacks convert.
- [How do I use NumPy or JAX arrays, and jit-compile my code?](numpy_jax.md#vmap-and-the-stack): `jax.vmap` and the stack.
- [How do I fix a shape or rank error?](errors.md#combine-two-t3s): the errors stacks raise.
- [Batching and stacking](../batching_and_stacking.md): the full reference for stack axes, including
  the probe stack of the sampling operations and `jax.vmap`.
- [Uniform ranks and varieties](../uniform_ranks_and_varieties.md): why ranks may vary across a
  uniform stack.
- [Frames and coordinates](../frame_variations.md): how tangent vectors are stored.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack),
[`unstack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.unstack),
[`inner`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.inner),
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm),
[`sum_stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum_stack),
[`sum_stack_corewise`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum_stack_corewise),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`norm`](#t3toolbox.uniform.tucker_tensor_train.norm),
[`squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`stack`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack),
[`unstack`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.unstack),
[`direct_sum_stack`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.direct_sum_stack),
[`stack_shape`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack_shape).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`stack`](#t3toolbox.uniform.masks.UT3Masks.stack),
[`unstack`](#t3toolbox.uniform.masks.UT3Masks.unstack),
[`direct_sum_stack`](#t3toolbox.uniform.masks.UT3Masks.direct_sum_stack),
[`tucker_ranks`](#t3toolbox.uniform.masks.UT3Masks.tucker_ranks),
[`tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks)

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`tangent_stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.tangent_stack_shape),
[`frame_stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.frame_stack_shape),
[`stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.stack_shape),
[`unstack_tangents`](#t3toolbox.tangent_vectors.T3Tangent.unstack_tangents),
[`stack_tangents`](#t3toolbox.tangent_vectors.T3Tangent.stack_tangents),
[`unstack_frame`](#t3toolbox.tangent_vectors.T3Tangent.unstack_frame),
[`stack_frame`](#t3toolbox.tangent_vectors.T3Tangent.stack_frame),
[`sum_tangents`](#t3toolbox.tangent_vectors.T3Tangent.sum_tangents),
[`to_dense`](#t3toolbox.tangent_vectors.T3Tangent.to_dense),
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`stack_tangents`](#t3toolbox.uniform.tangent_vectors.stack_tangents),
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense).
[`UT3TangentSupercores`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores):
[`tangent_stack_shape`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.tangent_stack_shape),
[`stack_shape`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.stack_shape),
[`unstack_tangents`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.unstack_tangents),
[`unstack`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.unstack),
[`stack`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.stack),
[`sum_tangents`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.sum_tangents).
[`UT3FrameMasks`](#t3toolbox.uniform.masks.UT3FrameMasks):
[`stack`](#t3toolbox.uniform.masks.UT3FrameMasks.stack),
[`unstack`](#t3toolbox.uniform.masks.UT3FrameMasks.unstack).
[`ut3.MANIFOLD`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry):
[`base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point),
[`randn`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn),
[`norm`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.norm)

Geometries. [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`inner`](#t3toolbox.manifold.ManifoldGeometry.inner),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm),
[`retract`](#t3toolbox.manifold.ManifoldGeometry.retract).
[`T3Frame`](#t3toolbox.tangent_vectors.T3Frame):
[`stack_shape`](#t3toolbox.tangent_vectors.T3Frame.stack_shape)

Backend, ragged T3s. [`stacking`](#t3toolbox.backend.algebra.stacking):
[`stack`](#t3toolbox.backend.algebra.stacking.stack),
[`unstack`](#t3toolbox.backend.algebra.stacking.unstack).
[`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`t3_stack`](#t3toolbox.backend.algebra.t3_operations.t3_stack),
[`t3_unstack`](#t3toolbox.backend.algebra.t3_operations.t3_unstack).
[`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):
[`t3_sum_stack`](#t3toolbox.backend.algebra.t3_linalg.t3_sum_stack),
[`t3_norm`](#t3toolbox.backend.algebra.t3_linalg.t3_norm),
[`t3_inner_product`](#t3toolbox.backend.algebra.t3_linalg.t3_inner_product).
[`t3_corewise_randn`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn),
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense)

Backend, uniform T3s. [`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_stack`](#t3toolbox.backend.algebra.ut3_operations.ut3_stack),
[`ut3_unstack`](#t3toolbox.backend.algebra.ut3_operations.ut3_unstack),
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_direct_sum_stack_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_stack_masks),
[`ut3_stack_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_stack_masks),
[`ut3_unstack_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_unstack_masks).
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg):
[`ut3_direct_sum_stack`](#t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum_stack),
[`ut3_norm`](#t3toolbox.backend.algebra.ut3_linalg.ut3_norm).
[`ut3_corewise_randn`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense)

Backend, tangent vectors. [`corewise`](#t3toolbox.backend.base.corewise):
[`corewise_dot`](#t3toolbox.backend.base.corewise.corewise_dot),
[`corewise_norm`](#t3toolbox.backend.base.corewise.corewise_norm),
[`corewise_stack_dot`](#t3toolbox.backend.base.corewise.corewise_stack_dot),
[`corewise_stack_norm`](#t3toolbox.backend.base.corewise.corewise_stack_norm),
[`corewise_stack_sum`](#t3toolbox.backend.base.corewise.corewise_stack_sum).
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_unstack_tangent_stack`](#t3toolbox.backend.algebra.tv_operations.tv_unstack_tangent_stack),
[`tv_stack_tangent_stack`](#t3toolbox.backend.algebra.tv_operations.tv_stack_tangent_stack),
[`tv_unstack_frame_stack`](#t3toolbox.backend.algebra.tv_operations.tv_unstack_frame_stack),
[`tv_stack_frame_stack`](#t3toolbox.backend.algebra.tv_operations.tv_stack_frame_stack),
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_unstack_tangent_stack`](#t3toolbox.backend.algebra.utv_operations.utv_unstack_tangent_stack),
[`utv_stack_tangent_stack`](#t3toolbox.backend.algebra.utv_operations.utv_stack_tangent_stack),
[`utv_unstack_frame_stack`](#t3toolbox.backend.algebra.utv_operations.utv_unstack_frame_stack),
[`utv_stack_frame_stack`](#t3toolbox.backend.algebra.utv_operations.utv_stack_frame_stack),
[`utv_sum_tangent_stack`](#t3toolbox.backend.algebra.utv_operations.utv_sum_tangent_stack),
[`utv_corewise_inner`](#t3toolbox.backend.algebra.utv_operations.utv_corewise_inner),
[`utv_to_dense`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense),
[`utv_apply_masks`](#t3toolbox.backend.algebra.utv_operations.utv_apply_masks)
