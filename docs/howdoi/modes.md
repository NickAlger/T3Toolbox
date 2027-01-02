# How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

[← All "How do I ...?" pages](index.md)

[`x.segment(a, b)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment) keeps the cores of
modes `a` to `b - 1`, [`TuckerTensorTrain.concatenate([x, y])`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.concatenate)
joins T3s end to end, and [`x.reverse()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.reverse)
reverses the mode order. These act on the cores, not on the tensor: a segment is a piece of the
train with its TT bonds left open where it was cut, and [segments join back](#split-and-join-again) into the
original exactly. Two T3s with boundary TT ranks 1 join into their
[outer product](#join-t3s-end-to-end).

- **Ragged**: `x`, `y`, `u` are objects.
- **Uniform**: `ut3` is `t3toolbox.uniform`. An object there is padded arrays, and its [masks](#t3toolbox.uniform.masks.UT3Masks) say which slots are real. These operations move slots and do not
  mix them, so they are methods of both, under one name: what is done to the arrays is done to the masks.
- **Backend**: `x`, `y`, `frame`, `v` are the raw arrays the objects hold (`.data`), and the
  operations are plain functions.

**Tucker tensor trains**

| To do | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|---|
| Take modes `a` to `b - 1` | [`x.segment(a, b)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment) | [`x.segment(a, b)`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.segment), [`masks.segment(a, b)`](#t3toolbox.uniform.masks.UT3Masks.segment) | [`t3_segment(x, a, b)`](#t3toolbox.backend.algebra.t3_operations.t3_segment) | [`ut3_segment(x, a, b)`](#t3toolbox.backend.algebra.ut3_operations.ut3_segment), [`ut3_segment_masks(masks, a, b)`](#t3toolbox.backend.algebra.ut3_masking.ut3_segment_masks) |
| Join end to end | [`TuckerTensorTrain.concatenate([x, y])`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.concatenate) | [`ut3.UT3Supercores.concatenate([x, y])`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.concatenate), [`ut3.UT3Masks.concatenate([masks, y_masks])`](#t3toolbox.uniform.masks.UT3Masks.concatenate) | [`t3_concatenate([x, y])`](#t3toolbox.backend.algebra.t3_operations.t3_concatenate) | [`ut3_concatenate([x, y])`](#t3toolbox.backend.algebra.ut3_operations.ut3_concatenate), [`ut3_concatenate_masks([masks, y_masks])`](#t3toolbox.backend.algebra.ut3_masking.ut3_concatenate_masks) |
| Reverse the mode order | [`x.reverse()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.reverse) | [`x.reverse()`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.reverse), [`masks.reverse()`](#t3toolbox.uniform.masks.UT3Masks.reverse) | `(x[0][::-1], `[`tt_reverse(x[1])`](#t3toolbox.backend.algebra.tt_operations.tt_reverse)`)` | [`ut3_reverse(x)`](#t3toolbox.backend.algebra.ut3_operations.ut3_reverse), [`ut3_reverse_masks(masks)`](#t3toolbox.backend.algebra.ut3_masking.ut3_reverse_masks) |
| Boundary TT ranks to 1 | [`x.squash_tails()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) | [`ut3.squash_tails(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.squash_tails) | [`t3_squash_tails(x)`](#t3toolbox.backend.algebra.t3_operations.t3_squash_tails) | [`ut3_squash_tails(ut3_apply_masks(x, shape, masks))`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails), [`ut3_squash_tails_masks(masks)`](#t3toolbox.backend.algebra.ut3_masking.ut3_squash_tails_masks) |

The library has no function to permute the modes, insert or fix a mode, or
take some of the indices of a mode; [Other changes to the modes](#other-changes-to-the-modes) shows
how to do each.

**Tangent vectors, frames and coordinates**

| To do | [Ragged](#tangent-vectors) | [Uniform](#tangent-vectors) | [Ragged backend](#ragged-frame-and-coordinates) | [Uniform backend](#uniform-frame-and-coordinates) |
|---|---|---|---|---|
| Reverse a frame | [`frame.reverse()`](#t3toolbox.tangent_vectors.T3Frame.reverse) | [`frame.reverse()`](#t3toolbox.uniform.tangent_vectors.UT3FrameSupercores.reverse), [`masks.reverse()`](#t3toolbox.uniform.masks.UT3FrameMasks.reverse) | [`fv_frame_reverse(frame)`](#t3toolbox.backend.algebra.fv_operations.fv_frame_reverse) | [`ufv_frame_reverse(frame)`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_reverse), [`ufv_frame_reverse_masks(frame_masks)`](#t3toolbox.backend.algebra.ufv_masking.ufv_frame_reverse_masks) |
| Reverse coordinates | [`coordinates.reverse()`](#t3toolbox.tangent_vectors.T3Tangent.reverse) | [`u.reverse()`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.reverse), with its frame | `(v[0][::-1], `[`tt_reverse(v[1])`](#t3toolbox.backend.algebra.tt_operations.tt_reverse)`)` | [`ufv_coordinates_reverse(v)`](#t3toolbox.backend.algebra.ufv_operations.ufv_coordinates_reverse) |
| Reverse a tangent vector | [`u.reverse()`](#t3toolbox.tangent_vectors.T3Tangent.reverse) | `u.reverse()`, `masks.reverse()` | both of the above | both of the above |
| Gauge it again | [`(u.reverse()).gauged()`](#t3toolbox.tangent_vectors.T3Tangent.gauged) | [`ut3.gauged(u, masks)`](#t3toolbox.uniform.tangent_vectors.gauged), with the reversed two | [`tv_oblique_gauge_projection(frame, v)`](#t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection) | [`utv_oblique_gauge_projection(frame, v, shape, frame_masks)`](#t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection) |
| Take a segment, or join | [`u.segment(a, b)`](#t3toolbox.tangent_vectors.T3Tangent.segment), [`T3Tangent.concatenate`](#t3toolbox.tangent_vectors.T3Tangent.concatenate) | [`u.segment(a, b)`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.segment), [`ut3.UT3TangentSupercores.concatenate`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.concatenate); the masks likewise | [`tv_segment(frame, v, a, b)`](#t3toolbox.backend.algebra.tv_operations.tv_segment), [`tv_concatenate`](#t3toolbox.backend.algebra.tv_operations.tv_concatenate) | [`utv_segment(frame, v, a, b)`](#t3toolbox.backend.algebra.utv_operations.utv_segment), [`utv_concatenate`](#t3toolbox.backend.algebra.utv_operations.utv_concatenate); the masks: [`ufv_segment_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_segment_masks), [`ufv_concatenate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_concatenate_masks) |

A reversed tangent vector is in the [mirror image of the library's gauge](#tangent-vectors), hence
the "gauge it again" row.
[`T3Weights`](#t3toolbox.experimental.weights.T3Weights.reverse) and
[`T3FrameWeights`](#t3toolbox.experimental.weights.T3FrameWeights.reverse) have `reverse` too
(ragged only); their `concatenate` is something else, the weights of a sum `x + y`.

## Tucker tensor trains

Complete program: [modes_t3.py](../../examples/howdoi/modes_t3.py)

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((13, 14), (4, 2), (1, 3, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results
```

### Take some of the modes

[`segment(a, b)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment) keeps the Tucker and
TT cores of modes `a` to `b - 1`, like a Python slice (negative indices count from the end). The
cores are not changed, so the segment's boundary TT ranks are the ranks of the bonds it was cut
at, not 1:

```python
s = x.segment(1, 3)  # modes 1 and 2
print(s.shape, s.tucker_ranks, s.tt_ranks)
print(x.segment(-1, 3).shape)  # the last mode
```

```text
(11, 12) (5, 2) (3, 2, 1)
(12,)
```

A segment is not a sub-tensor of `X`. It is a piece of the network with an open bond at each end:
[`to_dense(left_boundary='open', right_boundary='open')`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense)
keeps the bonds open, as a first and a last axis ([boundary legs](../boundary_legs.md)), and
contracting the pieces over them gives `X` back. Plain `to_dense()` sums over each open bond, which
is rarely what you want:

```python
L = x.segment(0, 1).to_dense(left_boundary='open', right_boundary='open')  # shape (1, 10, 3)
S = s.to_dense(left_boundary='open', right_boundary='open')                # shape (3, 11, 12, 1)
print(L.shape, S.shape)
print(np.allclose(np.einsum('aib,bjkc->ijk', L, S), X))
print(np.allclose(s.to_dense(), S.sum(axis=(0, -1))))
```

```text
(1, 10, 3) (3, 11, 12, 1)
True
True
```

### Join T3s end to end

[`TuckerTensorTrain.concatenate`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.concatenate)
takes a list of T3s and puts their cores one after the other. Two T3s with boundary TT ranks 1
join into their outer product, `Z[i, j, k, l, m] = X[i, j, k] * Y[l, m]`. No rank grows:

```python
z = t3t.TuckerTensorTrain.concatenate([x, y])
print(z.shape, z.tucker_ranks, z.tt_ranks)
print(np.allclose(z.to_dense(), np.multiply.outer(X, Y)))
```

```text
(10, 11, 12, 13, 14) (3, 5, 2, 4, 2) (1, 3, 2, 1, 3, 1)
True
```

A piece whose boundary TT rank is not 1 fits only next to a piece with the same TT rank at the
joint:

```python
try:
    t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), y])
except ValueError as e:
    print(e)
```

```text
t3_concatenate: xx[0] and xx[1] do not meet at their seam: the last TT rank of xx[0] is 3 and the first TT rank of xx[1] is 1.
```

### Split and join again

Segments that cover every mode join back into the original T3, core for core:

```python
pieces = [x.segment(0, 1), x.segment(1, 2), x.segment(2, 3)]
print([p.tt_ranks for p in pieces])
w = t3t.TuckerTensorTrain.concatenate(pieces)
print(w.tt_ranks, w.corewise_equal(x))
```

```text
[(1, 3), (3, 2), (2, 1)]
(1, 3, 2, 1) True
```

[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) sums the open bonds
away and sets the boundary TT ranks to 1. That keeps `to_dense()`, but the piece no longer fits
back:

```python
s1 = s.squash_tails()
print(s1.tt_ranks, np.allclose(s1.to_dense(), s.to_dense()))
print(np.allclose(t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), s]).to_dense(), X))
try:
    t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), s1])
except ValueError:
    print('the squashed piece does not fit')
```

```text
(1, 2, 1) True
True
the squashed piece does not fit
```

### Reverse the mode order

[`reverse`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.reverse) reverses the shape, the
Tucker ranks and the TT ranks, and the dense tensor's axes. Reversing twice gives the original
cores back:

```python
r = x.reverse()
print(r.shape, r.tucker_ranks, r.tt_ranks)
print(np.allclose(r.to_dense(), X.transpose(2, 1, 0)))
print(r.reverse().corewise_equal(x))
```

```text
(12, 11, 10) (2, 5, 3) (1, 2, 3, 1)
True
True
```

### Other changes to the modes

There is no function to permute the modes. A T3 stores its modes in a fixed order and
[`reverse`](#reverse-the-mode-order) is the only reordering; for a small tensor, go through the
dense array with
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense):

```python
p, _, _ = t3t.TuckerTensorTrain.t3svd_dense(X.transpose(1, 0, 2))
print(p.shape, np.allclose(p.to_dense(), X.transpose(1, 0, 2)))
```

```text
(11, 10, 12) True
```

To add a mode at either end, join a one-mode T3: the result is the outer product with a vector.
In the middle, the new mode's TT core must pass the bond through unchanged, so it is an identity
matrix of the bond's rank:

```python
v = np.random.randn(7)
e = t3t.TuckerTensorTrain.from_canonical([v[None, :]])  # one mode, all ranks 1
print(np.allclose(t3t.TuckerTensorTrain.concatenate([x, e]).to_dense(), np.multiply.outer(X, v)))

r1 = x.tt_ranks[1]
m = t3t.TuckerTensorTrain((v[None, :],), (np.eye(r1)[:, None, :],))  # TT ranks (r1, r1)
z = t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), m, x.segment(1, 3)])
print(z.shape, np.allclose(z.to_dense(), np.einsum('ijk,m->imjk', X, v)))
```

```text
True
(10, 7, 11, 12) True
```

To keep some of the indices of a mode (a sub-tensor), take those columns of its Tucker core. To fix
an index and drop the mode, keep one column and [sum over the mode](marginals.md#sum-over-modes),
which removes it:

```python
B = list(x.tucker_cores)
B[1] = B[1][:, 2:5]  # indices 2, 3, 4 of mode 1
print(np.allclose(t3t.TuckerTensorTrain(tuple(B), x.tt_cores).to_dense(), X[:, 2:5, :]))

B[1] = x.tucker_cores[1][:, 4:5]  # index 4 only; mode 1 now has size 1
f = t3t.TuckerTensorTrain(tuple(B), x.tt_cores).sum(axis=1)
print(f.shape, np.allclose(f.to_dense(), X[:, 4, :]))
```

```text
True
(10, 12) True
```

To pad a mode with zeros or cut it off at the end, use `resize`
([How do I change the ranks of a Tucker tensor train?](ranks.md#change-the-mode-sizes)).

### Stacked Tucker tensor trains

On a stacked T3 (a batch of T3s held in one object) the operations act on each element. The
stack shapes of joined T3s must be equal; there is no broadcasting:

```python
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
ys = t3t.TuckerTensorTrain.randn((13, 14), (4, 2), (1, 3, 1), stack_shape=(4,))
XS, YS = xs.to_dense(), ys.to_dense()  # shape (4, 10, 11, 12) and (4, 13, 14)

print(xs.segment(1, 3).stack_shape, xs.segment(1, 3).shape)
print(np.allclose(xs.reverse().to_dense(), XS.transpose(0, 3, 2, 1)))
zs = t3t.TuckerTensorTrain.concatenate([xs, ys])
print(np.allclose(zs.to_dense(), np.einsum('sijk,slm->sijklm', XS, YS)))
try:
    t3t.TuckerTensorTrain.concatenate([xs, y])  # y is not stacked
except ValueError:
    print('stack shapes differ')
```

```text
(4,) (11, 12)
True
True
stack shapes differ
```

## Uniform Tucker tensor trains

Complete program: [modes_uniform.py](../../examples/howdoi/modes_uniform.py)

Whatever is done to the arrays, do to the masks: [`segment`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.segment),
[`concatenate`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.concatenate) and [`reverse`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.reverse) are methods of both, on a
stack too. A segment keeps the padded sizes. The pieces of a join must have the same padded sizes
([`widened`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.widened) pads them), and the masks at each
seam must agree slot by slot ([Boundary legs](../boundary_legs.md#the-uniform-layer)):

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux, masks = ut3.from_t3(x)
print(np.allclose(ut3.to_dense(ux.reverse(), masks.reverse()), X.transpose(2, 1, 0)))

print(masks.segment(1, 3).tt_ranks)
w = ut3.UT3Supercores.concatenate([ux.segment(0, 1), ux.segment(1, 3)])
w_masks = ut3.UT3Masks.concatenate([masks.segment(0, 1), masks.segment(1, 3)])
print(ut3.allclose(w, ux, w_masks, masks))

uxs, s_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
print(uxs.segment(1, 3).stack_shape, s_masks.segment(1, 3).tt_ranks[:, 0])
```

```text
True
[3 2 1]
True
(4,) [3 2 1]
```

[`ut3.squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails) is a function of both, since it adds up the slots of a leg.

## Tangent vectors

Complete program: [modes_tangent.py](../../examples/howdoi/modes_tangent.py)

[`u.reverse()`](#t3toolbox.tangent_vectors.T3Tangent.reverse) reverses the frame and the coordinates. The
reversed frame is the frame at the reversed point, and the reversed vector is the same tangent
vector of the reversed T3:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.MANIFOLD.base_point(x)
frame = p.frame
u = t3t.MANIFOLD.randn(frame)
U = u.to_dense()

ur = u.reverse()
print(ur.frame.is_orthogonal(), p.reverse().to_t3().allclose(x.reverse()))  # at the frame of p.reverse()
print(np.allclose(ur.to_dense(), U.transpose(2, 1, 0)))
```

```text
True True
True
```

Its coordinates are in the mirror image of the library's [gauge](../frame_variations.md): each TT
coordinate but the first is orthogonal to the right core at its mode, instead of each but the last
to the left core. That gauge also makes the coordinate inner product equal the inner product of the
tensors, so the bare coordinate norm is right. But
[`is_gauged`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged) checks the library's gauge only.
The `MANIFOLD` inner product and norm gauge first, so they are right anyway. `to_dense`, `retract` and
`transport` need no gauge; the weighted norms, a coordinate dot with a gauged vector, and the
coordinates read as a covector (`T3Cotangent`, whose Riesz map is another vector) need the library's
own. [`gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged) puts it back in the
library's gauge without changing the tensor it represents:

```python
print(ur.is_gauged())
print(np.isclose(t3t.MANIFOLD.norm(ur), np.linalg.norm(U)), np.isclose(ur.coordinate_norm(), np.linalg.norm(U)))
print(np.allclose(t3t.MANIFOLD.riesz(t3t.T3Cotangent(ur.frame, ur.coordinates)).to_dense(), U.transpose(2, 1, 0)))

ug = ur.gauged()
print(ug.is_gauged(), np.allclose(ug.to_dense(), U.transpose(2, 1, 0)))
print(np.isclose(t3t.MANIFOLD.norm(ug), np.linalg.norm(U)))
```

```text
False
True True
False
True True
True
```

The same holds on the uniform layer, where the masks of the frame are reversed with the vector:

```python
import t3toolbox.uniform as ut3

up, masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
uu = ut3.MANIFOLD.randn(up.frame, masks)
uur, masks_r = uu.reverse(), masks.reverse()
print(np.allclose(ut3.tangent_to_dense(uur, masks_r), ut3.tangent_to_dense(uu, masks).transpose(2, 1, 0)), ut3.is_gauged(uur, masks_r))
uug = ut3.gauged(uur, masks_r)
print(ut3.is_gauged(uug, masks_r), ut3.tangent_allclose(uug, uur, masks_r))
```

```text
True False
True True
```

[`u.segment(a, b)`](#t3toolbox.tangent_vectors.T3Tangent.segment) is the piece of a tangent vector at a run of the modes: a tangent vector at the same piece of the
point. Pieces join back with [`T3Tangent.concatenate`](#t3toolbox.tangent_vectors.T3Tangent.concatenate):

```python
first, second = u.segment(0, 1), u.segment(1, 3)
print(first.shape, second.shape, t3t.T3Tangent.concatenate([first, second]).allclose(u))

uu_again = ut3.UT3TangentSupercores.concatenate([uu.segment(0, 1), uu.segment(1, 3)])
masks_again = ut3.UT3FrameMasks.concatenate([masks.segment(0, 1), masks.segment(1, 3)])
print(np.allclose(ut3.tangent_to_dense(uu_again, masks_again), ut3.tangent_to_dense(uu, masks)))
```

```text
(10,) (11, 12) True
True
```

To join a tangent vector to something else, such as a T3, convert it to a T3 with
[`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3) (uniform:
[`ut3.tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3)) first. Its two ends are closed by vectors of their own:
[How do I close the boundary legs of a tangent vector?](closing_tangents.md#split-a-tangent-vector-into-two-pieces)

## Backend: Tucker tensor trains

The frontend methods delegate to plain functions on the raw arrays. Where there is no function, a
slice of the core tuples or supercores does the job.

### Ragged cores

Complete program: [modes_backend_t3.py](../../examples/howdoi/modes_backend_t3.py)

A T3 is the pair `(tucker_cores, tt_cores)`.
[`t3_segment`](#t3toolbox.backend.algebra.t3_operations.t3_segment) also accepts `None` for either end, as
a slice does. A reversed T3 is the reversed Tucker cores with
[`tt_reverse`](#t3toolbox.backend.algebra.tt_operations.tt_reverse) of the TT cores:

```python
import numpy as np
from t3toolbox.backend.algebra import t3_constructors, t3_operations, tt_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3_constructors.t3_corewise_randn((13, 14), (4, 2), (1, 3, 1))
X, Y = t3_to_dense(x), t3_to_dense(y)

s = t3_operations.t3_segment(x, 1, None)  # modes 1 and 2
print([G.shape for G in s[1]])
print(np.allclose(t3_to_dense(t3_operations.t3_concatenate([x, y])), np.multiply.outer(X, Y)))
w = t3_operations.t3_concatenate([t3_operations.t3_segment(x, 0, 1), s])
print(np.allclose(t3_to_dense(w), X))

r = (x[0][::-1], tt_operations.tt_reverse(x[1]))
print(np.allclose(t3_to_dense(r), X.transpose(2, 1, 0)))
s1 = t3_operations.t3_squash_tails(s)
print([G.shape for G in s1[1]], np.allclose(t3_to_dense(s1), t3_to_dense(s)))
```

```text
[(3, 5, 2), (2, 2, 1)]
True
True
True
[(1, 5, 2), (2, 2, 1)] True
```

### Uniform supercores

Complete program: [modes_backend_uniform.py](../../examples/howdoi/modes_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`. The functions come in pairs, one for the supercores and one, its name ending in `_masks`, for the masks; do to the
shape what they do, with a slice or a sum of tuples. They work on a stack and keep the padded widths, which must be the same in the pieces of a join.

```python
import numpy as np
from t3toolbox.backend.algebra import t3_operations, ut3_constructors, ut3_conversions, ut3_masking, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x_shape, y_shape = (10, 11, 12), (9, 12)
x, x_masks = ut3_constructors.ut3_corewise_randn(x_shape, (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
y, y_masks = ut3_constructors.ut3_corewise_randn(y_shape, (5, 2), (1, 3, 1), stack_shape=(4,))
def dense(cores, shape, masks):  # the tensor of a uniform T3
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

X, Y = dense(x, x_shape, x_masks), dense(y, y_shape, y_masks)  # shape (4, 10, 11, 12) and (4, 9, 12)

s, s_shape, s_masks = ut3_operations.ut3_segment(x, 1, 3), x_shape[1:3], ut3_masking.ut3_segment_masks(x_masks, 1, 3)
print(s[0].shape, s[1].shape, s_shape)
print(s_masks[1].sum(axis=-1)[:, 0])  # the TT ranks of stack element 0: the open bonds are kept

x_reversed, reversed_masks = ut3_operations.ut3_reverse(x), ut3_masking.ut3_reverse_masks(x_masks)
print(np.allclose(dense(x_reversed, x_shape[::-1], reversed_masks), X.transpose(0, 3, 2, 1)))

squashed = ut3_operations.ut3_squash_tails(ut3_apply_masks(s, s_shape, s_masks))  # masked first: it sums over the legs
squashed_masks = ut3_masking.ut3_squash_tails_masks(s_masks)
print(squashed_masks[1].sum(axis=-1)[:, 0], np.allclose(dense(squashed, s_shape, squashed_masks), dense(s, s_shape, s_masks)))
```

```text
(2, 4, 5, 12) (2, 4, 3, 5, 3) (11, 12)
[3 2 1]
True
[1 2 1] True
```

A join concatenates the supercores, the shapes and the Tucker masks, and the TT masks without the
last row of `x`. The padded sizes `N`, `n`, `r` must be equal (here 12, 5 and 3), and so must the real
slots at the joint. Pieces of different padded sizes are widened first, with
[`ut3_widened(x, n=, r=, N=)`](#t3toolbox.backend.algebra.ut3_operations.ut3_widened) and
[`ut3_widened_masks(masks, n=, r=)`](#t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks):

```python
z, z_masks = ut3_operations.ut3_concatenate([x, y]), ut3_masking.ut3_concatenate_masks([x_masks, y_masks])
z_shape = x_shape + y_shape
print(z_shape, np.allclose(dense(z, z_shape, z_masks), np.einsum('sijk,slm->sijklm', X, Y)))
```

```text
(10, 11, 12, 9, 12) True
```

[`ut3_segment`](#t3toolbox.backend.algebra.ut3_operations.ut3_segment) and
[`ut3_concatenate`](#t3toolbox.backend.algebra.ut3_operations.ut3_concatenate) do the same to the
supercores, [`ut3_segment_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_segment_masks) and
[`ut3_concatenate_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_concatenate_masks) to the masks, with the
checks: a join raises when the padded sizes differ, and when the masks at a seam do.

## Backend: tangent vectors

A frame is `(down, up, left, right)` and coordinates are `(tucker_coordinates, tt_coordinates)`.
Reverse both, then gauge again: the reversed coordinates are in the
[mirrored gauge](#tangent-vectors). A reversed frame swaps the left and right cores as well as
reversing them (a left-orthogonal chain reversed is right-orthogonal), so it stays orthogonal with
no new sweep.

### Ragged frame and coordinates

Complete program: [modes_backend_tangent.py](../../examples/howdoi/modes_backend_tangent.py)

Ragged coordinates reverse like a T3's cores:

```python
import numpy as np
from t3toolbox.backend.algebra import fv_conversions, fv_operations, t3_constructors, tt_operations, tv_operations

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = fv_conversions.t3_orthogonal_representations(x)[0]
g = fv_operations.fv_coordinates_randn(fv_operations.fv_coordinate_shapes(frame))
v = tv_operations.tv_orthogonal_gauge_projection(frame, g)  # a gauged tangent vector
V = tv_operations.tv_to_dense(frame, v)

frame_r = fv_operations.fv_frame_reverse(frame)
v_r = (v[0][::-1], tt_operations.tt_reverse(v[1]))
print(fv_operations.fv_frame_orthogonality_residual(frame_r) < 1e-12)

v_g = tv_operations.tv_oblique_gauge_projection(frame_r, v_r)
print(tv_operations.tv_gauge_residual(frame_r, v_g) < 1e-12)
print(np.allclose(tv_operations.tv_to_dense(frame_r, v_g), V.transpose(2, 1, 0)))
```

```text
True
True
True
```

### Uniform frame and coordinates

Complete program: [modes_backend_uniform_tangent.py](../../examples/howdoi/modes_backend_uniform_tangent.py)

The uniform functions reverse the supercores and the frame's masks; the coordinates are read through the reversed
frame's:

```python
import numpy as np
from t3toolbox.backend.algebra import ufv_conversions, ufv_masking, ufv_operations, ut3_constructors, utv_operations

np.random.seed(0)
shape = (10, 11, 12)
cores, masks = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
frame, frame_masks, _ = ufv_conversions.ut3_orthogonal_representations(cores, shape, masks)
g = tuple(np.random.randn(*s) for s in ufv_operations.ufv_coordinate_shapes(frame))
v = utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks)  # a gauged tangent vector

def dense(frame, v, shape, frame_masks):  # the tensor of the vector v at frame
    return utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, v, shape, frame_masks), shape)

V = dense(frame, v, shape, frame_masks)

frame_r, shape_r = ufv_operations.ufv_frame_reverse(frame), shape[::-1]
masks_r = ufv_masking.ufv_frame_reverse_masks(frame_masks)
v_r = ufv_operations.ufv_coordinates_reverse(v)

v_g = utv_operations.utv_oblique_gauge_projection(frame_r, v_r, shape_r, masks_r)
print(utv_operations.utv_gauge_residual(frame_r, v_g, shape_r, masks_r) < 1e-12)
print(np.allclose(dense(frame_r, v_g, shape_r, masks_r), V.transpose(2, 1, 0)))
```

```text
True
True
```

## See also

- [Cutting and joining](../segments.md): what a cut and a join mean, for T3s, frames and tangent vectors.
- [How do I sum, average or marginalize over modes, or integrate against weights?](marginals.md): removing a mode by summing over it.
- [How do I change the ranks of a Tucker tensor train?](ranks.md#change-the-mode-sizes): padding or cutting a mode with
  `resize`.
- [How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?](tensor_trains.md#conventions): the order of the modes and the boundary ranks, when porting code.
- [How do I work with tangent vectors?](tangent_vectors.md#the-gauge): the gauge.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`segment`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment),
[`concatenate`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.concatenate),
[`reverse`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.reverse),
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal),
[`sum`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.sum),
[`from_canonical`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical),
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails),
[`allclose`](#t3toolbox.uniform.tucker_tensor_train.allclose),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`segment`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.segment),
[`concatenate`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.concatenate),
[`reverse`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.reverse),
[`widened`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.widened).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`segment`](#t3toolbox.uniform.masks.UT3Masks.segment),
[`concatenate`](#t3toolbox.uniform.masks.UT3Masks.concatenate),
[`reverse`](#t3toolbox.uniform.masks.UT3Masks.reverse),
[`tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks)

Weights: [`T3Weights.reverse`](#t3toolbox.experimental.weights.T3Weights.reverse),
[`T3FrameWeights.reverse`](#t3toolbox.experimental.weights.T3FrameWeights.reverse)

Tangent vectors: [`T3Tangent.reverse`](#t3toolbox.tangent_vectors.T3Tangent.reverse),
[`T3Tangent.is_gauged`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged),
[`T3Tangent.to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3),
[`T3Frame.reverse`](#t3toolbox.tangent_vectors.T3Frame.reverse),
[`T3BasePoint.reverse`](#t3toolbox.tangent_vectors.T3BasePoint.reverse),
[`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`MANIFOLD.norm`](#t3toolbox.manifold.ManifoldGeometry.norm),
[`MANIFOLD.riesz`](#t3toolbox.manifold.ManifoldGeometry.riesz),
[`T3Tangent.gauged`](#t3toolbox.tangent_vectors.T3Tangent.gauged),
[`unsafe`](#t3toolbox.safety.unsafe),
[`T3Tangent.segment`](#t3toolbox.tangent_vectors.T3Tangent.segment),
[`T3Tangent.concatenate`](#t3toolbox.tangent_vectors.T3Tangent.concatenate).
[`t3toolbox.uniform`](#t3toolbox.uniform):
[`gauged`](#t3toolbox.uniform.tangent_vectors.gauged),
[`is_gauged`](#t3toolbox.uniform.tangent_vectors.is_gauged),
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense),
[`tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3),
[`tangent_allclose`](#t3toolbox.uniform.tangent_vectors.tangent_allclose).
[`UT3TangentSupercores`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores):
[`reverse`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.reverse),
[`segment`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.segment),
[`concatenate`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.concatenate).
[`UT3FrameSupercores.reverse`](#t3toolbox.uniform.tangent_vectors.UT3FrameSupercores.reverse),
[`UT3FrameMasks`](#t3toolbox.uniform.masks.UT3FrameMasks):
[`reverse`](#t3toolbox.uniform.masks.UT3FrameMasks.reverse),
[`segment`](#t3toolbox.uniform.masks.UT3FrameMasks.segment),
[`concatenate`](#t3toolbox.uniform.masks.UT3FrameMasks.concatenate)

Backend, ragged. [`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`t3_segment`](#t3toolbox.backend.algebra.t3_operations.t3_segment),
[`t3_concatenate`](#t3toolbox.backend.algebra.t3_operations.t3_concatenate),
[`t3_squash_tails`](#t3toolbox.backend.algebra.t3_operations.t3_squash_tails).
[`tt_operations`](#t3toolbox.backend.algebra.tt_operations):
[`tt_reverse`](#t3toolbox.backend.algebra.tt_operations.tt_reverse).
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations):
[`fv_frame_reverse`](#t3toolbox.backend.algebra.fv_operations.fv_frame_reverse).
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_oblique_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection),
[`tv_gauge_residual`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual),
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3)

Backend, uniform. [`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_reverse`](#t3toolbox.backend.algebra.ut3_operations.ut3_reverse),
[`ut3_segment`](#t3toolbox.backend.algebra.ut3_operations.ut3_segment),
[`ut3_concatenate`](#t3toolbox.backend.algebra.ut3_operations.ut3_concatenate),
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails),
[`ut3_widened`](#t3toolbox.backend.algebra.ut3_operations.ut3_widened).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_reverse_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_reverse_masks),
[`ut3_segment_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_segment_masks),
[`ut3_concatenate_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_concatenate_masks),
[`ut3_widened_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations):
[`ufv_frame_reverse`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_reverse),
[`ufv_coordinates_reverse`](#t3toolbox.backend.algebra.ufv_operations.ufv_coordinates_reverse),
[`ufv_coordinate_shapes`](#t3toolbox.backend.algebra.ufv_operations.ufv_coordinate_shapes).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_oblique_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_oblique_gauge_projection),
[`utv_gauge_residual`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual),
[`utv_to_dense`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense),
[`utv_apply_masks`](#t3toolbox.backend.algebra.utv_operations.utv_apply_masks),
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3)
