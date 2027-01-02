# How do I change the ranks of a Tucker tensor train?

[← All "How do I ...?" pages](index.md)

To raise the ranks without changing the tensor, call
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize): it pads the cores with zeros.
To lower them, round with `t3svd` ([Rounding](rounding.md)); `resize` to smaller ranks cuts the
cores off and changes the tensor. To choose the ranks, the library tells you the
[minimal ranks](#choose-the-ranks) of a structure, its size and manifold dimension, and which
ranks the data can use next. If you work with tangent vectors at the grown point,
[`T3BasePoint.augmented`](#frames-for-a-grown-point) gives it a frame that keeps the old one.

The tables give each operation in each layer, and each column is run as a complete program in the
section its heading links to. Ragged: `x` is a `TuckerTensorTrain`. Uniform: `x` is the padded arrays and
`masks` says which slots are real, and `ut3` is `t3toolbox.uniform`.
`n` and `r` are the new Tucker and TT ranks. Backend: `x` is the raw data (`.data`); on the
uniform backend it is the supercores alone, with `shape` and the masks beside it.

| To do | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|---|
| Raise the ranks, same tensor | [`x.resize(x.shape, n, r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize) | [`ut3.apply_masks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.apply_masks), read through [`masks.augmented(n, r)`](#t3toolbox.uniform.masks.UT3Masks.augmented) | [`tucker_change_core_shapes`](#t3toolbox.backend.algebra.t3_operations.tucker_change_core_shapes) and [`tt_change_core_shapes`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes) | [`ut3_apply_masks(x, shape, masks)`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks), read through [`ut3_augment_masks(masks, n, r)`](#t3toolbox.backend.algebra.ut3_masking.ut3_augment_masks) |
| Change the mode sizes | `x.resize(new_shape, n, r)` | none; convert to ragged and back | `tucker_change_core_shapes(tucker_cores, new_shape, n)` | round trip: [`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3), the ragged cell, [`t3_to_ut3(x, n=, r=)`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) |
| Widen the padding only | none: ragged cores have no padding | [`x.widened(n=8, r=6)`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.widened), [`masks.widened(n=8, r=6)`](#t3toolbox.uniform.masks.UT3Masks.widened) | none: ragged cores have no padding | [`ut3_widened(x, 8, 6)`](#t3toolbox.backend.algebra.ut3_operations.ut3_widened), [`ut3_widened_masks(masks, 8, 6)`](#t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks) |
| Drop padding, for smaller arrays | none | [`x.narrowed(n=5, r=3)`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.narrowed), [`masks.narrowed(n=5, r=3)`](#t3toolbox.uniform.masks.UT3Masks.narrowed) | none | [`ut3_narrowed(x, masks, 5, 3)`](#t3toolbox.backend.algebra.ut3_operations.ut3_narrowed) |
| Lower the ranks | [`x.t3svd(max_tucker_ranks=n, max_tt_ranks=r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd), see [Rounding](rounding.md) | [`ut3.t3svd(x, masks, max_tucker_ranks=n, max_tt_ranks=r)`](#t3toolbox.uniform.tucker_tensor_train.t3svd) | [`t3svd(x, ...)`](#t3toolbox.backend.algebra.t3_svd.t3svd) | [`ut3svd(x, shape, masks, ...)`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) |
| Minimal ranks of a structure | [`TuckerTensorTrain.get_minimal_ranks(shape, n, r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.get_minimal_ranks), [`x.minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks), [`x.has_minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks) | [`ut3.minimal_ranks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.minimal_ranks), [`ut3.has_minimal_ranks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.has_minimal_ranks) | [`compute_minimal_ranks(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks) | `compute_minimal_ranks(shape, n, r)`, rank arrays |
| What a structure costs | [`x.data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size), [`manifold_dim(x.structure)`](#t3toolbox.manifold.manifold_dim) | [`ut3.data_size(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.data_size), padding not counted; [`ut3.tangent_space_dimension(frame, frame_masks)`](#t3toolbox.uniform.tangent_vectors.tangent_space_dimension) | [`t3_core_shapes(shape, n, r)`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes), [`compute_manifold_dim(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_manifold_dim) | `compute_manifold_dim(shape, n[:, k], r[:, k])`, one call per stack element `k` |
| Every rank plus `p` | [`x.oversampled_ranks(p)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.oversampled_ranks) | [`ut3.oversampled_ranks(x, masks, p)`](#t3toolbox.uniform.tucker_tensor_train.oversampled_ranks) | [`oversampled_ranks(shape, n, r, p)`](#t3toolbox.backend.algebra.ranks.oversampled_ranks) | `oversampled_ranks(shape, n, r, p)`, rank arrays |
| Which ranks to raise next | [`x.continuation_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks), unstacked only | [`ut3.continuation_ranks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks), unstacked only | [`compute_continuation_ranks(shape, ss_tucker, ss_tt)`](#t3toolbox.backend.algebra.ranks.compute_continuation_ranks), [`edge_condition_numbers(ss_tucker, ss_tt)`](#t3toolbox.backend.algebra.ranks.edge_condition_numbers) | [`ut3_continuation_ranks(x, shape, masks)`](#t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks) |

In the uniform backend, `n` and `r` are the rank arrays read from the masks.

A frame at the grown point, for tangent vectors there (`x_old` is the point before `resize`):

| To do | [Ragged](#frames-for-a-grown-point) | [Uniform](#uniform-frames) | [Ragged backend](#ragged-frame-data) | [Uniform backend](#uniform-frame-data) |
|---|---|---|---|---|
| A frame that keeps the old one | [`T3BasePoint.augmented(x_old, n, r)`](#t3toolbox.tangent_vectors.T3BasePoint.augmented) | [`ut3.augmented_base_point(x, masks, n, r, widths)`](#t3toolbox.uniform.augmented_frames.augmented_base_point) | [`fv_augment_frame(old_frame, *target)`](#t3toolbox.backend.algebra.augmented_frames.fv_augment_frame), `target` the ranks of a frame: [`compute_orthogonal_representation_ranks(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_orthogonal_representation_ranks) | [`ufv_augment_frame(old_frame, shape, old_masks, new_masks)`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augment_frame), `new_masks` from [`ufv_augment_masks`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augment_masks) |
| Its new directions aligned with a tensor | [`fv_aligned_augmented_frame(old_frame, n, r, hint, hint_values)`](#t3toolbox.tangent_vectors.fv_aligned_augmented_frame) | [`ut3.aligned_augmented_frame`](#t3toolbox.uniform.augmented_frames.aligned_augmented_frame) | [`fv_aligned_augmented_frame(old_frame, *target, hint, hint_values)`](#t3toolbox.backend.algebra.augmented_frames.fv_aligned_augmented_frame) | [`ufv_aligned_augmented_frame(old_frame, shape, old_masks, *target, *widths, hint, hint_values)`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_aligned_augmented_frame) |
| Start from the zero tensor | `x_old = TuckerTensorTrain.zeros(shape, (0, 0, 0), (1, 0, 0, 1))`; its frame `MANIFOLD.base_point(x_old).frame` | `x, masks = ut3.zeros(shape, (0, 0, 0), (1, 0, 0, 1))`, then `ut3.augmented_base_point` | [`fv_empty_frame(shape)`](#t3toolbox.backend.algebra.augmented_frames.fv_empty_frame) | [`ufv_empty_frame(shape, N)`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_empty_frame) |

## Tucker tensor trains

Complete program: [ranks_t3.py](../../examples/howdoi/ranks_t3.py)

### Raise the ranks

[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize) takes the new shape, Tucker
ranks and TT ranks, and pads every core with zeros. The tensor does not change:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results

x0 = x.resize(x.shape, (4, 6, 3), (1, 4, 3, 1))
print(x0.ranks, np.allclose(x0.to_dense(), X))
print(x0.has_minimal_ranks())
```

```text
((4, 6, 3), (1, 4, 3, 1)) True
True
```

Not every rank can be used. Each rank is limited by the ranks around it: a Tucker rank `n[i]` by
its mode size and by `r[i] * r[i+1]`, a TT rank `r[i]` by `r[i-1] * n[i-1]` and by
`n[i] * r[i+1]`. `resize` gives you the ranks you ask for, so check
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks). Here
`r[2]` cannot exceed `n[2] * r[3] = 3 * 1`:

```python
x_big = x.resize(x.shape, (4, 6, 3), (1, 4, 5, 1))
print(x_big.has_minimal_ranks(), x_big.minimal_ranks())
```

```text
False ((4, 6, 3), (1, 4, 3, 1))
```

The extra rank does not change the tensor, but it stores numbers that do nothing;
[`t3svd`](rounding.md#round-losslessly) removes it. For T3s whose Tucker factors are tied across
modes, pass `sharing=` to keep each group's factor one array
([Shared Tucker factors](../sharing.md);
[Ranks with shared factors](shared_factors.md#ranks-with-shared-factors)).

### Change the mode sizes

The first argument of `resize` is the shape. A larger mode size pads the tensor with zeros along
that mode; a smaller one cuts it off:

```python
x_wide = x.resize((12, 11, 12), x.tucker_ranks, x.tt_ranks)
print(x_wide.shape, np.allclose(x_wide.to_dense()[:10], X), np.allclose(x_wide.to_dense()[10:], 0))

x_short = x.resize((8, 11, 12), x.tucker_ranks, x.tt_ranks)
print(np.allclose(x_short.to_dense(), X[:8]))
```

```text
(12, 11, 12) True True
True
```

### Lower the ranks

`resize` to smaller ranks cuts off the trailing rows and columns of the cores, which changes the
tensor and throws away an arbitrary part of it. Round with [`t3svd`](rounding.md) instead, which
keeps the best part (then see [minimal ranks after a cap](rounding.md#minimal-ranks-after-a-cap)):

```python
x_cut = x.resize(x.shape, (2, 4, 2), (1, 2, 2, 1))
x_round, _, _ = x.t3svd(max_tucker_ranks=(2, 4, 2), max_tt_ranks=(1, 2, 2, 1))
err = lambda y: np.linalg.norm(y.to_dense() - X)
print(x_cut.ranks == x_round.ranks, err(x_round) < err(x_cut))
```

```text
True True
```

### Choose the ranks

[`get_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.get_minimal_ranks) gives the
ranks any T3 with a given structure can actually use, without building one. A structure's cost is
its number of stored numbers,
[`data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size), and its number of
degrees of freedom, [`manifold_dim`](#t3toolbox.manifold.manifold_dim), which is smaller because
the cores are not unique:

```python
print(t3t.TuckerTensorTrain.get_minimal_ranks((10, 11, 12), (20, 20, 20), (1, 50, 50, 1)))

print(x.data_size, t3m.manifold_dim(x.structure))
print(x0.data_size, t3m.manifold_dim(x0.structure))
```

```text
((10, 11, 12), (1, 10, 12, 1))
152 101
239 153
```

[`oversampled_ranks(p)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.oversampled_ranks) adds
`p` to every Tucker rank and interior TT rank, then caps the result at the minimal ranks:

```python
print(x.oversampled_ranks(1))
print(x.oversampled_ranks(10))
```

```text
((4, 6, 3), (1, 4, 3, 1))
((10, 11, 12), (1, 10, 12, 1))
```

When you fit a tensor from data and do not know its ranks, raise them gradually, where the data
can use them.
[`continuation_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks) proposes
the next ranks from the singular values of each edge: it raises only edges that are well
conditioned compared with the worst one. Here the Tucker edge of mode 0 and TT bond 1 are already
ill conditioned, so they stay:

```python
i, j, k = np.ogrid[0:10, 0:11, 0:12]
T = 1.0 / (1 + 0.05 * i + j + 8 * k)  # decays at very different rates along each mode
y, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, max_tucker_ranks=3, max_tt_ranks=3)

print(y.ranks)
print(y.continuation_ranks())
print(y.continuation_ranks(max_grow=1))  # raise one edge at a time
```

```text
((3, 3, 3), (1, 3, 3, 1))
((3, 4, 4), (1, 3, 4, 1))
((3, 4, 3), (1, 3, 3, 1))
```

If no edge stands out, every edge grows by one, as far as the minimal ranks allow. It returns the current ranks only when nothing can
or should grow: the structure is full, or every edge is too ill conditioned (`kappa_guard`). Then
raise the ranks with `resize`.
[Rank continuation](../rank_continuation.md) explains the rule, its options and the loop around it.

### Stacked Tucker tensor trains

`resize` acts on every element of a stack.
`continuation_ranks` raises, because the elements could need different ranks; unstack first:

```python
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
xs0 = xs.resize(xs.shape, (4, 6, 3), (1, 4, 3, 1))
print(xs0.stack_shape, xs0.ranks, np.allclose(xs0.to_dense(), xs.to_dense()))

try:
    xs.continuation_ranks()
except ValueError:
    print('continuation_ranks on a stack raises ValueError')
```

```text
(2,) ((4, 6, 3), (1, 4, 3, 1)) True
continuation_ranks on a stack raises ValueError
```

`resize` is also how to [stack T3s of different ranks](stacking.md#stack-and-unstack).

## Uniform Tucker tensor trains

Complete program: [ranks_uniform.py](../../examples/howdoi/ranks_uniform.py)

A uniform T3 is two objects: the padded arrays, and the [masks](#t3toolbox.uniform.masks.UT3Masks) that say which of their slots are real. So it has
two kinds of size. The padded sizes `n` and `r` are the sizes of the arrays; the ranks are the numbers of real slots, and may be
smaller. Widening the padding, or dropping it again, leaves the ranks and the tensor alone. It is done to the arrays and to the masks:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

ux, masks = ut3.from_t3(x)
print(ux)
uw, w_masks = ux.widened(n=8, r=6), masks.widened(n=8, r=6)  # or ut3.from_t3(x, n=8, r=6)
print(uw)
print(w_masks.tucker_ranks, w_masks.tt_ranks, np.allclose(ut3.to_dense(uw, w_masks), X))
un, n_masks = uw.narrowed(n=5, r=3), w_masks.narrowed(n=5, r=3)  # the masks raise if a real slot would be dropped
print(un)
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3)
UT3Supercores(shape=(10, 11, 12), N=12, n=8, r=6)
[3 5 2] [1 3 2 1] True
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3)
```

To raise the ranks, make more slots real. [`masks.augmented`](#t3toolbox.uniform.masks.UT3Masks.augmented) gives the masks with the new ranks: on every edge the new
slots follow the last real one. Set the padding of the arrays to zero first, with [`ut3.apply_masks`](#t3toolbox.uniform.tucker_tensor_train.apply_masks) and the
old masks. Then the new slots hold zeros, and the tensor stays. Without it, what the padding held becomes part of the tensor, with no error:

```python
uy = ut3.apply_masks(uw, w_masks)  # zeros in the padding
y_masks = w_masks.augmented((4, 6, 3), (1, 4, 3, 1))
print(uy)
print(y_masks.tucker_ranks, y_masks.tt_ranks, np.allclose(ut3.to_dense(uy, y_masks), X))

try:
    masks.augmented((4, 6, 3), (1, 4, 3, 1))
except ValueError:
    print('no room for the new slots: ValueError')  # widen first, or give augmented the new sizes, n= and r=
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=8, r=6)
[4 6 3] [1 4 3 1] True
no room for the new slots: ValueError
```

The arrays keep their sizes, so a jitted function that takes the masks as an argument is not compiled again for the new ranks
([NumPy and JAX](numpy_jax.md#one-program-for-every-set-of-ranks)). For another pattern of slots, make the masks yourself.

The rank queries return arrays, one column per stack element, since the ranks of a uniform stack
may differ:

```python
print(ut3.minimal_ranks(uy, y_masks), ut3.has_minimal_ranks(uy, y_masks))
print(ut3.oversampled_ranks(uy, y_masks, 1))
```

```text
(array([4, 6, 3]), array([1, 4, 3, 1])) True
(array([5, 7, 4]), array([1, 5, 4, 1]))
```

For the ranks to raise next, call [`ut3.continuation_ranks`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks). Do not pass the singular values of
`ut3.t3svd` to the backend
[`compute_continuation_ranks`](#t3toolbox.backend.algebra.ranks.compute_continuation_ranks): they are
padded, and it reads the ranks from their lengths, so it returns wrong ranks without an error.

## Frames for a grown point

Complete program: [ranks_frames.py](../../examples/howdoi/ranks_frames.py)

A tangent vector lives on a frame: orthonormal cores at the point (see
[Tangent vectors](tangent_vectors.md)). After `resize`, the new rank slots of the point are zero,
so a frame there must choose its new directions, and the tangent space depends on that choice.
[`T3BasePoint.augmented(x_old, n, r)`](#t3toolbox.tangent_vectors.T3BasePoint.augmented) reduces
`x_old` to minimal ranks (the same tensor), keeps its frame in the leading slots of every store, and
fills the new slots with a seeded orthonormal completion (`seed=`; the same on every call, whatever
the state of `np.random`). It returns `x_old` zero-padded, at that frame:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m
from t3toolbox.tangent_vectors import ambient_to_cotangent, fv_aligned_augmented_frame

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))  # a target
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))  # an approximation of y
n, r = (4, 6, 3), (1, 4, 3, 1)
x0 = x.resize(x.shape, n, r)

P = t3t.T3BasePoint.augmented(x, n, r)
F = P.frame
print(F.down_ranks, F.left_ranks, F.is_orthogonal())
print(P.to_t3().allclose(x0))

old = t3m.MANIFOLD.base_point(x).frame
print(np.array_equal(F.down_tucker_cores[0][:3], old.down_tucker_cores[0]))  # the old frame, bitwise

u = t3m.MANIFOLD.randn(F)
print(F.tangent_space_dimension() == t3m.manifold_dim(x0.structure))
```

```text
(4, 6, 3) (1, 4, 3, 1) True
True
True
True
```

`MANIFOLD.base_point(x0).frame` is a valid frame too, but its new directions are whatever the SVD of the zero
slots produces.

### Align the new directions with a tensor

[`fv_aligned_augmented_frame(old_frame, n, r, hint, hint_values)`](#t3toolbox.tangent_vectors.fv_aligned_augmented_frame)
starts from the frame `T3BasePoint.augmented` builds and turns the new directions toward a **hint**: a
covector that should be large on the tangent space. It takes the frame of `x_old`, and
`hint_values(frame, hint)`, the covector at a frame. A tensor `z`, a T3 or a dense array, stands for the covector
`v -> <v, z>`, and [`ambient_to_cotangent`](#t3toolbox.tangent_vectors.ambient_to_cotangent) is its `hint_values`. A natural hint is the residual of the approximation. The returned
frame's tangent space holds much more of it:

```python
hint = y - x  # a T3, or a dense array of the same shape
Fa, movements = fv_aligned_augmented_frame(old, n, r, hint, ambient_to_cotangent)
print(Fa.down_ranks, Fa.is_orthogonal())

captured = lambda frame, h: float(t3m.MANIFOLD.norm(t3m.MANIFOLD.project_ambient(frame, h)))  # norm of the projection
print(captured(Fa, hint) > 1.5 * captured(F, hint))
```

```text
(4, 6, 3) True
True
```

The alignment is a fixed-point iteration, and `movements` holds how far each pass turned the new
directions. By default 8 passes look at the tensor at ranks larger by 5, and a last one cuts to the ranks asked for;
`max_passes` above 9 goes on from there, until two passes in a row move less than `tol` (0.05). [The aligned augmented frame](../aligned_augmented_frame.md) explains the
method, its schedule, and what the fixed point does and does not guarantee.

`x_old` may have more rank than its tensor needs: its frame is taken as it is, and the old block has its own ranks. The new ranks
must be at least those, and ranks that a manifold has; reduce `x_old` with `t3svd` first if they are not. Asked for ranks that no
manifold has, `augmented` and the alignment use the nearest ones below and warn.

### Start from the zero tensor

The zero tensor at Tucker ranks 0 has an empty frame. Give it as the old frame to build a frame at
any ranks from scratch, here aligned with the target `y`:

```python
zero = t3t.TuckerTensorTrain.zeros((10, 11, 12), (0, 0, 0), (1, 0, 0, 1))
Fz, _ = fv_aligned_augmented_frame(t3m.MANIFOLD.base_point(zero).frame, n, r, y, ambient_to_cotangent)
print(Fz.down_ranks, Fz.is_orthogonal())
print(captured(Fz, y) > 1.5 * captured(t3t.T3BasePoint.augmented(zero, n, r).frame, y))
```

```text
(4, 6, 3) True
True
```

In a fit the hint is the gradient of the misfit, which the transpose of the sampling map gives as a covector: `fitting.augmented_start` builds the start, the old
point at an aligned frame, and `newton_cg(start_base_point=...)` starts from it; see
[Rank continuation](../rank_continuation.md#the-start-frame-after-a-rank-increase).

### Uniform frames

Complete program: [ranks_uniform_frames.py](../../examples/howdoi/ranks_uniform_frames.py)

In `t3toolbox.uniform` the functions take the widths of the frame they return. Those of the grown point's frame,
[`ufv_frame_widths(N, n, r)`](#t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths) of its padded
sizes, let it stand in for that frame without new shapes.
[`augmented_base_point`](#t3toolbox.uniform.augmented_frames.augmented_base_point) returns the old point at a frame with random new directions, and its masks.

The hint of [`aligned_augmented_frame`](#t3toolbox.uniform.augmented_frames.aligned_augmented_frame)
is given by `hint_values(frame, masks, hint)`. Of the gradient of a misfit that is what the transpose of the sampling map
returns at a frame. Here the misfit is that of `x` to samples of `y`:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
n, r = (4, 6, 3), (1, 4, 3, 1)
ux, masks = ut3.from_t3(x)
widths = ufv_frame_widths(ux.N, max(n), max(r))

p, p_masks = ut3.augmented_base_point(ux, masks, n, r, widths)
print(p_masks.down_mask.sum(axis=-1), p_masks.frame_left_mask.sum(axis=-1), ut3.frame_is_orthogonal(p.frame, p_masks))

ww = [np.random.randn(500, N) for N in x.shape]
samples = ut3.PackedVectors.pack(ww)
residual = x.apply(ww) - y.apply(ww)

def hint_values(frame, masks, hint):  # the gradient of |residual|^2 / 2 at a frame
    samples, residual = hint
    return ut3.tangent_apply_transpose(frame, samples, residual, masks)

hint = samples, residual
old, old_masks = ut3.MANIFOLD.base_point(ux, masks)
frame, frame_masks, movements = ut3.aligned_augmented_frame(old.frame, old_masks, n, r, hint, hint_values, widths)
print(frame.nD, frame.rL, ut3.frame_is_orthogonal(frame, frame_masks))

def captured(frame, masks):  # the size of the gradient on the tangent space
    return ut3.MANIFOLD.norm(ut3.MANIFOLD.riesz(hint_values(frame, masks, hint), masks), masks)

print(captured(frame, frame_masks) > 1.5 * captured(p.frame, p_masks))

q = ut3.base_point_at_augmented_frame(old, frame, old_masks, frame_masks)  # the old point there
z, z_masks = ut3.base_point_to_ut3(q, frame_masks)
print(ut3.allclose(z, ux, z_masks, masks))
```

```text
[4 6 3] [1 4 3 1] True
6 4 True
True
True
```

## Backend

Every method above delegates to a plain function on raw arrays.

### Ragged cores

Complete program: [ranks_backend_t3.py](../../examples/howdoi/ranks_backend_t3.py)

The raw data of a T3 is `(tucker_cores, tt_cores)`. `resize` is two functions, one per family of
cores. The rank arithmetic is in [`t3toolbox.backend.algebra.ranks`](#t3toolbox.backend.algebra.ranks):

```python
import math

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, t3_operations, t3_svd, tt_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
shape, n, r = (10, 11, 12), (4, 6, 3), (1, 4, 3, 1)
x = t3t.TuckerTensorTrain.randn(shape, (3, 5, 2), (1, 3, 2, 1)).data
tucker_cores, tt_cores = x

x0 = (t3_operations.tucker_change_core_shapes(tucker_cores, shape, n),
      tt_operations.tt_change_core_shapes(tt_cores, n, r))
print([B.shape for B in x0[0]], [G.shape for G in x0[1]])
print(np.allclose(t3_to_dense(x0), t3_to_dense(x)))

print(ranks.compute_minimal_ranks(shape, n, (1, 4, 5, 1)))
print(ranks.oversampled_ranks(shape, (3, 5, 2), (1, 3, 2, 1), 1))
tucker_shapes, tt_shapes = t3_operations.t3_core_shapes(shape, n, r)
print(sum(math.prod(s) for s in tucker_shapes + tt_shapes), ranks.compute_manifold_dim(shape, n, r))
```

```text
[(4, 10), (6, 11), (3, 12)] [(1, 4, 4), (4, 6, 3), (3, 3, 1)]
True
((4, 6, 3), (1, 4, 3, 1))
((4, 6, 3), (1, 4, 3, 1))
239 153
```

The next ranks come from the singular values of the lossless `t3svd`;
[`edge_condition_numbers`](#t3toolbox.backend.algebra.ranks.edge_condition_numbers) shows the conditioning
that decides them, one number per Tucker edge and per TT bond:

```python
i, j, k = np.ogrid[0:10, 0:11, 0:12]
T = 1.0 / (1 + 0.05 * i + j + 8 * k)
y, _, _ = t3_svd.dense_t3svd(T, max_tucker_ranks=3, max_tt_ranks=3)
_, ss_tucker, ss_tt = t3_svd.t3svd(y)

kappa_tucker, kappa_tt = ranks.edge_condition_numbers(ss_tucker, ss_tt)
print([f'{kappa:.0e}' for kappa in kappa_tucker], [f'{kappa:.0e}' for kappa in kappa_tt])
print(ranks.compute_continuation_ranks(shape, ss_tucker, ss_tt))
```

```text
['1e+03', '6e+01', '1e+02'] ['1e+00', '1e+03', '1e+02', '1e+00']
((3, 4, 4), (1, 3, 4, 1))
```

### Ragged frame data

Complete program: [ranks_backend_frames.py](../../examples/howdoi/ranks_backend_frames.py)

The backend functions take the old frame, not the old point. Build it with
[`t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations)
from a point at minimal ranks, which a lossless [`t3svd`](rounding.md#round-losslessly) gives
(the frontend reduces `x_old` to minimal ranks for you; the backend
does not, and raises if the target ranks do not contain the old frame). The aligned frame also needs `hint_values(frame, hint)`, which returns
the coordinates of the hint, a covector, and what it has beyond the two ends, here nothing:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import fv_conversions, fv_operations, augmented_frames, ranks, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
hint = (y - x).data
x = x.data
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame, old_centers = fv_conversions.t3_orthogonal_representations(x)
target = ranks.compute_orthogonal_representation_ranks((10, 11, 12), n, r)  # of a frame: down, up, left, right
F, _, _ = augmented_frames.fv_augment_frame(old_frame, *target)
print([D.shape for D in F[0]], fv_operations.fv_frame_orthogonality_residual(F) < 1e-12)
centers = augmented_frames.fv_augmented_centers(old_centers, F)
print(np.allclose(t3_to_dense(fv_operations.fv_point_cores(F, centers)), t3_to_dense(x)))  # the base point is x

def hint_values(frame, hint):
    return tv_operations.tv_t3_to_cotangent(frame, hint), (None, None)

Fa, _, _, movements = augmented_frames.fv_aligned_augmented_frame(old_frame, *target, hint, hint_values)
print([D.shape for D in Fa[0]], fv_operations.fv_frame_orthogonality_residual(Fa) < 1e-12)

empty = augmented_frames.fv_empty_frame((10, 11, 12))  # the frame of the zero tensor
Fz, _, _ = augmented_frames.fv_augment_frame(empty, *target)
print([D.shape for D in Fz[0]])
```

```text
[(4, 10), (6, 11), (3, 12)] True
True
[(4, 10), (6, 11), (3, 12)] True
[(4, 10), (6, 11), (3, 12)]
```

### Uniform supercores

Complete program: [ranks_backend_uniform.py](../../examples/howdoi/ranks_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`.
[`ut3_widened`](#t3toolbox.backend.algebra.ut3_operations.ut3_widened) widens the padding of the supercores and
[`ut3_widened_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks) that of the masks; [`ut3_narrowed`](#t3toolbox.backend.algebra.ut3_operations.ut3_narrowed) drops padding. To raise the
ranks, set the padding to zero and read the cores through the masks that [`ut3_augment_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_augment_masks) gives:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, ut3_masking, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
shape, n, r = (10, 11, 12), (4, 6, 3), (1, 4, 3, 1)
cores, _, masks = t3_to_ut3(t3t.TuckerTensorTrain.randn(shape, (3, 5, 2), (1, 3, 2, 1)).data)

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

X = dense(cores, masks)

wide, wide_masks = ut3_operations.ut3_widened(cores, 8, 6), ut3_masking.ut3_widened_masks(masks, 8, 6)
print(wide[0].shape, wide[1].shape, wide_masks[0].sum(axis=-1), np.allclose(dense(wide, wide_masks), X))
(narrow_tucker, narrow_tt), _ = ut3_operations.ut3_narrowed(wide, wide_masks, 5, 3)
print(narrow_tucker.shape)

y = ut3_apply_masks(wide, shape, wide_masks)  # zeros in the padding
y_masks = ut3_masking.ut3_augment_masks(wide_masks, n, r)
tucker_ranks, tt_ranks = (mask.sum(axis=-1) for mask in y_masks)
print(y[0].shape, tucker_ranks, tt_ranks, np.allclose(dense(y, y_masks), X))
print(ranks.compute_minimal_ranks(shape, tucker_ranks, tt_ranks))
```

```text
(3, 8, 12) (3, 6, 8, 6) [3 5 2] True
(3, 5, 12)
(3, 8, 12) [4 6 3] [1 4 3 1] True
(array([4, 6, 3]), array([1, 4, 3, 1]))
```

### Uniform frame data

Complete program: [ranks_backend_uniform_frames.py](../../examples/howdoi/ranks_backend_uniform_frames.py)

The old frame comes from
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations).
The new masks say where the new vectors go: [`ufv_augment_masks`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augment_masks) makes them from the ranks of the grown
point's frame and its widths, [`ufv_frame_widths(N, n, r)`](#t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths).
[`ufv_aligned_augmented_frame`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_aligned_augmented_frame) makes them itself. `hint_values(frame, hint, shape, frame_masks)`
returns the values of the hint on the vectors of a frame, and what it has beyond the ends of the chain, here nothing:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, ufv_conversions, ufv_masking, ufv_operations, uniform_augmented_frames
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3
from t3toolbox.backend.sampling import utv_sampling

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
ux, shape, ux_masks = t3_to_ut3(x.data)
n, r = (4, 6, 3), (1, 4, 3, 1)
target = ranks.compute_orthogonal_representation_ranks(shape, n, r)  # of the grown point's frame: down, up, left, right
widths = ufv_masking.ufv_frame_widths(12, max(n), max(r))

old_frame, old_masks, _ = ufv_conversions.ut3_orthogonal_representations(ux, shape, ux_masks)
masks = uniform_augmented_frames.ufv_augment_masks(shape, old_masks, *target, *widths)
F, _, _ = uniform_augmented_frames.ufv_augment_frame(old_frame, shape, old_masks, masks)
print(F[0].shape, widths, ufv_operations.ufv_frame_orthogonality_residual(F, shape, masks) < 1e-12)

ww = [np.random.randn(500, N) for N in shape]
residual = x.apply(ww) - y.apply(ww)
hint = np.stack([np.pad(w, [(0, 0), (0, 12 - w.shape[-1])]) for w in ww]), residual

def hint_values(frame, hint, shape, frame_masks):  # the gradient of |residual|^2 / 2 at a frame
    return utv_sampling.utv_apply_transpose(frame, *hint), (None, None)

Fa, Fa_masks, _, _, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(
    old_frame, shape, old_masks, *target, *widths, hint, hint_values)
print(Fa[0].shape, movements.shape, ufv_operations.ufv_frame_orthogonality_residual(Fa, shape, Fa_masks) < 1e-12)

empty, empty_masks = uniform_augmented_frames.ufv_empty_frame(shape, 12)  # the frame of the zero tensor
masks_z = uniform_augmented_frames.ufv_augment_masks(shape, empty_masks, *target, *widths)
Fz, _, _ = uniform_augmented_frames.ufv_augment_frame(empty, shape, empty_masks, masks_z)
print(Fz[0].shape)
```

```text
(3, 6, 12) (6, 6, 4, 4) True
(3, 6, 12) (9,) True
(3, 6, 12)
```

## See also

- [How do I round a Tucker tensor train with t3svd?](rounding.md): lower the ranks with `t3svd`, and remove redundant rank.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md#choose-the-padded-sizes): padded sizes.
- [How do I work with stacked objects?](stacking.md#stack-and-unstack): `resize` to stack T3s of different ranks.
- [How do I work with tangent vectors?](tangent_vectors.md): frames and tangent spaces.
- [How do I use shared Tucker factors?](shared_factors.md#ranks-with-shared-factors): ranks of T3s with tied factors.
- [Rank continuation](../rank_continuation.md): which ranks to raise during a fit, and the loop.
- [The aligned augmented frame](../aligned_augmented_frame.md): how the alignment works and what it
  guarantees.
- [T3-SVD and minimal ranks](../t3svd_minimal_ranks.md): what minimal ranks are.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`zeros`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros),
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense),
[`get_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.get_minimal_ranks),
[`minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks),
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks),
[`oversampled_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.oversampled_ranks),
[`continuation_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks),
[`data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size),
[`structure`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.structure),
[`ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ranks),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`apply_masks`](#t3toolbox.uniform.tucker_tensor_train.apply_masks),
[`t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd),
[`zeros`](#t3toolbox.uniform.tucker_tensor_train.zeros),
[`minimal_ranks`](#t3toolbox.uniform.tucker_tensor_train.minimal_ranks),
[`has_minimal_ranks`](#t3toolbox.uniform.tucker_tensor_train.has_minimal_ranks),
[`oversampled_ranks`](#t3toolbox.uniform.tucker_tensor_train.oversampled_ranks),
[`continuation_ranks`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks),
[`data_size`](#t3toolbox.uniform.tucker_tensor_train.data_size),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`widened`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.widened),
[`narrowed`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.narrowed).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`augmented`](#t3toolbox.uniform.masks.UT3Masks.augmented),
[`widened`](#t3toolbox.uniform.masks.UT3Masks.widened),
[`narrowed`](#t3toolbox.uniform.masks.UT3Masks.narrowed),
[`tucker_ranks`](#t3toolbox.uniform.masks.UT3Masks.tucker_ranks),
[`tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks)

Frames and tangent vectors.
[`T3BasePoint.augmented`](#t3toolbox.tangent_vectors.T3BasePoint.augmented),
[`T3Frame.to_t3`](#t3toolbox.tangent_vectors.T3BasePoint.to_t3),
[`ambient_to_cotangent`](#t3toolbox.tangent_vectors.ambient_to_cotangent),
[`fv_aligned_augmented_frame`](#t3toolbox.tangent_vectors.fv_aligned_augmented_frame),
[`manifold_dim`](#t3toolbox.manifold.manifold_dim).
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm).
[`t3toolbox.uniform`](#t3toolbox.uniform):
[`augmented_base_point`](#t3toolbox.uniform.augmented_frames.augmented_base_point),
[`aligned_augmented_frame`](#t3toolbox.uniform.augmented_frames.aligned_augmented_frame),
[`base_point_at_augmented_frame`](#t3toolbox.uniform.augmented_frames.base_point_at_augmented_frame),
[`tangent_space_dimension`](#t3toolbox.uniform.tangent_vectors.tangent_space_dimension).

Backend, ragged. [`ranks`](#t3toolbox.backend.algebra.ranks):
[`compute_minimal_ranks`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks),
[`oversampled_ranks`](#t3toolbox.backend.algebra.ranks.oversampled_ranks),
[`compute_manifold_dim`](#t3toolbox.backend.algebra.ranks.compute_manifold_dim),
[`compute_continuation_ranks`](#t3toolbox.backend.algebra.ranks.compute_continuation_ranks),
[`edge_condition_numbers`](#t3toolbox.backend.algebra.ranks.edge_condition_numbers).
[`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`tucker_change_core_shapes`](#t3toolbox.backend.algebra.t3_operations.tucker_change_core_shapes),
[`t3_core_shapes`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes).
[`tt_operations`](#t3toolbox.backend.algebra.tt_operations):
[`tt_change_core_shapes`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes).
[`t3_svd`](#t3toolbox.backend.algebra.t3_svd):
[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd),
[`dense_t3svd`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd).
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense).
[`fv_conversions`](#t3toolbox.backend.algebra.fv_conversions):
[`t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations).
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations):
[`fv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual).
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_t3_to_cotangent`](#t3toolbox.backend.algebra.tv_operations.tv_t3_to_cotangent).
[`augmented_frames`](#t3toolbox.backend.algebra.augmented_frames):
[`fv_augment_frame`](#t3toolbox.backend.algebra.augmented_frames.fv_augment_frame),
[`fv_aligned_augmented_frame`](#t3toolbox.backend.algebra.augmented_frames.fv_aligned_augmented_frame),
[`fv_empty_frame`](#t3toolbox.backend.algebra.augmented_frames.fv_empty_frame)

Backend, uniform. [`ut3_svd`](#t3toolbox.backend.algebra.ut3_svd):
[`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd),
[`ut3_continuation_ranks`](#t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks).
[`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_widened`](#t3toolbox.backend.algebra.ut3_operations.ut3_widened),
[`ut3_narrowed`](#t3toolbox.backend.algebra.ut3_operations.ut3_narrowed).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_widened_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks),
[`ut3_augment_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_augment_masks).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`ufv_conversions`](#t3toolbox.backend.algebra.ufv_conversions):
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations).
[`ufv_masking`](#t3toolbox.backend.algebra.ufv_masking):
[`ufv_frame_widths`](#t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths).
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations):
[`ufv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual).
[`utv_sampling`](#t3toolbox.backend.sampling.utv_sampling):
[`utv_apply_transpose`](#t3toolbox.backend.sampling.utv_sampling.utv_apply_transpose).
[`uniform_augmented_frames`](#t3toolbox.backend.algebra.uniform_augmented_frames):
[`ufv_augment_masks`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augment_masks),
[`ufv_augment_frame`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augment_frame),
[`ufv_aligned_augmented_frame`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_aligned_augmented_frame),
[`ufv_empty_frame`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_empty_frame)
