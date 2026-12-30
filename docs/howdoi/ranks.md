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
section its heading links to. Frontend: `x` is an object; `n` and `r` are the new Tucker and TT
ranks. Backend: `x` is the raw data (`.data`); on the
uniform backend it is the supercores alone, with `shape` and the masks beside it.

| To do | [Frontend](#tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|
| Raise the ranks, same tensor | [`x.resize(x.shape, n, r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize), ragged; `UniformTuckerTensorTrain`: [round trip](#uniform-tucker-tensor-trains); `t3toolbox.uniform`: [`ut3.resize(x, masks, n, r)`](#t3toolbox.uniform.tucker_tensor_train.resize) | [`tucker_change_core_shapes`](#t3toolbox.backend.algebra.t3_operations.tucker_change_core_shapes) and [`tt_change_core_shapes`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes) | round trip: [`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3), the ragged cell, [`t3_to_ut3(x, n=, r=)`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) |
| Change the mode sizes | `x.resize(new_shape, n, r)`, ragged only | `tucker_change_core_shapes(tucker_cores, new_shape, n)` | round trip, as above |
| Widen the padding only | [`x.widened(n=8, r=6)`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.widened), uniform only | none: ragged cores have no padding | [`ut3_widened(x, 8, 6)`](#t3toolbox.backend.algebra.ut3_operations.ut3_widened), [`ut3_widened_masks(masks, 8, 6)`](#t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks) |
| Drop padding, for smaller arrays | [`x.narrowed(n=5, r=3)`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.narrowed), uniform only | none | [`ut3_narrowed(x, masks, 5, 3)`](#t3toolbox.backend.algebra.ut3_operations.ut3_narrowed) |
| Lower the ranks | [`x.t3svd(max_tucker_ranks=n, max_tt_ranks=r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd), see [Rounding](rounding.md) | [`t3svd(x, ...)`](#t3toolbox.backend.algebra.t3_svd.t3svd) | [`ut3svd(x, shape, masks, ...)`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) |
| Minimal ranks of a structure | [`TuckerTensorTrain.get_minimal_ranks(shape, n, r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.get_minimal_ranks), [`x.minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks), [`x.has_minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks) | [`compute_minimal_ranks(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks) | `compute_minimal_ranks(shape, n, r)`, rank arrays |
| What a structure costs | [`x.data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size) (ragged only), [`manifold_dim(x.structure)`](#t3toolbox.manifold.manifold_dim) | [`t3_core_shapes(shape, n, r)`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes), [`compute_manifold_dim(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_manifold_dim) | `compute_manifold_dim(shape, n[:, k], r[:, k])`, one call per stack element `k` |
| Every rank plus `p` | [`x.oversampled_ranks(p)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.oversampled_ranks) | [`oversampled_ranks(shape, n, r, p)`](#t3toolbox.backend.algebra.ranks.oversampled_ranks) | `oversampled_ranks(shape, n, r, p)`, rank arrays |
| Which ranks to raise next | [`x.continuation_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks), ragged; `t3toolbox.uniform`: [`ut3.continuation_ranks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks); unstacked only | [`compute_continuation_ranks(shape, ss_tucker, ss_tt)`](#t3toolbox.backend.algebra.ranks.compute_continuation_ranks), [`edge_condition_numbers(ss_tucker, ss_tt)`](#t3toolbox.backend.algebra.ranks.edge_condition_numbers) | [`ut3_continuation_ranks(x, shape, masks)`](#t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks) |

In the uniform backend, `n` and `r` are the rank arrays read from the masks.

A frame at the grown point, for tangent vectors there (`x_old` is the point before `resize`):

| To do | [Frontend](#frames-for-a-grown-point) | [Ragged backend](#ragged-frame-data) | [Uniform backend](#uniform-frame-data) |
|---|---|---|---|
| A frame that keeps the old one | [`T3BasePoint.augmented(x_old, n, r)`](#t3toolbox.tangent_vectors.T3BasePoint.augmented); uniform: [`UT3BasePoint.augmented`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.augmented) | [`fv_augmented_frame(old_frame, n, r)`](#t3toolbox.backend.algebra.augmented_frames.fv_augmented_frame) | [`ufv_augmented_frame(old_frame, shape, old_masks, n, r)`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augmented_frame) |
| Its new directions aligned with a tensor | [`fv_aligned_augmented_frame(old_frame, n, r, hint, project)`](#t3toolbox.tangent_vectors.fv_aligned_augmented_frame); uniform: [`ufv_aligned_augmented_frame`](#t3toolbox.uniform_tangent_vectors.ufv_aligned_augmented_frame), with `widths` | [`fv_aligned_augmented_frame(old_frame, n, r, hint, project)`](#t3toolbox.backend.algebra.augmented_frames.fv_aligned_augmented_frame) | [`ufv_aligned_augmented_frame(old_frame, shape, old_masks, n, r, hint, project, widths)`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_aligned_augmented_frame) |
| One alignment pass | [`u.align_augmented(*x_old.ranks)`](#t3toolbox.tangent_vectors.T3Tangent.align_augmented); uniform: [`u.align_augmented(split)`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.align_augmented) | [`tv_align_augmented_frame(frame, coordinates, old_n, old_r)`](#t3toolbox.backend.algebra.augmented_frames.tv_align_augmented_frame), the old frame's ranks | [`utv_align_augmented_frame(frame, coordinates, split)`](#t3toolbox.backend.algebra.uniform_augmented_frames.utv_align_augmented_frame) |
| Start from the zero tensor | `x_old = TuckerTensorTrain.zeros(shape, (0, 0, 0), (1, 0, 0, 1))`; its frame `MANIFOLD.base_point(x_old).frame` | [`fv_empty_frame(shape)`](#t3toolbox.backend.algebra.augmented_frames.fv_empty_frame) | [`ufv_empty_frame(shape)`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_empty_frame) |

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

A uniform T3 has two kinds of size. The padded sizes `n` and `r` are the sizes of its supercores;
the ranks are the counts of `True` entries in its masks, and may be smaller. Widening the padding,
or dropping it again, leaves the ranks and the tensor alone:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(ux)
uw = ux.widened(n=8, r=6)  # or from_t3(x, n=8, r=6)
print(uw)
print(uw.tucker_ranks, uw.tt_ranks, np.allclose(uw.to_dense(), X))
print(uw.narrowed(n=5, r=3))  # raises if a real slot would be dropped
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3)
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=8, r=6)
[3 5 2] [1 3 2 1] True
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3)
```

`UniformTuckerTensorTrain` has no `resize`. (`t3toolbox.uniform`, which keeps the masks apart, has
[`ut3.resize`](#t3toolbox.uniform.tucker_tensor_train.resize).) To raise the ranks, convert to ragged, resize, and convert back. Pass
the old widths to keep the layout, so that it still stacks with T3s of that layout
([Ragged and uniform](ragged_uniform.md#choose-the-padded-sizes)); a jitted function compiles again
all the same, since the ranks are compiled in ([NumPy and JAX](numpy_jax.md#uniform-objects-under-jit)):

```python
uy = t3t.UniformTuckerTensorTrain.from_t3(uw.to_t3().resize(x.shape, (4, 6, 3), (1, 4, 3, 1)), n=uw.n, r=uw.r)
print(uy)
print(uy.tucker_ranks, uy.tt_ranks, np.allclose(uy.to_dense(), X))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=8, r=6)
[4 6 3] [1 4 3 1] True
```

The rank queries return arrays, one column per stack element, since the ranks of a uniform stack
may differ:

```python
print(uy.minimal_ranks(), uy.has_minimal_ranks())
print(uy.oversampled_ranks(1))
```

```text
(array([4, 6, 3]), array([1, 4, 3, 1])) True
(array([5, 7, 4]), array([1, 5, 4, 1]))
```

`UniformTuckerTensorTrain` has no `continuation_ranks` either: call it on `to_t3()`. (`t3toolbox.uniform` has
[`ut3.continuation_ranks`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks).) Do not pass the singular values of the
uniform `t3svd` to the backend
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
from t3toolbox.tangent_vectors import fv_aligned_augmented_frame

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

[`fv_aligned_augmented_frame(old_frame, n, r, hint, project)`](#t3toolbox.tangent_vectors.fv_aligned_augmented_frame)
starts from the frame `T3BasePoint.augmented` builds and turns the new directions toward a **hint**: a
tensor whose projection onto the tangent space should be large. It takes the frame of `x_old`,
and `project(frame, hint)`, the hint's tangent at a frame: for a T3 or a dense hint,
`MANIFOLD.project_ambient`. A natural hint is the residual of the approximation. The returned frame's
tangent space holds much more of it:

```python
hint = y - x  # a T3, or a dense array of the same shape
Fa, movements = fv_aligned_augmented_frame(old, n, r, hint, t3m.MANIFOLD.project_ambient)
print(Fa.down_ranks, Fa.is_orthogonal())

captured = lambda frame, h: float(t3m.MANIFOLD.norm(t3m.MANIFOLD.project_ambient(frame, h)))  # norm of the projection
print(captured(Fa, hint) > 1.5 * captured(F, hint))
```

```text
(4, 6, 3) True
True
```

The alignment is a fixed-point iteration, and `movements` holds how far each pass turned the new
directions. It stops after a pair of passes that both move less than `tol` (default 0.05),
or after `max_passes` passes (default 10). [The aligned augmented frame](../aligned_augmented_frame.md) explains the
method, its schedule, and what the fixed point does and does not guarantee.

One pass is [`align_augmented`](#t3toolbox.tangent_vectors.T3Tangent.align_augmented) on a tangent vector at an
augmented frame, given the ranks of the old block, which are those of `x_old`. At a converged
frame it no longer moves:

```python
v = t3m.MANIFOLD.project_ambient(F, hint)
F1, movement = v.align_augmented(*x.ranks)
print(F1.down_ranks, float(movement) > 0.1)

Fc, _ = fv_aligned_augmented_frame(old, n, r, hint, t3m.MANIFOLD.project_ambient, tol=1e-10, max_passes=300)
_, movement = t3m.MANIFOLD.project_ambient(Fc, hint).align_augmented(*x.ranks)
print(float(movement) < 1e-8)
```

```text
(4, 6, 3) True
True
```

`x_old` may have more rank than its tensor needs: its frame is taken as it is, and the old block has its own ranks. The new ranks
must be at least those, and ranks that a manifold has; reduce `x_old` with `t3svd` first if they are not. Asked for ranks that no
manifold has, `augmented` and the alignment use the nearest ones below and warn.

### Start from the zero tensor

The zero tensor at Tucker ranks 0 has an empty frame. Give it as the old frame to build a frame at
any ranks from scratch, here aligned with the target `y`:

```python
zero = t3t.TuckerTensorTrain.zeros((10, 11, 12), (0, 0, 0), (1, 0, 0, 1))
Fz, _ = fv_aligned_augmented_frame(t3m.MANIFOLD.base_point(zero).frame, n, r, y, t3m.MANIFOLD.project_ambient)
print(Fz.down_ranks, Fz.is_orthogonal())
print(captured(Fz, y) > 1.5 * captured(t3t.T3BasePoint.augmented(zero, n, r).frame, y))
```

```text
(4, 6, 3) True
True
```

In a fit the hint is the gradient of the misfit: `fitting.augmented_start` builds the start, the old
point at an aligned frame, and `newton_cg(start_base_point=...)` starts from it; see
[Rank continuation](../rank_continuation.md#the-start-frame-after-a-rank-increase).

### Uniform frames

Complete program: [ranks_uniform_frames.py](../../examples/howdoi/ranks_uniform_frames.py)

The uniform twins take uniform `x_old` and hint, padded to the same `N`.
[`UT3BasePoint.augmented`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.augmented) returns the base point
in block layout (old slots, then new slots) and the widths of the old block, `split`, which
[`align_augmented`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.align_augmented) needs. The new block is as wide as
the old one, whatever the ranks; `tucker_block=` and `tt_block=` set other widths, and a rank that gains more slots than
the block holds raises `ValueError`.
[`ufv_aligned_augmented_frame`](#t3toolbox.uniform_tangent_vectors.ufv_aligned_augmented_frame)
returns the frame compacted to `level_widths`, the widths of the frame of the grown point,
[`ufv_frame_widths(N, n, r)`](#t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths) of its padded
sizes, so it can stand in for that frame without new shapes. The two layers' hint-free starts of
one point differ (their orthogonalizations pick different signs); the aligned frames agree, to `tol`:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.uniform_tangent_vectors import ufv_aligned_augmented_frame
from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
n, r = (4, 6, 3), (1, 4, 3, 1)
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
ux0 = t3t.UniformTuckerTensorTrain.from_t3(x.resize(x.shape, n, r))
uhint = t3t.UniformTuckerTensorTrain.from_t3(y - x)

UP, split = t3t.UT3BasePoint.augmented(ux, n, r)
UF = UP.frame
print(UF, split, UF.is_orthogonal())

widths = ufv_frame_widths(ux0.N, ux0.n, ux0.r)
UFa, movements = ufv_aligned_augmented_frame(t3t.MANIFOLD.base_point(ux).frame, n, r, uhint, t3t.MANIFOLD.project_ambient,
                                          widths)
print(UFa)
print(t3t.MANIFOLD.base_point(ux0).frame)
print(UFa.is_orthogonal())

captured = lambda frame: float(t3t.MANIFOLD.norm(t3t.MANIFOLD.project_ambient(frame, uhint)))
print(captured(UFa) > 1.5 * captured(UF))

UF1, movement = t3t.MANIFOLD.project_ambient(UF, uhint).align_augmented(split)
print(UF1.is_orthogonal(), float(movement) > 0.1)
```

```text
UT3Frame(shape=(10, 11, 12), N=12, nD=10, nU=10, rL=6, rR=6) (5, 3) True
UT3Frame(shape=(10, 11, 12), N=12, nD=6, nU=6, rL=4, rR=4)
UT3Frame(shape=(10, 11, 12), N=12, nD=6, nU=6, rL=4, rR=4)
True
True
True True
```

If the grown point keeps wider padding, as [above](#uniform-tucker-tensor-trains), its frame's
widths are those of its padded sizes:

```python
uw = t3t.UniformTuckerTensorTrain.from_t3(x, n=8, r=6)
uw0 = t3t.UniformTuckerTensorTrain.from_t3(x.resize(x.shape, n, r), n=8, r=6)
print(t3t.MANIFOLD.base_point(uw0).frame)
print(ufv_aligned_augmented_frame(t3t.MANIFOLD.base_point(uw).frame, n, r, uhint, t3t.MANIFOLD.project_ambient,
                               ufv_frame_widths(uw0.N, uw0.n, uw0.r))[0])
```

```text
UT3Frame(shape=(10, 11, 12), N=12, nD=8, nU=8, rL=6, rR=6)
UT3Frame(shape=(10, 11, 12), N=12, nD=8, nU=8, rL=6, rR=6)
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
does not, and raises if the target ranks do not contain the old frame). The aligned frame also needs `project(frame, hint)`, which returns
the coordinates of the hint's projection:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import fv_conversions, fv_operations, augmented_frames, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
hint = (y - x).data
x = x.data
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame, old_centers = fv_conversions.t3_orthogonal_representations(x)
F = augmented_frames.fv_augmented_frame(old_frame, n, r)
print([D.shape for D in F[0]], fv_operations.fv_frame_orthogonality_residual(F) < 1e-12)
centers = augmented_frames.fv_augmented_centers(old_centers, F)
print(np.allclose(t3_to_dense(fv_operations.fv_point_cores(F, centers)), t3_to_dense(x)))  # the base point is x

project = tv_operations.tv_project_t3_onto_tangent_space
Fa, movements = augmented_frames.fv_aligned_augmented_frame(old_frame, n, r, hint, project)
print([D.shape for D in Fa[0]], fv_operations.fv_frame_orthogonality_residual(Fa) < 1e-12)

F1, movement = augmented_frames.tv_align_augmented_frame(F, project(F, hint), (3, 5, 2), (1, 3, 2, 1))  # old frame's ranks
print(float(movement) > 0.1)

empty = augmented_frames.fv_empty_frame((10, 11, 12))  # the frame of the zero tensor
Fz = augmented_frames.fv_augmented_frame(empty, n, r)
print([D.shape for D in Fz[0]])
```

```text
[(4, 10), (6, 11), (3, 12)] True
True
[(4, 10), (6, 11), (3, 12)] True
True
[(4, 10), (6, 11), (3, 12)]
```

### Uniform supercores

Complete program: [ranks_backend_uniform.py](../../examples/howdoi/ranks_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`.
[`ut3_widened`](#t3toolbox.backend.algebra.ut3_operations.ut3_widened) widens the padding of the supercores and
[`ut3_widened_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks) that of the masks; [`ut3_narrowed`](#t3toolbox.backend.algebra.ut3_operations.ut3_narrowed) drops padding. To raise the
ranks, round trip through the ragged functions:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, t3_operations, tt_operations, ut3_masking, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense, ut3_to_t3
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

tucker_cores, tt_cores = ut3_to_t3(wide, shape, wide_masks)
x0 = (t3_operations.tucker_change_core_shapes(tucker_cores, shape, n),
      tt_operations.tt_change_core_shapes(tt_cores, n, r))
y, _, y_masks = t3_to_ut3(x0, n=8, r=6)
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
The aligned frame needs the widths to compact to, and `project(frame, hint, shape, frame_masks)`, which it calls at frames of its own
and which returns coordinates there;
[`ufv_frame_widths(N, n, r)`](#t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths) gives the widths of
the frame of a point padded to `(N, n, r)`. The new block of `ufv_augmented_frame` is as wide as the old one, or
`tucker_block` and `tt_block` wide, which the empty frame of the zero tensor needs:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ufv_conversions, ufv_masking, ufv_operations, uniform_augmented_frames, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
ux, shape, ux_masks = t3_to_ut3(x.data)
z, _, z_masks = t3_to_ut3((y - x).data)
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame, old_masks, _ = ufv_conversions.ut3_orthogonal_representations(ux, shape, ux_masks)
F, F_masks, split = uniform_augmented_frames.ufv_augmented_frame(old_frame, shape, old_masks, n, r)
print(F[0].shape, split, ufv_operations.ufv_frame_orthogonality_residual(F, shape, F_masks) < 1e-12)

def project(frame, hint, shape, frame_masks):  # the hint, projected onto the tangent space at a frame
    z, z_masks = hint
    return utv_operations.utv_project_ut3_onto_tangent_space(frame, z, shape, frame_masks, z_masks)

hint = z, z_masks
widths = ufv_masking.ufv_frame_widths(12, max(n), max(r))  # widths of the grown point's frame
Fa, Fa_masks, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(
    old_frame, shape, old_masks, n, r, hint, project, widths)
print(Fa[0].shape, widths, ufv_operations.ufv_frame_orthogonality_residual(Fa, shape, Fa_masks) < 1e-12)

v = project(F, hint, shape, F_masks)
F1, F1_masks, movement = uniform_augmented_frames.utv_align_augmented_frame(F, v, shape, F_masks, split)
print(float(movement) > 0.1)

empty, empty_masks = uniform_augmented_frames.ufv_empty_frame(shape)  # the frame of the zero tensor
Fz, _, split_z = uniform_augmented_frames.ufv_augmented_frame(empty, shape, empty_masks, n, r,
                                                              tucker_block=6, tt_block=4)  # no old block to copy
print(Fz[0].shape, split_z)
```

```text
(3, 10, 12) (5, 3) True
(3, 6, 12) (6, 6, 4, 4) True
True
(3, 6, 12) (0, 1)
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

[`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain):
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3),
[`to_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_t3),
[`minimal_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.minimal_ranks),
[`has_minimal_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.has_minimal_ranks),
[`oversampled_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.oversampled_ranks),
[`tucker_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tt_ranks)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`resize`](#t3toolbox.uniform.tucker_tensor_train.resize),
[`continuation_ranks`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks)

Frames and tangent vectors.
[`T3BasePoint.augmented`](#t3toolbox.tangent_vectors.T3BasePoint.augmented),
[`T3Frame.to_t3`](#t3toolbox.tangent_vectors.T3BasePoint.to_t3),
[`fv_aligned_augmented_frame`](#t3toolbox.tangent_vectors.fv_aligned_augmented_frame),
[`T3Tangent.align_augmented`](#t3toolbox.tangent_vectors.T3Tangent.align_augmented),
[`manifold_dim`](#t3toolbox.manifold.manifold_dim).
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm).
[`UT3BasePoint.augmented`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.augmented),
[`UT3BasePoint.to_ut3`](#t3toolbox.uniform_tangent_vectors.UT3BasePoint.to_ut3),
[`ufv_aligned_augmented_frame`](#t3toolbox.uniform_tangent_vectors.ufv_aligned_augmented_frame),
[`UT3Tangent.align_augmented`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.align_augmented)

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
[`tv_project_t3_onto_tangent_space`](#t3toolbox.backend.algebra.tv_operations.tv_project_t3_onto_tangent_space).
[`augmented_frames`](#t3toolbox.backend.algebra.augmented_frames):
[`fv_augmented_frame`](#t3toolbox.backend.algebra.augmented_frames.fv_augmented_frame),
[`fv_aligned_augmented_frame`](#t3toolbox.backend.algebra.augmented_frames.fv_aligned_augmented_frame),
[`tv_align_augmented_frame`](#t3toolbox.backend.algebra.augmented_frames.tv_align_augmented_frame),
[`fv_empty_frame`](#t3toolbox.backend.algebra.augmented_frames.fv_empty_frame)

Backend, uniform. [`ut3_svd`](#t3toolbox.backend.algebra.ut3_svd):
[`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd),
[`ut3_continuation_ranks`](#t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks).
[`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_widened`](#t3toolbox.backend.algebra.ut3_operations.ut3_widened),
[`ut3_narrowed`](#t3toolbox.backend.algebra.ut3_operations.ut3_narrowed).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_widened_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks).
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
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_project_ut3_onto_tangent_space`](#t3toolbox.backend.algebra.utv_operations.utv_project_ut3_onto_tangent_space).
[`uniform_augmented_frames`](#t3toolbox.backend.algebra.uniform_augmented_frames):
[`ufv_augmented_frame`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augmented_frame),
[`ufv_aligned_augmented_frame`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_aligned_augmented_frame),
[`utv_align_augmented_frame`](#t3toolbox.backend.algebra.uniform_augmented_frames.utv_align_augmented_frame),
[`ufv_empty_frame`](#t3toolbox.backend.algebra.uniform_augmented_frames.ufv_empty_frame)
