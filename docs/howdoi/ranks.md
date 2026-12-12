# How do I change the ranks of a Tucker tensor train?

[← All "How do I ...?" pages](index.md)

To raise the ranks without changing the tensor, call
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize): it pads the cores with zeros.
To lower them, round with `t3svd` ([Rounding](rounding.md)); `resize` to smaller ranks cuts the
cores off and changes the tensor. To choose the ranks, the library tells you the
[minimal ranks](#choose-the-ranks) of a structure, its size and manifold dimension, and which
ranks the data can use next. If you work with tangent vectors at the grown point,
[`T3BasePoint.padded`](#frames-for-a-grown-point) gives it a frame that keeps the old one.

The tables give each operation in each layer, and each column is run as a complete program in the
section its heading links to. Frontend: `x` is an object; `n` and `r` are the new Tucker and TT
ranks. Backend: `x` is the raw data (`.data`).

| To do | [Frontend](#tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|
| Raise the ranks, same tensor | [`x.resize(x.shape, n, r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize), ragged only; uniform: [round trip](#uniform-tucker-tensor-trains) | [`tucker_change_core_shapes`](#t3toolbox.backend.algebra.t3_operations.tucker_change_core_shapes) and [`tt_change_core_shapes`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes) | round trip: [`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3), the ragged cell, [`t3_to_ut3(x, n=, r=)`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) |
| Change the mode sizes | `x.resize(new_shape, n, r)`, ragged only | `tucker_change_core_shapes(tucker_cores, new_shape, n)` | round trip, as above |
| Widen the padding only | [`UniformTuckerTensorTrain.from_t3(x, n=8, r=6)`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3) | none: ragged cores have no padding | [`ut3_pad_ranks(x, 8, 6)`](#t3toolbox.backend.algebra.ut3_operations.ut3_pad_ranks) |
| Lower the ranks | [`x.t3svd(max_tucker_ranks=n, max_tt_ranks=r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd), see [Rounding](rounding.md) | [`t3svd(x, ...)`](#t3toolbox.backend.algebra.t3_svd.t3svd) | [`ut3svd(x, ...)`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) |
| Minimal ranks of a structure | [`TuckerTensorTrain.get_minimal_ranks(shape, n, r)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.get_minimal_ranks), [`x.minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks), [`x.has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks) | [`compute_minimal_ranks(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks) | `compute_minimal_ranks(shape, n, r)`, rank arrays |
| What a structure costs | [`x.data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size) (ragged only), [`manifold_dim(x.structure)`](#t3toolbox.manifold.manifold_dim) | [`t3_core_shapes(shape, n, r)`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes), [`compute_manifold_dim(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_manifold_dim) | `compute_manifold_dim(shape, n[:, k], r[:, k])`, one call per stack element `k` |
| Every rank plus `p` | [`x.oversampled_ranks(p)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.oversampled_ranks) | [`oversampled_ranks(shape, n, r, p)`](#t3toolbox.backend.algebra.ranks.oversampled_ranks) | `oversampled_ranks(shape, n, r, p)`, rank arrays |
| Which ranks to raise next | [`x.continuation_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks), ragged and unstacked only | [`compute_continuation_ranks(shape, ss_tucker, ss_tt)`](#t3toolbox.backend.algebra.ranks.compute_continuation_ranks), [`edge_condition_numbers(ss_tucker, ss_tt)`](#t3toolbox.backend.algebra.ranks.edge_condition_numbers) | none; convert to ragged first |

In the uniform backend, `n` and `r` are the rank arrays read from the masks.

A frame at the grown point, for tangent vectors there (`x_old` is the point before `resize`):

| To do | [Frontend](#frames-for-a-grown-point) | [Ragged backend](#ragged-frame-data) | [Uniform backend](#uniform-frame-data) |
|---|---|---|---|
| A frame that keeps the old one | [`T3BasePoint.padded(x_old, n, r)`](#t3toolbox.frame_variations_format.T3BasePoint.padded); uniform: [`UT3Frame.padded`](#t3toolbox.uniform_frame_variations_format.UT3Frame.padded) | [`fv_padded_frame(old_frame, n, r)`](#t3toolbox.backend.algebra.padded_frames.fv_padded_frame) | [`ufv_padded_frame(old_frame, n, r)`](#t3toolbox.backend.algebra.uniform_padded_frames.ufv_padded_frame) |
| Its new directions aligned with a tensor | [`fv_aligned_padded_frame(x_old, n, r, hint)`](#t3toolbox.frame_variations_format.fv_aligned_padded_frame); uniform: [`ufv_aligned_padded_frame`](#t3toolbox.uniform_frame_variations_format.ufv_aligned_padded_frame) | [`fv_aligned_padded_frame(old_frame, n, r, hint, project)`](#t3toolbox.backend.algebra.padded_frames.fv_aligned_padded_frame) | [`ufv_aligned_padded_frame(old_frame, n, r, hint, project, widths)`](#t3toolbox.backend.algebra.uniform_padded_frames.ufv_aligned_padded_frame) |
| One alignment pass | [`u.align_padded(*x_old.minimal_ranks)`](#t3toolbox.frame_variations_format.T3Tangent.align_padded); uniform: [`u.align_padded(split)`](#t3toolbox.uniform_manifold.UT3Tangent.align_padded) | [`tv_align_padded_frame(frame, variations, old_n, old_r)`](#t3toolbox.backend.algebra.padded_frames.tv_align_padded_frame), the old frame's ranks | [`utv_align_padded_frame(frame, variations, split)`](#t3toolbox.backend.algebra.uniform_padded_frames.utv_align_padded_frame) |
| Start from the zero tensor | `x_old = TuckerTensorTrain.zeros(shape, (0, 0, 0), (1, 0, 0, 1))` | [`fv_empty_frame(shape)`](#t3toolbox.backend.algebra.padded_frames.fv_empty_frame) | [`ufv_empty_frame(shape)`](#t3toolbox.backend.algebra.uniform_padded_frames.ufv_empty_frame) |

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
print(x0.has_minimal_ranks)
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
print(x_big.has_minimal_ranks, x_big.minimal_ranks)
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
the ranks are the counts of `True` entries in its masks, and may be smaller. Widening the padding
leaves the ranks and the tensor alone:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(ux)
uw = t3t.UniformTuckerTensorTrain.from_t3(x, n=8, r=6)
print(uw)
print(uw.tucker_ranks, uw.tt_ranks, np.allclose(uw.to_dense(), X))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3)
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=8, r=6)
[3 5 2] [1 3 2 1] True
```

There is no uniform `resize`. To raise the ranks, convert to ragged, resize, and convert back. Pass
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
print(uy.minimal_ranks, uy.has_minimal_ranks)
print(uy.oversampled_ranks(1))
```

```text
(array([4, 6, 3]), array([1, 4, 3, 1])) True
(array([5, 7, 4]), array([1, 5, 4, 1]))
```

`continuation_ranks` is ragged only: call it on `to_t3()`. Do not pass the singular values of the
uniform `t3svd` to the backend
[`compute_continuation_ranks`](#t3toolbox.backend.algebra.ranks.compute_continuation_ranks): they are
padded, and it reads the ranks from their lengths, so it returns wrong ranks without an error.

## Frames for a grown point

Complete program: [ranks_frames.py](../../examples/howdoi/ranks_frames.py)

A tangent vector lives on a frame: orthonormal cores at the point (see
[Tangent vectors](tangent_vectors.md)). After `resize`, the new rank slots of the point are zero,
so a frame there must choose its new directions, and the tangent space depends on that choice.
[`T3BasePoint.padded(x_old, n, r)`](#t3toolbox.frame_variations_format.T3BasePoint.padded) reduces
`x_old` to minimal ranks (the same tensor), keeps its frame in the leading slots of every store, and
fills the new slots with a seeded orthonormal completion (`seed=`; the same on every call, whatever
the state of `np.random`). It returns `x_old` zero-padded, at that frame:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m
from t3toolbox.frame_variations_format import fv_aligned_padded_frame

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))  # a target
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))  # an approximation of y
n, r = (4, 6, 3), (1, 4, 3, 1)
x0 = x.resize(x.shape, n, r)

P = t3t.T3BasePoint.padded(x, n, r)
F = P.frame
print(F.down_ranks, F.left_ranks, F.is_orthogonal())
print(P.to_t3().allclose(x0))

old = t3m.MANIFOLD.base_point(x).frame
print(np.array_equal(F.down_tucker_cores[0][:3], old.down_tucker_cores[0]))  # the old frame, bitwise

u = t3m.MANIFOLD.randn(F)
print(F.tangent_space_dimension == t3m.manifold_dim(x0.structure))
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

[`fv_aligned_padded_frame(x_old, n, r, hint)`](#t3toolbox.frame_variations_format.fv_aligned_padded_frame)
starts from `T3BasePoint.padded` and turns the new directions toward a **hint**: a tensor whose
projection onto the tangent space should be large. A natural hint is the residual of the
approximation. The returned frame's tangent space holds much more of it:

```python
hint = y - x  # a T3, or a dense array of the same shape
Pa, movements = fv_aligned_padded_frame(x, n, r, hint)
Fa = Pa.frame
print(Fa.down_ranks, Fa.is_orthogonal(), Pa.to_t3().allclose(x0))

captured = lambda frame, h: float(t3m.MANIFOLD.norm(t3m.MANIFOLD.project_ambient(frame, h)))  # norm of the projection
print(captured(Fa, hint) > 1.5 * captured(F, hint))
```

```text
(4, 6, 3) True True
True
```

The alignment is a fixed-point iteration, and `movements` holds how far each pass turned the new
directions. It stops after a pair of passes that both move less than `tol` (default 0.05),
or after `max_passes` passes (default 10). [The aligned padded frame](../aligned_padded_frame.md) explains the
method, its schedule, and what the fixed point does and does not guarantee.

One pass is [`align_padded`](#t3toolbox.frame_variations_format.T3Tangent.align_padded) on a tangent vector at a
padded frame, given the ranks of the old block: the **minimal** ranks of `x_old`. At a converged
frame it no longer moves:

```python
v = t3m.MANIFOLD.project_ambient(F, hint)
F1, movement = v.align_padded(*x.minimal_ranks)
print(F1.down_ranks, float(movement) > 0.1)

Pc, _ = fv_aligned_padded_frame(x, n, r, hint, tol=1e-10, max_passes=300)
_, movement = t3m.MANIFOLD.project_ambient(Pc.frame, hint).align_padded(*x.minimal_ranks)
print(float(movement) < 1e-8)
```

```text
(4, 6, 3) True
True
```

Pass the minimal ranks even when `x_old` stores larger ones. Its stored ranks can give a frame that
is not orthogonal, without an error:

```python
x_big = x.resize(x.shape, (3, 5, 2), (1, 3, 5, 1))  # the same tensor, TT rank 2 not minimal
v_big = t3m.MANIFOLD.project_ambient(t3t.T3BasePoint.padded(x_big, n, (1, 4, 5, 1)).frame, hint)
print(v_big.align_padded(*x_big.minimal_ranks)[0].is_orthogonal())
print(v_big.align_padded(x_big.tucker_ranks, x_big.tt_ranks)[0].is_orthogonal())  # wrong
```

```text
True
False
```

### Start from the zero tensor

The zero tensor at Tucker ranks 0 has an empty frame. Give it as `x_old` to build a frame at any
ranks from scratch, here aligned with the target `y`:

```python
zero = t3t.TuckerTensorTrain.zeros((10, 11, 12), (0, 0, 0), (1, 0, 0, 1))
Pz, _ = fv_aligned_padded_frame(zero, n, r, y)
Fz = Pz.frame
print(Fz.down_ranks, Fz.is_orthogonal(), np.allclose(Pz.to_t3().to_dense(), 0))
print(captured(Fz, y) > 1.5 * captured(t3t.T3BasePoint.padded(zero, n, r).frame, y))
```

```text
(4, 6, 3) True True
True
```

In an optimizer the hint is the gradient of the misfit, and `newton_cg` builds this frame itself;
see [Rank continuation](../rank_continuation.md#the-start-frame-after-a-rank-increase).

### Uniform frames

Complete program: [ranks_uniform_frames.py](../../examples/howdoi/ranks_uniform_frames.py)

The uniform twins take uniform `x_old` and hint, padded to the same `N`.
[`UT3Frame.padded`](#t3toolbox.uniform_frame_variations_format.UT3Frame.padded) returns the frame
in block layout (old slots, then new slots) and the widths of the old block, `split`, which
[`align_padded`](#t3toolbox.uniform_manifold.UT3Tangent.align_padded) needs.
[`ufv_aligned_padded_frame`](#t3toolbox.uniform_frame_variations_format.ufv_aligned_padded_frame)
returns the frame compacted to `level_widths`, by default the widths of the frame of the grown point
padded to its own ranks, so it can stand in for that frame without new shapes. The two layers'
hint-free starts of one point differ (their orthogonalizations pick different signs); the aligned
frames agree, to `tol`:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.uniform_frame_variations_format import ufv_aligned_padded_frame

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
n, r = (4, 6, 3), (1, 4, 3, 1)
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
ux0 = t3t.UniformTuckerTensorTrain.from_t3(x.resize(x.shape, n, r))
uhint = t3t.UniformTuckerTensorTrain.from_t3(y - x)

UF, split = t3t.UT3Frame.padded(ux, n, r)
print(UF, split, UF.is_orthogonal())

UFa, movements = ufv_aligned_padded_frame(ux, n, r, uhint)
print(UFa)
print(t3t.UNIFORM_MANIFOLD.frame(ux0))
print(UFa.is_orthogonal(), np.allclose(UFa.to_ut3().to_dense(), ux0.to_dense()))

captured = lambda frame: float(t3t.UNIFORM_MANIFOLD.norm(t3t.UNIFORM_MANIFOLD.project_ambient(frame, uhint)))
print(captured(UFa) > 1.5 * captured(UF))

UF1, movement = t3t.UNIFORM_MANIFOLD.project_ambient(UF, uhint).align_padded(split)
print(UF1.is_orthogonal(), float(movement) > 0.1)
```

```text
UT3Frame(shape=(10, 11, 12), N=12, nD=6, nU=6, rL=4, rR=4) (5, 3) True
UT3Frame(shape=(10, 11, 12), N=12, nD=6, nU=6, rL=4, rR=4)
UT3Frame(shape=(10, 11, 12), N=12, nD=6, nU=6, rL=4, rR=4)
True True
True
True True
```

If the grown point keeps wider padding, as [above](#uniform-tucker-tensor-trains), pass the widths
of its frame, [`ufv_frame_widths(N, n, r)`](#t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths) of
its padded sizes:

```python
from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths

uw = t3t.UniformTuckerTensorTrain.from_t3(x, n=8, r=6)
uw0 = t3t.UniformTuckerTensorTrain.from_t3(x.resize(x.shape, n, r), n=8, r=6)
print(t3t.UNIFORM_MANIFOLD.frame(uw0))
print(ufv_aligned_padded_frame(uw, n, r, uhint)[0])  # the default: narrower
print(ufv_aligned_padded_frame(uw, n, r, uhint, level_widths=ufv_frame_widths(uw0.N, uw0.n, uw0.r))[0])
```

```text
UT3Frame(shape=(10, 11, 12), N=12, nD=8, nU=8, rL=6, rR=6)
UT3Frame(shape=(10, 11, 12), N=12, nD=6, nU=6, rL=4, rR=4)
UT3Frame(shape=(10, 11, 12), N=12, nD=8, nU=8, rL=6, rR=6)
```

The movement record is an array of length `max_passes`, NaN after the last pass, so that a jitted
loop has a fixed shape.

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
the variations of the hint's projection:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import fv_conversions, fv_operations, padded_frames, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
hint = (y - x).data
x = x.data
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame = fv_conversions.t3_orthogonal_representations(x)[0]
F = padded_frames.fv_padded_frame(old_frame, n, r)
print([D.shape for D in F[0]], fv_operations.fv_frame_orthogonality_residual(F) < 1e-12)
down, up, left, right = F
print(np.allclose(t3_to_dense((down, left)), t3_to_dense(x)))  # the base point is x

project = tv_operations.tv_project_t3_onto_tangent_space
Fa, movements = padded_frames.fv_aligned_padded_frame(old_frame, n, r, hint, project)
print([D.shape for D in Fa[0]], fv_operations.fv_frame_orthogonality_residual(Fa) < 1e-12)

F1, movement = padded_frames.tv_align_padded_frame(F, project(F, hint), (3, 5, 2), (1, 3, 2, 1))  # old frame's ranks
print(float(movement) > 0.1)

empty = padded_frames.fv_empty_frame((10, 11, 12))  # the frame of the zero tensor
Fz = padded_frames.fv_padded_frame(empty, n, r)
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

The raw data of a uniform T3 is
`(tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask))`.
[`ut3_pad_ranks`](#t3toolbox.backend.algebra.ut3_operations.ut3_pad_ranks) widens the padding. To raise the
ranks, round trip through the ragged functions:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, t3_operations, tt_operations, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense, ut3_to_t3

np.random.seed(0)
shape, n, r = (10, 11, 12), (4, 6, 3), (1, 4, 3, 1)
ux = t3_to_ut3(t3t.TuckerTensorTrain.randn(shape, (3, 5, 2), (1, 3, 2, 1)).data)
X = ut3_to_dense(ux)

uw = ut3_operations.ut3_pad_ranks(ux, 8, 6)
print(uw[0].shape, uw[1].shape, uw[3][0].sum(axis=-1), np.allclose(ut3_to_dense(uw), X))

tucker_cores, tt_cores = ut3_to_t3(uw)
x0 = (t3_operations.tucker_change_core_shapes(tucker_cores, shape, n),
      tt_operations.tt_change_core_shapes(tt_cores, n, r))
uy = t3_to_ut3(x0, n=8, r=6)
tucker_ranks, tt_ranks = uy[3][0].sum(axis=-1), uy[3][1].sum(axis=-1)
print(uy[0].shape, tucker_ranks, tt_ranks, np.allclose(ut3_to_dense(uy), X))
print(ranks.compute_minimal_ranks(shape, tucker_ranks, tt_ranks))
```

```text
(3, 8, 12) (3, 6, 8, 6) [3 5 2] True
(3, 8, 12) [4 6 3] [1 4 3 1] True
(array([4, 6, 3]), array([1, 4, 3, 1]))
```

### Uniform frame data

Complete program: [ranks_backend_uniform_frames.py](../../examples/howdoi/ranks_backend_uniform_frames.py)

The old frame comes from
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations).
The aligned frame needs `project` and the widths to compact to;
[`ufv_frame_widths(N, n, r)`](#t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths) gives the widths of
the frame of a point padded to `(N, n, r)`:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ufv_conversions, ufv_masking, ufv_operations, uniform_padded_frames, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
ux, uhint = t3_to_ut3(x.data), t3_to_ut3((y - x).data)
n, r = (4, 6, 3), (1, 4, 3, 1)

old_frame, _ = ufv_conversions.ut3_orthogonal_representations(ux)
F, split = uniform_padded_frames.ufv_padded_frame(old_frame, n, r)
print(F[0].shape, split, ufv_operations.ufv_frame_orthogonality_residual(F) < 1e-12)

project = utv_operations.utv_project_ut3_onto_tangent_space
widths = ufv_masking.ufv_frame_widths(12, max(n), max(r))  # widths of the grown point's frame
Fa, movements = uniform_padded_frames.ufv_aligned_padded_frame(old_frame, n, r, uhint, project, widths)
print(Fa[0].shape, widths, ufv_operations.ufv_frame_orthogonality_residual(Fa) < 1e-12)

F1, movement = uniform_padded_frames.utv_align_padded_frame(F, project(F, uhint), split)
print(float(movement) > 0.1)

empty = uniform_padded_frames.ufv_empty_frame((10, 11, 12))  # the frame of the zero tensor
Fz, split_z = uniform_padded_frames.ufv_padded_frame(empty, n, r)
print(Fz[0].shape, split_z)
```

```text
(3, 6, 12) (5, 3) True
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
- [The aligned padded frame](../aligned_padded_frame.md): how the alignment works and what it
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

Frames and tangent vectors.
[`T3BasePoint.padded`](#t3toolbox.frame_variations_format.T3BasePoint.padded),
[`T3Frame.to_t3`](#t3toolbox.frame_variations_format.T3BasePoint.to_t3),
[`fv_aligned_padded_frame`](#t3toolbox.frame_variations_format.fv_aligned_padded_frame),
[`T3Tangent.align_padded`](#t3toolbox.frame_variations_format.T3Tangent.align_padded),
[`manifold_dim`](#t3toolbox.manifold.manifold_dim).
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient),
[`norm`](#t3toolbox.manifold.ManifoldGeometry.norm).
[`UT3Frame.padded`](#t3toolbox.uniform_frame_variations_format.UT3Frame.padded),
[`UT3Frame.to_ut3`](#t3toolbox.uniform_frame_variations_format.UT3Frame.to_ut3),
[`ufv_aligned_padded_frame`](#t3toolbox.uniform_frame_variations_format.ufv_aligned_padded_frame),
[`UT3Tangent.align_padded`](#t3toolbox.uniform_manifold.UT3Tangent.align_padded).
[`UNIFORM_MANIFOLD`](#t3toolbox.uniform_manifold.UNIFORM_MANIFOLD) is a
[`UniformManifoldGeometry`](#t3toolbox.uniform_manifold.UniformManifoldGeometry):
[`frame`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.frame),
[`project_ambient`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.project_ambient),
[`norm`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.norm)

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
[`padded_frames`](#t3toolbox.backend.algebra.padded_frames):
[`fv_padded_frame`](#t3toolbox.backend.algebra.padded_frames.fv_padded_frame),
[`fv_aligned_padded_frame`](#t3toolbox.backend.algebra.padded_frames.fv_aligned_padded_frame),
[`tv_align_padded_frame`](#t3toolbox.backend.algebra.padded_frames.tv_align_padded_frame),
[`fv_empty_frame`](#t3toolbox.backend.algebra.padded_frames.fv_empty_frame)

Backend, uniform. [`ut3_svd`](#t3toolbox.backend.algebra.ut3_svd):
[`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd).
[`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_pad_ranks`](#t3toolbox.backend.algebra.ut3_operations.ut3_pad_ranks).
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
[`uniform_padded_frames`](#t3toolbox.backend.algebra.uniform_padded_frames):
[`ufv_padded_frame`](#t3toolbox.backend.algebra.uniform_padded_frames.ufv_padded_frame),
[`ufv_aligned_padded_frame`](#t3toolbox.backend.algebra.uniform_padded_frames.ufv_aligned_padded_frame),
[`utv_align_padded_frame`](#t3toolbox.backend.algebra.uniform_padded_frames.utv_align_padded_frame),
[`ufv_empty_frame`](#t3toolbox.backend.algebra.uniform_padded_frames.ufv_empty_frame)
