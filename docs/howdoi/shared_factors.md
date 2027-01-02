# How do I use shared Tucker factors?

[← All "How do I ...?" pages](index.md)

Tie the Tucker factors of several modes together: those modes then use **one** factor, the same
array. Say which modes are tied with a `sharing` spec, one hashable label per mode: modes with
equal labels share a factor, so `(0, 0, 1)` ties modes 0 and 1 and leaves mode 2 alone. Tied modes
need equal mode sizes. Enter the shared format with
[`x.share(sharing)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.share), then pass `sharing=`
to every operation that could untie it: rounding, rank changes, and, for tangent vectors, the
geometry [`shared(MANIFOLD, sharing)`](#t3toolbox.manifold.shared) in place of
`MANIFOLD`. A shared T3 is an ordinary `TuckerTensorTrain`; what sharing buys is fewer degrees of
freedom and one basis informed by all the tied modes, not a smaller object.

The tables give each operation in each layer, and each column is run as a complete program in the
section its heading links to. Ragged: `x`, `frame`, `u` are objects.
Uniform: they are padded arrays, `masks` says which of their slots are real, and `ut3` is `t3toolbox.uniform`. Backend: they are the raw data (`.data`), and
`groups = validate_sharing(sharing, shape)`.

**Tucker tensor trains**

| To do | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores-and-frames) |
|---|---|---|---|---|
| Enter the shared format | [`x.share(sharing, ...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.share) | none; share the ragged T3, then [`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3) | [`t3_share_tucker_factors(x, sharing, ...)`](#t3toolbox.backend.algebra.t3_svd.t3_share_tucker_factors) | none; share the ragged data, then [`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) |
| Are the factors tied? | [`x.has_shared_tucker_factors(sharing)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_shared_tucker_factors) | [`ut3.has_shared_tucker_factors(x, masks, sharing)`](#t3toolbox.uniform.tucker_tensor_train.has_shared_tucker_factors) | [`tucker_factors_shared(tucker_cores, sharing)`](#t3toolbox.backend.algebra.sharing.tucker_factors_shared), [`tucker_sharing_residual(tucker_cores, sharing)`](#t3toolbox.backend.algebra.sharing.tucker_sharing_residual) | [`ut3_tucker_factors_shared(x, shape, masks, sharing)`](#t3toolbox.backend.algebra.sharing.ut3_tucker_factors_shared), [`ut3_sharing_residual(x, shape, masks, sharing)`](#t3toolbox.backend.algebra.sharing.ut3_sharing_residual) |
| Tie nearly-tied factors by averaging | [`shared(COREWISE, sharing).base_point(x)`](#t3toolbox.manifold.CorewiseGeometry.base_point) | [`ut3.shared(ut3.COREWISE, sharing).base_point(x, masks)`](#t3toolbox.uniform.manifold.UT3CorewiseGeometry.base_point) | [`tucker_tie_factors(tucker_cores, sharing)`](#t3toolbox.backend.algebra.sharing.tucker_tie_factors) | [`ut3_tie_tucker_factors(x, shape, masks, sharing)`](#t3toolbox.backend.algebra.sharing.ut3_tie_tucker_factors) |
| Round, and get the group spectrum | [`x.t3svd(sharing=sharing, ...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) | [`ut3.t3svd(x, masks, sharing=sharing, ...)`](#t3toolbox.uniform.tucker_tensor_train.t3svd) | [`t3svd(x, sharing=sharing, ...)`](#t3toolbox.backend.algebra.t3_svd.t3svd) | [`ut3svd(x, shape, masks, sharing=sharing, ...)`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) |
| Minimal ranks | [`x.minimal_ranks(sharing=sharing)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks) | [`ut3.minimal_ranks(x, masks, sharing=sharing)`](#t3toolbox.uniform.tucker_tensor_train.minimal_ranks) | [`compute_minimal_ranks(shape, n, r, sharing=sharing)`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks) | the same, rank arrays |
| Remove wasted rank | [`x.rank_adjustment_sweep('right_to_left', sharing=sharing)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep) | [`ut3.rank_adjustment_sweep(x, masks, 'right_to_left', sharing=sharing)`](#t3toolbox.uniform.tucker_tensor_train.rank_adjustment_sweep) | [`t3_rank_adjustment_sweep(x, 'right_to_left', sharing=sharing)`](#t3toolbox.backend.algebra.t3_svd.t3_rank_adjustment_sweep) | [`ut3_rank_adjustment_sweep(x, shape, masks, 'right_to_left', sharing=sharing)`](#t3toolbox.backend.algebra.ut3_svd.ut3_rank_adjustment_sweep) |
| Raise the ranks, same tensor | [`x.resize(x.shape, n, r, sharing=sharing)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize) | [`ut3.apply_masks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.apply_masks), read through [`masks.augmented(n, r)`](#t3toolbox.uniform.masks.UT3Masks.augmented) | [`tucker_change_core_shapes`](#t3toolbox.backend.algebra.t3_operations.tucker_change_core_shapes) and [`tt_change_core_shapes`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes), then `tucker_tie_factors` | [`ut3_apply_masks(x, shape, masks)`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks), read through [`ut3_augment_masks(masks, n, r)`](#t3toolbox.backend.algebra.ut3_masking.ut3_augment_masks) |
| Which ranks to raise next | [`x.continuation_ranks(sharing=sharing)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks), unstacked only | [`ut3.continuation_ranks(x, masks, sharing=sharing)`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks), unstacked only | [`compute_continuation_ranks(shape, ss_tucker, ss_tt, sharing=sharing)`](#t3toolbox.backend.algebra.ranks.compute_continuation_ranks) | [`ut3_continuation_ranks(x, shape, masks, sharing=sharing)`](#t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks) |
| Degrees of freedom | [`manifold_dim(x.structure, sharing=sharing)`](#t3toolbox.manifold.manifold_dim) | [`ut3.tangent_space_dimension(frame, masks, sharing=sharing)`](#t3toolbox.uniform.tangent_vectors.tangent_space_dimension) | [`compute_manifold_dim(shape, n, r, sharing=sharing)`](#t3toolbox.backend.algebra.ranks.compute_manifold_dim) | the same, one call per stack element |

**Tangent vectors.** Ragged: `geom = shared(MANIFOLD, sharing)` and `p = geom.base_point(x)`; on the core space, `shared(COREWISE, sharing)`.
Uniform: `geom = ut3.shared(ut3.MANIFOLD, sharing)` and `p, masks = geom.base_point(x, x_masks)`, and `ut3.shared(ut3.COREWISE, sharing)`. In the backend, `sd` is the frame's companion data.

| To do | [Ragged](#tangent-vectors) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-frames-and-coordinates) | [Uniform backend](#uniform-supercores-and-frames) |
|---|---|---|---|---|
| `x`, tied, at its frame | [`geom.base_point(x)`](#t3toolbox.manifold.SharedManifoldGeometry.base_point) | [`geom.base_point(x, x_masks)`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.base_point) | `frame, centers =` [`t3_orthogonal_representations(x)`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations), then `sd =` [`fv_shared_frame_data(frame, centers, groups)`](#t3toolbox.backend.algebra.sharing.fv_shared_frame_data) | `frame, frame_masks, centers =` [`ut3_orthogonal_representations(x, shape, masks)`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations), then `sd =` [`ufv_shared_frame_data(frame, centers, shape, frame_masks, groups)`](#t3toolbox.backend.algebra.sharing.ufv_shared_frame_data) |
| Random tied vector | [`geom.randn(p)`](#t3toolbox.manifold.SharedManifoldGeometry.randn) | [`geom.randn(p, masks)`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.randn) | random coordinates, then the next row | random supercores, then the next row |
| Tie a vector (orthogonal projection) | [`geom.project_tied(p, g)`](#t3toolbox.manifold.SharedManifoldGeometry.project_tied) | [`geom.project_tied(p, g, masks)`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.project_tied) | [`tv_orthogonal_gauge_projection(frame, g, shared_data=sd)`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection) | [`utv_orthogonal_gauge_projection(frame, g, shape, frame_masks, shared_data=sd)`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection) |
| Is a vector tied? | `geom.project_tied(p, u)` equals `u` | `geom.project_tied(p, u, masks)` equals `u` | [`fv_tied_coordinates_residual(u, sd)`](#t3toolbox.backend.algebra.sharing.fv_tied_coordinates_residual) | [`ufv_tied_coordinates_residual(u, shape, masks, sd)`](#t3toolbox.backend.algebra.sharing.ufv_tied_coordinates_residual) |
| Project a T3 or a dense tensor | [`geom.project_ambient(p, y)`](#t3toolbox.manifold.SharedManifoldGeometry.project_ambient) | [`geom.project_ambient(p, y, masks, y_masks)`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.project_ambient), a T3 only | [`tv_project_t3_onto_tangent_space(frame, y, shared_data=sd)`](#t3toolbox.backend.algebra.tv_operations.tv_project_t3_onto_tangent_space), [`tv_project_dense_onto_tangent_space`](#t3toolbox.backend.algebra.tv_operations.tv_project_dense_onto_tangent_space) | [`utv_project_ut3_onto_tangent_space(frame, y, shape, frame_masks, y_masks, shared_data=sd)`](#t3toolbox.backend.algebra.utv_operations.utv_project_ut3_onto_tangent_space) |
| Inner product, norm | [`geom.inner(u, v)`](#t3toolbox.manifold.SharedManifoldGeometry.inner), [`geom.norm(u)`](#t3toolbox.manifold.SharedManifoldGeometry.norm): unchanged by sharing | `geom.inner(u, v, masks)`, `geom.norm(u, masks)`: unchanged by sharing | as without sharing ([Arithmetic](arithmetic.md#tangent-vectors)) | as without sharing |
| Step to a new point, keeping the ties | [`geom.retract(p, u)`](#t3toolbox.manifold.SharedManifoldGeometry.retract) | [`geom.retract(p, u, masks)`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.retract) | [`tv_retract(frame, centers, u, shared_data=sd)`](#t3toolbox.backend.algebra.tv_operations.tv_retract) | [`utv_retract(frame, centers, u, shape, frame_masks, shared_data=sd)`](#t3toolbox.backend.algebra.utv_operations.utv_retract) |
| A vector as a tied T3 | `TuckerTensorTrain(*tv_to_t3(frame.data, u.coordinates, shared_data=`[`geom.shared_frame_data(p)`](#t3toolbox.manifold.SharedManifoldGeometry.shared_frame_data)`))` | none | [`tv_to_t3(frame, u, shared_data=sd)`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) | [`utv_to_ut3(frame, u, shared_data=sd)`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3) |
| Move a vector to another tangent space | [`geom.transport(u, new_p)`](#t3toolbox.manifold.SharedManifoldGeometry.transport) | [`geom.transport(u, new_p, masks, new_masks)`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.transport) | `tv_project_t3_onto_tangent_space(new_frame, z, shared_data=new_sd)` as in [Tangent vectors](tangent_vectors.md), `z = t3_squash_tails(tv_to_t3(frame, u), *tv_to_t3_boundaries(frame, u))` | `utv_project_ut3_onto_tangent_space` as in [Tangent vectors](tangent_vectors.md), with `shared_data=new_sd` |
| Corewise geometry: the tied vector of a covector | [`shared(COREWISE, sharing).riesz(g)`](#t3toolbox.manifold.CorewiseGeometry.riesz) | [`ut3.shared(ut3.COREWISE, sharing).riesz(g, masks)`](#t3toolbox.uniform.manifold.UT3CorewiseGeometry.riesz) | [`fv_share_tucker_coordinates_corewise(g, groups)`](#t3toolbox.backend.algebra.sharing.fv_share_tucker_coordinates_corewise) | [`ufv_share_tucker_coordinates_corewise(g, shape, masks, groups)`](#t3toolbox.backend.algebra.sharing.ufv_share_tucker_coordinates_corewise), with `masks = ufv_corewise_coordinate_masks(masks)` (of the point's two masks) |

An optimizer takes a shared geometry wherever it takes `MANIFOLD`, and keeps every iterate tied
([Optimizing over shared factors](../sharing.md#optimizing-over-shared-factors)).

The sections build up from the simplest case: [Tucker tensor trains](#tucker-tensor-trains),
[when sharing fits](#when-sharing-fits), [stacked](#stacked-tucker-tensor-trains) and
[uniform](#uniform-tucker-tensor-trains) T3s, [tangent vectors](#tangent-vectors), then the
[backend](#backend).

## Tucker tensor trains

Complete program: [shared_factors_t3.py](../../examples/howdoi/shared_factors_t3.py)

Modes 0 and 1 have the same size, so they can share a factor:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
sharing = (0, 0, 1)  # modes 0 and 1 share a factor; mode 2 has its own
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results
```

### Enter the shared format

[`share`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.share) finds, for each group, the basis
that serves all its modes best, and rounds to the ranks you ask for. The tied factor is one array,
used at every mode of the group, and
[`has_shared_tucker_factors`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_shared_tucker_factors)
checks the tie:

```python
xs = x.share(sharing, max_tucker_ranks=3)
print(xs.ranks)
print(xs.tucker_cores[0] is xs.tucker_cores[1])
print(bool(x.has_shared_tucker_factors(sharing)), bool(xs.has_shared_tucker_factors(sharing)))
print(f'relative error {np.linalg.norm(xs.to_dense() - X) / np.linalg.norm(X):.2f}')
```

```text
((3, 3, 2), (1, 2, 2, 1))
True
False True
relative error 0.28
```

The error is the price of tying: `x` has unrelated factors at modes 0 and 1, and one basis of
three vectors cannot serve both. With no cap, `share` is lossless and the group's rank grows to
hold both factors. A tolerance (`rtol`, `atol`) selects the rank instead, as in
[rounding](rounding.md#choose-ranks-from-the-singular-values):

```python
xl = x.share(sharing)
print(xl.ranks, xl.allclose(x))
```

```text
((6, 6, 2), (1, 2, 2, 1)) True
```

Sharing ties the factors, not the tensor's entries: a shared T3 need not be symmetric in its tied
modes, because the TT cores stay free.

```python
Z = xs.to_dense()
print(np.allclose(Z, Z.transpose(1, 0, 2)))
```

```text
False
```

`has_shared_tucker_factors` raises, rather than returning `False`, when the ranks within a group
differ, since such factors cannot be one array:

```python
y = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 4, 2), (1, 2, 2, 1))
try:
    y.has_shared_tucker_factors(sharing)
except ValueError:
    print('unequal Tucker ranks in a group raise ValueError')
```

```text
unequal Tucker ranks in a group raise ValueError
```

### Round and read the group spectrum

[`t3svd(sharing=...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) rounds with one
basis per group. Plain `t3svd` treats each mode on its own, and here it unties the group:

```python
y, _, _ = xs.t3svd(sharing=sharing, max_tucker_ranks=2)
print(y.ranks, y.tucker_cores[0] is y.tucker_cores[1])

untied, _, _ = xs.t3svd()
print(untied.ranks)
```

```text
((2, 2, 2), (1, 2, 2, 1)) True
((2, 3, 2), (1, 2, 2, 1))
```

At a tied mode it reports the **group spectrum**: the singular values of the group's
matricizations placed side by side, the same array at every mode of the group.
[What the group spectrum is](../sharing.md#what-the-group-spectrum-is) explains why this is the
right spectrum for a shared factor. Its squares sum to `k` times the squared norm, for a group of
`k` modes:

```python
_, ss_tucker, ss_tt = xs.t3svd(sharing=sharing)  # lossless: the full spectra
print(np.array_equal(ss_tucker[0], ss_tucker[1]))

Xs = xs.to_dense()
side_by_side = np.concatenate([Xs.reshape(10, -1), Xs.transpose(1, 0, 2).reshape(10, -1)], axis=1)
print(np.allclose(ss_tucker[0], np.linalg.svd(side_by_side, compute_uv=False)[:3]))
print(np.isclose(np.sum(ss_tucker[0] ** 2), 2 * np.sum(Xs ** 2)))
```

```text
True
True
True
```

`t3svd(sharing=...)` needs factors that are already tied. In safe mode (the default) it checks, and
raises on untied input; enter with `share` first:

```python
try:
    x.t3svd(sharing=sharing)
except ValueError:
    print('untied factors: t3svd(sharing=...) raises ValueError')
```

```text
untied factors: t3svd(sharing=...) raises ValueError
```

### Ranks with shared factors

Without sharing, a Tucker rank can be at most `r[i] * r[i+1]`. A shared basis vector is useless
only if it is useless for every mode of its group, so for a group these limits add up. Here
`r[0] * r[1] = 2` at mode 0, but the group can use rank 3. So pass `sharing=` to
[`minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks) and
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks), here and on a frame:

```python
print(xs.minimal_ranks(), xs.has_minimal_ranks())  # per-mode limits: not what you want here
print(xs.minimal_ranks(sharing=sharing), xs.has_minimal_ranks(sharing=sharing))
```

```text
((2, 3, 2), (1, 2, 2, 1)) False
((3, 3, 2), (1, 2, 2, 1)) True
```

The same holds for
[`rank_adjustment_sweep`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep):
without `sharing=` it cuts mode 0 to rank 2 and unties the group. Both keep the tensor:

```python
a = xs.rank_adjustment_sweep('right_to_left')
b = xs.rank_adjustment_sweep('right_to_left', sharing=sharing)
print(a.ranks, a.allclose(xs))
print(b.ranks, b.allclose(xs), b.tucker_cores[0] is b.tucker_cores[1])
```

```text
((2, 3, 2), (1, 2, 2, 1)) True
((3, 3, 2), (1, 2, 2, 1)) True True
```

To grow the ranks, [`continuation_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks)
treats a group as one edge, with one decision for all its modes, and
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize) pads the shared factor once.
Without `sharing=`, `resize` pads each mode separately: the values stay equal, but the factors are
no longer one array:

```python
n, r = xs.continuation_ranks(sharing=sharing)
print(n, r)

x0 = xs.resize(xs.shape, n, r, sharing=sharing)
print(x0.allclose(xs), x0.tucker_cores[0] is x0.tucker_cores[1])

z = xs.resize(xs.shape, n, r)  # no sharing=
print(z.tucker_cores[0] is z.tucker_cores[1], bool(z.has_shared_tucker_factors(sharing)))
```

```text
(4, 4, 3) (1, 3, 3, 1)
True True
False True
```

[`oversampled_ranks(p, sharing=...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.oversampled_ranks)
also takes `sharing=`, and so does [`ut3.oversampled_ranks`](#t3toolbox.uniform.tucker_tensor_train.oversampled_ranks). For a frame at the grown point,
`T3BasePoint.augmented(x, n, r, sharing=sharing)`, or `augmented_base_point` of `t3toolbox.uniform`
([Frames for a grown point](ranks.md#frames-for-a-grown-point)).

## When sharing fits

Complete program: [shared_factors_when.py](../../examples/howdoi/shared_factors_when.py)

Share factors when the tied modes live in the same space, for example the two inputs of a
symmetric function. Then one basis serves both at no cost in rank or accuracy, and the shared T3
has fewer degrees of freedom: [`manifold_dim(..., sharing=...)`](#t3toolbox.manifold.manifold_dim)
counts them. When the ranks are minimal both without and with sharing, as here, a group of `k`
modes with rank `n` and mode size `N` saves `(k - 1) * n * (N - n)`, here `5 * (10 - 5) = 25`.
(When they are not, compare the two counts instead: in the [first example](#ranks-with-shared-factors)
the unshared count is taken at a lower rank at mode 0, and the saving is smaller.)

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m

sharing = (0, 0, 1)
i, j, k = np.ogrid[0:10, 0:10, 0:12]
T = 1.0 / (1 + i + j + 0.5 * k)  # symmetric in i and j


def error(y, T):  # relative error of a T3 y against a dense T
    return np.linalg.norm(y.to_dense() - T) / np.linalg.norm(T)


x, ss_tucker, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-4)
xs = x.share(sharing, rtol=1e-4)
print(x.ranks, xs.ranks)
print(x.has_minimal_ranks(), xs.has_minimal_ranks(sharing=sharing))
print(t3m.manifold_dim(x.structure), t3m.manifold_dim(xs.structure, sharing=sharing))
print(np.isclose(error(xs, T), error(x, T), rtol=1e-3))  # the same accuracy
```

```text
((5, 5, 5), (1, 5, 5, 1)) ((5, 5, 5), (1, 5, 5, 1))
True True
210 185
True
```

For a tensor symmetric in the `k` modes of a group, the group spectrum is the single-mode spectrum
times `sqrt(k)` (here `sqrt(2)`), since the `k` matricizations are the same matrix:

```python
_, ss_shared, _ = xs.t3svd(sharing=sharing)
print(np.allclose(ss_shared[0], np.sqrt(2) * ss_tucker[0][:5], rtol=1e-3))
```

```text
True
```

When the modes do not share a space, one basis has to hold both, and at the same tolerance the
shared T3 is less accurate. Sometimes, as here, the group also needs more rank, which cancels the
saving. Mode 1 varies four times faster than mode 0:

```python
T2 = 1.0 / (1 + i + 4 * j + 0.5 * k)
x2, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T2, rtol=1e-4)
x2s = x2.share(sharing, rtol=1e-4)
print(x2.ranks, x2s.ranks)
print(t3m.manifold_dim(x2.structure), t3m.manifold_dim(x2s.structure, sharing=sharing))
print(error(x2s, T2) > error(x2, T2))
```

```text
((5, 4, 5), (1, 5, 5, 1)) ((5, 5, 5), (1, 5, 5, 1))
184 185
True
```

## Stacked Tucker tensor trains

Complete program: [shared_factors_stacked.py](../../examples/howdoi/shared_factors_stacked.py)

A stack of T3s has one sharing spec for all its elements, and the check gives one answer per
element. Caps work on a stack; a tolerance raises, because the elements could need different
ranks:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
sharing = (0, 0, 1)
xs = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1), stack_shape=(4,))

ys = xs.share(sharing, max_tucker_ranks=3)
print(ys.stack_shape, ys.ranks)
print(ys.has_shared_tucker_factors(sharing))

try:
    xs.share(sharing, rtol=1e-3)
except ValueError:
    print('rtol on a stack raises ValueError')
```

```text
(4,) ((3, 3, 2), (1, 2, 2, 1))
[ True  True  True  True]
rtol on a stack raises ValueError
```

## Uniform Tucker tensor trains

Complete program: [shared_factors_uniform.py](../../examples/howdoi/shared_factors_uniform.py)

The uniform layer has no `share`: share the ragged T3, then convert. The tie survives the conversion, and
[`ut3.t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd),
[`ut3.rank_adjustment_sweep`](#t3toolbox.uniform.tucker_tensor_train.rank_adjustment_sweep) and the rank functions
take `sharing=`. The singular values come as one padded array with
a row per mode, and the group spectrum is the same row at both tied modes:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
sharing = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1)).share(sharing, max_tucker_ranks=3)
ux, x_masks = ut3.from_t3(x)
print(ut3.has_shared_tucker_factors(ux, x_masks, sharing))

uy, y_masks, ss_tucker, ss_tt = ut3.t3svd(ux, x_masks, sharing=sharing, max_tucker_ranks=2)
y, _, _ = x.t3svd(sharing=sharing, max_tucker_ranks=2)
print(y_masks.tucker_ranks, np.allclose(ut3.to_dense(uy, y_masks), y.to_dense()))
print(ss_tucker.shape, np.allclose(ss_tucker[0], ss_tucker[1]))

uz, z_masks = ut3.rank_adjustment_sweep(ux, x_masks, 'right_to_left', sharing=sharing)
print(z_masks.tucker_ranks, ut3.allclose(uz, ux, z_masks, x_masks))
```

```text
True
[2 2 2] True
(3, 3) True
[3 3 2] True
```

To raise the ranks, see [Ranks](ranks.md#uniform-tucker-tensor-trains): tied modes that are given one rank keep one mask, and stay tied.

The shared geometry is [`ut3.shared(ut3.MANIFOLD, sharing)`](#t3toolbox.uniform.manifold.shared), with the members of the
[ragged one](#tangent-vectors). Its retraction keeps the tie:

```python
geom = ut3.shared(ut3.MANIFOLD, sharing)
p, masks = geom.base_point(ux, x_masks)
u = geom.randn(p, masks)
uw, w_masks = geom.retract(p, 0.1 * u, masks)
print(type(p).__name__, type(u).__name__, ut3.has_shared_tucker_factors(uw, w_masks, sharing))
```

```text
UT3BasePointSupercores UT3TangentSupercores True
```

## Tangent vectors

Complete program: [shared_factors_tangent.py](../../examples/howdoi/shared_factors_tangent.py)

The shared T3s of fixed ranks form a smaller manifold inside the manifold of all T3s of those
ranks. [`shared(MANIFOLD, sharing)`](#t3toolbox.manifold.shared) is its geometry, a
[`SharedManifoldGeometry`](#t3toolbox.manifold.SharedManifoldGeometry): use it wherever you would use
`MANIFOLD` ([Tangent vectors](tangent_vectors.md)). Its tangent space depends on the point, not only on
the frame, so its members take the base point where `MANIFOLD`'s take a frame. Its base point is the
ordinary `T3BasePoint`, and its vectors are ordinary `T3Tangent`s that are **tied**: they move the
group's factors together.

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m
from t3toolbox.backend.algebra import tv_operations

np.random.seed(0)
sharing = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1)).share(sharing, max_tucker_ranks=3)

geom = t3t.shared(t3t.MANIFOLD, sharing)
p = geom.base_point(x)
frame = p.frame
u = geom.randn(p)  # a random tied vector
print(geom, type(p).__name__, type(u).__name__)
print(u.is_gauged())
```

```text
shared(MANIFOLD, (0, 0, 1)) T3BasePoint T3Tangent
True
```

### Count the dimensions

[`manifold_dim(..., sharing=...)`](#t3toolbox.manifold.manifold_dim) is the dimension of the
shared tangent space, and so is `frame.tangent_space_dimension(sharing=...)`; without `sharing=` both count the
unshared one, which is larger. Random tied
vectors span exactly the shared dimension:

```python
us = geom.randn(p, tangent_stack_shape=(100,))  # 100 tied vectors
spanned = np.linalg.matrix_rank(us.to_dense().reshape(100, -1), tol=1e-8)
print(spanned, t3m.manifold_dim(x.structure, sharing=sharing), t3m.manifold_dim(x.structure))
```

```text
55 55 69
```

### Tie a vector, or project a tensor

[`geom.project_tied`](#t3toolbox.manifold.SharedManifoldGeometry.project_tied) is the orthogonal
projection onto the tied vectors: it moves a vector of the unshared tangent space as little as
possible, in the Hilbert-Schmidt metric of the tensors.
[`geom.project_ambient`](#t3toolbox.manifold.SharedManifoldGeometry.project_ambient) projects a T3
or a dense tensor straight onto them. Inner products and norms are those of the base geometry:

```python
g = t3m.MANIFOLD.randn(frame)  # an untied vector
t = geom.project_tied(p, g)
G, T, U = g.to_dense(), t.to_dense(), u.to_dense()
print(np.allclose(geom.project_tied(p, t).to_dense(), T))  # t is tied
print(np.isclose(np.sum((G - T) * U), 0.0))              # G - T is orthogonal to the tied vector u

Y = np.random.randn(10, 10, 12)
q = geom.project_ambient(p, Y)
print(np.allclose(geom.project_tied(p, q).to_dense(), q.to_dense()))
print(np.isclose(geom.inner(u, t), np.sum(U * T)))
```

```text
True
True
True
True
```

### Retract and transport

[`geom.retract`](#t3toolbox.manifold.SharedManifoldGeometry.retract) steps from `x` along a tied
vector and lands on a shared T3 at the ranks of `x`. `MANIFOLD.retract` would round each mode on
its own and untie the group:

```python
x_new = geom.retract(p, 0.1 * u)
print(x_new.ranks, x_new.tucker_cores[0] is x_new.tucker_cores[1])
print(bool(t3m.MANIFOLD.retract(p, 0.1 * u).has_shared_tucker_factors(sharing)))

def gap(t):  # distance between the retraction and x + t * u
    return np.linalg.norm(geom.retract(p, t * u).to_dense() - x.to_dense() - t * U)
print(gap(1e-3) < gap(1e-2) / 50)  # shrinks like t ** 2: they agree to first order
```

```text
((3, 3, 2), (1, 2, 2, 1)) True
False
True
```

`u.to_t3()` gives the T3 of a tied vector with untied factors: its group ranks even differ. The
backend [`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) with the frame's companion data
builds it tied:

```python
print(u.to_t3().tucker_ranks)

sd = geom.shared_frame_data(p)
tied = t3t.TuckerTensorTrain(*tv_operations.tv_to_t3(frame.data, u.coordinates, shared_data=sd))
print(tied.tucker_ranks, tied.tucker_cores[0] is tied.tucker_cores[1], np.allclose(tied.to_dense(*u.to_t3_boundaries()), U))
```

```text
(5, 6, 4)
(6, 6, 4) True True
```

[`geom.transport`](#t3toolbox.manifold.SharedManifoldGeometry.transport) moves a vector to the
tangent space at the new point, tied there:

```python
new_p = geom.base_point(x_new)
v = geom.transport(u, new_p)
print(v.is_gauged(), np.allclose(geom.project_tied(new_p, v).to_dense(), v.to_dense()))
```

```text
True True
```

### What the shared geometry checks

In safe mode, `retract` raises on an untied vector, so that a vector is never tied behind your back. `base_point` behaves the other way: it ties untied factors silently by averaging them, so the
base point can be a different point than the one you passed:

```python
try:
    geom.retract(p, g)
except ValueError:
    print('retract of an untied vector raises ValueError')

y = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1))  # untied
print(geom.base_point(y).to_t3().allclose(y))
```

```text
retract of an untied vector raises ValueError
False
```

[Shared Tucker factors](../sharing.md) lists every check, and
[Tangent vectors](tangent_vectors.md#what-safe-mode-checks) the ones the base geometry makes.

### The corewise geometry

[`shared(COREWISE, sharing)`](#t3toolbox.manifold.shared) is `COREWISE` with tied factors, where
a vector is a plain change of the cores, tied when the group's Tucker arrays are equal. Its Riesz map
averages them, its random vectors are tied, and the retraction adds the vector to the cores:

```python
cgeom = t3t.shared(t3t.COREWISE, sharing)
g = x.apply_corewise_transpose([np.random.randn(5, N) for N in x.shape], np.random.randn(5))   # a covector
c = cgeom.riesz(g)  # the tied vector that represents it
dB = c.tucker_coordinates
print(np.allclose(dB[0], dB[1]), np.allclose(dB[0], (g.tucker_coordinates[0] + g.tucker_coordinates[1]) / 2))

x_c = cgeom.retract(x, c)
print(x_c.tucker_cores[0] is x_c.tucker_cores[1])
print(np.allclose(x_c.tucker_cores[0], x.tucker_cores[0] + dB[0]))
```

```text
True True
True
True
```

## Backend

Every method above delegates to a plain function on raw arrays. The sharing functions are in
[`t3toolbox.backend.algebra.sharing`](#t3toolbox.backend.algebra.sharing).
[`validate_sharing`](#t3toolbox.backend.algebra.sharing.validate_sharing) turns a spec into the groups of
modes that some functions take. The backend checks no numerical preconditions: a function that
needs tied factors gives a wrong answer on untied ones, without an error.

### Ragged cores

Complete program: [shared_factors_backend_t3.py](../../examples/howdoi/shared_factors_backend_t3.py)

[`t3_share_tucker_factors`](#t3toolbox.backend.algebra.t3_svd.t3_share_tucker_factors) returns the shared
data and its singular values, like [`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd):

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, sharing, t3_operations, t3_svd, tt_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
shape, labels = (10, 10, 12), (0, 0, 1)
x = t3t.TuckerTensorTrain.randn(shape, (3, 3, 2), (1, 2, 2, 1)).data
print(sharing.validate_sharing(labels, shape))

xs, ss_tucker, ss_tt = t3_svd.t3_share_tucker_factors(x, labels, max_tucker_ranks=3)
tucker_cores, tt_cores = xs
print([B.shape for B in tucker_cores], tucker_cores[0] is tucker_cores[1])
print(bool(sharing.tucker_factors_shared(x[0], labels)), bool(sharing.tucker_factors_shared(tucker_cores, labels)))
print(float(sharing.tucker_sharing_residual(tucker_cores, labels)))
```

```text
((0, 1), (2,))
[(3, 10), (3, 10), (2, 12)] True
False True
0.0
```

[`t3svd(x, sharing=...)`](#t3toolbox.backend.algebra.t3_svd.t3svd) does not check that the factors are
tied. On untied factors it changes the tensor, so check first, or tie with
[`tucker_tie_factors`](#t3toolbox.backend.algebra.sharing.tucker_tie_factors), which averages each
group's factors (it changes the tensor too, unless they were tied already) and leaves the TT cores to you:

```python
y, _, _ = t3_svd.t3svd(x, sharing=labels)  # x is untied
print(np.allclose(t3_to_dense(y), t3_to_dense(x)))

tied = sharing.tucker_tie_factors(x[0], labels)  # the T3 (tied, x[1]) keeps x's TT cores
print(tied[0] is tied[1], bool(sharing.tucker_factors_shared(tied, labels)))
```

```text
False
True True
```

On tied data, the rounding, the rank functions and a resize that keeps the tie:

```python
y, ss_tucker, ss_tt = t3_svd.t3svd(xs, sharing=labels, max_tucker_ranks=2)
print([B.shape for B in y[0]], y[0][0] is y[0][1])

z = t3_svd.t3_rank_adjustment_sweep(xs, 'right_to_left', sharing=labels)
print([B.shape for B in z[0]], np.allclose(t3_to_dense(z), t3_to_dense(xs)))

n, r = (3, 3, 2), (1, 2, 2, 1)
print(ranks.compute_minimal_ranks(shape, n, r), ranks.compute_minimal_ranks(shape, n, r, sharing=labels))
print(ranks.compute_manifold_dim(shape, n, r, sharing=labels))

_, ss_tucker, ss_tt = t3_svd.t3svd(xs, sharing=labels)  # lossless: the full spectra
new_n, new_r = ranks.compute_continuation_ranks(shape, ss_tucker, ss_tt, sharing=labels)
print(new_n, new_r)

grown = (sharing.tucker_tie_factors(t3_operations.tucker_change_core_shapes(tucker_cores, shape, new_n), labels),
         tt_operations.tt_change_core_shapes(tt_cores, new_n, new_r))
print([B.shape for B in grown[0]], grown[0][0] is grown[0][1], np.allclose(t3_to_dense(grown), t3_to_dense(xs)))
```

```text
[(2, 10), (2, 10), (2, 12)] True
[(3, 10), (3, 10), (2, 12)] True
((2, 3, 2), (1, 2, 2, 1)) ((3, 3, 2), (1, 2, 2, 1))
55
(4, 4, 3) (1, 3, 3, 1)
[(4, 10), (4, 10), (3, 12)] True True
```

### Ragged frames and coordinates

Complete program: [shared_factors_backend_tangent.py](../../examples/howdoi/shared_factors_backend_tangent.py)

The shared geometry needs, besides the frame, a companion computed once from it and the point's centers
(the second result of the orthogonalization):
[`fv_shared_frame_data(frame, centers, groups)`](#t3toolbox.backend.algebra.sharing.fv_shared_frame_data). Pass it
as `shared_data=` to the gauge projection, which then ties, and to the retraction, which then
keeps the tie. Its `svd_s` holds the group spectrum of each group of two or more modes:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_operations, sharing, tv_operations
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
labels = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1)).share(labels, max_tucker_ranks=3).data
groups = sharing.validate_sharing(labels, (10, 10, 12))

frame, centers = t3_orthogonal_representations(x)
sd = sharing.fv_shared_frame_data(frame, centers, groups)
print([s.shape for s in sd.svd_s])

g = fv_operations.fv_coordinates_randn(fv_operations.fv_coordinate_shapes(frame)) # untied, not gauged
u = tv_operations.tv_orthogonal_gauge_projection(frame, g, shared_data=sd)
print(sharing.fv_tied_coordinates_residual(g, sd) > 0.1, sharing.fv_tied_coordinates_residual(u, sd) < 1e-12)
print(tv_operations.tv_gauge_residual(frame, u) < 1e-12)

step = (tuple(0.1 * V for V in u[0]), tuple(0.1 * H for H in u[1]))
x_new = tv_operations.tv_retract(frame, centers, step, shared_data=sd)
print(x_new[0][0] is x_new[0][1], bool(sharing.tucker_factors_shared(x_new[0], labels)))

x_plus_u = (u[0], u[1][:-1] + (u[1][-1] + centers[1][-1],))  # add Hc[d-1] to the last TT slot
shifted = tv_operations.tv_to_t3(frame, x_plus_u, shared_data=sd)  # x + u, tied
closed = t3_to_dense(shifted, *tv_operations.tv_to_t3_boundaries(frame, x_plus_u))
print(shifted[0][0] is shifted[0][1], np.allclose(closed, t3_to_dense(x) + tv_operations.tv_to_dense(frame, u)))
```

```text
[(3,)]
True True
True
True True
True True
```

Projecting a T3 works the same way:

```python
y = t3t.TuckerTensorTrain.randn((10, 10, 12), (2, 2, 2), (1, 2, 2, 1)).data
p = tv_operations.tv_project_t3_onto_tangent_space(frame, y, shared_data=sd)
print(sharing.fv_tied_coordinates_residual(p, sd) < 1e-12)
```

```text
True
```

In the corewise geometry a vector is a change of the cores, shaped like them, and tying it needs
only the groups.
[`fv_share_tucker_coordinates_corewise`](#t3toolbox.backend.algebra.sharing.fv_share_tucker_coordinates_corewise)
averages the group's Tucker coordinates. The retraction adds the vector to the cores; tie the sum,
as the frontend does:

```python
gc = (tuple(np.random.randn(*B.shape) for B in x[0]), tuple(np.random.randn(*G.shape) for G in x[1]))
c = sharing.fv_share_tucker_coordinates_corewise(gc, groups)
print(np.allclose(c[0][0], c[0][1]))

tucker_c, tt_c = cw.corewise_add(x, c)
x_c = (sharing.tucker_tie_factors(tucker_c, labels), tt_c)
print(x_c[0][0] is x_c[0][1], np.allclose(x_c[0][0], x[0][0] + c[0][0]))
```

```text
True
True True
```

### Uniform supercores and frames

Complete program: [shared_factors_backend_uniform.py](../../examples/howdoi/shared_factors_backend_uniform.py)

The uniform functions mirror the ragged ones. Uniform coordinates are built as on
[the tangent-vector page](tangent_vectors.md#backend-uniform-frames-and-coordinates): fill supercores of the
shapes `ufv_coordinate_shapes(frame)` gives. A function that takes coordinates and no frame takes the masks they
are read through, [`ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks) of the
frame's.

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import (sharing, ufv_conversions, ufv_masking, ufv_operations, ut3_operations, ut3_svd,
                                       utv_operations)
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
labels = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1))
ux, shape, masks = t3_to_ut3(x.share(labels, max_tucker_ranks=3).data)
groups = sharing.validate_sharing(labels, shape)
print(sharing.ut3_tucker_factors_shared(ux, shape, masks, labels))
untied, _, untied_masks = t3_to_ut3(x.data)
print(sharing.ut3_tucker_factors_shared(untied, shape, untied_masks, labels))
tied = sharing.ut3_tie_tucker_factors(untied, shape, untied_masks, labels)
print(sharing.ut3_tucker_factors_shared(tied, shape, untied_masks, labels))

uy, uy_masks, ss_tucker, ss_tt = ut3_svd.ut3svd(ux, shape, masks, sharing=labels, max_tucker_ranks=2)
print(uy_masks[0].sum(axis=-1), np.array_equal(ss_tucker[0], ss_tucker[1]))
uz, uz_masks = ut3_svd.ut3_rank_adjustment_sweep(ux, shape, masks, 'right_to_left', sharing=labels)

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

print(uz_masks[0].sum(axis=-1), np.allclose(dense(uz, uz_masks), dense(ux, masks)))

frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(ux, shape, masks)  # centers: (Vc, Hc)
coordinate_masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
sd = sharing.ufv_shared_frame_data(frame, centers, shape, frame_masks, groups)
g = tuple(np.random.randn(*s) for s in ufv_operations.ufv_coordinate_shapes(frame))  # untied, not gauged
u = utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks, shared_data=sd)
print(sharing.ufv_tied_coordinates_residual(u, shape, coordinate_masks, sd) < 1e-12)

ux_new, new_masks = utv_operations.utv_retract(frame, centers, (0.1 * u[0], 0.1 * u[1]), shape, frame_masks, shared_data=sd)
print(sharing.ut3_tucker_factors_shared(ux_new, shape, new_masks, labels))
```

```text
True
False
True
[2 2 2] True
[3 3 2] True
True
True
```

The corewise frame is [`ut3_corewise_frame(x)`](#t3toolbox.backend.algebra.ufv_conversions.ut3_corewise_frame).
Corewise coordinates have the supercores' shapes, and
[`ufv_corewise_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_corewise_coordinate_masks) gives
the masks they are read through, those of the corewise frame, from the point's. Tie them, then add them to the
supercores with [`ut3_corewise_add`](#t3toolbox.backend.algebra.ut3_operations.ut3_corewise_add):

```python
gc = (np.random.randn(*ux[0].shape), np.random.randn(*ux[1].shape))
c = sharing.ufv_share_tucker_coordinates_corewise(gc, shape, ufv_masking.ufv_corewise_coordinate_masks(masks), groups)
print(np.allclose(c[0][0], c[0][1]))

ux_c = ut3_operations.ut3_corewise_add(ux, c)  # at the masks of ux
print(sharing.ut3_tucker_factors_shared(ux_c, shape, masks, labels))
```

```text
True
True
```

## See also

- [How do I round a Tucker tensor train with t3svd?](rounding.md): `t3svd`, its truncation options and singular values.
- [How do I change the ranks of a Tucker tensor train?](ranks.md): raising ranks, minimal ranks, and frames for a grown point.
- [How do I work with tangent vectors?](tangent_vectors.md): frames, gauges, projections and retractions.
- [How do I turn the numerical safety checks on and off?](safety.md): the checks, and how to turn them off.
- [Shared Tucker factors](../sharing.md): the format, the grouped rounding, the group spectrum,
  optimizing over shared factors, and weights with sharing.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`share`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.share),
[`has_shared_tucker_factors`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_shared_tucker_factors),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense),
[`get_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.get_minimal_ranks),
[`minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks),
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks),
[`rank_adjustment_sweep`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep),
[`continuation_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks),
[`oversampled_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.oversampled_ranks),
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize),
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`apply_masks`](#t3toolbox.uniform.tucker_tensor_train.apply_masks),
[`UT3Masks.augmented`](#t3toolbox.uniform.masks.UT3Masks.augmented),
[`continuation_ranks`](#t3toolbox.uniform.tucker_tensor_train.continuation_ranks),
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`has_shared_tucker_factors`](#t3toolbox.uniform.tucker_tensor_train.has_shared_tucker_factors),
[`t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd),
[`rank_adjustment_sweep`](#t3toolbox.uniform.tucker_tensor_train.rank_adjustment_sweep),
[`minimal_ranks`](#t3toolbox.uniform.tucker_tensor_train.minimal_ranks),
[`oversampled_ranks`](#t3toolbox.uniform.tucker_tensor_train.oversampled_ranks),
[`allclose`](#t3toolbox.uniform.tucker_tensor_train.allclose),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`tangent_space_dimension`](#t3toolbox.uniform.tangent_vectors.tangent_space_dimension),
[`shared`](#t3toolbox.uniform.manifold.shared), which returns a
[`UT3SharedManifoldGeometry`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry):
[`base_point`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.base_point),
[`randn`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.randn),
[`retract`](#t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.retract)

Geometries. [`shared`](#t3toolbox.manifold.shared) returns a
[`SharedManifoldGeometry`](#t3toolbox.manifold.SharedManifoldGeometry) on `MANIFOLD`:
[`base_point`](#t3toolbox.manifold.SharedManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.SharedManifoldGeometry.randn),
[`project_tied`](#t3toolbox.manifold.SharedManifoldGeometry.project_tied),
[`project_ambient`](#t3toolbox.manifold.SharedManifoldGeometry.project_ambient),
[`inner`](#t3toolbox.manifold.SharedManifoldGeometry.inner),
[`retract`](#t3toolbox.manifold.SharedManifoldGeometry.retract),
[`transport`](#t3toolbox.manifold.SharedManifoldGeometry.transport),
[`shared_frame_data`](#t3toolbox.manifold.SharedManifoldGeometry.shared_frame_data).
On `COREWISE` it returns a [`CorewiseGeometry`](#t3toolbox.manifold.CorewiseGeometry) with the sharing:
[`base_point`](#t3toolbox.manifold.CorewiseGeometry.base_point),
[`randn`](#t3toolbox.manifold.CorewiseGeometry.randn),
[`riesz`](#t3toolbox.manifold.CorewiseGeometry.riesz),
[`retract`](#t3toolbox.manifold.CorewiseGeometry.retract);
[`apply_corewise_transpose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_transpose).
[`manifold_dim`](#t3toolbox.manifold.manifold_dim),
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD), [`COREWISE`](#t3toolbox.manifold.COREWISE),
[`T3Tangent.is_gauged`](#t3toolbox.tangent_vectors.T3Tangent.is_gauged),
[`T3BasePoint.augmented`](#t3toolbox.tangent_vectors.T3BasePoint.augmented),
[`augmented_base_point`](#t3toolbox.uniform.augmented_frames.augmented_base_point)

Backend. [`sharing`](#t3toolbox.backend.algebra.sharing):
[`validate_sharing`](#t3toolbox.backend.algebra.sharing.validate_sharing),
[`tucker_factors_shared`](#t3toolbox.backend.algebra.sharing.tucker_factors_shared),
[`tucker_sharing_residual`](#t3toolbox.backend.algebra.sharing.tucker_sharing_residual),
[`tucker_tie_factors`](#t3toolbox.backend.algebra.sharing.tucker_tie_factors),
[`fv_shared_frame_data`](#t3toolbox.backend.algebra.sharing.fv_shared_frame_data),
[`fv_tied_coordinates_residual`](#t3toolbox.backend.algebra.sharing.fv_tied_coordinates_residual),
[`fv_share_tucker_coordinates_corewise`](#t3toolbox.backend.algebra.sharing.fv_share_tucker_coordinates_corewise),
[`ut3_tucker_factors_shared`](#t3toolbox.backend.algebra.sharing.ut3_tucker_factors_shared),
[`ut3_sharing_residual`](#t3toolbox.backend.algebra.sharing.ut3_sharing_residual),
[`ut3_tie_tucker_factors`](#t3toolbox.backend.algebra.sharing.ut3_tie_tucker_factors),
[`ufv_shared_frame_data`](#t3toolbox.backend.algebra.sharing.ufv_shared_frame_data),
[`ufv_tied_coordinates_residual`](#t3toolbox.backend.algebra.sharing.ufv_tied_coordinates_residual),
[`ufv_share_tucker_coordinates_corewise`](#t3toolbox.backend.algebra.sharing.ufv_share_tucker_coordinates_corewise).
[`t3_svd`](#t3toolbox.backend.algebra.t3_svd):
[`t3_share_tucker_factors`](#t3toolbox.backend.algebra.t3_svd.t3_share_tucker_factors),
[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd),
[`t3_rank_adjustment_sweep`](#t3toolbox.backend.algebra.t3_svd.t3_rank_adjustment_sweep).
[`ut3_svd`](#t3toolbox.backend.algebra.ut3_svd):
[`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd),
[`ut3_rank_adjustment_sweep`](#t3toolbox.backend.algebra.ut3_svd.ut3_rank_adjustment_sweep),
[`ut3_continuation_ranks`](#t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_augment_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_augment_masks).
[`ranks`](#t3toolbox.backend.algebra.ranks):
[`compute_minimal_ranks`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks),
[`compute_manifold_dim`](#t3toolbox.backend.algebra.ranks.compute_manifold_dim),
[`compute_continuation_ranks`](#t3toolbox.backend.algebra.ranks.compute_continuation_ranks).
[`t3_operations.tucker_change_core_shapes`](#t3toolbox.backend.algebra.t3_operations.tucker_change_core_shapes),
[`tt_operations.tt_change_core_shapes`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes).
[`fv_conversions.t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations),
[`ufv_conversions.ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations),
[`ufv_conversions.ut3_corewise_frame`](#t3toolbox.backend.algebra.ufv_conversions.ut3_corewise_frame),
[`ufv_masking.ufv_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks),
[`ufv_masking.ufv_corewise_coordinate_masks`](#t3toolbox.backend.algebra.ufv_masking.ufv_corewise_coordinate_masks),
[`ufv_operations.ufv_coordinate_shapes`](#t3toolbox.backend.algebra.ufv_operations.ufv_coordinate_shapes).
[`corewise.corewise_add`](#t3toolbox.backend.base.corewise.corewise_add).
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations):
[`fv_coordinates_randn`](#t3toolbox.backend.algebra.fv_operations.fv_coordinates_randn),
[`fv_coordinate_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_coordinate_shapes).
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection),
[`tv_gauge_residual`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual),
[`tv_retract`](#t3toolbox.backend.algebra.tv_operations.tv_retract),
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3),
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense),
[`tv_project_t3_onto_tangent_space`](#t3toolbox.backend.algebra.tv_operations.tv_project_t3_onto_tangent_space),
[`tv_project_dense_onto_tangent_space`](#t3toolbox.backend.algebra.tv_operations.tv_project_dense_onto_tangent_space).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection),
[`utv_retract`](#t3toolbox.backend.algebra.utv_operations.utv_retract),
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3),
[`utv_to_ut3_boundaries`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3_boundaries),
[`ut3_corewise_add`](#t3toolbox.backend.algebra.ut3_operations.ut3_corewise_add),
[`utv_project_ut3_onto_tangent_space`](#t3toolbox.backend.algebra.utv_operations.utv_project_ut3_onto_tangent_space).
[`t3_conversions.t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense),
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense),
[`ut3_masking.ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks)
