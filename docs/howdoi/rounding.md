# How do I round a Tucker tensor train with t3svd?

[← All "How do I ...?" pages](index.md)

Call [`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd). With no arguments it is
lossless and removes only the rank that the core shapes prove redundant. With `max_tucker_ranks` /
`max_tt_ranks`, or a tolerance `rtol` / `atol`, it truncates. It returns the rounded T3 and the
singular values of every edge, which tell you how much each rank is worth.

The table gives each operation in each layer, and each column is run as a complete program in the
section its heading links to. Ragged: `x` is a `TuckerTensorTrain`. Uniform: `x` is the padded arrays and
`masks` says which slots are real, and `ut3` is `t3toolbox.uniform`. Backend: `x` is the raw data (`.data`); on the
uniform backend it is the supercores alone, with `shape` and the masks beside it.

| To do | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|---|
| Round losslessly | [`x.t3svd()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) | [`ut3.t3svd(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.t3svd) | [`t3svd(x)`](#t3toolbox.backend.algebra.t3_svd.t3svd) | [`ut3svd(x, shape, masks)`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) |
| Cap the ranks | `x.t3svd(max_tucker_ranks=4, max_tt_ranks=3)` | `ut3.t3svd(x, masks, max_tucker_ranks=4, max_tt_ranks=3)` | `t3svd(x, max_tucker_ranks=4, max_tt_ranks=3)` | `ut3svd(x, shape, masks, max_tucker_ranks=4, max_tt_ranks=3)` |
| Truncate to a tolerance | `x.t3svd(rtol=1e-4)`, unstacked only | none | `t3svd(x, rtol=1e-4)`, unstacked only | none |
| Make the ranks minimal after a cap | [`x.rank_adjustment_sweep('right_to_left')`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep) | [`ut3.rank_adjustment_sweep(x, masks, 'right_to_left')`](#t3toolbox.uniform.tucker_tensor_train.rank_adjustment_sweep) | [`t3_rank_adjustment_sweep(x, 'right_to_left')`](#t3toolbox.backend.algebra.t3_svd.t3_rank_adjustment_sweep) | [`ut3_rank_adjustment_sweep(x, shape, masks, 'right_to_left')`](#t3toolbox.backend.algebra.ut3_svd.ut3_rank_adjustment_sweep) |
| Minimal ranks | [`x.minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks), [`x.has_minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks) | [`ut3.minimal_ranks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.minimal_ranks), [`ut3.has_minimal_ranks(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.has_minimal_ranks) | [`compute_minimal_ranks(shape, n, r)`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks) | `compute_minimal_ranks(shape, n, r)` |
| Is any rank numerically redundant? | [`x.has_numerically_minimal_ranks()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_numerically_minimal_ranks) | none | compare the ranks of `t3svd(x, rtol=1e-9)` | none |
| Boundary TT ranks to 1 | [`x.squash_tails()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) | [`ut3.squash_tails(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.squash_tails) | [`t3_squash_tails(x)`](#t3toolbox.backend.algebra.t3_operations.t3_squash_tails) | [`ut3_squash_tails(ut3_apply_masks(x, shape, masks))`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails), [`ut3_squash_tails_masks(masks)`](#t3toolbox.backend.algebra.ut3_masking.ut3_squash_tails_masks) |
| A T3 from a dense array | [`TuckerTensorTrain.t3svd_dense(T)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense) | none; convert with [`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3) | [`dense_t3svd(T)`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd) | none; convert with `t3_to_ut3` |

In the uniform backend, `n` and `r` are the rank arrays read from the masks. To round `x + u`, for
a tangent vector `u`, back to the ranks of `x`, use
[`MANIFOLD.retract(u)`](#tangent-vectors).

The sections build up from the simplest case: [Tucker tensor trains](#tucker-tensor-trains),
[choosing ranks from the singular values](#choose-ranks-from-the-singular-values),
[stacked](#stacked-tucker-tensor-trains) and [uniform](#uniform-tucker-tensor-trains) T3s,
[tangent vectors](#tangent-vectors), then the [backend](#backend).

## Tucker tensor trains

Complete program: [rounding_t3.py](../../examples/howdoi/rounding_t3.py)

### Round losslessly

A sum adds the ranks, and some of the added rank can be redundant. `t3svd()` with no arguments removes
it and leaves the tensor unchanged:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (8, 3, 3), (1, 8, 3, 1))
z = x + y
Z = z.to_dense()  # dense copy, used only to check the results

print(z.ranks, z.has_minimal_ranks())
print(z.minimal_ranks())

z_exact, ss_tucker, ss_tt = z.t3svd()
print(z_exact.ranks, z_exact.has_minimal_ranks())
print(np.allclose(z_exact.to_dense(), Z))
```

```text
((11, 8, 5), (1, 11, 5, 1)) False
((10, 8, 5), (1, 10, 5, 1))
((10, 8, 5), (1, 10, 5, 1)) True
True
```

[`minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks) are the
smallest ranks that any T3 with these core shapes could need, computed from the shapes alone. Here
mode 0 has size 10, which bounds its Tucker rank and the bond next to it. Boundary TT
ranks above 1 are part of the T3 and are kept;
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) sums over them first.

### Rank that is redundant only numerically

`x + x` is `2 * x`, but its core shapes do not say so. Its ranks are structurally minimal, so the
lossless call keeps them, and the redundant directions show up as zero singular values. Give a
tolerance to drop them;
[`has_numerically_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_numerically_minimal_ranks)
detects the case:

```python
d = x + x
print(d.has_minimal_ranks(), d.has_numerically_minimal_ranks())

d_exact, ss_tucker, ss_tt = d.t3svd()
print(d_exact.tucker_ranks, [int(np.sum(s > 1e-10 * d.norm())) for s in ss_tucker])

d_round, _, _ = d.t3svd(rtol=1e-10)
print(d_round.ranks, np.allclose(d_round.to_dense(), 2 * x.to_dense()))
```

```text
True False
(6, 10, 4) [3, 5, 2]
((3, 5, 2), (1, 3, 2, 1)) True
```

### Cap the ranks

`max_tucker_ranks` and `max_tt_ranks` take one number for every edge, or a sequence with one entry
per edge (`None` leaves that edge uncapped). The lossless singular values, `ss_tucker[i]` for Tucker
edge `i` and `ss_tt[i]` for TT bond `i`, bound the error before you truncate. Let a **tail** be the
norm of the singular values an edge discards. The error is at least the largest tail and at most
the root-sum-square of all tails, so it is within a factor `sqrt(2d - 1)` of the best approximation
at those ranks:

```python
_, ss_tucker, ss_tt = z.t3svd()  # lossless: the full spectra
print([len(s) for s in ss_tucker], [len(s) for s in ss_tt])

z_capped, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(z_capped.ranks)

tails = [np.linalg.norm(s[n:]) for s, n in zip(ss_tucker, z_capped.tucker_ranks)]
tails += [np.linalg.norm(s[r:]) for s, r in zip(ss_tt, z_capped.tt_ranks)]
error = np.linalg.norm(z_capped.to_dense() - Z)
print(max(tails) <= error <= np.linalg.norm(tails))
print(f'relative error {error / np.linalg.norm(Z):.2f}')
```

```text
[10, 8, 5] [1, 10, 5, 1]
((4, 4, 3), (1, 3, 3, 1))
True
relative error 0.32
```

### Minimal ranks after a cap

A cap can leave a rank above its minimum. Above, Tucker rank 0 is 4, but its TT core has bonds 1
and 3, so at most 3 of those directions can be used. The tensor is fine; the rank is wasted.
`t3svd` returns a left-orthogonal T3, and a right-to-left
[`rank_adjustment_sweep`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep)
removes the waste losslessly:

```python
print(z_capped.has_minimal_ranks(), z_capped.minimal_ranks())

z_min = z_capped.rank_adjustment_sweep('right_to_left')
print(z_min.ranks, z_min.has_minimal_ranks())
print(np.allclose(z_min.to_dense(), z_capped.to_dense()))
```

```text
False ((3, 4, 3), (1, 3, 3, 1))
((3, 4, 3), (1, 3, 3, 1)) True
True
```

Lossless rounding never leaves such waste. A cap often does, and a tolerance occasionally does,
so check `has_minimal_ranks` after either.
[T3-SVD and minimal ranks](../t3svd_minimal_ranks.md) explains how the waste arises. To round T3s
whose Tucker factors are tied across modes, pass `sharing=` (see
[Shared Tucker factors](../sharing.md) and
[Round and read the group spectrum](shared_factors.md#round-and-read-the-group-spectrum)).

## Choose ranks from the singular values

Complete program: [rounding_tolerance.py](../../examples/howdoi/rounding_tolerance.py)

[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense) builds a T3 from a
dense array and takes the same truncation arguments. A smooth function sampled on a grid has full
ranks but fast-decaying singular values:

```python
import numpy as np
import t3toolbox as t3t

i, j, k = np.ogrid[1:11, 1:12, 1:13]
T = 1.0 / (i + j + k)  # shape (10, 11, 12)

x, ss_tucker, ss_tt = t3t.TuckerTensorTrain.t3svd_dense(T)
print(x.ranks, np.allclose(x.to_dense(), T))
print(len(ss_tt), np.allclose(ss_tt[0], np.linalg.norm(T)))  # boundary bonds: the norm
for s in ss_tucker:
    print(' '.join(f'{v:.0e}' for v in s[:6] / np.linalg.norm(T)))
```

```text
((10, 11, 12), (1, 10, 12, 1)) True
4 True
1e+00 9e-02 7e-03 5e-04 3e-05 1e-06
1e+00 9e-02 8e-03 6e-04 4e-05 2e-06
1e+00 9e-02 8e-03 6e-04 4e-05 2e-06
```

`rtol` keeps, at each edge, the fewest singular values whose discarded tail is below `rtol` times
the norm of the tensor at that step of the sweep, which is never more than the norm of the input
(`atol`: below `atol`). That bounds each of the `2d - 1` truncation steps, not the total, so the
relative error can exceed `rtol`, by at most `sqrt(2d - 1)`:

```python
nrm = np.linalg.norm(T)
for rtol in [1e-2, 1e-4, 1e-6]:
    x_round, _, _ = x.t3svd(rtol=rtol)
    error = np.linalg.norm(x_round.to_dense() - T) / nrm
    print(rtol, x_round.ranks, error <= np.sqrt(2 * 3 - 1) * rtol, error <= rtol)

x_abs, _, _ = x.t3svd(atol=1e-4 * nrm)  # an absolute tolerance; here the same cut as rtol=1e-4
print(x_abs.ranks)
```

```text
0.01 ((2, 2, 2), (1, 2, 2, 1)) True False
0.0001 ((4, 4, 4), (1, 4, 4, 1)) True True
1e-06 ((6, 6, 6), (1, 6, 6, 1)) True True
((4, 4, 4), (1, 4, 4, 1))
```

`t3svd_dense(T, rtol=1e-4)` truncates during the decomposition and gives the same ranks, without
forming the full-rank T3 first.
[How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?](compress.md) covers compressing dense data.

## Stacked Tucker tensor trains

Complete program: [rounding_stacked.py](../../examples/howdoi/rounding_stacked.py)

A stacked T3 holds a batch of T3s with the same shape and ranks. Rounding with caps acts on each
element separately, and the singular values gain the stack axes:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
ys = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1), stack_shape=(4,))
zs = xs + ys

rs, ss_tucker, ss_tt = zs.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(rs.stack_shape, rs.ranks)
print([s.shape for s in ss_tucker])
each = [z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)[0] for z in zs.unstack()]
print(all(np.allclose(e.to_dense(), r) for e, r in zip(each, rs.to_dense())))
```

```text
(4,) ((4, 4, 3), (1, 3, 3, 1))
[(4, 4), (4, 4), (4, 3)]
True
```

A tolerance raises, because the elements could need different ranks and a stack has one set.
Unstack and round each element:

```python
try:
    zs.t3svd(rtol=1e-3)
except ValueError:
    print('rtol on a stack raises ValueError')
print([z.t3svd(rtol=0.1)[0].tucker_ranks for z in zs.unstack()])
```

```text
rtol on a stack raises ValueError
[(3, 3, 3), (4, 6, 4), (3, 5, 2), (4, 5, 3)]
```

A uniform stack can hold [different ranks per element](#uniform-tucker-tensor-trains).

## Uniform Tucker tensor trains

Complete program: [rounding_uniform.py](../../examples/howdoi/rounding_uniform.py)

A uniform T3 is two objects, the padded arrays and the [masks](#t3toolbox.uniform.masks.UT3Masks) that say which of their slots are real.
[`ut3.t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd) takes both and returns both. Rounding lowers the ranks, so the masks it returns are new ones: read
the result through those, not through the masks of the input. The ranks are arrays, read from the masks.

It rounds by maximum rank only, so that the ranks do not depend on the numbers in the cores
([NumPy and JAX](numpy_jax.md#rank-caps-and-tolerances)):

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
z = x + y
uz, masks = ut3.from_t3(z)

uc, c_masks, ss_tucker, ss_tt = ut3.t3svd(uz, masks, max_tucker_ranks=4, max_tt_ranks=3)
zc, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(c_masks.tucker_ranks, c_masks.tt_ranks)
print(np.allclose(ut3.to_dense(uc, c_masks), zc.to_dense()))
print(ss_tucker.shape, ss_tt.shape)  # one padded array each: (d, n) and (d + 1, r)

try:
    ut3.t3svd(uz, masks, rtol=1e-3)
except TypeError:
    print('rtol raises TypeError')
```

```text
[4 4 3] [1 3 3 1]
True
(3, 8) (4, 5)
rtol raises TypeError
```

The padded sizes `n` and `r` stay, whatever the new ranks. `narrowed` drops the padding, from the
[arrays](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.narrowed) and from the [masks](#t3toolbox.uniform.masks.UT3Masks.narrowed):

```python
small, small_masks = uc.narrowed(n=4, r=3), c_masks.narrowed(n=4, r=3)
print(uc)
print(small)
print(np.allclose(ut3.to_dense(small, small_masks), zc.to_dense()))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=8, r=5)
UT3Supercores(shape=(10, 11, 12), N=12, n=4, r=3)
True
```

[`ut3.rank_adjustment_sweep`](#t3toolbox.uniform.tucker_tensor_train.rank_adjustment_sweep) removes the rank the cap wasted, as in the ragged case:

```python
um, m_masks = ut3.rank_adjustment_sweep(uc, c_masks, 'right_to_left')
print(m_masks.tucker_ranks, ut3.has_minimal_ranks(um, m_masks), ut3.allclose(um, uc, m_masks, c_masks))
```

```text
[3 4 3] True True
```

The direction matters. A `t3svd` result needs `'right_to_left'`; the other direction keeps the tensor
but can leave some of the waste:

```python
uc2, masks2, _, _ = ut3.t3svd(uz, masks, max_tucker_ranks=(5, 1, 4))
for direction in ['right_to_left', 'left_to_right']:
    w, w_masks = ut3.rank_adjustment_sweep(uc2, masks2, direction)
    print(direction, ut3.allclose(w, uc2, w_masks, masks2), ut3.has_minimal_ranks(w, w_masks))
```

```text
right_to_left True True
left_to_right True False
```

On a stack, the caps may differ per element: pass arrays of shape `(d,) + stack_shape` and
`(d + 1,) + stack_shape`. This rounds `z` to two ranks in one call:

```python
zz, zz_masks = ut3.from_t3(t3t.TuckerTensorTrain.stack([z, z]))
r2, r2_masks, _, _ = ut3.t3svd(
    zz, zz_masks, max_tucker_ranks=np.array([[2, 4]] * 3), max_tt_ranks=np.array([[2, 4]] * 4))
print(r2_masks.tucker_ranks.tolist(), r2_masks.tt_ranks.tolist())  # rows: edges; columns: stack elements

a, _, _ = z.t3svd(max_tucker_ranks=2, max_tt_ranks=2)
b, _, _ = z.t3svd(max_tucker_ranks=4, max_tt_ranks=4)
R2 = ut3.to_dense(r2, r2_masks)
print(np.allclose(R2[0], a.to_dense()), np.allclose(R2[1], b.to_dense()))
```

```text
[[2, 4], [2, 4], [2, 4]] [[1, 1], [2, 4], [2, 4], [1, 1]]
True True
```

[Uniform ranks and varieties](../uniform_ranks_and_varieties.md) explains why ranks may vary across
a uniform stack.

## Tangent vectors

Complete program: [rounding_tangent.py](../../examples/howdoi/rounding_tangent.py)

For a tangent vector `u` at `x`, the T3 `x + u` has doubled ranks.
[`to_t3_fixed_environment`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_fixed_environment) gives it with the first and the last TT rank of `x`.
[`MANIFOLD.retract`](#t3toolbox.manifold.ManifoldGeometry.retract) rounds it back to the ranks of
`x` with `t3svd`:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.MANIFOLD.base_point(x)
u = 0.1 * t3t.MANIFOLD.randn(p.frame)

shifted = (p.as_tangent() + u).to_t3_fixed_environment()  # x + u
print(shifted.ranks)

x_new = t3t.MANIFOLD.retract(p, u)
by_hand, _, _ = shifted.t3svd(max_tucker_ranks=x.tucker_ranks, max_tt_ranks=x.tt_ranks)
print(x_new.ranks, np.allclose(x_new.to_dense(), by_hand.to_dense()))
```

```text
((6, 10, 4), (1, 6, 4, 1))
((3, 5, 2), (1, 3, 2, 1)) True
```

On the uniform layer it is [`ut3.MANIFOLD.retract(p, u, masks)`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.retract), and the backend functions are
[`tv_retract`](#t3toolbox.backend.algebra.tv_operations.tv_retract) and
[`utv_retract`](#t3toolbox.backend.algebra.utv_operations.utv_retract).
[How do I work with tangent vectors?](tangent_vectors.md#retract) covers `retract` with the rest of
the tangent-vector operations.

## Backend

Every method above delegates to a plain function on raw arrays.

### Ragged cores

Complete program: [rounding_backend_t3.py](../../examples/howdoi/rounding_backend_t3.py)

The raw data of a T3 is `(tucker_cores, tt_cores)`. Read the ranks off the core shapes. The
rounding functions are in [`t3toolbox.backend.algebra.t3_svd`](#t3toolbox.backend.algebra.t3_svd), and
[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd) returns `((tucker_cores, tt_cores), ss_tucker, ss_tt)`
with `d` and `d + 1` singular-value arrays:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, t3_linalg, t3_svd
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense


def ranks_of(x):  # (Tucker ranks, TT ranks) of raw T3 data
    tucker_cores, tt_cores = x
    return (tuple(B.shape[-2] for B in tucker_cores),
            tuple(G.shape[-3] for G in tt_cores) + (tt_cores[-1].shape[-1],))


np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (8, 3, 3), (1, 8, 3, 1)).data
z = t3_linalg.t3_add(x, y)
Z = t3_to_dense(z)

print(ranks_of(z), ranks.compute_minimal_ranks((10, 11, 12), *ranks_of(z)))

z_exact, ss_tucker, ss_tt = t3_svd.t3svd(z)
print(ranks_of(z_exact), np.allclose(t3_to_dense(z_exact), Z))

z_capped, _, _ = t3_svd.t3svd(z, max_tucker_ranks=4, max_tt_ranks=3)
z_min = t3_svd.t3_rank_adjustment_sweep(z_capped, 'right_to_left')
print(ranks_of(z_capped), ranks_of(z_min), np.allclose(t3_to_dense(z_min), t3_to_dense(z_capped)))

d, _, _ = t3_svd.t3svd(t3_linalg.t3_add(x, x), rtol=1e-10)  # numerically redundant rank
print(ranks_of(d))
```

```text
((11, 8, 5), (1, 11, 5, 1)) ((10, 8, 5), (1, 10, 5, 1))
((10, 8, 5), (1, 10, 5, 1)) True
((4, 4, 3), (1, 3, 3, 1)) ((3, 4, 3), (1, 3, 3, 1)) True
((3, 5, 2), (1, 3, 2, 1))
```

[`dense_t3svd`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd) builds T3 data from a dense array, with the
same return layout:

```python
i, j, k = np.ogrid[1:11, 1:12, 1:13]
T = 1.0 / (i + j + k)
t, ss_tucker, ss_tt = t3_svd.dense_t3svd(T, rtol=1e-4)
print(ranks_of(t), np.linalg.norm(t3_to_dense(t) - T) <= np.sqrt(5) * 1e-4 * np.linalg.norm(T))
```

```text
((4, 4, 4), (1, 4, 4, 1)) True
```

### Uniform supercores

Complete program: [rounding_backend_uniform.py](../../examples/howdoi/rounding_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`,
and a rank is the number of `True` entries in its mask row.
[`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) returns `(cores, masks, ss_tucker, ss_tt)`, the singular
values as padded arrays of shape `(d,) + stack_shape + (n,)` and `(d + 1,) + stack_shape + (r,)`.
The padded sizes stay;
[`ut3_narrowed`](#t3toolbox.backend.algebra.ut3_operations.ut3_narrowed) drops the padding:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, ut3_operations, ut3_svd
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
z, shape, z_masks = t3_to_ut3((x + y).data)

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

Z = dense(z, z_masks)

cores, masks, ss_tucker, ss_tt = ut3_svd.ut3svd(z, shape, z_masks, max_tucker_ranks=4, max_tt_ranks=3)
tucker_mask, tt_mask = masks
print(cores[0].shape, cores[1].shape, ss_tucker.shape, ss_tt.shape)
print(tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1))
print(ranks.compute_minimal_ranks(shape, tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1)))

cores_min, masks_min = ut3_svd.ut3_rank_adjustment_sweep(cores, shape, masks, 'right_to_left')
print(masks_min[0].sum(axis=-1), np.allclose(dense(cores_min, masks_min), dense(cores, masks)))

cores_n, masks_n = ut3_operations.ut3_narrowed(cores, masks, n=4, r=3)
print(cores_n[0].shape, cores_n[1].shape, np.allclose(dense(cores_n, masks_n), dense(cores, masks)))
```

```text
(3, 8, 12) (3, 5, 8, 5) (3, 8) (4, 5)
[4 4 3] [1 3 3 1]
(array([3, 4, 3]), array([1, 3, 3, 1]))
[3 4 3] True
(3, 4, 12) (3, 3, 4, 3) True
```

## See also

- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md): the operations that make ranks grow.
- [How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?](compress.md): `t3svd_dense` and the error guarantee.
- [How do I change the ranks of a Tucker tensor train?](ranks.md): raise the ranks, and choose them.
- [How do I orthogonalize a Tucker tensor train?](orthogonalize.md): the left-orthogonal form `t3svd` returns.
- [How do I work with stacked objects?](stacking.md)
- [How do I work with tangent vectors?](tangent_vectors.md#retract): `retract`.
- [How do I use shared Tucker factors?](shared_factors.md#round-and-read-the-group-spectrum): rounding with tied factors.
- [T3-SVD and minimal ranks](../t3svd_minimal_ranks.md): why a cap can leave non-minimal ranks.
- [Uniform ranks and varieties](../uniform_ranks_and_varieties.md): ranks in a uniform stack.
- [Shared Tucker factors](../sharing.md): `t3svd(sharing=...)` and grouped spectra.
- [Rank continuation](../rank_continuation.md): growing ranks from the singular values.
- [Batching and stacking](../batching_and_stacking.md): stack axes.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense),
[`rank_adjustment_sweep`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep),
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails),
[`ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ranks),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks),
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks),
[`has_numerically_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_numerically_minimal_ranks),
[`stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack),
[`unstack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.unstack),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd),
[`rank_adjustment_sweep`](#t3toolbox.uniform.tucker_tensor_train.rank_adjustment_sweep),
[`minimal_ranks`](#t3toolbox.uniform.tucker_tensor_train.minimal_ranks),
[`has_minimal_ranks`](#t3toolbox.uniform.tucker_tensor_train.has_minimal_ranks),
[`squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails),
[`allclose`](#t3toolbox.uniform.tucker_tensor_train.allclose),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`narrowed`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.narrowed).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`narrowed`](#t3toolbox.uniform.masks.UT3Masks.narrowed),
[`tucker_ranks`](#t3toolbox.uniform.masks.UT3Masks.tucker_ranks),
[`tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks).
[`UT3ManifoldGeometry`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry):
[`retract`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.retract)

Tangent vectors. [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`retract`](#t3toolbox.manifold.ManifoldGeometry.retract).
[`T3Tangent.to_t3_fixed_environment`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_fixed_environment)

Backend, ragged T3s. [`t3_svd`](#t3toolbox.backend.algebra.t3_svd):
[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd),
[`t3_rank_adjustment_sweep`](#t3toolbox.backend.algebra.t3_svd.t3_rank_adjustment_sweep),
[`dense_t3svd`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd).
[`ranks`](#t3toolbox.backend.algebra.ranks):
[`compute_minimal_ranks`](#t3toolbox.backend.algebra.ranks.compute_minimal_ranks).
[`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`t3_squash_tails`](#t3toolbox.backend.algebra.t3_operations.t3_squash_tails).
[`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):
[`t3_add`](#t3toolbox.backend.algebra.t3_linalg.t3_add).
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense).
[`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_retract`](#t3toolbox.backend.algebra.tv_operations.tv_retract)

Backend, uniform T3s. [`ut3_svd`](#t3toolbox.backend.algebra.ut3_svd):
[`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd),
[`ut3_rank_adjustment_sweep`](#t3toolbox.backend.algebra.ut3_svd.ut3_rank_adjustment_sweep).
[`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_narrowed`](#t3toolbox.backend.algebra.ut3_operations.ut3_narrowed).
[`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_retract`](#t3toolbox.backend.algebra.utv_operations.utv_retract)
