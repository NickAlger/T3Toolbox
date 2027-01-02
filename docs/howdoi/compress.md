# How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?

[← All "How do I ...?" pages](index.md)

Call [`TuckerTensorTrain.t3svd_dense(T, rtol=1e-6)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense).
The relative error of the result is at most `sqrt(2d - 1) * rtol` for a `d`-mode array. Check it
against `T`, and read what you saved from the ranks and from `size` (entries of the tensor) against
`data_size` (numbers stored). A smooth function compresses well; noise and kinks do not. When memory
is the limit, cap the ranks instead of giving a tolerance.

The table gives each step in each layer. There is no dense decomposition into a uniform T3:
compress to a ragged T3 and convert it. Backend: `x` is the raw data (`.data`); on the
uniform backend it is the supercores alone, with `shape` and the masks beside it.

| To do | [Frontend](#compress-a-function-sampled-on-a-grid) | [Ragged backend](#backend) |
|---|---|---|
| Compress to a relative tolerance | [`TuckerTensorTrain.t3svd_dense(T, rtol=1e-6)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense) | [`dense_t3svd(T, rtol=1e-6)`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd) |
| Compress to an absolute tolerance | `TuckerTensorTrain.t3svd_dense(T, atol=1e-6)` | `dense_t3svd(T, atol=1e-6)` |
| [Cap the ranks](#cap-the-ranks-instead) | `TuckerTensorTrain.t3svd_dense(T, max_tucker_ranks=4, max_tt_ranks=4)` | `dense_t3svd(T, max_tucker_ranks=4, max_tt_ranks=4)` |
| [A stack of arrays](#stacked-arrays) | `TuckerTensorTrain.t3svd_dense(TS, stack_shape=(3,), max_tucker_ranks=4, max_tt_ranks=4)` | `dense_t3svd(TS, stack_shape=(3,), ...)` |
| Check the error | `np.linalg.norm(x.to_dense() - T)` | `np.linalg.norm(t3_to_dense(x) - T)` |
| Count what is stored | [`x.size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.size), [`x.data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size), [`x.ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ranks) | `T.size`, `sum(a.size for a in x[0] + x[1])` |
| [Round further](#choose-the-accuracy) | [`x.t3svd(rtol=1e-4)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) | [`t3svd(x, rtol=1e-4)`](#t3toolbox.backend.algebra.t3_svd.t3svd) |
| Remove wasted rank | [`x.rank_adjustment_sweep('right_to_left')`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep) | [`t3_rank_adjustment_sweep(x, 'right_to_left')`](#t3toolbox.backend.algebra.t3_svd.t3_rank_adjustment_sweep) |
| Save | [`x.save('x.npz')`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save) | [`save_core_families('x.npz', x)`](#t3toolbox.backend.base.common.save_core_families) |
| Go uniform | [`ut3.from_t3(x)`](#t3toolbox.uniform.tucker_tensor_train.from_t3), with `ut3` for `t3toolbox.uniform` | [`t3_to_ut3(x)`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) |
| [A tensor train, or a Tucker decomposition, instead](#other-formats) | none; convert a T3 ([Tensor trains](tensor_trains.md)) | [`dense_ttsvd(T)`](#t3toolbox.backend.algebra.t3_svd.dense_ttsvd), [`dense_tucker_svd(T)`](#t3toolbox.backend.algebra.t3_svd.dense_tucker_svd) |
| [The array does not fit in memory](#when-the-array-does-not-fit-in-memory) | none; fit a T3 from samples instead | none |

How to read the singular values that `t3svd_dense` also returns, and how rounding works, is on
[the rounding page](rounding.md).

## Compress a function sampled on a grid

Complete program: [compress_t3.py](../../examples/howdoi/compress_t3.py)

Sample the function on a grid with `np.meshgrid(..., indexing='ij')` (the default `'xy'` swaps the
first two axes), compress, and check the error against the array:

```python
import numpy as np
import t3toolbox as t3t

axes = [np.linspace(0, 1, N) for N in (20, 21, 22, 23)]
x0, x1, x2, x3 = np.meshgrid(*axes, indexing='ij', sparse=True)
T = 1.0 / np.sqrt(1.0 + x0**2 + x1**2 + x2**2 + x3**2)  # shape (20, 21, 22, 23)

x, ss_tucker, ss_tt = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-6)
error = np.linalg.norm(x.to_dense() - T) / np.linalg.norm(T)
print(x.ranks)
print(error <= np.sqrt(2 * 4 - 1) * 1e-6)
print(x.size, x.data_size, x.size // x.data_size)  # entries, numbers stored, ratio
```

```text
((4, 4, 4, 4), (1, 4, 4, 4, 1))
True
212520 504 421
```

With `sparse=True` the grid axes stay one-dimensional and broadcasting builds `T`, so only `T`
itself is full size.

### Smooth and rough data

How far a tensor compresses depends on the data, not on the library. A kink, or noise, needs high
rank as soon as the tolerance is below its size:

```python
np.random.seed(0)
kink = np.abs(x0 + x1 - x2 - x3)
noisy = T + 1e-3 * np.random.randn(*T.shape)
for name, A in [('smooth', T), ('kink', kink), ('noisy', noisy)]:
    for rtol in [1e-2, 1e-4]:
        a, _, _ = t3t.TuckerTensorTrain.t3svd_dense(A, rtol=rtol)
        print(f'{name:6} {rtol:.0e}', a.ranks, a.data_size < a.size)
```

```text
smooth 1e-02 ((2, 2, 2, 2), (1, 2, 2, 2, 1)) True
smooth 1e-04 ((3, 3, 3, 3), (1, 3, 3, 3, 1)) True
kink   1e-02 ((8, 7, 6, 6), (1, 7, 9, 6, 1)) True
kink   1e-04 ((20, 21, 22, 23), (1, 20, 148, 23, 1)) True
noisy  1e-02 ((2, 2, 2, 2), (1, 2, 2, 2, 1)) True
noisy  1e-04 ((20, 21, 22, 23), (1, 20, 373, 23, 1)) False
```

The noisy tensor compresses well at `rtol=1e-2`, above the noise; below it, the T3 stores more
numbers than the array has entries.

### Choose the accuracy

`rtol` bounds the error of each of the `2d - 1` truncation steps, not the total, so the relative
error can exceed `rtol`, by at most `sqrt(2d - 1)`
([the bound](rounding.md#choose-ranks-from-the-singular-values)). A sweep over tolerances shows
what each digit of accuracy costs:

```python
nrm = np.linalg.norm(T)
for rtol in [1e-2, 1e-4, 1e-6, 1e-8]:
    a, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=rtol)
    error = np.linalg.norm(a.to_dense() - T) / nrm
    print(f'{rtol:.0e}', a.ranks, a.data_size, error <= rtol, error <= np.sqrt(7) * rtol)
```

```text
1e-02 ((2, 2, 2, 2), (1, 2, 2, 2, 1)) 196 True True
1e-04 ((3, 3, 3, 3), (1, 3, 3, 3, 1)) 330 True True
1e-06 ((4, 4, 4, 4), (1, 4, 4, 4, 1)) 504 True True
1e-08 ((5, 5, 5, 5), (1, 5, 6, 5, 1)) 780 False True
```

At `1e-8` the error is above `rtol` but within the bound. To guarantee a relative error `eps`, ask
for `rtol = eps / sqrt(2d - 1)`. `atol` is the same rule with an absolute
threshold in place of `rtol` times the norm.

Each sweep step above decomposes the dense array again. Compressing once, at the finest tolerance
you might want, and rounding that T3 with [`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd)
is cheaper, and here picks the same ranks:

```python
fine, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-10)
for rtol in [1e-2, 1e-4, 1e-6]:
    a, _, _ = fine.t3svd(rtol=rtol)
    b, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=rtol)
    print(f'{rtol:.0e}', a.ranks == b.ranks)
```

```text
1e-02 True
1e-04 True
1e-06 True
```

The errors of the two steps add (triangle inequality), so make the first one much smaller than the
second.

### Cap the ranks instead

When memory, not accuracy, is the limit, cap the ranks: `max_tucker_ranks` and `max_tt_ranks` take
one number for every edge or one per edge. Then read the error off the result. To price ranks before you compress, read `data_size` off a
[`zeros`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros) T3 with those ranks
([choose the ranks](ranks.md#choose-the-ranks) has more):

```python
print(t3t.TuckerTensorTrain.zeros(T.shape, (3, 3, 3, 3), (1, 3, 3, 3, 1)).data_size)

c, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, max_tucker_ranks=3, max_tt_ranks=3)
error = np.linalg.norm(c.to_dense() - T) / nrm
print(c.ranks, c.data_size, f'relative error {error:.0e}')
```

```text
330
((3, 3, 3, 3), (1, 3, 3, 3, 1)) 330 relative error 2e-05
```

Caps and a tolerance can be given together; each edge then gets at most the smaller of the two
ranks, and sometimes less. A cap can leave a rank above its minimum, so check
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks)
([minimal ranks after a cap](rounding.md#minimal-ranks-after-a-cap)):

```python
c2, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-8, max_tt_ranks=4)
print(c2.ranks, c2.has_minimal_ranks())
c3 = c2.rank_adjustment_sweep('right_to_left')
print(c3.ranks, np.allclose(c3.to_dense(), c2.to_dense()))
```

```text
((5, 5, 5, 4), (1, 4, 4, 4, 1)) False
((4, 5, 5, 4), (1, 4, 4, 4, 1)) True
```

### After compressing

Save the T3 with [`save`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save)
([more](create.md#save-and-load)), and convert it to a uniform T3 for `jit` with
[`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3), which returns
the padded arrays and the masks that say which of their slots are real
([more](ragged_uniform.md)). The uniform copy pads every core to the largest mode size and ranks,
so it stores more numbers:

```python
x.save('x.npz')
print(t3t.TuckerTensorTrain.load('x.npz').corewise_equal(x))

import t3toolbox.uniform as ut3

ux, masks = ut3.from_t3(x)
print(ux)
print(np.allclose(ut3.to_dense(ux, masks), x.to_dense()), ux.tucker_supercore.size + ux.tt_supercore.size)
```

```text
True
UT3Supercores(shape=(20, 21, 22, 23), N=23, n=4, r=4)
True 624
```

## Stacked arrays

Complete program: [compress_stacked.py](../../examples/howdoi/compress_stacked.py)

A batch of arrays of the same shape compresses into one stacked T3. Pass `stack_shape`, or the
stack axes are taken as more modes ([more](create.md#stacked-tucker-tensor-trains)). One stack has
one set of ranks, so a stack takes caps, and a tolerance raises:

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

axes = [np.linspace(0, 1, N) for N in (20, 21, 22, 23)]
x0, x1, x2, x3 = np.meshgrid(*axes, indexing='ij', sparse=True)
TS = np.stack([1.0 / np.sqrt(a + x0**2 + x1**2 + x2**2 + x3**2) for a in (0.1, 1.0, 10.0)])
print(TS.shape)

xs, _, _ = t3t.TuckerTensorTrain.t3svd_dense(
    TS, stack_shape=(3,), max_tucker_ranks=4, max_tt_ranks=4)
print(xs.stack_shape, xs.ranks)
diff = (xs.to_dense() - TS).reshape(3, -1)
errors = np.linalg.norm(diff, axis=1) / np.linalg.norm(TS.reshape(3, -1), axis=1)
print(errors < 1e-6)

try:
    t3t.TuckerTensorTrain.t3svd_dense(TS, stack_shape=(3,), rtol=1e-6)
except ValueError:
    print('rtol on a stack raises ValueError')
```

```text
(3, 20, 21, 22, 23)
(3,) ((4, 4, 4, 4), (1, 4, 4, 4, 1))
[False  True  True]
rtol on a stack raises ValueError
```

The same caps reach a relative error of `1e-6` on only two of the three arrays. For one tolerance
across the batch, compress each array on its own. The ranks then differ, and a uniform stack can still hold them, padded to the largest
([more](stacking.md#ranks-may-vary-across-a-uniform-stack)):

```python
each = [t3t.TuckerTensorTrain.t3svd_dense(A, rtol=1e-6)[0] for A in TS]
print([e.tucker_ranks for e in each])

n = max(max(e.tucker_ranks) for e in each)
r = max(max(e.tt_ranks) for e in each)
arrays, masks = zip(*[ut3.from_t3(e, n=n, r=r) for e in each])
uxs, xs_masks = ut3.UT3Supercores.stack(arrays), ut3.UT3Masks.stack(masks)
print(xs_masks.tucker_ranks.tolist())  # rows: modes; columns: stack elements
print(np.allclose(ut3.to_dense(uxs, xs_masks), np.stack([e.to_dense() for e in each])))
```

```text
[(7, 7, 7, 7), (4, 4, 4, 4), (2, 2, 2, 2)]
[[7, 4, 2], [7, 4, 2], [7, 4, 2], [7, 4, 2]]
True
```

## When the array does not fit in memory

`t3svd_dense` and `dense_t3svd` need the whole array in memory; the library has no dense
compression that reads it in pieces. When the array, or the function, is too large to form, a T3
can instead be fitted from samples of it, which a later page will cover; meanwhile see
[Fitting and optimization](../fitting_and_optimization.md).

## Backend

Complete program: [compress_backend.py](../../examples/howdoi/compress_backend.py)

[`dense_t3svd`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd) returns `((tucker_cores, tt_cores),
ss_tucker, ss_tt)`. Count what is stored from the core sizes, and convert to uniform data with
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3):

```python
import numpy as np
from t3toolbox.backend.base import common
from t3toolbox.backend.algebra import t3_svd
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

axes = [np.linspace(0, 1, N) for N in (20, 21, 22, 23)]
x0, x1, x2, x3 = np.meshgrid(*axes, indexing='ij', sparse=True)
T = 1.0 / np.sqrt(1.0 + x0**2 + x1**2 + x2**2 + x3**2)

x, ss_tucker, ss_tt = t3_svd.dense_t3svd(T, rtol=1e-6)
tucker_cores, tt_cores = x
print([B.shape for B in tucker_cores])
print([G.shape for G in tt_cores])
print(np.linalg.norm(t3_to_dense(x) - T) <= np.sqrt(7) * 1e-6 * np.linalg.norm(T))
print(T.size, sum(a.size for a in tucker_cores + tt_cores))

x_coarse, _, _ = t3_svd.t3svd(x, rtol=1e-2)  # round further
print([B.shape[0] for B in x_coarse[0]])

common.save_core_families('x.npz', x)
print(all(np.array_equal(a, b) for a, b in zip(common.load_core_families('x.npz')[1], tt_cores)))

cores, shape, masks = t3_to_ut3(x)
print(np.allclose(ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape), t3_to_dense(x)))
```

```text
[(4, 20), (4, 21), (4, 22), (4, 23)]
[(1, 4, 4), (4, 4, 4), (4, 4, 4), (4, 4, 1)]
True
212520 504
[2, 2, 2, 2]
True
True
```

### Other formats

[`dense_ttsvd`](#t3toolbox.backend.algebra.t3_svd.dense_ttsvd) compresses to a plain tensor train, and
[`dense_tucker_svd`](#t3toolbox.backend.algebra.t3_svd.dense_tucker_svd) to a Tucker decomposition, whose
core is a dense array of `n_1 n_2 ... n_d` entries, so it grows exponentially with `d`. A tensor
train stores about `N r^2` numbers per mode, so a T3 gains when its Tucker ranks are well below the
mode sizes. Which is smallest depends on the data; compare them on yours. On this page's function,
the T3 is smallest:

```python
for rtol in [1e-4, 1e-8]:
    t3_data, _, _ = t3_svd.dense_t3svd(T, rtol=rtol)
    tt_cores, _ = t3_svd.dense_ttsvd(T, rtol=rtol)
    (bases, core), _ = t3_svd.dense_tucker_svd(T, rtol=rtol)
    sizes = (sum(a.size for a in t3_data[0] + t3_data[1]),
             sum(G.size for G in tt_cores),
             sum(B.size for B in bases) + core.size)
    print(f'{rtol:.0e}', 'T3, TT, Tucker:', sizes)
```

```text
1e-04 T3, TT, Tucker: (330, 516, 339)
1e-08 T3, TT, Tucker: (780, 1505, 1055)
```

[Tensor trains](tensor_trains.md) converts between these formats.

## See also

- [How do I round a Tucker tensor train with t3svd?](rounding.md): the singular values, the error bound, and
  minimal ranks.
- [How do I create a Tucker tensor train, read it back, and save it?](create.md): other ways to build one, and
  saving.
- [How do I change the ranks of a Tucker tensor train?](ranks.md): the cost of ranks before you compress.
- [How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?](tensor_trains.md): tensor trains and Tucker decompositions.
- [How do I work with stacked objects?](stacking.md)
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense),
[`zeros`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`rank_adjustment_sweep`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep),
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks),
[`ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ranks),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.size),
[`data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size),
[`stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`save`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save),
[`load`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.load),
[`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`stack`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack),
[`tucker_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tucker_supercore),
[`tt_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tt_supercore).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`stack`](#t3toolbox.uniform.masks.UT3Masks.stack),
[`tucker_ranks`](#t3toolbox.uniform.masks.UT3Masks.tucker_ranks)

Backend. [`t3_svd`](#t3toolbox.backend.algebra.t3_svd):
[`dense_t3svd`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd),
[`dense_ttsvd`](#t3toolbox.backend.algebra.t3_svd.dense_ttsvd),
[`dense_tucker_svd`](#t3toolbox.backend.algebra.t3_svd.dense_tucker_svd),
[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd),
[`t3_rank_adjustment_sweep`](#t3toolbox.backend.algebra.t3_svd.t3_rank_adjustment_sweep).
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks).
[`common`](#t3toolbox.backend.base.common):
[`save_core_families`](#t3toolbox.backend.base.common.save_core_families),
[`load_core_families`](#t3toolbox.backend.base.common.load_core_families)
