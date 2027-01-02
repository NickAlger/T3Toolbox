# How do I create a Tucker tensor train, read it back, and save it?

[← All "How do I ...?" pages](index.md)

Make a random, zero or all-ones Tucker tensor train (T3) from a shape and ranks with
`TuckerTensorTrain.randn`, `zeros` or `ones`; pass your own cores to the class; or convert from a
dense array, a tensor train or a canonical (CP) decomposition. Read it back with `to_dense()`, the
cores, and the properties `shape`, `tucker_ranks` and `tt_ranks`. `x.save('x.npz')` writes a numpy
`.npz` file and `TuckerTensorTrain.load('x.npz')` reads it.

The tables give each operation in each layer, and each column is run as a complete program in the
section its heading links to. Ragged: `x` is a `TuckerTensorTrain`. Uniform: `x` is the padded arrays and
`masks` says which slots are real, and `ut3` is `t3toolbox.uniform`.
Backend: `x` is the raw data (`.data`), and the operations are plain functions; on the uniform
backend `x` is the supercores alone, and `shape` and the masks stand beside it.

**Tucker tensor trains**

| To do | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|---|
| Random cores | [`TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn) | [`ut3.randn(shape, tucker_ranks, tt_ranks)`](#t3toolbox.uniform.tucker_tensor_train.randn) | [`t3_corewise_randn(shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn) | [`ut3_corewise_randn(shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn) |
| Zeros | [`TuckerTensorTrain.zeros(shape, tucker_ranks, tt_ranks)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros) | [`ut3.zeros(shape, tucker_ranks, tt_ranks)`](#t3toolbox.uniform.tucker_tensor_train.zeros) | [`t3_zeros(shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.t3_constructors.t3_zeros) | [`ut3_zeros(shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.ut3_constructors.ut3_zeros) |
| All ones (ranks 1) | [`TuckerTensorTrain.ones(shape)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ones) | [`ut3.ones(shape)`](#t3toolbox.uniform.tucker_tensor_train.ones) | [`t3_ones(shape)`](#t3toolbox.backend.algebra.t3_constructors.t3_ones) | [`ut3_ones(shape)`](#t3toolbox.backend.algebra.ut3_constructors.ut3_ones) |
| From your own cores | [`TuckerTensorTrain(tucker_cores, tt_cores)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain) | [`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3) of the ragged T3; your own arrays: [`ut3.UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores), [`ut3.UT3Masks`](#t3toolbox.uniform.masks.UT3Masks) | `(tucker_cores, tt_cores)` | [`t3_to_ut3((tucker_cores, tt_cores))`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) |
| From a dense array | [`TuckerTensorTrain.t3svd_dense(T)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense) | `ut3.from_t3` of the ragged T3 | [`dense_t3svd(T)`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd); stacked: `stack_shape=` | `t3_to_ut3(dense_t3svd(T)[0])` |
| From a tensor train | [`TuckerTensorTrain.from_tensor_train(cores)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train) | `ut3.from_t3` of the ragged T3 | [`t3_from_tensor_train(cores)`](#t3toolbox.backend.algebra.t3_conversions.t3_from_tensor_train) | `t3_to_ut3(t3_from_tensor_train(cores))` |
| From a canonical (CP) decomposition | [`TuckerTensorTrain.from_canonical(factors)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical) | `ut3.from_t3` of the ragged T3 | [`t3_from_canonical(factors)`](#t3toolbox.backend.algebra.t3_conversions.t3_from_canonical) | `t3_to_ut3(t3_from_canonical(factors))` |
| From a vector of core entries | [`TuckerTensorTrain.from_vector(v, shape, tucker_ranks, tt_ranks)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_vector) | `ut3.from_t3` of the ragged T3 | [`t3_from_vector(v, shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.t3_conversions.t3_from_vector) | none |
| Deep copy | [`x.copy()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.copy) | [`x.copy()`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.copy) | `tuple(tuple(a.copy() for a in f) for f in x)` | `(x[0].copy(), x[1].copy()) + x[2:]` |
| Dense tensor | [`x.to_dense()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense) | [`ut3.to_dense(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.to_dense) | [`t3_to_dense(x)`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense) | [`ut3_to_dense(ut3_apply_masks(x, shape, masks), shape)`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense) |
| Cores | [`x.tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores), [`x.tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores), [`x.data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data) | [`x.tucker_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tucker_supercore), [`x.tt_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tt_supercore) | `x[0]`, `x[1]` | `x[0]`, `x[1]` (supercores), `masks` (masks) |
| Shape and ranks | [`x.shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.shape), [`x.d`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.d), [`x.stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape), [`x.tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks), [`x.tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks), [`x.structure`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.structure) | [`x.shape`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.shape), [`x.stack_shape`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.stack_shape), [`masks.tucker_ranks`](#t3toolbox.uniform.masks.UT3Masks.tucker_ranks), [`masks.tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks), the padded sizes `x.N`, `x.n`, `x.r` | read off the core shapes | `x[2]`; ranks `x[3][0].sum(-1)`, `x[3][1].sum(-1)` |
| Sizes | [`x.size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.size), [`x.data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size), [`x.core_shapes`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.core_shapes) | [`x.size`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.size), [`ut3.data_size(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.data_size) | [`t3_core_shapes(shape, tucker_ranks, tt_ranks)`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes) | `math.prod(x[2])`, `x[0].size + x[1].size` (padding included) |
| To a tensor train | [`x.to_tensor_train()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_tensor_train) | of [`ut3.to_t3(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.to_t3) | [`t3_to_tensor_train(x)`](#t3toolbox.backend.algebra.t3_conversions.t3_to_tensor_train) | none |
| To a vector of core entries | [`x.to_vector()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_vector) | of `ut3.to_t3(x, masks)` | [`t3_to_vector(x)`](#t3toolbox.backend.algebra.t3_conversions.t3_to_vector) | none |
| Save | [`x.save('x.npz')`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save) | [`ut3.save('x.npz', x, masks)`](#t3toolbox.uniform.saving.save) | [`save_core_families('x.npz', x)`](#t3toolbox.backend.base.common.save_core_families) | [`ut3_save('x.npz', x, shape, masks)`](#t3toolbox.backend.algebra.ut3_constructors.ut3_save) |
| Load | [`TuckerTensorTrain.load('x.npz')`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.load) | [`ut3.load('x.npz')`](#t3toolbox.uniform.saving.load), the pair `(x, masks)` | [`load_core_families('x.npz')`](#t3toolbox.backend.base.common.load_core_families) | [`ut3_load('x.npz')`](#t3toolbox.backend.algebra.ut3_constructors.ut3_load) |

A stacked dense array needs `stack_shape=` ([why](#stacked-tucker-tensor-trains)).

**Tangent vectors**

| To do | [Ragged](#tangent-vectors) | [Uniform](#uniform-tangent-vectors) | [Ragged backend](#ragged-frame-and-coordinates) | [Uniform backend](#uniform-frame-and-coordinates) |
|---|---|---|---|---|
| Make one | [`MANIFOLD.randn(frame)`](#t3toolbox.manifold.ManifoldGeometry.randn), and [more ways](tangent_vectors.md#make-tangent-vectors) | [`ut3.MANIFOLD.randn(frame, masks)`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn), and [more ways](tangent_vectors.md#uniform-tangent-vectors) | [more ways](tangent_vectors.md#backend-ragged-frames-and-coordinates) | [more ways](tangent_vectors.md#backend-uniform-frames-and-coordinates) |
| Dense tensor | [`u.to_dense()`](#t3toolbox.tangent_vectors.T3Tangent.to_dense) | [`ut3.tangent_to_dense(u, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense) | [`tv_to_dense(frame, u)`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense) | [`utv_to_dense(*utv_apply_masks(frame, u, shape, frame_masks), shape)`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense) |
| Frame and coordinates | `u.frame`, [`u.coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates) | `u.frame`, `u.coordinates` | two separate tuples | two separate tuples |
| Save | [`u.save('u.npz')`](#t3toolbox.tangent_vectors.T3Tangent.save) | [`ut3.save('u.npz', u, masks)`](#t3toolbox.uniform.saving.save) | `save_core_families('u.npz', frame + u)` | [`ufv_save`](#t3toolbox.backend.algebra.ufv_operations.ufv_save) the frame, `np.savez` the coordinates |
| Load | [`T3Tangent.load('u.npz')`](#t3toolbox.tangent_vectors.T3Tangent.load) | [`ut3.load('u.npz')`](#t3toolbox.uniform.saving.load), the pair `(u, masks)` | `load_core_families('u.npz')` | [`ufv_load`](#t3toolbox.backend.algebra.ufv_operations.ufv_load) each |
| Save, load a frame alone | [`frame.save`](#t3toolbox.tangent_vectors.T3Frame.save), [`T3Frame.load`](#t3toolbox.tangent_vectors.T3Frame.load) | `ut3.save('f.npz', frame, masks)`, `ut3.load('f.npz')` | `save_core_families('f.npz', frame)`, `load_core_families('f.npz')` | [`ufv_save('f.npz', frame, shape, frame_masks)`](#t3toolbox.backend.algebra.ufv_operations.ufv_save), [`ufv_load('f.npz')`](#t3toolbox.backend.algebra.ufv_operations.ufv_load) |

The sections build up from the simplest case: [Tucker tensor trains](#tucker-tensor-trains), then
[stacked](#stacked-tucker-tensor-trains) and [uniform](#uniform-tucker-tensor-trains) T3s, then
[tangent vectors](#tangent-vectors), then the backend for
[T3s](#backend-tucker-tensor-trains) and for [tangent vectors](#backend-tangent-vectors).

## Tucker tensor trains

Complete program: [create_t3.py](../../examples/howdoi/create_t3.py)

### Random, zeros and ones

[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`zeros`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros) and
[`ones`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ones) take the shape of the tensor, then
the `d` Tucker ranks and the `d + 1` TT ranks. `zeros` defaults the ranks to 1, and `ones` always
has ranks 1:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
z = t3t.TuckerTensorTrain.zeros((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
o = t3t.TuckerTensorTrain.ones((10, 11, 12))
print(x)
print(o)
print(np.allclose(z.to_dense(), 0.0), np.allclose(o.to_dense(), 1.0))
```

```text
TuckerTensorTrain(shape=(10, 11, 12), tucker_ranks=(3, 5, 2), tt_ranks=(1, 3, 2, 1))
TuckerTensorTrain(shape=(10, 11, 12), tucker_ranks=(1, 1, 1), tt_ranks=(1, 1, 1, 1))
True True
```

`randn` draws the **cores** from N(0, 1), not the entries of the tensor, so the norm of the tensor
grows with the ranks. Scale it if you want a unit tensor:

```python
x_unit = x / x.norm()
print(np.isclose(x_unit.norm(), 1.0))
```

```text
True
```

The ranks must be sequences, even when they are all equal (the uniform class also takes numbers).
`randn`, `zeros`, `ones` and `load` take `use_jax=True` to make jax arrays ([more](numpy_jax.md#numpy-or-jax-arrays)); every other operation
follows the arrays it is given.

### From your own cores

A T3 is `d` Tucker cores and `d` TT cores. Tucker core `i` has shape `(n_i, N_i)`, rank first, and
TT core `i` has shape `(r_i, n_i, r_{i+1})`:

```python
B = [np.random.randn(n, N) for n, N in zip((3, 5, 2), (10, 11, 12))]          # Tucker cores
G = [np.random.randn(r0, n, r1) for r0, n, r1 in [(1, 3, 3), (3, 5, 2), (2, 2, 1)]]  # TT cores
y = t3t.TuckerTensorTrain(tuple(B), tuple(G))
print(y)
print(np.allclose(y.to_dense(), np.einsum('ai,bj,ck,xay,ybz,zcw->ijk', *B, *G)))
```

```text
TuckerTensorTrain(shape=(10, 11, 12), tucker_ranks=(3, 5, 2), tt_ranks=(1, 3, 2, 1))
True
```

Cores whose shapes do not fit together raise at once:

```python
try:
    t3t.TuckerTensorTrain(tuple(B), (G[0], G[2], G[1]))
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: TuckerTensorTrain: tt_cores[1] and tt_cores[0] disagree on r[1].
    tt_cores[1]  has shape (2, 2, 1)  so r[1] = 2   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
    tt_cores[0]  has shape (1, 3, 3)  so r[1] = 3   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
```

The class is frozen, but its cores are ordinary arrays, which you can still change in place.
[`copy`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.copy) copies them:

```python
Y = y.to_dense()
y2 = y.copy()
y2.tucker_cores[0][0, 0] = 100.0
print(np.allclose(y.to_dense(), Y))  # y is unchanged
```

```text
True
```

### From a dense array or another format

[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense) decomposes a dense
array. Give it a tolerance or maximum ranks, or it keeps every rank the shapes allow. It also
returns the singular values, which [the rounding page](rounding.md#choose-ranks-from-the-singular-values)
explains:

```python
i, j, k = np.ogrid[1:11, 1:12, 1:13]
T = 1.0 / (i + j + k)  # a smooth tensor, shape (10, 11, 12)

x_full, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T)
x_dense, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-4)
print(x_full.ranks)
print(x_dense.ranks, np.linalg.norm(x_dense.to_dense() - T) < 1e-3 * np.linalg.norm(T))
```

```text
((10, 11, 12), (1, 10, 12, 1))
((4, 4, 4), (1, 4, 4, 1)) True
```

[`from_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train) takes the
cores of a tensor train, shape `(r_i, N_i, r_{i+1})`, and uses identity Tucker cores, so the Tucker
ranks equal the shape. A lossless [`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd)
compresses them. To check your own conversions,
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks) tells
whether any rank is structurally redundant, and [the rounding page](rounding.md) covers removing
it:

```python
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
t = t3t.TuckerTensorTrain.from_tensor_train(tt)
print(t.ranks, np.allclose(t.to_dense(), np.einsum('aib,bjc,ckd->ijk', *tt)))

t_small, _, _ = t.t3svd()
print(t_small.ranks, np.allclose(t_small.to_dense(), t.to_dense()))
print(t.has_minimal_ranks(), t_small.has_minimal_ranks())
```

```text
((10, 11, 12), (1, 3, 2, 1)) True
((3, 6, 2), (1, 3, 2, 1)) True
False True
```

[`from_canonical`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical) takes the
factor matrices of a canonical (CP) decomposition, each of shape `(rank, N_i)`, rank first. Its
Tucker ranks and inner TT ranks all equal the CP rank:

```python
F = [np.random.randn(4, N) for N in (10, 11, 12)]  # CP rank 4
c = t3t.TuckerTensorTrain.from_canonical(F)
print(c.ranks, np.allclose(c.to_dense(), np.einsum('ri,rj,rk->ijk', *F)))
```

```text
((4, 4, 4), (1, 4, 4, 1)) True
```

### Read it back

`to_dense()` forms the full tensor, which is only practical when it is small. Everything else reads
the cores:

```python
X = x.to_dense()
print(X.shape)
print(x.shape, x.tucker_ranks, x.tt_ranks)
print(x.d, x.stack_shape)  # number of modes; () unless stacked
print(x.structure)  # shape, Tucker ranks, TT ranks, stack shape
print(x.core_shapes)
tucker_cores, tt_cores = x.data
```

```text
(10, 11, 12)
(10, 11, 12) (3, 5, 2) (1, 3, 2, 1)
3 ()
((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), ())
(((3, 10), (5, 11), (2, 12)), ((1, 3, 3), (3, 5, 2), (2, 2, 1)))
```

[`size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.size) is the number of entries of the
tensor, and [`data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size) the number of
numbers stored in the cores:

```python
print(x.size, x.data_size)
```

```text
1320 152
```

[`to_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_tensor_train) multiplies
each Tucker core into its TT core.
[`to_vector`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_vector) concatenates all core
entries into one vector, and
[`from_vector`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_vector) rebuilds the T3 from
the vector, the shape and the ranks:

```python
tt = x.to_tensor_train()
print([core.shape for core in tt])
print(np.allclose(np.einsum('aib,bjc,ckd->ijk', *tt), X))

v = x.to_vector()
print(v.shape)
x_again = t3t.TuckerTensorTrain.from_vector(v, x.shape, x.tucker_ranks, x.tt_ranks)
print(x_again.corewise_equal(x))  # the same cores, exactly
```

```text
[(1, 10, 3), (3, 11, 2), (2, 12, 1)]
True
(152,)
True
```

### Save and load

[`save`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save) writes the cores to a numpy `.npz`
file, and [`load`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.load) reads them back
unchanged.
[`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal) compares the
stored arrays exactly; [`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose)
compares the tensors; `==` raises ([more](checking.md#compare-two-t3s)):

```python
x.save('x.npz')
x_loaded = t3t.TuckerTensorTrain.load('x.npz')
print(x_loaded.corewise_equal(x), x_loaded.allclose(x))
```

```text
True True
```

[`t3t.save('x.npz', x)`](#t3toolbox.saving.save) and [`t3t.load('x.npz')`](#t3toolbox.saving.load) do this for an
object of any class; the file says which it is. An object of `t3toolbox.uniform` goes with its masks,
`t3t.save('x.npz', x, masks)`, and comes back as the pair.

`save` adds the `.npz` extension when it is missing, and `load` takes the same name. A file remembers
the class that wrote it, and another class refuses it:

```python
x.save('my_t3')  # writes my_t3.npz
print(t3t.TuckerTensorTrain.load('my_t3').corewise_equal(x))
try:
    t3t.T3Tangent.load('my_t3')
except ValueError as e:
    print('ValueError:', e)
```

```text
True
ValueError: the file holds a saved TuckerTensorTrain, not a T3Tangent; load it with TuckerTensorTrain.load
```

The file is a plain `.npz` with one array per core, named `f<family>_<core>`: family 0 holds the
Tucker cores and family 1 the TT cores. `kind` is the name of the class.

```python
print(sorted(np.load('x.npz').files))
```

```text
['f0_0', 'f0_1', 'f0_2', 'f1_0', 'f1_1', 'f1_2', 'kind']
```

## Stacked Tucker tensor trains

Complete program: [create_stacked.py](../../examples/howdoi/create_stacked.py)

`randn`, `zeros` and `ones` take a `stack_shape`, which makes a batch of T3s of the same shape and
ranks in one object. `from_canonical` and `from_tensor_train` read the stack from leading axes of
their inputs; `from_vector` and `t3svd_dense` take `stack_shape`. `size` counts one element of
the stack, `data_size` all of them:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
print(xs)
print(xs.to_dense().shape, xs.size, xs.data_size)

F = [np.random.randn(4, 2, N) for N in (10, 11, 12)]  # 4 CP decompositions of rank 2
cs = t3t.TuckerTensorTrain.from_canonical(F)
print(cs.stack_shape, np.allclose(cs.to_dense(), np.einsum('sri,srj,srk->sijk', *F)))

xs.save('xs.npz')
print(t3t.TuckerTensorTrain.load('xs.npz').corewise_equal(xs))
```

```text
TuckerTensorTrain(shape=(10, 11, 12), tucker_ranks=(3, 5, 2), tt_ranks=(1, 3, 2, 1), stack_shape=(4,))
(4, 10, 11, 12) 1320 608
(4,) True
True
```

`t3svd_dense` does not infer the stack: without `stack_shape` it treats the stack axes as more
modes, silently:

```python
XS = xs.to_dense()
x4, _, _ = t3t.TuckerTensorTrain.t3svd_dense(XS)  # stack_shape forgotten
print(x4.stack_shape, x4.shape)
xs2, _, _ = t3t.TuckerTensorTrain.t3svd_dense(
    XS, stack_shape=(4,), max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
print(xs2.stack_shape, xs2.ranks, np.allclose(xs2.to_dense(), XS))
```

```text
() (4, 10, 11, 12)
(4,) ((3, 5, 2), (1, 3, 2, 1)) True
```

With `stack_shape`, a tolerance (`rtol`, `atol`) raises, since the elements could come out with
different ranks; cap the ranks instead, as above. The backend
[`dense_t3svd`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd) behaves the same.
[How do I work with stacked objects?](stacking.md) shows how to stack and unstack T3s you already
have.

## Uniform Tucker tensor trains

Complete program: [create_uniform.py](../../examples/howdoi/create_uniform.py)

A uniform T3 is two objects, and you keep both. [`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores) holds the cores padded to common sizes and stacked into two
arrays, the supercores. [`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks) holds boolean masks that mark the real slots.
[`ut3.randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`ut3.zeros`](#t3toolbox.uniform.tucker_tensor_train.zeros) and
[`ut3.ones`](#t3toolbox.uniform.tucker_tensor_train.ones) take the same
arguments as the ragged ones and return the pair. The ranks are arrays, read from the masks, and the padded sizes are `N` (mode size), `n` (Tucker rank) and `r` (TT rank):

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
ux, masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
uz, z_masks = ut3.zeros((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
uo, o_masks = ut3.ones((10, 11, 12))
print(ux)
print(ux.shape, masks.tucker_ranks, masks.tt_ranks)
print(ux.N, ux.n, ux.r)
print(np.allclose(ut3.to_dense(uz, z_masks), 0.0), np.allclose(ut3.to_dense(uo, o_masks), 1.0))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=5, r=3)
(10, 11, 12) [3 5 2] [1 3 2 1]
12 5 3
True True
```

The mode index leads in the supercores and in the masks:

```python
print(ux.tucker_supercore.shape, ux.tt_supercore.shape)  # (d, n, N), (d, r, n, r)
print(masks.tucker_edge_mask.astype(int))                # the real Tucker slots of each mode
```

```text
(3, 5, 12) (3, 3, 5, 3)
[[1 1 1 0 0]
 [1 1 1 1 1]
 [1 1 0 0 0]]
```

There is no uniform `from_canonical`, `from_tensor_train`, `t3svd_dense`, `from_vector` or
`to_vector`. Build a ragged T3 and convert it with
[`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3); the same goes
for your own cores:

```python
F = [np.random.randn(4, N) for N in (10, 11, 12)]
uc, c_masks = ut3.from_t3(t3t.TuckerTensorTrain.from_canonical(F))
print(uc, np.allclose(ut3.to_dense(uc, c_masks), np.einsum('ri,rj,rk->ijk', *F)))
```

```text
UT3Supercores(shape=(10, 11, 12), N=12, n=4, r=4) True
```

[`ut3.save`](#t3toolbox.uniform.saving.save) writes a uniform object with its masks, and
[`ut3.load`](#t3toolbox.uniform.saving.load) returns the pair:

```python
ut3.save('ux.npz', ux, masks)
ux_loaded, loaded_masks = ut3.load('ux.npz')
print(ut3.corewise_equal(ux_loaded, ux, loaded_masks, masks), ux_loaded.shape)
```

```text
True (10, 11, 12)
```

A uniform stack may have different ranks in each element; [How do I work with stacked
objects?](stacking.md#ranks-may-vary-across-a-uniform-stack) shows how to make one, and [How do I
convert between ragged and uniform representations?](ragged_uniform.md) covers `from_t3`, `to_t3`
and the padded sizes.

## Tangent vectors

Complete program: [create_tangent.py](../../examples/howdoi/create_tangent.py)

A [`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent) is a tangent vector to the manifold of fixed-rank
T3s at a point `x`: a **frame**, the orthogonal representation of `x`, plus **coordinates**, the
coordinates of the vector. Here the frame comes from
[`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point) and the vector from
[`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn);
[How do I work with tangent vectors?](tangent_vectors.md#make-tangent-vectors) shows the other ways
to make one, in every layer:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame  # the tangent space at x
u = t3t.MANIFOLD.randn(frame)  # a random tangent vector at x
print(u)
```

```text
T3Tangent(shape=(10, 11, 12), down_ranks=(3, 5, 2), left_ranks=(1, 3, 2, 1), tangent_stack=(), frame_stack=())
```

Read it back as a dense tensor, as a T3 of doubled ranks (closed with the vectors of
[`to_t3_boundaries`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries)), or as its frame and coordinates:

```python
U = u.to_dense()
print(U.shape, np.allclose(u.to_t3().to_dense(*u.to_t3_boundaries()), U))
print(u.to_t3().ranks)
print(u.frame)
```

```text
(10, 11, 12) True
((6, 10, 4), (2, 6, 4, 2))
T3Frame(shape=(10, 11, 12), down_ranks=(3, 5, 2), left_ranks=(1, 3, 2, 1))
```

[`save`](#t3toolbox.tangent_vectors.T3Tangent.save) writes the frame and the coordinates to one file. The
loaded vector is at the same point, so it combines with the original:

```python
u.save('u.npz')
u_loaded = t3t.T3Tangent.load('u.npz')
print(np.allclose(u_loaded.to_dense(), U))
print(np.isclose(t3t.MANIFOLD.inner(u, u_loaded), np.sum(U * U)))
```

```text
True
True
```

The frame also saves on its own, with
[`T3Frame.save`](#t3toolbox.tangent_vectors.T3Frame.save); the coordinates are plain
arrays. Save the frame once and the coordinates of each vector, then pair them again with the class:

```python
frame.save('frame.npz')
np.savez('u_coordinates.npz', *u.tucker_coordinates, *u.tt_coordinates)
f = t3t.T3Frame.load('frame.npz')
arrays = list(np.load('u_coordinates.npz').values())
w = t3t.T3Tangent(f, (tuple(arrays[:3]), tuple(arrays[3:])))
print(np.allclose(w.to_dense(), U))
```

```text
True
```

### Uniform tangent vectors

Complete program: [create_uniform_tangent.py](../../examples/howdoi/create_uniform_tangent.py)

[`ut3.MANIFOLD.base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point) makes a frame at a uniform T3, and returns the point with the masks of the frame. They go with everything at
that frame, tangent vectors included. [`ut3.save`](#t3toolbox.uniform.saving.save) and [`ut3.load`](#t3toolbox.uniform.saving.load) are the same as for a T3:

```python
import numpy as np
import t3toolbox.uniform as ut3

np.random.seed(0)
p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
u = ut3.MANIFOLD.randn(p.frame, masks)
U = ut3.tangent_to_dense(u, masks)
print(u.frame)

z, z_masks = ut3.tangent_to_ut3(u, masks)  # as a uniform T3
print(np.allclose(ut3.to_dense(z, z_masks, *ut3.tangent_to_ut3_boundaries(u)), U))  # with what closes it

ut3.save('u.npz', u, masks)
u_loaded, loaded_masks = ut3.load('u.npz')
print(np.allclose(ut3.tangent_to_dense(u_loaded, loaded_masks), U))
print(np.isclose(ut3.MANIFOLD.inner(u, u_loaded, masks), np.sum(U * U)))
```

```text
UT3FrameSupercores(shape=(10, 11, 12), N=12, nD=5, nU=5, rL=3, rR=3)
True
True
True
```

## Backend: Tucker tensor trains

The frontend constructors delegate to plain functions that take and return raw arrays. Call them
directly if you work without the classes.

### Ragged cores

Complete program: [create_backend_t3.py](../../examples/howdoi/create_backend_t3.py)

The raw data of a T3 is the pair `(tucker_cores, tt_cores)`. The constructors are in
[`t3_constructors`](#t3toolbox.backend.algebra.t3_constructors) and the conversions in
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):

```python
import numpy as np
import t3toolbox.backend.base.corewise as corewise
from t3toolbox.backend.base import common
from t3toolbox.backend.algebra import t3_constructors, t3_conversions, t3_operations, t3_svd

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
z = t3_constructors.t3_zeros((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
o = t3_constructors.t3_ones((10, 11, 12))
X = t3_conversions.t3_to_dense(x)
print(X.shape)
print(np.allclose(t3_conversions.t3_to_dense(z), 0.0), np.allclose(t3_conversions.t3_to_dense(o), 1.0))
```

```text
(10, 11, 12)
True True
```

There is no function that reads the shape and ranks back; they are in the shapes of the cores.
[`t3_core_shapes`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes) goes the other way, from the
shape and ranks to the core shapes:

```python
tucker_cores, tt_cores = x
shape = tuple(B.shape[-1] for B in tucker_cores)
tucker_ranks = tuple(B.shape[-2] for B in tucker_cores)
tt_ranks = tuple(G.shape[-3] for G in tt_cores) + (tt_cores[-1].shape[-1],)
print(shape, tucker_ranks, tt_ranks)
print(t3_operations.t3_core_shapes(shape, tucker_ranks, tt_ranks))
```

```text
(10, 11, 12) (3, 5, 2) (1, 3, 2, 1)
(((3, 10), (5, 11), (2, 12)), ((1, 3, 3), (3, 5, 2), (2, 2, 1)))
```

The conversions to and from other formats:

```python
tt = t3_conversions.t3_to_tensor_train(x)
print(np.allclose(t3_conversions.t3_to_dense(t3_conversions.t3_from_tensor_train(tt)), X))

F = [np.random.randn(4, N) for N in (10, 11, 12)]
c = t3_conversions.t3_from_canonical(F)
print(np.allclose(t3_conversions.t3_to_dense(c), np.einsum('ri,rj,rk->ijk', *F)))

v = t3_conversions.t3_to_vector(x)
x_again = t3_conversions.t3_from_vector(v, shape, tucker_ranks, tt_ranks)
print(v.shape, np.allclose(t3_conversions.t3_to_dense(x_again), X))

(dense_tucker, dense_tt), _, _ = t3_svd.dense_t3svd(X, max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
print(np.allclose(t3_conversions.t3_to_dense((dense_tucker, dense_tt)), X))

x_copy = tuple(tuple(a.copy() for a in f) for f in x)  # a deep copy
x_copy[0][0][0, 0] = 100.0
print(np.allclose(t3_conversions.t3_to_dense(x), X))  # x is unchanged
```

```text
True
True
(152,) True
True
True
```

[`save_core_families`](#t3toolbox.backend.base.common.save_core_families) saves any tuple of tuples of
arrays, and [`load_core_families`](#t3toolbox.backend.base.common.load_core_families) returns it as
tuples, which for a T3 is exactly its raw data. With `kind='TuckerTensorTrain'` the file is the one the frontend
`save` writes; without it no class loads the file, only `load_core_families` does.
[`corewise_equal`](#t3toolbox.backend.base.corewise.corewise_equal) compares raw data exactly, ragged or uniform:

```python
common.save_core_families('x.npz', x)
x_loaded = common.load_core_families('x.npz')
print(len(x_loaded), corewise.corewise_equal(x_loaded, x))  # the same arrays, exactly
```

```text
2 True
```

### Uniform supercores

Complete program: [create_backend_uniform.py](../../examples/howdoi/create_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`. A constructor in
[`ut3_constructors`](#t3toolbox.backend.algebra.ut3_constructors) is given the shape and returns the cores and the masks; a conversion
and `ut3_load` return the shape too. Read the ranks off the masks:

```python
import numpy as np
import math
import t3toolbox.backend.base.corewise as corewise
from t3toolbox.backend.algebra import t3_conversions, ut3_constructors, ut3_conversions, ut3_masking

np.random.seed(0)
shape = (10, 11, 12)
x, x_masks = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
z, z_masks = ut3_constructors.ut3_zeros(shape, (3, 5, 2), (1, 3, 2, 1))
o, o_masks = ut3_constructors.ut3_ones(shape)
(tucker_supercore, tt_supercore), (tucker_mask, tt_mask) = x, x_masks
print(tucker_supercore.shape, tt_supercore.shape)
print(tucker_mask.sum(-1), tt_mask.sum(-1))  # Tucker ranks, TT ranks
print(math.prod(shape), tucker_supercore.size + tt_supercore.size)  # tensor size, stored numbers

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(cores, shape, masks), shape)

print(np.allclose(dense(z, z_masks), 0.0), np.allclose(dense(o, o_masks), 1.0))
```

```text
(3, 5, 12) (3, 3, 5, 3)
[3 5 2] [1 3 2 1]
1320 315
True True
```

Everything else goes through ragged data and
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3).
[`ut3_save`](#t3toolbox.backend.algebra.ut3_constructors.ut3_save) and
[`ut3_load`](#t3toolbox.backend.algebra.ut3_constructors.ut3_load) write and read the same file as the
frontend:

```python
F = [np.random.randn(4, N) for N in (10, 11, 12)]
c, _, c_masks = ut3_conversions.t3_to_ut3(t3_conversions.t3_from_canonical(F))
print(np.allclose(dense(c, c_masks), np.einsum('ri,rj,rk->ijk', *F)))

ut3_constructors.ut3_save('ux.npz', x, shape, x_masks)
loaded = ut3_constructors.ut3_load('ux.npz')
print(corewise.corewise_equal(loaded, (x, shape, x_masks)))  # supercores, shape and masks

X = dense(x, x_masks)
x_copy = (x[0].copy(), x[1].copy())  # a deep copy of the supercores
x_copy[0][0, 0, 0] = 100.0
print(np.allclose(dense(x, x_masks), X))  # x is unchanged
```

```text
True
True
True
```

## Backend: tangent vectors

The raw data of a tangent vector is two tuples: the **frame**, `(down, up, left, right)` cores, and
the **coordinates**, `(tucker_coordinates, tt_coordinates)`. For brevity these programs take them from
the frontend's `.data`; [How do I work with tangent vectors?](tangent_vectors.md#backend-ragged-frames-and-coordinates)
makes them with backend functions.

### Ragged frame and coordinates

Complete program: [create_backend_tangent.py](../../examples/howdoi/create_backend_tangent.py)

[`save_core_families`](#t3toolbox.backend.base.common.save_core_families) saves the six families
together, as the frontend `T3Tangent.save` does; the first four of the loaded families are the
frame and the last two the coordinates:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.base import common
from t3toolbox.backend.algebra import tv_operations

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.base_point(x).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates)
U = tv_operations.tv_to_dense(frame, u)
print(U.shape)

common.save_core_families('u.npz', frame + u)
loaded = common.load_core_families('u.npz')
frame_loaded, u_loaded = loaded[:4], loaded[4:]
print(np.allclose(tv_operations.tv_to_dense(frame_loaded, u_loaded), U))
```

```text
(10, 11, 12)
True
```

### Uniform frame and coordinates

Complete program: [create_backend_uniform_tangent.py](../../examples/howdoi/create_backend_uniform_tangent.py)

A uniform frame in the backend is three values: `frame`, the four supercores `(down, up, left, right)`; its `shape`; and its four masks.
The coordinates are two supercores
`(tucker_coordinates, tt_coordinates)`, read through the frame's masks.
[`ufv_save`](#t3toolbox.backend.algebra.ufv_operations.ufv_save) and
[`ufv_load`](#t3toolbox.backend.algebra.ufv_operations.ufv_load) save and load the frame; the coordinates are two
plain arrays:

```python
import numpy as np
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import ufv_operations, utv_operations

np.random.seed(0)
p, p_masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
frame, shape, masks = p.frame.supercores, p.shape, p_masks.data  # frame: (down, up, left, right)
u = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates             # (tucker_coordinates, tt_coordinates)

def dense(frame, u, shape, frame_masks):  # the tensor of the vector u at frame
    return utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, u, shape, frame_masks), shape)

U = dense(frame, u, shape, masks)

ufv_operations.ufv_save('frame.npz', frame, shape, masks)
np.savez('u_coordinates.npz', *u)
frame_loaded, shape_loaded, masks_loaded = ufv_operations.ufv_load('frame.npz')
with np.load('u_coordinates.npz') as f:
    u_loaded = (f['arr_0'], f['arr_1'])
print(len(frame_loaded), len(u_loaded))
print(np.allclose(dense(frame_loaded, u_loaded, shape_loaded, masks_loaded), U))
```

```text
4 2
True
```

## See also

- [How do I round a Tucker tensor train with t3svd?](rounding.md): `t3svd_dense` and choosing ranks from the
  singular values.
- [How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?](compress.md): `t3svd_dense` to a tolerance.
- [How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?](tensor_trains.md): core layouts in other libraries, and
  Tucker decompositions.
- [How do I work with stacked objects?](stacking.md)
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md)
- [How do I work with tangent vectors?](tangent_vectors.md): making frames and tangent vectors.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md)
- [How do I make my results reproducible?](reproducible.md): seeding the random constructors.
- [Frames and coordinates](../frame_variations.md): how tangent vectors are stored.
- [Uniform masks vs ranks](../uniform_masks_vs_ranks.md): what the masks of a uniform T3 mean.
- [Glossary](../glossary.md)
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`zeros`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros),
[`ones`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ones),
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense),
[`from_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train),
[`from_canonical`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical),
[`from_vector`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_vector),
[`copy`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.copy),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`to_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_tensor_train),
[`to_vector`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_vector),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.shape),
[`tucker_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ranks),
[`structure`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.structure),
[`d`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.d),
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`core_shapes`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.core_shapes),
[`size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.size),
[`data_size`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data_size),
[`stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape),
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails),
[`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal),
[`save`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save),
[`load`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.load)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`zeros`](#t3toolbox.uniform.tucker_tensor_train.zeros),
[`ones`](#t3toolbox.uniform.tucker_tensor_train.ones),
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`data_size`](#t3toolbox.uniform.tucker_tensor_train.data_size),
[`corewise_equal`](#t3toolbox.uniform.tucker_tensor_train.corewise_equal),
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense),
[`tangent_to_ut3`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3),
[`tangent_to_ut3_boundaries`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries),
[`save`](#t3toolbox.uniform.saving.save),
[`load`](#t3toolbox.uniform.saving.load).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`tucker_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tucker_supercore),
[`tt_supercore`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.tt_supercore),
[`shape`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.shape),
[`N`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.N),
[`n`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.n),
[`r`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.r),
[`copy`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.copy).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`tucker_edge_mask`](#t3toolbox.uniform.masks.UT3Masks.tucker_edge_mask),
[`tt_edge_mask`](#t3toolbox.uniform.masks.UT3Masks.tt_edge_mask),
[`tucker_ranks`](#t3toolbox.uniform.masks.UT3Masks.tucker_ranks),
[`tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks).
[`ut3.MANIFOLD`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry):
[`base_point`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point),
[`randn`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn),
[`inner`](#t3toolbox.uniform.manifold.UT3ManifoldGeometry.inner)

Tangent vectors. [`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`to_dense`](#t3toolbox.tangent_vectors.T3Tangent.to_dense),
[`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3),
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates),
[`save`](#t3toolbox.tangent_vectors.T3Tangent.save),
[`load`](#t3toolbox.tangent_vectors.T3Tangent.load).
[`T3Frame`](#t3toolbox.tangent_vectors.T3Frame):
[`save`](#t3toolbox.tangent_vectors.T3Frame.save),
[`load`](#t3toolbox.tangent_vectors.T3Frame.load).
[`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) is a
[`ManifoldGeometry`](#t3toolbox.manifold.ManifoldGeometry):
[`base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`inner`](#t3toolbox.manifold.ManifoldGeometry.inner)

Backend, ragged T3s. [`t3_constructors`](#t3toolbox.backend.algebra.t3_constructors):
[`t3_corewise_randn`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn),
[`t3_zeros`](#t3toolbox.backend.algebra.t3_constructors.t3_zeros),
[`t3_ones`](#t3toolbox.backend.algebra.t3_constructors.t3_ones).
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense),
[`t3_to_tensor_train`](#t3toolbox.backend.algebra.t3_conversions.t3_to_tensor_train),
[`t3_from_tensor_train`](#t3toolbox.backend.algebra.t3_conversions.t3_from_tensor_train),
[`t3_from_canonical`](#t3toolbox.backend.algebra.t3_conversions.t3_from_canonical),
[`t3_to_vector`](#t3toolbox.backend.algebra.t3_conversions.t3_to_vector),
[`t3_from_vector`](#t3toolbox.backend.algebra.t3_conversions.t3_from_vector).
[`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`t3_core_shapes`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes).
[`t3_svd`](#t3toolbox.backend.algebra.t3_svd):
[`dense_t3svd`](#t3toolbox.backend.algebra.t3_svd.dense_t3svd).
[`common`](#t3toolbox.backend.base.common):
[`save_core_families`](#t3toolbox.backend.base.common.save_core_families),
[`load_core_families`](#t3toolbox.backend.base.common.load_core_families).
[`corewise`](#t3toolbox.backend.base.corewise):
[`corewise_equal`](#t3toolbox.backend.base.corewise.corewise_equal)

Backend, uniform T3s. [`ut3_constructors`](#t3toolbox.backend.algebra.ut3_constructors):
[`ut3_corewise_randn`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn),
[`ut3_zeros`](#t3toolbox.backend.algebra.ut3_constructors.ut3_zeros),
[`ut3_ones`](#t3toolbox.backend.algebra.ut3_constructors.ut3_ones),
[`ut3_save`](#t3toolbox.backend.algebra.ut3_constructors.ut3_save),
[`ut3_load`](#t3toolbox.backend.algebra.ut3_constructors.ut3_load).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks)

Backend, tangent vectors. [`tv_operations`](#t3toolbox.backend.algebra.tv_operations):
[`tv_to_dense`](#t3toolbox.backend.algebra.tv_operations.tv_to_dense).
[`utv_operations`](#t3toolbox.backend.algebra.utv_operations):
[`utv_to_dense`](#t3toolbox.backend.algebra.utv_operations.utv_to_dense),
[`utv_apply_masks`](#t3toolbox.backend.algebra.utv_operations.utv_apply_masks).
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations):
[`ufv_save`](#t3toolbox.backend.algebra.ufv_operations.ufv_save),
[`ufv_load`](#t3toolbox.backend.algebra.ufv_operations.ufv_load).
