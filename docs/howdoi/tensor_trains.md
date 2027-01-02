# How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?

[← All "How do I ...?" pages](index.md)

A Tucker tensor train (T3) is a tensor train whose cores are factored: TT core `i` of shape
`(r_i, n_i, r_{i+1})` times Tucker core `i` of shape `(n_i, N_i)` gives the core `(r_i, N_i, r_{i+1})`
of an ordinary tensor train. [`from_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train)
makes a T3 from tensor-train cores (with identity Tucker cores), and
[`to_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_tensor_train) multiplies
each Tucker core back into its TT core. When porting code, check [four conventions](#conventions):
the layout of the cores, the orientation of the Tucker cores, the boundary ranks, and the order of
the modes.

The first table converts between formats, in every layer. The second lists the backend functions
that act on a plain tensor train, which has no class of its own.

- **Ragged**: `x` is a `TuckerTensorTrain`; `tt` is a list of TT
  cores; `A` the factor matrices and `C` the core tensor of a Tucker decomposition.
- **Uniform**: `ut3` is `t3toolbox.uniform`; `x` is the padded arrays, and [`masks`](#t3toolbox.uniform.masks.UT3Masks) says which of their slots are real.
- **Backend**: `x` is the raw data an object holds (`.data`), and the operations are plain functions.

| To do | [Ragged](#tucker-tensor-trains) | [Uniform](#uniform-tucker-tensor-trains) | [Ragged backend](#backend-tucker-tensor-trains) | [Uniform backend](#backend-uniform-supercores) |
|---|---|---|---|---|
| From a tensor train | [`TuckerTensorTrain.from_tensor_train(tt)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train) | [`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3) of the ragged result | [`t3_from_tensor_train(tt)`](#t3toolbox.backend.algebra.t3_conversions.t3_from_tensor_train) | [`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3)`(t3_from_tensor_train(tt))` |
| To a tensor train | [`x.to_tensor_train()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_tensor_train) | [`ut3.to_t3(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.to_t3)`.to_tensor_train()`; stacked: `TuckerTensorTrain.stack(ut3.to_t3(x, masks)).to_tensor_train()` | [`t3_to_tensor_train(x)`](#t3toolbox.backend.algebra.t3_conversions.t3_to_tensor_train), [`t3_absorb_tucker_into_tt(*x)`](#t3toolbox.backend.algebra.t3_operations.t3_absorb_tucker_into_tt) | `t3_to_tensor_train(`[`ut3_to_t3(x, shape, masks)`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3)`)`; stacked: `t3_to_tensor_train(`[`t3_stack`](#t3toolbox.backend.algebra.t3_operations.t3_stack)`(ut3_to_t3(x, shape, masks)))` |
| From a Tucker decomposition | [`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain)`(tuple(a.T for a in A), c.to_tensor_train())` with `c` from [`t3svd_dense(C)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense) | `ut3.from_t3` of the ragged result | `(tuple(a.T for a in A), `[`dense_ttsvd(C)[0]`](#t3toolbox.backend.algebra.t3_svd.dense_ttsvd)`)` | [`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) of the ragged result |
| To a Tucker decomposition | [`x.tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores) transposed; core [`from_tensor_train(x.tt_cores)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train)[`.to_dense()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense) | via `ut3.to_t3(x, masks)` | `x[0]` transposed; core [`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense)`(t3_from_tensor_train(x[1]))` | via [`ut3_to_t3(x, shape, masks)`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3) |
| From a canonical (CP) decomposition | [`TuckerTensorTrain.from_canonical(F)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical) | `ut3.from_t3` of the ragged result | [`t3_from_canonical(F)`](#t3toolbox.backend.algebra.t3_conversions.t3_from_canonical) | [`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3)`(t3_from_canonical(F))` |
| Boundary TT ranks to 1 | [`x.squash_tails()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) | [`ut3.squash_tails(x, masks)`](#t3toolbox.uniform.tucker_tensor_train.squash_tails) | [`t3_squash_tails(x)`](#t3toolbox.backend.algebra.t3_operations.t3_squash_tails) | [`ut3_squash_tails(ut3_apply_masks(x, shape, masks))`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails), [`ut3_squash_tails_masks(masks)`](#t3toolbox.backend.algebra.ut3_masking.ut3_squash_tails_masks) |
| Reverse the mode order | [`x.reverse()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.reverse) | [`x.reverse()`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.reverse), [`masks.reverse()`](#t3toolbox.uniform.masks.UT3Masks.reverse) | `(x[0][::-1], `[`tt_reverse(x[1])`](#t3toolbox.backend.algebra.tt_operations.tt_reverse)`)` | [`ut3_reverse(x)`](#t3toolbox.backend.algebra.ut3_operations.ut3_reverse), [`ut3_reverse_masks(masks)`](#t3toolbox.backend.algebra.ut3_masking.ut3_reverse_masks) |
| Remove redundant rank | [`x.t3svd(...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) | [`ut3.t3svd(x, masks, ...)`](#t3toolbox.uniform.tucker_tensor_train.t3svd) | [`t3svd(x, ...)`](#t3toolbox.backend.algebra.t3_svd.t3svd) | [`ut3svd(x, shape, masks, ...)`](#t3toolbox.backend.algebra.ut3_svd.ut3svd) |

`F` holds the CP factor matrices, rank first: shape `(R, N_i)`. A tangent vector `u` becomes a T3
with [`u.to_t3()`](#t3toolbox.tangent_vectors.T3Tangent.to_t3), closed with
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails)`(*`[`u.to_t3_boundaries()`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries)`)`, and then a tensor train.

**Plain tensor trains** (a tuple of TT cores `(r_i, N_i, r_{i+1})`, no Tucker cores; backend only):

| To do | [Backend](#backend-plain-tensor-trains) |
|---|---|
| Reverse the mode order | [`tt_reverse(tt)`](#t3toolbox.backend.algebra.tt_operations.tt_reverse) |
| Boundary ranks to 1 | [`tt_squash_tails(tt)`](#t3toolbox.backend.algebra.tt_operations.tt_squash_tails) |
| Pad the ranks with zeros, or truncate them | [`tt_change_core_shapes(tt, shape, tt_ranks)`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes) |
| Left- or right-orthogonalize | [`tt_left_orthogonalize(tt)`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_left_orthogonalize), [`tt_right_orthogonalize(tt)`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_right_orthogonalize) |
| Contract two trains core by core (inner product) | [`tt_zipper_left_to_right(tt, tt2)`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_left_to_right), [`tt_zipper_right_to_left(tt, tt2)`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_right_to_left) |
| The derivative of those contractions | [`tt_zipper_tangent_left_to_right`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_tangent_left_to_right), [`tt_zipper_tangent_right_to_left`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_tangent_right_to_left) |
| Decompose a dense array (TT-SVD) | [`dense_ttsvd(T)`](#t3toolbox.backend.algebra.t3_svd.dense_ttsvd); frontend: [`TuckerTensorTrain.t3svd_dense(T)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense)`[0].to_tensor_train()` |
| Decompose a dense array (Tucker) | [`dense_tucker_svd(T)`](#t3toolbox.backend.algebra.t3_svd.dense_tucker_svd) |
| Round | `t3_to_tensor_train(`[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd)`(t3_from_tensor_train(tt), rtol=...)[0])` ([backend](#round-through-a-t3), [frontend](#round-a-tensor-train)) |

## Conventions

Complete program: [tensor_trains_conventions.py](../../examples/howdoi/tensor_trains_conventions.py)

The names used here, against the usual ones:

| Here | Usually | Shape or length |
|---|---|---|
| T3, `TuckerTensorTrain` | Tucker tensor train, extended tensor train (ETT) | |
| `shape`, `N_i` | mode sizes, dimensions | length `d` |
| `tt_ranks`, `r_i` | TT ranks, bond dimensions | length `d + 1`, the two ends included |
| `tucker_ranks`, `n_i` | Tucker ranks, multilinear ranks | length `d` |
| TT core | TT core | `(r_i, n_i, r_{i+1})` |
| **Tucker core** | **factor matrix** (often stored transposed) | `(n_i, N_i)` |
| central core (the train of TT cores) | core tensor | `n_0 x ... x n_{d-1}` |

Mind the clash: a "Tucker core" here is a factor matrix, never the core tensor.

**The TT cores** have the common layout `(r_left, N, r_right)`, core `i` belongs to mode `i`, and
the train contracts left to right. A tensor-train library that uses this layout needs no changes:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)  # the tensor this train represents

x = t3t.TuckerTensorTrain.from_tensor_train(tt)
print(x.shape, x.tt_ranks)
print(np.allclose(x.to_dense(), T))
```

```text
(10, 11, 12) (1, 3, 2, 1)
True
```

If your cores store their axes in another order, transpose each one to `(r_left, N, r_right)`
first, for example `G.transpose(1, 0, 2)` for cores stored as `(N, r_left, r_right)`.

**The Tucker cores** are `(n, N)`, rank first. Many libraries store a factor matrix as `N x n`,
basis vectors in the columns; transpose it. The constructor catches the mistake only when the
shapes disagree. A square factor passes silently and gives a different tensor:

```python
A = [np.random.randn(10, 3), np.random.randn(11, 4), np.random.randn(12, 2)]  # N x n factors
core_tt = [np.random.randn(1, 3, 2), np.random.randn(2, 4, 2), np.random.randn(2, 2, 1)]
T = np.einsum('aib,bjc,ckd,xi,yj,zk->xyz', *core_tt, *A)

y = t3t.TuckerTensorTrain(tuple(a.T for a in A), core_tt)  # transposed: right
print(np.allclose(y.to_dense(), T))

try:
    t3t.TuckerTensorTrain(tuple(A), core_tt)  # not transposed: wrong
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

S = np.random.randn(3, 3)  # a square factor for mode 0
z_right = t3t.TuckerTensorTrain((S.T, A[1].T, A[2].T), core_tt)
z_wrong = t3t.TuckerTensorTrain((S, A[1].T, A[2].T), core_tt)
print(z_wrong.allclose(z_right))  # no error, but not the same tensor
```

```text
True
ValueError: TuckerTensorTrain: tt_cores[0] and tucker_cores[0] disagree on n[0].
False
```

**The boundary TT ranks** `r_0` and `r_d` are usually 1. When they are not, the two ends of the
train are contracted with vectors of ones, so the tensor is the sum over both boundary indices.
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) folds those sums
into the end cores and makes both ranks 1 without changing the tensor:

```python
wide = [np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 4)]
w = t3t.TuckerTensorTrain.from_tensor_train(wide)
print(w.tt_ranks, np.allclose(w.to_dense(), np.einsum('aib,bjc,ckd->ijk', *wide)))

w1 = w.squash_tails()
print(w1.tt_ranks, w1.allclose(w))
```

```text
(2, 3, 2, 4) True
(1, 3, 2, 1) True
```

A tensor ring (also called a periodic tensor train) is different: it takes the trace over a shared
boundary index, not the sum. Passing its cores to `from_tensor_train` gives the wrong tensor. Write
the ring as a sum of `r_0` tensor trains, one per boundary index, and add them as T3s (this
needs at least two cores):

```python
ring = [np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 2)]
R = np.einsum('aib,bjc,cka->ijk', *ring)  # trace over the boundary index a
print(np.allclose(t3t.TuckerTensorTrain.from_tensor_train(ring).to_dense(), R))

terms = [t3t.TuckerTensorTrain.from_tensor_train([ring[0][a:a + 1], *ring[1:-1], ring[-1][:, :, a:a + 1]])
         for a in range(ring[0].shape[0])]
r = sum(terms[1:], terms[0])
r, _, _ = r.t3svd()  # remove the rank the sum made redundant
print(r.ranks, np.allclose(r.to_dense(), R))
```

```text
False
((6, 11, 4), (1, 6, 4, 1)) True
```

**The modes** run in the order of the cores: core 0 is the first axis of `to_dense()`. A library
that numbers them the other way round needs
[`reverse`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.reverse):

```python
print(x.reverse().shape, np.allclose(x.reverse().to_dense(), x.to_dense().transpose(2, 1, 0)))
```

```text
(12, 11, 10) True
```

## Tucker tensor trains

Complete program: [tensor_trains_t3.py](../../examples/howdoi/tensor_trains_t3.py)

[`from_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train) uses
identity Tucker cores, so the Tucker ranks equal the mode sizes. A lossless
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) brings them down to the
minimal Tucker ranks, at most `min(N_i, r_i * r_{i+1})`:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)

x = t3t.TuckerTensorTrain.from_tensor_train(tt)
print(x.ranks, x.has_minimal_ranks())

x, _, _ = x.t3svd()
print(x.ranks, x.has_minimal_ranks(), np.allclose(x.to_dense(), T))
```

```text
((10, 11, 12), (1, 3, 2, 1)) False
((3, 6, 2), (1, 3, 2, 1)) True True
```

[`to_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_tensor_train) multiplies
each Tucker core into its TT core and returns a tuple of cores `(r_i, N_i, r_{i+1})`:

```python
tt_again = x.to_tensor_train()
print([G.shape for G in tt_again])
print(np.allclose(np.einsum('aib,bjc,ckd->ijk', *tt_again), T))
```

```text
[(1, 10, 3), (3, 11, 2), (2, 12, 1)]
True
```

Leading axes on the cores are a stack, as everywhere in the library
([stacking](stacking.md)):

```python
tts = [np.random.randn(4, *G.shape) for G in tt]  # four tensor trains
xs = t3t.TuckerTensorTrain.from_tensor_train(tts)
print(xs.stack_shape, [G.shape for G in xs.to_tensor_train()])
```

```text
(4,) [(4, 1, 10, 3), (4, 3, 11, 2), (4, 2, 12, 1)]
```

### Round a tensor train

There is no rounding for plain tensor trains; round the T3 instead. Arithmetic on T3s is exact and
grows the ranks ([arithmetic](arithmetic.md)). A lossless `t3svd` removes only the rank that the
core shapes prove redundant; a tolerance or rank caps remove the rest
([rounding](rounding.md)). Here the sum `x + x` has twice the ranks it needs:

```python
s = x + x
print(s.tt_ranks)

s_lossless, _, _ = s.t3svd()
s_rounded, _, _ = s.t3svd(rtol=1e-10)
print(s_lossless.tt_ranks, s_rounded.tt_ranks)
print([G.shape for G in s_rounded.to_tensor_train()], np.allclose(s_rounded.to_dense(), 2 * T))
```

```text
(1, 6, 4, 1)
(1, 6, 4, 1) (1, 3, 2, 1)
[(1, 10, 3), (3, 11, 2), (2, 12, 1)] True
```

### From and to a Tucker decomposition

A Tucker decomposition has factor matrices `A_i` and a dense core tensor `C`. To make a T3,
transpose the factors into Tucker cores and write `C` as a tensor train: decompose it with
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense) and take
`to_tensor_train()` of the result:

```python
A = [np.random.randn(10, 3), np.random.randn(11, 4), np.random.randn(12, 2)]  # N x n factors
C = np.random.randn(3, 4, 2)
T = np.einsum('abc,ia,jb,kc->ijk', C, *A)

c, _, _ = t3t.TuckerTensorTrain.t3svd_dense(C)
y = t3t.TuckerTensorTrain(tuple(a.T for a in A), c.to_tensor_train())
print(y.ranks, np.allclose(y.to_dense(), T))
```

```text
((3, 4, 2), (1, 3, 2, 1)) True
```

Back again: the factors are the transposed Tucker cores, and the core tensor is the train of TT
cores, which `from_tensor_train(...).to_dense()` forms:

```python
A_again = [B.T for B in y.tucker_cores]
C_again = t3t.TuckerTensorTrain.from_tensor_train(y.tt_cores).to_dense()
print(C_again.shape, np.allclose(np.einsum('abc,ia,jb,kc->ijk', C_again, *A_again), T))
```

```text
(3, 4, 2) True
```

A canonical (CP) decomposition converts with
[`from_canonical`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical), whose factors
are rank first too, `(R, N_i)`; see [create](create.md#from-a-dense-array-or-another-format).

## Uniform Tucker tensor trains

Complete program: [tensor_trains_uniform.py](../../examples/howdoi/tensor_trains_uniform.py)

The uniform layer has no tensor-train conversions of its own. Go through a ragged T3 with
[`ut3.from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3), which returns the padded arrays and their [masks](#t3toolbox.uniform.masks.UT3Masks), and
[`ut3.to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3)
([ragged and uniform](ragged_uniform.md)):

```python
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)

ux, masks = ut3.from_t3(t3t.TuckerTensorTrain.from_tensor_train(tt))
print(masks.tt_ranks, np.allclose(ut3.to_dense(ux, masks), T))

tt_again = ut3.to_t3(ux, masks).to_tensor_train()
print([G.shape for G in tt_again])
```

```text
[1 3 2 1] True
[(1, 10, 3), (3, 11, 2), (2, 12, 1)]
```

On a stack, `ut3.to_t3` returns a tuple of unstacked T3s
([ragged and uniform](ragged_uniform.md#stacked-tucker-tensor-trains)); restack them with
[`TuckerTensorTrain.stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack) first:

```python
uxs, s_masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
tts = t3t.TuckerTensorTrain.stack(ut3.to_t3(uxs, s_masks)).to_tensor_train()
print([G.shape for G in tts])
print(np.allclose(np.einsum('...aib,...bjc,...ckd->...ijk', *tts), ut3.to_dense(uxs, s_masks)))
```

```text
[(2, 1, 10, 3), (2, 3, 11, 2), (2, 2, 12, 1)]
True
```

## Backend: Tucker tensor trains

Complete program: [tensor_trains_backend_t3.py](../../examples/howdoi/tensor_trains_backend_t3.py)

The raw data of a T3 is the pair `(tucker_cores, tt_cores)`.
[`t3_from_tensor_train`](#t3toolbox.backend.algebra.t3_conversions.t3_from_tensor_train) and
[`t3_to_tensor_train`](#t3toolbox.backend.algebra.t3_conversions.t3_to_tensor_train) convert;
[`t3_absorb_tucker_into_tt`](#t3toolbox.backend.algebra.t3_operations.t3_absorb_tucker_into_tt) does the
same as `t3_to_tensor_train` but takes the two core tuples as separate arguments:

```python
import numpy as np
from t3toolbox.backend.algebra import t3_conversions, t3_operations, t3_svd, tt_operations

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)

x = t3_conversions.t3_from_tensor_train(tt)
print([B.shape for B in x[0]], np.allclose(t3_conversions.t3_to_dense(x), T))

x, _, _ = t3_svd.t3svd(x)  # lossless: minimal Tucker ranks
tt_again = t3_conversions.t3_to_tensor_train(x)
print([G.shape for G in tt_again], np.allclose(np.einsum('aib,bjc,ckd->ijk', *tt_again), T))
print(all(np.allclose(G, H) for G, H in zip(t3_operations.t3_absorb_tucker_into_tt(*x), tt_again)))
```

```text
[(10, 10), (11, 11), (12, 12)] True
[(1, 10, 3), (3, 11, 2), (2, 12, 1)] True
True
```

Boundary ranks and mode order, with
[`t3_squash_tails`](#t3toolbox.backend.algebra.t3_operations.t3_squash_tails) and
[`tt_reverse`](#t3toolbox.backend.algebra.tt_operations.tt_reverse) on the TT cores:

```python
wide = (np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 4))
w = t3_conversions.t3_from_tensor_train(wide)
w1 = t3_operations.t3_squash_tails(w)
print([G.shape for G in w1[1]], np.allclose(t3_conversions.t3_to_dense(w1), t3_conversions.t3_to_dense(w)))

x_rev = (x[0][::-1], tt_operations.tt_reverse(x[1]))
print(np.allclose(t3_conversions.t3_to_dense(x_rev), T.transpose(2, 1, 0)))
```

```text
[(1, 10, 3), (3, 11, 2), (2, 12, 1)] True
True
```

A Tucker decomposition, both ways. [`dense_tucker_svd`](#t3toolbox.backend.algebra.t3_svd.dense_tucker_svd)
computes one from a dense array, and returns its bases already in this library's orientation,
`(n, N)`:

```python
(bases, C), _ = t3_svd.dense_tucker_svd(T, max_ranks=(3, 6, 2))
print([B.shape for B in bases], C.shape)

core_tt, _ = t3_svd.dense_ttsvd(C)
y = (bases, core_tt)
print(np.allclose(t3_conversions.t3_to_dense(y), T))

C_again = t3_conversions.t3_to_dense(t3_conversions.t3_from_tensor_train(y[1]))
print(np.allclose(C_again, C))
```

```text
[(3, 10), (6, 11), (2, 12)] (3, 6, 2)
True
True
```

## Backend: uniform supercores

Complete program: [tensor_trains_backend_uniform.py](../../examples/howdoi/tensor_trains_backend_uniform.py)

A uniform T3 in the backend is three values: `cores`, the two supercores `(tucker_supercore, tt_supercore)`; its `shape`; and its `masks`,
`(tucker_edge_mask, tt_edge_mask)`. Convert through the
ragged form with [`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3) and
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3):

```python
import numpy as np
from t3toolbox.backend.algebra import (t3_conversions, t3_operations, ut3_conversions, ut3_linalg, ut3_masking,
                                       ut3_operations)

np.random.seed(0)
wide = [np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 4)]
T = np.einsum('aib,bjc,ckd->ijk', *wide)

x, shape, x_masks = ut3_conversions.t3_to_ut3(t3_conversions.t3_from_tensor_train(wide))

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(cores, shape, masks), shape)

print(x_masks[1].sum(-1), np.allclose(dense(x, x_masks), T))  # TT ranks from the masks

tt_again = t3_conversions.t3_to_tensor_train(ut3_conversions.ut3_to_t3(x, shape, x_masks))
print([G.shape for G in tt_again])
```

```text
[2 3 2 4] True
[(2, 10, 3), (3, 11, 2), (2, 12, 4)]
```

`t3_to_ut3` keeps the boundary ranks, here 2 and 4, and the direct sum adds them
([arithmetic](arithmetic.md#uniform-supercores)).
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails) brings them to 1. It sums over the legs, so mask the supercores first:

```python
y, y_masks = ut3_linalg.ut3_direct_sum(x, x), ut3_masking.ut3_direct_sum_masks(x_masks, x_masks)
print(y_masks[1].sum(-1))
y = ut3_operations.ut3_squash_tails(ut3_masking.ut3_apply_masks(y, shape, y_masks))
y_masks = ut3_masking.ut3_squash_tails_masks(y_masks)
print(y_masks[1].sum(-1), np.allclose(dense(y, y_masks), 2 * T))
```

```text
[4 6 4 8]
[1 6 4 1] True
```

On a stacked uniform T3, `ut3_to_t3` returns a tuple of unstacked T3s; restack them with
[`t3_stack`](#t3toolbox.backend.algebra.t3_operations.t3_stack):

```python
xs, _, xs_masks = ut3_conversions.t3_to_ut3(t3_conversions.t3_from_tensor_train([np.random.randn(2, *G.shape) for G in wide]))
tts = t3_conversions.t3_to_tensor_train(t3_operations.t3_stack(ut3_conversions.ut3_to_t3(xs, shape, xs_masks)))
print([G.shape for G in tts])
print(np.allclose(np.einsum('...aib,...bjc,...ckd->...ijk', *tts), dense(xs, xs_masks)))
```

```text
[(2, 2, 10, 3), (2, 3, 11, 2), (2, 2, 12, 4)]
True
```

## Backend: plain tensor trains

Complete program: [tensor_trains_backend_tt.py](../../examples/howdoi/tensor_trains_backend_tt.py)

The `tt_` functions in [`tt_operations`](#t3toolbox.backend.algebra.tt_operations) and
[`tt_orthogonalization`](#t3toolbox.backend.algebra.tt_orthogonalization) act on the TT cores alone, so
they work on any plain tensor train. There is no frontend class for a plain tensor train.

```python
import numpy as np
from t3toolbox.backend.algebra import t3_svd, tt_operations, tt_orthogonalization

np.random.seed(0)
tt = (np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1))
T = np.einsum('aib,bjc,ckd->ijk', *tt)

def dense(cores):  # a 3-mode train with boundary ranks 1, as a dense array
    return np.einsum('aib,bjc,ckd->ijk', *cores)
```

[`tt_reverse`](#t3toolbox.backend.algebra.tt_operations.tt_reverse) reverses the mode order,
[`tt_squash_tails`](#t3toolbox.backend.algebra.tt_operations.tt_squash_tails) makes the boundary ranks 1,
and [`tt_change_core_shapes`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes) pads the ranks
with zeros (the tensor is unchanged) or truncates them (it is not). Its second argument is the
middle axis of each core, here the mode sizes:

```python
print([G.shape for G in tt_operations.tt_reverse(tt)])
print(np.allclose(dense(tt_operations.tt_reverse(tt)), T.transpose(2, 1, 0)))

wide = (np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 4))
squashed = tt_operations.tt_squash_tails(wide)
print([G.shape for G in squashed], np.allclose(dense(squashed), np.einsum('aib,bjc,ckd->ijk', *wide)))

padded = tt_operations.tt_change_core_shapes(tt, (10, 11, 12), (1, 5, 4, 1))
print([G.shape for G in padded], np.allclose(dense(padded), T))
```

```text
[(1, 12, 2), (2, 11, 3), (3, 10, 1)]
True
[(1, 10, 3), (3, 11, 2), (2, 12, 1)] True
[(1, 10, 5), (5, 11, 4), (4, 12, 1)] True
```

[`tt_left_orthogonalize`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_left_orthogonalize) makes
every core but the last left-orthogonal, so the last core carries the norm;
[`tt_right_orthogonalize`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_right_orthogonalize) is the
mirror image:

```python
L = tt_orthogonalization.tt_left_orthogonalize(tt)
print(np.allclose(dense(L), T))
print(all(np.allclose(np.einsum('aib,aic->bc', G, G), np.eye(G.shape[2])) for G in L[:-1]))
print(np.isclose(np.linalg.norm(L[-1]), np.linalg.norm(T)))

R = tt_orthogonalization.tt_right_orthogonalize(tt)
print(np.allclose(dense(R), T), np.isclose(np.linalg.norm(R[0]), np.linalg.norm(T)))
```

```text
True
True
True
True True
```

[`tt_zipper_left_to_right`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_left_to_right) contracts
two trains over their shared mode indices, one core at a time, and returns the `d + 1` partial
contractions. The last one is the inner product.
[`tt_zipper_right_to_left`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_right_to_left) sweeps the
other way, so its first one is:

```python
tt2 = (np.random.randn(1, 10, 2), np.random.randn(2, 11, 2), np.random.randn(2, 12, 1))
Z = tt_operations.tt_zipper_left_to_right(tt, tt2)
print([M.shape for M in Z])
print(np.isclose(Z[-1][0, 0], np.sum(T * dense(tt2))))

Z_back = tt_operations.tt_zipper_right_to_left(tt, tt2)
print(np.isclose(Z_back[0][0, 0], np.sum(T * dense(tt2))))
```

```text
[(1, 1), (3, 2), (2, 2), (1, 1)]
True
True
```

[`tt_zipper_tangent_left_to_right`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_tangent_left_to_right)
and its right-to-left twin give the derivative of all `d + 1` partial contractions along directions
`dA`, `dB` for the two trains, with leading axes for a stack of directions; their docstrings show
them.

[`dense_ttsvd`](#t3toolbox.backend.algebra.t3_svd.dense_ttsvd) decomposes a dense array into a tensor
train, and returns the singular values of each unfolding, `d + 1` of them with the two ends
included. Without truncation it keeps every singular value, zeros included, so the ranks are the
full sizes of the unfoldings, not the ranks of the tensor. Give it `rtol`, `atol` or `max_ranks` to
truncate:

```python
cores, ss = t3_svd.dense_ttsvd(T)
print([G.shape for G in cores], len(ss), np.allclose(dense(cores), T))

cores, ss = t3_svd.dense_ttsvd(T, rtol=1e-10)
print([G.shape for G in cores], np.allclose(dense(cores), T))
```

```text
[(1, 10, 10), (10, 11, 12), (12, 12, 1)] 4 True
[(1, 10, 3), (3, 11, 2), (2, 12, 1)] True
```

### Round through a T3

There is no rounding for a plain tensor train. Convert it to a T3, round with
[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd), and convert back. Here the sum of `tt` with itself,
formed with [`t3_add`](#t3toolbox.backend.algebra.t3_linalg.t3_add), has twice the ranks it needs:

```python
from t3toolbox.backend.algebra import t3_conversions, t3_linalg

x = t3_conversions.t3_from_tensor_train(tt)
s = t3_linalg.t3_add(x, x)
print([G.shape for G in t3_conversions.t3_to_tensor_train(s)])

s_rounded, _, _ = t3_svd.t3svd(s, rtol=1e-10)
tt_rounded = t3_conversions.t3_to_tensor_train(s_rounded)
print([G.shape for G in tt_rounded], np.allclose(dense(tt_rounded), 2 * T))
```

```text
[(1, 10, 6), (6, 11, 4), (4, 12, 1)]
[(1, 10, 3), (3, 11, 2), (2, 12, 1)] True
```

## See also

- [How do I create a Tucker tensor train, read it back, and save it?](create.md): the other constructors, including
  `from_canonical` and `t3svd_dense`.
- [How do I compress a dense tensor, or a function sampled on a grid, to a given accuracy?](compress.md#other-formats): compress a dense array to a
  tensor train or a Tucker decomposition.
- [How do I round a Tucker tensor train with t3svd?](rounding.md)
- [How do I orthogonalize a Tucker tensor train?](orthogonalize.md)
- [How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?](modes.md): reverse the mode order, and join or split T3s.
- [How do I fix a shape or rank error?](errors.md): the errors a wrong core layout
  raises.
- [How do I do arithmetic with Tucker tensor trains?](arithmetic.md)
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [How do I work with stacked objects?](stacking.md)
- [Glossary](../glossary.md)
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`from_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train),
[`to_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_tensor_train),
[`from_canonical`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_canonical),
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails),
[`reverse`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.reverse),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`t3svd_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd_dense),
[`stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.shape),
[`ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ranks),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape)

[`t3toolbox.uniform`](#t3toolbox.uniform):
[`randn`](#t3toolbox.uniform.tucker_tensor_train.randn),
[`from_t3`](#t3toolbox.uniform.tucker_tensor_train.from_t3),
[`to_t3`](#t3toolbox.uniform.tucker_tensor_train.to_t3),
[`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense),
[`squash_tails`](#t3toolbox.uniform.tucker_tensor_train.squash_tails),
[`t3svd`](#t3toolbox.uniform.tucker_tensor_train.t3svd).
[`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores):
[`reverse`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.reverse).
[`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks):
[`reverse`](#t3toolbox.uniform.masks.UT3Masks.reverse),
[`tt_ranks`](#t3toolbox.uniform.masks.UT3Masks.tt_ranks)

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent): [`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3)

Backend, ragged T3s. [`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_from_tensor_train`](#t3toolbox.backend.algebra.t3_conversions.t3_from_tensor_train),
[`t3_to_tensor_train`](#t3toolbox.backend.algebra.t3_conversions.t3_to_tensor_train),
[`t3_from_canonical`](#t3toolbox.backend.algebra.t3_conversions.t3_from_canonical),
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense).
[`t3_operations`](#t3toolbox.backend.algebra.t3_operations):
[`t3_absorb_tucker_into_tt`](#t3toolbox.backend.algebra.t3_operations.t3_absorb_tucker_into_tt),
[`t3_squash_tails`](#t3toolbox.backend.algebra.t3_operations.t3_squash_tails),
[`t3_stack`](#t3toolbox.backend.algebra.t3_operations.t3_stack).
[`t3_linalg`](#t3toolbox.backend.algebra.t3_linalg):
[`t3_add`](#t3toolbox.backend.algebra.t3_linalg.t3_add).
[`t3_svd`](#t3toolbox.backend.algebra.t3_svd):
[`t3svd`](#t3toolbox.backend.algebra.t3_svd.t3svd),
[`dense_ttsvd`](#t3toolbox.backend.algebra.t3_svd.dense_ttsvd),
[`dense_tucker_svd`](#t3toolbox.backend.algebra.t3_svd.dense_tucker_svd)

Backend, uniform T3s. [`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_t3`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_t3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`ut3_operations`](#t3toolbox.backend.algebra.ut3_operations):
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails),
[`ut3_reverse`](#t3toolbox.backend.algebra.ut3_operations.ut3_reverse).
[`ut3_masking`](#t3toolbox.backend.algebra.ut3_masking):
[`ut3_apply_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks),
[`ut3_direct_sum_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_masks),
[`ut3_reverse_masks`](#t3toolbox.backend.algebra.ut3_masking.ut3_reverse_masks).
[`ut3_linalg`](#t3toolbox.backend.algebra.ut3_linalg):
[`ut3_direct_sum`](#t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum).
[`ut3_svd`](#t3toolbox.backend.algebra.ut3_svd):
[`ut3svd`](#t3toolbox.backend.algebra.ut3_svd.ut3svd)

Backend, plain tensor trains. [`tt_operations`](#t3toolbox.backend.algebra.tt_operations):
[`tt_reverse`](#t3toolbox.backend.algebra.tt_operations.tt_reverse),
[`tt_squash_tails`](#t3toolbox.backend.algebra.tt_operations.tt_squash_tails),
[`tt_change_core_shapes`](#t3toolbox.backend.algebra.tt_operations.tt_change_core_shapes),
[`tt_zipper_left_to_right`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_left_to_right),
[`tt_zipper_right_to_left`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_right_to_left),
[`tt_zipper_tangent_left_to_right`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_tangent_left_to_right),
[`tt_zipper_tangent_right_to_left`](#t3toolbox.backend.algebra.tt_operations.tt_zipper_tangent_right_to_left).
[`tt_orthogonalization`](#t3toolbox.backend.algebra.tt_orthogonalization):
[`tt_left_orthogonalize`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_left_orthogonalize),
[`tt_right_orthogonalize`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_right_orthogonalize)
