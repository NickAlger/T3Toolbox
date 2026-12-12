# How do I orthogonalize a Tucker tensor train?

[← All "How do I ...?" pages](index.md)

Orthogonalizing rewrites the cores of a Tucker tensor train (T3) so that all of them but one are
orthonormal, without changing the tensor. For the **left-orthogonal form** call
`x.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()`, or take the output of
`t3svd`, which is always left-orthogonal. To leave any other core as the one non-orthogonal core,
call [`orthogonalize_relative_to_tt_core(k)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.orthogonalize_relative_to_tt_core)
or [`orthogonalize_relative_to_tucker_core(k)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.orthogonalize_relative_to_tucker_core).
When the boundary TT ranks are 1, that core then carries everything: its norm is the norm of the
tensor, and an SVD of it gives the tensor's singular values at each of its edges.
[`t3_orthogonal_representations`](#t3toolbox.frame_variations_format.t3_orthogonal_representations)
gives that core for every `k` at once, from one sweep.

A core is orthonormal in one of four senses, named for the side of the cut edge the orthonormality
sums over ([glossary](../glossary.md)). For a Tucker core `B` of shape `(ni, Ni)` and a TT core `G`
of shape `(ri, ni, r(i+1))`:

| Sense | Condition | `numpy` check |
|---|---|---|
| down (Tucker core) | `B Bᵀ = I` | `np.einsum('io,jo->ij', B, B)` |
| left (TT core) | the `(ri·ni) × r(i+1)` unfolding has orthonormal columns | `np.einsum('aib,aic->bc', G, G)` |
| right (TT core) | the `ri × (ni·r(i+1))` unfolding has orthonormal rows | `np.einsum('aib,cib->ac', G, G)` |
| up (TT core) | the `ni × (ri·r(i+1))` matricization has orthonormal rows | `np.einsum('aib,ajb->ij', G, G)` |

The **left-orthogonal form** has every Tucker core down-orthogonal and every TT core but the last
left-orthogonal; the **right-orthogonal form** is the mirror image, with every TT core but the first
right-orthogonal. A frame holds all four kinds of orthonormal core at once (see
[Frames](#frames)).

The table gives each operation in each layer, and each column is run as a complete program in the
section its heading links to. Frontend: `x` is an object, and the spelling is the same for ragged
and uniform objects except where marked. Backend: `x` is the raw data (`.data`).

| To do | [Frontend](#tucker-tensor-trains) | [Ragged backend](#ragged-cores) | [Uniform backend](#uniform-supercores) |
|---|---|---|---|
| Left-orthogonal form | `x.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()`; [`x.t3svd()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) | [`t3_left_orthogonalize(x)`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_left_orthogonalize) | `ut3_left_orthogonalize_tt_cores(ut3_down_orthogonalize_tucker_cores(x))` |
| Right-orthogonal form | `x.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()` | [`t3_right_orthogonalize(x)`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_right_orthogonalize) | `ut3_right_orthogonalize_tt_cores(ut3_down_orthogonalize_tucker_cores(x))` |
| Down-orthogonalize the Tucker cores | [`x.down_orthogonalize_tucker_cores()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.down_orthogonalize_tucker_cores) | [`t3_down_orthogonalize_tucker_cores(x)`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_down_orthogonalize_tucker_cores) | [`ut3_down_orthogonalize_tucker_cores(x)`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores) |
| Left-orthogonalize the TT cores | [`x.left_orthogonalize_tt_cores()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.left_orthogonalize_tt_cores) | [`tt_left_orthogonalize(tt_cores)`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_left_orthogonalize) | [`ut3_left_orthogonalize_tt_cores(x)`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_left_orthogonalize_tt_cores) |
| Right-orthogonalize the TT cores | [`x.right_orthogonalize_tt_cores()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.right_orthogonalize_tt_cores) | [`tt_right_orthogonalize(tt_cores)`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_right_orthogonalize) | [`ut3_right_orthogonalize_tt_cores(x)`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_right_orthogonalize_tt_cores) |
| Up-orthogonalize the TT cores | [`x.up_orthogonalize_tt_cores()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.up_orthogonalize_tt_cores) | [`t3_up_orthogonalize_tt_cores(x)`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_up_orthogonalize_tt_cores) | [`ut3_up_orthogonalize_tt_cores(x)`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_up_orthogonalize_tt_cores) |
| All cores but TT core `k` | [`x.orthogonalize_relative_to_tt_core(k)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.orthogonalize_relative_to_tt_core), ragged only | [`t3_orthogonalize_relative_to_tt_core(x, k)`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonalize_relative_to_tt_core) | the core: `ut3_orthogonal_representations(x)[1][1][k]` |
| All cores but Tucker core `k` | [`x.orthogonalize_relative_to_tucker_core(k)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.orthogonalize_relative_to_tucker_core), ragged only | [`t3_orthogonalize_relative_to_tucker_core(x, k)`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonalize_relative_to_tucker_core) | the core: `ut3_orthogonal_representations(x)[1][0][k]` |
| The non-orthogonal core for every `k` at once | [`t3_orthogonal_representations(x)`](#t3toolbox.frame_variations_format.t3_orthogonal_representations), [`ut3_orthogonal_representations(x)`](#t3toolbox.uniform_frame_variations_format.ut3_orthogonal_representations): the centers | [`t3_orthogonal_representations(x)[1]`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations) | [`ut3_orthogonal_representations(x)[1]`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations) |
| One SVD at one edge | [`x.down_svd_tucker_core(i)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.down_svd_tucker_core), [`left_svd_tt_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.left_svd_tt_core), [`right_svd_tt_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.right_svd_tt_core), [`up_svd_tt_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.up_svd_tt_core), ragged only | [`t3_down_svd_tucker_core(x, i)`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_down_svd_tucker_core), [`t3_left_svd_tt_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_left_svd_tt_core), [`t3_right_svd_tt_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_right_svd_tt_core), [`t3_up_svd_tt_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_up_svd_tt_core) | none |
| Is it in left or right form? | [`x.is_left_orthogonal()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_left_orthogonal), [`x.is_right_orthogonal()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_right_orthogonal) | [`t3_orthogonality_residual(x, 'left')`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual) | [`ut3_orthogonality_residual(x, 'left')`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_orthogonality_residual) |
| All four forms at once: the frame | [`t3_orthogonal_representations(x).frame`](#t3toolbox.frame_variations_format.t3_orthogonal_representations) | [`t3_orthogonal_representations(x)[0]`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations) | [`ut3_orthogonal_representations(x)[0]`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations) |
| Is the frame orthogonal? | [`frame.is_orthogonal()`](#t3toolbox.frame_variations_format.T3Frame.is_orthogonal) | [`fv_frame_orthogonality_residual(frame)`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual) | [`ufv_frame_orthogonality_residual(frame)`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual) |

On uniform objects the frame is a `UT3Frame`, built with
[`ut3_orthogonal_representations(x).frame`](#t3toolbox.uniform_frame_variations_format.ut3_orthogonal_representations)
or `MANIFOLD.base_point(x).frame`.
Orthogonalizing never changes the tensor and never raises a rank; it can lower ranks that the core
shapes prove redundant ([Ranks](#ranks)).

The sections build up from the simplest case: [Tucker tensor trains](#tucker-tensor-trains),
[stacked](#stacked-tucker-tensor-trains) and [uniform](#uniform-tucker-tensor-trains) T3s,
[frames and every relative form at once](#frames), then the [backend](#backend).

## Tucker tensor trains

Complete program: [orthogonalize_t3.py](../../examples/howdoi/orthogonalize_t3.py)

### Left- and right-orthogonal forms

Down-orthogonalize the Tucker cores, pushing each remainder up into its TT core, then sweep the TT
cores left to right (or right to left). The tensor is unchanged, and the last (or first) TT core
carries its whole norm:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results
print(x.is_left_orthogonal(), x.is_right_orthogonal())

xl = x.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
xr = x.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
print(xl.is_left_orthogonal(), xr.is_right_orthogonal())
print(np.allclose(xl.to_dense(), X), np.allclose(xr.to_dense(), X))
print(np.isclose(np.linalg.norm(xl.tt_cores[-1]), np.linalg.norm(X)),
      np.isclose(np.linalg.norm(xr.tt_cores[0]), np.linalg.norm(X)))
```

```text
False False
True True
True True
True True
```

The checkers test the conditions in the table above. By hand, for one core of each kind:

```python
B, G = xl.tucker_cores[1], xl.tt_cores[1]
print(np.allclose(np.einsum('io,jo->ij', B, B), np.eye(B.shape[0])))   # down
print(np.allclose(np.einsum('aib,aic->bc', G, G), np.eye(G.shape[2])))  # left
```

```text
True
True
```

[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) returns the left-orthogonal form
too, whether or not it truncates:

```python
print(x.t3svd()[0].is_left_orthogonal(), x.t3svd(max_tt_ranks=2)[0].is_left_orthogonal())
```

```text
True True
```

Both calls are needed: the TT sweep alone leaves the Tucker cores as they were, so it is not the
left form.
[`up_orthogonalize_tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.up_orthogonalize_tt_cores)
goes the other way from down-orthogonalizing: it makes every TT core up-orthogonal and pushes the
remainders down into the Tucker cores:

```python
print(x.left_orthogonalize_tt_cores().is_left_orthogonal())
xu = x.up_orthogonalize_tt_cores()
G = xu.tt_cores[1]
print(np.allclose(np.einsum('aib,ajb->ij', G, G), np.eye(G.shape[1])), np.allclose(xu.to_dense(), X))
```

```text
False
True True
```

### Orthogonal relative to one core

[`orthogonalize_relative_to_tt_core(k)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.orthogonalize_relative_to_tt_core)
makes the TT cores left of `k` left-orthogonal, those right of `k` right-orthogonal, and every
Tucker core down-orthogonal.
[`orthogonalize_relative_to_tucker_core(k)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.orthogonalize_relative_to_tucker_core)
does the same around Tucker core `k`, with TT core `k` up-orthogonal. Either way, the remaining core
holds the norm of the tensor. `k = d - 1` and `k = 0` give the left and right forms:

```python
y = x.orthogonalize_relative_to_tt_core(1)
print(np.allclose(y.to_dense(), X), np.isclose(np.linalg.norm(y.tt_cores[1]), np.linalg.norm(X)))

y = x.orthogonalize_relative_to_tucker_core(1)
print(np.allclose(y.to_dense(), X), np.isclose(np.linalg.norm(y.tucker_cores[1]), np.linalg.norm(X)))

print(x.orthogonalize_relative_to_tt_core(2).is_left_orthogonal(),
      x.orthogonalize_relative_to_tt_core(0).is_right_orthogonal())
```

```text
True True
True True
True True
```

The norm reading needs the boundary TT ranks to be 1. A sum has boundary ranks 2, and
orthogonalizing keeps them; the checkers still say `True`, but the center core no longer holds the
norm. [`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) first:

```python
s = x + x
print(s.tt_ranks)
y = s.orthogonalize_relative_to_tt_core(2)
print(y.is_left_orthogonal(), np.isclose(np.linalg.norm(y.tt_cores[2]), 2 * np.linalg.norm(X)))

y = s.squash_tails().orthogonalize_relative_to_tt_core(2)
print(y.tt_ranks, np.isclose(np.linalg.norm(y.tt_cores[2]), 2 * np.linalg.norm(X)))
```

```text
(2, 6, 4, 2)
True False
(1, 6, 4, 1) True
```

You do not need any of this to get a norm: [`x.norm()`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm)
squashes, orthogonalizes and reads it off for you.

### One edge at a time

Each orthogonalization is a sweep of single SVD steps. Each step takes one edge, makes the core on
one side orthonormal, and pushes the remainder across the edge:

| Step | Orthonormal afterwards | Remainder goes to |
|---|---|---|
| [`down_svd_tucker_core(i)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.down_svd_tucker_core) | Tucker core `i` (down) | TT core `i` |
| [`up_svd_tt_core(i)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.up_svd_tt_core) | TT core `i` (up) | Tucker core `i` |
| [`left_svd_tt_core(i)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.left_svd_tt_core) | TT core `i` (left) | TT core `i + 1` |
| [`right_svd_tt_core(i)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.right_svd_tt_core) | TT core `i` (right) | TT core `i - 1` |

Each returns the new T3 and the singular values of that step. When the T3 is orthogonal relative to
the core being split, these are the singular values of the tensor itself at that edge: for a Tucker
edge, of the mode-`i` matricization; for `left_svd_tt_core(i)`, of the unfolding that separates
modes `0..i` from the rest. A TT core orthogonal relative to itself gives all three of its edges:

```python
y = x.orthogonalize_relative_to_tucker_core(1)
_, ss = y.down_svd_tucker_core(1)
X_1 = np.moveaxis(X, 1, 0).reshape(11, -1)  # mode-1 matricization
print(ss.shape, np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))

y = x.orthogonalize_relative_to_tt_core(1)
_, ss = y.left_svd_tt_core(1)
print(ss.shape, np.allclose(ss, np.linalg.svd(X.reshape(10 * 11, 12), compute_uv=False)[:2]))
_, ss = y.right_svd_tt_core(1)
print(ss.shape, np.allclose(ss, np.linalg.svd(X.reshape(10, 11 * 12), compute_uv=False)[:3]))
_, ss = y.up_svd_tt_core(1)
print(ss.shape, np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))

_, ss = x.down_svd_tucker_core(1)  # x itself is not orthogonal: other numbers
print(np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))
```

```text
(5,) True
(2,) True
(3,) True
(5,) True
False
```

The steps take `max_rank`, `rtol` and `atol`, so one step also truncates that one edge. On a T3
orthogonal relative to that core, the error is exactly the norm of the discarded singular values:

```python
y = x.orthogonalize_relative_to_tucker_core(1)
_, ss = y.down_svd_tucker_core(1)
y3, _ = y.down_svd_tucker_core(1, max_rank=3)
print(y3.tucker_ranks, np.isclose(np.linalg.norm(y3.to_dense() - X), np.linalg.norm(ss[3:])))
```

```text
(3, 3, 2) True
```

To truncate every edge, use [`t3svd`](rounding.md), which runs these steps in one sweep.

### Ranks

Each step factors a matrix by an economy SVD, so the new rank is the smaller dimension of that
matrix: a rank that the core shapes cannot support drops, and nothing else changes. Here TT rank 1
cannot exceed `r0·n0 = 3` and TT rank 2 cannot exceed `n2·r3 = 2`. A left sweep fixes the first, a
right sweep the second, and orthogonalizing around the middle core happens to fix both:

```python
w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 6, 6, 1))
print(w.minimal_ranks)
print(w.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores().ranks)
print(w.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores().ranks)
print(w.orthogonalize_relative_to_tt_core(1).ranks)
```

```text
((3, 5, 2), (1, 3, 2, 1))
((3, 5, 2), (1, 3, 6, 1))
((3, 5, 2), (1, 6, 2, 1))
((3, 5, 2), (1, 3, 2, 1))
```

So an orthogonalized T3 need not have [minimal ranks](rounding.md#round-losslessly). To remove
rank the core shapes cannot support, round with `t3svd()`, or run
[`rank_adjustment_sweep('right_to_left')`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep)
on a left-orthogonal T3 (see [Rounding](rounding.md#minimal-ranks-after-a-cap)):

```python
wl = w.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
print(wl.rank_adjustment_sweep('right_to_left').ranks)
```

```text
((3, 5, 2), (1, 3, 2, 1))
```

Rank that is redundant only numerically, as in `x + x`, is kept by all of these, and shows up as
zero singular values of the remaining core. Removing it needs a tolerance:

```python
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
s = (x + x).squash_tails()
print(s.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores().ranks)
print(s.t3svd()[0].ranks, s.t3svd(rtol=1e-10)[0].ranks)
```

```text
((6, 10, 4), (1, 6, 4, 1))
((6, 10, 4), (1, 6, 4, 1)) ((3, 5, 2), (1, 3, 2, 1))
```

### Skip the sweep in t3svd

`t3svd` starts by squashing the boundary TT ranks to 1 and bringing its input to the
right-orthogonal form. If yours is already right-orthogonal with boundary TT ranks 1,
`assume_orthogonal=True` skips that sweep. Nothing checks the claim. On any other input, a lossless
call keeps the tensor but returns neither the left-orthogonal form nor the tensor's singular values,
and a truncating call is no longer the T3-SVD:

```python
a, _, _ = xr.t3svd(max_tt_ranks=1, assume_orthogonal=True)
b, _, _ = x.t3svd(max_tt_ranks=1)
print(xr.is_right_orthogonal(), xr.tt_ranks, np.allclose(a.to_dense(), b.to_dense()))

c, _, _ = x.t3svd(max_tt_ranks=1, assume_orthogonal=True)  # x is not right-orthogonal
print(x.is_right_orthogonal(), np.allclose(c.to_dense(), b.to_dense()))
c, _, _ = x.t3svd(assume_orthogonal=True)
print(np.allclose(c.to_dense(), X), c.is_left_orthogonal())
```

```text
True (1, 3, 2, 1) False
False False
False False
```

`is_right_orthogonal` alone is not enough: a sum has boundary TT ranks 2, and its right form passes
the check. `t3svd` closes the boundary legs with ones, which contracts a vector into the end core and
spoils its orthogonality, so with `assume_orthogonal=True` it refuses such a leg. Squash the legs
first, then orthogonalize:

```python
s = x + t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b, _, _ = s.t3svd(max_tt_ranks=2)
sr = s.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
print(sr.is_right_orthogonal(), sr.tt_ranks)
try:
    sr.t3svd(max_tt_ranks=2, assume_orthogonal=True)
except ValueError as e:
    print('ValueError:', str(e).split(':')[0])

sr = s.squash_tails().down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
a, _, _ = sr.t3svd(max_tt_ranks=2, assume_orthogonal=True)
print(sr.is_right_orthogonal(), sr.tt_ranks, np.allclose(a.to_dense(), b.to_dense()))
```

```text
True (2, 6, 4, 2)
ValueError: t3svd(assume_orthogonal=True) needs the right end core orthogonal, but the right boundary leg is closed and has size 2
True (1, 6, 4, 1) True
```

## Stacked Tucker tensor trains

Complete program: [orthogonalize_stacked.py](../../examples/howdoi/orthogonalize_stacked.py)

A stacked T3 holds a batch of T3s with the same shape and ranks. Every orthogonalization acts on
each element separately, and the checkers return one answer per element:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))

ys = xs.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
print(ys.stack_shape, ys.is_left_orthogonal(), np.allclose(ys.to_dense(), xs.to_dense()))

ys = xs.orthogonalize_relative_to_tt_core(1)
G = ys.tt_cores[1]  # shape (4, 3, 5, 2): the stack axis leads
print(np.allclose(np.linalg.norm(G.reshape(4, -1), axis=1), xs.norm()))
```

```text
(4,) [ True  True  True  True] True
True
```

A single step with a tolerance raises on a stack, as `t3svd` does, because the elements could need
different ranks; `max_rank` works:

```python
try:
    xs.down_svd_tucker_core(1, rtol=0.1)
except ValueError:
    print('rtol on a stack raises ValueError')
print(xs.down_svd_tucker_core(1, max_rank=3)[0].tucker_ranks)
```

```text
rtol on a stack raises ValueError
(3, 3, 2)
```

## Uniform Tucker tensor trains

Complete program: [orthogonalize_uniform.py](../../examples/howdoi/orthogonalize_uniform.py)

A uniform T3 has the four sweeps and the two checkers, spelled as in the ragged layer, so the
left- and right-orthogonal forms are built the same way. The last (or first) TT core is a slice of
the TT supercore, and its padding is zero:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)

ul = ux.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
ur = ux.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
print(ul.is_left_orthogonal(), ur.is_right_orthogonal(), np.allclose(ul.to_dense(), X))
print(np.isclose(np.linalg.norm(ul.tt_supercore[-1]), np.linalg.norm(X)),
      np.isclose(np.linalg.norm(ur.tt_supercore[0]), np.linalg.norm(X)))

print(ux.t3svd()[0].is_left_orthogonal())
```

```text
True True True
True True
True
```

When a rank drops, the mask shrinks, but the padded sizes `n` and `r` stay:

```python
w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 6, 6, 1))
uw = t3t.UniformTuckerTensorTrain.from_t3(w)
uwl = uw.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
print(uwl)
print(uw.tt_ranks, uwl.tt_ranks, np.allclose(uwl.to_dense(), w.to_dense()))
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=6)
[1 6 6 1] [1 3 6 1] True
```

The uniform sweeps use SVDs rather than QR so that the real slots stay a prefix of each mask; see
[SVD-prefix orthogonalization](../contributor/uniform_svd_prefix_orthogonalization.md).

There is no uniform `orthogonalize_relative_to_*` and no single SVD step.
[`ut3_orthogonal_representations`](#t3toolbox.uniform_frame_variations_format.ut3_orthogonal_representations)
gives the non-orthogonal core of every relative form instead, as rows of its centers' supercores
([explained below](#every-relative-form-at-once)). An SVD of one of them gives the singular values at
that edge, followed by zeros where the rank is below the padded size:

```python
up = t3t.ut3_orthogonal_representations(ux)
print(np.isclose(np.linalg.norm(up.tt_centers[1]), np.linalg.norm(X)),
      np.isclose(np.linalg.norm(up.tucker_centers[1]), np.linalg.norm(X)))
X_1 = np.moveaxis(X, 1, 0).reshape(11, -1)
ss = np.linalg.svd(up.tucker_centers[1], compute_uv=False)
print(np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))
```

```text
True True
True
```

## Frames

Complete program: [orthogonalize_frames.py](../../examples/howdoi/orthogonalize_frames.py)

A frame ([`T3Frame`](#t3toolbox.frame_variations_format.T3Frame)) stores four sets of orthonormal
cores: the down Tucker cores, and the up, left and right TT cores. With the point's centers it is a
base point ([`T3BasePoint`](#t3toolbox.frame_variations_format.T3BasePoint)), which holds the
left- and right-orthogonal forms of the point side by side; the left one is
[`p.to_t3()`](#t3toolbox.frame_variations_format.T3BasePoint.to_t3).
[`t3_orthogonal_representations`](#t3toolbox.frame_variations_format.t3_orthogonal_representations)
builds it, as [`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point) does:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

p = t3t.t3_orthogonal_representations(x)
frame = p.frame
print(frame.is_orthogonal())
xl = p.to_t3()  # the left cores, then the last TT center
xr = t3t.TuckerTensorTrain(frame.down_tucker_cores, (p.tt_centers[0],) + frame.right_tt_cores[1:])
print(xl.is_left_orthogonal(), xr.is_right_orthogonal())
print(np.allclose(xl.to_dense(), X), np.allclose(xr.to_dense(), X))
```

```text
True
True True
True True
```

The `COREWISE` frame, which holds the cores of `x` unchanged, is not orthogonal;
`MANIFOLD.base_point(x)` gives an orthogonal one at the same point:

```python
cf = t3t.COREWISE.frame(x)
op = t3t.MANIFOLD.base_point(x)
print(cf.is_orthogonal(), op.frame.is_orthogonal(), np.allclose(op.to_t3().to_dense(), X))
```

```text
False True True
```

The uniform frame is [`UT3Frame`](#t3toolbox.uniform_frame_variations_format.UT3Frame), with the
same `is_orthogonal`, and the uniform base point is
[`UT3BasePoint`](#t3toolbox.uniform_frame_variations_format.UT3BasePoint):

```python
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
up = t3t.MANIFOLD.base_point(ux)
print(t3t.UNIFORM_COREWISE.frame(ux).is_orthogonal(), up.frame.is_orthogonal(), np.allclose(up.to_ut3().to_dense(), X))
```

```text
False True True
```

### Every relative form at once

[`t3_orthogonal_representations`](#t3toolbox.frame_variations_format.t3_orthogonal_representations)
returns the frame and the point's **centers**. Center `k` is the non-orthogonal core of the form
orthogonal relative to that core: `tt_centers[k]` goes with TT core `k`, and `tucker_centers[k]`
with Tucker core `k`. Placed between the frame's cores, each rebuilds `x`, and each holds its norm.
One sweep thus gives all `2d` relative forms:

```python
p = t3t.t3_orthogonal_representations(x)
frame = p.frame
D, U, L, R = frame.down_tucker_cores, frame.up_tt_cores, frame.left_tt_cores, frame.right_tt_cores
k = 1
around_tt = t3t.TuckerTensorTrain(D, L[:k] + (p.tt_centers[k],) + R[k + 1:])
around_tucker = t3t.TuckerTensorTrain(D[:k] + (p.tucker_centers[k],) + D[k + 1:],
                                      L[:k] + (U[k],) + R[k + 1:])
print(np.allclose(around_tt.to_dense(), X), np.allclose(around_tucker.to_dense(), X))
print([bool(np.isclose(np.linalg.norm(H), np.linalg.norm(X))) for H in p.tt_centers],
      [bool(np.isclose(np.linalg.norm(V), np.linalg.norm(X))) for V in p.tucker_centers])
```

```text
True True
[True, True, True] [True, True, True]
```

Paired with the frame as a tangent vector, these centers are not `x` but `2d` copies of it. What
frames are for, and the rest of their API: [Tangent vectors](tangent_vectors.md#frames-and-tangent-spaces).

## Backend

Every method above delegates to a plain function on raw arrays.

### Ragged cores

Complete program: [orthogonalize_backend_t3.py](../../examples/howdoi/orthogonalize_backend_t3.py)

The raw data of a T3 is `(tucker_cores, tt_cores)`, and the functions are in
[`t3toolbox.backend.algebra.t3_orthogonalization`](#t3toolbox.backend.algebra.t3_orthogonalization). Unlike the
frontend, the backend has one call for each whole form,
[`t3_left_orthogonalize`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_left_orthogonalize) and
[`t3_right_orthogonalize`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_right_orthogonalize). The
checker [`t3_orthogonality_residual`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual)
returns the largest deviation from orthonormality, one number per stack element:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_orthogonalization as t3_orth
from t3toolbox.backend.algebra import tt_orthogonalization as tt_orth
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
X = t3_to_dense(x)

xl = t3_orth.t3_left_orthogonalize(x)
xr = t3_orth.t3_right_orthogonalize(x)
print(t3_orth.t3_orthogonality_residual(x, 'left') < 1e-12)
print(t3_orth.t3_orthogonality_residual(xl, 'left') < 1e-12, t3_orth.t3_orthogonality_residual(xr, 'right') < 1e-12)
print(np.allclose(t3_to_dense(xl), X), np.isclose(np.linalg.norm(xl[1][-1]), np.linalg.norm(X)))
```

```text
False
True True
True True
```

The separate sweeps, the relative forms and the single steps take and return the same data. The
TT sweeps in [`tt_orthogonalization`](#t3toolbox.backend.algebra.tt_orthogonalization) take only the TT
cores:

```python
tucker_cores, tt_cores = t3_orth.t3_down_orthogonalize_tucker_cores(x)
xl2 = (tucker_cores, tt_orth.tt_left_orthogonalize(tt_cores))
print(np.allclose(t3_to_dense(xl2), X), t3_orth.t3_orthogonality_residual(xl2, 'left') < 1e-12)
print(np.allclose(t3_to_dense(t3_orth.t3_up_orthogonalize_tt_cores(x)), X))

y = t3_orth.t3_orthogonalize_relative_to_tt_core(x, 1)
print(np.isclose(np.linalg.norm(y[1][1]), np.linalg.norm(X)))

y = t3_orth.t3_orthogonalize_relative_to_tucker_core(x, 1)
y2, ss = t3_orth.t3_down_svd_tucker_core(y, 1)
X_1 = np.moveaxis(X, 1, 0).reshape(11, -1)
print(np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]), np.allclose(t3_to_dense(y2), X))
```

```text
True True
True
True
True True
```

The frame is a tuple `(down, up, left, right)` of core tuples, and the variations
`(tucker_variations, tt_variations)` hold the non-orthogonal core of every relative form
([Every relative form at once](#every-relative-form-at-once)):

```python
from t3toolbox.backend.algebra import fv_conversions, fv_operations

frame, (tucker_vars, tt_vars) = fv_conversions.t3_orthogonal_representations(x)
down, up, left, right = frame
print(fv_operations.fv_frame_orthogonality_residual(frame) < 1e-12)
point = fv_operations.fv_point_cores(frame, (tucker_vars, tt_vars))   # down, left[:-1] and the last tt_vars core
print(np.allclose(t3_to_dense(point), X), t3_orth.t3_orthogonality_residual(point, 'left') < 1e-12)
print(np.allclose(t3_to_dense((down, left[:1] + (tt_vars[1],) + right[2:])), X),
      np.isclose(np.linalg.norm(tt_vars[1]), np.linalg.norm(X)))
```

```text
True
True True
True True
```

### Uniform supercores

Complete program: [orthogonalize_backend_uniform.py](../../examples/howdoi/orthogonalize_backend_uniform.py)

The raw data of a uniform T3 is
`(tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask))`,
and a rank is the number of `True` entries in its mask row. The functions in
[`t3toolbox.backend.algebra.ut3_orthogonalization`](#t3toolbox.backend.algebra.ut3_orthogonalization) return new
data with the masks recomputed:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ut3_orthogonalization as ut3_orth
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense

np.random.seed(0)
w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 6, 6, 1))
x = t3_to_ut3(w.data)
X = ut3_to_dense(x)

xl = ut3_orth.ut3_left_orthogonalize_tt_cores(ut3_orth.ut3_down_orthogonalize_tucker_cores(x))
xr = ut3_orth.ut3_right_orthogonalize_tt_cores(ut3_orth.ut3_down_orthogonalize_tucker_cores(x))
print(ut3_orth.ut3_orthogonality_residual(xl, 'left') < 1e-12, ut3_orth.ut3_orthogonality_residual(xr, 'right') < 1e-12)
print(x[3][1].sum(axis=-1), xl[3][1].sum(axis=-1), xr[3][1].sum(axis=-1))
print(np.allclose(ut3_to_dense(xl), X), np.isclose(np.linalg.norm(xl[1][-1]), np.linalg.norm(X)))
print(np.allclose(ut3_to_dense(ut3_orth.ut3_up_orthogonalize_tt_cores(x)), X))
```

```text
True True
[1 6 6 1] [1 3 6 1] [1 6 2 1]
True True
True
```

[`down_orthogonalize_tucker_supercores`](#t3toolbox.backend.algebra.ut3_orthogonalization.down_orthogonalize_tucker_supercores)
and [`up_orthogonalize_tt_supercores`](#t3toolbox.backend.algebra.ut3_orthogonalization.up_orthogonalize_tt_supercores)
are the bare SVD steps under these: they take and return the two supercores only, and leave the
masks to the caller.

The uniform frame and the variations come from
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations).
The variations are `(tucker_variations, tt_variations, shape, masks)`, with the core index `k` leading each
supercore, so `[1][k]` is the non-orthogonal core of the form orthogonal relative to TT core `k`:

```python
from t3toolbox.backend.algebra import ufv_conversions, ufv_operations

frame, var = ufv_conversions.ut3_orthogonal_representations(x)
print(ufv_operations.ufv_frame_orthogonality_residual(frame) < 1e-12)
print([bool(np.isclose(np.linalg.norm(H), np.linalg.norm(X))) for H in var[1]],
      [bool(np.isclose(np.linalg.norm(V), np.linalg.norm(X))) for V in var[0]])
```

```text
True
[True, True, True] [True, True, True]
```

## See also

- [How do I round a Tucker tensor train with t3svd?](rounding.md): `t3svd`, which orthogonalizes and truncates, and minimal ranks.
- [How do I work with tangent vectors?](tangent_vectors.md): frames and what they are for.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md#check-the-properties-operations-rely-on): the orthogonality checkers among
  the other checks, and their tolerances in float32.
- [How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?](tensor_trains.md#backend-plain-tensor-trains): orthogonalizing a plain tensor train.
- [The frame-variations representation](../frame_variations.md): the four rank stores of a frame.
- [SVD-prefix orthogonalization](../contributor/uniform_svd_prefix_orthogonalization.md): why the
  uniform sweeps use SVDs.
- [Glossary](../glossary.md): orthogonal core, left-orthogonal form.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`down_orthogonalize_tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.down_orthogonalize_tucker_cores),
[`up_orthogonalize_tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.up_orthogonalize_tt_cores),
[`left_orthogonalize_tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.left_orthogonalize_tt_cores),
[`right_orthogonalize_tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.right_orthogonalize_tt_cores),
[`orthogonalize_relative_to_tt_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.orthogonalize_relative_to_tt_core),
[`orthogonalize_relative_to_tucker_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.orthogonalize_relative_to_tucker_core),
[`down_svd_tucker_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.down_svd_tucker_core),
[`up_svd_tt_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.up_svd_tt_core),
[`left_svd_tt_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.left_svd_tt_core),
[`right_svd_tt_core`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.right_svd_tt_core),
[`is_left_orthogonal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_left_orthogonal),
[`is_right_orthogonal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_right_orthogonal),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`rank_adjustment_sweep`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.rank_adjustment_sweep),
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails),
[`minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks),
[`norm`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.norm),
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data)

[`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain):
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3),
[`down_orthogonalize_tucker_cores`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.down_orthogonalize_tucker_cores),
[`up_orthogonalize_tt_cores`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.up_orthogonalize_tt_cores),
[`left_orthogonalize_tt_cores`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.left_orthogonalize_tt_cores),
[`right_orthogonalize_tt_cores`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.right_orthogonalize_tt_cores),
[`is_left_orthogonal`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.is_left_orthogonal),
[`is_right_orthogonal`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.is_right_orthogonal),
[`t3svd`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.t3svd),
[`tt_supercore`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tt_supercore),
[`tt_ranks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tt_ranks)

Frames. [`T3Frame`](#t3toolbox.frame_variations_format.T3Frame):
[`is_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.is_orthogonal),
[`down_tucker_cores`](#t3toolbox.frame_variations_format.T3Frame.down_tucker_cores),
[`left_tt_cores`](#t3toolbox.frame_variations_format.T3Frame.left_tt_cores),
[`up_tt_cores`](#t3toolbox.frame_variations_format.T3Frame.up_tt_cores),
[`right_tt_cores`](#t3toolbox.frame_variations_format.T3Frame.right_tt_cores).
[`t3_orthogonal_representations`](#t3toolbox.frame_variations_format.t3_orthogonal_representations);
[`T3BasePoint`](#t3toolbox.frame_variations_format.T3BasePoint):
[`to_t3`](#t3toolbox.frame_variations_format.T3BasePoint.to_t3),
[`tt_centers`](#t3toolbox.frame_variations_format.T3BasePoint.tt_centers).
[`ut3_orthogonal_representations`](#t3toolbox.uniform_frame_variations_format.ut3_orthogonal_representations);
[`UT3BasePoint`](#t3toolbox.uniform_frame_variations_format.UT3BasePoint):
[`to_ut3`](#t3toolbox.uniform_frame_variations_format.UT3BasePoint.to_ut3),
[`tucker_centers`](#t3toolbox.uniform_frame_variations_format.UT3BasePoint.tucker_centers),
[`tt_centers`](#t3toolbox.uniform_frame_variations_format.UT3BasePoint.tt_centers).
[`UT3Frame`](#t3toolbox.uniform_frame_variations_format.UT3Frame):
[`is_orthogonal`](#t3toolbox.uniform_frame_variations_format.UT3Frame.is_orthogonal).
[`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`COREWISE`](#t3toolbox.manifold.COREWISE),
[`UNIFORM_COREWISE`](#t3toolbox.uniform_manifold.UNIFORM_COREWISE)

Backend, ragged T3s. [`t3_orthogonalization`](#t3toolbox.backend.algebra.t3_orthogonalization):
[`t3_left_orthogonalize`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_left_orthogonalize),
[`t3_right_orthogonalize`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_right_orthogonalize),
[`t3_down_orthogonalize_tucker_cores`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_down_orthogonalize_tucker_cores),
[`t3_up_orthogonalize_tt_cores`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_up_orthogonalize_tt_cores),
[`t3_orthogonalize_relative_to_tt_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonalize_relative_to_tt_core),
[`t3_orthogonalize_relative_to_tucker_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonalize_relative_to_tucker_core),
[`t3_down_svd_tucker_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_down_svd_tucker_core),
[`t3_up_svd_tt_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_up_svd_tt_core),
[`t3_left_svd_tt_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_left_svd_tt_core),
[`t3_right_svd_tt_core`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_right_svd_tt_core),
[`t3_orthogonality_residual`](#t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual).
[`tt_orthogonalization`](#t3toolbox.backend.algebra.tt_orthogonalization):
[`tt_left_orthogonalize`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_left_orthogonalize),
[`tt_right_orthogonalize`](#t3toolbox.backend.algebra.tt_orthogonalization.tt_right_orthogonalize).
[`t3_conversions`](#t3toolbox.backend.algebra.t3_conversions):
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense).
[`fv_conversions`](#t3toolbox.backend.algebra.fv_conversions):
[`t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations).
[`fv_operations`](#t3toolbox.backend.algebra.fv_operations):
[`fv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual)

Backend, uniform T3s. [`ut3_orthogonalization`](#t3toolbox.backend.algebra.ut3_orthogonalization):
[`ut3_down_orthogonalize_tucker_cores`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores),
[`ut3_up_orthogonalize_tt_cores`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_up_orthogonalize_tt_cores),
[`ut3_left_orthogonalize_tt_cores`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_left_orthogonalize_tt_cores),
[`ut3_right_orthogonalize_tt_cores`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_right_orthogonalize_tt_cores),
[`ut3_orthogonality_residual`](#t3toolbox.backend.algebra.ut3_orthogonalization.ut3_orthogonality_residual),
[`down_orthogonalize_tucker_supercores`](#t3toolbox.backend.algebra.ut3_orthogonalization.down_orthogonalize_tucker_supercores),
[`up_orthogonalize_tt_supercores`](#t3toolbox.backend.algebra.ut3_orthogonalization.up_orthogonalize_tt_supercores).
[`ut3_conversions`](#t3toolbox.backend.algebra.ut3_conversions):
[`t3_to_ut3`](#t3toolbox.backend.algebra.ut3_conversions.t3_to_ut3),
[`ut3_to_dense`](#t3toolbox.backend.algebra.ut3_conversions.ut3_to_dense).
[`ufv_conversions`](#t3toolbox.backend.algebra.ufv_conversions):
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations).
[`ufv_operations`](#t3toolbox.backend.algebra.ufv_operations):
[`ufv_frame_orthogonality_residual`](#t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual)
