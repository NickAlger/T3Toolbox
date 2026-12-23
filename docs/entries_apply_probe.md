# Entries, applies, and probes — the three sampling operations

> **If you are choosing how to "sample" or "measure" a Tucker tensor train — for fitting, sketching,
> evaluation, or a Riemannian Jacobian — read this first.** `entries`, `apply`, and `probe` are three
> closely related operations that are easy to confuse (they share most of their machinery and their
> stacking conventions). This doc explains exactly how they differ, how they relate, what they cost,
> and how each lifts to the manifold (tangent) setting with a transpose. The terse version is in the
> [user guide](user_guide.rst); the stacking details live in [`batching_and_stacking.md`](batching_and_stacking.md).

Math reference: **Section 6.2 (Algorithms 5–8)** of Alger, Christierson, Chen & Ghattas (2026),
*"Tucker Tensor Train Taylor Series"* (arXiv:2603.21141) — probing and its Riemannian Jacobian — and
**Appendix A.3** for the tangent/manifold picture.

---

## TL;DR

All three operations evaluate the **dense tensor** a Tucker tensor train represents — *without ever
forming it* — by contracting it against probe vectors, one per mode. They differ in **how many modes
are left free** and **what kind of probe vectors** are used:

|                                   | **all modes contracted → scalar** | **one mode left free → vector(s)** |
|-----------------------------------|-----------------------------------|------------------------------------|
| **general probe vectors `wᵢ`**    | **`apply`**                       | **`probe`**                        |
| **one-hot probe vectors `e_{iᵢ}`**| **`entries`** (point evaluation)  | *(fiber extraction; = `probe` with one-hot — not a named API)* |

- **`entries`** — read off `X[i₀,…,i_{d-1}]` at given multi-indices. A scalar per index.
- **`apply`** — the full multilinear form `X(w₀,…,w_{d-1}) = Σ X[i] · w₀[i₀]···w_{d-1}[i_{d-1}]`. A
  scalar per probe.
- **`probe`** — contract *all but one* index, for each index in turn, leaving `d` free modes. Returns
  `d` vectors, the `i`-th being `X(w₀,…,wᵢ₋₁,·,wᵢ₊₁,…,w_{d-1}) ∈ ℝ^{Nᵢ}`.

> **Probing is the original exemplar.** This code was first written *for* Riemannian fitting against
> **probes** (Section 6 of the paper) — that is the problem `T3Tangent.probe` / `probe_transpose` were
> built around. `apply` and `entries` were added later as the cheaper all-modes special cases, as part
> of making the library **general-purpose**: they are equally first-class, and (as verified below) just
> as Riemannian-ready. Pick the operation your problem actually calls for — none is privileged.

---

## Notation

Shapes use the library's standard symbols (see [`batching_and_stacking.md`](batching_and_stacking.md)):

- `d` — the tensor order (number of modes).
- `Nᵢ` — ambient mode dimensions; `nᵢ` — Tucker ranks; `rᵢ` — TT bond ranks.
- `W` — the **probe stack** (a batch of probe-vector sets, or of multi-indices). Lives on the
  probe vectors `ww` / the `index` array **only**, never on the cores.
- `C` — the **frame/core stack** (`= stack_shape`; a batch of whole T3s). Lives on every core.
- `K` — the **tangent stack** (a batch of tangent directions at one frame; tangent operations only).
- Output stacking is always **frame-inner**: `W + K + C` (probe stack outer, frame stack inner).

---

## 1. The three operations, precisely

Let `X` be the dense order-`d` tensor represented by a `TuckerTensorTrain`.

### `entries(index) → scalar`
```
index : d int arrays, each of shape W        # numpy's multi-index; index[m] = the indices into mode m
result: X[index[0], …, index[d-1]]       # shape W + C
```
The all-modes special case of `probe` with one-hot vectors, but computed by **slicing** Tucker-core
fibers `Bᵢ[…, idxᵢ]` (no contraction over `Nᵢ`, no `Nᵢ` cost factor), then the same left-to-right TT
sweep as `apply`. Frontend: `TuckerTensorTrain.entries`. Dense check: `result == X.to_dense()[index]`.

#### The ways of asking for entries

The index is numpy's multi-index: a tuple (or a list) of `d` integer arrays of one shape `W`, `index[m]` the
coordinates in mode `m`, and the result has shape `W` (`W + C` for a stack `C` of tensors). One entry is `d`
integers; many are `d` arrays written out, entry `w` at `(idx[0][w], …, idx[d-1][w])`; a sample stack of several
axes, such as a grid from `np.meshgrid(..., indexing='ij')`, gives a result of its shape. The members are **not
broadcast** against each other (numpy's own indexing would broadcast them; here members of two shapes are an error,
so that a slip in the shapes cannot silently become a grid): the open grid `np.ix_` makes is broadcast first, by
`np.broadcast_arrays`. numpy's own makers give the form directly: `np.unravel_index` for flat positions, `np.nonzero`
for the entries a mask selects, a tuple of random integer arrays for `n` random entries (the samples of a fit). The
container may be a list; but compare against the tuple, not the list: from numpy 1.23 `X[list]` is a fancy index
along axis 0, and earlier versions read a list of arrays as a multi-index, with a `FutureWarning`. One array of shape `(d,) + W`, the form 2026.5.0 took, is refused: `tuple(index)` gives its rows. On
a stack `C` of tensors the result is `W + C` (the stack inner), while `x.to_dense()` puts `C` first.

```python
>>> import numpy as np
>>> import t3toolbox as t3t
>>> np.random.seed(0)
>>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> X = x.to_dense()                                        # dense ground truth, for checking only
>>> print(bool(np.isclose(x.entries((3, 1, 2)), X[3, 1, 2])))      # one entry: d integers
True
>>> idx = (np.array([3, 0, 2, 3]), np.array([1, 4, 4, 0]), np.array([2, 5, 0, 1]))   # 4 entries: W = (4,)
>>> print(x.entries(idx).shape, bool(np.allclose(x.entries(idx), X[idx])))
(4,) True
>>> loop = [X[idx[0][w], idx[1][w], idx[2][w]] for w in range(4)]     # entry w at (idx[0][w], idx[1][w], idx[2][w])
>>> print(bool(np.allclose(x.entries(idx), loop)))
True
>>> rows, cols = np.meshgrid([0, 2], [1, 3, 4], indexing='ij')         # a 2 x 3 grid in modes 0 and 1, W = (2, 3)
>>> grid = (rows, cols, np.full((2, 3), 5))
>>> print(x.entries(grid).shape, bool(np.allclose(x.entries(grid), X[grid])))
(2, 3) True
>>> open_grid = np.ix_([0, 2], [1, 3, 4], [5])                         # the same points as an open grid, W = (2, 3, 1)
>>> x.entries(open_grid)                                               # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
ValueError: TuckerTensorTrain.entries: index[1] and index[0] disagree on W. ...
>>> full = np.broadcast_arrays(*open_grid)                             # a list (numpy 1), a tuple (numpy 2): both taken
>>> print(x.entries(full).shape, bool(np.allclose(x.entries(full), X[open_grid])))
(2, 3, 1) True
>>> flat = np.array([7, 30, 119])                                      # positions in X.ravel()
>>> idx = np.unravel_index(flat, x.shape)
>>> print(bool(np.allclose(x.entries(idx), X.ravel()[flat])))
True
>>> rng = np.random.default_rng(0)
>>> idx = tuple(rng.integers(0, N, size=100) for N in x.shape)          # 100 random entries, for a fit
>>> print(x.entries(idx).shape)
(100,)
>>> idx = np.nonzero(X > 1.0)                                           # every entry above 1
>>> print(bool(np.allclose(x.entries(idx), X[idx])))
True
>>> old = np.array([[3, 0], [1, 4], [2, 5]])                            # one array (d,) + W, the form of 2026.5.0
>>> x.entries(old)                                                      # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: TuckerTensorTrain.entries: index must be a tuple or a list (one member per mode); ... pass tuple(index).
>>> print(bool(np.allclose(x.entries(tuple(old)), X[tuple(old)])))
True
>>> xs = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))   # a stack C = (2,)
>>> idx = (np.array([3, 0, 2]), np.array([1, 4, 4]), np.array([2, 5, 0]))                 # W = (3,)
>>> print(xs.entries(idx).shape)                                                          # W + C
(3, 2)
>>> Xs = xs.to_dense()                                                  # C + shape: its leading axis is the stack
>>> print(bool(np.allclose(xs.entries(idx), np.moveaxis(Xs[(slice(None),) + idx], 0, -1))))
True


```

The same index goes to `T3Tangent.entries` and to the transposes (`entries_corewise_transpose`,
`entries_ambient_transpose`, `T3Frame.entries_transpose`), and it is the `sample` of an entries fit
(`examples/fit_hilbert_from_entries_lbfgs.py` draws its training and validation samples as tuples).
The entries batch checks its index when it is made, before there is a tensor. It reads the form, not the values: a
coordinate outside its mode is not caught there.

##### On the uniform layer

A `UniformTuckerTensorTrain` and a `UT3Tangent` take the index packed: one integer array of shape `(d,) + W`, row `m`
the coordinates in mode `m`, the array `np.stack(index)` makes of numpy's multi-index. `pack_index` of
`t3toolbox.backend.sampling.packing` makes the same array after checking the members (an integer dtype that is not bool, one
shape `W`). The result is the ragged method's at `tuple(index)`: shape `W` (`W + C` on a stack), equal to
`x.to_dense()[tuple(index)]`. A tuple or a list is refused there with a `TypeError` naming `pack_index` (the
multi-index is the ragged layer's form; a per-mode argument of the uniform layer is one array); a bool array is refused
by the sampling engine with a `ValueError` (its dtype). numpy's open grid (`np.ix_`) is broadcast first, then packed,
as on the ragged layer. An index has no edge, so
nothing is padded and it is a bare array, not a `PackedVectors`; a negative coordinate counts from its mode's own size,
not from the padded `N`. A list of `d` integers is refused like a tuple (the ragged layer takes it; here it is the
commonest slip); `np.array((True, 0, 1))` is numpy's own conversion to `int64`, made before the library sees it, so its
bool is read as 1. In a fit, the batch packs its index once: `EntriesBatch(index, y).pack()`.
`unpack_index` is the way back, the tuple of the rows.

```python
>>> import numpy as np
>>> import t3toolbox as t3t
>>> from t3toolbox.backend.sampling.packing import pack_index
>>> np.random.seed(0)
>>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> ux = t3t.UniformTuckerTensorTrain.from_t3(x)
>>> X = x.to_dense()                                        # dense ground truth, for checking only
>>> print(bool(np.isclose(ux.entries(np.array([3, 1, 2])), X[3, 1, 2])))     # one entry: one array of d integers
True
>>> idx = (np.array([3, 0, 2, 3]), np.array([1, 4, 4, 0]), np.array([2, 5, 0, 1]))   # numpy's multi-index, W = (4,)
>>> packed = pack_index(idx)                                           # one array, (d,) + W
>>> print(packed.shape, bool(np.allclose(ux.entries(packed), X[idx])))
(3, 4) True
>>> print(bool(np.array_equal(np.stack(idx), packed)))                 # what np.stack gives, the members checked
True
>>> print(bool(np.allclose(ux.entries(packed), x.entries(tuple(packed)))))   # the ragged method at tuple(index)
True
>>> rows, cols = np.meshgrid([0, 2], [1, 3, 4], indexing='ij')         # a 2 x 3 grid in modes 0 and 1, W = (2, 3)
>>> grid = np.stack([rows, cols, np.full((2, 3), 5)])                  # (d,) + W = (3, 2, 3)
>>> print(ux.entries(grid).shape, bool(np.allclose(ux.entries(grid), X[tuple(grid)])))
(2, 3) True
>>> flat = np.array([7, 30, 119])                                       # positions in X.ravel()
>>> print(bool(np.allclose(ux.entries(np.stack(np.unravel_index(flat, x.shape))), X.ravel()[flat])))
True
>>> above = pack_index(np.nonzero(X > 1.0))                            # numpy's makers give the ragged form: pack it
>>> print(bool(np.allclose(ux.entries(above), X[X > 1.0])))
True
>>> open_grid = np.ix_([0, 2], [1, 3, 4], [5])                         # an open grid: broadcast, then packed
>>> full = np.stack(np.broadcast_arrays(*open_grid))                   # (d,) + W = (3, 2, 3, 1)
>>> print(ux.entries(full).shape, bool(np.allclose(ux.entries(full), X[open_grid])))
(2, 3, 1) True
>>> print(bool(np.isclose(ux.entries(np.array([-1, 0, 0])), X[3, 0, 0])))     # -1 counts from N_0 = 4, not the padded N
True
>>> ux.entries(idx)                                                    # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: UniformTuckerTensorTrain.entries: index must be one array whose first axis is the modes ...; got a tuple of 3 ...
>>> ux.entries([3, 1, 2])                                               # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: UniformTuckerTensorTrain.entries: index must be one array whose first axis is the modes ...; got a list of 3 ...
>>> print(np.array((True, 0, 1)).dtype,                                # numpy's int64
...       bool(np.isclose(ux.entries(np.array((True, 0, 1))), X[1, 0, 1])))
int64 True
>>> ux.entries(packed.astype(bool))                                    # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
ValueError: UniformTuckerTensorTrain.entries: index must have an int dtype; got bool ...
>>> xs = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))   # a stack C = (2,)
>>> zs = t3t.UniformTuckerTensorTrain.from_t3(xs).entries(packed)
>>> print(zs.shape, bool(np.allclose(zs, np.moveaxis(xs.to_dense()[(slice(None),) + idx], 0, -1))))     # W + C
(4, 2) True
>>> v = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(ux).frame)    # a uniform tangent takes the same index
>>> print(bool(np.allclose(v.entries(packed), v.to_dense()[idx])))
True
>>> batch = t3t.EntriesBatch(idx, X[idx]).pack()   # a fit: the batch packs its index once
>>> print(type(batch.sample).__name__, batch.sample.shape)
ndarray (3, 4)

```

### `apply(ww) → scalar`
```
ww    : list of d arrays, ww[m].shape = W + (Nm,)
result: Σ_{i₀…i_{d-1}} X[i] · ww[0][i₀] ··· ww[d-1][i_{d-1}]   # shape W + C  (a scalar, unstacked)
      = X(w₀, …, w_{d-1})    (the multilinear form)
```
The all-modes special case of `probe` (probing leaves one index free; `apply` contracts them all). A
single left-to-right sweep — no right/central sweep, no per-mode assembly. Frontend:
`TuckerTensorTrain.apply`. Dense check: `result == einsum('i...z,i,...,z->', X, *ww)`.

### `probe(ww) → d vectors`
```
ww    : list of d arrays, ww[m].shape = W + (Nm,)
result: list of d arrays, result[m].shape = W + C + (Nm,)
        result[m] = X(w₀, …, w_{m-1}, ·, w_{m+1}, …, w_{d-1})   # contract all but mode m
```
The general operation: `d` separate contractions, each leaving one mode free. Needs left + right +
central sweeps plus a per-mode assembly back to the ambient index (`zᵢ = Bᵢ ηᵢ`). Frontend:
`TuckerTensorTrain.probe`. (Algorithm 5; backend `probing.t3_probe`.)

The vectors `ww` of `apply` and `probe` are one array per mode, `W + (Nᵢ,)`, with the jet axes first when the
call has a jet shape (`F_in_i + W + (Nᵢ,)`). On the
uniform layer they are packed into one array
([How do I convert between ragged and uniform representations?](howdoi/ragged_uniform.md#sample-vectors-and-indices)).

---

## 2. How they relate (the containment hierarchy)

```
            probe  ⊃  apply  ⊃  entries
         (one mode free) (all contracted)  (all contracted, one-hot)
```

Three exact identities make the picture precise:

- **`apply` is `probe` with the last free index also contracted.** For *any* mode `m`,
  `apply(ww) == ⟨probe(ww)[m], w_m⟩`. (Contracting any one probe's free index against its own test
  vector collapses it to the scalar.)
- **`entries` is `apply` with one-hot probe vectors.** `entries(i) == apply(e_{i₀}, …, e_{i_{d-1}})`.
  (`entries` realizes this by fiber slicing rather than an actual contraction, which is why it is
  cheaper.)
- **Fiber extraction is `probe` with one-hot probe vectors** (`probe(e_i)[m]` is the mode-`m` fiber of
  `X` through `i`). This is the empty cell in the TL;DR table — useful, but not given its own API.

So if you understand `probe`, the other two are restrictions of it; if you only need a scalar, reach
for `apply` (or `entries` for point evaluation) and skip probing's extra sweeps.

---

## 3. Cost

Per sample (one probe / index, ignoring stacks), with `N ~ max Nᵢ`, `n ~ max nᵢ`, `r ~ max rᵢ`:

| op        | cost (per sample)            | why                                                            |
|-----------|------------------------------|---------------------------------------------------------------|
| `entries` | cheapest: `O(d·n·r²)`        | fiber **slice** (no `Nᵢ` factor) + one L→R TT sweep            |
| `apply`   | `O(d·N·n + d·n·r²)`          | contract each `wᵢ` through `Bᵢ` (`N·n`) + one L→R TT sweep      |
| `probe`   | `O(d·N·n + d·n·r²)` + assembly | left **and** right **and** central sweeps + `d` assemblies `Bᵢηᵢ` (output `Σ Nᵢ`) |

Rule of thumb: **`entries` < `apply` ≪ `probe`**. `entries` and `apply` return one scalar; `probe`
returns `d` vectors and does ~3× the sweeping plus the ambient assembly. Use the least general
operation that gives you what you need.

---

## 4. The Riemannian / tangent versions (and their transposes)

Each operation has a **tangent** form on `T3Tangent` — the directional derivative of the operation as
the T3 moves along a tangent vector at a base point — and a **transpose** (adjoint). These are what a
manifold least-squares fit needs: the forward applies the Jacobian `J`, the transpose applies `Jᵀ`.

Each op has a forward (`TuckerTensorTrain` Euclidean, `T3Tangent` the bare Jacobian `𝒥`) and
**three** transpose flavors — **tangent / corewise / ambient**. Full taxonomy, costs, and the decision
guide live in **[`docs/transposes.md`](transposes.md)**; the quick map:

| op | forward | tangent `𝒥ᵀ` (`T3Frame` → `T3Cotangent`) | corewise (`TuckerTensorTrain` → `T3CorewiseCotangent`) | ambient (`TuckerTensorTrain` → CP factors) |
|---|---|---|---|---|
| entries | `entries(index)` | `frame.entries_transpose(index, c, …)` | `entries_corewise_transpose(index, c, …)` | `entries_ambient_transpose(c, index, shape, …)` |
| apply   | `apply(ww)`      | `frame.apply_transpose(ww, c, …)`      | `apply_corewise_transpose(ww, c, …)`      | `apply_ambient_transpose(c, ww, …)`            |
| probe   | `probe(ww)`      | `frame.probe_transpose(ww, ztildes, …)` | `probe_corewise_transpose(ww, ztildes, …)` | `probe_ambient_transpose(ztildes, ww, …)`      |

Notes:

- **The forward tangent op is linear in the tangent direction** (it *is* the Jacobian `𝒥⁽ˢ⁾` applied to
  a gauged coordinate), so the same `.entries/.apply/.probe` names on `T3Tangent` mean "apply `𝒥`,"
  not "evaluate a point."
- **The three transpose flavors** (see `docs/transposes.md`): **tangent** = a covector at the frame (a
  `T3Cotangent`; its Riesz map is the Riemannian gradient); **corewise** = the derivative w.r.t. a T3's cores (a `T3CorewiseCotangent`, arrays of the cores' shapes, for Adam/L-BFGS);
  **ambient** = the frame-free adjoint on the full tensor space (CP factors, via `from_canonical`). All
  three exist for all three ops.
- **Bare `𝒥` / `𝒥ᵀ`, no gauge projector.** The tangent methods are the bare single-sample Jacobian and
  its adjoint. The full Riemannian operators factor as **`J = 𝒥 ∘ Π`** and **`Jᵀ = Π ∘ 𝒥ᵀ`**, where
  `Π = MANIFOLD.riesz` maps a covector to the vector that represents it. Compose `Π` yourself: take the
  gradient as `MANIFOLD.riesz(frame.op_transpose(…, r, sum_over_samples=True))`.
- **`sum_over_samples`** (transpose only): `True` sums the sample stack `W` — the Gauss-Newton
  data-misfit gradient `Jᵀr` (a single covector when `W` is the only extra stack); `False` keeps it,
  one result per sample. The tangent and corewise transposes default to `True`; the ambient ones to
  `False`, where `True` folds `W` into the CP rank. See [`batching_and_stacking.md`](batching_and_stacking.md) §11.

### All three are Riemannian-compatible (verified)

For the least-squares objective `f(X) = ½‖S(X) − y‖²` on the fixed-rank manifold, with `S` any of the
three operations, the matrix-free Riemannian gradient
`g = MANIFOLD.riesz(frame.op_transpose(…, r, sum_over_samples=True))` and the Gauss-Newton
Hessian `H V = (𝒥ᵀ 𝒥 V)` gauged were checked end-to-end at an orthogonal, minimal-rank frame: the
adjoint identity holds exactly, gradients match finite differences along the retraction, and the
Gauss-Newton Hessian is symmetric PSD, for all three operators (the recorded verification numbers:
[`contributor/verification_records.md`](contributor/verification_records.md)).

So any of the three can drive a Riemannian fit (gradient descent, inexact Newton-CG, …); the choice is
about what measurements your problem provides, not about what the manifold code supports.

---

### Symmetric directional derivatives (a fourth dimension)

`apply` and `probe` also compute the symmetric directional derivatives `y⁽ᵗ⁾ = dᵗ/dsᵗ [op(X + sP)]|₀`, for
`t = 0..n`, in one repeated direction `P` (orders above the tensor degree vanish). They are the same methods
called with a **jet shape**: `x.probe(affine_jet(ww, pp), (n,))`, where `affine_jet` (from `t3toolbox.fitting`)
builds the input jet of the line `w + s p` and the points `X` and directions `P` share the sample stack `W`.
The jet shape `()`, the default, is the plain op. The result has a leading **order axis** (`(n+1)+W+K+C+…`)
holding **Taylor coefficients**, `y⁽ᵗ⁾/t!`; `probe_taylor_to_derivatives` and `apply_taylor_to_derivatives`
multiply by `t!`. The tangent and corewise transposes take the same jet shape; the **ambient** transpose with
jets is not built. `entries` has no jets: the derivatives at a grid point are those of `apply` at the one-hot
vectors (`index_to_one_hot`). Full `W+K+C` stacking. Math:
[`docs/symmetric_probe_derivatives.tex`](https://github.com/NickAlger/T3Toolbox/blob/main/docs/symmetric_probe_derivatives.tex).

## 5. Measurement spaces (for fitting)

When `S` is the forward operator of a fit, its **measurement space** (where residuals `r = S(X) − y`
live) is:

- `entries`, `apply` → **a scalar per sample**: `r ∈ ℝ^{|W|}`.
- `probe` → **`d` vectors per sample**: `r ∈ ℝ^{N₀} ⊕ ··· ⊕ ℝ^{N_{d-1}}` (a list of `d` arrays, each
  `W + (Nᵢ,)`).

The measurement-space inner product (needed for residual norms and the adjoint identity) is the plain
sum-of-products: `Σ aᵢbᵢ` for the scalar cases, `Σ_modes Σ a[m]·b[m]` for `probe`.

---

## 6. When to use which

- **`entries`** — you observe (or can query) individual tensor entries: tensor completion, point
  evaluation, sampling on a grid. Cheapest.
- **`apply`** — you observe linear functionals / sketches `⟨A, w₀⊗…⊗w_{d-1}⟩` of the tensor, or you
  want a single scalar contraction (e.g. a quadratic/multilinear form `A(u,…,u)`). Clean scalar data
  points for a train/validation split.
- **`probe`** — you need the all-but-one-mode contractions: the original Riemannian probing/fitting
  exemplar, building per-mode sketches, or anything where the natural measurement is `d` vectors rather
  than a scalar. Most information per sample, most expensive.

---

## 7. Code pointers

- Frontend: `TuckerTensorTrain.{entries,apply,probe}` with their `_corewise_transpose` and `_ambient_transpose`
  (`t3toolbox/tucker_tensor_train.py`); `T3Tangent.{entries,apply,probe}` and
  `T3Frame.{entries,apply,probe}_transpose` (`t3toolbox/tangent_vectors.py`).
- Backend: `backend/sampling/entries.py`, `backend/sampling/apply.py`, `backend/sampling/probing.py`.
- Stacking semantics: [`batching_and_stacking.md`](batching_and_stacking.md) (§11 for the transposes'
  `sum_over_samples`). Paper ↔ code map: §8 below.

---

## 8. Paper ↔ code map (probing, T4S §6)

How the sampling engine (`backend/sampling/sampling_variables.py`) maps to Section 6 of the paper (algorithm numbers per the arXiv version,
which is current). The Riemannian least-squares operators factor as **`J = 𝒥 ∘ Π`** and **`Jᵀ = Π ∘ 𝒥ᵀ`**:
`Π` is the orthogonal gauge projector (`MANIFOLD.riesz` on a covector; backend `tv_orthogonal_gauge_projection`,
enforcing gauge conditions (47)–(48)), and `𝒥` is the bare tangent sampling op below.
Notation: hat `^` = base-point quantities, `δ` = perturbation, tilde `~` = adjoint (transpose sweep).
Letters are the paper's: T4S writes U, O, P, Q for our D, U, L, R; its δU is our V (`tucker_coordinates`), its δG
our H (`tt_coordinates`) ([Four rank stores](frame_variations.md#four-rank-stores--and-why-excess-rank-is-inert)).

The engine names a sampling variable `<letter>[_<basis>][_tilde][_dot]`. The letter is the side of an edge that is
contracted; `_dot` marks a direction put in, `_tilde` the residual put in (the transpose sweep); the basis is the
frame store the open edge is written in, spelled only where it is not the usual one (`L` for `mu`, `R` for `nu`, `D`
for `xi`, `U` for `eta`). Each variable is defined, as one dense contraction, by the function of its name in
`backend/reference/sampling_definitions.py`. The paper numbers the cores from 1 and the code from 0, and in
the code `mu[i]` and `nu[i]` are what arrives at core `i` from the left and from the right. So the paper's `μᵢ` is `mu[i]`,
and its `νᵢ`, `ξᵢ`, `ηᵢ` are `nu[i-1]`, `xi[i-1]`, `eta[i-1]`.

**A probe (§6.2.1, Algorithm 5)** — the `i`-th probe contracts with all probing vectors except the
`i`-th, leaving index `i` free. Edge variables ↔ code:

| Paper | code | meaning |
|---|---|---|
| `ξᵢ = Uᵢᵀwᵢ` (contract up) | `xi` | probe vec through the Tucker frame |
| `μᵢᵀ = μᵢ₋₁ᵀ Gᵢ(ξᵢ)` (left sweep) | `mu` | left partial product |
| `νᵢ = Gᵢ₊₁(ξᵢ₊₁) νᵢ₊₁` (right sweep) | `nu_L` (`nu` in the `R` basis) | right partial product |
| `ηᵢ = μᵢ₋₁ᵀ Gᵢ νᵢ` (central) | `eta_D` (`eta` in the `U` basis) | leaves the Tucker middle free |
| `zᵢ = Uᵢ ηᵢ` (contract down) | `z` | back to the ambient index |

`t3_probe` = Algorithm 5 (wrapped by `TuckerTensorTrain.probe`).

**Tangent probing `𝒥⁽ˢ⁾` (§6.2.2, Algorithms 6 + 7)** — a tangent vector is a doubled-rank T3
(A.3.1), so each edge variable splits into frame + perturbation: `ξ→(ξ̂,δξ)`, `μ→(σ,μ̂)`,
`ν→(τ,ν̂)`, `η→(δη,η̂)`. Algorithm 6 is Algorithm 5 on the base point with the gauge-appropriate
cores `P` (left), `Q` (right), `O` (central) in place of `G`; Algorithm 7 is the perturbation
sweep:

| Paper (Algorithm 7) | code |
|---|---|
| `δξᵢ = δUᵢᵀwᵢ` | `xi_U_dot` |
| `σᵢᵀ = σᵢ₋₁ᵀQᵢ(ξ̂) + μ̂ᵢ₋₁ᵀδGᵢ(ξ̂) + μ̂ᵢ₋₁ᵀOᵢ(δξ)` | `mu_R_dot` |
| `τᵢ = δGᵢ₊₁(ξ̂)ν̂ + Oᵢ₊₁(δξ)ν̂ + Pᵢ₊₁(ξ̂)τ` | `nu_L_dot` |
| `δηᵢ = σᵢ₋₁ᵀQᵢν̂ + μ̂Pᵢτ + μ̂δGᵢν̂` | `eta_D_dot` |
| `δzᵢ = Uᵢδηᵢ + δUᵢη̂ᵢ` | `Jp` |

`tv_probe` = Algorithms 6 + 7 = `𝒥⁽ˢ⁾`.

**The transpose `(𝒥⁽ˢ⁾)ᵀ` (§6.2.3, Algorithm 8)** — given a residual-like `z̃`, the adjoint sweep
over the same edge variables returns `((δŨᵢ), (δG̃ᵢ))`, in code `V_tilde` and `H_tilde`. The paper's `δη̃`, `τ̃`, `σ̃`,
`δξ̃` are the multipliers of `δη`, `τ`, `σ`, `δξ`; in code they are `xi_tilde`, `mu_tilde`, `nu_tilde`, `eta_tilde`,
each named for the side of the edge it contracts, which is the opposite side.
`δŨᵢ = z̃ᵢη̂ᵢᵀ + wᵢδξ̃ᵢᵀ` and `δG̃ᵢ = τ̃⊗ξ̂⊗ν̂ + μ̂⊗ξ̂⊗σ̃ + μ̂⊗δη̃⊗ν̂`. This is `tv_probe_transpose`.

**The corewise substitution (§6.3)** — the same Algorithms 7/8 with the plain cores `Gᵢ`
substituted for `(Pᵢ, Qᵢ, Oᵢ)` give the corewise (non-manifold) Jacobian; the probing code is
dual-use by substitution (see [`transposes.md`](transposes.md)).
