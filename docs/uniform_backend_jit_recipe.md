# Jitting uniform T3s: masks as constants, or as data

> A backend-usage note for the uniform layer. A backend user who bypasses the OO frontend and works on raw
> `.data` tuples needs to jit an optimization loop **without recompiling every step** — which matters
> because accelerating this kind of fitting is the whole point of the uniform layer. This records the recipe
> and why it works. Pairs with `contributor/uniform_pytree_composition.md` (the frontend value-hashing story),
> `contributor/uniform_svd_prefix_orthogonalization.md`, and `contributor/uniform_rank_masks_rationale.md`.

## Two ways

- **Closed over**, the masks are host numpy arrays and constants of the compiled program. One set of ranks, one program: right where the ranks stay.
- **Passed as arguments**, they are data like the supercores. One program serves every set of ranks at one set of padded widths: right where the ranks change
  from call to call, as in a rank continuation. The backend functions take them so; the values of traced masks are not known inside the program, so there
  nothing notices masks that do not fit each other. The classes and the optimizers do not do this yet.

The `shape` is a tuple of Python integers and is always closed over (or a static argument).

## Masks as data

```python
>>> import numpy as np, jax
>>> from t3toolbox.backend.algebra.ut3_constructors import ut3_corewise_randn
>>> from t3toolbox.backend.algebra.ufv_conversions import ut3_orthogonal_representations
>>> from t3toolbox.backend.algebra.utv_operations import utv_retract
>>> np.random.seed(0)
>>> shape, traces = (4, 5, 6), []
>>> cores, masks = ut3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
>>> @jax.jit
... def step(cores, masks):
...     traces.append(1)                                             # runs at TRACE time only
...     frame, frame_masks, centers = ut3_orthogonal_representations(cores, shape, masks)
...     step_coordinates = (0.9 * centers[0], 0.9 * centers[1])      # stand-in gradient step, (V, H)
...     return utv_retract(frame, centers, step_coordinates, shape, frame_masks)     # the new cores, and THEIR masks
>>> cores, masks = step(cores, masks)
>>> print(masks[0].sum(axis=-1), masks[1].sum(axis=-1))               # the ranks
[2 3 2] [1 2 2 1]
>>> masks = tuple(np.arange(m.shape[-1]) < np.minimum(3, k)[:, None] for m, k in zip(masks, (np.array([3, 3, 3]), np.array([1, 2, 2, 1]))))
>>> _ = step(cores, masks)                                           # other ranks, the same widths
>>> print(len(traces))
1

```

## Masks as constants: the recipe (the `optimizers.py` pattern, uniform-adapted)

Jit the **whole per-step kernel once**, closing over the loop-invariant masks; trace only the supercores
(+ minibatch):

```python
>>> import numpy as np, jax
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> from t3toolbox.backend.algebra.ufv_conversions import ut3_orthogonal_representations
>>> from t3toolbox.backend.algebra.utv_operations import utv_retract
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(
...         t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)))
>>> shape, masks = x.shape, x.masks.data       # LOOP-INVARIANT at fixed rank -- built once
>>> traces = []                                # counts how many times the body is TRACED
>>> @jax.jit
... def step(supercores):
...     traces.append(1)                                             # runs at TRACE time only
...     # re-orthogonalize INSIDE the trace; shape and masks are CLOSED OVER (constants)
...     frame, frame_masks, centers = ut3_orthogonal_representations(supercores, shape, masks)
...     step_coordinates = (0.9 * centers[0], 0.9 * centers[1])      # stand-in gradient step, (V, H)
...     new_supercores, _ = utv_retract(frame, centers, step_coordinates, shape, frame_masks)
...     return new_supercores
>>> supercores = tuple(jax.numpy.asarray(s) for s in x.supercores)
>>> for _ in range(3):                         # the supercores CHANGE every step
...     supercores = step(supercores)
>>> print(len(traces))                         # compiled ONCE, despite re-orthogonalizing each step
1

```

- The frame masks are **closed over** → the kernel compiles once; no recompile.
- `ut3_orthogonal_representations` re-derives the **frame masks inside the trace** from the
  *concrete* frame ranks → host-numpy constants, **constant-folded** into the compiled program. They are
  **not** part of the jit cache key (the key is the closure identity + the supercores' avals), so
  re-deriving them every step is free — it happens once, at trace time — and causes no recompile.
  Empirically: re-orthogonalizing every step with *changing* supercores → **1 compile**.

## Why the masks are safe to hold fixed

At fixed rank the masks **never change**: SVD-based orthogonalization yields a *deterministic prefix*
(`contributor/uniform_svd_prefix_orthogonalization.md`), and the uniform retraction (max-rank-only, no numerical
truncation) preserves the padded ranks. So the mask objects are genuinely loop-invariant -- reuse them.

## The anti-pattern (what NOT to do)

Running `ut3_orthogonal_representations` **outside** a jit and passing its (fresh-object) output masks
**into** a separate jit where they are closed over by a **freshly-built
closure each iteration** (a new cache key → recompile *every* step). The fix: hold the masks
fixed and reuse them, pass them as arguments, or jit the whole step so the frame masks stay internal constants.

The library's own uniform optimizers follow this same recipe internally (masks as loop-invariant
state, recomputed only at rank-continuation boundaries); the design record is
[`contributor/uniform_internals.md`](contributor/uniform_internals.md).

## The frontend path, the raw `.data` layout, and what the mask design costs you

- **Via the frontend, there is nothing to think about**: `jax.jit` over a
  `UniformTuckerTensorTrain` (or a function taking one) just works — the masks ride as static
  pytree `aux_data`, the supercores are traced children. Because the mask holders hash by
  **value**, rebuilding the frame each optimization step does *not* recompile: identical rank
  structure → same cache key.
- **On raw data**, the backend layout mirrors the class fields:
  ``.data = (tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask))`` —
  supercores first, then the static `shape` int tuple, then the two rank masks as a sub-tuple
  (functions of the supercores alone take `.data[:2]`, and `shape` as an argument of its own where they read it; the masks
  are `.data[3]`).
- **Misuse is guarded, and the error explains the fix**: passing the `shape` among the *traced*
  arguments (e.g. `jax.jit(ut3_orthogonal_representations)(data)`, which traces every leaf, the `shape` too) raises an
  error that names the traced part and says to close over it and trace only the data, instead of jax's
  cryptic `ConcretizationTypeError`.
- **The performance story**: under jit the host-numpy masks fold into the compiled program as
  device constants — zero per-call transfer, structure resolved at compile time. Run *eagerly* on
  GPU, the masking multiply moves the KB-scale masks host→device per op (~µs, dominated by eager
  dispatch overhead anyway) — if you care about that, jit, at which point the masks are free.

Why the composition works this way (aux-data vs children, value hashing, why host numpy is
load-bearing): [`contributor/uniform_pytree_composition.md`](contributor/uniform_pytree_composition.md).
