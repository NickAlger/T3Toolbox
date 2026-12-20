# Writer notes: docs/howdoi/numpy_jax.md

## Proposed landing-page entry

**... use NumPy or JAX arrays, and jit-compile my code?** → [NumPy and JAX](numpy_jax.md)

- [choose numpy or jax, convert between them, and mix them](numpy_jax.md#numpy-or-jax-arrays)
- [compute in float64 with jax](numpy_jax.md#float32-and-float64)
- [jit-compile a function of T3s, and know what recompiles](numpy_jax.md#jit-compile-a-function)
- [round under jit: rank caps, not tolerances](numpy_jax.md#rank-caps-and-tolerances)
- jit [uniform T3s](numpy_jax.md#uniform-objects-under-jit) and
  [tangent vectors](numpy_jax.md#tangent-vectors-under-jit), and
  [why safe mode is off under jit](numpy_jax.md#safe-mode-is-off-under-jit)
- [use `jax.vmap`, or the stack](numpy_jax.md#vmap-and-the-stack)
- do it all with the backend functions, for [ragged cores](numpy_jax.md#backend-ragged-cores) or
  [uniform supercores](numpy_jax.md#backend-uniform-supercores)

(toctree entry: `numpy_jax`)

## Programs and their dependencies

Every program needs jax (and numpy, t3toolbox); none needs scipy or optax.
`numpy_jax_arrays.py`, `numpy_jax_float64.py` (turns on x64 at start, hence its own program),
`numpy_jax_jit.py`, `numpy_jax_uniform.py`, `numpy_jax_tangent.py`, `numpy_jax_vmap.py`,
`numpy_jax_backend.py`, `numpy_jax_backend_uniform.py`.

## Left out, and why

- `jax.grad`: a later page (session rule). Only a See-also pointer to batching_and_stacking §7.
- The sampling operations, `fitting.LocalModel` / optimizers' `use_jit=True`: areas under change.
- Precision tolerances in float32 (`comparison_rtol`, `atol` for checkers): on checking.md; linked.
- Weights (`T3Weights.to_jax` etc.): not about the task beyond "every class has to_jax"; not shown.
- Frames/variations' `to_jax` on their own: covered by one prose sentence ("every class").
- `jax_available` (module flag) and the jax-absent warning: one prose sentence, no code (cannot
  run without uninstalling jax).

## Deviation from the scope notes

The scope said a data-dependent `t3svd` (tolerance) cannot be jitted "and the uniform layer is the
answer". Running it says otherwise: the uniform `t3svd` has no tolerance at all, and a uniform T3
with different ranks at the SAME padded sizes recompiles (masks are compiled-in structure, compared
by value). `numpy_jax_uniform.py` shows the recompile (trace count 1 -> 2). The page's answer
instead: round to a tolerance eagerly, then pass the chosen ranks as static caps to the jitted
function.

## Behaviour that surprised me (exact calls)

1. `x.to_jax().to_numpy()` stays float32: `to_numpy` does not restore float64 (common.to_numpy is
   `np.array(x)`). Shown on the page.
2. `jax.jit(lambda x, r: x.t3svd(max_tt_ranks=r)[0])(x, 2)` raises
   `TypeError: iteration over a 0-d array` -- a non-static rank cap gives a message that does not
   say "make it static". The page shows the `static_argnames` route only.
3. `jax.jit(lambda x: x.t3svd(rtol=1e-2)[0])(x)` raises jax's raw `ConcretizationTypeError`
   ("The problem arose with the `int` function"), not a library message saying tolerances cannot
   be jitted (contrast the uniform masks guard, which explains itself).
4. `backend.common.tree_to_jax(uniform_data)` converts the `shape` ints and the masks to jax too.
   Eager ops still work, but under jit (closing over them) it fails with
   `TracerArrayConversionError`. There is no backend helper that converts uniform data correctly
   (supercores only); the page gives the expression `(to_jax(x[0]), to_jax(x[1])) + x[2:]`.
5. No backend `tree_to_numpy`; `common.to_numpy` and `common.is_jax_ndarray` are lambdas, so they
   cannot be API-linked (the guard rejects `<lambda>` qualnames). The page uses
   `jax.tree_util.tree_map(np.asarray, x)` for the ragged direction.
6. Under jit, `MANIFOLD.inner(g, u)` on ungauged `g` silently returns the coordinate inner product
   (by design: checks skip under trace). Shown as a wart.

## For the critic: look first at

- The "Rank caps and tolerances" section and the deviation above.
- The uniform backend conversion expression and the `tree_to_jax` warning.

## Added after critique r1

7. `jax.vmap(lambda x: x.norm())(xs)` on a stacked `TuckerTensorTrain` (and the same with a
   `T3Variations`) fails on jax 0.4.30 with `AttributeError: 'object' object has no attribute
   'shape'`, from `validate` inside the pytree unflatten (old jax unflattens with `object()`
   placeholders). It works on jax 0.10. The page teaches the portable `.data` route.
8. Programs were checked on both the t3toolbox env (jax 0.10) and the tttt env (jax 0.4.30).
