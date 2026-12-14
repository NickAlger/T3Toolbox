# Critique r2: docs/howdoi/numpy_jax.md

Guard: `ok` in all four runs. That is main and branch, each under py3.11 / jax 0.10.2 and under
py3.9 / jax 0.4.30.

## Earlier findings, re-run under both jax versions

1. **MUST FIX (vmap on jax 0.4.30): fixed.** The page now maps over `.data` and builds the object
   inside. I tested it beyond the page's example: 4 modes, a nested `vmap` over stack `(3, 2)`
   (`(3, 2) True` against `xs.norm()`), a `t3svd` inside `vmap` (ranks `(1, 2, 2, 2, 1)`, stack
   `(4,)`), and the tangent pattern with 5 vectors (`(5,) True`). All four give the same result on
   both jax versions. The uniform-stack `vmap` raises `ValueError` on jax 0.10 and `AttributeError`
   on 0.4.30, for `in_axes` 0 and 1. Catching `Exception` is therefore correct.
2. **SHOULD FIX (Batch row, uniform tangents): fixed.** The cell is marked ragged only. The tangent
   prose says a uniform tangent stack uses the stack, and `UNIFORM_MANIFOLD.norm` of a 5-vector
   stack gives `(5,)` on both versions.
3. **SHOULD FIX (uniform conversion): fixed.** `tuple(to_jax(a) for a in x[:-2]) + x[-2:]` and the
   `np.asarray` inverse both behave correctly on uniform T3, frame and variations data, under both
   jax versions:
   - every supercore is jax, then numpy again after the inverse;
   - the masks stay numpy;
   - `shape` is unchanged.
4. **SHOULD FIX (precision): fixed.** The page now says "`1e-7` to `1e-5`", which agrees with
   checking.md and with the r1 measurements.
5. **SHOULD FIX (self-comparison): fixed.** The page now compares the jitted result with eager
   `t3svd`. I also checked this on 4 modes with `max_tt_ranks=2`: `True` on both versions.

CONSIDER items, re-tested where they changed:
- The non-static cap gives `TypeError: iteration over a 0-d array` on both jax versions.
- A numpy float64 input reuses the float32 compilation on both versions (one trace, 4 modes).
- `(frame.data, variations.data)`, `is_jax_ndarray` and `jax_available` are all correct as now
  written.

No new findings.

VERDICT: SIGN OFF
