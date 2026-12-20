# Writer notes: docs/howdoi/safety.md

## Proposed landing-page entry

**... turn the numerical safety checks on and off?** → [Safety checks](safety.md)

- [skip the checks in a block, turn them back on, or set the mode for a whole script](safety.md#turn-the-checks-off-and-on)
- [see what each operation checks](safety.md#what-each-operation-checks), and
  [which problems raise in every mode](safety.md#structural-problems-always-raise)
- [change the tolerances](safety.md#tolerances), and what happens [on jax arrays and under jit](safety.md#jax-arrays-and-jit)
- [know when turning the checks off is reasonable](safety.md#when-to-turn-the-checks-off)
- do the same with [uniform objects](safety.md#uniform-objects), or write your own checks with the
  backend functions, for [ragged](safety.md#backend-check-it-yourself) or
  [uniform](safety.md#uniform-backend) data

(toctree entry: `safety`)

## Programs and their dependencies

Need only numpy and t3toolbox: `safety_modes.py`, `safety_checks.py`, `safety_tolerances.py`,
`safety_loops.py`, `safety_uniform.py`, `safety_backend.py`, `safety_backend_uniform.py`.
Needs jax: `safety_jax.py`. None needs scipy or optax.

## Shape of the page

The task does not sit on the layer grid: the controls are one module (`t3toolbox.safety`) that
governs every layer, and the backend never checks. So the first table is the controls (one column,
linked to the section that runs them), the second is "which operation checks what" (the complete
list for the frontend, excluding the fitting layer), and the backend sections show how a
backend user runs the same checks by hand with `checks_active` / `effective_rtol` / `require` and
the residual functions. The frontend checkers are linked to checking.md, not repeated.

## Left out, and why

- The checks of the fitting layer (`LocalModel` same-frame, `newton_cg(start_frame=, padded_from=)`):
  area under change. The page links to `numerical_contracts.md`, which lists them.
- `frames_equal_or_skip`: an internal convenience; `checks_active` + `frames_equal` cover it.
- `SafetyTolerances` as a type: appears only in printed output.
- The aligned padded frame (`fv_aligned_padded_frame`, `T3Tangent.align_padded`) beyond its tied-factor
  check: fitting-adjacent; `T3Frame.padded(..., sharing=)` appears in the table row only.
- `jax.grad`: only one prose sentence on what grad/vmap skip (session rule).
- Minimal ranks: never checked; the checking page and numerical_contracts.md cover it.

## Behaviour that surprised me (exact calls; same on both exports, python 3.11 and 3.9)

1. **A tangent difference built in unsafe mode later fails the gauge check in safe mode.** With
   `u, v = MANIFOLD.randn(frame)` (twice), `u_near = u + 1e-10 * v`:
   `(u_near - u).is_gauged()` is `True` in safe mode, but built inside `safety.unsafe()` it is
   `False`, and `MANIFOLD.norm` of it then raises in safe mode. The operand scale is recorded only
   when checks are active (documented in numerical_contracts.md, "The gauge-check scale"); the page
   shows it because "turn checks off in the loop, check afterwards" is the natural workflow and it
   breaks here.
2. **`is_orthogonal` / `is_gauged` do not follow the ambient tolerance**: default `atol=1e-9` even
   inside `safe(rtol_numpy=1e-6)` or on jax arrays, while `allclose` (via `comparison_rtol`) and the
   safe-mode checks do. So inside `safe(rtol_numpy=1e-6)`, `MANIFOLD.project(g)` on a frame with
   orthogonality residual 3.6e-7 succeeds, but `.is_gauged()` of the result is `False` (the projection
   is gauged only to ~1e-7). Shown on the page for `is_orthogonal`.
3. **`safe()` with no arguments resets to the default tolerances**, it does not inherit an enclosing
   `safe(rtol_numpy=1e-6)`. Shown.
4. **Under `jax.grad` / `jax.vmap` a check on closed-over concrete arrays still runs** (only `jit` is
   detected globally): `jax.grad(lambda c: c * MANIFOLD.inner(u, g))(1.0)` with `g` ungauged
   raises `ValueError`; under `jax.jit` it does not. As documented in `safety._inside_jax_trace`.
   Stated in prose.
5. **A thread started inside `unsafe()` runs in safe mode** (contextvars; documented in
   `set_default_safety`). Shown.
6. **Same-frame under unsafe mode silently adds variations across frames**: `u + v` with `u`, `v`
   at frames of different points (same ranks) returns `T3Tangent(u.frame, u_var + v_var)`, not
   `U + V`. Expected from the design; shown as the page's main "wrong number in unsafe mode" example.
7. The uniform frontend has no `resize` and no `continuation_ranks`, so their tied-factor checks are
   ragged only (marked in the table). `numerical_contracts.md` lists `resize(…, sharing=…)` as
   "ragged and uniform".
8. Not new: `frames_equal` raises on frame objects (wants `.data`) and on uniform `.data` (mask
   first); LIBRARY_FINDINGS item 22. The page passes raw arrays and masks first.
