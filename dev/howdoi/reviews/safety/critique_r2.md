# Critique r2: docs/howdoi/safety.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the branch and main
exports).

## Earlier SHOULD FIX, verified by running code (both exports)

1. **Shared-geometry rows: fixed.** For `shared(MANIFOLD, (0, 0, 1, 2))` on shape `(6, 6, 7, 5)`:
   - `project`, `randn` and `project_oblique` raise on a non-orthogonal frame;
   - `retract` raises on untied tangent coordinates and on untied frame factors;
   - `transport` raises on an untied `new_frame` and on a tied but non-orthogonal one.

   For `shared(COREWISE, ...)`, `project`, `randn`, `inner` and `retract` (untied coordinates) all
   return without a check, so the "Everything else" entry is right. Every new row matches the
   source (`shared_geometry.py`, identical in both exports).
2. **`grad` / `vmap` sentence: fixed.** The new wording matches what I ran in round 1 on jax 0.10.2
   and 0.4.30: `grad` over `inner(s * u, g)` skips the check, and a check whose operands are all
   concrete runs.
3. **`has_shared_tucker_factors`: fixed.** It is shown (`False True`) and linked, and its own
   `rtol=1e-9` is stated (signature default verified). The checking.md pointer now names only
   checkers that page shows.
4. **Backend tied-factor check: fixed.** The block prints `False True`. `t3_sharing_residual`,
   `ut3_sharing_residual` and `fv_tied_variations_residual` are all in `backend.sharing.__all__`.
   "The backend's grouped `t3svd` does not check" agrees with round 1, where the backend
   `t3_svd.t3svd(x.data, sharing=...)` changed an untied tensor.

## Changed passages, re-tested

- "The same holds for one built under `jit` or rebuilt from a jax pytree": verified. With x64 on,
  `jax.jit(lambda a, b: a - b)(u_near, u).is_gauged()` is `False`, and so is
  `jax.tree_util.tree_map(lambda a: a, d_safe).is_gauged()`, while `d_safe.is_gauged()` is `True`.
- "agreeing to about `1e-8` is enough": matches the round-1 sweep (fails at `eps = 1e-8` on 4 of 9
  inputs, everywhere at `1e-10`, nowhere at `1e-6`).
- `set_default_safety` "outside any `with` block" and "`safe(None, None)` is not unsafe mode (it
  breaks the first check)": verified (`TypeError` at the first check, both exports).
- `randn_like` row and the `UT3Frame.padded` note: right.

## New findings

1. **CONSIDER.** `shared(MANIFOLD, ...).inner`, `norm` and `project_oblique` carry `MANIFOLD`'s
   checks (verified: `inner` of ungauged vectors and `project_oblique` on a non-orthogonal frame
   raise). The table lists neither. Adding "`project_oblique`, `inner`, `norm`: as `MANIFOLD`" to
   the first shared row would complete it.
2. **CONSIDER.** Line 333, "orthogonal only to below `1e-6`", is awkward. "orthogonal only to within
   about `1e-6`" reads better.

VERDICT: SIGN OFF
