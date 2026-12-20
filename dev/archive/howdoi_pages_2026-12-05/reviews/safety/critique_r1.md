# Critique r1: docs/howdoi/safety.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the branch and main
exports). The check sites are identical in the two exports (diffed every `checks_active`,
`frames_equal_or_skip`, `_require_orthogonal_frame`, `_require_tied_factors` line in `manifold`,
`uniform_manifold`, `shared_geometry`, `tucker_tensor_train`, `uniform_tucker_tensor_train`,
`frame_variations_format`, `uniform_frame_variations_format`); no backend module calls
`checks_active` / `require` / `frames_equal_or_skip`, so "the backend never checks" is right.

Table "What each operation checks", row by row against the source: rows 1 to 6 are right (verified
by running: `allclose`, `corewise_inner`, `COREWISE.inner`, `stack_tangents` raise on different
frames; `MANIFOLD.norm` of an ungauged vector raises; `MANIFOLD.retract` of an ungauged vector does
not; `u / 2`, `normalized()` never check). Row 7 (tied factors) and the uniform note are where the
problems are (findings 1, 8).

## Findings

1. **SHOULD FIX. The shared-geometry part of row 7 is incomplete and partly wrong.** The row says
   "`retract` and `transport` of a `shared` geometry | tied Tucker factors". Running each (both
   exports, sharing `(0, 0, 1, 2)` on shape `(6, 6, 7, 5)`):
   - `shared_manifold(sharing).retract(p)` with a tied frame but `p = MANIFOLD.randn(frame)` (untied
     coordinates) raises `SharedGeometry.retract requires TIED tangent coordinates`. That check is
     missing from the page. It also checks the orthogonal frame and the tied frame factors.
   - `shared_manifold(sharing).transport(v, F)` raises on an untied `F` and also on a tied but
     non-orthogonal `F` (`SharedGeometry.project_ambient requires an orthogonal frame`).
   - `shared_corewise(sharing).retract` checks nothing (it ties the result itself; an untied point
     returns), and `shared_corewise(...).transport` is `AttributeError`. So "of a shared geometry"
     is wrong for the corewise base.
   - `shared_manifold(...).project`, `project_ambient` and `randn` check the orthogonal frame.

   `numerical_contracts.md` ("The shared (SF-T3) surface") has this right. Suggestion: give the
   shared manifold geometry its own row: "`shared(MANIFOLD, ...)`: `project`, `project_ambient`,
   `randn` | an orthogonal frame; `retract` | an orthogonal frame, tied frame factors, tied tangent
   coordinates; `transport(v, new_frame)` | an orthogonal, tied `new_frame`". Add
   `shared(COREWISE, ...)` to "Everything else".

2. **SHOULD FIX. The `grad` / `vmap` sentence (line 352) can be read the wrong way.** "a check is
   skipped when its operands are traced ... and runs on other arrays" suggests the concrete operand
   of a two-operand check is still checked. It is not: the whole check is skipped if any one of its
   operands is traced. With jax arrays, `g = COREWISE.randn(frame)` (ungauged) and
   `u = MANIFOLD.randn(frame)`, under jax 0.10.2 and 0.4.30 alike:
   - `jax.grad(lambda c: c * MANIFOLD.inner(u, g))(1.0)` raises ValueError (no operand traced).
   - `jax.grad(lambda s: MANIFOLD.inner(s * u, g))(1.0)` returns, with no check, although `g` is
     concrete and ungauged. The same holds for `vmap`.
   - Under `jit`, closed-over and passed-in operands alike, nothing raises (numpy and jax inputs,
     also with `with t3t.safe():` inside the jitted function). The page's `jit` statement is right.

   Suggestion: "Under `grad` and `vmap` a check is skipped if any of its operands is traced (a value
   you differentiate or map over, or anything computed from one), and runs if all of them are
   concrete."

3. **SHOULD FIX. `has_shared_tucker_factors` is not on the page the text sends the reader to.** Line
   233-235 says the checkers "`is_orthogonal`, `is_gauged`, `has_shared_tucker_factors`,
   `frames_equal`" are "shown in" checking.md#check-the-properties-operations-rely-on. checking.md
   never mentions `has_shared_tucker_factors` (`grep` finds nothing). The tied-factor section is
   the natural place to show it in one line, e.g. after building `x_tied`:
   `print(x.has_shared_tucker_factors(sharing), x_tied.has_shared_tucker_factors(sharing))`, which
   prints `False True`, linked to
   `#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_shared_tucker_factors`. Note there that its
   tolerance is its own `rtol=1e-9`, not the safety tolerance, like `is_orthogonal`.

4. **SHOULD FIX. The backend sections give no way to check tied factors.** The table lists the
   tied-factor check, and the backend's grouped truncation does not check it:
   `t3_svd.t3svd(x.data, sharing=(0, 0, 1))` on an untied `x` returns a different tensor
   (`np.allclose(... , X)` is `False`, both exports). The residuals exist in
   `t3toolbox.backend.sharing`: `t3_sharing_residual` / `ut3_sharing_residual` (tied factors; `0.0`
   on `x.share(...).data`, above `1e-9` on the untied `x`) and `fv_tied_variations_residual` /
   `ufv_tied_variations_residual` (tied tangent coordinates). Suggestion: one sentence and one line
   in "Backend: check it yourself" (e.g. a `require(t3_sharing_residual(data, sharing) <= tol)`
   inside the same `checks_active` guard), with API links, so the backend-only user can do every
   check in the table.

5. **CONSIDER. The gauge-scale surprise (safety_loops): the wording is accurate and not called a
   bug; it could say when it bites.** Reproduced from scratch on 3, 4 and 5 modes, seeds 0 to 2,
   stacked `(2,)`, and uniform, both exports, with `u_near = u + eps * v`:
   - built in safe mode, `(u_near - u).gauge_residual` is about `1e-17` for every `eps`;
   - built in unsafe mode, it is about `1e-17 / eps`: `1e-5` at `eps = 1e-12`, `1e-7` at `1e-10`,
     `1e-9` at `1e-8` (fails on 4 of 9 inputs), `1e-11` at `1e-6` (passes everywhere);
   - when it fails, `MANIFOLD.norm` of it raises in safe mode; at `eps = 1` both residuals are
     `~1e-16`.

   So it bites when the operands agree to about `1e-8` relative or closer. Suggestion: add "(here
   they agree to `1e-10`; agreeing to about `1e-8` is enough)" and one clause noting that the same
   holds for a tangent built under `jit` or rebuilt from a jax pytree (stated in
   numerical_contracts.md). Also, "The numbers are the same in both modes; only the errors differ"
   followed by "One difference is easy to miss" reads as a contradiction. "The results are the
   same in both modes" would avoid it, since `gauge_residual` itself does differ.

6. **CONSIDER. "Pass the supercores, not the whole data tuple, to `checks_active` and
   `effective_rtol`" (line 541) is not needed.** On uniform frame data, numpy and jax,
   `checks_active(frame)` returns `True` and `effective_rtol(frame)` returns `1e-09` / `1e-05`, the
   same as with `frame[:4]`. What does fail is `frames_equal(frame, frame)` on unmasked data
   (`AttributeError: 'int' object has no attribute 'shape'`, from the shape tuple), so the masking
   advice is right. Either drop the supercores instruction or call it the library's own convention.
   The words "so that the padding is ignored" belong to the masking advice only.

7. **CONSIDER. Two pitfalls of the controls.** (a) `safe()` does not validate its arguments:
   `with t3t.safe(None, None):` is not unsafe mode. `current_safety()` shows
   `SafetyTolerances(rtol_numpy=None, rtol_jax=None)`, and the first check raises
   `TypeError: '<=' not supported between instances of 'float' and 'NoneType'`. A reader who has
   just learned `set_default_safety(None, None)` may try it. (b) `set_default_safety(...)` called
   inside a `with` block is undone when the block exits. After
   `with t3t.unsafe(): set_default_safety(1e-6, 1e-5)`, `current_safety()` is back to the
   defaults, so "sets the mode until it is set again" (line 152) holds only at top level. One clause
   each would do.

8. **CONSIDER. Small table gaps.** `MANIFOLD.randn_like` also checks the orthogonal frame
   (verified; numerical_contracts lists it beside `randn`). The uniform note says "the spelling is
   the same", but the padded frame is `UT3Frame.padded`, and `resize` / `continuation_ranks` are
   ragged only (the row already says so).

9. **CONSIDER. `eval` in safety_uniform.py.** `for expr in [...]: eval(expr)` is the one place
   where the code is not what a reader would copy. Two `try` blocks, as in safety_modes.py, are
   only a few lines longer.

10. **CONSIDER. "A frame computed in float32 is orthogonal only to about `1e-7`" (line 324).**
    Measured `orthogonality_residual` of `MANIFOLD.frame(x.to_jax())`: `4.8e-7` to `8.3e-7` on 3, 4
    and 5 modes, seeds 0 to 2, same on jax 0.10.2 and 0.4.30. "to about `1e-6`" or "below `1e-6`"
    is more accurate.

## Checked and right (no change)

- The two tolerances `1e-9` / `1e-5`; `rtol_jax` is used when any operand is a jax array; `safe()`
  with partial or no arguments resets the others to the defaults; `comparison_rtol` follows the
  ambient tolerances and falls back to the defaults in unsafe mode; `is_orthogonal` / `is_gauged`
  default `atol=1e-9`; `set_default_safety` rejects a lone `None` and non-positive numbers.
- `jit`: every check is skipped whatever the mode; `checks_active` is `False` and `is_tracing`
  `True` inside, on both jax versions.
- Threads: a thread started inside `unsafe()` sees safe mode (python 3.9 and 3.11).
- Cost: in safe mode `u + v` at one frame object took about 7 times as long as in unsafe mode, and
  `MANIFOLD.inner(u + v, u - v)` about 9 times, at the page's sizes. "Several times" is fair.
- The tied-factor example: an unsafe grouped `t3svd` of an untied `x` changes the tensor.

## Disagreements between the docs

- `numerical_contracts.md` lists `resize(…, sharing=…)` as "ragged and uniform".
  `UniformTuckerTensorTrain` has no `resize` (nor `continuation_ranks`) in either export. The page
  ("ragged only") is right; numerical_contracts.md is wrong (for the maintainers, not this page).
- Shared retract: numerical_contracts.md (ORTH + tied frame + tied tangent coordinates) is right;
  the page is not (finding 1).
- tangent_vectors.md#what-safe-mode-checks agrees with the page on every row it has. It is a
  subset, which is fine, since it links to numerical_contracts.md.

VERDICT: REVISE
