# Response r1: docs/howdoi/safety.md

1. SHOULD FIX, done. I checked each case by running it on both exports. The tied-factor row now
   lists only the T3 entry points and `T3Frame.padded`. Three new rows cover `shared(MANIFOLD, ...)`:
   `project` / `project_ambient` / `randn` check an orthogonal frame; `retract` checks an orthogonal
   frame, tied frame factors and tied tangent coordinates; `transport` checks that `new_frame` is
   orthogonal and has tied factors. `shared(COREWISE, ...)` moved to "Everything else". (In my run
   `shared(COREWISE, ...).transport` exists as an attribute, so the page makes no claim about it.)
2. SHOULD FIX, done. I adopted the suggested sentence: a check is skipped if any operand is traced,
   or computed from a traced value, and runs if all operands are concrete.
3. SHOULD FIX, done. The tied-factor program now prints
   `x.has_shared_tucker_factors(sharing), x_tied.has_shared_tucker_factors(sharing)` → `False True`,
   with an API link. It notes that the checker uses its own `rtol=1e-9`. The checking.md pointer now
   names only the checkers that page shows.
4. SHOULD FIX, done. "Backend: check it yourself" now says the backend's grouped `t3svd` does not
   check, and shows `t3_sharing_residual <= tol` inside a `checks_active` guard (prints `False True`
   for untied vs tied). It links `fv_tied_variations_residual`, and the uniform backend paragraph
   links `ut3_sharing_residual`. All three are in the API reference.
5. CONSIDER, taken. The page now says "agreeing to about `1e-8` is enough", adds the clause on
   tangents built under `jit` or rebuilt from a pytree, and reads "The results are the same in both
   modes".
6. CONSIDER, taken. I dropped the "pass the supercores" instruction. "So that the padding is
   ignored" now goes only with the masking advice, and the page notes that `frames_equal` raises on
   unmasked data. The code keeps `frame[:4]`, the library's own convention; it is harmless.
7. CONSIDER, taken. One sentence in "For a whole script" says to call `set_default_safety` outside
   any `with` block (leaving the block undoes it), and that `safe(None, None)` is not unsafe mode.
   Both verified on both exports.
8. CONSIDER, taken. `randn_like` added to the orthogonal-frame row. The uniform note now names
   `UT3Frame.padded`.
9. CONSIDER, taken. Replaced `eval` with two `try` blocks.
10. CONSIDER, taken. Changed "about `1e-7`" to "below `1e-6`".

The guard prints "ok" in all four check runs.
