# Response, round 1

Each finding was checked on both exports; the guard prints "ok" on both after the changes.

1. MUST FIX, done. Reproduced: a gradient with Tucker ranks `(1, 5, 2)` maps silently (result ranks `(3, 5, 2)`) and `(2, 5, 2)` raises. Replaced "a gradient with other ranks raises" with the suggested text plus a two-line block showing the rank-1 case; the optax section links back to it.
2. SHOULD FIX, done. Reproduced: a non-gauged `b` gives `info=300` at `maxiter=300`, and a gauged one gives `info=0`. Rewrote the paragraph as suggested (any operator ending in a `MANIFOLD` projection; positive because `a` is), kept the symmetry block, added a block showing the non-gauged right-hand side failing and `project_oblique` fixing it, and one sentence on a non-gauged `x0` (right tensor, gauge part kept).
3. SHOULD FIX, done. `u.corewise_inner(v)` matches the flat dot on ragged and uniform tangents. It is now the frontend cell, with the flat dot noted as equal; added to the API reference.
4. SHOULD FIX, done. The uniform backend program now reads the shape and both rank tuples off `ut3_to_t3(x)` (with `[-3]` for the TT ranks, so stacks work too), and the lead-in says so.
5. CONSIDER, taken. One sentence after the `ravel_pytree` block: ravel `u.variations` for a tangent vector; for uniform objects the raveled vector includes the padding.
6. CONSIDER, taken. Half a sentence: a later backend call then fails with an unrelated `TypeError`.
7. CONSIDER, taken. Added "at an orthogonal frame" to the intro.
8. CONSIDER, taken. "The first 152 entries, one element's worth". Also mentions that `T3Tangent.from_vector` does not check the length either, and that a stack shape that is too small is also accepted silently.
9. CONSIDER, taken. A parenthetical saying `cg` takes `rtol` from scipy 1.12 and that older versions call it `tol`.
