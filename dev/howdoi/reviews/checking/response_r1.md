# Response, round 1

1. MUST FIX. Rewrote "Float32 and jax" on the critic's four-mode example: `allclose` fails at `rtol=1e-5` and passes at `1e-4`; `is_orthogonal` fails at its default `atol=1e-9` and passes at `1e-5`. The page now gives the `1e-7` to `1e-5` range and the up-to-`1e-4` roundoff of compressed-form distances, and narrows the "defaults" sentence to the `allclose` of T3s and tangent vectors (the checkers use a fixed `atol=1e-9`). Duplicate `allclose` definitions added to writer_notes.
2. Done. The text now says the real slot is in the middle; `norm` is zero (up to roundoff; I saw ~1e-15 on d=4, exactly 0 on d=2 and 3); `inner` is wrong; `allclose` is False even against itself. The code prints the mask and `t.allclose(t)` before and after squashing. Added "or `inner`" under the tangent table.
3. Done. Text names `ut3_inner`, states the narrow mask conditions, and says "the frontend `+` and `-` squash for you; the frontend `norm` does not".
4. Done. Cell marked "ragged only (uniform: mask first, as in the uniform backend)".
5. Done. Used the suggested sentence.
6. Done. Only `allclose` compares coordinates; `MANIFOLD.norm` raises on an ungauged difference.
7. Done. Now prints `not np.isclose(expanded, exact, rtol=0.5)`.
8. Done. Added a sentence with `corewise_stack_dot(w, w, n_stack) ** 0.5`, and said the last argument of `utv_corewise_inner` is the number of stack axes to keep.
9. Done. The minimal-ranks block is replaced by a sentence and a link; the table's backend cells give `compute_minimal_ranks(shape, n, r)`.
10. Done. writer_notes items 1 and 2 corrected (the `ut3svd` claim was wrong and is withdrawn); float32, uniform `frames_equal`, and duplicate `allclose` added (6, 6a, 6b).
11. Partly. Removed the gauge repeat in the uniform tangent section, cut the `==` rationale to one paragraph, and replaced the structural-validity block with one sentence. The page is still 911 lines, because finding 1 made the float32 section longer.
12. Done. The heading cells of the properties table now link both the T3 and the tangent backend sections.
13. Done. Changed to "every class that holds cores"; added the `x in a_list` clause (checked: it raises).
14. Done. One clause in the backend uniform section.
15. Done. Showed `with t3t.safety.safe(rtol_jax=1e-4):` (checked on both exports) and linked `comparison_rtol` in the prose.
16. Done. Now prints `corewise_relerr(s, z) > 1`.
