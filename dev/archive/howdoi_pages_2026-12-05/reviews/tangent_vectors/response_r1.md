# Response, round 1

1. MUST FIX, fixed. The ragged cell is now `corewise_stack_scale(u, 1 / corewise_stack_norm(u, len(K + C)))`. The uniform cell is `utv_corewise_inner(u, u, len(K + C)) ** 0.5`, broadcast over the core axes. Both backend programs normalize a stack of three vectors and check every norm (True on both exports). The ragged section says in one sentence why the plain `corewise_norm` is wrong on a stack. Both stack functions and `utv_stack_tangent_stack` are linked in the API reference.
2. SHOULD FIX, fixed. The row is split: `MANIFOLD.inner` needs the same frame, an orthogonal frame and gauged variations; `MANIFOLD.norm` needs an orthogonal frame and gauged variations.
3. SHOULD FIX, fixed.
   - The random-frame cells are spelled out as `t3_orthogonal_representations(t3_corewise_randn(shape, tucker_ranks, tt_ranks))[0]` and its uniform twin.
   - Both backend programs now build `x` and `y` with `t3_corewise_randn` / `ut3_corewise_randn`.
   - One line runs `fv_variations_unit` and shows that the result is not gauged.
   - The uniform point cell is now `(frame[0], frame[3], frame[4], (frame[5][0], frame[5][3]))`, and the program checks it against `X`.
4. SHOULD FIX, fixed: "`MANIFOLD.frame(x)` and `T3Frame.from_t3(x)` are both the first output of ...".
5. CONSIDER, done: I kept the `randn` call (it is the one a user meets) and added the clause "`randn` gauges through `project`, so the message names `project`".
6. CONSIDER, done: "In safe mode `MANIFOLD.retract` refuses a corewise vector".
7. CONSIDER, done: one See-also line each for `create.md#tangent-vectors` (save and load) and `checking.md#check-the-properties-operations-rely-on`. The Transport section links `checking.md#compare-two-tangent-vectors`. I checked that the anchors match the current headings of both pages.
8. CONSIDER, done. Added a block to Transport: the frame of `x.t3svd()[0]` represents the same point (`allclose` True), but `+` with a vector at that frame raises, and transport leaves the vector unchanged (True on both exports).
9. CONSIDER, done: every cell of the `MANIFOLD` column of the geometry table now links its method.
10. CONSIDER, done: "the same, except `to_vector` and `from_vector` (ragged only) and a dense `project_ambient` (below)".
11. CONSIDER, done.
    - The uniform "Convert" cell adds `ut3_to_dense(utv_to_ut3(frame, u))`.
    - The uniform "unit" cell reads "zero supercores with one entry set to 1".
    - The uniform corewise retraction is now run: the frame and variations are built in the frontend, and `utv_corewise_retract(frame.data, g.variations.data)` matches `UNIFORM_COREWISE.retract(g)` (True on both exports).
    - The writer-notes reason for leaving it unrun no longer applies.
12. CONSIDER, done: the `to_t3` lead-in links `arithmetic.md#add-a-tangent-vector-to-a-t3`. I kept the block, because it sets up retract.
