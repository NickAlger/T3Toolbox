# Response, round 1

1. MUST FIX, `t3svd_dense` and stacks: confirmed on both exports. I fixed the sentence and added code to the stacked program. It shows that leaving out `stack_shape` gives `() (4, 10, 11, 12)`, and that `stack_shape=(4,)` with rank caps is lossless. The prose says a tolerance raises once `stack_shape` is given and that the backend `dense_t3svd` behaves the same. The table cell now says "stacked: `stack_shape=`".
2. MUST FIX, "no backend constructor": I deleted the false sentence. The backend programs still take `.data` for brevity, and now say so and link `tangent_vectors.md#make-tangent-vectors`. The tangent table's creation rows are one "Make one" row that links there in all three columns.
3. SHOULD FIX, `n`/`r`: the table cells now read `tucker_ranks, tt_ranks`, and the "Here `n` and `r`" sentence is gone.
4. SHOULD FIX, unrun cells: the backend ragged and uniform programs now run the deep-copy cells and check that the copy is independent. The tangent "Zero" rows are gone (finding 6).
5. SHOULD FIX, equality: at the first save/load there is now one sentence (`corewise_equal` is exact, `allclose` compares tensors, `==` raises) with a link to `checking.md#compare-two-t3s`, and the code prints both. Both backend programs now use `corewise.corewise_equal`, which covers shape and masks on uniform data.
6. SHOULD FIX, overlap with the tangent page: I cut the zero vectors (ragged and uniform, frontend and backend) and the pointer to `frame_variations.md`. The vector is made in two lines, with a pointer to `tangent_vectors.md#make-tangent-vectors`, and that page is now in See also. The tangent sections are now about reading back and saving.
7. SHOULD FIX, saving a frame or variations alone: added the row in all three columns.
8. CONSIDER, the copy demo: done; it now prints `True` for "y is unchanged".
9. CONSIDER, `has_minimal_ranks`: done. There is one sentence plus `print(t.has_minimal_ranks, t_small.has_minimal_ranks)` (`False True`), linking the rounding page.
10. CONSIDER, scalar ranks: done, as one sentence in the ragged section and one in the uniform section (a number for the TT ranks sets the boundary ranks too).
11. CONSIDER, `d` and `stack_shape`: added them to the row and to the read-back code.
12. CONSIDER, uniform sizes: I put the expressions in the cell (`math.prod(x[2])`, `x[0].size + x[1].size`) and ran them in the uniform backend program.
13. CONSIDER, the unit-norm demo: I cut the comparison line and kept the rescaling.

The page is now 946 lines; the corrections added more than the tangent cuts removed. The guard prints "ok" on both exports.
