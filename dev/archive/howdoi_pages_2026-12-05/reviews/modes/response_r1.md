# Response r1: docs/howdoi/modes.md

1. SHOULD FIX (stacked uniform join): done. The uniform backend join cell now points to a
   supercore join, shown in "Uniform supercores" on a stacked input (stack `(4,)`) against
   `einsum('sijk,slm->sijklm')`, with the equal-padded-sizes and seam-rank conditions stated and
   `ut3_pad_ranks` linked. The ragged round trip is now marked "unstacked" under the table, in the
   uniform frontend section and in a closing paragraph of "Uniform supercores" (which says
   `ut3_to_t3` returns a nested tuple on a stack). The segment slice in that section now also runs
   on a stack.
2. SHOULD FIX (slice index range): done. "for `0 <= a < b <= d`" in the table cell, and the lead-in
   of "Uniform supercores" says negative indices and `None` do not work there.
3. SHOULD FIX (false sentence): replaced with "A piece whose boundary TT rank is not 1 fits only
   next to a piece with the same TT rank at the joint".
4. SHOULD FIX (length): 687 -> about 637 lines, programs 8 -> 7. Cut the empty-segment block and the
   weights code block (and `T3Weights.from_t3svd` from the API list); merged the uniform frontend
   section into one block, linking ragged_uniform.md#boundary-tt-ranks for the `from_t3` default;
   trimmed the prose under the tangent table, moving the "no permute/insert/fix" line under the
   first table; folded the stacked section into `modes_t3.py` as `### Stacked Tucker tensor trains`
   (`modes_stacked.py` deleted); gave the two backend tangent sections one shared lead-in and
   dropped the "not gauged" and pre-gauge dense lines from both programs. Kept both backend tangent
   programs (one per table column).
5. CONSIDER (one open bond at an end): taken: "with its TT bonds left open where it was cut".
6. CONSIDER (warn off `project`): taken, one clause in the tangent section.
7. CONSIDER (stacked uniform frontend segment): taken. The uniform frontend block now wraps the
   backend slice of a stacked uniform T3 with `UT3Masks` (imported from
   `t3toolbox.uniform_tucker_tensor_train`); checked on both exports, stack `(4,)`, TT ranks
   `[3 2 1]`, dense equal to the ragged segment.

The guard prints "ok" in all four check runs.
