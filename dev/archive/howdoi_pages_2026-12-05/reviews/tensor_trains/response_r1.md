# Response, round 1

1. SHOULD FIX, done. New subsection "Round through a T3" in "Backend: plain tensor trains": `t3_add(x, x)`, then `t3svd(..., rtol=1e-10)`, then `t3_to_tensor_train`. Ranks go from (2, 6, 4, 2) back to (1, 3, 2, 1), and the dense check is True. The table cell now gives that spelling and links to both the backend and the frontend sections.
2. SHOULD FIX, done. The frontend Tucker conversion now uses `t3svd_dense(C)` and then `to_tensor_train()` (output unchanged); the frontend program no longer imports the backend. The plain-TT table's TT-SVD row also gives the frontend route.
3. SHOULD FIX, done. I reproduced both errors on both exports. The note under the table and the table cell now give the restacking spellings, and each uniform section has a stacked block with a dense check: frontend `TuckerTensorTrain.stack(ux.to_t3())`, backend `t3_stack(ut3_to_t3(x))`.
   - Found while doing this: `t3_to_ut3` already makes the boundary ranks 1, so the earlier `ut3_squash_tails` call was a no-op. The block now says so, and shows `ut3_squash_tails` after `ut3_add`: masks go from [2 6 4 2] to [1 6 4 1], and the dense check is True. Noted in `writer_notes.md`.
4. SHOULD FIX, done. Added a sentence saying that untruncated, every singular value is kept, zeros included, so the ranks are the full unfolding sizes. The truncated call now uses `rtol=1e-10` and gives the same cores.
5. SHOULD FIX, done. Both Tucker rows, the `tt_reverse` cell, `t3_to_ut3` / `ut3_to_t3` / `t3_stack` and `u.to_t3()` are now linked, and the API reference is extended to match.
6. CONSIDER, accepted. I cut the tangent-zipper block and kept its table row plus one sentence pointing to the docstrings.
7. CONSIDER, accepted. Added "(this needs at least two cores)" to the ring recipe.
8. CONSIDER, accepted. The heading is renamed "Tucker tensor trains", and the column link and `writer_notes.md` are updated.
9. CONSIDER, accepted. Corrected the TT-SVD note in `writer_notes.md` and added the two new observations.

The guard prints "ok" on both exports.
