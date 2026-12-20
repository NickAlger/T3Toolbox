# Response, round 1

1. MUST FIX (uniform relative forms): agreed. I verified it on both exports, with 3 seeds and the
   shapes `(10,11,12)`, `(5,6,7,8)` and over-ranked `(4,5,6,7)`/`(1,9,9,9,1)`. Both reassemblies give
   `X`, every variation has norm `‖X‖`, and SVDs of `tucker_variations[k]` match the dense mode-`k`
   singular values, ragged and uniform. Changes: the two uniform cells now give
   `ut3_orthogonal_representations(x)[1][1][k]` / `[1][0][k]`. A new table row, "The non-orthogonal
   core for every `k` at once", has frontend, ragged and uniform cells. A new subsection, "Every
   relative form at once" (under Frames), reassembles both relative forms from the frame and the
   variations and checks all `2d` norms. The uniform round trip is replaced by reading the norm and
   the Tucker singular values off `uvar`. The two backend sections now use the variations. The
   answer paragraph names `t3_orthogonal_representations`. "One SVD at one edge" stays "none" in the
   uniform column, as suggested. Note: the backend uniform variations are a 4-tuple
   `(tucker, tt, shape, masks)`, not 3; the page says so.
2. SHOULD FIX (`assume_orthogonal`): agreed, and reproduced. The boundary-rank-2 case is wrong on 3 of
   3 seeds with 4 modes, and correct after `squash_tails`. The section now says that `t3svd` squashes
   and then right-orthogonalizes, and that the claim needs right form with boundary TT ranks 1. It
   says what goes wrong otherwise (lossless: the tensor is kept, but the result is not left-orthogonal
   and the singular values are not the tensor's; truncating: not the T3-SVD), and it shows
   `c.is_left_orthogonal()` False. A new block shows the sum case failing and the squash-first fix.
   I also checked that right form plus boundary ranks 1 is sufficient: the same ranks, tensor and
   singular values as the plain `t3svd`, with caps, `rtol` and no truncation, on 3 seeds × 3 shapes.
3. SHOULD FIX (answer sentence): changed to "When the boundary TT ranks are 1, ... the tensor's
   singular values at each of its edges". In "One edge at a time" I added `right_svd_tt_core(1)` and
   `up_svd_tt_core(1)` on the same relative form; both match the dense SVDs.
4. CONSIDER (frontend `t3_orthogonal_representations`): done as part of 1. Added to the table, to
   the new subsection, and to the API reference with `T3Variations` / `UT3Variations` fields.
5. CONSIDER (`frame.to_t3()`): done. `xr = frame.to_t3()`, named in the prose, and in the API
   reference.

The guard prints "ok" on both exports.
