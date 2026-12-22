# Response r1

1. MUST FIX, done. The frame section now uses the singular values themselves (`sw`) and prints
   `False`. One sentence adds that with the reciprocal the gap can be much smaller but is not zero
   in general. (I had read `fw`, not `gk`, in my scratch run and did not read the page's output.)
2. MUST FIX, done. "Singular values as weights" now opens by showing that a weighted norm depends on
   the cores: `x` and `x2` (the same tensor, Tucker basis of mode 0 reversed) give different
   weighted norms. It then takes `xr, tucker_sv, tt_sv = x.t3svd()` and shows that the weighted norm
   on the rounded cores depends only on the tensor (rounding `x` and rounding `x2` give the same
   number) while absorbing the same weights into the unrounded `x` does not. `from_t3svd(x)` is
   presented as the shortcut for an `x` that came from `t3svd`. Before writing this I checked the
   invariance on 3 and 4 modes, non-minimal ranks and a stack `(2,)`, seeds 0-2, with a random
   non-orthogonal regauge of every edge, on both exports: equal to `rtol=1e-8, atol=0` every time.
   (I first tried scaling `B0` by 2 and `G0` by 1/2 as the second representation; that leaves the
   weighted norm unchanged, since scalars commute with diagonals, so the page uses a permutation.)
   The intro, the T3 table's first row, the stacked section and the uniform sections now round
   first; the padded-above uniform example pads the rounded `xr`. The sums-and-products section now
   uses the random weights `w`, `wy` (the identity holds for any weights) and says that concatenated
   singular values are not the singular values of the sum. writer_notes.md lists the places in
   docs/weighting.md and the docstrings that pair `from_t3svd(x)` with an unrounded `x`.
3. MUST FIX, done. Every weighted-norm and weighted-inner `isclose` on the frontend T3 and uniform
   sections now passes `atol=0`; the tangent comparisons are of size 0.01-0.2 and the uniform tangent
   ones also pass `atol=0`.
4. SHOULD FIX, done. New paragraph and block with `z = x + x`: the lossless `t3svd` keeps near-zero
   singular values whose reciprocals exceed 1e10; `t3svd(rtol=1e-10)` removes them. Links to
   `rounding.md#choose-ranks-from-the-singular-values`.
5. SHOULD FIX, done. "mode-`i` matricizations" and "TT weight `i` holds those of the unfolding that
   separates modes `0, ..., i-1` from the rest", with a glossary link (the glossary entries have no
   anchors, so the link is to the page). The code comment says "matricization".
6. SHOULD FIX, done. Both uniform Kronecker cells name the function with "(no uniform product to
   absorb into)"; the backend uniform block now calls `ut3_kronecker_weights` and prints the
   multiplied Tucker ranks from the mask.
7. CONSIDER, done: the sqrt comprehension is in both ragged backend cells.
8. CONSIDER, done: the `eval` loop is gone; one `try` on `check_fw_pair` with a comment that
   `u.weighted_norm(gk_kc)` raises the same error, and a line showing that `fv_absorb_weights` on bare
   variations accepts the `K + C` metric.
9. CONSIDER, done: one sentence and a `try` showing that an unstacked metric raises on a stacked
   frame, unlike `T3Weights`.
10. CONSIDER, done: dropped the uniform `weighted_inner` line and its `uv`; the uniform sum cell now
    reads "fits `ut3_add`, not `+`"; the `eval` block is gone. The page grew by about 50 lines net
    for findings 2 and 4.

Guard: "ok" in all four check runs.
