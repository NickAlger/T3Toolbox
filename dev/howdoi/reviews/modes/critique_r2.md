# Critique r2: docs/howdoi/modes.md

The guard prints "ok" in all four check runs (the t3toolbox and tttt environments, each against
the main and branch exports). The page is 638 lines with seven programs.

## Earlier findings, checked again by running code on both exports

1. **The stacked uniform join: fixed.** I ran the page's supercore join on three stack shapes:
   unstacked, `(2,)` and `(2, 3)`. In each case `x` had gappy masks (a `ut3_add`, then
   `ut3_squash_tails`) and padded TT rank 6, and `y` had padded TT rank 2. After `ut3_pad_ranks`
   brought both to common `n` and `r`, the join equals the per-element outer product computed
   densely. Without the padding, `np.concatenate` raises `ValueError`. The section is right, and
   so is the ragged route, now marked unstacked only.
2. **The index range of the uniform slice: fixed.** The table cell and the lead-in now say
   `0 <= a < b <= d`. In round 1 the slice was right on that range, both stacked and gappy.
3. **The false sentence: fixed.** The new sentence ("fits only next to a piece with the same TT
   rank at the joint") matches `t3_concatenate`, which checks only the rank at each joint.
4. **Length: fixed.** The page went from 687 to 638 lines, with the cuts asked for. It gained
   the stacked join and the wrapped frontend slice, which a reader with a stacked uniform T3
   needs. The rest is worth its space.
5. to 7. **The three CONSIDERs: all taken.** I ran the wrapped frontend slice
   (`UniformTuckerTensorTrain(..., UT3Masks(...))`) on a stack of 4: `uss.tt_ranks[:, 0]` is
   `[3 2 1]`, as the page prints.

## New findings

8. **CONSIDER: two small points in the join lead-in, "Uniform supercores", lines 465-468.**
   - "nothing checks this" reads as covering the padded sizes too. But `np.concatenate` raises if
     `N`, `n` or `r` differ; only the TT ranks at the joint go unchecked. Suggestion: "...and so
     must the TT ranks at the joint, which nothing checks."
   - The lead-in says how to pad `n` and `r` but not `N`. Suggestion: add "and `N` with
     `t3_to_ut3(..., N=)`, or `np.pad` on the last axis of the Tucker supercore".

VERDICT: SIGN OFF
