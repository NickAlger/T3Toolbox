# Critique, round 2: docs/howdoi/ranks.md

The guard prints "ok" for `check_howdoi.py docs/howdoi/ranks.md` on both exports. I checked every earlier
MUST FIX and SHOULD FIX by running code on both exports. Besides the page's own example I used a d = 4
point with non-minimal ranks, `randn((5, 6, 5, 6), (2, 3, 3, 2), (1, 2, 8, 2, 1))` (minimal TT rank 6),
grown to `(3, 4, 4, 3), (1, 3, 9, 3, 1)`, with seeds 0, 1 and 2.

## Earlier findings

1. **MUST FIX `align_padded` ranks: resolved.** The page and table 2 now use
   `align_padded(*x_old.minimal_ranks)`. On the d = 4 non-minimal point this gives an orthogonal frame
   for every seed on both exports. The backend `tv_align_padded_frame` with the reduced point's ranks
   also gives an orthogonal frame. The new block that shows the wrong and the right call prints
   True / False as stated.
2. **SHOULD FIX "keeps the frame of `x_old`": resolved.** On the d = 4 non-minimal point, every core of
   all four stores has its leading block bitwise equal to the frame of
   `x.t3svd()[0].rank_adjustment_sweep('right_to_left')`, the frontend's own reduction. The base point
   is `x`, for all seeds and on both exports.
3. **MUST FIX uniform widths: resolved.** The text now states the default. The new block passes
   `level_widths=ufv_frame_widths(uw0.N, uw0.n, uw0.r)`. With a different padding (`n=6, r=7`, d = 4)
   the result equals `UNIFORM_MANIFOLD.frame(uw0)` (`nD=6, nU=6, rL=7, rR=7`) and is orthogonal, on
   both exports. The added sentence on the two layers holds: their aligned frames captured the same
   amount of the hint to 4 digits for all three seeds.
4. **SHOULD FIX continuation fallback: resolved.** The new sentence matches the docstring. On seeds 0
   to 3 every rank grows by one on seeds 0 and 2, and only some edges grow on seeds 1 and 3.
5. **SHOULD FIX table links: resolved.** All three cells are linked, and `ut3svd` is in the API
   reference.

The CONSIDER items taken (6 to 9) read correctly. Item 10, keeping the convergence block, is a
reasonable call.

## New findings

1. **CONSIDER: lines 360 and 361 say that "Its stored ranks give a frame that is not orthogonal".**
   That is true on the page's example, but not always. On the d = 4 point above, passing the stored ranks
   `(1, 2, 8, 2, 1)` returned an orthogonal frame for all three seeds. Suggestion: "can give a frame that
   is not orthogonal, without an error". The advice to pass the minimal ranks is right in every case I
   ran.

VERDICT: SIGN OFF
