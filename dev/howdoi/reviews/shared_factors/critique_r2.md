# Critique r2: docs/howdoi/shared_factors.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the branch and the
main export). `shared_factors_fit.py` is gone, and nothing outside the review record still names
it.

## Earlier findings, verified by running code on both exports

1. **Saving formula (MUST FIX): fixed.** Lines 263-266 now state the condition, and the block
   prints both halves of it (`True True`). I checked the condition independently on 3,000 random
   structures: d = 2..5, random partitions including non-adjacent groups and groups of three or
   more, and random N, n and r.
   - The condition held in 101 structures, and the formula agreed with `compute_manifold_dim`
     (without minus with `sharing=`) in all 101.
   - The condition failed in 220 structures where the formula is also wrong. Two examples:
     - (6,6,6,6), n=(5,5,5,5), r=(1,5,2,1,1), all modes in one group: saving 8, formula 15.
     - (8,4,4,8,8), n=(5,4,4,5,5), r=(1,5,2,1,2,1), labels (1,0,0,1,1): saving 12, formula 30.
   - The pointer to the first example's lower unshared count is accurate: 69 - 55 = 14, against
     21 from the formula.
2. **`resize` identity test (MUST FIX): fixed.** Lines 241-242 assign `z` once and print
   `False True`. The same call reproduces this independently.
3. **Tied embedding (SHOULD FIX): fixed.** The table row, the frontend passage (lines 513-528) and
   the backend `include_shift=True` check (lines 716-717) all run.
   - I tested on (6,6,6,6) with (0,1,0,1), on (10,10,12) with (0,0,1) and frame stack C=(2,), and
     on (5,5,5,5) with all modes in one group. Each time, `tv_to_t3(..., shared_data=sd)` is tied
     and equals `U`, and with `include_shift=True` it is tied and equals `X + U`.
   - `utv_to_ut3(..., shared_data=usd)` is tied on all three.
   - The plain `u.to_t3()` is untied in every case.
4. **Uniform corewise in the backend (SHOULD FIX): fixed.** The block uses `ut3_corewise_frame`
   and `ufv_masking.ufv_variation_masks`, with no frontend, and it runs on both exports.
5. **Tie cell (SHOULD FIX): fixed.** It is marked ragged and mentions `geom.frame`.
6. **Rename (SHOULD FIX): fixed.** The program is now `shared_factors_when.py`.

CONSIDER items 7 to 10 were taken and the new wording is accurate. I re-ran the changed
`project_ambient` line (now a tie check) and the `retract` wording (manifold only; corewise ties
itself). I accept the writer's reason for keeping the order of "When sharing fits".

## New findings

1. **CONSIDER: line 513 says "`u.to_t3()` gives the T3 of a tied vector with untied factors: its
   group ranks even differ."** The factors are always untied: `has_shared_tucker_factors` is
   `False` on (6,6,6,6) with (0,1,0,1), and on (5,5,5,5) with all modes in one group. But the
   ranks differ only sometimes; they are equal in both of those cases. Suggestion: "here its
   group ranks even differ".
2. **CONSIDER: line 546 runs to about 150 characters**, where the rest of the page wraps at about
   100. This is source formatting only.

VERDICT: SIGN OFF
