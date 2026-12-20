# Critique, round 2: docs/howdoi/orthogonalize.md

The guard prints "ok" on both exports (`t3_main` and `t3_branch`). Every check below gave the same
output on both.

## Round 1 findings, verified by running code

I ran each check on three shapes (`(10,11,12)`, `(5,6,7,8)`, and the over-ranked
`(4,5,6,7)` / `(1,9,9,9,1)`), with 2 seeds each.

**1. MUST FIX (uniform relative forms): resolved.**
- `t3t.ut3_orthogonal_representations(ux)` gives Tucker variation `k` with norm `‖X‖`. Its SVD gives
  the dense mode-`k` singular values followed by zeros, as the new text says. This holds for every
  `k`, including modes whose rank is below the padded size.
- The left unfolding of `tt_variations[k]` gives the singular values at TT edge `k+1` (all True).
- On a stacked uniform T3 (`stack_shape=(2,)`), the norms of `tt_variations[2]` equal `xs.norm()` per
  element.
- The new sentence "these variations are not `x` but `2d` copies of it" is true:
  `T3Tangent(*t3_orthogonal_representations(x)).to_dense()` equals `2*d*X` in 6 of 6 cases.
- The ragged reassemblies and the backend uniform block, which runs on the non-minimal `(1,6,6,1)`
  input, are run by the guard.

**2. SHOULD FIX (`assume_orthogonal`): resolved.**
- The section now says exactly what goes wrong. It shows the lossless call keeping the tensor while
  its output is not left-orthogonal.
- It shows the boundary-rank-2 failure and the fix of squashing first.
- I also checked that the new sufficient condition holds. On every case above, a right form with
  boundary TT ranks 1 under `assume_orthogonal=True` matches the plain `t3svd`, both with
  `max_tt_ranks=2` and with `rtol=0.1` (the same ranks and the same tensor).

**3. SHOULD FIX (answer sentence): resolved.**
- The sentence now has the boundary-rank-1 qualifier and says "at each of its edges".
- The new `right_svd_tt_core(1)` and `up_svd_tt_core(1)` lines are run by the guard. My round-1 check
  on 4 modes covered every core.

**4 and 5 (CONSIDER): done.**

## New or changed passages

The following passages were re-tested above and found correct:
- the new table row;
- "Every relative form at once";
- the uniform section's variations block;
- both backend blocks.

No new findings.

VERDICT: SIGN OFF
