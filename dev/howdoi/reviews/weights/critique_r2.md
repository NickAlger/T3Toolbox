# Critique r2: docs/howdoi/weights.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the branch and the
released export). Every experiment below gave the same result on both exports.

## Round-1 findings, re-verified by running code

1. Frame section: done. With the plain singular values, `np.isclose(u2.weighted_norm(sw),
   u.weighted_norm(sw))` prints `False`. The added sentence about the reciprocal is right: the gap
   on the page's example is 7.8e-9, and up to 2e-2 when only the down family is weighted.
2. Gauge: done. The weights and the cores now come from one `t3svd` call in the intro, the
   table's first row, "Singular values as weights", the stacked section, both uniform sections and
   both backend sections. The padded example pads the rounded `xr`. The sums-and-products section
   now uses random weights, which is right for an identity that holds for any weights.
3. Vacuous checks: done. Every frontend T3 and uniform weighted-norm or weighted-inner comparison
   passes `atol=0`. The backend `isclose` calls without `atol=0` compare numbers of size 1e-1 to
   1e20, so they are meaningful.
4. Zero singular values: done. The `x + x` block prints `(6, 10, 4) True` and `(3, 5, 2) True`.
   See finding 7 for its wording and for the claim it bears on.
5. Vocabulary: done. The unfolding statement is still right: I re-checked every edge on 3, 4 and 5
   modes with non-minimal inputs, as in round 1.
6. Kronecker cells: done. `ut3_kronecker_weights` is now called, and the mask gives
   `[6, 15, 4]` = (3·2, 5·3, 2·2).

## New finding

### 7. SHOULD FIX: the reciprocal depends only on the tensor only when no zero singular value is kept

Lines 155-157 say that on the rounded cores "the weighted norm depends only on the tensor". I
tested it as asked. I built several representations of one tensor: a random non-orthogonal regauge
of every Tucker and TT edge; `x.reverse().reverse()`; `x.resize(...)` with every internal rank
raised by one; `x + 0*y`; and `0.5*(x + x)`. I used 3 and 4 modes, minimal and non-minimal input
ranks ((4,5,6,7) Tucker ranks with TT ranks (1,2,3,2,1)), and seeds 0-2. For each, I compared
`t3_weighted_norm(zr, f(σ))` (with `zr, σ` from one `z.t3svd()`) with the value for `x`:

| weights `f(σ)` | lossless `t3svd()` | `t3svd(rtol=1e-10)` |
|---|---|---|
| `σ` | equal (≤ 4e-14) for every representation | equal (≤ 4e-14) |
| `sqrt(σ)` | equal (≤ 2e-14) | equal (≤ 2e-14) |
| `1/σ` | equal for regauge and reverse; **`resize` and `x + 0*y` raise `LinAlgError: SVD did not converge`; `0.5*(x + x)` is off by a factor 1e82 to 1e170** | equal (≤ 2e-14) for every representation |

Why it holds, and the exact condition. With distinct nonzero singular values, the `t3svd` cores are
fixed by the tensor up to a sign on each basis vector. A diagonal weight commutes with a sign flip,
so then any weights, even random ones, give a number that depends only on the tensor. I checked
this: random weights on the rounded cores of four representations gave one value. With repeated
singular values, the basis inside a repeated block is arbitrary. Weights that are a function of σ
are constant on that block, so they still commute (checked on a tensor whose singular values are
all `(1, 1)`). Arbitrary weights then differ (243, 184, 66, 88). The claim fails only on a zero or
round-off-small singular value that the lossless call keeps. Its basis vector is arbitrary. `σ`
and `sqrt(σ)` multiply it by about 0, so no harm. `1/σ` multiplies it by `inf` or 1e13+. Exact
zeros come from a zero-padded input (`resize`, `x + 0*y`):

```
xp = x.resize((10, 11, 12), (4, 6, 3), (1, 4, 3, 1))
zr, a, b = xp.t3svd()                 # ranks stay (4, 6, 3), (1, 4, 3, 1); minimum σ = 0.0
t3t.t3_weighted_norm(zr, t3t.T3Weights(a, b).reciprocal())   # LinAlgError: SVD did not converge
xp.t3svd(rtol=1e-10)[0].ranks         # ((3, 5, 2), (1, 3, 2, 1))
```

Suggestion: qualify the sentence at line 156, for example: "On those cores the weighted norm
depends only on the tensor, for the singular values and their powers, provided no zero singular
value is kept, which the reciprocal needs (below)." Then reword line 222. "Keeps rank that is
redundant only numerically" misdescribes `x + x`, whose extra rank is exactly redundant (round-off
makes its singular values small rather than zero). A zero-padded input gives exact zeros, and then
the weighted norm raises instead of returning a huge number. Something like: "A lossless `t3svd`
keeps redundant rank, with singular values that are zero (a zero-padded input) or round-off small
(`x + x`). Their reciprocals are infinite or huge, and the weighted norm raises or is meaningless.
Round with a tolerance before taking the reciprocal." The existing `x + x` block can stay as it is.

## Other statements about which representation weights belong to (all checked, all correct)

- Uniform: the `ut3svd` cores give the same `absorb` dense result as the ragged `t3svd` cores, and
  the weighted norms and inner products agree at `atol=0`. Re-running `from_ut3svd` on a uniform T3
  that is already in the `t3svd` gauge, padded or not, gives weights that fit its cores (line 568
  agrees at `atol=0`).
- The uniform tangent comparison (line 593) pairs the uniform `t3svd` frame with the ragged `t3svd`
  frame of the unrounded `x`. Both are `t3svd` frames, so the two agree with the plain singular
  values too (checked in round 1), not only with the reciprocal.
- Backend: `t3_orthogonal_representations(x, already_left_orthogonal=True)` on the `t3svd` output is
  what `t3svd_orthogonal_representations` does (source checked).
- Sums and products (lines 250-251): the identity holds for any weights; the sentence that
  concatenated singular values are not those of the sum is correct.

## Agreement with docs/weighting.md

The page now disagrees with `docs/weighting.md`'s first example, and the page is right.
weighting.md says `W = from_t3svd(x)  # the singular values of x (unmodified)` and absorbs `W` and
its reciprocal into the unrounded `x`. writer_notes.md reports this to the maintainers, which is the
right place; no change to the page. Everything else agrees with weighting.md: which leg each family
of the metric goes on, `left = tt[:-1]` and `right = tt[1:]`, the frame stack `C` rule, `reciprocal`
guarding the padding, and `from_ut3svd(ux, n=ux.n, r=ux.r)` for a train padded above.

VERDICT: REVISE
