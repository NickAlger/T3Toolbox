# Critique, round 1: docs/howdoi/orthogonalize.md

The guard prints "ok" on both exports (`t3_main` and `t3_branch`). Every experiment below gave the same
output on both.

## What I checked and found right

These need no change; they are listed so the writer knows they were tested beyond the page's example.

- **Ranks.** The claims hold beyond the page's example. On an over-ranked 4-mode T3,
  `randn((4,5,6,7), (6,6,6,6), (1,9,9,9,1))` with minimal ranks `((4,5,6,6), (1,4,9,6,1))`: the down
  sweep gives Tucker `(4,5,6,6)`; the left form gives TT `(1,4,9,9,1)`, which fixes only the left
  bounds; the right form gives `(1,9,9,6,1)`; `orthogonalize_relative_to_tt_core(1)` and `(2)` give the
  minimal `(1,4,9,6,1)`. No rank ever went up. The ragged sweeps are SVD-based too
  (`linalg.left_svd_pair`, `np.linalg.svd(..., full_matrices=False)`), so "economy SVD" is literally
  true.
- **Norm with boundary TT ranks 2.** I checked this on `x + y` with 4 modes and independent random `x`
  and `y`, not only on `x + x`. The center core's norm is off (3451.9 against the true 3416.5, for
  example), and after `squash_tails` the reading is correct (4 of 4 seeds). The page's statement is
  right.
- **Singular values of one step.** With 4 modes, every `down_svd_tucker_core(i)` on a T3 orthogonal
  relative to Tucker core `i`, and every `left_svd_tt_core(i)` / `right_svd_tt_core(i+1)` on one
  orthogonal relative to that TT core, matches the dense SVD (all True). So does the truncation error
  of `left_svd_tt_core(1, max_rank=2)`, which equals the norm of the discarded values.
- **Stacked inputs.** All four steps raise `ValueError` on a stack with either `atol=0.1` or
  `rtol=0.1`.
- **Frames.** `T3Frame.from_t3(x).allclose(MANIFOLD.frame(x))` is True. `(down, left)` and
  `(down, right)` rebuild `X` and pass the checkers on a 4-mode T3, an over-ranked T3 and a stacked T3.

## Findings

**1. MUST FIX: the uniform cells "none" for "All cores but TT core `k`" and "All cores but Tucker
core `k`" are wrong, and the uniform section's round trip through the ragged layer is the wrong
advice.**

`ut3_orthogonal_representations` provides both relative forms, and so does its ragged twin
`t3_orthogonal_representations`. It is available in the frontend as `t3t.ut3_orthogonal_representations`
and in the backend as `ufv_conversions.ut3_orthogonal_representations`. Its variations hold the
relative form around **every** core at once, from a single sweep:

- `tt_variations[k]` is TT core `k` of the form orthogonal relative to TT core `k`. The T3 is
  `(down, left[:k] + (tt_variations[k],) + right[k+1:])`.
- `tucker_variations[k]` is Tucker core `k` of the form orthogonal relative to Tucker core `k`. The T3
  is `(down[:k] + (tucker_variations[k],) + down[k+1:], left[:k] + (up[k],) + right[k+1:])`.

Evidence. In the ragged layer, `f, v = t3t.t3_orthogonal_representations(x)`. Both reassemblies above
reproduce `X`, and `np.linalg.norm(v.tt_variations[k])` and `np.linalg.norm(v.tucker_variations[k])`
both equal `np.linalg.norm(X)`. This holds for every `k`, on shapes `(10,11,12)` and `(5,6,7,8)` and on
the over-ranked `(4,5,6,7)` / `(1,9,9,9,1)`. In the uniform layer, with
`uf, uv = t3t.ut3_orthogonal_representations(ux)`, every `uv.data[1][k]` and `uv.data[0][k]` has norm
`‖X‖`. The singular values of `uv.data[0][k]` equal the dense mode-`k` singular values for every `k`.
The backend `ufv_conversions.ut3_orthogonal_representations(t3_to_ut3(x.data))[1][1][0]` has norm `‖X‖`.

The present uniform advice, `UniformTuckerTensorTrain.from_t3(ux.to_t3().orthogonalize_relative_to_tt_core(1))`,
leaves the uniform layer. It cannot run under `jit`, and it needs `to_t3`.

Suggestion:
- Put `ut3_orthogonal_representations(x)` in the two uniform cells, with a note such as
  "variations `[1][k]` / `[0][k]`".
- In the ragged columns, name `t3_orthogonal_representations` as the way to get all `d` relative forms
  for the cost of one sweep. That is what a reader wants when they need the norm or the edge singular
  values at many cores.
- Replace the uniform round trip with a short block that reads the norm off `uv` (or `vd`).
- Keep "none" for the truncating single SVD step. No public uniform step exists: `ut3_svd` has only the
  private `_ut3svd_step`. But say that the singular values at every edge are one SVD of a variation core
  away. The Tucker case is verified above.

The glossary's entry "orthogonal representation" ("variations (which include the base-point term)")
is the link target for this.

**2. SHOULD FIX: the `assume_orthogonal=True` warning says when the result is wrong too broadly, and
the check it recommends is not sufficient.** (Lines 274–276 of the page.)

I reproduced this from scratch. I used 3 seeds, the shapes `(10,11,12)` / `(1,3,2,1)` and
`(5,6,7,8)` / `(1,3,4,3,1)`, and compared `x.t3svd(..., assume_orthogonal=True)` against `x.t3svd(...)`
on a fresh `randn` `x`. The result, case by case:

- **No truncation:** the tensor is still exact (`np.allclose(a.to_dense(), X)` is True in 6 of 6 cases).
  But the output is **not left-orthogonal** (`a.is_left_orthogonal()` is False in 6 of 6), which
  breaks the guarantee the page states 150 lines earlier ("returns the left-orthogonal form too").
  The returned singular values are also not the tensor's (False in 6 of 6).
- **Truncation with `max_tt_ranks=2`:** the error is larger than that of the optimal sweep. Seed 2
  with 4 modes gives 0.767 against 0.083.
- **Truncation with `rtol=0.1`:** the chosen ranks differ. For example `((3,4,2),(1,3,2,1))` against
  `((2,2,1),(1,2,1,1))`. The error can come out larger or smaller.
- **Down-orthogonal Tucker cores only, or a left-orthogonal input:** the same pattern.
- **The uniform layer:** `ux.t3svd(max_tt_ranks=1, assume_orthogonal=True)` also differs from
  `ux.t3svd(max_tt_ranks=1)`.

The check is not sufficient when the boundary TT ranks are not 1. `t3svd` squashes the tails before
its sweep (`backend/t3_svd.py`: `tt_squash_tails`, then the skipped orthogonalization), and squashing
sums away the last core's right-orthogonality. I took `s = x + y` with 4 modes and boundary ranks
`(2, …, 2)`, and set `sr = s.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()`. Then
`sr.is_right_orthogonal()` is True. Yet `sr.t3svd(max_tt_ranks=2, assume_orthogonal=True)` has
relative error 0.4202 against the optimal 0.4155, and 0.4590 against 0.4403 on the next seed. Its
singular values without truncation also differ (False in 4 of 4 seeds). So "check with
`is_right_orthogonal` first" passes an input that is wrong for this purpose. This is the same
boundary-rank theme as the norm caveat earlier on the page.

Suggestion: say exactly what goes wrong. Without truncation the tensor is kept, but the output is not
left-orthogonal and the singular values are not the tensor's; with truncation the result is not the
optimal one. One extra `print(c_full.is_left_orthogonal())` would show the first point. Make the
check `is_right_orthogonal()` **and** boundary TT ranks 1, or tell the reader to `squash_tails`
before orthogonalizing. Keep the neutral tone: the docstring says the claim is not checked.

**3. SHOULD FIX: the answer paragraph's last sentence is unqualified and vague (lines 11–12).**

"That core then carries everything: its norm is the norm of the tensor, and an SVD of it gives the
singular values of the tensor at that edge."

- It holds only with boundary TT ranks 1, which the page establishes later. The reader who reads only
  the top gets the false version.
- "that edge" is ambiguous: a TT core has three edges. I verified on 4 modes that all three work for
  a TT core orthogonal relative to itself. The left unfolding gives edge `k+1`, the right unfolding
  gives edge `k`, and the mode-`k` matricization gives the Tucker edge:
  `x.orthogonalize_relative_to_tt_core(i).up_svd_tt_core(i)[1]` equals the dense mode-`i` singular
  values for every `i`.

Suggestion: "... an SVD of it gives the tensor's singular values at each of its edges (when the
boundary TT ranks are 1; see below)". Optionally, add the `up_svd_tt_core` case to the "One edge at a
time" paragraph, which now names only the Tucker step and `left_svd_tt_core`.

**4. CONSIDER: the ragged frontend function `t3t.t3_orthogonal_representations(x)` is not on the page.**
The "All four forms at once" row gives only `T3Frame.from_t3` / `frame.orthogonalize()`. Finding 1
will probably bring it in. If it does, add it to the API reference.

**5. CONSIDER: the Frames block builds `xr` by hand.** It writes
`TuckerTensorTrain(frame.down_tucker_cores, frame.right_tt_cores)`, which is exactly
[`frame.to_t3()`](#t3toolbox.frame_variations_format.T3Frame.to_t3), documented as "reconstructed in
right-canonical form". Using the method, or naming it in a clause, teaches the reader the API.

## Length and balance

At about 590 lines including a long API reference, the page is proportionate. I would cut no section.
Finding 1 should shorten the uniform section rather than lengthen it.

VERDICT: REVISE
