# Critique, round 2: docs/howdoi/tensor_trains.md

The guard prints `ok` on both exports. I re-checked every round-1 SHOULD FIX by running code on both exports,
using inputs other than the page's (4 modes; stacks `()`, `(2,)` and `(2, 3)`). Every result was the same on
both exports.

## Round-1 findings, verified

1. **Round a plain TT in the backend: fixed.** "Round through a T3" runs `t3_add` → `t3svd(rtol=1e-10)` →
   `t3_to_tensor_train`. On 4 modes with TT ranks `(1, 2, 3, 2, 1)`, the sum rounds back to
   `[(1,4,2), (2,5,3), (3,6,2), (2,3,1)]` and matches `2 * T`. The table cell gives the spelling.
2. **Frontend TT-SVD: fixed.** The frontend Tucker conversion uses `t3svd_dense(C)` + `to_tensor_train()`.
   On 4 modes with a `(2, 3, 4, 2)` core it matches the dense Tucker einsum. `tensor_trains_t3.py` now
   imports only numpy and t3toolbox. The plain-TT table gives the frontend route.
3. **Stacked uniform to a TT: fixed.** Both restacking spellings,
   `TuckerTensorTrain.stack(ux.to_t3()).to_tensor_train()` and
   `t3_to_tensor_train(t3_stack(ut3_to_t3(x)))`, give the right shapes and match the dense tensor for
   stacks `(2,)` and `(2, 3)` (`TuckerTensorTrain.stack` handles the nested tree). New stacked blocks run
   both.
4. **Untruncated `dense_ttsvd`: fixed.** The added sentence is right. `rtol=1e-10` recovers the true ranks
   on the page's input and on 4 modes (`[(1,4,2), (2,5,3), (3,6,2), (2,3,1)]`).
5. **Links: fixed.** The Tucker rows, `tt_reverse`, `t3_to_ut3` / `ut3_to_t3` / `t3_stack` and `u.to_t3()`
   are linked; the guard resolves them on both exports.

The CONSIDER items were taken as suggested: the zipper-tangent block is now a sentence, the ring recipe
says it needs at least two cores, and the heading is "Tucker tensor trains".

## New passages, tested

- "`t3_to_ut3` made the boundary ranks 1 on the way in": true on 4 modes with boundary ranks 3 and 4.
  The masks give `[1, 2, 3, 2, 1]`, the dense tensor is unchanged, and the frontend `from_t3` agrees.
  It is also true per element for a `(2,)` stack (`[1, 2, 3, 1]` for each element).
- `ut3_add` then `ut3_squash_tails` keeps `2 * T` for stacks `()`, `(2,)` and `(2, 3)`.
- The anchor `arithmetic.md#uniform-supercores` exists.

No new findings.

VERDICT: SIGN OFF
