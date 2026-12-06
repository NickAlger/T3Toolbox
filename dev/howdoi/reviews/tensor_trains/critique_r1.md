# Critique, round 1: docs/howdoi/tensor_trains.md

The guard prints `ok` on both exports (released and branch). Scratch checks were run on both; every
result below was the same on both.

## What was verified and holds

These were checked against a dense einsum on inputs other than the page's, and are right:

- TT core layout `(r_i, n_i, r_{i+1})` and Tucker core `(n_i, N_i)`. A 4-mode T3 built from `N x n` factors
  transposed matched `einsum('aib,bjc,ckd,dle,wi,xj,yk,zl->wxyz', ...)`. A non-square factor left
  untransposed raises; a square one passes silently and gives a different tensor. The warning is right
  and belongs on the page.
- Boundary ranks: for `d = 2, 4, 5` with `r_0, r_d` from 2 to 4, `from_tensor_train(...).to_dense()`
  equals the sum over both boundary indices, and `squash_tails` keeps the tensor and makes both
  boundary ranks 1.
- **Tensor ring recipe**: matches the trace einsum for `d = 2, 4, 5` and `r_0 = 2, 3, 4` (for example `d = 5`,
  ranks `(4, 2, 3, 2, 2, 4)` gives `((3, 4, 5, 6, 2), (1, 3, 12, 8, 2, 1))`, `True`). It belongs on the
  page: a ring silently giving the wrong tensor is exactly the wart a porting user meets. See 7 for
  one edge.
- Mode order: `reverse` and `tt_reverse` on 4 modes equal `transpose(3, 2, 1, 0)`.
- `G.transpose(1, 0, 2)` for `(N, r_left, r_right)` cores: right.
- Lossless `t3svd` after `from_tensor_train`: Tucker ranks `<= min(N_i, r_i r_{i+1})`, `has_minimal_ranks`
  True (4-mode example: `(2, 4, 5, 2)` from TT ranks `(1, 2, 3, 2, 1)`).
- Stacks: `from_tensor_train`, `to_tensor_train`, `squash_tails`, `tt_reverse`, `tt_squash_tails`,
  `tt_left_orthogonalize` all keep a `(2, 3)` stack.
- `tt_right_orthogonalize`: every core but the first is right-orthogonal (4 modes).
- `tt_change_core_shapes` truncates: `(1, 1, 2, 1, 1)` gives cores `(1,3,1), (1,4,2), (2,5,1), (1,2,1)`.
- `from_canonical` with `(R, N_i)` factors on 4 modes matches `einsum('ai,aj,ak,al->ijkl')`.
- **`tt_zipper_tangent_left_to_right` / `_right_to_left`**: the prose is right. Against central finite
  differences, with `dB` nonzero and a stack of 2 directions, on 4 modes, every one of the `d + 1`
  outputs matches; the stack axis leads (`(2, r, r')`). It is not part of the sampling layer under
  change (only `tv_`/`fv_`/`sharing`/`t3_linalg` use it, and the function is identical in both exports).
  Whether it belongs: see 6.
- The uniform raw data `(tucker_supercore, tt_supercore, shape, masks)` and `x[3][1]` as the TT masks.
- The "Here / Usually" table: every row agrees with `docs/glossary.md` and `docs/user_guide.rst`
  (which call a T3 an "extended tensor train, ETT"). No library is named; "many libraries store a
  factor matrix as N x n" is suitably general.

## Findings

1. **SHOULD FIX: the backend-only user cannot round a plain tensor train from this page.** The plain-TT
   table (line 49) says "Round: none; convert to a T3, `t3svd`, convert back" and links to the
   *frontend* section. No backend code on the page rounds with a tolerance (the backend T3 section runs
   only a lossless `t3svd`). Put the spelling in the cell and run it in "Backend: plain tensor trains":

   ```python
   rounded, _, _ = t3_svd.t3svd(t3_conversions.t3_from_tensor_train(tt), rtol=1e-10)
   tt_rounded = t3_conversions.t3_to_tensor_train(rounded)
   ```

   On the page's `tt` this gives `[(1, 10, 3), (3, 11, 2), (2, 12, 1)]` on both exports. Showing it on a
   sum (`tt` concatenated with itself, or `t3_add`) would make it a real rounding.

2. **SHOULD FIX: the frontend has a dense TT-SVD, `TuckerTensorTrain.t3svd_dense`.** `writer_notes.md`
   says "the frontend has no TT-SVD of a dense array", and the frontend program imports
   `t3_svd.dense_ttsvd`, and the Frontend cell for "From a Tucker decomposition" uses it. A frontend
   spelling exists and is no longer:

   ```python
   c, _, _ = t3t.TuckerTensorTrain.t3svd_dense(C)
   y = t3t.TuckerTensorTrain(tuple(a.T for a in A), c.to_tensor_train())
   print(y.ranks, np.allclose(y.to_dense(), T))   # ((3, 4, 2), (1, 3, 2, 1)) True, both exports
   ```

   Use it in the Frontend column and the frontend program (keep `dense_ttsvd` for the backend). In the
   plain-TT table's TT-SVD row, also give the frontend route
   `TuckerTensorTrain.t3svd_dense(T)[0].to_tensor_train()` (on a 4-mode random `T` it returns the same
   core shapes as `dense_ttsvd(T)`, `(1,3,3), (3,4,12), (12,5,6), (6,6,1)`), since a frontend user porting
   TT-SVD code will look for it here.

3. **SHOULD FIX: the uniform conversion to a tensor train fails on a stacked uniform T3.** Table line 24
   (`t3_to_tensor_train(ut3_to_t3(x))`), lines 33–34 (`x.to_t3().to_tensor_train()`) and the uniform
   section present these without qualification. On a uniform T3 with `stack_shape=(2,)`:
   `ux.to_t3().to_tensor_train()` raises `AttributeError: 'tuple' object has no attribute
   'to_tensor_train'`, and `t3_conversions.t3_to_tensor_train(ut3_conversions.ut3_to_t3(ux.data))`
   raises `ValueError: setting an array element with a sequence...`, because `to_t3` returns a tuple of
   unstacked T3s for a stacked input (as `ragged_uniform.md` says). Restacking works on both exports:
   `t3t.TuckerTensorTrain.stack(ux.to_t3()).to_tensor_train()` and
   `t3_to_tensor_train(t3_operations.t3_stack(ut3_to_t3(x)))` both give
   `[(2, 1, 4, 2), (2, 2, 5, 3), (2, 3, 6, 1)]`, matching the dense tensor. Either give the restacking
   spelling, or say "unstacked" and link to `ragged_uniform.md#stacked-tucker-tensor-trains`.

4. **SHOULD FIX: the untruncated `dense_ttsvd` output needs a sentence.** Lines 542–550 print
   `[(1, 10, 10), (10, 11, 12), (12, 12, 1)]` for a tensor whose TT ranks are `(1, 3, 2, 1)`, with no
   comment. A reader porting TT-SVD code expects the ranks to be revealed. Say that without truncation
   every singular value is kept, zeros included, so the ranks are the full unfolding ranks. Also, the
   truncated call uses `max_ranks=(1, 3, 2, 1)`, which presumes the ranks are known; `rtol=1e-10` is
   what a reader would actually write, and gives the same cores on both exports.

5. **SHOULD FIX: unlinked API names in the tables and the note under them.** The guide asks for every
   cell to link to the API reference. Rows "From a Tucker decomposition" and "To a Tucker decomposition"
   have no links at all (`dense_ttsvd`, `from_tensor_train`, `to_dense`, `t3_to_dense`, `t3_to_ut3`,
   `ut3_to_t3`); "Reverse the mode order" leaves `tt_reverse` unlinked in the ragged backend cell; and
   `u.to_t3()` on line 35 should link to `t3toolbox.manifold.T3Tangent.to_t3` (it exists in both
   exports).

6. **CONSIDER: cut the `tt_zipper_tangent` code block, keep its table row.** It is correct (see above),
   but it is the most specialized thing on a page about converting and porting, it takes about 20
   lines, and its check (with `dB = 0`) shows half of what the function does. A table row plus one
   sentence ("the derivative of all `d + 1` partial contractions along directions `dA`, `dB` for the two
   trains, with a leading stack axis for several directions") gives the reader who needs it the name;
   the docstring does the rest. If you keep the block, it is right as it stands.

7. **CONSIDER: say the ring recipe needs `d >= 2`.** With one core the slice uses the same core twice
   and silently gives the wrong tensor (`d = 1`, `r_0 = 2`: `False`). A one-mode ring is rare; a
   parenthesis is enough.

8. **CONSIDER: rename the heading "Tensor trains" (line 174).** On a page where everything is about
   tensor trains, the frontend section's heading does not tell the reader it is the frontend ragged
   T3 section; the sibling pages use "Tucker tensor trains" for it. "Tucker tensor trains" (with the
   table's column link updated) would match.

9. **CONSIDER: fix `writer_notes.md`.** Its "frontend has no TT-SVD" note is wrong (finding 2); the
   other surprises (square factor passing silently; ring cores summed, not traced; the `t3svd` argument
   order; the stale "See Also" names in `dense_tucker_svd` / `dense_ttsvd`; `tt_right_orthogonalize`
   without a docstring) are accurate and worth passing on.

Length and balance: about 630 lines, reasonable for six programs. Findings 1–4 add a few lines each;
finding 6 would take back about 20.

VERDICT: REVISE
