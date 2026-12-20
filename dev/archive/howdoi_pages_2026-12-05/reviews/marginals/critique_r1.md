# Critique r1: docs/howdoi/marginals.md

The guard prints "ok" on both exports. The page is the right length for the task. The weighted-sum
and probability-table sections are the most useful parts. Each claim below was checked by running
it against both exports, on a 5-mode T3 (shape `(5, 7, 4, 6, 3)`, seed 1) and on stacked inputs, as
well as on the page's own example.

## Findings

1. **MUST FIX: "the value of the padding does not matter" is false on the released library.**
   Line 376 (uniform backend). The sentence holds for finite padding but not for `nan` or `inf`. A
   reader who builds the padded weights with `np.empty`, or fills them with `nan` as a sentinel, gets
   a silently wrong integral on main:
   ```
   P = np.full((d, N), fill); P[i, :len(w)] = w for each mode
   ut3_full_sum((ux.data[0] * P[:, None, :],) + ux.data[1:])  vs  einsum
   fill=7.0  -> main True,  branch True
   fill=nan  -> main False, branch True
   fill=inf  -> main False, branch True
   ```
   This is because main masks by multiplying (`0 * nan = nan`), while the branch selects the padding
   away. Suggestion: write "pad the weights with zeros (any finite value works)", or simply "padded
   with zeros", and drop the claim. The code already uses `np.zeros`.

2. **SHOULD FIX: the uniform weighting snippet works only for this example's sizes, and fails on a
   stacked uniform T3.** Lines 395 to 398. `np.zeros((3, 12))` hard-codes `d` and `N`, so a reader
   who copies it into their own code must notice and change both numbers. `padded[:, None, :]`
   broadcasts only when the supercore has no stack axes:
   ```
   uxs = UniformTuckerTensorTrain.from_t3(TuckerTensorTrain.randn(..., stack_shape=(4,)))
   uxs.data[0].shape                       -> (3, 4, 5, 12)
   uxs.data[0] * np.zeros((3, 12))[:, None, :]
   -> ValueError: operands could not be broadcast together with shapes (3,4,5,12) (3,1,12)
   ```
   The ragged spelling `B * w` does broadcast over a stack, and the page says so (line 214), so a
   reader will expect the uniform one to broadcast too. Suggestion: take the sizes from the data
   (`d, N = x[0].shape[0], x[0].shape[-1]`), and reshape so the weights broadcast over any stack.
   For example,
   `x[0] * padded.reshape((d,) + (1,) * (x[0].ndim - 2) + (N,))`, with a comment that says the
   weights broadcast over the stack and the rank axis. Alternatively, say plainly that the snippet is
   for an unstacked supercore. The table's uniform cell in "Weight each mode" should match whichever
   you choose.

3. **SHOULD FIX: the Mean cell in the Frontend column uses `x.size`, which a uniform T3 does not
   have.** The table marks "ragged only" on the rows where the frontend differs, and the Mean row
   carries no such mark, so it reads as if it applies to uniform objects too. On both exports:
   ```
   ux.sum() / ux.size  -> AttributeError: 'UniformTuckerTensorTrain' object has no attribute 'size'
   ```
   `math.prod(x.shape)` works in both layers, and the page already uses `math.prod` on line 98. Per
   the guide's rule "one spelling for all layers", use `x.sum() / math.prod(x.shape)` in the table.
   In the Averages section, either use the same spelling or add a word noting that `size` is ragged
   only. (The partial mean `x.sum(axis=1) / ...` is ragged only in any case, as the note under the
   table says.)

4. **CONSIDER: give `x.inner(W)` its backend twins in the table.** The "Integral against weights"
   row lists `x.inner(W)` in the Frontend column, but the backend columns list only "weight, then
   sum". The backend has the inner product in both layers, and both match the dense `einsum` on the
   5-mode example on both exports: `t3_linalg.t3_inner_product(x, W)` (True) and
   `ut3_linalg.ut3_inner(x, W)` (True; this is what `UniformTuckerTensorTrain.inner` calls). Adding
   them is cheap, and it tells a backend-only user that this route exists. That user would still have
   to build `W` (there is no backend `from_canonical`), so weighting then summing stays the simpler
   backend route. Leaving the route out is defensible; a one-line mention is better.

5. **CONSIDER: the Frontend cells in "Weight each mode" and the tangent row read as if they cover
   uniform objects.** "Scale the Tucker cores" has no uniform frontend spelling: a uniform-frontend
   reader has to go through `to_t3` or the backend supercores, and the page shows only `ux.inner(uW)`
   for that reader. The tangent row says `u.to_t3()`, while a `UT3Tangent` has `to_ut3` (or
   `to_t3tangent`) and no `to_t3`. The note under the table fixes the tangent case, but a reader of
   only the table, who the guide says is common, misses it. Suggestion: put "(ragged; uniform: via
   `to_t3`)" in the weighting cell and "(`u.to_ut3()` for a uniform tangent)" in the tangent cell.
   The note under the table can then be shortened.

6. **CONSIDER: per-element weights on a stack.** The stacked section shows one set of weights shared
   by every element. A reader with a different weight vector per element needs
   `B * w[..., None, :]` with `w` of shape `C + (N,)`. I checked this on both exports, with
   `stack_shape=(4,)`, against `einsum('sijk,si,sj,sk->s', ...)`: it gives True. One clause after
   "Scaling the Tucker cores broadcasts the weights over the stack" would cover it.

7. **CONSIDER: wording on line 71.** The sentence says the result "inherits its ranks from the cores
   that remain, and some may now be larger than the new shape needs". In the example, mode 0's Tucker
   rank 3 drops to 2 because it is bounded by the merged TT rank, not by the mode size 10, so "than
   the new shape needs" points the reader the wrong way. "Some may no longer be minimal" is accurate
   and shorter. On the 5-mode example, `x.sum(axis=(1, 3))` gives Tucker ranks (2, 2, 2) and TT ranks
   (1, 3, 2, 1) on both exports.

## The writer's two questions

**Weighting by hand on the Tucker cores.** This is correct and is the right thing to teach. No
function in either export scales a mode's index axis. Edge weights (`T3Weights`) weight the rank
edges and are rightly left out. The ragged spelling is correct for unstacked and stacked inputs, and
with per-element weights (finding 6). The uniform spelling is correct when the padding is finite and
the supercore is unstacked (findings 1 and 2). Writer note 5, which suggests a helper such as
`t3_scale_modes`, is worth passing to the maintainers.

**`ut3_full_sum`.** Keep it. No change is requested.

- It is the only backend spelling of the uniform full sum, and `UniformTuckerTensorTrain.sum`
  delegates to it in both exports, so the frontend route carries the same exposure to the refactor.
- Its signature and result agree between the exports, including on stacked input (`uxs.sum().shape
  == (4,)`).
- On the branch it checks that the layout is uniform and names `t3_operations.t3_sum` as the ragged
  twin.
- The alternative outside the sampling modules, `ut3_inner(x, ut3_ones(...))`, is worse: it
  orthogonalizes, and it carries the unsquashed-input caveat of `ut3_inner`.
- If the refactor renames or moves the function, the guard's link and run checks will fail, and that
  failure is the prompt to update the page.

The page's present wording is right: a link and the argument tuple, with nothing about how it is
implemented. Do not add "it is `apply` with all-ones vectors": that ties the page to the area under
change for no gain to the reader. The flag in `writer_notes.md` is enough for the maintainers.

## Checked and fine

- Both exports agree on every point below.
- Negative and tuple axes work, including on a 5-mode T3: `x.sum(axis=(1, -2))` matches
  `X.sum(axis=(1, 3))`.
- On a stack, `axis` counts modes: `xs.sum(axis=-1)` has stack shape (4,) and shape (10, 11).
- `x.sum()` returns `numpy.float64` unstacked and an array of the stack's shape when stacked.
- A tangent vector's `to_t3` doubles the ranks, including the case 2n > N: Tucker ranks (3, 3, 3)
  become (6, 6, 6) at shape (3, 4, 3). The boundary TT ranks stay 1.
- `xs * W` and `xs.inner(W)` raise `ValueError` when the stack shapes differ.
- The partial sum on a uniform T3 raises `NotImplementedError`.
- The uniform `*` takes a scalar only, so marking `x * W` "ragged only" is right.
- `from_canonical` with four terms gives the mixture as stated.
- The six programs need only numpy and t3toolbox.

VERDICT: REVISE
