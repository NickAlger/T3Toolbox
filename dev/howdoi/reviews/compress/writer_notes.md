# Writer notes: docs/howdoi/compress.md

## Proposed landing-page entry (for docs/howdoi/index.md)

**... compress a dense tensor, or a function sampled on a grid, to a given accuracy?** → [Compressing](compress.md)

- [sample a function on a grid and compress it to a tolerance](compress.md#compress-a-function-sampled-on-a-grid)
- [what compresses well, and what does not](compress.md#smooth-and-rough-data)
- [choose the tolerance, and what the error guarantee is](compress.md#choose-the-accuracy)
- [cap the ranks when memory is the limit](compress.md#cap-the-ranks-instead)
- [save the result, or convert it to uniform](compress.md#after-compressing)
- [compress a stack of arrays](compress.md#stacked-arrays)
- [what to do when the array does not fit in memory](compress.md#when-the-array-does-not-fit-in-memory)
- do it with the [backend functions](compress.md#backend), or compress to a
  [tensor train or a Tucker decomposition instead](compress.md#other-formats)

toctree entry: `compress`

## Programs

- `compress_t3.py`, `compress_stacked.py`, `compress_backend.py`: numpy and
  t3toolbox only. None needs jax, scipy or optax. `compress_t3.py` and `compress_backend.py` write
  `x.npz` in the working directory.

## Departures from the usual layout

- Two table columns (Frontend, Ragged backend), not three: no uniform function decomposes a dense
  array, so the uniform layer appears as the "Go uniform" row and in the sections, not as a column.
- Tangent vectors are not covered: compressing a dense tensor is not a tangent-vector task (the
  nearest one, projecting a dense tensor onto a tangent space, is on tangent_vectors.md).
- Example grid is (20, 21, 22, 23), not the house (10, 11, 12): compression needs a tensor large
  enough for the ratio to mean something, and four modes so that the error visibly exceeds `rtol`
  (at `rtol=1e-8`) while staying inside `sqrt(2d - 1) * rtol`.

## Left out, and why

- Fitting from samples (when the dense array cannot be formed): an area under change; a short
  section points to a later page.
- jax / float32 compression: covered by numpy_jax.md; nothing specific to compression.
- Singular values and the theory of the bound: on rounding.md, linked rather than repeated.
- `sharing=` on t3svd: not part of compressing a dense array (t3svd_dense has no `sharing`).

## Library behaviour that surprised me

- `t3svd_dense(T, rtol=1e-8, max_tt_ranks=4)` on the page's 4-mode function returns Tucker ranks
  (5, 5, 5, 4) with TT ranks (1, 4, 4, 4, 1), and `has_minimal_ranks` is False (Tucker rank 0 is 5
  but its TT core has bonds 1 and 4). The page shows `rank_adjustment_sweep('right_to_left')`
  fixing it, as rounding.md does for `t3svd`.
- A tolerance below the noise or the kink of the data gives a T3 larger than the array:
  `t3svd_dense(T + 1e-3 * noise, rtol=1e-4)` has TT rank 373 and `data_size` 348181 against
  `size` 212520. Not a library issue, but nothing warns; the page shows it.
- No frontend for a plain tensor train or Tucker decomposition from a dense array:
  `dense_ttsvd` / `dense_tucker_svd` are backend-only (frontend spelling for TT is
  `t3svd_dense(T)[0].to_tensor_train()`, on tensor_trains.md).
- No library support for compressing an array too large for memory other than fitting from
  samples (maintainer ruling, r1: the slab-by-slab idea is recorded elsewhere as a feature idea).
- `dense_tucker_svd` and `dense_ttsvd` take `min_ranks`/`max_ranks` (sequences), while
  `dense_t3svd` takes `max_tucker_ranks`/`max_tt_ranks` (scalar or sequence) and no minimum. The page
  uses only `rtol` on the first two.
