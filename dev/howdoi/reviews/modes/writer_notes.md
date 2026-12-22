# Writer notes: docs/howdoi/modes.md

## Proposed landing-page entry

**... take some of the modes of a T3, reverse their order, or join two T3s?** → [Modes](modes.md)

- [take a run of consecutive modes (a segment), and what it represents](modes.md#take-some-of-the-modes)
- [join T3s end to end: the outer product](modes.md#join-t3s-end-to-end)
- [split a T3 and join it again](modes.md#split-and-join-again)
- [reverse the mode order](modes.md#reverse-the-mode-order)
- [permute, insert, restrict or fix a mode](modes.md#other-changes-to-the-modes)
- do the same with [stacked T3s](modes.md#stacked-tucker-tensor-trains),
  [uniform T3s](modes.md#uniform-tucker-tensor-trains) or
  [tangent vectors](modes.md#tangent-vectors)
- do it all with the backend functions, for [T3s](modes.md#backend-tucker-tensor-trains) or
  [tangent vectors](modes.md#backend-tangent-vectors)

toctree entry: `modes`

## Programs

`modes_t3.py` (includes the stacked subsection), `modes_uniform.py`, `modes_tangent.py`, `modes_backend_t3.py`,
`modes_backend_uniform.py`, `modes_backend_tangent.py`, `modes_backend_uniform_tangent.py`.
All need numpy and t3toolbox only (no jax, scipy or optax). All four check runs print "ok".

## Left out, and why

- Fixing an index with the sampling operations (`entries` / `probe`): area under change. The page
  fixes an index by slicing the Tucker core to one column and summing over the mode, which
  needs no sampling operation.
- `jax.jit` of the uniform supercore slice: verified it works (static slices, host masks), but
  not shown; no jax program for one sentence.
- Segment / concatenate of tangent vectors: no such operation; the table says "convert to a T3
  first".
- Weights: one sentence and one line of code (`T3Weights.reverse`), per the guide.

## Library behaviour that surprised me

1. `UniformTuckerTensorTrain.from_t3(s)` and `t3_to_ut3(s)` default to `squash_tails=True`, so
   converting a segment with boundary TT ranks `(3, ..., 1)` gives a uniform T3 with
   `tt_ranks == [1 2 1]`: the open bond is summed away and the piece no longer joins back. Shown on
   the page, with `squash_tails=False` as the fix.
2. `T3Tangent.reverse()` and `UT3Tangent.reverse()` return a vector that is not gauged
   (`MANIFOLD.randn(MANIFOLD.frame(x)).reverse().is_gauged()` is `False`, gauge residual ~0.16), so
   `MANIFOLD.norm` raises in safe mode. The docstrings say nothing about the gauge. Shown on the
   page, with `project_oblique` as the fix.
3. `UT3Tangent.reverse` docstring: "Will commute with `to_dense` ... once the doubled-rank conversion
   lands". It already commutes (checked on both exports).
4. `T3Weights.concatenate` / `T3FrameWeights.concatenate` (per-edge direct sum, the weights of
   `x + y`) share a name with `TuckerTensorTrain.concatenate` (mode concatenation). Noted on the
   page in one clause.
5. `x.segment(1, 10)` on a 3-mode T3 silently clamps to modes 1..2 (slice semantics), while
   `x.segment(5, 10)` raises `ValueError: Empty TuckerTensorTrain not supported.` rather than the
   "segment with length < 1" message.
6. The frontend `segment(start, stop)` requires both arguments; the backend `t3_segment` accepts
   `None` for either.
7. The `t3_concatenate` error message names the pieces `x` and `y` even for a list of many pieces.
8. `T3Frame.reverse()` of the frame at `x` is `allclose` to, but not `corewise_equal` to,
   `MANIFOLD.frame(x.reverse())`.
9. No reverse function for ragged T3 data or ragged variations in the backend (the frontend inlines
   `(x[0][::-1], tt_reverse(x[1]))`); no uniform `segment` / `concatenate` in any layer; no
   `reverse` on `UT3Weights` / `UT3FrameWeights` (documented in `docs/weighting.md`).
