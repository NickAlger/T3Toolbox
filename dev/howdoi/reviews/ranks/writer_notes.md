# Writer notes: docs/howdoi/ranks.md

## Proposed landing-page entry

**... change the ranks of a Tucker tensor train?** → [Ranks](ranks.md)

- [raise the ranks without changing the tensor](ranks.md#raise-the-ranks), or
  [change the mode sizes](ranks.md#change-the-mode-sizes)
- [lower them (and why not with `resize`)](ranks.md#lower-the-ranks)
- [choose ranks: minimal ranks, cost, and which ranks to raise next](ranks.md#choose-the-ranks)
- [raise the ranks of a uniform T3, or only its padding](ranks.md#uniform-tucker-tensor-trains)
- [build a frame at the grown point for tangent vectors](ranks.md#frames-for-a-grown-point), and
  [align its new directions with a tensor](ranks.md#align-the-new-directions-with-a-tensor)
- do it all with the backend functions, for [T3s](ranks.md#ragged-cores) or
  [frames](ranks.md#ragged-frame-data)

toctree entry: `ranks`

## Programs

Eight, one per column/topic: `ranks_t3`, `ranks_uniform`, `ranks_frames`, `ranks_uniform_frames`,
`ranks_backend_t3`, `ranks_backend_frames`, `ranks_backend_uniform`, `ranks_backend_uniform_frames`.
All need only numpy and t3toolbox (no jax, scipy or optax). Guard: ok on both exports.

## Left out, and why

- Rank continuation inside a fit: `newton_cg(padded_from=...)`, `g0_reference='cone'`, the
  `padded_*` / `cone_*` options, `optimizers.padded_start`. Fitting layer, under change; one
  pointer to `rank_continuation.md`.
- `use_jit` and `timing` of the alignment loops (jax; a later page).
- `sharing=` on `resize`, `continuation_ranks`, the padded frames: one sentence and a link to
  `sharing.md`.
- `continuation_ranks` options (`tau`, `n_chunk`, `kappa_guard`, `rtol`/`atol`) beyond `max_grow`:
  `rank_continuation.md` has the table; linked.
- `compute_raw_sweep_ranks`, `compute_orthogonal_representation_ranks`, `frame_has_minimal_ranks`,
  `normalize_max_ranks`, `ufv_compact_frame`: bookkeeping used inside rounding and the frame
  machinery, not something a user changing ranks reaches for. The critic may disagree on
  `compute_raw_sweep_ranks` (it predicts the ranks a capped `t3svd` returns).
- Stacked padded frames (they work: `T3Frame.padded` on a stacked `x_old` gives a stacked
  orthogonal frame), and per-element target ranks on the uniform frames: not shown.

## Surprises (none called a bug)

1. `TuckerTensorTrain.zeros((10, 11, 12), (0, 0, 0), (1, 0, 0, 1)).has_minimal_ranks` is `False`;
   its `minimal_ranks` is `((0, 0, 0), (1, 0, 0, 0))` -- the last boundary TT rank comes out 0
   while the first stays 1. The library uses exactly this T3 as "the zero tensor" for padded frames.
2. `resize` to smaller ranks silently truncates the cores (the docstring says so), which loses
   much more than `t3svd` (relative error 0.21 for `x.resize(x.shape, (2, 5, 2), (1, 3, 2, 1))`
   on the page's `x`, against 0.06 for `x.t3svd(max_tucker_ranks=(2, 5, 2))`, whose ranks are
   even smaller). The name gives no hint; the page shows it.
3. `continuation_ranks(tau=100)` on the page's smooth `y` returns `((4, 4, 4), (1, 4, 4, 1))`:
   every rank grows, although a larger `tau` is documented to grow fewer edges. This is the
   documented fallback (nothing passes the test, so everything is bumped), but it reads as the
   opposite of the knob's meaning.
4. The ragged aligned frame is a module function, `frame_variations_format.fv_aligned_padded_frame`,
   not re-exported from `t3toolbox` and not a `T3Frame` static method beside `T3Frame.padded`
   (same for the uniform twin).
5. The signature comment of the frontend `ufv_aligned_padded_frame` gives `level_widths` as
   `(WU, WD, WL, WR)`; `ufv_frame_widths` and the backend give `(WD, WU, WL, WR)`.
6. No uniform `resize` and no uniform `continuation_ranks` (deliberate per `rank_continuation.md`);
   raising uniform ranks is a round trip through ragged, shown on the page.

## For the critic, first

The frames section (`#frames-for-a-grown-point`) and its backend twins: is this the right depth for
a how-do-I reader, and are the claims about what `T3Frame.padded` keeps (old frame bitwise in the
leading slots) and what the aligned frame does stated correctly?

## Added in round 1

7. `T3Tangent.align_padded` given the stored (non-minimal) ranks of `x_old` returns a frame that is
   not orthogonal, with no error. Exact call (seeds 0 to 3, both exports): `x_big =
   x.resize(x.shape, (3, 5, 2), (1, 3, 5, 1))` for a minimal `x` at `((3, 5, 2), (1, 3, 2, 1))`;
   `v = MANIFOLD.project_ambient(T3Frame.padded(x_big, (4, 6, 3), (1, 4, 5, 1)), hint)`;
   `v.align_padded(x_big.tucker_ranks, x_big.tt_ranks)[0].is_orthogonal()` is `False`, while
   `v.align_padded(*x_big.minimal_ranks)` gives `True`. `T3Frame.padded` reduces `x_old` to minimal
   ranks, so the old block has the minimal ranks; `align_padded` takes the old ranks unchecked.
   The page teaches `*x_old.minimal_ranks` and shows the wrong call.
8. `ufv_aligned_padded_frame` compacts by default to the widths of the grown point padded to its own
   ranks, not to `x_old`'s padding; a grown point kept at wider padding needs `level_widths=`.
