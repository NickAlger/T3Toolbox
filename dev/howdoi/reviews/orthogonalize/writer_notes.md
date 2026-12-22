# Writer notes: docs/howdoi/orthogonalize.md (round 1)

## Proposed landing-page entry

**... orthogonalize a Tucker tensor train?** → [Orthogonalizing](orthogonalize.md)

- [put a T3 in left- or right-orthogonal form](orthogonalize.md#left-and-right-orthogonal-forms)
- [orthogonalize around one core, and read the norm off it](orthogonalize.md#orthogonal-relative-to-one-core)
- [get the non-orthogonal core of every relative form from one sweep](orthogonalize.md#every-relative-form-at-once)
- [take one SVD step at one edge, and get that edge's singular values](orthogonalize.md#one-edge-at-a-time)
- [what orthogonalizing does to the ranks](orthogonalize.md#ranks)
- orthogonalize [stacked](orthogonalize.md#stacked-tucker-tensor-trains) or
  [uniform](orthogonalize.md#uniform-tucker-tensor-trains) T3s, or
  [frames](orthogonalize.md#frames)
- do it all with the backend functions, for [ragged](orthogonalize.md#ragged-cores) or
  [uniform](orthogonalize.md#uniform-supercores) data

toctree entry: `orthogonalize`

## Programs

All six need only numpy and t3toolbox: `orthogonalize_t3.py`, `orthogonalize_stacked.py`,
`orthogonalize_uniform.py`, `orthogonalize_frames.py`, `orthogonalize_backend_t3.py`,
`orthogonalize_backend_uniform.py`. No jax, scipy or optax.

## Left out, and why

- `t3_down_svd_tt_core` (backend only, in `t3_orthogonalization.__all__`): it is the T3-SVD's
  TT-to-Tucker step and leaves the remainder on the TT core, so it does not orthogonalize anything;
  `rounding.md` is its home if anywhere.
- `left_orthogonalize_tt_cores(return_variation_cores=True)` and the backend `return_variation_cores`
  flag: they serve the frame-variations construction, not a user orthogonalizing a T3.
- `t3svd_orthogonal_representations` / `ut3svd_...` (the T3-SVD gauge): a frame topic; the
  tangent-vectors page is the place.
- `inner(..., use_orthogonalization=False)` / `norm(...)`: mentioned only as "`x.norm()` does this
  for you"; the arithmetic page covers them.
- `T3Frame.is_consistent`, `random_orthogonal`, frame slack (`up_ranks` vs `down_ranks`): covered on
  the tangent-vectors page.
- jax / `jit`: nothing orthogonalization-specific beyond what checking.md says about float32
  tolerances (linked).

## Surprises (exact calls)

1. `is_left_orthogonal()` says `True` when the boundary TT ranks are not 1, but the center core then
   does not hold the norm (the boundary indices are summed). `s = x + x` (tt_ranks `(2, 6, 4, 2)`):
   `s.orthogonalize_relative_to_tt_core(2).is_left_orthogonal()` is `True`, and
   `np.linalg.norm(y.tt_cores[2])` is not `s.norm()`. None of the orthogonalizations squashes the
   tails (`t3svd` and `norm` do). Shown on the page with the `squash_tails` fix.
2. `t3svd(..., assume_orthogonal=True)` on an input that is not right-orthogonal returns a different
   tensor with no warning, also in safe mode: `x.t3svd(max_tt_ranks=1, assume_orthogonal=True)` vs
   `x.t3svd(max_tt_ranks=1)` for a fresh `randn` x. The docstring says it is not checked; shown on
   the page. Safe mode could check it with `is_right_orthogonal`.
3. The frontend has no single call for the left or right form of a T3 (the backend has
   `t3_left_orthogonalize` / `t3_right_orthogonalize`); users chain
   `down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()`. `left_orthogonalize_tt_cores`
   alone does not give the left form (`is_left_orthogonal()` False), which a user could easily expect.
4. The uniform layer has no `orthogonalize_relative_to_*` and no single SVD steps, frontend or
   backend. (Round 2: `ut3_orthogonal_representations` gives every relative form's non-orthogonal
   core through its variations; the page now uses that.)
5. `T3Frame.orthogonalize` docstring opens with "Orthogonal, minimal-rank representation", but on an
   over-ranked input `t3t.COREWISE.frame(t3t.TuckerTensorTrain.randn((4, 5, 6), (6, 6, 6), (1, 9, 9, 1))).orthogonalize().has_minimal_ranks`
   is `False` (the docstring's later sentence about slack admits this).
6. Docstring nits in `tucker_tensor_train.py`: `down_svd_tucker_core`'s `ii` says "index of TT core
   to SVD" (it is a Tucker core), and its `ss` return says `ss[ii].shape`; `up_svd_tt_core`'s See
   Also lists itself instead of `right_svd_tt_core`.
