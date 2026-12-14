# Writer notes: docs/howdoi/shared_factors.md

## Proposed landing-page entry

```markdown
**... use shared Tucker factors?** → [Shared factors](shared_factors.md)

- [tie the factors of several modes into one](shared_factors.md#enter-the-shared-format)
- [round a shared T3 and read the group spectrum](shared_factors.md#round-and-read-the-group-spectrum)
- [find minimal ranks and grow the ranks without untying](shared_factors.md#ranks-with-shared-factors)
- [decide whether sharing fits your tensor](shared_factors.md#when-sharing-fits)
- [make, project and retract tied tangent vectors](shared_factors.md#tangent-vectors)
- do the same with [stacked T3s](shared_factors.md#stacked-tucker-tensor-trains) or
  [uniform T3s](shared_factors.md#uniform-tucker-tensor-trains)
- do it all with the backend functions, for [T3s](shared_factors.md#ragged-cores),
  [tangent vectors](shared_factors.md#ragged-frames-and-variations) or
  [uniform data](shared_factors.md#uniform-supercores-and-frames)
```

toctree entry: `shared_factors`

## Programs

Eight programs, all numpy + t3toolbox only (none needs jax, scipy or optax):
shared_factors_t3.py, shared_factors_when.py, shared_factors_stacked.py,
shared_factors_uniform.py, shared_factors_tangent.py, shared_factors_backend_t3.py,
shared_factors_backend_tangent.py, shared_factors_backend_uniform.py.

## Left out, and why

- Fitting with a shared geometry (`newton_cg`, `LocalModel`, the exact Hessian, the tied lift
  `fv_tied_lift_factors` / `fv_tied_ambient_directions`, `SharedGeometry.precompute`): the
  fitting layer is being reworked. One line in the page says an optimizer takes the shared
  geometry, with a link to `docs/sharing.md#optimizing-over-shared-factors`.
- Weights with sharing (`T3Weights.from_t3svd(x, sharing=)`, `has_shared_tucker_weights`, the
  `UT3Weights` twins): a separate topic, covered in `docs/sharing.md` (Scope) and
  `docs/weighting.md`; the See also line names it.
- `fv_aligned_padded_frame(..., sharing=)` and the uniform padded frames with sharing: the page
  names `T3Frame.padded(..., sharing=)` in one line and links to ranks.md, which covers padded
  frames.
- The `SharedFrameData` fields other than `svd_s`, and the helpers `canonical_groups`,
  `nontrivial_groups`, `groups_to_labels`, `SharedGeometry.groups` / `shared_frame_data`: internal
  to the geometry; a user of this task does not need them.
- jit/vmap of a `SharedGeometry` (it is a zero-leaf pytree): a topic for the jax pages.

## Library behaviour that surprised me

1. `x.has_shared_tucker_factors(sharing)` raises `ValueError` instead of returning `False` when
   the Tucker ranks differ within a group
   (`TuckerTensorTrain.randn((10, 10, 12), (3, 4, 2), (1, 2, 2, 1)).has_shared_tucker_factors((0, 0, 1))`).
   The docstring says so. Shown on the page.
2. `x.minimal_ranks` / `x.has_minimal_ranks` ignore sharing, so a T3 at shared-minimal ranks
   reports `has_minimal_ranks == False` (`x.share((0, 0, 1), max_tucker_ranks=3)` on
   `randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1))` gives `((2, 3, 2), ...) False`). There is no
   `sharing=` on the property. Shown on the page, with `get_minimal_ranks(..., sharing=)` as the fix.
3. Plain `t3svd()`, `rank_adjustment_sweep()`, `resize()` and `MANIFOLD.retract` on a shared T3
   untie it with no warning (expected, but a trap). Shown.
4. `shared_manifold(sharing).frame(y)` on an untied `y` silently averages the factors, so the
   frame's point differs from `y` (`geom.frame(y).to_t3().allclose(y)` is `False`). Documented in
   the docstring; shown on the page.
5. A shared tangent's `u.tangent_space_dimension` is the unshared dimension (69), not the shared
   one (55, = `manifold_dim(x.structure, sharing=)`, confirmed by the rank of 100 random tied
   vectors). Shown.
6. The backend `t3svd(x, sharing=...)` on untied data changes the tensor without an error (the
   backend is check-free by design). Shown.
7. `fv_share_tucker_variations_corewise(g, groups)` given manifold-frame variations (whose Tucker
   variations differ in shape within a group) fails with a bare numpy broadcast error. The uniform
   twin, given uniform manifold variations, runs silently because the padded shapes agree. Both
   are misuse (they want corewise variations), but neither says so.
8. `u.to_t3()` (and `include_shift=True`) of a tied vector gives a T3 with untied factors whose
   group ranks even differ ((5, 6, 4) on the page's example), so `has_shared_tucker_factors`
   raises on it. `T3Tangent.to_t3` has no `shared_data` argument; the tied embedding is reachable
   only through the backend `tv_to_t3(..., shared_data=geom.shared_frame_data(frame))`. Shown.
9. The uniform layer has no `share`, `resize` or `continuation_ranks`; there is no frontend
   function to tie nearly-tied factors (only the backend `t3_tie_tucker_factors`).
