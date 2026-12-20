# "How do I ...?" page ideas

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

Working list for step 6 (brainstorm and choose). Status as of 2026-12-04.

The contributor page, `docs/contributor/howdoi_pages.md`, was validated on 2026-12-04 by two fresh
agents who had only that page as instruction (stacking, then contractions). Nick: the page is at
the right balance; adding more to it would reduce variance at the cost of bias, so add sparingly.

## Written and signed off (2026-12-04)

- do arithmetic with Tucker tensor trains? (`arithmetic.md`)
- round a Tucker tensor train with t3svd? (`rounding.md`)
- work with stacked objects? (`stacking.md`)
- convert between ragged and uniform representations? (`ragged_uniform.md`; T3s, tangent
  objects, weights)

## Wave 1 of step 7 (writer and critic pairs), 2026-12-04

- create a T3, read it back, and save it? (`create.md`; items 1 and 2)
- work with tangent vectors? (`tangent_vectors.md`; item 3)
- check a result against the dense tensor, and compare two objects? (`checking.md`; item 18)

All three signed off by their critics; the exchanges are in `dev/howdoi/reviews/<page>/`. Nick
confirmed the mathematics of the passages flagged to him (project versus project oblique, the
retraction's quadratic error, not expanding a distance into norms and inner products).

Nick signed off all three on 2026-12-04; committed to `howdoi-docs`.

## Wave 2 of step 7 (six pairs), 2026-12-04: all six signed off by Nick and committed

- `marginals.md`: sum, average or marginalize over modes, or integrate against weights? (item 20)
- `outside_tools.md`: hand a T3 or a tangent vector to an outside tool? (item 19, the flattening
  and pytree half; no gradients)
- `ranks.md`: change the ranks of a T3? (items 7 and 30)
- `numpy_jax.md`: use NumPy or JAX arrays, and jit-compile my code? (item 4; no `jax.grad`)
- `orthogonalize.md`: orthogonalize a T3? (item 5)
- `tensor_trains.md`: move between tensor trains and T3s, or port code from another tensor-train
  library? (item 22)

## Wave 3 of step 7 (seven pairs), 2026-12-04/05: all seven signed off by Nick and committed

- `weights.md`: weight a T3 or a tangent vector? (item 6)
- `safety.md`: turn the numerical safety checks on and off? (item 8)
- `shared_factors.md`: use shared Tucker factors? (item 9, the half that needs no fitting)
- `modes.md`: take some of the modes, reverse them, or join two T3s? (item 21)
- `errors.md`: fix a shape or rank error? (item 23)
- `compress.md`: compress a dense tensor or a sampled function to an accuracy? (item 24)
- `reproducible.md`: make my results reproducible? (item 31; short)

Nick's rulings on the rest (2026-12-04):

- 26 (own jit function on uniform T3s) and 27 (a backend function for both NumPy and JAX): hold
  until after Part 2, in case that changes them.
- 29 (batched SVD helpers): more of a contributor document; defer for consideration after Part 2;
  it may not take the form of a how-do-I page.
- 25 (memory and cost): defer until after Part 2.
- 15 (contractions): leave for now; pick it up from the draft in `dev/howdoi/drafts/` after Part 1.

## Follow-ups owed to the refactor

- **`ragged_uniform.md`: add packing and unpacking of per-mode vectors** (`PackedVectors`,
  `backend/packing.py`) once that API is stable in the graded-messages refactor (Nick,
  2026-12-04). It was left out because the API differs between `main` and the refactor head and
  is still changing (K6, the seed-route slice, P17).
- **Library behaviours the writers turned up**: `dev/howdoi/LIBRARY_FINDINGS.md`. Look into them
  after Part 2 of the refactor; possibly part of the proposed Part 3 (Nick, 2026-12-04).
- **`shared_factors.md`: add fitting with shared factors after Part 2** (Nick, 2026-12-04:
  "fitting is a big reason to do the sharing"). The page written in wave 3 covers making shared
  T3s, ranks, and the shared geometry's tangent operations, and leaves fitting out because the
  fitting layer is being reworked.
- **`weights.md`: re-add weights built from singular values** when the Grasedyck-Kramer ideas
  are revisited (Nick, 2026-12-04). How singular-value weights interact with the gauge is an
  under-developed area he has not thought through, so the material was removed from the page.
  The full earlier page, with that material, is kept in
  `dev/howdoi/drafts/weights_singular_values/`; the related open design question (a guard on
  reciprocal weights) is in `LIBRARY_FINDINGS.md`.
- Wiring owed once the refactor allows edits outside `docs/howdoi/`: run the drift guard in CI,
  link the landing page from `docs/index.rst` and the contributor page from
  `docs/contributor_guide.rst` (and drop their `orphan` marks).

## Brainstorm (step 6)

Nick (2026-12-04): likes all of 1 to 10. Notes of his are marked "Nick:".

Can be written now (the API is the same on `main` and the refactor head, or nearly):

1. create a Tucker tensor train (random, zeros, from a dense array, from a tensor train, from a
   canonical decomposition, from a vector) and read it back (dense, vector, cores, shape, ranks)?
2. save and load? (could fold into 1)
3. work with tangent vectors: make a frame, project a T3 or a dense tensor onto the tangent
   space, gauge, retract, transport?
4. use NumPy or JAX: switch backends, `jit`, `grad`, float32 versus float64, what cannot be
   `vmap`ped?
5. orthogonalize a Tucker tensor train (left, right, relative to a core) and check
   orthogonality?
6. weight a T3 or a tangent vector (edge weights, weighted norms and inner products)?
7. change the ranks of a T3 (pad with `resize`, truncate, minimal ranks, count parameters with
   `manifold_dim`)?
8. turn the numerical safety checks on and off, and know what each operation checks?
9. use shared Tucker factors? (Nick; the `share` / `t3svd(sharing=)` half can be written now, the
   fitting half waits)
10. differentiate a function of a T3 (a Riemannian gradient from `jax.grad` plus a projection)?
    Nick: make clear that derivatives of the sampling functions should come from the built-in
    machinery, not from a user's own `grad`; and illustrate the subtlety of where the stack axes
    land when `grad` is composed with stacked T3s.

Wait for the refactor (the sampling and fitting API is changing; P17 at the earliest):

11. sample a Tucker tensor train (entries, applies, probes)? Nick: in principle merged with 16
    (plain sampling is jetted sampling at order zero), but users may see them as different tasks;
    decide when we get there.
12. fit a Tucker tensor train to samples (entries, applies, probes)? (Nick: needed eventually)
13. compute the objective, gradient, and Hessian vector products for the sampling least squares
    fits? (Nick)
14. tune a fit: residual weights, regularization, validation data, rank continuation, the exact
    Hessian, minibatch optimizers, verbose output and timing? (probably several pages) Nick: one
    of the two biggest; needs dedicated thought, with Nick in the loop.
15. compute grouped and jetted contractions? (Nick.) **Drafted** by the second validation run and
    held in `dev/howdoi/drafts/contractions/` until the refactor's P17 slice; see the README there
    for what is owed (examples with unusual group lengths). `jet_contract` exists only on the
    refactor branch.
16. sample derivatives of a T3 (Taylor jets, `order=`)?
17. minimize my own objective over fixed-rank T3s? (also waits on
    `dev/OPEN_QUESTION_extension_surface.md`) Nick: the other of the two biggest; needs dedicated
    thought, with Nick in the loop.

## More ideas, from three agent surveys (frontend API, backend, users), 2026-12-04

"Found by" says which surveys raised it; two or three is a signal.

**Nick's rulings (2026-12-04): he likes all of 18 to 32.**

- 24 stays a page of its own, so it is easy to find at the top level.
- 25 will grow greatly with the performance part of the graded-messages refactor (Part 2).
- 30 merges into 7.
- **The differentiation theme: 10, 17 and 28.** These three share a theme (derivatives: of the
  user's own functions, of the sampling functions through the built-in machinery, of inner
  products with respect to the cores). Backburner until after Part 2 of the refactor, then assess
  them together and more thoroughly. Nick's notes on 10 (use the built-in machinery for sampling
  derivatives; the stack-axis subtlety with `grad`) carry over.
- 31: merge into 4 or keep separate, undecided (Nick is ambivalent).
- 32: defer to the end of the refactor.
- 14 and 17 are the biggest and need Nick in the loop (noted above).

Can be written now:

18. check a result against the dense tensor, and compare two objects? `to_dense` plus `einsum`
    oracles, `allclose` versus `corewise_equal`, why `==` and `hash` raise, tolerances in float32
    and float64, the residual checkers. (users, frontend, backend)
19. hand a T3 or a tangent vector to an outside tool (scipy, optax, a linear solver)? `to_vector`
    / `from_vector`, `data_size`, `.data` as a pytree, the coordinate dot product versus the
    Hilbert-Schmidt one. The flattening can be written now; where the gradient comes from waits
    with 12 and 17. Includes "a T3 as a trainable parameter in my own jax model". (frontend,
    backend, users)
20. sum, average or marginalize over modes, or integrate against quadrature weights?
    `x.sum(axis=...)`, rank-1 weight T3s with `*` or `t3m`. Uniform has the full sum only.
    (users, frontend)
21. take some of the modes, reverse the mode order, or join two T3s end to end? `segment`,
    `concatenate`, `reverse`. (users, frontend)
22. move between tensor trains and T3s, or port code from another tensor-train library? Core
    shape conventions (the Tucker core is `(n, N)`), boundary ranks, `from_tensor_train` /
    `to_tensor_train`, `from_canonical`, the backend `tt_*` functions, a dictionary of terms.
    (users, backend)
23. fix a shape or rank error? `validate`, `structure`, `core_shapes`, reading the signature
    shape comments, the common causes. (users)
24. compress a dense tensor, or a function sampled on a grid, to a given accuracy?
    `t3svd_dense`, compression ratio, error check. Overlaps 1 and `rounding.md`; the goal is the
    new part. (users)
25. estimate memory and cost before I run? `data_size`, `manifold_dim`, padding overhead, rank
    growth. Overlaps 7. (users)
26. write my own jit-compiled function on uniform T3s (and stop jit from recompiling)? Raw
    supercores with host-numpy masks, the masking helpers, the cache key. Turns
    `docs/uniform_backend_jit_recipe.md` into a task page. (backend, users)
27. write a backend function that runs on both NumPy and JAX? `common.get_backend`,
    `tree_contains_jax`, the scan helpers. For people extending the backend. (backend)
28. get the gradient and Hessian of an inner product with respect to the cores, without autodiff?
    `t3_inner_product_corewise_transpose` and friends. Could feed 10 or 17 instead. (backend)
29. take batched truncated, pad-safe or damped SVDs of my own stacked matrices? `linalg.*`.
    (backend)
30. grow the ranks of a point and keep a valid frame? The padded-frame functions. Overlaps 7
    and 14. (backend)
31. make my results reproducible? Seeding, BLAS and float32 differences. Short. (users)
32. upgrade my code to a new release? An index over the release notes' upgrade sections. Changes
    again after the refactor. (users)

Scope to add to earlier items (functions the surveys found that fit an existing item):

- 1: `to_tensor_train`, `from_canonical`, `size`, `data_size`, `core_shapes`, `structure`, `copy`,
  `dense_t3svd`.
- 2: `save` / `load` on frames, variations, tangents and the uniform classes; the backend
  `save_core_families`, `ut3_save`, `ufv_save`.
- 3: `to_t3`, `normalized`, `zeros_like`, `unit`, `tangent_space_dimension`,
  `T3Frame.random_orthogonal`, `randn_like`, `project_oblique`, `t3_orthogonal_representations`,
  `fv_zero_point_frame`.
- 4: `to_jax`, `to_numpy`, `contains_jax`, `tree_block_until_ready` for timing.
- 5: the per-core SVD steps, `orthogonalize_relative_to_tucker_core` / `_tt_core`,
  `T3Frame.orthogonalize`, `orthogonality_residual`, the `tt_*_orthogonalize` functions.
- 6: `t3svd_orthogonal_representations`, `reciprocal`, `sqrt`, `concatenate`, `kronecker`,
  the consistency checks.
- 7: `oversampled_ranks`, `continuation_ranks`, `rank_adjustment_sweep`,
  `edge_condition_numbers`, `ut3_pad_ranks`.
- 8: `set_default_safety`, `is_tracing`, `effective_rtol`, `frames_equal`.
- 9: `t3_sharing_residual`, `has_shared_tucker_factors`, `groups_to_labels`.
- 10: `MANIFOLD.project_ambient` on a dense gradient and its `method=` choice.
- 15: `contract` and `GroupLengths` exist on `main`, so the grouped half could be written now;
  only `jet_contract` waits.
- `stacking.md`: the backend tree utilities (`tree_zip`, `apply_func_to_leaf_subtrees`,
  `trees_have_same_structure`) are not on it.
- `arithmetic.md`: `t3_broadcast_to_common_stack` is not on it.
