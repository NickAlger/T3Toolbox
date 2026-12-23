# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## What the how-do-I work owed after Part 1 (as written 2026-12-05)

_From `dev/howdoi/README.md`, lines 46 to 74; now at `dev/archive/howdoi_pages_2026-12-05/README.md`._

**Note, 2026-12-20:** The order it gives ("after Part 2", "before the matcher arc") no longer holds; each page now waits on the unit named in this page's table.


- Fix the silent wrong answers and the high-priority items in `LIBRARY_FINDINGS.md` ("The promoted
  set"). Pages that demonstrate one will then fail the guard: that is the prompt to update them
  (the stopgap passages are listed in that file under "To undo on the pages").
- Pick up the contractions page from `drafts/contractions/` (add examples with unusual group
  lengths).
- Write the pages that waited on the sampling and fitting API (items 11, 12, 13, 14, 16 in
  `PAGE_IDEAS.md`); add packing of per-mode vectors to `ragged_uniform.md`.

**When planning Part 2 (performance):**

- Raise the traced-masks idea (`IDEA_traced_masks_for_part2.md`).

**After Part 2:**

- The differentiation theme: items 10, 17 and 28, assessed together.
- Items 25 (memory and cost), 26 (own jit function on uniform T3s), 27 (a backend function for
  both NumPy and JAX), and 29 (the SVD helpers, probably a contributor document).
- Add fitting to `shared_factors.md`.
- The rest of `LIBRARY_FINDINGS.md`, possibly as Part 3.

**When the Grasedyck-Kramer ideas are revisited:**

- Re-add weights built from singular values to `weights.md` (the earlier page is in
  `drafts/weights_singular_values/`), and settle the open design question on a guard for
  reciprocal weights.

**At the end of the refactor:** item 32 (upgrading between releases).

---

## Page ideas: follow-ups, the brainstorm and the agent surveys (2026-12-04)

_From `dev/howdoi/PAGE_IDEAS.md`, lines 61 to 211; now at `dev/archive/howdoi_pages_2026-12-05/PAGE_IDEAS.md`._

##### Follow-ups owed to the refactor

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

##### Brainstorm (step 6)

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

##### More ideas, from three agent surveys (frontend API, backend, users), 2026-12-04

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

---

## The how-do-I pages in the old roadmap (§3)

_From `dev/refactor/08_ROADMAP.md`, lines 423 to 562; now at `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`._

##### 3. The how-do-I pages, continued

###### Purpose

Task-oriented documentation: each page answers one question ("How do I ...?") and shows the task in every cell of the
layer grid {ragged, uniform} × {T3, tangent vector} × {frontend, backend}, with code that runs, so the backend-only
user is served as well as the frontend user. A drift guard re-runs every page, so a documented example cannot rot
silently. Twenty pages (15,143 lines, 145 generated programs) were written and signed off by Nick on 2026-12-04 and
early 2026-12-05, and merged into `graded-messages` at `8530f679`. Areas that were changing (sampling, jets, fitting,
packing, `jax.grad`) were left off on purpose, so pages are owed as those areas settle. The writing also produced the
findings of §1.

###### What is already decided

Nick's rulings of 2026-12-04, as recorded by Claude in `dev/howdoi/PAGE_IDEAS.md` and `README.md` (mostly
paraphrased; firmness not recorded unless said):

- The contributor guide `docs/contributor/howdoi_pages.md` is at the right balance; add to it sparingly (more would
  "reduce variance at the cost of bias").
- The pages become a top-level category of the documentation: in the top bar and near the start of the landing page,
  and linked from the project `README.md` (Nick, 2026-12-05). The landing page is grouped in five sections (Nick
  agreed; done), a sixth, "Sample and fit", when those pages exist.
- Page 15 (contractions) is picked up from its draft after Part 1, with examples of unusual group lengths (a multi-axis
  group, an empty group) added; "the page is otherwise good".
- Packing of per-mode vectors goes into `ragged_uniform.md` "once that API is stable".
- Fitting goes into `shared_factors.md` after Part 2 ("fitting is a big reason to do the sharing").
- Pages 26 and 27 hold until after Part 2 "in case that changes them"; 25 waits for Part 2 (it "will grow greatly");
  29 is deferred and may become a contributor document; the differentiation theme (10, 17, 28) waits until after Part 2
  and is assessed together; 14 and 17 "need Nick in the loop"; 32 waits for the end of the refactor.
- Singular-value weights stay off `weights.md` until the Grasedyck-Kramer ideas are revisited (an area "he has not
  thought through").
- No new algorithms on a page: a page documents what the library does; a new method is a feature idea (from his
  ruling on slab compression: "a little much for a documentation page ... more like a new feature").
- The scope rule that kept sampling, fitting, jets, packing and `jax.grad` off the pages cannot be traced to his words
  (writers cite a session brief not in the repository).

###### Inputs: the map of `dev/howdoi/` (it stays live)

| Path | What it is |
|---|---|
| `dev/howdoi/README.md` | The map and what is owed at each milestone (several sentences made untrue by the merge; listed below) |
| `dev/howdoi/PAGE_IDEAS.md` | The 32 page ideas, Nick's rulings, the waves, follow-ups owed |
| `dev/howdoi/LIBRARY_FINDINGS.md` | About 125 library behaviours found while writing; the schedule; the promoted set (§1) |
| `dev/howdoi/FEATURE_IDEAS.md` | One idea: compress a too-large dense array slab by slab |
| `dev/howdoi/IDEA_traced_masks_for_part2.md` | Nick's idea for Part 2 (§4e) |
| `dev/howdoi/wiring/README.md` | The nine-step plan to put the pages in the navigation, the README and CI |
| `dev/howdoi/wiring/NOTE_for_refactor_handoff.md` | Four pointers meant for the old handoff; never copied there |
| `dev/howdoi/wiring/test_howdoi.py` | Draft pytest wrapper of the guard, one test per page (to copy to `tests/`) |
| `dev/howdoi/drafts/` | Held drafts: `contractions/` (finished page plus 3 programs; refactor-only API), `weights_singular_values/` (the page before that material was cut; maths not checked by Nick), `slab_compression/` (the feature idea's program); `README.md` says why |
| `dev/howdoi/reviews/` | One folder per page (writer notes, critiques, responses), the two scouts (`jit_recompile_scout.md`, `gauge_requirements_scout.md`), the consistency pass, fixes and critique |
| `docs/howdoi/*.md`, `docs/howdoi/index.md` | The 20 pages and the landing page (marked `orphan`) |
| `docs/howdoi/check_howdoi.py` | The drift guard: runs each program, compares printed output, checks programs equal the page, links and anchors; about 3 to 4 minutes for all pages on one core; not in CI |
| `docs/contributor/howdoi_pages.md` | How to write a page (marked `orphan`) |
| `examples/howdoi/*.py` | 145 programs generated from the pages by the guard; never edited by hand |

###### The items

**Owed by milestone** (`dev/howdoi/README.md` lines 28-68, survey 24 §5.5):

1. **Now (possible since the merge): wire the pages in.** The wiring plan's steps, with their state:
   - step 1, `docs/index.rst` main toctree: insert `howdoi/index` third (optionally `html_theme_options =
     {'header_links_before_dropdown': 8}` in `docs/conf.py`, not test-built): not done;
   - step 2, remove `orphan: true` from `docs/howdoi/index.md` and `docs/contributor/howdoi_pages.md`: not done;
   - step 3, `docs/contributor_guide.rst`: add `contributor/howdoi_pages` after `contributor/doctest_style`: not done;
   - steps 4 and 5, short sidebar names and five groups on the landing page: done;
   - step 6, a teaser of six questions in `docs/index.rst` before installation: not done;
   - step 7, a "How do I ...?" section in `README.md` with absolute URLs (it is the PyPI description), only after
     the pages are on `main` and deployed: not done;
   - step 8, copy `wiring/test_howdoi.py` to `tests/test_howdoi.py` and run `check_howdoi.py` in CI's examples job
     (the one with scipy and optax): not done;
   - step 9, housekeeping: mention the pages, the guard and the contributor page in `CLAUDE.md` (routing rule and
     testing section): not done.
2. **Now: re-run the guard on `graded-messages`.** The last run (02:19 on 2026-12-05) predates K7 and that day's
   fixes, which changed printed behaviour: `8cea63d9` (uniform `corewise_equal` reads real slots), `ba58cc4a`
   (`allclose` defaults), `d8bc281f` (`UNIFORM_COREWISE.project` returns the given frame; zero padding in `retract` and
   `to_ut3`), `402ee628` and `6ade2284` (uniform `randn` padding). Any page printing these may now fail.
3. **After Part 1, before the matcher arc:** after the §1 fixes, update the pages whose guard fails, and remove the
   stopgaps (§1a).
4. **After Part 1:** adopt the contractions draft (page 15) with the unusual-group-length examples; check first
   whether `jet_contract`, `GroupLengths`, `affine_jet`, `over_orders` and `x.apply(..., order=)` as drafted on 12-04
   survived K5 to K7.
5. **After Part 1** (the sampling and fitting interface is final after P17): write the pages that waited for it,
   items 11 (sample a T3: entries, applies, probes; maybe merged with 16), 12 (fit a T3 to samples), 13 (objective,
   gradient, Hessian-vector products of the sampling fits), 14 (tune a fit: weights, regularization, validation, rank
   continuation, exact Hessian, minibatch, verbose, timing; probably several pages; needs Nick in the loop), 16 (sample
   derivatives: Taylor jets, `order=`), and half of 19 (where the gradient comes from, with 12 and 17).
6. **After Part 1:** add packing and unpacking of per-mode vectors (`PackedVectors`, `backend/packing.py`) to
   `ragged_uniform.md`.
7. **After P19:** re-run the guard and the `-W` Sphinx build, since the pages link into `docs/*.md` by section anchor
   and P19 rewrites those pages. Fix the glossary's "jet" (finding 28: `docs/glossary.md` defines it as order-stacked
   derivatives; the branch means Taylor coefficients), which is P19's (`07_REMAINING_PART1.md`).
8. **When planning Part 2:** raise the traced-masks idea (§4e).
9. **After Part 2:** the differentiation theme, items 10 (a Riemannian gradient from `jax.grad` plus projection), 17
   (minimize my own objective over fixed-rank T3s; also waits on `dev/OPEN_QUESTION_extension_surface.md`) and 28
   (gradient and Hessian of an inner product with respect to the cores, without autodiff), assessed together; items 25
   (estimate memory and cost), 26 (own jit-compiled function on uniform T3s, from
   `docs/uniform_backend_jit_recipe.md`), 27 (a backend function for both NumPy and JAX), 29 (batched truncated,
   pad-safe or damped SVDs; maybe a contributor document); fitting on `shared_factors.md`; the rest of
   `LIBRARY_FINDINGS.md` (§5b).
10. **When the Grasedyck-Kramer ideas are revisited:** re-add singular-value weights to `weights.md` from the draft,
    and settle the reciprocal-weight guard question (§5b).
11. **At the end of the refactor:** item 32 (upgrade my code to a new release: an index over the upgrade notes).
12. **When sampling settles:** `checking.md` spot-checks with `dense_entries` / `dense_apply` / `dense_probe` when the
    dense tensor is too large.
13. **Unscheduled:** the backend tree utilities (`tree_zip`, `apply_func_to_leaf_subtrees`,
    `trees_have_same_structure`) on `stacking.md`; `t3_broadcast_to_common_stack` on `arithmetic.md`.
14. **Page 31** (`reproducible.md`) was written as its own page and signed off, while `PAGE_IDEAS.md` line 141 still
    says "merge into 4 or keep separate, undecided": update the note.

**Smaller leftovers** (survey 24 §5.7):

15. Consistency-critique suggestions not applied: 5 (marginals: link "why" to `checking.md`), 6 (marginals cell
    wording), 7 (a shorter `frames_equal` sentence), 8 (long See-also lists; duplicate notes on `arithmetic.md` near
    lines 833, 837), 9 (index names differ from toctree names: "Create, read and save" against "Create, read, save";
    "Marginals and integrals" against "Sums and marginals"), 10 (`tangent_vectors.md` line 842, "the supercores'
    shapes" unclear).
16. Consistency-pass items not applied "by ruling" (who ruled is not recorded): `n` and `r` mean padded sizes on some
    pages and rank values on others; TT bond against TT edge; duplicated tables and demos; `outside_tools.md` and
    `tangent_vectors.md` promise a `jax.grad` page that does not exist.
17. `weights` critique round 4: cut ", and weights built from singular values" from the See-also entry; two stale lines
    in `reviews/weights/writer_notes.md` "Left out".
18. `marginals.md` uses `ut3_full_sum` from a sampling module (`backend/ut3_sampling.py`); recheck when sampling
    settles (the guard fails if it moves).
19. Delete the remote branch `origin/howdoi-docs` (Nick's call).
20. **Sentences in `dev/howdoi/` made untrue by the merge:** `README.md` lines 3-4 (the pages "live on the branch
    `howdoi-docs`"), 23-25 (every page passes on the refactor head: true only as of 02:19 on 2026-12-05), 30, 37-38
    and 70-76 (the separate-index commit recipe: obsolete); `PAGE_IDEAS.md` lines 27, 77-79; `wiring/README.md`
    lines 3-4, 85-86, 199-204; `wiring/NOTE_for_refactor_handoff.md` lines 3, 5-7, 12-13, 16-18 (the files are now
    tracked, and every `-W` build includes them). Also stale: `PAGE_IDEAS.md` lines 65-66 (all findings after
    Part 2).
21. Neither `CLAUDE.md` nor the old handoff mentions the pages, the guard or the findings; only the maintainer's memory
    note says the promoted findings are owed after Part 1. This roadmap now does.

###### What it waits on

Items 1 and 2 wait on nothing. The rest wait on the milestones named: the §1 fixes, the end of Part 1 (P17 settles the
sampling and fitting interface), P19, Part 2, and the Grasedyck-Kramer revisit.

