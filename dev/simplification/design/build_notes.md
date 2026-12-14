# Build notes: the frame, tangent and geometry design

_Raw material for the report at the end of the build and for the changelog, kept by the orchestrating session as the
slices go. The design is `SPEC.md`; the plan is `PLAN.html`. One entry per slice: what a user sees change, the calls
made, what was noticed and left, and what the docstring guidelines' trial showed._

## Slice 2a: boundary arguments on the ragged T3 (2026-12-12)

**For the changelog:**

- `to_dense`, `t3_to_dense`, `t3_to_dense_chain` lose `squash_tails`: `squash_tails=False` becomes
  `left_boundary=None, right_boundary=None`.
- `sum_stack`, `t3_sum_stack` return the direct sum over the stack: boundary legs `S·r0`, `S·rd` where they were 1.
  Closed with ones it is the same tensor as before.
- The ones vector takes the core's dtype: a float32 numpy T3 stays float32 through `to_dense()`, `squash_tails()`
  and `sum()`, where it was promoted to float64. `inner` and `norm` still promote.
- About 35 functions take `left_boundary=`, `right_boundary=` (after their existing arguments); new page
  `docs/boundary_legs.md`.
- Fixed, predating this work: the `TuckerTensorTrain.apply` docstring example left jax in 64-bit mode, which made
  another doctest fail depending on worker order.

**Calls made:**

| Call | Alternative |
|---|---|
| `t3m` and the truncating products take no boundary arguments and close their operands with ones, as before; `squash_tails` first is the way to close with another vector. The reviewer's point: a vector that closes each operand gives a product closed with `a⊗a`, a different meaning from every other truncating function, and the specification lists products among the operations on chains | one vector per operand per end |
| A partial `sum` (which returns a T3) leaves its boundary legs alone with `'ones'` or `None`, as before, and contracts only an explicit array | squash a closed leg always, as the truncation tools do |
| `TuckerTensorTrain.minimal_ranks` and `has_minimal_ranks` stay cached properties, for the ones closure; the open form is `get_minimal_ranks(left_boundary=None, …)`, `has_numerically_minimal_ranks(…)` | methods taking the arguments: about 60 uses change |
| The dense SVD functions (`t3svd_dense`, `dense_t3svd`, `dense_ttsvd`) take no boundary arguments: a dense array has no legs | `None` meaning "the first and last axes are legs" |
| `left_svd_tt_core`, `right_svd_tt_core` take the one argument that their end index reads; `None` there raises | no argument: squash first |
| The experimental edge weights keep closing with ones | |

**Noticed and left:** `T3.allclose` and `to_vector` take no boundary arguments (operations on chains);
`compute_raw_sweep_ranks` and the frame rank functions still write ones (slices 2b and 4).

**Docstring guidelines, observations:**

- The rule "type information in signature comments is not duplicated in function docstrings" removes shapes from the
  rendered docs for functions too: Sphinx renders no `#` comments. The guidelines make the exception for classes
  only; the same reason applies to functions (reviewer, slice 2a).
- Applying the plain-paragraph form piecemeal leaves a class with two styles: converted methods beside numpydoc ones
  that only gained parameter entries (reviewer, slice 2a).
- What worked: first sentence states the result; examples check the defining identity against `einsum`; one page
  holds the shared explanation and each docstring says only what is specific to its function.

## Slice 2b: boundary arguments on the uniform T3 (2026-12-12)

**For the changelog:**

- `UniformTuckerTensorTrain.from_t3` and `t3_to_ut3` lose `squash_tails=` and no longer squash.
- Uniform `x + y`, `x - y`, `sum_stack()` no longer squash: boundary ranks add, and the end masks are concatenated,
  with gaps.
- Uniform `norm()` is right when the left boundary rank is above 1 (was 321.85 against a dense 283.67 on a test
  case). The uniform orthogonalizations keep the input end masks (they lost content when an end mask had gaps).
- `UniformTuckerTensorTrain.segment`, `.concatenate`.
- The uniform optimizers raise on a point with wide boundary legs (`from_point`: "requires a minimal-rank point");
  before, `from_t3` had squashed them. Squash first.
- New raises (for `d > 1`): `t3svd(assume_orthogonal=True)`, ragged and uniform, and
  `ut3svd_supercores(skip_orthogonalization=True)` with its default squash, when the right leg is closed and wider
  than one slot; the uniform `rank_adjustment_sweep` when the leg at the end its input must be orthogonal at is
  closed and wide; both layers' orthogonal representations with `already_left_orthogonal=True` and a wide closed
  left leg.
- Uniform `t3svd` and `rank_adjustment_sweep` ignore caps on the boundary bonds, as the ragged layer does.
- `ut3_precompute_inner_product_sweep` returns `(z_cores, theta_cores, kernel_sweep)`.
- Also fixed by this slice: findings A and B of `dev/howdoi/LIBRARY_FINDINGS.md` (the norm of
  `UT3Tangent.to_ut3()` was 0; `ut3_norm` wrong on the output of `ut3_add`).

**A rule found in review, applied in both layers.** Closing a wide boundary leg with a vector contracts into the end
core, which voids any orthogonality claimed for that core. So a flag that claims orthogonality (`assume_orthogonal`,
`already_left_orthogonal`) needs the leg at that end open or of size 1, and raises otherwise. It is the specification's
rule 4.1 applied to the truncation tools. Without it: `t3svd(assume_orthogonal=True)` on a right-orthogonal train
with a wide right leg truncated badly (uniform: relative error 0.550 against 0.0747), and the uniform frame with
`already_left_orthogonal=True` had a base point off by 5%.

**Calls made:**

| Call | Alternative |
|---|---|
| On a wide closed leg an orthogonality flag raises | ignore the flag silently and re-orthogonalize: the right number, but the caller's assumption is wrong and they are not told |
| The uniform Hessian-from-a-sweep takes no boundary arguments: the sweep carries what it needs (a mismatch was silently wrong, relative error 1.18) | document that they must match |
| Across a stack, a closing vector or an open leg needs one real length at that end for every element | ragged outputs |
| An open leg in the uniform `inner` pairs the k-th real slot of one operand with the k-th of the other, so gaps and padded widths may differ; only the real lengths must agree | require equal masks |
| The uniform path of `tt_squash_tails` has no masks, so its closing vector has the padded width; on `ut3_*` functions a closing vector has the real length | |

**A fact I had wrong:** uniform masks carry the stack axes (`tt_edge_mask: (d + 1,) + stack + (r,)`,
`uniform_tucker_tensor_train.py:532`), so gap positions may differ per stack element. What a stack shares is the
padded widths and `shape`.

**Noticed and left:** the ragged `rank_adjustment_sweep` on an input that is not oppositely orthogonal at a wide
closed leg loses nothing but does not reach minimal ranks (a documented caveat); the message of the uniform
`from_point` on a point with wide legs speaks of minimal rank, not of the boundary (for the geometry slice);
`ut3svd_supercores(squash_tails_first=True)`: its default branch is now unused by the library;
`UT3Masks` and some `ut3_` docstrings still say masks are "canonically a prefix" (true for interior bonds and SVD
outputs); `dev/howdoi/LIBRARY_FINDINGS.md` probably still lists the uniform `norm`/`inner` fault, now fixed; nan in
padding gives nan through masking by multiplication (a maintainer decision, per the guide).

**Docstring guidelines, observations:**

- Aim G ("what must hold") made it easy to document a hazard ("must be those the sweep was computed with") instead
  of designing it out. Neither the guidelines nor the project guide prompts "remove the precondition if you can"
  (reviewer, slice 2b).
- How-do-I pages edited to stay true kept examples whose point had gone (the same `True` before and after a squash).
  When a gotcha disappears, the passage goes, not just its wording.

## The order of the remaining slices (decided by the orchestrating session, 2026-12-12)

The plan page has slice 4 (genuine end cores) before slice 5 (the frontend nouns). That order does not work: once
the two carriers become unit cores, a frontend frame no longer holds the point, and until `T3BasePoint` exists the
frontend has nowhere else to keep it. So the frontend nouns that carry the centers come before the end cores change:

| Step | What | Why here |
|---|---|---|
| 3a | Backend algebra takes the point as `centers` (retraction, center and lift factors, sharing, residuals, `include_shift` goes), both layers | nothing depends on it |
| 3c | The sampling engine: the `G` store, `centers=`, the closing step; the dense reference | the optimization code calls it |
| 3b | Backend optimization: the geometries, the local model, the optimizers' state, fitting, the padded frames | uses 3a and 3c |
| 5a, 6 | Frontend nouns and geometries: `T3BasePoint` holds the centers; cotangent; plain coordinates; the retyped geometry | after this nothing reads a carrier |
| 4 | Genuine end cores; the boundary arguments on the orthogonal representations; open frames | now safe: a missed carrier reader would have failed 3's junk tests |
| 5b | `segment`, `concatenate`, `squash_tails` on the four classes; the rule "open or of size 1" on the metric functions; the dense ambient projection with leg axes | needs open frames to test against |
| 7 to 10 | The solver; corewise; the engine's boundary; names | as planned |

**The bridge.** Between 3a and 5a, code that has only a carrier frame gets the centers from one backend function
that reads the carriers (the zipper behind today's center factors). It is the single reader of a carrier, it has a
name that can be searched for, and it is deleted in step 5a. The check of slice 3 is on the functions that take
centers: with junk in the two carriers and the true centers, no result changes.

## Step 3a: the backend algebra takes the point as centers (2026-12-12)

**For the changelog** (backend signatures; the frontend is unchanged in this step):

- New `fv_point_cores(frame, centers)`, `ufv_point_cores`, `fv_point_coordinates(centers)`, `ufv_point_coordinates`.
- `tv_retract(frame, centers, variations, …)`, `utv_retract` likewise; `fv_center_factors(frame, centers)` returns
  `(Sᵀ, T)`, local contractions; `fv_lift_factors`, `ufv_lift_factors`, `fv_tied_lift_factors`,
  `ufv_tied_lift_factors`, `fv_shared_frame_data`, `ufv_shared_frame_data` take `centers` after the frame.
- `include_shift` is gone from `tv_to_t3`, `tv_to_dense`, `utv_to_ut3`.
- The centers residual requires `Hc`; `Vc` is optional.
- `fv_base_point_tangent`, `ufv_base_point_tangent` are gone (`fv_point_coordinates`).
- The retraction keeps the point's boundary legs (it closed them with ones before; no change at boundary size 1).
- Fixed: the uniform shifted tangent on wide legs and the retraction through it (README row 1); the uniform lift's
  pass-through for the last slot (README row 3).

**Temporary, to be deleted in step 5a:** the bridge `fv_centers_from_carrier_frame`, `ufv_centers_from_carrier_frame`
(search for `centers_from_carrier_frame`). Used by `manifold.py`, `uniform_manifold.py`, `shared_geometry.py`,
`backend/optimization/geometry.py` and about ten test files. Kept only because the frontend still calls them:
`fv_frame_consistency_residual`, `ufv_frame_consistency_residual`.

**For step 3c (the engine), found in review:** the uniform layer has two layouts for the point's last core.
`ufv_point_cores` stores it in the right basis at bond `d`, padded to `max(rL, rR)`; the lift stores its last TT slot
in the left basis and pairs real slots. With genuine end cores and `rL[d] < rR[d]` the uniform lift then drops slots
(off by 7.9e-2 on a test case). For now `ufv_lift_factors` raises when the two real counts at bond `d` differ. The
repair is to give the lift's last slot the layout of `ufv_point_cores`, which is also the layout of the engine's `G`
store and of `G_dot`: one layout, settled where the engine reads it.

**Still reading a carrier, for step 3b:** `backend/optimization/geometry.py` lines about 195 (`z_sweep` over
`(frame[0], frame[2])`), 302, 645, 855; `ManifoldGeometryOps.base_point`; `fitting.check_given_frame`. For 5a:
`T3Frame.to_t3` and its kin.

**Calls made:**

| Call | Alternative |
|---|---|
| The retraction calls the T3-SVD with both legs open, so it returns the point's legs, as the specification says | close with ones inside, as before |
| The lift's damping scale stays `‖S_0ᵀ‖` | `‖Hc[d−1]‖` |
| The centers residual at `d = 1` without `Vc` returns 0: nothing to compare | raise |

**Docstring guidelines, observations:**

- Aim G ("what must hold") seems to have prompted lists of arrays that are *not* read, which mean nothing to a user
  who does not know the history. G is about what the inputs' values must satisfy (reviewer, step 3a).
- New docstrings keep the `Examples` heading although the trial says to drop numpydoc headings; it is harmless and
  matches the rest of the library, which suggests that guideline line is the one to revisit (reviewer, step 3a).
- A documented recipe (`u + point coordinates` on uniform data) was silently wrong for stacked tangents when
  `K == d`: a docstring example that runs on one case is not a check of the recipe it states.

## Step 3c: the sampling engine reads the point from the centers (2026-12-12)

**For the changelog:**

- `centers=(Vc, Hc)` replaces `Vc=` on `sampling_variables`, `computed_names` and the named entries; the dense
  reference's functions take `centers=`.
- The raw direction is `(D_dot, G_dot)`: `L_dot` is renamed `G_dot` (engine, reference, `docs/sampling_variables.md`).
  New store `G` (the base point's TT cores) and size family `rG`.
- On a frame call, probe `z` always goes through `Vc` (`z[i] = eta[i]·Vc[i]`); the route through `eta_D` is for T3
  calls only. A frame queried without `Vc` therefore holds `nu` and `eta`, as the path with `Vc` already did.
- The uniform lift returns `G_dot` in the layout of `ufv_point_cores` (width `max(rL, rR)`, the last core's right
  leg in the right basis). `bond_pinvs` has shape `(d,) + C + (rR, r)`.
- A corewise point given `centers` raises.

**Rows of the graph that changed** (the entries kind follows apply's):

| Row | Kind | Before | After |
|---|---|---|---|
| `nu_L` | all | reads `L, xi`; size `rL` | reads `G, xi`; needs centers; size `rG` |
| `eta_D` | all | `mu, L, nu_L` | `mu, G, nu_L`; needs centers |
| `z` (route 1) | probe | `eta, Vc`; needs `Vc` | needs `centers` |
| `z` (route 2) | probe | `eta_D, D`; no needs | a T3 call only |
| `z` | apply, entries | `close_step(mu)` | `mu_close_step(mu, G, xi)`: `mu[d−1]` through `Hc[d−1]`, closed with ones |
| `nu_L_tilde` | probe, apply | `L`; size `rL` | `G`; size `rG` |
| `eta_D_tilde`, `_eta_D_tilde_top` | probe, apply | `L` | `G` |
| `mu_dot`, raw `nu_L_dot`, `mu_tilde_dot`, `nu_L_tilde_dot` | | `L…L, L_dot`; size `rL` | `G…G, G_dot`; size `rG` |
| raw `eta_D_dot`, `eta_D_tilde_dot`, `_eta_D_tilde_dot_top` | | `L, L_dot` | `G, G_dot` |
| `H_tilde_dot` | probe, apply | shape of `L[i]` | shape of `G[i]` |

**Checks:** against the engine before the change, 2,240 outputs bitwise equal (with `Vc` given); the reviewer's own
dense reference agrees to 7e-14 on carrier frames and on frames with genuine end cores built by hand
(`rL[d] = 4 < rR[d] = 5`), with jets; fits (Gauss-Newton, exact Hessian, gradient descent; probe and apply; both
layers; shared and unshared) are bitwise equal to before.

**The uniform width at bond `d` (was "not yet worked out").** Inside the engine the point's cores are read in the left
basis's padded width; the lift and `ufv_point_cores` produce `max(rL, rR)`. A check raises when the right basis's real
slots at bond `d` do not fit the left width. The library's own uniform frames choose a left width that covers them
by default, so the check is a backstop. The alternative, running the engine at `max(rL, rR)`, makes `mu` and every
left-basis chain wider, a memory cost in exactly the cases that would otherwise raise.

**Costs accepted:** the apply and entries `z` run `d + 1` `mu_step`s where they ran `d`: `mu[d]` is still computed
through the end core and not used (the specification: the drivers do not skip).

**For step 3b, from the reviewer:**

- `fitting._centers` builds an `Hc` that is zero except its last slice, taken from the carrier. Safe today because no
  engine row reads another slice; replace with real centers.
- `geometry.base_point` is `(D, L)` (about lines 297-302, 853-855); `_uniform_point` likewise (639-645), used by
  `tangential_curvature`; the `z_sweep` at 195. The exact Hessian's `K_grad` still reads the point through
  `L[d−1]`, and on the uniform layer combines a lift in the point's layout with `(D, L)` in `L`'s layout: equal today
  only because carrier frames make the slots coincide.
- 65 test call sites go through `tests/_centers.py`, which reads centers through the carriers. Once carriers are
  unit cores those tests would hand engine and reference the same wrong centers and pass. Replace with the centers
  `t3_orthogonal_representations` returns (by step 5a at the latest).

**Docstring guidelines, observations:**

- Aim G pulled uniform width mechanics into the engine's conceptual introduction (reviewer, step 3c).
- The self-contained-example aim repeats the same three setup lines in about 15 reference doctests; acceptable
  (reviewer, step 3c).

## Step 3b: the backend optimization code holds the point as centers (2026-12-12)

**For the changelog (users of the backend):**

- `*GeometryOps.frame(x)` is now `base_point(x)` and returns `(frame, centers)` (centers `None` on the corewise
  geometries). The old `base_point(frame)` is `point_cores(frame, centers)`. Calling `base_point` with a frame raises.
- `precompute`, `retract`, `point_tangent`, `curvature_precompute` take the centers. `zero_point_frame` returns
  `(frame, zero centers)`. The `aligned_padded_frame` member's `project` is `project(frame, centers, hint)`.
- `ManifoldCurvatureData` has a field `point` (the point's cores; uniform: in the layout of `ufv_point_cores`).
- On a shared manifold geometry `project` raises without `aux`: the companion depends on the point, not only on
  the frame.
- `LeastSquaresOracle.query(centers=)` replaces `Vc=`. `local_model(frame=, centers=)` requires both.
  `newton_cg(start_frame=, start_centers=)` requires both. `Regularizer.gradient(geom, frame, centers, aux)`.
- `fv_padded_centers`, `ufv_padded_centers` are public.
- A custom geometry whose `zero_point_frame` returns a bare frame now fails with an unhelpful arity error
  (worth a line in the changelog).

**Checks:** junk in the carriers after every `base_point` leaves every fit bitwise identical: Gauss-Newton, exact and
switch `newton_cg`; warm-start, zero and cone references; gradient descent; minibatched `mc_sgd` and `adam`; padded
starts with 0, 2, 3 passes; a given start; both layers; probe, apply, entries; shared and unshared; with the
regularizer (reviewer). Against the code before: iterates agree to rounding (padded, aligned, cone paths at most
3e-12; `adam` on shared problems 1.7e-6 and exact Newton on entries 1.3e-10, each equal to that path's own
sensitivity to a 1e-15 perturbation). The exact Hessian product agrees with a finite difference of the gradient to
the difference's own accuracy (4e-9), the tangential curvature with jax's exact second derivative to 7e-15.

**After this step no backend code calls the bridge.** It remains in the frontend: `fitting.py` (`_given_frame_centers`,
reached from `local_model(frame=)` and `newton_cg(start_frame=)`), `shared_geometry.py`, `manifold.py`,
`uniform_manifold.py`. Tests that still take centers through the bridge or `tests/_centers.py`: `test_block_sums`,
`test_sampling_typed`, `test_uniform_curvature`, `test_dispatch`, about 30 algebra-level lift tests. They compare two
computations at the same centers, so with unit carriers they would pass at `x/‖x‖`; deleting the bridge in step 5a
makes them fail loudly, which is the safeguard.

**For step 4 (genuine end cores), found here:**

- `local_model`'s `require_frame_structure` rejects a frame with `rL[d] ≠ rR[d]` ("the up cores have shapes…").
- `t3_orthogonal_representations(squash_tails=False)` gives `rL[d] = rR[d]`: the rule `min(rL[d−1]·nD[d−1], rR[d])`
  is not implemented yet.
- The padded frames copy the old end cores; with unit end cores an old unit core zero-padded is still a unit core at
  boundary size 1, and the start from the zero tensor needs the completion.

**Calls made:**

| Call | Alternative |
|---|---|
| The backend `newton_cg` gains `start_centers=` beside `start_frame=` | a pair passed as `start_frame` |
| The shared `project` without `aux` raises | recompute the companion: impossible from the frame alone |
| The alignment loop stays unaware of the point: the pass's padded centers come from a small frozen object passed as its `project` | the loop functions take `old_centers`, changing two public functions and their frontend twins |
| `zero_point_frame` keeps its name though it returns a pair | rename in the naming slice |

**Docstring guidelines, observations:**

- Planning codes ("O-5") survived in rewritten docstrings; a docstring said "every member below", which depends on
  position in the file (reviewer, step 3b).
- `fv_padded_centers` and `ufv_padded_centers` follow the guidelines well: what is computed first, what must hold,
  a doctest of the defining identity. The uniform doctest needs seven imports for a near-internal function;
  tolerable, and writing it caught a layout question (reviewer, step 3b).

## Step 5a-R: the ragged frontend nouns and the ragged manifold geometry (2026-12-12/13)

**For the changelog** (ragged frontend):

- New `T3BasePoint(frame, centers)`, `T3Cotangent(frame, coordinates)`. `T3Variations` is gone: coordinates are plain
  arrays `(V, H)`. `T3Tangent` lives in `frame_variations_format` (still re-exported from `manifold` for now).
- `T3Frame`: `variation_shapes` → `coordinate_shapes`; `allclose` compares the cores; gone: `to_t3`, `to_dense`,
  `orthogonalize`, `from_t3`, `consistency_residual`, `is_consistent`, `padded` (on `T3BasePoint`). The transposes
  `probe_transpose`, `apply_transpose`, `entries_transpose` are methods of the frame and return a `T3Cotangent`.
- `T3Tangent`: `to_t3()` without `include_shift` (`(x.as_tangent() + v).to_t3()`); `gauged()`; `gauge_residual`,
  `is_gauged` without a recorded scale; `coordinate_dot`, `coordinate_norm` for `corewise_inner`, `corewise_norm`;
  `allclose` compares the vectors; `corewise_equal` gone; the delegating copies of frame members gone.
- `MANIFOLD`: `base_point(x)` for `frame(x)`; `riesz(g)` for `project`; `T3Tangent.gauged()` for `project_oblique`;
  `retract(x, v)`; `inner` and `norm` gauge their operands and no longer raise on ungauged input;
  `randn(frame, …, entrywise=False)`; `randn_like` and `random_orthogonal` gone.
- `shared(MANIFOLD, s)` is a `SharedManifoldGeometry`: its members take the base point; new `project_tied`.
- `t3_orthogonal_representations(x)` returns a `T3BasePoint`; `t3svd_orthogonal_representations` a pair
  `(T3BasePoint, T3Weights)`; `fv_aligned_padded_frame` a pair `(T3BasePoint, movements)`. A given start for a fit
  (`start_frame=`, `local_model(frame=)`) is a `T3BasePoint`.
- A fit with a given start returns the same tensor in another gauge than before (raw cores differ by 30 to 55%;
  losses agree to 2e-14): the centers are now passed exactly where they were read back out of the frame.
- Frontend re-exports gone: `fv_to_t3`, `check_fv_pair`, `check_fw_pair`, `fv_absorb_weights`.

**Checks:** a reviewer's own dense reference (the tangent space as the image of the frame map, the gauge directions
as its null space, the gauged subspace from the gauge conditions, the tied space from a tied parametrization) agrees
with every typed operation to 1e-14 over 14 unshared and 6 shared configurations; sampled covariances of `randn`
match the dense projectors within Monte Carlo noise; frontend fits are bitwise equal to before, ragged and uniform.

**Decisions the specification did not settle** (for the final report's table):

| Call | Alternative |
|---|---|
| `T3Tangent` and `T3Cotangent` share one private base class holding `frame`, `coordinates` and their common members (about 225 lines were written out twice) | two independent classes; shared plain functions |
| `normalized()` divides by the vector's norm (the coordinate norm of the gauged coordinates) | drop it: `v / MANIFOLD.norm(v)`; or keep dividing by the bare coordinate norm |
| `pair(v)` requires the `K` stacks of covector and vector to match exactly | broadcast one gradient against a stack of directions |
| `MANIFOLD.retract` checks only that the vector's frame is the point's, not orthonormality | |
| The four shared members that take a base point check that it is tied | |

**For the naming slice (10), from the review:** the keyword `stack_shape` on `randn` and `zeros` means `K`, while a
tangent's `.stack_shape` is `K + C` and `from_vector` calls `K` `tangent_stack_shape`: a user passing `v.stack_shape`
gets `K + C + C`; `tangent_stack_shape` is the consistent keyword. `local_model(frame=)` and `newton_cg(start_frame=)`
take a base point under a keyword that says "frame". `shared_manifold()` (115 uses) and the `T3Tangent` re-export from
`manifold` (309 uses) go with the uniform wrapper and the rename.

**Process fault found here.** The per-step gate (`affected`) chooses tests by the functions they execute, so it
missed tests that scan source text (`test_contractions_interpreter`: two `contract` call sites from slice 2b lacked
a group-split supplement and 17 subscripts were not frozen) and the how-do-I guard is not part of it (the
`orthogonalize` page broke with slice 2b's raise on `assume_orthogonal`). From this step on, each step ends with the
source-scanning tests, the how-do-I guard and the quickstart doctests as well; this step ends with the full suite.

**Docstring guidelines, observations:**

- "The most useful example checks the defining identity" produced examples that end in
  `bool(np.isclose(...))` → `True` almost everywhere, and none shows what a call returns. The guideline could ask
  for one printed result beside the identity check (reviewer, step 5a-R).
- The class docstring of `T3Frame` was written for the target design ("each core is an isometry", "holds no
  point"), not for the library as it is at this step: "describes the library as it is today" needs saying to an
  implementer working from a specification of the future.
- Every docstring still has an `Examples` heading (third reviewer to note it).
- The diagrams help, most of all the two slot diagrams of `T3Frame` (reviewer).

## Step 5a-U: the uniform frontend nouns; one manifold geometry for both layers (2026-12-13)

**For the changelog** (uniform frontend):

- New `UT3BasePoint(frame, centers)`, `UT3Cotangent(frame, coordinates)`. `UT3Variations`, `UT3VariationsMasks` are
  gone: coordinates are bare supercores `(V, H)`, read through the frame's masks. `UT3Tangent` lives in
  `uniform_frame_variations_format` (re-exported from `uniform_manifold` for now).
- `UT3Frame`: `uniform_variation_shapes` → `coordinate_shapes`; `allclose` compares the cores' real entries; new `size`,
  `data_size`, `tangent_space_dimension`; the transposes are its methods and return a `UT3Cotangent`; gone: `to_ut3`,
  `to_dense`, `orthogonalize`, `from_ut3`, `consistency_residual`, `is_consistent`, `padded`, `corewise_equal`.
- `UT3Tangent`: `gauged()`; `coordinate_dot`, `coordinate_norm`; `allclose` compares vectors; `normalized` divides by the
  tensor's norm; `save`, `load`; `to_ut3()` without `include_shift`; gone: `corewise_equal`, `corewise_inner`,
  `corewise_norm`, the delegating frame members, the recorded gauge scale.
- `MANIFOLD` and `shared(MANIFOLD, s)` take uniform objects; a mixed-layer call raises `TypeError` and names the
  conversion. `UNIFORM_MANIFOLD`, `UniformManifoldGeometry` are gone. `randn(…, zero_padding=None)` is uniform only,
  `project_ambient(…, method=None)` ragged only; each raises on the other layer.
- `ut3_orthogonal_representations` returns a `UT3BasePoint`; `ut3svd_orthogonal_representations` a pair with the
  weights; `ufv_aligned_padded_frame` a pair with the movements. A given uniform start is a `UT3BasePoint`.
- `UT3FrameWeights` takes a `UT3FrameWeightsMasks` (experimental).
- Frontend exports gone: `check_ufv_pair`, `check_ufw_pair`, `ufv_absorb_weights`.
- Backend: `fv_centers_from_carrier_frame`, `ufv_centers_from_carrier_frame`, `fv_frame_consistency_residual`,
  `ufv_frame_consistency_residual` are deleted (the bridge and the residual of a carrier frame).
- On the uniform shared geometry an ungauged tied vector is retracted correctly (it raised in safe mode, and gave a
  point off by 1e-6 to 5e-5 in unsafe mode). `randn` and `project_ambient` are one projection each; their results
  are unchanged to rounding, `randn` draws included.
- A saved tangent, cotangent or base point records its class; `load` refuses a file of another class.
- Fixed, predating this work: `safety._inside_jax_trace` cached a tracer when the first safe-mode check of a process
  ran inside a `jit` trace, after which every fresh trace raised `UnexpectedTracerError`.

**What remains of the old wrappers:** `SharedGeometry` (`shared_geometry.py`) wraps `COREWISE` and `UNIFORM_COREWISE`
only; `uniform_manifold.py` holds `UniformCorewiseGeometry` / `UNIFORM_COREWISE`; `shared_manifold`, `shared_corewise`
stay. All of this goes with the corewise slice.

**Checks:** a reviewer's dense reference (frames embedded by hand into padded supercores with gappy masks not
starting at slot 0 and junk in every padded entry; projectors from the Jacobian of its own parametrization) agrees
with every uniform typed operation to 1e-14, eagerly and under `jit`; fits are bitwise equal to before (a shared fit
with a given start at 1e-14). 34 mutations of the uniform frontend: three were caught by no test (two same-frame
guards and one orthonormality guard), now tested.

**Found in review and fixed:** a companion (`shared_data=`) from the other layer was accepted and gave `project_tied`
off by 45% to 69%; the companion now records its layer. The mask rule of a shared uniform point (equal Tucker masks
within a group) was checked only in safe mode.

**Calls made:**

| Call | Alternative |
|---|---|
| The backend `utv_*` functions keep their 4-tuple `(V, H, shape, masks)`; one frontend helper builds it from the frame's masks | change about 20 backend signatures to bare coordinates now (the specification's section 8 lists it; left for the naming slice) |
| The uniform tangent and cotangent have no `to_vector` / `from_vector` | flatten with the padding |
| `zeros`, `unit` give float64 numpy zeros whatever the frame's dtype, on both layers, as before | follow the frame |
| The implementer of this step used four helper agents (Sonnet) to port tests and docs; its diffs were then reviewed with that in mind | |

**Noticed and left:** a companion computed at another point of the same layer is accepted and gives wrong results
(50% off): the existing contract of `shared_data=`, a candidate for a cheap check. Nan in padding breaks most uniform
operations (masking multiplies): the known rough edge.

**Docstring guidelines, observations:**

- Fourth reviewer to note it: the guidelines say "without numpydoc section headings", and every docstring written in
  this arc uses an `Examples` heading, consistently with the rest of the library. Following the guideline would
  make new docstrings inconsistent with old ones; that line is the one to revise.
- Docs edited by pattern (a class name replaced) left a section wrong in substance (`uniform_masks_vs_ranks.md`), and
  a how-do-I example whose expected raise no longer happens kept passing its guard because the shown output omitted
  the line. A guard that compares printed output cannot see prose that became false.

## Step 4: genuine end cores; frames of open tensors (2026-12-12)

**For the changelog:**

- The two end cores of a frame, `L[d−1]` and `R[0]`, are orthonormal cores like the others: at boundary size 1,
  `Hc[d−1]/‖Hc[d−1]‖` and `Hc[0]/‖Hc[0]‖`; a fixed unit core at `x = 0`. The left chain and the right chain of a
  frame, closed, are `+x/‖x‖`. `is_orthogonal` and `orthogonality_residual` check every core.
- Tangents at `x` and at a positive multiple of `x` combine (their frames are equal); at `x` and `−x` they need a
  transport.
- A base point or frame saved before this change has the old remainders in its end cores: `is_orthogonal` is False
  for it. Rebuild it from the point (`MANIFOLD.base_point(p.to_t3())`).
- `left_boundary=`, `right_boundary=` replace `squash_tails=` on `t3_orthogonal_representations`,
  `ut3_orthogonal_representations`, the `t3svd_` variants, their backend twins, and the manifold geometries'
  `base_point`. `None` gives a frame of the tensor with that leg open.
- Frames of open tensors: each end has two sizes, `rL[d] = min(rL[d−1]·nD[d−1], rR[d])` and
  `rR[0] = min(rL[0], nD[0]·rR[1])`. On such a frame `project_ambient`, `transport` and the frame's rank properties
  raise for now (the next step gives them the boundary arguments).
- `compute_orthogonal_representation_ranks` takes the boundary arguments and returns the far sizes; a rank-0 frame
  has far sizes 0, so the shapes of `fv_empty_frame` and `ufv_empty_frame` changed.
- `fv_zero_point_frame` and the padded and aligned starts from the zero tensor have unit end cores (they were zero).
- Fixed: the uniform orthogonal representation with open legs (README row 2); tangents at `x` and `2x` refused
  (row 13); `compute_minimal_ranks` shrank an open leg (from slice 2a of this work).
- Fits are unchanged, bitwise.

**Checks:** replacing the two end cores of a library-made frame by their negatives or by random orthonormal cores
moves none of about 79 results per case on the ragged layer and 63 on the uniform one (the point, tangents, sampling
and its transposes, both geometries, the local model with Gauss-Newton and exact Hessian, `newton_cg` from a given
start) (reviewer). All cores other than the two end cores, the centers and the masks are bitwise equal to before
over 174 arrays. Fits bitwise equal: exact, switch, regularizer, cone reference, padded from zero, rank continuation
with six alignment passes, shared, gradient descent, Adam, both layers.

**Five tests had been reading the point through the old end cores** (the lift and curvature tests used `(D, L)`;
one read the norm from `R[0]`; the regularizer's test). They failed loudly at this step and were corrected.

**Calls made:**

| Call | Alternative |
|---|---|
| On a wide open leg the end core is an SVD factor; its sign is not fixed (so `−x` gives the same frame there) | a sign convention; it would not make two orthogonalizations equal anyway, since interior cores come from SVDs too |
| Uniform frames keep the input's boundary masks, gaps included | compact the boundary legs to prefixes |
| Both padded starts from the zero tensor use the fixed unit core | seed the plain start's end core |
| An empty core has orthogonality residual 0 | raise on a zero-size reduction |
| Until the boundary arguments land on them, `project_ambient`, `transport` and the frame's rank properties raise on a frame of an open tensor | leave `None` off `base_point` until then |
| A flag that claims orthogonality (`already_left_orthogonal`) refuses a closing array | |

**Noticed and left:** on the uniform layer the orthogonal representation's `U` store differs between `jit` and
eager (by 1.5 in a test case) while `L`, `R` agree to 2e-15; it is the same before this step. Probably a sign choice
in an SVD, so a legitimate other frame, but frames made under `jit` and eagerly are then not equal and their
tangents do not combine. Worth a look. A rank-0 frame now gives left ranks `(1,0,0,0)` and right ranks `(0,0,0,1)`
with `has_minimal_ranks` False (it crashed before); rank 0 is an open question of the arc.

## Step 5b: the boundary rule on the metric and gauge members; squash, cut and join (2026-12-12)

**For the changelog:**

- `left_boundary=`, `right_boundary=` on: `MANIFOLD` and `shared(MANIFOLD, s)`: `riesz`, `inner`, `norm`,
  `project_ambient`, `transport`, `randn` (and the shared `project_tied`); tangents: `gauged`, `gauge_residual`,
  `is_gauged`, `normalized`, `allclose`, `to_dense`; cotangents: `pair`, `allclose`; both layers. Each boundary leg
  must be open or of size 1: with the default a wider leg raises `ValueError` in every mode and names `None` and
  the way to close; with `None` the result is that of the tensor with the leg open; an array raises (a tangent's
  `to_dense` takes closing vectors, as a T3's does).
- `project_ambient` and `transport` work on frames of open tensors; a dense input carries the open legs as its
  first and last axes.
- `gauge_residual` is a method on both layers (it was a cached property).
- Frame methods `get_minimal_ranks`, `get_tangent_space_dimension`, `has_structurally_minimal_ranks`,
  `has_numerically_minimal_ranks(atol, …)` take the two arguments; the properties keep the default's meaning.
- `squash_tails` on frames, base points and tangents; `segment` and `concatenate` on frames, base points, tangents
  and cotangents; both layers. Backend: `fv_`/`tv_`/`ufv_`/`utv_squash_tails`, `_segment`, `_concatenate`;
  `fv_require_legs_open_or_size_one`.
- A given start frame for a fit must have boundary legs of size 1 (it raises otherwise). A start given as a T3 with
  wide legs is closed with ones by the optimizers' first step, as before.
- `fv_lift_factors`, `ufv_lift_factors` take the arguments; the tied lift factors and the curvature need boundary
  size 1.
- Fixed: the uniform `tt_squash_tails` on supercores whose two legs have different padded widths.

**Checks:** a reviewer's dense reference with open legs (the open tensor with its legs as axes; the tangent space
as the span of the slot terms; the Riesz map and projectors from it; the tied space from a tied parametrization)
agrees with every member under the rule to 1e-14, in both layers, including uniform frames with gappy boundary
masks and junk in the padding, and under `jit`; sampled covariances of `randn` match the projectors within Monte
Carlo noise; 25 members per layer raise under the default, with an array, and in unsafe mode; squash, cut and join
hold their defining identities; everything at boundary size 1 is bitwise what it was.

**A correction to something I asked for.** I had the implementer make the optimizers refuse a start with wide
boundary legs. The reviewer found the optimizers never reach that guard (their first step is a rank reduction, a
truncation tool that closes a leg with ones by default), so `local_model` raised while the optimizers did not. On
reflection the refusal was wrong by the project's own rule: a property is checked where the result would be wrong
without it, and closing a T3 start with ones is harmless and is what a T3 means by default. So a T3 start is closed,
as before, on every entry; only a given start *frame* with a wide leg is refused, since closing a frame changes it.

**Calls made:**

| Call | Alternative |
|---|---|
| The frame's rank members stay properties with the default's meaning; the open forms are methods taking the two arguments (`get_minimal_ranks`, `get_tangent_space_dimension`, `has_structurally_minimal_ranks`, `has_numerically_minimal_ranks`). **For the maintainer:** two of these are new words, and `get_minimal_ranks` is a static method of shapes on the tensor class | turn the properties into methods under their existing names, as `gauge_residual` was (about 95 call sites match `has_minimal_ranks`, many of them the tensor's own property) |
| `gauge_residual` is a method | a cached property for the default, plus a method |
| The rule is checked once per call, in the backend, with the message naming the member the user called | check in the frontend too |
| A tangent's `squash_tails` takes a closing vector per frame (`(r,)` or `C + (r,)`); its `to_dense` takes that or one per tangent (`K + C + (r,)`) | one convention for both |
| `randn(entrywise=True)` does not check the legs: its result does not depend on them | check anyway |
| `project_ambient(method='t3svd')` raises with an open leg | carry the legs through the T3-SVD |
| The new `utv_squash_tails`, `utv_segment`, `utv_concatenate` take bare `(V, H)`; their older neighbours take a 4-tuple with masks | the 4-tuple; settle both with the naming slice |

**Noticed and left:** on a uniform stack whose elements have open legs of different real lengths,
`project_ambient` and `transport` with `None` raise (the limitation of one real length per leg across a stack);
`inner` and the gauge work element by element. A companion (`shared_data=`) built at another base point of the same
layer is accepted and gives a wrong answer (7% in a test case): the existing contract, since a companion carries no
identity. The uniform `project_ambient` fails at `d = 1` with an unhelpful error, as before this work.

**Docstring guidelines, observations:** a `:py:meth:` role in a docstring's first line that wraps to a second line
makes the docs' summary table warn; the guidelines' advice to link neighbours meets a limit of the tooling there.

## Slice 7: the Newton system typed; the solver (2026-12-12)

**For the changelog:**

- Backend geometries: the member `project` is renamed `riesz(frame, coordinates, aux)`; a custom geometry must
  rename it. `curvature_precompute`'s parameter is renamed `misfit_riemannian_gradient` (the Riesz image of the
  gradient, a vector); `CurvatureState.misfit_gradient` is the covector.
- The reported CG residual is `‖riesz(H p + g)‖`, never negative.
- Backend `LocalModel`: `gradient`, `hvp`, `curvature_hvp` return covectors, with no projection applied; new
  `riesz`; the quadratic forms and the exact operator take gauged (and, on a shared geometry, tied) vectors.
- The regularizer's `gradient` and `hessian` are covectors (`hessian(p) = λ p` for gauged `p`).
- Newton-CG applies the Riesz map once per CG iteration where it applied `Π` twice; same iterates to rounding.
- Frontend `fitting.LocalModel` on the manifold geometries: `gradient` is a `T3Cotangent` / `UT3Cotangent`;
  `hessian`, `gn_hessian`, `curvature_hessian` take a tangent and return a cotangent; a tangent argument is read as
  the vector (it is gauged first), where before `Π` was applied to its coordinates (another vector, when the
  coordinates were not gauged); on a shared geometry it must be tied (checked in safe mode).

**A finding about the mathematics, for the maintainer.** The decided form was CG preconditioned by `Π`:
`r = −g − H p` a covector, `z = riesz(r)`, `α = ⟨r, z⟩ / ⟨H d, d⟩`. It is right in exact arithmetic, and the first
build of it matched the old code on 117 fits. A reviewer then found it loses precision in floating point. A
covector's coordinates are defined up to something orthogonal to the gauged subspace `G`, and the raw residual `r`
carries such a component that CG never reduces: the misfit's covectors lie in `N⊥` (they annihilate the gauge
directions), the regularizer's lie in `G`, and `N⊥ ≠ G`; on a shared geometry the untied part of `g` stays too. Then
`⟨r, Πr⟩`, which is `‖Πr‖²`, is computed with absolute error `ε‖r‖²`, and `‖r‖/‖Πr‖` reached 4e8 late in shared
fits: the stopping quantity had relative error 0.92 and was often negative. Regularized fits that converged before
stopped early; CG counts in the tails rose from 7-18 to 49-200; a negative value crashed the verbose display.

The remedy keeps the typing and the one `Π` per iteration: **store the residual covector in its gauged
coordinates** (`r ← Π r` after each projection; legitimate because `Π r` represents the same covector). Read the
other way round, this is the old sandwiched iteration without its redundant inner projection: the direction `d` is
already gauged, so `Π H Π d = Π H d`. So the two formulations are one algorithm, differing in which representative
of the residual covector is stored, and the representative matters numerically.

Consequence: the loop is not a general preconditioned CG (setting `r = z` is right only for the Riesz map of the
geometry's own metric, and the trust-region test already measured `‖p‖` in that metric), so CG does **not** gain a
general preconditioner argument. It is conjugate gradients on the tangent space with the Riesz map applied once
per iteration. A further, genuine preconditioner on top would be an addition.

**The two points the specification left open:**

| Question | Answer |
|---|---|
| Does the exact `H p` depend on which coordinates represent `p`? | Unshared: no (4e-15 at zero damping; 1e-9 with the default damping, the damping's own effect). Shared: yes, by 2 to 4%: the tied lift reads the Tucker coordinates. Gauged input is a stated requirement; CG's iterates satisfy it; the frontend gauges a user's tangent |
| Are CG's iterates tied on a shared fit? | Yes, to 1e-14 on both layers |

**Measured:** `Π` applications per CG iteration: 2 before, 1 after (plus one for the start). Wall time of a
Newton-CG fit on one ragged and one uniform problem (shape `(12,)⁵`, 600 probes): unchanged within noise (0.57 s
and 0.61 s; 0.77 s and 0.75 s); the sampling sweeps dominate there.

**Calls made:**

| Call | Alternative |
|---|---|
| CG has no general preconditioner argument; it calls the model's `riesz` | a general argument, which the stored-in-gauged-coordinates residual would make wrong for any other preconditioner |
| The backend `LocalModel` has a `riesz(c)` method (it holds the shared companion) | callers call the geometry with the model's frame and aux |
| The backend uses `geom.inner` as the pairing of a covector with a gauged vector | a separate pairing member |
| The frontend gauges every tangent given to the local model (one oblique projection per call) | require gauged input |

**Noticed and left:** `docs/fitting_and_optimization.md` section 3 describes types that no longer exist
(`Problem`, `SamplingKind`, `least_squares_problem`); it predates this work and belongs to the documentation slice.

**After the remedy, against the code before** (149 fits, with the tight, regularized and shared ones run to
convergence; float32 through `use_jit`; the verbose display): CG iteration counts differ in 103 of about 2,800
rows, by one, deep in a solve; the old code against itself with its data perturbed by 1e-15 differs in 239. Final
iterates agree within each path's sensitivity. Two stop reasons differ, both in runs that ask for a tolerance
(1e-13) the fit cannot reach, where the perturbed old code diverges at the same row. Checked on three such rows: in
both codes the recursive residual equals the true `‖Π(rhs − H p)‖`, so neither is wrong; the rounding differs
(`Π` on the residual, where the old code applied it to `d` before `H` and to `H d`), and matching it exactly would
take the second `Π` back.

**Noticed and left:** in unsafe mode on a deliberately non-orthonormal start frame the Riesz map is not a
projection, and re-applying it to the residual each iteration makes it grow (overflow warnings in one test that
exists to show unsafe mode skips the check).

**Process observation.** The implementer's comparison (117 fits, zero differences in CG counts) missed the fault
because its fits were short and mostly unregularized; the reviewer found it by instrumenting late iterations of
tight, regularized and shared fits. A comparison "against the code before" is only as good as the paths it runs to
convergence.

## Slice 8: the corewise vector classes; one corewise geometry (2026-12-12)

**For the changelog:**

- New `T3CorewiseTangent`, `T3CorewiseCotangent`, `UT3CorewiseTangent`, `UT3CorewiseCotangent` (module
  `corewise_vectors`), with converters between the layers; `TuckerTensorTrain.pushforward`,
  `UniformTuckerTensorTrain.pushforward`; backend `t3_pushforward`, `ut3_pushforward`.
- The nine corewise sampling methods take a corewise tangent as the direction (a raw tuple is refused, with a
  message naming the class) and return a corewise cotangent from transposes and Hessian products. Values unchanged.
- `COREWISE` serves both layers: `base_point`, `riesz`, `inner`, `norm`, `retract(x, v)`,
  `randn(x, K, zero_padding=)`. Gone: `COREWISE.frame`, `COREWISE.project`, `randn_like`, `UNIFORM_COREWISE`,
  `UniformCorewiseGeometry`, `SharedGeometry`, `shared_corewise`, `shared_manifold`, and the modules
  `uniform_manifold` and `shared_geometry`. Use `shared(COREWISE, s)`, `shared(MANIFOLD, s)`; `shared` is exported
  from `manifold` and from the package root.
- `x + v` with a corewise vector raises (`COREWISE.retract(x, v)` adds cores; `x.pushforward(v)` is its tensor).
- On a corewise geometry the frontend local model's `gradient` and Hessian products are corewise cotangents. On
  `shared(COREWISE, s)` the gradient's coordinates are the raw partial derivatives where they were the group mean;
  the group mean is `geometry.riesz(model.gradient)`.
- `shared(COREWISE, s).retract` requires a tied point and vector (safe mode) and returns the tied point nearest
  `x + v` on both layers. The uniform corewise Riesz map no longer zeroes the padding.
- **Fixed, predating this work:** (a) optimizers on a shared geometry, manifold or corewise, tie the start `x0`.
  Before, a shared manifold fit from an untied start ran its companion and retraction at a point off the shared
  manifold, reported the untied point's loss at step 0, and gave different results on the two layers; a shared
  corewise fit from an untied start also differed between the layers. (b) The uniform optimizers on `COREWISE` no
  longer reduce a non-minimal start to minimal ranks: that replaced the given cores by others for the same tensor,
  so the uniform run started elsewhere in the core space (and reported another objective under a corewise
  regularizer) than the ragged one.

**Checks:** the nine methods and 57 tied or unshared corewise fits are bitwise equal to before, on both layers,
including eight fits of 60 Newton steps (reviewer). `pushforward` agrees with the exact sum of one-core-switched
dense tensors to 6e-16 with open legs, closing vectors, stacks, non-minimal ranks, and on the uniform layer with
gappy masks and junk padding; on its result `to_dense`, `norm`, `inner`, `squash_tails`, the sampling methods, `+`
and `t3svd` match dense. Each transpose satisfies `g.pair(v) = ⟨c, J v⟩` to 4e-15; Hessian products match mixed
second differences with error falling as `h²`. 11 mutations all caught.

**Calls made:**

| Call | Alternative |
|---|---|
| The four classes live in one module, `corewise_vectors.py` | one module per layer; another name (the naming slice) |
| A ragged corewise vector carries one leading stack (no separate `K` and `C`); a uniform one carries the point's masks | separate stacks |
| The corewise cotangent has `pair` and no `coordinate_dot`; its `allclose` compares arrays (in the core space a covector is its arrays) | mirror `T3Cotangent` |
| `stack` / `unstack` are named as on the T3 | `stack_tangents` |
| `zeros(x, K)`, `from_vector(flat, x, K)` take the point | take core shapes |
| `model.frame` on a corewise local model is the point (keeps `geometry.randn(model.frame)` one call on every geometry) | a member `point`; for the naming slice |
| The optimizers tie an untied start on a shared geometry | refuse it in safe mode |

**Noticed and left:** `ut3_corewise_frame` is no longer used by the library (a backend function for users, with its
tests). `utv_corewise_retract` is removed in favour of `ut3_corewise_add(x, v)`, which takes the point
itself. `adam` on the manifold gives different results on the two layers even from a tied start (relative 2e-3):
its moments live in coordinates and the layers use different gauges; so before this work. `optimizers._padded_from`
(rank continuation) still reduces the old point to minimal ranks on a corewise geometry. `docs/transposes.md` and
the ambient column of `docs/entries_apply_probe.md` still show the old argument order `(c, ww)` and
`sum_over_probes`.

## The maintainer's first reading of the check-in (2026-12-13)

- **Docstring guidelines: left alone.** He is pleased with the documentation written in this arc: it speaks to the
  right audience and shows judgement, which are the main aims; the deviations the reviewers listed seem minor to
  him and sometimes read better. The guidance may be adjusted later. **One reviewer's observation was wrong:** the
  rendered docs do show a function's full signature with its signature comments (autoapi prints the source of the
  signature; the comments lose their column alignment but remain), so "type information is not repeated in
  docstrings" does not remove shapes from the rendered page.
- **CG: two projections per iteration.** Numerical stability comes first and projections are cheap, so the solver
  goes back to the old sandwiched iteration (`Π` on the direction before the Hessian product and on the product).
  No general preconditioner argument for now (a lean; to revisit if a good preconditioner turns up). The typed local
  model (covectors, no projection inside) stays. Being restored, with bitwise agreement against commit `3a715d61`
  as the check.
- **The boundary in sampling: which viewpoint?** He asked for the consequences of treating a T3 as a segment in an
  arbitrary environment, taken to its end, before deciding slice 9. The analysis is `SEGMENT_VIEW.html`. Its
  findings: boundary data is whatever the environment contracts to, of a type that depends on the function (a
  vector; a vector per sample; a pair for a tangent; a Gram matrix for a bilinear function); in the engine it is
  the incoming graded messages at the two boundary bonds; the open form is universal, so open legs already are the
  complete first-order segment interface; rule 4.1 is "the environment is an isometry"; every datum is realizable
  provided the caller supplies environment data and never the start of an individual sweep. Recommended scope for
  slice 9: open legs, and closing vectors with stack `C` and, in sampling, `W + C`; the graded partners at the
  engine's entry are a design of their own after this arc. Awaiting his decision.

- **Decided 2026-12-13 (the maintainer):** the segment view's complete form (tier 3) is the correct end state,
  eventually; tiers 1 and 2 now, tier 3 later, with the intention recorded so that unstated assumptions do not
  creep in meanwhile. The record is `SEGMENTS_AND_ENVIRONMENTS.md`: the principle and its history, what an
  environment contributes by kind of function, the three tiers, what tier 3 still has to work out, nine
  assumptions that must not be built in (each with its guard), how to pin tier 3's meaning now with tests written
  from the open form, and an assessment that tier 2 subtracts from tier 3's work provided it is built as tier 3's
  plain member (the boundary vector as the start value of the plain sweeps, never a squash of the end cores).

## CG restored to two projections per iteration (2026-12-13)

By the maintainer's decision. The loop is plain CG on the sandwiched system again: `Hd = Π H Π d`, `r0 = Π rhs`,
the residual updated recursively. The local model still returns covectors and applies no projection: the two
projections are the solver's.

**Against the code before the solver slice (`3a715d61`), 157 fits:** every path without a regularizer is bitwise
equal (117 runs: Gauss-Newton, exact, switch; tight and converged; all four geometries; both layers; trust region,
negative curvature, padded starts, rank continuation, `use_jit`), and so are corewise runs with a regularizer. The
40 runs with a regularizer on `MANIFOLD` or the shared manifold are not bitwise: the regularizer's term `λ d` now
sits inside the covector that the solver projects, where the old model added it after its own projection, and a
floating-point projection is neither exactly distributive nor exactly idempotent (differences of 1.5e-16 relative
in `H d`). Making it bitwise would mean the solver knowing the regularizer's split. In 30 of the 40 the counts,
statuses and stops are identical and the final iterates differ by 1e-15 to 1e-14; in 10 the last rows differ,
where the old code perturbed by 1e-15 differs in the same rows.

**Also changed, to keep the old arithmetic of the reported quantities:** the slope is `⟨Π g, p⟩`; `pHp`, `pKp` are
read at `Π p` (one more `Π` per Newton step); the initial radius reads the quadratic at `Π(Π g)`.

**For the changelog:** Newton-CG is plain CG on the sandwiched system `Π H Π p = −Π g`, as before this arc; the
local model's `gradient` and Hessian products are covectors and the solver applies the projections. No
preconditioner argument.

## The maintainer's answers to the check-in (2026-12-13)

**Slice 9:** the sampling methods and the engine's entry take the two arguments; the oracle, optimization and
fitting do not ("for now they make many assumptions such as this, and this is fine"). Open legs computed as a stack
of unit boundary vectors along the sample axes ("this may be forced by the perspective for C"). Tiers 1 and 2 now,
tier 3 later.

**Slice 10 (names):**

| # | Decision | Firmness |
|---|---|---|
| 1 | The frame's rank members become methods under their existing names, taking the two boundary arguments (`minimal_ranks(…)`, `has_minimal_ranks(…)`, `tangent_space_dimension(…)`, `has_numerically_minimal_ranks(atol, …)`), as `gauge_residual` did; the same on the tensor class. The methods added in step 5b (`get_minimal_ranks`, `get_tangent_space_dimension`, `has_structurally_minimal_ranks` on frames) go | a lean |
| 2 | The keyword for the `K` stack on `randn`, `zeros` is `tangent_stack_shape` | decided |
| 3 | A given start: `base_point=` on `local_model`, `start_base_point=` on the optimizers | a lean |
| 4 | `model.base_point` on every local model (`frame` only on manifold models) | decided |
| 5 | Modules: `tangent_vectors.py`, `uniform_tangent_vectors.py` hold frames, base points, coordinates, tangents and cotangents. The geometries stay in `manifold.py` (a lean). His reason for keeping them apart: frames and coordinates are a self-consistent way to give the coordinates of a T3 in a linear subspace, not necessarily anything to do with a manifold; if frames are filed with tangent vectors and tangent vectors with manifold optimization, restrictions that belong to optimization creep onto frames | the names decided; the separation a lean |
| 6 | "coordinates" for "variations" throughout the backend. **Not a blind rename:** check whether "variation" is used in another sense anywhere, and change only what means coordinates in a frame's slots | decided, with the caution |
| 7 | Bare `(V, H)` for uniform coordinates everywhere in the backend, the shape and masks coming from the frame data in the same call. Where a function takes coordinates with no frame and needs the masks (`utv_corewise_inner`, the stack and sum functions, `ut3variations_to_t3variations`), it takes the frame's masks as an argument of its own | decided, on that understanding |
| 8 | `zero_base_point` for `zero_point_frame`; drop the `T3Tangent` re-export from `manifold`; keep `misfit_riemannian_gradient` | the orchestrating session's call |

**The calls of the build:** accepted, "with the caveat that the calls related to boundaries are worth taking a
second look at when we later do C". They are listed for that purpose in `SEGMENTS_AND_ENVIRONMENTS.md`, section 4.

## Slice 9: sampling with boundary data and open legs (tiers 1 and 2) (2026-12-13)

**For the changelog:**

- The sampling methods take `left_boundary=`, `right_boundary=`: `'ones'`, a vector (`(r,)`, `C + (r,)`, or
  `W + C + (r,)`, one per sample), or `None` for an open leg. On the tensor classes: `entries`, `apply`, `probe`,
  the corewise tangents, transposes and Hessian products; on tangents: `probe`, `apply`, `entries`; on frames: the
  three transposes; both layers. With an open leg a value gains the leg (left before the value's own axes, right
  after) and a transpose's seed carries it; the blocks of `g`, `JtJp`, `Kp` and `f` keep their shapes.
- The engine (`sampling_variables`) and the named entries take the two arguments. The boundary vector is the start
  value of the plain sweeps; `mu[d]`, `nu[0]` are documented as the outgoing messages. In the rule language a start
  is `'zeros'` or a product of named arguments; `b_left`, `b_right` are graph arguments.
- Not offered: the ambient transposes take no boundary arguments (they involve no chain); the uniform frontend's
  probe methods refuse an open right leg (their packed return type ends in the mode axis; the uniform backend
  supports it); the oracle, the local model and the optimizers take none.
- With an open leg the engine accepts held variables only for values and sums.
- The dense reference takes the same arguments.

**Checks:** default calls bitwise equal to before (3,816 arrays by the implementer; 1,133 by the reviewer, fits
included). A reviewer's own dense ground truth agrees on about 1,000 cases: every boundary treatment at each end,
stacks `C`, `K`, `W` (two axes), jets, uniform frames with gaps differing per stack element. Every engine
variable's leg rule was checked by experiment against closed calls with unit boundary vectors: 24 names carry a
leg, 20 sum it, and the 10 read at index 0 are bitwise constant along it. Across a cut: the whole's `apply` and
`entries` from the pieces' open results and from one piece's outgoing `mu` or `nu` fed to the other as a
per-sample vector; the blocks of `g` in rounds; a tangent varying in both pieces from the pieces' block transfer
matrices; both layers. Under `jit` one trace serves three different boundary vectors (the vector is an operand).

**The nine assumptions of `SEGMENTS_AND_ENVIRONMENTS.md` section 5:** none is built in (reviewer). Recorded there
already and unchanged: the point's last center in `G` and in the apply `z` (3), and the seed entering on the right
(7).

**What tier 3 will have to change in this build** (the implementer): starts become sums (the apply seed start is
`seed · b_right` plus a tilde partner); partner arguments with masks in the other basis; a conversion for held
chains under open legs; the public tilde chains' contraction of the legs they do not carry is the
seed-carries-both convention and may want restating once partners exist.

**For the maintainer:** allowing an open right leg on the uniform frontend's probe methods needs either a bare
array as the return there (the return type would depend on an argument) or a `PackedVectors` that can carry axes
after the mode axis.

**Calls made:**

| Call | Alternative |
|---|---|
| An open leg runs as extra sample axes; a leg a variable does not carry is summed (tilde variables, blocks) or read at index 0 (plain and dot variables) | a leg letter in each of about 92 step strings: cost `r0` on left sweeps and `rd` on right ones where this costs `r0 · rd` on all; internal, for Part 2 |
| The same position rule (left before a variable's own axes, right after) on every engine variable that carries a leg, not only the public values | |
| `y` and the full weight with open legs have the legs' exact sizes | allow size 1 there, as for `W` and `C` |

**Corrected by the maintainer (2026-12-14):** the leaves' treatment under an open leg (computed once and broadcast,
in slice 9's follow-up) was asked for on the strength of a reviewer's timing on a small problem, numpy, a laptop
CPU. An architectural choice cannot rest on that. The change stays in for now; the question is recorded for Part 2
in `IDEA_open_leg_leaves_for_part2.md`, with what is known analytically and what is not.

## Slice 10: names (2026-12-14)

**For the changelog:**

- `probe_rescale_coordinates`, `apply_rescale_coordinates`, `t3_unscale_coordinates`, `ut3_unscale_coordinates`, the
  methods `unscale_coordinates`: `…_modes`. `check_coordinate_scales`: `check_mode_scales`.
- The rank members of `T3Frame`, `UT3Frame`, `TuckerTensorTrain`, `UniformTuckerTensorTrain` (`minimal_ranks`,
  `has_minimal_ranks`, and on frames `tangent_space_dimension`) are methods taking `left_boundary=`,
  `right_boundary=`; they were properties. A use without parentheses now yields a bound method.
- `tangent_stack_shape=` for `stack_shape=` on the geometries' `randn` and on `zeros` / `from_vector` of tangents,
  cotangents and corewise vectors.
- `local_model(base_point=)` for `frame=`; `newton_cg(start_base_point=)` for `start_frame=`; in the backend the pair
  `(frame, centers)` under those names. `model.base_point`; `model.frame` on manifold models only. The stats key
  `start_frame` is `start_base_point`; `check_given_frame` is `check_given_base_point`.
- "coordinates" for "variations" in every public and backend name (`fv_variation_shapes` → `fv_coordinate_shapes`,
  `t3variations_to_ut3variations` → `t3coordinates_to_ut3coordinates`, the engine's argument `variations=` →
  `coordinates=`, and about sixty more: the full list is in the commit). `core_variations` → `core_directions`.
- Modules `t3toolbox.frame_variations_format` → `t3toolbox.tangent_vectors`;
  `t3toolbox.uniform_frame_variations_format` → `t3toolbox.uniform_tangent_vectors`. `t3toolbox.manifold` no longer
  re-exports the tangent classes.
- Backend geometries: `zero_point_frame` → `zero_base_point`.
- Uniform coordinates are bare `(V, H)` in every backend function (the 4-tuple with shape and masks is gone).
- **An upgrade note is needed for anyone with their own geometry or oracle**: the protocol members renamed in this
  arc (`frame` → `base_point`, `base_point` → `point_cores`, `project` → `riesz`, `zero_point_frame` →
  `zero_base_point`; the oracle's `Vc=` → `centers=`, `variations=` → `coordinates=`). One of them fails silently: a
  geometry that still defines `zero_point_frame` falls back to the warm-start reference with no error.

**Checks:** no number changed: 314 arrays bitwise equal by the implementer, 1,760 arrays and 338 scalars by the
reviewer, between the trees before and after, fits included. No use of a rank member without parentheses remains
in the library, tests, docs code or examples (searched by parsing). Links and API cross-references fail in exactly
the same places before and after.

**The reviewer found, and the follow-up fixed:** a lost refusal (the backend unpacked a malformed base point
unchecked); a glossary broken by the mechanical rename (an entry referring to itself; "They make the coordinates
coordinates"); two places where "variation" meaning change had become "coordinate"; the tensor's input coordinates
still sharing the word with a frame's coordinates in the fitting module.

**"variation" left unchanged, on purpose:** about thirty occurrences meaning a variation of a core (raw core
variations; the lift); "Variational" in a book title; the docs page file `docs/frame_variations.md`; release notes
and history.

**Calls made:**

| Call | Alternative |
|---|---|
| In the backend, a function that takes uniform coordinates with no frame takes the four masks of the arrays' legs `(down, up, left, right)`; a corewise caller passes the masks of the corewise frame `(B, G, G, G)`, the point's two dressed as four | take the point's two masks in the corewise case: two forms of one function |
| The rank members' caches were dropped: the default call is `O(d)` integer arithmetic | keep a cache for the default arguments |
| A tensor's `has_minimal_ranks()` on a tensor with a wide leg answers for the legs closed with ones; a frame's raises (rule 4.1). The two now have the same signature and differ there, as `docs/boundary_legs.md` says | |

**A mistake of the orchestrating session:** a notes commit (`61687421`) swept in the implementer's two staged file
moves without the import fixes, so the package does not import at that one commit; the next commit completes it.
Pushed history was not rewritten.

## Slice 10, second part: bare uniform coordinates; the fixes from the review of the renames (2026-12-14)

Commit `7f4318cb`. The implementer's table of every function whose form changed, with the source of its masks, is in
that commit's diff; in brief:

| Masks come from | Functions |
|---|---|
| the frame in the same call (its masks, shifted to the coordinate arrays' legs and broadcast over `K`) | `utv_to_ut3`, `utv_retract`, the two gauge projections, `utv_gauge_residual`, `utv_project_ut3_onto_tangent_space`, `utv_corewise_lift` and its transpose, `utv_align_padded_frame`, the six `utv_` sampling functions |
| an argument `masks = (down, up, left, right)` of the legs, with `shape` | `ufv_apply_coordinates_masks`, `utv_corewise_inner`, `ufv_weighted_norm`, `ufv_weighted_inner`, `ufv_weights_consistent`, the three `ufv_` sharing functions, `ut3coordinates_to_t3coordinates`, `ufv_coordinates_sum_stack` (which returns `(coordinates, masks)`) |
| nothing: no mask is read | the stack, unstack and sum-over-`K` functions, `ufv_coordinates_reverse`, `ufv_absorb_weights` |

New: `ufv_masking.ufv_corewise_coordinate_masks(point_masks)`, the masks of the corewise frame `(B, G, G, G)`, the
one place where a point's two masks are dressed as four. Gone: the frontend's `_variations_data`, `_variations`, the
geometries' `_variations(var_sc)`, the alias `UCoordinatesData`. The lift's core directions are a bare pair
`(Bdot, Gdot)` and the uniform geometries' argument is `core_directions`.

**Checks:** 1,308 arrays bitwise equal against the tree before (201 backend, on frames with gappy masks, real slots
away from index 0, junk in the padding, `K = (3,)`, `C = (2,)` with differing masks; 1,107 frontend, fits
included). Before moving `riesz` and `retract` from the geometry's held masks to the frame's, the implementer
instrumented the old tree: the two agreed at all 9,722 calls made by 16 test files. Full gate and guard pass
(2,413 tests).

**Calls made:**

| Call | Alternative |
|---|---|
| `t3coordinates_to_ut3coordinates` returns bare `(V, H)`; the masks are those of the frame converted at the same widths | return `((V, H), masks)` |
| `ufv_padded_centers(old_centers, old_masks, frame)` reads `shape` from the new frame (a padded frame of the old point has the same mode sizes) | pass `shape` |
| The uniform `UT3FrameWeights.is_consistent_with` takes a tangent only; `ufv_weights_consistent(coordinates, masks, weights)` is the form for raw data. The ragged twin still takes a tangent or a bare pair | accept a pair with masks on the frontend |
| Two tests that asserted a backend function's output masks now assert a bare pair of the input's shapes | |

**Left:** the stacking helpers' `n_supercores` argument (only frames use it now); `UT3CorewiseTangent.data` is still
a plain-UT3 tuple; the prefixes `fv_`, `ufv_` and the aliases `bvf`, `ubvf` no longer spell their words.

**The review of `7f4318cb`:** no number on real entries changed or can change: read function by function, the masks
are provably those of before on every path the library reaches; 2,108 arrays bitwise equal by the reviewer's own
experiment, padding included (16 configurations: `K` of `()`, `(1,)`, `(2,)`, `(2, 3)`; `C` up to two axes with
masks differing per element; four different widths; junk in all padding; boundary legs up to size 4 left open).
Found, and fixed in the commit that follows: the backend-uniform column of seven how-do-I tables still showed the
4-tuple forms (the programs under them were right); the lift test's check of the padding had been narrowed to one
leg (now every leg of `Gdot` and `Bdot`); `ufv_coordinates_sum_stack` had no test, before or after (one written by
hand, with masks differing along the summed axis); leftover `[:2]` on bare pairs; three signature comments without
shapes; a tuple passed to the uniform `is_consistent_with` raises a `TypeError` naming the backend function.

**Noted by the reviewer, left:** the uniform manifold geometry's `inner` reads the masks the geometry holds while
`riesz`, `retract` and `lift` read the frame's. They agree on every path the optimizers reach (`base_point` builds
the frame from the held masks; a given base point is checked for exact mask equality; the alignment loops call
`with_frame` first); a direct backend caller who passes a frame the geometry was not built for gets the two on
different masks, as before this change. `ufv_padded_centers` takes two arguments that are `None` together; it
could take the old frame's data and read the masks from it. `n_supercores` in the stacking helpers is now always 4.

**For the changelog, in addition:** `stats['start_frame']` is `stats['start_base_point']`; code that reads the old
key gets a `KeyError`.
