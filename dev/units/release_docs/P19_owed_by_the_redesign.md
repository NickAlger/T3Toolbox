# What the redesign of frames, tangents and geometries owes the documentation slice (P19)

_Written 2026-12-14, when the redesign was closed out. The redesign (ten slices, 2026-12-12 to 12-14) changed
released behaviour in many places and wrote nothing into `CHANGELOG.md` or `docs/release_notes.md`: that is P19's
work (`07_REMAINING_PART1.md`, section 6). This page holds what P19 needs from it, lifted out of the redesign's
build notes before they were archived (`dev/archive/simplification_redesign_2026-12-14/design/build_notes.md` has
the checks and the reasons behind each item). The names of before and after, in one table:
`dev/archive/refactor_notes_2026-12-20/names_after_the_redesign.md`._

## 1. For the CHANGELOG, slice by slice

The lists are as they were written when each slice landed, in the order built. **A later slice sometimes renamed
or removed what an earlier one introduced**, so read them in order and let the later one win. The known cases:

- Slice 7's line that Newton-CG applies the Riesz map once per iteration was reversed: the entry "CG restored"
  below is what is in the library.
- Step 5b added `get_minimal_ranks`, `get_tangent_space_dimension`, `has_structurally_minimal_ranks` on frames;
  slice 10 removed them (the members are methods under the old names).
- Slices before 10 say `stack_shape=` for the stack of vectors, `start_frame=`, `frame=` on `local_model`,
  "variations", `frame_variations_format`; slice 10 renamed all of these.
- Slices before 9 say the sampling functions take no boundary arguments; slice 9 added them.

### Slice 2a: boundary arguments on the ragged T3 (2026-12-12)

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

### Slice 2b: boundary arguments on the uniform T3 (2026-12-12)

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
- Also fixed by this slice: findings A and B of `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md` (the norm of
  `UT3Tangent.to_ut3()` was 0; `ut3_norm` wrong on the output of `ut3_add`).

### Step 3a: the backend algebra takes the point as centers (2026-12-12)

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

### Step 3c: the sampling engine reads the point from the centers (2026-12-12)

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

### Step 3b: the backend optimization code holds the point as centers (2026-12-12)

**For the changelog (users of the backend):**

- `*GeometryOps.frame(x)` is now `base_point(x)` and returns `(frame, centers)` (centers `None` on the corewise
  geometries). The old `base_point(frame)` is `point_cores(frame, centers)`. Calling `base_point` with a frame raises.
- `precompute`, `retract`, `point_tangent`, `curvature_precompute` take the centers. `zero_point_frame` returns
  `(frame, zero centers)`. The `aligned_augmented_frame` member's `project` is `project(frame, centers, hint)`.
- `ManifoldCurvatureData` has a field `point` (the point's cores; uniform: in the layout of `ufv_point_cores`).
- On a shared manifold geometry `project` raises without `aux`: the companion depends on the point, not only on
  the frame.
- `LeastSquaresOracle.query(centers=)` replaces `Vc=`. `local_model(frame=, centers=)` requires both.
  `newton_cg(start_frame=, start_centers=)` requires both. `Regularizer.gradient(geom, frame, centers, aux)`.
- `fv_augmented_centers`, `ufv_augmented_centers` are public.
- A custom geometry whose `zero_point_frame` returns a bare frame now fails with an unhelpful arity error
  (worth a line in the changelog).

### Step 5a-R: the ragged frontend nouns and the ragged manifold geometry (2026-12-12/13)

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
  `(T3BasePoint, T3Weights)`; `fv_aligned_augmented_frame` a pair `(T3BasePoint, movements)`. A given start for a fit
  (`start_frame=`, `local_model(frame=)`) is a `T3BasePoint`.
- A fit with a given start returns the same tensor in another gauge than before (raw cores differ by 30 to 55%;
  losses agree to 2e-14): the centers are now passed exactly where they were read back out of the frame.
- Frontend re-exports gone: `fv_to_t3`, `check_fv_pair`, `check_fw_pair`, `fv_absorb_weights`.

### Step 5a-U: the uniform frontend nouns; one manifold geometry for both layers (2026-12-13)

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
  weights; `ufv_aligned_augmented_frame` a pair with the movements. A given uniform start is a `UT3BasePoint`.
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

### Step 4: genuine end cores; frames of open tensors (2026-12-12)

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

### Step 5b: the boundary rule on the metric and gauge members; squash, cut and join (2026-12-12)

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

### Slice 7: the Newton system typed; the solver (2026-12-12)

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

### Slice 8: the corewise vector classes; one corewise geometry (2026-12-12)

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

### CG restored to two projections per iteration (2026-12-13)

**For the changelog:** Newton-CG is plain CG on the sandwiched system `Π H Π p = −Π g`, as before this arc; the
local model's `gradient` and Hessian products are covectors and the solver applies the projections. No
preconditioner argument.

### Slice 9: sampling with boundary data and open legs (tiers 1 and 2) (2026-12-13)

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

### Slice 10: names (2026-12-14)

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

### Slice 10, second part: bare uniform coordinates; the fixes from the review of the renames (2026-12-14)

**For the changelog, in addition:** `stats['start_frame']` is `stats['start_base_point']`; code that reads the old
key gets a `KeyError`.

## 2. Fixed: wrong answers that were in 2026.5.0

Each was found during the arc and is fixed on the branch. For the CHANGELOG's "Fixed".

| What was wrong | How wrong |
|---|---|
| Uniform `norm()` with a left boundary rank above 1; the norm of a uniform tangent's T3 | 321.85 against 283.67; the tangent's norm came out 0 |
| Uniform orthogonalization with gaps in an end mask | every entry of the result wrong |
| The uniform shifted tangent and the uniform retraction on wide boundary legs; the uniform lift's last slot; the center and lift factors on wide legs | up to 160% |
| The uniform orthogonal representation with open legs returned a frame whose point was not the tensor | |
| Tangents at `x` and `2x` were refused as being at different frames | they share a frame now |
| `t3svd(assume_orthogonal=True)` on a wide closed leg; a frame made with `already_left_orthogonal=True` | truncation error 0.55 where 0.07 is right; both raise now |
| The optimizers on a shared manifold geometry from an untied start | ran at a point off the shared manifold; the two layers disagreed from step 1. They tie the start now |
| The uniform optimizers on `COREWISE` reduced a non-minimal start | another objective than the ragged layer under a regularizer |
| The safe-mode check cached a jax tracer | every later fresh `jit` trace raised |
| The uniform layer closed boundary legs inside `+`, `sum_stack` and `from_t3` | a sum of open tensors lost its legs |
| The frontend `t3_orthogonal_representations` returned the centers under the name "variations"; read as a tangent they were `2d·x` | it returns a base point now |

## 3. The upgrade note

**For anyone with their own geometry or oracle.** The protocol members were renamed:

| Old | New |
|---|---|
| geometry `frame(x)` | `base_point(x)`, returning the frame and the centers |
| geometry `base_point` (the point's cores) | `point_cores` |
| geometry `project` | `riesz(frame, coordinates, aux)` |
| geometry `zero_point_frame` | `zero_base_point`, returning a pair with zero centers |
| oracle `query(..., Vc=, variations=)` | `centers=`, `coordinates=` |
| `curvature_precompute`'s gradient argument | `misfit_riemannian_gradient` (the Riesz image, a vector); `CurvatureState.misfit_gradient` is the covector |

Most fail loudly (a `TypeError` or an `AttributeError`). **One fails silently:** a geometry that still defines
`zero_point_frame` is not found under the new name, so with `g0_reference=None` the optimizer falls back to the
warm-start reference and the stopping thresholds change, with no error. A geometry whose `zero_point_frame` returned
a bare frame fails with an unhelpful arity error once renamed.

**For a user with saved data or outside code:**

- A frame or base point saved before the redesign fails `is_orthogonal`: its end cores hold the old remainders.
  Rebuild it from the point (`MANIFOLD.base_point(p.to_t3())`).
- A saved frame, base point, tangent or cotangent records its class, and `load` refuses a file of another class. Old
  files still load.
- On `shared(COREWISE, s)` the local model's `gradient` holds the covector's raw coordinates; its Riesz image is the
  group mean it used to hold.
- `stats['start_frame']` is `stats['start_base_point']`: code reading the old key gets a `KeyError`.
- The rank members (`minimal_ranks`, `has_minimal_ranks`, `tangent_space_dimension`) are methods: an access without
  parentheses yields a bound method, and `if frame.has_minimal_ranks:` is always true.
- Regularized fits on `MANIFOLD` or a shared manifold are not bitwise equal to 2026.5.0's (the regularizer's term
  sits inside the covector the solver projects); they agree to rounding.

## 4. Pages and docstrings the redesign left stale

P19 is prose; these are the places known to be wrong or behind, beyond what `07_REMAINING_PART1.md` already lists.

| Where | What |
|---|---|
| `docs/transposes.md` | an old argument order `(c, ww)` and `sum_over_probes`; which function returns which type (a transpose returns a cotangent) is not said in a user's terms |
| `docs/entries_apply_probe.md` | the ambient column; section 8 names functions that no longer exist |
| `docs/fitting_and_optimization.md` | section 3 describes types that no longer exist (`SamplingKind`, `least_squares_problem`, `Problem`); `geometry_aux` |
| `docs/batching_and_stacking.md` | `sum_over_probes` (the flag is `sum_over_samples`) |
| `docs/padded_frame_cone.pdf` | not rebuilt |
| `docs/frame_variations.md` | the file keeps its old name; its text says coordinates |
| `docs/glossary.md` | about a dozen entries name things the sampling refactor removed or renamed, older than the redesign: `sum_over_probes`, `chunk_size` with `estimate_chunk_size` and `max_chunk_size_within`, `corewise_hessian`, `least_squares_problem` and `LeastSquaresSetup`, `entries_derivatives`, `point_forward`, `val_sample` / `val_data`, `tt_zipper_tangent_*`. The entries the redesign touched were brought up to date on 2026-12-14 |
| docstrings, throughout | about 700 names in single backticks, which render as italics and link nothing |
| the how-do-I pages | checked by their guard at every step of the redesign; their backend-uniform columns were ported by hand and are worth a read |

Written during the redesign and current: `docs/boundary_legs.md`, `docs/tiers_and_preconditions.md`,
`docs/contributor/boundary_internals.md`, the section of cases in `docs/contributor/numerical_contract_catalog.md`,
the "Architecture" and "Errors and checks" parts of `CLAUDE.md`, and the docstrings of the frame, base point,
tangent, cotangent and geometry classes.

## 5. The docstring guidelines: what reviewers observed

The guidelines used in the redesign are now `docs/contributor/docstring_guidelines.md`. Reviewers judged the new
docstrings by them and reported the following. The maintainer read these on 2026-12-13, found the deviations minor,
and left the guidance alone; they are here in case the documentation slice revisits it.

| Observation | How often |
|---|---|
| Every new docstring has an `Examples` heading, as the rest of the library does (the page now says so) | four reviewers |
| "The example checks the defining identity" produced examples that all end in `True` and show nothing a call returns; one printed result beside the identity would help | two |
| Aim G, "what must hold", produced lists of what a function does not read, pulled layout mechanics into introductions, and made it easy to document a hazard where it could have been designed out | three |
| A class docstring was written for the specification's future state, not for the library at that commit | one |
| Doctest setup runs to 9 to 12 lines; small named constructors for examples were suggested and deferred | the trial |
| What worked: the first sentence states the result; one page holds a shared explanation and each docstring says what is specific; the diagrams, most of all the slot diagrams of `T3Frame` | throughout |

One observation was wrong and is not to be acted on: the rendered pages do show a function's signature with its
comments.
