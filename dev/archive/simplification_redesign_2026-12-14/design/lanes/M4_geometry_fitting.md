# M4: the geometries, the local model, the fitting glue, and the padded frames, mapped onto SPEC

Lane files (all under `t3toolbox/`): `backend/optimization/geometry.py` (all), `backend/optimization/optimizers.py`
(protocol, `LocalModel`, the references, the padded start, the optimizers' geometry uses, the pytree registration),
`backend/optimization/regularization.py`, `backend/optimization/fitting.py` (`LeastSquaresOracle.query`), the frontend
`fitting.py` and `optimizers.py` (the translation layer), and the carrier / center / store-layout handling of
`backend/algebra/padded_frames.py` and `uniform_padded_frames.py`. Members were listed with an `ast` script
(`m4/list.py` beside this file); every row below rests on the line cited.

Notation as in SPEC: `L[e]` at site `e`, `R[e]` at site `e+1`, `e = 0..d-2`; "bond b" is the library's bond
numbering `0..d`; "the carriers" are today's `L[d-1]` and `R[0]`.

---

## 1. Mapping table

Fates: **same**, **inside** (body only), **signature**, **moves**, **renamed**, **merges**, **leaves** (SPEC 9 reason),
**new**, **undecided**. "`+centers`" means the argument `centers: typ.Tuple  # (Vc, Hc), len=d each, stack C` is added.

### 1.1 `backend/optimization/geometry.py`: module level

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `__all__` L83 | export list | inside | | `fv_base_point_tangent`, `ufv_base_point_tangent` replaced by SPEC's `fv_point_coordinates` (and its uniform twin) | |
| `canonical_groups` L98 | re-export of the sharing partition | same | | | fitting.py frontend (via `with_sharing`) |
| `DEFAULT_CURVATURE_DAMPING` L100 | constant | same | | | 2 |
| `t3_left_orthogonal_norm_sq` L106 | `‖x‖²` of a left-orthogonal T3 = `‖last TT core‖²` | inside (doc) | same signature | the comment "a frame's `(D,L)`" goes: a frame no longer holds a point; the base point's left-canonical cores are `(D, L + (Hc[d-1],))`, so for a base point this is `‖Hc[d-1]‖²` | `point_norm_sq` L384; `fv_operations.py:294` |
| `fv_base_point_tangent(frame)` L121 | the point as a gauged tangent: zeros except last TT slot `= L[d-1]` (the carrier) | renamed + signature (SPEC 4) | `fv_point_coordinates(centers) -> (V, H)`, zeros except `H[d-1] = Hc[d-1]` | reads `Hc[d-1]` instead of `frame[2][-1]`; zeros' shapes from `centers` (no `fv_variation_shapes(frame)`) | `point_tangent` L391 |
| `ufv_base_point_tangent(frame_data)` L138 | uniform twin | renamed + signature | `ufv_point_coordinates(centers_sc) -> (V_sc, H_sc)` | `Hc_sc[-1:]` instead of `left_sc[-1:]` (L154-155); shapes from the center supercores | UM `point_tangent` L937 |
| `t3_alias_tied_tucker_factors` L159 | one array object per sharing group | same | | | CW `retract` L609 |
| `ManifoldCurvatureData` L180 (+ fields L188-191, `eps` L194) | exact Hessian per-frame data | same, or **+1 field** (see G19) | if G19 is taken: a field holding the base point's left-canonical cores (name needed) | `z_sweep` (L190 comment) is at `(D, L + (Hc[d-1],))`, not `(D, L)` | `curvature_precompute` |
| `_lift_sigma_min` L198 | smallest lift singular value | same | | reads `lift_factors` only | L236 |
| `_manifold_curvature_data(frame, g, cd, shared)` L219 | body of `curvature_precompute` | signature | `(frame, centers, misfit_gradient, curvature_damping, shared_data=None)` | `fv_lift_factors(frame, centers, cd)` / `fv_tied_lift_factors(frame, centers, cd, shared)` (both read the carrier today: R11 1.2); L235 `(frame[0], frame[2])` → the base point's cores `(D, L + (Hc[d-1],))` | L522, L523 |
| `_sharing_labels` L242 | partition as per-mode labels | same | | | L460, L1014 |
| `_structurally_zero` L256 | point has a zero rank | same | | indexes the **point's** TT counts `[1:-1]` (d+1, bond-indexed): not a frame store | L455, L1007 |
| `_require_frame_form` L269 | structural guard against `(B,G,G,G)` | undecided → likely **leaves** | if kept, called only from members that take a manifold frame | its callers (`base_point(frame)`, `point_tangent(frame)`) leave or change; with no `(B,G,G,G)` built anywhere (SPEC 3.6) its stated reason goes; L284 message names `geom.frame(x)[0]` | 6 members |
| `_var_masks_for` L664 | broadcast held masks over `K` | undecided | | depends on whether the masked `utv_` functions accept `C` masks broadcast over `K` (SPEC 6 drops the `K`-fold copy) | UM, UC `_variations` |
| `_uniform_point(frame_data)` L677 | the point `(D, L)` with `(down, left)` masks | signature | `_uniform_point(frame_data, centers_sc)` | TT supercore = `L_sc` + `Hc_sc[-1:]` at common widths; TT mask = one-slot prefix + `left` + one-slot prefix (G8) | L739, L1101 (masks only), L1110 |
| `_uniform_lift_sigma_min` L686 | uniform twin of `_lift_sigma_min` | inside | | L698 `left[1:-1]`, `right[1:-1]` → `left`, `right` (all internal bonds) | L740 |
| `_uniform_manifold_curvature_data` L719 | uniform body | signature | `+centers_sc` | `ufv_lift_factors(frame_data, centers_sc, cd)`; L736 the slot-mask function (G9); L739 `_uniform_point(frame_data, centers_sc)` | L1083-1084 |
| `_ufv_padded_centers(old_variations, frame_data)` L743 | old centers zero-padded into a compacted padded frame | signature | `(old_centers_sc, old_frame_masks, frame_data)` | L764 reads the old centers' variation masks `old_variations[3]`; they become the slot masks of the old frame (G9: same form) | L1019 |
| `_uniform_additive_retraction` L1113 | corewise `cores += v` on supercores | same | | | UC `retract` |
| pytree registration L1264-1277 | curvature data as leaves | same | | +1 leaf if G19 | |

### 1.2 `ManifoldGeometryOps` (L290)

| today | what it is | fate | under the design | what changes (what the body reads from `centers` that it read from the frame) | callers |
|---|---|---|---|---|---|
| `groups` L304 | sharing partition | same | | | |
| `with_sharing` L306 | restrict to tied | same | | | fitting.py:752 |
| `frame(x)` L310 | `(frame, centers)` at `x` | renamed | `base_point(x_cores) -> (frame, centers)` | none in the body; the name now means what today's `base_point(frame)` does not (G3) | optimizers 553; L459 |
| `stack_shape(x)` L326 | `C` of raw cores | **conflict**: SPEC removes; keep (G6) | same | | optimizers 550, 616, 695; geometry 456, 478 |
| `base_point(frame)` L334 | the point `(D, L)` read off the frame | leaves (the point is not in the frame) | replaced by the base point's cores from `(frame, centers)` (G7) | reads `Hc[d-1]` as the last TT core | optimizers 361; L541 |
| `precompute(frame)` L344 | shared companion | signature | `precompute(frame, centers)` | `fv_shared_frame_data(frame, centers, groups)`: today it reads the carrier through `fv_center_factors` (sharing.py:553) | L361, L369, L524; optimizers 567, 876, 958 |
| `project(frame, v, aux=None)` L355 | gauge projection Π (+ tied pass) | renamed (SPEC 4) | `riesz(frame, coordinates, aux)` | the `aux is None` fallback `self.precompute(frame)` can no longer run on a shared geometry (no centers): `aux` required when `groups` (G1) | 13 sites, optimizers 379-445, 571, 876, 958; regularization 94, 97; fitting.py:960 |
| `retract(frame, v, aux=None)` L363 | T3-SVD retraction | signature | `retract(frame, centers, coordinates, aux)` | `tv_retract(frame, centers, v, ...)` adds `Hc[d-1]` to the last TT coordinate instead of the carrier; truncation ranks read from `centers`' shapes / `rL` with boundary 1 | optimizers 451 |
| `inner(a, b)` L371 | coordinate dot | same | | | 12 |
| `point_norm_sq(x)` L377 | `‖x‖²` of any point | same | | regularizer's (SPEC 4) | regularization 88 |
| `point_tangent(frame)` L387 | `v_X` from the carrier | signature, **conflict** with SPEC's removal (G7) | `point_tangent(frame, centers) -> fv_point_coordinates(centers)` | reads `Hc[d-1]` instead of `frame[2][-1]` | regularization 91 |
| `point_data(x)` L393 | the point as the oracle reads it | **conflict**: SPEC removes as "the identity"; it is not the identity on the uniform layer (G6) | same | | optimizers 617 |
| `zero_point_frame(frame)` L401 | canonical frame at `0` | signature (return type) | `zero_point_frame(frame) -> (frame0, centers0)` with `centers0 = 0` | the zero tensor is zero centers, not zero carriers (SPEC 5); name to the rename slice | optimizers 900-912 |
| `with_frame(frame)` L411 | geometry at a frame's structure | same | | | optimizers 956, 1138 |
| `aligned_padded_frame(...)` L418 | aligned padded start | inside (+return shape G14) | same arguments; returns `(frame, centers, movements, seconds)` or `((frame, centers), movements, seconds)` | L456 `self.stack_shape(point)`; L459 `self.base_point(x_old)`; L465 centers as today; frame from `_fv_aligned_padded_frame` now `d − 1` | optimizers 1090 |
| `require_frame_structure(x, frame)` L468 | structural check of a start frame | signature | `require_frame_structure(x_cores, frame, centers)` | L478 `_frame_core_shapes` gives `d−1` left/right shapes; add a check of `centers` against `fv_variation_shapes(frame)` | optimizers 559 |
| `curvature_precompute(frame, g, aux, cd)` L489 | exact Hessian data | signature | `curvature_precompute(frame, centers, misfit_gradient, aux, curvature_damping)` | passes `centers` to `_manifold_curvature_data`; L519 `len(frame[0]) == 1` reads `D` (d entries): same | optimizers 573 |
| `lift(frame, v, data)` L526 | coordinates → raw core directions | same | | `tv_corewise_lift` does not read the frame's values (tv_operations.py:525-526); the point enters only through the lift factors | optimizers 405, 425 |
| `lift_transpose` L532 | adjoint | same | | | optimizers 422 |
| `tangential_curvature(frame, θ, data)` L536 | `K_{grad f} θ̂` at the point | signature (or same, G19) | `tangential_curvature(frame, centers, core_directions, data)` | L541 `self.base_point(frame)` → `(D, L + (Hc[d-1],))` | optimizers 420 |

### 1.3 `CorewiseGeometryOps` (L545)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `groups`, `with_sharing` L560-564 | | same | | | |
| `frame(x)` L566 | `((B,G), None)` | renamed | `base_point(x_cores) -> ((B, G), None)` | none | as M |
| `stack_shape` L577 | | same (G6) | | | |
| `base_point(frame)` L585 | identity + form guard | leaves | callers use `frame` (it is the point) | | L606, L623 |
| `precompute(frame)` L593 | `None` | signature | `precompute(frame, centers) -> None` | | |
| `project` L597 | identity / group mean | renamed | `riesz(frame, coordinates, aux)` | `frame` unread (G17: frontend may pass the point or `None`) | |
| `retract` L603 | `(B,G) + v` | signature | `retract(frame, centers, coordinates, aux)` | L606 `self.base_point(frame)` → `frame`; `centers` (None) unread | |
| `inner` L611 | Euclidean dot | same | | | |
| `point_norm_sq` L616 | `Σ‖core‖²` | same | | | |
| `point_tangent(frame)` L621 | the cores | signature (G7) | `point_tangent(frame, centers) -> frame` | | |
| `point_data` L625 | identity | same (G6) | | | |
| `zero_point_frame` L633 | `None` | same | | | |
| `curvature_precompute` L640 | `()` | signature | `+centers` (unread) | | |
| `lift`, `lift_transpose` L648-654 | identity | same | | | |
| `tangential_curvature` L656 | `None` | signature iff M's changes | | | |

### 1.4 `UniformManifoldGeometryOps` (L778)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `shape`, `masks` L794-795 | the point's rank structure (static) | same | | point masks stay `d+1` TT bonds (a point, not a frame) | |
| `var_masks` L796 | `(down, up, left[:-1], right[1:])` | inside | the SPEC 6 slot masks (G9: same 4-tuple content) | built from `d−1` frame masks with boundaries added | `_variations`, L1013, L1038 |
| `groups` L797 | | same | | | |
| `from_point` L800 | geometry at a minimal point | inside | | L829-830 takes `variation_data[3]` (the centers' masks); becomes the slot masks of the returned frame, i.e. `from_frame(ut3_orthogonal_representations(x0)[0], x0 masks, sharing)` after the minimal check | fitting.py:1033 |
| `from_frame(frame_data, plain_masks, sharing)` L834 | geometry from a frame in hand | inside | | L850 slot masks from `d−1` frame masks | fitting.py:1032; L964 |
| `with_sharing` L853 | | same | | | |
| `n_stack` L858 | `|C|` | same | | | none outside the class (UC's own) |
| `_variations` L863 | re-attach held masks | undecided | | `UT3VariationsMasks` goes (SPEC 6); the masked `utv_` functions decide what they take | |
| `frame(x_sc)` L868 | `(frame_data, centers_sc)` | renamed | `base_point(x_sc)` | L880 `(variations[0], variations[1])` → the second output is already centers | |
| `stack_shape` L882 | | same (G6) | | | |
| `base_point(frame_data)` L889 | `(D_sc, L_sc)` | leaves | `_uniform_point(frame_data, centers_sc)` (G7, G8) | | |
| `precompute` L894 | uniform companion | signature | `+centers_sc` | `ufv_shared_frame_data(frame_data, centers_sc, groups)` | |
| `project` L901 | Π, bare pair | renamed | `riesz(frame_data, coordinates, aux)` | aux required when shared (G1) | |
| `retract` L912 | `utv_retract` | signature | `+centers_sc` | `utv_retract(frame_data, centers_sc, ...)` (shift from `Hc_sc[-1]`; truncation ranks from the point's masks: `self.masks`, not `frame_left_mask`) | |
| `inner` L923 | masked dot | same | | | |
| `point_norm_sq` L928 | `‖v_X‖²` | inside | | `_, c = self.base_point(x_sc); v = ufv_point_coordinates(c)` instead of `point_tangent(self.frame(x_sc)[0])` | regularization 88 |
| `point_tangent` L933 | | signature (G7) | `point_tangent(frame_data, centers_sc)` | | |
| `point_data` L939 | `(B_sc, G_sc, shape, masks)` | same (G6) | | | |
| `zero_point_frame` L949 | | signature | returns `(frame0, centers0 = 0)` | | |
| `with_frame` L959 | geometry at a frame's structure | inside | | L964 point masks `(frame_data[5][0], frame_data[5][2])` → down + (one-slot prefix, `left`, one-slot prefix) (G8) | optimizers 956, 1138 |
| `aligned_padded_frame` L966 | | inside | | L1012 `old, old_centers = ut3_orthogonal_representations(x_old)`; L1013 level widths from `self.var_masks` (G9); L1019 `_ufv_padded_centers(old_centers, old[5], frame)` | |
| `require_frame_structure` L1022 | | signature + inside | `+centers_sc` | L1038 slot masks; **L1042-1044 delete** (boundary masks are not stored; indices `[-1]`/`[0]` would now be internal bonds, G10); L1045-1051 widths unchanged | |
| `curvature_precompute` L1056 | | signature | `+centers_sc` | | |
| `lift` L1087 | | inside | | L1093 `ufv_variation_masks_over_stack(frame_data[5], ...)` → slot masks over `K` | |
| `lift_transpose` L1097 | | inside | | L1101 the point's masks from the frame's masks (G8) | |
| `tangential_curvature` L1105 | | signature (G19) | | L1110 `_uniform_point(frame_data, centers_sc)` | |

### 1.5 `UniformCorewiseGeometryOps` (L1131)

| today | fate | under the design | what changes |
|---|---|---|---|
| `shape`, `masks`, `groups`, `from_point`, `with_sharing`, `n_stack` | same | | |
| `var_masks` property L1165 | inside | `(tucker, tucker, tt[:-1], tt[1:])` written directly | L1171 builds a fake four-store frame mask `(tucker, tucker, tt, tt)` — the `(B,G,G,G)` mask pattern — and shifts it; the new slot-mask function takes `d−1` frame masks, so the trick breaks (G9) |
| `_variations` | undecided | as UM | |
| `frame(x_sc)` L1176 | renamed | `base_point(x_sc) -> ((B_sc, G_sc, shape, masks), None)` | |
| `stack_shape`, `point_data`, `point_norm_sq`, `inner`, `zero_point_frame`, `lift`, `lift_transpose` | same | | |
| `base_point(frame_data)` L1194 | leaves | `(frame_data[0], frame_data[1])` inline | |
| `precompute` | signature | `+centers` (unread) | |
| `project` L1205 | renamed | `riesz` | |
| `retract` L1212 | signature | `+centers` (unread) | L1214 `self.base_point(frame_data)` → `frame_data[:2]` |
| `point_tangent` L1225 | signature (G7) | `(frame_data, centers) -> frame_data[:2]` | |
| `curvature_precompute`, `tangential_curvature` | signature iff M's | | |

### 1.6 `backend/optimization/optimizers.py`

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `Tangent`, `Cores` L70-71 | type aliases | same | | | |
| `Geometry` protocol L74-175 (doc + 10 stubs) | what an optimizer needs | inside | stubs: `base_point(x)`, `stack_shape(x)`, `precompute(frame, centers)`, `riesz(frame, coordinates, aux)`, `retract(frame, centers, coordinates, aux)`, `inner(a, b)`, `point_norm_sq(x)`, `point_tangent(frame, centers)`, `point_data(x)`; optional `zero_point_frame` returning a base point; exact members with centers | doc L87-99 (centers vs point), L104-108, L118-128, L134-145 rewritten; `base_point(frame)` stub L150 goes, `frame` stub L147 renamed | docs |
| `Oracle.query(... Vc=...)` L218 | the oracle protocol | signature (SPEC 5) | `query(frame, batch, want, centers=None, variations=None, core_directions=None, held=None)` | `centers=` replaces `Vc=` | |
| `_HESSIAN_MODES`, `_NEWTON_HESSIAN_MODES`, `_EXACT_GEOMETRY_MEMBERS`, `_check_hessian`, `_require_output`, `_require_exact_capable` L237-279 | validation | same | | | |
| `CurvatureState` L283 | exact-mode companion | same | | | |
| `LocalModel` fields L324-334 | geom, oracle, batch, frame, centers, held, f, regularizer, geom_aux, curvature | inside | same fields | `centers` comment: always the base point's centers on a manifold geometry (a manifold model without centers is no longer possible, G5); `None` on corewise. No point-cores field needed (§2.4) | |
| `LocalModel._Vc` L337 | `centers[0]` | leaves (one-liner of a field; SPEC 5 passes `centers`) | `centers=self.centers` at each query | | L370, 378, 387, 392, 401, 406, 426 |
| `is_exact`, `_has_curvature_term`, `_require_exact`, `misfit`, `objective` | | same | | | |
| `regularization` L358 | `ρ(x)` at the model | inside | | `self.geom.base_point(self.frame)` → the point's cores from `(frame, centers)` (G7) | `objective` |
| `residual` L368 | `r` | inside | | `centers=` | |
| `gradient` L374 | `Π Jᵀ M r (+ g_R)` | inside | | `riesz`; `regularizer.gradient(geom, frame, centers, aux)` | |
| `jacobian`, `gn_quadratic`, `hvp`, `curvature_hvp`, `quadratic`, `curvature_quadratic` L384-448 | model actions | inside | | `centers=`; the input `project(frame, p)` is applied to a **vector** (G2); `riesz` on outputs | |
| `_curvature_from` L414, `_curvature_block` L424 | curvature term | inside | | `tangential_curvature(frame, centers, ...)` if G19 not taken | |
| `retract` L450 | `R_x(p)` | inside | | `geom.retract(self.frame, self.centers, p, aux)` | |
| `local_model(..., frame=, centers=)` L454 | build | inside (doc) | same | `frame=` on a manifold geometry needs `centers=` (G5); doctest unchanged | |
| `_local_model_phases` L526 | build body | inside | | L547-548 add "frame without centers raises on a manifold geometry"; L553 `geom.base_point(x)`; L559 `require(x_cores, frame, centers)`; L561 `Vc` gone; L563/565 `centers=centers`; L567 `precompute(frame, centers)`; L573 `curvature_precompute(frame, centers, ...)` | `local_model`, newton_cg 2333 |
| `point_objective` L579, `_point_objective_parts` L612, `_scored` L621 | objective at a point | same | | uses `point_data`, `stack_shape` (G6) | many |
| `flat_draw`, `_require_draw`, `_array_leaves`, `_prepare_jit_inputs`, `_jit_engaged`, `_jitted` | | same | | | |
| `_require_unstacked` L673 | | same | | uses `stack_shape` (G6) | 4 optimizers |
| `_model_gradient`, `_mc_sgd_step`, `_adam_step` L778-829 | steps | same | | through `LocalModel` | |
| `_G0_REFERENCES`, `_check_g0_reference`, `_check_positive_reference` | | same | | | |
| `_zero_reference_gnorm(geom, oracle, batch, frame0)` L863 | `‖g(0)‖` | signature | `(geom, oracle, batch, base0)` with `base0 = (frame0, centers0)` | L875 `query(frame0, batch, ('g',), centers=centers0)`; L876 `riesz(frame0, g, aux=precompute(frame0, centers0))`; docstring L871-872 ("its last left core is zero") → "its centers are zero" | L922 |
| `_resolve_g0_reference` L880 | which reference | inside | | L912 `base0 = zpf(frame)`; L913 `base0 is None` | gradient_descent 1217, newton_cg 2349 |
| `_ALIGNMENT_OPTIONS`, `_alignment_options`, `_cone_options`, `_movement_record`, `_alignment_member` | | same | | | |
| `_alignment_projector(geom, oracle)` L942 | `project(frame, hint)` for the loops | inside | | needs `x0`'s centers at each pass frame (G4): L957 `query(frame, batch, ('g',), centers=...)`, L958 `precompute(frame, centers)` | 1065, 1134 |
| `padded_start` L977 | aligned start | inside (G14) | returns `(frame, centers, movements)` (or a base point and movements) | doctest uses `bvf.T3Frame(*frame)` and `local_model(..., frame=frame, centers=centers)` | |
| `_padded_start` L1049, `_aligned_padded_frame` L1069 | | inside | | the hint gains the old centers (G4); the four-tuple check L1091 (G14) | |
| `_cone_reference` L1114 | `'cone'` reference | inside | | L1137 `project(frame, ...)` with zero centers (G4) | |
| `gradient_descent`, `mc_sgd`, `adam` L1155-1338 | optimizers | same | | through `LocalModel`, `_resolve_g0_reference` | |
| `newton_cg` L2009 (uses at 2250-2455) | | inside | | L2295 "a given start frame has none (D3)" goes: `start_frame=` must come with centers (G5); L2333-2337 unchanged otherwise | |
| `_lift_diagnostics`, `_gauss_newton_view` | | same (doc) | | L2002-2004: the "start frame without centers compiles one more program" case disappears | |
| pytree `LocalModel` L2553-2559, `CurvatureState` L2561 | | same | | §2.9 | |

### 1.7 `backend/optimization/regularization.py`, `backend/optimization/fitting.py`

| today | fate | under the design | what changes |
|---|---|---|---|
| `require_unstacked_for_regularizer` L26 | same | | its `stack_shape` comes from `geom.stack_shape` (G6) |
| `Regularizer` protocol L57: `value(geom, x)`, `gradient(geom, frame, aux)`, `hessian(geom, frame, p, aux)`, `quadratic(...)` | signature (gradient only) | `gradient(geom, frame, centers, aux=None)` | the gradient reads the point; the others read only the frame (and the shared `aux`) |
| `IdentityRegularizer` L75: `value` L87 | same | | |
| `gradient` L90 | signature | `λ · geom.point_tangent(frame, centers)` | |
| `hessian` L93, `quadratic` L96 | inside | | `riesz` on a vector (G2), as `LocalModel` |
| backend `LeastSquaresOracle.query` L650 | signature | `centers=` for `Vc=` | L686 passes `centers=centers` to the engine; docstring example L623-627 builds `t3m.MANIFOLD.frame(x).data` and queries `f, g` without centers: under SPEC 5 that raises, so the example passes `centers` |
| `LeastSquaresBatch`, `_flat_gather` … `_take_data_space` | same | | no frame or point; `_y_metric_y_terms` reads the frame only through the engine's `frame_form` / `frame_shape` / `frame_padded_width` (engine lane) |

### 1.8 Frontend `fitting.py`

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `_WHO` … `apply_rescale_coordinates`, `LeastSquaresBatch`, `_sample_widths`, `prepare_batch` L134-673, L1050 | batches and data | same | | no frame (`prepare_batch` reads `x.shape`, `x.stack_shape`, `x.N`) | |
| `_is_uniform_frame` L682 | layer of a frame | same (plumbing) | | | 6 |
| `_require_at_frame(frame, p)` L686 | same-frame guard | inside | manifold: the tangent class's own same-frame check (SPEC 2); corewise: shape-only (G17) | uniform branch L694-703: `frame.data[:4]` arity unchanged; mask compare on `d−1` masks | 897, 964 |
| `_tangent_at(frame, raw)` L717 | wrap raw coordinates | merges into `LocalModel._tangent` | `T3Tangent(frame, raw)` / `UT3Tangent(frame, raw)` / `T3CorewiseTangent(raw)` | L725-729 `UT3Variations`, `_variation_masks_of`, `_broadcast_variation_masks_over_K` go (SPEC 6) | 908 |
| `_coordinates_of(p)` L733 | unwrap | merges into `LocalModel._coordinates` | `p.coordinates` | | 898 |
| `ragged_backend_geometry` L738 | identity lookup | leaves (SPEC 4) | the frontend geometry's own backend-for-layer method (G15) | | 1029 |
| `LocalModel` fields `geometry`, `backend` L855 | | same | | `geometry` is `ManifoldGeometry(sharing)` / `CorewiseGeometry(sharing)` | |
| `oracle`, `batch`, `held`, `is_exact`, `_require_exact` | | same | | `batch` L872 `self.frame.shape` → the point's shape on corewise (no frame) | |
| `frame` L880 | frontend frame | inside | manifold: `T3Frame(*b.frame)` / `UT3Frame(...)`; corewise: none | `_frontend_frame` goes | |
| (none) | the model's base point | **new** | `base_point -> T3BasePoint(frame, centers)` (manifold) / the point (corewise) | needed by `retract` and by a user who wants `x` | |
| `_coordinates`, `_per_mode`, `_tangent` | | inside | | as above; `_per_mode` reads the point's shape | |
| `objective_value`, `residual`, `gradient`, `jacobian`, `gn_quadratic`, `gn_hessian`, `hessian`, `quadratic`, `curvature_hessian`, `curvature_quadratic` L912-955 | model values | inside | | through `_tangent` / `_coordinates`; types per G18 | |
| `evaluate(p)` L957 | `m(p)` | inside | `f + gradient.coordinate_dot(p) + ½ quadratic(p)` | L960 applies `b.geom.project` to a vector (G2); `⟨Πg, Πp⟩ = ⟨Πg, p⟩` exactly, so the projection can go | |
| `retract(p)` L963 | | inside | `T3BasePoint`/TT from `b.retract(coordinates)` | L965-967: the frontend `retract(p)` no longer works (SPEC: `retract(x, v)`), and the shared path passed `shared_data=`; recommend wrapping the backend model's `retract` (no recomputed companion) | |
| `_frontend_frame` L970 | backend frame → frontend; builds `(B,G,G,G)` | leaves | | L978-980 are the library's last builders of `(B,G,G,G)` on this path | 884 |
| `_require_layer` L986 | layer match by identity | leaves (SPEC 4) | `isinstance(x, (TuckerTensorTrain, UniformTuckerTensorTrain))` where a type check is still wanted | | optimizers 101, 723; 1026, 1185 |
| `_is_manifold` L1006 | identity test | leaves | `isinstance(geometry, ManifoldGeometry)` | | optimizers 106, 248, 274; 1030, 1186 |
| `_sharing_of` L1013 | | leaves (one-liner) | `geometry.sharing` | | 4 |
| `backend_geometry(geometry, x, frame_data)` L1017 | frontend → backend geometry | moves (G15) | a private method of the two frontend geometry classes | | optimizers 108; 1201 |
| `_tied(geometry, x)` L1037 | tie by sharing | merges into `geometry.base_point(x)` (and COREWISE's, G16) | | | 1193 |
| `check_given_frame(geometry, frame, x, who)` L1101 | safe-mode check of a user frame | signature | `check_given_base_point(geometry, base_point, x, who)` (name to the rename slice) | L1121/L1123 build the point from `(D, L)` with `UT3Masks(data[5][0], data[5][2])`; becomes `base_point.to_t3()`; L1126 `frame.consistency_residual` → `base_point.consistency_residual()` | 1191; optimizers 280 |
| `local_model(..., frame=)` L1137 | frontend build | inside / signature | `frame=` takes a `T3BasePoint` (G5) | always computes the base point in the frontend (`geometry.base_point(x)`, which ties) and passes `frame=`, `centers=` to the backend: one path for ragged and uniform; L1199-1200 the uniform special case goes | 1 public |
| pytree `LocalModel` L1217 | | same | | aux is the value-hashed frontend geometry | |

### 1.9 Frontend `optimizers.py`

| today | fate | under the design | what changes |
|---|---|---|---|
| `Point` L68, `_ragged_minimal` L71, `_Setup` L85, `_same_kind_and_order`, `_frontend_draw`, `_refuse_the_old_form`, `_old_point_data` L291 | same | | |
| `_setup` L97 | inside | | L101 `_require_layer` → type check; L106 `_is_manifold` → `isinstance`; L108 `backend_geometry` → the geometry's backend at a point (uniform: `from_point`, after `uniform_minimal`) |
| `gradient_descent`, `mc_sgd` | same | | |
| `adam` L230 | inside | | L248 `isinstance` |
| `_padded_start_keywords` L262 | inside | | L274 `isinstance`; L280 check a given base point; L281-285 `start_frame.data[:4]` → `(frame.data, centers)` to jax (the uniform `[:4]` slice changes with `T3BasePoint.data`) |
| `newton_cg` L322 | inside (doc + `start_frame` type) | `start_frame=` takes a base point (G5) | docstring L434-435 |

### 1.10 `backend/algebra/padded_frames.py` (carriers, centers, layout only)

| today | fate | what changes |
|---|---|---|
| `FrameData` L43 (comment L44) | inside | left `len=d−1, C+(rL[e], nD[e], rL[e+1])`; right `len=d−1, C+(rR[e+1], nD[e+1], rR[e+2])` |
| `_frame_core_shapes` L75 | inside | L93-94 `range(d)` → `range(d−1)`, right shapes at `e+1` |
| `_frame_stores` L98 | inside | L110 lengths `d−1`; L116 `left_widths = (1,) + tuple(L[e].shape[-1] for e) + (1,)` (reads boundaries as 1; at `d = 1` there is no left core to read) |
| `_rank_stores`, `_require_contains`, seeds, `_embed`, `_padded_core`, `_padded_tucker_factor` | same | rank tuples stay bond-indexed (G11) |
| `fv_empty_frame` L224 | inside | `d−1` left/right cores; doctest L243 output `[(1, 0, 0), (0, 0, 0)]` |
| `_fv_padded_centers` L262 | same (maybe public, G20) | already takes `(old_centers, frame)`; `fv_variation_shapes(frame)` gets `d−1` stores (other lane) |
| `fv_padded_frame` L286 | inside | L322-323: `range(d−1)` with no carrier line; L324-325: `_padded_core(right0[e], (rR[e+1], nD[e+1], rR[e+2]), -3, 'right', e + 1, seed) for e in range(d−1)`, **keeping the seed key `e+1`** (G13), no carrier line; doc L296-297 |
| `_unfold` … `_up_edge` L335-588 (the per-core step bodies) | same | they take per-core arrays; the indexing is in the callers |
| `tv_align_padded_frame` L591 | inside | 13 index sites (table §3); the carrier slots become explicit zero blocks (G12); L702-703 deleted |
| `_jitted`, `_STEP_STATICS`, `_peak` | same | |
| `_aligning_pass` L724 | same, or signature (G4 option B) | `project(frame, hint)` |
| `fv_aligned_padded_frame` L758, `_fv_aligned_padded_frame` L784 | inside | L817 `old_tt_ranks = old_stores[2]` (bond-indexed rL, G11) |

### 1.11 `backend/algebra/uniform_padded_frames.py` (carriers, centers, layout only)

| today | fate | what changes |
|---|---|---|
| `UFrameData` comment L48-49 | inside | left/right `(d−1,)+C+...`; masks left/right `(d−1,)+C+(r,)`, no boundary bonds |
| `_rank_array`, `_pad_trailing`, `_pad_mask`, `_store_seeds`, `_store_completion` | same | |
| `ufv_empty_frame` L133 | inside | L141-142, L144, L164-168: left/right supercores `(d−1,)`, masks `(d−1,)` all `False` at width 1; doctest L154-155 |
| `ufv_padded_frame` L172 | inside | L193-194, L204, L244-261 (§3); carrier lines L249, L254 deleted; boundary masks synthesized at L246, L252, L259 (G10) |
| `_new_coordinates_d` … `_u_right_edge_transport_step`, `_sweep`, `_selection` | same | per-core bodies |
| `_utv_align_kernel` L521 | inside | L557, L561, L564, L586-587, L590-591, L599-600 (§3); L609-610 deleted |
| `utv_align_padded_frame` L615 | inside | L641-645 shapes; L652-656 (L656 deleted, G10); L701-706 rows, pins, selections (§3) |
| `ufv_compact_frame` L720 | inside | L743-745 gathers (§3) |
| `_record`, loop bodies, `_fori`, `_cond`, `_nested_tuple` | same | |
| `_aligning_pass` L761 | same or signature (G4) | |
| `_ufv_aligned_loop_kernel` L878, `ufv_aligned_padded_frame` L930, `_ufv_aligned_padded_frame` L957 | inside | L995-1007 counts against target stores (lengths follow G11) |

---

## 2. The lane's particular questions

### 2.1 The removed members, caller by caller

| removed (SPEC 4) | callers | can it go? | what each caller does instead |
|---|---|---|---|
| `base_point(frame)` | optimizers.py:361 (`LocalModel.regularization`); geometry.py:541 (`tangential_curvature`); 606, 1214 (corewise `retract`); 623, 1227 (corewise `point_tangent`) | as named, yes; its job, no | corewise callers use `frame` (it is the point). The other two need the base point's left-canonical cores `(D, L + (Hc[d-1],))`, uniform `(D_sc, L_sc ⧺ Hc_sc[-1:], shape, point masks)`: a function of `(frame, centers)` that SPEC 5 needs in the engine too. Recommend one backend function per layer and a geometry member over it, `(frame, centers) -> cores` (manifold: that function; corewise: `frame`). Name needed (G7). |
| `point_tangent(frame)` | regularization.py:91; geometry.py:930 | no, while the regularizer exists | `point_tangent(frame, centers)`: manifold `fv_point_coordinates(centers)`, corewise `frame`. Within UM `point_norm_sq` call `ufv_point_coordinates` directly. |
| `point_data(x)` | optimizers.py:617 (every trial point, every full-batch check) | **no** | SPEC calls it "the identity"; it is on the ragged layer, but on the uniform layer it attaches `shape` and the point masks to the bare pair (geometry.py:947, 1235), which only the geometry holds. Keep (G6). |
| `stack_shape(x)` | optimizers.py:550, 616, 695; geometry.py:456, 478, 1000 | **no** | the bare cores' layout (`[0][0].shape[:-2]` vs `[0].shape[1:-2]`) is known only to the geometry; `_require_unstacked` runs at entry, before any model exists to read `C` off `f`. Keep (G6). |

### 2.2 What the regularizer needs from a geometry

| need | today | under the design |
|---|---|---|
| `ρ(x)` at any point (`point_objective`) | `point_norm_sq(x_cores)` | same |
| `ρ(x)` at the model | `value(geom, geom.base_point(frame))` | `value(geom, point_cores(frame, centers))` (G7) — or `½λ·inner(v, v)` with `v = point_tangent(frame, centers)`, equal on both geometries |
| `g_R = λ v_X` | `point_tangent(frame)` | `point_tangent(frame, centers)` |
| `H_R p = λ Π p`, `⟨p, H_R p⟩` | `project(frame, p, aux)`, `inner` | the input-projection question (G2); `aux` required when shared (G1) |
| the unstacked guard | `stack_shape` | same |

Smallest thing that keeps it working: keep `point_norm_sq`, `stack_shape`; `point_tangent` gains `centers`; `Regularizer.gradient` gains `centers`; `LocalModel.regularization` reads the point through the `(frame, centers) → cores` member. Five signatures, no new concept.

### 2.3 The exact Hessian

| piece | reads the point? | through | under the design |
|---|---|---|---|
| `curvature_precompute` | yes | `fv_lift_factors` / `fv_tied_lift_factors` (center factors from the carrier); `z_sweep` at `(frame[0], frame[2])` L235 | `+centers` |
| `_manifold_curvature_data`, `_uniform_manifold_curvature_data` | yes | as above; uniform `_uniform_point` L739 | `+centers` |
| `_lift_sigma_min` | no | lift factors | same |
| `_uniform_lift_sigma_min` | no (masks only) | L698 `left[1:-1]`, `right[1:-1]` | `left`, `right` |
| `lift`, `lift_transpose` | only through the factors in `curvature_data`; `tv_corewise_lift` does not read the frame's values | — | same signatures; uniform: masks from the frame (L1093, L1101) |
| `tangential_curvature` | yes | `base_point(frame)` L541; `_uniform_point(frame_data)` L1110 | `+centers`, or read the point's cores stored in the curvature data (G19) |

### 2.4 `LocalModel`: are the centers enough?

Yes. Every use of the point in the model is a function of `(frame, centers)`: the engine (SPEC 5 forms `(D, L + (Hc[d-1],))` at entry); the retraction (`tv_retract(frame, centers, ·)` adds `Hc[d-1]`); the regularization (`‖x‖ = ‖Hc[d-1]‖` at an orthonormal frame, or through the cores); the curvature data and `K_{grad f}`. The trial objective never reads the model (`point_objective` on the retracted cores). So no `x_cores` field. Changes: `_Vc` goes, `centers=` on every query, `retract` and `regularization` read `centers`, and on a manifold geometry `centers` is never `None` (G5).

### 2.5 Frontend and backend geometry

Concretely: each frontend class has a private method mapping its own data to the backend object — this is today's `backend_geometry` moved, dispatching on the data's layer instead of on the geometry's identity:

```python
def _ops(self, frame):                     # ManifoldGeometry; frame: T3Frame | UT3Frame
    if isinstance(frame, UT3Frame):
        return UniformManifoldGeometryOps.from_frame(frame.data, point_masks(frame.masks), self.sharing)
    return ManifoldGeometryOps(canonical_groups(self.sharing, frame.shape))
```

and, for the optimizers' setup, the same at a point (`from_point`, minimal-checked). `UniformCorewiseGeometryOps` is built from the shape and masks the uniform corewise vector carries.

| identity lookup | fate |
|---|---|
| `ragged_backend_geometry` | goes into `_ops` |
| `backend_geometry` | goes into `_ops` / its at-a-point twin |
| `_require_layer` | goes; a plain type check of `x` remains in `local_model` and `_setup` |
| `_is_manifold` | `isinstance(geometry, ManifoldGeometry)` (4 callers still need the question) |
| `_frontend_frame` | goes (no `(B,G,G,G)`; manifold frames wrap directly) |
| `_sharing_of`, `_tied` | `geometry.sharing`; tying moves into `base_point` |

Does one `MANIFOLD` for both layers survive the mask fields? **Yes, for every member that takes a frame**: `shape`, the point masks and the slot masks are all derivable from the frame's masks, and `from_frame` / `with_frame` already do it; a value-hashed object built per call is the same jit key. Two catches: (1) `base_point(x)` on a uniform **non-minimal** point cannot go through `from_point` (it refuses, geometry.py:820), and the backend member reads `self.masks`; the frontend should call `ut3_orthogonal_representations` (the algebra) directly. (2) `project_ambient`, `transport`, `randn` have no backend-geometry member; they call algebra functions, so "calls the backend geometry" is not literal for them (G15). The frontend optimizer adapters change only in `_setup` (the mapping), `adam`'s and `_padded_start_keywords`' `isinstance`, and the start's type (G5).

### 2.6 The zero point and the reference norm

`zero_point_frame(frame)` returns `(frame0, centers0)` with `centers0 = 0` (shapes `fv_variation_shapes(frame0)`), still `None` on corewise. `_zero_reference_gnorm(geom, oracle, batch, base0)` queries `g` with `centers=centers0` and applies `riesz` with `aux = precompute(frame0, centers0)`. At zero centers the engine's base point is `(D, L + (0,))`, the zero tensor, for every kind; the shared companion at zero centers is what today's zero carriers already give (`fv_center_factors` reads zero). So the reference's value is today's. `_resolve_g0_reference` changes only in the variable's type. `'cone'`: the aligned frame's centers are zeros (x_old = None), passed to the projector (G4).

### 2.7 The padded start

Under the design the alignment algorithms return a frame with `d − 1` left and right cores; the centers are the old point's, zero-padded (`_fv_padded_centers`, `_ufv_padded_centers`, as today). The members return the base point and the movements (G14 for the tuple's shape). The "old content only" rule disappears with the carriers: the alignment's left edge sweep already produces exactly the `d − 1` new left cores (padded_frames.py:676-682) and its right edge sweep the `d − 1` new right cores at sites `1..d−1` (685-692); the two appended carrier lines (702-703; uniform 609-610) go. Every line that reads, writes or exempts a carrier or indexes a store is in §3 (rows P1-P22, U1-U24).

### 2.8 Corewise

Still building or expecting `(B, G, G, G)` in this lane: `fitting._frontend_frame` (978-980, the only builder); the frontend `LocalModel` (docstrings L22-23, L763, L821-830; `_tangent_at` wraps corewise coordinates as a `T3Tangent` at that frame; `_require_at_frame` compares those frames numerically; `retract` calls `COREWISE.retract(p)`, which guesses the frame kind, manifold.py:1468-1478); `_require_frame_form` (its whole purpose is refusing it; message L284); `UniformCorewiseGeometryOps.var_masks` (L1170-1171, the four-store mask pattern `(tucker, tucker, tt, tt)`). The backend optimizers use `(B, G)` throughout.

Frontend `COREWISE` under SPEC 3.5/3.6: `base_point(x)` → `x` (tied when shared, G16); `riesz(g: T3CorewiseCotangent)` → `T3CorewiseTangent(CorewiseGeometryOps.riesz(None, g.data))` (identity or group mean; uniform via `UniformCorewiseGeometryOps(shape, masks, groups)` from the cotangent's own shape and masks); `inner`, `norm` → `CorewiseGeometryOps.inner`; `retract(x, v)` → `CorewiseGeometryOps.retract(x.data, None, v.data)` wrapped as a TT (no guess); `randn(x, K)` → Gaussian core-shaped arrays (masked on uniform). The corewise `LocalModel` returns `T3CorewiseTangent`s and has no frame.

### 2.9 jit

No leaf becomes aux or the reverse. `LocalModel` keeps `(batch, frame, centers, held, f, geom_aux, curvature)` as leaves and `(geom, oracle, regularizer)` as aux. What moves: (1) the frame tuples hold `d − 1` left and right cores: a different but fixed treedef; (2) `centers` is never `None` on a manifold model, so the extra program compiled today for a user start frame without centers (optimizers.py:2002-2004) goes: one key fewer; (3) the uniform frame masks lose the boundary bonds: they stay static, value-hashed aux, with different values; (4) the uniform geometry's `var_masks` (aux) keep their form if G9 is taken, so rank continuation's keys are unchanged; (5) if G19 is taken the curvature data gains leaves; (6) under G4 option A the alignment hint gains the old centers as leaves (the uniform whole-loop jit's dynamic part), with the projector still a memoized static. The frontend geometry `ManifoldGeometry(sharing)` as the frontend `LocalModel`'s aux must be value-hashed (a frozen dataclass of a tuple is).

---

## 3. Gaps and conflicts

**G1. The shared Riesz map needs the point; SPEC's signatures give it only a frame.** The tied companion is built from the centers (`sharing.fv_shared_frame_data` → `fv_center_factors`, sharing.py:553, which reads the carrier today). So with `groups` set, `riesz`, `retract`, `project_ambient`, `transport`, `randn` depend on the base point, not on the frame. Backend: `project(frame, v, aux=None)` falls back to `self.precompute(frame)` (geometry.py:361, 369, 524, 909, 920, 1085); without centers it cannot. Frontend: SPEC 3.5 has `riesz(g)`, `randn(frame, K)`, `project_ambient(frame, z)`, `transport(v, frame)` "acting on the tied tangent space" — a `T3Cotangent` or a `T3Frame` does not carry what that needs. Options: (a) backend `aux` required when shared (raise on `None`); frontend: these four take a `T3BasePoint` where SPEC has a frame, and `riesz(x, g)` — Manopt's convention, which the session cited (`M.inner(x, u, v)`); (b) the frontend methods take the base point only when `sharing` is set (two signatures per method: no); (c) cotangents and tangents carry an optional companion (state on data: no). **Recommend (a).** Cost: every SPEC 3.5 manifold method takes the base point; cheap to reverse before building, costly after.

**G2. The local model applies Π to a vector.** `LocalModel.jacobian`, `gn_quadratic`, `hvp`, `curvature_hvp`, `curvature_quadratic` (optimizers.py:386-445), the regularizer's `hessian`/`quadratic` (regularization.py:94-97) and the frontend `evaluate` (fitting.py:960) project the *trial step* with the orthogonal gauge projection. SPEC 3.5: "`project` applied to an ungauged vector is not a meaningful operation." For the CG's gauged iterates it is the identity up to rounding; for a user's ungauged `T3Tangent` (allowed, SPEC 2) the model is evaluated at a different vector. Renaming the call `riesz` makes the type error explicit. Options: (a) no input map in the backend (CG's `p` is gauged), the frontend gauges with `gauged()` at the boundary, and shared models tie at the boundary; (b) a backend geometry member `gauged(frame, coordinates, aux)` (the oblique projection, then the tied pass when shared) applied to inputs — the same cost as today's input Π; (c) keep Π on inputs and document that the model acts on `Π p`. **Recommend (b)**: it keeps the backend correct for raw-`.data` callers. To check when building: that the tied pass after the oblique projection is the metric projection onto the tied subspace. `evaluate` needs no projection at all (`⟨Πg, Πp⟩ = ⟨Πg, p⟩`), given gauged inputs.

**G3. `base_point` changes meaning.** Today `geom.base_point(frame)` returns cores; SPEC 4 gives the name to today's `frame(x)`, which returns `(frame, centers)`. A call left over is not always loud: on a corewise geometry `geom.base_point((B, G))` under the new meaning returns `((B, G), None)`, which then flows into `cw.corewise_add`. Recommend: remove the old member and fix its six callers in one commit, then rename `frame` → `base_point` in the next.

**G4. The alignment projector needs the centers at every pass frame.** `_alignment_projector.project(frame, batch)` (optimizers.py:955-958) queries `g` at each pass's frame and relies on the padded carrier holding `x0`'s point ("Every frame of the loop has the loop's base point", 949-950). The loop changes widths (oversampled, then target; uniform block layout), so the centers differ per pass. Options: (A) the hint carries the old centers (`(batch, old_centers)`) and the projector pads them to the pass frame: ragged `_fv_padded_centers`; uniform **trailing pad** (in block layout the old block is the old frame as given, so the old centers line up without the compaction gather that `_ufv_padded_centers` does); the loop's contract `project(frame, hint)` is unchanged; (B) the loops compute and pass centers, `project(frame, centers, hint)`. **Recommend (A)**: the padded-frame algorithms stay unaware of the point.

**G5. A given frame no longer determines the point.** Backend `local_model(frame=)` without `centers=` "is right, read through the base point" (optimizers.py:482-484) — through the carrier. `newton_cg(start_frame=)` passes `start_centers=None` (2295). The frontend `local_model(frame=)` and `newton_cg(start_frame=)` pass frames only; `check_given_frame` builds the point from `(D, L)` (fitting.py:1121-1123). Options: (a) these take a base point (frame and centers): backend `frame=` with `centers=` required on a manifold geometry (structural), frontend `frame=`/`start_frame=` take a `T3BasePoint`; (b) compute the centers of `x` at a given frame by contraction (a new function: `Hc[i]`, `Vc[i]` as environment contractions of `x`). **Recommend (a)**; the keyword names (`start_frame` holding a base point) go to the rename slice. Side effect: the extra compiled program of a centerless start disappears (§2.9).

**G6. `point_data` and `stack_shape` cannot leave.** SPEC 4 removes both. `point_data` is not the identity on the uniform layer (it attaches `shape` and the point masks, geometry.py:947, 1235) and is on the route of every trial objective (optimizers.py:617). `stack_shape` reads `C` off bare cores whose layout only the geometry knows, at entry (optimizers.py:550, 616, 695). Both exist for the reason SPEC itself gives for keeping four backend classes ("the optimizer's state is raw arrays"). Recommend: keep both.

**G7. `point_tangent` and the point-from-frame member are still needed.** SPEC removes `base_point(frame)` and `point_tangent(frame)` and defers the regularizer. The regularizer's gradient needs `v_X` (manifold) or the cores (corewise) — a per-geometry choice; the model's `ρ(x)` and `tangential_curvature` need the point's cores. Recommend: `point_tangent(frame, centers)`, and a member `(frame, centers) → the point's raw cores` over one backend function per layer that SPEC 5's engine also uses. A name is needed: candidates `point(frame, centers)`, `point_cores(frame, centers)`; for the backend function, a name following `T3BasePoint.to_t3` such as `fv_base_point_to_t3(frame, centers)`. His call.

**G8. The point's masks from a `d − 1` frame.** Five sites build the point's TT mask from the frame's left masks (geometry.py:683, 964, 1101; fitting.py:1121; uniform `from_frame` callers). With boundaries unstored, the point's TT mask is `[one-slot prefix] + left + [one-slot prefix]`. And the uniform point's TT supercore is `L_sc ⧺ Hc_sc[-1:]`, whose widths differ in general (`L_sc` is `(rL_w, nD_w, rL_w)`; `Hc_sc` is `(rL_w, nD_w, rR_w)`), so one is padded to the other. Recommend: one masking-lane function `point_masks(frame_masks)` and the G7 function do this once.

**G9. The form of the slot masks.** SPEC 6: "one backend function returns these slot masks". Today's `var_masks` are `(down, up, left[:-1], right[1:])` (ufv_masking.py:27-37), i.e. per site: down, up, the left leg's mask (boundary at site 0 included) and the right leg's (boundary at site `d−1` included). That is exactly the slot masks SPEC 6 describes. Recommend: the new function returns this same 4-tuple, built as `(down, up, [bnd] + left, right + [bnd])`. Then `var_masks`, `UniformCorewiseGeometryOps.var_masks` (written directly as `(tucker, tucker, tt[:-1], tt[1:])`, since its fake-frame trick L1171 no longer type-checks), the level widths at geometry.py:1013 and `_ufv_padded_centers`' gathers keep their form.

**G10. Boundary checks that a mechanical translation turns into wrong checks.** geometry.py:1042-1044 checks `masks[2][-1]` and `masks[3][0]` (the left mask at bond `d`, the right at bond 0) are one-slot prefixes; uniform_padded_frames.py:656 checks `counts[2][0], counts[2][-1], counts[3][0], counts[3][-1] == 1`. Under `d − 1` masks those indices are internal bonds: translated, they would demand internal rank 1. They must be deleted (the boundary rule holds by construction), not re-indexed.

**G11. Rank tuples.** The padded frames index `rL0[j+1]`, `rR0[i]`, `nD0[i]`, … by bond (`compute_orthogonal_representation_ranks` returns `rL`, `rR` of length `d + 1`). If the ranks lane keeps them bond-indexed with boundaries 1, only the core indices shift here; if it shortens them to `d − 1`, every rank index in `tv_align_padded_frame` and `ufv_padded_frame` shifts too (roughly 60 more sites). Recommend bond-indexed `d + 1` rank tuples; and `_frame_stores` (L116) / `ufv_padded_frame` (L194) / `utv_align_padded_frame` (L655), which feed left counts to that function as TT ranks, add the boundary 1s.

**G12. The carrier slots in the alignment sweeps.** The ragged maps and scans run over `d` sites and read `L[d−1]` (right-bond new block) and `R[0]` (left-bond new block) at the ends; both are width 0 today (ragged) or zero-valued junk (uniform). Options: explicit zero blocks at the eight ragged and seven uniform use sites, or one adapter at entry that pads the stores with a zero end (`L + (empty,)`, `(empty,) + R`). The adapter is two lines but rebuilds a `d`-long store with a dummy end — the carrier's shape in another form. Recommend the explicit zero blocks; each says "the message past the boundary is empty".

**G13. The right store's seed key.** The hint-free convention seeds each core from the stream keyed by its **site** (`'right', i` for `i = 1..d−1`, padded_frames.py:325; `np.arange(1, d)`, uniform 252). With `R[e]` at site `e + 1`, the key must stay `e + 1`; using `e` would silently change the convention (and the padded frames).

**G14. The return shape of the padded members.** SPEC 4: the rank-continuation members "return base points". Backend options: flat `(frame, centers, movements, seconds)` as today, or `((frame, centers), movements, seconds)`; the protocol check (optimizers.py:1091-1097) and `padded_start` (L991-995) follow. Recommend flat (no change). Names: `zero_point_frame` and `aligned_padded_frame` then return base points; to the rename slice.

**G15. "Calls the backend geometry" is not literal everywhere.** `project_ambient`, `transport`, `randn` have no backend-geometry member and call algebra functions (with the companion when shared); `inner` gauges (a tangent method) then calls the backend `inner`; uniform `base_point` must bypass `from_point` (§2.5). The mapping itself remains a method on the frontend classes (it needs a private name).

**G16. `COREWISE.base_point(x)` with sharing.** SPEC 3.5: "the same `TuckerTensorTrain`". Today a shared corewise local model ties `x` first (`_tied`, fitting.py:1193). Recommend: ties when `sharing` is set.

**G17. Corewise behaviour changes.** The corewise same-frame guard compares `(B,G,G,G)` frames today, refusing a direction built at another point. Under SPEC ("vectors taken at different points can be added") the corewise model accepts any core-shaped vector of the right structure: a shape check only. The uniform `T3CorewiseTangent`/`Cotangent` must carry the shape and masks, since `UniformCorewiseGeometryOps` needs them. Backend corewise `riesz(frame, …)` does not read `frame`; the frontend passes the point if it has one, else `None`.

**G18. The local model's output types.** SPEC is silent on whether `LocalModel.gradient`, `hessian(p)` return vectors (after the Riesz map, today's meaning) or covectors (the session: "the local model needs no metric"). Recommend vectors, as today, so the optimizers are unchanged; a covector accessor can be added later.

**G19. Where `tangential_curvature` gets the point.** SPEC: it "takes the centers". Option: it receives `centers` and forms the point each CG matvec (on the uniform layer a concatenation and pad inside the jitted CG body); or `curvature_precompute` stores the point's cores in the curvature data (its `z_sweep` is already "at the point"), and the signature stays. Recommend storing it (O): no per-matvec work, no signature change for `tangential_curvature`.

**G20. Who pads the centers.** Recommend the backend padded-frame algorithms stay frame-only and the centers are padded by `_fv_padded_centers` / `_ufv_padded_centers` (which geometry.py already imports across modules as private names: make them public). The frontend `T3BasePoint.padded` (SPEC 7) calls both.

**G21. `d = 1`.** The left and right stores are empty. `_frame_stores` (padded_frames.py:116) reads `left[0]`'s width today; it must read the boundaries as 1. Uniform `(0,)`-slice supercores keep their widths, so the uniform checks hold.

---

## 4. Indexing hazards

"bnd" = a one-slot prefix mask for a boundary bond; "Z" = an explicit zero block (ragged width 0; uniform a zero slice).

| # | file:line | today | must become |
|---|---|---|---|
| G-1 | geometry.py:131-135 | `left[-1]` (carrier) placed at `tt_var[:-1] + (left[-1],)` | `Hc[-1]`; zeros from `centers` |
| G-2 | geometry.py:149-155 | `left_sc[-1:]`, `(d - 1,)` zero slices | `Hc_sc[-1:]` |
| G-3 | geometry.py:235 | `(frame[0], frame[2])` as the point | `(D, L + (Hc[-1],))` |
| G-4 | geometry.py:342, 892 | `(frame[0], frame[2])` | member leaves (G7) |
| G-5 | geometry.py:683 | `frame_data[2]`, masks `(frame_data[5][0], frame_data[5][2])` | `L_sc ⧺ Hc_sc[-1:]`; masks `down`, `bnd + left + bnd` (G8) |
| G-6 | geometry.py:698 | `left[1:-1]`, `right[1:-1]` (internal bonds of `d+1`) | `left`, `right` |
| G-7 | geometry.py:736, 850, 1038, 1093 | `ufv_variation_masks(frame masks)` (`left[:-1]`, `right[1:]`) | slot masks `(down, up, bnd+left, right+bnd)` (G9) |
| G-8 | geometry.py:964 | `(frame_data[5][0], frame_data[5][2])` as point masks | `down`, `bnd + left + bnd` |
| G-9 | geometry.py:1013 | widths from `var_masks` order | unchanged if G9 |
| G-10 | geometry.py:1042-1044 | `masks[2][-1]`, `masks[3][0]` boundary masks | **delete** (G10) |
| G-11 | geometry.py:1101 | `_uniform_point(frame_data)[2:]` | point masks per G8 |
| G-12 | geometry.py:1170-1171 | `(tt, tt)` as `(left, right)` then `[:-1]`, `[1:]` | `(tucker, tucker, tt[:-1], tt[1:])` directly |
| G-13 | geometry.py:764, 769-771 | old variation masks `left`, `right` (`d` each) on `H`'s legs | slot masks of the old frame (same form under G9) |
| O-1 | optimizers.py:871-872 | "its last left core is zero" | "its centers are zero" |
| F-1 | fitting.py:1121 | `UT3Masks(data[5][0], data[5][2])`, `data[2]` as the TT supercore | `base_point.to_t3()` |
| F-2 | fitting.py:1123 | `TuckerTensorTrain(data[0], data[2])` | `base_point.to_t3()` |
| F-3 | optimizers.py (frontend):283 | uniform `data[:4]` | `T3BasePoint.data = (frame.data, centers)` |
| P1 | padded_frames.py:44 | `FrameData` len `d` | `d − 1` |
| P2 | padded_frames.py:93-94 | `range(d)` for left, right | `range(d − 1)`; right at `e + 1` |
| P3 | padded_frames.py:110 | left/right lengths `== d` | `== d − 1` |
| P4 | padded_frames.py:116 | `G.shape[-3] for G in left` + `left[-1].shape[-1]` | `(1,) + (L[e].shape[-1] …) + (1,)` |
| P5 | padded_frames.py:231-232, 243 | empty frame left/right `d`, doctest | `d − 1` |
| P6 | padded_frames.py:322-323 | `range(d - 1)` + carrier `left0[d - 1]` | `range(d − 1)` only |
| P7 | padded_frames.py:324-325 | carrier `right0[0]` + `right0[i]`, `i = 1..d−1`, key `i` | `right0[e]`, `e = 0..d−2`, widths `(rR[e+1], nD[e+1], rR[e+2])`, key `e + 1` (G13) |
| P8 | padded_frames.py:651 | `L[j][..., rL0[j]:, :, rL0[j+1]:]`, `j = d−1..1` (`j = d−1` carrier) | `j = d−1`: Z; else `L[j]` |
| P9 | padded_frames.py:651 | `R[j]`, `j = d−1..1` | `R[j − 1]` |
| P10 | padded_frames.py:656 | `R[j][..., rR0[j]:, :, rR0[j+1]:]`, `j = 0..d−2` (`j = 0` carrier) | `j = 0`: Z; else `R[j − 1]` |
| P11 | padded_frames.py:657 | `L[j]`, `j = 0..d−2` | unchanged index |
| P12 | padded_frames.py:661 | `L[i][..., nD0[i]:, rL0[i+1]:]`, `i < d` | `i = d−1`: Z |
| P13 | padded_frames.py:662 | `R[i][..., rR0[i]:, nD0[i]:, :]`, `i < d` | `i = 0`: Z; else `R[i − 1]` |
| P14 | padded_frames.py:678 | `R[i][..., rR0[i]:, :, rR0[i+1]:]`, `i = 0..d−2` | `i = 0`: Z; else `R[i − 1]` |
| P15 | padded_frames.py:678-679 | `L[i]…`, `i = 0..d−2` | unchanged |
| P16 | padded_frames.py:687 | `L[i][..., rL0[i]:, :, rL0[i+1]:]`, `i = d−1..1` | `i = d−1`: Z |
| P17 | padded_frames.py:688-689 | `R[i]` (twice), `i = d−1..1` | `R[i − 1]` |
| P18 | padded_frames.py:696 | `L[i][..., nD0[i]:, rL0[i+1]:]`, `i < d` | `i = d−1`: Z |
| P19 | padded_frames.py:697 | `R[i][..., rR0[i]:, nD0[i]:, :]`, `i < d` | `i = 0`: Z; else `R[i − 1]` |
| P20 | padded_frames.py:682, 692 | edge-sweep outputs `left` (`d−1`), `right` (`d−1`, reversed) | already the new stores |
| P21 | padded_frames.py:702-703 | carriers appended | delete |
| P22 | padded_frames.py:817 | `old_stores[2]` as old TT ranks | bond-indexed (G11) |
| U1 | uniform_padded_frames.py:48-49 | left/right `(d,)`, masks `(d+1,)` | `(d−1,)` |
| U2 | :141-144, 164-168, 154-155 | empty frame left/right `(d,)`, masks True at bonds `0`, `d` | `(d−1,)`, all False; doctest |
| U3 | :187, 193 | `mL0`, `mR0` counts `(d+1,)` | `(d−1,)` |
| U4 | :194 | `compute_orthogonal_representation_ranks(shape, old[0], old[2])` (left counts as TT ranks) | `old[2]` with boundary 1s added (G11) |
| U5 | :204, 219-220 | `kL`, `kR` vs `mL0`, `mR0` | lengths agree under G11 |
| U6 | :245 | `L0[:d - 1]` | `L0` |
| U7 | :246 | `mL[:d - 1]` (bonds `0..d−2`) | `[bnd] + mL[:d − 2]` |
| U8 | :246-247 | `mL0[1:d]`, `kL[1:d]` | `mL0`, `kL` |
| U9 | :248-249 | carrier `L0[d - 1:]` | delete |
| U10 | :251 | `R0[1:]` | `R0` |
| U11 | :252 | `mR[2:]` (bonds `2..d`) | `mR[1:] + [bnd]`; keys `arange(1, d)` kept (G13) |
| U12 | :252-253 | `mR0[1:d]`, `kR[1:d]` | `mR0`, `kR` |
| U13 | :254 | carrier `R0[:1]` | delete |
| U14 | :259 | `mL[:-1]`, `mR[1:]` (up legs) | `[bnd] + mL`, `mR + [bnd]` |
| U15 | :557 | `L[1:, ..., Rb:, :, Rb:]` (sites `1..d−1`, carrier last); `R[1:]` | `L[1:] ⧺ Z`; `R` |
| U16 | :561 | `R[:-1, ..., Rb:, :, Rb:]` (sites `0..d−2`, carrier first); `L[:-1]` | `Z ⧺ R[:-1]`; `L` |
| U17 | :564, 599-600 | `L[..., Na:, Rb:]`, `R[..., Rb:, Na:, :]` (all `d` sites) | `L ⧺ Z`, `Z ⧺ R` |
| U18 | :586-587 | `R[:-1, ...]`; `L[:-1, ..., Rb:]`; `L[:-1, ..., :Rb, :Na, :Rb]` | `Z ⧺ R[:-1]`; `L`; `L` |
| U19 | :590-591 | `L[1:, ...]`; `R[1:, ..., Rb:, :, :]`; `R[1:, ..., :Rb, :Na, :Rb]` | `L[1:] ⧺ Z`; `R`; `R` |
| U20 | :609-610 | carriers appended | delete |
| U21 | :641-645 | left, right `(d,)`; masks `(d+1,)` | `(d−1,)` |
| U22 | :652-656 | counts; `counts[2]` as TT ranks; boundary `[0]`, `[-1]` checks | add boundary 1s; **delete** L656's check (G10) |
| U23 | :701-706 | `rowL = (mL1[:-1] & mD1)[:-1]`; `rowR = (mD1 & mR1[1:])[1:]`; `rowU = mL1[:-1] & mR1[1:]`; pins `mL[1:-1]`, `mR[1:-1]`; sels `pL[1:-1]`, `pR[1:-1]` | `([bnd] + mL1[:d−2]) & mD1[:d−1]`; `mD1[1:] & (mR1[1:] + [bnd])`; `([bnd] + mL1) & (mR1 + [bnd])`; `mL`, `mR`; `pL`, `pR` |
| U24 | :743-745 | compaction gathers `iL[:-1]`, `iL[1:]`, `iR[:-1]`, `iR[1:]`, `iD` | U: `[id] + iL`, `iR + [id]`; L: `[id] + iL[:d−2]`, `iD[:d−1]`, `iL`; R: `iR`, `iD[1:]`, `iR[1:] + [id]` (`id` = identity order for a boundary) |

**Count: 61 rows** (16 in geometry/optimizers/fitting, 22 ragged padded, 24 uniform padded), several covering two or three slices on one line. The two deletions that a translation would get wrong are G-10 and U22 (G10). The off-by-one most likely to slip is `R[i]` → `R[i − 1]` in P9, P10, P13, P14, P17, P19 and U15-U19, where the index today is the site and becomes the edge.

---

## 5. Size

| area | lines that change | mechanical | needs thought |
|---|---|---|---|
| geometry.py | ~170 | `+centers` on ~16 signatures, renames, docstrings (~110) | uniform point and point masks (G8), slot masks (G9), deletions (G10), `point_tangent`/point member (G7), aux required when shared (G1) (~60) |
| backend optimizers.py | ~120 (half docstrings: protocol L74-175) | `centers=` at 9 queries, `_Vc` | `_alignment_projector` (G4), input projection (G2), start frame (G5) |
| regularization.py, backend fitting.py | ~20 | yes | — |
| frontend fitting.py | ~150 | helper removal, `_tangent`, `_coordinates` | `LocalModel` corewise branch, `retract`, `local_model` single path, `check_given_base_point`, the `_ops` mapping (G15-G17) |
| frontend optimizers.py | ~25 | yes | `start_frame` type (G5) |
| padded_frames.py | ~45 | shapes, docs | the 13 alignment sites, seed key (G12, G13) |
| uniform_padded_frames.py | ~70 | shapes, docs | boundary masks in rows/pins/selections/compaction (U7-U24) |
| **total** | **~600** | ~400 | ~200 |

Plus doctests: `fv_empty_frame`, `ufv_empty_frame`, `padded_start`, `LocalModel`, `LeastSquaresOracle.query` change output or arguments.
