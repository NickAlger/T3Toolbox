# R11: frames, variations, tangents and geometries, as the code holds them today

An inventory for a redesign from first principles. It reports what the code does, and where a consequence follows it
says so; it chooses nothing.

**How the facts were gathered.** I read the files of the lane brief, and the parts of others they lead to. Every
statement cites the line I read. Three scripts were run (seconds each) and are kept beside this report:

- `r11_carrier_sensitivity.py`: perturbs only `L(d-1)`, then only `R0`, of a `d = 4` frame (shapes kept) and reports
  which of 47 functions change their output. Its table is reproduced in §1.2.
- `r11_contract_scan.py`: every `contract` / `jet_contract` call in the library (the `reference` folder excluded),
  parsed with `ast`, and how the group `K` appears in each string (§5.1).
- two inline snippets, quoted where used (§1.1, §8.1).

**Notation.** A point `x`, its orthonormal frame stores `D` (down), `U` (up), `L` (left), `R` (right), coordinates
`(V, H)`, the centers `(Vc, Hc)`. The bond widths are `rL_0 .. rL_d` and `rR_0 .. rR_d`. "The carriers" are `L(d-1)`
and `R0`, as `docs/frame_variations.md:33` names them.

---

## 1. The carriers

### 1.1 What the carriers are

The orthogonal representation of `x` (`fv_conversions.py:123-267`) runs a left-orthogonalizing sweep. The sweep leaves
its last core un-orthogonalized: it is the remainder that carries the norm (`tt_orthogonalization.py:91-107`, `Hf`).
That core becomes `L(d-1)`. A right sweep over the left chain (`tt_orthogonalization.py:115-137`, run at
`fv_conversions.py:238-249`) leaves its own remainder, which becomes `R0`. The same two sweeps return the TT centers
`Hc`, and the up step returns the Tucker centers `Vc` (`fv_conversions.py:251-267`).

| Fact | Evidence |
|---|---|
| `L(d-1) == Hc[d-1]` and `R0 == Hc[0]` exactly | sensitivity script, last lines: `True`, `True` |
| `L(d-1)` is the point's coordinate in the last TT slot: the point as a gauged tangent is `(0, ..., 0; 0, ..., 0, L(d-1))` | `geometry.py:121-135` (`fv_base_point_tangent`) |
| `R0` is the point's coordinate in the first TT slot of the **mirrored** gauge (`H_i` orthogonal to `R_i` on the right). That gauge is used for no tangent in the library. `(R0, 0, ...)` represents `x`, but in the library's gauge it is ungauged (`L_0ᵀ R0 ≠ 0`). | the diagrams of `frame_variations_format.py:59-67`; the gauge conditions at `tv_operations.py:127-132` |
| Bond `rL_d` is touched only by `L(d-1)`, and bond `rR_0` only by `R0` | the core shapes at `frame_variations_format.py:157-160`: `U_i` spans `rL_i`, `rR_(i+1)`; `H_i` spans `rL_i`, `rR_(i+1)`; `L_i` spans `rL_i`, `rL_(i+1)`; `R_i` spans `rR_i`, `rR_(i+1)` |
| Scaling the point leaves every orthonormal core unchanged and scales only the carriers | snippet: the frames at `x` and at `2x` agree on `D0..2, U0..2, L0, L1, R1, R2` and differ only on `L2` and `R0` (`d = 3`) |
| As a consequence, two tangents in the same tangent space, with the same orthonormal cores and the same coordinates, are refused as "different tangent spaces" | snippet: `u + T3Tangent(frame(2x), u.variations)` raises `ValueError: Tangent vectors are in different tangent spaces`, although both represent the same dense tensor. The guard is `manifold.py:401-426` → `safety.frames_equal_or_skip`, which compares every frame core |
| The frame stores the point twice: `T(D, L)` through `L(d-1)`, and `T(D, R)` through `R0`. A check exists for their agreement. | `T3Frame.is_consistent` / `consistency_residual` (`frame_variations_format.py:749-802`) → `fv_frame_consistency_residual` (`fv_operations.py:437-506`) |

### 1.2 Which functions read the carriers (measured)

The sensitivity script perturbs one carrier and reports whether the output moves. READS means it moves; `-` means it is
bitwise-independent of that carrier, up to `1e-10` relative.

| Function | `L(d-1)` | `R0` |
|---|---|---|
| `tv_to_dense` / `tv_to_t3`, `include_shift=False` | - | - |
| `tv_to_dense` / `tv_to_t3`, `include_shift=True` | READS | - |
| `tv_retract` | READS | - |
| `tv_orthogonal_gauge_projection`, `tv_oblique_gauge_projection` | - | - |
| `tv_project_t3_onto_tangent_space`, `tv_project_dense_onto_tangent_space`, `t3_linalg._inner_product_frame_transpose` | - | - |
| `tv_gauge_residual`, `fv_frame_orthogonality_residual` | - | - |
| `fv_frame_consistency_residual` | READS | READS |
| `fv_centers_consistency_residual` | READS | - |
| `fv_center_factors`, `fv_lift_factors`, `tv_corewise_lift` | READS | - |
| `sharing.fv_shared_frame_data` (centers) | READS | - |
| `geometry.fv_base_point_tangent`, `ManifoldGeometryOps.base_point`, `.curvature_precompute` | READS | - |
| engine, probe: `z`, `f`, `g` **without** `Vc` | READS | - |
| engine, probe: `z`, `g` **with** `Vc` | - | - |
| engine, probe: `Jp`, `JtJp`, `Jp_norm_sq`, `eta`, `Jp` with `K = (2,)` | - | - |
| engine, probe: `Kp` (raw directions at the point) | READS | - |
| engine, probe: `mu` (incl. bond `d` alone), `nu_L`, `eta_D` | READS | - |
| engine, probe: `nu` (incl. bond `0` alone) | - | READS |
| engine, apply / entries: `z`, `g` | READS | - |
| engine, apply / entries: `Jp`, `JtJp` | - | - |
| `fv_zero_point_frame` (reads shapes only) | - | - |
| `fv_frame_reverse`, `padded_frames.tv_align_padded_frame` | READS (passed through) | READS (passed through) |

`R0` is read by four kinds of code: the right-canonical reconstructions (`T3Frame.to_t3` and its relatives, §1.3), the
consistency residual, pass-through (reverse, padded frames), and the engine's `nu` at bond 0. No engine row reads that
last value: `eta` at site `i` reads `nu` at bond `i + 1` (`sampling_variables.py:49`).

### 1.3 Every site, by file

Sites are functions; the lines are the lines that touch the carriers. The kinds:

- **C**: creates the carriers.
- **P**: reads a carrier as the point.
- **E**: exempts the carriers (`range(d-1)`, `[:-1]`, `[1:]`, or not reading them).
- **S**: the variation shift, `left[:-1]` / `right[1:]` on ranks, shapes or masks.
- **T**: passes them through.
- **B**: rank or mask bookkeeping of length `d + 1`, including the carrier-only bonds `rL_d`, `rR_0`.

| File | Sites (kind, `line`) | Count |
|---|---|---|
| `backend/algebra/tt_orthogonalization.py` | C `tt_left_orthogonalize` 91-107 (the remainder `Hf` is the last core); C `tt_right_orthogonalize` 131-137 | 2 |
| `backend/algebra/fv_conversions.py` | C `t3_orthogonal_representations` 123-267 (mask recurrence over bonds `0..d`: 197-215; up width `left_r[:-1]*right_r[1:]`: 215, 258-259); E `fv_to_t3` 96-118 (`LL[:ii]`, `RR[ii+1:]` never reach a carrier); C `t3_corewise_frame` 30-41 (`G0`, `G(d-1)` placed in the carrier slots) | 3 |
| `backend/algebra/fv_operations.py` | S `fv_variation_shapes` 96-113; T `fv_frame_reverse` 163-188; E `fv_frame_orthogonality_residual` 223-228; C+E `fv_zero_point_frame` 742-743 (admissibility exempts carriers), 763-765 (carriers set to 0, so the point is 0); P `fv_frame_consistency_residual` 437-506; P `fv_centers_consistency_residual` 509-592; P `fv_center_factors` 841-847 (`H_(d-1) = L_(d-1)`, 795-796); P `fv_lift_factors` 956-961 (`‖X‖` read off `S_0ᵀ`); S `t3weights_to_t3frameweights` 1073-1074 | 9 |
| `backend/algebra/tv_operations.py` | P `tv_to_dense` 82-84; P `tv_to_t3` 284-285 (`d = 1`), 327-329; P `tv_retract` 887-889 (shift, and the truncation ranks `left_ranks` include `rL_d`); E `tv_orthogonal_gauge_projection` 129-132; E `tv_oblique_gauge_projection` 194; E `tv_to_t3` without shift 292-299 (first core uses `L0`, never `R0`); E `tv_project_dense_onto_tangent_space` 419-441; E `tv_gauge_residual` 832; S `tv_corewise_lift` 568-569 and its transpose 644-645 (the last TT slot undamped, the coordinate twin of the carrier slot) | 10 |
| `backend/algebra/t3_linalg.py` | E `_inner_product_frame_transpose` 744-745 (`left[:-1]`, `right[1:]`) | 1 |
| `backend/algebra/sharing.py` | P `fv_shared_frame_data` 553 (via `fv_center_factors`); P `fv_tied_lift_factors` 728; P `ufv_shared_frame_data` 997 | 3 |
| `backend/algebra/padded_frames.py` | B `_frame_stores` 110-116 (widths `d + 1`); T `_fv_padded_centers` 262-283; T `fv_padded_frame` 322-325 (carriers: "old content only", no completion); T `tv_align_padded_frame` 702-703 | 4 |
| `backend/algebra/uniform_padded_frames.py` | E seeds skip the carriers 244-252; T 609 | 2 |
| `backend/algebra/ufv_conversions.py` | C `ut3_orthogonal_representations` 60-119 (frame masks `d + 1`, variation masks shifted, 115-118); C `ut3_corewise_frame` 122 (full `d + 1` masks, no shift) | 2 |
| `backend/algebra/ufv_masking.py` | S `ufv_variation_masks` 27-37; S `ufv_variation_masks_over_stack` 195-206 | 2 |
| `backend/algebra/ufv_operations.py` | T `ufv_frame_reverse` 228; E `ufv_frame_orthogonality_residual` 300-303; P `ufv_frame_consistency_residual` 338; P `ufv_centers_consistency_residual` 379; C `ufv_zero_point_frame` 439; P `ufv_lift_factors` 517-620 (boundary pass-through slot 541-543, 611); S `ufv_weights_from_ut3_weights` 812-813 | 7 |
| `backend/algebra/utv_operations.py` | P `utv_to_ut3` 297-300; P `utv_retract` 355-363 (incl. `frame_left_mask` ranks, `d + 1`); E `utv_orthogonal_gauge_projection` 475; E `utv_oblique_gauge_projection` 532; E `utv_gauge_residual` 576; E `utv_project_ut3_onto_tangent_space` 608-609; P `utv_corewise_retract` 397-398 (reads `(D, L)` as `(B, G)`) | 7 |
| `backend/algebra/ranks.py` | B `compute_orthogonal_representation_ranks` 662-672 (`left[d] = right[0] = 1`); B `frame_has_minimal_ranks` 748 (compares all `d + 1` left and right ranks) | 2 |
| `backend/optimization/geometry.py` | P `fv_base_point_tangent` 135; P `ufv_base_point_tangent` 154-155; P `_manifold_curvature_data` 235; P `_uniform_point` 678-684; P `ManifoldGeometryOps.base_point` 343, `.point_tangent` 392, `.tangential_curvature` 541-542; P `UniformManifoldGeometryOps.base_point` 893, `.point_tangent` 938, `.point_norm_sq` 929-932; S the `var_masks` field 797 and `from_frame` 851; B `require_frame_structure` 1043-1045 (checks the carrier bonds' masks); E `_uniform_lift_sigma_min` 699 (`left[1:-1]`, `right[1:-1]`) | 14 |
| `backend/optimization/optimizers.py` | P `LocalModel.regularization` 358-361 (through `base_point`); P `_zero_reference_gnorm` 871-875 (relies on the zero carrier: "its last left core is zero") | 2 |
| `backend/optimization/regularization.py` | P `IdentityRegularizer.gradient` 90-91 (through `point_tangent`) | 1 |
| `backend/sampling/sampling_variables.py` | P the rows that read the `L` store as the point's cores (17 of the probe graph's 58 rows read `L`; the point-carrying ones are `mu` at bond `d`, `nu_L`, `eta_D` and their tilde and dot twins, `z` without `Vc`, and the raw dot rows, table at 43-102); P apply's `z` closes `mu` at bond `d` (164); E the `Vc` route of `z` (51); P `nu` at bond 0 reads `R0` (47; unused downstream); S the mask table: `H` = (`left` lo, `right` hi), 1537 | 5 |
| `frame_variations_format.py` | B `T3Frame.left_ranks` / `right_ranks` 179-184; S `variation_shapes` 244-249; E `is_orthogonal` 360-361 (doc of the exemption); B `minimal_ranks` 399, `has_minimal_ranks` 438-439; B `validate` 534-548; P `to_t3` 730, `to_dense` 734, `allclose` 712, `orthogonalize` 747 (all through `R0`); P `consistency_residual` 771; B `random_orthogonal_like` 676; S `check_fw_pair` 1670-1676 and `T3FrameWeights.from_t3weights` 1591-1599; T `padded` 348 | 13 |
| `manifold.py` | P `T3Tangent.to_dense` / `to_t3` with `include_shift` 284-312; B `tangent_space_dimension` 604 (`left_ranks`); P `_check_same_tangent_space` 409-420 (compares the carriers too: §1.1); P `ManifoldGeometry.retract` 1317; P `CorewiseGeometry.retract` 1476 (`(D, L)` read as `(B, G)`) | 5 |
| `uniform_frame_variations_format.py` | B `UT3FrameMasks` 62-63 (`(d+1,)`); B `left_ranks` / `right_ranks` 192-197; B `validate` 503-504; S `_variation_masks_of` 994; S `check_ufv_pair` 1090-1091; S weights consistency 1500; P `to_ut3` 398-404 (through `R0`); B `minimal_ranks` 284, `has_minimal_ranks` 292 | 9 |
| `uniform_manifold.py` | B `tangent_space_dimension` 417; P `to_ut3(include_shift)` 484; P `UniformManifoldGeometry.retract` → `utv_retract` | 3 |
| `fitting.py` | P `check_given_frame` 1121-1123 (base point `(D, L)` compared with `x`); P `_frontend_frame` 976-980 (corewise) | 2 |
| `shared_geometry.py` | P the tied checks build `(D, L)` (299-300, 316, 327, 381-385); they read only `D` | 3 |
| **Total** | | **≈ 110 sites in 24 files** |

By kind, as I classified them: C 8, P 49, E 18, S 16, T 7, B 14 (a few sites have two kinds; the counts are approximate to one or two). The P sites share one root: **the point is read
off the frame**. Most of them reach `L(d-1)` through one of five doors: `base_point`, `point_tangent` /
`fv_base_point_tangent`, the shift of `tv_to_t3`, `fv_center_factors`, and the engine's point rows.

### 1.4 Functions by what they need

| They take a frame and use... | Functions |
|---|---|
| **only the orthonormal part** (the coordinate system of `T_x M`) | the gauge projections (both), the ambient projections (T3 and dense), `_inner_product_frame_transpose`, `tv_gauge_residual`, `fv_frame_orthogonality_residual`, `tv_to_dense` / `tv_to_t3` without shift, `fv_to_t3`, the engine's tangent rows (`Jp`, `JtJp`, `Jp_norm_sq`; `z`, `f`, `g` of the probe kind when `Vc` is given), the frontend `MANIFOLD.project`, `project_oblique`, `project_ambient`, `transport`, `randn`; the shapes alone: `fv_variation_shapes`, `fv_zero_point_frame` |
| **only the base point** | `ManifoldGeometryOps.base_point` (`(D, L)`: the orthonormal `L_0..L_(d-2)` and the carrier, read as the point's cores); `T3Frame.to_t3`, `to_dense`, `allclose`, `orthogonalize` (`(D, R)`); `LocalModel.regularization`; `check_given_frame`'s representation check |
| **both** | `tv_retract` and `utv_retract` (the frame for the embedding, the carrier for the shift); `to_t3` / `to_dense` with shift; `point_tangent` (the shapes of the orthonormal cores, the carrier's values); `fv_center_factors`, `fv_lift_factors` and the lift (zippers of `L` against `R`); `curvature_precompute`, `tangential_curvature`; the engine's `Kp` and its probe `z` without `Vc`; apply's and entries' `z`, `f`, `g`; the shared-frame companion; the consistency residuals |

**If a frame held only orthonormal cores, which functions would need the point passed separately?**

| Needs the point | Does it already receive the point by another route? |
|---|---|
| `tv_retract`, `utv_retract`, `to_t3` / `to_dense(include_shift)` | No. Every caller has the point at hand: `LocalModel.retract` (`optimizers.py:450`); the frontend `retract(p)` has only `p`. Mathematically the shift is `v + v_X`, the point's coordinates added to the step (`tv_to_t3` 327-329 adds `L(d-1)` to `H(d-1)`). |
| `base_point`, `point_tangent`, `LocalModel.regularization`, `IdentityRegularizer.gradient` | Partly. `point_objective` already reads `x` (`optimizers.py:612-618`), but `LocalModel` does not store `x`: its fields are `geom, oracle, batch, frame, centers, held, f, regularizer, geom_aux, curvature` (`optimizers.py:324-334`). `local_model` receives `x_cores` and drops it after `geom.frame(x_cores)` (553). |
| engine probe `z`, `f`, `g`, `r` | Yes, for the probe kind: the `Vc` route (`sampling_variables.py:51`); `LocalModel` passes `Vc` on every query (`optimizers.py:337-338`). Measured: with `Vc` these do not read `L(d-1)`. |
| engine apply / entries `z`, `f`, `g` | No. Apply's `z` closes `mu` at bond `d` (`sampling_variables.py:164`); no row takes `Vc` there. |
| engine `Kp` (raw directions at `(D, L)`) | No. The raw form is defined at the left-canonical point (`sampling_variables.py:104-105`). |
| `fv_center_factors`, `fv_lift_factors`, the lift, the shared companion, curvature data | The values they rebuild are the centers, which the construction already returns: `geom.frame` returns `(frame, centers)` (`geometry.py:311-325`), and `fv_center_factors` reproduces them "by contraction only" (`fv_operations.py:787-803`; its doctest checks equality at 827). |
| the consistency residuals | They exist to compare the two stored copies of the point. |
| `_zero_reference_gnorm` | The zero point is encoded by zero carriers (`fv_operations.py:763-765`); a separate zero point would replace them. |
| `fv_frame_reverse`, padded frames | They pass the carriers through; reverse makes the new `L(d-1)` from the old `R0` (`fv_operations.py:186-188`). |

---

## 2. Point, frame and tangent as data

### 2.1 Contents of each object

`C` is the stack of base points; `K` is the stack of directions at one base point.

| Object | `.data` | Orthonormal bases | Coordinates | The point | Shapes |
|---|---|---|---|---|---|
| `T3Frame` (`frame_variations_format.py:157-160, 252-258`) | `(D, U, L, R)`, four tuples of `d` cores | `D`, `U`, `L_0..L_(d-2)`, `R_1..R_(d-1)` | none | `L(d-1)` and `R0` (twice, §1.1) | `D_i: C+(nD_i, N_i)`, `U_i: C+(rL_i, nU_i, rR_(i+1))`, `L_i: C+(rL_i, nD_i, rL_(i+1))`, `R_i: C+(rR_i, nD_i, rR_(i+1))` |
| `T3Variations` (841-842, 889-893) | `(V, H)` | none | all | none | `V_i: K+C+(nU_i, N_i)`, `H_i: K+C+(rL_i, nD_i, rR_(i+1))`. Its `stack_shape` is `K + C`, "split-agnostic" (853-861) |
| `T3Tangent` (`manifold.py:149-150, 250-251`) | `(frame, variations)`: **objects**, not arrays | the frame's | the variations | the frame's carriers | `frame_stack_shape = C` (226), `tangent_stack_shape = K`, derived (231-238), `stack_shape = K + C` (241-243) |
| `T3FrameWeights` (1474-1481) | `(down, up, left, right)`, `d` vectors each | none | a diagonal metric on coordinates | none | `C+(size,)`, frame-like (1465-1472) |
| `UT3Frame` (`uniform_frame_variations_format.py:110-130`) | `(D_sc, U_sc, L_sc, R_sc, shape, masks)` | as ragged, padded | none | slice `d-1` of `L_sc`, slice `0` of `R_sc` | supercores `(d,)+C+(...)`; masks `UT3FrameMasks`: down and up `(d,)+C+(n,)`, left and right `(d+1,)+C+(r,)` (60-63) |
| `UT3Variations` (602-605) | `(V_sc, H_sc, shape, masks)` | none | all | none | `(d,)+K+C+(...)`; masks `(d,)+K+C+(size,)`, **stored `K`-fold** (§5.2) |
| `UT3Tangent` (`uniform_manifold.py:126-127`) | `(frame, variations)` objects | | | | as ragged |
| backend ragged frame | `(D, U, L, R)` | as `T3Frame` | | carriers | |
| backend ragged variations | `(V, H)` | | all | | |
| backend uniform frame | `UT3Frame.data` (6 elements) | | | | |
| backend uniform variations | the **bare pair** `(V_sc, H_sc)` in the geometry's methods; its masks are held by the geometry (`geometry.py:795-798, 864-867`) | | | | |
| backend corewise "frame" | `(B, G)`, the point itself (`geometry.py:567-576`); uniform `(B_sc, G_sc, shape, masks)` (1177-1186) | none | | all of it | |
| centers | `(Vc, Hc)` (`geometry.py:311-325`) | none | read as coordinates they give `2d · x` (§3) | `d` + `d` copies | `C+(nU_i, N_i)`, `C+(rL_i, nD_i, rR_(i+1))` |
| backend `LocalModel` | `geom, oracle, batch, frame, centers, held, f, regularizer, geom_aux, curvature` (`optimizers.py:324-334`) | frame | | frame carriers, centers, held sweeps (`xi, mu, nu, eta, r`), `f` | |
| frontend `LocalModel` | `(geometry, backend)` (`fitting.py:855-856`); `.frame` derived (879-884) | | | | |

### 2.2 "A point expressed in a frame": the forms it takes today

| Form | Type | Where | What it is mathematically |
|---|---|---|---|
| the carriers inside a frame | part of `T3Frame` / frame tuple | §1 | the point's coordinates in two gauges |
| `(frame, centers)`: the second output of `t3_orthogonal_representations` | `T3Variations` (frontend), `(Vc, Hc)` (backend) | `frame_variations_format.py:1357-1451`; `geometry.py:311-325` | `2d` single-slot representations of `x`; as one tangent, `2d · x` |
| `point_tangent(frame)` = `fv_base_point_tangent` | backend variations `(V, H)` | `geometry.py:121-135, 388-392` | `x` as a gauged tangent, `v_X` |
| `base_point(frame)` | `(D, L)` cores | `geometry.py:335-343` | `x` in left-canonical form |
| `T3Frame.to_t3()` | `TuckerTensorTrain` `(D, R)` | `frame_variations_format.py:721-730` | `x` in right-canonical form |
| `T3Tangent.to_t3(include_shift=True)` | `TuckerTensorTrain` | `manifold.py:297-312` | `x + v` |

There is no frontend method that returns `v_X` as a `T3Tangent`. The frontend docstring example of `T3Tangent`
(`manifold.py:137-138`) builds `T3Tangent(frame, variations)` from the second output, which is `2d · x`.

### 2.3 How each optimizer carries its iterate between steps

| Optimizer | Between steps | Built each step | Line |
|---|---|---|---|
| `newton_cg` | `x` (raw cores: ragged `(B, G)`, uniform bare supercore pair), `scored` (three floats) | `lm` is rebuilt only after an accepted step (`lm = None`, 2519): `frame`, `centers`, `held` from `geom.frame(x)` | `optimizers.py:2309-2337, 2517-2520` |
| `newton_cg`, iteration 0 with a padded start | `start_frame`, `start_centers` (an aligned frame and its zero-padded centers) | consumed at iteration 0 (2337) | 2295-2303, 2333-2337 |
| `gradient_descent` | `x`, `f` | `lm` every iteration, accepted or not | 1200-1237 |
| `mc_sgd` | `x` | `local_model` inside the step | 1278-1283, 798 |
| `adam` | `cores`, `m`, `v` (moment trees shaped like the cores) | `local_model` inside the step; on a manifold geometry `g` is in frame coordinates, a different frame each step, with no transport (`optimizers.py:822-829`; docstring 1309-1311: "ill-advised and unsupported") | 1328-1335 |
| frontend | `s.rewrap(x_cores)` → `TuckerTensorTrain` / `UniformTuckerTensorTrain` with `x0`'s shape and masks | | `optimizers.py:91-94, 754` |

### 2.4 The same information stored twice or more

| Information | Copies |
|---|---|
| the point `x` during one Newton iteration | `x` (cores, the loop variable); `L(d-1)` and `R0` in the frame; `Hc` (`d` copies, two of them equal to the carriers); `Vc` (`d` copies); `held` (`mu`, `nu`, `z`/`r`, sweeps through the point) |
| the point in the frame | `T(D, L)` and `T(D, R)`, with a consistency check (`fv_operations.py:437`) |
| rank structure, ragged | four rank stores read off core shapes (`frame_variations_format.py:171-184`); variation shapes read again off the frame (`fv_operations.py:96-113`) |
| rank structure, uniform | `UT3FrameMasks` in the frame; `masks` (the point's) and `var_masks` (the frame's, shifted) in `UniformManifoldGeometryOps` (795-798); `UT3VariationsMasks` in each variations object, `K`-fold |
| the frontend frame of a local model | derived again from the backend frame (`fitting.py:879-884`) |
| the corewise frontend frame `(B, G, G, G)` | `G` three times (`fv_conversions.py:40-41`) |

---

## 3. "Variations" versus "centers"

| Object | Mathematics | Names it goes by | Sites |
|---|---|---|---|
| the coordinates of a tangent `v` | `(V, H)` with `v = Σ_i` of the single-hole terms | "variations", `T3Variations`, `tucker_variations`, `tt_variations` | everywhere in `tv_*`, `T3Tangent` |
| the centers | `Hc_i` = the point's TT core with the orthogonality center at site `i` (`Hc_i = L_i T_i`, `fv_operations.py:795-797`); `Vc_i` = the point's Tucker core at site `i` under `U_i` (`S_iᵀ D_i`, 798-800). Each, alone in its hole, gives `x` (`fv_operations.py:525-535`). Together, read as one tangent, they give `2d · x` (measured: ratio of norms `8.000` at `d = 4`). They are not gauged: `L_iᵀ Hc_i = T_i ≠ 0` (`manifold.py:143-144` shows `is_gauged()` is `False`). | "centers" in the backend optimization layer; "variations" / `T3Variations` / `UT3Variations` in the frontend and in `fv_conversions`; "variation cores" / `var_tt_cores` / `return_variation_cores` in the sweep (`tt_orthogonalization.py:63-110`); "Tucker centers" for `Vc` in the engine (`sampling_variables.py:2054`) | |

**The name "centers"** appears on 235 lines in 17 files. Most of them are in `backend/optimization/optimizers.py` (57),
`fv_operations.py` (42), `sampling_variables.py` (41) and `geometry.py` (31) (grep for the words `centers`, `Vc`, `Hc`,
`start_centers`, `old_centers`).

**Where the centers are named or typed as variations:**

| Site | What happens |
|---|---|
| `fv_conversions.py:7` (module docstring) | "factors t3 data into the orthogonal frame + **gauged variations**": the second output is neither a tangent nor gauged |
| `fv_conversions.py:265-267` | the local name `variation` |
| `frame_variations_format.py:1357-1451` (frontend `t3_orthogonal_representations`) | returns `T3Variations(*centers)`; the docstring calls them "Variations for frame-variation representations of x" |
| `frame_variations_format.py:1602-1638` (`t3svd_orthogonal_representations`) | returns "the variations of that representation"; its doctest passes them to `W.is_consistent_with(variations)` (1633) |
| `manifold.py:137-138` (`T3Tangent` docstring) | `T3Tangent(frame, variations)` from the centers |
| `uniform_frame_variations_format.py:1100-1190` | the uniform twin returns `UT3Variations` of the centers, with variation masks |
| `ufv_conversions.py:60-119` | returns `variation_data` with variation masks (115-118) |
| `fitting.py:1199-1200` | `frame_data, variations = ...; centers = (variations[0], variations[1])`: passed from one name to the other |
| `geometry.py:830-831` (`from_point`) | takes only the masks of the second output (`variation_data[3]`) |
| `geometry.py:879-881` | `frame, variations = ...; return frame, (variations[0], variations[1])` (centers) |
| `geometry.py:744-746` (`_ufv_padded_centers`) | the parameter `old_variations` holds old centers |

**Where the centers are used as such:** the probe `z` through `Vc` (`optimizers.py:337-338, 563-565`; engine
`sampling_variables.py:51`); `fv_centers_consistency_residual` (`fv_operations.py:509`); `_fv_padded_centers`
(`padded_frames.py:262-283`); the padded start's `start_centers` (`optimizers.py:2295-2337`); the shared companion's
`centers` (`sharing.py:553`). In the tied embedding a center `H_i` replaces the up core `U_i`: "the identity
`S_i`-absorbed-`U_i == H_i`" (`tv_operations.py:233-234, 251`; uniform `utv_operations.py:244`). `fv_center_factors`
recomputes the same centers from `L` and `R`, by contraction (`fv_operations.py:775-847`).

---

## 4. The corewise frame

| Site | Form | What it does |
|---|---|---|
| `fv_conversions.t3_corewise_frame` (`fv_conversions.py:30-41`) | `(B, G, G, G)` | the §6.3 substitution `(U, L, R) → G` |
| `ufv_conversions.ut3_corewise_frame` (122) | `(B, G, G, G, shape, masks)` with masks `(tucker, tucker, tt, tt)`, `d + 1`, no shift (`uniform_manifold.py:1173-1178`) | |
| `CorewiseGeometry.frame` (`manifold.py:1403-1408`), `UniformCorewiseGeometry.frame` (`uniform_manifold.py:1169-1180`) | frontend `(B, G, G, G)` | |
| `CorewiseGeometry.retract` (`manifold.py:1468-1478`) | reads `(D, L)` as `(B, G)` | **guesses** the frame kind: refuses when the up and left core shapes differ, and cannot tell when they agree (docstring 1463-1466) |
| `UniformCorewiseGeometry.retract` → `utv_corewise_retract` (`utv_operations.py:397-398`) | reads `frame_data[0]`, `frame_data[2]` | no guess; a manifold frame given here would be read as a point with no error (by reading) |
| `CorewiseGeometryOps.frame` (`geometry.py:567-576`) | backend `(B, G)`, centers `None` | "the frame is the point (P16)" |
| `UniformCorewiseGeometryOps.frame` (1177-1186) | `(B_sc, G_sc, shape, masks)` | |
| `_require_frame_form` (`geometry.py:269-286`) | refuses `(B, G, G, G)` in the backend | "read as a point it would pass `G` three times, a silent wrong answer" (276-277) |
| `sampling_variables.frame_form` (1839-1890) | tells the four forms apart by layout and count | 4 stores → manifold; 2 → corewise (ragged); 6 → manifold, 4 → corewise (uniform). A frontend corewise `(B, G, G, G)` is read as a **manifold** call (doctest 1863-1864). |
| the engine's corewise graph (`sampling_variables.py:127-149, 682-692`) | derived from the manifold graph | drops every row reading `U`, `R`, `V`, `H`, `Vc`; renames the rest; each sweep runs once |
| `fitting._frontend_frame` (`fitting.py:970-983`) | backend `(B, G)` → frontend `(B, G, G, G)` | the translation between the layers |
| `fitting.local_model` (1187-1189) | | refuses `frame=` on a corewise geometry |
| `tv_corewise_lift` doctest (`tv_operations.py:551-552`) | builds `t3_corewise_frame((D, L))` to state the lift's identity | |

**What each form lets the code reuse, and what it costs:**

| Form | Reuses | Costs |
|---|---|---|
| `(B, G, G, G)` | the whole tangent machinery unchanged: `T3Tangent`, `tv_to_dense`, `tv_to_t3`, the frontend sampling methods. The single-hole formulas give `dΦ(B, G)[dB, dG]` (`manifold.py:1371-1381`). | `G` stored three times; the engine takes the manifold path (separate `L` and `R` sweeps over the same `G`); `retract` cannot always tell the form; a translation step in `fitting.py`; a guard in the backend; the frontend and backend frames of one corewise model differ. |
| `(B, G)` | the engine's corewise graph (each sweep once); `base_point` is the frame itself (`geometry.py:586-592`) | `tv_*` cannot take it (they unpack four stores), so the frontend `T3Tangent` cannot hold it |

---

## 5. `K` and `C`

### 5.1 Measurements

| Quantity | Value | Source |
|---|---|---|
| `contract` / `jet_contract` calls in the library | 212 (204 with a literal string) | `r11_contract_scan.py` |
| literal strings containing `K` | **120** (88 in `sampling_steps.py`, 18 `t3_linalg.py`, 4 `tv_operations.py`, 4 `utv_operations.py`, 3 `tt_operations.py`, 3 `sharing.py`) | same |
| of these, with `K` in the output and at least one operand **without** `K` | **120 of 120**: every `K` string broadcasts a frame-like or sweep operand (`C` only) over the directions. Example: `'Caib,PWCi,PWKCb->PWKCa'` (`sampling_steps.py:117`). | same |
| strings where `K` is summed away | 0 | same |
| engine rows that carry `K` | probe graph 33 of 58; apply 21 of 43; entries 20 of 41 | `carries_K` column, counted on the module's tuples |
| engine rows that run once and are shared across `K` | probe 25 of 58: `xi, mu, nu, nu_L, eta, eta_D, z, r, f, w_tilde`, the tilde sweeps, `g` | same |
| held variables (reused across CG matvecs) | `xi, mu, nu, eta, r`: none carries `K` | `optimizers.py:506` doctest |

**Does `contract` broadcast within a group?** Yes: "a size-1 axis broadcasts" (`contractions.py:386`;
`docs/grouped_contractions.md:94-95`). Checked: with `A` of shape `(1, 3, 2, 5, 4)` and `x` of shape `(4, 3, 4)`,
`contract('Caib,Cb->Ca', A, x)` gives `(4, 3, 2)`, equal to the `K`-string form `contract('Caib,KCb->KCa', A[0], x)`.

### 5.2 Code that exists only for `K`

| Site | Lines | What it does |
|---|---|---|
| `sampling_variables._read_K` | 1076-1116 (41) | reads `K` off `V[0]` or `D_dot[0]`; requires exact `K + C` on every direction |
| the `carries_K` column and `lens` / `lens_no_K` | 12, 31, 390, 670-673, 1174, 1485, 2325 | which rows run with `K` |
| `sampling_steps._with_K` | 884-905 (22) | places the full weight against `K` |
| `tv_operations.tv_to_t3`, broadcast of the frame over `K` | 258-268 | |
| `tv_operations._tangent_stack_split`, `_pair_frame_leaves`, `_unpair_frame_leaves`, `tv_(un)stack_tangent_stack`, `tv_(un)stack_frame_stack` | 649-753 | the two-stack split; the leaves need a depth-aware zip |
| `utv_operations` twins of the above (`_tangent_stack_split`, `_pair_leaves`, `_unpair_leaves`, `_depth_to_pair`, the four stackers, `utv_sum_tangent_stack`) | 58-186 | |
| `utv_to_ut3` `bcast` | 262-268 | inserts `K` size-1 axes **after** the leading `d` (plain broadcasting would align `d` with `K`) |
| `utv_retract` `bcast_over_K` | 357-373 | the truncation ranks broadcast over `K` |
| `utv_corewise_retract` `bcast_sc`, `bcast_mask` | 403-416 | |
| `geometry._uniform_additive_retraction` `lift` | 1123-1128 | |
| `geometry._var_masks_for` | 665-675 | |
| `ufv_masking.ufv_variation_masks_over_stack`, `_masks_over_stack` | 195-225 | |
| `uniform_manifold._broadcast_variation_masks_over_K` | 53-70 | |
| `utv_sampling._gauge_masks_over_Knew` | 88-97 | |
| `fitting._tangent_at`, the `K` masks | 726-728 | |
| `check_ufv_pair`, the suffix rule and masks "constant along the K stack" | `uniform_frame_variations_format.py:1074-1098` | **this is where "uniform ranks vary along `C` but never along `K`" is enforced** |
| `ufv_weights_consistent` | `ufv_operations.py:775-790` | |
| `check_fv_pair` suffix rule | `frame_variations_format.py:1236-1246` | |
| `T3Variations.stack_shape` "split-agnostic", meaning `K + C` | 853-861 | |
| `T3Tangent.frame_stack_shape`, `tangent_stack_shape`, `stack_shape` | `manifold.py:225-243` | |
| `T3Tangent.unstack_tangents`, `stack_tangents`, `sum_tangents` (beside `unstack_frame`, `stack_frame`) | `manifold.py:353-360, 1017-1100` | two stack/unstack pairs (`docs/batching_and_stacking.md` §6) |
| `zeros(stack_shape=K)`, `from_vector(tangent_stack_shape)`, `randn(stack_shape)`, `random_orthogonal(tangent_stack_shape)`, `randn_like` | `manifold.py:320-332, 363-395, 1173-1215` | the `K` argument of the constructors |
| `check_fw_pair` (the weight carries `C`, not `K + C`) | `frame_variations_format.py:1641-1683` | exists because the variations alone cannot tell `K` from `C` (1653-1659) |
| `_record_stacked_gauge_scale` | `manifold.py:1539-1548` | |
| `_check_gauge_scale_shape` | `tv_operations.py:838-852` | |
| `UT3VariationsMasks.__post_init__` copies its masks | `uniform_frame_variations_format.py:559-565` | so a `K`-broadcast mask view is materialized `K`-fold, and value-hashed |

### 5.3 Which code runs with a nonempty `K`

No optimizer in the library builds a `K`-stacked direction. CG, the step forms, the switch tracking, the references
and the alignment all pass single directions (reading of `optimizers.py:1363-1430, 2393-2486`). A nonempty `K` comes
only from the user-facing surface:

- the transposes with `sum_over_samples=False` (`W` becomes the tangent stack): `manifold.py:844, 983, 1010`,
  `uniform_manifold.py:692, 713, 731`;
- `randn(stack_shape=...)`, `zeros(stack_shape=...)`, `from_vector(tangent_stack_shape=...)`, `stack_tangents`;
- a `K`-stacked trial tangent given to the frontend `LocalModel` (`fitting.py:722-723`), whose curvature path pairs
  element `k` of a direction with element `k` of its lift (`sampling_variables.py:107-108`).

It is exercised by tests (`test_manifold`, `test_uniform_manifold`, `test_sharing`, `backend/test_fv_operations`,
`backend/test_tv_operations`, `test_uniform_probing`, `test_dispatch`, `oracle_sweeps/o1_ragged`) and by six how-do-I
examples (`examples/howdoi/stacking_tangent.py`, `tangent_vectors_make.py`, and others).

### 5.4 What is computed once and shared across `K` today

| Computed once per frame | Would be under a frame duplicated over `K` |
|---|---|
| the orthogonal representation | computed `K` times, or computed once and copied |
| the engine's 25 plain rows, incl. the held sweeps `xi, mu, nu, eta, r` (`W`-scaled) | `K` times the work, and `K` times the held memory, which `W` scales (the memory note: the CG loop runs at low memory) |
| lift factors, curvature data (`fv_operations.py:850-882`: "broadcast over `K` in the lift") | `K` times |
| the shared companion | `K` times |
| uniform frame masks | `K + C`-stacked host masks, value-hashed as jit keys |

### 5.5 Could plain broadcasting of a frame with size-1 stack axes stand in for `K`?

- `contract` would accept it (§5.1).
- These checks refuse it today, deliberately:
  - `check_fv_pair` requires the frame stack to be a suffix of the variation stack (`(1, 3)` is not a suffix of
    `(4, 3)`; 1240).
  - The engine compares stacks by "tuple equality, not broadcast compatibility, since a size-1 axis would broadcast
    silently" (`sampling_variables.py:303-304`, `_read_K` 1101, 1111).
  - `check_ufv_pair` (1077).
  - `T3Frame.validate` requires one stack on every core (519-532).
- On the uniform layout the stacks sit after the leading `d`. A frame `(d,)+(1,)+C` would make the `bcast` /
  `lift` insertions of §5.2 unnecessary.
- With size 1 meaning "shared", a size-1 axis of a frame stack would mean either a genuine single base point or a
  slot shared by directions. `sum_tangents` (sum over `K`, keep `C`) and the same-frame guard would have to tell
  these apart.

### 5.6 The two designs, side by side (no recommendation)

| | Independent `K` (today) | No `K`: directions only in `C` (frame duplicated, or broadcast with size-1 axes) |
|---|---|---|
| string letters | `K` in 120 `contract` strings | drop the letter; the strings keep their structure |
| engine | `carries_K`, `_read_K`, `_with_K`, two `GroupLengths` | one stack; rows lose the column |
| per-frame work and memory | once per frame, shared by `K` directions | duplicated: `K` times work and held memory. Broadcast: once, if every stack check accepts size-1 broadcasting |
| stack checks | exact equality, suffix rules | duplicated: exact equality. Broadcast: broadcast-compatibility, which today's guards reject as a silent-error risk |
| frontend | two stack/unstack pairs; three stack-shape properties; `check_fw_pair` | one stack; but "the same frame" for a batch of directions is no longer a type-level fact |
| uniform masks | frame masks `C`, broadcast over `K` by six helpers; `UT3VariationsMasks` copies them `K`-fold anyway | masks `C'`; the six helpers go |
| same-tangent-space guard | one frame per tangent object; guard compares frames | each `C` element has its own frame; operations between directions need per-element frame equality |
| exact Hessian on a stack | pairs `k` of a direction with `k` of its lift (one frame) | pairs per `C` element |

---

## 6. The geometry objects

### 6.1 Backend: `backend/optimization/geometry.py`

Columns: M = `ManifoldGeometryOps` (290-543), CW = `CorewiseGeometryOps` (546-659), UM = `UniformManifoldGeometryOps`
(779-1111), UC = `UniformCorewiseGeometryOps` (1132-1262). The callers are in `backend/optimization/optimizers.py`
unless named.

| Member | In | Mathematical meaning | Takes → returns | Callers | Exists because |
|---|---|---|---|---|---|
| `groups` (field) | all | the sharing partition; restricts to the tied submanifold | | | sharing is a field (module docstring, 30-35) |
| `shape`, `masks` (fields) | UM, UC | the fixed rank as data ("a uniform manifold at a given rank is a different manifold", 20-21) | | | the optimizer's state is a bare supercore pair, which carries no masks (783-786) |
| `var_masks` (field UM; property UC 1166-1172) | UM, UC | the frame's shifted masks | | | the carriers' shift; bare state |
| `from_point` (801-832, UC 1147-1154) | UM, UC | the geometry at a point's rank; requires minimal ranks (811-829) | point data → geometry | `fitting.py:1033-1034` | bare state |
| `from_frame` (835-852) | UM | the same, from a frame in hand | frame data, point masks → geometry | `fitting.py:1032`; `with_frame` | bare state |
| `with_sharing` | all | restriction to tied factors | sharing → geometry | `fitting.py:752` | sharing as a field |
| `n_stack`, `_variations` | UM, UC | none: plumbing (`|C|`; re-attach held masks, broadcast over `K`) | | own methods | bare state; `K` |
| `frame(x)` | all | the frame at `x`; manifold: orthonormal frame **and centers**; corewise: the point itself, centers `None` | cores → `(frame, centers)` | `local_model` 553 | |
| `stack_shape(x)` | all | none: plumbing (which axes are `C`) | cores → `C` | 550, 616, 695; `regularization.py:27` | raw arrays |
| `base_point(frame)` | all | the point `x` (manifold: `(D, L)`) | frame → cores | `LocalModel.regularization` 358-361; `tangential_curvature`; CW `retract`, `point_tangent` | **the frame carries the point** |
| `precompute(frame)` | all | none: a cache (the shared companion, or `None`) | frame → aux | 567, 876, 958; `fitting.py:965` | performance; sharing |
| `project(frame, v, aux)` | all | the gauge projection `Π` (tied post-pass when shared); CW: identity or group mean | frame, coordinates → coordinates | `LocalModel` 379-445; 876, 958; `regularization.py:94-97`; `fitting.py:960` | |
| `retract(frame, v, aux)` | all | `R_x(v)`: manifold `t3svd(x + v)`; corewise `x + v` | frame, coordinates → cores | `LocalModel.retract` 450-451 | |
| `inner(a, b)` | all | the coordinate metric (HS on gauged coordinates at an orthonormal frame) | coordinates², → `K + C` | CG 1382, 1424; 1211, 2340, 2409, 2423; `regularization.py:98` | |
| `point_norm_sq(x)` | all | `‖x‖²` (M: left-orthogonalizes first, 378-386); CW: `Σ‖core‖²` | cores → `C` | `regularization.py:88` | raw arrays |
| `point_tangent(frame)` | all | `v_X`, the point as a gauged tangent | frame → coordinates | `regularization.py:91` | **the frame carries the point** |
| `point_data(x)` | all | none: the point "as an oracle reads it, a corewise frame" | cores → corewise frame | `point_objective` 617 | the oracle's only argument type is a frame; raw arrays |
| `zero_point_frame(frame)` | all (CW, UC: `None`) | a frame at the zero tensor: convention, seeded Haar | frame → frame | `_resolve_g0_reference` 900-912 | policy (the default reference) |
| `with_frame(frame)` | M, UM | M: itself; UM: the geometry at the frame's masks | frame → geometry | 947-956, 1138 | rank continuation; bare state |
| `aligned_padded_frame(x0, x_old, project, hint, ..., timing)` | M, UM | the aligned padded frame at a rank increase, with zero-padded centers | → `(frame, centers, movements, seconds)` | `_alignment_member` 1038-1047, 1130 | rank-continuation policy; `timing` is instrumentation |
| `require_frame_structure(x, frame)` | M, UM | none: validation | | `_local_model_phases` 555-559 | validation |
| `curvature_precompute(frame, g, aux, damping)` | all | the exact Hessian's per-frame data: lift factors, `grad f` as a T3 `z`, its sweep **at `(D, L)`** (235) | | 573-574 | mathematics; reads the carrier |
| `lift(frame, v, data)` | all (CW: identity) | `L`: coordinates → raw core variations of `(D, L)` | | 405, 425 | mathematics |
| `lift_transpose` | all | `Lᵀ` | | 422 | mathematics |
| `tangential_curvature(frame, θ̂, data)` | all (CW: `None`) | `K_{grad f} θ̂` at `base_point(frame)` | | 420 | mathematics; reads the point through `base_point` |

**Counts by kind.** The four classes have 87 members together (20 + 17 + 27 + 23, fields included).

| Kind | Members |
|---|---|
| mathematics | `frame`, `project`, `retract`, `inner`, `curvature_precompute`, `lift`, `lift_transpose`, `tangential_curvature`, and the meaning of `point_norm_sq` |
| because the frame carries the point | `base_point`, `point_tangent` |
| because the optimizer's state is raw arrays | `stack_shape`, `point_data`, `point_norm_sq` (taking cores), and in the uniform twins `shape`, `masks`, `var_masks`, `from_point`, `from_frame`, `n_stack`, `_variations` |
| rank-continuation policy | `zero_point_frame`, `with_frame`, `aligned_padded_frame` (with `timing`, instrumentation) |
| validation | `require_frame_structure` |
| cache | `precompute` |

The `Geometry` protocol declares 10 members and documents 4 optional start-frame members and 4 exact-mode members
(`optimizers.py:74-175`).

### 6.2 Frontend

| Member | `MANIFOLD` (`manifold.py:1133-1367`) | `COREWISE` (1370-1478) | Uniform twins (`uniform_manifold.py:935-1249`) | `SharedGeometry` (`shared_geometry.py:75-388`) |
|---|---|---|---|---|
| `frame(x)` → frame | orthonormal frame; drops the centers (1170) | `(B, G, G, G)` (1408) | `UT3Frame.from_ut3`; `(B, G, G, G)` | ties `x`, then the base's (171-197) |
| `randn(frame, K)` → tangent | `Π` of raw normal (1173-1194) | raw normal | the same, with `zero_padding` | tied `Π` (267-274) |
| `random_orthogonal(...)` → tangent | random frame and tangent (1196-1208) | | UM | |
| `randn_like(t)` | | | | |
| `project(v)` → tangent | `Π`, safe-mode orthogonality check (1217-1234) → `tv_orthogonal_gauge_projection` | identity (1427-1432) | UC: masks the padding | 4-way `is` dispatch on the base (228-248) |
| `project_oblique(v)` | vector-preserving gauge fix (1236-1251) | | UM | base's (250-256) |
| `inner(t1, t2)` | coordinate dot; safe mode requires the same frame, an orthogonal frame and **both gauged** (1253-1277) | `corewise_inner` | | base's |
| `norm(t)` | the same, one operand (1279-1295) | | | base's |
| `retract(p)` → point | orthogonality check, `tv_retract` (1297-1318): "the current point is carried by `p.frame`" (1304-1305) | guesses the frame kind (1468-1478) | `utv_retract` / `utv_corewise_retract` | 4-way dispatch; tied checks (282-340) |
| `project_ambient(frame, grad, method)` | `tv_project_*` (1320-1351) | | UM | tied (342-372) |
| `transport(v, new_frame)` | `project_ambient(new_frame, v.to_t3())` (1353-1367) | | UM | tied (374-387) |
| `shared_frame_data`, `precompute`, `groups`, `base`, `sharing`, `base_name`, `is_uniform`, `__eq__`, `__hash__` | | | | wrapper plumbing (114-168, 199-220) |

### 6.3 How the two hierarchies relate

- **Parallel, not layered.** The frontend methods call the algebra directly (`manifold.py:1233, 1250, 1317,
  1339-1342`). They never call a `*GeometryOps`.
- **Joined by identity.** `fitting.ragged_backend_geometry` maps `geometry is t3m.MANIFOLD` to `ManifoldGeometryOps()`
  (`fitting.py:738-753`); `_require_layer` (986-1003) and `_is_manifold` (1006-1010) test `is` likewise;
  `backend_geometry` (1017-1034) builds the uniform ones `from_point` / `from_frame`.
- **Mixed in one model.** The frontend `LocalModel` calls the backend `geom.project` in `evaluate` (`fitting.py:960`)
  and the frontend `geometry.retract` in `retract` (963-967).
- **Sharing.** In the backend it is the `groups` field plus `with_sharing`. In the frontend it is a third class,
  `SharedGeometry`, wrapping a singleton and dispatching on `self.base is ...` (228-248, 293-340).

---

## 7. One Newton step, in mathematical objects

Ragged manifold, Gauss-Newton, line search, no regularizer. The rows marked ⚠ are those where the code object is not
the mathematical object.

| # | Mathematics: in → out | Code object | Function (`file:line`) |
|---|---|---|---|
| 0 | the user's point `x0` → minimal-rank `x0` (the same tensor) | `TuckerTensorTrain` → cores | frontend `newton_cg` `optimizers.py:322` → `_setup` 97 → `_ragged_minimal` 71; `backend_geometry` `fitting.py:1017` → `ragged_backend_geometry` 738 (identity map) |
| 1 | `x` → a frame of `T_x M` | cores → `(frame, centers)`. ⚠ the frame also holds `x` (carriers), and the centers hold `x` `2d` times | `_local_model_phases` `backend/.../optimizers.py:526` → `geom.frame` `geometry.py:311` → `t3_orthogonal_representations` `fv_conversions.py:123` |
| 2 | (`x`, data) → `f(x)` | (frame, `Vc`, batch) → `f`, `held`. ⚠ `x` is given as a frame plus the Tucker centers | `oracle.query` `backend/.../fitting.py:650` → engine `sampling_variables.py:2023` (`optimizers.py:565`) |
| 3 | per-frame cache | `geom_aux = None` (unshared) | `geometry.py:345-354` (`optimizers.py:567`) |
| 4 | → the raw cotangent `Jᵀ M r ∈ X*` | block pair `(V_tilde, H_tilde)`. ⚠ a covector held in the coordinates' shape; the frontend wraps it as a `T3Tangent` "before the projection" (`manifold.py:758-759`) | `LocalModel.gradient` `optimizers.py:374-378` (query `'g'` with `held`) |
| 5 | `X* → T_x M`: the Riemannian gradient `g = Π Jᵀ M r` | coordinates `(V, H)`. ⚠ the identification `X* ≅ X` is the identity on coordinates, valid at an orthonormal frame | `geom.project` `geometry.py:356` → `tv_orthogonal_gauge_projection` `tv_operations.py:89` |
| 6 | `‖g‖` | `geom.inner` | `optimizers.py:2340`, `geometry.py:372-376` |
| 7 | iteration 0: the reference `‖g(0)‖` at the frame of the zero tensor | `zero_point_frame(lm.frame)`: a frame whose carriers are 0 (so its point is 0). ⚠ the point 0 is encoded by zeroing the carriers | `_resolve_g0_reference` 880, `_zero_reference_gnorm` 863-877, `fv_zero_point_frame` `fv_operations.py:627` |
| 8 | iteration 0: `f(x)` by the point route | cores as a corewise frame. ⚠ `point_data` is the identity, there to give the point the oracle's argument type | `_scored` 621 → `_point_objective_parts` 612 → `geom.point_data` `geometry.py:394-400` |
| 9 | solve `H p = −g` on `T_x M` (CG) | coordinates; `p` | `_cg_solve` 1433 → `_cg_core` 1402 → `xwhile` → `_cg_body` 1363 |
| 9a | `H d = Π Jᵀ M J Π d` | `hvp`: project, query `'JtJp'` with `variations=Πd` and `held`, project. ⚠ the input is a coordinate vector in `X` (not assumed gauged: `Π` is applied first), so `H` acts on `X` and is `Π`-sandwiched | `LocalModel.hvp` `optimizers.py:398-403` |
| 10 | `⟨g, p⟩`, `⟨p, H p⟩`, `‖p‖` | `geom.inner`, `lm.quadratic` → query `'Jp_norm_sq'` | 2409, 2417-2423, 390-396 |
| 11 | `x_trial = R_x(α p)` | ⚠ `(frame, α p)` → cores: the point is read from the frame (`L(d-1)` folded into the last core); the truncation ranks are read off the frame's cores | `lm.retract` 450 → `geom.retract` `geometry.py:364` → `tv_retract` `tv_operations.py:855` → `tv_to_t3(include_shift=True)` 205/327-329 → `t3svd` 892 |
| 12 | `f(x_trial)` | cores via `point_data` | `_scored` 2434 |
| 13 | accept: `x ← x_trial` | cores; `lm = None` | 2517-2520 |

Exact mode adds, at step 1, `curvature_precompute` (`optimizers.py:570-575`). Its lift factors are read off the
frame's `L` chain, carrier included (`fv_operations.py:841-847, 956-961`); its `z_sweep` is at `(frame[0], frame[2])`
(`geometry.py:235`). It adds, at step 9a, `lift` → query `'Kp'` with `core_directions` at the point `(D, L)` →
`tangential_curvature` at `base_point(frame)` → `lift_transpose` (`optimizers.py:404-422`). ⚠ the point enters here
three times through the frame.

---

## 8. The gauge

### 8.1 How the carriers transform, worked out

**The gauge group of a frame.**

- Independent orthogonal matrices act on each side of each internal edge: `Q_i ∈ O(rL_i)` on the left store at TT bond
  `i`, and `P_i ∈ O(rR_i)` on the right store (`i = 1 .. d-1`).
- `O_i ∈ O(nD_i)` acts on the down store, and `W_i ∈ O(nU_i)` on the up store.
- The boundary bonds `0` and `d` have no gauge: the tails are summed (`fv_operations.py:468-469`).

**The genuine cores** transform as

- `D_i → O_i D_i`;
- `L_i → Q_iᵀ L_i Q_(i+1)` (for `i ≤ d-2`; `O_i` on the mode leg);
- `R_i → P_iᵀ R_i P_(i+1)` (for `i ≥ 1`);
- `U_i → Q_iᵀ U_i P_(i+1)` (`W_i` on its `nU` leg).

**The coordinates** transform as `V_i → W_i V_i` (its `N_i` leg is physical, with no gauge) and `H_i → Q_iᵀ H_i P_(i+1)` (with `O_i` on its mode leg). The gauge
conditions `D_i V_iᵀ = 0` and `L_iᵀ H_i = 0` (`i ≤ d-2`) are preserved.

**The carriers** transform as

- `L(d-1) → Q_(d-1)ᵀ L(d-1)`: incoming leg only;
- `R0 → R0 P_1`: outgoing leg only.

This is exactly the law of the coordinate `H_(d-1)` (`→ Q_(d-1)ᵀ H_(d-1)`, its right bond a boundary) and of `H_0`
(`→ H_0 P_1`). Checked at `d = 4`: after `L(d-2) → L(d-2) Q`, `L(d-1) → Qᵀ L(d-1)`, `U(d-1) → Qᵀ U(d-1)`,
`H(d-1) → Qᵀ H(d-1)`, the tangent and the point are unchanged, the frame stays orthonormal, the new carrier is
`Qᵀ` times the old one, and the new carrier equals the new `Hc[d-1]`.

**What separates a frame core from a carrier.** A genuine frame core is a point of a Stiefel manifold. The gauge on its
outgoing (orthonormal-side) leg changes the basis but not the subspace it spans: only the subspace means anything. A
carrier spans nothing. Its outgoing leg is a boundary with no gauge, and its content is a definite vector, `x`'s
coordinates in the last (or first) slot. So:

- Under the gauge group the carriers move as **coordinates**, not as frame elements.
- Under `x → αx`, which leaves `T_x M` unchanged because the manifold is a cone, every genuine core is unchanged and
  the carriers scale (§1.1, measured). The stored "frame" is therefore a function of the point, not of the tangent
  space, and equality of frames is not equality of tangent spaces (§1.1: the guard refuses `frame(x)` against
  `frame(2x)`).
- `L(d-1)` and `R0` are the point's coordinates in two different gauge conventions: left-centered, which the library
  uses, and right-centered, which it uses for no tangent. The consistency condition `T(D, L) = T(D, R)` says that the
  two coordinate vectors represent one tensor.

This is the content of "technically gauge-incorrect", as far as the code shows it.

### 8.2 Where the gauge matters to correctness

| Role | Functions |
|---|---|
| **produce** gauged coordinates | `tv_orthogonal_gauge_projection` (`Π`, changes the vector; `tv_operations.py:89`); `tv_oblique_gauge_projection` (keeps the vector; 146); `tv_project_t3_onto_tangent_space`, `tv_project_dense_onto_tangent_space` (end in `Π`, 366-368, 446-449); `fv_base_point_tangent` (gauged by construction, `geometry.py:124-130`); `MANIFOLD.randn`; `LocalModel.gradient` and `hvp` (projected outputs) |
| **require** gauged coordinates (for the result to mean what its name says) | `MANIFOLD.inner` / `norm` (HS; safe mode checks, `manifold.py:1266-1295`); `ManifoldGeometryOps.inner` and every CG inner product (their operands are projected, so gauged); `SharedGeometry.retract` requires **tied** coordinates (`shared_geometry.py:304-311, 331-338`); the tied embedding recovers `Ddot` from tied coordinates (`tv_operations.py:244-253`) |
| **invariant** (depend only on the represented vector) | `tv_to_dense`, `tv_to_t3`, `tv_retract` ("retract is gauge-invariant", `manifold.py:1311`); `T3Tangent.probe` / `apply` / `entries` (the bare `J^(s)` of the represented tensor, `manifold.py:713-714`); `project_ambient` of a represented tensor; `tv_corewise_lift` (identity for "any coordinates, gauged or not", `tv_operations.py:506-509`) |
| **not invariant; coordinates by design** | `corewise_inner` / `corewise_norm`, `to_vector`, `T3Tangent.allclose` (§8.3), `corewise_equal`, `gauge_residual`; `LocalModel.jacobian` / `hvp` / `gn_quadratic` take `p ∈ X` and apply `Π` first (`optimizers.py:384-412`), so an ungauged `p` and its oblique projection give different results |

### 8.3 Gauge-dependent quantities a user might take as meaningful

| Quantity | Where | What depends on the gauge or the frame |
|---|---|---|
| the default Newton reference `‖g(0)‖` | `fv_zero_point_frame` `fv_operations.py:644-648`; `_zero_reference_gnorm` 863-877 | "at `X = 0` every orthonormal completion is a valid frame, and the Riemannian gradient's norm there depends on which one is chosen": a seeded Haar convention fixes it. Another seed moves it "by an O(1) factor" (674-675). |
| `T3Tangent.allclose` | `manifold.py:565-585` | compares coordinates (`(self - other).corewise_norm()`). Round 1 verified: `allclose(u, project_oblique(u))` is `False` for one tensor. |
| `MANIFOLD.inner` / `norm` | `manifold.py:1253-1295` | the HS value is invariant, but the code computes the coordinate dot and checks the gauge instead. The check needs the operand-scale machinery: `_gauge_scale` (625-634), `gauge_residual` (636-679), `_operand_gauge_scale` / `_record_*` (1509-1548), `tv_gauge_residual(scale=)` (`tv_operations.py:768-835`), `_check_gauge_scale_shape` (838-852). |
| the same-tangent-space guard | `manifold.py:401-426`; `fitting.py:686-714` | compares frames core by core: gauge-equivalent frames of one tangent space are "different", and so are frames at `x` and `αx` (the carriers, §8.1) |
| `T3FrameWeights` | `frame_variations_format.py:1602-1619` | meaningful "only in the singular basis", the T3-SVD gauge; the default frame is "rotated by an arbitrary orthogonal matrix" |
| the hint-free padded start | `frame_variations_format.py:324-328, 1807-1810` | "a function of `x_old`'s frame AS REPRESENTED, slot signs included"; the aligned output is not, up to `tol` |
| `adam` on a manifold geometry | `optimizers.py:1309-1311, 822-829` | moments over coordinates of successive frames |

---

## 9. Constraints a redesign must respect

| Constraint | The code site that imposes it |
|---|---|
| **The engine's inputs.** A ragged frame is four stores, a uniform frame six elements, a point two or four; the form is read by layout and count. Each manifold row reads named stores; the point rows read `L` as the point's cores; apply's `z` needs the point through `mu` at bond `d`; `Kp` needs raw directions at `(D, L)`. | `sampling_variables.py:1839-1890` (`frame_form`), the graph at 43-102 and 162-191; the `'lo'`/`'hi'` mask table 1530-1580 |
| **jit compile keys.** Geometries are value-hashed frozen dataclasses riding as aux; `LocalModel` flattens with `frame`, `centers`, `held` as leaves and `geom`, `oracle`, `regularizer` as aux. `T3Tangent` has the frame as a leaf, so a new frame does not recompile. `UT3FrameMasks` and `UT3VariationsMasks` are value-hashed static aux. Engine bodies are memoized on `(step_name, lens, order, form[, keep_W])`, and `lens` includes `K`. | `geometry.py:13-21`; `optimizers.py:2536-2557`; `manifold.py:1554-1570`; `uniform_frame_variations_format.py:49-71, 547-565`; `sampling_variables.py:294-296` |
| **Uniform masks.** Masks are host numpy, static. The frame masks are `d + 1` long on left and right; the variation masks are shifted. Ranks vary along `C` and are constant along `K`. A uniform manifold start must be minimal. | `ufv_masking.py:27-37`; `check_ufv_pair` 1083-1098; `geometry.py:811-829`; CLAUDE.md "Ragged and uniform" |
| **Sharing.** The companion is built from the frame's centers; the tied embedding puts a center where `U_i` was; the tied lift; the grouped `t3svd` in the retraction; `groups` is a geometry field. | `sharing.py:485-553, 728`; `tv_operations.py:244-253, 887-893` |
| **Rank continuation at degenerate points.** Padded frames keep the old frame bitwise in the leading slots; the carriers carry old content only; the centers are zero-padded; the start frame and start centers go into iteration 0; the zero-point frame; the pad-safe SVD of the uniform sweep; lift factors that clip at rank-deficient points. | `padded_frames.py:286-326, 262-283, 695-704`; `optimizers.py:2295-2337`; `fv_operations.py:627-769, 914-922`; `fv_conversions.py:176-263` |
| **The exact Hessian.** The lift maps coordinates to raw variations of the point `(D, L)`; its factors come from the center factors (the `L`-against-`R` zipper); `z_sweep` and `K_{grad f}` are at the point; the retraction is second order on a minimal, numerically full-rank frame. | `tv_operations.py:482-570`; `fv_operations.py:775-967`; `geometry.py:219-236, 537-542`; `manifold.py:1305-1308` |
| **The `W + K + C` order.** `contract` strings write `P W K C`; engine variables are laid out `P + W + [K] + C`; the frame-inner convention is what lets a `C` frame broadcast over the outer stacks. | `sampling_variables.py:298-306`; `docs/batching_and_stacking.md` §3 |
| **The retraction's target ranks are read off the frame** (`down` and `left`, the latter including `rL_d`). | `tv_operations.py:888-893`; `utv_operations.py:361-377` |
| **Reverse is exact without recomputation**, because both `L` and `R` stores are held, carriers included. | `fv_operations.py:163-188` |
| **A regularized fit needs an unstacked point.** | `regularization.py:26-48` |
| **The protocol's frame returns `(frame, centers)`**, and `local_model(frame=, centers=)` is the padded start's entry. | `optimizers.py:87-93, 526-576` |

---

## 10. Not determined

- I did not open every uniform twin line by line. The uniform rows of the §1.3 table come from the grep and from the
  lines quoted; the ragged rows from reading.
- The site count of §1.3 (about 110) counts functions as I classified them. Another reader could merge or split a few.
- Whether `T3Frame.validate` should require `rL_d == rR_d`. `tv_to_t3(include_shift=True)` adds `L(d-1)` (right bond
  `rL_d`) to `H(d-1)` (right bond `rR_d`) at `tv_operations.py:329`, and `validate` (534-548) does not compare them.
  Every library-built frame has them equal; I did not construct a counterexample.
- The cost of the engine's manifold path on a frontend corewise `(B, G, G, G)` frame against the corewise path was not
  measured.
