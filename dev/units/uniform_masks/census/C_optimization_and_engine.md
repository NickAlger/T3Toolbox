# Census C: masks in the sampling engine and the optimization layer

Read at branch `graded-messages` (HEAD a101b5064). Nothing in the repository was modified. Paths are relative to
`t3toolbox/`. Abbreviations: `geom.py` = `backend/optimization/geometry.py`, `bfit.py` =
`backend/optimization/fitting.py`, `bopt.py` = `backend/optimization/optimizers.py`, `sv.py` =
`backend/sampling/sampling_variables.py`, `uaf.py` = `backend/algebra/uniform_augmented_frames.py`.

Measured (not only read): two tiny CPU runs (d = 3, N = 6, jax 0.10) that count compiles, one that shows the refusal
of a non-minimal start, one that shows padded widths. No test suite.

## 0. Findings that matter most

| # | Finding | Evidence |
|---|---|---|
| a | The engine uses mask values almost only to multiply arrays. The steps see no mask. | `sv.py:2340-2342`, `sampling_steps.py:11` |
| b | Outside the engine, several compiled members compute **array shapes from mask values**: retraction, zero reference frame, augmented frame. | section 5, table 5a |
| c | All 13 mask-dependent programs of a Gauss-Newton level recompile on a rank change at the same padded sizes (measured). | section 2 |
| d | `uniform_minimal` **shrinks the padded widths** when it truncates (measured (3,6,8),(3,7,6,7) -> (3,2,8),(3,2,2,2)), although its docstring says "The padded widths are kept" (`bfit.py:1858`). Every manifold optimizer passes a uniform `x0` through it. | `backend/algebra/ut3_svd.py:163-169`; `bfit.py:1881` |
| e | The uniform `augmented_start` compacts to widths computed from the **target ranks**, not from the padding of `x_old`. | `bfit.py:1993`; `ufv_frame_widths` returns `(min(r_n,N), min(r_n,N,r*r), r, r)`, `backend/algebra/ufv_masking.py:94` |
| f | Its compiled loop also carries the ranks themselves as static nested tuples, independent of masks. | `uaf.py:1307-1312` |

(d) and (e) concern padded sizes, not masks: removing masks from the key would not by itself keep shapes fixed
through `newton_cg` from a non-minimal start, or through `augmented_start`.

## 1. Holders of masks

| Class / object | Field holding masks | Role in jit | Evidence |
|---|---|---|---|
| `UniformManifoldGeometryOps` | `masks` (tucker, tt edge), `coordinate_masks` (down, up, left, right) | value-hashed field of a frozen dataclass (`ValueHashedFields`: shape, dtype, bytes); passed as a jit static or as LocalModel aux | `geom.py:1220-1248`; `backend/base/common.py:702-779`; copies via `readonly_mask_copies`, `common.py:593` |
| `UniformCorewiseGeometryOps` | `masks`; `coordinate_masks` is a property derived from it | same | `geom.py:1985-2000`, `2041-2052` |
| `ManifoldGeometryOps`, `CorewiseGeometryOps` | none (`groups` only) | - | `geom.py:308-323` |
| backend `LocalModel` (dataclass) | no mask field of its own; masks sit inside `frame` (6-tuple), `geom`, and possibly `curvature` | registered pytree: `partition_static` of (batch, frame, centers, held, f, geom_aux, curvature, misfit_scale); **bool numpy arrays and python ints/bools go to aux** (value-hashed `StaticSkeleton`), with `(geom, regularizer, plan)` also aux | `bfit.py:698-766`, `1734-1749`; `common.py:783-847` |
| `CurvatureState` | masks only if inside `geometry_data` | `partition_static` | `bfit.py:1742-1746` |
| `ManifoldCurvatureData` (uniform) | `point`, `z` are UT3 `.data` (shape + masks) | `partition_static`: masks in aux | `geom.py:2486-2492` |
| `_RawData` (carrier of every compiled geometry member's args and result) | any masks in the data | `partition_static`: masks in aux | `geom.py:2443-2480` |
| `SharedFrameData` | no mask field; aux is `(groups, row_splits, layout)` | pytree | `backend/algebra/sharing.py:1216-1220` |
| `LiftFactors`, `HeldVariables`, `BoundaryMessage` | none | pytrees, all leaves | `fv_operations.py:1117`, `sv.py:1270`, `1341` |
| `_CallInParts` (the engine's program key) | `tail = (shape, readonly mask copies)` | value-hashed, argument of `lru_cache` | `sv.py:2060-2073`, `3483` |
| `Plan` | none | value-hashed, static | `bfit.py:448-494` |
| batches (`ProbeBatch`, `ApplyBatch`, `EntriesBatch`) | **none** ("It holds no masks") | pytree: `order` aux, arrays leaves | `bfit.py:232-295`, `402-411` |
| regularizers | none | frozen dataclass of floats | `backend/optimization/regularization.py:40-128` |
| weights | not used by the fitting layer (block and full weights are batch arrays, no masks) | - | `bfit.py:232-386` |
| alignment loop `skeleton` | old frame masks, hint masks | static jit argument | `uaf.py:1310-1312`; `bfit.py:1992`, `1995` |
| `_utv_align_kernel` `host` | new masks and index selections | static skeleton (not separately jitted) | `uaf.py:955-960` |
| frontend `LocalModel` | holds the backend model; geometry is aux | pytree | `fitting.py:1575-1585` |
| closed over | none found in module-level compiled bodies; `_augmented_misfit_gradient` closes over `(sharing, plan)` only | `lru_cache` | `bfit.py:1887-1905` |

Every `UniformManifoldGeometryOps` is rebuilt per optimizer call from host masks: `from_point` (`geom.py:1253-1287`)
orthogonalizes host zeros of the point's shapes only to read the frame masks; `from_frame` (`geom.py:1289-1330`).

## 2. Compiled programs

### 2a. Wrappers and caches

| Wrapper | Cache | Evidence |
|---|---|---|
| `bopt._jitted(fn, static_argnums)` = `jax.jit` | `lru_cache` on the module-level function; then jax's own cache | `bopt.py:150-162` |
| `augmented_frames._jitted` (same thing, second copy) | same | `backend/algebra/augmented_frames.py:961-968` |
| `geom._member` -> `_member_program(geom, member, options, data)`, statics (0,1,2) | one jax cache for all members | `geom.py:2452-2474` |
| engine `_program_in_sequence(call)` = `jax.jit(program, inline=True)` | `lru_cache(maxsize=512)` keyed on `_CallInParts` | `sv.py:2208-2230` |
| engine `_program_on_devices(call, mesh, split)` | unbounded `lru_cache` | `sv.py:2299-2312` |
| engine `_at_all_sites` = `jit(vmap(body))` (only with `sites_at_once`) | `lru_cache` on the body; key has no masks | `sv.py:1959-1963` |
| persistent on-disk cache | the library does not enable it (no `compilation_cache` setting found in `t3toolbox/`); only the tests do | `tests/conftest.py:57-60` |

### 2b. The 14 programs of a Gauss-Newton rank level (uniform, `use_jit=True`, `Plan(compiled=True)`, unshared, trust region)

Names confirmed by tracing a run. A first run also showed one `jit(stage)` (a jax-internal small op, not counted).

| # | Program | Computes | Traced | Static / key | Call site |
|---|---|---|---|---|---|
| 1 | member `base_point` | frame + centers (orthogonalization) | supercores | geom (masks), name | `bfit.py:1099` |
| 2 | engine `('f', xi, mu, nu, eta, r)` | build query | frame supercores, centers, sample, y, weights | kind, want, order, plan settings, **shape + frame masks** | `bfit.py:1111` |
| 3 | member `precompute` (returns None when unshared, still compiled) | shared companion | frame, centers | geom, frame masks via `_RawData` | `bfit.py:1113` |
| 4 | `_model_gradient` | `J^T M r` (engine inlined) | LocalModel leaves | LocalModel aux: geom, reg, plan, skeleton (masks) | `bopt.py:1650` region (`_one_program`) |
| 5 | member `riesz` | gauge projection | frame, covector | geom, frame masks | `newton_cg` |
| 6 | member `inner` | coordinate dot | frame, a, b | geom, frame masks | `newton_cg` |
| 7 | `_point_objective_parts`, statics (0,3,4) | f, rho at x0 and at each trial | batch, x supercores | geom, regularizer, plan | `bfit.py:1687` |
| 8 | member `zero_base_point` | frame at zero tensor | frame | geom, frame masks | `bopt.py:354` |
| 9 | engine `('g',)` | gradient at zero (reference) | as 2 | as 2 | `bopt.py:315` |
| 10 | `corewise_scale` | negate / scale a pair | pair, scalar | **no masks** (shapes only) | `newton_cg` |
| 11 | `_cg_core`, statics (4,) | whole Steihaug CG (`lax.while_loop`) | LocalModel leaves, rhs, tol, maxiter, radius | LocalModel aux, use_jit | `bopt.py:757-758` |
| 12 | `gn_quadratic` | `|J p|^2` | LocalModel, p | LocalModel aux | `newton_cg` |
| 13 | member `retract` | truncated uniform T3-SVD retraction | frame, centers, p, aux | geom, frame masks | `newton_cg` |
| 14 | member `point_norm_sq` | orthogonalize + norm | x supercores | geom | `newton_cg` |

**Measured.** Level at ranks 2: these 14. Same call again: 0 compiles. Ranks 3 at the **same** padded sizes
`(3,4,6)`, `(3,4,4,4)`: all recompile except `corewise_scale` (13).

Additional programs:

| When | Programs | Evidence |
|---|---|---|
| `hessian='exact'` | engine `('f','g',...)`; member `curvature_precompute` (option `curvature_damping` static); `curvature_quadratic`; engine `('f','y_norm_sq')` with held (the objective floor, on a rejected trial); `_model_gradient`, `gn_quadratic`, `_cg_core` again (new LocalModel structure); plus small eager ops (`add`, `sqrt`, `multiply`, `abs`) | measured; `bfit.py:1117-1122`; `geom.py:1781-1839` |
| line search | same members; more trials, no new program | `newton_cg` loop |
| `mc_sgd` / `adam` with `use_jit` | one step program `_mc_sgd_step` / `_adam_step`, statics (0,1,2) = geom, regularizer, plan (builds the model, gradient, retraction inside); full-batch checks call `point_objective` uncompiled at this level (one engine program) | `bopt.py:514`, `579`, `186-268` |
| `augmented_start(use_jit=True)`, uniform | one program `_ufv_aligned_loop_kernel`, statics (2,3,4,5): skeleton (old masks, shape), `project` (identity, one per (sharing, plan)), `schedule` (working ranks, target ranks, sharing, seed, n_over, max_passes, alternate, level widths) | `uaf.py:1163-1208`, `1307-1312` |
| ragged `augmented_start(use_jit=True)` | `tv_align_augmented_frame` jitted per pass | `augmented_frames.py:1076` |
| `plan_within`, `measured_plan` | `jax.jit(fn).lower().compile()` for memory; `jax.jit(LocalModel.hvp)` for timing | `bfit.py:1186`, `1434` |
| `use_jit=True, Plan(compiled=False)` | only `_cg_core` (and the step programs of mc_sgd/adam) | `bopt.py:1602`, `165-169` |

`use_jit=False`: members and CG are eager; the engine still compiles a program for a call on jax arrays
(`compiled=True`, `sv.py:3451-3452`), keyed on the masks.

## 3. Rank continuation

There is no library driver. The loop is the user's (`docs/rank_continuation.md`, "How to use it").

| Step | Function | Evidence |
|---|---|---|
| choose ranks | `TuckerTensorTrain.continuation_ranks` (ragged only; no uniform method found) | `tucker_tensor_train.py:5350` |
| zero-padded warm start | `TuckerTensorTrain.resize` (ragged; no uniform `resize` found, so uniform goes `to_t3` / `resize` / `from_t3(n=, r=)`) | `tucker_tensor_train.py:1276`; `uniform_tucker_tensor_train.py:625` |
| aligned augmented start | `fitting.augmented_start` -> `bfit.augmented_start` -> `ufv_aligned_augmented_frame` + `ufv_augmented_centers` | `fitting.py:1482-1574`; `bfit.py:1908-2000`; `uaf.py:1218-1316` |
| fit | `optimizers.newton_cg(..., start_base_point=)` | `optimizers.py:836-873` |

Rebuilt at each level: batch packing is kept (N does not change); the geometry, the LocalModel, the zero reference,
all the programs.

Host reads of ranks / mask values between compiled calls:

| Where | Reads | For |
|---|---|---|
| `fitting.py:1561-1565` | `x_old.tucker_ranks`, `tt_ranks` | zero-tensor test, safety check, `manifold_ranks` |
| `fitting.py:1224-1231`, `bfit.py:1601-1607` | end TT ranks | boundary-legs refusal |
| `fitting.py:1191-1222` -> `bfit.py:1874-1884` | mask sums | `uniform_minimal` |
| `bfit.py:1981-1985` | mask sums | zero-tensor test (`augmented_start`) |
| `bfit.py:1992-1993` | frame masks, target ranks | coordinate masks, level widths |
| `uaf.py:1280-1306` | mask sums, target ranks | store checks, early exits (`max_passes == 0`, nothing to complete), working ranks, static schedule |
| `geom.py:1281-1287`, `2003-2025` | point masks | building the geometry |
| `geom.py:1740-1778` (`require_frame_structure`) | mask equality, prefix form | checking a given start frame |
| frontend `LocalModel` guards | mask equality | "trial tangent at this frame" (`fitting.py:554-582`) |

No use of ranks or masks was found in the stopping tests or in `optimizer_display.py`: the loop reads only
`cg_i`, `cg_rs`, `cg_ok`, `cg_hit`, `gnorm`, `slope`, `pHp`, norms, objective floats (`newton_cg`, `bopt.py:1650-1830`).

## 4. The engine and masks (`sv.py`)

Frontend wrappers `ut3_sampling.py` and `utv_sampling.py` pass `.data` to the engine. `utv_sampling.py:201-260` also
derives coordinate masks over a new tangent stack `K` and re-masks transpose outputs (host). `packing.py` uses no
masks. `sampling_steps.py` sees no mask (`:11`).

| Place | Use of masks | Kind |
|---|---|---|
| `3395-3396` | `require_concrete_masks` on `frame[-1]` | refusal of tracers |
| `2371-2389` `_families` | concatenation and `np.pad` to form the `G` family; `N` from the static shape | host array ops, shapes from padded widths only |
| `3402`, `3408-3412` | families stored in `_Setting.masks` | - |
| `2392-2415` `_masked`; `2418-2439` `_mask_variable` | host AND, then `xnp.where` | multiply |
| `3522-3529` | inputs and held variables masked on entry | multiply |
| `3562-3567` | outputs masked on exit | multiply |
| `2005-2008`, `2020-2022` | sweep start and one-step rows times the end-bond mask | multiply |
| `2000`, `3453-3483` | copies of masks into `_CallInParts.tail` | **program key** |
| `1660-1677` `_leg_sizes` | `int(mask.sum(-1).max())`: real size of each boundary leg | **value -> integer**: sets an open leg's axis length, checks a given vector's length |
| `1710-1718` `_boundary_vector` | `'ones'`: the mask itself; open or array: `ut3_end_slots` | `ut3_end_slots` output shape `(k, r)` with k from mask values (`backend/algebra/ut3_masking.py:120-128`), raises if k differs over C |
| `1755-1757` `_part_leg`, `1866-1873` `_real_slots` | end slots for incoming / outgoing messages | shape from mask value |
| `3419-3425` | host checks of boundary vector lengths | check |

Masks do **not** enter the declared graph, the rules, the computed names, the chunking, `first_pairs`, or
`over_orders`: `computed_names` and `_closure_facts` take no masks; `bfit.py:1155-1162` (`recomputed_names`) passes
masks to `_read_setting` but reads padded shapes only. With ends closed by `'ones'` (what every fit does:
`fit_variables` passes no boundary argument, `bfit.py:618-621`), the only mask-value integer is `_leg_sizes`'
`.max()`, which nothing then uses as a shape.

`frame_padded_width(frame)` = `np.shape(frame[0])[-1]`, the padded mode width N; a shape, not a mask value
(`sv.py:2633-2663`).

## 5. Mask values inside compiled code

### 5a. Decides an array shape, a loop, a branch, or a Python integer (would not work on a tracer)

| File:line | Inside which program | What it decides |
|---|---|---|
| `backend/algebra/utv_operations.py:517-532` | `retract`, `_mc_sgd_step`, `_adam_step` | frame ranks = mask sums (HOST int): truncation targets of the retraction |
| `backend/algebra/ut3_svd.py:122`, `ut3_masking.py:192-199` | retraction | `_real_slots_first`: Python branch `if not any(...)`, `np.argsort` of masks |
| `ut3_svd.py:140-144` | retraction | `_cap_ranks` (np.minimum), `ut3_make_masks` (`require_pads_cover` with `int(np.max)`, `ut3_masking.py:58`) |
| `ut3_svd.py:149-169` | retraction | **`n2, r2 = int(np.max(raw ranks))`; output slices `[..., :n2, :]`: intermediate shapes depend on ranks**; then `utv_operations.py:530-535` re-pads to the frame widths |
| `ut3_svd.py:692-765` | retraction (`ut3svd_supercores`) | host rank recurrences for pad-safe masks (values only, `np.minimum`, `prefix_mask`) |
| `ufv_operations.py:869-874` -> `ufv_conversions.py:234-245` | `zero_base_point` | **converts the frame to ragged (`np.argwhere` on masks: array shapes from ranks)**, builds the ragged zero frame, repacks |
| `ufv_conversions.py:142-148` | `base_point` | `compute_orthogonal_representation_ranks(mask sums)`, then `ufv_make_frame_masks` (`int(np.max)` check), `np.array(lm)` assignment of end rows: output masks are computed on the host and leave as static aux |
| `fv_conversions.py:226-289` | `base_point` | same ranks as `prefix_mask` inputs to pad-safe SVDs (values only) |
| `uaf.py:240-312` (`ufv_augmented_frame`) | alignment loop | **`Ka, Kb = int(max(k.max()))` (:261): padded width of the completion from rank increments**; per-element Python loops over `kD` (:282-287) that slice seeds; `np.array_equal` of masks within sharing groups (:276-279) |
| `uaf.py:1013-1024` (`ufv_compact_frame`) | alignment loop | `np.argsort` of masks, gather; raise if a count exceeds the level width |
| `uaf.py:1192` | alignment loop | working and target ranks restored from static nested tuples |
| `backend/base/common.py:850-873` callers: `ut3_svd.py:695`, `sv.py:2383`, `3396`, `linalg.py:1082` | all | explicit refusal of traced masks |

Not found: a mask-derived loop bound of a `lax` loop, or a mask value in the CG loop's own control flow
(`_cg_cond`, `_cg_body` use residual, iteration count, `ok`, `boundary`: `bopt.py:608-681`).

### 5b. Host array arithmetic on masks, values only (masking constants)

| File:line | Program |
|---|---|
| engine entry/exit masking, section 4 | build query, gradient, CG, quadratics, objective, step programs |
| `ufv_masking.py:175-189` (`ufv_apply_frame_masks`) | curvature, companion |
| `geom.py:1577`, `1610`, `2222`, `2251` (`ufv_coordinate_masks`, `_coordinate_masks_for` at `1099-1125`) | `inner`, `pair`; hence CG |
| `geom.py:1948-1982` | corewise retraction |
| `ufv_operations.py:990-1024` (`ufv_lift_factors`): clip thresholds from mask sums (`:885-896`), used as float constants; `boundary` from `right_mask` | `curvature_precompute` |
| `ufv_operations.py:1031-1053` (`_real_group_levels`, host mask sums) | shared curvature |
| `utv_operations.py:309-367` (`utv_to_ut3`: concatenated doubled masks; shared: padded widths from padded sizes) | retraction |
| `ut3_linalg.py:390-406`, `ut3_masking.py:120` | tangential curvature: end-leg maps; raises on unequal real lengths |

So the CG program uses mask values only as multipliers and constants (Gauss-Newton). The exact Hessian adds
`lift` / `lift_transpose` (factors already masked at build) and `tangential_curvature` (end slots).

## 6. Refusals and host checks before starting

| Check | Where | Message / reason |
|---|---|---|
| non-minimal ranks, uniform geometry | `UniformManifoldGeometryOps.from_point`, via `Spec(limitations='squashed, minimal ranks, prefix masks')` checked by `match_types`: `geom.py:1253-1280`; `backend/base/type_patterns.py:1014-1018`, `1175-1201` | measured: "x0_data must have minimal ranks, a limitation of this implementation: r[1] = 5 is more than r[0]*n[0] allows. Close wide boundary legs ..., and then reduce to minimal ranks with ...uniform_minimal(x0_data, sharing) ... A local model at a point of other ranks builds its geometry with from_frame." Reason given: the retraction would truncate to the realizable rank, which no longer matches the fixed masks held (`geom.py:1231-1233`, `1274-1277`) |
| the frontend does not refuse: it reduces | `fitting.py:1277-1278`, `_minimal` `1191-1222` | silent reduction (same tensor) |
| non-prefix masks | same Spec | retraction puts real slots first |
| boundary legs wider than 1 | `fitting.py:1224-1231`, `geom.py:251-259`, `bfit.py:1601-1607` | "The optimizers and the local model work at boundary size 1: close the T3 first ..." (`geom.py:247-248`) |
| given start frame | `geom.py:1740-1778` | "start frame: its ... masks differ from the geometry's coordinate masks", non-prefix far bond, widths disagree |
| traced mask | `common.py:868-873` | "uniform masks must be concrete host (numpy) arrays, but a traced mask was seen ..." |
| unequal masks in a sharing group | `sharing.py:954-964` | "Tucker rank masks must be equal within a sharing group (tied factors have one shared rank)" |
| target stores below old, or above level width | `uaf.py:1290-1295`, `256-258` | - |
| `augmented_start` stack | `bfit.py:1977-1980` | - |

## 7. Keys other than masks

| Program family | Would remain in the key if masks left |
|---|---|
| engine (`_CallInParts`, `sv.py:2060-2073`, `3474-3483`) | kind, want, order, sum_over_samples, first_pairs, over_orders, sites_at_once, boundary words (`'ones'`/`'open'`), chunk_ndim (mesh only); W_seq; which arguments are arrays and their W axes; how outputs combine; **shape** (real mode sizes, `tail`); held names; then by jax: array shapes (d, C, K, W, N, n, r, rL, rR, nD, nU), dtypes, None pattern. With a mesh: the mesh and split axes. |
| geometry members | geometry class, `shape`, `groups`; member name; options (`curvature_damping` value); data tree structure and static ints; array shapes/dtypes |
| LocalModel programs (CG, quadratics, gradient) | geom, regularizer (class + float fields), plan (all seven fields, `bfit.py:480-486`); tree structure (held names, exact vs Gauss-Newton, companion present, `misfit_scale` None or not); batch type and `order`; shape ints in the frame |
| `_point_objective_parts` | geom, regularizer, plan; batch type and order; shapes |
| step programs | geom, regularizer, plan; batch type, order, drawn batch size; shapes |
| alignment loop | shape, sharing, seed, n_over, max_passes, alternate, level widths, **working and target ranks** (static in their own right), project identity (sharing, plan), batch structure |

Note on `shape`: real mode sizes are static everywhere (the `N` mask is built from them, `sv.py:2389`).
The regularizer is static, so a new regularization strength recompiles.

## 8. Sharing

| Fact | Evidence |
|---|---|
| `shared(...)` becomes the `groups` field (canonical partition) of the same geometry classes; value-hashed with the rest | `geom.py:104`, `323`, `1248`, `2000`; `fitting.py:1073-1075` |
| sharing enters the program key only through `groups` (geometry), `SharedFrameData` aux `(groups, row_splits, layout)`, and `sharing` as a static in the alignment | `sharing.py:1216-1220`; `uaf.py:1308` |
| `row_splits` derive from padded sizes on the uniform layout or from ranks: not checked | - |
| mask equality across tied factors is compared on the host, **inside** compiled programs: `precompute` (`sharing.py:1098`), `ut3svd` in the retraction (`ut3_svd.py:121-122`), `utv_to_ut3` (`utv_operations.py:337`), augmented frame (`uaf.py:276-279`) | as listed |
| minimality with sharing is a different integer test, host only | `bfit.py:1755-1769` |
| zero reference frame draws one Haar factor per group, host shapes from ranks | `ufv_operations.py:869-874` |

## 9. Other things that depend on masks being host-concrete

| Item | Evidence |
|---|---|
| `partition_static` / `_is_static_leaf` classifies **any numpy bool array** as static and any jax bool array as traced. So the backend's split is by array type: passing masks as jax arrays would change it silently, and a numpy boolean data array would be made static. | `common.py:790-799` |
| `ufv_augmented_centers` hint and `old_masks` ride in that static skeleton | `bfit.py:1992-1996` |
| `UniformCorewise`/`Manifold` geometry hashing calls `tobytes()` on masks and raises for a non-numpy array | `common.py:727-732` |
| `readonly_mask_copies` uses `np.array` (a tracer would fail) | `common.py:593-603` |
| The geometry holds `masks` and `coordinate_masks`, the frame carries its own frame masks, and some members read one and some the other (`inner`, `pair`, `lift*` read the frame's; `base_point` reads the geometry's) | `geom.py:1577`, `1341`, docstring `58-62` |
| `rcond` of the uniform lift depends on real dimensions from masks | `ufv_operations.py:1006-1022` |
| Numbers of rank-dependent random seeds (`_seed_rows`) and `np.ndindex` loops | `uaf.py:280-290` |
| The newton_cg trial objective goes through `geom.point_data` = `(x, shape, masks)`, so the masks reach the engine key from the geometry | `geom.py:1661-1684`, `bfit.py` `_point_objective_parts` |
| Prior notes on this exact idea (not a plan): `dev/archive/performance_2026-12-25/IDEA_traced_masks_for_part2.md`, `jit_recompile_scout.md`, `carried_over.md` section 4e. `linalg.pad_safe_svd` already accepts traced masks (one compile for all patterns). | scout section 3 |

## Not checked

- GPU behaviour; jax 0.4.30.
- Which shapes `SharedFrameData.row_splits` takes on the uniform layout.
- Line-by-line read of `uniform_augmented_frames.py` beyond the start, the loop, compaction.
- `ufv_orthogonal_gauge_projection` (the `riesz` member) body; `ufv_point_coordinates`.
