# Lane J: optimization and fitting

Surveyor's report, 2026-12-08, branch `graded-messages`. Read-only; no tests run. Paths are relative to
`/home/nick/repos/T3Toolbox/t3toolbox/` unless they start with `tests/`, `docs/`, `examples/`, `dev/`.
Downstream evidence comes from two of the maintainer's other repos: `nicks_research_experiments`, last
commit 2026-11-14, and `T3Polynomial`, last commit 2026-11-14. I grepped them only; I did not run them.

The mathematics this area should match: minimize `f(x) = ½‖ω⊙(S(x) − y)‖² + ρ(x)` over T3s of fixed rank.
A step builds a frame at `x`, forms the local model in tangent coordinates (`f`, `g = Π𝒥ᵀω²r`, `Hp`),
solves for a step (Cauchy step, Adam update, or CG on `Hp = −g`), and retracts. That is five things: a
point, a frame, tangent coordinates, the objective's local model, and a retraction.

---

## 1. Map

| Module | Lines (code) | What it holds, in terms of the mathematics |
|---|---|---|
| `backend/optimization/optimizers.py` | 2,568 (824) | The `Geometry` and `Oracle` protocols. The backend `LocalModel` (`f`, `g`, `Hp`, `pᵀHp`, the exact-Hessian curvature term, retract). `point_objective`. The four algorithms: `gradient_descent`, `mc_sgd`, `adam`, `newton_cg`. Steihaug-Toint CG. Then a large amount of policy and instrumentation: the reference gradient norm (`g0_reference`: zero, warm start, cone), the padded start, the timing clock, the GN→exact switch, the history records. |
| `backend/optimization/geometry.py` | 1,278 (369) | Four frozen classes: `ManifoldGeometryOps`, `CorewiseGeometryOps` and their uniform twins. Each has about 20 members. A few functions the classes bind: `fv_base_point_tangent`, `ufv_base_point_tangent`, `t3_left_orthogonal_norm_sq`, `t3_alias_tied_tucker_factors`. The exact Hessian's per-frame data `ManifoldCurvatureData`. The padded start's members. |
| `backend/optimization/fitting.py` | 730 (224) | `LeastSquaresBatch` (the data: kind, jet shape, sample, `y`, two weights, minibatch scale), with `check`, `take` and `data_metric`. `LeastSquaresOracle.query`: the one entry to the sampling engine. It also computes the data's own sums (`y_block_sumsq`, `f_resolution`). |
| `backend/optimization/uniform_fitting.py` | 173 (54) | `pack_batch`, which packs a ragged batch once. `uniform_minimal`, which reduces a uniform start to minimal ranks. |
| `backend/optimization/regularization.py` | 98 (16) | `Regularizer` (four methods) and `IdentityRegularizer` (`½λ‖x‖²` in the geometry's metric). |
| `backend/optimization/optimizer_display.py` | 687 (280) | `newton_cg`'s `verbose` display. Per row it prints a header line, a per-block relative-error table (train and validation), a `time` line, and a closing timing table. |
| `fitting.py` (frontend) | 1,228 (335) | A frontend `LeastSquaresBatch` that mirrors the backend one and adds `PackedVectors` widths. The frontend `LocalModel` (tangents in and out, a same-frame guard). `local_model`. The geometry mapping (`backend_geometry`), `prepare_batch`, `check_given_frame`. Re-exports of data-preparation helpers, plus two wrappers of its own (`probe_`/`apply_rescale_coordinates`). |
| `optimizers.py` (frontend) | 754 (133) | Adapters for the four optimizers. Each does: layer check, batch check, `x0` reduced to minimal ranks, backend geometry, call the backend, re-wrap the result. `newton_cg` also wires up the display and converts `padded_from` / `start_frame`. |

**How they call each other.** Frontend `optimizers.*` → `fitting.prepare_batch` / `fitting.backend_geometry`
→ backend `optimizers.*` → `local_model` → `geom.frame`, then `oracle.query` → engine
(`backend/sampling/sampling_variables.py:2023`). The model's methods → `oracle.query(..., held=)` and
`geom.project` / `geom.retract` → algebra functions (`tv_operations`, `utv_operations`, `sharing`,
`t3_linalg`). The display calls `oracle.query` itself for the block sums. The frontend geometries
(`manifold.py:1133`, `:1370`; `uniform_manifold.py:935`, `:1141`; `shared_geometry.py:75`) are a separate
hierarchy. In the fit path they serve only as a tag, mapped by identity to a backend `*GeometryOps`
(`fitting.py:738-753`, `:1017-1034`).

### 1a. The objects and protocols, against the mathematics

| Object | The mathematical thing | Fields | Methods (members) | Built by | Layer over |
|---|---|---|---|---|---|
| `Geometry` (Protocol, `backend/optimization/optimizers.py:74`) | "where you optimize": a chart (frame, `Π`, retraction, metric) | — | 10 required (`frame base_point stack_shape precompute project retract inner point_norm_sq point_tangent point_data`), 4 optional continuation members (`zero_point_frame with_frame require_frame_structure aligned_padded_frame`), 4 exact-Hessian members (`curvature_precompute lift lift_transpose tangential_curvature`): **18 members** | documentation only | — |
| `ManifoldGeometryOps` (`geometry.py:289`) | fixed-rank manifold M (or the tied submanifold when `groups≠()`) | `groups` | 19 members | `fitting.ragged_backend_geometry`; users | forwards to `tv_operations`, `fv_conversions`, `sharing` |
| `CorewiseGeometryOps` (`:545`) | Euclidean core space P (tied: per-group mean) | `groups` | 16 (6 of them constants: `None`, `()` or identity) | as above | `corewise`, `sharing` |
| `UniformManifoldGeometryOps` (`:778`) | M at one fixed rank, padded | `shape, masks, var_masks, groups` | 23 (`from_point`, `from_frame`, `n_stack`, `_variations`, ...) | `from_point` / `from_frame` (`fitting.py:1030-1033`) | `utv_operations`, `ufv_*` |
| `UniformCorewiseGeometryOps` (`:1131`) | P at one fixed rank, padded | `shape, masks, groups` | 20 | `from_point` | `utv_operations` |
| `ManifoldCurvatureData` (`geometry.py:179`) | per-frame data of the Weingarten term: lift factors, `grad f` as a T3 `z`, its sweep | `lift_factors, z, z_sweep, sigma_min` | `eps` | `curvature_precompute` | — |
| `Oracle` (Protocol, `optimizers.py:181`) | "what is fitted": `f` and its derivatives at a frame | `optional_outputs` | `query(frame, batch, want, Vc, variations, core_directions, held)` | — | — |
| `LeastSquaresOracle` (`backend/optimization/fitting.py:566`) | `½⟨Mr, r⟩`, `r = z(x) − y` | none | `query` (63 code lines), 10 possible outputs | user (one class, both tiers) | the sampling engine |
| `LeastSquaresBatch` (backend, `fitting.py:94`) | the data `(kind, order, sample, y, weights, γ)` | 8 | `check`, `take`, `n_measurements`, `data_metric`, `_W`, `_w_axes` | user, `take`, `pack_batch` | — |
| `LeastSquaresBatch` (frontend, `fitting.py:179`) | the same data, with packed widths | the same 8 | `pack`, `unpack`, `take`, `check`, `data_metric`, `data`, `_from_data` | user | wraps the backend batch (`.data`) |
| `LocalModel` (backend, `optimizers.py:296`) | the local model `m(p) = f + ⟨g,p⟩ + ½⟨p,Hp⟩` at one frame | `geom, oracle, batch, frame, centers, held, f, regularizer, geom_aux, curvature` | `objective misfit regularization residual gradient jacobian gn_quadratic hvp curvature_hvp quadratic curvature_quadratic retract` | `local_model` (`:454`) | oracle + geometry |
| `CurvatureState` (`:282`) | the exact model's extra data | `misfit_gradient, geometry_data` | — | `_local_model_phases` | — |
| `LocalModel` (frontend, `fitting.py:756`) | the same model, with tangents | `geometry, backend` | `objective_value gradient jacobian gn_quadratic gn_hessian hessian quadratic curvature_* evaluate retract residual frame batch held` | `fitting.local_model` (`:1137`) | wraps the backend `LocalModel` |
| `HeldVariables` (`backend/sampling/sampling_variables.py:912`) | the frame sweep `ξ, μ, ν, η` and `r`, reused across queries | — | — | `oracle.query` | — |
| `Regularizer` / `IdentityRegularizer` (`regularization.py:57`, `:74`) | `ρ(x)`, its gradient and Hessian | `strength` | `value gradient hessian quadratic` | user | uses `geom.point_norm_sq`, `point_tangent`, `project`, `inner` |
| `NewtonInfo` (`optimizers.py:1687`) | one Newton row's diagnostics | **42** | — | `newton_cg` | — |
| `NewtonTiming`, `PhaseSeconds` (`:1495`, `:1455`) | timing records | 11, 13 | — | `_PhaseClock.row` | — |
| `_PhaseClock`, `_CompileSeconds` (`:1564`, `:1524`) | none: instrumentation | — | — | `newton_cg(timing=True)` | `jax.monitoring` |
| `_Setup` (frontend `optimizers.py:84`) | none: adapter | `geom, x0, x0_cores, batch` | `rewrap` | `_setup` | — |
| Frontend geometries `MANIFOLD`, `COREWISE`, `UNIFORM_*`, `SharedGeometry` | the same charts, on `T3Tangent`, with safety checks | none, or `base, sharing` | `frame randn project project_oblique inner norm retract project_ambient transport` | singletons | **not** layered over `*GeometryOps`: both call the algebra functions directly |

**Layering.**

```
 FRONTEND (types, checks)                          BACKEND (raw tuples)
 ───────────────────────                           ─────────────────────
 MANIFOLD / COREWISE / UNIFORM_* ─┐  identity map
 SharedGeometry(base, sharing) ───┴─ backend_geometry() ──▶ *GeometryOps(groups[, shape, masks, var_masks])
 fitting.LeastSquaresBatch ──────────── .data ───────────▶ backend LeastSquaresBatch
                       LeastSquaresOracle  (one class)  ───▶ query ─▶ sampling engine
                       IdentityRegularizer (one class)
 fitting.LocalModel(geometry, backend) ── holds ─────────▶ optimizers.LocalModel(geom, oracle, batch, frame, centers,
                                                             held:HeldVariables, f, regularizer, geom_aux,
                                                             curvature:CurvatureState(ManifoldCurvatureData))
 optimizers.newton_cg (38 options) ──── forwards ───────▶ optimizers.newton_cg (35 options)
                                                            ├─ NewtonInfo (42 fields) → stats['history']
                                                            ├─ _PhaseClock, NewtonTiming, PhaseSeconds (timing=True)
                                                            └─ callback ◀── optimizer_display.make_newton_display
```

**How many objects must a reader understand to follow one Newton-CG step,** from
`t3toolbox.newton_cg(MANIFOLD, LeastSquaresOracle(), LeastSquaresBatch(...), x0)` to the linear algebra?

- Gauss-Newton with the defaults: **eleven**. The frontend geometry, the oracle, the frontend batch,
  `TuckerTensorTrain`, `_Setup`, `ManifoldGeometryOps`, the backend batch, the backend `LocalModel`,
  `HeldVariables`, the CG state tuple, and `NewtonInfo`. The two Protocol classes are documentation on top.
- `hessian='exact'` adds 2: `CurvatureState`, `ManifoldCurvatureData`.
- `timing=True` adds 4.
- The uniform layer adds `PackedVectors` and the mask-carrying geometry.

The mathematics needs five. The gap is mostly twins: the geometry, the batch and the model each exist
twice. The rest is records.

---

## 2. Call stacks

Markers: **[F]** a layer that only forwards or re-wraps; **[C]** a layer that only checks.

### 2a. `newton_cg` on a ragged manifold, fitting probes (`LeastSquaresBatch('probe', (), ww, y)`, `MANIFOLD`)

1. `optimizers.py:322` frontend `newton_cg`.
   - **[C]** `:718-721`: `_check_hessian`, `_check_switch_options` (the backend repeats both), `timing` type.
   - **[C]** `:727` `_refuse_the_old_form` (the 2026.5.0 call form).
2. `optimizers.py:97` `_setup`.
   - **[C]** `fitting.py:986` `_require_layer`.
   - `fitting.py:1050` `prepare_batch`: form checks, then `batch.check` (`fitting.py:468` → backend `fitting.py:228` → `packing.check_*`), then `.data` (`fitting.py:319`, which rebuilds a backend batch).
   - `optimizers.py:71` `_ragged_minimal` (a no-op when `x0` is already minimal).
   - `fitting.py:1017` `backend_geometry` → `:738` `ragged_backend_geometry` → `ManifoldGeometryOps()`.
3. `optimizers.py:736` `_padded_start_keywords` (nothing set here). `:745` calls the backend.
4. `backend/optimization/optimizers.py:2009` `newton_cg`.
   - **[C]** `:2250-2287`: 38 lines of option validation.
   - Then the loop, `:2329`.
5. `:2333` `_local_model_phases` (`:526`). (`local_model`, `:454`, is **[F]**: its body is this one call, with `clock=None`.)
   - `geom.frame` → `geometry.py:311` → **[F]** `fv_conversions.t3_orthogonal_representations` (`backend/algebra/fv_conversions.py:123`).
   - `oracle.query(frame, batch, ('f',), Vc)` → `backend/optimization/fitting.py:650`
     → `sampling_variables.computed_names` (`sampling_variables.py:1768`) and `sampling_variables` (`:2023`): the engine.
   - `geom.precompute` → `None`.
6. **[F]** `:2339` `_model_gradient` (`:778`, returns `lm.gradient`) → `LocalModel.gradient` (`:374`)
   → `oracle.query('g', held)` → `geom.project` (`geometry.py:356`) → **[F]** `tv_operations.tv_orthogonal_gauge_projection` (`tv_operations.py:89`).
7. Iteration 0 only:
   - `_scored` (`:621`) → **[F]** `_point_objective_parts` (`:612`) → `geom.point_data` (**[F]**, returns its input) → `oracle.query('f')`.
   - `_resolve_g0_reference` (`:880`) → `geom.zero_point_frame` (`geometry.py:402` → `fv_operations.fv_zero_point_frame`) → `_zero_reference_gnorm` (`:863`) → `oracle.query('g')` + `geom.project`.
8. **[F]** `:2401` `_cg_solve` (`:1433`) → `_cg_core` (`:1402`) → `xwhile` (`backend/base/common.py:351`)
   → `_cg_body` (`:1363`) → `lm.hvp` (`:398`) → `geom.project` → `oracle.query('JtJp', held)` → `geom.project`; `geom.inner` → `cw.corewise_stack_dot`.
9. `:2418-2422` `lm.quadratic` → `gn_quadratic` → `oracle.query('Jp_norm_sq')`.
10. Armijo, `:2430`: `lm.retract` → **[F]** `geom.retract` (`geometry.py:364`) → **[F]** `tv_operations.tv_retract` (`:855`). Then `_scored` → `oracle.query('f')`.
11. Back in the frontend: `s.rewrap` → `TuckerTensorTrain`.

Pure-forward layers on this path: `local_model`, `_model_gradient`, `_cg_solve`, `_point_objective_parts` /
`point_objective`, `geom.point_data`, `geom.frame` / `project` / `retract` (each a 1–4 line call into
algebra), and the frontend adapter.

### 2b. `adam` on a corewise fit (`COREWISE`, probes)

1. `optimizers.py:230` frontend `adam`.
   - **[C]** `_refuse_the_old_form`.
   - The manifold warning check (`:248`).
   - `_setup` (no minimal reduction on corewise).
   - `_frontend_draw` (`:125`, `None` here).
2. Backend `optimizers.py:1293` `adam`.
   - **[C]** `_require_unstacked` (`:673`), `_require_draw` (`:649`).
   - `_prepare_jit_inputs` (`:725`).
   - `flat_draw` (`:630`).
3. Per step:
   - `draw(rng)` → `LeastSquaresBatch.take` (`backend/optimization/fitting.py:322`) → `_flat_gather`, `_take_data_space`.
   - `_adam_step` (`:806`) → **[F]** `local_model` → `_local_model_phases`:
     - `geom.frame` (`geometry.py:567`: the point itself, `(B, G)`);
     - `oracle.query('f')`, so the engine runs. Adam never reads `f`; the query is there to fill `held`.
   - `lm.gradient` → `oracle.query('g', held)` → `geom.project` (`geometry.py:598`, the identity).
   - Then three `corewise_map` updates.
   - `lm.retract` → `geom.retract` (`:604`) → `base_point` (`:586`, **[C]** `_require_frame_form` `:269`) → `corewise_add`.
4. Every 50 steps: `point_objective` (`:579`) → `oracle.query('f')` at `geom.point_data`.

With `use_jit=True` the whole `_adam_step` is one compiled program: `_jitted(_adam_step, (0, 1, 2))`
(`:1325`), with the geometry, oracle and regularizer as static arguments.

### 2c. The uniform `newton_cg` under `use_jit=True` (`UNIFORM_MANIFOLD`, a packed batch)

1. The user packs: `LeastSquaresBatch.pack` (`fitting.py:342`) → `uniform_fitting.pack_batch` (`:39`).
   The frontend catches the backend's error and rewrites its prefix (`fitting.py:366-372`).
2. `optimizers.py:728` `_setup`.
   - `prepare_batch` checks the form, the mode sizes and `N`, then `batch.check`. A packed batch is
     **unpacked** to be checked (`fitting.py:484`).
   - `uniform_minimal` (`uniform_fitting.py:145`).
   - `backend_geometry` → `UniformManifoldGeometryOps.from_point` (`geometry.py:801`):
     `compute_minimal_ranks` + `ut3_orthogonal_representations`. This builds a full frame of `x0` only to
     read its variation masks. Iteration 0 then builds the same frame again (`:2333`).
3. `optimizers.py:732`: `_prepare_jit_inputs` runs in the frontend, so that the display holds the same
   jax batch. `:735` `make_newton_display`.
4. Backend `newton_cg` (`:2009`). `_prepare_jit_inputs` runs again, a no-op on an already-jax tree.
5. Each outer iteration:
   - **eager jax, op by op:** `geom.frame` (`geometry.py:869` → `ufv_conversions.ut3_orthogonal_representations` `:60`) → `oracle.query` → engine.
   - **eager jax:** gradient, `geom.project` (`:902` → `_variations` `:864` → `utv_orthogonal_gauge_projection` `utv_operations.py:449`).
   - Host syncs: `float(geom.inner(...))`, the reference, `_scored`.
6. CG: `_cg_solve` → `_jitted(_cg_core, (4,))` (`:761`). This is the **only compiled program**:
   - `lax.while_loop` over `_cg_body` → `lm.hvp` → `geom.project` → `query('JtJp', held)`.
   - The cache key is the `LocalModel` treedef (`:2553`): aux `(geom, oracle, regularizer, skeleton)`, the
     skeleton built by `partition_static` from the frame's masks, `held`'s slots, and so on.
   - So it compiles once per rank structure, and again at every rank change.
7. **Eager jax:** `lm.quadratic`, `lm.retract` (`geometry.py:913` → `utv_retract` `utv_operations.py:333`), `_scored`. Then the display callback.

The jit covers the inner loop only. The frame build (SVDs), the retraction (a T3-SVD), the trial
objectives and the reference are eager jax, each primitive compiled on first use at a new shape. The
docstring's own measurement (`optimizers.py:576-578`) is 36 s cold under `use_jit`. Of that, 31 s was
compiling: 16 s in the alignment, 2.9 s CG's program, and the rest the eager phases. A second run at the
same structure took 3.5 s.

---

## 3. Findings

### Summary

| id | category | one line | rough size (library / tests / docs) | conf. |
|---|---|---|---|---|
| J1 | 3, other | `newton_cg` takes 35 options (38 in the frontend). 12 of them are two mirror families of alignment knobs (`padded_*`, `cone_*`); 6 are set nowhere; the examples set at most 8 | ~150 code lines of option handling | high |
| J2 | other (research instrumentation) | `timing=True` is a phase profiler threaded through `newton_cg`, `local_model`, the padded start, the Geometry protocol and the display | ~240 + ~105 + protocol; tests ~700; docs ~230 | high |
| J3 | other (research feature) | `hessian='switch'`: a heuristic GN→exact switch with 4 knobs, 5 history fields and a display segment | ~140 code+doc in backend; tests ~650; docs ~250 | high |
| J4 | 2iv, 3 | The reference ‖g₀‖ is a policy machine: `zero` (a seeded frame at the zero tensor, made equal across the layers), `cone`, `warm_start`, and two overrides. It is gauge-dependent | ~170 in optimizers + members + ~60 algebra; tests 444 | high |
| J5 | 1, 3 | The rank-continuation start (`padded_from`, `start_frame`, 4 optional Geometry members, frontend conversions) lives inside `newton_cg` and the Geometry protocol | ~250 code across 3 files (+ ~860 code in `padded_frames`) | high |
| J6 | 1 | The Geometry protocol has 18 members (the mathematics names 4). Two dead members (`n_stack` ×2), layout plumbing, constants | ~370 code in `geometry.py`, ~60% members | med |
| J7 | 1, 4 | Two geometry hierarchies (5 frontend classes, 4 backend). In the fit path the frontend ones are only tags mapped by `is` | mapping ~60 lines; concept ×2 | med |
| J8 | 1 | Three frontend/backend twins with the same names: `LeastSquaresBatch` ×2, `LocalModel` ×2, `newton_cg` ×2 (signature restated, 340 + 190 docstring lines) | frontend batch ~330 lines, adapter docstrings ~600 | med |
| J9 | 2iii, 2iv | The corewise frame has two forms: frontend `(B,G,G,G)`, backend `(B,G)`, with converters and a refusal guard | ~40 lines + a stale concept | med |
| J10 | other | `NewtonInfo` has 42 fields; history rows have ~37 keys; switch-mode keys are spliced in to keep the other modes' keys unchanged | ~120 lines + display | high |
| J11 | other | `optimizer_display.py` is 687 lines: two table layouts (one kept as "the 2026.5.0 table"), a byte-for-byte 2026.2.0 line, timing and switch parts | ~280 code; tests 1,052 | high |
| J12 | 2iii | Compatibility shims: a refusal of the old call form, a message for an old batch protocol, a check for an old member protocol, byte-identical display text | ~35 lines + tests | high |
| J13 | 1 | Forwarders created by the instrumentation: `local_model` → `_local_model_phases`, `_model_gradient`, `_cg_solve`, `point_objective` / `_point_objective_parts` / `_scored` | ~120 lines incl. docs | high |
| J14 | 2iv, 4 | Minimal-rank reduction of `x0`: two near-identical reducers, and "minimal" means two things | ~60 lines | med |
| J15 | other (perf) | Under `use_jit`, only CG compiles. Setup orthogonalizes `x0` twice. Switch mode builds curvature data at every GN point | — | med |
| J16 | 1 | The compilation-key device (`ValueHashedFields`, `partition_static`, pytree registrations) is sound but larger than the cases need | ~200 code library-wide | med |
| J17 | 3 | `gradient_descent` (the "reference" optimizer) carries 6 `cone_*` options. `adam` runs on a manifold "unsupported", and `_ragged_minimal` exists partly for that | ~30 lines | med |
| J18 | 4 | Decision IDs in code (~60: `D9`, `O-21`, `P16`, `B1`–`B12`, `E1`–`E5`, `TARGET_DECISIONS 8.3`). Two vocabularies for one model (`hvp` / `hessian`, `objective` / `objective_value`) | comments | high |
| J19 | other (stale docs as indicator) | The frontend `newton_cg` timing docs name phases that no longer exist. The user guide's §1/§3 describe `SamplingKind` / `Problem` / `least_squares_problem` | docs | high |

### J1. `newton_cg`'s option surface (category 3, other; high)

**Where.**
- Backend `backend/optimization/optimizers.py:2009-2059`: 39 parameters, 35 of them options.
- Frontend `optimizers.py:322-377`: 42 parameters, 38 options (adds `verbose`, `error_table`, `val_batch`).
- Confirmed with `inspect.signature`.

**What is there.** Grouped:

| group | options |
|---|---|
| core | `max_newton`, `gtol_rel`, `cg_maxiter`, `c_armijo`, `cg_forcing_power`, `use_jit`, `callback`, `regularizer` |
| Hessian / step | `hessian`, `curvature_damping`, `step_control`, `tr_radius0`, `on_line_search_failure` |
| reference | `g0_reference`, `g0norm_newton`, `g0norm_cg` |
| start | `start_frame`, `padded_from` |
| alignment ×2 | `padded_{oversampling, oversampled_passes, max_passes, tol, alternate, seed}`, `cone_{same six}` |
| instrumentation | `timing` |
| switch | `switch_tau`, `switch_k`, `switch_cg_forcing_power`, `switch_track` |

How often each is set to a value (`name=` grep):

| scope | result |
|---|---|
| `tests/` | all but six |
| never set in tests, examples or docs | `padded_oversampling`, `padded_oversampled_passes`, `padded_alternate`, `cone_oversampling`, `cone_oversampled_passes`, `cone_alternate` |
| only 2–9 test lines each | `padded_tol` (3), `padded_seed` (2), `cone_tol` (5), `cone_seed` (2), `padded_max_passes` (9), `cone_max_passes` (9) |
| `examples/` | at most `max_newton`, `gtol_rel`, `cg_maxiter`, `c_armijo`, `regularizer`, `use_jit`, `verbose`, `val_batch`; no example sets `hessian` |
| T3Polynomial (downstream) | `hessian`, `padded_from`, `g0_reference`, `switch_*`, `start_frame`, `step_control`, `cg_forcing_power`; `padded_max_passes=0` once |

Option checking costs:
- `newton_cg`'s own 38 lines (`:2250-2287`);
- `_check_switch_options` (44 lines), `_cone_options`, `_alignment_options`, `_check_g0_reference`, `_check_positive_reference`, `_check_step_control`, `_check_hessian`: together ~140 lines;
- the frontend re-checks hessian and switch (`optimizers.py:718-719`);
- the frontend builds a `seam`, `timed` and `switching` dict to forward only the set options (`:736-744`).

Every "option X set without group Y" rule raises: `padded_*` without `padded_from`, `cone_*` without
`'cone'`, `switch_*` without `'switch'`, `tr_radius0` without a trust region, `curvature_damping`
without exact. Each rule is a few lines and a test.

**Why it may be more than is needed.** The algorithm's mathematical inputs are a start (point, and
optionally a frame), a Hessian mode, a stopping scale, CG forcing, and a step-control mode. About half the
signature chooses *policies* for producing those inputs (J3, J4, J5) or instruments the run (J2).

**Options.**
- (a) Strip the signature to the core plus Hessian/step: about 15 options. `start_frame=(frame, centers)`
  replaces `padded_from` and its 6 options; the caller computes it with `padded_start(...)`, which exists
  (`:977`). One `g0norm: float | None` replaces `g0_reference`, `g0norm_newton`, `g0norm_cg` and the 6
  `cone_*` options (see J4). `timing` and `switch_*` leave (J2, J3).
- (b) Keep the features but fold each family into one argument: `alignment=dict(...)` for both padded
  and cone, `switch=dict(...)`. That gives fewer names but the same machinery.

**Lost / risk.** T3Polynomial's `fitting.py` forwards "every `newton_cg` option"
(`T3Polynomial/t3polynomial/fitting.py:68`) and uses `padded_from`, `cone`, `switch`. It would move to
calling `padded_start` itself, or to a downstream wrapper. No numerical change.

**Size.** ~150 library lines of options and checks; tests of the "set without group" rules (dozens).

**Question for Nick.** The principle that settles J1 to J5: *does `newton_cg` take only the mathematical
inputs of the algorithm, with policies that choose those inputs (references, start frames, switching,
profiling) living as functions the caller composes, or in a downstream fit driver?* This case is the
example: 12 alignment knobs, 6 of them never set.

### J2. `timing=True` (other: research instrumentation; high)

**Where.**
- `backend/optimization/optimizers.py:1447-1685` (`PhaseSeconds`, `NewtonTiming`, `_CompileSeconds`, `_PhaseClock`, `_phase_seconds`, `_mark`, `_lap`, `_timing_stats`): 239 lines.
- ~40 `_mark` / `_lap` / clock lines inside `newton_cg`, and `local_model`'s split into `_local_model_phases(..., clock)` (`:454-577`).
- The `timing` keyword threaded through `_padded_start`, `_aligned_padded_frame` and `_cone_reference`.
- **The Geometry protocol itself:** `aligned_padded_frame(..., timing)` must return a 4-tuple whose fourth element is the seconds per pass (`optimizers.py:118-128`, `:1085-1097`; `geometry.py:433-449`, `:982-999`). The loops it calls in `padded_frames` / `uniform_padded_frames` take `timing=` too.
- Display: `optimizer_display.py:289-409` (`_seconds`, `_passes`, `_format_timing`, `_format_timing_table`): ~105 lines.

**What is there.** Every phase ends with `tree_block_until_ready`. A `jax.monitoring` listener counts
compile seconds. `stats['timing']` holds totals, per-phase sums and per-row records.

**Why it may be more than is needed.** It is a profiler for the maintainer's own performance studies.
The research repo has `tensor/runpod/w05_timing/` and T3Polynomial has `w03_switch_benchmark.py`. It
changes no number. Its cost is that every reader of `newton_cg`, `local_model` and the Geometry protocol
meets it, and that a custom geometry must accept a `timing` keyword or fail with Python's `TypeError`
(`optimizers.py:126-128`).

**Options.**
- (a) Remove it. Use `jax.profiler` or `cProfile` from outside, or a callback that reads `time.perf_counter()` (rows already carry `wall_time`).
- (b) Keep a row-level `wall_time` only; drop the per-phase split and the compile listener.
- (c) Move the clock to the research repo as a wrapper around the backend functions.

**Lost / risk.** Per-phase attribution under asynchronous jax dispatch. That is real knowledge, but it
belongs to a study rather than to the solver.

**Size.** ~280 library code lines plus docstrings; `local_model` becomes its body (J13). Tests:
`TestNewtonTiming` (`tests/backend/test_optimizers.py:1915-2291`, 377 lines), `TestMemberTiming` and
`TestNewtonTimingAtTheSeam` (`tests/backend/test_padded_start.py:631-939`, ~300 lines),
`TestTimingDisplay` (8 tests). Docs: §4.13 of `docs/fitting_and_optimization.md` (lines 666-896) and
~50 lines of the frontend docstring.

**Question for Nick.** Does the library ship research instrumentation? (The same question applies to J3
and the extra fields in J10.)

### J3. `hessian='switch'` (other: research feature; high)

**Where.**
- `optimizers.py:1914-2007`: constants, `_check_switch_options` (44 lines), `_switch_sample`, `_gauss_newton_view`.
- ~40 lines inside `newton_cg` (`:2304-2308`, `:2335-2336`, `:2371`, `:2380-2381`, `:2390`, `:2417-2420`, `:2473-2491`, `:2521-2522`).
- 5 `NewtonInfo` fields and their special-cased history splice (`:1791-1803`).
- `_switch_segment` in the display.
- ~70 lines of the frontend docstring (`optimizers.py:460-533`), ~25 of the backend's.
- §4.14 of the user guide (250 lines).

**What is there.** Gauss-Newton steps, each linearized in exact mode, with a curvature product on
"countable" rows. A hit is `e_N < τ·e_GN` on `k` consecutive rows, gated by a rounding floor
`100·10·resolution`. Knobs: τ, `k`, `track ∈ {countable, all}`, and a second forcing power.

**Why it may be more than is needed.**
- The mathematics is two runs: Gauss-Newton until the model's error is dominated by the curvature term,
  then the exact Hessian. A user can write it as two `newton_cg` calls, GN with a cap then `hessian='exact'`.
- The automatic criterion is a heuristic with three tunables and two magic constants. The tests then
  pin identities such as "`switch_tau=0` is the GN run bit for bit plus tracking" (`:2095`).

**Options.**
- (a) Remove it. Document the two-call recipe.
- (b) Keep it as a separate function or callback-driven driver in the research repo or T3Polynomial.

**Lost / risk.** The automatic switch. T3Polynomial's benchmark `w03` uses it.

**Cost now.** In switch mode every GN-phase point also pays `curvature_precompute`, even on untracked
rows (`:2333-2336`; J15).

**Size.** ~140 lines of backend code and comments, plus the display segment. Tests: `TestSwitchNewton`
(`tests/backend/test_optimizers.py:2297-2737`, 440 lines), `TestFrontendSwitchNewton`
(`tests/test_optimizers_frontend.py:1027-1161`, 135 lines), `TestSwitchDisplay` (4 tests).
`_gauss_newton_view` stays either way: it is a one-line `dc.replace` that the frontend
`LocalModel.gn_hessian` uses (`fitting.py:940`).

### J4. The reference gradient norm ‖g₀‖ (2iv, 3; high)

**Where.**
- `optimizers.py:832-931`: `_check_g0_reference`, `_check_positive_reference`, `_zero_reference_gnorm`, `_resolve_g0_reference` (51 lines).
- The cone: `:1101-1152`.
- `newton_cg`: `:2343-2368`.
- `gradient_descent`: `:1212-1219`, plus its 6 `cone_*` keywords.
- The Geometry member `zero_point_frame` (4 classes).
- `fv_zero_point_frame` (`backend/algebra/fv_operations.py`, 143 lines, 44 code) and `ufv_zero_point_frame` (53 lines).
- `NewtonInfo.g0_reference` / `cg_reference`.
- `tests/backend/test_zero_reference.py` (444 lines).

**What is there.** The Newton stop is `‖g‖ ≤ gtol·s` and the CG forcing term is `(‖g‖/s)^p`, for a scale
`s`. The default `s` on a manifold is `‖Π𝒥ᵀω²(−y)‖` at a seeded Haar frame at the zero tensor.

The zero tensor has no canonical frame, so this number depends on an arbitrary choice: it is
gauge-dependent (2iv). `'cone'` exists because the seeded frame "can miss most of the gradient"
(`:2145`). It runs the alignment loop to pick a better frame, with its 6 options.
`ufv_zero_point_frame` is built so that its real blocks equal the ragged construction's
(`geometry.py:955`). The only reason is that the two layers report the same `s`.

Overrides: `g0norm_newton`, `g0norm_cg`. CG has its own reference.

**Why it may be more than is needed.** The algorithm needs one positive scale. The library maintains
three ways to compute it, plus two overrides, plus provenance strings on every row. The machinery came
from a research question: T3Polynomial's `scripts/g01…g05` studied it, and `t3polynomial/cone.py` says
it was retired "into T3Toolbox 2026.4.0".

**Options.**
- (a) `newton_cg(..., g0norm=None)`. `None` is the warm start (`‖g(x0)‖`). A float is the caller's.
  Expose `zero_reference_gnorm(geom, oracle, batch, frame)` (exists as `_zero_reference_gnorm`) and the
  cone value as functions the caller may compute and pass. One CG reference = the Newton one.
- (b) Keep `'zero'` as the manifold default (it has a real reason: comparable stopping across
  continuation levels after a warm start). Drop `'cone'`, the 6 `cone_*` options and `g0norm_cg`.

**Lost / risk.** Changing the default stop changes when runs end. The 'zero' default's purpose is the
warm start after a rank increase, whose own `‖g(x0)‖` is deflated. Dropping it needs the maintainer's
judgement on continuation runs.

**Size.** (a) removes ~170 optimizer lines and 4 Geometry members' worth of the protocol, and can keep
the algebra function. (b) removes ~90 lines.

**Question for Nick.** Is a stopping scale computed at an arbitrary frame of a singular point
(gauge-dependent, and kept layer-equal by construction) worth a mechanism inside the solver? Or is the
stop scale a number the caller supplies, with helper functions?

### J5. The rank-continuation start inside the solver and the protocol (1, 3; high)

**Where.**
- `newton_cg`'s `start_frame`, `padded_from` and 6 `padded_*` (`:2036-2044`, `:2275-2303`).
- `padded_start` / `_padded_start` / `_aligned_padded_frame` / `_alignment_projector` / `_alignment_options` / `_movement_record` (`optimizers.py:933-1152`, 221 lines).
- Geometry members:
  - `with_frame` (`geometry.py:412`, `:960`);
  - `require_frame_structure` (`:469`, 19 lines; `:1023`, 32 lines);
  - `aligned_padded_frame` (`:419`, 49 lines; `:967`, 55 lines);
  - `_ufv_padded_centers` (`:744`, 32 lines);
  - `_structurally_zero`, `_sharing_labels`.
- Frontend: `_padded_start_keywords` + `_old_point_data` (`optimizers.py:262-319`, 58 lines, with safety checks), `check_given_frame` (`fitting.py:1101`, 34 lines).
- Below all of these: `backend/algebra/padded_frames.py` (366 code) and `uniform_padded_frames.py` (494 code). Those are another lane's files.

**What is there.** After a rank increase, `x0 = x_old` zero-padded. Its frame is arbitrary on the new
slots, so the new slots are aligned with the misfit gradient by an iterative loop. The aligned frame
becomes iteration 0's linearization frame.

**Why it may be more than is needed.** The solver needs only "linearize iteration 0 at this frame (and
these centers)". That is one argument. `padded_start(geom, oracle, batch, x0, x_old, ...)` already
exists as a public function. `padded_from` duplicates it inside `newton_cg`, which drags in the option
family, the frontend conversion of `x_old`, and the `with_frame` / `aligned_padded_frame` members of
every geometry.

**Options.**
- `newton_cg(..., start_frame=None)` with `start_frame = (frame, centers)` from `padded_start`. A frame
  given without centers costs a recomputed right sweep per Hessian product (`optimizers.py:482-484`), so
  the centers should travel with it.
- Remove `padded_from` and the 6 `padded_*`.
- Optionally move `aligned_padded_frame` from a Geometry member to a function dispatching on the layout.

**Lost / risk.** One convenience keyword. T3Polynomial's `fitting.py` uses `padded_from`.

**Size.** ~120 lines out of `newton_cg` and its frontend adapter. The protocol drops one or two members
if the member becomes a function.

### J6. The Geometry protocol: 18 members, 4 of them the mathematics (1; medium)

**Where.** `geometry.py` (94 functions; 66 with ≤3 code lines); protocol `optimizers.py:74-176`.

**What the short ones are** (counted from `functions.csv`, 78 methods on the four classes):

| kind | count | examples |
|---|---|---|
| one call into an algebra function (often behind a `groups` branch) | ~22 | `ManifoldGeometryOps.frame` → `t3_orthogonal_representations`; `.project` → `tv_orthogonal_gauge_projection`; `.retract` → `tv_retract`; `.lift` → `tv_corewise_lift`; `.zero_point_frame` → `fv_zero_point_frame`; uniform ones via `_variations` (adds held masks) |
| constants for "this geometry has none" | 12 | corewise `precompute → None`, `zero_point_frame → None`, `lift → identity`, `lift_transpose → identity`, `tangential_curvature → None`, `curvature_precompute → ()` (×2 classes) |
| layout readers | 14 | `stack_shape` ×4, `base_point` ×4, `point_data` ×4, `n_stack` ×2 |
| sharing constructors | 4 | `with_sharing` (1 library use, `fitting.py:752`; 40 test lines) |
| structure | 2 | `with_frame` (ragged returns `self`) |
| **dead** | 2 | `n_stack` (0 library uses; 2 test lines) |

The pattern:

```python
def project(self, frame, variations, aux=None):
    if not self.groups:
        return tops.tv_orthogonal_gauge_projection(frame, variations)
    return tops.tv_orthogonal_gauge_projection(frame, variations,
        shared_data=aux if aux is not None else self.precompute(frame))
```

**Could a geometry be a plain tuple of four functions** `(frame, project, retract, inner)`?

- For the ragged, unshared manifold, yes. Module-level functions hash by identity, which is stable, so
  a `NamedTuple` of them is a stable jit aux, and `ValueHashedFields` is not needed there.

What stops it in general:

1. **Sharing.** `groups` must reach `project` and `retract`. A `functools.partial` hashes by identity
   and recompiles on every rebuild (`docs/contributor/parameters_not_closures.md:90`). It needs a field,
   or `groups` passed as an argument.
2. **Uniform masks.** The optimizer state is the bare supercore pair (`geometry.py:783-786`), so
   `frame(x)` and `point_data(x)` need `shape` and `masks` from somewhere. That is why the uniform
   geometries carry `shape, masks, var_masks`. `project` and `retract` could read the masks off the frame
   (a uniform frame's `.data` carries them; `from_frame` derives `var_masks` exactly so). `inner(a, b)`
   takes no frame, so it needs held masks. If the state were the full UT3 `.data` (masks static through
   `partition_static`) and `inner` took the frame, the uniform geometries would hold nothing.
3. **`precompute` / `aux`.** The shared companion (an SVD) is computed once per frame. That needs a
   fifth function, plus an `aux` argument to `project` / `retract`.
4. **The exact Hessian** adds four genuine mathematical members (the lift, its adjoint, `K_{grad f}`,
   the per-frame data).
5. **Regularizer hooks.** `point_tangent` is geometric (the base point in tangent coordinates).
   `point_norm_sq` = `inner(point_tangent, point_tangent)` on the manifold. The uniform class already
   computes it so (`geometry.py:929-932`); the ragged one re-orthogonalizes instead.
6. **Continuation and reference members** (`zero_point_frame`, `with_frame`, `require_frame_structure`,
   `aligned_padded_frame`). These are policy (J4, J5), not geometry.

**Options.** Shrink the protocol rather than its form:

| members | count |
|---|---|
| keep: `frame`, `project`, `retract`, `inner`, `precompute`, `point_tangent` | 6 |
| keep: the exact-Hessian members | 4 |
| keep: `base_point`, `stack_shape` | 2 |
| move to functions: the continuation and reference members | 4 |
| remove: `n_stack` | 2 |
| fold: `point_data` (if the uniform state carries its masks) | 1 |

The class form, one frozen dataclass of forwarders, is acceptable. It is how "a geometry is a bundle of
operations" reads in Python. The weight is the member count.

**Size.** ~100–150 code lines in `geometry.py` and the matching docs. Tests: `tests/backend/test_geometry.py` (597).

### J7. Two geometry hierarchies (1, 4; medium)

**Where.**
- Frontend: `manifold.py:1133-1482`, `uniform_manifold.py:935-1249`, `shared_geometry.py:75-410` (5 classes; ~1,000 lines in all).
- Backend: `geometry.py` (4 classes).
- Mapping: `fitting.py:738-753` (`ragged_backend_geometry`: `if geometry is t3m.MANIFOLD: return ManifoldGeometryOps()`), `:1006-1034` (`_is_manifold`, `_sharing_of`, `backend_geometry`), `:986-1003` (`_require_layer`).

**What is there.** The frontend geometries are namespaces of tangent operations with safety checks.
`project` and `retract` call the same algebra functions the backend `*Ops` call; they are not layered
on them. In fitting, the frontend geometry is a *selector*: identity comparisons choose the backend
class. Separately, `fitting.LocalModel.retract` calls the frontend geometry's `retract`, with a special
case for `SharedGeometry`'s companion (`fitting.py:963-967`).

Sharing is a wrapper class in the frontend (`SharedGeometry`, 25 methods, 180 code lines) and a field in
the backend (`groups`). The contributor page records this asymmetry as deliberate
(`parameters_not_closures.md:105-107`).

**Options.**
- (a) Each frontend geometry holds its backend ops (`MANIFOLD.ops`, `shared(...).ops(shape)`).
  `backend_geometry` becomes `geometry.ops(x)`; `_is_manifold` and `_sharing_of` become attributes.
- (b) The optimizers also accept a backend geometry directly.
- (c) Longer term: one geometry family whose methods take raw data, with the frontend tangent methods
  as thin wrappers.

**Lost / risk.** None functional. (a) is ~40 lines; (c) is a refactor.

### J8. Frontend/backend twins with the same names (1; medium)

**Where.**
- `LeastSquaresBatch`: `backend/optimization/fitting.py:94` and frontend `fitting.py:179`. The frontend
  class is ~310 lines (`:179-490`) plus `_member_form` / `_unwrapped` (`:141-176`) plus `prepare_batch`
  (49). It refuses the backend batch outright (`fitting.py:1072-1076`, E1).
- `LocalModel`: backend `optimizers.py:296`, frontend `fitting.py:756`.
- `newton_cg`: the frontend restates the 38-option signature (`optimizers.py:322-377`) with a 340-line
  docstring (`:378-717`). The backend docstring is 190 lines (`:2060-2248`). Switch and timing are
  explained in both, and again in the user guide.

**Why.** The frontend batch exists to carry `PackedVectors` (mode sizes, `N`). The backend batch's
packed arrays carry no widths, so "nothing could compare them" (`fitting.py:1067`).

**Options.**
- One batch class: give the backend `LeastSquaresBatch` an optional static `mode_sizes` (aux), set by
  `pack_batch`. Then the frontend class, `_from_data`, `.data`, the E1 refusal and the error-message
  rewriting in `pack` (`fitting.py:366-372`) go. `PackedVectors` stays a user-facing type for single
  arrays.
- The frontend `LocalModel` earns its place: tangents in and out, and the same-frame guard. It is what
  the examples use for "roll your own Newton" (`examples/fit_hilbert_tensor_newton_cg.py:139-140`). Keep it.
- `newton_cg`: the frontend docstring could point to the backend and the guide instead of restating them
  (a later docstring pass; here it is an indicator of J2/J3 weight).

**Size.** ~300 lines for the batch merge; tests `tests/test_packed_frontend.py`,
`tests/test_fitting.py` (parts).

### J9. The corewise frame has two forms (2iii, 2iv; medium)

**Where.**
- Frontend `COREWISE.frame` returns the four-store `T3Frame(B, G, G, G)` (`manifold.py:1403-1408`, via `t3_corewise_frame`).
- Backend `CorewiseGeometryOps.frame` returns `(B, G)` and refuses the four-store form explicitly (`geometry.py:269-286`: "Above all it refuses the corewise geometries' old four-store frame").
- `fitting._frontend_frame` converts the backend `(B, G)` back to `(B, G, G, G)` so a `T3Tangent` can live at it (`fitting.py:970-983`).
- `COREWISE.retract` tells the two frame kinds apart by comparing up/left shapes, and admits it cannot always (`manifold.py:1463-1475`).

**Why.** The four-store form is the old representation. The backend moved to "the frame is the point" (P16).

**Options.** One corewise frame form across tiers: the point. A corewise tangent then lives at a
`(B, G)` point, and `_frontend_frame`, `_require_frame_form`'s purpose, and the `up_shapes != left_shapes`
heuristic go. This is the HANDOFF's open "check-in on `t3_corewise_frame`" (`dev/HANDOFF.md:16`).
**Size.** ~40 lines here plus whatever `T3Tangent` needs (another lane).

### J10. `NewtonInfo` and the history (other; high)

**Where.** `optimizers.py:1687-1803`: 42 fields; the docstring is 59 lines. `_newton_scalar_record`
splices in the five `switch_*` keys only in switch mode, "so the rows of the other modes keep their
keys" (`:1796-1803`). That is a compatibility concern (2iii).

**What is there.** Per row:
- the Newton basics (`objective, gnorm, g0norm, cg_iters, alpha, delta_f, ...`);
- research diagnostics: `pKp`, `lift_sigma_min`, `lift_eps`, `rho`, `slope`, `pHp`, `step_rel`, `forcing_eta`, `cg_tol`, `cg_resid`, 4 provenance strings (`g0_reference`, `cg_reference`, `step_control`, `hessian`), `cg_truncated` / `cg_boundary` / `cg_converged`, `tr_*`, `timing`, and 5 `switch_*`.

**Options.** Shrink the record with J2 to J4: drop `timing`, `switch_*`, and the reference provenance
strings. ~10 fields go.

### J11. `optimizer_display.py`, 687 lines (other; high)

**What it does.**
- A header line per row: objective, misfit + reg, ‖g‖, CG, the step segment, Δf, ρ, time, the exact-mode cells κ σ ε, and the switch segment.
- A per-block relative-error table `‖ω⊙r_b‖/‖ω⊙y_b‖` (train and validation), from the oracle's `r_block_sumsq` / `y_block_sumsq`.
- A `time` line per row and a closing timing table.
- Records.

How the 280 code lines split:
- table formatting (`_cell`, `_grid`, `_format_matrix`, `_format_columns`, `_format_table`): ~80;
- the timing parts: ~77;
- the header segments: ~55;
- `make_newton_display`: ~60.

**Signs of extra weight.**
- **Two table layouts.** `_format_matrix` is "the 2026.5.0 table" for at most one jet variable;
  `_format_columns` handles two or more (`:34`, `:98`, `:170`). The old layout is kept as a
  compatibility choice (2iii). Test: `test_at_most_one_jet_variable_is_the_2026_5_table`.
- **A byte-for-byte promise.** The line-search segment is "the 2026.2.0 text, byte for byte" (`:219`).
  Test: `test_line_search_rows_are_byte_identical`. That is display bitwise-ness (2i/2iii).
- **Display cost spills into the oracle.** The display needs `y_block_sumsq`. The oracle computes it,
  and the trust-region floor's `f_resolution`, with its own checker of `y` and the weights,
  `_y_metric_y_terms` (`backend/optimization/fitting.py:421-492`, 72 lines) plus `_check_data_space` and
  `_selected`. That code repeats checks the engine also makes.

**Does a library of this kind need it?** A one-line-per-iteration verbose print, yes. The per-block
relative-error table is domain-valuable for probe fits (`examples/fit_probe_display.py` shows it), and the
validation column is useful. The timing table, the switch segment, and the two layouts are not needed.

**Options.** One table layout. Drop the timing and switch parts with J2 and J3. That leaves about 150
code lines. Consider computing `‖y_b‖` once on the host from the batch rather than through an oracle
output, which would remove `y_block_sumsq` from the oracle. But that loses user-oracle generality; I
did not weigh it fully.

**Tests.** `tests/backend/test_optimizer_display.py` (1,052 lines, 45 tests; 12 of them timing or switch).

### J12. Compatibility shims (2iii; high)

| site | what it keeps |
|---|---|
| `optimizers.py:146-154` `_refuse_the_old_form` + 4 call sites | a tailored `TypeError` for the 2026.5.0 call form `(geometry, kind, sample, data, x0)` |
| `backend/optimization/optimizers.py:660-663` | a message for a batch "written before `n_measurements` became a property" |
| `backend/optimization/optimizers.py:1091-1097` | "a member written to an older protocol is told so" |
| `optimizer_display.py:219`, `:98` | the 2026.2.0 line text byte for byte; the 2026.5.0 table layout |
| docstrings | history notes: "(named `newton` before 2026.3.0)", "the 2026.2.0 default", "(The 2026.2.0 `stats['newton']` is removed ...)" |

Removing them costs nothing mathematical. **Size:** ~35 code lines plus 3–4 tests.

### J13. Forwarders (1; high)

| forwarder | what it is |
|---|---|
| `local_model` (`optimizers.py:454-523`) | 70 lines, 57 of them docstring; its body is `return _local_model_phases(..., None)`, which exists for the timing clock (J2) |
| `_model_gradient` (`:778`) | `return lm.gradient`, a "phase" for TARGET_DECISIONS 8.3 |
| `_cg_solve` (`:1433`) | dispatches to `_cg_core` jitted or not (3 lines; it earns a place as the jit seam) |
| `point_objective` → `_point_objective_parts` → `geom.point_data` → `oracle.query`, plus `_scored` | three functions for "the objective at a point, as floats" |
| frontend `fitting.LocalModel` | ~15 one-line methods (`_coordinates` → backend → `_tangent`); this is the frontend's stated pattern, not a defect |

**Options.** With timing gone, `local_model` is its body and `_model_gradient` disappears. Fold
`_point_objective_parts` and `_scored` into `point_objective` with a `parts=True` return, or keep `_scored` only.
**Size.** ~60 lines.

### J14. The minimal-rank reduction of `x0` (2iv, 4; medium)

**Where.**
- `optimizers.py:71-81` `_ragged_minimal` (frontend).
- `backend/optimization/uniform_fitting.py:145-173` `uniform_minimal`. A backend function that takes a
  **frontend** `UniformTuckerTensorTrain` and calls its methods (`x0.t3svd`, `x0.rank_adjustment_sweep`).
- The guard `UniformManifoldGeometryOps.from_point` (`geometry.py:811-829`).
- `from_frame` (`:835`) exists to bypass the guard for `local_model` at a non-minimal point (D5).
- HANDOFF "Noticed and left alone" (`dev/HANDOFF.md:107-109`).

**Assessment.** The uniform guard is a **structural** requirement of the fixed-mask design. From a
non-minimal frame the T3-SVD retraction truncates to the realizable ranks, which desync from the held
masks. It is checked from integers, so it does not contradict "minimal rank is a precondition of
nothing", which is about *numerical* rank. The word "minimal" is overloaded. Structural minimality comes
from `compute_minimal_ranks`; numerical minimality comes from `has_numerically_minimal_ranks`.

The ragged reduction is justified in its docstring by Adam's moments breaking at step 2 on a
**manifold** geometry, a combination the library calls "ill-advised and unsupported" (`optimizers.py:249`).
Its other effect is constant ranks through the run.

**Options.** One reducer, `x.minimal(sharing=None)` (a method on both TT classes, or one function). The
guard stays. Rename the guard's wording to "structurally minimal (realizable) ranks".
**Size.** ~30 lines.

### J15. Performance notes: where the complexity pays and where it does not (medium)

**Pays.**
- **`held` sweeps (frame-sweep reuse).** CG matvecs reuse the sweep. Apply and entries hold only
  `ξ, μ` and recompute the right sweep in each transpose: about half the W-scaling memory for about twice
  the compute, the maintainer's stated preference (`docs/contributor/fitting_internals.md:31-44`).
- **The branch-free Steihaug CG body** (`optimizers.py:1363-1399`), with `tol`, `maxiter` and `radius`
  in the loop state. One compiled program per structure; it cannot go stale.
- **Value-hashed keys** (J16). They stop recompiles across repeated calls at the same structure.

**Does not pay, or is unmeasured.**
- Under `use_jit`, `newton_cg` compiles only CG. Frame building, the retraction, trial objectives and
  references run eager jax (§2c). The docstring's own numbers: eager phases plus the alignment
  dominated a cold start (31 of 36 s compiling).
- The uniform setup orthogonalizes `x0` in `from_point` only to read the variation masks, then iteration
  0 builds the same frame again (`fitting.py:1033` → `geometry.py:830`; `optimizers.py:2333`).
- In switch mode every GN-phase point builds the exact model's curvature data (lift factors, a
  doubled-rank `z`, its sweep) whether or not the row is tracked (`optimizers.py:2333-2336`, `:2079-2081`).
- Recompiles at each rank level are inherent to static masks (the Part 2 "traced masks" idea).

### J16. The compilation-key discipline (1; medium)

**The mechanism in plain words.**
- `jax.jit` caches a compiled program under a key made from the arguments' tree structure (compared
  with `hash` and `==`) and their array shapes.
- The geometry, the oracle and the regularizer ride in that structure. If they compared by identity,
  every rebuilt-but-equal geometry would recompile. The frontend rebuilds the backend geometry on every
  optimizer call, and `mc_sgd` / `adam` pass them as static arguments every step.
- So these classes are frozen dataclasses whose equality and hash are computed from their fields, with
  numpy masks compared by content (`ValueHashedFields`, `backend/base/common.py:635-713`).
  `require_parameters_are_fields` raises if a parameter was stashed outside the fields (that would make
  two different objects compare equal and share a program).
- Raw backend tuples that mix arrays and static masks (a uniform frame) are split by `partition_static`
  (`common.py:735-780`) so the masks stay static.
- Pytree registrations: `LocalModel`, `CurvatureState` (`optimizers.py:2533-2568`),
  `ManifoldCurvatureData` (`geometry.py:1265-1278`), both batches (`backend/optimization/fitting.py:390-396`,
  `fitting.py:1210-1228`), and the frontend `LocalModel`.
- Memoized factories, so the function objects are stable: `_jitted` (`optimizers.py:760`),
  `_alignment_projector` (`:941`).

**Cost.** ~80 (`ValueHashedFields`) + ~60 (`partition_static` / `rebuild_static` / `StaticSkeleton`) +
~80 (registrations) + ~30 (factories) ≈ 250 lines with docs, ~150 code. Plus two contributor pages
(`parameters_not_closures.md`, 107 lines; `precompute_and_caching.md`, 99 lines).

**Would a lighter device do?**
- For the field-free or int-field classes (`LeastSquaresOracle` has no fields; `ManifoldGeometryOps` and
  `CorewiseGeometryOps` have only a tuple `groups`), a plain `@dataclass(frozen=True)` (default `eq=True`)
  gives the same key.
- For the uniform geometries, storing the masks as hashable tuples, or as integer ranks with the masks
  derived, would also let the default dataclass hash work.
- What would be lost: the `require_parameters_are_fields` guard. It protects user-written geometries and
  oracles, an audience I found no instance of outside tests.

**Assessment.** The discipline is correct and its cost is moderate. Simplifying it is low value relative
to J1 to J5. `partition_static` exists because backend frames are tuples carrying masks, and is needed as
long as they are.

### J17. Smaller API notes on the other optimizers (3; medium)

- `gradient_descent` is "the reference implementation ... eager only, deliberately"
  (`optimizers.py:1179-1180`), yet takes the 6 `cone_*` options and `g0_reference`. Its Armijo loop does
  50 halvings where `newton_cg`'s does 40.
- `adam` on a manifold geometry runs with a `RuntimeWarning` ("ill-advised and unsupported",
  `optimizers.py:248-255`). Refusing it, a structural error, would also remove the reason given for
  `_ragged_minimal`.
- `mc_sgd` and `adam` are lean: 19 and 17 code lines plus their 6–8-line step kernels. They are good.

### J18. Nomenclature (4; high)

- **Decision IDs.** About 60 references in code to dev decision IDs:
  - `optimizers.py`: 24 (`D9` ×7, `O-7`, `O-21`, `O-29`, `O-30`, `P15`, `P16`, `TARGET_DECISIONS 8.3/8.4`, "graded messages");
  - `fitting.py`: 19 (`B0`–`B12`, `E1`–`E5`, `D5`, `D6`, `O-5`);
  - `optimizer_display.py`: 8.

  A reader cannot resolve them without `dev/`.
- **Two vocabularies for one model.** Backend `hvp`, `curvature_hvp`, `objective` against frontend
  `hessian`, `gn_hessian`, `curvature_hessian`, `objective_value`.
- **Words a reader must learn in this area alone:** held, centers, companion, geometry aux / `geom_aux` /
  `aux`, point route / frame route, policy a, seam, zero-point frame, cone, padded start, aligned padded
  frame, countable, tracking, switch, forcing term, reference kinds.

### J19. Stale documentation as an indicator (other; high)

- Frontend `newton_cg` docstring (`optimizers.py:542-545`) lists the phases `frame, sweep, companion, residual, curvature`. `PhaseSeconds` has `frame, oracle, companion, curvature` (`optimizers.py:1480-1492`).
- `docs/fitting_and_optimization.md` §1 and §3 (lines 19, 254-329) describe `SamplingKind`, `Problem` and `least_squares_problem`. None of these exist. HANDOFF says the prose awaits P19.
- These show how fast this area's surface has moved. Three descriptions of switch and timing (backend, frontend, guide) drift independently.

### Not a finding: the probe and apply rescale wrappers (3; low)

`fitting.py:505-680`: `probe_rescale_coordinates` and `apply_rescale_coordinates` are 167 lines with ~13
code. They check the form of the scales, then call the backend function of the same name. These belong to
the data-preparation lane; noted only as the "trivial function, long docstring" tell.

---

## 4. What is right and should stay

- **`LocalModel` as the local model.** It is `f`, `g`, `Hp`, `pᵀHp`, the curvature term, and the
  retraction: a direct match to `m(p) = f + ⟨g,p⟩ + ½⟨p,Hp⟩`. Its "one build query, then `held`" reuse is
  the frame-sweep reuse that makes CG matvecs cheap. The backend class is ~70 code lines and readable.
- **The Oracle seam.** One `query(frame, batch, want, ..., held)`, the only entry to the sampling engine.
  An optimizer truly knows nothing of what is fitted (`LeastSquaresOracle.query` is 63 code lines). It
  pays: one optimizer serves probe, apply and entries at every jet shape, on four geometries and two layers.
- **The exact Hessian's structure.** `hvp = Π[JᵀMJΠp + Lᵀ(K_{AᵀMr} − K_{grad f})LΠp]`
  (`optimizers.py:398-428`). It reads as the Absil–Mahony–Trumpf formula, the `JtJp` and `Kp` queries are
  fused into one engine call, and the corewise case degenerates to identities.
- **Steihaug-Toint CG** (`:1354-1444`). Branch-free and module-level, with state-carried tolerances, which
  is a correctness requirement under `lax.while_loop`. The same body runs eager and compiled.
- **`mc_sgd`, `adam`, `flat_draw` and `batch.take`.** Small and math-shaped; the draw stays outside the
  compiled kernel. `minibatch_scale` in the data metric is the right place for `n/b`.
- **The regularizer.** Four methods, 98 lines; a term of the objective, not a Hessian damping, so every
  optimizer sees it.
- **D9, the point-route acceptance.** Comparing the trial's objective with the current point's computed
  the same way is numerical stability near the objective floor, not bitwise-ness. Keep it.
- **The structural minimal-rank guard on the uniform geometry** (J14), with clearer wording.
- **Value-hashed compilation keys** in principle (J16): repeated calls at one structure do not recompile.
- **Geometry as a bundle, not a flag** (`MANIFOLD ⟺ Π`). It makes mixing a gauged gradient with an
  ungauged Hessian unrepresentable.

## 5. Themes

1. **The solver absorbed its research.** Timing, the switch, the zero and cone references, and the
   padded start came from the maintainer's studies (T3Polynomial `g01`–`g05`, `w03`, `w05`; its
   `cone.py` says "retired ... successors in T3Toolbox 2026.4.0"). They now live as keywords of
   `newton_cg`, members of the Geometry protocol, fields of `NewtonInfo`, segments of the display, and
   ~600 lines of the user guide. *Principle to put to Nick:* the algorithm takes the mathematical inputs
   (start point and frame, Hessian mode, stop scale, forcing). Policies that choose those inputs, and
   instruments that observe the run, are functions or callbacks composed outside it.
2. **Each concept exists twice.** Geometry (5 frontend + 4 backend classes), batch (2), local model (2),
   the `newton_cg` signature and docstring (2), the corewise frame (2 forms). *Principle:* one object per
   mathematical thing; the frontend adds types and checks to it rather than mirroring it.
3. **Compatibility with earlier text and protocols** (2iii): old call forms, old member returns,
   byte-identical display lines, the "2026.5.0 table". *Principle (Nick already stated it):* none of this
   is required.
4. **Gauge-dependent numbers pinned by construction** (2iv). The zero-point reference is evaluated at an
   arbitrary frame, made identical on both layers so the reference agrees. *Principle:* where a quantity
   depends on a gauge choice, prefer a gauge-free one, or let the caller supply it, over machinery that
   fixes the gauge everywhere.
5. **Documentation volume flags the code's weight.** The features that cost most in code (switch,
   timing, references) are those explained three times.

## 6. Not determined

- **How much T3Polynomial depends on `padded_from`, `cone`, `switch` and `timing` today,** and whether
  they would move there. I grepped its sources (last commit 2026-11-14), not its runs.
- **Whether the 'zero' default reference matters for convergence behaviour** in rank continuation, as
  opposed to a warm start or a supplied scale. That needs the T3Polynomial g0 studies or a run.
- **The actual performance contribution of the eager-jax phases** under `use_jit`, on GPU and on the
  maintainer's sizes. I relied on the docstring's laptop numbers.
- **Reading depth.** I did not read the sampling engine, `padded_frames` / `uniform_padded_frames`, the
  frontend uniform geometries in detail, or the tests' internals beyond class lists and line counts.
- **Whether a single batch class with a static `mode_sizes` field (J8)** keeps every frontend check.
  Plausible but unverified.
- **Whether storing uniform masks as integer ranks (J16)** is compatible with stacked (per-element) ranks
  and the SVD-prefix mask contract. Prefix masks suggest yes; not checked.
