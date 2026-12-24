# Scout 03: the optimization loop as it is today (branch `graded-messages`, 2026-12-23)

Read from code; "(run)" = counted by `scout/scripts/s03*.py` on tiny problems (d = 3, W = 30, ranks 2 to 3); counts
only, no timings. "(inf.)" = inferred, not run.
Files: `bopt` = `t3toolbox/backend/optimization/optimizers.py`, `bfit` = `.../optimization/fitting.py`, `bgeo` =
`.../optimization/geometry.py`, `sv` = `backend/sampling/sampling_variables.py`, `fopt` = `t3toolbox/optimizers.py`,
`ffit` = `t3toolbox/fitting.py`.

## 1. The optimizers and what each event asks of the engine

Four optimizers in `bopt`, each with a thin adapter in `fopt`: `gradient_descent` (359, eager only), `mc_sgd` (444),
`adam` (509), `newton_cg` (1292). All refuse a stacked point (`_NO_STACK`, 70): no `C`; CG has no `K`. Every engine
call goes through `bfit.fit_variables` (426), the one call site of `sv.sampling_variables` (`bfit` 541-543).

**The hold list** is `_HOLD_LIST = ('xi', 'mu', 'nu', 'eta', 'r')`, `bfit` 98. `fit_variables` adds to `want` the names
of that list the call computes anyway (`computed_names`, a pure query) and returns them as a `HeldVariables`. Only the
model's build keeps it (`LocalModel.held`); every other caller discards it. What a build holds (run): probe
`xi mu nu eta r`; apply and entries `xi mu r`.

**Sweeps per call** (run, `s03e`: rows of the engine's closure whose driver is `left`/`right`; per-site maps not counted):

| Call (`want`; held passed) | probe | apply, entries |
|---|---|---|
| build GN (`f`; none) | 2 (`mu nu`) | 1 (`mu`) |
| build exact (`f, g`; none) | 4 | 2 |
| gradient (`g`; hold list) | 2 (`mu_tilde nu_tilde`) | 1 |
| GN product (`JtJp`; hold list, `coordinates`) | 4 | 2 |
| exact product (`JtJp, Kp`, one call; hold list, `coordinates` + `core_directions`) | 11 | 5 |
| `Jp_norm_sq` (hold list) | 2 | 1 |
| `Kp` alone (hold list) | 7 | 3 |
| `f, y_norm_sq` (f_resolution; hold list) | 0 | 0 |
| `f` at a trial point, raw cores (none) | 2 | 1 |
| `g` at the zero-point frame (none) | 4 | 2 |

**`newton_cg`: event -> engine calls** (`bopt` lines; calls confirmed by `s03_engine_calls.py`):

| Event | Where | Engine call | Held from before | Recomputed |
|---|---|---|---|---|
| Run start, once | 1609 `_scored`; 1610 -> `_zero_reference_gnorm` 287 | `f` at the point as raw cores; `g` at the canonical zero frame | nothing | both whole; outputs' hold-list arrays discarded |
| New point (row 0, and after each accepted step) | 1596 `_local_model_phases` (`bfit` 965) | GN: `f`. Exact and switch: `f, g` | nothing | the plain sweeps and `r`; they become `lm.held` |
| Gradient, GN mode | 1602 -> `LocalModel.gradient` (`bfit` 712) | `g` | hold list | transposed sweeps; not kept |
| First trust-region step | 1651 `_initial_radius` | `Jp_norm_sq` | hold list | |
| **Each CG iteration** | `_cg_body` 640: `riesz(hvp(riesz(d)))` | GN: `JtJp`. Exact: `JtJp, Kp` | hold list | every dot sweep; in exact mode also sweeps that do not depend on `p` (probe: `mu_tilde`, `nu_L`, `nu_L_tilde`, plus `w_tilde`, `xi_tilde`; apply: `nu_L_tilde`) |
| After CG ("forms") | 1672-1678 | GN: `Jp_norm_sq`. Exact: `Kp`, then `Jp_norm_sq` (two calls) | hold list | `J p` again; CG's own products are not reused |
| Each trial point (Armijo: up to 40; trust region: 1) | 1688/1709 `lm.retract`; 1690/1711 `_scored` | `f` at raw cores ("policy a") | nothing | a full plain forward; its `xi mu nu eta r` are thrown away, and the next build repeats them at the frame of the same point |
| Trust-region rejection | 1724 `_objective_resolution` | `f, y_norm_sq` | hold list | no sweep. `lm`, `g`, `scored` kept; CG restarts from `p = 0` at the smaller radius |
| Switch mode, tracked row | 1739 | `Kp` on the exact build | hold list | 7 / 3 sweeps |
| Display row (`verbose`) | `optimizer_display.py` 648, 655 | own batch: `r_block_norm_sq`; validation batch: the same with no held | own: hold list (no sweep) | validation: one full forward per row, eager |

Sweeps per accepted Newton step with `k` CG iterations, no backtracking (from the tables): probe GN `8 + 4k`, probe exact
`15 + 11k`; apply GN `4 + 2k`, exact `7 + 5k`.

**Other optimizers** (run):

| Optimizer | Per step | Engine calls per step | Periodic |
|---|---|---|---|
| `mc_sgd` | host: `draw(rng)`; kernel `_mc_sgd_step` (178): model built afresh, `riesz`, Cauchy length, retract | `f`; `g`; `Jp_norm_sq` (3) | every `check_every` = 25 steps: full-batch `point_objective`, eager, `float()` |
| `adam` | host: draw, schedule; kernel `_adam_step` (206) | `f`; `g` (2) | every 50 steps: full-batch `point_objective` |
| `gradient_descent` | build, `g`, `Jp_norm_sq`; Armijo trials (up to 50), each retract + `point_objective` | 3 + 1 per trial | reference `g` once |

Nothing is held across draws; a minibatch model is rebuilt every step.

## 2. Compilation

**Every place jit or a lax loop is applied** (grep of `t3toolbox/`):

| Site | Unit compiled | Static (hashed) | Traced |
|---|---|---|---|
| `_jitted(_cg_core, (4,))`, `bopt` 733 | one whole CG solve: `riesz` of the right side, then `lax.while_loop` (`xwhile`, `base/common.py` 365) whose body has 2 `riesz`, 1 `hvp`, 5 `inner` | the `use_jit` flag; through the `LocalModel` pytree's aux (`bfit` 1142-1157): geometry (value-hashed fields), regularizer (frozen dataclass), `StaticSkeleton` (tree shape, shape ints, host bool masks by content); batch class and `order`; filled `held` slots; presence of the curvature state | every array leaf: batch sample, `y`, weights (so `W`), frame, centers, held, `f`, curvature data; `rhs`; `tol`, `maxiter`, `radius` (Python scalars) |
| `_jitted(_mc_sgd_step, (0, 1))`, 492 | the whole step: build (orthogonalization + `f`), `g`, `riesz`, `Jp_norm_sq`, retract | geometry, regularizer | cores, drawn batch, `gamma` |
| `_jitted(_adam_step, (0, 1))`, 554 | build, `g`, `riesz`, moments, retract | same | cores, `m`, `v`, batch, `gamma`, `lr_t`, `t`, betas, `eps` |
| `augmented_start(use_jit=)`: ragged `_jitted(tv_align_augmented_frame, _STEP_STATICS)` (`algebra/augmented_frames.py` 1076); uniform `_jitted(_ufv_aligned_loop_kernel, (2,3,4,5))` (`uniform_augmented_frames.py` 1312) | ragged: one pass's step, with the `g` query (`project`) outside it, eager (`_aligning_pass`, 1001-1002); uniform: the whole loop, the `g` query of each pass included | ragged: old and output ranks, sharing, which stores a pass updates (so several programs per level, inf.); uniform: skeleton, `project` (stable through `lru_cache` per sharing, `bfit` 1295), schedule | frame, hint (batch, old centers), `tol` |
| The engine on uniform jax | each sweep and site row is a real `lax.scan` even outside jit (`get_backend`, `common.py` 335) | scan bodies from `lru_cache`d factories | |

`_jitted` (`bopt` 150) is `functools.lru_cache(maxsize=None)` on `(function, static_argnums)`: module level, process
wide, never evicted; no per-geometry or per-model cache. Bodies are module-level and closure-free; tolerances ride in
the loop state (comment at 570-582).

**Everything else in `newton_cg` is host-driven and eager, also with `use_jit=True`**: the build, the gradient, the
zero reference, the retraction, every trial objective, the forms, the display. The phases are written so that each
could be one program (comment, `bopt` 165-167); only CG is. The build and the retraction do compile inside
`_mc_sgd_step` on both layers (run).

**Counts** (run; XLA compiles from `jax.monitoring`):

| Run (`use_jit=True`, d = 3) | CG programs added | XLA compiles in the run | Engine calls traced / eager |
|---|---|---|---|
| ragged, rank 2, first | 1 | 188 | 1 / 14 |
| same structure again (new geometry, batch, model objects) | 0 | 0 | 0 / 14 |
| other `gtol_rel`, `cg_maxiter`, forcing power | 0 | 0 | 0 / 22 |
| ragged, rank 3 | 1 | 174 | 1 / 14 |
| `hessian='exact'` | 1 | 65 | 1 / 15 |
| `hessian='switch'` after both exist | 0 | 1 | 0 / 18 |
| `IdentityRegularizer(1e-3)`, then `(2e-3)` | 1 each | 1 each | |
| `W` = 31 instead of 30 | 1 | 33 | |
| uniform, first | 1 | 325 | 1 / 14 |
| uniform, new ranks at the **same padded widths** | 1 | 35 | |
| uniform, ranks seen before | 0 | 0 | |
| `mc_sgd`, new `batch_size` | 1 step program | 2-3 | 3 traced per program |

So one rank level under `use_jit` creates **one CG program** (two with `'switch'`) plus, for the eager phases, a few
hundred single-operation programs keyed by shape. On the uniform layer padded widths held fixed across levels save
most of those small programs (35 instead of about 300) but not the CG program.

**What recompiles the CG program**

| Change | Recompiles? |
|---|---|
| New Newton iteration, new frame, rebuilt `LocalModel`, a second call with equal structure | no (aux hashed by value) |
| `tol`, `maxiter`, trust radius | no (traced) |
| Ranks: ragged shapes; uniform mask content, even at the same padded widths | yes |
| `W` (the batch's leaf shapes); dtype (inf.) | yes |
| Gauss-Newton vs exact (presence of the curvature state) | yes, one program each; the switch's Gauss-Newton view reuses the Gauss-Newton program |
| Regularizer present or not; **a new regularizer strength** (a field, so a compiled constant) | yes |
| Weights or `misfit_scale` `None` vs given (tree structure) | yes (inf.) |
| `K` | not applicable: CG has one direction |

**Ragged under jit** works on every `use_jit` path: the key is the array shapes (ranks are shapes). The engine's ragged
drivers are Python loops over the `d` sites, which unroll into the program (inf.: its size grows with `d`).

## 3. Rank continuation

The library has no continuation driver; the loop is the user's (`docs/rank_continuation.md`;
`examples/fit_varied_rank_tensor_newton_cg.py`, `fit_hilbert_uniform_newton_cg.py`). It offers
`TuckerTensorTrain.continuation_ranks` (`tucker_tensor_train.py` 5282: a T3-SVD, then `backend/algebra/ranks.py` 449),
`resize` (zero padding), `augmented_start` (`ffit` 1345 -> `bfit` 1315) and `newton_cg(start_base_point=)`. The first
two are ragged only; a uniform fit round-trips per level.

Per level, in order:

| Step | Work | Scales with |
|---|---|---|
| user: `to_t3`, `continuation_ranks`, `resize`, `from_t3` | host T3-SVD; padding. `from_t3` pads to the level's largest ranks unless `n=`, `r=` are given, so every shape changes per level by default | ranks |
| optional `augmented_start` | up to `ALIGN_MAX_PASSES` = 10 passes, each one `g` query on the full batch (7 passes in the run) | `W` |
| `fopt.newton_cg` -> `ffit.prepare_fit` (1205) | parse the batch against `x0`; tie factors; `_minimal` (integer check, T3-SVD only if not minimal); safe-mode checks of a given start; uniform: `UniformManifoldGeometryOps.from_point`, one extra orthogonalization for the masks | ranks |
| `_prepare_jit_inputs` (`bopt` 95) | `jnp.asarray` of `x0` and every batch array, on each call unless the batch is already jax | `W` |
| `bopt.newton_cg` row 0 | build, `_scored`, zero reference; first-use compiles | `W` |

Each level decides afresh (no state carried between calls: reference, switch count, trust radius).

## 4. Data flow

- **A batch** is one frozen dataclass per kind (`bfit` 190-345): `ProbeBatch(order, sample, y, block_weight=,
  full_weight=)`, `ApplyBatch`, `EntriesBatch(sample, y, ...)`. It validates its shapes when made. It is a jax pytree
  with `order` as aux and the rest as leaves (362-376). Frontend twins (`ffit` 143-505) hold `PackedVectors` and hand
  over `.data`. A batch carries no plan, no device, no chunk information.
- **It enters the model** as the `batch` field of `LocalModel` (`bfit` 653); `fit_variables` unpacks kind, order,
  sample, `y` and the weights into the engine call.
- **`W`** is read from shapes only (`batch.validate()['W']`, `n_measurements = prod(W)`, 131). It is a group of axes
  and may have several; nothing in the optimizers assumes one.
- **Minibatches** (`flat_draw`, 1102): per step `rng.choice(n, b, replace=False)` on the host, then `batch.take` (136):
  flatten `W`, gather the sample, `y` and a per-sample full weight, on device if the batch is jax, outside the compiled
  step. Each draw validates the batch twice (`take`, then the new batch's constructor). `gamma = n / b`. A user `draw`
  replaces all of it.
- **Chunking**: none. The only remnants are two comments (`common.py` 322, `bopt` 581). **Sharding, device placement**:
  none in the optimization or sampling layers. `contractions.py` (44-51, 136) states that every group axis is shardable,
  with `tests/test_contractions_sharding.py`.

`data_preparation.py`: pure functions a user calls before fitting, on the ragged form; no optimizer calls them. Block
norms of the data (`*_data_block_norms`), `equalizing_weight` (a block weight from them), `*_rescale_direction` (the
same tensor, another loss), `*_rescale_modes` with `t3_unscale_modes` / `ut3_unscale_modes` (a change of unknowns).
Each is one pass over the data.

`packing.py`: per-mode objects between the ragged form (`d` arrays) and the uniform form (one array, mode axis first,
edge zero-padded to `N`): `pack_vectors`, `unpack_vectors`, `pack_index`, `unpack_index`, `form_of`.
`uniform_fitting.pack_batch` packs a batch once. Packed probe data cost `d * W * N_max`; ragged, `W * sum(N_i)`.

## 5. The path a `plan=` would travel

```
fopt.newton_cg(geometry, batch, x0, ...)                       fopt 368 (explicit keywords, no **kwargs)
  ffit.prepare_fit -> prepare_batch, _minimal, backend_geometry   ffit 1205, 1078, 1014
  bopt._prepare_jit_inputs; bdisp.make_newton_display(run_batch, val_batch)
  bopt.newton_cg(geom, batch, x0_cores, regularizer, ...)       bopt 1292
    bfit._local_model_phases(geom, batch, x, ...) -> LocalModel(geom, batch, frame, centers, held, f, ...)
    LocalModel.gradient / hvp / gn_quadratic / curvature_quadratic   bfit 712-856
    _cg_solve -> _jitted(_cg_core) -> xwhile(_cg_cond, _cg_body) -> lm.hvp
    bfit._scored -> _point_objective_parts(geom, batch, x, regularizer)   bfit 1081, 1061 (no model)
    _zero_reference_gnorm(geom, batch, frame0, centers0); _objective_resolution(lm, ...)
      all -> bfit.fit_variables(frame, batch, want, centers=, coordinates=, core_directions=, held=)   bfit 426
           -> sv.computed_names(...); sv.sampling_variables(kind, frame, sample, want, order=, y=, ..., held=)
```

`fit_variables` has 18 call sites, all in the optimization layer: 7 in `LocalModel`'s methods, 2 in the build, 1 in
`_point_objective_parts`, 1 each in `_zero_reference_gnorm`, `_objective_resolution` and the augmented start's
`project` (`bfit` 1310), 5 in the display. Neither `fit_variables` nor `sampling_variables` has a `plan` parameter
today. The two objects that reach every one of those sites are the **batch** (always an argument) and, where a model
exists, the **`LocalModel`**. The trial objective and the zero reference have a batch and no model; the display's
validation pass uses the model's frame with another batch.

| Object | Frozen dataclass? | Role in a compile key |
|---|---|---|
| `bgeo.GeometryOps` subclasses (274, 307, 791, 1219, 1983) | yes, `ValueHashedFields` | aux of `LocalModel`; static argument of the stochastic steps. Uniform ones hold `shape`, `masks`, `coordinate_masks`, `groups` |
| `IdentityRegularizer` (`regularization.py` 102) | yes | aux / static: `strength` is compiled in |
| Batches | yes, unhashable | class and `order` are aux; arrays are leaves |
| `sv.HeldVariables` (1114) | yes, unhashable | filled slot names are aux |
| `bfit.LocalModel` (601), `CurvatureState`, `ManifoldCurvatureData` | yes | pytrees; aux = (geometry, regularizer, skeleton) |

## 6. Non-engine work inside the loop

None of it scales with `W`; all of it runs eagerly in `newton_cg` (compiled only where it sits inside CG or a
stochastic step).

| Work | When | Compiled? |
|---|---|---|
| `geom.base_point`: orthogonalization, frame + centers | each new point | no |
| `geom.riesz` (gauge projection) | once per new point (twice in exact mode), once for the right side, **twice per CG iteration** (`bopt` 640), once for `p`, once for the first radius | inside CG: yes |
| `geom.inner` | 5 per CG iteration, a few per row | inside CG: yes |
| `geom.retract` (doubled-rank embedding + truncating T3-SVD) | each trial | no |
| `geom.precompute` (shared geometries only), `curvature_precompute` (exact: lift factors, smallest singular value) | each build | no |
| `lift`, `tangential_curvature`, `lift_transpose` (exact) | each CG iteration, each curvature form | inside CG: yes |
| `geom.point_norm_sq(x)` for the `step_rel` diagnostic (1748): ragged a left orthogonalization; uniform a full `base_point` (`bgeo` 1612-1623) | every row; also each trial with a regularizer | no |
| `match_types` at the top of every geometry method, of `fit_variables`' engine call, of `take` | every call when eager (about 10 parses per eager CG iteration at d = 4, run); once at trace time under jit | host |

## 7. Uniform against ragged, in the loop

| | Ragged | Uniform |
|---|---|---|
| State | tuples of `d` arrays | bare supercore pair; the geometry holds shape and masks, built from `x0` per call |
| Engine drivers | Python loops over sites (unrolled under jit) | `lax.scan` / map over the mode axis, also when "eager" |
| Masking | none | the engine masks its inputs and every held variable at each call (`sv` step 4), inside the CG body too |
| Compile key | shapes | padded shapes and mask content |
| Start | minimal ranks (frontend reduces) | minimal ranks and prefix masks required by `from_point`; `uniform_minimal` |
| `inner` | plain dot | masked dot; coordinate masks rederived from the frame's masks per call (host) |
| Batch | `d` arrays per member | packed once by the user; probe data padded to `N` |

## 8. Easy to miss

1. **With `use_jit=True` everything but the Hessian products is still eager**: a 3-row run made 14 host-driven
   engine calls around 4 CG iterations inside the one compiled program.
2. **The plain forward runs twice at every accepted point**: once at raw cores for the trial objective, once at the
   frame for the build. Policies (b) and (c) of the notes are not built.
3. **Exact mode recomputes sweeps that do not depend on `p` at every CG iteration**: 3 of 11 sweeps for probes, 1 of 5
   for apply, because they are not on the hold list.
4. **`pHp` costs 1 or 2 more engine calls after CG** (9 sweeps for exact probes).
5. **Peak resident data** (inf., from the `HeldVariables` shape table): the batch, the model's hold list (for probes
   `r` is as large as `y`), and during a trial a second complete forward set.
6. **A regularizer's strength is a compile key**, so a schedule of strengths over levels recompiles CG each time.
7. **Blocking scalar reads**: about 10 to 14 `float()/int()/bool()` per Newton row (`bopt` 1604, 1659, 1664, 1675-1679,
   1748, `_scored`); none per CG iteration under jit; one per CG iteration when eager (`bool(cond)`).
8. **The validation batch is not moved to jax** by the frontend under `use_jit` (`fopt` 782-793 convert only the run's
   batch), so each display row would transfer it again (inf., read not run).
9. **`NewtonInfo` hands the callback `lm`** (with the `W`-sized held arrays) and `x_cores` each row; a callback that
   keeps rows keeps them.
10. **`uniform_minimal` changed the padded widths** in one run: a start padded to `n = r = 4` at non-minimal ranks came
    back at `n = 3, r = 2`, though its docstring says the padded widths are kept (`bfit` 1266).
11. **A measurement hook exists**: `newton_cg(timing=True)` splits each row by phase with jax's compile wait per phase
    (`_PhaseClock`, `bopt` 850; `docs/fitting_and_optimization.md` 4.13).
12. No closure is rebuilt per iteration and no Python loop over `K` or `C` exists in the optimizers.

## 9. `jit_recompile_scout.md` (2026-12-04) against today

Its rule holds (run, for the CG program): equal masks reuse, new mask content recompiles at the same padded widths, new
values never do. Two amendments. Its file references are stale (`uniform_frame_variations_format.py`,
`uniform_manifold.py`, `backend/common.py`, `UT3Variations` are gone; see `uniform_tangent_vectors.py`, `manifold.py`,
`backend/base/common.py`). "Padding saves no compile at a rank change" is true of jitted functions and of CG, but the
eager phases' per-operation programs are keyed by shape and are reused (35 compiles against about 300).

## Not checked

- Anything at scale or on a GPU; all counts are from d = 3 or 4, `W` <= 40, probe kind (the sweep table also covers
  apply and entries through the engine's closure, not through runs).
- Engine internals (which rows are scans or maps, what XLA hoists out of the CG loop body), contraction ordering:
  other scouts.
- `augmented_start`'s compile counts under `use_jit` (its jit sites were read, not run).
- dtype, weights and `misfit_scale` as recompile triggers (inferred from the pytree structure).
- The validation-batch transfer (item 8) and the memory statement (item 5): read, not measured.
- Shared geometries, the corewise geometries under jit, jets (`order != ()`), stacked `local_model` use, jax 0.4.30.
- `tests/`: only that `tests/test_dispatch.py` asserts `_cache_size()` for `_cg_core`; not what it covers.
- Item 10 was seen once and not traced to its cause.
