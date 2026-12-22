# Survey 06: the plan of Part 1 (`dev/graded_messages/PART1_PLAN.md`)

Surveyed: `dev/graded_messages/PART1_PLAN.md` (2,818 lines), read whole on 2026-12-05, cited below as **PLAN** with
line numbers (`PLAN:1310-1315`). Where the plan's names have since changed, I checked the code on the branch head
(`graded-messages`, last commit `ae7db51d`) and say so, marked **[now: ...]**. Commit hashes come from the plan or
from `git log main..graded-messages` (marked "git").

**Vocabulary** (the plan's private terms, defined once):

- **slice**: one reviewed, committed unit of work (P0 to P20, with P4a to P4d inserted). Built by an *implementer*
  agent, checked by a *reviewer* agent, committed by *Claude* (the orchestrator session).
- **jet**: a polynomial in `s_1 ... s_m` truncated to a box; stored as Taylor coefficients on `m` leading axes.
  **jet shape** = `order = (n_1, ..., n_m)`, a tuple of maximum orders (`()` = no jets). **jet sizes** = the sizes of
  an array's jet axes; a full jet has `F = (n_1+1, ..., n_m+1)`. **input jet**: the sample `ww[i]` itself is a jet
  (`J_in_i + W + (N_i,)`); there is no separate direction `pp`.
- **dual jet**: a jet multiplied by the squared weight and flipped on every jet axis, so that the weighted pairing of
  two jets is the corner coefficient of their product.
- **groups**: `J` jet axes [now `P`], `W` sample stack, `K` direction (tangent) stack, `C` base-point stack.
- **kinds**: `probe`, `apply`, `entries`, the three sampling operations. **call type**: *manifold* (a frame of four
  stores `D, U, L, R` plus variations `V, H`) or *corewise* (a point's raw cores `(B, G)`).
- **sampling variables / grades**: the messages the engine computes: plain (`xi, mu, nu, eta, z`), tilde (the
  adjoint sweep seeded by the residual), dot (forward derivative), tilde-dot (second order, `Kp`).
- **engine**: `sampling_variables`, one function computing any sampling variable from a declared graph.
- **held variables**: values handed back to the engine so it does not recompute them (`HeldVariables`).
- **reference module**: `backend/sampling_definitions.py`, slow dense definitions of every variable, the test oracle.
- **centers** `(Vc, Hc)`: the second result of `t3_orthogonal_representations` (the point's own coordinates in its
  frame); the engine takes `Vc` to compute `z` without the `D` route.
- **oracle / batch**: the fitting layer's access to data: an `Oracle` answers `query(frame, batch, want, ...)`;
  `LeastSquaresOracle` is the built-in one, `LeastSquaresBatch` its data.
- **bridge**: a temporary test comparing new outputs with the old kernels. **translation**: temporary code letting
  the frontend optimizers accept the 2026.5.0 call form between P16 and P17.
- **O-n**: an open point of the plan, answered by the maintainer. **N-n**: a row of the plan's table of names.
  **entries 116 to 120**: rows of `REVIEW_DECISIONS.md` (the jet-group change). **rows like 2.9, 5.3**: rows of
  `TARGET_DECISIONS.md`, the authority the plan cites (PLAN:48-53).

---

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
| --- | --- | --- | --- | --- |
| `dev/graded_messages/PART1_PLAN.md` | Implementation plan of Part 1: end state, slices P0 to P20, tests, docs, answered open points | 2026-11-16 to 2026-11-21 (last edited in P16's commit `eb4d5732`) | LIVE for P17, P18, P19 (with stale names, section 7); RECORD for P0 to P16 and P20 | FOLD |

Folders: none assigned. The plan points at many files outside my set: `TARGET_DECISIONS.md`, `REVIEW_DECISIONS.md`,
`SAMPLE_VARIABLES.md`, `reviews/jet_group_plan/ACCOUNT.md`, `implementation/PLAN_UPDATE_corewise.md`,
`implementation/P6_DESIGN_NOTE.md` to `P12_DESIGN_REVIEW.md`, `scripts/review/*.py`.

---

## 2. What was done

**The plan itself** (git history of the file):
- 2026-11-16: drafts r3, r4 with reviewer rounds 2 and 3 (`f6910c8b`, `bbea6379`); final draft agreed by the
  reviewer in round 4 (`fe4be4d9`); names settled except N16 (`f68699e6`); N16 decided, ambient transposes' sum flag
  (`a909790d`); open points answered in five commits (`c2c4e222` to `be3b3dae`, log entries 100 to 107); "complete,
  awaiting sign-off" (`9d070e18`). Approved 21:16 (PLAN:3). Written against `a9c31b2` (PLAN:9-11).
- 2026-11-17: the generalized jet group (one jet group `J` of any number of axes, no `pp`, `order` a tuple) inserted
  as P4a to P4d; three drafts under the critic (`a69e497f`, `4f5b2b7e`, `60c354e4`), agreed (`0b93756b`), the
  maintainer's answers O-36 to O-47 folded in (`48a1af48`). Written against `ae3811d` (PLAN:13-18).
- 2026-11-19: signed off as a whole (`96196427`; PLAN:6-8).
- 2026-11-20: the corewise surface added at the second planned pause (`34b2aed6`, `f0d352dc`, `0710c3c6`;
  PLAN:20-34): corewise forward derivative, frontend methods for it and the corewise Hessian, the external-optimizer
  bridge, the `t3_corewise_frame` check-in.
- 2026-11-20/21: design-note amendments recorded in the slice texts (P5 to P16); last edit in P16's commit
  (P17's regularizer wording). Not touched by the M or K arcs.

**The slices built** (one or two lines each; the plan's own account, dates and hashes from git):

| Slice | Commit, date | What it put in the library |
| --- | --- | --- |
| P0 | `8b57bc1f`, 11-16 | Baseline: gate script, inventory of every reference to the old names, measured memory/time (PLAN:1310-1315) |
| P1 | `3fcfbe72`, 11-17 | `jet_contract` and `GroupLengths` in `backend/contractions.py`, with groups `T`, `A`; 41 strings; both forms `'scan'`/`'loop'` (PLAN:1317-1338). Rebuilt in P4a |
| P2 | `a38d1a3a`, 11-17 | `backend/sampling_definitions.py` (reference module); `dense_probe(T, ww, pp, order)`, new `dense_apply`, `dense_entries` (PLAN:1340-1368) |
| P3 | `625d3ba3`, 11-17 | `backend/jets.py` (dual jet, derivative conversions, checkers), `backend/data_preparation.py`, `ut3_unscale_coordinates`, `unscale_coordinates` methods, frontend reach in `t3toolbox/fitting.py` (PLAN:1370-1391) |
| P4 | `59917252`, 11-17 | Frame checkers without dense tensors: `fv_frame_consistency_residual` through the cores, `fv_centers_consistency_residual`, uniform twins; cached `T3Frame/UT3Frame.consistency_residual` (PLAN:1393-1407) |
| P4a | `45a92b1f`, 11-19 | `jet_contract` over one jet group `J` of any `m`; `GroupLengths(J, W, K, C)`; 29 strings; tests rebuilt (PLAN:1409-1476) |
| P4b | `d26f1d4c`, 11-19 | `affine_jet`, `index_to_one_hot`; dense functions take input jets; `dense_entries(T, index)` loses jets (PLAN:1478-1519) |
| P4c | `5a102126`, 11-19 | Reference module in several jet variables (DFT on a grid of roots of unity) (PLAN:1521-1541) |
| P4d | `53d525fb`, 11-19 | `jets`/`data_preparation` in the jet shape (flip every axis, multi-index factorials); `pp` validators removed; helpers at top level (PLAN:1543-1573) |
| P5 | `9a94b887`, 11-20 | Engine A: `sampling_steps.py`, `sampling_variables.py`, `HeldVariables`; probe plain grade (PLAN:1575-1600) |
| P6 | `3cae91e5`, 11-20 | Engine B: tilde grade, `g`; bridge test; generic twin (PLAN:1602-1634) |
| P7 | `2aee3c1d`, 11-20 | Engine C: frame-form dots, `Jp`, `Jp_norm_sq`, `JtJp` via private `_Jp.` twins (PLAN:1636-1654) |
| P8 | `c0bae86b`, 11-20 | Engine D: raw dots, tilde-dot, `Kp`; corewise call graph derived at import (PLAN:1656-1689) |
| P9a, P9b | `81e1174a`, `9c8bab25`, 11-20 | Engine E: apply, then entries (scatter-add for `V`) (PLAN:1691-1723) |
| P10 | `fcb20bcd`, 11-20 | Engine F: stacks `W`, `K`, `C`; `sum_over_samples=False` (six unsummed readout strings); dtype rule; `_check_stacks` (PLAN:1725-1761) |
| P11 | `e34f7ca7`, 11-20 | Engine G: uniform layout, masks on entry/exit, `len_J` on `pack_vectors`; sharding over `W`. Closes the additive phase (PLAN:1763-1824) |
| P12a, P12b | `5905b733` 11-20, `df7422eb` 11-21 | Backend sampling functions on the engine with merged signatures; uniform twins; corewise tangent (new); Hessian's `sum_over_samples` (PLAN:1826-1939) |
| P13a, P13b | `986247bb`, `d1a4335c`, 11-21 | Frontend methods merged; corewise tangent/Hessian methods; 24 `*_derivatives` methods removed; `docs/chunking.md` removed (PLAN:1941-2014) |
| P14 | `ea20b9b0`, 11-21 | `LeastSquaresOracle`, `LeastSquaresBatch`, `Oracle` protocol, `pack_batch` (additive) (PLAN:2016-2039) |
| P15 | `70489fe6`, 11-21 | Backend geometry `frame(x)` returns `(frame, centers)` (PLAN:2041-2061) |
| P14b | `959eb70b`, 11-21 | `computed_names` replaces the engine keyword `keep=`; `frame_shape` (committed after P15) |
| P16 | `eb4d5732`, 11-21 | The switch: corewise frame is the point; `LocalModel`/`local_model` on the oracle; optimizers take `(geometry, oracle, batch, x0)`; display with `error_table`; translation of the old call form; six model factories, `Problem`, `least_squares_problem` removed. Gate: 1,897 passed (90,942 subtests), 47 pages, 14 examples, Sphinx 0 warnings, slow tier (commit message, git) |
| P20 (as K0) | `282b46a9`, 11-25 | Moved to the front of the packing arc. `sampling_derivatives.py` and 161 old names deleted; 98 tests; suite 1,882 passed (commit message, git). The `t3_corewise_frame` check-in of section 10 was NOT part of it (section 5, item D) |

CI: draft PR #26 (`graded-messages` into `main`, opened 2026-11-19), runs both test legs, examples, docs on every
push (PLAN:2811-2812).

---

## 3. The design as it stands (the plan's account, with later renames marked)

### 3.1 Scope and the Part 1 / Part 2 split
- **Part 1 delivers what is computed; Part 2 its speed** (PLAN:59-73). Part 1 owes the right interface and correct
  results for jets in several variables, tested against definitions; it keeps today's cost in the cases the library
  uses (one jet variable; a full jet with a full or two-slot partner; block readouts).
- Part 1 computes as the library did: sweeps through `xscan`; map-type steps one site at a time (loop on ragged,
  `xmap` on uniform); `contract`'s default contraction order; no `plan` argument anywhere; no chunking (PLAN:75-89).
- **Given up until Part 2** (PLAN:91-103): memory (frontend `chunk_size` and `_wchunked_sum` gone, so a large jetted
  uniform jax fit uses more memory; T3Polynomial chunks today through `chunk_size='auto'`); speed of plain uniform
  map steps (one site at a time instead of all sites in one contraction); any benchmark.
- **"Part 1 is not released on its own. All work stays on `graded-messages` until Part 2 is done."** (PLAN:121).

### 3.2 Modules (end state, PLAN:129-154)
`backend/contractions.py` (`contract`, `jet_contract`, `GroupLengths`); `backend/sampling_variables.py` (engine,
`HeldVariables`, declared graphs, shape table); `backend/sampling_steps.py` (22 private steps, `__all__ = []`);
`backend/sampling_definitions.py` (reference, backend only); `backend/jets.py`; `backend/data_preparation.py`;
`probing.py`/`apply.py`/`entries.py` (one function per frontend method, calling the engine; ambient transposes and
dense functions keep their own code); `ut3_sampling.py`/`utv_sampling.py` (uniform twins); `backend/fitting.py`
(oracle, batch); `backend/uniform_fitting.py` (`pack_batch`, `uniform_minimal`); `backend/optimizers.py` (`Geometry`
and `Oracle` protocols, `LocalModel`, `local_model`, `point_objective`, the optimizers, `flat_draw`). Import rules:
acyclic backend; **no backend module imports `t3toolbox.safety`** (pinned in P3); `backend/optimizers.py` stays
T3-free (imports pinned to `common`, `regularization`, `corewise`). [now: also `backend/packing.py`, from the K arc,
holds `pack_vectors` and the sample/data/weight checkers.]

### 3.3 The data (PLAN:156-266)
- **Frame**: four structures, told by layout first (ragged if the first element is a tuple of cores) then by count:
  manifold ragged `(D, U, L, R)`, manifold uniform `(D, U, L, R, shape, masks)`, corewise ragged `(B, G)`, corewise
  uniform `(B_sc, G_sc, shape, masks)`. Names with a basis (`nu_L` ...) are refused on a corewise call (O-13).
- **Sample**: probe/apply `ww`, input jets `J_in_i + W + (N_i,)`, each mode with its own jet sizes; entries `index`
  [plan: integer `(d,) + W`; now: numpy's multi-index, `len=d`, `elm_shape=W`]. The line `w + s p` is
  `affine_jet(ww, pp)`. **`order` is never inferred from the sample** (entry 119): a forgotten `order` is invisible to
  shape checks (O-44). Entries has no jets.
- **Slots of an input jet are Taylor coefficients** (rows 2.1, 2.2); derivative data are converted first.
- **Data `y`** has the type of `z`, forward order; data known up to a total degree go in the box with weight zero on
  the unmeasured slots (entry 116). [now: `y` carries `C` explicitly.]
- **Weight**: exactly `(d,) + F` (probe), `F` (apply), `()` (entries); no bare vector, no broadcast; `None` = ones.
  [now: split into `block_weight` (that shape) and `full_weight` (per measured number); the data metric is
  `M = gamma * block_weight**2 * full_weight**2` (`backend/fitting.py:109-118`).]
- **Batch** `LeastSquaresBatch(sample, y, weight, minibatch_scale, drawn_indices)`, a pytree of leaves.
  [now: `LeastSquaresBatch(kind, order, sample, y, *, block_weight, full_weight, minibatch_scale, drawn_indices)`,
  `kind` and `order` static; a frontend class of the same name holds `PackedVectors`.]
- **Oracle**: a frozen value-hashed description with no arrays, fields `kind`, `order` (required, no default, O-44;
  `()` only for entries, O-46). [now: `LeastSquaresOracle()` has no fields; kind and order live on the batch.]
- **`held`**: what an oracle keeps at one frame; opaque to the optimizers; for the least-squares oracle a
  `HeldVariables`: a frozen dictionary-like record, one slot per public computed variable (amended 2026-11-20; the
  input `w` and private nodes are not slots), `with_values(...)` returns a new record, checks no shape, a pytree only
  where jax imports. Valid for one frame and one batch (P16, 2026-11-21).
- **`LocalModel`** fields: `geom`, `oracle`, `regularizer` (aux); `batch`, `frame`, `centers`, `held`, `f`,
  `geom_aux`, `curvature` (leaves). `sweep`, `residual`, `sample`, `kind`, `n_w` stop being fields; `model.residual`
  is read from `held`.

### 3.4 The engine (PLAN:268-383)
- `sampling_variables(kind, frame, sample, want, order=(), y=None, weight=None, variations=None,
  core_directions=None, Vc=None, sum_over_samples=True, held=None)` returns a tuple aligned with `want`.
- **It guarantees nothing beyond what it needs to run**: unknown kind/name, missing argument, entries with an order,
  held shapes, and (added in P7, P10, P11, P12) the structural agreement of the stacks `K`, `C`, `W` and of `d`/`N`.
  Nothing numerical; no safe mode.
- **A call**: (1) structural checks; (2) layout and call type from the frame; on uniform, every input masked once on
  entry with the masks of the object it is defined at (frame stores by their own masks; `V`, `H`, `Vc` by the
  frame's variation masks plus the `N` shape mask; `D_dot`, `L_dot` by the frame's `D`, `L` masks, never the point's;
  the sample's `N`; held variables by their table's masks; jet axes never masked); (3) closure of `want` over the
  declared graph minus held slots; (4) dtype: absorbing rule (jax over numpy, lowest float precision) over the
  inputs the closure reads or that are wanted (amended P5 by Claude); (5) sweeps through `xscan`, map steps one site
  at a time, each term one `jet_contract` call with the output's declared jet shape; `'loop'` on ragged, `'scan'` on
  uniform; (6) seed `r = z - y`, `w_tilde = dual jet of r`; (7) sums `f`, `r_block_sumsq`, `Jp_norm_sq`; (8) return,
  core-shaped outputs re-masked on exit.
- **Declared jet sizes**: inputs as given; leaves (`xi`, `xi_dot`, `xi_U_dot`) `min(J_in_i, F)`; every other array
  `F`; block sums the weight's shape; blocks, `f`, `Jp_norm_sq` none (PLAN:354-369).
- **The declared graph** is plain data, per `(kind, call)`, records `(name, step, reads, needs)`, each with its start
  value and `carries_K`; a test checks the docstring table against it row for row (PLAN:376-379; P6, P9).
- **Private twins** (`_Jp.<name>`) carry the `Jp`-seeded adjoint sweep for `JtJp` (P7); `_frame.` and `_raw.` nodes
  give `nu_L_dot`/`eta_D_dot` both forms, the public name being the raw form (O-12, P8); short nodes
  (`eta_tilde` top slots) let `V_tilde` read only what it needs (P6). The corewise graph is derived at import from the
  manifold one by dropping rows and renaming `variations` to `core_directions` (P8); entries derived from apply (P9).
- **The engine does not know** the geometry, the regularizer, any loss other than weighted least squares,
  derivative data, plans. It has no frontend entry.
- [now: `computed_names`, `frame_form`, `frame_shape`, `frame_stack_shape`, `frame_padded_width` are public in
  `sampling_variables`.]

### 3.5 `jet_contract` (PLAN:406-520)
- `jet_contract(subscripts, *operands, lens: GroupLengths, order, over_orders)`. **One behaviour**: each operand with
  `J` in its term is a polynomial on its own jet sizes, zero beyond them; without `J`, a constant. If the output has
  `J`, the result is the product truncated to the box `F`; if not, the single corner coefficient (a block readout).
  At `m = 0` it is exactly one `contract` call.
- Rules: slots beyond the box are not read; fewer slots means zeros; a size-1 jet axis is a variable not depended on;
  **a string with no jet operand raises at every `m`** (changed by Claude, 2026-11-19); the truncation is the
  caller's (the engine keeps entry 116's rule via its declared sizes).
- Checks (structural only): letters `J W K C` and lowercase; `J` leads its term; `GroupLengths` record; `len(order)
  == lens.J`; every operand's rank; jet axes ≥ 1 slot; `over_orders` valid.
- `GroupLengths(J, W, K, C)`: one record per graph node (the call's, or with `K = 0` for nodes without directions;
  amended at P5's design review). [now: field `P` for the jet count.]
- **Algorithm**: product: carrier = jet operand with most slots after clipping; partners taken one multi-index at a
  time. Readout: the two largest folded in one `contract` with the second flipped. `'scan'` scans a full partner
  through `xscan` only where `m = 1`; `m ≥ 2` loops under both forms (O-38). Nothing reshaped, so every sub-axis of
  `W`, `K`, `C` shards.
- 29 literal strings (from P1's 41), in `tests/_jet_contract_cases.py`; P6 added one readout string, P10 six unsummed
  readouts.

### 3.6 Backend surface (PLAN:385-984)
- **Jet helpers** (`backend/jets.py`): `affine_jet(ww, *directions)` (keeps the packed form when given packed);
  `index_to_one_hot(index, shape)` (default float, no dtype arg). Dual jets and derivative data take `kind` first
  (Nick, 2026-11-17 12:02). [now: split one function per kind: `probe_/apply_jet_to_dual_jet`,
  `probe_/apply_dual_jet_to_jet`, `probe_/apply_derivatives_to_taylor`, `probe_/apply_taylor_to_derivatives`,
  `derivative_block_weight_to_taylor`, `prepare_probe_/apply_derivative_data`, `probe_/apply/entries_data_metric`.]
- **Checkers** `check_sample`, `check_data`, `check_weight` (`jets`), called by the frontend, never by the backend.
  [now: in `backend/packing.py`: `check_vectors`, `check_index`, `check_*_data`, `check_*_full_weight`;
  `LeastSquaresBatch.check` in place of `oracle.check_batch`.]
- **Data preparation**: `data_block_norms`, `equalizing_weight(block_norms, floor=1e-6)`, `rescale_direction`
  (one length or one per jet variable, O-40), `rescale_coordinates` (one scale per coordinate, O-35),
  `t3_unscale_coordinates`, `ut3_unscale_coordinates`, `check_coordinate_scales`. [now: `probe_/apply_/entries_`
  variants of the kind-dependent ones.]
- **Dense functions** `dense_probe(T, ww, order=())`, `dense_apply(T, ww, order=())`, `dense_entries(T, index)`:
  the library's dense ground truth, explicit loops, never `jet_contract`.
- **Reference module**: one function per variable named as the variable (`sampling_definitions.mu`), built from
  subnetworks; jets by exact interpolation on a grid of roots of unity (`M_j = d (a_j - 1) + n_j + 1` nodes); `Kp` by
  finite differences on numpy, jax on jax. Ragged, small problems only.
- **Merged sampling functions** (rule N16: object first, then sample, then what is applied, then `order=()`, then
  `sum_over_samples=True`): `t3_probe(x, ww, order)`, `tv_probe(frame, variations, ww, order)`,
  `tv_probe_transpose(frame, ww, residual, order, sum_over_samples)`, `t3_probe_corewise_transpose(x, ww, residual,
  ...)`, `t3_probe_corewise_hessian(x, ww, residual, core_directions, ...)`, new `t3_probe_corewise_tangent(x, ww,
  core_directions, order)`; apply alike; entries without `order`; uniform twins `ut3_`/`utv_`. Transposes take a
  residual of the type of `z`, no weight, turned inside; the corewise Hessian is `nabla^2 <c, z(x)>` applied to the
  directions (O-22). The ambient transposes keep their own code, no jets ever (O-43), sum flag **off** by default.
  [now: the argument `residual` is named `c`; jet notation `F_in_i`.]
- **Oracle protocol**: `optional_outputs`; `query(frame, batch, want, Vc, variations, core_directions, held) ->
  (values, held)`; optional `check_batch`. The least-squares oracle's hold list is fixed (`xi`, `mu`, `nu`, `eta`,
  `r`) and it holds only what `computed_names` says the call computes anyway (P14b). **Minibatch scale** belongs to
  the batch's inner product: it multiplies `f`, `g`, `JtJp`, `Jp_norm_sq`, `Kp`, `f_resolution`, nothing else (O-21).
- `local_model(geom, oracle, batch, x_cores, regularizer, hessian, curvature_damping, frame)`;
  `point_objective(geom, oracle, batch, x_cores, regularizer)` (policy a: trial points scored at raw cores); the four
  optimizers `(geom, oracle, batch, x0, regularizer=None, ...)`; `flat_draw(oracle, batch, batch_size)`; geometry
  `frame(x) -> (frame, centers)`, no consistency member (O-31). [now: `flat_draw` and `point_objective` exist;
  `pack_batch(batch, N=None)`; `pack_sample`, `pack_data` gone.]
- **Removed** (PLAN:961-984): 131 of 166 public sampling names; 20 names of old `backend/fitting.py`; 9 of 12 of
  `uniform_fitting.py`; `Problem`, `least_squares_problem`, `_minibatch_step_problem`; `_canonical_weight`,
  `_check_ragged_sample`, `_ScaledRegularizer`.

### 3.7 Frontend surface (PLAN:986-1151)
- `TuckerTensorTrain`/`UniformTuckerTensorTrain`: `probe(ww, order=())`, `apply(ww, order=())`, `entries(index)`,
  the corewise transposes, and (2026-11-20) `*_corewise_tangent`, `*_corewise_hessian`; a corewise direction is
  always the pair of core tuples, never a `TuckerTensorTrain` (O-49). `T3Tangent`/`UT3Tangent`: `probe`, `apply`,
  `entries` and static `*_transpose(frame, ww, residual, ...)`. Jet axes outermost.
- Optimizers `(geometry, oracle, batch, x0, regularizer=None, ...)` with `val_batch`, `batch_size` for
  `mc_sgd`/`adam`, `error_table` on `newton_cg`; no `kind`, `sample`, `data`, `order`, `weight`, `chunk_size`. Before
  the backend call: check the batch (structural), pack it for a uniform `x0`, check a caller-supplied `start_frame`
  in safe mode.
- `fitting.local_model(geometry, oracle, batch, x, ..., frame=None)` replaces the six factories,
  `least_squares_problem` and `LeastSquaresSetup`.
- `t3toolbox.fitting` re-exports the oracle, batch, preparation functions and jet helpers under backend names, plus
  its own `dual_jet_to_jet` (raises in safe mode on a zero weight, O-20) and its own `rescale_coordinates` (calls
  `check_coordinate_scales`). [now: the frontend exports per-kind names; no `dual_jet_to_jet` of any form is in
  `t3toolbox.fitting.__all__`. Whether O-20's safe-mode wrapper survives elsewhere: not checked.]
- The frontend has no engine entry, no reference module, no dense functions, no way to write an oracle.

### 3.8 Code rules and tricky areas (PLAN:1206-1238, 2318-2457)
- One set of steps for both layouts; every term a literal string through `jet_contract`; dispatch at the lowest
  level (`tree_contains_jax`), masks on host numpy; module-level scan bodies from memoized factories; mask once on
  entry, re-mask on exit; arbitrary tails, the engine squashes none; signature style; the razor; checkers not
  guarantees; `order` a tuple everywhere (integer raises, O-36); no auto-formatter.
- **Safe mode** (7.1): "There is no safe mode in the backend." The backend offers checkers (residuals that never
  raise; structural checkers that raise); backend functions never call them. The frontend enforces structural
  checks always and numerical ones (supplied frame consistency, zero weight in `dual_jet_to_jet`) in safe mode only.
- **Uniform** (7.2): **no don't-care slot on a jet axis**: zeros written when packing modes of unequal jet sizes are
  coefficients, data, not padding (O-45); no checker for them.
- **Dispatch** (7.3): absorbing dtype rule; no default-dtype array created.
- **Sharing** (7.4): sampling does not know sharing; the geometry wrapper ties; `Kp` reaches the tied lift via
  `core_directions`.
- **Razor and two users** (7.5): each user "must be able to do all the important operations with tools in their own
  layer". Stated exceptions: writing an oracle is backend work; no frontend engine; reference and dense functions
  backend only.
- **Sharding** (7.6): nothing reshaped; literals visible to the AST sweep; batch arrays are top-level arguments.
- **jit** (7.7): statics = geometry, oracle, regularizer, `want`, filled slots of `held`, masks, `GroupLengths`,
  `over_orders`, jet shapes; leaves = batch, frame, centers, held arrays, `f`, curvature state. A new weight,
  minibatch or frame does not recompile; a rank change does. Part 1 compiles the CG solve and the stochastic step.

---

## 4. Decisions

| Source | Decision | Who | How firm | Purpose / limit | In force? |
| --- | --- | --- | --- | --- | --- |
| PLAN:3, 6-8 | The plan approved (2026-11-16 21:16), then signed off as a whole | Nick, his own words (2026-11-19): "Part 1 of the plan is confirmed as a whole. But we may encounter issues along the way which require adjusting the plan as we go." | firm, with a stated licence to adjust | | yes |
| PLAN:121 | Part 1 is not released alone; all work stays on the branch until Part 2 is done | unclear (cites "The two parts") | not recorded | | yes |
| PLAN:1156-1202 (sec 3) | Names N1 to N30 settled "every row as written" (18:13, 18:18, 2026-11-16) | Nick, agreeing to a recommendation | firm when made | | **REVISIT** (c): many since renamed (`residual` to `c`, `J` to `P`, kind-polymorphic functions split per kind, checkers moved, oracle fields moved to the batch); a document reading "settled" now misleads |
| N16 (PLAN:1188) | Argument order: object, sample, what is applied, `order=()`, `sum_over_samples=True` | Nick, agreeing to a recommendation (2026-11-16) | firm | "the order the engine and the oracle already have" | yes (names inside changed) |
| PLAN:867-873 | Ambient transposes take N16's order; sum flag off by default | Nick, his own words (2026-11-16 18:35) | not recorded | for them the sum folds `W` into the CP rank | yes |
| O-1, O-2 (PLAN:2676-2677, 2611) | No benchmark gate; old kernels deleted on tests alone; Part 2 benchmarks against 2026.5.0 | Nick, his own words: "Yes, delete and use 2026.5.0 branch for comparison in Part 2" | firm | | done (K0) |
| O-3 to O-35 (PLAN:2678-2710) | Answers on masks (O-3), centers on backend protocol only (O-4), supplied-frame check (O-5), no backend safe mode (O-6), `optional_outputs` (O-7), `HeldVariables` (O-8), one frontend `local_model` (O-9), `over_orders` (O-10), dtype inputs (O-11), raw form (O-12), no basis names on corewise (O-13), timing lap `oracle` (O-17), checkers (O-18), minibatch scale (O-21), corewise Hessian form (O-22), diagrams generated (O-23), bridge temporary (O-25), prototypes as records (O-26), dense functions (O-27, O-28), optional `check_batch` (O-29), `held` any object (O-30), no geometry consistency member (O-31), unscale on uniform (O-34), scale per coordinate (O-35) | Nick, mostly agreeing to the plan's proposals (2026-11-16 18:35 to 20:59) | not recorded per item | | mostly yes; O-18/O-29 shapes changed (checkers moved, `batch.check`) |
| PLAN:292, 2322-2326 | "There is no safe mode in the backend"; "If the user passes a bad input to a backend function, that is on them." | Nick, his own words (answers of 19:30, 20:04, 2026-11-16) | firm | backend offers checkers | yes |
| PLAN:2405-2407 | The rule of the two users: each "must be able to do all the important operations with tools in their own layer" | Nick, his own words (2026-11-16 19:54) | firm (a standing rule) | "within reason" | yes |
| PLAN:383, 2421 | The engine has no frontend entry: "I would leave the engine to the backend"; "If a use case arises, we can add the frontend version at that time" | Nick, his own words (20:15) | firm, revisitable on need | | yes |
| O-14 (PLAN:695) | The two estimates of the bad-scaling prototype are not shipped: "compute inline, do not ship at this time" | Nick, his own words | tentative ("at this time") | | yes |
| O-15, O-33 (PLAN:2474) | `.tex` note archived; a paper-to-code page: "the new variables are different, but most of them have some kind of analog in the paper. We explain the differences" | Nick, his own words | not recorded | | owed (P19) |
| O-16 (PLAN:1134) | Helpers reachable from `t3toolbox.fitting`: "Frontend user must be able to fit their tensors without digging through the backend to find the helpers" | Nick, his own words (20:15) | firm | | yes |
| O-19 (PLAN:111, 2694) | Map steps one site at a time on uniform; site group `S` removed | Nick (2026-11-17) | tentative: "to be revisited in Part 2" | | yes, Part 2 |
| O-20 (PLAN:1143) | Backend `dual_jet_to_jet` divides; frontend raises in safe mode on a zero weight | Nick, agreeing to a recommendation | not recorded | | unclear now (section 7) |
| O-24 (PLAN:1255-1257) | The optimizer switch split in two commits with a one-slice translation | Nick, his own words: "Split. Two commits." | firm | | P16 done; P17 owed |
| PLAN:556-557 | Dual-jet and derivative-data functions take `kind` first ("three mathematical functions in one") | Nick, his own words (2026-11-17 12:02) | not recorded | | **REVISIT** (c): overtaken; now one function per kind (principle G3 of the packing investigation, outside this document) |
| O-36 | "Agree. Order is a tuple only." An integer raises | Nick, his own words (2026-11-17) | firm | | yes |
| O-37, O-38, O-40, O-41, O-47 | Helpers at top level; `m ≥ 2` loops under both forms; one length or one per variable; default float for one-hot; entries accepted at `()` by dual-jet functions | Nick, agreeing (2026-11-17 16:21) | not recorded | | yes (O-47's functions since split per kind) |
| O-42, N42 | Display for `m ≥ 2`: one column per multi-index, row-major; `error_table=True` | Nick: the layout agreeing; `error_table` his own addition; N42 "taken as approved" at 16:26, confirmed 2026-11-19 | firm after confirmation | | yes (built P16) |
| O-43 | "The ambient transposes stay without jets. However, there is no plan to add jetting to ambient transposes in the future." | Nick, his own words | firm; explicitly not a deferred item | | yes |
| O-44 | "Go with recommendation (b)": `order` required on the oracle; `()` default on sampling functions, the trap shown in docstrings | Nick, agreeing to a recommendation | not recorded | | partly: the oracle no longer has `order` (now on the batch) |
| O-45 | "Agree with proposal. Every slot along a jet axis is data." | Nick, agreeing (2026-11-17 16:26) | firm | no mask, no checker on jet axes | yes |
| O-46 | "accept order=() for entries": one class, no sentinel | Nick, his own words | not recorded | | moved to the batch |
| O-48 | Corewise forward derivative named `_corewise_tangent` (after a signature prototype) | Nick, agreeing to a recommendation (2026-11-20) | firm | trio tangent / transpose / hessian | yes |
| O-49 | A corewise direction is the pair of core tuples only: "Although the arrays are the same, the meaning is different." | Nick, his own words (2026-11-20) | firm | `+` of a TT is rank concatenation | yes |
| O-50, N47 | `point_value_and_gradient` adopted, through the geometry; `g` the mean over each sharing group, replicated | Nick, agreeing to the critic/writer (2026-11-20) | not recorded | the "mean" detail came from the writer | owed (P17) |
| PLAN:26-28, 854-856 | The corewise Hessian gets frontend methods, reopening an earlier "no frontend method" | Nick, his own words (2026-11-20), "his standing rule that each user can do everything in their own layer" | firm | | yes |
| PLAN:448-452 | A string with no jet operand raises at every `m` | orchestrator (Claude), 2026-11-19 | not recorded | consistency with P1's rule | yes |
| PLAN:318-323 | Dtype: a held variable counts if read or wanted | orchestrator (Claude), P5 round 1 | not recorded | from 5.6, O-11 | yes |
| PLAN:1645-1650 | Structural `K`-prefix check at entry; extended to `W`, `C` in P10 (`_check_stacks`, "removable") | orchestrator (Claude), confirmed by Nick at the pause after P11: "keep the checks. Strongly agree." | firm | | yes |
| PLAN:1679-1684 | Corewise call takes `core_directions` only; `variations` raises | orchestrator (Claude), option (a); confirmed by Nick at the pause after P11 | firm | | yes |
| PLAN:1713-1717 | Zero tilde names left off apply/entries graphs; public reader of a call's names "not now, maybe later" | agents' design, confirmed by Nick | firm; the reader tentative | | yes |
| PLAN:1604-1612 | `eta_tilde` short form as a private node, one row for `V_tilde` | agents (P6 design), using Nick's rule "values equal to rounding are the same value" (2026-11-20) | not recorded | simplicity | yes |
| PLAN:1719-1723 | `'w'` means its definition (one-hot on entries); not a `HeldVariables` slot | unclear ("ruled in P9b") | not recorded | | yes |
| PLAN:1754-1761 | P10's tests depart from the plan's letter (covering design, not the full product) | agents (P10 design review) | not recorded | suite cost 2 to 20 min otherwise | yes |
| PLAN:1818-1819 | Numpy `index >= N` raises on uniform as on ragged; a jax index reads zero, documented | agents (P11 review, Finding C) | not recorded | | yes |
| PLAN:1925-1931 | A residual with a stack `K` goes through a second `JtJp` route from a held `Jp` (`'held:Jp'` fact) | agents (P12 design) | not recorded | | **REVISIT** (b), (c): an extra route and fact in the engine; a pending "seed route for `c`" slice (named in the survey brief, not in this plan) looks related |
| PLAN:2026, 780-781 | `computed_names` replaces an engine keyword `keep=` (2026-11-21) | unclear | not recorded | | yes |
| PLAN:2079, 2192 (P16 commit) | The regularizer is not scaled under minibatching; the misfit is scaled `n/b` | orchestrator (Claude) "corrected 2026-11-21" within notes settled by Nick at the third pause (`TARGET_DECISIONS.md`, "The notes carried to P16, settled", item 2) | not recorded | unbiased estimator | **REVISIT** (d): changes released behaviour (reported objective values change by `b/n`; CLAUDE.md still says λ is scaled by `batch/n`); a correction by Claude to a note Nick settled |
| PLAN:2069-2072 | The aligned padded frame returns `(frame, centers)` | Nick (2026-11-21), reversing Claude's P15 ruling (per `TARGET_DECISIONS.md` item 3; the plan records only the date) | firm | | yes |
| PLAN:2745 | New public name `check_coordinate_scales` | orchestrator (Claude), P3 | not recorded | "the backend offers the checkers" | **REVISIT** (d): a public name, which section 12 says is the maintainer's |
| PLAN:1420-1423 | Part 2 marker for `m ≥ 2` and an item added to "Carried to Part 2" | orchestrator (Claude) | not recorded | | yes (markers at `contractions.py:485, 899`) |
| sec 11.3 (PLAN:2732-2749) | Names added after the table, approved 2026-11-16 20:59 | Nick, agreeing | firm when made | | several renamed since |
| sec 11.4 (PLAN:2751-2771) | Jet-group names N31 to N42 (`J`, `order`, `affine_jet`, `index_to_one_hot`, `len_J`, "jet shape"/"jet sizes") | Nick: "Agree with proposed names" (2026-11-17 16:26) | firm when made | | **REVISIT** (c): `J` and `len_J` since renamed `P`, `len_P` |
| sec 11.5 (PLAN:2773-2786) | Corewise names N43 to N47 | Nick, approving at the second pause (2026-11-20) | firm | | yes (N47 not built) |
| sec 12 (PLAN:2792-2818) | Process: sign-off first; one slice at a time; implementer + reviewer until sign-off; Claude commits; handover includes gate results and departures | Nick, his own words (2026-11-16 20:51) | firm | | superseded in detail by later process notes (outside this document) |
| PLAN:2802-2806 | Agents Fable 5.2 medium for P0 to P4; from P4a Opus 5.5 high, the same pair kept slice to slice | Nick (20:51; 2026-11-19) | firm | carry context | P16 moved to fresh agents (`327ca436`, git) |
| PLAN:2807-2810 | Planned pauses after P4d, P11, P15; between them Claude decides small or clear issues and logs them | Nick (2026-11-19) | firm | "go slowly and do it right" | a pause after P16 also occurred (git `2802b490`) |
| PLAN:2813-2816 | Gate steps serial; implementer and reviewer never test at once | Nick, his own words (21:02): sphinx plus a parallel run ran a 13 GB machine out of memory | firm | memory | yes |
| PLAN:2817-2818 | A departure from a decided row, a public name or the slice order is a major issue (to Nick); minor issues Claude decides | Nick | firm | | yes |

---

## 5. Open items

### A. P17: the switch, second part (NOT built)

**What the plan specifies** (PLAN:1303, 2171-2218; also PLAN:28, 1251-1257, 2244, 2276, 2396-2398, 2507-2514,
2548, 2786):

1. **Move every remaining old-form call of the frontend optimizers** (`(geometry, kind, sample, data, x0, order=,
   weight=, ...)`) to `(geometry, oracle, batch, x0, ...)`:
   - examples: `fit_hilbert_from_apply_derivatives_topt.py` (`mc_sgd` with a custom draw), `fit_hilbert_regularized.py`,
     `fit_hilbert_uniform_newton_cg.py`, `fit_hilbert_uniform_probe_derivatives_newton_cg.py`,
     `fit_per_mode_weight_probes.py`, `fit_probe_display.py` (with `val_sample`, `val_data`),
     `fit_shared_factors_jetted_probes.py`. Examples fitting derivative data use `affine_jet` and the derivative-data
     preparation; the P13 examples that took `taylor_to_derivatives` of dense jets take the Taylor jets directly;
   - page doctests: `docs/fitting_and_optimization.md` (the optimizer calls, one with a custom `draw`),
     `docs/sharing.md` (two), `docs/getting_started.rst` (two);
   - comments in `examples/fit_hilbert_from_apply_derivatives.py` naming `fitting.apply_derivatives_model`;
   - the root `README.md` fitting example (`t3t.newton_cg(t3t.MANIFOLD, 'apply', ww, b, x0, ...)`, today line 87):
     no CI runs it, so rewrite by hand and run the new snippet once.
2. **Delete** the translation (one private function of `t3toolbox/optimizers.py`), its test, and `_canonical_weight`.
   After P17 the old form raises; T3Polynomial's `_newton_fit` stops working (PLAN:2548), hence P18.
3. **The external-optimizer bridge** for a corewise fit, through the geometry (O-50, N47):
   - backend `point_value_and_gradient(geom, oracle, batch, x_cores, regularizer=None) -> (f, g)` in
     `backend/optimizers.py` beside `point_objective`; frontend `fitting.point_value_and_gradient(geometry, oracle,
     batch, x, regularizer=None)`;
   - `f` includes the regularizer's term; `g` is the gradient in the geometry's coordinates as the pair of core
     tuples (the form of a direction, O-49), so `t3_to_vector(g)` is scipy's flat gradient (`jac=True`) and the pair
     goes to optax as is;
   - on a shared geometry `g` is the **mean over each group, replicated** in raw coordinates (orthogonal projection
     onto the tied subspace), so an external line search sees the true slope; the sum replicated would overstate it
     by the group size;
   - on a drawn batch the oracle scales `f` and `g` by `minibatch_scale`; **the regularizer is not scaled** (as in
     P16's minibatch steps);
   - `examples/fit_hilbert_from_entries_lbfgs.py` and `examples/fit_hilbert_from_probes_optax.py` take it (today they
     build `fitting.local_model(COREWISE, ...)` per step).
4. **Tests in the suite** (not only examples), each against the library's own objective: plain `COREWISE` full batch
   (value and flat gradient equal the corewise transpose's; a polynomial-exact difference-quotient gradient check;
   scipy L-BFGS-B decreases `f` on a small entries fit, skipped without scipy; one optax step, skipped without
   optax); **shared factors** (flat gradient equals the tied one; a step keeps the tie, `has_shared_tucker_factors`;
   gradient check along a tied direction `(u, ..., u)`, which must fail for the sum replicated); **regularized**
   (value equals `point_objective` with the regularizer; gradient check); **a drawn batch** (value and gradient equal
   `mc_sgd`'s step objective on that batch).
5. **Gate**: full gate and slow tier; a search in `t3toolbox/`, `tests/`, `docs/`, `examples/` and `README.md` for the
   old call form (a kind string in a frontend optimizer's second position, `val_sample=`, `val_data=`, `chunk_size=`)
   finds none.
6. **Dependencies**: P16 (corewise frame is the point; new optimizer heads); the docs section on external optimizers
   is P19's (PLAN:2509-2511).

**State today** (checked): `point_value_and_gradient` does not exist; the translation is in `t3toolbox/optimizers.py`
(docstring line 38, section at line 153, "removed in P17"); `_canonical_weight` at `t3toolbox/fitting.py:739`. Old-form
calls remain in `examples/fit_per_mode_weight_probes.py:90-91`, `fit_hilbert_uniform_newton_cg.py:15-32`,
`fit_shared_factors_jetted_probes.py:129`, `fit_hilbert_regularized.py:108`, `fit_probe_display.py:73-90`,
`docs/fitting_and_optimization.md` (lines 68-93, 207, 473, 573-576, 676), `README.md:87`.

**Names in the P17 text that have since changed** (verified in code): `LeastSquaresOracle('probe', order=(n,))` is now
`LeastSquaresOracle()` with kind and order on `LeastSquaresBatch(kind, order, sample, y, *, block_weight=...,
full_weight=...)`; `weight` is `block_weight`/`full_weight`; `prepare_derivative_data` is
`prepare_probe_derivative_data`/`prepare_apply_derivative_data`; `taylor_to_derivatives` is
`probe_/apply_taylor_to_derivatives`; `oracle.check_batch` is `LeastSquaresBatch.check`; `residual` is `c`.

### B. P18: the dry port of T3Polynomial (NOT built)

**What the plan specifies** (PLAN:1304, 2220, 2537-2605):
- A script `dev/graded_messages/scripts/dry_port_t3polynomial.py` that runs T3Polynomial's main fit through the new
  interface **without changing T3Polynomial or the library**, by replacing two functions at run time inside its own
  process (small item 5 of "The two parts": a port of the consumer is part of "done").
- **Replacement 1**, `t3polynomial/fitting.py::_newton_fit` (today
  `topt.newton_cg(geometry, 'probe_derivatives', (ww, pp), data, X0, order=jet_order, weight=weight, **kwargs)`,
  lines 225 and 236): a function of the same signature that converts data, validation data and weight to Taylor form
  (a per-slot weight `(J+1,)` broadcast to `(d, J+1)` first, since weight shapes are exact), builds the batch at
  `affine_jet(ww, pp)` and a validation batch, the probe oracle at jet shape `(J,)` (`(J,)` also for `J = 0`), calls
  `newton_cg(geometry, oracle, batch, X0, val_batch=..., **kwargs)` with `chunk_size` dropped and
  `val_sample`/`val_data` turned into `val_batch`; it keeps T3Polynomial's own handling (uniform and jax conversion of
  `X0` and `padded_from`, the warm-start warning).
- **Replacement 2**, the scoring `X.probe_derivatives(ww, pp, jet_order)` (lines 384, 385, 597, 598) given back to
  `TuckerTensorTrain` in the script's process as `taylor_to_derivatives('probe', (J,), X.probe(affine_jet(ww, pp),
  order=(J,)))`, so the consumer's misfits keep their derivative form.
- `polynomial_predict`'s `T.probe(ww)[-1]` is unchanged. T3Polynomial calls no transpose or backend sampling function.
- **Checks**: every `stats` key T3Polynomial reads is present with today's meaning (`newton_steps`,
  `newton_accepted`, `stop_reason`, `history`, `diagnostics`; adaptive: `start_frame`, `start_movements`,
  `cone_movements`; `timing` is not read, its keys changed, O-17); every `newton_cg` option it passes is accepted
  (`val_sample`, `val_data`, `padded_from`, `g0_reference`, `hessian`, `cg_forcing_power`, `chunk_size=None`); on
  the toy problem (`t3polynomial/toy.py`), two levels of `fit_rank_continuation` and of
  `fit_rank_continuation_adaptive` on each backend `'ragged'`, `'uniform'`, `'uniform_jax'` reach the known answer to
  the release's validation error; the display table appears. Output recorded in the folder.
- A table of what all consumer calls become after P17 (PLAN:2591-2597), including scripts `d05` ... `x07` and
  `least_squares_problem` / `probe_derivatives_model` users; the scripts are **not** part of the dry port.
- **Purpose**: T3Polynomial's own benchmark runs unchanged on the branch, which Part 2's benchmark against 2026.5.0
  needs. Part 1 runs no benchmark.
- **Dependencies**: P17 (old form deleted).

**State today**: the script does not exist. T3Polynomial is at `/home/nick/repos/T3Polynomial` (the plan says
`/home/claude/t3polynomial`, an agent workspace path), last commit 2026-11-14, still on the 2026.5.0 API.
**Since renamed**: the oracle has no fields; the batch takes `kind`, `order` and `block_weight`;
`prepare_probe_derivative_data`, `probe_taylor_to_derivatives`. **Caveat to respect**: the uniform backends will use
more memory than on the release (chunking dropped, section 3.1), which may matter on `'uniform_jax'`.

### C. P19: documentation (NOT built)

**What the plan specifies** (PLAN:1305, 2222-2230, 2461-2533, plus items assigned from other slices):

Two commits: (1) the new material, (2) rewrites, removals and moves. Ends with a short note to the maintainer
listing every remaining use of `t3_corewise_frame` and `ut3_corewise_frame` (library, tests, docs, examples) for the
check-in (item D).

*New material* (rule 9.7: each kind of fact has one source; every other place generated from it or tested against it):
- the engine's docstring table of variables (source: the declared graph; P5's exact test) and a pointer to the page;
- `docs/sampling_variables.md` (N22): the naming scheme in half a page; a section per grade, an entry per variable
  (diagram, definition, recurrence, shape, a doctest against `sampling_definitions`); the identities each with a
  doctest; dependency structure; sizes; how to use (holding, a custom oracle, modified variables). Grows out of
  `SAMPLE_VARIABLES.md`; CI runs its doctests;
- `examples/tour_sampling_variables.py` (N23): small problem, a few variables computed and checked, identities, a
  held variable reused; CI runs it;
- `docs/sampling_variables.tex` + pdf (N24): why recurrences equal the subnetworks; jets; adjoint variables; arrows;
  notation = the code's names;
- the reference module's docs (one doctest per function);
- dependency table and diagrams: a script `docs/sampling_diagrams.py` (N29) generates, from the declared graph, one
  layered picture per grade and per output as committed SVGs beside the page, run by hand; a test checks every name
  has a diagram and the committed files match a fresh run (O-23); every diagram shows arrows (row 9.5);
- `examples/fit_badly_scaled_data.py`: bad as given, good after the preparation functions; computes the two
  estimates (a length for directions, a coordinate scale) inline (O-14); frontend only, functions from
  `t3toolbox.fitting`; from `scripts/review/bad_scaling_example.py`; CI runs it;
- `docs/paper_to_code.md`: T4S letters against the code's, updated for the new variables with the differences
  explained (O-15); takes the notation map out of `CLAUDE.md` (leaving a one-line pointer) and the probing map of
  `docs/entries_apply_probe.md` section 8 (which then links to it) (O-33); letters checked against arXiv.

*Rewrites* (prose; page doctests were moved by the slice that changed their functions):
- `docs/entries_apply_probe.md` (the transposes' call-form table, section 4), `docs/transposes.md` (table and headings
  in N16's order; sum by default; the residual argument);
- `docs/fitting_and_optimization.md`: oracle, batch, new signatures; jet shape and input jets, `affine_jet` for the
  line, `index_to_one_hot` for derivatives at grid points; exact weight shape; ones by default "with the asterisk of
  2.5"; derivative data prepared outside; total-degree data in the box with weight zero; `error_table=False`; table
  columns for several jet variables; **a new section on fitting with an external optimizer** (P17's bridge as a
  doctest, scipy and optax named and skipped where absent; why a hand-flattened raw query is wrong on shared factors,
  with a regularizer, or on a drawn batch);
- `docs/batching_and_stacking.md` (the jet group beside the three stacks; the sample stack on outputs);
  `docs/grouped_contractions.md` (`jet_contract`; one table of letters: stacks `C`, `W`, `K` versus the jet group,
  whose meaning is truncated polynomial multiplication; output jet shape; corner coefficient; why a box, not total
  degree); `docs/frame_variations.md` (centers); `docs/numerical_contracts.md` and
  `docs/contributor/numerical_contract_catalog.md` (backend checkers, not guarantees; what the frontend enforces and
  when); `docs/sharing.md`, `docs/rank_continuation.md`, `docs/aligned_padded_frame.md` where they call optimizers;
  `docs/uniform_equivalence_contract.md` (O-45's sentence: jet-axis slots are data, never don't-care);
- contributor pages: `fitting_internals.md` (including its `_ScaledRegularizer` mention, assigned by P16, PLAN:2084),
  `curvature_internals.md`, `scan_body_principles.md` (examples name old kernels), `batching_internals.md`,
  `parameters_not_closures.md` (kinds), `precompute_and_caching.md` (the carrying cost of a held object is not
  memory; the scope ladder's "per-problem" row), `verification_records.md`, `uniform_polymorphism.md` (loop table
  cites `compute_mu`, `compute_eta_jets`), `uniform_internals.md` (says the kinds re-mask), `padded_frame_internals.md`
  (`least_squares_problem`, `Problem.local_model`), `sharing_internals.md` (`Problem.local_model`),
  `ambient_derivative_transpose_note.md`;
- `docs/api_reference.rst`, `docs/user_guide.rst`, `docs/getting_started.rst`, `docs/design_notes.rst`,
  `docs/exact_hessian_two_hole.tex` (names);
- `docs/reading_signatures.md` and `docs/contributor/signature_style.md`: their exemplar is the deleted `compute_mu`;
  choose a new exemplar among the engine's public functions, and update `CLAUDE.md`'s "reference module:
  `backend/probing.py`";
- prose naming changed backend names (from P12, PLAN:1887-1889): `batching_and_stacking.md`, `entries_apply_probe.md`,
  `transposes.md`, `glossary.md`, `naming_conventions.md`, `contributor/signature_style.md`, `CLAUDE.md`;
- prose naming removed frontend methods (from P13, PLAN:1999-2000): `entries_apply_probe.md`,
  `naming_conventions.md`, `transposes.md`; plain mentions of `docs/chunking.md` in `CLAUDE.md` and docstrings
  (PLAN:1981; `CLAUDE.md:379` still has one);
- prose naming removed fitting objects (from P16, PLAN:2149-2152): `api_reference.rst`, `user_guide.rst`,
  `glossary.md`, `naming_conventions.md` and the contributor pages above (Sphinx is not nitpicky, so stale `:py:`
  references do not fail the build);
- the examples that fit derivative data use the derivative-data preparation.

*Corewise* (2026-11-20): `entries_apply_probe.md` and `transposes.md` present the corewise trio at a point (forward
derivative, transpose, Hessian) with frontend methods, beside the tangent functions at a frame; wherever pages or
docstrings show the substitution `tv_*` at `t3_corewise_frame(x)`, show the corewise function instead;
`docs/naming_conventions.md` records the `_tangent` stem of the forward derivative beside `_transpose` and `_hessian`
(O-48), its `_tangent` entry's examples replaced by the `*_corewise_tangent` functions (today, lines 161-164, it still
names deleted kernels such as `compute_tau_tilde_tangent_jets`).

*Removed or moved*: `docs/symmetric_probe_derivatives.tex` archived to `dev/archive/` (O-15; still in `docs/` today;
`dev/paper_scope.md` names it and is not changed).

*Records*: `docs/glossary.md` (variables, oracle, batch, held, centers; old names removed);
`docs/naming_conventions.md` (sampling modules, new modules, the corewise-call rule) and
`docs/contributor/naming_rules.md`; `docs/contributor/deferred_and_rejected.md` (reverse the "kwarg-unified
derivative interface" entry; three records: fast `m ≥ 2` algorithms deferred to Part 2 behind `jet_contract`;
truncation by total degree rejected because dual jets need the box; the entries kind with jets removed, with entry
120's reason and the migration to apply at one-hot vectors); `dev/OPEN_QUESTION_extension_surface.md` given its
resolution (row 3.4) and archived (still open in `dev/` today); `CLAUDE.md` (paper-to-code map replaced by a pointer;
the sampling section; the safe-mode paragraph's "Frontend-only for now (a backend mirror ... is deferred)" becomes
the backend's checkers; the shipped surface; the module list); `docs/release_notes.md` with the old-to-new name map
(`SAMPLE_VARIABLES.md` section 10) and the upgrade of a jet call (`probe_derivatives(ww, pp, 3)` becomes
`probe(affine_jet(ww, pp), order=(3,))` in Taylor coefficients; `entries_derivatives(index, pp, n)` and its tangent
forms become apply at `affine_jet(index_to_one_hot(index, shape), pp)`); `CHANGELOG.md`.

*Tests*: section 6 lists "the page" among doctests in P19 (PLAN:2273); the diagram test (O-23).

*Dependencies*: P17 (the external-optimizer section documents its bridge); `CLAUDE.md`'s own header says it is
brought in line "in its documentation slice (P19), not before".

**Since changed**: the name map and every page must use the current names (section 3's [now] notes), not the
plan's; the M and K arcs added their own pages (e.g. `docs/contributor/contractions_internals.md`,
`padding_zeroing_guidelines.md`) that the plan does not list. Behaviour changes the plan does not list for the release
notes: the unscaled regularizer under minibatching (objective values change by `b/n`), and `stats['timing']` keys
(`oracle` replaces `sweep` and `residual`, O-17).

### D. The `t3_corewise_frame` check-in (orphaned by moving P20)

Section 10's third precondition (PLAN:2618-2621): between P19 and P20, consult Nick with P19's note of every use of
`t3_corewise_frame` and `ut3_corewise_frame`; delete them with every reference if unused, else keep them and say why.
P20 ran early as K0 (`282b46a9`) without this step; both functions still exist, used in `t3toolbox/manifold.py:1408`
(frontend `COREWISE` frame, O-4), `t3toolbox/fitting.py:1025-1027`, `t3toolbox/uniform_manifold.py:1176`,
`backend/t3_linalg.py:794`, doctests of `tv_operations.py` and `sharing.py`, docstrings of `probing.py`, `apply.py`,
`entries.py`, and tests/pages. **Scheduled: after P19 (needs a new home).**

### E. Carried to Part 2 (PLAN:107-119, 2287, 2454-2455, 2694)
1. The plan: an optional `plan=None` keyword on `sampling_variables` and wherever row 7.3 puts it.
2. `over_orders` chosen by the plan instead of the layout.
3. Map steps at all sites at once on uniform, as separate uniform code with the `d` axis (O-19, "to be revisited").
4. The least-squares oracle's fixed hold list (`xi`, `mu`, `nu`, `eta`, `r`) becomes a field of the plan.
5. Chunking of samples as array shapes of the batch (restores the memory lost in Part 1).
6. Trial policies b and c (row 4.3), an optimizer option.
7. Several MC-SGD steps in one compiled program; compiling more than the CG solve and the stochastic step.
8. Per-term contraction order (row 5.5): on numpy the default order does the expensive contraction on every slot;
   marked `PART 2 (row 5.5)` and by the expected-failure test `TestOrderInsideAStep`.
9. The benchmark against 2026.5.0, using the dry port.
10. Fast algorithms for `m ≥ 2` inside `jet_contract` (a scan over several jet axes, transforms); marked
    `PART 2 (row 5.4, jets in several variables)`.
11. Cheaper storage of total-degree data (Part 1 has the box only).
12. Speed of the plain uniform map steps (slower than the release until then).

### F. Deferred or unscheduled
- A public reader of a call's names: "not now, maybe later if a need arises" (PLAN:1715-1717). Unscheduled.
- A frontend entry to the engine: only "if a use case arises" (PLAN:2421). Unscheduled.
- `fv_centers_consistency_residual` has no frontend caller (O-4); centers and `U` are never checked in the frontend.
  Stated limit, not owed.
- A jax `index >= N_i` reads a zero instead of raising (documented caveat, PLAN:1819).
- Unclear whether O-20's frontend `dual_jet_to_jet` with a safe-mode zero check still exists after the M arc's split
  per kind (nothing of that name in `t3toolbox.fitting.__all__`). Not resolved here: check the M arc's records.

### G. Pointers outside this document
- The survey brief names two small slices left besides P17 to P19, `from_t3` and "the seed route for `c`"; neither is
  in this plan. `from_t3` raising for a width below a rank was decided by Nick on 2026-11-21 (`TARGET_DECISIONS.md`,
  after "The notes carried to P16, settled").
- `CLAUDE.md` ("Current state") says the packing decisions "revise parts of the M arc" and that P17 is next; any
  amendment of P17 to P19 made after 2026-11-21 lives in `HANDOFF.md`, `PACKING_PLAN.md` or the K/M records, not here.
- Draft PR #26 must not be merged before Parts 1 and 2 are done (PLAN:2811).

---

## 6. Story material

- **The plan in a day.** Drafted, reviewed four rounds, and approved on 2026-11-16; the maintainer answered 35 open
  points between 18:35 and 20:59 and approved at 21:16 (PLAN:3, 2668).
- **The next morning it changed shape.** On 2026-11-17 the jet group was generalized (any number of jet variables,
  inputs as jets, no `pp`): four slices P4a to P4d were inserted to rebuild what P1 to P3 had built the same day.
  The 41 contraction strings fell to 29 (PLAN:513-520).
- **Pace.** After the sign-off on 2026-11-19, P4a to P16 (20 commits) were built in three days, 11-19 to 11-21.
  P16, the largest, was built in four reviewed parts on a side branch with fresh agents. Then the plan stopped being
  edited; the M and K arcs renamed much of what it calls "settled".
- **Corewise grew up.** Corewise optimization began as a substitution into the manifold code (`(B, G, G, G)`); at the
  second pause (2026-11-20) it became first-class, and the old substitution was found to count `G` three times in
  the regularizer (P16 commit message).
- **Agents.** Fable 5.2 on medium effort for P0 to P4; from P4a Opus 5.5 on high, the same implementer/reviewer pair
  kept from slice to slice; fresh agents from P16. Claude decided minor issues between three planned pauses.
- **A machine ran out of memory**: running Sphinx and a parallel test run together on a 13 GB machine (Nick, 21:02,
  2026-11-16), hence serial gates.
- **Quotations** (Nick): "There is no safe mode in the backend." / "If the user passes a bad input to a backend
  function, that is on them." (2026-11-16); "I would leave the engine to the backend." (2026-11-16, 20:15); "Yes,
  delete and use 2026.5.0 branch for comparison in Part 2"; "Agree. Order is a tuple only." (2026-11-17); "Every slot
  along a jet axis is data." (2026-11-17, 16:26); "Although the arrays are the same, the meaning is different."
  (2026-11-20); "keep the checks. Strongly agree." (2026-11-20); "Part 1 of the plan is confirmed as a whole. But we
  may encounter issues along the way which require adjusting the plan as we go." (2026-11-19).

---

## 7. Doubts

1. **Stale status.** The header says "slices P0 to P4 are built" (PLAN:3); P0 to P16 are built and P20 is done (K0).
   The file was last edited in P16's commit (2026-11-21); nothing after reflects the M or K arcs.
2. **Names stated as settled are no longer the code's** (verified): `J` to `P` (`GroupLengths.P`, `len_J` to `len_P`,
   `J_in_i` to `F_in_i`); `residual` to `c`; kind-polymorphic functions split per kind (`jet_to_dual_jet`,
   `dual_jet_to_jet`, `derivatives_to_taylor`, `taylor_to_derivatives`, `prepare_derivative_data`,
   `data_block_norms`, `rescale_direction`, `rescale_coordinates`); `derivative_weight_to_taylor_weight` to
   `derivative_block_weight_to_taylor`; `check_sample`/`check_data`/`check_weight` replaced by checkers in
   `backend/packing.py`; `check_batch` to `LeastSquaresBatch.check`; `LeastSquaresOracle` lost its fields to the batch;
   `weight` became `block_weight` and `full_weight`; `pack_sample`/`pack_data` removed; `pack_batch(kind, order,
   batch, N)` became `pack_batch(batch, N=None)`; `pack_vectors` moved to `backend/packing.py`; the entries `index`
   is now a tuple of `d` arrays. A writer of P17 to P19 must not copy the plan's code snippets.
3. **Internal inconsistency on `HeldVariables` slots**: PLAN:236-239 (amended 2026-11-20) says one slot per public
   computed variable; PLAN:378-379 and the section 6 table (PLAN:2267) still say "the variables some other variable
   reads".
4. **The regularizer under minibatching**: PLAN:2079 says "not scaled"; `CLAUDE.md` (shipped-surface paragraph) still
   says "λ auto-scaled by `batch/n` in minibatch steps". The plan's P17 text was corrected in P16's commit; CLAUDE.md
   was not. Whether Nick explicitly approved the behaviour change (vs Claude's "correction") is not in this document.
5. **P20's precondition 3 skipped**: the plan made the `t3_corewise_frame` check-in a precondition of the deletion;
   K0 did the deletion without it. Also unknown here whether K0 met preconditions 1 and 2 (the floor run).
6. **Removed-name counts** differ: the plan says 131 removed sampling names (PLAN:971, 2659); K0's commit says 161
   names across a wider set of modules. Different scopes; not reconciled.
7. **Order of slices**: the plan puts P14 before P15; P14b was committed after P15 (git). A pause after P16 also
   happened (git `2802b490`), not in section 12's list.
8. **T3Polynomial path**: the plan reads it from `/home/claude/t3polynomial`, which does not exist on this machine;
   the clone is `/home/nick/repos/T3Polynomial`.
9. **O-table order**: O-47 is listed after O-50 (PLAN:2725); cosmetic.
10. **The "seed route for `c`"** (named in the brief) may supersede P12's held-`Jp` route for a `K`-stacked residual
    (PLAN:1925-1931); I could not confirm from this document.
