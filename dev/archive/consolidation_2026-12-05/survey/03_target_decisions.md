# Survey 03: `dev/graded_messages/TARGET_DECISIONS.md`

Surveyed 2026-12-05 against branch `graded-messages` at `ae7db51d`. "TD" below means
`dev/graded_messages/TARGET_DECISIONS.md`; `Lnnn` are its line numbers (3,145 lines). "Nick" is the maintainer;
"Claude" is the orchestrator who kept the ledger. The file was edited in 111 commits, the first on 2026-11-15 and the
last `1eda7fc8` on 2026-11-25 (the packing plan's sign-off). **Nothing after 2026-11-25 is in it**: the K arc's
build (K0 to K7), the decisions 175 to 222 of `implementation/LOG.md`, and the small pieces of 2026-12 are recorded
elsewhere.

Vocabulary used below (the refactor's own words, defined once):

- **Jet**: an array of Taylor coefficients of a quantity along one or more input directions. **Jet shape**
  (`order`): the tuple of maximum orders `(n_1, ..., n_m)`, one per jet variable; `()` means no jets. **Box** `F`:
  the sizes `(n_1 + 1, ..., n_m + 1)` of a full jet's axes. **Jet sizes**: the sizes an actual array has along its jet
  axes (an input may have fewer slots than the box).
- **Dual jet / tilde variable**: a linear functional on jets (an adjoint variable, a Lagrange multiplier), stored
  "turned" (flipped along every jet axis). **Grade**: plain, dot (directional derivative), tilde (adjoint), tilde-dot.
- **Frame**: the four orthogonal **stores** of cores `(D, U, L, R)` (down = Tucker factors, up, left, right) at a base
  point; **centers** `(Vc, Hc)`: the Tucker and TT center cores, each shaped like the variation core it replaces.
- **Edge variable / sampling variable**: a partial contraction of the network on one side of a cut edge
  (`mu`, `nu`, `xi`, `eta`, see §3.3). **Engine**: `sampling_variables`, the one backend function that returns any
  named variable (`want`) and reuses variables the caller passes in (**held** variables).
- **Kind**: `'probe'` (one output vector per mode), `'apply'` (one number per sample), `'entries'` (one tensor
  entry per sample, integer index). **Corewise**: the geometry/operations on raw cores `(B, G)`, no frame.
- **Oracle**: the fitting layer's description of an objective; **batch**: its data arrays. **Data metric** `M`: the
  map from data-space covectors to data-space vectors (`gamma * omega^2` elementwise today).
- **W / K / C**: sample stack, direction (tangent) stack, base-point stack. **P**: the jet group letter (was `T`,
  `A`, then `J`). **Ragged / uniform (packed)**: tuples of per-mode arrays vs one padded array plus masks.
- **Part 1 / Part 2**: what is computed (names, interfaces, results) vs how it is carried out (performance only).
  **Slice**: one reviewed implementation step (P0 to P20, P4a to P4d, M0 to M5, K0 to K7).

---

## 1. Inventory

| Path | What it is | Dates covered | Status | Disposition |
| --- | --- | --- | --- | --- |
| `dev/graded_messages/TARGET_DECISIONS.md` | Design ledger of the refactor: 57 rows (groups 0 to 9) plus dated amending notes | 2026-11-15 to 2026-11-25 | REFERENCE (the latest note wins; rows not amended for the data-metric and packing arcs; names partly stale against the code) | FOLD |

The document's parts, for a later reader (several are stale status blocks):

| Part (lines) | What it is | Status |
| --- | --- | --- |
| Banner "Amended for the generalized jets (2026-11-19)" (L3–11) | Says which rows were amended for jets | REFERENCE; true for jets only. The later data-metric (11-22) and packing (11-25) changes were recorded as notes and **not** amended into the rows |
| "Where this stands (pause of 2026-11-16, 04:46)" (L20–74) | Status block: counts, held rows, owed prototype, open details | **Stale.** Its owed 5.4 prototype was done the same day; its open details mostly closed by 2026-11-16 evening (see §5.D); its claim that `DESIGN_AFTER_REVIEW.md` and `dev/HANDOFF.md` lag is dated |
| "Where this stood at the earlier pause (2026-11-15, 05:53)" (L76–95) | Older status block | **Stale**; everything "held" there was decided later |
| "The two parts (decided 2026-11-16, 16:45)" (L97–153) | The Part 1 / Part 2 split and what Part 1 fixes for open rows | LIVE in substance; two lines corrected in place (5.3, 2.9) |
| Dated notes 2026-11-16 to 2026-11-25 (L155–927) | Small items, names, O-1 to O-50, jets generalization, pauses, data metric, packing rulings | LIVE (latest wins); the only record of many rulings |
| "Carried to Part 2 from the implementation of Part 1" (L929–1004) | Seven performance items plus hard typing and the measured slowdown | LIVE (owed work) |
| "What remains, in groups (2026-11-15, 15:34)" (L1006–1064) | Grouping of open rows | Heading date stale (content updated to 2026-11-16, 16:45); the seven open rows it lists are still open (Part 2). "Outside the list" (L1061–1064) is LIVE |
| "How to read the status column" (L1066–1078) | Legend | REFERENCE |
| Sections 0 to 9 (L1080–3140) | The rows with their deliberation notes, oldest first inside each row | RECORD with LIVE rows; many notes record superseded states (marked in place) |
| "After the target" (L3142–3145) | Items left out on purpose | LIVE (open) |

Pointers out of my set (other agents): `REVIEW_DECISIONS.md` (decisions 1 to 9 of 2026-11-14; entries 88 to 122),
`PART1_PLAN.md` (sections 2.4, 3, 8, 11), `SAMPLE_VARIABLES.md`, `TYPE_CATALOG.md`, `NOTATION_HISTORY.md`,
`DESIGN_AFTER_REVIEW.md`, `EXECUTION_PLANS.md`, `SAMPLING_AUDIT.md`, `DATA_METRIC_PLAN.md`, `PACKING_PLAN.md`,
`PACKING_PLAN_NOTES.md`, `implementation/M_ARC_DECISIONS.md`, `implementation/LOG.md`, `implementation/bench/`,
`T3POLYNOMIAL_SCALING_SURVEY.md`, `T3POLYNOMIAL_JET_USE.md`, `reviews/jet_group_plan/`, `reviews/packing_plan/`,
`reviews/notation_2026-11-15/`, `scripts/review/*.py` (prototype checks cited throughout TD; O-26: kept as records
that run against `v2026.5.0`).

---

## 2. What was done

As TD records it (commit hashes from `git log` of TD where TD gives none).

- **2026-11-14.** A review produced `REVIEW_DECISIONS.md` decisions 1 to 9. Nick then found it "had leaned on
  preserving old behaviour and on the sequencing of the refactor" (L14–15).
- **2026-11-15.** TD drafted at Nick's request as a list of questions. Ground rules 0.1 to 0.8 and scope guidance
  1.1 to 1.3. Decided that day: 2.1, 2.2, 2.6, 2.7 (assessment `scripts/review/order0_assessment.py`: order 0 is
  exactly the plain program, bitwise), 6.6 (04:04), 2.8 (04:11), part of 6.2 (04:22), 9.4, 9.5 (05:39 to 05:50);
  pause 05:53. Afternoon: 2.4 (16:10), 2.5 (16:49, 17:00), 6.7 (17:00 to 18:32), 2.3 (18:37), 2.9 (19:08, reopened
  19:14, decided 19:32, corrected 19:50), coding rules (19:50), "public" variables (21:35 to 21:57), notation 9.6
  (23:23) with 3.1.
- **2026-11-16.** 00:03 to 04:46: 5.1, 3.6, 3.7, 3.3, 4.1, 4.3, 4.2, 4.4, 3.2, 4.5, 3.4, 6.5, 6.2, 6.4, 6.3, 8.2
  (name `Oracle`), 9.2, 5.2, 5.6, 5.5 reversed then partly moved, 8.1; pause. 13:03 to 16:45: 8.3 (three parts), 8.4
  with derivative mode moved out (15:12), oracle-as-description and batch (15:44), 9.3 (15:58), 9.7 (16:03), 5.4
  (16:26, `lens` 16:35), the two-part split (16:45, `652b9755`). Evening: small items, the names table and N16
  (18:13 to 18:35), O-1 to O-35 (19:11 to 20:59), the implementation process (20:51), **plan approved 21:16:
  `PART1_PLAN.md` at `9d070e1`, 21 slices P0 to P20** (commit `ad8c1c79`).
- **2026-11-17.** P1 built (`3fcfbe72`, "jet_contract and GroupLengths"); in its review: contraction order deferred
  (01:51), site group `S` removed (02:23), affine group `A` kept (02:31), several-variable jets a "future feature"
  (02:35). P3's review: `kind` argument on the dual-jet helpers (12:02). 13:31 to 14:44: one jet group of any number
  of axes, the interface generalized from the start, letter `J`, entries order 0 only. 16:21 to 16:26: O-36 to O-47.
  Pause before the new slices (`872e4cf9`).
- **2026-11-19.** Changed plan signed off (`PART1_PLAN.md` at `48a1af4`); rows amended for jets (`96196427`); agents
  switched to Opus 5.5 high, same pair kept; **draft PR #26 opened, so CI runs on the branch** (P1 to P4 had never
  run on the floor leg); `error_table=True` confirmed.
- **2026-11-20.** First pause (after P4a to P4d): Claude's minor decisions reviewed; integer `order` raising
  confirmed; a `conftest.py` guard on `subTest` labels approved. P5 built (`9a94b887`, "Engine A, the declared
  graph and the plain grade of the probe kind"). "Same value" defined as within rounding. Second pause (after P5 to
  P11): corewise made first-class (P12 forward derivative, P13 frontend methods incl. the corewise Hessian), O-48 to
  O-50, structural stack checks kept.
- **2026-11-21.** P13 finding A (documented, not guarded); third pause: `keep=` (P14) replaced by
  `computed_names`; `frame_form` kept and `frame_shape` added (P14b); notes carried to P16; `from_t3` to raise;
  P16's D1 (`Geometry.point_data`) and D7 (top-level exports); P16 first part built (`eb4d5732`, "the fitting layer
  on the oracle"); sampling audit decisions 1 and 2 (the data metric); measured slowdown explained.
- **2026-11-22.** Notation `P`/`Q`/`M`/`[G]`; the data-metric plan's Q1 to Q12, `blocks_to_weight`, the defaults
  principle, weighted block sums (commits `ccf10b0a` to `ccc6cb44`). The M arc (M0 to M5) was then built (not
  recorded in TD; `CLAUDE.md` says complete).
- **2026-11-24/25.** Packing rulings; `PACKING_PLAN.md` rev. 5 (K0 to K7, before P17) signed off by its critic and
  by Nick (`1eda7fc8`). K0 later deleted the old kernels (`282b46a9`; not in TD).
- **Library facts TD states**: `jet_contract(subscripts, *operands, lens, order, over_orders)` and `GroupLengths`
  (P1, rebuilt in P4a: 41 strings became 29, product strings 12); `dense_probe/apply/entries` (P2, P4b);
  `sampling_definitions._einsum` passes `optimize='greedy'` (P4b) because the floor leg hung; the expected-failure
  marker test in `tests/test_jet_contract.py`. No test counts are given in TD. Checked in the code today: `GroupLengths`
  has fields `P, W, K, C`; `HeldVariables`, `computed_names`, `frame_form`, `frame_shape`, `affine_jet`,
  `index_to_one_hot`, `PackedVectors`, `LeastSquaresOracle`, `LeastSquaresBatch`, `local_model`, `pack_batch`,
  `error_table`, the per-kind `*_data_metric` exist; `point_value_and_gradient` and the `from_t3` raise do not yet.

---

## 3. The design as it stands

The latest statement wins; "(was: ...)" gives what it replaced.

### 3.1 Scope and ground rules

- **Ground rules 0.1 to 0.8** (L1084–1093, Nick's): compatibility is not a criterion (breaking accepted); target
  before sequencing; design as if writing today; a consumer (T3Polynomial first) must use every addition without
  rewriting the optimizers or changing T3Toolbox; code statically readable (immutable basic types, no containers
  whose contents must be inspected, each array its own argument); users control performance, target scale is very
  large sharded problems, small CPU timings decide nothing; keep it simple, avoid state; tolerance tests for numerics,
  exact tests for structure.
- **Scope** (1.1 to 1.3, guidance, L1103–1141): everything downstream of sampling may be redesigned (fitting,
  optimization, frontend and backend sampling); T3-SVD, orthogonalization, T3 addition and the flagship data
  structures are off limits. Fixed inputs: both layouts, both backends, `W`/`K`/`C`, the four frame stores, Tucker
  sharing (another handling only if it loses nothing). Geometry: existing frame construction, projection, lift and
  retraction keep signature and behaviour; new functions may be added beside them; tangent-specific code in the
  tangent class, general code in the geometry. No hard ranking of criteria.
- **Two parts** (L97–153). Part 1 = what is computed; Part 2 = how (plans, performance), changing no number. Test:
  does an item change a result, a name or an interface? Part 2 adds optional arguments and fields to Part 1's
  interface, never changes it. Part 1 is the reference Part 2 is tested against. Part 1 is not released alone; both
  parts stay on the branch until done (small item 4). A dry port of T3Polynomial's main fit is part of "done" (item 5).
- **"The same value" means equal within rounding** (2026-11-20, L720–726): reordering a contraction or sum is fine;
  removing an orthogonalization is typically not (stability). Bitwise equality has low weight.
- **The two users** (19:54, 20:04, L310–327): frontend (OO) and backend (purely functional on basic types, limited
  exceptions such as `HeldVariables`) users must each do every important operation in their own layer; nontrivial
  logic lives in a backend function the frontend calls. The backend has **no safe mode** and makes no checking
  guarantees, but supplies a **checker** for everything the frontend checks.
- **Library-wide principles from packing** (L919–921): **G2** liberal in, canonical out (sampling and downstream);
  **G3** one mathematical operation per function, one return type, the engine its one exemption; a `kind` argument
  is split into per-kind functions when the computation or the structural check depends on the kind.
- **New groups rule** (2026-11-17, L445–447): a new optional axis group needs good reason and deliberation.

### 3.2 Jets (after the generalization of 2026-11-17/19 and the notation of 2026-11-22)

- **Taylor coefficients are the only form** in sampling, fitting and optimization (2.1, 2.2). Derivative data are
  converted before fitting by standalone functions (product of factorials `k_1! ... k_m!` per slot); no fitting
  function, oracle, display or sampling method has a keyword for it (2.3 as amended 15:12; was: an opt-in keyword).
- **A jet in `m` variables** is a polynomial in `s_1 ... s_m` truncated by a **box** (each `s_j` to power `n_j`),
  never by total degree, because the dual pairing (top/corner coefficient of the product) survives only in the box
  (L532–539). Data measured to a total degree go in the box with weight zero on unmeasured slots (2.5 amendment).
- **`order` is a tuple only**: `order=(3,)`, `()` for no jets; an integer raises (O-36, re-confirmed 2026-11-20).
  It is never inferred from shapes. Every jet-carrying array has `m = len(order)` leading jet axes.
- **Inputs are jets**: `ww[i]` has shape `F_in,i + W + (N_i,)` with its own jet sizes (any number of slots; was `J_in_i`);
  there is no `pp` (was: `probe(ww, pp=None, order=0)`, and before that "input always affine", 2.6). The line
  `w + s p` is built by `affine_jet(ww, *directions)`. "Affine" is no longer a concept: a two-slot partner.
- **Entries has no jets** (2026-11-17, 14:44): its functions take `index` and no `order`; its oracle/batch takes
  `order=()`; `index_to_one_hot(index, shape)` lets a user get the old behaviour through apply. The released
  `entries_derivatives` is removed (upgrade note owed).
- **Jet products**: `jet_contract(subscripts, *operands, lens, order, over_orders)` is `contract` with the jet group
  `P` multiplying as truncated polynomials (letter: `P`, 2026-11-22; was `J`, and before that `T` for a full jet and
  `A` for an affine one). The output's jet shape is an explicit argument with no default. Which operand is carried
  and which is taken one coefficient at a time is read off the static jet sizes. A term with no `P` in the output is a
  **readout**: the corner coefficient. `GroupLengths(P, W, K, C)` (axis counts) is passed whole to every call so a
  wrong-rank operand raises. `[G]` in shape families marks structural presence; any group may be empty.
- **`over_orders`**: `'scan'` (one jet carried and shifted one slot per step, through `xscan`: a real `lax.scan` only
  with jax on the uniform layout) or `'loop'` (slices). In Part 1 the engine sets `'scan'` on uniform and `'loop'` on
  ragged, as the library ran before; for `m >= 2` both loop (O-38). The user's choice is Part 2 (row 2.9).
- **Dual jets** (2.4, 9.5): data and residual have the type of `z`, in forward order. The misfit's inner product is
  slot by slot, with no reversal. Dualization is one step at the seed: the metric, then the **turn** (a flip of every
  jet axis). Tilde variables are stored turned, including held ones; `w_tilde` names the seed. Sign: `r = S(x) - data`.
  `Q` is reserved for the dual-jet group in turned form (Part 2's typed grammar).
- **Uniform layout**: every slot along a jet axis is data; no mask on jet axes, no checker (O-45).

### 3.3 Variables and kinds

- **Notation (9.6, 3.1)**: a variable is named by the side of a cut edge contracted (`mu` left of a bond, `nu`
  right of a bond, `xi` leaf below a Tucker edge, `eta` trunk above it), then the basis where it is not the usual one
  (`nu_L`, `eta_D`, `mu_R`, `xi_U`), then the grade (`_dot`, `_tilde`, `_tilde_dot`). `gamma` became `nu_L`, `zeta`
  became `eta_D`. Reference: `SAMPLE_VARIABLES.md`. Arrows (9.5): an arrow shows the way a vector travels; leaving =
  plain index, entering = dual; a contraction joins two ends of one arrow; frame arrows point away from their store;
  described as left-to-right, right-to-left, bottom-to-top, top-to-bottom ("left"/"right"/"up"/"down" alone name
  stores).
- **Kinds are closed** in the sampling layer (3.4): three strings `'probe'`, `'apply'`, `'entries'` (9.2). Output is
  `z` for every kind (3.5). The open extension point is the **oracle** in the fitting layer (resolves
  `dev/OPEN_QUESTION_extension_surface.md`, still to be written there).
- **Every variable of a kind's graph, at every grade, can be wanted and held** (6.4); wanting never changes a value.
  The table of variables is written by hand in the docstring and tested exactly against the engine's declared graph.
- **Tilde names mean the residual's adjoint sweep** (3.3); the direction's sweep is reached by passing `Jp` as the
  residual. `nu_L` stays, computed only for `Kp` or the value through `D` (3.2).
- **The sample stack on outputs** (3.7, 2026-11-20): `sum_over_samples=True` touches only core-shaped outputs (`g`,
  `JtJp`, `Kp`); `z`, `r`, `Jp` and edge variables are per sample; `f`, `r_block_sumsq`, `Jp_norm_sq` always summed.
  Unsummed `W` lands in `W + K + C` order.
- **Zero tilde names** on apply and entries (`xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot`) are unknown
  names whose message says they are zero there. On a corewise call names carrying a basis are refused (O-13).
- **Corewise is first-class** (2026-11-20): forward derivative, transpose and Hessian, frontend and backend.

### 3.4 The frame and the value

- **Frame = `(D, U, L, R)`; `(D, L)` is the base point** (4.1). Optional centers `(Vc, Hc)`: with `Vc` the value is
  `eta[i]` through the center (no extra sweep); without, it goes through `D`. The backend geometry's `frame(x)`
  returns `(frame, centers)` (O-4); so does the aligned padded frame (2026-11-21, reversing Claude's P15 ruling);
  frontend geometries keep returning frame objects.
- **A corewise call** passes the point's cores `(B, G)` where a frame would go; the structure says which, visible
  under `jit` (small item 1). Readers: `frame_form(frame) -> (layout, call)`, `frame_shape(frame)`.
- **Frame consistency** (4.2 as amended by O-5, O-6): backend has residual checkers only
  (`fv_frame_consistency_residual`, now free of dense tensors; `fv_centers_consistency_residual`; uniform twins).
  The frontend checks, in safe mode, only a frame the caller supplied (`start_frame`, `local_model(frame=...)`): `L`
  against `R` through `D`, once when the model is built, via a cached `T3Frame.consistency_residual`. Centers are not
  checked in the frontend; `U` is not checked. Never through a dense tensor.
- **Trial points** (4.3): three policies (a: raw cores; b: a frame per trial with its plain variables held, the
  default; c: a frame per trial with the gradient). **Part 1 builds policy a only**, with centers in place.
- **Tails** (4.4): arbitrary tails, unchecked; the boundary vector is ones sized by the end bond. Required of every
  function the refactor writes or touches, not of the rest of the library (02:16).
- **Geometry owns projection, lift and exact-Hessian assembly** (4.5); the engine returns blocks before projection
  and takes the lifted direction `(D_dot, L_dot)` for `Kp`. Required member `Geometry.point_data(x_cores)` (D1).
- **`UniformTuckerTensorTrain.from_t3`** raises `ValueError` for `n` or `r` below a rank (pure change of
  representation; truncation belongs in `resize`), at the backend too (2026-11-21).

### 3.5 Functions and layouts

- **Step functions** (5.1): named by letter and grade only; the basis follows from the cores passed. "Seven terms"
  means seven families of contraction strings, not seven functions.
- **One set of step functions for both layouts** (5.2): layout detected from input structure as low as reasonable;
  sweeps through `xscan`; masks applied once on entry (packing: "the engine masks by selection", term defined in
  `PACKING_PLAN.md`), never inside a step; shapes read from operands; statics reach scan bodies through step variants
  or memoized factories, never closures.
- **Map-type operations** (5.3, open; Part 1 fix O-19): ragged loops; uniform maps one site at a time through `xmap`,
  for order 0 and jets alike. No site group `S` (was: `S`, added by Claude without asking, removed 2026-11-17).
- **Strings** (5.4): a literal contraction string for each placement of the direction stack `K`, at the call site
  inside the step function ("option A").
- **Contraction order inside a term** (5.5, open): Part 1 uses `contract`'s default (known slow on numpy).
- **Dtype** (5.6, O-11): absorbing — jax over numpy, lower precision over higher; the inputs that count are floating
  arrays that could affect the output; the engine creates no default-dtype array.
- **Dispatch** (rules of 2026-11-15, 19:50): numpy/jax inferred from inputs (`tree_contains_jax`), no `use_jax`;
  write generically with `get_backend`'s `xnp`/`xmap`/`xscan`; references are
  `docs/contributor/uniform_polymorphism.md` and `docs/contributor/scan_body_principles.md`.

### 3.6 The public interface

- **Engine** `sampling_variables(kind, frame, sample, want, order=(), y=None, block_weight=None, full_weight=None,
  variations=None, core_directions=None, Vc=None, sum_over_samples=True, held=None)` (current code signature;
  6.1/6.2 as amended). Returns a tuple aligned with `want`. No `plan` argument in
  Part 1. A missing required argument is a structural error. Backend only ("I would leave the engine to the backend").
- **`HeldVariables`** (O-8): frozen record, one slot per variable some other variable reads, dict-like reading,
  unknown names raise, `with_values(...)` returns a new object; lives in `backend/sampling_variables.py`; registered
  with jax only where importable. The engine trusts values and checks only shapes (6.5).
- **What the engine checks** (O-18 and 2026-11-20): only what it needs to run (unknown names in `want`, missing
  arguments), held shapes, operand ranks in `jet_contract`, and that every operand carrying a group agrees on its size.
- **`computed_names(kind, frame, want, **arguments)`** (2026-11-21): names a call would compute anyway; the engine
  returns exactly `want` (was: `keep=`).
- **Merged sampling functions (N16)**: the object evaluated at first, then the sample, then what is applied; keywords
  `order=()` then `sum_over_samples=True`; one name per thing (`x`, `frame`, `variations`, `ww`/`index`,
  `core_directions`; the transposes' data argument `c`, Q2). Frontend tangent transposes are static methods, frame
  first. Corewise trio `*_corewise_tangent` / `*_corewise_transpose` / `*_corewise_hessian` (O-48); a corewise
  direction is the pair of core tuples, never a `TuckerTensorTrain` (O-49); `core_directions` only, `variations`
  raises. Old positional calls to probe transposes are documented, not guarded.
- **Ambient transposes**: `t3_probe_ambient_transpose(ww, residual, sum_over_samples=False)`, apply likewise,
  `t3_entries_ambient_transpose(index, shape, residual, sum_over_samples=False)`; default `False` on purpose; never jets
  (O-43).
- **Dense references**: `dense_probe(T, ww, order=())`, `dense_apply(T, ww, order=())`, `dense_entries(T, index)`,
  backend only.
- **What goes** (6.3): every per-variable kernel (`compute_*`, `assemble_*`), every `*_derivatives` function,
  `tv_precompute_probe_frame_sweep` and `*_from_sweep`. Steps and terms are private. Old kernels are not kept as
  adapters (deleted in K0).
- **Forms (packing, 2026-11-24/25)**: the container is the form — a tuple or list of `d` arrays is ragged, one array
  is packed; no mixing, no guessing; no sampling function packs or unpacks; on the ragged layer every per-mode
  input is a sequence (entries index included). `PackedVectors` (packed array plus `mode_sizes`) is every per-mode
  object of the uniform frontend; `backend/packing.py` holds packers, unpackers, checkers; `frame_stack_shape` public.
  (Was: "the type is decided by `kind`, never by the object's type".)
- **Data preparation** (6.7, O-14 to O-16, O-34, O-35): standalone functions called when the batch is made; no
  fitting keyword. Code names now (split by kind under G3): `probe/apply/entries_data_block_norms`,
  `equalizing_weight` (filtered inverse `1/max(x, floor*max(x))`, relative floor default 1e-6; a zero block gets the
  floor weight), `probe/apply_rescale_direction`, `probe/apply_rescale_coordinates` (`scales` len `d`,
  `elm_shape=(Ni,)`), `t3_unscale_coordinates` and the methods `unscale_coordinates` (ragged and uniform). The two
  estimates (direction length, coordinate scale) are computed inline in the example, not shipped. Reachable from both
  tiers and from `t3toolbox.fitting`; `affine_jet` and `index_to_one_hot` also from top-level `t3toolbox`.
- **Derivative conversions** (code names): `probe/apply_derivatives_to_taylor`, `probe/apply_taylor_to_derivatives`,
  `derivative_block_weight_to_taylor`, `prepare_probe/apply_derivative_data` (returns factorial weight when none
  given). Entries at `()` returns data unchanged (O-47).

### 3.7 The data metric and weights (2026-11-21/22, revised 2026-11-24/25)

- **Typing**: `J: X -> Y*`, `J^T: Y -> X*`, `M: Y* -> Y`; `*` = algebraic dual (Q10). Types appear in signatures of
  both tiers (Q11).
- **The transposes' data argument** is `c`, an element of `Y`, paired with `z` slot by slot, no weight inside
  (audit decision 1; was `residual`). The corewise Hessian takes the same `c` (O-22).
- **The data metric** `M`: `gamma * omega^2 * r` elementwise, `Y* -> Y` (`gamma` the minibatch scale); later perhaps a
  loss Hessian. Public, split by kind: `probe_data_metric`, `apply_data_metric`, `entries_data_metric`, plus
  `LeastSquaresBatch.data_metric(r)` (was `data_metric(r, weight, minibatch_scale)`, kind-free; before that
  `data_riesz_map`). Dual-jet converters (`probe/apply_jet_to_dual_jet`, `..._dual_jet_to_jet`) are backend-public,
  frontend-private (Q9). Where a weight is zero, the backend divides by zero; the frontend raises in safe mode (O-20).
- **Weights**: `block_weight` (one number per block: probe `(d,) + F`, apply `F`, entries `()`) multiplied by
  `full_weight` (shape of `z`); a size of 1 allowed exactly on stack axes `W`, `C`, never structural ones, never `K`;
  `y` exact on `W` (was, in order: 2.5's `(d,)+T` exact shape; Q5/Q8's "full form only, no block form").
- **Defaults**: "unweighted" or "default" means weights of 1.0 in the object's natural coordinates (so derivative-data
  preparation returns factorials). With no weight, the misfit is the plain sum of squares of Taylor residuals, "subject
  to change" (2.5 asterisk).
- **Taylor coordinates everywhere**, one conversion at the boundary, data and weight together (Q7).
- **Minibatch scale** (O-21): part of the batch's inner product; multiplies `f`, `g`, `JtJp`, `Jp_norm_sq`, `Kp`,
  `f_resolution`; `r` and `Jp` are plain. The regularizer is not scaled.
- **Block sums**: `r_block_sumsq`, `y_block_sumsq` are weighted, `<., M .>` per block (was: unweighted plain sums);
  `f_resolution = <y, M y>`; the display shows the weighted ratio; its `(unwt ...)` header figure is dropped.

### 3.8 Memory and execution

- **Part 1 has no plan and no chunking**; the frontend's `chunk_size` goes; no signature has a `plan` argument. Large
  jetted fits regress in memory until Part 2 (T3Polynomial runs with `chunk_size=None` anyway).
- Rows 7.1 (a plan is an ordered tuple of scans over sample axes, each with a `hold`, plus a top-level `hold` and the
  `over_orders` setting), 7.4 (chunk sizes are array shapes, user reshapes with helpers) and 7.8 (`chunk_size` leaves
  the kind) stand as decided for Part 2. A `hold` lists variable names (9.2; `'sweep'` as a unit goes).
- **Gate memory** (2026-11-16, 21:02): never run sphinx and tests at once; implementer and reviewer never test at the
  same time.

### 3.9 The fitting layer

- **Oracle** (8.2, as reworded 15:44 and by packing): a frozen, hashable description with no arrays and one
  operation, `query(frame, batch, want, ..., held=None) -> (values, held)` ("query is better than evaluate").
  Required outputs `f`, `g`, `JtJp`, `Jp_norm_sq`; optional `Kp`, `Jp`, `r`, `r_block_sumsq`, `y_block_sumsq`,
  `f_resolution`, declared by a class attribute `optional_outputs` (O-7). `held` is any object, jax-carryable in a
  compiled program (O-30). Writing an oracle is backend-level work. The built-in is `LeastSquaresOracle`.
- **The batch knows its kind** (packing; was: oracle holds kind and order, batch all leaves): `kind` and `order` live
  in the batch, with methods `check`, `take`, `n_measurements`, `data_metric`; the oracle keeps `query`. The frontend
  has its own batch class of `PackedVectors`; `pack_batch` packs for the uniform layout.
- **Optimizers**: `newton_cg(geom, oracle, batch, x0, regularizer=None, ...)`; no `Problem` at the seam. Frontend
  `fitting.local_model(geometry, oracle, batch, x, regularizer=None, hessian=..., curvature_damping=None, frame=None)`;
  the six model factories, `least_squares_problem`, `LeastSquaresSetup` go; top level exports `LeastSquaresOracle`,
  `LeastSquaresBatch`, `local_model` (D7).
- **`LocalModel`** (8.1): geometry + oracle + batch + regularizer at one frame; holds frame and centers, `held`, `f`
  (and `g` in exact mode), companion, curvature state; never changes; `gn_quadratic` and `hvp` use the fused
  `Jp_norm_sq` and `JtJp` (no per-sample arrays); `residual` and `jacobian(p)` stay, via optional outputs.
  `held` is valid for one frame and one batch (documented; no runtime guard).
- **Minibatch** (8.3 part 2, reworded): `draw(rng)` returns a batch scaled by `n/b`; drawn indices kept
  (`drawn_indices`); `take` traceable with a static batch size; a user's oracle without a draw raises under MC-SGD/Adam.
- **Compilation** (8.3 part 3): five phases (build, gradient, CG solve, trial, stochastic step), outer loop on the
  host. Part 1 compiles the CG solve and the stochastic step, as before. Safe-mode checks run on the host, by the
  frontend, before a compiled program. MC-SGD over several steps in one program must stay possible.
- **Display** (8.4, O-42): reads the oracle and a batch; full table of errors per mode and per order, nothing reduced
  in display or stored record; multi-index columns row-major; `error_table=True` switches the table off (on
  `newton_cg`, `make_newton_display`, `format_newton_iter`); a validation set is a batch; floor `f_resolution`, else
  `eps |f|`, plus `eps |rho|` for the regularizer; an oracle without block sums gets the header only; nothing converted.
  Timing laps: `oracle` replaces `sweep` and `residual` (O-17).
- **`point_value_and_gradient(geom, oracle, batch, x_cores, regularizer=None)`** and its frontend twin (O-50, P17).

### 3.10 Names, verification, documentation

- **Correct is defined by the definitions** (9.3): every variable against its dense subnetwork; jets against the
  Taylor expansion; transposes and tildes against the dense Jacobian; `Kp` against the dense objective's second
  derivative. Identities are tests (adjoint identity, `<p, JtJp> = Jp_norm_sq`, `g` derivative of `f`, held = recomputed,
  plan/layout/backend independence, order 0 = first slot). Optimizers judged by outcomes, not old iteration counts.
  The old library was a one-time bridge (O-25: a temporary CI test file).
- **Reference module** of definitions, backend only (`backend/sampling_definitions.py`).
- **Documentation in layers** (9.7): engine docstring = index; one `docs/` page = home (naming, per-variable entries
  with diagram/definition/recurrence/shape/doctest, identities, dependency tables and diagrams generated from the
  declared graph and tested, O-23); one example = tour; a `.tex` derivation. `docs/paper_to_code.md` takes the
  notation map out of `CLAUDE.md` and the probing map of `docs/entries_apply_probe.md` (O-15, O-33);
  `docs/symmetric_probe_derivatives.tex` archived. No attempt at T4S-notation consistency (2026-11-15, 21:59).

---

## 4. Decisions

Who: N-own = "Nick, his own words"; N-agree = "Nick, agreeing to a recommendation"; Orch = orchestrator (Claude).

| Source | Decision | Who | Firm | Purpose / limit | In force? |
| --- | --- | --- | --- | --- | --- |
| TD r0.1–0.8 (L1084) | Ground rules (see §3.1) | N-own (L1082 "These are the maintainer's") | firm | Criteria for every row | Yes |
| TD r1.1–1.3 (L1103) | Scope and fixed inputs | N-own, 2026-11-15: "not hard answers but more principles to help guide judgement" | tentative (guidance) | — | Yes |
| TD "two parts" (L97) | Split into Part 1 / Part 2 | N-agree, 11-16: "Ok, let's do it." | firm | So the work can be held in mind | Yes |
| TD small items 1–6 (L155–181) | Corewise via `(B, G)`; consistency checks; old kernels deleted last; Part 1 not released alone; dry port in "done"; names table | N-agree ("Agree"; "Yes, last step"; "No, both parts are needed for the release") | firm | — | Yes, but item 2 reworded by O-6, item 3 by O-1/O-2 and K0 (deleted first) |
| TD r2.1, 2.2 (L1147) | Taylor coefficients only; derivative data prepared outside | N-own (15:12: "Ok, let's move it out and add the standalone conversion function like you suggest") | firm | One form, no branch in fitting | Yes |
| TD r2.3 (L1149, L1441, L2926) | Standalone derivative conversions; prepare fn returns `t!` weight | N-agree (18:37 "Yes, this is good"; keyword removed 15:12) | firm | Doctest required | Yes; names now per-kind |
| TD r2.4 (L1352) | Tilde = adjoint; forward order at seam; metric then turn at seed; stored turned; library's sign | N-agree (16:10 "1. Agree. 2. No preference ... Keep the libraries sign convention ... 3. Ok.") | firm | — | Yes (turn = flip of every jet axis) |
| TD r2.5 (L1412, L1424) | Default weight ones; weight shape `(d,)+T` exact | N-own (16:49 "do-nothing (ones) by default, with an asterisk ..."; 17:00 "Agree with ... shape weight proposal") | firm (default explicitly may change) | — | Default yes; **shape superseded** twice (Q5/Q8, then packing). **REVISIT** (c): three shapes in ten days |
| TD r2.6 original (L1166) | Input always affine; no several directions | N-own (11-15) | firm | — | No: reversed 11-17 (entries 118, 119). **REVISIT** (c) |
| TD r2.7 (L1153, L1159) | Order 0 is the same functions with no jet axis | N-own: "Do it only if order 0 loses no performance" | firm, conditional | Condition: no performance loss at order 0 | Yes; **REVISIT** (a): condition never measured at scale; at example size the engine is ~2x slower (overhead); Part 2 benchmark item 3 owes it |
| TD r2.8 (L1200) | Three kinds with an `order` | N-own 04:11: "Yes, let's make the fitting layer consistent." | firm | — | Yes; entries without jets since 11-17 |
| TD r2.9 (L1453–1569) | Truncated product; scan (default) or loop through the plan; xscan dispatch | N-own (19:32 "Let's have two options, controllable by the user through the Plan abstraction ... The scan is the default"; 19:50 correction) | firm | Program size constant in order; memory | Yes for Part 2; Part 1 sets scan/loop by layout |
| TD r3.1 (L1587) | Letters, basis, grade as name primitives | Orch: "That this closes 3.1 is Claude's reading of his decision" | not recorded | — | Yes; **REVISIT** (d), minor |
| TD r3.2 (L1590) | `nu_L` stays | N-agree, 02:16 "3.2: Agree with proposal." | firm | — | Yes |
| TD r3.3 (L1657) | Tilde names = residual's sweep | N-agree, 01:36 "Proposal confirmed." | firm | — | Yes |
| TD r3.4 (L1603) | Kind closed; extension point is the oracle; forward-only probing left off | N-agree, 02:22 "Agree with split. I have been wanting to do something like this for some time."; 02:28 "Leave it off this arc. Nice to have not need to have." | firm | Answers `OPEN_QUESTION_extension_surface.md` | Yes |
| TD r3.6 (L1630) | Data and weight are engine arguments; weight on `f` too; one public dual-jet helper | N-own, 01:04 "There needs to be consistency between f and its derivatives ..." | firm | — | Principle yes; form superseded by data metric (per-kind, `block_weight`/`full_weight`) |
| TD r3.7 (L1671) | What happens to `W` on each output; transposes sum by default | N-own, 01:26 and 01:32 ("Confirmed. The table ... is what I want.") | firm | Avoid transposes/reordering | Yes; refined 11-20 |
| TD r3.7 details (L1688) | `f` keeps `C`, `Jp_norm_sq` keeps `K+C`, `r_block_sumsq` keeps `C` | Orch ("not spoken of in his answer") | not recorded | — | Unknown; **REVISIT** (d) |
| TD r4.1 (L1743) | Optional centers `Vc`/`Hc`; frame construction returns them; wrong centers error in safe mode | N-agree, 01:52 "Agree with proposal ... wrong centers should error in safe mode"; 01:54 "Agree with Vc, Hc." | firm | Saves a sweep for probe | Yes (frontend no longer checks centers, O-5) |
| TD r4.2 (L1770) + O-5, O-6 (L255–266) | Consistency a precondition; never dense; frontend checks caller-supplied frames only | N-own, 02:07 "Runtime safety checks must not go through dense ..."; O-6 "Backend importing from frontend is not acceptable ... There is no such thing as safe mode in the backend." | firm | Memory | Yes |
| TD r4.3 (L1783) | Three trial policies, default b | N-own, 01:59 "Add all three as options, default to (b)" | firm | Rests on Claude's unmeasured estimate that A ≈ F | Yes, Part 2 (Part 1 has a) |
| TD r4.4 (L1806, L1819) | Arbitrary tails, unchecked; limited to functions touched | N-own, 02:12 and 02:16 | firm | Arc already too big | Yes |
| TD r4.5 (L1827) | Projection, lift, Hessian assembly stay in geometry | N-agree, 02:16 | firm | Keeps sharing a wrapper | Yes |
| TD r5.1 (L2046) | Step functions by letter and grade, basis from cores | N-own, 00:23 "There is no need for extra step functions if they literally do the exact same things" | firm | — | Yes |
| TD r5.2 (L2053) | One set of steps for both layouts; mask once | N-own, 03:11 | firm | — | Yes; re-affirmed 11-17 ("Sweep polymorphism ... is intended and stays") |
| TD r5.4 (L1974–2038) | Literal string per placement at call sites | N-own, 16:24 "Option A ... so the code is more self-documenting." | firm | Readability | Yes |
| TD r5.4 `lens` (L2012) | One record of all group lengths at every call | N-agree, 16:35 "I'm ambivalent regarding lens. Let's go with it." | tentative | Strictness | Yes (`GroupLengths`) |
| TD r5.4 `S` (L439–458) | Site group `S` removed; rule on new groups | N-own, 11-17 "S should go." | firm | Over-abstraction | Yes. `S` was **introduced by Claude without raising it** — story |
| TD r5.4 `A` kept (L459–483) | Affine group `A` kept | N-agree, 02:31 "Ok this is convincing. Let's keep A." | firm | — | No: merged into one jet group 13:31 same day. **REVISIT** (c) |
| TD jets note (L518–618) | One jet group of any number of axes; box truncation; explicit output shape; interface generalized now; letter `J` | N-own, 13:31 "The generalization is to allow jet axis groups of arbitrary size ..."; 13:58 "I would like to generalize it from the start ... This release is already mega-breaking"; 14:44 letter `J` | firm | Avoid future breaking | Yes (letter now `P`) |
| TD O-36 (L623, L705) | `order` tuple only; integer raises | N-own "Agree. Order is a tuple only."; 11-20 "having plain integers order raise per O-36 is correct and makes sense." | firm | Avoid silent misreading | Yes |
| TD O-44 (L640) | No default `order` on the oracle; `()` default on sampling functions, trap shown in docstrings | N-agree "Go with recommendation (b)" | not recorded | — | Yes; **REVISIT** (a): keeps the silent misreading (an input jet read with `order=()`) that O-36's rationale forbids |
| TD O-45 (L646) | Jet-axis slots on uniform are data; no mask | N-agree, 16:26 "Agree with proposal. Every slot along a jet axis is data." | firm | — | Yes |
| TD O-37–O-47 others (L626–645) | Exports, loop for m>=2, `rescale_direction` lengths, one-hot dtype, display columns + table option, ambient no jets ever, entries `order=()` | N-agree / N-own (O-43: "there is no plan to add jetting to ambient transposes in the future") | firm | — | Yes |
| TD entries (L604) | Entries is order 0 only; `entries_derivatives` removed | N-own, 14:44 ("it is not clear what the function should be") | firm | No derivative off the grid | Yes |
| TD N16 (L188–221) | Argument rule: object, sample, what is applied; one name per thing | N-agree, 18:13/18:18 "I like your proposal, let's go with it" | firm | First-principles form | Yes (keywords amended for jets) |
| TD ambient (L223) | Ambient transposes follow the rule, `sum_over_samples=False` | N-own, 18:35 "take the rule's order and names, default sum_over_samples to False" | firm | Sum folds `W` into CP rank | Yes |
| TD r6.1 (L2156) | Engine public; held as keyword arguments | N (11-14 decisions) | firm | — | Held form superseded by O-8 (`held=` object); row not amended |
| TD r6.2 (L2166) | Engine signature sketch | N-agree, 02:34 "Perfect. sketch looks good" | firm as sketch | — | Superseded in detail (no `pp`, no `plan`, weights split); row amended for jets only |
| TD r6.3 (L2310) | Public functions; kernels and `*_derivatives` go; no adapters | N-own, 02:40 "Confirmed. Exactly what I intend." | firm | — | Yes |
| TD r6.4 (L2195) | Every variable wantable/holdable; hand table tested against declared graph | N-own, 02:37 "Table written out and tested against the declared graph." | firm | — | Yes |
| TD r6.5 (L2209) | Check shapes, trust values | N-own, 02:31 "Check shapes, trust values. Also, I want to leave it open to the user ..." | firm | Modified variables allowed | Yes |
| TD r6.6 (L2356) | `probe(ww, pp=None, order=0)` | N-own, 04:04 "Perfect." | firm | — | No: `pp` reversed 11-17 ("Definitely I prefer having one ww plus order as the API"). **REVISIT** (c) |
| TD r6.6 reach (L2363) | Pattern covers apply, entries, transposes, `T3Tangent`, uniform twins | Orch ("Claude's reading ... to be corrected if wrong") | not recorded | — | Effectively adopted via N16; **REVISIT** (d) |
| TD r6.7 (L2404, L2459, L2571) | Standalone preparation; equalizing = block norms + relative filtered inverse; no keyword | N-own (17:04 "Yes, agree with ... relative floor, and two-function split"; 18:32 rescalings; 15:44 "Confirmed both") | firm | Rule: any later keyword does loss-only preparation | Yes |
| TD r6.7 zero block (L2409) | A zero block gets the floor weight, no special case | Orch ("agreed to the relative floor without naming this point") | not recorded | — | Yes; **REVISIT** (d) |
| TD r6.7 example (L2415) | Example: bad fit as given, good after preparation | N-own, 17:04 | firm | Deliverable | Owed (§5) |
| TD r7.1, 7.4, 7.8 | Plan form; chunk sizes as shapes; `chunk_size` leaves kind | N (11-14 / 11-16) | firm | — | Waiting for Part 2 |
| TD r8.1 (L2584) | `LocalModel` as holder of local information; `Jp_norm_sq` | N-own, 04:24 "It serves as a holder for local information at a point ..."; 04:46 "1. Go with Jp_norm_sq. 2. confirmed." | firm | User's own optimizers | Yes |
| TD r8.2 (L2953) | Oracle data structure, name `Oracle` | N-agree, 02:52 "Oracle is ok, let's go with it." | firm | — | Yes (now holds no kind/order) |
| TD r8.3 part 1 (L2760) | One operation with `want`, `held` in and out | N-own, 13:51 "I have a greater appreciation for your original design with oracle.evaluate. Let's go with that" | firm | State explicit, not hidden | Yes (`query`) |
| TD r8.3 part 2 (L2774) | Draw returns minibatch; scaled to estimate full; regularizer unscaled; indices kept | N-agree, 14:07 "1. Agree. Settled." "2. Your lean." | firm | — | Yes (draw returns a batch since 15:44) |
| TD r8.3 part 3 (L2811) | Five phases; host loop; safe-mode on host; traceable `take`; multi-step MC-SGD later | N-agree, 14:30 "Confirmed" | firm | Nothing may block multi-step MC-SGD | Yes |
| TD oracle/batch (L2506) | Oracle a description, data a batch argument; no equalizing keyword | N-own, 15:38 "newton_cg(geom, oracle, batch, x0, regularizer=None, ...) is ideal ..."; 15:44 "Confirmed both" | firm | Condition: without complicating code or forcing perf tradeoffs | Yes; kind/order moved to batch 11-25. **REVISIT** (c) for "the oracle is all static, the batch is all leaves" |
| TD r8.4 (L2886, L2926) | Display reads oracle+batch; full table; nothing converted | N-own (14:43 "should not reduce this information over any axis"; 14:57 "1.,2.,3. are confirmed.") | firm | — | Yes; block sums now weighted |
| TD r8.5 (L2980) | Shared sample vectors | N, 11-14 | parked | Low priority | Parked |
| TD r9.2 (L3072) | Three kind strings; `'sweep'` unit goes | N-agree, 02:56 "Confirmed." | firm | — | Yes |
| TD r9.3 (L3041) | Correct defined by definitions | N-own, "I agree wholeheartedly" | firm | Checks double as documentation | Yes |
| TD r9.4 (L3115) | "Optional axis", letter `T` | N-own (11-15) | firm | — | Superseded (`J`, then `P`; "jet shape"/"jet sizes") |
| TD r9.5 (L3118–3140) | Arrow convention and direction words | N-own (05:47 "All good except the name suggestion"; 05:49 wording) | firm | Diagrams worth the risk | Yes; base-point exception wording is Claude's ("to be corrected if wrong") |
| TD r9.6 (L3088) | Notation locked | N-own, 23:23 "I want to lock in this new notation." | firm | — | Yes |
| TD r9.7 (L3014) | Documentation layers; reference module shipped | N-own, 16:03 "1. Yes, this is exactly right." "2. Yes, good idea." | firm | — | Yes (P19) |
| TD O-1/O-2 (L236, L252) | No benchmark gate in Part 1; compare with 2026.5.0 in Part 2 | N-own, "let's move this gate to the performance work in part 2." | firm | — | Yes |
| TD O-3, O-4, O-7, O-9, O-12, O-13, O-17, O-23, O-26, O-29–O-35 | Routine plan points accepted "as proposed" | N-agree ("Agree with all O-29 -- O-35. Names approved.") | firm | — | Yes, except O-29 (`check_batch` on oracle) superseded by `batch.check` |
| TD O-8 (L267) | `HeldVariables` dict-like frozen record | N-own, 19:30 "We are dancing around the fact that the natural datatype for held variables really is a dictionary ..." | firm | An acknowledged exception to ground rule 0.5 | Yes |
| TD O-10 (L286) | `jet_contract` told the form over orders, not the layout | N-agree, 19:35 | firm | — | Yes |
| TD O-11 (L247) | Dtype: floating arrays that could affect output count | N-own | firm | — | Yes |
| TD O-14–O-16 (L300–308) | Estimates not shipped; paper map to `docs/`; preparation in both tiers | N-own ("compute inline, do not ship at this time"; "Both backend and frontend") | firm | — | Yes |
| TD O-18 + checking rules (L318–351) | Backend gives checkers, not guarantees; engine checks only what it runs on; engine backend-only | N-own, 20:04 "The backend is explicitly looser with checking requirements ..." | firm | — | Yes |
| TD O-19 (L354) | Part 1: xmap one site at a time on uniform | N-own, 20:28 "Let's do the xmap style one (less memory) temporarily. This must be revisited in Part 2." | tentative (explicitly temporary) | Part 1 only | Yes, Part 2 |
| TD O-20 (L358) | Zero weight: raise in safe mode, divide otherwise | N-own | firm | — | Yes |
| TD O-21 (L371) | Minibatch scale on data inner product; "plain" block sums | N-own view, recorded "as Claude then put it" | firm | Minibatch a "self consistent universe" | Yes, except "plain sums" (superseded 11-22) |
| TD O-22 (L381) | Backend corewise Hessian takes `c`; no frontend method | N-agree | firm | — | Frontend method added 11-20. **REVISIT** (c) |
| TD O-24, O-25 (L363) | Switch slice split in two; bridge test file from P6 to P19 | N-own ("Split. Two commits.") | firm | — | Done/obsolete (old kernels deleted in K0) |
| TD O-27/O-28 (L388) | `dense_*` functions, backend only | N-agree | firm | — | Yes |
| TD implementation (L419, L667–692) | Implementer + reviewer pair, Opus 5.5 high, kept; three pauses; small decisions logged | N-own, 11-19 "For small issues or things which are clear, please make the decisions and log them ..."; "Please think from first principles ... use judgement rather than blindly following rules." | firm | Departures from rows raised with him | Yes |
| TD P3 note (L498–516) | `kind` argument on three-in-one functions; type decided by `kind`, never object type | N-own, 12:02 "A kind argument is acceptable and sometimes even desirable ..." | firm | — | No: superseded by packing (container is the form; G3 split by kind). **REVISIT** (c) |
| TD P3 note (L514) | Public `check_coordinate_scales`; frontend `rescale_coordinates` its own function | Orch ("decided by Claude in this slice, as minor") | firm | Checker rule | Yes |
| TD first pause (L700–718) | Claude's minor decisions of P4a–P4d agreed; test cut held in reserve | N-agree | firm | — | Yes |
| TD "same value" (L720) | Within rounding | N-own, 11-20 "We do not require bitwise identical results." | firm | — | Yes |
| TD second pause (L728–761) | `sum_over_samples` semantics; oracle won't ask for unsummed blocks; corewise first-class; re-gauging later; zero tilde names; no public names reader; O-48–O-50; stack checks | N-own / N-agree ("a feature people expect ..."; "I'm ambivalent ... let's go with your recommendation"; "Yes, keep the checks. Strongly agree.") | firm, except zero tilde names (tentative) | — | Yes |
| TD (L763) | Old positional transposes calls documented, not guarded | N-own (declined keyword-only: "compromises the design for (anti-)compatibility") | firm | — | Yes |
| TD (L772) | `computed_names` replaces `keep=` | N-own (third pause) | firm | Output predictable from inputs | Yes; `keep=` was P14's, **REVISIT** (c) record only |
| TD (L786) | `frame_form` kept; `frame_shape` added | N-agree | firm | — | Yes |
| TD (L792–811) | `held` per frame and batch; `f_resolution` misfit only; padded frame returns centers; `pack_sample`/`pack_data` | N-own (item 3 reverses Claude's P15 ruling) | firm | — | Yes (pack names later reworked by packing) |
| TD (L813) | `from_t3` raises below a rank | N-own: truncation "belongs in `resize`, not in a conversion" | firm | Pure conversion | Decided; **not built** (§5) |
| TD (L823) | D1 `point_data`; D7 exports | N-agree | firm | — | Yes |
| TD (L829) | Audit decisions 1, 2: transposes take `Y`; diagonal weight broadcastable | N-own | firm | Full operator out of scope | Yes (weight form revised by packing) |
| TD (L839) | `P`/`Q` letters, `M` metric, `[G]` | N-own (declined `Omega`) | firm | Collisions with `J`, `W` | Yes |
| TD (L850–896) | Data-metric Q1–Q12, `blocks_to_weight`, defaults principle, weighted sums | N-own / N-agree ("these are algebraic duals"; Q1 "equally good") | firm | — | Q1/Q3 (kind-free `data_metric`) and Q5/Q8 (no block form) superseded by packing; `blocks_to_weight` not in code (superseded by `block_weight`?). **REVISIT** (c) |
| TD packing (L898–927) | Forms, weights, batch knows kind, `PackedVectors`, G2, G3, K0 first | N-own ("I sign off on the design", 11-25); details in `PACKING_PLAN_NOTES.md` | firm | — | Yes |
| TD Part 2 item 1 (L966) | Contraction order deferred to Part 2, "clearly marked so we don't forget" | N-own, 01:51 | firm | — | Yes (open) |
| TD Part 2 typing (L931) | Hard typing of `jet_contract` and the graph | N-own, 11-22 | firm | — | Part 2 |

---

## 5. Open items

Scheduling as TD states it; "closed?" says whether a later note or the code closed it.

### A. Rows still open (held for Part 2, "one sitting on performance hooks and defaults")

1. **5.3 sites scanned or vectorized** (L1843, L354, L980). Per variable, map one site at a time or all at once on
   the uniform layout; default; which variables admit which. Part 1: `xmap` one site at a time (O-19, "must be
   revisited"). If all-sites, it is uniform code with the `d` axis, not a shared step with a site group. **Part 2.**
2. **5.5 contraction order inside a term** (L1845, L1852–1910). Granularity (per term function or per use — Nick
   "unclear"), the plan field's form (a plain tuple of operand-position pairs, spelled per backend), helpers (flops vs
   intermediate memory vs measured; "needs a design phase"), and Claude's unconfirmed reading of an order with jets
   (the operand paired with the core first is the one taken coefficient-wise). **Part 2.**
3. **7.2 defaults** (L2471, L2485): the default plan, what a model holds between calls, which phases are compiled by
   default, which minibatch draws ship. **Part 2.**
4. **7.3 where the plan lives** (L2472, L2487): model, solver parameter (Nick: chunk size is conceptually a solver
   parameter), or a field of the least-squares oracle. **Part 2.**
5. **7.5 inert padded samples for entries** (L2474, L2490): the 0/1 mask was accepted "with the maintainer's
   reservation on record". **Part 2.**
6. **7.6 automatic sizing** (L2475): compiling to confirm a size is costly; names of sizing and pad-and-reshape
   helpers (`estimate_chunk_size`, `max_chunk_size_within`, `chunk`, `unchunk`, from 9.2); the "measure" policy
   (`EXECUTION_PLANS.md`). **Part 2.**
7. **7.7 sharding and device placement** (L2476). **Part 2.**
8. **8.5 shared sample vectors** (L2502): parked. **Unscheduled.**

### B. Decided rows whose options wait for Part 2 (L118–122)

9. **2.9** the user's choice of `over_orders` through the plan (Part 1 sets it by layout). **Part 2.**
10. **4.3** trial policies b (the intended default) and c; the option's name and values are open (L1801). Default b
    rests on an unmeasured estimate that an adjoint pass costs about a forward pass. **Part 2.**
11. **7.1, 7.4** the plan, chunk sizes as array shapes, pad/reshape helpers. Until then Part 1 has no chunking and
    the frontend `chunk_size` is gone (memory step back for large jetted fits). **Part 2.**
12. **8.3** which phases are compiled; MC-SGD over several steps in one program (natural size `check_every`; a user
    draw would need a host part and a traceable part). Requirement now: nothing may block it. **Part 2 or later.**

### C. "Carried to Part 2 from the implementation of Part 1" (L929–1004), and Part 2 items from notes

13. **Contraction order inside one `jet_contract` step** (item 1): numpy's `_pairwise_path` contracts the carried
    jet with the core first (16 of 20 product cases at order >= 2, 20 of 20 at order 1); 7.2e7 vs 2.0e7 flops in a
    measured step. Markers: `PART 2 (row 5.5)` in `backend/contractions.py`; an expected-failure test in
    `tests/test_jet_contract.py` that will fail the day the order is fixed. Measured (2026-11-21): engine 2–6x slower
    than old kernels at scale; with the order fixed, 2–3x faster. Nick's criterion (paraphrased in TD): overhead on
    microbenchmarks acceptable, a limit at scale not. **Part 2.**
14. **Map-type operations on uniform** (item 2) = A.1. **Part 2.**
15. **The benchmark** (item 3): branch vs released 2026.5.0, CPU and a GPU pod; must also measure the order-0
    condition of 2.7. **Part 2.**
16. **Scan over several jet axes** (item 4, O-38): for `m >= 2` both settings loop, the compiled program grows with
    the box. Marker `PART 2 (row 5.4, jets in several variables)`. **Part 2.**
17. **Sparse affine input in several variables** (item 5): `affine_jet` with `m` directions fills `2^m` slots for
    `m + 1` nonzeros. **Part 2, if it matters.**
18. **Total-degree data storage** (item 6): box only in Part 1. **Part 2, if wanted.**
19. **Many-operand einsum order** (item 7): `jnp.einsum` default differs between jax 0.10 and 0.4.30;
    `sampling_definitions._einsum` uses `optimize='greedy'`; whether the house "no `optimize` on jax" rule needs a
    caveat in `CLAUDE.md`. Marker: that docstring. **Part 2.**
20. **Hard typing inside the engine** (L931–936): typed `jet_contract` grammar (`P` jets, `Q` dual jets; products
    of `P` give `P`, a `Q` operand makes `Q`, a readout needs exactly one `Q`); types on the declared graph checked at
    import. **Part 2.**
21. **Option to skip the engine's input masking** (packing, L926). **Part 2.**
22. **The benchmark scripts** `implementation/bench/` "need the old kernels, deleted in P20; run them before it"
    (L944). The deletion moved to K0 (done, `282b46a9`), so they cannot run on the branch; whether they were run
    before K0 beyond the 2026-11-21 numbers is not in TD. **Part 2** (needs an old-library path). See §7.

### D. Open details from the status block of 2026-11-16, 04:46 (L49–57), with later fate

23. Keyword names `direction`, `core_direction`, `sum_samples` — **closed** (`variations`/`core_directions`,
    `sum_over_samples`; names table 18:13, N16).
24. Names/modules of the dual-jet helpers and preparation functions — **closed** (names table; now per-kind in
    `backend/jets.py`, `backend/data_preparation.py`).
25. Name of the trial-policy option and its three values (4.3) — **open, Part 2** (= B.10).
26. Which functions require frame consistency (4.2) — **closed** by O-5.
27. How the engine is told a frame is corewise — **closed** (small item 1, `frame_form`).
28. The damping case for the dots `Kp` reads (`SAMPLE_VARIABLES.md` §11: what they are when curvature damping > 0) —
    O-12 settled the raw form; the damping case is **not shown closed in TD**; check `SAMPLE_VARIABLES.md`.
29. Whether an index subscript follows the basis in formulas (`L,3`) — **not closed in TD** (doc convention; P19).
30. Which inputs count for the dtype rule — closed by O-11; **where the casting is done — not stated** (unknown).

### E. "For the branch, when code is written" (L58–62) and other owed deliverables

31. `is_consistent` / `fv_frame_consistency_residual` without dense tensors — **closed** (code says "No dense tensor
    is formed").
32. Every function the refactor touches supports arbitrary tails — standing requirement through **P17–P19**.
33. `dev/OPEN_QUESTION_extension_surface.md` given its resolution (3.4: the oracle) — **owed, P19** (file still open).
34. Paper-to-code map rewritten as `docs/paper_to_code.md`; `CLAUDE.md` keeps a pointer; probing map of
    `docs/entries_apply_probe.md` links to it; `docs/symmetric_probe_derivatives.tex` archived (O-15, O-33) —
    **owed, P19** (file does not exist yet).
35. `docs/contributor/precompute_and_caching.md` amended where it says carrying a held object costs no memory —
    **owed** (the sentence is still there, line 11); slice unspecified (likely P19).
36. `docs/contributor/deferred_and_rejected.md`: reverse "a kwarg-unified derivative interface" (6.6); record
    removal of `entries_derivatives` with its reason (entry 120); ambient transposes with jets is *not* a deferred
    item (O-43) — **owed, P19** (the old entry is still at line 20).
37. The badly-scaled-data example (6.7, `examples/fit_badly_scaled_data.py` in `PART1_PLAN.md` §8; prototype
    `scripts/review/bad_scaling_example.py`; it must state that for probe coordinate rescaling also changes the loss)
    — **owed, P19** (not in `examples/`).
38. The doctest for the derivative conversions showing what happens to the data in each case (2.3; draft
    `scripts/review/adapter_doctest_draft.py`; for probe the weight has a mode axis) — **owed; status unknown**.
39. Documentation of the sampling variables in four layers (9.7) with generated dependency diagrams (O-23), the
    table of group letters (L483), the old-to-new name map in release notes, sizes for `hold` choices — **P19**.
40. Upgrade notes / CHANGELOG lines: removal of `entries_derivatives`; integer `order` raises; the probe transposes'
    swapped-positional trap; `from_t3` raising; the default weight's "subject to change" asterisk; the breaking
    fitting surface — **P19**.
41. Uniform equivalence contract gets a sentence that jet-axis slots are data, not padding (O-45) — **P19** (status
    unknown).
42. `point_value_and_gradient(geom, oracle, batch, x_cores, regularizer=None)` and its frontend twin; MC-SGD/Adam
    rule for the regularizer (not scaled) applies — **P17** (not in code).
43. Corewise bridge to external optimizers, tested — **P17/P19**.
44. Check of `t3_corewise_frame`, with a check-in with Nick between P19 and P20 — moved by packing: "the check-in on
    `t3_corewise_frame` stays after P19" — **after P19**.
45. P19 gives `docs/naming_conventions.md`'s `_tangent` entry the new `_corewise_tangent` examples (old ones go in
    P20) — **P19/P20** (P20's content changed when K0 took the deletion).
46. `UniformTuckerTensorTrain.from_t3` (and backend `t3_to_ut3`, `from_t3weights`) raise for widths below ranks,
    CHANGELOG line — decided 2026-11-21 as "a small slice after P16"; **not built** (no raise in `t3_to_ut3`).
    Remaining small slice before Part 1 ends.
47. A dry port of T3Polynomial's main fit through the new interface (small item 5, `PART1_PLAN.md` §9) — **owed
    within Part 1**; status not in TD.
48. Two tests owed by 8.1 (`<p, JtJp> = Jp_norm_sq`; `g` derivative of `f` by finite differences, random weight)
    and P16's tests (held carried across draws fails; consistency residual at a padded start) — probably landed
    (tests exist in `tests/backend/test_optimizers.py`, `test_padded_start.py`); **not verified by me**.

### F. Questions to the maintainer not answered in TD

49. **Sampling audit decisions 3 and 4** (L836): 3, corewise operations as point methods or as tangent operations
    of `COREWISE`; 4, the names (the Hessians; `jet_to_dual_jet`). Still pending on 2026-11-25 (`dev/HANDOFF.md`
    L57, `implementation/K_ORCHESTRATOR_HANDOFF.md` L83). **Unscheduled; before P19 naming.**
50. **4.4: the frames the library builds are squashed by default** (`squash_tails=True`) — "not spoken of" (L1818).
    **Unscheduled.**
51. **4.1: whether the centers check needs an orthogonal frame** — "Claude believes it needs an orthogonal frame; not
    written" (L1750). Moot for the frontend (centers unchecked) but relevant to `fv_centers_consistency_residual`'s
    contract. **Unscheduled.**
52. **3.7 details** (`f` keeps `C`, etc.) — Claude's, never confirmed (L1688). **Unscheduled.**
53. **5.5 jets reading** (L1899) — proposed, not confirmed. **Part 2.**

### G. Deferred features and "After the target"

54. **Weights on internal edges as (pseudo-)inner products**, and orthogonality with respect to them — parked for
    another arc (L1320; `TYPE_CATALOG.md` §10). **Unscheduled.**
55. **Forward-only probing** (probe with only some modes open) — left off this arc (L1620). **Unscheduled.**
56. **Library-wide audit of functions that squash or assume squashed tails** — later (L1819). **Unscheduled (Part 3
    candidate).**
57. **Review finding F17** (L1062; text in `DESIGN_AFTER_REVIEW.md` §10.2): float32 end to end; the data-shaped
    residual weight (partly met now by `full_weight`?); sharded fitting; the reference paper (its derivative-form
    source should follow the Taylor decision, now taken); the codebase-wide style audit announced 2026-11-02; the
    leftover-chunk overshoot. **Never discussed; unscheduled.**
58. **"After the target"** (L3142–3145): order of work, staging, migration adapters, what T3Polynomial must change,
    the reference (toolbox) paper. Most were then handled by `PART1_PLAN.md`; the paper and T3Polynomial's changes
    remain **unscheduled** here.
59. **Re-gauging for corewise optimization** (period; `'orthogonalize'` optionally spreading the norm, or `'balance'`)
    — agreed, "for after the refactor" (`dev/HANDOFF.md` backlog). **Part 3 / backlog.**
60. **Unsummed per-sample blocks from the oracle** — wait for a use case; low-rank structure of per-sample blocks
    filed in the HANDOFF backlog. **Unscheduled.**
61. **A public reader of a call's names** — "not now; maybe later". **Unscheduled.**
62. **A one-call helper on `computed_names`** — not built; only if oracle writers ask. **Unscheduled.**
63. **A test cut held in reserve** (the four-site half of `TestJetsTwoWays`) — recorded in `dev/HANDOFF.md` backlog.
    **Unscheduled.**
64. **The default weight may change** "if and when we figure out a more robust 'just works' method" (2.5) — and the
    two data estimates (O-14) after "more in-depth investigations on scaling". **After the refactor.**
65. **Packing's backlog after Part 2**: audit of the rest of the uniform library for canonical padding; the packing
    investigation's rulings upstream of sampling; a `sample_weight` factor. **Part 3.**
66. **After Parts 1 and 2, before the release, the backlog is considered; a Part 3 may be made from it**
    (2026-11-20). **Part 3.**
67. **A `fit(...)` facade** as the only layer where a preparation keyword might return (Claude's remark, L2938;
    library item deferred to 1.1). **Unscheduled.**
68. **Drawing a variable's picture and its dense contraction from one spec** — "not examined" (L3038). **Unscheduled.**
69. **Multi-step MC-SGD; whole-Newton-iteration as one program** — the first wanted later, the second "not proposed".
    **Part 2 or later.**

---

## 6. Story material

- **Pace.** The 57 rows were settled in about 34 hours (2026-11-15 early morning to 2026-11-16, 16:45), mostly one
  question per message, often minutes apart (e.g. 01:04 to 04:46 on 11-16: thirteen rows). Then the plan was written,
  reviewed and approved in under five hours (21:16). TD itself took 111 commits over ten days.
- **The trigger.** The 2026-11-14 review had leaned on "preserving old behaviour and on the sequencing"; TD was
  started to decide the target from first principles, with rows marked "Reopened" where the old reason was
  compatibility (L1072).
- **The split.** 2026-11-16, 16:35: "The refactor has gotten big enough to the point where I am having trouble holding
  all of it in my mind at once. Therefore, I would like to try to find way to cleanly split it into two parts."
- **Orchestrator overreach caught.** The site group `S` had been added by Claude "without raising it as a question"
  (L441); Nick (11-17): "I am worried that the introduction of the optional T has given license to invent new optional
  groups for convenience. This is not the case." and "a uniform supercore is a different kind if thing than a single
  ragged core, and reusing the same operation for both is a code smell."
- **Reversals within hours or days.** Group `A` kept at 02:31, merged at 13:31 the same day; the input "always affine"
  (11-15) became general jets (11-17); `probe(ww, pp=None, order=0)` ("Perfect", 11-15) lost `pp` two days later;
  the weight's shape changed three times (11-15, 11-22, 11-25); the oracle held the kind (11-16) until the batch did
  (11-25); "type decided by `kind`, never by the object" (11-17) became "the container is the form" (11-25).
- **Generalize now.** 2026-11-17, 13:58: "I would like to generalize it from the start ... This release is already
  mega-breaking, so this is the time to do it."
- **A design changed by asking for a signature.** 2026-11-16, 15:26: "Can you show me a prototype function signature
  for the newton_cg optimization function? I am getting confused about what is getting passed in at the seam"; 15:32:
  "I am concerned about how the data is bundled with other things at such a high level and so early in the program."
- **Nick catching Claude on facts.** The scan "doubles the contractions" was true only of the cheap ones (11-15,
  19:14 to 19:32); scan bodies were already module-level functions, so eager phases do not recompile (11-16, 14:24);
  "Part 1 has the scan" was wrong for the ragged layout (11-16, 19:35).
- **Performance surprise.** Part 1's engine measured 2–6x slower than the old kernels at scale; the cause was one
  path choice in numpy's pairwise einsum, and fixing just that made it 2–3x faster (2026-11-21).
- **Process quotes.** 2026-11-19: "Please think from first principles about what we are trying to do here, and use
  judgement rather than blindly following rules. Please go slow and do things right rather than cutting corners for
  expediency." 2026-11-20: "Not changing means not changing to within numerical rounding." 2026-11-15, 21:59: "Trying
  to keep consistency with the t4s paper's notation through this refactor is an impossible task."
- **Agents.** Notation: an editor and a reviewer agent (`reviews/notation_2026-11-15/`); Part 1 plan: one Opus writer
  and one Opus reviewer iterating; implementation: an implementer/reviewer pair (planned Fable 5.2 medium, changed
  11-19 to Opus 5.5 high, kept across slices); jet-group plan: writer and critic, three rounds; data-metric plan:
  review rounds r1–r7 (folder listing); packing plan: a critic, four rounds.

---

## 7. Doubts

1. **Rows not amended after 2026-11-19.** The banner (L3–11) lists amendments for jets only. The data-metric notes
   (11-21/22) and packing rulings (11-24/25) changed rows 2.5, 3.6, 3.7, 6.1, 6.2, 8.2, 8.3, 8.4 and the note on `kind`
   arguments, but those rows still read as before. A reader of the rows alone gets a stale design.
2. **Names in TD do not match the code.** TD's `jet_to_dual_jet(kind, ...)`, `dual_jet_to_jet`,
   `derivatives_to_taylor(kind, ...)`, `taylor_to_derivatives`, `derivative_weight_to_taylor_weight`,
   `data_metric(r, weight, minibatch_scale)`, `blocks_to_weight`, `block_norms`/`filtered_inverse`,
   `fitting.rescale_coordinates`, `rescale_direction`, `check_batch`, `check_sample/data/weight`,
   `pack_sample`/`pack_data`, `oracle.evaluate`, the letter `J` are absent; the code has per-kind names
   (`probe_jet_to_dual_jet`, `apply_data_metric`, `equalizing_weight`, `probe_data_block_norms`,
   `prepare_probe_derivative_data`, `derivative_block_weight_to_taylor`, `probe_rescale_coordinates`, …), `query`, `P`.
   The renaming records are outside TD (K arc). Whether `blocks_to_weight` (decided 11-22) was dropped or renamed: not
   determined.
3. **Counts.** The prompt and the 04:46 block say 56 rows; there are 57 since 9.7 was added (L1008).
4. **The "What remains" heading** is dated 2026-11-15, 15:34 but its content runs to 2026-11-16, 16:45.
5. **O-44 against O-36**: integer `order` raises because a misread jet shape is silent, yet `order=()` is the default
   on the sampling functions, where an input jet passed without `order` is silently misread (only documented).
6. **Benchmarks vs K0.** TD says run `implementation/bench/` before the old kernels' deletion (then P20). Packing moved
   the deletion first (K0, done). Part 2 must compare against a separate 2026.5.0 checkout (as O-2 says); the bench
   README still says "deleted in P20".
7. **Bridge test (O-25)** was to run in CI from P6 and be deleted in P19; with K0 deleting the old kernels first, it
   must have gone in K0. Not recorded in TD.
8. **2.7's condition** (no loss at order 0) has never been measured where it matters; Nick's 11-21 criterion
   (overhead acceptable, not a limit at scale) is reported as a paraphrase, not a quote.
9. **Ground rule 0.5** ("no containers whose contents must be inspected") sits uneasily with `HeldVariables`, the
   batch records and the union-typed `sample`; Nick made the `HeldVariables` exception explicitly; the others are not
   discussed.
10. **9.4's "optional axis"** term: not withdrawn in so many words; the later names are "jet group", "jet shape",
    "jet sizes".
11. **9.5 base-point exception** (last `L` and first `R` cores fail `M M^T = I`): Claude's wording, "to be corrected if
    wrong"; Nick answered only "I think so".
12. **4.3's default b** rests on an unmeasured estimate (A ≈ F, L1798); worth checking before Part 2 fixes the default.
13. **SAMPLING_AUDIT decisions 3 and 4** are referenced but their outcome is outside TD; still pending at 11-25.
14. **The M arc's own logged decisions** were ruled on 11-24/25 (`implementation/M_ARC_DECISIONS.md`, last section),
    not reproduced in TD; another survey must cover them.
