# Survey 10: slice records P4, P4a to P4d, P5 to P7

Surveyor: an agent, 2026-12-05. Read-only survey of the records in `dev/graded_messages/implementation/` whose names
start with `P4_`, `P4a_`, `P4b_`, `P4c_`, `P4d_`, `P5_`, `P6_`, `P7_`: 30 Markdown files, about 4,400 lines. Handovers,
design sketches/notes and design reviews were read in full; the review rounds and responses of P4, P4a and P4c were
read in full, the later ones (P4b, P4d, P5, P6, P7) by verdict, headings and every deferred, disputed or open point
(the coordinator's change of depth, mid-survey). Paths below are relative to `dev/graded_messages/implementation/`
unless they start with `t3toolbox/`, `tests/`, `docs/` or `dev/`. Where a document left a status unclear I checked the
code or `git log` briefly and say so.

**Vocabulary used throughout** (more definitions in section 3):
- **slice**: one reviewable unit of Part 1 (`dev/graded_messages/PART1_PLAN.md`). An *implementer* agent builds it, a
  *reviewer* agent reviews it in rounds (first line of a review: `NOT YET` or `SIGN OFF`/`SIGNED OFF`), the
  *orchestrator* (Claude, also called "the coordinator" in these files) steers and rules. Records: `HANDOVER`
  (implementer's account), `REVIEW_rN`, `RESPONSE_rN`; from P5 on a `DESIGN_SKETCH`/`DESIGN_NOTE` and its
  `DESIGN_REVIEW` come before any code.
- **the gate**: `run_gate.sh` in this folder; steps `quick` (chosen files), `suite`, `doctest-modules`,
  `doctest-quickstart`, `doctest-pages`, `examples`, `sphinx`.
- **the floor env**: `tttt` (python 3.9, numpy 1.22.4, jax 0.4.30), the oldest versions CI tests; **current env**:
  `t3toolbox` (python 3.11, numpy 2.4.6, jax 0.10.2).
- **frame** `(D, U, L, R)`: down Tucker cores, up-orthogonal TT cores, left- and right-orthogonal TT cores.
  **centers** `(Vc, Hc)`: the base point written into the frame's hole at one site (`Vc[i]` a Tucker-shaped core under
  `U[i]`, `Hc[i]` a TT-shaped core over `D[i]`). **variations** `(V, H)`: a tangent direction in the frame's form.
- **stack letters**: `C` frame/core stack, `W` probe (sample) stack, `K` tangent (direction) stack; laid out
  `W + K + C`.
- **O-nn, row n.m, entry nnn, N39**: numbered open points and rows of `TARGET_DECISIONS.md` / the plan, and entries of
  `LOG.md`; all outside this set.

## 1. Inventory

| path | what it is | dates | status | disposition |
| --- | --- | --- | --- | --- |
| `P4_HANDOVER.md` | P4: frame/centers consistency checkers without dense tensors; accuracy fix; gate | 2026-11-17 | RECORD | ARCHIVE (sec. 4.1 accuracy table and sec. 5 findings: FOLD) |
| `P4_REVIEW_r1.md` | P4 review 1: NOT YET; overflow read as pass; 58 mutants | 2026-11-17 | RECORD | ARCHIVE |
| `P4_RESPONSE_r1.md` | P4 response: nine findings accepted; `D` factored once | 2026-11-17 | RECORD | ARCHIVE |
| `P4_REVIEW_r2.md` | P4 review 2: SIGNED OFF, three minor notes | 2026-11-17 | RECORD | ARCHIVE |
| `P4a_HANDOVER.md` | P4a: `jet_contract` over one jet group of any number of axes | 2026-11-19 | RECORD | ARCHIVE (sec. 1 "what it does": FOLD into design doc) |
| `P4a_REVIEW_r1.md` | P4a review 1: NOT YET; lone-readout/fallback never jitted | 2026-11-19 | RECORD | ARCHIVE |
| `P4a_RESPONSE_r1.md` | P4a response: four findings accepted | 2026-11-19 | RECORD | ARCHIVE |
| `P4a_REVIEW_r2.md` | P4a review 2: SIGN OFF | 2026-11-19 | RECORD | ARCHIVE |
| `P4b_HANDOVER.md` | P4b: `affine_jet`, `index_to_one_hot`, dense functions on input jets; floor hang fix | 2026-11-19 | RECORD | ARCHIVE |
| `P4b_REVIEW_r1.md` | P4b review 1: NOT YET; out-of-range index gave zeros | 2026-11-19 | RECORD | ARCHIVE |
| `P4b_RESPONSE_r1.md` | P4b response: `IndexError` for numpy indices | 2026-11-19 | RECORD | ARCHIVE |
| `P4b_REVIEW_r2.md` | P4b review 2: SIGN OFF, one minor (lower edge) | 2026-11-19 | RECORD | ARCHIVE |
| `P4c_HANDOVER.md` | P4c: reference module `sampling_definitions` in several jet variables | 2026-11-19 | RECORD | ARCHIVE (grid rule and bridge conversion: FOLD) |
| `P4c_REVIEW_r1.md` | P4c review: SIGN OFF; bridge conversion derived; time note | 2026-11-19 | RECORD | ARCHIVE (the derivation of the bridge conversion: FOLD) |
| `P4d_HANDOVER.md` | P4d: `jets`, `data_preparation` in the jet shape; frontend exports | 2026-11-19 | RECORD | ARCHIVE (sec. 5 `pp` search: FOLD open items) |
| `P4d_REVIEW_r1.md` | P4d review: SIGN OFF, two minor | 2026-11-19 | RECORD | ARCHIVE |
| `P5_DESIGN_SKETCH.md` | Engine A design: graph rows, closure, drivers, `HeldVariables`, option (b) | 2026-11-19 | RECORD | FOLD (engine architecture) |
| `P5_DESIGN_REVIEW.md` | review of the sketch: routes by `needs`, `K = 0` record, finding A | 2026-11-20 | RECORD | FOLD (the reasons behind the engine's rules) |
| `P5_HANDOVER.md` | P5: `sampling_steps`, `sampling_variables`, the probe graph's plain grade | 2026-11-20 | RECORD | ARCHIVE |
| `P5_REVIEW_r1.md` | P5 review 1: NOT YET; held-shape check pinned on one slot | 2026-11-20 | RECORD | ARCHIVE |
| `P5_RESPONSE_r1.md` | P5 response: dtype rule for held variables (ruled) | 2026-11-20 | RECORD | ARCHIVE |
| `P5_REVIEW_r2.md` | P5 review 2: SIGN OFF, three wording notes | 2026-11-20 | RECORD | ARCHIVE |
| `P6_DESIGN_NOTE.md` | Engine B design: seed, tilde rows, short form of `eta_tilde`, bridge, twin | 2026-11-20 | RECORD | FOLD (short-form mathematics) |
| `P6_DESIGN_REVIEW.md` | review: one `V_tilde` route over a private short node; `start` field | 2026-11-20 | RECORD | FOLD (short-form cost table, why no want-fact) |
| `P6_HANDOVER.md` | P6: tilde grade, `g`, generic twin, bridge to old kernels | 2026-11-20 | RECORD | ARCHIVE |
| `P6_REVIEW_r1.md` | P6 review: SIGN OFF, two minor | 2026-11-20 | RECORD | ARCHIVE |
| `P7_DESIGN_NOTE.md` | Engine C design: frame-form dots, `Jp`, `JtJp` twins | 2026-11-20 | RECORD | FOLD (twin derivation) |
| `P7_DESIGN_REVIEW.md` | review: private frame nodes + route rows (O-12); the `K` check | 2026-11-20 | RECORD | FOLD (why routes, why the check) |
| `P7_HANDOVER.md` | P7: dot grade (frame form), `Jp`, `Jp_norm_sq`, `JtJp` | 2026-11-20 | RECORD | ARCHIVE |
| `P7_REVIEW_r1.md` | P7 review: SIGN OFF, one minor | 2026-11-20 | RECORD | ARCHIVE |

No scripts, logs or data are in this set. The records mention scratch scripts (`check_math.py`, `check_dense.py`,
`check_defs.py`, `p4d_check.py`, `p5_check.py`, `p6_check.py`, `p7_check.py`, `mutate_*.py`, `/tmp/p4rev/*`); all lived in
scratchpads or `/tmp` and were deleted. The only tool still in use that these records depend on is `run_gate.sh`.
All 30 files are committed (each with its slice's commit, the design notes with the commit before the build).

## 2. What was done

### P4: the frame checkers (2026-11-17)
- **Commit** `59917252` (2026-11-17 15:14, co-author Claude Fable 5.2), on base `78b6295`. Pause after it; the
  maintainer answered its three items at 15:18 (commit `ae3811df`, see section 4).
- **Library** (`P4_HANDOVER.md` sec. 1, 4.4):
  - `backend/fv_operations.py`: `fv_frame_consistency_residual` rewritten through the cores (same signature and
    formula, no dense tensor); new `fv_centers_consistency_residual`; twelve private helpers (`_tucker_down_factors`,
    `_tt_absorb_down_factors`, `_tt_left_orthogonal_form`, `_largest_magnitude`, `_tt_left_orthogonal_norm`,
    `_tt_core_direct_sum`, `_tt_difference_norm`, `_zero_stack_elements_that_are_not_finite`, `_relative_residual`,
    `_per_stack_element_if_the_svd_fails`, `_frame_residual_of`, `_centers_residual_of`); the import of
    `t3_conversions` replaced by `tt_orthogonalization`.
  - `backend/ufv_operations.py`: new `ufv_frame_consistency_residual`, `ufv_centers_consistency_residual`; private
    `_zero_the_padding`, `_masked_frame_as_ragged`.
  - `T3Frame.consistency_residual` and `UT3Frame.consistency_residual` (new cached properties); both `is_consistent`
    go through them (`UT3Frame` no longer through `UniformTuckerTensorTrain` arithmetic).
  - No enforcement anywhere (that was P16's), no geometry member (O-31), no centers on the frontend classes (O-4).
- **Tests**: new `tests/backend/test_frame_consistency.py` (39 tests; 30 before review), +5 in
  `test_frame_variations_format.py`, +4 in `test_uniform_frame_variations_format.py`, rows in `test_dispatch.py`, one
  in `test_jax_absent.py`.
- **Gate (final)**: suite 1,631 passed (1,582 + 49), 5 skipped, 1 xfailed, 1 warning, 66,233 subtests; module
  doctests 310 (+6); pages 48; examples 14; sphinx 0 warnings. Round 0's sphinx failed on two docstring first lines
  (bold text in an autosummary row).
- **Reviews**: r1 NOT YET: one should-fix (a norm that overflows made an inconsistent float32 frame read `0.0`,
  i.e. pass) and eight minor (the `max(1, .)` floor unpinned; the guard's test hung instead of failing; cost
  understated; `nan` in uniform padding; backend-dependent `LinAlgError` branch; numpy-1.x scalar promotion; clock
  assertions; duplicated helpers). All accepted; the response also factored `D` once (the reviewer's optional
  speed-up), which cut the frame residual from 0.97 s to 0.34 s. r2 SIGNED OFF with three minor notes; the one that
  mattered (the balancing of `D[i]` against `Vc[i]` unpinned) was later pinned
  (`tests/backend/test_frame_consistency.py:289`, checked). Mutations: 30, then the reviewer's 58 (one survivor),
  then 26, then 36.

### P4a: `jet_contract` over one jet group `J` (2026-11-19)
- **Commit** `45a92b1f` (11-19 14:08), base `96196427` (the plan signed off). Two small test commits came later in
  the day, `3ccff5da` (after P4b: `jet_contract`'s subTest labels made builtins, since xdist on numpy 1.x cannot send
  numpy scalars) and `50346a1d` (after P4c: one more label; the rule written into the agents' brief).
- **Library** (`backend/contractions.py`, the `jet_contract` section rewritten; nothing in the library called it yet):
  `GroupLengths` fields `J, W, K, C` (was `T, W, K, C`; `J` any count, the bound `T <= 1` gone);
  `jet_contract(subscripts, *operands, lens, order, over_orders)` with the last three keyword-only and no defaults;
  private `_read_order`, `_JetString`/`_read_jet_string`, `_JetRoles`/`_jet_roles`, `_jet_group_lens`,
  `_multi_indices`, `_placed_in_box`, `_shifted_up`, `_jet_scan_body` (memoized), `_jet_scan`.
- **Tests**: `tests/_jet_contract_cases.py` rewritten (29 strings by family: xi 5, z 3, mu 4, nu 4, eta 4, V 5, H 4;
  an independent loop `reference`; `n_contractions`, a regression pin); `tests/test_jet_contract.py` 47 functions
  (46 pass, 1 expected failure, the row-5.5 marker); `TestJetContractDerivedStrings` and the sharding test rewritten
  (196 compiles, zero all-gathers); dispatch rows. Verified first by an FFT oracle: 896 cases, worst 3.9e-15.
- **Gate**: suite 1,647 passed (+15), 68,223 subtests; doctests 310; memory peak 10.1 GB, 2.2 GB free at lowest
  ("within the margin, but closer to it").
- **Reviews**: r1 NOT YET on one should-fix: the lone-readout and unreachable-corner branches were never compiled
  under jit (three host-numpy mutants survived); fixed with two `test_dispatch` rows. Three minor (the regression pin
  described honestly; a signature's comment columns; the `J`-alone rule in the docstring). r2 SIGN OFF; the reviewer
  also ran the floor env and the jax-0.4.30 optimizer tests passed. No full gate rerun after r1, "as ruled".

### P4b: input jets and the dense functions (2026-11-19)
- **Commit** `d26f1d4c` (11-19 15:39), base `45a92b1f`.
- **Library**: `backend/jets.py` gains public `affine_jet(ww, *directions)` and `index_to_one_hot(index, shape)`;
  `backend/probing.py` `dense_probe(T, ww, order=())` takes input jets, with `_dense_jet` rewritten (one mode at a time,
  never through `jet_contract`; `_dense_contract`, `_check_pp_and_order` deleted); `backend/apply.py`
  `dense_apply(T, ww, order=())`; `backend/entries.py` `dense_entries(T, index)` (no `pp`, no `order`; entry 120);
  `backend/sampling_definitions.py` `_dense_sample` builds the two-slot jet itself, and `_einsum` passes
  `optimize='greedy'` on jax too. That last change fixed a CI floor hang "for hours": jax 0.4.30's default `'optimal'`
  einsum path search is exponential in the operand count (diagnosed by Claude).
- **Tests**: `TestDenseFunctions` (17), new `TestInputJets` (4); new `test_jit_input_jet_helpers`; FFT oracle 336 cases,
  3.8e-15. Gate: suite 1,657 (+10), doctests 312 (+2).
- **Reviews**: r1 NOT YET on one should-fix, ruled by Claude: `index_to_one_hot` turned an out-of-range index into a
  zero vector ("a zero vector would turn a bad index into plausible data"); now a numpy index outside `[-N, N)`
  raises `IndexError`. r2 SIGN OFF with one minor (the lower edge `-N - 1` unpinned); the assertion was added before
  the commit (`tests/test_sampling_definitions.py:2228`, checked).

### P4c: the reference module in several variables (2026-11-19)
- **Commit** `5a102126` (11-19 17:17), base `d26f1d4c`.
- **Library** (`backend/sampling_definitions.py`): all 37 functions take
  `(kind, frame, sample, i=None, order=(), *, variations, core_directions, y, weight, w_tilde)`, `order` a jet shape,
  `sample` the input jets (or `index` for entries), no `pp`; own reader `_read_jet_shape`; `_setting` refuses entries
  with jets, clips inputs to the box, builds a grid of roots of unity; `_on_grid`, `_taylor` (an `fftn`), `_turn`
  flipping every jet axis; `_along` deleted.
- **Tests**: `tests/test_sampling_definitions.py` 68 tests (from 65), a jet matrix of seven cases, the tests' own dense
  route (real grid + Vandermonde solve), `TestAgainstTheOldKernels` (the bridge). Gate: suite 1,660 (+3), 69,649
  subtests. The file's time rose 132 s to 217 s (current) and 107 s to 224 s (floor).
- **Review**: one round, SIGN OFF, no findings; two notes for Claude (the bridge's conversion wording for P6; test
  time). The reviewer re-derived every variable by `jet_contract` recurrences: agreement to 2e-15.

### P4d: `jets` and `data_preparation` in the jet shape (2026-11-19)
- **Commit** `53d525fb` (11-19 19:18), base `5a102126`. Handoff at the first planned pause `53d4cd41` (19:43).
- **Library**: `backend/jets.py` rewritten: one helper `_kind_and_order` reads the jet shape for every function;
  `jet_to_dual_jet`/`dual_jet_to_jet`, `derivatives_to_taylor`/`taylor_to_derivatives`,
  `derivative_weight_to_taylor_weight`, `prepare_derivative_data`, `check_sample`/`check_data`/`check_weight` all take
  the jet shape; `check_perturbation_vectors`/`check_perturbation_index` removed from `jets` (originals stay in
  `sampling_derivatives`). `backend/data_preparation.py`: `data_block_norms`, `rescale_direction` (one length or one
  per jet variable), `rescale_coordinates`, on input jets. `t3toolbox/fitting.py` and `t3toolbox/__init__.py` export
  `affine_jet` and `index_to_one_hot` (O-37). One doctest of `TuckerTensorTrain.unscale_coordinates` (order `0` to
  `()`). `tests/test_import_graph.py` now allows `jets` to import `contractions` (a departure; the plan said unchanged).
- **Tests**: `tests/test_jets.py` 44 tests, `tests/test_data_preparation.py` 29. First gate: suite FAILED 6 in
  `test_dispatch.py` (four tests still called the old forms; the plan's count of 45 calls had covered only one
  helper). After the fix: suite 1,662 passed, 69,880 subtests; memory peak 10.4 GB, 2.0 GB free.
- **Review**: one round, SIGN OFF, two minor (the trap in `check_sample` stated one way only; the frontend
  `rescale_coordinates` checked scales before the jet shape). Both applied before the commit (checked at `53d525fb`).
- After P4d nothing written in P1 to P4 takes `pp` or an integer order (`P4d_HANDOVER.md` sec. 5).

### The pause, then P5 to P7 (2026-11-20, overnight)
- `94613e3f` (11-20 00:25, orchestrator): a conftest guard that every `subTest` label is a builtin; "the pause
  answers" (the maintainer's, not in this set); P5's design sketch and review.

### P5: Engine A, the declared graph and the plain grade (2026-11-20)
- **Commit** `9a94b887` (02:57). Design: `P5_DESIGN_SKETCH.md` (implementer, saved by Claude), `P5_DESIGN_REVIEW.md`
  ("a sound design, and I would let it be built"; one finding against the plan, four requests).
- **Library**: new `backend/sampling_steps.py` (private, `__all__ = []`): `xi_step`, `mu_step`, `nu_step`, `eta_step`,
  `z_step`, `r_step`, `f_step`, `r_block_sumsq_step`, `start_ones`, `_leaf_order`. New
  `backend/sampling_variables.py` (`__all__ = ['sampling_variables', 'HeldVariables']`): the row type `Rule`, the
  11-row `_PROBE_GRAPH`, tables `_STORES`, `_ARGUMENTS`, `_BOND_OFFSET`, `_SHAPES`, `_closure`, the drivers,
  `HeldVariables` (8 slots), the engine. Apply, entries, the corewise point and the uniform layout raised
  `NotImplementedError`. Docstring fix across `jets` (13), `data_preparation` (5), `fitting` (4) and
  `sampling_definitions` (31): prose type fields became real types (see below).
- **Tests**: new `test_sampling_variables.py` (9), `test_sampling_identities.py` (5), `test_sampling_graph.py` (16),
  `test_held_variables.py` (7); `test_jit_sampling_variables`; a jax-absent script; "option (b)" guards in
  `test_contractions_interpreter.py` and the sharding test. The floor env found a real dtype bug (numpy 1.x lifted
  `0.5 * float32 scalar` to float64); `f` is now a 0-d array. 26 mutants, all killed.
- **Gate**: suite 1,705 passed (+40), 70,687 subtests; doctests 314. Sphinx FAILED with 18 warnings: `z` became an
  ambiguous cross-reference (`HeldVariables.z` vs `ManifoldCurvatureData.z`) because numpy-style type fields written
  as prose ("of the type of z") are split into links. Until P5 they silently linked to the wrong target. A
  `docs/conf.py` skip hook was tried and reverted; the fix was at the source (orchestrator's ruling). Sphinx then 0.
- **Reviews**: r1 NOT YET: should-fix, the held-shape check was pinned on one slot only (test added); minor, the cast
  of a held variable unpinned (settled by an orchestrator ruling on the dtype of held variables, test added). r2 SIGN
  OFF with three wording notes (see section 5).

### P6: Engine B, the tilde grade and `g` (2026-11-20)
- **Commit** `3cae91e5` (04:07), base `9a94b887`. Design: `P6_DESIGN_NOTE.md`, `P6_DESIGN_REVIEW.md` (sound, "with one
  change I recommend strongly": one route for `V_tilde`; a finding for P9 about starts).
- **Library**: steps `xi_tilde_step`, `mu_tilde_step`, `nu_tilde_step`, `eta_tilde_step`, `eta_tilde_top_step` (the
  short form), `V_tilde_step`, `H_tilde_step`, `w_tilde_step` (calls `jets.jet_to_dual_jet('probe', ...)`), `g_step`,
  `start_zeros`; `sampling_steps` now imports `jets`. `Rule` gains a sixth field `start`. Nine probe rows. Private nodes
  (leading underscore), `_public(graph)`. A general recursive held check (`_expected`, `_check_form`). `HeldVariables`
  18 slots.
- **Tests**: `STRINGS` gains family `eta_top` (31 strings); new `tests/_generic_twin.py` (independent second witness,
  numpy and itertools only, AST-pinned); `TestAgainstTheGenericTwin`, `TestTheShortForm`, `TestGradient` (`g` against
  a central difference of `f`); new temporary `tests/bridge/test_old_kernels_bridge.py` (to be deleted in P20). 17
  mutants killed.
- **Gate**: suite 1,715 (+9), 72,188 subtests, all PASS.
- **Review**: one round, SIGN OFF, two minor: pin the route of `V_tilde` exactly and `g` to rounding rather than
  bit-for-bit (applied, `tests/test_sampling_variables.py` `test_g_does_not_depend_on_wanting_eta_tilde`); commit
  `tests/bridge/` by file name, not with its `__pycache__`.

### P7: Engine C, the dot grade of the frame form (2026-11-20)
- **Commit** `2aee3c1d` (05:12), base `3cae91e5`. The commit also amended `PART1_PLAN.md` (P7's settled design; the
  `K` forms of the `W`-keeping readouts for P10). Design: `P7_DESIGN_NOTE.md`, `P7_DESIGN_REVIEW.md` (sound; two
  changes: route rows for the two shared names, a structural `K` check).
- **Library**: steps `xi_dot_step`, `mu_dot_step`, `nu_dot_step`, `eta_dot_step` (named by grade, to serve both
  direction forms), `Jp_step`, `identity_step`, `Jp_norm_sq_step`; starts take `KC`. Rows `xi_U_dot`, `mu_R_dot`,
  private `_frame.nu_L_dot`/`_frame.eta_D_dot` with public route rows `nu_L_dot`/`eta_D_dot`, `Jp`, `Jp_norm_sq`;
  `_JP_PATH`, `_twin`, `_jp_twins` (the `Jp`-seeded adjoint derived mechanically; `JtJp` the twin of `g`); helpers
  `_base`, `_letter`, `_table_name`; `_read_K` with the structural check; `V`, `H` join `_ARGUMENTS`; `HeldVariables` 25
  slots.
- **Tests**: `test_sampling_variables.py` 17, `test_sampling_identities.py` 8, `test_sampling_graph.py` 19;
  `TestTheDirectionStack`, `TestTheDirection` (per-`K` identities); the bridge's `TestTheDirection`; a jit test with
  `K = (2,)`. 17 mutants killed.
- **Gate**: suite 1,722 (+7), 72,953 subtests; memory peak 10.4 GB, 1.9 GB free at lowest.
- **Review**: one round, SIGN OFF, one minor: the missing-argument message for `JtJp` listed six private nodes. Fixed
  before the commit (`JtJp` gets `needs | {'variations'}`, checked in `_jp_twins` at `2aee3c1d`).

## 3. The design as it stands

**Rename since these records (the latest statement wins).** In M0 (commit `64465d8b`, 2026-11-22) the jet group
letter `J` became **`P`** and the input jet sizes `J_in_i` became **`F_in`** (current `GroupLengths(P=, W=, K=, C=)`,
`t3toolbox/backend/contractions.py:507`). Everything below is written in the records' letters (`J`, `J_in_i`); read
`P`, `F_in` for the code today. Later slices (P8 to P16, M, K) also extended the engine; this section is what P4 to P7
establish and has not been checked against every later change.

### 3.1 The frame checkers (P4)
- **Frame residual**, per stack element `C`: `||T(D, L) - T(D, R)|| / max(1, ||T(D, R)||)`, `T(D, X)` the tensor of the
  T3 with Tucker cores `D` and TT cores `X`. `U` is not read. Below norm 1 the residual is absolute.
- **Centers residual**: for each site `i`, `T_V[i]` (Tucker cores `D` but `Vc[i]` at `i`; TT cores `L` left of `i`,
  `U[i]` at `i`, `R` right) and `T_H[i]` (`D`; `L` left, `Hc[i]` at `i`, `R` right) are compared with the base point
  `T(D, L)`; the residual is the **maximum** over sites and families of `||T_. - T(D, L)|| / max(1, ||T(D, L)||)`. A
  tail is summed over its index. Either family may be `None`; `(None, None)` raises `ValueError` (structural).
- **Route** (never dense): each Tucker core factored once, `D[i] = R[i]^T Q[i]` with `Q` row-orthonormal, `R` absorbed
  into the TT cores, so the difference of two T3s on one `D` is a difference of TTs. Each term is first brought to
  left-orthogonal form by itself, then their block-diagonal difference is left-orthogonalized and the norm read off
  the last core (scaled by its largest magnitude, so it does not overflow). The pre-orthogonalization is what keeps
  the error at rounding: done the plan's literal way the residual of a consistent frame grows like `eps ||T||`
  (0.57 at `||T|| = 4e14`). At a site with a Tucker center, `Vc[i]` and `D[i]` are each scaled to unit size and
  factored together.
- **Never raises on a numerical condition, never reads 0 by accident**: stack elements with non-finite cores read
  `nan` (they are zeroed before any SVD, since numpy's SVD hangs on an `inf`); a numpy `LinAlgError` makes the
  computation redo one stack element at a time; a non-finite norm gives `nan`, never 0.
- **Uniform twins** select the padding away (`where`, so `nan`/`inf` in padding cannot leak), split the supercores
  into `d` zero-padded ragged cores and call the ragged function (unrolled under jit; acceptable for a checker).
- **Cost**: the frame residual is several times the frame's construction (0.34 s against 0.14 s at `d = 8`,
  `N = 2000`, `n = 60`, `r = 40`); the centers' grows like `d**2` (4.5 s there).
- **Frontend**: `T3Frame`/`UT3Frame.consistency_residual` (cached property, as `orthogonality_residual`);
  `is_consistent(rtol=1e-9)` is `residual <= rtol`. The default `rtol` cannot pass a float32 frame (about `1e-6`
  on jax); enforcement must use `safety.effective_rtol`.

### 3.2 Jets: the vocabulary these slices fix
- **Jet shape** `order`: a tuple of nonnegative integers, one per jet variable; `m = len(order)`; never an integer
  (an integer raises `TypeError`). Python or numpy integers are accepted and normalized; `bool` is refused. There is
  one reader, `contractions._read_order` (`jets` and `data_preparation` call it through `jets._kind_and_order`; the
  reference module has its own twin, `_read_jet_shape`, kept equal by a test).
- **Box** `F = order + 1` elementwise: the slots kept. A **slot** `k` (a multi-index) holds the **Taylor coefficient**
  of `s^k`, not a derivative (`t!` times smaller).
- **Input jet**: per mode `i`, an array `J_in_i + W + (N_i,)`; `J_in_i` its own jet sizes, any, clipped to the box
  where read. `affine_jet(ww, *directions)` builds the line/plane `w + s_1 p_1 + ... + s_m p_m` (slot 0 the point,
  slot `e_j` the `j`-th direction, other slots real zeros); a tuple in gives a tuple, a packed `(d,) + ...` array
  gives a packed array; no direction returns `ww` itself.
- **Leaf**: a variable built from one input (`xi`, later `xi_dot`, `xi_U_dot`); its declared jet sizes are
  `min(J_in_i, F)`. Every other variable is a **full** jet of sizes `F`; `w` keeps the input's sizes.
- **Entries kind has no jets** (order `()` only, entry 120). Jets off the grid are
  `dense_apply(T, affine_jet(index_to_one_hot(index, shape), pp), (n,))`. `index_to_one_hot` uses numpy's indexing:
  negatives wrap; a numpy index outside `[-N, N)` raises `IndexError`; a jax index is not checked and gives zeros.
- **Dual jet and the turn**: `jet_to_dual_jet` multiplies by `weight**2` and then **flips every jet axis**, so slot `k`
  holds `weight[order - k]**2 jet[order - k]`; `dual_jet_to_jet` flips, then divides. The pairing
  `sum_k weight_k^2 a_k b_k` is the **corner** coefficient (slot `order`) of `a * jet_to_dual_jet(b)`. Weight shapes:
  `(d,) + F` for probe, `F` for apply, `()` for entries.
- **Derivative data**: `derivatives_to_taylor` divides slot `k` by `k_1! ... k_m!`; the Taylor weight is
  `k! * derivative weight` (`derivative_weight_to_taylor_weight`), since `(1/2) sum (w_d,k k! r_k)^2` is the same
  objective; `prepare_derivative_data` without a weight returns those factorials.
- **The trap of a forgotten jet shape** (documented in all three checkers): a shape cannot say how many leading axes
  are jet axes, so input jets checked with `order = ()` read as one more `W` axis and pass, and a jet shape with an
  extra variable reads a `W` axis as a jet axis. The jet shape is never inferred; the user must say it.
- **Rescaling**: `rescale_direction` multiplies slot `k` of every input jet and of `y` by `prod_j length_j**k_j`
  (probe and apply only, `m >= 1`); `rescale_coordinates` scales every slot by its mode's scales and, for probe,
  divides the data.

### 3.3 `jet_contract` with one jet group (P4a)
`jet_contract(subscripts, *operands, lens, order, over_orders)` evaluates an einsum-like string in which the group `J`
(now `P`) stands for the jet axes of truncated multivariate polynomials. `lens` is a `GroupLengths` (counts of axes per
group, any count for `J`); `order` the output jet shape; `over_orders` `'scan'` or `'loop'`, no default.
- **Strings** are validated from the string alone, at every order: groups among `J W K C`; `J` leads its term; some
  operand has `J`; no input term is `J` alone (write a scalar polynomial as `'JW'` with `W` of zero axes).
- **`m = 0`** is exactly one `contract` call on the string as written.
- **Three kinds of call**: **ride** (one jet operand, `J` in the output: sliced to the box, one contraction, padded);
  **product** (several jet operands, `J` in the output: the truncated product in the box; the operand with the most
  slots after clipping is the *carrier*, first in the string among equals; the others' multi-indices are looped);
  **readout** (no `J` in the output: the corner coefficient, the pair folded with the second operand flipped; a lone
  jet operand gives its corner slice or zeros).
- **Unreachable corner**: zeros made by one `contract` on empty slices (shape, dtype, backend of `contract`); a `nan`
  elsewhere cannot leak into an exact zero.
- **`'scan'`** scans the first *full* partner, only at `m = 1` (one `lax.scan` and a constant program size per
  order); at `m >= 2` it falls back to the loop and the program grows with the box (marker `PART 2 (row 5.4)`).
- Slots beyond the box are never read (tested with `nan` there). The scan body is memoized on
  `(step string, record, carried position, scanned position)`.
- **Known cost gap** (row 5.5, an expected-failure test): inside a step the contraction order pairs the carried jet
  with the core first in most library strings at order 4 (16 of 20) and all at order 1.

### 3.4 The dense functions and the reference module (P4b, P4c)
- `dense_probe(T, ww, order=())`, `dense_apply(T, ww, order=())`, `dense_entries(T, index)` are the ground truth on a
  dense tensor: one mode at a time, a dict of coefficients by multi-index, explicit loops, never `jet_contract`.
- `backend/sampling_definitions.py` is **the reference module**: every sampling variable of every kind, computed by
  evaluating the clipped input jets on a grid of `M_j = d (a_j - 1) + n_j + 1` roots of unity per jet axis
  (`a_j` the largest clipped input size, `n_j` the order) and taking an FFT. Exact for every kind, tight for apply
  (the seed times all `d` inputs in `nu_tilde[0]`), with spare nodes for probe; one grid rule for all variables on
  purpose. It imports only `math`, `typing`, `dataclasses`, numpy, jax, the three dense modules and `common` (an
  independence test pins this).
- **Declared jet sizes table**: `w` as given; leaves `min(J_in_i, F)`; everything else `F`; `r_block_sumsq` the
  weight's shape; blocks the cores' shapes.
- **The bridge to the old kernels** (old = derivative-normalized): forward, `old = t! * new` slot by slot; transpose,
  the old transpose equals the new `g` exactly when it is fed the **forward** residual `c_t = weight_t^2 r_t / t!`,
  with **no turn** (the turn belongs to the storage of the new seed, the corner pairing). Old adjoint variables
  (`deta_tilde`, `tau_tilde`, `sigma_tilde`) at slot `r` equal `new[n - r] / r!` (P6, five candidates tried). Old
  `ProbeDerivativesKind.forward`/`.transpose` relate to `Jp`/`JtJp` the same way (P7).

### 3.5 The engine (P5 to P7)
**"The engine"** is the function `sampling_variables` in `t3toolbox/backend/sampling_variables.py`, together with its
step functions in `t3toolbox/backend/sampling_steps.py`. It replaces the scattered per-operation kernels: given a kind
(`'probe'`, later `'apply'`, `'entries'`), a frame, a sample (input jets), a jet shape, a tuple `want` of variable
names, optional `held` values and optional call arguments (`y`, `weight`, `Vc`, `variations`, later
`core_directions`), it computes exactly the wanted **sampling variables** and returns them as a tuple aligned with
`want`. It never reads `safety` and checks only structure.

**The word "message"** (in the refactor's name, "graded messages") does not occur in these 30 files in that sense.
What the plan calls messages are, here, the **sweep variables** at the bonds (`mu`, `nu` and their tilde and dot
grades), passed from site to site. **Grade** names the family: *plain* (`xi`, `mu`, `nu`, `eta`, `z`, P5), *tilde*
(the adjoint, seeded from the residual, P6), *dot* (linear in a tangent direction, P7), later *tilde-dot* (P8).

**The variables built in P5 to P7** (probe kind; the shapes are those of `_SHAPES`):
- `xi[i]` (site, leaf): input `w[i]` through `D[i]`; `mu[i]` (bonds `0..d`): left sweep through `L`; `nu[i]` (bonds):
  right sweep through `R`; `nu_L`: right sweep through `L`; `eta[i]` (site): `mu[i]`, `U[i]`, `nu[i+1]`; `eta_D[i]`:
  `mu[i]`, `L[i]`, `nu_L[i+1]`; `z[i]` (mode `i`'s probe output) by two routes, through `Vc[i]` from `eta`, or through
  `D[i]` from `eta_D`; `r = z - y`; `f = (1/2) <r, weight^2 r>` (0-d per `C`); `r_block_sumsq` (unweighted, `(d,) + F`).
- Tilde: the seed `w_tilde = jet_to_dual_jet(r, weight)` (stored turned); `xi_tilde`; `mu_tilde`, `nu_tilde` (sweeps
  starting at zeros); `eta_tilde` (full, only when wanted); `V_tilde[i]` (the Tucker-variation block, core-shaped
  `(nU_i, N_i)`, no `J`, no `W`), `H_tilde[i]` (TT-variation block `(rL_i, nD_i, rR_{i+1})`), and `g = (V_tilde,
  H_tilde)`, the gradient of `f` in the frame's variations.
- Dot (frame form, direction `(V, H)` with stack `K`): `xi_U_dot`, `mu_R_dot` (left sweep through `R`, zeros),
  `nu_L_dot` (right sweep through `L`, zeros), `eta_D_dot`; `Jp = z_term(eta_D_dot, D) + z_term(eta, V)` (`F + W + K +
  C + (N_i,)`); `Jp_norm_sq = <Jp, weight^2 Jp>` (no half, keeps `K + C`); `JtJp` (the adjoint seeded from `Jp`).

**The declared graph.** The engine's knowledge is data: a tuple of rows `Rule(name, step, reads, needs, carries_K,
start)`:
- `name`: the variable made. Several rows may share a name: these are **routes**, tried in order; the first whose
  `needs` are all present wins, so the table is ordered most specific first (pinned by a test).
- `step = (driver, step_name)`; `step_name` is a string resolved in `sampling_steps` by `getattr` at run time (so a test
  can patch and count calls; a test checks every name resolves). **Drivers**: `'site'` (a map over sites, `xmap`),
  `'left'` (a **sweep**: an `xscan` from bond 0 to bond `d`, producing `d + 1` bonds), `'right'` (the mirror, run on the
  reversed sequences), `'whole'` (not per site: `r`, `f`, `r_block_sumsq`, the seed, `g`).
- `reads`: positional arguments, from one namespace of three disjoint sets (computed variables, frame stores `D U L
  R`, call arguments `w y weight Vc V H ...`; disjointness is tested). Which bond a site reads is fixed by the
  **letter**: a `mu`-family variable at bond `i`, a `nu`-family one at bond `i + 1` (`_BOND_OFFSET`).
- `needs`: the call arguments the row requires. The call type is a **pseudo-argument** in the same set (`'_manifold'`,
  later `'_corewise'`), so routes by call type use the same mechanism.
- `carries_K`: whether the row runs with the call's tangent stack `K` or with `K = 0`. One `GroupLengths` per node,
  never inferred from shapes; the same tilde step serves `g` (`K = 0`) and `JtJp` (`K`), since every string writes `K`
  on the operands that carry the direction and `K = 0` reduces it to the plain string.
- `start` (P6): `'ones'`, `'zeros'` or `None`; a sweep's start sized by the end bond of its own store (its first read),
  ones in slot 0 for the plain grade, zeros for the others.

**The closure** `_closure(kind, want, held, present)`: a cached depth-first search from `want` over hashables only. A
held name is a leaf. The first applicable route is taken. Missing arguments raise with the chain ("'r' needs the
argument y, which was not given (needed through f -> r)"). A held variable never changes the route. Wanting a
variable never changes a value (row 6.4): routes are structural, values agree to rounding.

**Private nodes** (leading underscore) are never wanted and never slots:
- `_eta_tilde_top` (P6), the **short form**: only the slots `[c - a + 1, c]` of `eta_tilde` on every jet axis
  (`a = min(J_in_i, F)`, `c` the corner), each two lowered-corner readouts. `V_tilde` always reads it, so the adjoint
  keeps today's cost (a line: `2n + 1` slot-pair contractions per term, against `(n+1)(n+2)/2` looped or `(n+1)^2`
  scanned for the full `eta_tilde`).
- `_frame.nu_L_dot`, `_frame.eta_D_dot` (P7): the frame-form dot nodes that `Jp` reads; the public `nu_L_dot` and
  `eta_D_dot` are route rows over them (`identity_step`, needing `variations`), so P8 could put the raw-direction route
  in front (needing `core_directions`) without changing what `Jp` reads (O-12).
- the **twins** `'_Jp.' + name.lstrip('_')` (P7): the `Jp`-seeded adjoint, derived mechanically from the rows on `g`'s
  path (`_JP_PATH`): same step and start, `carries_K=True`, tilde reads renamed, `r` read as `Jp`; `JtJp` is the twin
  of `g`; no twin of the full `eta_tilde` or of `g`. Helpers `_base`, `_letter`, `_table_name` read through the prefix.

**Steps** (`sampling_steps`): pure math on one site's arrays, no loop, no masks, no layout. Each term is one literal
`contractions.jet_contract('<string>', ...)` call through the module attribute, with statics `lens`, `order`, `form`
by keyword. Leaf steps pass the clipped jet shape read off the operand's static shape; all others pass `order`.
Bodies are built by factories memoized on `(step_name, lens, order, form)`: "a body closes over the record, the box
and the form, nothing per site". `form` is `'loop'` on ragged, `'scan'` on uniform. One step serves both layouts (a
uniform per-site slice has the ragged per-site layout). The start is joined to a sweep's output by one helper,
`_with_end`.

**`HeldVariables`**: a frozen dataclass, one `Optional` field per **public computed variable** (P6's rule; 25 slots
after P7), not `w` (an argument). It reads like a dictionary over filled slots; unknown names raise; `with_values`
returns a new record; `==` raises with its own message (no `allclose` exists for it); a pytree when jax is present.
Every filled slot is shape-checked against the table (`_expected`/`_check_form`, recursive), read or not; values are
trusted.

**What the engine checks** (structure only): kind, names, jet shape, entries-with-jets, frame structure, held forms,
and (P7) that every `V[i]` and `H[i]` has exactly the `K + C` prefix read from `V[0]` plus its core's axes; a size-1
axis would otherwise broadcast silently.

**Dtype**: one result dtype, by `jets._lowest_precision_dtype` over the arrays the closure's rows read plus every held
variable that is read or wanted; each cast once; every output in that dtype except `w`, returned as given.

**Strings**: the literals are a closed list, `tests/_jet_contract_cases.STRINGS` (29, then 31 with `eta_top`).
"Option (b)": first arguments of `jet_contract` are left out of the interpreter test's `scan_vocabulary`; two guards
check that every library literal naming `J` is such an argument and that every such literal is in `STRINGS`.

**Independent witnesses** for tests: the reference module (P4c) and the generic twin `tests/_generic_twin.py` (P6;
numpy and itertools only); a temporary bridge to the old kernels `tests/bridge/test_old_kernels_bridge.py`.

## 4. Decisions

| source | decision | who | how firm | purpose and limit | in force? |
| --- | --- | --- | --- | --- | --- |
| `P4_HANDOVER.md` 4.1 | Bring each term to left-orthogonal form before the plan's difference route | agent (implementer); reviewer confirmed (r1 #10) | not recorded | accuracy at rounding for any norm; "not a departure that needs a decision" | yes |
| `P4_HANDOVER.md` 4.2.1-2 | Centers: denominator `max(1, \|\|T(D,L)\|\|)`, maximum over sites and families; a `None` family skipped; `(None, None)` raises | agent, then Nick agreeing to a recommendation: "1. Ok." (2026-11-17 15:18, commit `ae3811df`) | firm | reviewer r1 #11 asked that someone decide | yes |
| `P4_HANDOVER.md` 4.2.6; r1 #12 | `UT3Frame.is_consistent` now `<= rtol * max(1, \|\|T\|\|)` (looser below norm 1) | follows the plan; Nick agreeing: "2. Ok." (2026-11-17) | firm | changelog entry owed at P19 | yes |
| `P4_HANDOVER.md` 4.2.3-4 | Uniform centers are two bare supercores; uniform twins delegate to ragged (unrolled under jit) | agent | not recorded | P15 decides what the geometry returns as centers; unrolling departs in style from "no loop unrolling" | yes |
| `P4_RESPONSE_r1.md` #5 | Uniform twins *select* the padding (`where`) instead of multiplying by masks | agent | not recorded | padding is don't-care; the library's masking elsewhere still multiplies (so `nan` padding becomes `nan`) | yes; **REVISIT** (a), (d): differs from the library-wide multiplicative masking; agent's choice on a cross-cutting convention |
| `P4_HANDOVER.md` 5.1; `ae3811df` | `(x - y).norm()` across gauges (error like `eps \|\|T\|\|^2`): not fixed now | Nick, his own words: "3. Note for consideration later, after this refactor." (2026-11-17) | firm (as a deferral) | backlog in `dev/HANDOFF.md` | deferred (sec. 5) |
| `P4a_HANDOVER.md` 4, choices 1-9 | The "rulings of 2026-11-19" (1 jax optimizer pin accepts `auto`/`optimal`; 2 no-`J` string raises; 3 carrier by clipped slots; 4 first full partner scanned; 5 unreachable corner by one `contract`; 6 memo key; 7 reading `order`) | unclear (named "rulings"; findings in the same slice were "ruled by Claude"); likely orchestrator | firm | define `jet_contract`'s edge behaviour | yes (letter `J` now `P`) |
| `P4a_HANDOVER.md` 4, departure 1 | An input term of `J` alone raises | agent; reviewer agreed | not recorded | strings right or wrong at every order | yes |
| `P4a_HANDOVER.md` 3; `P4a_REVIEW_r2.md` | No full gate after a review round that changed only tests/docstrings | orchestrator ("as ruled") | not recorded | saves hours per slice; the reviewer suggests a targeted floor run instead | practice continues (assumed) |
| `P4b_HANDOVER.md` 1, 4 | `sampling_definitions._einsum` passes `optimize='greedy'` on jax too | orchestrator (Claude), "decided by Claude as minor" | firm in effect (docstring says do not restore) | the house convention is "jax path omits optimize"; this is the only exception | yes; **REVISIT** (a): an exception to a stated code-style convention, made by the orchestrator |
| `P4b_REVIEW_r1.md` #1; `P4b_HANDOVER.md` choice 4 | `index_to_one_hot`: numpy index outside `[-N, N)` raises; jax index unchecked (zeros) | orchestrator (Claude) | firm | a zero vector would turn a bad index into plausible data; jax cannot check a tracer | yes |
| `P4c_HANDOVER.md` choice 2 | One grid for every variable of a call (not per variable or kind) | agent | not recorded | simplicity of a slow reference | yes |
| `P4d_HANDOVER.md` 4.1 | `jets` may import `contractions` (one reader of the jet shape); `test_import_graph` changed against the plan | agent, per the orchestrator's brief point 1 | not recorded | acyclic (pinned) | yes |
| `P4d_HANDOVER.md` 4.3-4.5 | `rescale_direction` refuses entries; a 1-d length of size 1 at `m = 1` accepted; frontend reads the jet shape before its other checks | agent; reviewer agreed | not recorded | | yes |
| `P4d_HANDOVER.md` 2 (`BRIEF.md`) | Every `subTest` label is a builtin; guard in conftest (`94613e3f`) | orchestrator | firm | xdist on numpy 1.x cannot send numpy scalars | yes |
| `P5_DESIGN_SKETCH.md` 2; review 1 | Several rows per name (routes), first applicable wins, ordered most specific first, tested; a held variable never changes the route | agent proposal, reviewer conditions, orchestrator rulings 2026-11-20 | firm | route by what is held is a cost optimization left to Part 2 | yes |
| `P5_DESIGN_REVIEW.md` 1; P5 ruling 1 | The call type is a pseudo-argument in `present` (`'_manifold'`); the corewise graph to be derived from the manifold one, not a name map | reviewer, ruled by orchestrator | firm | one mechanism for all static call facts | yes (P8 outside this set) |
| `P5_DESIGN_SKETCH.md` 3; review 2 | The `K = 0` record: per-row `carries_K`; the plan's "one record per computation" amended to "one record per node" | agent proposal, reviewer, orchestrator ruling 2 | firm | avoids doubled strings; strictness kept node by node | yes; **REVISIT** (d): amends a plan rule; maintainer's approval not recorded here |
| `P5_DESIGN_SKETCH.md` 7; review 6 | Option (b): `jet_contract` literals out of `scan_vocabulary`; guards (i) and (ii) ("in `STRINGS`") | agent; reviewer loosened guard (ii) | not recorded | the case file stays authoritative | yes |
| `P5_DESIGN_SKETCH.md` 2; review 7 | `step_name` a string resolved by `getattr` | agent; reviewer accepted with a resolve test | not recorded | test hook; costs static readability | yes |
| `P5_DESIGN_REVIEW.md` 5 | `w` is an argument, not a `HeldVariables` slot | agent and reviewer | not recorded | | yes |
| `P5_RESPONSE_r1.md` ruling 2 | Dtype: held variables read **or wanted** are counted and cast; one dtype for the returned tuple (but `w`) | orchestrator (Claude) | firm | O-11; reviewer had recommended "return held values exactly as handed in" | yes; **REVISIT** (c): three competing rules in one round; the "but `w`" exception is easy to lose |
| `P5_HANDOVER.md` 2; P5 ruling | Prose type fields in docstrings become real types; the `docs/conf.py` skip hook reverted | orchestrator | firm | prose in a numpy type field becomes a cross-reference (it linked to a wrong target) | yes |
| `P5_HANDOVER.md` 3.9 | `HeldVariables` refuses `==` with its own message, not the `ExplicitEquality` mixin | agent; reviewer agreed | not recorded | the mixin's message names `allclose` | yes |
| `P6_DESIGN_REVIEW.md` 1, 2, 5 | `V_tilde` has one route, always over the private short node; full `eta_tilde` only when wanted; no "want-fact" in `present` | reviewer (over the implementer's want-fact), ruled by orchestrator | firm | keeps `g` independent of `want`; costs two duplicated readouts per slot when both are wanted | yes |
| `P6_DESIGN_REVIEW.md` A; P6 ruling 3 | Rows declare their `start`; start by node name left to P9 | reviewer, orchestrator | firm | apply's `nu_tilde[d]` is the seed, not a grade's constant | yes |
| `P6_DESIGN_REVIEW.md` B; P6 ruling 4 | Slots are every public computed variable (amends P5's "read by another row") | reviewer suggestion, orchestrator | firm | row 6.4: every variable can be wanted and held | yes |
| `P6_HANDOVER.md` 3.3 | `STRINGS` lists only what the library writes (the `K`-written forms), not the plan's `K`-free readout | agent; reviewer agreed | not recorded | guard (ii) | yes |
| `P7_DESIGN_REVIEW.md` 4; plan P7 | O-12 via private frame nodes and public route rows, from P7 on (not a rename in P8) | reviewer (over the implementer's P8 rename), orchestrator | firm | no public name moves between slices; a held raw `nu_L_dot` cannot feed `Jp` | yes |
| `P7_DESIGN_REVIEW.md` 3; plan P7 | Structural check of the `K + C` prefix on every `V[i]`, `H[i]`; P10 applies the same rule to `W` and `C` | orchestrator: "ruled by Claude" | firm | CLAUDE.md "structural problems always raise"; "flagged for the maintainer at the pause after P11" | yes (W/C check exists today, `sampling_variables.py:1180`); **REVISIT** (d): the extension to `W`/`C` was flagged for the maintainer; his answer is not in this set |
| `P7_DESIGN_NOTE.md` 3; review 2 | Twins named `'_Jp.' + name.lstrip('_')`, derived mechanically; none of full `eta_tilde` or `g` | agent; reviewer; orchestrator ruling 1 | firm | one source of truth | yes |
| `P7_HANDOVER.md` 3.1 | Dot steps named by grade, to serve both direction forms in P8 | agent | not recorded | | yes |

Routine items not given rows: test file placement, tolerances (1e-12 / 1e-5), mutant lists, signature column fixes,
docstring wording.

## 5. Open items

Status checked against the code or `git log` where noted; "unknown" means neither this set nor a brief check settled it.

**Deferred by the maintainer or to after Part 1**
1. **Accurate norm of a difference of two T3s.** `(x - y).norm()` loses accuracy across gauges, error like
   `eps ||T||^2` (a consistent frame of norm `3.7e6` reads `3.9e-10` by subtraction, `4e-15` by P4's route). Remedy:
   the private `_tt_difference_norm` in `backend/fv_operations.py` (by the razor, maybe a public function in
   `t3_linalg`, which `fv_operations` cannot import), and whether `-` then `norm` should use it. Source
   `P4_HANDOVER.md` 5.1, `P4_REVIEW_r1.md` #13; Nick 2026-11-17 "after this refactor"; recorded in `dev/HANDOFF.md`'s
   backlog. **After Part 1** (unscheduled within it).
2. **Changelog: `UT3Frame.is_consistent` threshold** changed from `rtol * ||T||` to `rtol * max(1, ||T||)` (looser
   below norm 1, and far more accurate). Source `P4_REVIEW_r1.md` #12, `ae3811df`. **P19.**

**Library defects found outside the slices, not fixed in them**
3. **`tt_squash_tails` (ragged) promotes float32 numpy cores to float64** (`xnp.ones((r, 1))` in an einsum), so frames
   built from a float32 numpy point have float64 cores in places. `P4_HANDOVER.md` 5.2. Still in the code today
   (`t3toolbox/backend/tt_operations.py:78,83`, checked). **Unscheduled** (may be in the bug-fix list after Part 1;
   not verified).
4. **numpy's SVD never returns on a Tucker core containing `inf`**: `t3_orthogonal_representations` and every other
   orthogonalization would hang on such input (P4's checkers guard themselves). `P4_HANDOVER.md` 5.3, 4.3.
   **Unscheduled.**
5. **Multiplicative uniform masking turns `nan`/`inf` padding into `nan`** everywhere except P4's twins (which
   select). Consistent with the equivalence contract only for finite garbage; docstrings elsewhere may claim more.
   `P4_HANDOVER.md` 5.5, `P4_REVIEW_r1.md` #5. **Unscheduled.**
6. **An SVD that fails to converge on finite input reads `nan`, i.e. "inconsistent"**, in P4's checkers (recorded,
   accepted). `P4_REVIEW_r1.md` #6, `P4_RESPONSE_r1.md` #6. Caveat, no action.

**For P16 (enforcement) — probably handled there; not verified in this survey**
7. Enforcement must pass `safety.effective_rtol(frame.data)`, not the default `rtol = 1e-9`: a float32 frame reads
   about `1e-6` (jax) or `2.5e-7` (numpy). Note also `effective_rtol` gives `1e-9` for a float32 *numpy* frame, so such
   a frame fails (as `is_orthogonal` already does). `P4_HANDOVER.md` 4.1, `P4_REVIEW_r1.md` #14.
8. Cost: the frame residual costs several frame constructions; the centers' grows like `d**2` (4.5 s at `d = 8`).
   `P4_HANDOVER.md` 5.6. Today `backend/optimizers.py:478` says consistency is not checked and points users to the
   residuals.

**For P19 (documentation)**
9. `docs/numerical_contracts.md` and `docs/contributor/precompute_and_caching.md` name the cached residuals and were
   not updated for `consistency_residual`. `P4_HANDOVER.md` 4.5. **P19.**
10. `affine_jet` and `index_to_one_hot` are not mentioned in `docs/api_reference.rst` or the user pages.
    `P4d_HANDOVER.md` 6. **P19.**
11. (Resolved, for the record) `sampling_variables`' docstring "Held variables are used as given" was to become "used,
    not recomputed; values trusted" (`P5_REVIEW_r2.md` note 2, "P19 can take it"): the current docstring already says
    so (`sampling_variables.py:2065`).

**For P20 and the frontend switch-over (P13)**
12. Delete `tests/bridge/test_old_kernels_bridge.py` (temporary). `P6_HANDOVER.md`, `P6_DESIGN_NOTE.md` 4. **P20.**
13. The old model layer in `t3toolbox/fitting.py` still takes integer orders and `(ww, pp)`: `_canonical_weight(order:
    int)`, `_check_ragged_sample(..., order=0)`, a comment in `LocalModel.sample`, the `*_derivatives_model(geometry,
    x, ww, pp, order: int, ...)` factories; also `sampling_derivatives` and the old frontend methods. They stay "until
    the frontend switch-over, which replaces the model factories" (P13) and until P20. `P4d_HANDOVER.md` 5.
    Status after P13: unknown from this set.
14. The bridge in `test_sampling_definitions.py` (`TestAgainstTheOldKernels`, calling `t3_probe_derivatives` and
    `dense_entries_derivatives`) goes in P20; so do `test_dispatch.py`'s tests of the old operations
    (`test_jit_probe_derivatives`, the two-hole and derivative-kind tests, `_probe_derivatives_problem_jax`,
    `test_jit_uniform_derivatives`). `P4d_HANDOVER.md` 5. **P20.**

**For Part 2 (performance)**
15. `jet_contract` `'scan'` at `m >= 2` falls back to the loop; the program grows with the box (marker `PART 2 (row
    5.4, jets in several variables)`, O-38). `P4a_HANDOVER.md` 1. **Part 2.**
16. The contraction order inside a step of `jet_contract` (row 5.5; expected-failure test `TestOrderInsideAStep`; the
    "Carried to Part 2" item 4 in `TARGET_DECISIONS.md`): 16 of 20 product cases costly at order 4, all at order 1.
    `P4a_HANDOVER.md` 2. **Part 2.**
17. Route selection by what is held (e.g. use a held `eta_D` instead of recomputing `eta` on the `Vc` route): a cost
    optimization deliberately not built. `P5_DESIGN_REVIEW.md` 1. **Part 2.**

**Small library notes, unscheduled**
18. `jets._lowest_precision_dtype` is private but imported by `data_preparation` and `sampling_variables`; "if a third
    appears, it may deserve a public home in `common`". Still two outside importers today (checked).
    `P5_HANDOVER.md` 4. **Unscheduled** (simplification pass?).
19. `check_sample` looks at shapes only (an index out of range is not caught) and refuses packed uniform samples
    ("check before packing"). `P4d` docstring, `P4d_HANDOVER.md` 1. Caveat.
20. The frontend reaches private backend helpers (`jets._kind_and_order`, `_squared_weights`). `P4d_REVIEW_r1.md`,
    "The razor". Noted, not a finding. **Matcher arc / simplification?** (unscheduled).
21. Three helpers in `fv_operations` duplicate code of modules it cannot import (`_tucker_down_factors` /
    `t3_orthogonalization._down_orthogonalize_tucker_cores_step`; `_tt_left_orthogonal_norm` /
    `geometry.t3_left_orthogonal_norm_sq`; `_tt_core_direct_sum` / `t3_linalg.t3_add`), each naming its twin.
    `P4_RESPONSE_r1.md` #9. **Unscheduled.**
22. The plan's P4 wording named `t3_operations` for the difference, but addition is in `t3_linalg` ("a note for the
    plan"), and its row-4.1 note guessed the check "core-sized" and "needs an orthogonal frame" (built: neither; cost
    `d**2`). `P4_REVIEW_r1.md` #9, #11. Plan wording only.

**Test time and memory (backlog "trimming test_dispatch time")**
23. `test_dispatch.py`'s `jet_contract` jit test about 53 to 60 s (P4a added 7 jits in round 1; the reviewer suggested
    a floor run of `-k jet_contract` before committing); the dense test 14 jits per function and dtype, about 20 s.
    `P4a_HANDOVER.md` 5.2, `P4a_REVIEW_r2.md`, `P4b_HANDOVER.md` 5.2. **Unscheduled backlog.**
24. `tests/test_sampling_definitions.py` about 217 s (224 s on the floor). If CI time matters, the acceptable cut is
    `TestJetsTwoWays` on the four-site problem (drop its mixed modes, keep the line at `(3,)`). `P4c_HANDOVER.md` 3,
    `P4c_REVIEW_r1.md`. **Unscheduled.**
25. Suite memory: peaks 10.1 to 10.4 GB with as little as 1.9 to 2.0 GB free at lowest on the 13 GB laptop (P4a, P4d,
    P7): "within the margin, but closer to it". **Watch**, unscheduled.

**Carried to slices P8 to P11 (all outside this set; listed so the check is possible)**
26. P8: derive the corewise graph from the manifold one by a declared table plus `'_corewise'` in `present` (not a
    name map); add the raw-direction routes in front of `nu_L_dot`/`eta_D_dot` (`needs={'core_directions'}`); `Kp`
    twins through `_base`. `P5_DESIGN_REVIEW.md` 1, `P7_DESIGN_REVIEW.md` 4, 6.2. Status: unknown here (P8 built).
27. P9: a start by node name (apply's `nu_tilde[d]` is the seed times the ones of bond `d`); apply and entries their
    own seed steps; the bridge's `sigma_hat` comparison. `P6_DESIGN_REVIEW.md` A, `P6_HANDOVER.md` 3. Status unknown
    here (P9 built).
28. P10: readout strings with `W` kept for `sum_over_samples=False` (about nine, plus their `K` forms for `JtJp` and
    `Kp`), added to `STRINGS` and chosen by a static flag — written into the plan (`2aee3c1d`). Both appear done: the
    `W`-group check exists (`sampling_variables.py:1180`) and `_jet_contract_cases.py` holds `W`-keeping readouts in
    their `K` forms (`'PWKCi,PWo->WKCio'`, `'PWCa,PWCi,PWKCb->WKCaib'`, ...; checked). The dtype matrix should state: a held variable of
    another precision counts and is cast; `use_jax` reads every held value, so a jax held variable neither read nor
    wanted still makes the outputs jax. If the dtype ruling is copied into the plan or a decision record, write
    "every output but `w`". `P5_REVIEW_r1.md` #2, `P5_REVIEW_r2.md` notes 1 and 3. Status unknown here (P10 built).
29. Each later slice was to delete its `NotImplementedError` and the test that it raised (`P5_REVIEW_r1.md`, departure
    5). None remain in `sampling_variables.py` today (checked).

**Questions to the maintainer from these records**
30. Whether the structural check of each group across operands (`K` in P7, `W` and `C` in P10) is right for the
    backend, or the backend should trust the structure and point to a checker: "flagged for the maintainer at the
    pause after P11" (`PART1_PLAN.md` P7 text, `P7_DESIGN_REVIEW.md` 3). His answer is not in this set. **Check the
    pause-after-P11 record.**

## 6. Story material
- **Pace.** P4 took one working day (17 Nov) with two review rounds and a pause. The jet sub-arc P4a to P4d was built,
  reviewed and committed in one afternoon (19 Nov, 14:08 to 19:18). P5, P6 and P7 (each a design note, a design
  review, a build, a review and a full gate of 20 to 30 minutes) were committed overnight on 20 Nov at 02:57, 04:07
  and 05:12. Commits carry Claude Fable 5.2 for P4 and Claude Opus 5.5 from P4a on.
- **Roles.** Each slice: one implementer agent, one reviewer agent, the orchestrator ruling between them; the
  maintainer answered at the pauses (P4's three items in three words each).
- **The accuracy surprise (P4).** The plan's route to check a frame's consistency, built literally, failed ordinary
  frames: the residual of a *consistent* frame grew like `eps ||T||` (0.57 at norm `4e14`). One extra
  orthogonalization per term fixed it. The reviewer then found an inconsistent float32 frame reading exactly `0.0`
  (a squared norm overflowing to `inf`, `num / inf = 0`), a silent pass. The same investigation exposed that the
  library's own `(x - y).norm()` loses accuracy across gauges.
- **A test that hangs is not a test** (P4): with the guard removed, numpy's SVD on an `inf` never returned and ignored
  `SIGALRM`; the fix was a mock that refuses non-finite input before any SVD.
- **The floor env as a bug finder.** jax 0.4.30's default `'optimal'` einsum path made CI's floor leg hang for hours
  (P4b); numpy 1.x scalar promotion turned `f` into float64 (P5); xdist on numpy 1.x could not send numpy scalars as
  `subTest` labels (a library-wide guard followed).
- **A latent wrong link** (P5): prose like "of the type of z" in numpy type fields had silently linked to
  `ManifoldCurvatureData.z` in the rendered docs; adding `HeldVariables.z` made Sphinx warn, and the fix went to the
  docstrings, not to a Sphinx hook.
- **Design reviews changed the engine's shape.** The reviewer turned the implementer's "want-fact" into a single
  route over a private node (P6), and a planned rename of public names in P8 into route rows from P7 on.
- Maintainer quotation: "1. Ok. 2. Ok. 3. Note for consideration later, after this refactor." (2026-11-17, 15:18; via
  commit `ae3811df`).

## 7. Doubts
1. **Letters.** All 30 records use `J` and `J_in_i`; since M0 (`64465d8b`, 2026-11-22) the code says `P` and `F_in`.
   A consolidated document must use the new letters; quotations of strings (`'JWCa,Caib,JWCi->JWCb'`) in these records
   are stale in that letter.
2. **Who made "the rulings of 2026-11-19"** (P4a's seven) and "the orchestrator's rulings of 2026-11-20" (P5 1 to 8,
   P6 3, 4, 7, P7 1, 3): the rulings themselves are in `LOG.md` or `ORCHESTRATION.md`, not here. The handovers call
   them the orchestrator's; P4a's are just "rulings". Whether the maintainer saw them is not recorded here.
3. **Bases**: the P4d review says it reviewed changes "on `50346a1d`", the P4d handover "at `5a102126`". `50346a1d`
   (2026-11-19, "tests: one more subTest label made a builtin; the rule written into the agents' brief") sits between
   them, so both are right; the handover's base is just stale by one commit.
4. **P5's test count**: the handover counts against "P4d's gate (the guard's run, 1,665 passed)", while P4d's own
   gate reported 1,662; the conftest guard commit (`94613e3f`) presumably added 3 tests. P6 counts against "P5's
   committed run (1,706)", one more than P5's handover (1,705). Small, unexplained in these files.
5. **The `K`-free `W`-keeping readouts** (`'JWCi,JWo->WCio'` and kin, which P5's finding A expected) are not in
   `STRINGS` today, only the `K`-written forms; consistent with P6's rule that `STRINGS` lists what the library writes
   (with `K = 0` they reduce to the plain ones), but the count "about nine" in the plan's P10 text is then stale.
6. **"Wanting never changes a value"** is called "the maintainer's rule" by the P6 reviewer (row 6.4); its source is
   outside this set.
7. **`docs/numerical_contracts.md` and `precompute_and_caching.md`** (item 9) may have been updated in P16; not
   checked.
