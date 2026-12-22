# Survey 02: the slice log (`implementation/LOG.md`)

Surveyed document: `dev/graded_messages/implementation/LOG.md` (2,066 lines), cited below as **LOG** with line
numbers (`LOG:346-393`). Commit hashes are the log's own; where the log gives none, they come from
`git log main..graded-messages` (marked "git"). Read whole on 2026-12-05.

**Vocabulary used throughout** (the log's private terms, defined once):

- **slice**: one reviewed unit of the refactor (P0 to P20, P4a to P4d, M0 to M5, K0 to K7). Built by an
  *implementer* agent, checked by a *reviewer* agent in *rounds* (verdict NOT YET or SIGN OFF), then looked over and
  committed by the *orchestrator* (the Claude session that keeps the log). A *design note* and *design review* came
  before code from P5 on. A *handover* is the implementer's report.
- **gate**: the full check run by `run_gate.sh`: the test suite under pytest-xdist (`-n 3`, later `-n 2`), module
  doctests, the quickstart page, the docs pages, the 14 examples, Sphinx with 0 warnings, and the slow tier.
- **floor leg**: the CI job on the oldest supported stack (py3.9, numpy 1.x, jax 0.4.30); the **current leg** is
  py3.11 / numpy 2 / jax 0.10. Locally the floor is the `tttt` env.
- **mutant**: a deliberate code change a reviewer makes to see whether the tests catch it ("killed").
- **battery / tally / expected-red list**: a battery is a recorded set of outputs compared bit for bit across a
  change; the tally compares per-test-node counts with a baseline run; the expected-red list names the tests a
  half-finished change is known to break.
- **jet**: a truncated Taylor polynomial carried along an axis; the **jet group** (`J`, renamed `P` in M0) holds
  its coefficient axes; `order` is the jet shape, a tuple (`()` = no jets); `F` the box sizes; `F_in_i` the input jet
  sizes of mode `i`.
- **groups**: `P` jet, `W` sample (probe) stack, `K` tangent-direction stack, `C` frame (base-point) stack.
- **kinds**: `probe`, `apply`, `entries` (the three sampling operations). **Call types**: *manifold* (a frame of four
  stores `D, U, L, R` plus variations `V, H`) and *corewise* (a point `(B, G)`, raw cores).
- **sampling variables / grades**: the messages the engine computes: plain (`xi, mu, nu, eta, z`), tilde (the
  adjoint sweep: `xi_tilde ... g`), dot (forward derivative: `xi_dot ... Jp`), tilde-dot (second order: `Kp`).
- **engine**: `backend/sampling_variables.py`, one declared graph of rows computing every variable; **held**
  variables (`HeldVariables`, `held=`) are values given back to it so they are not recomputed.
- **reference module**: `backend/sampling_definitions.py`, a dense independent definition of each variable.
- **bridge**: temporary tests comparing the engine against the old kernels (deleted with them).
- **uniform / ragged / packed**: ragged = tuples of arrays of different shapes; uniform = padded supercores with
  boolean masks; *packed* = a per-mode object padded into one array. **Junk** = arbitrary values put in padding by a
  test to prove they never reach a result.
- **oracle / batch**: the fitting layer's data access after P14/P16: `LeastSquaresOracle` answers queries for a
  `LeastSquaresBatch` (kind, order, sample, data, weights).
- **translation**: a decorator that keeps the 2026.5.0 optimizer call form working; to be deleted in P17.
- **`Y`, `Y*`, `c`**: the data space, its dual; `c` is the transposes' data argument (was `residual`).
- **side branch / squash**: big slices were built in parts on a local branch (`p16-wip`, `m2-wip`, `k1-wip` ...)
  and squashed into one commit on `graded-messages`.

---

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `dev/graded_messages/implementation/LOG.md` | Orchestrator's per-slice record: rounds, rulings, evidence, carried items, pauses | 2026-11-16 to 2026-12-05 | RECORD (its "Carried" / "For P19" lists are LIVE) | FOLD (carried items into the working checklist of §5 below; the rest ARCHIVE) |

Pointers the log relies on, covered by other surveys: `PART1_PLAN.md`, `../TARGET_DECISIONS.md`,
`../SAMPLE_VARIABLES.md`, `ORCHESTRATION.md`, `BRIEF.md`, `K_BRIEF.md`, `M_ARC_DECISIONS.md`, `K_ARC_DECISIONS.md`
(entries 1 to 222), `../SAMPLING_AUDIT.md`, `../DATA_METRIC_PLAN.md`, `../PACKING_PLAN.md`,
`K_ORCHESTRATOR_HANDOFF.md`, `dev/PROCESS_HANDOFF.md`, `JUNK_RULE_SURVEY.md`, `dev/zeroing_validation/`,
`dev/OPEN_QUESTION_masking_mechanism.md`, every `*_HANDOVER.md` / `*_REVIEW_r*.md`, and the script folders
`m0/`, `k0/` to `k7/` (`steps/remake.sh` per K part), `implementation/bench/` (the slowdown study). The log names
`run_gate.sh` as the gate script (still used; K1 part 3 changed it to run each page alone, K5 added
`tests/test_sampling_uniform.py` to its slow step: LOG:1644-1645, 1854-1855).

---

## 2. What was done

Suite counts are "passed" (5 skipped and 1 xfailed throughout until K5, then 7 skipped and 1 xfailed). The single
xfail is the row-5.5 contraction-order test (LOG:44-46, 374-376).

### Part 1, first stretch (cloud session, 2026-11-16/17)

**P0, baseline** (2026-11-16; `8b57bc1f` git). Gate script, inventory, measured baseline in `P0_BASELINE.md`. Two
rounds. Unchanged tree: 1,407 passed, 49,058 subtests; a gate ~27 min on 2 workers (cloud: py3.13, numpy 2.5, jax
0.12, 8 GB). Known limit left unfixed: a descendant ignoring SIGTERM can outlive a timed-out step (finding 10).
Machine restarted once. LOG:6-26.

**P1, `jet_contract` and `GroupLengths`** (2026-11-17; `3fcfbe72` git). Added to `backend/contractions.py` (additions
only): `GroupLengths(T, W, K, C)`, `jet_contract(subscripts, *operands, lens, over_orders)`. Two rounds plus a small
third pass. +36 tests; gate 1,442 passed, 60,982 subtests. Reviewer's two independent methods (5,214 cases, 5.9e-15);
66 mutations. To the maintainer: contraction order inside a step deferred to Part 2 (row 5.5; `PART 2 (row 5.5)`
markers and an xfail test); the site group `S`, which Claude had added to row 5.4 without asking, removed (rule: new
groups only after deliberation); the affine group `A` kept (later superseded); jets in several variables noted as a
future feature (became P4a to P4d). One server stop. LOG:28-60.

**P2, reference module and dense functions** (2026-11-17; `a38d1a3a` git). New `backend/sampling_definitions.py`
(37 functions, one per variable, dense contraction; jets by roots of unity + DFT); `dense_probe(T, ww, pp=None,
order=0)` new form with its 12 callers; new `dense_apply`, `dense_entries`. Two rounds. +59 tests; 1,501 passed,
65,157 subtests. Reviewer recomputed all 37 names independently (1.4e-14); 77 mutations. Two session interruptions
(one machine restart). LOG:62-103.

**P3, jets, checkers, data preparation** (2026-11-17; `625d3ba3` git). New `backend/jets.py` (dual-jet helper and
inverse, four derivative-data functions, `check_sample`, `check_data`, `check_weight`, two `pp` validators) and
`backend/data_preparation.py` (block norms, equalizing weight, two rescalings, `t3_unscale_coordinates` + uniform twin,
`check_coordinate_scales`); nine backend functions plus `dual_jet_to_jet`, `rescale_coordinates` in
`t3toolbox.fitting`; `unscale_coordinates` on both tensor classes. Two rounds (round 2 one-line fix by Claude:
`ut3_unscale_coordinates` back in `__all__`). +81 tests; 1,580 passed, 65,875 subtests; 167 mutations. Maintainer:
a function taking `kind` is "three functions in one" (realized in K6). LOG:105-146.

**P4, frame checkers** (2026-11-17, 15:14; `59917252` git; touched `backend/fv_operations.py`,
`backend/ufv_operations.py`, both frame classes, new `tests/backend/test_frame_consistency.py`). The centers'
consistency residual (normalized by `max(1, ||T(D,L)||)`, max over sites and families) and the frame residual;
`UT3Frame.is_consistent` changed from `rtol*||T||` to `rtol*max(1,||T||)`; overflow-safe norms (`nan`, never 0);
Tucker cores shared so each difference is a TT difference (centers' residual 13.6 s -> 4.5 s); `LinAlgError` handled
per stack element. Two rounds. Suite 1,632 (with Claude's added scale test). LOG:159-204.

**Plan phase for the generalized jets** (2026-11-17, 15:15 to 16:30). Ordered at 13:49 for the pause. Opus writer +
Opus critic, three critic rounds (`reviews/jet_group_plan/`); four new slices P4a to P4d; open points O-36 to O-47,
names N32 to N42; draft `a69e497`, critic r1 `50e2b62`, answers folded `48a1af4`. Maintainer answered at 16:21/16:26.
Paused "a couple days". LOG:206-278.

### Move to the laptop and the jets sub-arc (2026-11-19)

**Move** (10:18): branch at `680ca36`; new `ORCHESTRATION.md`; banners on `TARGET_DECISIONS.md`,
`SAMPLE_VARIABLES.md`. **Resume** (10:50 to 11:45): Part 1 plan signed off as a whole; draft PR #26 opened 10:57
(first CI ever on the branch); amendments for the jets made in `TARGET_DECISIONS.md` and `SAMPLE_VARIABLES.md`;
laptop baseline (`BASELINE_laptop.md`) at `10e680d`: 1,632 passed, suite 23 min at `-n 3`, peak 9.8 GB with 2.5 GB
left. Two Opus 5.5 high agents oriented (about 270k and 280k tokens). LOG:280-344.

**P4a, `jet_contract` over one jet group of any number of axes** (11:45 to 14:08; `45a92b1f` git). Rewrote the
`jet_contract` section: `GroupLengths(J, W, K, C)`, `jet_contract(subscripts, *operands, lens, order, over_orders)`,
caching on string and on (string, sizes, order), `_read_order`; `tests/_jet_contract_cases.py` (29 strings),
`tests/test_jet_contract.py` (47 tests). Two rounds (one should-fix: two code paths never compiled under jit). Suite
1,647. Found outside the slice: **the CI floor leg hangs on the branch** (hours instead of 11 to 16 min).
LOG:346-393.

**P4b, input jets and dense functions; floor hang fixed** (14:08 to 15:39; `d26f1d4c`). `jets.affine_jet(ww,
*directions)`, `jets.index_to_one_hot(index, shape)`; `dense_probe(T, ww, order=())`, `dense_apply(T, ww, order=())`,
`dense_entries(T, index)`; `_dense_contract`, `_check_pp_and_order` deleted. **Hang cause:**
`sampling_definitions._einsum` called `jnp.einsum` without `optimize`; on jax 0.4.30 the default `'optimal'` is an
exhaustive path search; fixed with `optimize='greedy'`. Two rounds (`index_to_one_hot` made to raise outside the
grid, as numpy indexing). Suite 1,657. LOG:395-435.

**CI after P4b** (16:05, 16:17): run 44620999298 on `d26f1d4c`: floor no longer hangs but two tests fail (numpy
`int64` `subTest` labels, which xdist on numpy 1.x cannot send); fixed (`3ccff5da`); run 44624219934: **first fully
green CI on the branch, floor included**. LOG:437-451.

**P4c, reference module in several variables** (15:39 to 17:17; `5a102126`). The 37 functions take `order=()`
and input jets (no `pp`); own jet-shape reader; grid of `M_j = d(a_j - 1) + n_j + 1` roots per axis;
`TestAgainstTheOldKernels` bridge. One round. Suite 1,660. Test file time 132 -> 217 s. CI: one more numpy
`subTest` label, fixed (`50346a1d` git). LOG:453-493.

**P4d, `jets` and `data_preparation` in the jet shape** (17:17 to 19:17; `53d525fb`). All functions read the jet
shape via `jets._kind_and_order`; dual jet = weight squared then flip every jet axis; factorials `k_1!...k_m!`;
`check_sample/check_data/check_weight(kind, order, ...)`; `check_perturbation_*` deleted; `affine_jet`,
`index_to_one_hot` exported from `t3toolbox` and `t3toolbox.fitting`. One round. Suite 1,662. CI 44652602834 green
(floor 17 min 32 s). **First planned pause** (19:17). LOG:495-539.

**Pause answers and `subTest` guard** (2026-11-20, `94613e3f` git): `tests/conftest.py` wraps `subTest` and raises
on any label execnet cannot send; `tests/test_conftest_guard.py`; suite 1,665, peak 10.4 GB (1.9 GB left).
LOG:541-576.

### The engine sub-arc P5 to P11 (2026-11-20, overnight)

**P5, Engine A** (to 02:57; `9a94b887` git). New private `backend/sampling_steps.py` (`xi_step`, `mu_step`,
`nu_step`, `eta_step`, `z_step`, `r_step`, `f_step`, `r_block_sumsq_step`, `start_ones`) and
`backend/sampling_variables.py` (`sampling_variables`, `HeldVariables`; probe graph of 11 `Rule(name, step, reads,
needs, carries_K)` rows; tables `_BOND_OFFSET`, `_SHAPES`). Design sketch + review, then two build rounds. Suite
1,706 (Claude's run, 27.5 min). Floor caught a numpy 1.x float32 promotion bug. Sphinx: 53 prose type fields made
real types instead of hiding fields. A stuck `pgrep` wait loop blocked reports for two hours. LOG:578-614.

**P6, Engine B, tilde grade** (to 04:07; `3cae91e5` git). Steps for `xi_tilde`, `mu_tilde`, `nu_tilde`, full
`eta_tilde`, private short node `_eta_tilde_top`, `V_tilde`, `H_tilde`, seed `w_tilde_step`, `g_step`,
`start_zeros`; `Rule` gains `start`; `HeldVariables` 18 slots; `tests/_generic_twin.py`,
`tests/bridge/test_old_kernels_bridge.py`. One round. Suite 1,715. LOG:616-663.

**P7, Engine C, frame-form dot grade** (to 05:12; `2aee3c1d` git). `xi/mu/nu/eta_dot` steps, `Jp_step`,
`Jp_norm_sq_step`, `identity_step`; private `_frame.nu_L_dot`, `_frame.eta_D_dot`; `Jp`-seeded twins (`JtJp` the
twin of `g`); structural `K` check (`_read_K`); `HeldVariables` 25. One round. Suite 1,722; peak 10.4 GB.
LOG:665-706.

**P8, Engine D, raw dots, tilde-dot grade, `Kp`, corewise call** (to 06:33; `c0bae86b` git). Tilde-dot steps,
`V_tilde_dot`, `H_tilde_dot`; `STRINGS` at 32; one shared `K` checked across `V, H, D_dot, L_dot`; the corewise
`(B, G)` graph derived at import by a rename table; `variations` refused on a corewise call; `_DIRECTION_MASKS`;
`HeldVariables` 40; `tests/test_sampling_corewise.py`. One round. Suite 1,734. LOG:708-751.

**P9 split into P9a and P9b** (granularity only). **P9a, apply kind** (to 07:59; `81e1174a` git): `close_step`,
`_JP_PATHS` keyed `(kind, call)`, `_corewise(rows, kind)`, `_manifold(rows, kind)`, `_ZERO_NAMES`, private
`_names(kind, call)`; `tests/test_sampling_apply.py`. One round, no findings. Suite 1,755; lowest free memory 1.56 GB,
so the gate moves to `-n 2`. **P9b, entries kind** (to 09:21; `9c8bab25` git): `xi_gather_step`, `V_scatter_step`
(scatter-add, static `keep_W`), `_ENTRIES_STEPS`; `'w'` on entries means the one-hot vectors; all three kinds built.
Two rounds. Suite 1,770 at `-n 2`. LOG:753-819.

**Pause mid-P10** (11:31, a meeting) and resume (14:10). LOG:821-842.

**P10, Engine F, the stacks** (14:15; `fcb20bcd` git). Six unsummed readout literals; `sum_over_samples=False`
through `keep_W`; `_check_stacks` (exact `C` and `W` agreement); `tests/test_sampling_stacks.py`. One round. Suite
1,782. LOG:840-863.

**P11, Engine G, uniform layout and sharding over `W`** (17:13; `e34f7ca7` git). Ragged/uniform told apart by
type then element count; `_UNIFORM_MASKS`; every output masked on exit; engine packs a ragged sample (`len_J`);
`pack_vectors`/`pack_if_ragged` with `len_J=0`; `tests/test_sampling_uniform.py`. Two rounds; **finding 1, a silent
wrong answer since P9b**: the entries index's leading `d` was never checked (uniform returned `T[i,i,i]`); fixed.
Suite 1,800. **Second planned pause** ("the additive phase is closed": nothing old rerouted yet). LOG:865-920.

**Answers and plan update for the corewise surface** (evening): `PLAN_UPDATE_corewise.md` (critic 2 rounds): P12
corewise forward derivative, P13 frontend methods, P17 bridge to external optimizers through the geometry, P19 docs,
P20 check of `t3_corewise_frame`. O-48 decided `_corewise_tangent` after a signature prototype. LOG:922-958.

### Rerouting P12 to P15 (2026-11-20/21)

**P12a, ragged backend functions on the engine** (`5905b733` git, 2026-11-20 22:49). Held-`Jp` route for `JtJp`; ragged
mode-size check; the 15 ragged functions as engine calls; core-size check of `V, H, Vc, D_dot, L_dot`. Two rounds.
Suite 1,816. LOG:960-989.

**P12b** (`df7422eb` git, 2026-11-21 00:21). `t3_*_corewise_tangent`, `ut3_*_corewise_tangent`;
`sum_over_samples=True` on corewise Hessians; 18 uniform twins on the ragged signatures. One round. Suite 1,824.
LOG:991-1000.

**P13 split.** **P13a** (`986247bb` git, 01:56): merged frontend signatures on four classes; six new corewise methods
per TT class; `check_sample` in every sampling method; 98 transpose calls rewritten; `tests/test_frontend_sampling.py`.
One round. Suite 1,835. **P13b** (`d1a4335c` git, 03:30): 24 `*_derivatives*` methods removed; 162 test calls via
`tests/_derivative_data.py`; `docs/chunking.md` removed with its 13 links. One round. Suite 1,836.
`fit_hilbert_from_apply_derivatives.py` 5.8 s -> about 11 s. LOG:1002-1039.

**P14, oracle and batch** (`ea20b9b0` git, 06:41). `frame_form`, `keep=` on the engine, `LeastSquaresBatch`,
`LeastSquaresOracle` (`query`, `check_batch`, `n_measurements`, `take`), `pack_batch`, the `Oracle` protocol. Two
rounds (silent: a packed probe `y`'s padding was summed). Suite 1,852. LOG:1041-1068.

**P15, `frame(x)` returns `(frame, centers)`** (`70489fe6` git, 08:37). On the four backend geometries; corewise
returns `None` for centers. Two rounds (a mutant the implementer called equivalent made the regularizer `2d` times too
large; `TestPointNormSq` added). **Third planned pause.** LOG:1070-1093.

**At the third pause:** `keep=` dropped for a pure `computed_names`; `frame_form` kept, `frame_shape` added; four
P16 notes settled (aligned padded frame returns centers); slowdown found not architectural (`implementation/bench/`);
fresh agent pair from P16; P16 on side branch `p16-wip`. LOG:1095-1117.

**P14b** (`959eb70b` git, 13:36). `keep=` removed; public `computed_names(kind, frame, want, **arguments)` sharing
private `_closure_facts` with the engine; public `frame_shape`. One round. Suite 1,857. **The first agent pair ends.**
LOG:1119-1126.

### P16, the switch (2026-11-21)

**P16** (squash `eb4d5732` git, 23:05; 66 files, +9,895 / -4,583). Design note + review; rulings D2 to D8;
maintainer D1 (`point_data(x_cores)`, a required geometry member) and D7 (top-level `LeastSquaresOracle`,
`LeastSquaresBatch`, `local_model` replacing six factories). Built in parts on `p16-wip`:
- *part 1, geometry*: corewise frame is the point; direct additive uniform corewise retraction; `aligned_padded_frame`
  returns `(frame, centers, movements)`; `_require_frame_form`. Two rounds (silent: `base_point` accepted the old
  four-store frame, regularizer counting `G` three times).
- *part 2, backend model and optimizers*: `LocalModel`, `local_model(..., frame, centers)`, `point_objective`,
  `point_data`, optimizers on `(geom, oracle, batch, x0, regularizer)`, fresh model per draw, regularizer unscaled,
  floor `f_resolution + eps|rho|`; `Problem` and kin removed. **D9** (acceptance compared values computed by two
  routes): Claude's option (d), carry the accepted trial's `point_objective` value forward. Two rounds.
- *part 3, display*: `make_newton_display(oracle, batch, val_batch, ...)`, `format_newton_iter(..., order,
  error_table)`, multi-index error table. Two rounds (numerator and denominator from different batches).
- *part 4a/4b, frontend*: `LocalModel(geometry, backend)`, `local_model`, optimizers `(geometry, oracle, batch, x0,
  ...)`, the translation decorator, `prepare_batch`; tests converted. Two rounds for 4a, one for 4b.
Gate: 1,897 passed, 90,942 subtests; module doctests 321; 47 pages; 14 examples; slow tier 66; the translation's 19
pins equal pre-P16 numbers. CI then failed a float32 rounding-gate test (a route mix after D9); fixed in the test
(`25fdfed1` git). LOG:1128-1316, 1332-1336.

**Pause after P16** (ordered during P16): first-class data-space weights; `SAMPLING_AUDIT.md` (one agent); the
data-metric plan (`DATA_METRIC_PLAN.md`, seven critic rounds, 2026-11-21/22); notation (`P`/`Q`, `F`, `M`, `[G]`);
Q7 (Taylor coordinates everywhere). LOG:1232-1376.

### The data-metric sub-arc M0 to M5 (2026-11-22/23)

**M0, rename** (`64465d8b` git, 2026-11-22 15:50). `J -> P` (`GroupLengths.P`, `len_P`), `J_in_i -> F_in_i`,
test-local `J -> ring`, by `m0/rename.py` (1,579 edits); guard against `J` in library literals. One round. Suite
1,898, 90,945 subtests. LOG:1378-1398.

**M1** (`c16aa640` git, 17:24). `jets.data_metric`, `jets.blocks_to_weight`, batch method; frontend converters made
private (removed from `fitting`); `tests/_typing.py` (law helper). Two rounds. Suite 1,918. LOG:1400-1416.

**Maintainer: continue through M without stopping**; Claude's decisions tracked in `M_ARC_DECISIONS.md`.
LOG:1418-1423.

**M2, the data-space rule** (squash `68c10621` git, 2026-11-23 00:34; five parts on `m2-wip`). `y`, weight and
residuals have the type (shape) of `z`; engine `r_step` by position, `_weighted_sum`, seed as
`flip(data_metric(...))`, `_with_K`, `_check_data_space`; design found three silent wrong answers the plan would have
allowed. Three implementers, two reviewers. Gate: 1,954 passed, 92,096 subtests; slow tier 66; battery 24,427 of
25,476 arrays bitwise, rest within 3.6e-16. CI floor leg then failed `test_zero_padded_shared_restart` and others:
none a bug, all rounding-level run decisions; fixed by changing runs (`66bdbc1c` git). LOG:1425-1468, 1477-1481.

**M3** (`4e918692` git, 03:05). Block sums weighted; display ratio from them; unweighted figure dropped. One round.
Suite 1,960. **M4** (`2ac0013c` git, 04:25). `residual -> c` (275 scripted edits); `tests/test_transposes_typed.py`.
One round. Suite 1,965. **M5** (`fa72e22a` git, 05:57). Algebraic types in signature comments (313 edits in 99
signatures; identical code by AST); `tests/test_sampling_typed.py`. One round. Suite 1,979. **STOP** for the
maintainer. LOG:1464-1499.

### The packing sub-arc K0 to K7 (2026-11-25 to 12-05)

(Packing investigation 2026-11-23/24 and `PACKING_PLAN.md` revision 5 signed off 2026-11-25, commits `1eda7fc8`,
`b5125f76`; "P20 is K0 now". LOG:1501-1511.)

**K0, old sampling kernels deleted** (`282b46a9`, 2026-11-25 20:45). `backend/sampling_derivatives.py` (3,534
lines) and 161 names in `probing`, `apply`, `entries`, `ut3_sampling`, `utv_sampling`, `backend/fitting`,
`backend/uniform_fitting` (315 names in all); five test files whole, 98 tests; about 11,400 lines deleted. Design
3 rounds, build 2 rounds (second reviewer). Suite 1,882, slow tier 52. Three scan floors lowered. ~2.0M tokens. CI
green. LOG:1513-1564.

**K1, the two weights** (squash `6229d101`, 2026-12-01 13:04; six parts 0 to 5 on `k1-wip`). Session stopped
2026-11-26 03:00 CT at the maintainer's limit, resumed 2026-11-30 23:48. `LeastSquaresBatch(kind, order, sample, y, *,
block_weight=, full_weight=, minibatch_scale=, drawn_indices=)` with `check`, `take`, `n_measurements`, `data_metric`;
`LeastSquaresOracle()` with no fields; `pack_batch(batch, N=None)`; `flat_draw(batch, batch_size)`; `jets._metric`;
public `probe/apply/entries_data_metric`, `probe/apply_jet_to_dual_jet`, `probe/apply_dual_jet_to_jet`,
`derivative_block_weight_to_taylor`, `prepare_probe/apply_derivative_data`. Removed: `data_metric`,
`blocks_to_weight`, `derivative_weight_to_taylor_weight`, `prepare_derivative_data`, `jet_to_dual_jet`,
`dual_jet_to_jet`, `check_weight`, `pack_data`, `_pack_data_space`. 172 tests red by design between parts 2 and 4.
`run_gate.sh` pages step fixed (it stopped at the first failing page). End: 1,898 passed, 90,624 subtests; single-weight
results bitwise equal to `282b46a9`. Seven implementers, ten reviewers; ~12M tokens. CI green. LOG:1566-1705.

**K2, `backend/packing.py`** (`8771fe33`, 2026-12-01 17:15). `form_of`; `pack_vectors`, `unpack_vectors` moved
here (re-exported from `ut3_operations` until K5); `pack_index`, `unpack_index`; checkers `check_vectors`,
`check_index`, `check_{probe,apply,entries}_data`, `check_{probe,apply,entries}_full_weight`; `frame_stack_shape`
public; `TypeVar` `RaggedOrPacked`; exception rule (wrong container `TypeError`; wrong count, shape, size, dtype
`ValueError`). One build round. Suite 1,939. CI green. LOG:1707-1735.

**K3, ragged layer takes sequences only** (`13439805`, 2026-12-02 07:55; parts `c63e7886` T, `b72ca84e` A on
`k3-wip`). A per-mode object is a tuple or list of `d` arrays; **entries index is numpy's multi-index** (released
form change: one `(d,)+W` array is a `TypeError`); 18 ragged functions refuse a uniform object naming the twin; four
old `jets` checkers deleted. Suite 1,946. 15 agents. CI green (one run cancelled by a records push). LOG:1737-1779.

**K4, one form per layer; `PackedVectors`** (`614676f9`, 2026-12-03 16:13; parts `b5be7453` A, `6af185e5` T,
`8b067b2e` R). Public `PackedVectors` (`pack`, `unpack`, `array`, `mode_sizes`, `d`, `N`, `allclose`,
`corewise_equal`; jax pytree); frontend `LeastSquaresBatch` with `pack()`/`unpack()`; uniform frontend methods take
and return `PackedVectors`; `_is_packed`, `_check_sample`, `_as_index` removed; adam-on-manifold warning reworded.
Suite 1,991. 21 agents. CI green. LOG:1781-1827.

**K5, uniform backend takes packed only** (`9bf45937` git, 2026-12-04 10:35; parts `31bd509d` T, `8f420e40` S,
`b2de5de3` R). Masking by selection (`where(mask, x, 0)`) on entry and exit; `inf`/`nan` in padding reaches no
output; program size flat in `d`; public `sampling_variables.frame_padded_width`; deleted `is_packed`,
`pack_if_ragged`, `pack_sample`, the packers' re-export. Closed a released silent wrong answer (unchecked widths when
packing a ragged sample). Suite 2,034, 7 skipped, 95,204 subtests; slow tier now three files, 81 passed. About 18
hours. CI green. LOG:1829-1879.

**K6, remaining helpers kind-first and ragged only** (`e2dbba9b`, 2026-12-04 23:16; parts `25b8ef96` A,
`b066ec96` T, `816e8199` R). Five kind-switched helpers and frontend `fitting.rescale_coordinates` replaced by
eleven backend and two frontend kind-first functions (`probe_`, `apply_`, `entries_data_block_norms`, etc.);
`aligned_padded_frame` member returns four elements always and takes `timing`; three dead nested functions in
`sampling_steps.py` deleted. Nothing moves numerically. Suite 2,047. About 12 hours. CI green. LOG:1881-1932.

**K7, the guards** (`37415450`, 2026-12-05 11:22; parts `8293413d` D, `955290e5` ABC). Design changed direction at
the maintainer's word (a plugin wrapping the library in every test run rejected as out of proportion). New
`tests/test_junk_coverage.py` (registry of the public uniform sampling surface, 66 rows) and `tests/_hostile.py`;
rule in `docs/contributor/testing_strategy.md`. **Library bug found and fixed:** `LocalModel`'s same-frame guard on a
uniform point compared frames unmasked (since 2026.2.0). Structural refusals for frame stores by container and
non-array sample members. Suite 2,073, 96,165 subtests; slow tier 85. CI green. **Paused at the maintainer's word**
(11:53). LOG:1934-1992.

### Small pieces after K7 (2026-12-05)

| piece | commit | change | suite |
|---|---|---|---|
| corewise mask mini-arc | `8cea63d9` | optional `mask=` on `corewise_equal`, `corewise_dot`, `corewise_stack_dot` and four built on them; uniform `corewise_equal` reads real slots | 2,083 |
| doubled `allclose` | `ba58cc4a` | older duplicate `allclose` in `T3Frame`, `T3Variations`, `UT3Variations` deleted; test against double definitions | 2,088 |
| `local_model(frame=F)` | `99f0d17a` | keeps the caller's frame (junk survey finding 5) | 2,092 |
| padding gaps | `d8bc281f` | uniform corewise `retract`, `utv_to_ut3` select; corewise `project` returns given frame | 2,092 |
| `UNIFORM_COREWISE.randn` | `402ee628` | zero padding | 2,093 |
| `zero_padding` keyword | `6ade2284` | `zero_padding: bool = True` on `UT3Variations.randn`/`randn_like` etc.; page `docs/contributor/padding_zeroing_guidelines.md` | 2,095 |
| survey fixes | `b58752e3` | `UT3Variations.sum_stack` masks before summing; uniform `+`, `-`, `sum_stack`, `squash_tails`, TT orthogonalization return zero Tucker padding | 2,097 |

All CI green. Between the allclose piece and the next, "Paused again, waiting on the maintainer" (junk survey, process
discussion). LOG:1994-2065.

---

## 3. The design as it stands

What the log states as current after 2026-12-05 (latest wins; for the full statements see the plans and decision
logs named in §1).

**Contraction engine.** `backend/contractions.py`: `contract` unchanged; `jet_contract(subscripts, *operands, lens,
order, over_orders)` with `GroupLengths(P, W, K, C)` (`P` was `J`, earlier `T`). One jet group of any number of axes.
A string with no `P` raises at every order; an input term of `P` alone raises. "Most slots" (the carrier choice) is
counted after clipping to the box. `order` is a tuple of nonnegative ints; a plain int raises (O-36). LOG:336-344,
360-366, 543-545, 1391-1394.

**Sampling variables.** One engine `sampling_variables` over a declared graph of rows `Rule(name, step, reads, needs,
carries_K, start)`; several routes per name chosen by `needs`; one `GroupLengths` per node; private nodes have a
leading underscore and can be neither wanted nor held; `HeldVariables` slots = every public computed variable, `w`
and private nodes excepted (40 slots at P8). Three kinds, two call types. On apply and entries the four zero tilde
names (`xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot`) are unknown names whose message says they are zero
(maintainer). No public reader of names; instead `computed_names(kind, frame, want, **arguments)` (pure query; same
`_closure_facts` as the engine). `frame_form(frame) -> (layout, call)`, `frame_shape`, `frame_padded_width`,
`frame_stack_shape` are public readers. `sum_over_samples=False` returns `W`-unsummed blocks of `g`, `JtJp`, `Kp`;
`f`, `r_block_sumsq`, `Jp_norm_sq` always summed. Result dtype: every output but `w` in the result dtype; a held
variable read or wanted is cast once. On entries `'w'` means the one-hot vectors. LOG:555-575, 604-606, 625-631,
765-769, 806-808, 927-929, 1097-1124.

**Corewise.** A corewise point is `(B, G)`; its graph is derived at import from the manifold one by a rename table;
the direction argument is `core_directions`, and `variations` raises (maintainer kept it). Forward derivative named
`*_corewise_tangent` (O-48); directions are the pair of core tuples only (O-49); corewise first-class (P12, P13,
P17/P19). LOG:720-726, 924-929, 936-956.

**Structural checks** (the maintainer's "structural problems raise", O-18 read to include agreement of a group across
the operands that carry it): `_check_stacks` (exact `C`, `W`, `K` agreement), core sizes of `V, H, Vc, D_dot, L_dot`
against the stores, a ragged `ww[i]` mode axis of 1 against `N_i > 1` raises, the entries index's `d`. LOG:675-680,
846-848, 903-905, 965-968, 977-985.

**Equality of values** (maintainer, 2026-11-20): "the same value" means equal to within rounding; bitwise identity
has low weight. LOG:622-624.

**Data space** (M arc, K1). Data-space objects (`y`, weights, residuals, `c`) have the type of `z`; the jet flip is
a change of representation of the slot-wise pairing inside the engine, not a metric; the only metric choice is the
weight, which belongs to the objective. Taylor coordinates everywhere, one conversion at the boundary (Q7). The
transposes and corewise Hessians take `c`, an element of `Y` (was `residual`). The fit's metric is two named
weights that multiply, `M = gamma * block_weight**2 * full_weight**2`: `block_weight` exactly the block shape
(`(d,)+F`, `F` or `()`), `full_weight` of `z`'s shape with size 1 only on `W` and `C`; `y` exactly `z`'s shape
(only `C` may be 1). Signature comments carry algebraic types in Unicode; identifiers stay ASCII. LOG:1303-1310,
1320-1328, 1364-1366, 1412-1413, 1677-1684.

**Fitting layer.** `LeastSquaresBatch(kind, order, sample, y, *, block_weight=, full_weight=, minibatch_scale=,
drawn_indices=)` (`check`, `take`, `n_measurements` property, `data_metric`; frontend twin has `pack()`/`unpack()`);
`LeastSquaresOracle()` without fields; `pack_batch(batch, N=None)`; `flat_draw(batch, batch_size)`; the `Oracle`
protocol. Geometry: `frame(x)` returns `(frame, centers)` (corewise: `None`); `point_data(x_cores)` a required member;
`aligned_padded_frame` returns four elements and takes `timing`; `padded_start(...) -> (frame, centers, movements)`.
`local_model(..., frame=None, centers=None)` (keeps a given frame); `LocalModel(geometry, backend)` frontend; optimizers
`(geometry, oracle, batch, x0, regularizer, ...)`; minibatch: misfit scaled by `n/b`, regularizer not scaled; D9: the
accepted trial's `point_objective` value carried forward as the next reference; display `make_newton_display(oracle,
batch, val_batch, ...)` reports errors on the batch it is given; `error_table=True` (N42). Top level exports
`LeastSquaresOracle`, `LeastSquaresBatch`, `local_model`; the six factories and `Problem` gone. The 2026.5.0 call form
still runs through the translation until P17. LOG:1134-1136, 1140-1153, 1177-1191, 1209-1216, 1589-1592, 1649-1657,
1902-1903, 2013-2017.

**Jets and data helpers (after K1, K6).** `jets`: `affine_jet`, `index_to_one_hot` (out-of-grid numpy index raises;
traced jax index gives zeros), the per-kind metric and dual-jet functions listed in §2 K1; kind-first ragged-only
helpers (`probe_`/`apply_` derivative/Taylor converters, `*_data_block_norms`, `*_rescale_direction`,
`*_rescale_coordinates`; entries has no jets so no converters); one operation and one return type per function
(principle G3). LOG:423-426, 1631-1635, 1895-1903.

**Packing and the two layers (K2 to K5).** `backend/packing.py` owns pack/unpack and the shape checkers; the ragged
layer takes sequences only (tuple or list of `d` arrays); the entries index is numpy's multi-index (`d` integer arrays
of one shape `W`); the uniform backend takes packed objects only and refuses ragged ones before computing, naming the
fix; the frontend takes one form per layer, uniform via `PackedVectors`. Exception rule: wrong container `TypeError`;
wrong count, shape, size or dtype `ValueError`. No type alias for a plain union (maintainer); `RaggedOrPacked` is a
`TypeVar`. Precondition, open by design: a packed array built for other mode sizes at the same padded width.
LOG:1714-1718, 1748-1756, 1793-1799, 1841-1861.

**Padding.** The engine selects every input with its mask before the cast and every output on exit; padding of
every output is exactly zero. Rule after K7 (maintainer): what is new in a result has zero padding, what is carried
is returned untouched. Uniform `randn` constructors zero padding by default (`zero_padding=True`). Uniform
`corewise_equal` reads real slots. The masking *mechanism* is an open question. LOG:1841-1846, 1999-2000,
2023-2026, 2043-2049, 2058-2061.

**Testing guards.** `tests/conftest.py` refuses non-builtin `subTest` labels; `tests/test_junk_coverage.py` registry
(a new public uniform sampling function without a case fails); `tests/_hostile.py` helpers hostile by default; a test
fails if a class defines a method twice. Gate at `-n 2` (move to `-n 1` if free memory falls below 1.5 GB). Process
rule from M2's CI: "change the run, not the tolerance". LOG:549-554, 1467-1468, 1950-1954, 2006-2007.

---

## 4. Decisions

Most decisions are kept in full in `TARGET_DECISIONS.md`, `M_ARC_DECISIONS.md` and `K_ARC_DECISIONS.md` (other
surveys). Rows below are those the log itself records or that shape the design.

| source | decision | who | how firm | purpose / limit | in force? |
|---|---|---|---|---|---|
| LOG:43-48 | Contraction order inside a `jet_contract` step deferred to Part 2 (row 5.5), xfail test | Nick, agreeing to a recommendation | firm | Part 1 may be slower | yes |
| LOG:47-48 | Site group `S` removed; new groups only after deliberation | Nick (after Claude added `S` unasked) | firm | guard against silent scope growth | yes |
| LOG:51-53 | Third-jet readout scans under `'scan'` | orchestrator; maintainer asked, it stood | not recorded | | yes |
| LOG:81-89 | `Kp`'s route read off the array types; reference returns zeros for apply/entries tilde names; roots-of-unity interpolation | orchestrator (minor) | not recorded | house dispatch rule | yes (reference) |
| LOG:125-127 | Functions whose result depends on `kind` are "three functions in one" | Nick, his own words (2026-11-17) | tentative at the time; realized K6 | G3 | yes |
| LOG:129-136 | `check_coordinate_scales` public; lowest precision wins where two user arrays meet (row 5.6) | orchestrator / implementer | not recorded | backend offers the checkers | yes |
| LOG:150-157 | Planned pause after P4, and a plan phase for one jet group of any number of axes | Nick, his own words: "Let's have a planned pause after P4 is complete." (2026-11-17) | firm | | done |
| LOG:219-221 | Centers' residual as built; `is_consistent` uses `max(1, ||T||)`; `(x - y).norm()` accuracy "Note for consideration later, after this refactor" | Nick, his own words (2026-11-17) | firm | | yes; item 3 open |
| LOG:303-307 | Part 1 plan confirmed as a whole, "we may encounter issues ... adjusting the plan as we go"; pauses after P4d, P11, P15; small issues Claude decides; "use judgement rather than blindly following rules ... go slow and do things right" | Nick, his own words (2026-11-19) | firm | | yes (process) |
| LOG:336-341, 360-366 | "Most slots" after clipping; a string with no `J` raises at every `m`; `J` alone raises | orchestrator (minor); reviewer agreed | not recorded | validity independent of order | yes |
| LOG:410-417 | `optimize='greedy'` in the reference module's jax einsum, against the house convention | orchestrator (minor) | not recorded | floor hang | yes |
| LOG:422-426 | `index_to_one_hot` raises for an out-of-grid numpy index | orchestrator | not recorded | zeros would be plausible data | yes |
| LOG:543-548 | Claude's P4a-d decisions agreed; O-36 plain-int `order` raises; einsum order to Part 2; `subTest` guard approved; test cut held in reserve; same agents | Nick, agreeing to a recommendation (2026-11-20) | firm | | yes |
| LOG:555-575 | P5 engine design: routes by `needs`, one `GroupLengths` per node (amends plan 2.4), `w` an argument, HISTORICAL option (b) | orchestrator | not recorded | **REVISIT** (d): plan text amended by the orchestrator on design shape | yes |
| LOG:604-606 | Result-dtype rule: every output but `w` in result dtype; held cast once | orchestrator, from rows 5.6, O-11 | not recorded | | yes |
| LOG:622-624 | "The same value" = equal to within rounding; bitwise identity low weight | Nick, his own words (2026-11-20, paraphrased in log) | firm | | yes; note many later slices still prove "bitwise" (see §7) |
| LOG:625-631 | `V_tilde` always via the short node; full `eta_tilde` its own row; each row declares its start | orchestrator | not recorded | simplicity | yes |
| LOG:674-680, 927-929 | Structural `K` (P7), `W`, `C` (P10) agreement checks | orchestrator, then Nick kept them (2026-11-20) | firm | O-18 read to include agreement | yes |
| LOG:720-726, 929 | Corewise call takes `core_directions`, refuses `variations` | agents + orchestrator; Nick kept it | firm | avoid two identical families of dots | yes |
| LOG:765-769, 927-928 | Zero tilde names on apply/entries stay unknown names; no public names reader | Nick, agreeing to a recommendation | firm | | yes |
| LOG:806-808 | `'w'` on entries = one-hot vectors; `w` not a `HeldVariables` slot | orchestrator | not recorded | | yes |
| LOG:869-876 | P11 masking: shape mask on `N`, held variables masked on entry, no `layout` static, index raises on uniform as ragged | orchestrator (reviewer's) | not recorded | equivalence contract | superseded in mechanism by K5 selection |
| LOG:924-929, 936-951 | Corewise first-class; `sum_over_samples` as intended; re-gauging to backlog; possible Part 3; O-49, O-50 approved | Nick (2026-11-20) | firm | | yes |
| LOG:956 | O-48: `_corewise_tangent` | Nick, after a signature prototype | firm | | yes |
| LOG:965-968, 977-978 | Ragged mode axis of 1 against `N_i > 1` raises; core-size check of directions | orchestrator under Nick's structural rule | firm by rule | | yes |
| LOG:1011-1014 | Old positional probe-transpose calls: not keyword-only; right/wrong doctests + CHANGELOG note | Nick, own decision against the recommendation | firm | | yes (P19 note owed) |
| LOG:1043-1050, 1097 | `keep=` on the engine, built before the maintainer answered; replaced by `computed_names` | orchestrator, then overruled by Nick | firm (the replacement) | **REVISIT** (c): new public name built ahead of approval, then overruled | `computed_names` in force |
| LOG:1073-1076, 1107-1109 | P15: aligned padded frame returns frame only; reversed: returns `(frame, centers)` | orchestrator, overruled by Nick | firm (the reversal) | **REVISIT** (c) | reversal in force |
| LOG:1113-1117 | Fresh agent pair from P16; P16 on side branch, squashed | Nick (2026-11-21) | firm | | pattern kept through K |
| LOG:1133-1136 | Regularizer not scaled under minibatching; Claude had worded the note wrongly | orchestrator, under O-21; maintainer told | not recorded | unbiased estimator | yes; **REVISIT** (d) light: an objective's definition decided by the orchestrator |
| LOG:1150-1153 | `from_t3` raises below a rank; D1 `point_data`; D7 top-level exports | Nick (2026-11-21) | firm | | `from_t3` not yet built |
| LOG:1188-1196 | D9: carry the accepted trial's `point_objective` value | orchestrator (option d over the implementer's a) | not recorded | no extra forward | yes; **REVISIT** (d)+(b): optimizer acceptance semantics decided by the orchestrator; caused the float32 CI route-mix fix (LOG:1332-1336) |
| LOG:1227-1229 | Old-form optimizer tests converted in P17, not P16 | orchestrator | not recorded | | pending P17 |
| LOG:1236-1238, 1250-1251, 1270-1274 | Weights first-class: "almost all fits will involve data-space weights"; silent covector-to-vector conversion "a kind of type error"; transpose typing | Nick, his own words (2026-11-21) | firm (as principles) | led to M arc | yes |
| LOG:1262-1269, 1283-1301 | Where sampling functions live (by object and by objective dependence); corewise "Hessian" name | Nick, "a proposal, not a decision" (2026-11-21) | tentative | | **REVISIT**: still undecided in the log (audit decisions 3, 4) |
| LOG:1340-1343 | Typing ideas 1, 2, 6 into the data-metric plan; 3, 4 to Part 2 | Nick (2026-11-22) | firm | | yes |
| LOG:1354-1356 | Notation `P`/`Q`, `F`, `M` (accepting the manifold collision), `[G]` | Nick (2026-11-22) | firm | | yes |
| LOG:1364-1366 | Q7: Taylor coordinates everywhere, one conversion at the boundary | Nick (2026-11-22) | firm | | yes |
| LOG:1373-1375 | Defaults ones in natural coordinates; weighted block sums replace plain ones under the same names; `unwt` figure dropped | Nick (folded 2026-11-22) | firm | | yes |
| LOG:1412-1413 | Type comments Unicode for algebraic types, identifiers ASCII (written into `signature_style.md`) | orchestrator | not recorded | **REVISIT** (d): a house style rule set by the orchestrator | yes |
| LOG:1420-1422 | M slices without stopping; Claude tracks decisions for later discussion | Nick, his own words (2026-11-22) | firm | | done; discussed 2026-11-25 |
| LOG:1505-1509 | K process: reviewed plan and build per slice; orchestrator decides small, pauses on big, logs all in `K_ARC_DECISIONS.md` | Nick (2026-11-25) | firm | | done |
| LOG:1522, 1550 | K0: three test scan floors lowered (100->60, 100->60, 400->150) | orchestrator | not recorded | **REVISIT** (light): test floors lowered by the orchestrator | yes |
| LOG:1613-1615 | Decisions so far fine; full-weight checkers Claude's at K2; `typ.Any` counted | Nick (2026-11-30) | firm | | yes |
| LOG:1718 | No alias for the plain union; write the exact type | Nick | firm | | yes |
| LOG:1750-1751 | Entries index is numpy's multi-index (released call form changes) | unclear in the log (`PACKING_PLAN.md`) | not recorded here | | yes |
| LOG:1810-1812 | Adam on a manifold: allowed, ill-advised, unsupported | Nick | firm | | yes |
| LOG:1860-1861 | Packed array for other mode sizes at the same padded width: a stated precondition, not checked | unclear (K_ARC entries) | not recorded | | yes |
| LOG:1937-1943, 1981-1983 | K7: plugin design rejected, "automatically preventing drift ... is a small goal ... the proposed solution involves a complete restructuring" | Nick, his own words (2026-12-05) | firm | proportion | yes |
| LOG:1969-1971 | Lean guard leaves three gaps uncaught, by decision | Nick, agreeing | firm | | yes |
| LOG:1990-1992 | "Once K7 is complete, please pause."; next `from_t3` and seed-route slices | Nick, his own words (2026-12-05) | firm | | yes |
| LOG:2023-2024 | Padding rule: new parts zero, carried parts untouched | Nick ("the maintainer's rule") | firm | | yes |
| LOG:2047-2048 | Zeroing guidelines are "guidance, not rules" | unclear (entries 208-220) | not recorded | | yes |
| routine | P4 round fixes (LOG:164-171); P6 to P9 small rulings (LOG:659-661, 699-701, 745-746); P16 part 4a ten findings (LOG:1245-1249); M1 rulings (LOG:1406-1408); K arc entries 8 to 222 (rulings per slice, cited in each K block) | orchestrator | not recorded | | various |

---

## 5. Open items

The working checklist. Each item: what, source, schedule. "Done" lines at the end of each group record carried items
a later entry or the tree shows closed. "Status unknown" = carried and never reported closed; checked in the tree
where cheap (marked "tree").

### 5.1 Next, before P17 (the maintainer's order, LOG:1990-1992)

1. **`from_t3` slice.** `UniformTuckerTensorTrain.from_t3` (and the backend conversion; check `from_t3weights` too)
   raises `ValueError` for `n` or `r` below a rank, pointing to `TuckerTensorTrain.resize` or `t3svd`; fix P15's
   uniform frame-centers test (shared case) to use widths at least the ranks; CHANGELOG line. Source: LOG:1150-1151;
   `TARGET_DECISIONS.md` lines 813-821. Not built (tree: `from_t3` signature unchanged).
2. **Seed-route slice for `c`.** The 18 backend transpose / two-hole wrappers hold `c` (type `Y`) in the engine's
   `Jp` or `r` slot (type `Y*`); make it enter as the seed. Own plan phase: a seed entry carrying `K` and its public
   name, a public way to turn a forward-order `c`, doctests/examples passing a `Jp` or `z` where a `c` is due,
   whether holding `c` as `Jp` is then refused; evidence each wrapper bitwise as today. Source: LOG:1992;
   `PACKING_PLAN.md:879-887`; `K_ARC_DECISIONS.md` 144, 145.

### 5.2 P17 (examples, pages, the bridge, old forms)

3. **Root `README.md`** holds the 2026.5.0 optimizer call form (tree: line 87, `t3t.newton_cg(t3t.MANIFOLD,
   'apply', ww, b, x0, ...)`). P0, LOG:17-18.
4. **Bridge to external optimizers through the geometry:** helper `point_value_and_gradient(geom, oracle, batch,
   x_cores, regularizer=None)` (O-50, approved) returning the pair; on a shared geometry the gradient is the mean over
   each group replicated (not the sum); four suite tests incl. a tied-direction gradient check. LOG:942-951, 1043.
5. **Convert the tests that call the optimizers in the old form** (kept working by the translation). P16 part 4,
   LOG:1227-1229.
6. **Delete the translation and its pins**; note that none of the pins covers packed data. K1 LOG:1700; K4
   LOG:1818.
7. **`sum_over_probes`** in `tests/_derivative_data.py` and its callers (61 test lines, labels). K0 LOG:1553-1554.
   Open (tree: still in 7 test files).
8. **`chunk_size`** in the translation, its old-form tests, one unread test parameter. K0 LOG:1554. Open (tree:
   `t3toolbox/optimizers.py`, two test files).
9. **The test-vocabulary helpers and the stacked `y`** (P16 shares one `y` across a stacked model's elements, a
   capability narrowing against 2026.5.0's per-element residual), for P17 and the CHANGELOG. P16 LOG:1239-1242,
   1315-1316. Status unknown: M2/K1's rule (`y` of `z`'s shape, `C` may be 1) may have restored per-element `y`; the
   log does not say.
10. **Examples and pages that steer corewise users** (P17/P19 additions approved at the second pause).
    LOG:925-926, 947.

### 5.3 P18

Nothing in the log is carried to P18 by name.

### 5.4 P19 (the documentation slice: CHANGELOG, upgrade notes, pages)

*Reference and API pages*
11. `docs/api_reference.rst` lists backend modules by hand and lacks the new ones: `jets`, `data_preparation`,
    `sampling_definitions`, `sampling_variables`, `packing` (tree: none listed), and the new names. P2 LOG:97; P3
    LOG:141-142; K0 LOG:1528, 1556.
12. Cross-references to re-exported functions render as plain text; about 80 short references render unlinked;
    a frontend-only teaching example. P3 LOG:141; K4 LOG:1819.
13. Pages' prose after K0: 16 pages, listed by line in `K0_HANDOVER.md` §5; `reading_signatures.md` (and
    `naming_conventions.md`, tree) still quote `compute_mu` (deleted). `signature_style.md`'s example was replaced in
    K1 part 5 (LOG:1674). K0 LOG:1527-1528, 1555-1557.
14. Prose mentions of the removed `*_derivatives*` methods and `chunking.md` in two pages, code comments, the
    glossary. P13b LOG:1038-1039.
15. `M5` leftovers: `Pi J^T omega^2 r` texts in `backend/optimizers.py` and `fitting.py`'s module text; the data-metric
    plan's §9.1 function-type table as a page; `signature_style.md:98` at 130 characters; the glossary's `K` row and
    pages §4.12/§4.14 writing `K_{A^T omega^2 r}`. LOG:1493-1498.
16. `docs/transposes.md`'s five "residual" mentions; `residual=` -> `c=` upgrade note. M4 LOG:1484-1485.
17. Narrative pages on the weight; the `ω` sites. K1 LOG:1701.
18. `docs/fitting_and_optimization.md:125` describes the old entries index; old argument orders in
    `docs/entries_apply_probe.md` §4. K3 LOG:1770-1771.
19. Pages still describing old forms; the adam line; the `vmap` sentence. K4 LOG:1818-1819.
20. `docs/naming_conventions.md` (K6 list); deleted names and their successors for a branch user. K6 LOG:1917-1918.
21. `docs/numerical_contracts.md`'s row on `fitting.LocalModel` and two sentences of the contributor catalog. K7
    LOG:1977.
22. The project `CLAUDE.md`: release command gains `tests/test_sampling_uniform.py` (K5 LOG:1870-1871); brought in
    line with the refactor (P19 per `CLAUDE.md`).
23. Stale `uniform_least_squares_problem` docstrings in test files (tree: `tests/backend/test_optimizers.py`,
    `test_uniform_fitting.py`, `test_uniform_curvature.py`); history phrases about "the old kinds" in five test files.
    P16 LOG:1314-1315; K0 LOG:1557-1559.

*CHANGELOG and upgrade notes (for a 2026.5.0 user)*
24. `UT3Frame.is_consistent` now `rtol * max(1, ||T||)`. P4 LOG:179-181, 220.
25. Old positional probe-transpose calls silently swap residual and sample: CHANGELOG upgrade note (doctests done in
    P13a). LOG:1013-1014.
26. Released transpose call with `c` first; deleted names and changed words (`K5_partR_HANDOVER.md` list). K5
    LOG:1871-1872.
27. Upgrade note on the weight: `flat_draw` and the old call form are all that was released. K1 LOG:1701.
28. Released names that changed: `ut3_operations.pack_vectors`, `unpack_vectors`; `common.xcat`. K2 LOG:1731-1732.
29. Released behaviour that changes in K3: `x.entries(one array)` refused; a bool member refused while a bool inside
    a member list is still read by numpy as an integer; the old call form now taking a tuple or nested list;
    `jets.check_sample`, `check_data` gone. LOG:1768-1770.
30. Released behaviour that changes on the uniform frontend (K4). LOG:1818.
31. Upgrade note for authors of a custom geometry: `aligned_padded_frame` takes `timing` and returns four elements;
    a 2026.5.0 member was already broken on the branch by P16's centers. K6 LOG:1916-1917.
32. "Fixed": `LocalModel`'s same-frame guard on a uniform point (both halves: refused padding-only differences in safe
    mode; accepted other rank masks under unsafe/trace), since 2026.2.0; new refusals stated by their rules (e.g. a
    generator as a store); changed words (`K7_partD_HANDOVER.md` §5). LOG:1976-1978.
33. Uniform classes' `corewise_equal` reads the real slots only (behaviour documented in 2026.5.0 changes). LOG:1999-2000.
34. "Changed": `UT3Variations.randn` / `randn_like` return zero padding by default; "Added": `zero_padding`. LOG:2049-2050.
35. "Fixed": `UT3Variations.sum_stack` over a stack of varying ranks read the padding; "Changed": uniform tensor `+`,
    `-`, `sum_stack`, `squash_tails`, TT orthogonalization return zero Tucker padding. LOG:2062-2063.
36. `from_t3` CHANGELOG line (with item 1).
37. Row E7's second ending of the K5 refusal table (K7 or P19). K5 LOG:1868-1869. Status unknown.
38. Part 1 is slower than 2026.5.0 on small problems (`fit_hilbert_from_apply_derivatives.py` 5.8 s -> about 11 s;
    stochastic examples differ in the last digits); whether this is stated anywhere for users is not recorded.
    LOG:1034-1038, 1110-1112.

### 5.5 The old "P20" (now K0) and the check-in between P19 and P20

39. **Check of `t3_corewise_frame`**, with a check-in with the maintainer between P19 and P20 (second-pause plan
    update). P20 became K0 (LOG:1506) and K0 does not mention it; `t3_corewise_frame` and `ut3_corewise_frame` still
    exist (tree: `fv_conversions.py:30`, `ufv_conversions.py:122`); P16 stopped using `ut3_corewise_frame` in the
    retraction (LOG:1158). LOG:925-926, 948. **Status unknown; the slot it was scheduled in no longer exists.**
40. **The `_by_old_order` test adapter** (P12b, "For P20"). Still in `tests/backend/test_uniform_curvature.py:487`
    (tree). LOG:1000. Open.
41. `test_uniform_curvature`'s direction-mask control "runs on the old kernel and is deleted with it" (P12a,
    LOG:987-988). Status unknown (K0 does not list it).

### 5.6 Part 2 (performance)

42. Row 5.5: the contraction order inside a `jet_contract` step (16 of 20 product strings do the expensive contraction
    on every slot); xfail test and `PART 2 (row 5.5)` markers. With it fixed the engine is 2-3x faster than the old
    kernels at scale. LOG:43-46, 374-376, 1110-1112; `implementation/bench/`.
43. The many-operand einsum order (Part 2 item 7). LOG:545.
44. Part 2 items 4 to 6 (scan over several jet axes; zero slots of an input affine in several variables; data by total
    degree). LOG:318-320.
45. Typing ideas 3 and 4: types in `jet_contract`'s strings; types on the declared graph. LOG:1342-1343.
46. The test cut in reserve: the four-site half of `TestJetsTwoWays` (122 s -> 48 s on the floor env). In
    `dev/HANDOFF.md`. LOG:481, 546-548. Unscheduled.

### 5.7 The matcher arc (`typ.Any` audit)

47. `typ.Any` count at 2026-11-30: 305 lines outside the exempt dense reference, 63 unchanged since the base, 242 new
    or rewritten. LOG:1614-1615.
48. K1: 67 `typ.Any` on its signatures, each classed (two forms; duck-typed; older). LOG:1694. K2: eight on
    `packing`'s private readers. LOG:1725-1726.
49. K5: `Jp_norm_sq_step`'s `Jp` also runs with a number; 9 `typ.Any` left in part R's signatures
    (`k5/partR_records/any_table.txt`). LOG:1869-1870.
50. K6: five added on private readers and the helper's `geom`. LOG:1919-1920.

### 5.8 After the refactor / backlog / possible Part 3

51. Accuracy of `(x - y).norm()` across gauges; whether `_t3_difference_norm` gets a public name. P4, maintainer
    "after this refactor"; in `dev/HANDOFF.md` backlog. LOG:182, 219-221.
52. Re-gauging (recommended at the second pause; in the handoff's backlog; backlog considered after Parts 1 and 2).
    LOG:926-927.
53. Pre-existing default-radius tie in `newton_cg` (one of 36 side-by-side cases). P16 LOG:1183-1184, 1192.
54. `jax.vmap` over a ragged object fails on the floor's jax (older pytree classes cannot be rebuilt from jax's
    placeholder leaves). K4 LOG:1811-1812; `dev/HANDOFF.md`.
55. `nan` / `inf` in a core's padding wait on the masking-mechanism open question
    (`dev/OPEN_QUESTION_masking_mechanism.md`). LOG:2048-2049, 2060-2061.
56. `TestTheEngineShardsOverW` has no `skipUnless(jax)` though its `setUpClass` imports jax. K0 LOG:1557-1558. Status
    unknown (tree: class at `tests/test_contractions_sharding.py:204`).
57. `tests/backend/test_curvature.py`'s `_flat_inner` is unused. K0 LOG:1559. Open (tree: line 1025).
58. The weight compile test may also assert the eager products differ (optional). P16 LOG:1314.
59. Frontend batch's `take` passes padding through (real values equal). K7 LOG:1974-1975. Status unknown: the
    padding fixes of 2026-12-05 cover `retract`, `project`, `utv_to_ut3`, not `take`; the maintainer's rule
    ("carried is returned untouched") may make it correct as is.
60. Gate-script known limit: a SIGTERM-ignoring descendant can outlive a timed-out step. P0 LOG:22-23.

### 5.9 Questions and discussions with the maintainer

61. **Audit decisions 3 and 4**: corewise sampling as methods of a point or as tangent operations of `COREWISE`; the
    names (incl. whether the corewise "Hessian" is renamed, candidate `*_corewise_transpose_derivative`). The maintainer's
    proposal: separate by the object acted on and by dependence on the objective. LOG:1262-1269, 1283-1301,
    1326-1329, 1344-1345, 1499. **Status unknown**: the log says he "ruled the M arc's decisions" on 2026-11-25
    (LOG:1503) without saying whether 3 and 4 were among them.
62. **Process discussion after the K arc** (`K_ARC_DECISIONS.md` 194, 195; `dev/PROCESS_HANDOFF.md`) and the
    junk-rule survey (`JUNK_RULE_SURVEY.md`): "Paused again, waiting on the maintainer" (LOG:2010-2011). Later pieces
    acted on survey finding 5 and the padding rule; whether the process discussion took place is not recorded.
63. The masking mechanism (`dev/OPEN_QUESTION_masking_mechanism.md`). LOG:2048-2049.
64. Input-space weighting does not exist (audit); the maintainer: it can be done by preparing the data. LOG:1290-1291,
    1325. Unscheduled; no decision recorded.
65. The audit's parameter-side note: `T3Tangent` holds both `X` and `X'`. LOG:1325-1326. No follow-up recorded.

### 5.10 Carried between K slices, closure not reported (status unknown)

66. Eight texts naming `unpack_vectors(packed, mode_sizes)` (K1 -> K2). LOG:1697.
67. Checkers reading `value[i]` for a shape (K1 -> K3); the wording `vectors[i]` for a frontend user (K2 -> K3).
    LOG:1698, 1730.
68. `pack_batch`'s width check of a packed member (K1 -> K4); `PackedVectors.pack` reading the widths after
    `pack_vectors` has checked (K2 -> K4). LOG:1698, 1730.
69. `pack_batch`'s raw `IndexError` on a batch with no per-mode member (K4 -> K5). LOG:1815.
70. A bool beside integers in a uniform index, still read as 1 (K3 -> K4 or K5). LOG:1764-1765.
71. An index at `W = (0,)` (K2, K3 -> K7); K7's entry does not mention it. LOG:1731, 1767.
72. Objects with no edge given as a `PackedVectors`; raw-backend refusals that do not name `.unpack()` (K4 -> K5 or
    K6; K7 reworded "a few" messages naming `.unpack()`). LOG:1816-1817, 1960-1961.
73. K5 -> K7: a test with unequal padded bond widths; the dtype of the uniform one-hot `'w'`; a test that 0/1 float
    masks run (entry 153); the fixes of refusal rows E8 and E9 name the converters without the widths. LOG:1866-1869.
    K7 says messages were reworded "so that the fix they name is true (... the frame's widths)" (LOG:1960-1961),
    which may cover E8/E9.
74. K6 -> K7: a list or tuple member of the sample is accepted where the scales' are refused (entry 168). LOG:1915.
75. K0 -> K5: the hygiene control's three patch points must follow K5's masking points; the call-site floor (`> 90`,
    113 then) may be reached when the per-mode loops go. LOG:1551-1553.
76. M2 part 4 -> part 5: a doctest flag; a clear error for `f_resolution` with a held `r` and no `y`. LOG:1454-1455.
77. M4 -> M5: corewise Hessians' docstrings say "the curvature term", not "the gradient"; nine `#` columns off by one.
    LOG:1488-1489.
78. P14 -> P16: a test that `held` is not carried across MC-SGD draws (P16 builds a fresh model per draw, LOG:1179).
    LOG:1051.
79. P3: a 0-d float32 `length` does not lower the dtype (review r2 finding 19), left as is; K6 replaced the function.
    LOG:143-144.

### 5.11 Caveats a later slice must respect

80. Not closable, recorded: a sample with no jet axes has its `W` axis scaled as a jet axis by the direction
    rescalings (the function is not told `len(W)`). K6 LOG:1920-1921.
81. Precondition of the uniform backend, unchecked by design: a packed array built for other mode sizes at the same
    padded width. K5 LOG:1860-1861.
82. What K7's lean guard does not catch, by decision: a new inline test of an existing function (clean padding only);
    an edit on a path no registered case or helper-built test runs; a function in a new module until the module is
    added to the registry's list. LOG:1969-1971.
83. Memory: the gate runs at `-n 2`; move to `-n 1` if the lowest free memory falls below 1.5 GB. Nothing may run
    beside the suite. LOG:327, 791-792, 986.
84. Hold pushes while a CI run is being read (a push restarts CI). LOG:1776-1777.
85. Same-size edits restored within a second leave stale bytecode; use `python -B`, `PYTHONDONTWRITEBYTECODE=1` or a
    scratch copy. LOG:98-100.
86. Docs steps run on a copy made from the commit, since another session drafts pages in the working tree (entry 172).
    LOG:1912-1913.

### Carried items reported done (dropped from the checklist)

- P1 `HISTORICAL` table format -> decided at P5, option (b) (LOG:569-571).
- P2 cautions for P9 (pairings) and P10 (dtype) -> zero names (P9a) and the dtype rule (P10).
- P3 for P11 / P14 (ragged-only helpers; no checker for a packed batch) -> K6; K2's `packing` checkers.
- P3 frontend `rescale_coordinates` poor message (finding 18) -> K6 replaced the function with structural refusals.
- P4 for P16: `safety.effective_rtol(frame.data)` -> P16 part 4a (LOG:1246).
- P4 numpy 1.x dtype (finding 7) -> CI floor leg green from 2026-11-19.
- P4b `T` notation in doctest comments -> P4d (LOG:507).
- P4c `subTest` guard candidate -> `tests/conftest.py` (LOG:549-554).
- P5 finding A (unsummed readout strings) -> P10.
- P7/P10 stack checks, P8 `variations`, P9 zero names and names reader -> answered at the second pause.
- P12a/P13a carries -> P13b.
- P14 `keep=` / `frame_form` names -> third pause; `eps|rho|` -> P16 part 2 (LOG:1180).
- P15 "oracle without `Vc` at a padded start" -> reversed; P16 part 1.
- Bridge tests and `test_probe_derivatives.py` (for P20) -> deleted in K0 (tree: absent).
- `TestKpAtTTSlack` apply and entries cases (K0, K1 -> K5) -> tree: `TestKpAtTTSlackApply`, `TestKpAtTTSlackEntries`
  in `tests/test_sampling_uniform.py`.
- K1 -> K2 full-weight checker, `RaggedOrPacked`, union alias -> K2 (union: no alias).
- K1/K2 -> K3 exception type; old checkers deleted -> K3.
- K1 -> K5 selection in the engine; rule stated once -> K5.
- K2/K3/K4 -> K5 padded-width function (`frame_padded_width`); packers' re-export removed; `inf`/`nan` in data padding
  -> K5.
- K3 -> K4 `_as_index`, `_check_sample`, uniform entries examples, `PackedVectors` -> K4.
- K3 -> K6 dead nested copy in `sampling_steps.py` -> K6.
- K4 -> K6 `check_coordinate_scales`' exception type -> K6.
- K5 -> K7 uniform frame store refused by container -> K7.
- K6 -> K7 `None` or string sample member -> K7 refuses non-array members (LOG:1959-1960).
- K7 backlog: uniform corewise `retract`/`project`, `UT3Tangent.to_ut3` -> padding gaps (2026-12-05).
- K7 discussion: uniform `corewise_equal` on real parts -> corewise mask mini-arc.
- `randn` junk survey and option -> `zero_padding` keyword.
- M5 STOP: `frame_stack_shape` -> public in K2.

---

## 6. Story material

**Timeline and pace.** P0 to P4 in one cloud day (2026-11-16/17), each slice a few hours. After a two-day pause the
work moved to the maintainer's laptop (2026-11-19, "I'm going to continue this locally with Claude code on my
laptop"). The jets sub-arc P4a to P4d took one afternoon (11:45 to 19:17). The engine sub-arc ran overnight
2026-11-20: P5 at 02:57, P6 04:07, P7 05:12, P8 06:33, P9a 07:59, P9b 09:21, about 70 to 90 minutes a slice; P10 waited
out a meeting; P11 at 17:13. The rerouting P12 to P15 ran through the night of 2026-11-20/21. P16 took a day in six
reviewed parts. The M arc ran 2026-11-22 to 23 (M3, M4, M5 between 03:05 and 05:57). The K slices were much slower:
K0 one evening; K1 four days of wall clock around a five-day session gap; K3 overnight; K5 about 18 hours, K6 about 12.
From 1,407 tests (P0) to 2,097 (2026-12-05); 364 commits on the branch.

**Agents.** One implementer/reviewer pair from P1 to P14b (resumed across server stops). From P16, fresh pairs, and
increasingly one agent per phase: M2 used three implementers; K1 seven implementers and ten reviewers (about 12M
tokens; K0 about 2.0M); K3 15 agents ("no agent lasted more than a phase; three builders ran out of context before
building anything", LOG:1772-1774); K4 21 agents (LOG:1821-1823). K5: "three builders per part was the rule, not the
exception (an agent lasts about one phase)" (LOG:1873-1874).

**Pauses the maintainer ordered.** After P4 ("Let's have a planned pause after P4 is complete", 2026-11-17 12:58);
before implementing the jet plan ("commit it, update the handoff, and pause before implementation ... We will resume
in a couple days"); planned pauses after P4d, P11, P15 (2026-11-19); a meeting ("I need to use this laptop for a
meeting in 30 minutes from now", 2026-11-20); after P16, to make weights first-class; a STOP after M5; the session limit
at 03:00 CT on 2026-11-26; after K7 ("Once K7 is complete, please pause.", 2026-12-05); again later that day, waiting
on the junk survey and the process discussion.

**Turning points.**
- The pause after P16: "almost all fits will involve data-space weights of some kind, so weighting should be
  first-class in all these functions" and "any place where there is a silent conversion of a data space co-vector to
  vector without the option to use weights should be viewed as a kind of type error" (2026-11-21). This produced the
  audit, the data-metric plan and the whole M arc, then K1's two weights. Also: "This refactor is the easiest time to
  reorganize sampling functions. Let's get it right now instead of having to break things again if we do it later."
- "Think from first principles ... use judgement rather than blindly following rules ... go slow and do things right"
  (2026-11-19).
- K7's design reversal: "automatically preventing drift in the uniform layer padding is a small goal in the grand
  scheme of the library, but the proposed solution involves a complete restructuring of the way testing is done"
  (2026-12-05).

**Surprises.**
- The CI floor leg hung for hours: jax 0.4.30's default einsum path search is exhaustive; jax 0.10's default hid it
  (LOG:385-417). Then xdist on numpy 1.x could not send numpy-scalar `subTest` labels (three times) until a guard
  made the trap fail everywhere.
- Silent wrong answers caught by reviewers: the entries index's `d` (P11), summed padding of a packed `y` (P14), the
  old four-store frame accepted (P16), an "equivalent" mutant that made the regularizer `2d` times too large (P15),
  three in the data-metric plan (M2 design), two in the oracle's helper (K1 part 4), the same-frame guard since
  2026.2.0 (K7), the doubled `allclose` since 2026.2.0.
- A wait loop that matched its own command line ran two hours (P5); a same-size edit leaving stale bytecode (P2).

**Mistakes and lessons (the orchestrator's own).** Adding group `S` without asking (P1); the claim that standalone
transposes apply "half of the Riesz map", corrected after reading the code (LOG:1303-1310); a decision note worded
wrongly on the regularizer (LOG:1135-1136); two false claims in its typing draft (LOG:1346-1350); a ruling on reachable
code caught by the builder (K5, entries 154, 155); a K7 design "out of proportion to its goal, having let a proxy ...
stand for the goal" (LOG:1981-1983). Recurring lesson: a reviewer writing its first look before seeing the design
"paid for itself" (K6, K7).

---

## 7. Doubts

1. **The old P20 is gone, two of its items are not.** "P20 is K0 now" (LOG:1506), but the `t3_corewise_frame` check
   and the check-in between P19 and P20 (LOG:925-926, 948) have no new home in the log; the `_by_old_order` adapter
   meant for P20 survives in the tree.
2. **Slow tier size.** After K5 the slow tier has three files (81 to 85 passed); the last entry reports "the slow tier
   (both files) 52 passed" (LOG:2061), the old two-file count. Either a smaller run or a stale phrase.
3. **"Bitwise" against the maintainer's rule.** After "bitwise identity has low weight" (LOG:622-624), many later
   slices still prove bitwise equality as their main evidence (M0 to K7). Not a conflict in the log, but a candidate
   for the over-satisfied-constraint pattern the brief describes.
4. **Times and dates.** The log's own times differ from the commits by a minute in places (K0 20:45 vs 20:46, K1 13:04
   vs 13:05, P9b "to 09:20" vs 09:21); "P12a committed (2026-11-21)" but `5905b733` is dated 2026-11-20 22:49. One
   heading was corrected from an estimate (LOG:214-215).
5. **P16's commit message** says "the switch, first part"; the log names no second part.
6. **The pause of 2026-12-05** ("waiting on the maintainer", LOG:2010-2011) is followed the same day by five more
   pieces; the log does not record the answer that released them, nor whether the process discussion happened.
7. **Audit decisions 3 and 4** were "still with him" at M5 (LOG:1499); the K arc began after he "ruled the M arc's
   decisions" (LOG:1503); whether 3 and 4 were settled is not stated here.
8. **The stacked `y`** narrowing of P16 (LOG:1239-1242) is never reported closed, although the later data-space rule
   seems to restore per-element `y`.
9. The project `CLAUDE.md` "Current state" (outside this survey) still says the packing sub-arc is "planned ... not
   built" and "P17 is next"; the log shows K0 to K7 complete and `from_t3` and the seed route next.
10. Decisions in the log often say "ruled by Claude (minor)" for items that change public behaviour (e.g. the
    `index_to_one_hot` raising, the regularizer's minibatch scaling, D9). Who should own those is the maintainer's
    question; flagged in §4 where it applies.
