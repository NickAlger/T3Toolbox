# 05 · What was built in Part 1: P0 to P16, the jets, the data metric

## Purpose

This is the record of what the graded-messages refactor built in its first stretches, slice by slice: why each slice
existed, what it left in the library, how its build and reviews went, and where its full record is kept. It lets the
maintainer see at a glance what each slice was for, and lets anyone find a slice's complete history in the archive.

It replaces, as the thing one reads, about two hundred per-slice files (handovers, design notes, design reviews,
review rounds and the responses to them). Those are archived unchanged; the review cycles are summarized here by
their main points, as the maintainer asked.

The refactor exists because the released library (2026.5.0) computed its sampling operations (`probe`, `apply`,
`entries`, their derivatives and transposes) in many hand-written kernels, one per operation and per layer. Part 1
replaces them with one engine that computes every intermediate quantity from a declared graph, and rebuilds the
fitting layer on it. `01_OVERVIEW.md` tells that story whole.

## What this covers

Slices P0 to P4 (2026-11-16/17, a cloud session); the jets arc P4a to P4d (2026-11-19, after a pause and the move to
the maintainer's laptop); the engine P5 to P11 (2026-11-20); the switch-over P12 to P16 (to 2026-11-21); the
data-metric arc M0 to M5 (2026-11-22/23) with the audit and plan before it. The plan phases between them appear as
context only. Not covered: the design as it stands (`03_DESIGN_sampling.md`, `04_DESIGN_data_space_and_packing.md`),
the packing arc K0 to K7 and after (`06_BUILT_packing_and_after.md`), and what is left to do (`07_REMAINING_PART1.md`,
`08_ROADMAP.md`, `09_DECISIONS.md`). Names are written as each slice built them; where a later slice renamed or
replaced a name, the block says so, so that no block misleads today.

## Connected documents

- Before: `01_OVERVIEW.md` (why, the arcs, the timeline); keep `02_GLOSSARY.md` at hand.
- With: `03_DESIGN_sampling.md` and `04_DESIGN_data_space_and_packing.md` say what the design *is*; this document says
  how each piece got there.
- After: `06_BUILT_packing_and_after.md` continues this record from K0. Everything left open is in
  `07_REMAINING_PART1.md`, `08_ROADMAP.md` and `09_DECISIONS.md`; how the work was run is in `10_PROCESS.md`.

**Status:** written 2026-12-05; facts checked against commit `8530f679` on the branch `graded-messages`.

---

## Words used in this record

- **Slice**: one planned, reviewed unit of work, landing as one commit (a few big ones were built in parts on a local
  side branch and squashed). An **implementer** agent builds it and writes a **handover**; a **reviewer** agent
  reviews it in **rounds**, each ending `NOT YET` or `SIGN OFF`; the **orchestrator** (the Claude session running the
  work) rules between them and commits. From P5 on, a **design note** and a **design review** came before any code.
- **Gate**: `run_gate.sh` (made in P0), running in turn every check CI runs: the suite, the module doctests, the
  quickstart and documentation pages, the examples, Sphinx with warnings as errors; the slow tier when named.
  CI's **floor leg** runs the oldest supported stack (Python 3.9, numpy 1.x, jax 0.4.30), the **current leg**
  Python 3.11, numpy 2, jax 0.10. A **mutant** is a deliberate change a reviewer makes to see if the tests catch it.
- **Ragged / uniform**: the library's two layers: tuples of arrays of different shapes, or the same padded into single
  arrays with boolean masks. **Kinds**: `probe` (all modes but one contracted with input vectors), `apply` (all
  contracted, a number), `entries` (entries read). **Frame**: a point's orthogonal stores `(D, U, L, R)`; its
  **centers** are the point's cores written into the frame at each site. A **corewise** call works on a plain point
  `(B, G)`. **Stacks**: `W` samples, `K` tangent directions at one frame, `C` base points.
- **Jet**: Taylor coefficients of an output along one or more directions; `order` is the jet shape, a tuple (`()`
  means none). The jet axes' letter in contraction strings was `T` in P1, `J` from P4a, `P` since M0.
- **Engine**: `backend/sampling_variables.sampling_variables`, which computes every **sampling variable** (the
  intermediate arrays of a sweep: `xi`, `mu`, `nu`, `eta`, `z`, `g`, `Jp`, ...). **Held** variables are values handed
  back to it so they are not recomputed.

Times are local (US Central), from the commits. In **Records** lines, files are in
`dev/archive/graded_messages_2026-12-05/implementation/` unless another path is given; each slice's review rounds and
responses (`<slice>_REVIEW_r<n>.md`, `<slice>_RESPONSE_r<n>.md`) sit beside its handover. The orchestrator's running
log of every slice and its rulings is `LOG.md` in that folder.

---

## The slices at a glance

| Slice | Date | Commit | What it did | Passed |
|---|---|---|---|---|
| P0 | 2026-11-16 | `8b57bc1f` | Gate script, inventory of names to remove, measured baseline; no library change | 1,407 |
| P1 | 2026-11-17 | `3fcfbe72` | `jet_contract` and `GroupLengths`: contraction with jet axes as truncated polynomials | 1,442 |
| P2 | 2026-11-17 | `a38d1a3a` | Reference module `sampling_definitions` (37 dense definitions); `dense_apply`, `dense_entries` | 1,501 |
| P3 | 2026-11-17 | `625d3ba3` | `backend/jets.py`, `backend/data_preparation.py`: dual jets, derivative data, checkers, scalings | 1,580 |
| P4 | 2026-11-17 | `59917252` | Frame and centers consistency residuals, through the cores | 1,632 |
| P4a | 2026-11-19 | `45a92b1f` | `jet_contract` over one jet group of any number of axes | 1,647 |
| P4b | 2026-11-19 | `d26f1d4c` | Input jets (`affine_jet`, `index_to_one_hot`); dense functions on jets; CI floor hang fixed | 1,657 |
| P4c | 2026-11-19 | `5a102126` | Reference module in several jet variables | 1,660 |
| P4d | 2026-11-19 | `53d525fb` | `jets` and `data_preparation` in the jet shape; helpers exported | 1,662 |
| P5 | 2026-11-20 | `9a94b887` | Engine A: the declared graph, the plain grade, probe kind | 1,706 |
| P6 | 2026-11-20 | `3cae91e5` | Engine B: the adjoint (tilde) grade and the gradient `g` | 1,715 |
| P7 | 2026-11-20 | `2aee3c1d` | Engine C: derivatives along a frame-form direction; `Jp`, `Jp_norm_sq`, `JtJp` | 1,722 |
| P8 | 2026-11-20 | `c0bae86b` | Engine D: raw directions, second order, `Kp`, the corewise call | 1,734 |
| P9a | 2026-11-20 | `81e1174a` | Engine E: the apply kind | 1,755 |
| P9b | 2026-11-20 | `9c8bab25` | Engine E: the entries kind | 1,770 |
| P10 | 2026-11-20 | `fcb20bcd` | Engine F: the stacks `W`, `K`, `C`; per-sample blocks; the dtype rule | 1,782 |
| P11 | 2026-11-20 | `e34f7ca7` | Engine G: the uniform layout, sharding over `W` | 1,800 |
| P12a | 2026-11-20 | `5905b733` | The ragged backend sampling functions rerouted through the engine | 1,816 |
| P12b | 2026-11-21 | `df7422eb` | The uniform twins rerouted; the new corewise forward derivative | 1,824 |
| P13a | 2026-11-21 | `986247bb` | Frontend sampling methods on merged signatures; corewise methods added | 1,835 |
| P13b | 2026-11-21 | `d1a4335c` | 24 frontend derivative methods and `docs/chunking.md` removed | 1,836 |
| P14 | 2026-11-21 | `ea20b9b0` | The least-squares oracle and its batch | 1,852 |
| P15 | 2026-11-21 | `70489fe6` | The backend geometry's `frame(x)` returns the centers too | 1,854 |
| P14b | 2026-11-21 | `959eb70b` | `computed_names` replaces the engine keyword `keep=`; `frame_shape` | 1,857 |
| P16 | 2026-11-21 | `eb4d5732` | The switch, first part: models, optimizers, display, frontend on the oracle | 1,897 |
| M0 | 2026-11-22 | `64465d8b` | Rename: jet group `J` to `P`, input jet sizes to `F_in` | 1,898 |
| M1 | 2026-11-22 | `c16aa640` | The data metric added beside the old code (additive) | 1,918 |
| M2 | 2026-11-23 | `68c10621` | The data-space rule: `y`, weight, residuals have the type of `z` | 1,954 |
| M3 | 2026-11-23 | `4e918692` | Weighted block sums; the display's error ratio from them | 1,960 |
| M4 | 2026-11-23 | `2ac0013c` | The transposes typed: their argument `residual` becomes `c` | 1,965 |
| M5 | 2026-11-23 | `fa72e22a` | Algebraic types in the signature comments (comments only) | 1,979 |

"Passed" is the full suite at the slice's gate; 5 tests were skipped throughout (the slow tier), and from P1 one
expected failure stands as a marker for Part 2 (see P1). Subtests: 49,058 at P0, 90,942 at P16, 93,034 at M5. P14b
landed after P15. Test-only commits between slices: `3ccff5da`, `50346a1d` (2026-11-19, `subTest` labels the floor
leg could not send); `94613e3f` (2026-11-20, a guard against such labels; 1,665 passed); `25fdfed1` (CI fix after
P16); `66bdbc1c` (CI fix after M2).

---

## Stretch 1: P0 to P4, the foundations (2026-11-16/17, cloud session)

The refactor was designed on 2026-11-15/16 and split, on 2026-11-16, into Part 1 (what is computed) and Part 2 (how
fast). The Part 1 plan (`PART1_PLAN.md`, 21 slices P0 to P20) was written and reviewed by two Opus agents in four
rounds, revised for the maintainer's argument-order rule (N16: object, sample, what is applied, then `order`, then
the sum flag) and his answers to open points O-1 to O-35, and approved that evening (`ad8c1c79`, 21:18). The process
was his (2026-11-16, 20:51): implementer and reviewer iterate to sign-off, the orchestrator commits; major issues (a
departure from a decided row, a public name, the slice order) go to him, minor ones the orchestrator decides and
records. The work ran in a cloud workspace (2 cores, 8 GB; Python 3.13, numpy 2.5, jax 0.12, ahead of CI; a
ten-minute limit on foreground commands; a server that stopped now and then, hence check-ins every 45 minutes). Both
agents were Fable 5.2 at medium effort; the commits carry Claude Fable 5.2. There was no pull request yet, so P1 to P4
first met CI on 2026-11-19. At 12:58 on 2026-11-17 the maintainer ordered a planned pause after P4.

Records of the plan phase: `dev/archive/graded_messages_2026-12-05/PART1_PLAN.md` and
`dev/archive/graded_messages_2026-12-05/reviews/part1_plan/`.

### P0: the baseline and the gate · `8b57bc1f`, 2026-11-16 23:36

- **Purpose.** A reference before anything changed: a script running every CI check, a measured result on the
  unchanged tree, and a count of every use of the names Part 1 would remove.
- **What it left in the library.** Nothing. In `dev/`: `run_gate.sh` (steps strictly one at a time; detach and wait;
  a run identified by process id, start time and boot id; helpers `timed.py`, `versions.py`) and `inventory.py` with
  a frozen list of the 200 names to remove or change. Baseline: 1,407 passed, 5 skipped, 49,058 subtests, 241 module
  doctests, 48 pages, 14 examples, Sphinx clean; a gate about 27 minutes. `run_gate.sh` is still the gate today
  (`10_PROCESS.md` says where it is kept).
- **How it went.** Two rounds. Round 1: four should-fix (stopping a run removed any run's lock; a bare process id is
  wrong after a restart; two inventory gaps, one being the root `README.md`, which the orchestrator then put into
  P17). Round 2 signed off, leaving one documented limit: a child that ignores SIGTERM can outlive a timed-out step.
  The inventory corrected three counts in the plan. The machine restarted once under the first run (not memory).
- **Records.** `P0_HANDOVER.md`; `P0_BASELINE.md` (the only write-up of the gate script's known limits);
  `P0_INVENTORY.md`.

### P1: `jet_contract` and `GroupLengths` · `3fcfbe72`, 2026-11-17 03:24

- **Purpose.** The contraction primitive for the engine: the grouped-einsum interpreter `contract`, extended so that
  jet axes multiply as truncated polynomials, called with a literal subscript string at each site.
- **What it left in the library.** Additions to `backend/contractions.py`: `GroupLengths` (a frozen record of each
  group's axis count, passed whole to every call so that every operand's rank is pinned) and
  `jet_contract(subscripts, *operands, lens, over_orders)`, `over_orders` being `'scan'` (one `lax.scan`, so the
  compiled program does not grow with the order) or `'loop'`. Its two order groups `T` and `A` were replaced by one
  jet group in P4a (now `P`). Tests `tests/test_jet_contract.py`, `tests/_jet_contract_cases.py`; and the
  expected-failure test in `TestOrderInsideAStep` with `PART 2 (row 5.5)` comments, the one xfail of every gate since.
- **How it went.** Two rounds and a small third pass; 66 mutants; results checked by two independent methods (5,214
  cases, 5.9e-15). The orchestrator added a site group `S` without asking; it was built, held and reverted, and the
  maintainer ruled "S should go" (02:23; firm: a term is written for one site's arrays on both layouts; new groups
  come only after deliberation). The orchestrator found numpy contracting the expensive pair first in 16 of 20
  product strings; the maintainer deferred it to Part 2 and asked for a marker, hence the expected failure, which
  turns into a failure the day the order is fixed. How a readout of three full jets is scanned was routed by the
  reviewer to the maintainer; the orchestrator decided it, and no record shows he was told.
- **Records.** `P1_HANDOVER.md`.

### P2: the reference module and the dense functions · `a38d1a3a`, 2026-11-17 09:57

- **Purpose.** An independent definition of every sampling variable, so the engine could be tested against code that
  cannot share its bugs, and a user can check a modification of their own.
- **What it left in the library.** `backend/sampling_definitions.py`: 37 public functions, one per variable and named
  as it (`w`, `xi`, `mu`, `nu`, `eta`, `z`, `r`, `f`, `g`, `Jp`, `JtJp`, `Kp`, `V_tilde`, `H_tilde`, ...), each one
  dense contraction. It imports only `common` and the dense functions (a syntax-tree test pins this). Jets come from
  evaluation at complex roots of unity and a Fourier transform (exact; the first scheme lost digits with the order);
  `Kp` from finite differences on numpy and `jax.jvp` of `jax.grad` on jax, the route read off the arrays. Deliberate
  limits: slow, ragged, real, at most 16 sites, no `K` or `C` stack. Also `dense_probe` with the tensor first, and new
  `dense_apply`, `dense_entries`. Later: `order` a tuple and input jets (P4b, P4c); two weights (K1).
- **How it went.** Two rounds; 53 mutants; the reviewer recomputed all 37 variables (1.4e-14). The orchestrator
  decided that the reference returns zeros for the four tilde names that vanish on apply and entries (P9a made them
  unknown names in the engine). A trap: a mutation restored within one second leaves stale bytecode valid (247 false
  failures); run with `python -B`.
- **Records.** `P2_HANDOVER.md`.

### P3: jets, the checkers and the preparation of data · `625d3ba3`, 2026-11-17 12:51

- **Purpose.** The helpers a fit needs around the sampling operations: derivative data to Taylor coefficients; the
  dual jet (the weight squared, then the jet axis reversed, so a weighted pairing is one corner coefficient of a
  product); checkers of sample, data and weight; and data scalings (block norms, an equalizing weight, rescaled
  directions and coordinates).
- **What it left in the library.** `backend/jets.py` (11 public) and `backend/data_preparation.py` (7, including
  `check_coordinate_scales`, a public checker the orchestrator added outside the plan); re-exports in
  `t3toolbox.fitting`; `unscale_coordinates` on both tensor classes. It applied checking in two tiers: the backend
  checks nothing numerical, never imports `safety`, and offers a public checker for each thing the frontend enforces
  (tests pin this). Since then the functions taking a `kind` were split per kind (K1, K6: `probe_jet_to_dual_jet`,
  `probe_data_block_norms`, ...) and the checkers moved to `backend/packing.py` (K2, K3). Still as built:
  `equalizing_weight`, `check_coordinate_scales`, `t3_unscale_coordinates`, `ut3_unscale_coordinates`, the methods.
- **How it went.** Two rounds; 167 mutants. Round 1 had four should-fix findings (among them `check_sample` accepting
  a missing direction above order 0). A silent wrong answer (a packed probe array read as one array) led the
  maintainer to accept a `kind` argument (12:02: "A kind argument is acceptable and sometimes even desirable for
  functions whose output differs based on kind."), while calling such a function three functions in one; the later
  principle of one mathematical operation per function (2026-11-24) split them. Round 2 ended `NOT YET` on one line
  (`ut3_unscale_coordinates` dropped from `__all__`); the orchestrator fixed it; no reviewer confirmed the fix in
  writing.
- **Records.** `P3_HANDOVER.md`.

### P4: the frame checkers · `59917252`, 2026-11-17 15:14

- **Purpose.** Checkers of whether a frame and its centers are consistent, through the cores and without the dense
  tensor, for the fitting layer to use on frames a user supplies.
- **What it left in the library.** `fv_frame_consistency_residual` rebuilt, new `fv_centers_consistency_residual`, the
  uniform twins `ufv_frame_consistency_residual` and `ufv_centers_consistency_residual`; cached properties
  `T3Frame.consistency_residual` and `UT3Frame.consistency_residual`, read by `is_consistent`; `UT3Frame.is_consistent`
  now compares against `rtol * max(1, ||T||)`, as the ragged one did. Each term is brought to left-orthogonal form
  before the difference (the plan's literal route read 0.57 on a consistent frame of norm 4e14); a non-finite norm
  gives `nan`, never 0. Tests in `tests/backend/test_frame_consistency.py`.
- **How it went.** Two rounds; the reviewer ran 58 mutants and caught a silent pass: a float32 squared norm
  overflowing to infinity made an inconsistent frame read `0.0`. Found in released code and not fixed:
  `(x - y).norm()` loses accuracy across gauges (error about `eps ||T||^2`); the ragged `tt_squash_tails` promotes
  float32 numpy cores to float64; numpy's SVD hangs on a core holding `inf`. Three items went to the maintainer (the
  centers' residual as built, the new threshold, the difference norm); at 15:18: "1. Ok. 2. Ok. 3. Note for
  consideration later, after this refactor."
- **Records.** `P4_HANDOVER.md` (§4.1 the accuracy table, §5 the findings).

---

## Stretch 2: the jets arc, P4a to P4d (2026-11-19, laptop)

At the pause after P4 the maintainer decided (2026-11-17, 13:31 to 14:44) that a jet would be a polynomial in any
number of variables, truncated on a box (a maximum order per variable, which keeps the corner pairing of dual jets),
and that the public interface would be generalized at once: "I would like to generalize it from the start. ... This
release is already mega-breaking, so this is the time to do it." Entries got no jets. An Opus writer and an Opus
critic turned this into four slices in three rounds; he answered open points O-36 to O-47 at 16:21 and 16:26 (among
them "Agree. Order is a tuple only."; every slot along a jet axis is data, never padding; no default `order` on the
oracle, while the sampling methods keep `order=()`, which leaves a documented trap: input jets passed without `order`
read as one more sample axis). He then paused two days to review the whole plan.

On 2026-11-19 at 10:18 the work moved to Claude Code on his laptop (8 cores, 13 GB; Python 3.11, numpy 2.4, jax 0.10.2,
the twin of CI's current leg). He signed off the Part 1 plan as a whole ("we may encounter issues along the way which
require adjusting the plan as we go"; "Think from first principles ... use judgement rather than blindly following
rules ... go slow and do things right"), with planned pauses after P4d, P11 and P15. Draft pull request #26, opened at
10:57, gave the branch its first CI. The laptop baseline matched (1,632 passed; 23 minutes at three workers, peak
9.8 GB). From here on the agents the log names are Opus 5.5 at high effort, the same implementer and reviewer kept
until P14b; the orchestrator's commits carry Claude Opus 5.5 until 2026-11-24.

Records: `dev/archive/graded_messages_2026-12-05/reviews/jet_group_plan/` (its `ACCOUNT.md` is the jet design on one
page); the move in `ORCHESTRATION.md` and `BASELINE_laptop.md`.

### P4a: `jet_contract` over one jet group · `45a92b1f`, 2026-11-19 14:08

- **Purpose.** Rewrite `jet_contract` for one jet group of any number of axes, before anything called it.
- **What it left in the library.** `GroupLengths(J, W, K, C)` (now `(P, W, K, C)`, M0) and
  `jet_contract(subscripts, *operands, lens, order, over_orders)`, `order` the output's jet shape, required. Strings
  are validated from the string alone at every order (groups `J W K C` only; the jet group leads its term; no input
  term is the jet group alone; a string without it raises). Three call kinds: ride, product, readout (the corner
  coefficient). `'scan'` is a real scan with one jet variable only; with two or more the program grows with the order
  (marker `PART 2 (row 5.4, jets in several variables)`). The library's 41 strings merged to 29.
- **How it went.** Both agents had a read-only orientation turn and raised the same two gaps in the plan, which the
  orchestrator settled as minor ("most slots" is counted after clipping to the box; a string with no jet group
  raises at every order). Two rounds; the one should-fix finding: two code paths never compiled under jit.
  Found outside the slice: the CI floor leg hung for hours.
- **Records.** `P4a_HANDOVER.md`.

### P4b: the input jets and the dense functions · `d26f1d4c`, 2026-11-19 15:39

- **Purpose.** Make the inputs jets (the direction argument `pp` leaves every signature) and give dense ground truth
  for jets in several variables.
- **What it left in the library.** In `backend/jets.py`, `affine_jet(ww, *directions)` (builds
  `w + s_1 p_1 + ... + s_m p_m`) and `index_to_one_hot(index, shape)`; `dense_probe(T, ww, order=())`,
  `dense_apply(T, ww, order=())`, `dense_entries(T, index)`, by explicit loops, never through `jet_contract`. All
  current.
- **How it went.** Two rounds. `index_to_one_hot` turned an out-of-range index into a zero vector; the orchestrator
  ruled that a numpy index outside `[-N, N)` raises (a zero vector would turn a bad index into plausible data). The
  orchestrator diagnosed the floor hang: jax 0.4.30's default einsum path search is exhaustive, and the reference
  module called it without `optimize`; fixed with `optimize='greedy'` (an exception to the house rule that the jax
  path omits `optimize`, the orchestrator's call). CI then failed on numpy-scalar `subTest` labels the floor's test
  runner cannot send (`3ccff5da`); run 44624219934 was the branch's first fully green CI.
- **Records.** `P4b_HANDOVER.md`.

### P4c: the reference module in several variables · `5a102126`, 2026-11-19 17:17

- **Purpose.** Bring the reference module to the jet shape, so the engine could be checked at any jets.
- **What it left in the library.** The 37 functions take `order=()` and input jets, on a grid of
  `M_j = d(a_j - 1) + n_j + 1` roots of unity per jet axis (`a_j` the largest clipped input size, `n_j` the order;
  exact, and one node fewer is not); a temporary bridge test against the old kernels (deleted in K0).
- **How it went.** One round, no findings; the reviewer re-derived every variable by recurrences (2e-15). The test
  file grew from 132 s to 217 s; a cut was found and held in reserve. One more label fix after CI (`50346a1d`).
- **Records.** `P4c_HANDOVER.md`; `P4c_REVIEW_r1.md` (derives the old-to-new conversion the bridge used).

### P4d: `jets` and `data_preparation` in the jet shape · `53d525fb`, 2026-11-19 19:18

- **Purpose.** Bring P3's helpers to the jet shape and make the input-jet helpers public.
- **What it left in the library.** Every function of `jets` and `data_preparation` reads the jet shape through one
  helper; the dual jet multiplies by the weight squared, then reverses every jet axis; derivative conversions use
  `k_1! ... k_m!`; `affine_jet` and `index_to_one_hot` are exported from `t3toolbox` and `t3toolbox.fitting`. `jets`
  may import `contractions` (a departure from the plan, for one reader of the jet shape). After P4d nothing takes
  `pp` or an integer order. Most names were later split per kind (K1, K6).
- **How it went.** One round, two minor findings applied. The first gate failed six tests still calling old forms.
  CI green. The first planned pause followed; at it (`94613e3f`) the maintainer agreed to the orchestrator's P4a to
  P4d decisions, kept the agents, and approved `tests/conftest.py`, which makes any unsendable `subTest` label raise.
- **Records.** `P4d_HANDOVER.md`.

---

## Stretch 3: the engine, P5 to P11 (2026-11-20)

The engine was built additively: beside the old kernels, nothing rerouted, tested against the reference module, a
second independent implementation in the tests, and a temporary bridge to the old kernels. From P5 every slice began
with a design note and a design review, the orchestrator ruling on their differences. P5 to P9b ran overnight, 70 to
90 minutes a slice. The maintainer stated that day that "the same value" means equal to within rounding, bitwise
identity having low weight (the log's paraphrase). He paused the work mid-P10 for a meeting (11:31 to 14:10). After P9a
left 1.56 GB of 13 free at its lowest, the orchestrator moved the suite to two workers (about 30 minutes a run). The
stretch ended at the second planned pause, after P11.

### P5: Engine A, the declared graph and the plain grade · `9a94b887`, 2026-11-20 02:57

- **Purpose.** The core of the refactor: one function computing any named sampling variable from a declared graph.
- **What it left in the library.** `backend/sampling_variables.py` with `sampling_variables` and `HeldVariables`. The
  graph is data: rows `Rule(name, step, reads, needs, carries_K)`; several rows for a name are routes, and the first
  whose `needs` are present wins. One `GroupLengths` per node (amending the plan's "one per computation"; the
  orchestrator's ruling). The dtype rule: every output but the sample `w` in one result dtype, held variables read or
  wanted counted and cast once (the orchestrator's ruling). The private `backend/sampling_steps.py` (`xi_step`,
  `mu_step`, `nu_step`, `eta_step`, `z_step`, `r_step`, `f_step`, ...), one literal `jet_contract` string per term.
  Probe kind, ragged, plain grade: `w, xi, mu, nu, eta, nu_L, eta_D, z, r, f, r_block_sumsq`. Also 53 docstring type
  fields written as prose made real types: the prose had silently linked to a wrong target in the rendered docs.
- **How it went.** Design sketch and review, two build rounds, 26 mutants. The floor environment caught a numpy 1.x
  float32 promotion bug. A wait loop that matched its own command line blocked the reports for two hours.
- **Records.** `P5_DESIGN_SKETCH.md`, `P5_DESIGN_REVIEW.md` (the reasons behind the engine's rules), `P5_HANDOVER.md`.

### P6: Engine B, the tilde grade and `g` · `3cae91e5`, 2026-11-20 04:07

- **Purpose.** The adjoint sweep (the "tilde" variables), started from the weighted residual, giving the gradient `g`.
- **What it left in the library.** Tilde steps, the seed step `w_tilde_step`, `V_tilde`, `H_tilde`, `g`; each row
  declares its `start`; private nodes (leading underscore, never wanted or held), among them `_eta_tilde_top`, which
  keeps only the corner slots a readout needs, so the adjoint costs what the old kernels did. A held slot for every
  public computed variable. Test witnesses `tests/_generic_twin.py` (numpy and itertools only) and the temporary
  `tests/bridge/test_old_kernels_bridge.py` (deleted in K0).
- **How it went.** The design review replaced the implementer's routing by what is wanted with one route for `V_tilde`
  over the short node, so `g` does not depend on what else is asked. One round.
- **Records.** `P6_DESIGN_NOTE.md`, `P6_DESIGN_REVIEW.md` (the short form's cost table), `P6_HANDOVER.md`.

### P7: Engine C, derivatives along a frame-form direction · `2aee3c1d`, 2026-11-20 05:12

- **Purpose.** Derivatives along a tangent direction in the frame's form (the variations `V`, `H`), and the
  Gauss-Newton product.
- **What it left in the library.** Dot steps; `Jp`, `Jp_norm_sq` and `JtJp = Jᵀ(ω² J p)`, the last from "twins" of the
  tilde rows seeded by `Jp`, derived mechanically from the graph. The frame-form nodes are private behind public route
  rows, so P8 could add the raw form without moving a public name (O-12). A structural check that every `V[i]`,
  `H[i]` carries the same `K + C` prefix, since a size-1 axis would broadcast silently.
- **How it went.** The design review asked for the route rows and the check; the orchestrator ruled both and the
  maintainer confirmed the checks at the second pause. One round.
- **Records.** `P7_DESIGN_NOTE.md` (the derivation of the twins), `P7_DESIGN_REVIEW.md`, `P7_HANDOVER.md`.

### P8: Engine D, raw directions, second order, the corewise call · `c0bae86b`, 2026-11-20 06:33

- **Purpose.** Complete the grades: raw core directions, the second-order grade with `Kp` (the curvature product of
  the exact Hessian), and calls on a plain point `(B, G)` instead of a frame.
- **What it left in the library.** Tilde-dot steps and `Kp`; raw-direction routes (needing `core_directions`) ahead
  of the frame routes, so with both forms given the public names are the raw ones; one `K` shared by `V`, `H`,
  `D_dot`, `L_dot`. The corewise graph is derived at import from the manifold one by dropping and renaming rows
  (`_corewise`, `_COREWISE_RENAME`): each sweep runs once, and names carrying a basis are unknown there. A corewise
  call takes `core_directions` only and refuses `variations`. New `tests/test_sampling_corewise.py`.
- **How it went.** One round; `Kp` checked against the reviewer's dense second derivative (8.8e-15); 20 mutants. The
  maintainer at the second pause: "agree, keep core_directions only for corewise and refuse variations". The suite's
  memory, summed over workers, reached 13.4 GB.
- **Records.** `P8_DESIGN_NOTE.md`, `P8_DESIGN_REVIEW.md` (the tilde-dot terms; why `core_directions` only),
  `P8_HANDOVER.md`.

### P9a and P9b: Engine E, the apply and entries kinds · `81e1174a` (P9a, 07:59) and `9c8bab25` (P9b, 09:21), 2026-11-20

- **Purpose.** The other two kinds: apply (a number per sample) and entries (apply at one-hot vectors, done by
  indexing). Split in two commits for review size only.
- **What it left in the library.** P9a: rows in shared blocks plus each kind's own; `close_step`, which sums the end
  bond (a sum, because of tails); one table of twin paths, `_JP_PATHS`; graphs keyed by kind and call type (six once
  entries was added). On apply and entries the seed sits on the ones closing bond `d`, so `xi_tilde`, `mu_tilde`,
  `xi_tilde_dot`, `mu_tilde_dot` are zero there; they are left off those graphs, and asking for one raises an error
  saying so (`_ZERO_NAMES`). P9b: entries derived from apply by step substitutions, a gather (`xi_gather_step`) and a
  scatter-add (`V_scatter_step`; memory `W × n` with `n` a Tucker rank, not `W × N` with `N` the mode size); on
  entries `'w'` means the one-hot vectors
  (`w_one_hot_step`), and `w` is the one public variable that is not a held slot.
- **How it went.** P9a: one round, no findings. P9b: two rounds; the reviewer held that `'w'` means its definition.
  On the zero names the maintainer said "I'm ambivalent ... let's go with your recommendation" (tentative); on a
  public reader of a call's names, "not now; maybe later if a need arises".
- **Records.** `P9_DESIGN_NOTE.md`, `P9_DESIGN_REVIEW.md`, `P9a_HANDOVER.md`, `P9b_HANDOVER.md`.

### P10: Engine F, the stacks · `fcb20bcd`, 2026-11-20 14:15

- **Purpose.** The three stacks `W`, `K`, `C` on every variable, and per-sample (unsummed) gradient blocks.
- **What it left in the library.** `sum_over_samples=False` returns unsummed blocks of `g`, `JtJp` and `Kp`; `f`,
  `r_block_sumsq` and `Jp_norm_sq` are always summed (confirmed at the second pause as the maintainer's intent). Six
  unsummed readout strings, two bodies per readout step (a test requires every jet string at its call site).
  `_check_stacks`: exact agreement of `C` and `W` across operands, written to be removable while the question of how
  much the engine checks (O-18) was open. The dtype rule proved on four backends. `tests/test_sampling_stacks.py`.
- **How it went.** The first gate failed 26 tests (a string chosen by name); fixed with the two bodies. One round, no
  findings. The tests used a covering design against the unstacked engine instead of the plan's full product against
  the reference: an orchestrator departure from the signed plan, recorded but not put to the maintainer. At the
  second pause he kept the structural checks: "Yes, keep the checks. Strongly agree."
- **Records.** `P10_DESIGN_NOTE.md`, `P10_DESIGN_REVIEW.md`, `P10_HANDOVER.md`.

### P11: Engine G, the uniform layout and sharding over `W` · `e34f7ca7`, 2026-11-20 17:13

- **Purpose.** The uniform (padded, masked) layout in the same engine, and sharding over the samples.
- **What it left in the library.** One table of entry masks, `_UNIFORM_MASKS`; a direction is masked by the frame's
  `D` and `L` masks, never the point's (at TT slack this is correctness, not tidiness); held variables masked on entry;
  every output masked on exit, so padding is exactly zero. `pack_vectors(..., len_J=0)` (now `len_P`, in
  `backend/packing.py`). `tests/test_sampling_uniform.py` runs with garbage in every padded slot; sharding over `W`
  needs no gather. Replaced in K5: the engine no longer packs a ragged sample, and masks select (`where`) instead of
  multiplying.
- **How it went.** Two rounds. Round 1 found a silent wrong answer present since P9b: the entries index's leading
  axis was never checked against `d` (a uniform leading 1 returned `T[i, i, i]`); fixed on both layouts. Three
  overlapping mask layers kept on purpose. "The additive phase is closed."
- **Records.** `P11_DESIGN_NOTE.md`, `P11_DESIGN_REVIEW.md` (why each mask exists), `P11_HANDOVER.md` (which mask
  layers are load-bearing).

---

## Stretch 4: the switch-over, P12 to P16 (2026-11-20 to 21)

At the second planned pause (evening of 2026-11-20) the maintainer kept the structural checks, reading "structural
problems raise" to include the agreement of a group across operands, and made the corewise operations first-class: "a
feature people expect, and it should work well rather than be an afterthought". The implementer and reviewer, as
writer and critic, updated the plan in two rounds (`PLAN_UPDATE_corewise.md`): a corewise forward derivative (P12),
frontend methods for it and the corewise Hessian (P13), a bridge to external optimizers through the geometry,
`point_value_and_gradient` (P17), pages (P19), a check of `t3_corewise_frame` before P20. He chose the name
`_corewise_tangent` from a signature prototype he asked for, over the agents' `_jacobian` and `_jvp` (O-48), and ruled
that a corewise direction is a pair of core tuples, not a tensor ("Although the arrays are the same, the meaning is
different."). From P12 the old functions were rerouted through the engine; the old kernels stayed for the bridge
until K0. P12 to P15 ran through the night; the third pause came after P15. The first agent pair ran to P14b; P16 had
fresh agents, at the maintainer's word.

### P12a: the ragged backend sampling functions on the engine · `5905b733`, 2026-11-20 22:49

- **Purpose.** Route the ragged backend sampling functions through the engine.
- **What it left in the library.** The 15 ragged functions of `probing.py`, `apply.py`, `entries.py`, each one engine
  call, on signatures merged under N16 (the transposes' data argument then `residual`, `c` since M4). A second route
  to `JtJp` from a held `Jp`: holding any vector of `Jp`'s type gives `Jᵀ(weight² c)`, so a residual with a `K` stack
  gets one transpose per element without repeating the plain sweeps (the orchestrator's ruling; it widens what
  "held" means). `_check_stacks` gained the ragged mode sizes and the directions' core sizes.
- **How it went.** The design review found that the orchestrator's uncommitted tidying of the plan had deleted its
  sections 11.3 and 11.4 (names already in code); restored. Two rounds. 21 malformed inputs replayed against the
  previous head: every former error still raised, and several silent broadcasts in released code were closed (for
  example direction cores of size 1 in `tv_apply`).
- **Records.** `P12_DESIGN_NOTE.md` (each function's engine call), `P12_DESIGN_REVIEW.md` (the held-`Jp` contract),
  `P12a_HANDOVER.md`.

### P12b: the uniform twins and the corewise tangent · `df7422eb`, 2026-11-21 00:21

- **Purpose.** The same rerouting for the uniform twins, and the new corewise forward derivative.
- **What it left in the library.** `t3_{probe,apply,entries}_corewise_tangent` and `ut3_*_corewise_tangent`;
  `sum_over_samples=True` on the corewise Hessians; 18 uniform twins on the ragged signatures (P12b's ragged-in,
  ragged-out mirroring on the uniform side was removed in K5).
- **How it went.** One round. The corewise tangent was checked against a numpy dense oracle first and `jax.jvp`
  second; its doctest is Euler's identity `J x = 2d z`.
- **Records.** `P12b_HANDOVER.md`.

### P13a and P13b: the frontend methods · `986247bb` (P13a, 01:56) and `d1a4335c` (P13b, 03:30), 2026-11-21

- **Purpose.** The frontend sampling methods on the merged signatures (P13a, additive), then the removal of the
  separate derivative methods (P13b).
- **What it left in the library.** P13a: merged methods on `TuckerTensorTrain` (15), `UniformTuckerTensorTrain` (12),
  `T3Tangent` and `UT3Tangent` (6 each); new `{probe,apply,entries}_corewise_tangent` and `..._corewise_hessian` on
  both tensor classes; `sum_over_probes` renamed `sum_over_samples`; `tests/test_frontend_sampling.py`. (Its
  per-method sample checks were replaced in K3 and K4.) P13b: the 24 `*_derivatives*` methods removed (derivative
  data now come from the merged method at an `affine_jet`, converted by the per-kind `probe_taylor_to_derivatives`
  and kin); test helper `tests/_derivative_data.py`; the released page `docs/chunking.md` deleted.
- **How it went.** The design review found that with the sample first, an old positional call to the probe
  transposes runs silently with two arguments swapped. The maintainer kept the one argument rule and chose to
  document the trap (right-and-wrong doctests, a CHANGELOG note), against the reviewer's advice to make the argument
  keyword-only. One round each. An example slowed from 5.8 s to about 11 s; at the third pause this was traced to
  call overhead and the Part 2 contraction-order issue, not the architecture (scripts in `bench/`).
- **Records.** `P13_DESIGN_NOTE.md`, `P13_DESIGN_REVIEW.md`, `P13a_HANDOVER.md`, `P13b_HANDOVER.md`.

### P14 and P14b: the oracle and the batch · `ea20b9b0` (P14, 06:41) and `959eb70b` (P14b, 13:36), 2026-11-21

- **Purpose.** The fitting layer's new access to data: an oracle that describes the fit without holding arrays,
  queried with a batch of data at a frame, each query one engine call.
- **What it left in the library.** P14: `LeastSquaresBatch` (sample, `y`, weight, minibatch scale, drawn indices; a
  jax pytree); `LeastSquaresOracle(kind, order)` with `query(frame, batch, want, ...)` returning values and held
  variables, `check_batch`, `n_measurements`, `take` (a draw that sets the scale `n/b`); `pack_batch`; the `Oracle`
  protocol in `backend/optimizers.py`; the reader `frame_form(frame)`; an engine keyword `keep=`. P14b: `keep=`
  removed for `computed_names(kind, frame, sample, want, ...)`, a pure query sharing one private reading of the call
  with the engine so the two cannot diverge; the reader `frame_shape`. Since K1 the batch carries the kind, jet shape
  and two weights, with methods `check`, `take`, `n_measurements`, `data_metric`; `LeastSquaresOracle()` has no fields.
- **How it went.** P14: two rounds; round 1 found the padding of a packed probe `y` summed into two outputs (off by
  8.7e5 with garbage). `keep=` had been built before the maintainer answered; at the third pause he replaced it with
  `computed_names`, kept `frame_form` and asked for `frame_shape`. P14b: one round; the first agent pair ended here.
- **Records.** `P14_DESIGN_NOTE.md`, `P14_HANDOVER.md`, `P14b_DESIGN_NOTE.md`, `P14b_HANDOVER.md`.

### P15: the geometry's frame returns the centers · `70489fe6`, 2026-11-21 08:37

- **Purpose.** Return a frame with its centers, so a model at a frame the library built needs no extra sweeps.
- **What it left in the library.** `frame(x)` on the four backend geometries returns `(frame, centers)` (the pair on
  the manifold, two supercores on the uniform manifold, `None` on corewise).
- **How it went.** Two rounds. A mutant the implementer called equivalent made the point's norm `2d` times too large
  (each of the `2d` centers reproduces the point); a test against the dense norm was added. Lesson: an equivalent
  mutant is claimed only with a number. P15's ruling that the aligned padded frame returns a frame only was reversed
  by the maintainer at the third pause, where he also settled the notes carried to P16 and ordered fresh agents and a
  side branch for it.
- **Records.** `P15_DESIGN_NOTE.md`, `P15_HANDOVER.md`.

### P16: the switch, first part · `eb4d5732`, 2026-11-21 23:05 (squashed from the side branch `p16-wip`)

- **Purpose.** Move the fitting layer (models, optimizers, display, frontend) from the old per-kind classes onto the
  oracle and batch. (P17, "the switch, second part", moves examples and pages and deletes the translation.)
- **What it left in the library.**
  - Geometry: the corewise frame is the point, `((B, G), None)`; a direct uniform corewise retraction (no longer
    through `ut3_corewise_frame`); `aligned_padded_frame` returns frame, centers and movements (four elements since
    K6); a private check that refuses the old four-store corewise frame; `point_data(x_cores)` a required geometry
    member (D1; the maintainer agreed).
  - Backend: `LocalModel`, each method one `oracle.query`; `local_model(geom, oracle, batch, x_cores, ..., frame,
    centers)`; `point_objective`, `flat_draw`, `padded_start`; the four optimizers on `(geom, oracle, batch, x0,
    regularizer, ...)`. Under minibatching the misfit is scaled by `n/b` and the regularizer is not (the orchestrator,
    resolving a conflict between the plan's texts; the maintainer was told, not asked). Removed: `Problem`,
    `least_squares_problem`, `uniform_least_squares_problem`.
  - Display: `make_newton_display(oracle, batch, val_batch, ...)` reports errors on the batch it is given.
  - Frontend: `fitting.LocalModel(geometry, backend)`, `local_model`, `prepare_batch`, optimizers on
    `(geometry, oracle, batch, x0, ...)`; `LeastSquaresOracle`, `LeastSquaresBatch`, `local_model` at the top level
    (D7; the maintainer agreed); the six model factories, `LeastSquaresSetup` and `chunk_size` gone. A temporary
    decorator, `_translates`, keeps the 2026.5.0 optimizer call form working until P17.
- **How it went.** Design note and review (D1 to D8), then four reviewed parts, the fourth split when the
  implementer's context filled; three implementers, two reviewers. Lists of tests expected to fail between parts were
  measured from full runs (the first, predicted one was wrong). Reviews caught the old four-store frame accepted
  silently (the regularizer counted `G` three times: 54.41 instead of 33.47) and a display dividing one batch's errors
  by another's norms. D9 (carry the accepted trial's objective value forward) was the orchestrator's choice among
  four, which the reviewer called "your call rather than the maintainer's"; it later broke a float32 test on both CI
  legs, fixed in the test (`25fdfed1`). Checked against the pre-P16 library (`git archive 0acf7868`): 35 of 36 backend
  cases equal to 1e-9 (the 36th a rounding tie in the default trust-region radius), 25 old-form frontend calls equal,
  19 results pinned in `TestTheTranslation`. A stacked model took one `y` for all elements, a narrowing accepted for
  P16 and lifted by M2. Gate 1,897, slow tier 66. The part-by-part commits of `p16-wip` (never pushed) are kept
  under the local tag `archive/p16-wip`.
- **Records.** `P16_DESIGN_NOTE.md`, `P16_DESIGN_REVIEW.md`, `P16_part1_HANDOVER.md`, `P16_part2_HANDOVER.md` (D9;
  the side-by-side table), `P16_part3_HANDOVER.md`, `P16_part4_HANDOVER.md`, `P16_part4b_HANDOVER.md`,
  `P16_REVIEWER_HANDOFF.md`, `P16_CI_FIX.md`; the side-by-side scripts in `bench/` (they need the pre-P16 library).

---

## Stretch 5: the data-metric arc, M0 to M5 (2026-11-21 to 23)

While P16's last part was under review the maintainer asked why `t3_probe_corewise_hessian` takes no weights, and
called a pause after P16: "almost all fits will involve data-space weights of some kind, so weighting should be
first-class in all these functions", and "any place where there is a silent conversion of a data space co-vector to
vector without the option to use weights should be viewed as a kind of type error" (2026-11-21). Also: "This refactor
is the easiest time to reorganize sampling functions. Let's get it right now instead of having to break things again
if we do it later."

Three terms carry the arc. `Y*` is the space of measurements (`z`, the data `y`, the residual `r`, `Jp`); `Y` is its
dual, where the transposes' argument lives. The **data metric** `M = γ·diag(ω²)` maps `Y*` to `Y`, with `ω` the
residual weight and `γ` the scale of a drawn minibatch; the misfit is `½<r, M r>` and the gradient `Jᵀ(M r)`.

An agent audited the typing, weights and placement of every sampling function (`SAMPLING_AUDIT.md`, `8411095d`,
2026-11-21 23:16). Of its four decisions the maintainer took two that night (`aaee0b04`), agreeing to its
recommendations: the transposes take an element `c` of `Y` and hold no weight, a separate first-class function
applying it (this inverts the letter of his first request, through his own refinement that the dividing line is
dependence on the objective); and the weight is an elementwise diagonal. Decisions 3 (where the corewise operations
live) and 4 (their names, "Hessian" among them) he kept pending (`09_DECISIONS.md`). A writer and a reviewer wrote
`DATA_METRIC_PLAN.md` in seven rounds (to `f3d1e827`, 2026-11-22 12:55); he set the notation (jet group `P`, metric
`M`, `*` the algebraic dual), answered its twelve questions in about an hour, and folded in lightweight typing.

After M1: "Go ahead with M2 and continue through the rest of the M slices, unless a major issue arises. Please track
decisions you make and we will discuss them after the M slice arc is complete." The orchestrator logged 25 decisions
in `M_ARC_DECISIONS.md`, which he ruled on 2026-11-24. M0 and M1 had a fresh implementer and reviewer (Opus 5.5,
high), the reviewer kept for the arc; M2 used three implementers and two reviewers. Within about a week the packing
arc replaced much of what M1 and M2 made public (two weights instead of one; the metric split per kind; K1,
`6229d101`, 2026-12-01); the blocks say what survives.

Records: `dev/archive/graded_messages_2026-12-05/SAMPLING_AUDIT.md` (its §4.3 and §5 are the only full statement of
decisions 3 and 4) and `.../DATA_METRIC_PLAN.md` with its reviews beside it; `M_ARC_DECISIONS.md` in the
implementation folder.

### M0: the jet group is `P` · `64465d8b`, 2026-11-22 15:50

- **Purpose.** Free `J` to mean only the Jacobian: the jet group `J` becomes `P`, input jet sizes `J_in_i` become
  `F_in_i`.
- **What it left in the library.** `GroupLengths(P, W, K, C)`; `len_J` became `len_P`; 205 subscript strings and
  377 uses of suffixed local names renamed; a test against `J` in the library's strings; glossary and naming entries.
  All current.
- **How it went.** One scripted pass (1,579 edits in 37 files), proved by evidence a tolerance test cannot give: an
  empty inverse round trip, 23,577 outputs bitwise equal, identical hashes of 154,550 einsum calls, and a per-test
  tally (`m0/tally.py`, reused through the K arc) with two expected differences. One round.
- **Records.** `M0_DESIGN_NOTE.md`, `M0_HANDOVER.md`; scripts in `m0/`.

### M1: the data metric, added beside the old code · `c16aa640`, 2026-11-22 17:24

- **Purpose.** Add the data metric as a first-class function, switching no caller yet.
- **What it left in the library.** `jets.data_metric(r, weight, minibatch_scale)` (`γ ω² r`), `jets.blocks_to_weight`,
  `LeastSquaresBatch.data_metric(r)`; the frontend copies of the dual-jet converters removed from `t3toolbox.fitting`;
  `tests/_typing_laws.py`, `tests/test_type_laws.py`, `tests/test_data_metric.py`; the type-first comment grammar in
  `docs/contributor/signature_style.md`. Since K1 `data_metric` and `blocks_to_weight` are gone, replaced by
  `probe_data_metric`, `apply_data_metric`, `entries_data_metric` with `M = γ·block_weight²·full_weight²`; the batch
  method stays.
- **How it went.** Two rounds; round 1 caught a surviving mixed-precision mutant and an unrelated comment block deleted
  by accident from `t3toolbox/fitting.py`.
- **Records.** `M1_DESIGN_NOTE.md`, `M1_HANDOVER.md`.

### M2: the data-space rule · `68c10621`, 2026-11-23 00:34 (squashed from the side branch `m2-wip`)

- **Purpose.** The switch: `y`, the weight and residuals "have the type of `z`" (the same rank, each axis 1 or `z`'s
  size, never `K`), the weight in full form, and every caller moved.
- **What it left in the library.** Engine: `r = z - y` by position; `f` and `Jp_norm_sq` through the metric; seed
  `w_tilde = flip(data_metric(r, ω))`; a structural check `_check_data_space` (still present, now on `y` or the full
  weight). Fitting: `f_resolution = eps(√<y, M y>·√(2f) + |f|)` over `z`'s shape; `take` draws `y` and weight alike;
  packing broadcasts an edge of size 1 rather than padding it; per-element data on a stacked model (lifting P16's
  narrowing). Since K1: two weights, size 1 only on `W` and `C`; `check_weight`, `prepare_derivative_data`,
  `pack_data` and the private packer gone or split per kind.
- **How it went.** Five reviewed parts, the reference module first so its errors could not correlate with the
  engine's. The design corrected the plan: a mismatched `y` "fails in broadcasting" holds for sizes, not rank (a `y`
  without `C` lines up silently when `W = C`), hence the structural check. Bugs found in released code: `take` passed
  a weight through untouched; `pack_if_ragged` put an edge-1 value on entry 0 only; the display's ratio was off by
  `√|C|` (fixed in M3). Tests expected to fail went 194, 123, 23, 0; of 25,476 recorded arrays, 24,427 matched
  bitwise, 956 to rounding (at most 3.6e-16), the jitted and optimizer results as expected. The maintainer, on a
  value left wrong between parts: "it is acceptable for a side branch to be temporarily wrong during wip, as long as
  it is correct at the end." The floor leg then failed
  four curvature tests whose step counts the runner's BLAS kernel decides at rounding level; the runs were changed
  (`66bdbc1c`; "change the run, not the tolerance", the orchestrator's rule); one test bound moved 9 to 17 unlogged,
  disclosed on 2026-11-24. The part-by-part commits of `m2-wip` (never pushed) are kept under the local tag
  `archive/m2-wip`.
- **Records.** `M2_DESIGN_NOTE.md` (six corrections of the plan), `M2_part2_HANDOVER.md` (masks, packing),
  `M2_part3_HANDOVER.md` (why an element of `Y` converts the opposite way to data), `M2_part4_HANDOVER.md`,
  `M2_part5_HANDOVER.md`, `M2_CI_FIX.md`.

### M3: the weighted block sums and the display · `4e918692`, 2026-11-23 03:05

- **Purpose.** Make the per-block sums of squares, and the display's relative errors, consistent with the metric ("a
  plain sum of squares of a data-space element does not type without a metric", the maintainer).
- **What it left in the library.** `r_block_sumsq = <r, M r>` and `y_block_sumsq = <y, M y>` per block, carrying `γ`;
  the ratio `‖ω⊙r_b‖/‖ω⊙y_b‖`; validation cells under the validation batch's own weight; the unweighted header figure
  and `format_newton_iter`'s released `obj_unweighted` removed with no shim (the maintainer accepted). The private
  reader of `C` became the public `frame_stack_shape` in K2, at his word.
- **How it went.** One round. It fixed a released bug: with `y` shared over the stack or samples, the ratio was off
  by `√|C|` or `√|W|`.
- **Records.** `M3_DESIGN_NOTE.md`, `M3_HANDOVER.md`.

### M4: the transposes typed · `2ac0013c`, 2026-11-23 04:25

- **Purpose.** The transposes' argument is an element `c` of `Y`, not a residual; name it so.
- **What it left in the library.** `residual` renamed `c` in the 42 transposes and second-order transposes (21
  backend, 21 frontend) by script (275 edits, replayable backwards byte for byte); `Jᵀ c` in prose;
  `tests/test_transposes_typed.py` (signature guard, the two scaling laws, a drawn-batch gradient against a dense
  difference). No shim: `residual=` raises `TypeError`; positional calls are unaffected.
- **How it went.** No separate design review (the orchestrator's choice); the maintainer, 2026-11-24: acceptable
  here, judgement in future, "Comments are important. ... When in doubt, do the review." One round.
- **Records.** `M4_DESIGN_NOTE.md`, `M4_HANDOVER.md`; scripts in `m4/`.

### M5: the algebraic types in the signature comments · `fa72e22a`, 2026-11-23 05:57

- **Purpose.** Write each argument's algebraic type (`X`, `Y*`, `Y`, `P⊗V_i*`, ...) into the signature comments.
- **What it left in the library.** 313 comment edits in 99 signatures, code unchanged (checked by comparing syntax
  trees); a `Type` column in the engine's variable table, checked by `tests/test_sampling_typed.py`. Unicode for
  algebraic types, ASCII for identifiers (the orchestrator; the maintainer agreed on 2026-11-24). The `T3Tangent`
  transposes return an element of `X*` in a `T3Tangent`; the maintainer left this "as it is for now; a known pun".
- **How it went.** No separate design review; one round, three minor findings, two still undone. CI went green on the
  whole arc at `43314164` (06:27), and the work stopped for the maintainer.
- **Records.** `M5_DESIGN_NOTE.md`, `M5_HANDOVER.md`; scripts in `m5/` (`ast_equal.py` checks that a change touched
  comments only).

---

## What this stretch of work did not finish

Every slice left items behind. None is listed here; each kind now lives in one place.

- **Documentation and upgrade notes** owed for released behaviour these slices changed (the consistency threshold,
  the positional probe transposes, `residual=` to `c=`, `obj_unweighted`, the removed factories, methods and
  `docs/chunking.md`, and more): the P19 checklist in `07_REMAINING_PART1.md`.
- **The second half of the switch** (old call forms converted, the translation deleted, the root `README.md`, the
  external-optimizer bridge `point_value_and_gradient`) and the dry port: P17 and P18 in `07_REMAINING_PART1.md`.
- **Small slices decided along the way** (`from_t3` refusing widths below a rank, decided during P16; the seed route
  for `c`): `07_REMAINING_PART1.md`.
- **Items meant for the old P20**, which became K0 and left some without a slot (the `t3_corewise_frame` check-in, a
  test adapter): `07_REMAINING_PART1.md`, with the check-in question in `09_DECISIONS.md`.
- **Performance deferred to Part 2** (the contraction order inside a step and its expected-failure marker, the scan
  over several jet axes, per-site maps on the uniform layout, `Kp`'s cost never measured against the old kernel):
  `08_ROADMAP.md`.
- **Defects found in released code and not fixed** (`(x - y).norm()` across gauges, float32 promotion in
  `tt_squash_tails`, the SVD hang on `inf`, the trust-region radius tie): `08_ROADMAP.md`.
- **Questions with the maintainer and decisions to revisit** (audit decisions 3 and 4, the zero names, the
  `T3Tangent` pun, and orchestrator calls on matters that read as his, such as D9, the regularizer's minibatch
  scaling and the widened meaning of a held `Jp`): `09_DECISIONS.md`.
- **Caveats later work has to respect** (a held value is valid for one frame and one batch; the law tests cannot see
  `c` and the sample swapped; the value D9 carries is recomputed whenever `x` changes between iterations):
  `03_DESIGN_sampling.md` and `04_DESIGN_data_space_and_packing.md`.
- **What the process taught** (memory on the laptop, test-runner traps, mutants claimed equivalent, measured rather
  than predicted lists of failing tests): `10_PROCESS.md`.
