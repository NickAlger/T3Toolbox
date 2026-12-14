# Survey 18: slice K1 of the packing arc (the weights)

Surveyor: one agent, 2026-12-05. Documents: every `K1_*` file in `dev/graded_messages/implementation/` (42) and the
folder `dev/graded_messages/implementation/k1/` (174 files, 170 tracked by git; the other 4 are `__pycache__`). Paths
below are relative to `dev/graded_messages/implementation/` unless they start with `t3toolbox/`, `tests/`, `docs/`,
`examples/` or `dev/`. "Entry n" or "decision n" means `K_ARC_DECISIONS.md` entry n (outside this survey's set; cited
only where my documents point to it).

Vocabulary used throughout (defined once here):

- **Slice K1**: the second slice of the *packing arc* (K0 to K7, which settles how ragged and packed forms cross
  between the ragged and uniform layers). K1 is "the weights": it replaced the one data weight by two, made `y` exact,
  split the data metric by kind, and moved `kind` and `order` from the oracle into the batch.
- **Part**: K1 was built in six reviewed parts (0 to 5) on a local side branch `k1-wip`, then squashed into one commit.
- **`z`**: the measured quantity of a sampling kind (probe: `d` vectors, one per mode, each `F+W+C+(N_i,)`; apply: one
  array `F+W+C`; entries: one array `W+C`). "Of the type of `z`" = shaped like the residual.
- **`F`**: the jet slots, `F = tuple(n+1 for n in order)`, `order = (n_1, ..., n_m)` the jet shape; **`W`**: the sample
  stack; **`C`**: the stack of base points (the model's `stack_shape`); **`K`**: a stack of tangent directions; **the
  edge**: the last axis of a probe mode, `N_i` (ragged) or the padded `N` (packed).
- **Block**: one slot of `(d,)+F` (probe: mode `i`, jet slot `k`), one slot of `F` (apply), the single block `()`
  (entries).
- **The engine**: `backend/sampling_variables.sampling_variables`, which computes every sampling variable (`r`, `f`,
  `g`, `JtJp`, `w_tilde`, ...); **the steps**: its pieces in `backend/sampling_steps.py`.
- **The reference**: `backend/sampling_definitions.py`, an independent dense implementation used as a test oracle.
- **The oracle**: `backend/fitting.LeastSquaresOracle` (turns a batch and a point into the objective's quantities);
  **the batch**: `backend/fitting.LeastSquaresBatch`.
- **The translation**: `_old_fit` / `_translate` in `t3toolbox/optimizers.py`, which turns the 2026.5.0 ("old-form")
  optimizer call into a batch and an oracle.
- **`blocks_to_weight`**: the pre-K1 helper that placed a per-block table into the old one weight "of the type of `z`"
  with size-1 axes (for probe an edge of 1). Deleted in K1.
- **Battery**: `k1/battery.py`, run on the tree before K1 (`282b46a9`) and after a part, comparing every number
  bitwise or to a stated tolerance. **Tally**: a per-test comparison of two `pytest -v` logs, every node that appears
  or disappears accounted for. **Expected red**: the list, recorded by a run, of tests a part leaves failing on purpose.
- **Prose review**: a review round, held before a part's code is built, of the docstrings, module docstrings and error
  messages that part will write (drafted before and after in `k1/prose_edits.md`). New in K1 (§6).
- **Diff audit** (`k1/diff_audit.py`): an `ast` pairing of every old call site with its new one, for the hand
  conversions no number can catch. **Kept-text check** (`k1/kept_text_check.py`): every library statement not named
  as changed is byte for byte unchanged.
- **E3b**: the coincidence (named in the packing plan) where a per-slot table `(n+1,)` and a per-mode table `(d,)` have
  the same shape when `d = n + 1`.

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `K1_DESIGN_NOTE.md` | K1's design: parts, signatures, rules, tests, audits, decisions D1-D16, O1-O4 | 2026-11-25 (rev 2) | REFERENCE (design mostly built; §9 carry list superseded by `K1_part5_PLAN.md` §4) | FOLD |
| `K1_DESIGN_REVIEW_r1.md` | design review r1, NOT YET: two audits missing, eight minor | 2026-11-25 | RECORD | ARCHIVE |
| `K1_DESIGN_RESPONSE_r1.md` | answers r1; orchestrator rulings O1-O4, prose rule | 2026-11-25 | RECORD | ARCHIVE |
| `K1_DESIGN_REVIEW_r2.md` | design review r2, SIGN OFF; five minor findings | 2026-11-25 | RECORD | ARCHIVE |
| `K1_DESIGN_RESPONSE_r2.md` | five findings folded | 2026-11-25 | RECORD | ARCHIVE |
| `K1_part0_HANDOVER.md` | part 0 built: kind and order into the batch; gate | 2026-11-25/26 | RECORD | ARCHIVE |
| `K1_part0_REVIEW_r1.md` | part 0 review, SIGN OFF, five minor | 2026-11-25 | RECORD | ARCHIVE |
| `K1_part0_RESPONSE_r1.md` | four hunks fixed; "no re-flow" rule | 2026-11-26 | RECORD | ARCHIVE |
| `K1_part1_HANDOVER.md` | part 1 built: the dense reference on two weights | 2026-11-26 | RECORD | ARCHIVE |
| `K1_part1_REVIEW_r1.md` | part 1 review, SIGN OFF; notes for part 2 | 2026-11-26 | RECORD | ARCHIVE |
| `K1_part2_PROSE_REVIEW_r1.md` | part 2 prose review r1, NOT YET (dtype rule, Rule rows) | 2026-11-26 | RECORD | ARCHIVE |
| `K1_part2_PROSE_RESPONSE_r1.md` | six prose findings accepted | 2026-11-26 | RECORD | ARCHIVE |
| `K1_part2_PROSE_REVIEW_r2.md` | part 2 prose review r2, SIGN OFF | 2026-11-26 | RECORD | ARCHIVE |
| `K1_part2_HANDOVER.md` | part 2 built: the engine on two weights; 172 red nodes | 2026-11-30/12-01 | RECORD | ARCHIVE |
| `K1_part2_REVIEW_r1.md` | part 2 review r1 (incomplete): dense pins, red explained | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part2_RESPONSE_r1.md` | "one place" claim corrected | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part2_REVIEW_r2.md` | part 2 review r2, SIGN OFF; findings 2-4 carried | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_PROSE_NOTE.md` | part 3 prose: decisions P3-1 to P3-7, rulings | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_PROSE_REVIEW_r1.md` | part 3 prose review r1, NOT YET (relative-weight caution wrong) | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_PROSE_RESPONSE_r1.md` | seven prose findings accepted | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_PROSE_REVIEW_r2.md` | part 3 prose review r2, SIGN OFF | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_HANDOVER.md` | part 3 built: public jets surface; evidence partly by successors | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_REVIEW_r1.md` | part 3 review r1 (incomplete): aliasing bug at order () | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_RESPONSE_r1.md` | fresh floating block weight; aliases documented | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_REVIEW_r2.md` | part 3 review r2, NOT YET: three surviving mutants | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_RESPONSE_r2.md` | three test cells added; "may be" wording | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part3_REVIEW_r3.md` | part 3 review r3, SIGN OFF | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_PROSE_NOTE.md` | part 4 prose: decisions P4-1 to P4-8; builder's reading, rulings | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_PROSE_REVIEW_r1.md` | part 4 prose review r1, NOT YET (block weight unchecked on sums path) | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_PROSE_RESPONSE_r1.md` | six prose findings accepted; scan `part4_sites.py` | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_PROSE_REVIEW_r2.md` | part 4 prose review r2, NOT YET (one sentence) | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_BUILD_PLAN.md` | part 4 build plan; two should-fix findings on the prose | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_HANDOVER.md` | part 4 built: batch on two weights; branch green | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_REVIEW_r1.md` | part 4 review r1, NOT YET: false 2026.5.0 account; order-2 untested | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_RESPONSE_r1.md` | five findings fixed; two order-2 pins | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part4_REVIEW_r2.md` | part 4 review r2, SIGN OFF | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part5_PLAN.md` | part 5 plan; §4 = final list of what K1 leaves; §5 `typ.Any` classes | 2026-12-01 | LIVE (§4, §5) | FOLD |
| `K1_part5_BUILD_NOTES.md` | builder's reading of part 5; rulings 1-11 | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part5_PROSE_REVIEW_r1.md` | part 5 prose+plan review, NOT YET; carry-list additions (a)-(h) | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part5_PROSE_RESPONSE_r1.md` | ten findings accepted | 2026-12-01 | RECORD | ARCHIVE |
| `K1_part5_HANDOVER.md` | part 5 built; gate; §7 "K1 as a whole" (squash message source) | 2026-12-01 | REFERENCE (§7) | FOLD |
| `K1_part5_REVIEW_r1.md` | part 5 + whole-K1 review, NOT YET (floor runs pending) | 2026-12-01 | RECORD | ARCHIVE |
| `k1/signatures_before_k1.md` | verbatim headers of every K1-changed function at `282b46a9` | 2026-11-25 | DATA | ARCHIVE |
| `k1/signatures_after_part2.md` | the same headers after part 2 | 2026-12-01 | DATA (superseded by the code) | ARCHIVE |
| `k1/REVIEWER_PRENOTES.md` | reviewers 2 and 3: risk lists written before the design | 2026-11-25 | RECORD | ARCHIVE |
| `k1/REVIEWER4_PLAN.md`, `REVIEWER5_PLAN.md`, `REVIEWER7_PLAN.md`, `REVIEWER9_PLAN.md`, `REVIEWER10_PLAN.md` | each reviewer's plan, written before the build | 2026-11-26 to 12-01 | RECORD (`REVIEWER10_PLAN.md` §4 is a carry list, merged into part 5 plan §4) | ARCHIVE |
| `k1/prose_edits.md` | 5,016 lines: every docstring/message K1 changed, before and after | 2026-11-25 to 12-01 | RECORD (applied to code); §9.8 lists P19's false page prose | FOLD §9.8, then ARCHIVE |
| `k1/sites_before_k1.md`, `k1/sites_before_k1_full.md` | site counts and `file:line` list by `k1_sites.py` at `282b46a9` | 2026-11-25 | DATA | ARCHIVE |
| `k1/*.py` (34 scripts) | tools: battery, diff audit, tally, tally chain, site scans, `any_table.py`, kept-text check, mutations, witness plugin, math checks | 2026-11-25 to 12-01 | TOOL; **still used later**: `k1/tally.py` (41 mentions in K2-K7 notes), `k1/any_table.py` (30, imported by `k2/k2_sites.py`), `k1/kept_text_check.py` (8) | KEEP those three (or move); ARCHIVE the rest |
| `k1/*.txt`, `*.tsv` (60) | outputs: audits, batteries, tallies, mutation records, expected-red lists, reason files, floor runs, `any_table` | 2026-11-25 to 12-01 | DATA | ARCHIVE |
| `k1/*.gz` (13) | `-v` suite logs per part, slow tier, examples' logs, witness run (all tracked by git) | 2026-11-25 to 12-01 | DATA | ARCHIVE |
| `k1/reviewer_tools/` (39 files) | reviewers' dense pins, refusal tables, mutants, records `r9_record.py`, `r10_*`; example outputs of `282b46a9` | 2026-11-25 to 12-01 | TOOL / DATA | ARCHIVE |

## 2. What was done

Branch `k1-wip` from `dfb9585f` (K0 at `282b46a9` plus K1's design records); squashed onto `graded-messages`. Commit
times are from `git log` (CT).

- **Design, 2026-11-25** (commits `74ee28e6` 20:49, `dfb9585f` 21:14). Implementer 2 wrote `K1_DESIGN_NOTE.md` after
  tracing the library (re-measured the plan's site counts by script: `k1/sites_before_k1*.md`). Reviewers 2 and 3
  wrote risk lists first (`k1/REVIEWER_PRENOTES.md`). Review r1 (reviewer 3): NOT YET with no error in the design, on
  evidence: a wrong `(kind, order)` moved into a batch, and a block weight converted into a full weight, are invisible
  to every number, so the part reviews needed `ast` audits (findings 1, 2); also the nine test-local oracle subclasses
  missing from the site list, the predicted red too small (every probe derivative fit is red in parts 2-3), a
  mutation only an asymmetric block table catches (the flip). Review r2: SIGN OFF with five minor findings
  (audit blind spots; part 1 must rewrite tests handing the reference refused forms; record expected red per subtest;
  transitional texts must be true of their own part). Decisions about 21 to 30 logged.
- **Part 0, the kind and the order into the batch** (implementer 2; commit `78a34d77`, 2026-11-26 00:10). Library: 6
  modules (`backend/fitting`, `uniform_fitting`, `backend/optimizers`, `optimizer_display`, `t3toolbox/fitting`,
  `t3toolbox/optimizers`). `LeastSquaresBatch` gained static `kind`, `order`, a hand-written `__init__` (keyword-only
  after `y`), methods `check`, `take`, property `n_measurements`, pytree aux `(kind, order)`; `LeastSquaresOracle()`
  lost its fields and batch methods; `flat_draw(batch, batch_size)`; `_require_draw` refuses a non-integer or callable
  `n_measurements`; `pack_batch(batch, N=None)`; guards: frontend `newton_cg` refuses a `val_batch` of another kind or
  order, `_frontend_draw` compares each drawn batch on both layers, the display refuses too. Tests: 71 oracle and 61
  batch constructions rewritten by script (`k1/part0_rewrite.py`), 59 method calls moved (`k1/part0_methods.py`), 23
  by hand. Gate: suite **1,887 passed, 5 skipped, 1 xfailed, 90,148 subtests**; slow tier 52 / 13,076; battery bitwise
  9,156 / 9,156 arrays; audit (b) PASS (116 paired); 7/7 mutations caught; floor smoke on Python 3.9. Review r1
  (reviewer 3): SIGN OFF, five minor (a comment column, a lost blank line before a doctest, an untested
  `_require_draw` branch, an audit blind spot, a suite run that began before two library edits: the reviewer reran
  the suite). Response: four hunks, and the rule that a rewritten docstring sentence leaves the unchanged lines alone.
- **Part 1, the independent references** (implementer 3; commit `31e3d100`, 2026-11-26 01:20). Only library module:
  `backend/sampling_definitions.py` (its 37 public functions `weight=` → `block_weight=`, `full_weight=`;
  `_weight_squared` forms `b² f²` itself, no `jets` import; `y` exact). `tests/oracle_sweeps/oracle.py` gained
  `weighted_residual_two`, `weighted_two` (weights written out by `np.repeat`). Brute-force pins
  (`TestTheTwoWeights`). Suite **1,890 passed, 90,398 subtests**; audit (c) PASS; mutations all caught. Review r1
  (reviewer 4, with 1,968 dense checks of its own): SIGN OFF, notes only (the reference accepts probe modes with
  different `W` patterns; test the engine's mode agreement as a refusal).
- **Part 2's prose, 2026-11-26 01:25-01:36**: reviewer 4, r1 NOT YET (the dtype rule in `_metric`'s docstring was
  neither today's nor the absorbing rule: a float32 block weight would have turned float64 data float32; the `Rule`
  rows' layout), r2 SIGN OFF. **The session stopped at 01:36 on 2026-11-26** (entry 41: before the maintainer's 03:00
  limit, at a part boundary) and resumed 2026-11-30 23:48.
- **Part 2, the engine and its steps** (implementer 4; commit `a6167bdb`, 2026-12-01 02:59). `jets._metric` (private,
  new); the steps on two weights; engine checkers `_check_y`, `_check_full_weight`, `_check_block_weight` over
  `_data_space_arrays`, run before packing; uniform: `pack_if_ragged`, `y` and the full weight always masked, the block
  weight never; the oracle's one bridging line `full_weight=batch.weight`. Suite **645 failed (counting subtests),
  1,795 passed**: **172 red nodes by design**, each classified by cause (`k1/part2_EXPECTED_RED.txt`, 0 unexplained).
  Battery engine rows 2,312 bitwise, 548 "both weights" to rounding. 11/11 mutations. Review r1 (reviewer 5, stopped
  incomplete when its run had to end) ran a "repair" of the 172 red nodes: with the refused objects written out to the
  new shapes, 170 go green, so no assertion hidden behind a red node was wrong. Review r2 (reviewer 6): SIGN OFF;
  findings 2-4 (another "one place" claim; the engine's `block_weight` annotation; two gaps in
  `test_engine_data_space.py`) carried to part 3 by ruling 50 and done there.
- **Part 3's prose, 2026-12-01 02:10-03:28** (implementer 5; commit `367f3e3e`). Corrected the fourth implementer's
  half (two false statements, dropped sentences). Review r1 (reviewer 6): NOT YET: the relative-weight caution had
  lost its condition and was wrong as written; texts described part 4's fit on part 3's tree (fixed by one bold
  transitional sentence). r2: SIGN OFF.
- **Part 3, the public surface of `jets`** (implementer 5 built and handed over with evidence incomplete;
  implementers 6 and 7 answered reviews; commit `914ee32d`, 2026-12-01 05:57). Added the three metrics, four
  converters, `derivative_block_weight_to_taylor`, `prepare_{probe,apply}_derivative_data`; removed
  `jet_to_dual_jet`, `dual_jet_to_jet`, `_omega_squared`; `data_metric` routed through `_metric`; `check_data` exact on
  `y`. Red unchanged (172 nodes, no cause moved). Reviews: r1 (reviewer 7, incomplete) found the returned block weight
  aliased the caller's array at `order = ()` (and stayed integer); r2 (reviewer 8): NOT YET, three mutants survived
  the part's own tests (full weight's rank, scale's shape, the inverse with a full weight alone); r3: SIGN OFF
  (35/35 mutants caught).
- **Part 4, the fitting layer and the translation** (prose: implementer 6; plan and steps 1-4: implementer 7; tests and
  evidence: implementer 8; commit `ff31188e`, 2026-12-01 09:25, "the branch is green again"). Batch fields
  `block_weight`, `full_weight`; `data_metric` per kind; the oracle's sums by one helper `_y_metric_y_terms`, which
  checks (`jets._read_block_weight`, the new rule core `jets._check_against_z`), packs, masks by selection, multiplies;
  `pack_batch` packs with `pack_vectors` and refuses three cases; deleted `pack_data`, `_pack_data_space`,
  `check_weight`; the translation passes the old `omega` as the block weight and unpacks a packed old-form probe
  dataset; the six new names re-exported by `t3toolbox.fitting` (P4-1); the two page doctests rewritten. Prose reviews
  (reviewer 8): r1 NOT YET (the block weight unchecked on the oracle's sums-only path, found independently by the
  builder), r2 NOT YET (one sentence: on a ragged frame read every probe object mode by mode), settled by rulings 62
  and 70. Gate: suite **1,908 passed, 90,809 subtests**, all 172 red nodes green; battery 7,968 bitwise, 1,620 to
  rounding, every single-weight row bitwise; 14 examples print the same numbers as `282b46a9`; slow tier 52 / 13,076;
  Sphinx 0 warnings; 18/18 mutations. Review r1 (reviewer 9, with its own record of 13,246 arrays): NOT YET: the
  handover claimed 2026.5.0 refused packed old-form probe data (it ran it; the refusal was the branch's own regression
  since P16); the translation's `k!` table with no weight was untested at order ≥ 2 (a mutant survived). Two pins
  added (`Q_applyd2_noweight`, `R_probed2_noweight`; 21 pins now). r2: SIGN OFF.
- **Part 5, names, deletions, K1's gate** (plan: implementer 9; build: implementer 10; commit `96e64bb2`, 2026-12-01
  13:04). Deleted `data_metric`, `blocks_to_weight`, `derivative_weight_to_taylor_weight`, `prepare_derivative_data`
  and helpers; 22 docstring lines in five modules; 16 `typ.Any`s tightened (83 → 67); `signature_style.md`'s exemplar
  is now `probing.t3_probe_corewise_transpose`. Tests re-based before the deletion and witnessed against the old
  functions (`k1/part5_witness.py`: 592 bitwise, 43 rounding, 5 documented dtype changes, 0 differs). Gate: suite
  **1,898 passed, 5 skipped, 1 xfailed, 90,624 subtests**; module doctests 323; 47 pages one by one; 14 examples;
  Sphinx 0 warnings; slow tier 52 / 13,076; battery `ff31188e` vs part 5 every key bitwise; 9/9 mutations. Prose
  review (reviewer 10): NOT YET, ten findings (a property lost with a deleted test; the carry list incomplete; a
  library sentence naming "a later slice"). Build review r1 (reviewer 10): no open finding in code or tests, verdict
  waiting on the floor runs; the orchestrator ran them (entry 81: all 34 K1-changed test files pass on Python 3.9 /
  numpy 1.22 / jax 0.4.30, `k1/part5_floor_tttt.txt`) and corrected two handover sentences (entry 82).
- **Squash and CI**: `6229d101` "K1: the two weights" (2026-12-01 13:05; 16 library files +2,329 / −1,671, 36 test
  files +2,859 / −1,596); CI green on both legs (`e195fcfb`, 13:30), K2 started. Whole-K1 counts: K0's 1,888 test
  nodes → 1,904 (1,845 kept, 18 renamed, 25 deleted with their subject, 42 added); subtests 90,361 → 90,624
  (`k1/tally_k0_to_k1_chain.txt`). Every single-weight number of `282b46a9` reproduced bitwise, optimizer paths
  included, by three independent records; with both weights `b² f²` against `(b f)²` (≤ 8.8e-16 on outputs, ≤ 1.9e-14
  on optimizer losses); on the uniform layout the oracle's `y_block_sumsq` and `f_resolution` change summation order.

Public surface before and after (`K1_part5_HANDOVER.md` §7; `k1/surface_282b46a9_vs_k1.txt`):

| before (`282b46a9`) | after K1 |
|---|---|
| `LeastSquaresBatch(sample, y, weight, minibatch_scale, drawn_indices)` | `LeastSquaresBatch(kind, order, sample, y=None, *, block_weight=None, full_weight=None, minibatch_scale=None, drawn_indices=None)` with `check`, `take`, `n_measurements`, `data_metric` |
| `LeastSquaresOracle(kind, order)` with `check_batch`, `take`, `n_measurements` | `LeastSquaresOracle()`, no fields |
| `jets.data_metric(r, weight, minibatch_scale)` | `probe_data_metric(order, r, block_weight, full_weight, minibatch_scale)`, `apply_data_metric(...)`, `entries_data_metric(r, ...)` |
| `blocks_to_weight`, `derivative_weight_to_taylor_weight`, `prepare_derivative_data` | `derivative_block_weight_to_taylor`, `prepare_probe_derivative_data`, `prepare_apply_derivative_data` |
| `jet_to_dual_jet`, `dual_jet_to_jet` | `probe_/apply_jet_to_dual_jet`, `probe_/apply_dual_jet_to_jet` (backend only) |
| `check_weight`, `uniform_fitting.pack_data`, `ut3_operations._pack_data_space` | removed |
| `pack_batch(kind, order, batch, N)` | `pack_batch(batch, N=None)` |
| `flat_draw(oracle, batch, batch_size)` (2026.5.0: `flat_draw(problem, batch)`) | `flat_draw(batch, batch_size)` |
| engine `weight=` | `block_weight=`, `full_weight=` |

Of all this only `flat_draw` and the old call form were in a release (2026.5.0 had no `jets`, batch or oracle;
`K1_part5_PROSE_RESPONSE_r1.md` item 4).

## 3. The design as it stands

The latest statements: `K1_part5_HANDOVER.md` §7, the squash message of `6229d101`, `K1_DESIGN_NOTE.md` §4 as amended
by the part notes. Later slices (K2 to K7) may have changed some of this; I note what my documents say was handed on.

**The data metric.** A least-squares fit's metric on the data space is diagonal:
`M r = γ · block_weight² · full_weight² · r`, entry by entry, `γ` the minibatch scale (`n / batch_size` on a drawn
batch, else 1). It replaced the one weight `ω` "of the type of `z`, each axis 1 or `z`'s size", in which a size-1 axis
carried meaning by broadcasting; the handover's reason: that was "the one place the library let broadcasting carry
meaning, and it met every seam differently" (`K1_part5_HANDOVER.md` §7). Where library texts still write `ω`, it reads
`ω = block_weight · full_weight` (stated once, in the backend `LocalModel` docstring, `backend/optimizers.py:307`;
P4-6). The objective's resolution is written in the metric's norm, `eps (|y|_M |r|_M + |f|)`.

**`block_weight`** (one number per block):
- shape exactly `(d,)+F` (probe), `F` (apply), `()` (entries); a Python number is accepted for entries; never a tuple
  or a list (`TypeError`), the same array on both layouts (D6);
- applied **left-aligned**: on the leading axes of what it weighs (row `i`, shape `F`, reshaped to
  `F + (1,)*(r[i].ndim - m)`; the packed table `(d,)+F` to `(d,)+F+(1,)*...`), so a stack `K` behind `W` needs no
  placement for it;
- checked exactly against the kind's block shape, which removes the E3b coincidence (a per-slot table `(n+1,)` is
  refused for probe at `d = n + 1`, legal for apply);
- never masked (it has no edge); constant over the samples (`take` passes it through); has no `C` axes (stacked
  harness helpers leave it alone).

**`full_weight`** (one number per measured number):
- `z`'s shape: probe a tuple or list of `d` arrays `F+W+C+(N_i,)` (ragged) or one packed `(d,)+F+W+C+(N,)`; apply
  `F+W+C`; entries `W+C`;
- a size of 1 is legal **only on the stack axes `W` and `C`** (each 1 or full); the mode, the jet slots `F` and the
  edge are exact; never `K` (the engine places `K` with `_with_K`);
- probe: the `d` arrays share one pattern of size-1 `W` and `C` axes (they may differ only in the edge); the refusal
  names `np.broadcast_to` as the fix;
- always masked on the uniform layout (by a product in the engine until K5; by selection in the oracle's own sums).
- In the public metrics, where nothing says which middle axis is `W`, `K` or `C`, each middle axis may be 1 or `r`'s
  size (this admits `_with_K`'s size-1 `K`); only the batch knows `y` is exact on `W` and that a batch has no `K`.
- A full weight is never converted to Taylor coordinates: one chosen for the derivative residuals is passed as it is.

**"`y` exact."** The data `y` has exactly `z`'s shape; only its `C` axes may be 1 (data shared over the stack of base
points). A `y` with `W` of 1 is refused ("a `y` the same for every sample is not a dataset"); probe's `d` arrays share
one `C` pattern. Consequence for the oracle's sums: `y * M y` is broadcast to `z`'s shape before reducing; reduced
without the broadcast the block sums are `|C|` times too small (design note §3 check 4).

**The single structural rule** ("a size of 1 only on a stack axis") is enforced in five places that agree on 1,308
cases (`r10_rule_table.py`): the engine's checkers, `jets._check_against_z` (serving `check_data`, the batch's `check`
and the oracle's sums), the metrics' readers (looser on the middle axes, by design), `pack_batch`, and the dense
reference (its own reading by design; no `C`, no `K`; reads a probe full weight mode by mode). Its statement is
duplicated in three pairs (§5 item 4).

**The `k!` of derivative data goes into the block weight only, once.** A derivative residual is `k! r_t` slot by slot,
so the Taylor weights are `(k! b, f)`. With no weight the Taylor block weight is the `k!` table itself (`(d,)+F` for
probe, `F` for apply; ones at `order = ()`), never `None`, so the caller passes it straight to the batch (D12). The
documented caution: a relative full weight computed on the Taylor data, `1/|y_taylor|`, passed beside the `k!` table,
weighs slot `k` by `k_1!...k_m!` more than the relative misfit; computed on the derivative data it gives the
derivatives' relative misfit exactly.

**The public metrics** (`backend/jets.py`, re-exported by `t3toolbox.fitting`), every argument required (`None`
written out):
- `probe_data_metric(order, r, block_weight, full_weight, minibatch_scale)`: `r` a tuple/list of `d` arrays or one
  packed array; the full weight in `r`'s form (a mix is a `TypeError`); the packed full weight's mode axis exact.
- `apply_data_metric(order, r, block_weight, full_weight, minibatch_scale)`; `entries_data_metric(r, block_weight,
  full_weight, minibatch_scale)` (= `apply_data_metric((), ...)` with its own name in messages).
- Each checks `r`'s own `F` whatever the weights (else the left-aligned block weight would broadcast a size-1 slot of
  `r`, D10), the full weight's rank (a weight never grows `r`), the scale is 0-d. Padding values of a packed `r` come
  back multiplied: masking is the caller's (precondition "zero padding in"). With nothing to apply the result may be
  the input itself or a view: copy before writing (the orchestrator's ruling; the "may be" wording, part 3 r2).
- A container of the wrong kind is a `TypeError`, a wrong shape a `ValueError` (P3-3).

**The dtype rule** (`jets._metric`, the one place in the library's code where weights are squared and multiplied;
the dense reference squares by its own code on purpose): the result dtype is the lowest floating precision of `r` and
every weight given (the default float when none is floating; capped at jax's float on jax); `r` and each weight cast
to it, each square formed in it, `(b*b)*(f*f)` only when both are given, then `* r`, then `γ` last. This keeps every
single-weight result bitwise the pre-K1 one.

**The dual-jet converters** (backend only, not re-exported): `probe_jet_to_dual_jet`, `apply_jet_to_dual_jet` (the
dual jet is the metric **then** the flip of every jet axis: `dual[k] = b[order-k]² f[order-k]² jet[order-k]`),
`probe_dual_jet_to_jet`, `apply_dual_jet_to_jet` (flip back and divide by `b² f²`, `_metric` of ones). The probe ones
take the ragged form only (a single array is a `TypeError` naming `unpack_vectors`); a jet with `K` is admitted; a
zero or underflowing weight gives `nan`/`inf` (kept, tested); an integer jet gives the default float. No entries
version (entries' dual is `entries_data_metric` at `γ = 1`).

**The derivative data**: `derivative_block_weight_to_taylor(order, block_weight)` (kind-free: a table `(d,)+F` or
`F`, its trailing `F` axes times `k!`; checks shapes only, so an apply weight `F+W` with `W = (n+1,)` at one jet
variable is read as a probe table: documented, not refused; `None` is a `TypeError`); `prepare_probe_derivative_data
(order, y, block_weight=None, validation=None)` and `prepare_apply_derivative_data(...)` return `(y in Taylor
coordinates, the Taylor block weight, validation in Taylor coordinates or None)`; no full-weight argument; the probe
one ragged only. The returned block weight is always a new floating array (decision 48; P3-4); its precision is the
lowest of `y`'s arrays (P3-5).

**`LeastSquaresBatch`** (backend; `t3toolbox.fitting.LeastSquaresBatch` is the same class until K4):
- fields `kind`, `order` (static, jax `aux_data`), `sample`, `y`, `block_weight`, `full_weight`, `minibatch_scale`,
  `drawn_indices`; frozen dataclass with `init=False` and a hand-written `__init__`:
  `LeastSquaresBatch(kind, order, sample, y=None, *, block_weight=None, full_weight=None, minibatch_scale=None,
  drawn_indices=None)` (keyword-only after `y`, D2; the floor is Python 3.9, which lacks `kw_only`);
- constructor checks on the static fields only: `kind` a `str` (`TypeError`) then one of three (`ValueError`); `order`
  read by `contractions._read_order` (a tuple of nonnegative ints, never `bool`, normalized to Python ints, the form
  that keys jit caches); entries' order `()`. An old positional form fails at once (three or more positionals on the
  kind; two on Python's "missing 'sample'", D16);
- pytree: aux `(kind, order)`, leaves `('sample', 'y', 'block_weight', 'full_weight', 'minibatch_scale',
  'drawn_indices')`, rebuilt by keyword; one compiled program per kind and order;
- `check(shape, stack_shape=())`: structural, called by the frontend where a batch enters: the sample by
  `jets.check_sample`, `y` by `jets.check_data` (exact but `C`), the full weight by `jets._check_of_type_of_z(...,
  size_one=('W', 'C'))`, the block weight exactly by `jets._read_block_weight`; no `K` anywhere;
- `take(indices)`: gathers the sample, `y` and the full weight over flat positions of `W` (a full weight whose `W` axes
  are all 1 keeps one axis of 1), passes the block weight through, sets `minibatch_scale = n / b` and
  `drawn_indices`;
- `n_measurements`: a **property**, `|W|` read off the sample;
- `data_metric(r)`: the kind's metric with the batch's two weights and scale.

**`LeastSquaresOracle()`** keeps only `query(frame, batch, want, Vc=None, variations=None, core_directions=None,
held=None)` and the class variable `optional_outputs`; no fields, every instance equal and of one hash; a subclass is
another class (the type is in `ValueHashedFields`' hash). `query` reads `batch.kind`, `batch.order`; passes both
weights to the engine; computes `<y, M y>` and `y_block_sumsq` itself through `_y_metric_y_terms`, in the order
**check, pack, mask, multiply**: the block weight by `_read_block_weight` (`d` the frame's), `y` and the full weight by
`_check_against_z` against shapes read off the frame (on a ragged frame every probe object mode by mode against
`N_i`; on a uniform frame a ragged object mode by mode against `N_i`, a packed one whole against `(d,)+F+W+C+(N,)`),
then `pack_if_ragged`, then mask by selection (`where(mask, y, 0)`), then one product and one reduction. Its reason
(P4-3): a query for `y_block_sumsq` alone never reaches the engine, so the oracle must not be looser than it.

**The engine** (`sampling_variables`, `computed_names`): `y`, `block_weight`, `full_weight` keywords; checks before
casting and before packing; the uniform layout packs a ragged `y` / full weight with `pack_if_ragged`, masks them
always, never the block weight. Every call passes four positionals, so the new keyword moved nothing.

**The optimizers and the frontend**:
- `flat_draw(batch, batch_size)`; `_require_draw(batch, draw, who)` requires `take` and an integer `n_measurements`
  (a callable one gets "a property of the batch now"); a user `draw` must return a batch of the full batch's kind and
  jet shape: the backend does not check it, the frontend does (`_frontend_draw(draw, batch, x0)` wraps every user
  draw on both layers); the frontend `newton_cg` refuses a `val_batch` of another kind or order at entry;
  `make_newton_display` refuses one when built (comparisons by `getattr(..., None)`, so a duck-typed user batch type
  without those attributes is not refused, D13).
- `pack_batch(batch, N=None)`: `N=None` reads the largest mode size; packs a probe `y` and full weight with
  `pack_vectors`; refuses, before packing, members whose mode sizes disagree, modes whose size-1 patterns disagree
  (naming `np.broadcast_to`), an `N` below the largest mode size; keeps a packed member as it is.
- `t3toolbox.fitting` re-exports `probe_data_metric`, `apply_data_metric`, `entries_data_metric`,
  `derivative_block_weight_to_taylor`, `prepare_probe_derivative_data`, `prepare_apply_derivative_data` (fourteen names
  from `jets` in all; "a fit needs no import from `t3toolbox.backend`").
- The translation of the 2026.5.0 call form: the old `omega` becomes the block weight; derivative kinds go through
  `prepare_{probe,apply}_derivative_data`; with no weight a derivative kind's block weight is the `k!` table, a plain
  kind's `None`; a probe dataset given as one packed array is unpacked first (`unpack_vectors`), restoring 2026.5.0's
  behaviour (P4-5, entry 73).

**What K1 established as testing practice** (design note §6, kept by later slices per entry 84): never the engine
against itself nor against a helper that calls it; oracles are brute-force index loops, the independent reference, the
dense sweep oracle that writes weights out by `np.repeat`, named laws (a zero weight deletes, stacked equals separate,
unbiasedness by exact enumeration), and the tree before the slice (the battery); block tables random and asymmetric on
every jet axis; sizes both distinct and coinciding (`d = n+1 = |W| = N_i`) so a wrong axis cannot fail by shape alone.

## 4. Decisions

Implementer-numbered decisions are in the documents named; the orchestrator's rulings are numbered in
`K_ARC_DECISIONS.md` (21 to 83 for K1, per `LOG.md`), outside my set. "Agent" = implementer or reviewer.

| source | decision | who | how firm | purpose and limit | in force? |
|---|---|---|---|---|---|
| design note §11 D1 | K1 changes shape rules and names, not the forms (tuple on ragged, array on uniform): forms are K3's/K5's; exception: the renamed probe helpers take ragged only | agent | firm (signed off) | avoid editing lines twice | handed to K3/K5 |
| D2 | keyword-only after `y` by a hand-written `__init__` (Python 3.9 floor lacks `kw_only`) | agent (plan left it to the note) | firm | two weights of one shape cannot be swapped positionally; cost 15 lines and a keyword unflatten | yes. **REVISIT** (d): public constructor shape decided by an agent |
| D3 | the oracle argument leaves the frontend's private batch helpers | agent | firm | no unread argument | yes (K4 rewrites them) |
| D4, P4-1 | `t3toolbox.fitting` re-exports the six new names in place of the four old; in part 4 (not 5) so the pages are written once | agent; orchestrator confirmed | firm | "a fit needs no import from the backend" | yes. **REVISIT** (d): a public frontend name the plan did not list (`K_BRIEF.md` §3's case), confirmed by the orchestrator, not Nick |
| D5 | test harness `tests/_fits.py` takes `block_weight=`, `full_weight=` | agent | firm | a test reads what it passes | yes |
| D6 | a block weight is never a tuple or list | agent | firm | same object on both layouts | yes |
| D7, D8, D15, O4 | a one-line bridge in the oracle between parts 2 and 4; each old name deleted with its last library caller; the translation moves with the batch's fields | agent; orchestrator accepted | firm | no part boundary runs and is wrong; `import t3toolbox` keeps working | done (temporary) |
| D9 | `pack_batch` refuses members of disagreeing mode sizes from K1 | agent | firm | plan put the refusal on `pack_batch` without a slice | yes |
| D10 | the metrics check `r`'s own jet axes | agent | firm | the left-aligned block weight would broadcast a size-1 slot | yes |
| D11 | the converters accept a jet with `K` | agent | firm | the metric's rule admits it | yes |
| D12 | `prepare_*` with no weight returns the `k!` table, never `None` | agent | firm | the caller passes it straight to the batch | yes |
| D13 | kind/order comparisons by `getattr(..., None)` | agent | firm | a duck-typed user batch type is not refused | yes |
| D14 | the examples' construction lines change in part 0 (examples are P17's) | agent | firm | they would raise | done |
| D16 (finding r1-6) | no sentinel default for `sample`: `LeastSquaresBatch(ww, y)` fails on Python's "missing 'sample'" | orchestrator | firm | the signature stays true; old form only on the branch | yes |
| O1 | `flat_draw(batch, batch_size)` (the oracle argument removed) | agent recommended; orchestrator ruled | firm | an unread argument is a trap | yes. **REVISIT** (d): changes the one released name of K1 (2026.5.0: `flat_draw(problem, batch)`) without Nick |
| O1 ruling | the guards on a drawn and a validation batch's kind and order come in part 0, in the frontend; the backend never looks | orchestrator | firm | once the kind lives in the batch, each batch is read under its own | yes; K4 keeps the comparison |
| O2, entry 29 | a public full-weight checker (`check_{probe,apply,entries}_full_weight`, taking the sample and the stack, not `y`) for K2; private helper meanwhile | agent and reviewer recommended; put to Nick | tentative | `y` and the full weight differ on `W`; packing destroys a full weight's edge widths | Nick, 2026-11-30: "I'm ambivalent ... You can use your judgement. The decisions are fine." (entry 29's sequel, outside my set) → Claude's call in K2 |
| O3 | no public full-weight checker between K1 and K3; `check_data`'s docstring says it is `y`'s checker | agent; orchestrator accepted | firm | recorded so not mistaken for an omission | superseded by K2/K3 (unknown here) |
| design note §10; orchestrator, round 1 | **a part's build starts only when its public docstrings are written in full and reviewed** (parts 0, 1 in the design; parts 2-5 each in a prose round) | orchestrator | firm | K0's decision 12, after Nick: "comments are important … when in doubt, do the review"; one draft per text | carried to K2 (entry 84). **REVISIT** (b): drove seven prose rounds (§6); Nick asked for review "when in doubt", the orchestrator made it a gate for every public text |
| design review r1 F1, F2; design note §7.4 | `ast` diff audits (kind/order pairing; every new `full_weight=` needs a reason line in a `.tsv`) | reviewer 3; accepted | firm | two hand conversions no number can catch | done; **REVISIT** (b): heavy tooling, blind spots read by hand every part |
| design review r2 F15; ruling 45 | a docstring describes the tree of its own part; a transitional sentence is marked (bold) | reviewer; orchestrator | firm | each part's review reads its docstrings as true | done (squash ships only final text). **REVISIT** (b): forced interim texts never shipped |
| design note §7.2 | "bitwise agreement of optimizer paths is welcome, not required"; a knife-edge run is changed, never the tolerance | unclear (attributed to "the maintainer" in the note, undated, not verbatim) | not recorded | — | yes |
| handovers, every part | "Methods traced first (the maintainer's instruction)": `probe`, `probe_corewise_transpose`, `__add__` traced before work | unclear (attributed to the maintainer) | not recorded | orientation | process |
| part 0 response item 4 | a rewritten docstring sentence leaves unchanged lines byte for byte; re-wrap only what an insertion forces | agent, after reviewer finding | firm | a wrap script had re-flowed a paragraph | yes (kept-text check) |
| part 2 prose r1 F1; note §3 | the dtype rule of `_metric` (lowest floating precision of `r` and the weights) | reviewer 4; accepted | firm | keep single-weight results bitwise; avoid float64 data cast down unexpectedly | yes |
| part 2 handover §4.2; entry 34 | small departures toward precise types (where the note wrote `typ.Any`) are the implementer's | orchestrator, applying Nick's `typ.Any` rule | firm | — | yes |
| ruling 50 | part 2 review r2 findings 2-4 done in part 3 | orchestrator | firm | — | done |
| P3-1 | `_metric` becomes the one place: `data_metric` routed through it, `_omega_squared` deleted; condition: bitwise, dtype included | agent; orchestrator accepted with conditions | firm | one place squares a weight | yes |
| P3-2, P3-6, P3-7 | `jets`' internal references point to new names in part 3; signature groups; a "one weight" paragraph removed in part 5 | agent | firm | — | done |
| P3-3 | wrong container a `TypeError` in the new functions; the engine's `ValueError` left | agent; accepted (ruling 53) | firm | — | **REVISIT** (a): one mistake, two exception types across the layer; carried to K3 or K7 |
| P3-4, P3-5 | the `k!` table returned is a fresh writable array; its precision the lowest of `y`'s arrays (was mode 0's) | agent; accepted | firm | `equalizing_weight` tells users to zero a block in it | yes |
| part 3 r1 F1 + orchestrator's ruling on the class | the Taylor block weight is always a new floating array; but the metrics, converters and `prepare_*`'s data **may return the input itself or a view** with nothing to apply, documented | orchestrator | firm | "copying unchanged data costs memory for nothing" | yes. **REVISIT** (d): an API aliasing behaviour settled by the orchestrator |
| part 3 prose r1 F4 | `derivative_block_weight_to_taylor` stays kind-free and cannot tell a coinciding apply `F+W` from a probe table; documented, not refused | plan §12.2; reviewer accepted as "the price" | firm | one function for both kinds | **REVISIT** (c): a known silent misreading kept for a naming economy |
| P4-3 + builder's finding (ruling 62) | the oracle's sums check `y`, full weight and block weight by the engine's rule, before packing, via a new private rule core `jets._check_against_z` | agent (two independently); orchestrator: "not optional" | firm | no checker looser than the engine | yes |
| ruling 64; P4 prose note | the engine's own checkers are **not** moved onto `_check_against_z` (tests match the engine's messages); recommended for K5 | orchestrator | tentative ("the orchestrator's to decide") | edit the engine file once | **REVISIT** (a): the rule stated in three pairs (§5 item 4) |
| P4-4 | `_check_of_type_of_z`'s `exact: bool` becomes `size_one: tuple` | agent | firm | G3: data, not a switch | yes |
| P4-5, entries 72-73 | the translation unpacks a packed old-form probe dataset (restores 2026.5.0); no release-notes line | agent; reviewer 9 corrected the history | firm | the branch had refused it since P16 | yes; P17 owns the translation |
| P4-6 | `ω` stays in texts, read as `block_weight * full_weight`; resolution in the metric's norm | agent; accepted | firm | — | frontend `ω` sites left to P19 |
| P4-7 | batch fields' comments in two aligned groups at the `*` | agent | firm | signature style | yes |
| P4-8 | `pack_batch` does not refuse a packed member whose width differs from `N` | agent; accepted | tentative | K4's frontend compares `N` | carried to K4 |
| ruling 57/60; P4 prose note point 1 | `run_gate.sh` runs each doc page on its own (`python -m doctest a b` stops at the first failing file); **CI left as it is** | orchestrator | firm | a red page hid `numerical_contracts.md` red since part 2 | `run_gate.sh` fixed; CI not (§5 item 17) |
| P5-1, P5-2, P5-5 | transposes' docstrings name `batch.data_metric(r)` first; `_taylor_weight` folded (bitwise, 286 cases); nothing of `oracle.py` deleted | agent | firm | — | done |
| decision 77; part 5 build notes §5 ruling 8 | 16 `typ.Any`s K1 wrote are tightened (83 → 67), incl. `_prepare_derivative_data`'s by-kind `Union` | orchestrator | firm | the `typ.Any` rule (`K_BRIEF.md` §5): a type Python can express is written | yes; the 67 left go to the audit after K7 |
| entry 81 | the orchestrator ran the floor runs itself to close part 5's review | orchestrator | firm | an eleventh reviewer would need an orientation to "press the same button" | done |
| entries "RaggedOrPacked" (commits `a2ac1be0`, `d92725a6`, 2026-12-01) | the form-preserving type (the plan's `PerSite`) is named `RaggedOrPacked` | Nick, his own words ("the maintainer's final ruling", per commit message; the quote is in `K_ARC_DECISIONS.md`) | firm | — | yes (K2) |
| entry 92 (outside my set) | no union alias for objects held in either form: "we can spell out the exact type in the function signature" | Nick, his own words (2026-12-01) | firm | readers need not search for a definition | resolves the K1 open point |

Routine groups not given rows: the line-layout choices of every part (re-fills forced by width; comment columns);
the scripted conversions and their logs (part 0: `k1/part0_rewrite.py`, `part0_methods.py`); test renames mapped in
`k1/tally.py`'s `RENAMED_BY_PART`; the message wordings of the entries kind (part 3 r1 F2).

## 5. Open items

Final list of what K1 hands on: `K1_part5_PLAN.md` §4 (with reviewer 10's additions (a)-(h)) and `REVIEWER10_PLAN.md`
§4. Whether K2-K7 closed each item is outside my set unless noted; each is listed.

1. **`RaggedOrPacked` for the "two forms" `typ.Any`s** (a tuple of `d` arrays ragged, one array packed): the batch's
   `sample`, `y`, `full_weight` and `data_metric`; `probe_data_metric`'s `r`, `full_weight`, return; `_probe_pairs`;
   the private checkers' `value`; the engine's and steps' `full_weight`. Where the form is only held, not returned, the
   maintainer ruled no alias (entry 92): spell out the union. Source: part 5 plan §4, §5. **K2.**
2. **Public full-weight checker** (O2): `check_{probe,apply,entries}_full_weight`, taking the sample and `stack_shape`
   (not `y`), built on `jets._check_against_z` so no fourth statement of the rule is added (part 5 review §"For K2").
   Nick delegated the yes/no (2026-11-30). Until then `batch.check` uses `jets._check_of_type_of_z`. **K2.**
3. **Eight texts naming `ut3_operations.unpack_vectors(packed, mode_sizes)`** (six in `jets.py`, two of them refusal
   messages; the translation's two calls, `t3toolbox/optimizers.py:222`, `:243`): the parameter is `unpacking_shape`
   today, so a keyword call `mode_sizes=` fails; they move with the function to `backend/packing`. Also make
   `frame_stack_shape` public (today `backend/fitting._stack_of_frame`). Source: part 5 plan §4 row (c); part 5 review.
   **K2.**
4. **The shape rule stated twice, in three pairs**: `y` and the full weight (`sampling_variables._check_y`,
   `_check_full_weight` vs `jets._check_against_z`), the block weight (`sampling_variables._check_block_weight` vs
   `jets._read_block_weight`). They agree case for case today; the slice that rewrites the engine's reading of the
   forms should leave one place (recommended K5). Source: entry 64; P4 prose note; part 5 plan §4 rows K2/K3/K5 and (a).
   **K2/K3/K5.**
5. **The checkers and forms of the ragged layer**: `check_sample`, `check_data` replaced; the ragged layer takes
   sequences only (today a mode-leading array on a ragged frame passes where every `N_i` is equal; the oracle's helper
   reads one too, `backend/fitting.py:407`); the engine's checkers read `value[i]` where a shape would do. Source: note
   §9 (D1); part 2 review r2; part 5 plan §4. **K3.**
6. **One exception type for a wrong container**: a tuple given as apply or entries data is a `TypeError` in the
   metrics and converters, a `ValueError` in `check_data`, `_check_against_z` and the engine. Source: ruling 53; part 3
   review r1 obs. 6; part 5 plan §4 (b). **K3 or K7.**
7. **The frontend batch** (`PackedVectors` members, `pack()`, refusal of the backend class); keep the kind/order
   comparison when `_frontend_draw` is rewritten and add it wherever a frontend batch enters; `prepare_batch` checks a
   batch only when it has a callable `check`. Source: note §9; part 0 handover §5. **K4.**
8. **`pack_batch` accepts a packed member whose width differs from `N`** (P4-8). Source: part 5 plan §4 (d). **K4.**
9. **Masking by selection in the engine** (today a product: `inf`/`nan` in a packed `y`'s or full weight's padding reach
   `f` and `f_resolution`; only the oracle's own `y_block_sumsq` is safe); the cast before the mask (a float64 full
   weight with `1e200` in its padding on a float32 frame becomes `inf` before it is masked; ruling 43); delete
   `pack_if_ragged`, `pack_sample`, `is_packed`; `pack_batch`'s kept packed member; the per-mode loops of the data-space
   steps and the program-size gate. No K1 docstring promises more than finite padding. Source: note §4.8, §9; part 2
   handover §5.4; part 4 handover §5 (b). **K5.**
10. **K0's carry-forwards restated here**: the apply and entries cases of `TestKpAtTTSlack` first (ruling 11); the
    call-site floor (ruling 18); detail in K0's handover. Source: part 5 plan §4 (h). **K5.**
11. **`kind` still taken by** `derivatives_to_taylor`, `taylor_to_derivatives`, `data_block_norms`,
    `rescale_direction`, `rescale_coordinates`; `jets.py`'s "``kind`` says" paragraph, its module doctest and
    `tests/test_jets.py::TestDerivativeData` are touched again. Source: note §9. **K6.**
12. **The translation of the 2026.5.0 call form** (`weight=`, `_old_*`, `chunk_size`, `sum_over_probes` per ruling 10)
    and the old-form weighted calls of 5 examples and of `docs/fitting_and_optimization.md:78-87`; the packed
    old-form probe dataset restored by part 4 is pinned only by K1's own test and battery row (none of the 19 original
    pins, taken before P16, used packed data). Source: part 5 plan §4; entry 73. **P17.**
13. **Narrative pages made false by K1** (`k1/prose_edits.md` §9.8): `docs/fitting_and_optimization.md` §4.6
    (`:381-415`: one `ω` "owned by the kind", right-aligned broadcasting, "more rows than modes are ignored"), `:128`,
    `:417`, `:253-263` (`SamplingKind`, deleted in K0); `docs/glossary.md:456-458` (residual weight), `:41`;
    `docs/weighting.md:15-16`; `docs/naming_conventions.md:40-44` (collision of `weight=` with edge weights), `:220`
    (`pack_data`); one page naming the oracle's `n_measurements` (2 lines); the API reference for the new names.
    Source: prose_edits §9.8; note §5.1-5.2; `REVIEWER10_PLAN.md` §4. **P19.**
14. **Undefined `ω`** in `t3toolbox/fitting.py:7`, `:466`; `backend/geometry.py:492`, `:497`, `:641`, `:1058`;
    `t3toolbox/optimizers.py:626`; and `docs/contributor/signature_style.md`'s "identifiers stay ASCII (`omega`,
    `gamma`)" names an identifier the library no longer has. Source: P5-6, P4-6; part 5 prose review F9. **P19.**
15. **The upgrade note**: of K1 only `flat_draw` (2026.5.0 `flat_draw(problem, batch)` → `flat_draw(batch,
    batch_size)`) and the old call form's translation were released; the four deleted names, the batch and the oracle
    were never in a release and must not be documented as removed. Source: part 5 plan §4 P19 row; prose review (g).
    **P19.**
16. **P-slice tags such as "(P16)"** in `t3toolbox/optimizers.py` and `backend/` (pre-K1) are P19's sweep. Source:
    part 5 plan §6. **P19.**
17. **CI's documentation-doctest step stops at the first failing page**: `python -m doctest $(ls docs/*.md ...)`
    returns at the first file with a failure, so a red page hides later red pages. `run_gate.sh` was changed to run
    pages one by one; CI was deliberately left as is "for the maintainer's attention after the arc" (entry 57). Still
    unchanged on 2026-12-05 (`.github/workflows/tests.yaml:61-63`, checked). **Unscheduled (after the arc).**
18. **`typ.Any` audit**: 67 `typ.Any`s remain on the headers K1 touched (`k1/any_table_part5.txt`), by class: two forms
    (item 1); duck-typed by design (`_require_draw`'s and `flat_draw`'s `batch`, the backend `mc_sgd`/`adam` protocol
    arguments: none planned); older than K1 (only comments changed). Reviewer 3 noted the pre-K1 `sample`, `y`,
    `weight` could be `typ.Union[typ.Sequence[NDArray], NDArray, None]` today. Nick asked how many are new to the
    refactor (entry at resume, 2026-11-30). Source: part 5 handover §5; part 0 review §9. **The matcher arc / audit
    after K7.**
19. **Not done at the end of part 5** (handover §8): the positional-binding extension of `k1/diff_audit.py` and the
    whole-K1 weights audit with the merged reason file `k1/full_weight_reasons_k1.tsv`. Reviewer 10 judged the
    structural argument enough (since part 3 a full weight has exactly `r`'s rank, so a block table passed as a full
    weight is refused wherever the data have a sample or stack axis). The floor runs were done (entry 81). **Unscheduled;
    likely moot.**
20. **Hidden consumers outside the repository**: "T3Polynomial is not run before P18" (part 5 build notes §4): the
    deleted names and changed signatures are not checked against it until then. **P18.**
21. **Caveats a later slice must respect** (documented behaviour, not bugs):
    - `take` does not refuse a `y` with `W` of 1 (keeps one axis of 1); the engine, the oracle's sums and `check` refuse
      it (reviewer 10's F10: "a checker, not a guarantee").
    - A block table passed as a full weight is legal and gives the same numbers only where `r`'s whole shape is the
      block shape (apply with `W = C = ()`, one entries datum).
    - `derivative_block_weight_to_taylor`'s coincidence (§3).
    - The metrics, converters and `prepare_*` may return their input or a view (§3).
    - An old full-form weight written out is not bitwise everywhere: apply `Jp_norm_sq` at `(2,)` differs by 1e-16
      relative (reviewer 9 plan §4 item 3).
    - The dense reference reads a probe full weight mode by mode and accepts modes whose size-1 `W` patterns differ;
      the agreement rule is tested as a refusal, not against the reference (part 1 review §9).
    - The audits cannot see a subclass built through a loop variable, positional weights to test helpers, or string
      keys (part 0 review F4; design review r2 §2).
22. **Minor stale text left on purpose**: `tests/test_data_metric.py:244` names `jet_to_dual_jet` as history (part 3
    response r1, finding 4). **Unscheduled.**

## 6. Story material

- **Scale.** K1 ran from 2026-11-25 20:49 to 2026-12-01 13:30 (CI green), in two sittings: about 5 hours on
  2026-11-25/26 (design, parts 0 and 1, part 2's prose), a four-day pause, then about 14 hours from 2026-11-30 23:48.
  Ten implementers and ten reviewers by entry 83's count (implementers numbered 2 to 10 and reviewers 2 to 10 worked
  on K1 itself; "an agent lasted about one part after its orientation"). About 12M tokens (Opus) by the agents' own
  counts (`LOG.md`, K1 summary). 19 review rounds: design 2; prose 7 (part 2: 2, part 3: 2, part 4: 2, part 5: 1);
  build 10 (parts 0, 1, 5: 1 each; part 2: 2; part 3: 3; part 4: 2). Decisions 21 to 83 logged by the orchestrator.
  Paper: the design note 1,395 lines, `k1/prose_edits.md` 5,016 lines, 42 `K1_*` files (7,413 lines), 174 files in
  `k1/`. The library change itself: 16 library files, +2,329 / −1,671 lines.
- **Where the process became heavy, and why each piece was added** (each answered a miss):
  - *Prose before code* (design note §10; orchestrator, round 1): a part is built only after its public docstrings are
    written in full and reviewed. It caught, before any code: a dtype rule that would have cast float64 data to float32
    under a float32 block weight (part 2 prose r1); a relative-weight caution that had lost its condition and was
    wrong (part 3 prose r1); an oracle path that never reaches the engine and would have accepted a block table of the
    wrong shape or counted a shared `y` once per sample, silently (part 4 prose, found by builder and reviewer
    independently).
  - *`ast` diff audits and the reason file* (design review r1): a wrong `(kind, order)` moved into a batch, or a block
    weight passed as a full weight for apply/entries, give the same numbers to every test.
  - *Reviewer pre-notes and plans written before seeing the design or the build*, each reviewer with its own dense
    model and mutants (`k1/REVIEWER*_PLAN.md`, `reviewer_tools/`): independence; entry 83: "What kept holding: the
    reviewers' own dense models written before they saw a build, and three independent records of the numbers before
    K1."
  - *Expected red recorded per subtest by a run* (design review r2 F13): parts 2 and 3 left 172 nodes red by design;
    a red node hides its other cases. Reviewer 5 added a "repair run" that rewrote the refused objects and turned 170
    of the 172 green, proving no hidden assertion was wrong.
  - *Kept-text check and the "no re-flow" rule* (part 0 review): a wrap script had re-filled a whole paragraph.
  - *Suite run must start after the last edit* (part 0 review F5): two library files were written while the `-v` run
    was going; the reviewer reran the 33-minute suite.
  - *Pages one by one* (part 4 prose note): `python -m doctest a b c` stops at the first failing file;
    `docs/numerical_contracts.md` had been red, unrecorded, since part 2.
  - *Re-bases witnessed against the old functions* (part 5): a pytest plugin recomputed every re-based call with the
    deleted function.
  - *Carry-over files* (`K_IMPLEMENTER_CARRYOVER.md`, `K_REVIEWER_CARRYOVER.md`): agents ran out of context mid-part
    (part 2 review r1, part 3 build and review r1, part 4 build, part 5 review all handed over incomplete).
- **Turning points and surprises.**
  - The bridge line in part 2 left the branch red in 172 test nodes for two parts, by design: the rule itself refused
    the one weight form that would have been misread, so "between parts 2 and 4 no weighted fit runs wrong: each runs
    right or is refused" (design note §2.1).
  - A regression the branch had carried since P16 surfaced in part 4: 2026.5.0 ran packed old-form probe data on a
    uniform start; the branch refused it; the handover first called the fix "a change of behaviour", and reviewer 9
    checked `v2026.5.0` and found it restored behaviour (part 4 review r1 F1).
  - A translation case with no test: no weight at order 2 (the `k!` table matters only from order 2); a mutant dropping
    it survived the 19 pins (part 4 review r1 F2).
  - A returned block weight aliased the caller's array at `order = ()` (part 3 review r1 F1): a user zeroing a block
    would have changed their own input.
  - Every single-weight number of the tree before K1, optimizer paths included, came back bitwise: the arithmetic was
    designed for it (design note §3 check 5).
- **Maintainer's words (verbatim, from `K_ARC_DECISIONS.md` as cited there).** 2026-11-25: "The orchestrator is advised
  to use their judgement for decisions along the way, except for big decisions or major unforseen problems which they
  can pause and talk to me about." 2026-11-25: "Don't worry about the token cost." 2026-11-30, on resuming: "We can
  continue the K slice arc now. I'm ambivalent about whether the full weight gets public checkers. Probably good for
  completeness, but also it is small. You can use your judgement. The decisions are fine." 2026-12-01 (entry 92): "I
  lean towards option C. For the union, we can spell out the exact type in the function signature. The reader will
  not need to go searching for the definition."

## 7. Doubts

- **Agent counts.** Entry 83 says "ten implementers and ten reviewers"; the K1 documents name implementers 2 to 10 and
  reviewers 2 to 10 (nine each); implementer 1 and reviewer 1 were K0's (entries 17, 20). The difference may be counting
  across the arc.
- **Part 4's prose review ended at NOT YET (r2)** with one should-fix sentence; there is no r3. The build plan and
  `K1_part4_HANDOVER.md` show it folded (rulings 62, 70: a padded `y` on a ragged frame is refused at the oracle's
  sums), but no reviewer signed the prose off in a file of my set.
- **Part 5's build review ended at "NOT YET: review incomplete"** pending the floor runs; the SIGN OFF is recorded only
  by the orchestrator's entry 81 (the floor runs passed), not by a reviewer.
- **O2's owner changed**: the design note says the full-weight checker is to be taken "to the maintainer" (§9, §12);
  `REVIEWER10_PLAN.md` §4 calls it "now Claude's to decide" (after Nick's 2026-11-30 delegation). Consistent, but the
  design note's text is stale.
- **The design note's §9 list is stale**: superseded by `K1_part5_PLAN.md` §4. The note's §2.2 also puts the pages'
  doctests in part 5 (they moved to part 4) and names `test_manifold.py` and `test_aligned_padded_frame_frontend.py`
  for part 5 (neither changed).
- **"The maintainer's instruction" to trace methods first** and "bitwise ... welcome, not required" are attributed to
  Nick in my documents without a date or a verbatim quote.
- **Model attribution**: `LOG.md` gives K1's tokens as "Opus"; the K1 commits carry a "Claude Fable 5.2" co-author line.
  I cannot tell which model ran the agents.
- **`signatures_after_part2.md`** still shows `weight` on the batch (part 2's state); there is no "after K1" signature
  listing in the folder (the handover cites `k1/surface_282b46a9_vs_k1.txt` instead).
- I did not open the `.txt`, `.tsv`, `.gz` records or the scripts beyond `part5_floor_tttt.txt`; their contents are
  summarized from the handovers and reviews.
