# Reviewer carryover (K arc)

Reviewer 3 (Claude), 2026-11-25, about 23:45 CT, at the end of K1 part 0's build review, round 1. This page holds what a
successor needs that the slice records do not. Read it with `K_BRIEF.md`, then `BRIEF.md` ("What the reviewer does").
Reviewer 2's carryover (written before K1) is in git history; its K0 lessons and its "carried to later slices" list are
kept below.

## Where things stand

- **K0:** done, committed (`282b46a9`).
- **K1's design:** signed off by me in two rounds (`K1_DESIGN_REVIEW_r1.md`: NOT YET; `_r2.md`: SIGN OFF), approved by
  the orchestrator, with rulings 22 to 29 in `K_ARC_DECISIONS.md`. The note (`K1_DESIGN_NOTE.md`, revised after round 2's
  minor findings, `K1_DESIGN_RESPONSE_r2.md`) is the specification of the build; `k1/prose_edits.md` holds the texts (parts 0 and 1 in full;
  parts 2 to 5 get a prose round before each is built: the orchestrator's rule).
- **K1 part 0** (the kind and the order move into the batch): built on the local branch `k1-wip`, uncommitted. My
  review: `K1_part0_REVIEW_r1.md`, SIGN OFF with five minor findings; my full `-v` rerun of the suite on the final
  tree (1,887 passed, the same nodes as the implementer's log) is in `scratchpad/reviewer3/suite_v.log.gz`.
- **Next:** part 0's round 2 if needed, then part 1 (the dense reference with two weights). Part 1's prose is already
  in full (`prose_edits.md` §6); my round-2 finding 12 (part 1 must rewrite the tests that hand the reference a now-refused
  form, e.g. `tests/test_engine_data_space.py:139-158`) is the thing to check first in part 1.

## My tools (`implementation/k1/reviewer_tools/`, kept; scratch `scratchpad/reviewer3/` may be cleared)

| Tool | What it does |
|---|---|
| `dense_checks.py` | 41 dense loop checks of K1's mathematics (left alignment with coinciding sizes, bitwise single-weight against today's `jets.data_metric`, the bridge, `k!` at `(3,)` and `(2, 1)`, `<y, M y>` with `C` of 1). Imports the OLD `jets` functions: run it on a tree before part 5 |
| `batch_model.py` | a model of the batch class (design phase) |
| `real_batch_attack.py` | 31 attacks on the BUILT `LeastSquaresBatch` and the fieldless oracle (old positional forms, order normalization and treedef, `replace`, copies, placeholder leaves, one trace per kind/order, drawn batches, the subclass hash). Runs on both environments; adapt it in part 4 (`weight=` becomes `block_weight=`/`full_weight=`) |

Reviewer 2's tools in `k0/reviewer2_tools/` that I used and that work on K1: `tally2.py OLDLOG NEWLOG OLDROOT NEWROOT`
(per-test tally against the static status of each test), `unitdiff.py OLDROOT NEWROOT [--comments] files` (unit by
unit, exact text, comment blocks). `prose_check.py` does NOT parse K1's `prose_edits.md` (its headings carry no full
paths): I used a whitespace-normalized paragraph search instead (the review's §7 says how).

How I checked part 0, step by step (a model for the parts to come):
1. Rerun `k1/diff_audit.py BASE --part N --out ...` and diff against the implementer's `part<N>_audit.txt`; read every
   non-PAIRED entry against `git show HEAD:file`. A scope-by-scope `ast` scan (old oracle pairs against new batch
   pairs in the same function) is a second, independent check; a per-test-function scan of the helper calls likewise.
2. The battery: `git archive 282b46a9 t3toolbox tests | tar -x -C scratch/old`; `cd scratch/old && PYTHONPATH=$PWD
   python -B .../k1/battery.py ../bat/old old`; the tree's record with the form of the part; `battery.py --compare
   bat/old bat/<part> --expect part0|new`.
3. Mutations of each new guard or check in a scratch copy of `t3toolbox/` and `tests/` (a small script replacing one
   exact text, running the part's tests with `-x -n 2`, restoring).
4. Readers: grep for `getattr`/`hasattr` with the names, attribute reads, the protocol's text.
5. The tally with `tally2.py`; an `ast` check that no test changed class.
6. Texts: `unitdiff.py` of the library modules; the test diff filtered for lines that are not constructions or moved
   calls; trailing-comment columns of every changed line against its old counterpart and its neighbours (found a
   broken pair in a page doctest); the blank line before every doctest (found one lost).
7. **The suite log's validity:** compare the mtimes of the changed files with the `-v` log's start (its end less its
   duration). In part 0 two library files were edited during the run; I reran the whole suite.

## Lessons from K1 so far

- The implementer's audits are good and its tools reproduce exactly; the value of the review is in reading what they
  list, and in the independent scans (scope-by-scope, per test function), not in rerunning them.
- An audit that keys on class names misses a construction through a variable (`for cls in (...): cls(...)`).
- A docstring paragraph edited in a part can swallow the blank line before a doctest; doctest still passes, Sphinx
  `-W` is silent, the rendering is wrong. Check the line before every `>>>` block that follows an edited paragraph.
- Untested branches of a structural check show up only by mutation (`_require_draw`'s non-integer branch).

## Carried from reviewer 2 (still open)

- **K5:** the hygiene negative control's three patches (`_UNIFORM_MASKS`, `_mask_variable`,
  `ufv_masking.ufv_apply_variations_masks`) pointed at K5's masking points; the apply and entries cases of
  `TestKpAtTTSlack` added before the masking changes (`K_ARC_DECISIONS.md` 11); the scan floors re-measured (vocabulary
  `> 60`: 84 at K0; call sites `> 90`: 113; subscript literals `> 100`: 208; jet literals `>= 29`: 38; sharding cases
  `> 150`: 228; backend modules `> 30`: 47).
- **P17:** `sum_over_probes` in `tests/_derivative_data.py`; `chunk_size` in the translation;
  `tests/oracle_sweeps/oracle.py:146`'s "until the old kinds go".
- **P19:** the pages' prose naming deleted code; `test_uniform_curvature.py`'s docstring naming
  `uniform_least_squares_problem`.
- The dense reference forms `ω²` itself and imports no `jets`: keep it so through K1 (part 1).

## Fourth reviewer: prepared for part 1 (2026-11-26, about 01:30 CT)

Reviewer 4 (Claude) takes K1 from part 1 on. Oriented on the briefs, the plan (§1, §2, §4.3, §5, §7 K1, §8), the note,
both design reviews, the prose of part 1 (`prose_edits.md` §6), the prenotes, rulings 22 to 35, part 0's review; traced
`TuckerTensorTrain.probe` -> `probing.t3_probe` -> `sampling_variables` (and the data-space steps of `sampling_steps`
with `jets.data_metric`, `_omega_squared`, `blocks_to_weight`), `probe_corewise_transpose` ->
`t3_probe_corewise_transpose` (the held `Jp` route), `__add__` -> `t3_linalg`; then the reference whole in its
weighted parts and the tests that compare the engine with it. Nothing of the working tree was reviewed.

- **The plan of my review: `k1/REVIEWER4_PLAN.md`** (what part 1's review must establish, five questions on the
  design, the order of the review). Read it first.
- **My tools, in `k1/reviewer_tools/`:** `ref_dense_pins.py` (my independent dense model of the reference's weighted
  variables; `--api old` validates it on any tree before part 1: 1,473 checks pass on `78a34d77`; `--api new` is the
  check of part 1, with the refusals; `--jax`), `ref_independence.py` (static imports, a profile hook over the 37
  functions, the tests' call graph to the reference), `part1_textcheck.py` (the scripted rewrite against the base
  after the intended substitutions; re-flowed prose; the prose of §6 found in the code), `audit_c_attack.py` (14
  planted conversions against the implementer's weights audit), `ref_mutations.py` (a driver; the patches are
  written from the built text). What each showed is in the plan's §1. Reviewer 3's tools above still hold
  (`dense_checks.py` imports the old `jets`: run it before part 5).
- **Things to know:** the reference imports `probing`, `apply`, `entries` for their dense functions only (which import
  the engine module but never call it: the profile hook shows it); the audit's callee key is the bare attribute name
  (`f`, a reason line must say `f`, not `sdef.f`); the audit passes a dropped weight (`W-GONE`): read each; note
  §4.1's signature line is 124 characters.

### Part 1 reviewed (2026-11-26, 01:05 to 01:20 CT)

`K1_part1_REVIEW_r1.md`: SIGN OFF, no blocking or should-fix finding, notes for parts 2 and 5 in its §9. How to rerun
what I ran:
- `PYTHONPATH=<repo> python -B k1/reviewer_tools/ref_dense_pins.py --api new` gives 1,968 checks; `--jax` gives 25.
  `--api old` works on trees before part 1 only.
- `ref_independence.py --api new --tests <files>`.
- `part1_textcheck.py --base 78a34d77 reference|prose|files ...`. Its `NEW_W` is now the built two-line comment.
- `audit_c_attack.py k1/diff_audit.py` gives 14 of 14.
- The audit rerun needs `--scope-map TestTheWeightIsOfTheTypeOfZ=TestTheTwoWeights`.
- `ref_mutations.py <repo> SCRATCH [--tests ...]`. The patches M1 to M11 match the text at part 1; refit them if
  part 2 touches the reference.

For part 2, the reference is the anchor. The engine's refusal of probe modes whose size-1 `W` patterns disagree has
no counterpart in the reference, which accepts them, so test it as a refusal on its own.

### Where things stand (2026-11-26, 01:30 CT, reviewer 4)

- **Part 1:** signed off (`K1_part1_REVIEW_r1.md`) and committed on `k1-wip` as `31e3d100`. Rulings: the reference's
  own tests get a loop placement of their own in part 2, not part 5; the modes' `W` pattern is tested at the engine as
  a refusal on its own.
- **Part 2's prose** (`k1/prose_edits.md` §3) is reviewed in `K1_part2_PROSE_REVIEW_r1.md`: **NOT YET**. Two
  should-fix findings:
  - `jets._metric`'s dtype rule: today `r` is cast to the lowest precision of `r` and the weight; the draft would give
    float64 where today gives float32;
  - the `Rule` rows: use the table's existing continuation form, decided now.

  Four minor findings besides. **Round 2 (`K1_part2_PROSE_REVIEW_r2.md`): SIGN OFF** (01:36 CT). The dtype rule
  was checked against my own model and today's `data_metric` (12 pairings, integers included). The `Rule` rows were
  checked against the real columns (60, 91, 110). Two line re-fills (A, B) are given there for the build to write.
  **Part 2's build starts from this prose when the session resumes.**
- **What part 2's build review must check first:** the list at the end of that review: the dtype; the engine against
  the reference with `K` and coinciding sizes; the refusals cell by cell; junk in the padding (finite); the mixed node
  `test_block_sums::test_engine_and_oracle`; the `Rule` rows.
- **My tools:** `k1/reviewer_tools/` (see "Fourth reviewer" above). `ref_dense_pins.py --api new` is the anchor on the
  reference; the engine side is for part 2's tests. `ref_mutations.py`'s patches are for the reference at `31e3d100`.
- **My context** at this point: about three quarters used. A fresh reviewer may be needed for part 2's build review.

## Fifth reviewer: prepared for part 2 (2026-12-01)

Reviewer 5 (Claude) takes K1 from part 2's build review. Oriented on the briefs, the plan, the note, `prose_edits.md`
§3, the prose reviews, the prenotes, rulings 22 to 41 and part 1's review; traced `probe` -> `t3_probe` -> the engine
(entry, checks, dtype, uniform packing and masking, the whole steps) -> `jets.data_metric`, and the oracle's `query`.
Only `a68a8989` was read (a `git archive`); the working tree was not reviewed. No test was run.

- **The plan of my review: `k1/REVIEWER5_PLAN.md`** (my tools and what each showed; 14 points part 2's review must
  establish; four questions on the design, none blocking).
- **My tools, in `k1/reviewer_tools/`:** `engine_dense_pins.py` (the engine against my own dense model, ragged and
  uniform with junk, `C`, `K`, corewise, `Kp`, `sum_over_samples` both: 1,210 checks pass with `--api old` on
  `a68a8989`; `--api new` is the check of part 2; `engine_dense_pins_mutants.sh` shows it fails on six mutants of
  today's engine), `engine_refusals.py` (160 rows of note §4.2's rule), `metric_dtype_matrix.py` (the signed-off dtype
  rule, bitwise against today's `data_metric`; `jets._metric` and the engine with `--api new`), `part2_textcheck.py`
  (units, `Rule` rows, the 41 prose blocks of §3, test files), `red_scan.py` + `red_compare.py` (a pytest plugin that
  predicts part 2's red on the base and later repairs the red nodes to show what they hide; not yet run: a suite run).
- **Things to know:** today's engine checks `y` and the weight whatever is wanted; it packs a ragged probe `y` and
  weight on a uniform frame *before* checking them (Q1 of my plan); it casts before masking, so finite float64 junk
  can become `inf` on a float32 frame (Q3, K5's).

### Part 2's build review, round 1: stopped incomplete (2026-12-01, about 02:35 CT)

`K1_part2_REVIEW_r1.md`, verdict `NOT YET: review incomplete`. Established:
- my pins: 1,210 checks pass, plus the held-`Jp` route with both weights;
- the refusal table, 160 rows; the dtype matrix, 408 checks;
- the text, the `Rule` rows, the prose of §3, the re-fills;
- the tally and the run's validity; Python 3.9 syntax;
- the red: prediction on the base, 170 explained + the 2 named; repair run, 170 of 172 green;
- the implementer's decisions; `typ.Any`.

Left:
- the battery rerun (§6);
- the bridge through the oracle (§7, via the battery);
- the mutations (§8; `reviewer_tools/part2_review_mutants.py`, 12 patterns, ready).

Scratch: `scratchpad/reviewer5/` (`old282/` holds the `282b46a9` archive for the battery; `tree/` is `a68a8989`). Tools
fixed in this round: `red_scan.py`'s repair mode (a dict comparison with arrays; every axis written out; jax-aware).

## Sixth reviewer: part 2's review finished (2026-12-01, about 03:00 CT)

`K1_part2_REVIEW_r2.md`: **SIGN OFF**, findings 2 to 4 minor (finding 1 resolved):
- 2: `_weighted_sum`'s "the library's one place for it": the reference forms `b**2 f**2` too;
- 3: the engine's `block_weight` annotated `Optional[NDArray]`, though it accepts a number for entries (ruling 43);
- 4: the anchor file misses `r_block_sumsq` against the reference, and `y`'s uniform mask tested alone.

New tools: `reviewer_tools/bridge_by_hand.py` (oracle queries on two trees, the one-weight batch form: `HEAD` before
part 2 against part 2); `part2_review_mutants.py` now has 22 mutants (M13 to M22 mine; the driver prints, it does not
judge: read every column).

For part 3: `_metric`'s own dtype rule (mutant M8) is invisible through the engine (it casts first), so part 3's tests
of the public metrics must catch it. Run `part2_review_mutants.py --only M8,M1,M12` against part 3's metric tests.
`battery.py --expect part2` still applies to part 3's tree (the batch is one-weight until part 4). Scratch copies
deleted; `scratchpad/reviewer6/bat/` keeps the battery records (`old`, `part2`) and the bridge records.

### Part 3's prose: signed off (2026-12-01, about 03:40 CT); for the successor who reviews part 3's build

Prose: `K1_part3_PROSE_REVIEW_r1.md` (NOT YET: 2 should fix, 5 minor) → `K1_part3_PROSE_RESPONSE_r1.md` (all accepted,
ruling 51) → `K1_part3_PROSE_REVIEW_r2.md` **SIGN OFF** (one nit: the literal ``F + W + C`` split across two lines in
`prepare_apply_derivative_data`'s first paragraph). The texts are `k1/prose_edits.md` §2, and its §2.9 is the list of
what the code must do. Read §2.0, §2.9 and the note `K1_part3_PROSE_NOTE.md` (P3-1 to P3-7) first.

**What I prepared for part 3** (`k1/reviewer_tools/`):
- `part3_math.py`: 35 dense checks of the mathematics the texts state. It covers the dual jet as metric-then-flip,
  the pairing law keeping `K + C`, and the inverse. It checks P3-1's divisor `_metric(ones)`: bitwise `b*b * f*f` in
  48 dtype pairings, in the forward metric's dtype. It covers the zero and underflowing weights, the `k!` in the block
  weight only (at `(3,)`, `(1, 2)`, `(2, 1)`), the default table, and the relative-weight caution both ways. It uses
  the library only for `_metric` and `derivatives_to_taylor`. On the built tree, extend it to call the new public
  functions against its loops: that is the check of the build, and today it checks the prototype's mathematics only.
- `part3_check_data_scan.py`: a pytest plugin recording where part 3's `y` rule would newly refuse at `check_data`.
  On `a6167bdb` over 21 files (19.6 min, `-n 2`) it found one node, `test_jets.py:773`, which part 3 rewrites. On the
  built tree the same nodes should simply pass or be the rewritten ones; the expected red is still part 2's list.
- `part2_review_mutants.py` (22 mutants). **M8 takes `_metric`'s dtype from `r_X` alone.** It cannot show through the
  engine (which casts first); part 3's public-metric dtype tests must catch it. Run
  `--only M8,M1,M12 --tests tests/test_data_metric.py tests/test_jets.py`, after checking that the target texts still
  occur once in the built `jets._metric`. Add mutants for the new code:
  - the inverse dividing at the flipped slot;
  - the converters flipping before weighing;
  - the probe converters accepting a packed array;
  - `probe_data_metric` accepting a mode axis of 1 in a packed full weight;
  - `prepare_*` returning a read-only `broadcast_to` table (P3-4);
  - `prepare_*` reading mode 0's dtype only (P3-5);
  - the dispatch reading only `r` (a jax block weight beside numpy data).
- Earlier tools that still apply on part 3's tree:
  - `engine_dense_pins.py`, `engine_refusals.py`, `metric_dtype_matrix.py` (`--api new`; its `data_metric` rows are
    P3-1's bitwise condition);
  - `battery.py --expect part2` (the batch is one-weight until part 4);
  - `bridge_by_hand.py`.

  `dense_checks.py` (reviewer 3's) imports the removed `jet_to_dual_jet`: it no longer runs from part 3 on.

**Part 2's three carried items (ruling 50; §2.9 makes them the build's first step):**
1. `_weighted_sum`'s "the library's one place for it": **settled, no edit** (part 3's `_metric` sentence names the
   dense reference as the exception).
2. The engine's and `computed_names`' `block_weight` annotated `typ.Optional[typ.Union[NDArray, float]]`: to check.
3. `test_engine_data_space.py`: `r_block_sumsq` compared in `TestAgainstTheReference` (mutant M18 must then fail
   there), and `y`'s uniform mask tested without a masked full weight beside it (M20 must fail there): to check, with
   `part2_review_mutants.py --only M18,M20 --tests tests/test_engine_data_space.py`.

**What part 3's build review must establish:**
- **P3-1's condition:** `data_metric` through `_metric` is bitwise the old one, dtype included. Use the battery's
  rows (`old` vs the built tree, `--expect part2`) and `metric_dtype_matrix.py`. `_omega_squared` and the pair are
  gone, with no caller left (grep `t3toolbox tests docs examples`).
- **Each new function against §2.2 to §2.5 and §2.9:** the signatures as written; every check and its exception type
  (P3-3: a container is a `TypeError`); the forms (the probe converters and `prepare_probe_derivative_data` ragged
  only, naming `unpack_vectors`; `probe_data_metric` both forms, a mix refused); the dtype rule; the inverse casting
  the dual jet first; the numpy-or-jax rule over every array input; `np.errstate` in the inverse.
- **The mathematics** of the built functions against dense loops (extend `part3_math.py`). Use coinciding sizes and
  asymmetric tables.
- **The departures P3-4 and P3-5,** shown by a test or the battery and listed in the handover.
- **The texts as signed off:** the module docstring's 92 unchanged lines; the doctest outputs pasted from the build's
  run; the blank line before each doctest.
- **The tests:** the rewrites §2.8 lists, including `:936` with the four converters; the new metric tests catch M8;
  `test_dispatch` rows with a jax block weight beside numpy data; `check_data`'s messages kept ("the data y", "(mode
  %d) has shape", "of the type of z").
- **The red:** no new red node against `k1/part2_EXPECTED_RED.txt`, by a recorded run, and the tally.
- **`typ.Any`:** only the probe metric's `r`, full weight and return, plus `check_data`'s `y`.

## Seventh reviewer: prepared for part 3 (2026-12-01)

Reviewer 7 (Claude) takes part 3's build review. Oriented on the briefs, the plan, the note, `prose_edits.md` §2, the
prose note and reviews, and rulings 22 to 52. Traced `probe` -> `t3_probe` -> the engine's data-space checks, and
`probe_corewise_transpose` -> the held `Jp`. Traced the steps through `jets._metric`, then `jets.py` whole, and
`backend/fitting.py:174`, `:362`. Only `367f3e3e` was read (`scratchpad/reviewer7/tree/`); no test was run.

- **The plan of my review: `k1/REVIEWER7_PLAN.md`.** It holds my tools and what each showed, 14 points the review must
  establish (8 from the list above, 6 of mine), three minor questions, and the order of the review.
- **New tools in `k1/reviewer_tools/`:**
  - `part3_pins.py`: the dense model. `--api old` gives 1,613 / 0 on `367f3e3e`, and fails on three mutants of
    today's functions. `--api new --old-jets <old jets.py>` is the check of the build, with P3-1 in-process.
  - `part3_refusals.py`: the refusal table (exception types), `check_data`'s rows, the dtype matrix with M8's trap,
    and the jax rows.
  - `part3_textcheck.py`: units, prose blocks, the signatures exact, the 92 kept lines.
  - `part3_red.py`: part 2's log against part 3's.
  - `part3_review_mutants.py`: P1 to P18, their texts to be filled from the build.
- **Things to know:**
  - The battery is bitwise deterministic. My record of `367f3e3e` (`scratchpad/reviewer7/bat/start367`) equals
    reviewer 6's part-2 record in every key. Part 3's tree must equal it bitwise too.
  - The battery reaches `data_metric` only through the oracle's `<y, M y>` sums (`fitting.py:362`). It has no
    `prepare_*` row.
  - 20 of part 2's red nodes are in test files part 3 edits (`test_dispatch`, `test_jax_absent`). Today's rows of
    the dual-jet pair are all in green nodes.

## Context

Reviewer 6, at the sign-off of part 3's prose: about three quarters used. A fresh reviewer takes part 3's build review
from the section above.

Reviewer 3, at the end of part 0's round 1 I have used most of my context (roughly three quarters). I can take part 0's round 2
if it is small; a fresh reviewer should take part 1 onwards, starting from this page.

## Eighth reviewer: part 3's review, round 2 (2026-12-01, from 04:15 CT)

Reviewer 8 (Claude) finishes part 3's build review (`K1_part3_REVIEW_r2.md`) and stays for part 4. Done before the
fixes of round 1's findings: the pins (3,337 / 0) and refusals (1,385 / 0) rerun; the detached suite and gate read
(the same 172 red nodes, subtests and causes; `k1/part3_EXPECTED_RED.txt`, `k1/tally_part2_vs_part3.txt`,
`k1/part3_suite_v.log.gz`; module doctests 329 pass; pages and examples the same red as part 2's; Sphinx `-W` clean);
my fresh look (`scratchpad/reviewer8/alias_scan.py`, `old_alias.py`, `gaps.py`): finding 1 confirmed on jax too, no
new finding. `part3_review_mutants.py` now has P27 to P31 (mine). Left: the mutations (after the fixes), the check of
the fixes.

### Reviewer 8, after the fixes (2026-12-01, about 05:45 CT)

- Part 3: `K1_part3_REVIEW_r2.md` **NOT YET** on R2-1 (three test cells: the full weight's rank, the scale's refusal,
  the inverse with a full weight alone; mutants P21, P25, P31 survive the part's tests). Fixed tree: the suite rerun
  whole (`k1/part3_fixed_suite_v.log.gz`, the same 172 red), the battery bitwise, my tools 0 failed, 31 of 35 P mutants
  and M8/M18/M20 caught. To check R2-1: rerun `part3_review_mutants.py --only P21,P25,P31 --tests tests/test_jets.py
  tests/test_data_metric.py tests/test_type_laws.py` (fast: about 1 minute each). `scratchpad/reviewer8/surv.py` runs
  mutants against files holding red nodes (no `-x`; compare the failure COUNT with the suite log's, its node regex
  misses SUBFAILED lines).
- Part 4's prose: `K1_part4_PROSE_REVIEW_r1.md` **NOT YET**, one should-fix (the block weight unchecked on the
  oracle's sums-only path), five minor; my mathematics `scratchpad/reviewer8/part4_math.py` (53 / 0, on
  `scratchpad/reviewer8/tree3`, part 3's tree before its fixes over `HEAD`).
- Never `pkill -f` a pattern your own command contains (it killed my shell once here); kill a process group by PID.

### Reviewer 8, final state (2026-12-01, about 06:15 CT): for the successor who reviews part 4's build

- **Part 3:** SIGN OFF in `K1_part3_REVIEW_r3.md`. R2-1's three cells: P21, P25 and P31 now die on the part's tests;
  `jets.py` differs only in the "may be" words.
- **Part 4's prose:** `K1_part4_PROSE_REVIEW_r2.md` is NOT YET on one sentence. The helper's expected shapes must
  follow the frame's layout: on a ragged frame, every probe object mode by mode against `N_i`. One minor finding: the
  scan's KEEP table should be keyed by (file, name). A round 3 is a quick read.
- **My tools:**
  - `scratchpad/reviewer8/part4_math.py` (53 checks; it runs on part 3's tree, `PYTHONPATH=scratchpad/reviewer8/tree3`
    or the repository). It covers:
    - the two data sums over `z`'s shape (`y`'s `C` of 1, the full weight's `W` and `C` of 1), ragged and packed with
      `inf`, `nan` and `1e300` in the padding, masked by selection, against loops;
    - `take` with a multi-axis `W` and size-1 axes (today's `_take_W`, kept);
    - the old `omega` as a block weight, bitwise against the one-weight path;
    - the `k!` through `prepare_*`.

    On part 4's tree, rewrite its checks 1 and 3 to call the built oracle (`query` for `y_block_sumsq` and
    `f_resolution`) and the batch's `data_metric`.
  - `scratchpad/reviewer8/block_gap.py`: the unchecked block weight on the sums-only path. After the build, a
    `(n+1,)` table at `d = n + 1` through `query(..., ('y_block_sumsq',))` must raise.
  - `scratchpad/reviewer8/surv.py`: mutants against files holding red nodes. It uses no `-x`; compare the failure
    COUNT with the suite log's (its node regex misses SUBFAILED).
- **What part 4's build review must establish:**
  - **The red goes to zero:** a `-v` suite run with no failed node; the pages page by page and the examples green;
    the slow tier serially (plan §8: K1 touches the optimizers' path).
  - `k1/part4_sites.py` exits 0.
  - The battery in the `new` form: bitwise on the ragged layer, to rounding for the uniform sums.
  - **The helper:**
    - checks `y`, the full weight and the block weight before packing, against shapes from `frame_shape`,
      `_stack_of_frame` and the frame's layout;
    - a ragged frame reads a mode-leading `y` mode by mode;
    - masks by selection with the zero of the dtype; one product and one reduction; no mode loop on uniform;
    - `inf` and `nan` in a packed `y` and full weight's padding give finite sums.
  - `_check_against_z`: one rule for `check_data`, the batch's `check` and the helper. Its messages are kept where the
    tests match them.
  - `pack_batch`: its three refusals, in order, before packing.
  - The translation: P4-5's unpacking, and the old `omega` mapped to the block weight (the 19 `TestTheTranslation`
    pins unchanged).
  - Mutations of each new check, in the part's own test files.
- **What the rounds taught:**
  - Start the long runs first, detached, and do the static work while they run. A reviewer that runs out at the end
    leaves the long runs unexamined.
  - The audits have limits, read by hand: `diff_audit.py` pairs only keywords (a positional block table is "unpaired");
    `part3_red.py` and `tally.py` read `-v` logs, and a `-x` run on a file holding red nodes proves nothing.
  - Lists are scans: every hand-made list of sites missed some (harness keywords, `getattr` by string, `**kwargs`);
    an `ast` scan with an explicit keep-table, run again at the end, does not.
  - The gate's pages step must run each page on its own (ruling 57).
  - Never `pkill -f` a pattern your own command contains.

## Ninth reviewer: prepared for part 4 (2026-12-01, about 06:30 CT)

Reviewer 9 (Claude) takes part 4's build review. Oriented on the briefs, the plan, the note, `prose_edits.md` §8, the
prose note and review, the build plan and rulings 22 to 68; traced `probe` / `probe_corewise_transpose` to the engine
and `jets._metric`, the oracle and its four sums, the translation, `tests/_fits.py`, the display's sums-only queries.
No test suite was run.

- **The plan of my review: `k1/REVIEWER9_PLAN.md`** (my tools and what each showed; what the review must establish, the
  long runs first; the M arc's tests whose assertions part 4 changes on purpose; four questions on §8, none blocking).
- **My tools, `k1/reviewer_tools/r9_*.py`:** `r9_record.py` (my record of 282b46a9: oracle, take, pack, backend and
  frontend fits, old call form; `--compare`, `--pairs`, `--self-test`), `r9_data_sums.py` (the oracle's two sums by
  loops, junk padding, the helper's refusals; `--api old` 1,680 / 0 on 282b46a9), `r9_batch_methods.py` (`take`,
  `check`, `data_metric`, `pack_batch`, the pytree, one trace), `r9_red_textdiff.py` (the 172 red nodes: outcome and
  what moved in each test's text vs 282b46a9 and part 3), `r9_sites_scan.py` and `r9_keep_check.py` (what
  `part4_sites.py` can miss), `r9_examples_compare.py` (each example's output vs 282b46a9's, kept in
  `k1/reviewer_tools/r9_examples_282b46a9/`).
- **Things to know:** the tools were debugged on a snapshot of the in-progress build (a copy, not reviewed); every one
  ran clean there, and `r9_data_sums.py` fails on three mutants of the helper. On 282b46a9 an old-form packed probe
  dataset on a uniform `x0` raises (P4-5 turns it into a run). An old full weight with a size-1 jet axis, written out,
  moves the engine's `Jp_norm_sq` by 1e-16 (rounding, not bitwise). Scratch: `scratchpad/reviewer9/` (`old282/`,
  `part3tree/` = `914ee32d`, `rec/old.*` the record: regenerate with `r9_record.py rec/old old` on `old282/` in 20 s).

### Reviewer 9: part 4's build review, round 1 (2026-12-01, about 10:40 CT)

`K1_part4_REVIEW_r1.md`: **NOT YET**, two should-fix findings (the handover's and a test docstring's claim that
2026.5.0 refused packed old-form probe data: it accepted it, bitwise the ragged run, checked on `git archive
v2026.5.0`; mutant R10, the translation's `k!` table with no weight dropped, survives the part's tests because no
no-weight derivative case is at order >= 2), two minor (the harness's `shared_over`/`at_element` full-weight branch
never run, R11; a stale sentence in `tests/test_data_preparation.py:10-11`). Established and not to redo: my record
against 282b46a9 PASS (every single-weight row bitwise, optimizer runs included); the red's text reading; the helper
(3,266 checks), the batch (627); the scans; the weights audit read; my own `-v` suite (1,908 passed, 90,811
subtests; `scratchpad/reviewer9/runs/suite_v.log.gz`), the 47 pages one by one, the 14 examples against 282b46a9's
outputs; mutants R1 to R11. Sphinx and the slow tier were taken from the implementer's logs (after the tree's last
write). For round 2: rerun `r9_mutants.py <tree> <scratch> --only R10,R11` (R10 must fail on the new test), check the
two texts of finding 1 and finding 4; nothing else needs rerunning unless the library changes.

### Reviewer 9: part 4 signed off (round 2, 2026-12-01); for the successor who takes part 5

`K1_part4_REVIEW_r2.md`: **SIGN OFF** (round 1's four findings resolved; R10 and R11 now die).

**My tools (`k1/reviewer_tools/r9_*.py`), what each covers, how to rerun:**
- `r9_record.py`, **the reference for "the numbers before K1".** Its record of `282b46a9` covers:
  - the oracle on every weight form, with `take`, `pack_batch` and the drawn metric;
  - the backend optimizers on the harness's patterns, and the stacked local model;
  - the 2026.5.0 call form with every old weight form, and the new form with a full weight.

  To rerun: `git archive 282b46a9 t3toolbox tests examples | tar -x -C <s>/old282`. Then
  `cd <s>/old282 && PYTHONPATH=$PWD python -B r9_record.py ../rec/old old` (20 s), and the same on the tree under
  review with `new`. Compare with `--compare rec/old rec/new` and check the P4-5 pairs with `--pairs rec/new`.
  - On part 4 it PASSES: every single-weight row bitwise, optimizer runs included.
  - To rounding, only: both weights; the uniform layer's own sums; 7 `Jp_norm_sq` of a size-1 jet axis written out.
  - **Part 5 deletes `blocks_to_weight` and the old one-weight functions, which the `old` adapter does not need**:
    the `new` form calls only the two-weight API. So the record must still PASS bitwise on part 5's tree.
- `r9_data_sums.py --api new`: the oracle's two sums by loops, junk in the padding, and the helper's refusals
  (3,266 checks).
- `r9_batch_methods.py`: `take`, `check`, `data_metric`, `pack_batch`, the pytree, and the six re-exports (627
  checks). In part 5 the re-export check must still hold, with the four old names gone.
- `r9_red_textdiff.py`: a red list's outcome in a `-v` log, and each test's text against `282b46a9` with K1's renames
  normalized; `--files` covers every test of given files.
- `r9_sites_scan.py`, `r9_keep_check.py`: what `part4_sites.py` can miss. The TEXT section lists every line naming a
  deleted name, so it lists part 5's deletions once their names are added to its `DELETED` pattern.
- `r9_mutants.py`: R1 to R11 on the helper, the batch, the translation and the harness. Each patch's text must occur
  exactly once; refit any that part 5 moves.
- `r9_examples_compare.py` with `r9_examples_282b46a9/`: the 14 examples' printed outputs before K1. Wall-time lines
  are masked, but not the display's per-row seconds (`| 0.02s`); diff that one with the seconds masked.
- Scratch, `scratchpad/reviewer9/`, which may be cleared:
  - `old282/` and `v265/` (`v2026.5.0`), the archives;
  - `built2/`, part 4 as signed off;
  - `rec/`, the records; `ex_old/`, `ex_new/`, the examples' outputs;
  - `runs/suite_v.log.gz`, my `-v` suite of part 4.

**What part 5's review must establish:**
- The four old names (`data_metric`, `blocks_to_weight`, `derivative_weight_to_taylor_weight`,
  `prepare_derivative_data`) are deleted with their last callers:
  - `t3toolbox.fitting`'s re-exports, its `__all__` and its module list;
  - `jets`' "functions of one weight" paragraph;
  - the tests' uses, re-based, with no test left comparing the library with itself;
  - `tests/oracle_sweeps/oracle.py`'s one-weight helpers, if no caller is left;
  - `k1_sites.py` finds none left.
- `TestFrontendReach` updated to the new names.
- The one-line references in the six docstring-only modules (note §5.3).
- The pages' prose stays P19's; their doctests pass, each page run on its own.
- K1's full gate before the squash: suite `-v`, module doctests, quickstart, pages one by one, examples (against
  `282b46a9`'s outputs), Sphinx `-W`, the slow tier run serially, the battery `old` vs `new`, my record, the tally,
  the diff audit.

**Lessons:**
- Check a historical claim at its source. 2026.5.0 ran packed old-form probe data; only the branch refused it.
- A mutant that survives because every case sits where a factor is 1 (`k!` at order 0 or 1) is a gap in the tests,
  not an equivalent mutant: run the case where it is not 1.
- A rename that sends one kind of weight past a helper can leave that helper's branch for the other kind untested
  (`shared_over`).
- Start the long runs first, detached. A `-v` suite at `-n 2` takes 35 to 40 minutes here, and foreground waits are
  moved to the background after 3 minutes.

## Tenth reviewer: prepared for part 5 and for K1 whole (2026-12-01)

Reviewer 10 (Claude) takes part 5's review and K1's review as one change, before the squash. Oriented on the briefs,
`CLAUDE.md`, the plan whole, the notes §3d and §7 to §9, the design note whole, `prose_edits.md` §5 and §7, every part's
handover and review, `K_ARC_DECISIONS.md` (to 75). Traced `probe` / `probe_corewise_transpose` to the engine and
`_metric`; the batch, the oracle's helper, `pack_batch`, the frontend's batch handling and the translation; `jets`
whole. No suite run on the project environment. Part 5's prose and plan (`00cb767e`, decisions 76, 77) appeared while
I prepared; not yet read: the orchestrator sends them.

- **The plan of my review: `k1/REVIEWER10_PLAN.md`** (tools and their results on `ff31188e`; the public surface against
  the plan; findings F1 to F10 with `file:line`; my list of what K1 leaves to later slices; the gate, long runs first).
- **My tools, `k1/reviewer_tools/r10_*.py`:**
  - `r10_record_ext.py`: r9's gaps (`K = (2,)` at the oracle; a uniform corewise point; `d = 2`, `4`; jax x64 eager
    and jitted). `PASS` on `ff31188e` against `282b46a9`: 4,320 keys numpy, 510 jax.
  - `r10_surface.py`: the public surface per tree and its diff (records in `scratchpad/reviewer10/rec/`).
  - `r10_rule_table.py`: the rule of `y` and the weights through the engine, `check_data`, the batch's `check`, the
    oracle's sums-only path and the reference: 1,308 verdicts, all agree.
  - `r10_old_name_users.py`: every test scope naming one of the four, with the new names it uses too.
  - Also rerun: `r9_record.py` (PASS on `ff31188e`; its `new` adapter names none of the four).
- **Floor trial** (`tttt`, serial): all 58 modules import; every K1-changed file compiles; nine changed test files
  pass (207 tests: `test_jets`, `test_data_metric`, `test_least_squares_oracle`, `test_type_laws`,
  `test_oracle_data_space`, `test_block_sums`, `test_engine_data_space`, `test_sampling_definitions`,
  `test_dense_oracle`; about 5 min).
- Scratch: `scratchpad/reviewer10/` (`old282/`, `k1head/` archives; `rec/` records). Regenerate with
  `git archive <commit> t3toolbox tests examples | tar -x -C <dir>`.

### Reviewer 10: part 5's build review stopped at a clean point (2026-12-01, about 12:20 CT)

`K1_part5_REVIEW_r1.md`: **NOT YET, review incomplete. Only (c) is left: the floor runs of K1's 34 changed test files
on `tttt`.**
- **Established by my own runs, recorded in the review:**
  - the surface (only the four names removed since `ff31188e`);
  - the unit-by-unit comparison of the nine library modules;
  - the fold, bitwise in 216 cases;
  - `r9_record`, `r10_record_ext` and the rule table: PASS, and bitwise against `ff31188e`;
  - my mutant of the growth check, now dead;
  - audits (a) and (b), read;
  - the tally and the witness, read;
  - my `-v` suite: 1,898 passed, 90,624 subtests (log in `k1/reviewer_tools/r10_part5_suite_v.log.gz`);
  - the other gate steps, taken from the builder's logs after checking their times;
  - the `typ.Any` table, the page and the final list.
- **To finish:** run `scratchpad/reviewer10/floor.sh` detached (it reads `floor_files.txt` and runs on the snapshot
  `scratchpad/reviewer10/built/`, which is the built tree at 11:33; check that the working tree has not changed since
  with `git diff HEAD --stat`). Then turn the verdict into SIGN OFF if nothing fails for K1's own reasons. Findings 2
  and 3 are minor texts of the handover.

## K2 (reviewer of K2's design, 2026-12-01)

One reviewer took K2's design: pre-notes, then rounds 1 and 2.
- `k2/REVIEWER_PRENOTES.md`: my own first look, before the note.
- `K2_DESIGN_REVIEW_r1.md`: NOT YET, three should-fix; resolved and ruled (`K_ARC_DECISIONS.md` 85 to 87).
- `K2_DESIGN_REVIEW_r2.md`: NOT YET on one finding, R2-1. The member test refuses numpy scalars, which are the
  library's own apply and entries `z` at `W = ()`. The fix: accept `numbers.Number` and `np.generic` as 0-d values.

**My tools (`k2/reviewer_tools/`, run with `PYTHONPATH=<tree>`, current env and `tttt`):**

| tool | what it shows | last result (revised draft, round 2) |
|---|---|---|
| `k2_packers_dense.py [--api old] [--jax]` | the packers against index loops (values bitwise, padding `+0` by sign bit, `unpack(pack(v))`, canonical from junk), 21+ refusal rows, `form_of` on 19 containers, two of them traced | 4,916 checks; 1 row differs (`pack_vectors([np.float64]*3)`: `TypeError`, expected `ValueError`, R2-1) |
| `k2_under_jit.py` | every public function of `packing` traced with tracer arguments; eager jax returns jax | PASS |
| `k2_rule_table.py --full-checker 'check_{kind}_full_weight' [--form-error T]` | reviewer 10's cases through the six new checkers, plus form rows | 376, PASS |
| `k2_old_vs_new.py` | `TestCheckers`' tables, old checkers against new, type included, each row classed | 2 rows differ (the Python-float member, R2-1) |
| `k2_surface.py OUT.json` / `--diff A B` | the public surface (wraps `k1/reviewer_tools/r10_surface.py`) | exactly the new names; `ut3_operations`' two re-homed and their parameters renamed |
| `k2_import_graph.py <tree>` | `packing`'s imports and what it takes from `contractions`; acyclic; non-uniform -> uniform edges | PASS; 30 edges, unchanged |
| `today_packers.py` | today's packers on the edge cases (before K2) | reference only |

The prototype: `git archive 6229d101 t3toolbox tests | tar -x -C <dir>`, then
`python k2/proto_edit.py <dir>` (it copies `k2/packing_draft.py` in). Compare with `k2/proto_code_diff.txt`.

**What K2's build review must check first:**
1. R2-1's fix and its rows: the library's own `z` at `W = ()` passes `check_apply_data` and `check_entries_data`; a
   number full weight passes; non-numeric objects with a `.shape` are refused. Then my four tools, current and floor.
2. That `packing.py` is the draft pasted, by `diff`. The moved core's docstring is prose §2.4, not the draft's
   placeholder.
3. That the move is verbatim (a `diff` of the body against `jets.py` at `6229d101`). `r10_rule_table.py` gives
   1,308 PASS.
4. The grep: no `:py:` role names `ut3_operations.pack_vectors` or `unpack_vectors` (autoapi documents no re-export,
   and a broken role is silent under `-W`).
5. The suite `-v` tally against K1's last log. The only differences are the new tests and the three planned edits
   (the `jets` import pin; `test_sampling_definitions.py:2175`, `:2201`).
6. Sphinx `-W` with the re-export and `RaggedOrPacked`'s docstring: its first line must hold no colon, or napoleon
   renders it as a "Type" line.
7. The mutations of note §6.3, plus "member test dropped" and "numbers refused".
8. The floor: `tests/test_packing.py` and the edited files on `tttt`.

**Lessons:**
- Check the library's own outputs against a new checker: the gap R2-1 sat at `W = ()`, a shape no table used.
- A rule that tightens types should be run on scalars and 0-d values.

**Context:** about three quarters used after round 2. A fresh reviewer should take K2's build review, from this
section and the two design reviews.

## K2, second reviewer: prepared for the build (2026-12-01)

Reviewer 2 of K2 (Claude) takes K2's build review. Oriented on the briefs, `CLAUDE.md`, the plan, the note, the draft
(revised by the builder at about 14:00: B1 to B9 and R2-1 folded in), both design reviews, the build notes, decisions 84
to 90. **My plan: `k2/REVIEWER2_PLAN.md`** (tools and results, prepared findings F1 to F5, the order of the review).
- **My tools, `k2/reviewer_tools/r2_*.py`:** `r2_edges.py` (loops, refusals with types and messages, non-forms to
  every slot; 2,188 ok and 4 FAIL = F2 on the draft, current env and `tttt`), `r2_core_verbatim.py` (the move, byte
  for byte), `r2_message_witness.py` (1,159 outcomes; base vs draft: 0 differ), `r2_usage.py` (K3/K4/backend-user
  walks), `r2_raggedorpacked.py`, `r2_mutants.py` (15 mutants, texts checked against the draft).
- **Scratch** `scratchpad/k2_reviewer2/`: `base/`, `proto/`, `surf_base.json`, `wit_base.json` (keep the two JSONs;
  regenerate the trees with `git archive 6229d101 t3toolbox tests`).
- **Check first at the build:** F1 (`ut3_operations.py:207`'s relative `:py:func:`pack_vectors`` role, which links
  today and resolves to nothing after the move; the note's grep misses it), then the witness diff, then F2.
- **Lesson:** a grep for an old path misses a relative role; read the built HTML for the link.

### K2 design: signed off (round 3, 2026-12-01)

`K2_DESIGN_REVIEW_r3.md`: SIGN OFF. R2-1 is fixed by `_is_member`: arrays, plus `numbers.Number`, `np.number` and
`np.bool_`.

On revision 2, both environments:
- my four tools: `k2_packers_dense.py` 4,916, 0 failed; `k2_rule_table.py` 376; `k2_old_vs_new.py` PASS;
  `k2_under_jit.py` PASS;
- `r10_rule_table.py`: 1,308;
- the nine-file targeted run: 3 failed, exactly the planned edits, 141 passed.

The build review (the second reviewer) starts from the list at the end of that file. The table's "last result" column
above is round 2's. Only one nit is left: `np.bool_` is accepted by the member test but sits outside the core's
annotation.

### K2, second reviewer: build review round 1 (2026-12-01, about 17:20 CT)

`K2_REVIEW_r1.md`: **SIGN OFF**. Two minor findings and two nits: the public apply/entries checkers annotate `y` and
`full_weight` as `NDArray`, though they take numbers; P19's `xcat` line should be worded as a fix; and two nits. My suite
`-v` (1,939 passed; 0 nodes differ from the builder's), Sphinx `-W` (0 warnings), 16 of 16 of my mutants killed, the floor
runs, my message witness (1,159 outcomes, 0 differ) and all tools: PASS. `r2_core_verbatim.py` now expects a header
that differs in `value`'s annotation only (decision 92); it still prints FAIL for that, which is expected.

## K3 (reviewer of K3's design, 2026-12-01)

One reviewer took K3's design:
- the pre-notes (`k3/REVIEWER_PRENOTES.md`, written before the note);
- `K3_DESIGN_REVIEW_r1.md`: NOT YET. Its B1 (with no stack, nothing enforced one `W` or a non-bool index on the backend)
  was found by the builder too. Ruled in `K_ARC_DECISIONS.md` 96 to 98;
- `K3_DESIGN_REVIEW_r2.md`: **SIGN OFF**, with five minor findings folded into the build. Its §3 lists what part T's
  review and part A's review must check first. Read it before anything else.

**The parts (decision 98).** Part T comes first: the tests converted on the unchanged library of `569baaa6`. Part A
follows: the library.

**My tools (`k3/reviewer_tools/`).** Run them with `PYTHONPATH=<tree> /home/nick/miniconda3/envs/t3toolbox/bin/python -B`.

| tool | what it shows | last result |
|---|---|---|
| `k3_refusals.py --mode today\|k3 [--jax] [-v]` | every refusal K3 owes (type and the word the message must hold), every acceptance against the dense truth: frontend, backend faces, engine, reference, a uniform object to the ragged faces, the batch, `pack_batch`, the seam, the old call form, jax and `jit` | `proto1`: 295 / 300 PASS (the 3 deletions, C2's clause, 1 open row: `pack_batch` keeps a packed index, agreed) |
| `k3_dense_index.py --api old\|new [--jax]` | 27 index cases against an index loop and numpy's `T[idx]` (SAME / CAVEAT / SUBSET / BOTH-REFUSE / WRONG); `v.entries`, the ambient transpose, the adjoint pairs, a stacked `x`, `d = 1`, `jit` | today `--api old`: 1 WRONG (Python bools read as 1); `proto1 --api new --jax`: PASS |
| `k3_values_witness.py OUT --form old\|new`, `--diff` | 134 exact-byte records of every entries entry point (`W`, `C`, `K`, negatives; engine outputs; reference; batch; oracle ragged and through `pack_batch`; the old call form; probe/apply control) | the bar for part A: `--form new` on the build against `records_569baaa6/values_witness_old_form.json`, 0 differences (`proto1`: 0) |
| `k3_scan.py ROOT [--json] [--list CLASS]` | static scan: entries-index calls classed (array / seq / unknown / kind-variable), the old checkers' references, shape reads off containers | record `records_569baaa6/scan.json.gz` |
| `k3_witness.py` (pytest plugin, `-p k3_witness`, `K3_WITNESS=<out>`), `summarize <out> [--nodes]` | the form and layer of every entries index at the chokepoints, per node | **loses its wrappers under xdist partway** (saw 100 of 215 red nodes): run it at `-n 0`, per file. It makes `TestFrontendReach`'s identity check fail (it wraps `index_to_one_hot`): an artifact |
| `k3_conversion_audit.py BASE NEW [--files] [--show]` | per test: assertion, `subTest`, literal-case and `assertRaises` counts before and after; per changed line, the container-normalized comparison | self-tested on a synthetic diff |
| `k3_mutants.py TREE SCRATCH --tests ...` / `--compare A B [--rename]` | `SHARED` M1 to M6, mutants of code K3 leaves alone, run on two trees with the kill sets compared node by node; `K3_MUTANTS` to fill from the built text | validated on one file; **part T's key evidence** (the same library, so a lost kill is the conversion's) |

Also still useful:
- `k2/reviewer_tools/k2_old_vs_new.py`: maps the 145 rows of `TestCheckers` to `packing`'s checkers. PASS today.
- `r2_usage.py`: the batch's `check` composed of `packing`'s checkers, 172 cases.
- `k2_surface.py`.

**Scratch trees worth rebuilding** (`scratchpad/k3_reviewer/`, may be cleared):
- `proto1/`: `git archive 569baaa6 t3toolbox tests examples pyproject.toml`, then `k3/proto_edit.py` and
  `k3/proto_edit_r1.py`;
- `trees/base/`: `git archive 569baaa6 t3toolbox tests`;
- `v265/`: `git archive v2026.5.0 t3toolbox`;
- `wit_old.json`: the same as the kept record.

**Facts worth knowing:**
- Today the library already takes a tuple index everywhere but the batch's `check` and `take`. That is why part T can
  run on the old library.
- `einsum` (numpy and jax) broadcasts a size-1 labelled axis. That is why B1 mattered.
- The prototype's `take` uses `np.asarray` per member and fails under `jit` on a list member (minor 1 of round 2).
- 2026.5.0 refused a ragged face on a uniform point (`too many values to unpack`) and an old-form tuple index
  (`AttributeError`).

**Context:** about 90% used at the sign-off. A fresh reviewer takes the build review.

## K3, second reviewer: prepared for the build (2026-12-01)

Reviewer 2 of K3 (Claude) takes K3's build review, part T then part A. Oriented on the briefs, `CLAUDE.md`, the plan,
the notes, decisions to 98, the note (revision 1), the prose, the design reviews r1 and r2, the response, the build
notes, the prenotes and the first reviewer's tools. **My plan: `k3/REVIEWER2_PLAN.md`** (the tools and what each
showed, how part T is shown not to weaken a test, part A's checks, findings F1 to F6, the order of each review).
- **My tools, `k3/reviewer_tools/r2_*.py`:** `r2_witness.py` (the plugin, fixed: it records every node under xdist and
  hashes the values computed at 14 chokepoints, so two runs compare node by node), `r2_tally.py` (two `-v` logs by node
  and subtest label), `r2_astdiff.py` (test files unit by unit on the AST, containers normalized, exception types
  kept), `r2_mutants.py` (sample-order mutants of the entries path plus M1 to M6, on node lists, kill sets compared),
  `r2_partA.py` (the §0 table word for word, the member matrix of 16 paths x 27 cases, the batch's readers on both
  forms, the 18 faces), `r2_released.py` (§3.12 with value hashes), `r2_surface.py`.
- **Why the first witness lost records:** `json.dumps` raised in `pytest_unconfigure` on the batch tests that pass an
  array as the kind; each worker lost every later record. Not reloads.
- **Not yet run, and needed first:** R0, the suite on base with `K3W_VALUES=1 -p r2_witness` (about 35 to 40 min), the
  anchor of part T's value comparison. Scratch: `scratchpad/k3_reviewer2/` (`base/`, `proto/`, `v265/`, `rec/`).
- **New findings for the build** (not in the design reviews): an empty index leaks an `IndexError` on twelve backend
  paths (the reader runs before the count); `t3_entries_ambient_transpose` silently drops a `d + 1`-th member (today
  too); §3.12 misses the bool row and is wrong on the nested-list old form; two stale "checkers of jets" texts in
  `sampling_variables.py` (`:1118`, `:1816`).

## K3, third reviewer (2026-12-01)

Reviewer 3 of K3 (Claude) reviewed part A's texts, and will review part A's build. Reviewer 2 keeps to part T.

**Round 1: `K3_partA_TEXTS_REVIEW_r1.md`, NOT YET.** No blocking finding; seven should-fix, three of them for the
orchestrator:
- **S1:** `README.md:74` shows `x.entries(np.array([3, 1, 2]))`; the README is also the PyPI page.
- **S2:** R3's words are unreachable on the backend paths, because each member is converted before the reader.
- **S3:** 11 of the 16 index signature lines do not fit 120 columns as written.
- **S4:** D5 lets a bool packed index through a uniform entries fit, silently.
- **S5:** the ragged index is annotated two ways.
- **S6:** autoapi renders each function on its own page, so D20's module paragraph does not reach it.
- **S7:** two docstrings name design rows.

P1 was measured: 5 subtests of `test_sampling_definitions` change type, and nothing relies on the reference accepting
one array.

**My plan for the build: `k3/REVIEWER3_PLAN.md`.** My tools are in `k3/reviewer_tools/`:
- `r3_texts.py`: each prose block present in a tree, word for word; validated on base;
- `r3_attack.py`: the docstrings' claims and the inherited tools' gaps; it prints, it does not judge.

**Scratch** is `scratchpad/k3_reviewer3/` (`base`, `proto`, `proto_p1`, `v265`, `attack_proto.txt`, `tools/`).

**Facts worth knowing:**
- autoapi has `autoapi_own_page_level = 'method'` (`docs/conf.py:48`): one page per function, with no module
  docstring on it.
- On this branch the uniform engine reads a bool index as 0 and 1 (`ut3_entries`); in 2026.5.0 it was an `IndexError`.
- `ut3_entries` takes a tuple index and packs it.
- Reviewer 2's `r2_partA.py` expects K2's words for a tuple apply `y` given through the batch; there the outer checker
  answers first, so that row is the tool's expectation, not a finding.

**Context:** about two thirds used after round 1.

### Reviewer 3: part A's texts signed off (round 2, 2026-12-01)

`K3_partA_TEXTS_REVIEW_r2.md`: **SIGN OFF**. Two minors are folded into the build:
- M-1: `-W` does not check `See Also` names; `docs/conf.py` has no `nitpicky`.
- M-2: plan step 3's expected red is not exact. It misses `test_packing`'s D12 scan test and lists the step-4
  refusal rows as red after step 3.

The §3 of that file lists what the builder must not get wrong, in order of risk.

**For the build review:**
- the prototype is now `scratchpad/k3_reviewer3/proto3/` (revision 3); `attack_proto3.txt` is its attack output;
- `r2_partA.py`'s regexes for E1, E2, E5 and A4 predate M1, M2 and M10: update them before using the tool.

Context after round 2: about 85% used. **A successor should prepare part A's build review** from `k3/REVIEWER3_PLAN.md`
and the two text reviews.

## K3, fourth reviewer: prepared for part A's build (2026-12-01)

Reviewer 4 of K3 (Claude) takes part A's build review from reviewer 3. **My plan: `k3/REVIEWER4_PLAN.md`** (the long
runs in order; the six risks of the texts review, each with its check; what the inherited tools miss and my tools for
it; the order of the review; findings F1 to F3).

**My tools (`k3/reviewer_tools/r4_*.py`), each validated on base and on the prototype:**

| tool | what it shows | on the prototype |
|---|---|---|
| `r4_partA.py [--jax]` | `r2_partA.py` brought to the signed-off §0: E1, E2, E5, A4 regexes fixed; K2 reached through the oracle's sums; rows A5, A6, D3, D2b, R0, B0, R1u, A7, A8, E4 (full weight), R3 on every path; section E (a bool beside integers on each layer, printed) | 223 ok, 6 failed: the prototype's placeholders only |
| `r4_scope.py BASE BUILD` | every changed library line by unit against the design's allowlist (NAMED, MAYBE, UNNAMED, MISSING); lines over 120 columns; the alignment of every changed signature | the prototype's guards UNNAMED, as they should be |
| `r4_inline.py TREE` | the prose's 35 inline `"before" becomes "after"` pairs (`r3_texts.py` reads fenced blocks only) | base: 26 TODO, 3 BEFORE-STAYS, 6 NEITHER (read by hand) |
| `r4_unchanged.py OUT [--jax]`, `--diff` | the probe and apply kinds at every public name, bitwise | 268 numpy rows, 244 jax; base vs prototype 0 differ |
| `r4_mutants.py list|run` | mutants found in the built text by pattern (reader dropped or its return ignored, at every site; the count after the reader; R1u admitting bool; a wrong twin; `take`; the engine's form check; the reference's dtype rule), plus a `HAND` list | finds 21 on the prototype; the runner checked on two |
| `r4_docs.py HTML [--base HTML]` | the 18 See Also links resolved to the twin's page; new unresolved references; the rendered index signatures; the pages | run on the August build in `docs/_build/html` |
| `r4_testscan.py OLD NEW` | per new or changed test: bare `assertRaises`, oracle vs under-test calls, CIRCULAR? flags, counts | a reading aid |

**Scratch:** `scratchpad/k3_reviewer4/` (`base/`, `proto/`, `v265/`, `out/` with every tool's record on base and
proto: `attack_proto.txt`, `rel_*.txt`, `unch_*.json`, `msg_*.json`, `inline_base.txt`, `r4_partA_proto.txt`).

**Found while preparing:** F1, a bool beside integers (`(True, 0, 1)`) is still read as 1 by `ux.entries` and
`ut3_entries`: R1u reads the dtype of `np.asarray(index)`, which numpy promotes to an integer. Not K3's regression
(2026.5.0 ran it). K4 and K5 close it; R1u's docstring claims more than the check does. F2, prose §3's `_index_member`
signature has its first comment one column off. F3, Sphinx `-W` at zero warnings still leaves unresolved names in
the HTML, so the docs check compares base with build.

**Context:** about three quarters used after the preparation.

### K3, second reviewer: part T reviewed (2026-12-02, about 02:15 CT)

`K3_partT_REVIEW_r1.md`: **SIGN OFF**.
- **What it rests on:**
  - R0 (base) and R1 (part T), each a full `-v` suite with `r2_witness.py` and value hashing: 1,945 nodes recorded
    on each.
  - The tally by label: 1,945 SAME.
  - The values: 352,008 hashes, 0 differ.
  - Six mutants on both trees: kill sets identical.
  - The AST diff: no assertion, case or exception type lost.
- **Logs:** `k3/reviewer_tools/r2_R0_base_suite_v.log.gz` and `r2_R1_partT_suite_v.log.gz`. The witness records and
  the mutant JSONs are in `scratchpad/k3_reviewer2/runs/`, `mut_*`.
- **Finding 1 (should fix, the left list only):** three nodes build an entries batch from an array that part A would
  read as packed, so they would stay green while testing something else: `TestTake`, `TestSharedData`, `TestPacking`.
- **Finding 2, for part A:** the oracle's sums-only path on a ragged frame accepts a packed index.
- **For part A's review:** R1 is the reference for "nothing moved". Run part A's suite with the plugin and compare
  the values node by node against R1 on every node whose test is unchanged between T and A. `r2_witness.py`'s `_load`
  now reads only the `.gw*` and `.main` files of a prefix. Refit `r2_mutants.py`'s part-A slot from the built text.

## K3, fifth reviewer: prepared for part A's build (2026-12-02)

Reviewer 5 of K3 (Claude) takes part A's build review from reviewer 4. **My plan: `k3/REVIEWER5_PLAN.md`** (what I add
to `REVIEWER4_PLAN.md`, which stands; findings 1 to 5 of my preparation).

**My tools (`k3/reviewer_tools/r5_*.py`), each validated on my snapshot build:**

| tool | what it shows | on my snapshot (steps of ~02:00, mid revision 6) |
|---|---|---|
| `r5_partA_extra.py [-v]` | the rows r4_partA lacks: H (decision 107, every held slot x kind x point/frame, count checked against the engine's own value), F (110 (b), no "0 arrays"), O (111, one rule for `'f'` / `'y_block_sumsq'` / `'f_resolution'`), M (a bool-and-int member list, printed) | 115 ok, 10 failed: O only, as expected before §5.7 (h) |
| `r5_mutants.py list\|run` | 12 hand mutants neither r4_mutants nor mutants6 makes (110 (b), take's reader, 107's words, A7, A8, D1, A2/A3, A5, E4, R1u under jit); clean run first, killers by node | 12 FOUND; `_sample_shape` back to `()` SURVIVES `TestTheRefusals` |
| `r5_compare.py RT RA ROOT_T ROOT_A` | the witness values node by node, split UNCHANGED / CHANGED test (function, class, module top level, helper modules) | R1 vs R1: PASS; a perturbed hash reported |

**Scratch:** `scratchpad/k3_reviewer5/` (`base/` = `c63e7886`, `build/`, `impl/k3/` the step snapshot, `out/`,
`runs/R1.*` copied from reviewer 2's scratch: the reference values of part T).

### Reviewer 5: part A's build reviewed (2026-12-02)

`K3_partA_REVIEW_r1.md`: **SIGN OFF**. There is no blocking or should-fix finding.
- **Findings 1 and 2 are for the orchestrator:** the numpy 1.22 rows of the refusal table, and the page line about how
  numpy reads a list.
- **Five minors (3 to 7):** two private `_require_ragged_sample`s; the `np.ix_` comment; the handover's surface and
  tally claims; `fitting_and_optimization.md:125` for P19; the release-form class being relative.

**For a successor:**
- **`r4_mutants.py`'s own runner misses kills of subtest-based tests.** It reads `^FAILED` only, and unittest
  subtests print `SUBFAILED(...)`. Run r4's mutants with `r5_mutants.py run TREE SCRATCH --from-r4`.
- **New tools:**
  - `r5_attribute.py`: for each prose block `r3_texts.py` marks absent, the closest passage and the words that differ.
  - `r5_compare.py`: part T's values against part A's.
- **Records:** in `scratchpad/k3_reviewer5/`: `runs/RA.*` (part A's witness values, the `-v` log), `out/`, `gate/`,
  `slow/`, `floor/`.

## K4 (reviewer of K4's design, 2026-12-02)

- `k4/REVIEWER_PRENOTES.md` (my first look, before the note); `K4_DESIGN_REVIEW_r1.md`: **NOT YET**, F1 blocking (the
  translation refuses an old packed sample / `(ww, pp)` / `val_sample` on a uniform start, which 2026.5.0 ran), F2 to F7
  and F14 should-fix, F8 to F13 minor. Round 2 checks F1 first (rerun `k4_released_rows.py` on the revised prototype:
  the four "old newton_cg ... packed" rows OK, and the pins), then F5, F6 (`proto_scripts/proto_late.py`,
  `proto_eval_shape.py`), F4 (`proto_checks.py`).
- **Tools** (`k4/reviewer_tools/`, run with `PYTHONPATH=<tree> .../t3toolbox/bin/python -B`): `k4_scan.py`,
  `k4_witness.py` (pytest plugin and doctest runner; **its batch-tier reader was a frame off in R0, fixed after**: the
  tiers in R0's records are unreliable, the other classes are right), `k4_released_rows.py` (73 + 16 rows; records on
  `v2026.5.0`, today and the prototype), `k4_refusals.py` (219 rows), `k4_frontend_check.py --mode k4 --junk ...`,
  `k4_jit_cache.py --mode k4`, `k4_values_record.py` (105 arrays; `--form bare` vs `today` bitwise on `2b4965ae`: the
  base for part T's values, normalized to real modes, F7). Records: `records_2b4965ae/`.
- **Scratch** `scratchpad/k4_reviewer/`: `proto/` (rebuild: `git archive 2b4965ae t3toolbox tests examples docs
  pyproject.toml README.md | tar -x -C proto; python3 k4/proto_edit.py proto`), `v265/` (`git archive v2026.5.0
  t3toolbox`), `wit/R0/` (R0's per-node records: `r0.gw0`, `r0.gw1`), `out/`.
- Context after round 1: about 80% used. A fresh reviewer should take round 2 from this section and the review.

## K4, second reviewer (2026-12-02, from about 23:00 CT)

Reviewer 2 of K4 (Claude) takes round 2 of the design review, then the first built part. **My plan:
`k4/REVIEWER2_PLAN.md`** (what each tool showed on the prototype, the order of round 2, findings P-1 to P-6 of my
preparation).
- **My tools (`k4/reviewer_tools/r2_*`):**
  - `r2_old_pins.py record OUT.npz` / `diff A B`: 35 old-form rows (every sample form, `(ww, pp)` mixed, `val_sample`
    packed, a start padded to `N = 8`, a ragged start, the four optimizers), the fitted dense tensor per row.
    **`r2_pins_v265.npz` is 2026.5.0's record**: diff any K4 tree against it. Prototype: every row that ran in
    2026.5.0 SAME (< 1e-10) but adam; base vs prototype bitwise.
  - `r2_fresh.py [-v]`: `PackedVectors` as a value (numpy-int sizes, pickle, copy, repr, no array protocol), jax (grad,
    vmap, `eval_shape` of every kind), numpy/jax mixed, result types, the batch's `unpack()` laws (20 rows), `LocalModel`.
    Its record on the prototype: `r2_fresh_proto_r1.txt` (one FAIL, P-4, expected).
  - `r2_masked_scan.py ROOT`: static candidates for F14 (58 on base), to hold against the implementer's shim list.
  - `r2_adam_check.py OUT.npz`: P-5 (adam on the manifold differs from 2026.5.0 by about 5e-4 after 2 to 4 steps, on
    base too; not K4's).
- **Scratch:** `scratchpad/k4_reviewer2/` (`proto/` = `git archive HEAD` + `proto_edit.py`, `_r1.py`, `_r2.py`; `base/`,
  `v265/`, `out/`).
- Round 1's tools still hold (`k4_refusals.py` 213 / 219 on the prototype, the 6 explained in my plan's §1).

### K4, second reviewer: round 2 (2026-12-02 night)

`K4_DESIGN_REVIEW_r2.md`: **NOT YET**, on two small should-fix findings:
- S1: `pack()` with `N=None` on a probe batch of `y` or a full weight only still reaches `pack_batch`'s raw
  `IndexError`;
- S2: `PackedVectors.allclose` returns a Python `bool` and is not traceable, and its test's oracle `np.allclose` is
  another criterion.

Five minors (M1 to M5). Round 1's findings and my P-1 to P-6 are resolved, apart from S1's remainder of P-1.
- **Round 3 is quick:** S1's row, S2's return type and oracle, the minors' sentences. Rebuild the prototype with every
  `proto_edit*.py` plus `prose4_apply.py TREE --proto`, then rerun `r2_old_pins.py` (diff against `r2_pins_v265.npz`)
  and `r2_fresh.py` (record `r2_fresh_proto_r3.txt`).
- **Part A's build review:** the order is in the review's §6. Part A's own `-v` red-list run comes first.
- Context after round 2: about 85% used. A fresh reviewer should take part A's build.

### K4, second reviewer: design signed off (round 3, 2026-12-02 night); for the fresh reviewer of part A's build

`K4_DESIGN_REVIEW_r3.md`: **SIGN OFF**, with no new finding. S1, S2 and M1 to M5 of round 2 are resolved.
- **Adam:** P-5 is explained (decision 123, `ADAM_MANIFOLD_INVESTIGATION.md`), and K4 pins no adam-on-manifold number.
  In `r2_old_pins.py` diffs the three adam rows always show `DIFF 6.7e-4` against 2026.5.0: expected, not a
  regression.
- **Part A's build review, in order** (the r3 review's §3):
  1. A's `-v` red-list run against the base, node by node;
  2. the batch's laws, B7 / B7u / B7n, S1's two batches, `allclose` (0-d, `jit`, junk);
  3. the interim docstrings (M1) true of A's tree;
  4. `r2_fresh.py` and `k4_frontend_check.py --mode k4`;
  5. `k4_released_rows.py` on A's tree: 0 changes against the base (nothing of part R in A).
- **The prototype to compare with:** `git archive HEAD` plus `k4/proto_edit.py`, `_r1`, `_r2`, `_r3`, `_r4`, then
  `k4/prose4_apply.py TREE --proto`. Records on it: `reviewer_tools/r2_fresh_proto_r4.txt`; module doctests 338 passed.
  `drafts/doc_packed_vectors.txt` fails 2 examples only because of its closing `"""` (a draft artifact).
- **Scratch:** `scratchpad/k4_reviewer2/` (`p4/` the prototype, `base/`, `v265/`, `out/`). It may be cleared.
- Context: about 90% used. **A fresh reviewer takes part A's build.**

## K4, third reviewer: prepared for part A's build (2026-12-03)

Reviewer 3 of K4 (Claude) takes part A's build review. **My plan: `k4/REVIEWER3_PLAN.md`** (the bar, the order of the
long runs, my checks of the new code, the texts, N-1 to N-3 of my preparation).
- **My tools (`k4/reviewer_tools/r3_*`), each run on base, the prototype and a snapshot of steps A1 + A2:**
  - `r3_partA.py [-v] [--only P,J,Q,B,U,E]`: my own checks of part A's code, written from the design; catches each of
    the 16 A-mutants. A row written `cond or 'detail'` FAILs with the detail; INFO only for `('INFO', text)`.
  - `r3_scope.py BASE BUILD`: K3's `r4_scope` with part A's allowlist.
  - `r3_texts.py BASE BUILD [-v]`: prose blocks against part A's expectation; the 13 interim sentences; the docstrings
    part A must not touch; the end-state sentences to read.
  - `r3_surface.py record|diff|imports`: the public surface and privates; the import edges (new violations only).
  - `r3_reldiff.py`: two `k4_released_rows.py --json` records row by row (base vs A: same 73, changed 0 expected).
  - `r3_mutants.py list|run`: 16 mutants of the class and the methods, and 11 of the batch and `prepare_batch` marked
    REFIT, run by K3's `r5_mutants.py` (counts `SUBFAILED`), each with its expected killer class.
- **The base `-v` log for the tally:** `k3/partA_after_review_suite_v.log.gz` (13439805's run, committed with it).
- **Scratch:** `scratchpad/k4_reviewer3/` (`base/`, `proto/`, `v265/`, `snap/`, `out/` with the base's records:
  `val_base_today.npz`, `rel_base.json`, `pins_base.npz`, `surf_base.json`).
- Part A reached the working tree while I prepared (decision 126: a closer applies the scripts and makes the long
  runs). Nothing of mine is running. Context after the preparation: about 55% used.

### K4, third reviewer: part A's build reviewed, round 1 (2026-12-03)

`K4_partA_REVIEW_r1.md`: **NOT YET** on two small should-fix findings: (1) `_rebuilt`'s broad rule returns malformed
objects from a user's `tree_map` (shapes, lists, strings): the narrow rule (`type(leaf) is object` plus jax 0.10's
`PytreeLeaf`) recommended, measured on both jax generations; (2) no test pins F5 (a packed batch checked at entry):
mutant `E-PACKED-UNCHECKED` survives. Minors 3 to 6, 8. Everything else holds: my `-v` suite 1,970 passed, tally SAME
1,952 + NEW 24; values 105 bitwise both forms; released rows changed 0; pins equal; scope 0 UNNAMED; gate green.
Round 2 is short (the review's §4); my `-v` log is `k4/reviewer_tools/r3_partA_suite_v.log.gz`. Context: about 90%
used: **a fresh reviewer should take round 2** from the review's §4.

## K4, fourth reviewer: prepared for part T (2026-12-03)

Reviewer 4 of K4 (Claude) takes part T's review (and part R's, if context allows). **My plan: `k4/REVIEWER4_PLAN.md`**
(the bar (a) to (g) and the tool for each; the runs in order; the witness's rule and its validation; the mutants;
six questions from reading the scripts; part R's first look).
- **My tools (`k4/reviewer_tools/r4_*`):**
  - `r4_witness.py` (pytest plugin, `R4W=<prefix>`; `compare A B`; `forms R --left LIST`): values normalized to the
    real modes (a per-mode object read as the packed array the engine works on, padding zeroed by the mode sizes, the
    raw array hashed beside: SAME / PADDING-ONLY / DIFFER), at the engine, the 19 uniform methods, `prepare_batch`'s
    return, the unscale function, `query`, the reference; the forms reaching the uniform frontend (`via` test /
    translation / lib); the exceptions the engine, `prepare_batch`, `_require_packed` raise. **It seeds the global RNGs
    by node id** (some tests draw unseeded: measured on `test_same_frame_guard`); both runs of a comparison need it.
    Validated: 11 nodes base vs T SAME; four wrong conversions that still pass: DIFFER x3, PADDING-ONLY x1.
  - `r4_astdiff.py OLD NEW`: K3's `r2_astdiff` with K4's containers normalized (`PackedVectors.pack/(...)`, `.unpack()`,
    `batch.pack(...)`, `frontend_batch`, `pack_index`, the harness wrappers). On the scratch build: 1,261 EQUAL, 32
    MECHANICAL, 29 OTHER (mostly a new local `pw = ...`), 10 NEW (helpers, imports), 0 GONE; one FEWER (question 4).
  - `r4_mutants.py list|run A T SCR [--reach PA,PT]|compare SCR`: 15 mutants (7 common, 6 new, 2 removed), each run on
    the nodes the witness saw reach its site, on A's and T's tests over the same library; `compare` flags a lost kill
    on a kept path. All FOUND on `HEAD`; the runner validated on 2 nodes.
- **Scratch:** `scratchpad/k4_reviewer4/` (`base/` = `git archive HEAD`; `T/` = the 15 T steps from `HEAD` via
  `remake.sh`; `out/partT.diff`, `out/astdiff_T.txt`; `rec/` the validation records; `run_nodes.sh TREE PREFIX NODES`).
- **Found while preparing:** the O2 sweep (`sweep_models.py:161`) reads a uniform probe model's `jacobian` as a bare
  array; part R's wrapping turns `TestO2ModelOracleSweep::test_full_sweep` red; not on the left list (the shim does not
  model the wrapping). The left list was made on the changed files only, not the suite.
- **Not run yet (waiting for the handover):** R0, R1 (full suite `-v -n 2` with the witness, A and T), the mutants,
  the slow node. Nothing of mine is running.

### K4, fourth reviewer: part T reviewed (2026-12-03)

`K4_partT_REVIEW_r1.md`: **SIGN OFF**, four minors.
- **What it rests on:**
  - R0 (part A's tests) and R1 (part T's), full `-v -n 2` with `r4_witness.py`: 1,971 passed and 92,043 subtests each.
  - The tally by label: 1,977 SAME.
  - The values: 1,976 SAME, 0 PADDING-ONLY, 1 DIFFER (the masked node, by design).
  - Forms on R1: 11 nodes, all listed; the other 2 of the 13 explained, and the O2 sweep confirmed by a patched run.
  - 15 mutants: no lost kill on a kept path.
  - The slow node: SAME.
- **Logs:** `k4/reviewer_tools/r4_R0_partA_suite_v.log.gz`, `r4_R1_partT_suite_v.log.gz`.
- **Records:** in `scratchpad/k4_reviewer4/`: `runs/R0.gw*`, `R1.gw*`, `S0.main`, `S1.main`; `mut/`.
- **R1 is the reference for part R's values:** compare R's run with the witness against `runs/R1`, after mapping the
  renamed nodes (review §8).
- **Part R's first checks** are the review's §8.

## K4, fifth reviewer: prepared for part R (2026-12-03)

Reviewer 5 of K4 (Claude) takes part R's review and K4's as a whole. **My plan: `k4/REVIEWER5_PLAN.md`** (what each
tool shows on my copy of part R; the order of the runs; the bar; Q1 to Q6 of my preparation; K4 as a whole).
- **My tools (`k4/reviewer_tools/r5_*`):**
  - `r5_refusals.py`: prose §0 as the contract, 295 rows (every U/I/U7 site, E1 to E5 at each entry, B7n, T1 to T4,
    O5a to O5d, the order rows, FIX rows that run the fix each message names). Part R copy 295 PASS (also on `tttt`);
    part T's tree 104 PASS / 191 FAIL.
  - `r5_scope.py BASE BUILD`: K3's `r4_scope` with part R's allowlist (written from the note and the prose).
  - `r5_witness.py` (pytest plugin `-p r5_witness`, `R4W=<prefix>`): reviewer 4's witness plus the raises of
    `_require_index_array`, `_require_no_edge`, `_old_sample_ragged`; `compare A B --map r5_node_map.txt` (values, then
    the RAISED sets node by node); `refused B`. Validated against reviewer 4's R1 records (part T, 28 nodes SAME).
  - `r5_node_map.txt`: the R-D9 renames (part T's node → part R's).
  - `r5_mutants.py list|run TREE SCRATCH [-n N]`: 41 mutants (28 refusals dropped one site at a time, generated from
    the tree; 13 of order, the translation's `N`, the LocalModel, E4 on a padded point, adam's words), K3's runner.
  - `r5_q1_repro.py`: Q1's reproduction (the old call form's error words on a uniform start).
- **Scratch:** `scratchpad/k4_reviewer5/` (`R/` my copy of part R by `remake.sh`; `T/` = `git archive HEAD`; `v265/`;
  `out/` the records: `rel_*.json`, `pins_R.npz`, `surf_*.json`, `refusals_R.txt`, `fresh_R.txt`; `wit/` the
  validation records; `mut/` the runner's copy). Reviewer 4's records `scratchpad/k4_reviewer4/runs/R1.gw*` are the
  reference for values.
- Nothing of mine is running. Context after the preparation: about 65% used.

### K4, fifth reviewer: part R's review stopped unfinished (2026-12-03)

`K4_partR_REVIEW_r1.md`: **NOT YET, because unfinished**; no finding against the build. Done: the reproduction, the
295 refusal rows, the released rows, the old-form pins, Q1 to Q5 (R6), the scope, the texts (normalized for R7), the
adam texts, the entries passage. Not done: the suite with the witness (killed at about 40%; rerun it), the gate's
other steps with the HTML, the 41 + 28 mutants, the slow tier, the floor. The review's §3 gives the order. My remade
final tree is `scratchpad/k4_reviewer5/R/`; the mapped R1 log is `runs/R1_mapped_v.log`. Nothing is running.

### K4, sixth reviewer: part R's review, round 2, stopped before the slow tier and the floor (2026-12-03)

`K4_partR_REVIEW_r2.md`: **NOT YET.** Done on a fresh remake of part R: the suite with `r5_witness` (1,991 passed,
92,293 subtests, the handover's numbers; log `k4/reviewer_tools/r6_partR_suite_v.log.gz`); the tally against R1
mapped (4 CASES-DIFFER, all explained); the values (1,965 SAME, 0 PADDING-ONLY, 12 DIFFER: 10 converted nodes, 2 from
R-D6); the raised sets; the forms (14 nodes, all refusal tests); the gate's other steps (all green) and the built
HTML (new tool `k4/reviewer_tools/r6_links.py`: R7's references all link to the right class); 41 + 28 mutants (one
survivor, `ORDER-VAL-KIND-FIRST`: finding 1, a missing test row); `r5_refusals.py` 295 PASS and the entries page's
doctest on the final tree. **Owed:** the slow tier (stopped at about 10 minutes when I had to hand back) and the
floor (`scratchpad/k4_reviewer6/floor.sh`, not run); the fix's mutant rerun. My records: `scratchpad/k4_reviewer6/`
(`runs/R6.gw*` the witness's records, `out/` the reports); my copy `R/` deleted (remake it). Nothing is running.

## K5 (reviewer of K5's design, 2026-12-03)

- **Where things stand:** `k5/REVIEWER_PRENOTES.md` is my first look, written before the design note.
  `K5_DESIGN_REVIEW_r1.md`: NOT YET on four should-fix findings, F1 to F4. `K5_DESIGN_REVIEW_r2.md`: **SIGN OFF**.
  Its last section says what each part's build review checks first (T, S, R).
- **The lesson, again, for whoever takes the build reviews: start your first long run before you read.** At part T,
  that run is the suite `-v -n 2` with `k5_ragged_witness` and K4's `r5_witness`. Wait on a run's records file or its
  PID, never with `pgrep -f` from a shell whose command line holds the pattern (I nearly did).
- **My tools** (`k5/reviewer_tools/`; run with `PYTHONPATH=<tree>[:<this dir>] .../t3toolbox/bin/python -B`). Every
  tool passes packed arrays only, so it runs on both trees.
  - `k5_common.py`: builds each uniform object from a ragged one by its own `np.pad`, so the real region is known
    without the engine's masks.
  - `k5_junk_matrix.py [--out F.json] [--only engine,held,cast,twins,oracle,unscale]`: 1,857 rows, about 60 s. Junk
    (`1e3`, `inf`, `nan`) in every padding, input by input and axis by axis; each output judged real `ok`/`rnd`/`CHG`/`NF`
    and padding `z`/`NZ`/`NF`. Today's tree: clean rows engine 150 / 444, held 148 / 444, twins 292 / 822, oracle
    28 / 84, unscale 3 / 27, cast 0 / 8. The r2 prototype: every block clean, the cast block's four `'w'` rows apart
    (D2's choice: the echo keeps its own dtype).
  - `k5_values.py record OUT.npz` / `compare A B [-v]`: 550 arrays (the engine, the twins, `query`, unscale; two
    seeds), classed bitwise / signed zeros only / rounding / differ. r2 against today: 530, 12, 8 (exactly `f`, and
    `query`'s `f` and `f_resolution`), 0. Today's record is `records_b7f54141/values_b7f54141.npz`.
  - `k5_refusals.py [-v]`: 58 expected refusals and 7 acceptances. Today 11 pass; r2 64 (only U10, the designed S1,
    is not in the prototype). The rows' regexes are mine; the prose's §0 table is the contract for the exact words.
  - `k5_released.py record OUT.json` / `diff A B`: the released rows. Records: `records_b7f54141/rel_v265.json` (made
    on `git archive v2026.5.0 t3toolbox`) and `rel_head.json`. R24, B3 and B4 are the released silent case: a ragged
    sample of the wrong widths, packed without a check. On r2 it is refused.
  - `k5_program_size.py [--ds 3,5] [--Ws 5,11]`: compiled instruction counts. `W = 3` is a poor point. The traced count
    must recurse into sub-jaxprs (the note's `gate_program_size.py --jaxpr` now does). The note's gate holds on the
    floor's jax (0 of 16 grow).
  - `k5_scan.py ROOT [--detail]`: A, references to the deleted names (`--detail` gives file:line); B to E, container
    reads, packing inside the backend, masking and reductions, per-mode loops.
  - `k5_ragged_witness.py`: a pytest plugin (`K5W=<prefix> PYTHONPATH=<tree>:<tools> ... -p k5_ragged_witness`;
    `report <prefix>`), flushing per test. Run on 7 files: 47 nodes. Not yet run on the whole suite.
- **The checks behind the sign-off.** `test_sampling_uniform.py`'s `TestEquivalence` and `TestHeld` were run with
  `GARBAGE` set to `inf` and to `nan` (heterogeneous masks across `C`, `K`, tails, jet sizes by mode, `keep_W`): all
  2,617 subtests pass on the r1 prototype, and 2,599 fail on today's tree. To reproduce, `sed` the line `GARBAGE = 1e3`
  in a scratch copy. A jit / float32 / `grad` script with junk was clean on the r1 prototype; r2 changes no engine
  value (all 550 arrays bitwise r1's).
- **Records of today's tree:** `k5/reviewer_tools/records_b7f54141/`.
- **Scratch:** `scratchpad/k5_reviewer/` (`proto/` r1, `proto2/` r2, `headc/` a copy of today's tree, `v265/`, `sel/`
  my 15-line selection prototype, `out/` the records). All of it may be cleared.
- **Context** after round 2: about 90% used. A fresh reviewer takes the build reviews.

## K5, second reviewer: prepared for the builds (2026-12-03)

Reviewer 2 of K5 (Claude) takes part T's build review, then part S's. **My plan: `k5/REVIEWER2_PLAN.md`** (the runs in
order, the bar of each check, three questions).
- **My tools (`k5/reviewer_tools/r2_*`):**
  - `r2_witness.py` (pytest plugin `-p r2_witness`, `R4W=<prefix>`, `PYTHONPATH=<tree>:k5/reviewer_tools`; `compare A B`):
    K4's `r5_witness` plus the backend chokepoints K5 converts: the 19 twins (`twin-in` normalized to the real modes at
    the point's `N`, raw beside; `twin-out` with a probe result read as its real modes), `unpack-out` and
    `pack_batch-out` (sets), the raises of the twins and the packers, `pack_batch`'s packed members (B1). Runs beside
    `-p k5_ragged_witness` (it repoints that witness's caller past its own frames). Validated by `r2_validate.py` on
    six hand conversions of one backend test: SAME / DIFFER x4 / PADDING-ONLY as designed.
  - `r2_left.py K5W R4W --tree T [--left LIST]`: node by node, what still hands the uniform backend a ragged object,
    a packed batch, or calls a deleted name on the test's own line.
  - `r2_astdiff.py OLD NEW`: K4's normalization plus `pack_vectors` / `unpack_vectors` / `pack_if_ragged` /
    `pack_index` / `pack_sample` / `form_of(...) == 'packed'`.
  - `r2_mutants.py list|run BASE T SCR --reach R0,R1|compare SCR`: 14 mutants of the uniform backend (11 common,
    3 removed), K3's runner; checked on one node.
- **The predecessor's tools reproduce its records** on my copies: junk matrix today 150 / 148 / 292 / 28 / 3 / 0 clean
  (engine, held, twins, oracle, unscale, cast), r2 prototype every block clean but the four `'w'` cast rows; values
  today bitwise its record (550), r2 against today 530 / 12 / 8 / 0; refusals today 11 of 65, r2 64 (U10); program
  size: 10 of 19 paths grow in `d` today, none on r2 (the `W` column grows on both: not the gate).
- **Scratch:** `scratchpad/k5_reviewer2/` (`base/`, `proto2/`, `T/`, `out/`, `wit/`). Nothing of mine is running.

### K5, second reviewer: part T reviewed (2026-12-03)

`K5_partT_REVIEW_r1.md`: **SIGN OFF**, two minors.
- **Suite runs:** R0 (the base) 1,991 passed and 92,294 subtests; R1 (part T) 1,996 passed and 92,294 subtests.
- **Tally:** 1,997 SAME, 5 NEW.
- **Values:** 1,990 SAME, 7 DIFFER, all explained (jit nodes whose packing left the trace; the harnesses' skipped
  entries `pack_batch`; one test that now packs its batch); 0 RAISED changes.
- **Left list:** 12 nodes seen, all listed.
- **Mutants:** 14, no lost kill on a kept path.
- **Logs:** `k5/reviewer_tools/r2_R0_base_suite_v.log.gz` and `r2_R1_partT_suite_v.log.gz`.
- **Reference for part S's values:** `scratchpad/k5_reviewer2/runs/R1.gw*`. Run part S's suite with `-p r2_witness`
  and compare against R1.
- **`r2_mutants.py`** runs each side on its own nodes (fixed after a void first run); `R2M_KEEP` limits the nodes
  (`out/r2m_keep.txt`).

## K5, third reviewer: prepared for part S (2026-12-04)

Reviewer 3 of K5 (Claude) takes part S's build review, then part R's as far as its context goes. **Plan:
`k5/REVIEWER3_PLAN.md`** (the order of the runs at the handover, the three bars and their checks, my mutants, three
questions found while preparing).
- **My tools (`k5/reviewer_tools/r3_*`):**
  - `r3_mkT.sh TREE OUT`: a frozen copy of a tree's library as the package `t3toolbox_T` (import lines renamed only, so
    the messages are untouched).
  - `r3_dual.py` (pytest plugin `-p r3_dual`, `R3D=<prefix> R3D_T=<dir holding t3toolbox_T>`; `report <prefix> [-v]`):
    every engine and `ut3_unscale_coordinates` call the suite makes is replayed on the frozen tree before, output by
    output, classed BIT / SZ (signed zeros) / RND (1e-13) / ZEROED (junk let through before, zero now) / NFFIX / DIFF,
    and raises compared by type and words. numpy calls only (`R3D_JAX=1` adds eager jax); a traced call is never
    replayed (the program-size gate untouched). Checked on `test_engine_data_space` + `test_data_preparation`: 46
    nodes, the rounding exactly probe `f` and `Jp_norm_sq`, unscale ZEROED, no flag.
  - `r3_verdicts.py`: 195 malformed and edge calls (the engine on a uniform frame and point, unscale) on both trees;
    the outcome compared (CHANGE when the raise, its type or its words differ).
  - `r3_grad.py [--f32] [--jit]`: `jax.grad` with respect to each of 17 packed inputs holding `inf`, `-inf`, `nan`,
    `1e30` in its padding; finite, padding exactly 0, real block bitwise the zero-padded gradient.
  - `r3_mutants.py TREE PYTHON [X1 ...]`: 18 mutants (X expected kills, Q questions), the builder's runner rule.
- **Scratch:** `scratchpad/k5_reviewer3/` (`T/` part T's tree, `S/` the remade part S, `Tpkg/`, `out/`, `dual/`).

### K5, third reviewer: part S reviewed (2026-12-04)

`K5_partS_REVIEW_r1.md`: **SIGN OFF**, five minors (three test gaps found by mutants: unequal padded `rL`/`rR`, the
uniform one-hot's dtype, the closer's C-2/C-3 repairs unpinned; two record counts).
- **R2** (part S's suite, `-p r2_witness -p k5_ragged_witness`): 2,006 passed, 95,078 subtests; records
  `scratchpad/k5_reviewer3/runs/R2.gw*`, log `runs/R2_v.log.gz`: **the reference for part R's "nothing moved"**.
- **D2** (`r3_dual.py` on 40 files): every DIFFER node of R1 against R2 explained (SZ, RND only in probe `f` and
  `Jp_norm_sq`, ZEROED junk, or the patched negative controls); records `runs/D2.gw*`. For part R, remake `Tpkg` from
  part S's commit (`r3_mkT.sh`) and run D2 again: part R should change only raises (S-RAISE-ONLY rows = its refusals,
  each to be on prose §0's table) and nothing in values.
- Q1 (exit selection only for `'w'`) is killed by `TestKpAtTTSlack`'s layered control.

### K5, third reviewer: a first read of part R (2026-12-04)

`K5_partR_PREREAD.md` (not a verdict). One should-fix: a uniform frame's store (`U`, `L`, `R`) or a point's `G` given
as a tuple or list still reaches `_core_shapes`' uniform branch (padded slices run; ragged ones meet numpy's
"inhomogeneous shape"): decision 152's "every path closed" holds for the per-mode arguments, not the stores; probe
script `scratchpad/k5_reviewer3/reach.py`. Otherwise: refusals 65/65; `r3_verdicts` part S vs R, every change a
designed row, every packed call bitwise; values 550/550 bitwise; junk matrix clean; S4/S5 words and order right;
the 21 left nodes all present or replaced as designed. **Left for the build reviewer:** the R6 annotations against
what passes, the signature columns, the three pages, the refusal class's named fixes row by row, and the heavy runs
(the suite with `r2_witness` against my R2 records, and D2 again with `Tpkg` remade from `8f420e40` by `r3_mkT.sh`:
part R should show S-RAISE-ONLY rows only, each a table row, and every value BIT). Note: `r3_verdicts.py`'s
full-weight rows pass no `y` (they stop at "needs the argument y"); add `y` before relying on them.

## K5, fourth reviewer: prepared for part R (2026-12-04)

Reviewer 4 of K5 (Claude) takes part R's build review. **Plan: `k5/REVIEWER4_PLAN.md`** (the order at the handover,
the six bars and their checks, my mutants, three questions).
- **My tools (`k5/reviewer_tools/r4_*`):**
  - `r4_table.py [-v] [--nojit]`: prose §0, 150 rows, each the whole message (not the words before `;`), the fix the
    message names run with the `N` read back out of it against the ragged answer, each engine and twin refusal run
    again inside `jax.jit` (a refusal must not read a traced value), and ACCEPT rows (the 19 twins packed against
    their ragged twins, `pack_batch` of `y` alone, `frame_padded_width`). Part R's steps: 150 / 150; part S: 19.
  - `r4_walk.py`: a backend user's whole walk on raw arrays, `N = 13` wider than every mode: the checkers, the packers,
    `frame_padded_width`, `pack_batch`; the oracle on the point and the frame, `newton_cg` and `mc_sgd`, per kind,
    against ragged. Part R: CLEAN.
  - `r4_static.py OLD NEW`: the public surface, the import graph (and a cycle check), `typ.Any` per signature.
  - `r4_mutants.py list|run TREE PYTHON [NAME...]`: 55 mutants (B: a twin converting one ragged argument itself, 21;
    C: a refusal reading the wrong argument; D: words after `;` and a fix's `N`; E: `frame_padded_width`'s store; F:
    unscale's checks loosened by an axis; G: a deleted name restored; H: the junk test made self-referential, must
    SURVIVE). Tier 1 the named file, tier 2 seventeen files for a survivor.
- **Scratch:** `scratchpad/k5_reviewer4/` (`Sx/` part S, `R/` part R's steps as of 04:27 CT, `Spkg/` part S frozen
  for `r3_dual.py`, `Rmut/`, `out/`). My `R/` predates the first read's fix, if any: remake at the handover.

### K5, fourth reviewer: part R reviewed (2026-12-04)

`K5_partR_REVIEW_r1.md`: **SIGN OFF**, seven minors (annotations of `y` / the full weight leave out numbers; two
comment columns in `optimizers.py`; E8/E9's fixes without widths; decision 156's test could assert "not the
library's"; E7 carried; three test gaps from my mutants C8, D7, F2; record slips). Runs on the final tree (`R1`..`R9`,
`scratchpad/k5_reviewer4/R2/`): the suite with both witnesses 2,034 passed, 95,202 subtests (`runs/R3*`: the reference
for any later part); the dual witness against part S (`runs/D3*`: BIT 357,169, DIFF only the 275 patched controls of
part S's D2); `r4_table.py` 150/150; gate, slow tier (81, 28,795), floor (337) green; mutants: builders' 54/54, mine
52 + H as designed, B 21/21. Nothing running.

## K6: prepared for the design review (2026-12-04)

Reviewer of K6's design (Claude), a fresh agent. **My first look: `k6/REVIEWER_PRENOTES.md`** (written before the
design note; on `533168b7`). What a successor needs beyond it:
- **K6 in one line:** six kind-switched helpers (five backend, the frontend's `rescale_coordinates`) become thirteen,
  none released; `check_coordinate_scales`' exception type; the probe and apply helpers' `PackedVectors` refusals
  (K4's C5, raw half); the dead nested `xi_gather_step` in `H_readout_step`; and the geometry member
  `aligned_padded_frame` always returning four, which withdraws a **released** promise of 2026.5.0 (a member without
  `timing` keeps working): to be listed for P19 and confirmed by the orchestrator.
- **The open choice I expect to matter most:** whether the new functions check their arguments structurally (today
  they run silently on many wrong inputs: prenotes §2), and whether the backend's count of `scales` is checked
  (a pinned test says it is not).
- **Gaps of the plan's K6 row found:** six examples (15 calls) and two page doctests call `taylor_to_derivatives`,
  so K6 converts them though the plan gives examples to P17 and pages to P19; the old functions are deleted in the
  slice, so "against the function it replaces" is a battery of the review, not a permanent test.
- **My tools** (`k6/reviewer_tools/`): `k6_today.py record|compare` (658 rows; the `.new` rows reach the plan's names
  through its `NEW` table, one edit if the design names them otherwise), `k6_member.py` (the member and its call site,
  run from the tree with `tests/` and `tests/backend/` on the path), `k6_scan.py` (references by place and kind).
  Records of today: `k6/reviewer_tools/records_533168b7/`; the value records (`today_533168b7.npz`,
  `member_533168b7.npz`) in `scratchpad/k6_reviewer/`, remade by the same commands on `git archive 533168b7`.
- Nothing of mine is running.

### K6 design: signed off (round 2, 2026-12-04); for the fresh build reviewers

`K6_DESIGN_REVIEW_r1.md` (NOT YET: S1 the member's return unchecked, S2 per-mode counts paired by index, S3 a page
line) and `_r2.md` (**SIGN OFF**, two minors for the builder: n1 the member's refusal should say "a tuple of four";
n2 three test texts state the old arity, `test_padded_start.py:43`, `:639`, `test_dispatch.py:3494`/`:3517`).
What a build reviewer inherits:
- **Tools** (`k6/reviewer_tools/`, run with `PYTHONPATH=<tree>` and `python -B`):
  - `k6_today.py record OUT` / `compare BASE NEW`: 658 rows. The base record
    (`scratchpad/k6_reviewer/today_533168b7.{txt,npz}`) is remade on `git archive 533168b7` by the same command.
    Expected: base against A or R, **359 bitwise, 0 differ**; on A every row of the old names identical to the base.
  - `k6_member.py`: the members' first three elements bitwise today's (196 arrays). Its call-site rows fail on R by
    design: `_aligned_padded_frame` gained a `geom` argument.
  - `member_arity.py`: members of 2, 3 or 5 elements, a list of 4, and the test file's custom members, through
    `padded_start` and `newton_cg`.
  - `k6_scan.py ROOT`: the references by place and kind (after T: no old name in tests, examples or pages).
- **The designer's tools,** rerun by me on my own prototypes: `k6/refusals.py` 149 of 149 on R; `k6/battery.py
  inprocess` on A, 5,620 cases, 0 differ.
- **What each part's review checks first:** `K6_DESIGN_REVIEW_r2.md` §3. For T: a per-test witness of the values (the
  battery does not cover the tests' own values), and the 34 variable-kind conversions read by hand.
- **Scratch:** `scratchpad/k6_reviewer/` (`A/`, `R/` prototypes of revision 1; records `rec2_*`). May be cleared.
- Nothing of mine is running. Context at the end of the design: about 80% used; a fresh reviewer takes the builds.

## K6, the build reviewer: prepared (2026-12-04, before part A's handover)

Reviewer of K6's build (Claude), a fresh agent, parts A, T, R as far as its context goes. **Plan:
`k6/BUILD_REVIEWER_PLAN.md`** (each part's runs in order and its bars; three questions on the design).
- **My tools (`k6/reviewer_tools/b_*`):** `b_snap.sh OUT` (freeze the working tree, the other sessions' files left
  out); `b_suite.sh TREE PREFIX [args]` (the suite detached, `-v`, with the witness; prints the PID);
  `b_witness.py` (pytest plugin: per node, every outermost call of a K6 function by its old or new name normalized
  to one key, `compare A B` classes SAME / SAME-VALUES / DIFFER / ONLY; validated on hand conversions: a wrong-kind
  dict inside an `assertRaises` and a to_taylor/to_derivatives swap show as DIFFER); `b_extra.py [--x64]` (bar 2
  beyond the battery: empty stacks, orders with zeros and three variables, `d = 1`, float16 / complex / int32, mixed
  precisions, the length's forms, jax f32 and x64, `jit`); `b_records.py old|member` (the rows `k6_today compare`
  skips); `b_mutants.py list|run TREE OUT` (29 mutants of A's functions and refusals; baseline-red nodes excluded).
- **Records on my copies** (`scratchpad/k6_build_reviewer/`: `base/` = `git archive HEAD`, `protoA/` = the
  designer's part-A prototype, `out/`): `k6_today` base = the design reviewer's record (644 arrays); base vs protoA
  359 bitwise, old rows and arrays 0 differ; battery inprocess 5,620 / 0; `b_extra` 3,688 / 0 (f32 and x64);
  `refusals.py` on protoA 94 of 149 (A's rows), the other 55 R's; `k6_member` = its record (196); K5's
  `r4_static.py base protoA`: the 7 + 4 + 11 names, `data_preparation -> contractions`, four `typ.Any`s added.
- **The base suite log** for part A's tally is `k5/partR_final_suite_v.log.gz` (the library has not changed since
  K5's `9bf45937`): 2,034 passed, 95,204 subtests.
- Nothing of mine is running.

### K6, the build reviewer: part A reviewed (2026-12-04)

`K6_partA_REVIEW_r1.md`: **SIGN OFF**, three minors (m1 the frontend docstrings' interim `TypeError`, accepted, with
part R's frontend test to gain D1's container rows; m2 a J4 fix row that runs a variant of the named call; m3 other
processes' memory during the suite). **Part T's "before" record:** `scratchpad/k6_build_reviewer/runs/A.gw*.jsonl`
(the `b_witness` records: 2,063 nodes, 13,530 K6 calls) and `runs/A_v.log.gz` (2,055 passed, 95,790 subtests,
identical node for node to the builder's log). Frozen tree `scratchpad/k6_build_reviewer/A/`. `b_mutants.py`'s
kill parser was fixed to read `SUBFAILED` lines (a first run counted no subtest failure); B13 needs `test_dispatch`.
Floor on A: green (`floor/`). Nothing of mine is running.

## K6, part R's reviewer: prepared (2026-12-04, before part R's handover)

Part R's build reviewer (Claude), a fresh agent. **Plan: `k6/PARTR_REVIEWER_PLAN.md`** (the order at the handover,
the six bars and their checks, entry 167's two points decided, my mutants, what I measured on the steps as of
`f084d718`).
- **My tools (`k6/reviewer_tools/c_*`):** `c_member.py record|compare|arity` (the stock members' first three
  elements and the optimizers' results with a padded start and the cone, canonical, on any tree; and the custom
  members of every wrong return, through every call site); `c_jit_refusals.py` (`refusals.py`'s rows inside `jax.jit`,
  its arrays traced); `c_fold.py T R` (every assertion of T without a verbatim match in R, for reading by hand);
  `c_mutants.py list|run TREE OUT` (20: C1..C18, C19 with its control C19c that must survive); `c_expect_R.txt` (the
  nodes allowed to differ in the tally, from the design, not the build's record).
- `k6_member.py` and `member_arity.py` import part T's custom members, gone at R: use `c_member.py` there.
- **Scratch:** `scratchpad/k6_partR_reviewer/` (`pre/` = `984732a4`, `base/` = `25b8ef96`, `T/`, `R/` remade by the
  steps; `out/` records: `battery_pre.pkl`, `today_pre.*`, `cmember_pre.pkl`; `mut/work` a copy of R for mutants).
- **Not in the steps as of `f084d718`:** decision 167's renames of `tests/test_dispatch.py`'s labels and local names
  that carry the old functions' names (`'derivatives_to_taylor' + tag`, ...). Expected with the handover.
- Nothing of mine is running.

### K6, the build reviewer: part T reviewed (2026-12-04)

`K6_partT_REVIEW_r1.md`: **SIGN OFF**, no finding. Suite on T with the witness: 2,055 passed, 95,790 subtests; tally A
vs T 2,063 SAME by label; witness 0 DIFFER (184 SAME-VALUES, 20 SAME, 13,530 calls each side); old names at run time
only in handover §3's 8 nodes; kill sets of 11 mutants: none lost. **Part R's "before" for values:**
`scratchpad/k6_build_reviewer/runs/T.gw*.jsonl`, `runs/T_v.log.gz`, frozen tree `T/`. `b_mutants.py` takes
`B6M_TARGETS` to override the targets (kill-set comparisons); `b_examples.sh` runs the six examples on two trees.

## K7: prepared for the design review (2026-12-05)

Reviewer of K7's design (Claude), a fresh agent. **My first look: `k7/REVIEWER_PRENOTES.md`** (written before the
design note; on `126b2b90`, the library K6's `e2dbba9b`). What a successor needs beyond it:
- **K7 in one line:** two guards (hostile fixtures by default; a coverage meta-test) plus the carried items of K5 and K6
  (`LOG.md`, "Carried"), measured in the prenotes' §5.
- **What I expect to matter most:** which builds the fixtures reach (1,090 builder calls in the tests, 836 of them
  inline, not in a helper); the meta-test's enumeration (a fixed module list misses a new module) and its non-vacuity
  (the harness junks and checks junk landed; the padding judged against an independent real region); non-finite junk
  somewhere always-on (finite junk cannot tell a product from a selection).
- **My tools** (`k7/reviewer_tools/`, `PYTHONPATH=<tree>:<tools>`, `python -B`): `k7_scan.py TREE` (builders by helper
  / test body); `k7_hostile.py` (pytest plugin: library builders return junk padding when called from `tests/`;
  exposure of every uniform engine call by public caller; `report PREFIX [-v]`); `k7_run.sh TREE OUT MODE [SCOPE]`
  (single process, the 52 uniform test files, `K7_FILES` to override, refuses below 4 GB free); `k7_tally.py CONTROL
  RUN`. A full run takes 30 to 40 min single-process.
- **Records** (`scratchpad/k7_reviewer/out/`): `off` (control: 1,656 passed, 0 failed), `finite` (19 nodes fail, all
  classified), `inf` (18 files; 4 more), `helpers` (finite, helpers-only scope). Scripts of the carried items:
  `scratchpad/k7_reviewer/scripts/carried.py`, `carried2.py`, `dm.py`.
- **For the build review:** rerun `k7_run.sh` `finite` on the built tree with the plugin `off` (the build's own
  fixtures should then show the exposure my plugin produced) and compare exposure by caller; run the prenotes' §3
  mutants.
- Nothing of mine is running at the end of a turn unless I say so.

### K7 design, round 1 (2026-12-05)

`K7_DESIGN_REVIEW_r1.md`: **NOT YET** (B1: the door's silent pass-through hides a broken plugin, measured by the `V`
selection mutant on three files, 6 kills with the door working and 0 with it raising; S1 the meta-test's fixed module
list; S2 the meta-test's `Env` non-vacuity, clean-under-plugin and finite cores; S3 rebinding by module attribute; S4
rows C3/C4/C8's ".array" fix; S5 `frame_form`'s public readers). Scratch `hp/` = `base/` + the design's prototype
installed from `conftest.py` (`hp_orig.py` its pristine copy); `k7_frame_form_trace.py` (callers of `frame_form`,
record `out/ff.json`). For round 2: rerun B1's three-file mutant (door raising on a well-formed call must now fail),
check S2 by a `dirty`-returns-its-input mutant, S1 by a new backend module.

## K7: the design's second round (2026-12-05, reviewer 2)

`K7_DESIGN_REVIEW_r2.md`: **NOT YET** on revision 1 (the lean design): S1 keep `TestTheTwinsWithJunk` (the note's
`TestEachTwin` does not exist; the class is the only value test of some twins against ragged, and the only junk at a
stack); S2 F6 in `_require_ragged_engine_sample`, not the removable `_check_stacks` (the oracle's sums-only query
bypasses it: measured); S3 `_hostile.rng()`'s global counter is order-dependent. Ten minors. Judged: the `unsafe`
point (a mask mismatch is structural; the fix refuses in safe, unsafe and `jit`: right side); F6 as small as drafted.
What a build reviewer inherits:
- **Tools** (`k7/reviewer_tools/`): `r2_partD.py` (`PYTHONPATH=<tree>`: F6 through the oracle's sums-only query and
  under `jit`; G-1 with a tangent at other masks built under `unsafe()`, then safe / unsafe / `jit`; the guard's
  cost; `frame_form` with traced stores); `r2_mutants.sh BASE LIB OUT` (four door mutants against the registry and
  against the one file that kills each; the registry's controls; **every test-side edit asserted**: the designer's
  `meta_mutants.sh` sed for the finite-core control matches only the withdrawn draft).
- **`test_dispatch.py`'s tests that use the shared helpers** (run by `-k`, never the file whole; 21 passed on the
  hostile helpers, 234 s): test_a_derived_kind_does_not_inherit_its_parents_cache_key or test_an_eager_uniform_call_twice_compiles_nothing_the_second_time or test_exact_newton_cg_jit_compiles_the_cg_once_and_floors_at_float32 or test_frontend_exact_newton_cg_use_jit or test_jit_derivative_kind_two_holes or test_jit_exact_frontend_local_model or test_jit_fitting or test_jit_optimizer_wholestep or test_jit_plain_kind_two_holes or test_jit_ragged_local_model_parameterized_kind or test_jit_sampling_variables_on_the_uniform_layout or test_jit_shared_exact_local_model or test_jit_shared_geometry_fitting or test_jit_shared_uniform_exact or test_jit_shared_uniform_local_model or test_jit_uniform_derivatives or test_jit_uniform_local_model or test_jit_uniform_optimizer_wholestep or test_jit_uniform_weighted_gn_model or test_local_model_rebuilt_each_step_is_one_jit_cache_key or test_rounding_gate_at_float32 
- Expected on the built tree: the registry 8 tests, about 96 subtests, about 2 s; the finite-core product mutant 0
  failures, the non-finite 45; the no-op junk writer 34 (30 landing subtests and the 4 known rows).
- Scratch `scratchpad/k7_reviewer2/`: the trees deleted (remake: `git archive HEAD`, then `proto_lib.py` /
  `helpers_hostile.py`); `mut/` keeps the mutant logs. Nothing of mine is running.

### K7 design: signed off (round 3, 2026-12-05); for the fresh build reviewers

`K7_DESIGN_REVIEW_r3.md`: **SIGN OFF** on revision 2. One minor for the builder (n1: `TestTheHelpersJunk` also checks
the start's Tucker supercore). Two parts on `k7-wip`: **D** (library + its tests) first, then **A+B+C** (registry,
`tests/_hostile.py`, the helpers, the two `TestKpAtTTSlack` controls, the page). What to rerun first:
- **Remake the prototype to diff against:** `git archive` the start, then `python -B k7/proto_lib.py TREE` (part D),
  then `python -B k7/helpers_hostile.py TREE` and copy `k7/proto/test_junk_coverage.py` into `TREE/tests/` (A, B). A
  built part D should differ from the `proto_lib.py` tree only in the prose-only texts (E7, E8/E9 fixes,
  `frame_form`'s paragraph, the `Raises` items, the `corewise_equal` docstrings).
- **Part D:** `k7/members_today.py` (expect `records/members_r2_tD.txt`: one `TypeError` for every reader, the
  oracle's sums-only query included), `store_refusals.py`, `g1_check.py` (`records/g1_check_r2_tD.txt`),
  `s4_fixes.py`, and `k7/reviewer_tools/r2_partD.py` (F6 for `f` and `y_block_sumsq` alike; G-1 refused in safe,
  unsafe and `jit` with "other rank masks").
- **Part A+B+C:** `k7/r2_registry_mutants.sh TREE OUT` (22 rows equal to `records/r2/r2_registry_mutants.tsv`: 18
  mutants killed, finite-core control 0, no-op junk writer 44, a helper's junk off 2); `k7/r2_seed_check.sh TREE
  tests/test_uniform_probing.py OUT` (17 of 17 the same; I checked it fails, 0 of 17, with a module-global counter in
  `_hostile.rng()`); `test_sampling_uniform.py` whole (27 passed, 2 skipped, 5,357 subtests); the helpers'
  `test_dispatch.py` tests by `-k` (list in round 2's section above); `TestTheTwinsWithJunk` still present.
- My round-3 scratch (`scratchpad/k7_reviewer2/r3*`) is deleted; nothing of mine is running.

## K7, the build reviewer: prepared (2026-12-05, before part D's handover)

Reviewer of K7's build (Claude), a fresh agent: part D, then part ABC as far as its context goes. **Plan:
`k7/BUILD_REVIEWER_PLAN.md`** (each part's bars and checks; four points read fresh on the design, q1 to q4).
- **My tools (`k7/reviewer_tools/b_*`, `PYTHONPATH=<tree>`, `python -B`):** `b_guard.py` (the frontend guard as a
  matrix: 2 uniform geometries x GN/exact x every trial-tangent operation x 9 frames x safe/unsafe/jit, the ragged rows,
  the cost; run on base and built and diff); `b_refusals.py` (every row of prose §0, words whole, through every route,
  fixes run, jit); `b_sweep.py` (1,396 malformed calls; `--diff BASE BUILT`); `b_mutants_D.py list|run TREE OUT`
  (26 part-D mutants, edits asserted; targets by `B7M_TARGETS_<ID>`); `b_fold.py OLD NEW [files]` (K6's fold on the
  changed test files); `b_seed_counter.sh TREE FILE OUT` (S3's check with a module-global counter: must give 0).
- **Records on my copies** (`scratchpad/k7_build_reviewer/`: `base/` = `git archive f832a93a`, `lib/` = base +
  `proto_lib.py`, `abc/` = lib + `helpers_hostile.py` + the registry draft; `out/`): the designer's `g1_check`,
  `members_today`, `store_refusals`, `s4_fixes` reproduce their records byte for byte on base and lib; `r2_partD.py`
  as round 2; the registry 7 passed / 108 subtests; `r2_registry_mutants.sh` 22 rows equal to the record;
  `r2_seed_check.sh` 17 of 17. `b_refusals` on lib: every F/C row OK, E7/E8/E9 differ (prose-only, not in the draft:
  expected). `b_sweep` base vs lib: 506 rows change, none refused -> RUNS, every RUNS -> refused inside F1 to F6's rules.
- **Base log for the tally:** `k6/partR_suite_v.log.gz` (2,047 passed, 7 skipped, 1 xfailed, 95,856 subtests).
- Also on my copies: `b_seed_counter.sh` on `abc/` gives 0 of 17 the same (the check can fail); `b_guard.py` on lib:
  junk/copy/K-stack accepted with the own frame's values in every mode (jit against jit), masks/sizes/wider refused in
  all three modes, moved refused in safe mode only, the corewise `retract` the only accepted DIFFERS (G-2); cost noise.
  Values: `k5/reviewer_tools/k5_values.py` base vs lib 550 BITWISE; `k6/reviewer_tools/k6_today.py record` base vs lib
  384 arrays bytewise equal, the text differing only in C3/C8's words (its `compare` pairs old/new names: use a plain
  diff of the two records after K6). Nothing of mine is running.

### K7, the build reviewer: part D reviewed (2026-12-05)

`K7_partD_REVIEW_r1.md`: **SIGN OFF**, one minor (m1: `fitting.py`'s module and `LocalModel` docstrings call the
guard numerical/skipped under `unsafe()`; change both in K7) and one observation (o1: the guard masks before the `is`
fast path, 0.07 ms). Suite on the frozen tree 2,066 passed / 96,054 subtests; tally against K6R: 20 NEW, 1 GONE, 1 MORE,
1 FEWER, all designed; 28 of 28 mutants killed (`b_mutants_D.py`, targets by class); values bitwise on three
batteries. **Part ABC's "before":** `scratchpad/k7_build_reviewer/runs/F_v.log.gz`, frozen tree `F/`, remake `R/`.
Nothing of mine is running.

## K7, part ABC's reviewer: prepared (2026-12-05, before part ABC's handover)

A fresh reviewer for part ABC (Claude). **Plan: `k7/PARTABC_REVIEWER_PLAN.md`.** Scratch
`scratchpad/k7_partABC_reviewer/`: `abc/` = `f832a93a` + D1..D11 + ABC1..3 (no D12, a docstring step), `d/` = without
ABC, `out/` the records. **My tools (`k7/reviewer_tools/c_*`, `PYTHONPATH=<tree>`, `python -B`):** `c_rows.py` (every
row clean vs junk, EQ/DIFF; a non-known DIFF is a leak); `c_landing.py` (the junk's landing checked independently: real
regions as prefix boxes of the ragged cores' shapes; real slots bitwise the clean Env's; the frontend objects hold the
junked arrays; no input changed by the rows); `c_names.py` (each row reaches the function it is named for: a counter
wrapped around the target, descriptors kept); `c_registry_self.sh TREE OUT` (mutants of the registry itself x the 16
door mutants of `k7/mutate.py` and three of mine: `apply`, `phantom`, `tanpad`); `c_enum.py`, `c_extra_rows.py` (the
frontend's unlisted candidates through the registry's harness); `c_helper_scan.py` (static) and `c_helper_log.py`
(pytest plugin, `-p c_helper_log` with `C_HELPER_LOG`: who calls which helper, which `junk`, whether junk landed);
`c_page_follow.sh TREE OUT` (a contributor adds a sampling function and follows the page); `c_suite.sh` (plain `-v`
suite, detached, PID).
**On `abc/`:** every non-known row EQ (no leak), the 4 known rows DIFF in their padding only; every row has leaves;
the landing independent check clean; 64 rows reach their names; the builder's mutant rows reproduce (product_D 45,
finite 0, no-op writer 45, new utv name 2, known without reason 1); the seed tools 3 of 3 / 0 of 3 on
`test_zero_reference.py`; the floor (`tttt`) registry 7 passed. Registry self-mutants: `self`, `masks`, `leavestan`,
`wrongcall` pass on the correct library (its self-checks do not see them), `padtan` is caught (the known row's
padding check); but under every harness mutant every library mutant is still killed (the finite check backs the
clean comparison at the doors), and `c_names.py` catches `wrongcall`. Nothing of mine is running.

### K7, part ABC's reviewer: part ABC reviewed (2026-12-05)

`K7_partABC_REVIEW_r1.md`: **SIGN OFF**, no finding, two observations. Suite on the frozen tree `F/` (with ABC4) 2,073
passed / 96,165 subtests; tally against part D's reviewed run: SAME 2,073, NEW 7, CASES-DIFFER 1 (the maximal case's
labels gain the hostile kind: the same real inputs, now selection-proved); slow tier 85 / 28,831; docs on the remake
PASS; floor green on three files; all mutant rows as the handover's; no non-known row differs clean vs junk. Records
in `scratchpad/k7_partABC_reviewer/` (`runs/`, `out/`). Nothing of mine is running.
