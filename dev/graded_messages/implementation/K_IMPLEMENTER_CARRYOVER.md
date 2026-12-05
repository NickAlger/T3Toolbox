# Implementer carry-over (K arc)

Written 2026-11-25 by the K0 implementer, after K0's design revision 2, so that a successor can build K0 without the
conversation. The records are authoritative: `K0_DESIGN_NOTE.md` (revision 2), `K0_DESIGN_REVIEW_r1.md`,
`K0_DESIGN_RESPONSE_r1.md`, `k0/prose_edits.md`, `k0/inventory_before_k0.md`. Here is only what they do not say.

## Tools in `k0/`

- `k0_inventory.py`: run from anywhere with the env's python. Plain run = the report; `--freeze` rewrites
  `k0_names.json` (**do not run it on K0's tree**: the names come from the tree before K0); `--check` is the gate
  (exit 0 when no reference is left; today 1,277). `STRING_ALLOWLIST` is near the end of the file; `DEAD` near the top
  (the two dead scan bodies). Its "Imports ... unused after K0" and "Prose of kept code" sections are the build's
  checklists.
- `simulate.py OUTDIR`: a rough K0 library (deleted statements cut). Good for the import check and the scan counts
  of the interpreter tests (`test_contractions_interpreter.scan_vocabulary` with `PYTHONPATH=OUTDIR:<repo>/tests`).
- `tally.py BASE NEW`: per-node comparison; it reads the two renames of note §3.5.
- `experiments/`: E1-E5 and `mutate_step.py STEP EPS` (run inside a scratch copy's root; it appends a wrapper to
  `t3toolbox/backend/sampling_steps.py`, so restore that file after each mutant).

## Prototypes already written (scratch, may be gone after a reboot)

`scratchpad/implementer/proto_test_curvature.py` (a copy of today's file with one test edited) holds the re-based
`TestPlainKindsTwoHole.test_residual_weights` (forward = `probing.t3_probe` / `bapply.t3_apply` /
`bentries.t3_entries`; `w2 = r` for no weight, `[ri * wi**2 ...]` for probe's per-mode row): it passes on today's
library. E3 (`experiments/e3.py`) is the body of the re-based jvp rows, ragged and uniform (the uniform `ut3s.*`
return `(d, K, ...)`; move the K axis to the front as the existing `_check` expects). E1c is the body of the hygiene
negative control. E4 and E5 are the oracles of the two `test_sampling_definitions` / `test_tucker_tensor_train`
re-bases (E5 still uses `taylor_to_derivatives`: the note rules factorials inline instead).

## Things learned that are easy to trip on

- Background runs: `setsid` forks, so `$!` is not the pytest pid; find it with `ps -eo pid,args | grep "[p]ytest ..."`.
  The baseline took 38:50 at `-n 2`; the slowest tail is `test_dispatch` and `test_sampling_uniform`.
- The baseline was run on a `git archive` of HEAD in scratch with `python -B` (the copy is deleted).
- `tests/test_dispatch.py` turns on `jax_enable_x64` at import; under xdist that leaks into other tests of the worker.
- The uniform tangent faces re-mask twice (engine exit mask, then `_remasked_transpose_output`); the corewise faces
  once. Any negative control on the uniform transposes must remove both layers.
- In the engine, removing one mask family in general position changes nothing (layered masking); controls only bite
  at TT slack or with every mask removed.
- `ut3_*_corewise_transpose`'s probe `c` is packed by the face with `pack_if_ragged`; the engine's held `Jp` must be
  packed for probe on the uniform layout.
- `git status` shows `K_ARC_DECISIONS.md` modified and `k0/REVIEWER_PRENOTES.md`: not the implementer's.

## K0 build: where it stands (updated as it goes)

- 2026-11-25, build step 1 done: every test edit of the note (§3) is in the working tree, and `k0/prose_edits.md`
  has the final `fitting` docstring (round 3). Tools: `k0/edit_tools.py` (removes defs by name),
  `k0/unused_imports.py` (imports newly unused against HEAD), `k0/delete_library.py` (the mechanical library cut; run
  once, refuses a library that differs from b5125f76).
- Recorded step: `k0/logs/pre_deletion_edited_tests_v.log.gz`: the edited files on the untouched library, 1 failed
  (only the new absence test, expected), 519 passed, 2 skipped, 37,798 subtests. Then the slow tier of the edited
  `test_uniform_curvature.py`: `k0/logs/pre_deletion_slow_uniform_curvature.log`.
- Next: `delete_library.py`; the hand rewrites of `prose_edits.md`; the kept-comments diff check; `--check`; imports
  both ways; the gate (`-v` suite gzipped in `k0/`, then the other steps by name, then `slow`); tally; mutations;
  `K0_HANDOVER.md`.
- Build done (2026-11-25): library deleted and rewritten, gate green (the suite's one failure, a third scan floor, fixed
  and its file rerun), tally accounted, mutations rerun; `K0_HANDOVER.md` written. Logs: `k0/k0_suite_v.log.gz`,
  `k0/tally_baseline_vs_k0.txt`, `k0/logs/`. Nothing running. The third floor waits for the orchestrator's confirmation.

## K1 (the second implementer, from 2026-11-25 evening)

- The plan phase's record is `K1_DESIGN_NOTE.md` (complete for review) with `k1/prose_edits.md` (first draft; its
  status line says what is in full). Tools in `k1/`: `k1_sites.py` (stdlib `ast` + `doctest` scan of every K1 site in
  five places; 5 s; `--sites` for the full list, `--json F`), `signatures.py` (verbatim headers; rerun for the
  handover's "after"), `check_math.py` (the dense checks of note §3; all pass), `kwonly_check.py` (the batch's
  keyword-only `__init__` on a model class; passes on the t3toolbox env and on `tttt`, the 3.9 floor).
- Outputs kept: `k1/sites_before_k1.md`, `k1/sites_before_k1_full.md`, `k1/signatures_before_k1.md` (rerun on K0's
  commit `282b46a9`: identical).
- Not yet written (build-phase, part 0 first): `k1/battery.py` (note §7, after `m2/battery.py`), `k1/diff_audit.py`
  (after `m2/diff_audit.py`), the `-v` baseline log of the starting tree.
- `ast.get_source_segment` is quadratic on long files (it splits the text at every call): `k1_sites.py` slices the
  lines itself; a first version took minutes.
- 2026-11-25 ~21:10 CT: design round 1 answered (`K1_DESIGN_RESPONSE_r1.md`; note revision 2; prose revision 2 with
  parts 0 and 1 in full). Rulings to remember: `flat_draw(batch, batch_size)`; the frontend guards of a drawn and a
  validation batch's `(kind, order)` are part 0's (not K4's); no sentinel default for `sample`; D4 confirmed; a part's
  build starts only when its public docstrings are in full and reviewed (parts 2 to 5 need a prose round each).
- Next, once the note is signed off: write `k1/diff_audit.py` (note §7.4 (a)-(c)) and `k1/battery.py` (§7), record
  the battery `old` on `282b46a9` in scratch (`git archive`), then build part 0.

### Part 0 build log (k1-wip, from dfb9585f)

- 21:30 CT: round 2 folded (`K1_DESIGN_RESPONSE_r2.md`). `k1/battery.py` written; the `old` record taken on a
  `git archive 282b46a9` (t3toolbox + tests) in `scratchpad/implementer2/old_tree`, kept in
  `scratchpad/implementer2/battery/old.{npz,json}` (3 MB; NOT in the repository; regenerable in 10 s:
  `cd old_tree && PYTHONPATH=$PWD python -B .../k1/battery.py <prefix> old`; two runs are bitwise identical).
  `k1/diff_audit.py` written with audits (a) and (b); (c) (the weights) is to be added before part 1.
- ~21:35 CT: part 0's library, test, example and page edits are in the working tree (k1-wip, uncommitted). Scripted
  steps: `k1/part0_rewrite.py` (constructions; log `k1/part0_rewrite_log.txt`), `k1/part0_methods.py` (the moved
  methods; log `k1/part0_methods_log.txt`), the rest by hand (the 23 MANUAL sites of the first log, the no-draw tests,
  the oracle/batch-constructor tests, the guards' tests). The audit (b): `k1/part0_audit.txt` (PASS). The battery
  `old` vs `part0`: **bitwise, 9,156 keys** (`k1/battery_old_vs_part0.txt`; the part0 record in scratch).
  A scripted wrap of long lines went wrong (it rewrapped pre-existing lines) and was undone by joining back against
  HEAD; check `git diff` for stray reflows if in doubt.
- ~21:50 CT: evidence so far: battery bitwise (above); audit (b) PASS and the line audit (`k1/part0_audit.txt`: no
  tolerance changed; assertions changed only in the new guard / constructor tests); kept-text check
  (`k1/part0_kept_text.txt`); mutation script written (`k1/part0_mutations.py`, not yet run). A targeted run of the
  20 changed test files is going (log `scratchpad/implementer2/p0_targeted.log`). Then: the full `-v` suite (`-n 2`,
  detached, gzipped into `k1/`), the tally against `k0/k0_suite_v.log.gz`, doctest-modules, quickstart, pages,
  examples, the mutations, the handover (`K1_part0_HANDOVER.md`, draft written).
- ~22:10 CT: the targeted run of the 20 changed test files found 9 failures, all test sites the scripts had missed
  (a subclass constructed through a variable, `cls('probe', ())`; `topt._setup(geom, oracle, batch, x0)` x3;
  `_NoResolutionOracle('apply', ())` in the frontend file; the `flat_draw` argument-name pin; a jitted test of mine
  summing a list): fixed, and those tests rerun green. The full `-v` suite (`-n 2`) started at ~22:10, log
  `scratchpad/implementer2/part0_suite_v.log` (to be gzipped into `k1/part0_suite_v.log.gz`).
- ~22:55 CT: full `-v` suite green: 1,887 passed, 5 skipped, 1 xfailed, 90,148 subtests (`k1/part0_suite_v.log.gz`);
  tally vs K0 in `k1/tally_k0_vs_part0.txt` (one node had moved class by mistake: fixed after the run, the file to be
  rerun). Gate steps (`scratchpad/implementer2/gate_part0`): doctest-modules 321 passed, quickstart, pages (47) pass;
  examples: `fit_hilbert_from_probes_adam.py` failed (my construction line clobbered its `batch` size variable):
  renamed to `drawn` in it and in the optax twin, to rerun. Sphinx running. After it: rerun the two examples and
  `tests/test_least_squares_oracle.py`, the mutations (`k1/part0_mutations.py`), the battery again (annotation-only
  edits came after the first part0 record: `minibatch_scale`'s type, `_setup`/`_frontend_draw` annotations), the
  audit, then the handover.
- ~23:05 CT: part 0's evidence complete but the slow tier (running, `scratchpad/implementer2/gate_part0_slow`): the
  two examples rerun green, the moved test and `TestCheckBatch` rerun green, the battery re-recorded bitwise, the
  audit PASS, all 7 mutations caught, Sphinx 0 warnings. `K1_part0_HANDOVER.md` written (only the slow tier's line is
  pending). Next after the report: the reviewer's review of part 0; then, before part 1's build, part 1's prose is
  already in full (`prose_edits.md` §6) and `diff_audit.py` needs its audit (c) (the weights).
- 23:22 CT: **part 0 built, handover written, every step green** (slow tier 52 passed, 13,076 subtests). Waiting for
  the review of part 0. Nothing running.

## K1: where it stands for a successor (written 2026-11-26 ~00:20 CT by the second implementer)

**Done:** the design (note revision 2 + round 2's findings folded; signed off and approved) and **part 0** (built,
reviewed SIGN OFF, the orchestrator's four fixes made: `K1_part0_RESPONSE_r1.md`). Part 0 is to be committed to
`k1-wip` by the orchestrator. **Next: part 1** (the dense reference `sampling_definitions` and the test oracles),
note §2.2 part 1, §4.1, §6.1-§6.3; its prose is written in full in `k1/prose_edits.md` §6 (part 1's reference texts)
and needs no further prose round.

**Tools in `k1/` (each with a header saying how to run it):**
- `k1_sites.py`: the site scan (stdlib, 5 s). `signatures.py`: verbatim headers. `check_math.py`: the dense checks.
- `battery.py OUT FORM` with FORM `old | part0 | new`, and `--compare A B --expect part0|new`. The `_Api` class is the
  only place the trees differ; for part 1 onward the `new` form uses `block_weight=`/`full_weight=` (already written;
  the engine's keywords too, `engine_weights`). The `old` record: `scratchpad/implementer2/battery/old.{npz,json}`
  (regenerate: `git archive 282b46a9 t3toolbox tests | tar -x -C <empty dir>`, then from that dir
  `PYTHONPATH=$PWD python -B <repo>/dev/graded_messages/implementation/k1/battery.py <prefix> old`; deterministic).
  Parts 1 to 4 compare their own engine/oracle rows as they become `new`-shaped; the full `old` vs `new` comparison is
  part 5's (note §7.2). Note: until part 4 the batch still has the one field `weight`, so a mid-K1 tree is neither
  `part0` nor `new` for the batch rows: run only the rows a part changes, or extend `_Api` with an intermediate form.
- `diff_audit.py BASE --part 0 --out FILE`: audits (a) the lines and (b) the kind/order pairing. **Audit (c), the
  weights (note §7.4 (c)), is not written yet and is needed from part 1 on:** pair each removed
  `blocks_to_weight(k, o, b, y)` with a `block_weight=b` in the same scope (one assignment deep on the old side);
  pair each old `weight=` keyword with the new call of the same callee in the scope, classify it
  (`block_weight=` / `full_weight=` / removed); require a reason line in `k1/full_weight_reasons.tsv` for every new
  `full_weight=` (mark apply and entries sites); list new `block_weight=` sites whose old value was not a
  `blocks_to_weight` output. Reuse `scopes_of`, `_Walker` (add a `kw_weight` record to `Scope.calls`, which already
  holds the keywords). The reviewer (round 2 of the design) listed its blind spots: new-side indirection, positional
  weights to test helpers, string keys.
- `kept_text_check.py BASE`: every changed statement of the touched library modules, header changed or not.
- `tally.py BASE_LOG NEW_LOG`: per-node counts; its `RENAMED` table is part 0's (edit it per part).
- `part0_rewrite.py`, `part0_methods.py`: the scripted rewrites of part 0 (models for part 1's keyword moves).
- `part0_mutations.py SCRATCH`: the mutation runner (a list of (label, file, old, new, tests)); copy it per part.
- `part0_floor_smoke.py`: the batch on both Python environments.

**Pitfalls met (do not repeat):**
- **Never let a script re-wrap lines it did not create.** My `wrap_long.py` (scratch) rewrapped pre-existing long
  lines because of a `| {l}` in its membership test; it was undone by joining lines back against `HEAD`. Wrap only
  the lines the part added (`git diff -U0` `+` lines), by hand where a comment is involved, and **never re-flow a
  docstring paragraph to change one sentence** (the maintainer's rule, repeated by the orchestrator): split only the
  line that holds the change so the following lines stay byte for byte; a whole re-wrap is fine only where an inserted
  sentence forces it.
- Run the examples: a construction line I added in two examples named its result `batch`, shadowing the example's
  minibatch size; only the examples step caught it.
- A test-local subclass of the oracle constructed through a variable (`cls('probe', ())`) and `topt._setup(geom,
  oracle, ...)` calls escaped the scripted rewrites: a targeted run of the changed files first finds such sites fast.
- Do not introduce helper lambdas to shorten construction lines: they hide constructions from audit (b) (it flagged a
  COUNT mismatch); wrap the explicit calls instead.
- `pytest` under xdist: the gate's `run_gate.sh wait LOGDIR 170` is the way to wait (foreground commands are
  backgrounded after ~3 min); `timeout 175 tail --pid=PID -f /dev/null` works for a plain background run.
- The `typ.Any` rule (`K_BRIEF.md` §5; `sampling_definitions.py` exempt): each handover lists the `typ.Any`s left in
  the signatures it touched.
- Times measured: full `-v` suite at `-n 2` 34 min; doctest-modules 1 min; pages 20 s; examples 9 min; Sphinx 12.5 min;
  slow tier 24 min.

## Part 1: where it stands (the third implementer, from 2026-11-26 ~00:15 CT)

- **Step 1 done (00:15): audit (c)** is in `k1/diff_audit.py` (`--part 1`; `audit_c`, `read_reasons`; the walker now
  records every `weight=` / `block_weight=` / `full_weight=` keyword with its callee, `getattr(sdef, name)(...)`
  included, every `blocks_to_weight` call with its third argument and the name it is assigned to, and the plain
  assignments of a scope; `--files` restricts the paths). Its planted test, `k1/audit_c_planted.py` (a right
  conversion and three wrong ones: a block table passed as `full_weight=`, a block weight of another value, a removed
  table): all four classified as expected. Reasons go in `k1/full_weight_reasons.tsv` (7 tab-separated columns:
  file, scope, callee, keyword, expression, kind, reason); an unmatched reason line is listed STALE.
- **Step 2 done (00:25): the reference** (`backend/sampling_definitions.py`): the 37 signatures and 17 seed calls by
  `k1/part1_reference_rewrite.py` (whole-line replacements, counts checked); by hand `_r`, `_check_data_space(...,
  may_be_one)`, the new `_check_block_weight`, `_weight_squared(S, block_weight, full_weight, i, shape)`, `_dual_jet`,
  `_the_seed`, the bodies of `JtJp`, `f`, `r_block_sumsq`, `Jp_norm_sq`; the docstrings of `prose_edits.md` §6. Its 37
  module doctests pass. Departure: the block weight's signature comment drops the note's first word "one" (the line
  would be 124 columns).
- **Step 3 done (00:35): the pins.** `tests/test_sampling_definitions.py`: `TestTheWeightIsOfTheTypeOfZ` became
  `TestTheTwoWeights` (same four method names; brute force with neither / block alone / full per entry / full per slot
  written out / full with W of 1 / both; a new problem `distinct` with F, W, d, N_i all different; the refusals, the
  E3b coincidence, `y` with a size-1 W, edge or jet axis); `Problem.full_weight` became `Problem.block_weight` (the
  blocks), `Problem.arguments` passes `block_weight=`; the three formula tests read the placed weight
  `P.data(kind, case)[1]` for their expectations. The file passes (71 tests, 5,773 subtests). Oracle:
  `weighted_residual_two`, `weighted_two` in `tests/oracle_sweeps/oracle.py`, pinned in `tests/test_dense_oracle.py`
  `TestTwoWeights` (passes).
- **Step 4 (00:30, built; its run going):** the reference's callers: `test_sampling_variables.reference`,
  `test_sampling_corewise.reference`, `test_sampling_apply.TestByDefinition.check`,
  `test_sampling_entries.TestByDefinition.test_every_name` (the blocks, `problem.block_weight`), the stacks anchor
  (`full_weight=`, per entry), `test_engine_data_space.TestAgainstTheReference` (rewritten: patterns as
  (block, full) pairs, written-out forms, `y` written out; the old engine gets `blocks_to_weight(block)`, the full
  weight, or their product). The other files that import the reference pass it no weight.
- Audit (c) on part 1: `python3 k1/diff_audit.py HEAD --part 1 --scope-map
  TestTheWeightIsOfTheTypeOfZ=TestTheTwoWeights --out k1/part1_audit.txt` PASS; the reasons file
  `k1/full_weight_reasons.tsv` (38 lines) is written by `k1/part1_reasons.py AUDIT_TXT OUT` from a hand table
  (rerun it after any edit that moves a site: it keys on scope and expression). The audit now skips `subTest`
  labels and maps a renamed class's scopes (`--scope-map Old=New`).
- **00:35, the orchestrator's four points (the reviewer's first look) taken in:** (1) every pin's right-hand side is
  loops over dense arrays, no reference call (`TestTheTwoWeights.test_against_brute_force` already was; `g` and
  `JtJp` through pairings by loops, not `d/dt f`); (2) new law test
  `TestTheTwoWeights.test_every_name_that_reads_the_seed_reads_both_weights` (the 17 seed readers against
  `w_tilde=` a seed written by loops, both weights); (3) the engine-vs-reference case with both weights is
  `TestAgainstTheReference`'s pattern 'a block and a full weight' (engine gets `blocks_to_weight(b) * f`);
  (4) the block weight's signature comment is now the note's text with "None = ones" on a `#   ` continuation line
  (37 functions; `part1_reference_rewrite.py` updated to say so).
- **Evidence so far:** targeted run of the 12 reference-importing files + `test_dense_oracle.py` green (139 passed,
  15,992 subtests; before the law test); the reference's module doctests 37 passed; mutations
  `k1/part1_mutations.txt` (11, all caught; runner `k1/part1_mutations.py SCRATCH [LABEL_PART]`); audit (c)
  `k1/part1_audit.txt` PASS; kept-text `k1/part1_kept_text.txt` (43 changed = module docstring + 5 helpers + the 37
  public functions; 1 added, `_check_block_weight`). `k1/tally.py` takes `--part=1` (the class rename).
- **00:31: the full `-v` suite started** (`-n 2`, detached), log
  `scratchpad/implementer3/part1_suite_v.log` (to gzip into `k1/part1_suite_v.log.gz`; then
  `python3 k1/tally.py <part0 log unzipped> <part1 log> --part=1 > k1/tally_part0_vs_part1.txt`). Find it with
  `ps -eo pid,etime,args | grep "[p]ytest tests/ -v"`.
- **00:40: `K1_part1_HANDOVER.md` written**, its §3 waiting only for the suite's lines and the tally (marked
  PENDING). After the suite: gzip the log into `k1/part1_suite_v.log.gz`, run the tally (part 0's log unzipped in
  `scratchpad/implementer3/part0_suite_v.log`), fill the PENDING lines, report.
- **01:05: part 1 complete.** Suite green (1,890 passed, 5 skipped, 1 xfailed, 90,398 subtests,
  `k1/part1_suite_v.log.gz`); tally `k1/tally_part0_vs_part1.txt` (10 nodes, all accounted for in the handover);
  `K1_part1_HANDOVER.md` final. Nothing running. Next: the reviewer's review of part 1.

## Part 2: where it stands (01:25 CT, 2026-11-26)

- **Part 1 done, reviewed SIGN OFF (`K1_part1_REVIEW_r1.md`), committed `31e3d100`.** Ruling for part 2: the
  reference's own tests stop using `jets.blocks_to_weight` in part 2 (the three expectations of
  `tests/test_sampling_definitions.py` that read `P.data(kind, case)[1]`, and `Problem.data` itself): a loop placement
  of their own. Reviewer's note: the reference accepts a probe full weight whose modes disagree in their size-1 `W`
  pattern, so the engine's refusal of it is tested as a refusal on its own (no reference comparison).
- **Part 2's prose written in full** in `k1/prose_edits.md` §3 (3.1 to 3.10: the signature comments, the parameter
  entries, "The engine checks", the module docstring's `reads`, table rows, held-`Jp` and uniform paragraphs,
  `HeldVariables`, `_check_stacks`, the three checkers, the steps' comment, `_modes`/`_with_K`/`_weighted_sum`, the
  four steps and `r_step`, `jets._metric`, the oracle's bridge) and §3.11, the predicted red of part 2. Prose review
  round 1 NOT YET (`K1_part2_PROSE_REVIEW_r1.md`, two should-fix, four minor), all six folded by 01:35
  (`K1_part2_PROSE_RESPONSE_r1.md`): `_metric`'s dtype rule made exact
  (lowest precision of r and every weight; r and each weight cast to it; checked by `k1/part2_metric_dtype.py`; also
  in the note's §3 and §4.3); the four `Rule` rows in the table's overflow form, written out; `HeldVariables` and
  `_check_stacks` after-texts in full; the red list gains `test_block_sums::...::test_engine_and_oracle`. Waiting for
  the reviewer's re-read of the six points.
- **Part 2's build starts with:** the prose review's findings; then the engine (`sampling_variables.py`: signature,
  the three checkers replacing `_check_data_space`, `_ARGUMENTS`, `_UNIFORM_MASKS`, the rows, the uniform packing
  with `pack_if_ragged` and the always-masked full weight), the steps and `jets._metric`, the oracle's bridge line;
  then the tests of the note's §6.1 part-2 rows **plus** `test_contractions_sharding.py` and `test_sampling_graph.py`
  (engine calls with `weight=` outside the note's list, §3.11 item 5) and the ruling above; then the run that records
  the expected red per subtest (`k1/part2_EXPECTED_RED.txt`), audit (c) `--part 2`, the battery's engine rows, the
  mutations of §6.4's part-2 rows.
- Context of the third implementer: about 70% used at 01:25.

## Part 2: final state for tonight (01:50 CT, 2026-11-26), for a successor with no memory of the session

**Where K1 stands.** Parts 0 and 1 are built, reviewed and committed on `k1-wip` (part 1 is `31e3d100`). **Part 2's
prose is signed off after two rounds** (`K1_part2_PROSE_REVIEW_r1.md` NOT YET, `K1_part2_PROSE_RESPONSE_r1.md`,
`K1_part2_PROSE_REVIEW_r2.md` SIGN OFF with two re-fills, A and B, now folded into `k1/prose_edits.md` §3.2 and §3.9).
`k1/prose_edits.md` §3 is the one text the build uses; nothing needs merging. The note was made exact (not changed) on
`_metric`'s dtype in its §3 and §4.3. Part 2's build has not started; the tree is part 1's plus records under `dev/`.

**What the build review checks first:** the list at the end of `K1_part2_PROSE_REVIEW_r1.md` (the dtype of `_metric`
by a float32 block weight with float64 data, then the battery's engine rows bitwise with dtypes; the engine against
the reference with the pair on both sides, `K` and coinciding sizes, the block weight untouched by `_with_K`; the
refusals cell by cell of the note's §4.2 table, the modes' `W` pattern as a refusal on its own; junk in the padding of
`y` and the full weight, finite; `test_block_sums...test_engine_and_oracle` and the per-subtest expected red; the
`Rule` rows in the overflow form, the rest of the table unchanged), plus A and B of round 2.

**The order of the build, as I would do it:**
1. `jets._metric(r_X, block_X, full_X, gamma, xnp)` (private; reuse `_lowest_precision_dtype`, cast `r_X` and each
   weight, squares in that dtype, product only when both, then `* r_X`, `gamma` last), and check it against
   `data_metric` with `k1/part2_metric_dtype.py`'s cases (bitwise, dtypes). `data_metric` stays (deleted in part 5).
2. `sampling_steps.py`: `_modes` (array, block row, full array, edge), `_with_K` (full weight only), `_weighted_sum`,
   the four steps and `r_step`'s text, all through `jets._metric`; prose §3.6 to §3.8.
3. `sampling_variables.py`: the signature (§3.1 / note §4.2), `computed_names`; the three checkers sharing one reader
   in place of `_check_data_space` (§3.5; the block weight checked BEFORE `_cast`, which would read a tuple as a
   sequence of arrays); the uniform packing of a ragged `y` / full weight by `ut3_operations.pack_if_ragged(value, N)`
   (not `_pack_data_space`, which part 4 deletes); the masking loop (`:1910-1918`): `y` and the full weight always
   masked on the uniform layout for probe, the block weight never (no `_UNIFORM_MASKS` entry; `'full_weight'` takes
   `'weight'`'s entry); `_ARGUMENTS`; the four `Rule` rows in the overflow form written in §3.4; the docstring texts.
4. The oracle's bridge line (§3.10).
5. Tests: the note's §6.1 part-2 rows and §6.2 (`test_engine_data_space`: `TestTheUniformEdgeOfOne`'s first three
   become refusals, the `1e200` padding test kept; `TestTheCheck` re-ruled), **plus** `tests/test_contractions_sharding.py`
   and `tests/test_sampling_graph.py` (keyword only); the orchestrator's ruling: `tests/test_sampling_definitions.py`'s
   `Problem.data` and the three expectations that read `P.data(kind, case)[1]` (`TestOutputsAgainstDense` twice, the
   second-derivative test of `Kp`) get a loop placement of their own, no `jets.blocks_to_weight`; the engine
   comparisons pass `(block_weight, full_weight)` to both sides (part 1's `test_engine_data_space.TestAgainstTheReference`
   'a block and a full weight' pattern then compares the pair with the pair); asymmetric block tables at `(2,)` and
   `(2, 1)` (note §6.3); the new refusals of §6.3 part 2, the full weight's disagreeing `W` pattern across modes as a
   refusal alone (the reference accepts it).
6. Evidence: a targeted run of the changed files first (it finds missed sites fast); then the `-v` suite at `-n 2`,
   detached (33 min), recorded per subtest as `k1/part2_EXPECTED_RED.txt` and classified against prose §3.11; audit
   (c) `diff_audit.py 31e3d100 --part 2 --reasons k1/full_weight_reasons_part2.tsv` (keep part 1's TSV as its record:
   against base `31e3d100` its lines would all be STALE; write part 2's with a copy of `part1_reasons.py`); the
   battery's engine rows (`k1/battery.py`, `new` form for the engine only: the batch is still one-weight until part 4);
   the mutations of the note's §6.4 part-2 rows (copy `part1_mutations.py`); the kept-text check; the handover
   `K1_part2_HANDOVER.md`.

**Known, in no other file:**
- `pack_if_ragged` → `pack_vectors` packs a probe full weight only if its modes agree in everything but the edge, which
  the new check guarantees (check before packing).
- In the engine today, `weight` is a counted input for the dtype where a row reads it; both new weights must be, so a
  float32 block weight with float64 cores gives float32 (the note's §4.2 "dtype" bullet); the reference is not
  dtype-sensitive, so only the battery or a direct dtype assertion sees this.
- `computed_names` reads presence only; the two new keywords are "not read".
- `tests/_fits.py` and the frontend's translation are part 4's: part 2's red list (prose §3.11) is mostly theirs.
- Times on this laptop: targeted reference files ~1.5 min at `-n 2`; full `-v` suite 33 min; mutation pass ~3 min.

## Part 2: the build (the fourth implementer, from 2026-11-30 23:50 CT)

Scratch: `scratchpad/implementer4/` (session `7a03b046-...`).

- **Step 1 done (23:54): `jets._metric(r_X, block_X, full_X, gamma, xnp)`** after `_check_pair`. Its
  docstring is `prose_edits.md` §3.9 verbatim. Header: precise types where the note said `typ.Any` (`block_X`
  `Optional[Union[NDArray, float]]`, `full_X` `Optional[NDArray]`, `gamma` `Optional[Union[float, NDArray]]`), so the
  comment column is 60 and the comments are shortened (the names say "block"/"full"). Checked by
  `scratchpad/implementer4/metric_check.py` (bitwise and dtype against `data_metric` over r float32/64 x weight
  float32/64/int64 x gamma None/float/float32, as full and as block; two weights' dtype the lowest of three; an index
  loop on a packed probe `r` with `K`; per mode bitwise the packed; entries a number) and by
  `k1/part2_metric_dtype.py`: all pass. **`data_metric` is not changed** (it is the old metric the battery and the
  check compare with; it is replaced in parts 3 to 5), so `_metric`'s "the only place" holds once `data_metric` goes.
- **Step 2 done (23:57): the steps** (`sampling_steps.py`): the comment, `_modes`, `_with_K`, `_weighted_sum`, the four
  steps and `r_step`'s texts, all through `jets._metric`. The block weight is `typ.Optional[NDArray]` in the steps
  (the engine casts it to an array), so their comment column is 48. Two layout fixes of the signed-off prose: the
  `Jp_norm_sq_step` docstring's third line was 121 columns (re-split: "the block weight is / not."), and the
  over-long `value`/`r` comment lines of `_modes`, `w_tilde_step` and `_with_K` are wrapped (their headers change
  anyway).
- **Step 3 done (23:59): the engine** (`sampling_variables.py`): the prose by
  `scratchpad/implementer4/engine_prose.py`, the code by `engine_code.py` (exact replacements, counts asserted).
  Three line layouts beyond the prose: the module docstring's `reads` bullet re-filled from its changed line to its
  end (the prose's after-line dropped "read is the TT store it"); the held-`Jp` paragraph keeps the prose's short
  line "vector itself). The transposes"; `computed_names`' "the two weights" line (122 columns) re-filled with the
  next. `_ARGUMENTS`' comment's first fragment moved to its own line (the three after unchanged). The checkers:
  `_data_space_arrays` (reader), `_check_y`, `_check_full_weight`, `_check_block_weight`; the y / full weight packing
  moved after the checks. Module doctests of the three modules: 19 passed.
- **Step 4 done (23:59): the bridge** in `LeastSquaresOracle.query`, the comment of §3.10. No other library caller
  passes a weight to the engine.
- **Step 5 built (00:09): the tests.** `test_engine_data_space.py` rewritten per the note's §6.2 (the engine gets the
  reference's pair; `TestTheCheck` re-ruled cell by cell with new tests for the modes' agreement and the block
  weight's shape; the packed-edge test renamed `test_a_packed_object_has_the_edge_N`; new
  `TestAZeroBlockDeletesTheBlock`; `TestTheUniformEdgeOfOne`'s first three refusals, plus a junk-in-the-padding
  test with both weights); the other engine test files: the block weight from `problem.blocks(...)` (or the
  blocks themselves in `test_dispatch`), the full weight by keyword; `test_sampling_stacks`/`_uniform` Cases gain a
  `block_weight` drawn last; `test_least_squares_oracle`'s engine calls `full_weight=b.weight` (the bridge's form);
  `test_block_sums` engine half written out; `Problem.data` placed by a loop (ruling 38). Targeted run:
  `scratchpad/implementer4/targeted.log`.
- **00:28: targeted run done** (`scratchpad/implementer4/targeted.log`: 19 files, 148 failed counting subtests, 368
  passed, 24,133 subtests, 18 min). Every red section classified by `scratchpad/implementer4/sections.py`: the new
  rule refusing an old-form weight or `y` through the oracle's bridge (probe `blocks_to_weight` weights, an edge of
  1; derivative fits' `k!` table; apply weights with a jet axis of 1; `y` shared by W / edge 1), plus
  `test_block_sums`'s subtest count (`60 != 164`, a consequence) and `test_least_squares_oracle`'s
  `computed_names` row (the engine called in the bridge's form, as the note's part-2 row says). No engine-level
  test I rewrote is red.
- **Evidence so far:** battery `k1/battery_old_vs_part2.txt` (new form `part2` and dtype rows added to
  `k1/battery.py`; old record regenerated in `scratchpad/implementer4/battery/`): engine rows PASS, 2,312 bitwise,
  548 "both" to rounding, the dtype rows float32 on both trees; audit (c) `k1/part2_audit.txt` PASS with
  `k1/full_weight_reasons_part2.tsv` (written by `k1/part2_reasons.py`; `diff_audit.py` learned BTW-REASON for a
  deliberate removal); kept text `k1/part2_kept_text.txt`; mutations `k1/part2_mutations.txt` (11, all CAUGHT; a
  `coinciding` problem added to `TestAgainstTheReference` so the right-aligned block row fails by value).
- **00:34: the full `-v` suite started** (`-n 2`, detached), log `scratchpad/implementer4/part2_suite_v.log`;
  find it with `ps -eo pid,etime,args | grep "[p]ytest tests/ -v -n 2"`. After it: gzip into
  `k1/part2_suite_v.log.gz`; `k1/part2_EXPECTED_RED.txt`; the tally against `k1/part1_suite_v.log.gz`; then the
  page doctests, the examples, the module doctests (the orchestrator's point 3: red outside the suite recorded by a
  run); then the handover.
- **01:00: the first `-v` suite** (`scratchpad/implementer4/part2_suite_v_first.log`: 646 failed counting subtests,
  1,795 passed, 89,624 subtests, 24:38) and the non-suite steps (`scratchpad/implementer4/gate_outside_first/`:
  module doctests 321 pass, quickstart pass, pages 35 failed examples all in `docs/fitting_and_optimization.md` (5
  refusals and 30 NameErrors downstream of them), 4 examples fail on the refusal). `k1/part2_red.py` classifies
  every red node and subtest; one was mine: `test_jets.TestCheckers.test_no_backend_module_calls_a_checker`
  (forbids a call named `check` in the backend; the engine's loop variable was `check`): renamed `checker`
  (01:05), with `_data_space_arrays`' return element `NDArray`. A §3.11 prediction was wrong:
  `test_block_sums.TestSharedData` stays green (it wants only `y_block_sumsq`, which the oracle sums without the
  engine).
- **01:06: the suite again, then the four non-suite steps, chained and detached** (log
  `scratchpad/implementer4/part2_suite_v.log`, then `scratchpad/implementer4/gate_outside/`): the definitive record.
  Battery re-recorded on the final tree. After: gzip the log, `part2_red.py` into `k1/part2_EXPECTED_RED.txt`,
  the tally, `k1/part2_outside_suite.txt`, finish the handover.
- **01:40: part 2 complete.** The final suite (`k1/part2_suite_v.log.gz`: 645 failed counting subtests, 1,795
  passed, 89,625 subtests, 25:32), `k1/part2_EXPECTED_RED.txt` (172 nodes, 0 unexplained), the tally
  (`k1/tally_part1_vs_part2.txt`), `k1/part2_outside_suite.txt` (pages, examples, module doctests), the battery,
  the audit, the mutations and the kept text on the final tree; `K1_part2_HANDOVER.md` written. Nothing running.
  Next: the reviewer's review of part 2.
- **02:33: review r1 finding 1 fixed, as ruled** (`K1_part2_RESPONSE_r1.md`): `_metric`'s header comment and first
  sentence, its "callers" sentence (the public metrics are part 3's), `_omega_squared`'s last line; `jets.py` module
  doctests 14 pass. `prose_edits.md` §3.9 as built; §2.0 (new) and the end of §5 carry the "one place" and "callers"
  sentences to parts 3 / 5.
- **Next (started 02:34): part 3's prose round**, no library change: bring `prose_edits.md` §2 to "in full, before
  and after, against part 2's tree", plus a §2.x "what part 3 turns red or green, and the test files it touches".
- **02:35: part 3's prose round, where it stopped** (`prose_edits.md`, its status line at the top and one per section):
  in full: §2.0, §2.2 (the three metrics: headers with the `typ.Any` rule, docstrings, examples with outputs "to be
  pasted"), §2.5 (`check_data` exact on `y`; `_check_of_type_of_z` keeps the old rule for `check_weight` until part
  4), §2.6 (red/green of part 3 and the five test files it touches), `derivative_block_weight_to_taylor`. NOT YET:
  §2.1's "Before" (quote `jets.py:17-61` at part 2's tree) and the walk-through's two parenthesised pieces; §2.3 (the
  four converters, from `jets.py:324-543`); §2.4's `prepare_probe/apply_derivative_data` (from `jets.py:1117-1228`).
  The fourth implementer's context is near its end here: a successor continues from the status lines.

## Part 3: the prose (the fifth implementer, 2026-12-01 from 02:10 CT)

Scratch: `scratchpad/implementer5/` (session `7a03b046-...`).

- **Done (02:58): `prose_edits.md` §2 in full** (2.0 to 2.9), with §5 and §7 additions; `K1_part3_PROSE_NOTE.md`
  (what I wrote, the corrections to the fourth implementer's half, decisions P3-1 to P3-7, four points for the
  orchestrator). Not yet reviewed.
- **Tools.** `k1/part3_check_math.py` (dense loops, checks 1-7; check 8 with the scratch dir as argv[1] runs the
  prototype). In scratch: `proto_jets.py` (a throwaway implementation of every part-3 function on part 2's private
  helpers: a fair first draft of the build's code, checks and all), `run_doc.py FILE...` (runs a drafted docstring's
  examples against the prototype; flags lines over 120; a concatenated file shows a spurious failure where a closing
  `"""` follows an output), `sigs.py` (formats the signatures; `sigs_out.txt`), the drafts `module_doc_after.txt`,
  `doc_*.txt`, and `compose.py` + `section2_template.md`, which wrote §2 from the drafts and exact quotes of the tree
  (rerunning it would overwrite the hand fixes made after it: do not).
- **Build order, when asked** (after the prose review and part 2's commit): `jets._metric` text (2.0) and the routing
  of `data_metric`; delete the pair and `_omega_squared`; the private checks (from `proto_jets.py`'s `_probe_pairs`,
  `_apply_check`, `_full_ok`, `_block_ok`, `_lead_ok`, `_scale_ok`: no function named `check_*`); the nine functions
  with the texts of 2.1 to 2.4 pasted (not retyped: copy from `prose_edits.md`); `check_data` and
  `_check_of_type_of_z` (2.5); 2.6; 2.7; then the tests of 2.8 and note §6.3 part 3, the mutations of note §6.4 part
  3, the battery's metric and derivative rows (`k1/battery.py` has the `new` form's keywords), the `-v` suite and the
  expected-red record.

## Part 3: the build (the fifth implementer, from 03:28 CT 2026-12-01, on `367f3e3e`)

- **Step 0 done (03:30):** the engine's and `computed_names`' `block_weight` annotated
  `typ.Optional[typ.Union[NDArray, float]]` (own comment column, the signature's overflow form);
  `tests/test_engine_data_space.py`: `r_block_sumsq` in `TestAgainstTheReference.PLAIN`, and a packed `y` alone (no full
  weight) in `test_finite_junk_in_the_padding_of_y_and_the_full_weight`. The file passes (16, 406 subtests); M18 and
  M20 caught by it alone (`k1/part3_file_mutants.py REPO SCRATCH tests/test_engine_data_space.py M18 M20`).
- **Step 1 done (03:35):** `jets.py` by `scratchpad/implementer5/gen_jets.py` (texts read from `prose_edits.md` §2,
  bodies in the script; exact replacements asserted; do not rerun: it refuses a built file), then three long lines
  wrapped and the five refusal examples' messages pasted from a real run. `backend/fitting.py`: §2.7's two texts.
  Module doctests of `jets`, `fitting`, `sampling_variables`: 32 pass. `data_metric` against part 2's, 144 cases of
  dtype pairings, ragged and not, bitwise with dtypes (inline check; the reviewer's `metric_dtype_matrix.py` is the
  step-3 evidence). The prose's nit fixed (`prepare_apply_derivative_data`'s first paragraph re-filled; the module
  docstring's one-weight paragraph likewise, keeping literals whole).
- **Step 2 built (03:40), being run:** `tests/test_data_metric.py` (the seed check of
  `TestBlocksToWeight.test_through_the_metric...` onto the converters; new `two_weight_loop` and
  `TestTheThreeMetrics`: loops with both / either / neither weight, probe ragged and packed (zero padding out), apply,
  entries, `K` and `C`, coinciding sizes; a zero block; the §4.4 refusals cell by cell; the dtype rule, which catches a
  metric reading its dtype off the data alone); `tests/test_jets.py` (`TestDualJet` rewritten onto the converters
  with `dual_by_loops`: definition, pairing, round trip, no weight, zero weight / underflow with warnings as errors,
  refusals of §4.5, dtype, 0-d; new `TestTheDerivativeBlockWeight`: factorials written out, refusals, the objective on
  derivatives reproduced with a full weight passed as it is, P3-4 and P3-5, forms and validation; the `check_data` row
  at the old `:773` rewritten to the exact rule; `TestFrontendReach`'s not-re-exported list names the four
  converters; the module helper `interpolated_derivatives`, which sat between the old `TestDualJet` and
  `TestDerivativeData`, kept); `tests/test_type_laws.py` (the converters with the block weight); `tests/test_jax_absent.py`
  (the new functions in the subprocess); `tests/test_dispatch.py` (the case table's pair rows become the converters,
  the metrics, `derivative_block_weight_to_taylor` and `prepare_*`; the mixed-input cases include a jax block weight
  beside numpy data for each new function; the x64-off test onto the converters). `jets._turned_back` wraps its
  quotient in `xnp.asarray` (a 0-d quotient was a numpy scalar).
  Targeted run of the six files: log `scratchpad/implementer5/part3_targeted_v.log` (only part 2's red expected:
  `test_jax_absent::test_requests_for_jax_run_on_numpy_with_a_warning`, and part 2's `test_dispatch` red nodes).
- **03:58: steps 0 to 2 complete; step 3 partly done; I stop here (context).** `K1_part3_HANDOVER.md` section 3 lists
  what exists (targeted run `k1/part3_targeted_v.log.gz`: part 2's 20 red nodes in the six files, none new; module
  doctests; `k1/part3_mutations.txt` all caught; `k1/part3_metric_dtype_matrix.txt` 408/0;
  `k1/part3_data_metric_old_vs_new.txt` 144 bitwise) and what a successor runs next, in order: the `-v` suite
  (detached, `-n 2`) into `k1/part3_suite_v.log.gz` and `k1/part3_EXPECTED_RED.txt`, the tally against part 2's log,
  pages and examples, Sphinx `-W`, the weights audit and the kept-text check against `a6167bdb`. The orchestrator's
  four preparation points are in: integer dtype by the metric's rule (pinned), `None` refused by
  `derivative_block_weight_to_taylor` (tested), the new dispatch / jax-absent rows in green nodes with the block
  weight an argument of its own, P3-1 shown by the two files above. Nothing running.

## Part 4: the prose (the sixth implementer, 2026-12-01)

Scratch: `scratchpad/implementer6/` (session `7a03b046-...`).

- **Done: `k1/prose_edits.md` §8 in full** (status line at the top; §4 marked superseded by §8.2; §7's oracle item
  corrected), and `K1_part4_PROSE_NOTE.md` (decisions P4-1 to P4-8, the corrections to §1, §4, §7, five points for the
  orchestrator). Not reviewed.
- **Tools.** `k1/part4_check_math.py [PROTO_DIR]` (dense loops; 41 checks; with `scratchpad/implementer6` as argument
  it also checks `proto_fitting.py`, a throwaway prototype of the oracle's new helper and its two reductions: a fair
  first draft of `_y_metric_y_terms` for the build). `scratchpad/implementer6/check_section8.py SECTION REPO`: every
  `Before (`path:lines`)` fence verbatim at its lines, every After line within 120 columns (run it on
  `prose_edits.md` after any edit of §8: it reads the whole file's fences that follow a "Before"/"After" header).
- **Found:** `python -m doctest` with several files stops at the first failing one, so `run_gate.sh`'s pages step
  (CI's command) hides later pages; `docs/numerical_contracts.md` is red since part 2 and unrecorded. Run pages one by
  one for any red record.
- **For the build (after the prose review and part 3's commit):** the order I would take: the batch's fields,
  constructor, `_BATCH_LEAVES`, `data_metric`, `check` (with `jets._check_of_type_of_z(size_one=...)` and
  `jets._read_block_weight`), `take`; the oracle's helper from `proto_fitting.py` (add the masks from
  `frame_shape(frame)` and `N` from the packed width), the bridge removed; `pack_batch` with its three refusals,
  `pack_data` and `_pack_data_space` deleted; `jets` (§8.4); the translation (§8.7); `t3toolbox/fitting.py` (§8.8,
  per the ruling on P4-1); the pages (§8.9); then the tests of §8.11 (b) starting from `tests/_fits.py` (most red goes
  with it), a targeted run of the touched files, the `-v` suite, every page on its own, the examples, the audits, the
  battery's oracle rows and translated runs, the mutations of §8.11 (c).

## Part 3's review fixes (the sixth implementer, 2026-12-01 ~05:10 CT)

Done and recorded in `K1_part3_RESPONSE_r1.md` (findings 1 to 5; the class of finding 1 checked function by function),
`K1_part3_HANDOVER.md` §1 and §4, `k1/prose_edits.md` §2.10 (the diff of `jets.py`), `k1/full_weight_reasons_part3.tsv`,
`k1/part3_audit.txt`. Ran: `test_jets.py` + `test_data_metric.py` (62 passed), the touched `test_dispatch` tests,
`test_type_laws.py`, `jets.py` doctests (22). Not run: the suite (the reviewer's).

## Part 4: for the builder (written for an agent who has not seen 2026-12-01)

**Where things stand.** Parts 0 to 2 committed on `k1-wip`; part 3 built, reviewed (r1 NOT YET, its fixes made, see
above), to be committed by the orchestrator before part 4's build starts. Part 4's prose is `k1/prose_edits.md` §8,
with the orchestrator's rulings folded in (`K1_part4_PROSE_NOTE.md`, "The orchestrator's rulings"): P4-1 the six
re-exports in part 4, P4-3 the oracle's helper checks shapes (not optional), P4-4 to P4-8 accepted. Its prose review
may change §8: build from §8 as it stands after that review, pasting texts (never retyping: copy the After blocks).

**The order of the build** (each step's texts are §8's subsection in brackets):
1. `backend/fitting.py`: the batch's fields, `__init__`, the `TypeError` text, the field loop, `_BATCH_LEAVES`
   (§8.1.3); `data_metric` (§8.1.4); `check` (§8.1.5: `jets.check_data`; `jets._check_of_type_of_z(...,
   size_one=('W', 'C'))` for the full weight; `jets._read_block_weight(..., (len(shape),) + F | F | (), kind, order,
   'LeastSquaresBatch.check')`); `take` (§8.1.6); the oracle (§8.1.8-9): delete `_arrays_of`, `_y_times_metric_y`,
   `_y_metric_y`, `_y_block_metric_y`; add `_y_metric_y_terms`; the bridge's two comment lines go; the two reductions
   in `query`.
2. `backend/jets.py` (§8.4): `_check_of_type_of_z` with `size_one` (keep `y`'s message words: tests match "the data
   y", "(mode %d) has shape", "of the type of z"); `check_weight` deleted with its `__all__` entry and every text of
   the table in §8.10; the module docstring's edits; `data_metric`'s two sentences and its doctest; `_metric`'s
   callers sentence.
3. `backend/uniform_fitting.py` (§8.2): `pack_batch` with its three refusals before any packing; `pack_data` deleted
   (and `__all__`); `ut3_operations._pack_data_space` deleted.
4. `backend/optimizers.py` (§8.5: the `omega` definition line at `:307`, the four resolution lines, `:726`),
   `backend/optimizer_display.py` (§8.6).
5. The translation, `t3toolbox/optimizers.py` (§8.7): plain probe `block_weight=` the broadcast row; derivative kinds
   through `prepare_{probe,apply}_derivative_data`; a single-array probe dataset unpacked first
   (`ut3_operations.unpack_vectors(data, shape)`, before `_shared_by_the_stack`); no `blocks_to_weight` /
   `prepare_derivative_data` left in the module.
6. `t3toolbox/fitting.py` (§8.8): the six re-exports (import lines and `__all__`), the module docstring's list,
   `prepare_batch`'s word.
7. The pages (§8.9): `docs/fitting_and_optimization.md:427-438`, `docs/numerical_contracts.md:93-95`; outputs pasted
   from a run.
8. The tests (§8.11 (b)), starting with `tests/_fits.py` (`fit(..., block_weight=, full_weight=)`,
   `derivative_fit(..., block_weight=)`, `shared_over`/`at_element` on `y` and the full weight only, `old_vocabulary`
   mapping its old `weight` to the block weight): most of the red goes with it. Then the rest of (b).
9. Module doctests of the changed modules; paste every "to be pasted" output from a run.

**The prototype in scratch** (`scratchpad/implementer6/proto_fitting.py`, may be gone after a reboot): `terms(kind,
order, y, block, full, W, C, mode_sizes, uniform_N=None)` is a working draft of `_y_metric_y_terms` (the shape check,
the per-mode ragged path, the packed path with `pack_vectors`, the mask by selection with the zero of the dtype, one
product); `y_metric_y` and `y_block_sumsq` are the two reductions. It is numpy only and takes its sizes as arguments:
the library's reads `F` from `batch.order`, the mode sizes from `sampling_variables.frame_shape(frame)`, the layout
from `frame_form(frame)`, `N` from the frame's supercore (`np.shape(frame[0])[-1]`), `W` from `batch._W()`, `C` from
`_stack_of_frame(frame)`, and dispatches by `get_backend(False, tree_contains_jax((y, block, full)))`.
`k1/part4_check_math.py PROTO_DIR` checks it against loops; point it at the library's helper once built (or keep
the prototype as the second implementation the loops pin).

**Test files the note's §6.1 missed** (by `ast`; each constructs a batch with `weight=`, or calls `check_weight` or
`pack_data`): `tests/test_transposes_typed.py` (`:249`, `:262`), `tests/test_type_laws.py` (`:86`),
`tests/test_sampling_typed.py` (`:294`), `tests/test_data_preparation.py` (`:94-106`), `tests/test_data_metric.py`
(`TestBatchMethod`), `tests/test_jets.py` (the `check_weight` rows and the pin at `:870`; `TestFrontendReach`),
`tests/test_jax_absent.py:182`. §8.11 (b) has every file with what changes.

**How the red turns green, and how to record it.** The red since part 2 is `k1/part2_EXPECTED_RED.txt` (172 nodes,
per subtest, each with its cause and route); §8.11 (a) maps each cause to the change that removes it. Part 4 must end
green: no node of that list red, nothing new red. Record it as part 2 did: the `-v` suite at `-n 2`, detached
(`run_gate.sh --detach`, about 26 min), gzipped into `k1/part4_suite_v.log.gz`; `k1/tally.py` against
`k1/part2_suite_v.log.gz` (or part 3's log if the reviewer kept it) with every node that appears, disappears or
changes its subtest count accounted for by name (`--part=` maps renames: write the part-4 renames into its table);
`k1/part2_red.py`'s method if anything stays red. **The pages:** `python -m doctest` with several files stops at the
first failing one; the orchestrator changed `run_gate.sh` to run each page on its own; part 3's per-page red is
`k1/part3_pages_by_page.txt` (two pages); both must be green. The examples (14) must be green (the four red ones are
old-form and translated).

**Pitfalls (each met in this slice):**
- Never re-flow a docstring paragraph to change a sentence; split only the line that changes (§8 says which lines
  each After re-fills). Never let a script re-wrap lines it did not create. Check `git diff` for stray reflows.
- Scripted test edits miss sites: a test-local subclass constructed through a variable, a helper's positional
  weight, `dc.replace(batch, weight=...)`, `**kwargs` dicts. Run the changed files first (targeted), then the suite.
- A name introduced in an example can shadow the example's own variable (a construction line named `batch` once
  clobbered a minibatch size); run the examples.
- `tests/test_jets.py::TestCheckers::test_no_backend_module_calls_a_checker` forbids a backend call of a function
  named `check*` other than the expected ones (and a local named `check`); the batch's `check` may call only
  `check_sample` and `check_data` publicly, the rest through private readers.
- `y` exact on `W`: tests that hand the oracle a `y` with a size-1 `W`, jet or edge axis are rewritten with `y`
  written out to `z`'s shape (the same values; `np.broadcast_to` then a copy if it must be writable), and the old
  form becomes one refusal test; a full weight with a structural axis of 1 likewise (a reason line each in the
  weights audit, `k1/diff_audit.py <part 3's commit> --part 4 --reasons k1/full_weight_reasons_part4.tsv`, the file
  written by a copy of `k1/part2_reasons.py`).
- For apply and entries a `blocks_to_weight` output passed as `full_weight=` is legal and bitwise the block weight's
  metric: only the audit tells a wrong conversion from a right one. Pass blocks as `block_weight=`.
- The prepare functions return the data themselves at `order = ()` (documented alias); the block weight is always a
  new array (part 3's fix). Do not write into returned data in tests without a copy.
- Probe derivative data must be ragged for `prepare_probe_derivative_data` (a single array raises naming
  `unpack_vectors`); the harness's `derivative_fit` does not unpack (the translation does): a test passing packed
  derivative data through the harness raises, by design.
- `subTest` labels are builtins (`repr(order)`, `np.dtype(...).name`).
- Masking by selection: the zero has the array's dtype (`xnp.zeros((), x.dtype)`); `where`, never boolean indexing;
  mask before `_metric` casts (a float64 `1e200` in the padding becomes `inf` in float32 otherwise).
- Times on this laptop: full `-v` suite at `-n 2` about 26 min; pages 20 s; examples 9 min; Sphinx 12.5 min; slow tier
  24 min (serially, K1 touches the optimizers' path: part 5's gate, but run it if part 4's battery shows a changed
  optimizer path). One heavy run at a time; nothing left running at the end of a turn.

## Part 4: the build plan (the seventh implementer, 2026-12-01)

Scratch: `scratchpad/implementer7/` (`sites.py REPO`: the part's sites in `tests/` and `examples/` by `ast`;
`section8.md`, §8 cut out for `scratchpad/implementer6/check_section8.py`). Wrote `K1_part4_BUILD_PLAN.md` (findings on
§8, the build order, the evidence); no library change, no test run. Waiting for part 3's commit and part 4's prose
sign-off before building.

## Part 4: the build (the seventh implementer, from 2026-12-01, on `914ee32d`)

Scratch: `scratchpad/implementer7/`. The build scripts there paste §8's After blocks (`sec8.py`: `blocks(heading)` reads
the ```text blocks of a subsection; `replace_once` asserts one occurrence). **Do not rerun them**: each refuses a built
file (its Before text is gone). `libshim/proto_fitting.py` gives `k1/part4_check_math.py` the library's helper in the
prototype's interface (checks 1 and 2 pass on it: the two sums against loops, `inf`/`nan` in the padding, `take`;
check 3 compares with the deleted one-weight helpers and stops there, as it must).

Prose first (the orchestrator's two points on review r2): §8.1.8's helper docstring and §8.11 (c) carry the reviewer's
sentence (the shapes chosen by the frame's layout: on a ragged frame every probe object mode by mode against `N_i`, a
mode-leading array included); `k1/part4_sites.py`'s keep table is keyed by (file, name) (`KEEP_FILES`; still 226 sites).

- **Step 1 done (backend).** `backend/fitting.py` (§8.1: the fields, `__init__`, `_BATCH_LEAVES`, `data_metric`, `check`,
  `take`; `_y_metric_y_terms` with its private `_check_data_space` (over `jets._check_against_z`) and `_selected` (the
  mask by selection); the four old helpers deleted; the bridge gone; the reductions in `query`, the terms once);
  `backend/jets.py` (§8.4: `check_weight` deleted, `_check_of_type_of_z` with `size_one` over the new core
  `_check_against_z`, the texts); `uniform_fitting.py` (`pack_data` deleted; `pack_batch` with its three refusals,
  in order, before any packing); `ut3_operations._pack_data_space` deleted; the texts of `backend/optimizers.py` and
  `optimizer_display.py`. Two lines re-split for width beyond §8 (`_take_data_space`'s `value` comment and its
  docstring; `pack_batch`'s third refusal). Module doctests: fitting 53, jets 252, uniform_fitting 13, ut3_operations
  6, optimizer_display 38, backend optimizers 71, sampling_variables 71, all pass; every "to be pasted" pasted from a
  run (the refusal lines too). The helper's refusals checked by hand: a `(n+1,)` block weight at `d = n + 1` (ragged
  and uniform), a padded `y` on a ragged frame, a ragged mode wider than `N_i` within `N` on a uniform frame, a `y`
  with a `W` of 1: each refused; a good packed batch passes.
- **Step 2 done (translation, re-exports).** `t3toolbox/optimizers.py` (§8.7: the texts; `_old_fit` with
  `block_weight=`, the derivative kinds through `prepare_{probe,apply}_derivative_data`, an old packed probe dataset
  unpacked first; `ut3_operations` imported); `t3toolbox/fitting.py` (§8.8: six re-exports in the docstring's order,
  each old name at the end of its group; the list; one word). `TestTheTranslation`: its pinned tests pass; only
  `test_each_old_form_is_the_new_form` is red (it reads `batch.weight`: step 5 converts it).
- **Step 3 done (pages).** `docs/fitting_and_optimization.md` and `docs/numerical_contracts.md` (§8.9), each run on its
  own: both pass (outputs pasted; `numerical_contracts.md`'s outputs below the rewrite unchanged).
- **Red now, by design (steps 4 and 5 turn it green):** every test that builds a batch with `weight=`, reads
  `.weight`, calls `check_weight` or `pack_data` (the scan's 226 sites less the library's and the pages'), every fit
  through `tests/_fits.py` (its `weight=`), `tests/test_oracle_data_space.py` and `tests/backend/test_uniform_fitting.py`
  at collection or on `pack_data`. No suite run has been made on this tree.
- **Next:** step 4, `tests/_fits.py` (build plan §2); then step 5, the tests file by file by the scan's table
  (`python3 k1/part4_sites.py . --detail`), the new tests of note §6.3 and §8.11 (b); then the evidence of plan §3 and
  the orchestrator's message (the battery with its matcher fixed first, `old` from `282b46a9`; the full gate with the
  slow tier serially; the audits; the mutations; the examples against `282b46a9`).
- **Step 4 written (the harness), not yet run through its callers.** `tests/_fits.py`: `fit(..., regularizer=None,
  block_weight=None, full_weight=None, order=())`, `derivative_fit(..., regularizer=None, block_weight=None,
  shape=None)` through `prepare_{probe,apply}_derivative_data`; `shared_over` / `at_element` on `y` and the full weight
  only; `old_vocabulary` passes its 2026.5.0 weight as `block_weight=`; the module docstring's builders paragraph.
  It imports; every caller that passes `weight=` to `fit` / `derivative_fit` is red (`TypeError`) until step 5 renames
  the keyword (22 calls, the scan's table).
- **The four examples red since part 2 now run** (exit 0 each, after steps 1 and 2): `fit_hilbert_uniform_probe_
  derivatives_newton_cg`, `fit_per_mode_weight_probes`, `fit_probe_display`, `fit_shared_factors_jetted_probes`; their
  outputs in `scratchpad/implementer7/ex/*.log`, **not yet compared with `282b46a9`'s** (that comparison is part of the
  evidence: run all 14 on a `git archive` of `282b46a9` and on part 4, diff the printed numbers).
- **Stopped here (the seventh implementer's context, 2026-12-01).** The tree is importable; nothing is running. A
  successor starts at step 5 (the build plan §2; the scan's table is the list of what to convert), then the evidence.

## Part 4: the tests and the evidence (the eighth implementer, from 2026-12-01 06:10 CT)

Scratch: `scratchpad/implementer8/` (`subs.py`: `sub(path, old, new)` asserts one occurrence; every conversion is a
pasted Before/After, checked by a targeted run). Steps 1 to 4 read and found sound (nothing questioned so far).
- **Converted, targeted run green:** `test_transposes_typed`, `test_sampling_typed` (per-entry weights:
  `full_weight=`), `test_type_laws` (the law on `block_weight=` the blocks), `test_data_preparation` (the batch's
  `check` with the blocks as its block weight), `backend/test_zero_reference`, `backend/test_uniform_fitting`
  (`TestPackSampleAndData` on `pack_batch`; the padding asserted zero; the block weight passed through),
  `test_jets` (the `check_weight` rows rewritten **in place** on the batch's `check`, as a full weight, re-ruled; a
  departure of place from §8.11 (b), which put them in `test_oracle_data_space.TestCheckBatch`), `test_fitting`,
  `test_least_squares_oracle` (its two oracles on `oracle_sweeps/oracle.py`'s `weighted_two`), `test_data_metric`.
- **`test_oracle_data_space` rewritten** (green, 15 tests): every old size-1 pattern on `y`'s non-`C` axes and the
  full weight's structural axes written out (`written_out`, `np.broadcast_to`); new `TestCheckBatch.test_each_part_
  wrong_with_both_weights`, `TestPacking.test_pack_batch_refuses_what_packing_would_hide`, `TestTheOraclesOwnSums`
  (two tests: `inf`/`nan` in the padding read by nothing, the engine's rule when the engine is not asked);
  the named laws with a block weight beside (zero sample, stacked separate, unbiased). `TestFResolution`: a fifth
  trial with both weights (count 120 -> 150). The orchestrator's point 2 is how the `inf`/`nan` test is written.
- **To do from the orchestrator's message (2026-12-01):** (1) a test pinning that the packed old-form probe dataset
  on a uniform `x0` runs and equals the ragged old form bitwise (a refusal that became a run: a departure in the
  handover); (3) written-out weights moving `Jp_norm_sq` by 1e-16: the battery's rounding class, rows listed.
- **Converted (step 5 done, scan exits 0, 2026-12-01 ~07:30 CT):** also `test_block_sums`, `test_dispatch`,
  `test_jax_absent`, `test_optimizers_frontend` (+ the orchestrator's point-1 test `test_a_packed_old_probe_dataset_
  on_a_uniform_start_is_the_ragged_one`, not yet run), `backend/test_optimizers`, `backend/test_curvature`,
  `backend/test_optimizer_display` (+ the validation block-weight refusal), `backend/test_uniform_curvature`.
  `k1/part4_sites.py`: one keep row added (`test_dispatch.py`, `case.weight`: an engine Case's field). Next: a
  targeted run of the heavy files, then the `-v` suite detached.
- **06:31 CT: the `-v` suite started** (`-n 2`, detached, log `scratchpad/implementer8/part4_suite_v.log`).
- **The weights audit**: `k1/part4_reasons.py` (rules, first match wins) writes `k1/full_weight_reasons_part4.tsv`
  (159 lines); `diff_audit.py 914ee32d --part 4 --reasons ...` PASS (rerun at the end, the tree may move).
- **The battery** (`k1/battery.py`): matcher fixed (`rounding_reason(key)`), rows added (data metric, take / pack of
  a full weight, `harness_rows`, old-form apply/entries derivatives, packed probe on a uniform x0 as an EXPECTED
  CHANGE compared with its ragged twin bitwise); not yet run. Old trees extracted: `scratchpad/implementer8/old`
  (282b46a9), `.../p3` (914ee32d). `scratchpad/implementer8/run_examples.sh TREE OUTDIR` for the examples.
- **07:05 CT: the `-v` suite is GREEN** (1908 passed, 5 skipped, 1 xfailed, 90,809 subtests, 34 min;
  `k1/part4_suite_v.log.gz`); all 172 recorded nodes pass; tally vs `k1/part3_fixed_suite_v.log.gz` in
  `k1/tally_part3_vs_part4.txt` (190 nodes differ: the 172, plus 18 accounted for in the handover; 3 of them are part
  3's review fixes made after that log was taken). Next: doc steps, examples, battery, mutations, Sphinx, slow tier.
- **07:10 CT: doc steps green** (modules 327, quickstart, 47 pages); **battery PASS** (`k1/battery_old_vs_part4.txt`:
  7968 bitwise + 1620 rounding (both weights, the uniform own sums); engine rows vs part 3 2860/2860 bitwise,
  `k1/battery_part3_vs_part4_engine.txt`; records in `scratchpad/implementer8/bat/`). Examples (new then old tree)
  and the mutations (`k1/part4_mutations.py`, out in `scratchpad/implementer8/mut/out.txt`) running detached.
  Left: compare the examples, Sphinx, the slow tier, the handover's §3 rest, §4, §5.
- **07:35 CT: mutations 18/18 caught** (`k1/part4_mutations.txt`); **the 14 examples exit 0 on both trees, printed
  output identical to 282b46a9's but the wall times** (`k1/part4_examples_logs.tar.gz`). Sphinx then the slow tier
  started detached (`run_gate.sh --detach -l scratchpad/implementer8/gate_sphinx sphinx slow`).
- **08:10 CT: part 4 complete.** Sphinx PASS (0 warnings), slow tier PASS (52 passed, 13,076 subtests,
  `k1/part4_slow.log.gz`); scan exit 0; audit PASS. `K1_part4_HANDOVER.md` written. Nothing running.
- **Review r1 answered** (`K1_part4_RESPONSE_r1.md`): five findings fixed; touched files rerun green; Q18-Q20 caught.

## Part 5: the prose and the plan (the ninth implementer, 2026-12-01, on `ff31188e`)

Scratch: `scratchpad/implementer9/`. No library, test, page or example change; no test run.
- **Written:** `k1/prose_edits.md` §9 (part 5's texts in full; §5 marked superseded; §9.10 the corrections to §5 and
  §7), `K1_part5_PLAN.md` (the build order, the tests with their oracles, the end-of-K1 evidence, the final list for
  the later slices, the `typ.Any` table, decisions P5-1 to P5-6).
- **Tools (in `k1/`):** `part5_sites.py [REPO] [--detail] [--kind K]` (the scan; 16 s; exit 1 while a site to act on is
  left; its `RULES` table gives each site its verdict by file and scope, first match; the private helpers only the
  old functions use are computed, not listed); record `part5_sites_ff31188e.txt` (233 sites). `any_table.py [REPO]`
  (the `typ.Any`s of every header that differs from `282b46a9`, comments included); record `any_table_ff31188e.txt`
  (83). In scratch: `compose9.py` + `head9.md`, `mid9.md`, `tail9a.md`, `tail9b.md` wrote §9 (Before blocks read from
  the tree; rerunning it on a built tree would quote the built text: do not); `check9.py SECTION_MD REPO` (every Before
  verbatim at its lines, After lines within 120; run it on §9 only, the older sections quote older trees);
  `subs.py REPO [--apply]` (§9.3's 22 lines: prints them, or applies them in the build, asserting each form).
- **Pitfalls:** the scan must not read the batch's method `data_metric` (a `def` inside a class, a `:py:meth:` role,
  `<x>.data_metric(` on a non-module receiver) or `tests/test_uniform_manifold.py`'s own method `_check_pair` as the old
  names; it reads top-level `def`s only. `_taylor_weight` is not an old-only helper (`_taylor_block_weight` calls it):
  P5-2 folds it. A fixed substitution that lengthens a 119/120-column docstring line forces a re-fill: §9.3 shortens.

## Part 5: the build (the tenth implementer, from 2026-12-01, on `ff31188e`)

Scratch: `scratchpad/implementer10/`. Notes: `K1_part5_BUILD_NOTES.md` (§5 the orchestrator's rulings).
- **Step 0 done:** the prose review's findings folded (`k1/prose_edits.md` §9.11; plan §1, §4, §5;
  `K1_part5_PROSE_RESPONSE_r1.md`); the scan's reason string fixed.
- **Step 1 done (tests re-based, old functions present):** `test_data_metric` (TestStructure gone but
  `test_every_argument_is_required`; TestBlocksToWeight → TestTheBlockWeighting; the "never grows r" rows),
  `test_jets` (three TestDerivativeData tests and `random_weight` gone; two re-based; TestCheckers placement),
  `test_type_laws`, `test_sampling_typed` (two re-based, `misfit_by_hand`), `test_block_sums`, `test_dispatch`,
  `test_jax_absent`, the PREP texts. Witness: `k1/part5_rebase_witness.txt` (592 bitwise, 43 rounding, 5 dtype = part
  3's documented float block weight; no differs, no old refused), run log `k1/part5_witness_run.log.gz`; planted
  check in scratch (`planted/`), placements 28/28. Scripts: `scratchpad/implementer10/edit_*.py` (do not rerun).
- **Step 2 done:** `t3toolbox/fitting.py` (§9.2) and `TestFrontendReach` ("Fourteen"; the four in the absent list).
- **Step 3 done:** `jets.py`: the eight spans cut by `ast` (the seven of §9.1.7 and `_taylor_weight`), the fold, the
  module docstring (§9.1.1-3, "still"), `__all__`, `_metric` (§9.11), the `typ.Any`s of `jets.py` (decision 77).
  `jets` doctests 17 pass; the five jets test files pass. Script `scratchpad/implementer10/step3.py` (do not rerun).
- **Step 4 done:** `subs.py --apply` (22 lines), `sampling_steps._modes`' return expanded, `backend/fitting.py:384`,
  `signature_style.md` (the example verbatim from `probing.py`, checked by `diff`). Module doctests of the nine
  touched modules 134 pass; the page passes. **Step 5:** scan exit 0 (8 KEEPs: the three of §9.6, the batch's method
  named in `jets.py:41`, the four in `TestFrontendReach`'s absent list; two KEEP rules added, `BUILT` read off `jets.py`),
  record `k1/part5_sites_built.txt`; `part4_sites` and `k0_inventory --check` exit 0; `any_table` 67.
  `k1/part5_witness_run.log.gz` is ignored by git (add with -f).
- **Evidence so far (10:40):** battery old→new PASS (7,968 bitwise, 1,620 rounding, the one expected change;
  `k1/battery_old_vs_new.txt`), part 4→part 5 9,594 bitwise (`k1/battery_part4_vs_part5.txt`); r9 PASS
  (`k1/r9_old_vs_part5.txt`, pairs bitwise), r10 PASS numpy and jax (`k1/r10_old_vs_part5*.txt`); surface
  (`k1/surface_*.txt`); floor syntax 57 files (`k1/part5_floor_syntax.txt`). Records in `scratchpad/implementer10/`.
  **Running (detached, 10:10):** `scratchpad/implementer10/chain.sh` = the `-v` suite, then the doc steps, examples,
  Sphinx (`gate/`), then the slow tier (`gate_slow/`); status in `chain.status`, memory in `mem.log`. Written, not run:
  `k1/part5_mutations.py` (after the chain), `k1/tally_chain.py` (planted check passes). Not written: the
  positional-binding extension of `diff_audit.py`. Handover draft `K1_part5_HANDOVER.md` (§3, §7, §8 PENDING).
- **Part 5 built and its evidence run (11:45):** suite green (1,898 passed, 90,624 subtests), doc steps, examples,
  Sphinx, slow tier green; battery, r9, r10 PASS; mutations 9/9; tally chain done. `K1_part5_HANDOVER.md` written; its
  §8 lists what is left (the audit extension and whole-K1 weights audit, audit (b) comparison, the `tttt` runs).
  Nothing running.

## K2: for the builder (written by the K2 implementer, 2026-12-01, after design revision 1)

**Where it stands.** `K2_DESIGN_NOTE.md` revision 1, answering `K2_DESIGN_REVIEW_r1.md` in `K2_DESIGN_RESPONSE_r1.md`;
the orchestrator ruled O1 to O5 and D1 (all in the note's §9). Round 2 of the review and the orchestrator's approval
come before the build. Open with the maintainer: the union alias (O6); until he answers, none.

**What to paste, not retype.** `k2/packing_draft.py` is the module, texts and code (its doctests pass); its private
`_check_against_z` carries a placeholder docstring "(moved verbatim from jets; body unchanged)": paste the real one,
`jets.py`'s text with prose §2.4's two replaced paragraphs. Every other text is in `k2/prose_edits.md` §2 (before and
after).

**The order of the build** (note §7):
1. `common.py`: `RaggedOrPacked` with its docstring (no colon in its first line: napoleon reads one as `Type :`), in
   `__all__`; `xcat`'s sequence branch `return tuple(x) + tuple(y)`; the three headers.
2. `backend/packing.py` from the draft. `sampling_variables.frame_stack_shape` (prose §2.5) after `frame_shape`, in
   `__all__`.
3. `jets.py`: `import t3toolbox.backend.packing as packing`; delete `_check_against_z`; `_check_of_type_of_z` calls
   `packing._check_against_z`; `affine_jet` (header, `m == 0` returns `tuple(ww)` for a sequence, the mixed-form
   `TypeError`s and its `Raises`, prose §2.2 (b), (e)); `probe_data_metric`'s header (§2.2 (c)); the six texts and two
   doctest imports (§2.2 (a)).
4. `fitting.py` (§2.3: the import, `_check_data_space`, `_stack_of_frame` gone, the call and three texts);
   `ut3_operations.py` (§2.6: the two definitions replaced by the re-export line; the module docstring);
   `uniform_fitting.py` (§2.7). Module doctests of the seven modules.
5. `tests/test_packing.py` (note §6.1) and the edits of §6.2: `test_import_graph.py:169` (+ the `packing` pin),
   `test_jets.py:865` (the checker names), `test_sampling_definitions.py:2175` (`assertIs` per member of a tuple) and
   `:2201` (`TypeError`, plus a row for an array beside a ragged `ww`), `test_dispatch.py` (one test under `jit`),
   `test_jax_absent.py` (the jets script). A targeted run of the touched files first.
6. The scan `k2/k2_sites.py` on the built tree; `k1/any_table.py`; the grep of the old path (no `:py:` role names
   `ut3_operations.pack_vectors` / `unpack_vectors`); the mutations of §6.3; the gate (`run_gate.sh --detach -n 2`),
   the tally against `k1/part5_suite_v.log.gz`; the surface by a copy of `k1/reviewer_tools/r10_surface.py` with
   `packing`, `common`, `sampling_variables` added; the floor (`tttt`) on the new and edited test files.

**The prototype.** `python3 k2/proto_edit.py TREE`, run inside a `git archive 6229d101 t3toolbox tests pyproject.toml`
copy, copies the draft in and makes the code edits of the five existing modules (not their texts). It is good for: the
draft's doctests, `k2/rule_table_packing.py` (172 cases), `k1/reviewer_tools/r10_rule_table.py` (1,308), and a
targeted test run (expect exactly 3 red: the import pin, `:2175`, `:2201`). It is not the build: the texts of prose §2
are not in it.

**Pitfalls.** Never run tests beside Sphinx (a trial build takes ~15 min). The two planned test edits are behaviour
changes, recorded as such (D11, the ruled `TypeError`). The re-export is invisible to autoapi: a role to the old path
renders nothing and raises no warning. `check_vectors`' messages say `vectors[i]` (the old said `ww[i]`): the old
tables' rows match words, so carry the new words into `test_packing.py`. `jets.py:1814` is 121 columns already (not
K2's). The scratch prototype is deleted; `k2/proto_edit.py` remakes it.

## K2: the builder (from 2026-12-01 afternoon)

- `K2_BUILD_NOTES.md` (orientation, B1 to B9; §7 the orchestrator's rulings). Design revision 2 is mine
  (`K2_DESIGN_RESPONSE_r2.md`): R2-1 (a number is a 0-d array: `_is_member`), R2-2 (`affine_jet`'s modes), B1
  (`_form`, `_given`), B2, B3 to B5, B7, B8, F1 to F5. `k2/proto_edit.py` now also makes R2-2's code edit.
- My attack script `k2/builder_attack.py` (`PYTHONPATH=<tree> python -B k2/builder_attack.py`): 211 cases, all as
  expected on the revised prototype, current env and `tttt`.
- Build order and evidence: `K2_BUILD_NOTES.md` §4, §5, §7 (re-export first and alone, then a targeted run; stop and
  report if anything turns red there).
- `k2/core_compare.py [FILE]`: the moved core against `jets.py` at `6229d101` (body byte for byte; the header differs
  exactly in `value`'s annotation). Design revision 2 also carries F1 to F5 and the maintainer's types ruling (O6).
- **K2 built (2026-12-01, ~16:15 CT):** `K2_HANDOVER.md`. Records in `k2/` (`k2_suite_v.log.gz`, the tally) and
  `k2/records/` (not `k2/build/`: `.gitignore` ignores `build/`). Tools: `k2/message_witness.py`, `k2/mutations.py`,
  `k2/surface.py`, `k2/core_compare.py`, `k2/builder_attack.py`; `k1/tally.py --part=k2`. Nothing running; scratch
  deleted. Waiting for the build review.

## K3: the plan phase (the K3 implementer, 2026-12-01 evening, on `569baaa6`)

Scratch: `scratchpad/k3_implementer/` (`proto/` = `git archive 569baaa6 t3toolbox tests examples pyproject.toml` +
`k3/proto_edit.py`; the suite log `proto_suite_v.log`; `outside.sh` runs the module doctests, every page one by one and
the 14 examples on the prototype, status in `outside.status`; drafted doctests `doc_*.txt`). **Deleted at the end of
the phase;** remake the prototype with `git archive 569baaa6 t3toolbox tests examples pyproject.toml | tar -x -C DIR`
then `python3 k3/proto_edit.py DIR`; the outside runs are `k3/proto_outside.sh` (edit its paths), the drafted
doctests `k3/doc_*_draft.txt`.
- **Written:** `K3_DESIGN_NOTE.md` (revision 0; §2 is the measurement), `k3/prose_edits.md` (status line says what is
  in full), `k3/k3_sites.py` (the scan: INDEX / OLD / ENGINE families; 3 s; `--detail`), `k3/proto_edit.py` (the
  measuring prototype: refuses an array index / sample / probe y on the ragged engine, the frontend on packing's
  checkers, the batch three-way, `pack_batch` packs the index, `_is_packed` knows entries, the translation
  `tuple(index)`, the 18 faces refuse a uniform object by a wrapper appended to each module: crude, NOT the build),
  `k3/red.py` (the red list of a `-v` log by cause; its causes match the prototype's PROTO messages).
- **Easy to trip on:** `np.shape(tuple_of_tracers)` fails under jit (numpy converts the tuple): read `W` off
  `index[0]`; the engine's ragged per-site loop reads `index[i]` from a tuple as from an array (`_run`, `_at_sites`),
  so no stacking is needed (D2); `pack_sample` is still `pack_batch`'s callee for probe/apply; `T3Tangent`'s checks
  are in `manifold.py` (6 calls), the uniform frontend's `_check_sample` also serves `uniform_manifold.py`.

## K3: the builder's orientation (2026-12-01 night, on `a18b93fa`)

- **Written:** `K3_BUILD_NOTES.md` (B1 to B7; the conversion idioms; an order with part B1 first on the unchanged
  library; the evidence) and `k3/builder_attack.py` (136 cases, sections A to F). No library change, no suite run.
- **Remake the prototypes** (scratch deleted): `git archive HEAD t3toolbox tests examples pyproject.toml | tar -x -C
  DIR`, `python3 k3/proto_edit.py DIR`; for the design's D2 (index kept a tuple in the engine) replace in
  `sampling_variables.py` `(xnp.stack([xnp.asarray(a) for a in inputs[name]]) if` by
  `(tuple(xnp.asarray(a) for a in inputs[name]) if`, and in `sampling_steps.py` pass `tuple(index)` to
  `index_to_one_hot` when the index is a tuple.
- **Easy to trip on:** a list member of an index inside a batch becomes a list of scalar tracers under jit (B3); numpy
  fancy indexing broadcasts index members of two shapes and reads a bool as a mask (B1, B2); `check_vectors` reads
  `shape` before the container (B5); today's library accepts a tuple index everywhere but the batch's `check` and
  `take`, which is what makes "the converted tests pass on the old library" a usable witness.
- **Revision 1 (after round 1):** note and prose revised (`K3_DESIGN_RESPONSE_r1.md` answers every finding);
  `k3/proto_edit_r1.py` (run after `proto_edit.py`) adds B1's member reader, B3, D7, D8, S1, S4, M3, M4; the suite on it
  `k3/proto_r1_suite_v.log.gz`, red list `k3/red_proto_r1.txt` (note §2.4). `k3/released_rows.py` (run with
  `PYTHONPATH=<git archive v2026.5.0>`) gives §3.12's 2026.5.0 column. **Left to the builder:** the texts of prose §5
  in full (B7's list included), outputs pasted; `k3/convert_tests.py` and `k3/conversion_audit.py` (note §5.2) do not
  exist yet; the recording shim for S2's item 3.

## K3 part T: where it stands (the first builder, 2026-12-01 night; context near its end, a successor continues)

The branch is `k3-wip`; **nothing in `tests/` (or anywhere in the library) is changed yet.** Rulings: decisions 96 to
99; note revision 1 §5.2 (S2) and §7.1; `K3_DESIGN_REVIEW_r2.md` §2 (five minors) and §3 (what part T's review checks).

**Tools written (in `k3/`):**
- `index_shim.py TREE` instruments a scratch copy's library (inserted code, so xdist and reloads cannot lose it; the
  node from `PYTEST_CURRENT_TEST`); run the suite there with `K3_SHIM_LOG=FILE`; `index_shim.py --report FILE VLOG`
  gives the nodes by tag and the coverage (TOUCH = nodes that reached the engine at all, against the `-v` log).
  Tags in its docstring; `UNIFORM-TUPLE` (added after the first run started) flags a shared fixture converted at its
  making: compare its node list before and after the conversion. The engine record skips calls from the ragged
  frontend (the frontend's own FRONTEND record covers them), by a stack walk: it makes the suite ~2x slower.
- `conversion_audit.py BASE [--repo R] [--out F]`: S2 items 1 and 2 (per function: assertions, subTests, literal loop
  cases, assertRaises types/regexes before and after; changed lines under the container normalization; the rest
  listed UNNORMALIZED). Not yet run on a conversion.
- `convert_tests.py REPO [--check]`: the pasted-pairs applier (each pair exactly once; tags MADE/CALL/IDIOM/STRING).
  Its pairs are a DRAFT (its header says what is right and what is not).

**Running when I stopped, or finished (see below):** the shim run of the UNCONVERTED suite,
`scratchpad/k3_builder/shim/` (log `shim_before.log`, `-v` log `shim_before_v.log`, `shim_before.done` when over).

**What the first targeted run of the generated MADE pairs on the old library showed** (5 files): the generated
`np.stack` → `tuple` is wrong wherever the index is also used as an array, so the conversion is file by file, by hand:
- `tests/oracle_sweeps/oracle.py:37` (the dense oracle) reads `index.shape`: the oracle may read the tuple
  (`np.asarray`) or the callers keep the array for it (IDIOM; `test_dense_oracle.py` is not on the red list: leave it
  unconverted);
- `test_block_sums.py`: one `sample` serves the engine, the dense reference, the batch (`take`: fails on a tuple on
  the old library) and the uniform layer; `np.asarray(sample)[:, indices]` (`:334`) builds the drawn index as an array.
  Keep `sample_of` an array and wrap the ragged calls (`sv.sampling_variables(..., tuple(sample) ...)`,
  `sdef.z(..., tuple(sub_sample))`); `test_a_drawn_batch`'s batch line stays (part A);
- `test_sampling_stacks.py:124, :279, :451`: `.reshape`, `[:, i]`, `.astype` on the index (IDIOM);
- `test_frontend_sampling.py`: `sample_of` is shared by the ragged and uniform tests: the CALL pairs in the draft are
  right; `test_a_malformed_sample_raises` (array refusal rows through ragged and uniform methods) is part A's (EXPECT).

**The method I would follow:** (1) take the shim's before-list (nodes and tags) as the list to convert, with
`k3/red_proto_r1.txt`'s 220 as the cross-check (every one must be in the shim's list: that is its coverage claim);
(2) per file, read the index's makings and uses; MADE only when every use is ragged and array-free, else CALL at the
ragged calls, IDIOM for array operations; leave batch-path, refusal and EXPECT nodes for part A; (3) run each converted
file on the old library (`git archive HEAD t3toolbox tests pyproject.toml` + `convert_tests.py`), then the shim run on
the converted tree (its before/after diff: no ENGINE/DENSE/ONE-HOT/SDEF/FRONTEND node left but part A's list, no new
UNIFORM-TUPLE node); (4) the `-v` suite on the repo tree, the tally against `k2/k2_suite_v.log.gz` with every converted
node's subtest count equal; `conversion_audit.py 569baaa6`; the floor (`tttt`) on the converted files; the scan.
Mind minor 4 of the review: "passes on both libraries" is not the claim; the counts, the audit and the reviewer's
mutants are.

**For part A (the orchestrator's message, from the second reviewer's preparation; all accepted; to go into the note,
the prose's §0 table, the texts and the build of part A):**
- F1: an empty index (`()`, `[]`) leaks an `IndexError` on 12 backend paths (the member reader runs before the count);
  today the engine says `ValueError` and `dense_entries(T, ())` returns `T`. The count is checked first wherever an
  index is read (engine, `dense_entries`, `index_to_one_hot`, the ambient transpose, the reference's own statement):
  a `ValueError`. Rows in the refusal table and the tests.
- F2: `t3_entries_ambient_transpose` drops a (d+1)-th member silently (today too) and leaks an `IndexError` with d-1:
  a count check against `len(shape)`, a `ValueError`; a test row each way.
- F4: stale texts `sampling_variables.py:1118` and `:1816` ("the checkers of jets"); scan for every sentence naming a
  function part A deletes (Sphinx `-W` does not catch them).
- F6: delete the dangling table fragments in the note (§0, about lines 100-106; after §3.12's table) and the stray
  fragment at the end of the prose §6's glossary line.
- F3 (§3.12): the old call form with a nested-list entries sample failed in 2026.5.0 (`AttributeError`; only the array
  ran); add the row `x.entries((True, 0, 1))`: ran in 2026.5.0 (read as 1), refused after K3 (for P19's list).

**The shim run of the unconverted suite is done** (`k3/shim_before.log.gz`, `-v` log `k3/shim_before_v.log.gz`, report
`k3/shim_before_report.txt`; 35 min at `-n 2`). 1,937 passed; the 2 failures are the instrumentation's own artefacts
(`test_import_graph...import_downward`, `test_sampling_definitions...calls_nothing_of_the_library...`: they scan the
library source, which the shim edits). Coverage: every one of the 1,945 nodes in the `-v` log was run with the shim
in place (inserted code cannot be lost); 619 reached the engine; **222 nodes hand one array to the ragged layer**
(tags: ENGINE-INDEX 108, ONE-HOT 55, FRONTEND 50, DENSE-ENTRIES 45, SDEF 40, BATCH-CHECK 29, AMBIENT-ENTRIES 7,
ENGINE-Y 2, BATCH-Y 2, ORACLE-Y 1, FACE-UNIFORM 1). Against `k3/red_proto_r1.txt` (220): all 215 index-caused red
nodes are in the shim's list; the 5 others are red for other causes (the two checker scans, K2's placeholder message,
the reference's import pin, S4's held variable). **7 shim nodes are green on the prototype**: the reviewer's two
(`test_sampling_entries::TestTheIndex::test_a_zero_name_raises`, `test_sampling_definitions::TestStructure::
test_what_cannot_be_run_raises`), two more of the same kind (an array index reaching a refusal that raises first:
`test_sampling_functions::TestTheHeldJpRoute::test_a_call_with_neither_names_the_missing_direction`,
`test_sampling_graph::TestChecks::test_the_jet_shape`), and three where the array is the LIBRARY's own (the
translation's `index_to_one_hot(main, shape)`, fixed by part A, not by a test conversion:
`test_optimizers_frontend::TestTheTranslation::test_newton_cg_weight_forms_and_kinds`, `::test_stochastic_draws_...`,
`test_oracle_sweep::TestO2OptimizerOracleSweep::test_pairwise_subset`). Note that ONE-HOT and BATCH-CHECK nodes may
come from library code (the translation), not from a test's own array: read the node before converting it.
Scratch trees deleted; to redo: `git archive HEAD t3toolbox tests pyproject.toml | tar -x -C DIR`,
`python3 k3/index_shim.py DIR`, run with `K3_SHIM_LOG=...` (about 2x slower than the plain suite).

## K3 part A: for the builder (part A's implementer, 2026-12-01 night; written for an agent who has seen none of today)

**Where it stands.** Part A's texts are revision 3 (`k3/prose_edits.md`), answering `K3_partA_TEXTS_REVIEW_r1.md`
(NOT YET, no blocking finding) in `K3_partA_TEXTS_RESPONSE_r1.md`; a round 2 of the texts review comes before any
library line changes. The design is `K3_DESIGN_NOTE.md` revision 3 (read its banner, §3.1 to §3.13, §8 D18 to D25,
§9); the build plan `K3_partA_PLAN.md` revision 3. Rulings: decisions 96 to 102 in `K_ARC_DECISIONS.md`. Part T (the
tests on the unchanged library) is done or being finished: its handover `K3_partT_HANDOVER.md` and
`k3/partT_progress.md` list the nodes it leaves to part A, by class; the plan's §1 places each in its step.

**What to paste, from where (do not retype).**
- Every docstring, comment and message: `k3/prose_edits.md`. §0 is the table of refusals with their exact words (a
  test's regex matches the words before the first `;`); §1 to §6 the texts, before and after, with `file:line` at
  `f5ba7b30` (= `569baaa6` for the library); §7 corrections that apply across sections (read it: e.g. "(a bool
  included)" in every `Raises`).
- The signatures: prose §3, generated by `k3/partA_sigs.py` (run it with the repository's `t3toolbox/` as the working
  directory, on the tree BEFORE your edits; it prints each new signature block; only the index lines differ from the
  tree). The manual blocks (engine `sample`, `_read_setting`, `_check_stacks`, `w_one_hot_step`, the readers, the
  batch's fields) are at the end of §3.
- The doctests: `k3/partA_doctests_draft.txt` holds every drafted block exactly as run (`k3/partA_rundocs.py FILE`
  runs them: 10 blocks, 133 examples). Paste from the prose, then run the module doctests.
- The code logic: `k3/protoA.py` shows the behaviour (below), not the form.

**`k3/protoA.py`: what it is good for and what not.** Remake it: `git archive HEAD t3toolbox tests examples
pyproject.toml | tar -x -C DIR`, then `python3 k3/proto_edit.py DIR && python3 k3/proto_edit_r1.py DIR && python3
k3/protoA.py DIR`. Good for: running the drafted doctests and `k3/attackA.py` (every refusal path; the records of the
last run are `k3/attackA_records.txt`), the battery `k3/partA_battery.py` (array before vs tuple after, bitwise: 315
records, 0 differ), and seeing the order container, count, reader. **Not the build:** it lacks the texts and the
signatures; the 18 faces refuse through a wrapper appended to each module, not `_require_layout`; the reference
imports `packing` (the build must not: a test pins the reference's independence; the reference states the rule in
its own lines); the frontend's `_sample_shape` and the probe `c` checks are the r1 prototype's placeholders; its
messages for A2, A3, K1 are placeholders (prose §0 has the real ones).

**The order** (plan §1): texts reviewed; `packing` (the reader returns the members, D23; R0; B3; S1; C1/C2 clauses;
P3); the callers (frontend, uniform `_check_sample`, the batch with B0, `pack_batch`, `_is_packed`, the translation,
the README/page/example lines); the refusers (engine, `w_one_hot_step`, `index_to_one_hot`, `_check_against_z`, the
18 faces with `_require_layout` and `See Also`, ambient transposes and dense functions, the reference, `_uniform_index`
R1u); the old checkers deleted; the new tests; the gate. A targeted run after each step, its red compared with the
step's expected state.

**Pitfalls.**
- Under `jax.jit` today's library does not take a traced tuple index (engine, `index_to_one_hot`, `_as_index`):
  the `jit` conversions are possible only after the refusers step.
- The reader must run before anything converts a member (S2), and its return is used: a second `asarray` after it is
  the finding of round 1.
- `dense_entries` with fewer members than `T.ndim` is a stacked call, not an error (D21).
- `numbers.Integral` includes Python `bool`: the runtime refusal (R1) carries it; do not "fix" the annotation.
- Variable names in the reference's `_setting`: `m` is the number of jet axes; the prototype once clobbered it with a
  loop variable (the doctests of `sdef.w` caught it).
- The 18 faces' `See Also` names must resolve under Sphinx `-W`; the faces test parses the section.
- An instrumented multi-file test run was refused by the permission system while part T had the machine; ask the
  orchestrator before any run longer than one test file.
- `jax.jit(lambda u, i: u.entries(i))(ux, list_index)` fails in `_as_index` today: K4's, not K3's.

## K3 part A: the build (the builder, 2026-12-02; steps 2 and 3 stand on a scratch copy; a successor takes step 4)

**Where it stands.** Texts signed off (round 2, decision 105). Part T not yet committed when I stopped, so nothing is
built on the working tree: steps 2 and 3 (and step 3's test conversions) are scripts proven on a scratch copy.
`K3_partA_BUILD_NOTES.md` (B1 to B6, agreed by the orchestrator) and plan §1a (step 3's expected red, by node, M-2)
are mine.

**The scripts, `k3/steps/`** (not `build/`: `.gitignore` ignores every `build/`). Each takes the tree root:
`python3 stepN.py TREE`. `remake.sh 2 3 3_tests` deletes and re-copies the working tree's `t3toolbox/`, `tests/`,
`docs/`, `examples/`, `README.md`, `pyproject.toml` to `scratchpad/k3_partA_build/tree` and applies the named steps in
order (rerun it whenever part T's review changes a test). On the working tree, once part T is committed: run
`step2.py`, `step3.py`, `step3_tests.py` with the repository root. Run with `python -B`, `PYTHONPATH` = the tree.

**`_edit.py`, the helpers, and their limits.** `fence(marker, k)`: the k-th ```text/```python block after the first
occurrence of `marker` in `k3/prose_edits.md`. `sub(t, old, new)`: asserts exactly one occurrence. `header(t, name,
cls=None)`: a def's lines from `def` to the line before its body (the docstring excluded), by `ast`. `refill(t, old,
new, first=False)`: replaces `old` (which may cross line breaks) inside one paragraph and re-wraps from the line
where `old` starts to the paragraph's end at 120 columns, that line's indentation; a paragraph ends at a blank line,
a `>>>` line, a line starting with quotes, or a line ending a docstring. It does not know markdown list items or
`# ` comment blocks (step 3 does the glossary and the `uniform_fitting` comment by hand) and it does not start a
paragraph on a docstring's opening line. `Files`: reads once, writes nothing unless every assertion passed and every
NEW line is within 120 columns (old long lines are left alone).

**Step 2 (`step2.py`, packing only).** `_index_member` returns the member as one array (itself if an array, else
`xnp.asarray` with xnp jax when a leaf is jax: a list of traced scalars works); `_require_index_members` refuses an
empty index (R0), returns the tuple of members (dtype, then shape checks); `check_index` ignores the return,
`_check_data` reads `W` off `members[0]`, `pack_index` stacks the members (P3); `check_vectors` reads the order, then
the form (S1), then `shape`; C1 and C2 messages carry `_UNPACK` (a module constant, the shared clause); prose §3's
signatures for the readers, `pack_index`, `check_index`, `check_entries_data`, `check_entries_full_weight`; §5.4 (a),
(b), (c), (e) texts. **Moved to step 4:** `_check_against_z` (§5.4 (d), rows K1, K2) and the batch's §5.7 (f), (g)
texts, because they describe the refusals step 4 adds.

**Step 3 (`step3.py`).** `tucker_tensor_train.py` and `manifold.py`: `packing.check_vectors` / `check_index`, no
`_as_index` (kept in the module for the uniform frontend until K4), `import numbers`, `jets` import dropped (unused),
§1's entries texts and examples, §3's signatures, the `Raises` of §5.9 and §5.10 with §7's "(a bool included)".
`uniform_tucker_tensor_train._check_sample` (§5.11; it reads `np.ndim(sample)` to pass an index with no axis as
given). `backend/fitting.py`: fields and `__init__` exact types, `import numbers`, class and `check` docstrings
(§4), `check` three-way (note §3.8), `_w_axes`/`_W` (§5.7 (d); B0 in `_W`), `take` (a ragged index drawn member by
member through the reader, returned as a tuple; its example). `uniform_fitting`: imports `packing`, `pack_sample`
packs a ragged index with `pack_index`, §5.8 texts and example. `fitting._is_packed` (§5.12), `_old_fit`
`tuple(index)` both places (§5.13). §6: `getting_started.rst`, `entries_apply_probe.md:61`, `glossary.md` (by hand),
`README.md:74`, the example. Import edges added: `packing` into `tucker_tensor_train`, `manifold`,
`uniform_tucker_tensor_train`, `uniform_fitting`; `test_import_graph` pins none.

**`step3_tests.py`** (part T's standard): MADE `tuple(...)` where the index is made in `test_data_preparation`
(`:101`), `test_oracle_data_space.sample_of`, `test_least_squares_oracle.jet_sample`, `test_transposes_typed:239`;
IDIOM `tuple(a[rest] for a in sample)` (`test_oracle_data_space:623`) and `tuple(a[idx] for a in full.sample)`
(`test_least_squares_oracle:448`); EXPECT `test_least_squares_oracle::TestTheBatch::test_check`'s probe `'full
weight'` row (`np.ones(7)`, one array) becomes `TypeError` (C2): a change of behaviour, for the handover.

**Light runs on the copy** (logs `scratchpad/k3_partA_build/logs/`). Module doctests of every touched module pass.
After step 3 + its conversions: green `test_data_preparation` (29, 143 subtests), `test_oracle_data_space` (15, 349),
`test_least_squares_oracle` (19, 293), `test_transposes_typed` (5, 150), `test_tucker_tensor_train`, `test_manifold`,
`test_sampling_typed`, `test_block_sums`, `test_engine_data_space`, `test_sampling_uniform`, `test_uniform_probing`.
Red, as §1a says: `test_packing::TestTheModule::test_no_backend_module_but_packing_names_its_checkers` (step 5),
`test_frontend_sampling::TestTheChecks::test_a_malformed_sample_raises` (12 subtests: array index now C3's
`TypeError`; an EXPECT conversion, not yet written), `test_jets::TestCheckers` (34; deleted in step 5).

**Not run** (wait for the machine): `test_dispatch` (the eleven `jit` nodes, red from step 3), `test_fitting`,
`backend/test_curvature`, `backend/test_uniform_curvature`, `backend/test_optimizers`, `backend/test_uniform_fitting`,
`test_optimizers_frontend`, the oracle sweeps; their batch-path nodes (plan §1a) are NOT yet converted; the full `-v`
run against §1a. **Next:** those conversions (same script, after a run shows each node's cause), then `step4.py`.

**Pitfalls met.** `header()`'s name must be the last backtick field of prose §3's heading; a refill that ran past a
docstring's closing quotes swallowed code (fixed: a line ending in quotes ends the paragraph); the `(a bool included)`
insertion needs a refill, not a `sub` (lines go past 120); `uniform_fitting` did not import `packing` (its doctest
caught it); the prose mixes fenced blocks, inline "X becomes Y" and `...` elisions (split the fences on `...\n`).

## K3 part A: step 4 and step 5 (the second builder, 2026-12-02; scripts on the scratch copy, nothing on the working tree)

**Where it stands.** `k3/steps/step4.py` (the refusers) and `step5.py` (the old checkers deleted) are written;
`remake.sh 2 3 3_tests 4` applies cleanly (every replacement asserted once, every new line within 120 columns).
`step4_tests.py` is started (two conversions so far); `step3_tests.py` gained two MADE conversions found by single-file
runs (`backend/test_uniform_fitting`'s and `backend/test_uniform_curvature`'s plain-entries index of a ragged fit).
Order to remake: `./remake.sh 2 3 3_tests 4 4_tests 5`.

**Prose revision 4 (decision 106, orchestrator's two points):** R1u's row (§0), `_uniform_index`'s docstring (§5.1 (c'))
and the last sentence of §5.1 (b)'s paragraph now say exactly what is refused (the dtype of the index read as one
array: a sequence mixing bools and integers passes, as in 2026.5.0; for K4/K5 and P19); §3's `_index_member` first
comment moved one column left (step 2 pastes it from the prose, so the fix reaches the build by a remake).

**Helpers added (`_edit.py`):** `wrap(text, width, keep_literals, **kw)`; `refill(..., keep_literals=False)` (step 4 on
passes True: no line break inside a ``literal``; a break inside ``W + [K] + C`` put a line starting "+ " in an rst
docstring). Steps 2 and 3 keep their output. In `step4.py`: `para_sub(t, first, last, old, new, subsequent=None)`
re-wraps the lines from the one holding `first` to the one holding `last` (for numpydoc entries and markdown list items,
which `refill` cannot bound: it would swallow the next entry), `comment_lines(code, col, text)` (a wrapped comment).

**Step 4's light runs (on the copy):** every touched module imports, its doctests pass (sampling_variables,
sampling_steps, jets, packing, fitting, entries, probing, apply, sampling_definitions; and the frontends). `check4.py`
(in `k3/steps/`): 92 checks, 0 failed: every index path eager (arrays, lists, a list of lists) and under `jax.jit` with
traced arrays and with lists of traced scalars (`t3_entries`, `tv_entries`, `tv_entries_transpose`, the corewise
transpose and Hessian, `dense_entries`, `index_to_one_hot`, the ambient transpose, the engine's `w`, `x.entries`,
`sdef.z`, `pack_index`, the batch's `take` and `n_measurements` with the batch traced) against numpy's own indexing; and
44 refusal rows of prose §0 (type and the words before the first `;`), R1u eager and under `jit`. **R1u on the four
uniform entries files** (decision 105's condition): no node turns red by R1u in `test_sampling_uniform`,
`test_uniform_probing`, `backend/test_uniform_fitting`, `backend/test_uniform_curvature`; their red is the container
only (E1, A1), converted.

**Choices to report in the handover** (not in the prose, or the prose not buildable as written): `sampling_variables`
imports `numbers` (the engine's `sample` type); `probing._require_per_mode` (a private helper, A2/A3's one statement,
used by `apply` too, so only `probing` imports `packing`); long `See Also` entries wrapped (description continued 8
spaces in) where the one-line form passes 120; the faces' `_require_layout` call split over two lines where long;
`_data_space_arrays`' and `fitting`'s ragged-branch comments wrapped (the prose's one line is 122); `_check_against_z`'s
count message for a per-mode object rewritten (it said one mode-leading array was accepted); the reference's
`_modes_of_data` comment and docstring made true (one array now refused); three reference doctest inputs beyond §5.14
(`sdef.z('entries', ..., ([3], [4], [0]), order=(1,))`, and `sdef.f`'s per-mode full weight given as a tuple of `(1, 1)`
arrays: same expected output); `_y_metric_y_terms`: "against shapes read off the frame:" kept (§5.7 (f)'s elision
read as unchanged); `dense_entries` computes `xnp` before the count (it needs `T.ndim`; nothing is converted).
`_uniform_index` reads `np.asarray(index).dtype` for a sequence (as the prose says): a list of traced scalars on the
uniform layer fails there as it did before K3 (K4's).

**Later the same session.** `step4_tests.py` holds the conversions of plan §1b ("Converted"); `step5.py` runs and its
files are green on a copy (plan §1b). The reference must not use `common.is_ndarray` (its structure test pins it):
fixed (`hasattr(sample, 'shape')`). **A finding, reported, not converted:** E5's message is raised for every held
indexed variable given as one array on a ragged frame, a bond variable too (`test_sampling_graph`, held `mu`: "the held
mu (the c of a transpose, the r of a Hessian) is a tuple or a list of 4 arrays, one per mode"): the condition is the
layer's rule, the words are false for `mu`/`nu` (bonds) and `xi`/blocks (sites). Recommendation: words true of any
indexed variable (e.g. "a tuple or a list of %d arrays, one per index (one per mode for the c of a transpose and the
r of a Hessian)"), a prose change for the reviewer; the test row is converted once the words are ruled.

**Not done:** the rest of `step4_tests.py`: the files listed "not yet run after step 4" in plan §1b (above all
`test_dispatch`'s eleven `jit` nodes, `backend/test_curvature::test_uniform_supercores` (L1: its twin or a refusal row),
`test_optimizers_frontend::TestTheTranslation`, and whatever else each run shows); the E5 row after the ruling;
steps 6 (the new tests, plan §2), 7 (the evidence), the handover. `check4.py` is the seed of step 6's refusal table
(`k3/partA_refusals.py` in plan §4) and of its `jit` rows.

## K3 part A: the third builder (2026-12-02; scripts on the scratch copy, nothing on the working tree)

**Order to remake:** `./remake.sh 2 3 3_tests 4 4_tests 5 5x 6` (never while a run uses the scratch tree: remake deletes
it). **Done on the copy:**
- **Decision 107 (E5's words)**, in `step4.py` (`_check_form` takes `per`; `_PER`, `_per`; `_check_held`'s docstring),
  prose revision 5 (§0 row E5, §5.1 (f)); `step4_tests.py` converts `test_sampling_graph`'s row ('one array, not a
  tuple': a subTest of its own, `TypeError`, "4 arrays, one per bond (the two ends included)"). Per-mode variables of the
  type of z keep the signed-off words; site "one per core"; bond `d + 1` "one per bond (the two ends included)"; the pair
  of g/JtJp/Kp "2 tuples (the blocks of the Tucker cores, those of the TT cores)".
- **Decision 109 (the ways of asking for entries)**: prose §8 (the page passage with a 35-example doctest block, the
  docstring's "many entries" example and pointer, the quickstart's pointer); `step5x.py` applies it. Page, quickstart and
  module doctests pass (numpy 2.4). K4 owes the uniform examples (say so in the handover).
- **Step 6**: `new_tests/test_ragged_sequences.py`, placed by `step6.py` (one new file, not the note's five homes:
  a departure to report, reason: one table read whole; no existing class touched). 19 tests, 905 subtests, ~60 s;
  green on the copy. `mutants6.py TREE COPY [WORD]`: 12 mutants of part A's checks, each KILLED by the new file's class
  (E1, R0, R1, R2, B3, take's packed gather, B0, R1u, a wrong twin, E5's bond words, the translation's two
  `tuple`s; the first translation mutant had hit a docstring only and was replaced). Classes: TestEveryIndexPath (19 paths x forms x W, eager + jit traced arrays / lists of traced
  scalars / a list of traced arrays; oracles numpy indexing, an index loop, adjoint identities against dense tensors
  built from replaced cores), TestTheRefusals (the table; order rows), TestRaggedFacesRefuseAUniformObject (twin
  derived, See Also parsed, the twin's parameters equal), TestTheBatchReadsAnIndexInItsForm (the packed-read-ragged
  mutant row: d = 3 >= b = 2), TestAFitOfAnIndexWithListMembers (use_jit), TestTheUniformLayer (R1u incl. newton_cg
  with a packed bool batch), TestTheReleasedCallForm (array vs nested list / tuple / list of arrays / list of d ints,
  ragged and uniform, at 1e-8).
- **Conversions added to `step4_tests.py`** (from reading; NOT yet run): test_dispatch's nine class-G nodes (MADE /
  CALL; one EXPECT: `test_the_checkers_run_under_jit`'s regex alternative `index must have shape` -> `one integer array
  per mode`, check_index's count words), `test_fitting::test_mismatches_are_named_value_errors` (CALL).
**A finding (minor), not built:** row C1 on the frontend ambient transposes given one array says "a tuple or a list of
0 arrays" (`_sample_shape(ww)` returns `()` for a non-sequence, and C1's `<d>` is `len(shape)`, as the prose says).
Recommendation: `_sample_shape` returns `None` for a non-sequence, so that C1 says "d arrays". The new test pins only
the words up to "a tuple or a list of" + `unpack_vectors`.
**Outside the slice:** `docs/entries_apply_probe.md` §4's table gives the transposes' old argument orders
(`entries_transpose(c, index, frame, …)`; the code is `(frame, index, c)`).

**Light runs after `./remake.sh 2 3 3_tests 4 4_tests 5 5x 6`** (logs `scratchpad/k3_partA_build/logs/`, one file at a
time): green: test_sampling_{functions,stacks,entries,apply,corewise,variables,identities,graph,definitions,typed,
uniform}, test_tucker_tensor_train, test_manifold, test_transposes_typed, test_block_sums, test_least_squares_oracle,
test_data_preparation, test_type_laws, backend/test_optimizer_display, test_jets, test_packing, test_engine_data_space,
test_oracle_data_space, test_frontend_sampling, test_uniform_probing, test_ragged_sequences. Converted after their run
(in `step4_tests.py`): test_block_sums' `sample_of` (MADE), test_sampling_typed's `full_sample` (MADE) and drawn index
(IDIOM): 559 subtests = 557 + the 2 red. **Wait for the machine** (a selected-node run of test_dispatch was refused by
the permission system): test_dispatch (the nine class-G nodes, converted from reading, not run), test_fitting (its
row converted, not run; the class-B nodes of TestLocalModel 11, TestExactLocalModel 2, TestUniformLayerLocalModel 2
NOT converted: `_problem`'s `sample = np.stack(...)` feeds both `entries_dense` (an array helper) and the model; the
run must show each use), backend/test_curvature (C; F `test_uniform_supercores`), backend/test_optimizers (C),
test_optimizers_frontend (`test_entries`, B; TestTheTranslation, H: checked, no change), the oracle sweeps
(`sweep_models.make_sample`'s plain-entries index, B). Then step 7 and the handover.

## K3 part A: the closer (2026-12-02; part A applied to the WORKING TREE)

**On the working tree:** `step2 3 3_tests 4 4_tests 5 5x 6` applied (with the root), plus the closer's changes made in
the scripts and the prose first: decision 110 (b) (`step3.py`: `_sample_shape` returns `None`, prose §5.9 / revision
6; the new test pins the whole message), decision 111 (`step4.py`: `sampling_variables._require_ragged_sample`, the
engine's entry rule for the sample, called by the engine and by `LeastSquaresOracle.query` on a ragged frame before
its own sums; prose §5.7 (h); test `TestTheBatchReadsAnIndexInItsForm::test_the_oracle_s_own_sums_...`), the reviewer's
four points of 02:xx (the `_require_index_members` docstring: a member's dtype is numpy's reading, prose §5.4 (c) and
row R1; the page's grid example on `np.ix_` + `np.broadcast_arrays`, prose §8 and the page; two mutants added to
`mutants6.py`). `remake.sh` now starts from `git archive c63e7886` (part T's commit), since the working tree holds
part A. The three nodes the orchestrator added to the left list are converted by the fixtures already (`sample_of` of
`test_oracle_data_space` and `test_block_sums` are MADE tuples): no further change. `k1/tally.py --part=k3` carries
the two `TestCheckers` -> `TestTheModule` renames. Scratch: `scratchpad/k3_partA_close/`.

**Progress (the closer, later).** First suite run of part A (`scratchpad/k3_partA_close/suite1_v.log`): 1944 passed,
4 failed nodes + subtests, all on the owed list, plus `test_dispatch::test_the_checkers_run_under_jit`'s probe row
(C2, converted). `k3/steps/step7_tests.py` holds the owed conversions (test_fitting, test_curvature incl. the twin of
`test_uniform_supercores`, test_optimizers, test_optimizers_frontend, `sweep_models.make_sample`, test_dispatch); green
on the scratch tree, applied to the working tree. Remake order now `2 3 3_tests 4 4_tests 5 5x 6 7_tests` (from
`c63e7886`). Done on the built tree: k3_sites (`k3/sites_partA_built.txt`), surface diff, import graph, any table,
changed-unit list, the battery extended (774 records, 0 differ; probe/apply/frontend/jax/old-form fits), check4 (92 ok).
Left: the second suite `-v` (running: `suite2_v.log`), its tally, the gate (no suite step), slow tier, floor,
mutants6, the handover.

**Closed (the closer, end of session).** Part A whole on the working tree (= `remake.sh 2 3 3_tests 4 4_tests 5 5x 6
7_tests` from `c63e7886`, checked identical). Final suite 1,946 passed, 0 failed (`k3/partA_final_suite_v.log.gz`);
gate steps green; slow tier 52 passed; floor: only numpy-1.22 artefacts (21 uneven-list rows, one page line). Handover:
`K3_partA_HANDOVER.md`; records `k3/records/`. Nothing running.

## K4: the plan phase (the K4 implementer, 2026-12-02, on `2b4965ae`)

**Written:** `K4_DESIGN_NOTE.md` (revision 0), `k4/prose_edits.md` (§0 refusals, §1 signatures, §2 `PackedVectors`, §3
the frontend batch, §5 the uniform entries passage in full; §4 listed), `k4/k4_sites.py` (+ record
`k4/sites_2b4965ae.txt`), `k4/proto_edit.py` (+ `proto_packed_vectors.py.txt`, `proto_batch.py.txt`: the measuring
prototype; remake: `git archive HEAD t3toolbox tests examples docs pyproject.toml README.md | tar -x -C DIR` then
`python3 k4/proto_edit.py DIR`), `k4/red.py` (K3's with K4's causes), `k4/released_rows.py` and `k4/released_fits.py`
(run with `PYTHONPATH` = `git archive v2026.5.0`, the base, the prototype; records `k4/released_*_records.txt`),
`k4/proto_outside.sh TREE OUTDIR` (module doctests, pages one by one, examples), `k4/drafts/` (the doctests as run).
**Easy to trip on:** the 2026.5.0 transposes took `c` first (`released_rows.py` switches on `REL`); `mc_sgd`'s
iteration count is `max_iter`; the prototype's `prepare_batch` first passed a user's batch type unread, but today's
calls its `check` (O-29): the note keeps that (§3.6), the prototype script was corrected after the measured run.
**Measured (all on the prototype, 2026-12-02 morning):** the suite `-v -n 2` (31:53): 1,894 passed, 117 red nodes,
every one a call form or type K4 changes on purpose (classes in the note §2.2, conversions §5.2), plus one prototype
error (a user's batch type must keep its `check` called: D14); module doctests 10 red; pages 0 red; examples 0 red, the
two uniform ones identical line by line; old-form uniform fits equal to 10 digits on 2026.5.0, the base and the
prototype; Sphinx `-W` clean but for a scratch-copy artifact (`CHANGELOG.md` not archived), the two batch classes
resolve. Scratch trees deleted; nothing running. **Not yet written:** prose §4's texts in full (the 18 uniform method
docstrings and the rest, listed (a) to (k)); the step scripts; part A's own red-list run (only the full prototype was
measured). **Waiting on rulings:** O1 (`d`, `N`) and O2 (`allclose`, `corewise_equal`) are the maintainer's; O5 to O8 the
orchestrator's.

**After round 1 (2026-12-02, 09:40 to 09:50 CT; revision 1 of the note and the prose; `K4_DESIGN_RESPONSE_r1.md`).**
Every finding answered and done but **F14's scan**, owed at the start of part T (the rule and the one node,
`test_frontend_sampling.py:193`, are in note §5.2 MASKED). Decision 117 ruled O1 and O2 yes (`d`, `N`, `allclose`
raising on other mode sizes, `corewise_equal`). **O3 is open with the maintainer** (options a/b/c in note §9; design
kept as (a)); **O9 (M) is new**: a frontend batch `unpack()` (recommend no for now; E5 names the per-member route).
The prototype is now `k4/proto_edit.py` **then** `k4/proto_edit_r1.py` (F1: `_old_sample_ragged` in the translation; F6:
`array` read by its structure). Records of the round: `k4/released_fits_records_r1.txt` (the old form with packed
samples on 2026.5.0, the base and the prototype: equal to 10 digits; `N + 2` refused on all three).
**Round 2 will read:** the note's banner and "Revision 1, what changed", §3.1, §3.5, §3.6, §3.10, §3.12, §5.1, §5.2,
§7.1, D15 to D17, §9; prose §0 (P1, P8, P9, U7, E5, T1), §1, §2 (padding sentence, `allclose`/`corewise_equal` texts),
§3 (class, `data_metric`, `take`, `prepare_batch`), §5. **Still owed before the build:** prose §4 (a) to (k) in full
(with the doctests of `allclose`/`corewise_equal` and of the translation's docstring on the packed sample); F14's scan;
part A's own red-list run. Pitfall: none of revision 1's design changes (U7, F4's selection, F5's packed check, D15's
words) is in the prototype except F1 and F6; the build implements them from the note and the prose.

**Revision 2 (2026-12-02 night, after decision 120).** O3 closed as (a); O9 designed as added: the frontend batch's
`unpack()` (note §3.5; prose §0 B7u and E5, §1, §3 with its doctest, run). F14's scan made (`k4/f14_select.py --all`
+ `k4/proto_edit_r2.py --shim`; record `k4/f14_scan_record.txt`): the only masked test is
`test_frontend_sampling::TestTheChecks::test_an_integer_order_raises_a_type_error`. The prototype is now
`proto_edit.py`, `proto_edit_r1.py`, `proto_edit_r2.py` in that order on `git archive HEAD t3toolbox tests examples docs
pyproject.toml README.md`; the released-fits rows on it are unchanged from revision 1. **Round 2 reads** what revision
1 changed plus §3.5's `unpack`, §5.1 (4), §5.2 MASKED, §9 O3/O9. **Still owed before the build:** prose §4 (a) to (k) in
full; part A's own red-list run. Scratch deleted; nothing running.

**Revision 3 (2026-12-02 night).** `k4/prose_edits.md` is written in full (§4 as `DOC`/`PAIR` blocks; `k4/prose4_apply.py
TREE [--proto]` pastes them, `--before REPO` regenerates `k4/prose4_before.md`); `k4/proto_edit_r3.py` adds `allclose` /
`corewise_equal` to the prototype; with all four prototype scripts and the apply, the module doctests of the six touched
modules pass (34). The text scan: `k4/text_scan.py`, record `k4/text_scan_2b4965ae.txt` (prose §4.9 classes every line).
The second reviewer's P-1 to P-6 are in the note and the prose (B7n; P-2's row and pin; T1's `<who>`, now in
`proto_edit_r1.py`; the per-leaf `vmap` sentence; the entries passage). Pitfalls: the DOC texts are wrapped for their
indent (112 columns in a method, 3 fewer on the first line for the quotes); `prose4_apply.py` skips on the prototype the
one PAIR the prototype already changed (the import line of `fitting.py`). Owed: nothing in the texts; part A's own
red-list run at the build.

**Revision 4 (2026-12-02 night, after round 2).** S1, S2, M1 to M5 done (`K4_DESIGN_RESPONSE_r2.md`). The prototype is
now five scripts: `proto_edit.py`, `_r1`, `_r2`, `_r3`, `_r4` (r4: `pack` at `N=None` from the ragged widths, B7n,
`allclose` as a traceable 0-d boolean, T2). With prose §4 pasted the whole package's module doctests pass (338).

## K4 part A: the build (the part A implementer, 2026-12-02/03 night; scripts on the scratch copy, nothing on the working tree)

**Read first:** `K4_partA_BUILD_NOTES.md` (my readings of the note and prose, rev. 4). **Scripts** `k4/steps/`: `_edit.py`
(K3's helpers on `k4/prose_edits.md`, plus `block()` for §4's DOC/PAIR blocks, `docstring()`, `rewrap_for()`,
`fit_long()`), `stepA1.py` (backend batch: `_read_kind_and_order`, `__repr__`, §4.5), `stepA2.py` (`PackedVectors` +
`_given_where_packed`, `_real_slots`, `_require_packed`, interim `_accept_packed`; the 9 + 4 uniform methods accepting a
`PackedVectors` with rev. 4's per-kind sentences; export), `stepA3.py` (frontend `LeastSquaresBatch`, `prepare_batch`
with who/what + E3/E4/E5, optimizers pass who; §4.3 import PAIR, §4.6 PAIR), `stepA3_tests.py` (the 7 nodes A3 turned
red in the three batch-name files: identity, two `_setup` calls, the hand-built packed batch, `_NoDrawBatch`'s base,
`test_newton_cg_padded_from`'s `.data`). Remake: `./remake.sh A1 A2 A3 A3_tests [A4]` (copies `git archive HEAD` to
`scratchpad/k4_partA_build/tree`). **Light runs:** module doctests of the six touched modules pass (38);
`test_least_squares_oracle`, `test_optimizers_frontend`, `test_aligned_padded_frame_frontend` green after A3_tests.
**Text fixes the build made** (prose lines over 120 when indented; words unchanged): §4.7's two DOC texts re-wrapped for
an 8-space indent; §3's `pack` docstring paragraph re-wrapped; two doctest exception lines cut to `...`
(IGNORE_EXCEPTION_DETAIL); one doctest comment moved left. **Finding:** `test_a_user_batch_without_a_draw` subclasses
the batch *name* for "a user's type": with the frontend name it is a frontend batch, `.data`'d, and never reaches the
backend's "has no take" (red under the final design too, not only the prototype's error the note's §2.2 says);
converted by giving the stub the backend base. In part R (E1 refuses a backend batch, subclasses included) the stub
must become a type of its own.
**Later (same builder).** Revision 4 taken in (build notes §5). `stepA4.py` places `k4/steps/new_tests/test_packed_frontend.py`
(23 tests, 219 subtests, ~4 s at `-n 2`: TestPackedVectors, TestEveryUniformMethod (13 methods with junk-padded
operands vs the ragged layer; jets `()`/`(1,)` of differing sizes, W of 0/1/2 axes, C=(2,), N=8), TestTheFrontendBatch
(B0 to B13 but B12 in `check`'s test, pack vs hand-packing, unpack round trips incl. `y`-only and entries, take,
data_metric written out with junk, `check` one verdict, E3 to E5, repr, pytree/jit/eval_shape), TestTheCustomLossWalk).
**Order to remake: `./remake.sh A1 A2 A3 A3_tests A4`.** Light runs on the copy, all green: the six modules' doctests
(38); `test_least_squares_oracle`, `test_optimizers_frontend`, `test_aligned_padded_frame_frontend` (98 passed);
`test_fitting`, `test_sharing`, `test_ragged_sequences`, `test_frontend_sampling`, `test_uniform_probing`,
`test_data_preparation`, `test_uniform_tucker_tensor_train`, `test_import_graph`, `test_jax_absent`,
`test_uniform_manifold` (395 passed); the new file. **Not run:** `test_dispatch`, the rest of the suite, pages,
examples, Sphinx (the full run waits for the orchestrator). **Not done:** the mutation pass of §5.3 (part A's rows),
the `typ.Any` table, the handover.

## K4 part A: the closer (2026-12-03; part A applied to the WORKING TREE)

**On the working tree:** `stepA1 A2 A3 A3_tests A4` applied with the root, in `remake.sh`'s order, after the rulings
of decision 126 were carried into the scripts and records: finding 1 (the prose's part-A blocks brought to what is
built: §2's class exception line cut, §2's stale `allclose`/`corewise_equal` fence replaced by a pointer to §4.7, §3's
class / `pack` / `prepare_batch` fences re-wrapped and the class exception line cut, §3's `unpack` doctest comment
moved left, §4.7's two DOC blocks re-wrapped for their indent; the scripts now paste the blocks as written, no
transform; `stepA2.py` reads the registration as §2's fence 4; the tree they make is identical to the one before, by
`diff -r`; every part-A block found verbatim in the tree); finding 2 (note §2.2's row and §5.2's EXPECT line
corrected; part R must make `_NoDrawBatch` a type of its own); finding 3 (accepted, for the handover). Prose §4's
preamble now says the interim `prepare_batch` docstring is `stepA3.py`'s (`NEW_PB`). `remake.sh` takes `TREE=DIR`.
Scratch: `scratchpad/k4_partA_close/` (`tree1` = the scripts before, `tree2` = after; `prose_to_built.py` the prose
edit). The six touched modules' doctests: 38 passed on the working tree. **Running:** the suite `-v -n 2`
(`scratchpad/k4_partA_close/suite_v.log`).
**Later (the closer).** In the scripts and records, NOT yet on the working tree (the first suite run was on the tree
as applied above): `_unwrapped` annotated (`stepA3.py`; it had none); the reviewer's N-1 (prose §3 gains "Part A's
interim texts": the class docstring's paragraph on the entries, which part A's tree still makes true, and the interim
`prepare_batch` docstring, moved from the script into the prose; `stepA3.py` reads them as §3's fences 7 and 8), N-2
(build notes at revision 4; §1.8 the 0-d boolean), N-3 (`_require_packed`'s and `_accept_packed`'s `value` its own
blank-line group, prose §1 and `stepA2.py`). `tree4` = the scripts now; its diff from the working tree is exactly
these. Next: re-apply (git checkout the 9 library/test files, rerun the five steps), then the final suite.
Records so far: `k4/partA/records/` (surface, import graph, kept text, any table); tools `k4/partA/` (mutants_A.py,
surface.py, import_graph.py).
**State (the closer, after the final suite and the gate).** On the working tree: part A whole, = `remake.sh A1 A2 A3
A3_tests A4` from `git archive HEAD` (checked identical), including N-1 to N-3, `_unwrapped`, and the strengthened
`allclose` test (`k4/steps/new_tests/`, copied to the tree). Final suite 1,969 passed / 92,028 subtests (log
`k4/partA/partA_final_suite_v.log.gz`); gate steps green; mutants 29/29; jit check 17/17; released fits identical;
records `k4/partA/records/`. **Open, waiting on the orchestrator:** the floor finding (jax 0.4.30's `vmap` rebuilds a
pytree with `object()` leaves; our unflattens validate and refuse them; `test_packed_frontend::TestPackedVectors::
test_jax` red on `tttt`). Prototype of the fix (validate a real leaf, build unchecked otherwise) on
`scratchpad/k4_partA_close/tree5` (NOT the scripts, NOT the tree). The handover `K4_partA_HANDOVER.md` is written
but for the floor cell (`__FLOOR__`).
**Closed (the closer, 2026-12-03).** The floor fix applied as ruled (`_rebuilt` in `uniform_tucker_tensor_train`,
both unflattens; prose §2's fence 5; `stepA2.py`/`stepA3.py`; the new test `test_vmap_reads_the_structure_and_a_real_
rebuild_is_checked`). On the working tree: part A whole = `remake.sh A1 A2 A3 A3_tests A4` from `git archive HEAD`
(checked identical). Final suite 1,970 passed / 92,034 subtests; gate steps green; mutants 30/30; floor 122 passed.
Handover `K4_partA_HANDOVER.md`; records `k4/partA/records/`. Nothing running.

## K4 part T: the implementer (2026-12-03, from ~02:00 CT; scripts on a scratch copy, nothing on the working tree)

State: `k4/partT_progress.md` (the file table, kept current; findings), `k4/partT_LEFT_FOR_PART_R.txt`, the steps
`k4/steps/stepT_*.py` (+ `_editT.py`: `write(long_lines=n)` for converted lines that were already over 120 columns),
the measuring shim `k4/partT_shim.py` (part R's refusals approximated; the left-for-R list is recorded by runs on
`T` + shim). Scratch `scratchpad/k4_partT/` (`A`, `T`, `TS`; `buildT.sh STEP...`, `mkTS.sh`, `run.sh TREE LOG FILES`,
`reds.py LOG`). Pitfalls met: the `_derivative_data` harness must NOT wrap a bare packed array (it would turn
`test_uniform_fitting`'s mirroring test into a test of the harness); `_fits.frontend_batch` must not `pack()` an
entries batch whose index is already one array; a packed frontend batch is checked at entry, so a test reaching the
engine's check through the frontend with a packed batch meets `unpack_index`'s words first (M3).

## K4 part A: after the review, and part T on the tree (the fix implementer, 2026-12-03)

**On the working tree:** part A = `remake.sh A1 A2 A3 A3_tests A4 A5` (A5 = `k4/steps/stepA5.py`, the review's fixes:
the narrow rebuild rule, `_rebuilt` in `backend/common.py`, `_require_packed`'s order, the signature columns, the
test rows; its texts in prose §2 "After part A's build review"). Record: `K4_partA_HANDOVER.md` §8. Scratch:
`scratchpad/k4_fix_and_T/` (`R` = the fresh remake through A5, `T` = through A5 + the 15 part-T steps, `TS` = `T` +
the shim; `suite_v.log` the after-review suite). Pitfall met: a `skipTest` inside a `subTest` marks the whole node
skipped on the floor's pytest (no subtests plugin), hiding its other rows: a version- or behaviour-dependent row goes
in a node of its own. Part T's steps apply after A5 unchanged (checked on `T`). **Part T is NOT yet on the tree**
(job 2 waits for the orchestrator's word, after part A's commit).

## K4 part R: the build (the part R implementer, 2026-12-03; step scripts on a scratch copy, nothing on the working tree)

**Read first:** `K4_partR_BUILD_NOTES.md` (readings of the note and prose, the step order, each step's red nodes) and
`k4/partR_progress.md` (the table of steps and their light runs). **Steps** `k4/steps/`: `stepR1.py` (the translation:
`_old_sample_ragged` T1/T2, the frontend batch, packed at `x0.N`), `stepR2.py` (`prepare_batch` final E1/E2, `_is_packed`
gone, the class paragraph, `LocalModel.batch`/`residual`/`jacobian`, the draw's and the validation batch's type before
their kind, §4.3/§4.4/§6 texts), `stepR3.py` (the uniform methods take `PackedVectors` only: `_require_index_array`,
`_require_no_edge` (U7), §1's signatures, §4.1/§4.2's docstrings, `_accept_packed`/`_check_sample`/`_as_index`
deleted), `stepR4.py` (pages: §5's passage, §4.8, §6), `stepR_tests.py` (the 10 left nodes and the coordinator's 3
additions), `stepR_new_tests.py` (+ `new_tests/partR_*.py.txt`: note §5.1 items 2's entries half, 3, 5, 6, 8, 9 in
`test_packed_frontend.py`). Remake: `TREE=<dir> ./remake.sh T_derivative_data ... T_jax_absent R1 R2 R3 R4 R_tests
R_new_tests` (on `b5be7453`; `remake.sh`'s comment says so). Mutants: `k4/mutants_R.py ROOT SCRATCH PYTHON` (12 rows).
Scratch `scratchpad/k4_partR_build/` (`tree2` = the full chain; `run.sh LOG ARGS` runs pytest there; `longlines.py
STEP TREE`; logs in `logs/`). **Pitfalls met:** the prose's long lines (the passage, the index comment, a return
comment) re-wrapped by decision 126's rule; `_require_packed` is one character longer than `_accept_packed`, so the
continuation lines move right by one (`stepR3.require_calls`); a test that checks its own source for the word `backend`
must not contain the word; an entries batch with the index as one array is packed already (`pack()` refuses it).
Part T's step `stepT_frontend_sampling.py` was revised at 04:39 (its `ragged` case restored); `stepR_tests.py`
converts the revised text, so part R needs part T's revised steps.
**Later (same, after part A's commit `b5be7453`).** Part T is ON the working tree, uncommitted: the 15 `T_*` steps
applied with the root (`remake.sh` now starts from `b5be7453`; `BASE=b5be7453^` for part A's steps), then
`stepT_frontend_sampling.py` changed after part T's review (the `ragged` case of `test_the_uniform_classes` restored)
and that file re-made from `HEAD` by the step. The left list has 13 nodes. Suite, shim (whole suite), slow tier and
floor all run and recorded: `K4_partT_HANDOVER.md`. Nothing running.

## K4 part R: the closer (2026-12-03; job 1 on a scratch copy, nothing on the working tree)

**Job 1 done on `scratchpad/k4_partR_close/`** (`T` = `remake.sh T_*` from `b5be7453`, identical to the working tree's
`t3toolbox/` and `tests/`; `tree` = the full chain `T_* R1 R2 R3 R4 R_tests R_new_tests R5`; `run.sh TREE LOG ARGS`,
`files.sh` / `files2.sh TREE OUT` the light runs one file at a time, logs in `logs/`; `scan_after.py TREE` the prose's
DOC/PAIR texts against a built tree; `o5_probe.py`, `o5_fits.py` what the ragged layer says to a `PackedVectors`).
**New:** `k4/steps/stepR5.py` (O5, after `R_new_tests`; `remake.sh`'s comment says so) with
`new_tests/partR_o5.py.txt`; prose §0 gains "The ragged layer given a PackedVectors (O5)" and rows T3, T4 (T2's ending);
5 O5 rows in `k4/mutants_R.py`. **Changed:** `stepR3.py` (two blank lines before `UT3Masks`); prose §1 and §5 say
where the build re-wrapped (R-D5), §0's U3 its order clause. The reading and the findings: `K4_partR_BUILD_NOTES.md`
§4 (C1 to C5). **Job 2 not started** (the orchestrator's word): apply `T_*` is already the tree; apply `R1 R2 R3 R4
R_tests R_new_tests R5` with the root, in that order.
**Ruled (decision 134):** job 1 accepted; C3 and C4 accepted as built (the handover's departures say C4 with its rows;
its mutant is `mutants_R.py`'s "O5: the held c not read on entry", killed); C5 left to K5/K6 (the handover's "left to
later slices", by name, each with what it raises today: build notes §4 C5). Job 2 waits for the orchestrator's word
(part T's review has the machine).
**Job 2 (the closer, 2026-12-03), state.** `remake.sh`'s default base is `6af185e5` (part T's commit); part R =
`R1 R2 R3 R4 R_tests R_new_tests R5 R6` (R6: the fifth reviewer's Q1 to Q5; `new_tests/partR_review5.py.txt`), and the
padded-width fit `TestAFitAtAPaddedWidth` is in `new_tests/partR_classes.py.txt` (R_new_tests). **On the working tree:
R1 to R6 applied** (identical to the remake from `6af185e5`). First suite (R1 to R5, before R6): 1,988 passed / 92,283
subtests, tally vs part T 20 nodes differ, all accounted (`k4/partR_suite1_v.log.gz`, `k4/partR_tally_T_vs_R_suite1.txt`;
`k1/tally.py --part=k4R`). Mutants on R1..R6 (copy `scratchpad/k4_partR_close/R6`): 28/28 killed. Done for the evidence
(job2/): released rows = prototype record; released fits = base record but T1's row; surface and import graph vs
`13439805`; text and site scans; any table. **Next:** the final suite (with R6), the gate (doctests, quickstart, pages,
examples incl. the two uniform ones vs `job2/ex_base_*.log`, Sphinx -W and the pages read), the slow tier, the floor,
the handover's placeholders (`K4_partR_HANDOVER.md`: __REPRO__, __TESTS__, __EVIDENCE__, __LATER__, __P19__, __ORCH__).
**Job 2, later.** Final suite (R1..R6): 1,991 passed / 92,293 subtests; vs the first run only R6's 3 new nodes
(`k4/partR_final_suite_v.log.gz`, `k4/partR_tally_suite1_vs_final.txt`, `k4/partR_tally_T_vs_final.txt`). Gate on
R1..R6 (`scratchpad/k4_partR_close/gate/`): doctest-modules 342, quickstart, pages 47, examples 14 (the two uniform
identical to the base's output, `job2/ex_base_*.log`), Sphinx 0 warnings. Reading the built pages found 3 short
references K4 wrote that render unlinked: **R7** (`stepR7.py`, docstrings only) applied to the working tree; needs
doctest-modules + Sphinx again and the pages re-read (then delete `gate*/sphinx_html`, `sphinx_doctrees`). Slow tier
running (`job2/slow.log`, pid in the shell); then the floor; then the handover's __REPRO__, __EVIDENCE__, __ORCH__.
**Job 2 done (the closer).** Working tree = `remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7` from `6af185e5`
(checked). Records moved to `k4/partR_records/` (suite logs and tallies, floor, mutants 28/28, slow tier 52 / 13,076,
released rows and fits, surface, import graph, scans, any tables). Gate with R7: module doctests 342, Sphinx -W 0, pages
read; Sphinx output deleted. Handover `K4_partR_HANDOVER.md` written. Nothing running.

## K5: the plan phase (the K5 implementer, 2026-12-03, on `b7f54141`), at design revision 1

**For a builder with a narrow orientation, read in this order:** `K5_DESIGN_NOTE.md` §0 (summary), §3 (the design;
§3.1 the selection, §3.2 the refusals, §3.3 the single operations), §5.1 and §5.2 (the tests; what part T and part R
convert, node by node), §7 (parts T, S, R; the evidence), §8 (decisions D1 to D15); `k5/prose_edits.md` §0 (every
refusal's words, `<end>` = `packing._packed_refusal_end`, written in full there) and §1 (the signatures), then §2 to §5
as you build R. Rulings: the note's §9 (all five open points ruled; O1 is with the maintainer, design with
`frame_padded_width`). `K5_DESIGN_RESPONSE_r1.md` for what round 1 changed.

**The prototype is the build's best draft, not the build:** `k5/remake_proto.sh DIR r2` (`git archive HEAD`, then
`proto_edit.py`, `_r1`, `_r2`); `k5/partT_shim.py DIR` approximates part T's test conversions. Where the prototype and the
note differ, the note wins: the prototype does not have `C` by `frame_stack_shape`, `ut3_full_sum`'s layer check, E14,
E6/E7 for every layout's words, the texts, or the new tests. Its messages for E1 to E5, E8 to E10, S2, B1, B2 and F1
are the prose's or close to them; take the prose's.

**Tools** (`k5/`): `k5_sites.py ROOT` (the scan; rerun on the built tree: section A must find nothing),
`text_scan.py ROOT` (prose §6 says which lines may remain), `red.py LOG [--nodes]`, `battery.py save|compare|junk`
(values against `614676f9`, the rounding class exactly prose/note §2.5's keys; the junk matrix), `cast.py`,
`kp_slack.py` (TestKpAtTTSlack per kind), `gate_program_size.py [--jaxpr] [--d ...]` (both counts, recursive jaxpr),
`released_rows.py` (run on `git archive v2026.5.0`, the base, the built tree), `r2check.py` (the round-1 refusals),
`doctests_run.txt` (`python -m doctest` with `PYTHONPATH` the tree). Records beside each.

**Pitfalls met:** the first prototype dropped the ragged `K =` line in `_read_K` (fixed; the first run's 276 red nodes
are that bug, `red_proto_run1.txt`); the released transposes took `c` first and `ut3_probe(ww, data)` (released_rows
switches on `REL`); `np.shape` of a tuple holding the masks tuple crashes (describe safely); a `PackedVectors` built for
an index needs real mode sizes (`r2check.py`'s E2 row did not build); waiting with `pgrep -f` matches its own shell (wait
on the log's last line, or a PID); a foreground wait is moved to the background after 180 s.
**The record:** `k5/protoT_suite_v.log.gz` (proto r1 + the shim): 48 red test nodes, no library path; the outside run
(`proto_outside_status.txt`): 2 module doctests red (rewritten in prose), pages and examples green, the three uniform
examples identical to the base. Scratch trees deleted; nothing running.

## K5 part S: the build (the part S implementer, 2026-12-03; step scripts on a scratch copy, nothing on the working tree)

**Read first:** `K5_partS_BUILD_NOTES.md` (one page: the four seams S-1 to S-4, decided; the steps) and
`k5/partS_progress.md` (the table of steps and their light runs). **Steps** `k5/steps/`: `stepS1.py` (the selection:
`_masked`, the entry before the dtype and the cast, the held variables, the exit by `_mask_variable` with `'w'`;
`ut3_unscale_coordinates` selects scales, Tucker and TT supercores; S1's texts; two `test_data_preparation` tests
converted, S-1), `stepS2.py` (the single operations in `sampling_steps`; `_core_shapes`, `_read_setting` / `_read_K` /
`_check_stacks` read whole supercores with today's words, `C` by `frame_stack_shape`; `_data_space_arrays` by shapes;
texts), `stepS3_tests.py` + `new_tests/partS_*.py.txt` (items 1, 2, 3, 4, 6's docstring, 11, 13, item 8's selection
half; `TestJunkIsNeverRead::test_each_input_alone` is the coordinator's per-input point). Remake:
`TREE=<dir> k5/steps/remake.sh S1 S2 S3_tests` (after part T's `T_*` if those are final: S3's spans avoid T's lines;
not yet checked against T's final steps). Mutants: `k5/mutants_S.py TREE PYTHON [M1 ...]` (M1 to M9, M12a-c, M13,
M14, and M5 per input, 12 rows). Scratch `scratchpad/k5_partS_build/` (`base`, `tree`, `tree_testsonly` = base + S3
only; `run.sh TREE LOG ARGS`; `rounding_keys.py BEFORE AFTER`; logs in `logs/`).
**Light runs:** see the progress table; the battery's classes and the gate as the note's record (entries `w` 21 / 16:
S-4's exit select); on the base library every new test fails where it tests S (`logs/S3_on_base.log`).
**Done after:** S applies on part T's 20 steps as they stood at 2026-12-03 evening (`tree_T`; light runs green, the
progress table); mutants 25 of 25 killed (`k5/mutants_S_record.txt`). **Not done:** the full suite (waits for the
orchestrator's word); the slow-tier nodes of S3 (`T3TOOLBOX_SLOW_TESTS=1` on `TestEquivalence` and
`TestJunkIsNeverRead` only); a recheck if part T's steps change.

## K5 part R: the build (the part R implementer, 2026-12-03; step scripts on a scratch copy, nothing on the working tree)

**Read first:** `K5_partR_BUILD_NOTES.md` (one page: R-1 to R-10, decided; F-R1 for the orchestrator) and
`k5/partR_progress.md` (the steps and their light runs). **Steps** (`k5/steps/`, after part T's 20 and part S's 3;
`remake.sh`'s comment gives the order): `stepR1.py` (the engine and `packing._packed_refusal_end`; E1 to E14, F1's
`frame_padded_width`, D5), `stepR2.py` (the 19 twins), `stepR3.py` (`ut3_unscale_coordinates`, `pack_batch`, the
oracle, `_W`, the translation, the frontend's texts and U6, the deletions in `ut3_operations`), `stepR4.py` (the three
pages), `stepR5_tests.py` + `new_tests/partR_uniform_backend.py.txt` (part T's left nodes converted; the refusal
table `test_ragged_sequences::TestTheUniformBackend`; `pack_batch`'s rows; the walk; the import graph). Scratch
`scratchpad/k5_partR_build/` (`tree` has its own `git init` with T+S as its first commit: `git diff` shows R;
`run.sh LOG FILES`, `runfiles.sh FILES` one at a time; `logs/`).
**What stands on the copy:** R1 to R5, every touched module's doctests and the three pages pass; every touched or new
test file alone passes but part S's red node (F-R1). **Not done (next):** (1) **prose §1's annotations of the steps**
(`sampling_steps.py`: `_modes`, `_with_K`, `_weighted_sum`, `w_tilde_step`, `r_step`, `f_step`, `r_block_sumsq_step`,
`Jp_norm_sq_step`: `typ.Any` → `RaggedOrPacked` where the form passed is the form returned, the written union where it
is only read; aligned columns, long types with their comment below) as a step `R6`, and the `typ.Any` table (removed:
the engine's and `computed_names`' `y`, `full_weight`, and the deleted readers'; **added by R1:**
`_require_uniform_engine_arguments`' `sample`, `y`, `full_weight`, `Vc`, `variations`, `core_directions` (a refuser
takes any object, as `_check_form`'s `value`), and the prose's `_packed_refusal_end`'s `value`); (2) mutants M10 to
M15; (3) `released_rows.py` against `released_rows_records.txt` and `k5_sites.py` section A on the built tree; (4) the
full gate on the orchestrator's word (the suite, the examples, Sphinx `-W` with its `:py:` roles read for the deleted
names). Nothing left running.

## K5 part S: the closer (2026-12-03 evening; job 1 done on a scratch copy, nothing on the working tree)

**Where it stands:** part S's three steps fixed and re-proven on part T's final tree (build notes §4 "The closer's
reading", `k5/partS_progress.md`'s last paragraph): C-1 (decision 148's node), C-2 (`_masked`'s masks as host bool),
C-3 (`_core_shapes` reads a sequence core by core). Scratch `scratchpad/k5_partS_close/`: `treeT` (`HEAD` + the 20
`T_*`, identical to the working tree), `tree` (+ `S1 S2 S3_tests`), `T_steps.txt` (the order of part T's steps),
`runfiles.sh TREE LOGDIR FILES` (each file alone), `battery_oracle.py` (the oracle and twins battery), `sigscan.py` /
`refscan.py` (the `ast` scans), `logs/` (`battery_T.npz`, `battery_TS.npz`, `oracle_*.npz`, `summary.txt`, gate,
mutants). **Not done:** `tests/test_dispatch.py` whole on the final tree (stopped twice for the reviewer's suite; it
runs in job 2's full suite). **Job 2** (on the orchestrator's word, after part T is committed): `remake.sh`'s comment
(part S from part T's commit by `S1 S2 S3_tests` alone), the steps on the working tree, the full suite `-v -n 2`
against `k5/partT_suite_v.log.gz`, the gate without its suite, the slow tier, the floor (with the gate on its jax),
the evidence, `K5_partS_HANDOVER.md` in K4 part A's form. Nothing left running.
**Job 2 done (2026-12-04):** part S on the working tree, uncommitted; `K5_partS_HANDOVER.md` written (the evidence
in its §3 and `k5/partS_evidence_record.txt`). Scratch trees deleted; the logs kept in `scratchpad/k5_partS_close/job2/`.

## K5 part R: the closer (2026-12-04; job 1 on a scratch copy, nothing on the working tree)

**Read first:** `K5_partR_BUILD_NOTES.md` §4 ("The closer's reading": what part S handed over, answered; slips; C-R1
to C-R4 for the orchestrator) and `k5/partR_progress.md` ("The closer"). **Steps** now `R1 R2 R3 R4 R5_tests R6 R7
R8_item5` (`remake.sh`'s comment): R6 the steps' annotations; R7 part S's handover items (`ut3_unscale_coordinates`'
S4/S5, `_core_shapes`, the cast's reason, the tests of (e) and (f); `new_tests/partR_closer.py.txt`); R8_item5 the
design's test item 5 (`new_tests/partR_item5_*.py.txt`). Slips fixed in `stepR2.py` (`ut3_full_sum`'s return
comment) and `stepR3.py` (a comment column). Tools: `k5/mutants_R.py` (M10 to M15, M5i, M5o), `released_rows.py`
(rows B23, B24). Scratch `scratchpad/k5_partR_close/`: `treeS`, `tree_final` (= `BASE=31bd509d remake.sh S1 S2
S3_tests R1 ... R8_item5`), `tree` (the same less the two comment fixes; the light runs ran there), `scripts/`
(`runfiles.sh TREE OUT FILES`, `anyscan.py BEFORE AFTER`, `zerod.py`), `logs/`. **Job 2** waits for the
orchestrator's word: part R from part S's commit by the eight R steps alone.
**Job 1 done:** `stepR5_tests.py` also converts `test_packed_frontend`'s U6 row (found red by the per-file run).
`tree_final` is the final remake; every light run on it green (build notes §4); mutants 53/53
(`k5/mutants_R_record.txt`); released rows `k5/released_rows_records_R.txt`. Nothing running.

## K6: the design (the K6 implementer, 2026-12-04, plan phase, on `533168b7`), at design revision 1

**For a builder with a narrow orientation, read in this order:** `K6_DESIGN_NOTE.md` §0 (summary), §3 (the design: §3.2
what each new function checks, §3.4 the member), §5 (the tests; §5.2's R table node by node), §7 (parts A, T, R),
§8 (D1 to D11); `k6/prose_edits.md` §0 (every refusal's words; UNPACK = `packing._ragged_refusal_end`), then §2 (the new
functions in full: code and docstrings) and §3 (every replacement of part R, in full) as you build.

**The prototype is the build's best draft:** on a `git archive HEAD` copy, `python -B k6/proto_edit.py ROOT A` (part A,
from the fragments in `k6/proto/`), then `python -B k6/proto_edit_R.py ROOT` (part R's seven steps) and
`python -B k6/partT_pages_examples.py ROOT` (part T's pages and examples). Each asserts every replacement once. Not in
the prototype: the tests (part T's 93 calls and part R's nodes are the build's; `k6/partT_compat.py` only fakes the old
names for measuring), the steps' `remake.sh`. `prose_edits.md` §2 and §3 are generated from the prototype
(`make_prose_texts.py ROOT_R`, `render_replacements.py ROOT_A`): if the build changes a text, regenerate or edit both.

**Tools** (`k6/`): `k6_sites.py ROOT` (the scan; on the built tree section A must list no call of a deleted name outside
tests that part R deletes), `today_verdicts.py` (run with `PYTHONPATH` the tree: what each function says),
`battery.py save FILE` on the commit before / `compare FILE` on the part's tree / `inprocess` on part A (5,620 cases,
0 differ on the prototype), `refusals.py` (149 rows at revision 1, every fix run to its end; it is the draft of §5.1
item 1), `dead_copies.py BASE NEW`,
`any_count.py BASE NEW`.

**Pitfalls met:** a replacement whose old text ends mid-line leaves a long joined line (four did; the scripts now
replace whole lines; check `awk 'length>120'` against the tree before); `np.asarray(None).tobytes()` is an address, so a
comparator must treat `None` apart; a battery whose labels collide silently drops cases (it now asserts unique labels);
the dead copies are not after a `return` in their block (they are executed with `keep_W=False`): K3's record said
"dead", the trace says "unread"; the shared-factors example takes 5 minutes here.
**The records:** prototype runs `k6/red_protoR_compat_nodes.txt` (the 20 nodes red at R through the wrappers),
`k6/red_protoR_compat_run.txt`, `k6/red_protoR_compat_dispatch.txt`; `k6/examples_base_vs_protoR.txt`. Scratch trees
deleted; nothing running.
**Revision 1** (after review r1 and decision 161): `_aligned_padded_frame` is kept as the checked call of the member
(S1); `jets._require_same_count` in the three pairing functions (S2); the frontend probe face checks `y`'s widths;
`t3_unscale_coordinates` refuses a uniform `x` (m4); `docs/aligned_padded_frame.md` edited (S3). `K6_DESIGN_RESPONSE_r1.md`
lists where. The prototype scripts carry all of it; `prose_edits.md` §2/§3 regenerated. Pitfall: in `refusals.py` a
lambda inside a loop must bind the loop's values as defaults (one row's fix read the loop's last `name`).

## K6 part A: built (the part A implementer, 2026-12-04; on the working tree, uncommitted)

**What stands:** part A on the working tree (7 files: `jets.py`, `data_preparation.py`, `fitting.py`; `test_jets.py`,
`test_data_preparation.py`, `test_dispatch.py`, `test_import_graph.py`); `K6_partA_HANDOVER.md` (the evidence, every
row read); `k6/partA_progress.md`; records in `k6/partA_records/` (gate, floor, mutants, battery, tally, surface,
`typ.Any`); the suite log `k6/partA_suite_v.log.gz`. **Remake:** `cd k6/steps && BASE=984732a4 TREE=<dir> ./remake.sh
A1 A2 A3 A4_tests` (`984732a4` and `a2eb848c` have the same library, tests, docs, examples).

**Where the texts came from:** the designer's fragments `k6/proto/{jets,prep,fitting}_A.py`, split at their marker
lines (`# KEY (...)`) into `k6/steps/new_code/<KEY>.py.txt`, verbatim; the steps insert them where `proto_edit.py`'s
`part_A` did. Checked: `make_prose_texts.py` on the prototype regenerates prose §2 exactly, and `diff -r` of
`t3toolbox/` between `proto_edit.py ROOT A` and A1 to A3 is empty. So prose §2 = `new_code/` = the tree. If part R
changes a text of §2, regenerate prose §2 from the built tree (`make_prose_texts.py ROOT`) or edit both.

**For part T:** A's new tests call only the new names; leave them alone (ruled, R3). Today's tests are T's.
**For part R:** (1) R3 ruled: fold A's value tests (`test_jets.py::TestTheKindFirstConverters`'s five value tests;
`test_data_preparation.py::TestTheKindFirstFunctions`'s norms, direction, coordinates, round trip, dtype tests) into
the converted classes, keeping every assertion that is not a duplicate (the list: `K6_partA_HANDOVER.md` §5). Keep
`TestTheKindFirstConverters::test_the_refusals`, `TestTheRaggedOnlyHelpers`, the frontend and counts tests, and the
four `test_dispatch` methods (no T test duplicates them). (2) `TestPublicNames::test_the_public_names_are_these` (renamed
in A, no count in the name) to the final eleven. (3) R4: the frontend docstrings already state D1's `TypeError`; add
the container rows of `wrong_scales` (now `TypeError`) to A's frontend test with D1's words. (4) The mutant runner
`k6/mutants_A.py` is the model for R's.

**Pitfalls met:** a lambda in a loop must bind its loop values as defaults (once again: `given` in a fix lambda);
replacing a docstring's first line only leaves the rest of its line behind (two lines of 140 columns: check `awk
'length>120'` on the texts before running a step, `_edit.py` refuses them anyway); a long line identical to one
already in the file passes `_edit.py`'s check (it compares against the file's old lines), so wrap copied lines too;
the head moved under me (`a2eb848c`, dev files only): check `git diff --stat BASE HEAD -- t3toolbox tests docs
examples` before applying steps to the working tree; `test_dispatch.py` alone takes ~20 min at `-n 2`, the suite 40.

## K6 part R: the closer (2026-12-04; part R applied to the WORKING TREE, uncommitted)

**What stands:** R1 to R12 on the working tree (from `b066ec96`; `remake.sh`'s part R chain reproduces it);
`K6_partR_HANDOVER.md` (the evidence, every node of the tally named); `k6/partR_progress.md` ("The closer"); records in
`k6/partR_records/` (gate, slow tier, floor, battery, refusals, mutants, tallies, label maps), the suite log
`k6/partR_suite_v.log.gz`. **Pitfalls met:** `remake.sh` archives no top-level file but `README.md` and
`pyproject.toml`, and `docs/release_notes.md` includes `../CHANGELOG.md`: a Sphinx build on a remade copy needs it
added; tests that label subtests by `file:line` (`test_contractions_interpreter`'s literal-site tests,
`TestOracleSeam`) move with any edit above the site: map them through the line changes (`partR_records/tools/
sitemap_labels.py`) before calling a difference real; `label_tally.py`'s labels in an xdist log are quoted
`function="'...'"`, not `function='...'`.

## K7: the design (the K7 implementer, 2026-12-05, plan phase, on `126b2b90`), at design revision 0

**For a builder with a narrow orientation, read in this order:** `K7_DESIGN_NOTE.md` §0 (summary), §2.2 (every test
node that fails under the default, with its disposition), §3.1 (the plugin) and §3.2 (the meta-test), §5 (the tests;
§5.2 node by node), §7 (parts L, T, M), §9 (the open points, as ruled); `k7/prose_edits.md` §0 (the refusal rows), §1
(the library texts), §2 (the page sections), §3 (the test modules' docstrings).

**The prototypes are the build's best drafts:** `k7/proto/_hostile_padding.py` (the plugin; install from
`conftest.py`) and `k7/proto/test_junk_coverage.py` (the meta-test: the enumeration and the registry mechanism are
done; 25 cases of the 60 or so are written; the frontend, local-model and optimizer cases are the build's, from
`Env`). The measuring shim `k7/k7_shim.py` is NOT the plugin (it has no opt-out, it records): do not copy it.

**Tools** (`k7/`): `run_matrix.sh TREE OUT MODE JUNK [FILES]` (every test file but `test_dispatch.py`, one at a time,
junit per file; waits for 4 GB free), `analyze.py RUN [BASE]` (the failing nodes), `run_census.sh`, `k7_census.py`
(which public entry each uniform engine call came through, junk or not), `mutate.py TREE NAME`, `mutants.sh BASE OUT
[NAMES]` (the default against one removed selection, the dedicated junk tests deselected), `downstream_probe.py`
(G-2), `carried_today.py`, `bond_widths.py`, `surface.py`. Records in `k7/records/`.

**Pitfalls met:** a whole-suite pass at one file at a time takes about 45 minutes here (the reviewer's runs share the
machine); `--tb=line` loses the line number in the junit text (rerun the node with `--tb=short`); a class's
`vars()` includes dataclass fields (the enumeration excludes them); `UT3Tangent.from_t3tangent` and `zeros` are
staticmethods, `UniformTuckerTensorTrain.from_t3` too (a wrapper must keep the kind of descriptor); a watcher whose
own command line contains the pattern it `pkill`s kills itself first (write it as a script file).

## K7: the design, revision 1 (the second K7 implementer, 2026-12-05, plan phase, on `53967d24`)

**What stands.**
- `K7_DESIGN_NOTE.md` revision 1 is **the lean design** (A: a junk-in coverage test, nothing wrapped; B: the shared
  helpers hostile by default; C: the rule in `testing_strategy.md`; D: the library part). The maintainer answered O1
  against rev 0's plugin mid-revision, and the orchestrator withdrew it and the S1 module classification. The note is
  for the maintainer's final word, not yet to build.
- `K7_DESIGN_RESPONSE_r1.md`, finding by finding. `k7/prose_edits.md` revision 1: §0 refusal rows (F1 to F4 per
  reader, F5/F5b/F5c, F6, C3/C4c/C8), §1 every library text, §2 the page sections of the lean design, §3 the test
  modules.

**For a builder, read in this order.** Note §0 (the six measurements), §2 (A to D), §5 (tests, mutants, parts), §7
(open points). Then prose §0, §1, §2.

**The drafts.**
- `k7/proto_lib.py TREE [PARTS]` is part D's library code (parts `G1`, `F14`, `F5`, `F6`, `S4`, `G3`). Each edit is
  asserted once; prose §1 is the same text.
- `k7/proto/test_junk_coverage.py` is design A (green on part D's library, 2 s).
- `k7/proto/_hostile.py` and `k7/helpers_hostile.py TREE` are design B.

**The tools.**
- `lean_mutants.sh` (measurements 1 and 2), `helpers_runs.sh` (measurement 4);
- `members_today.py`, `store_refusals.py`, `frame_form_trace.py` (a pytest plugin: `-p frame_form_trace`),
  `g1_check.py`, `s4_fixes.py` (part D's evidence; run each with `PYTHONPATH` = the tree, on today's and on a
  `proto_lib.py` tree);
- records in `k7/records/` (`lean/` for this revision's measurements).
- **Withdrawn, kept as record:** `k7/proto/plugin_withdrawn/` (the plugin with B1 and S3 answered, its test, the
  rev-1 module-classifying meta-test), `b1_runs.sh`, `m1_runs.sh`, `m1_variant.py`, `meta_mutants.sh`,
  `install_proto.sh`, `run_plugin_matrix.sh`, `all_runs.sh`, records `b1/`, `m1/`, `meta_mutants.tsv`.

**Pitfalls met.**
- `rm -rf $S/$t` is refused by the harness; write `"${S:?}/${t:?}"`.
- `git mv -k` stages a rename: unstage with `git restore --staged` (no agent stages).
- A `sed` that silently does not match makes a "survives" measurement worthless: count the edited marker before
  running (it happened once here, caught).
- The ragged engine's `np.shape` reads a list member as an array, so a list passes its checks and crashes later
  (G-4).
- A `UniformTuckerTensorTrain`'s `.data[3]` is the pair `(tucker_edge, tt_edge)`, masks that already carry `C`.

**Revision 2** (after review r2; decisions 178 and 180).
- The lean design is confirmed by the maintainer.
- `TestTheTwinsWithJunk` is kept.
- F6 is in `_require_ragged_engine_sample`.
- The helpers' junk is seeded by the test (`_hostile.rng`).
- There is no `PRECONDITION` bucket.
- `TestTheHelpersJunk` is added.
- The controls' `junk='finite'` is set in their own methods.
- The tools: `r2_registry_mutants.sh` (every edit asserted) and `r2_seed_check.sh` (one file in two orders).
- Records are in `k7/records/r2/`.
- Pitfall: `pytest --collect-only -q -q` prints no node ids; use one `-q`. An empty list then runs the whole `tests/`
  folder, so the script now refuses an empty list.

## K7 part D: built (the part D implementer, 2026-12-05; on the working tree, uncommitted)

**What stands:** D1 to D11 on the working tree (from `f832a93a`; `k7/steps/remake.sh` reproduces it, `BASE=` and
`TREE=` both required); `K7_partD_HANDOVER.md` (the evidence, every node of the tally named, every changed message old
and new); `k7/partD_progress.md`; records in `k7/partD_records/` (suite log, tallies, gate, floor, mutants, battery,
evidence, `d11/`). Tools: `k7/mutants_D.py TREE PYTHON` (24 mutants, every edit asserted), `k7/battery_D.py save|compare
FILE` (K6's battery's kind-first calls + engine/oracle/LocalModel cases, bitwise). Step D11 is decision 182 (the guard's
shapes first; a number member refused on the sums-only route; the reader takes `order`).

**For part A+B+C:** the registry's G-1 rows should now pass (the guard masks and compares masks; a wider frame keeps
"different core shapes"). `test_sampling_uniform.py` gained `TestTheCarriedCases` and `ragged_shape_match` at its end,
and five imports (t3, t3m, ut3, ufv_conversions, ut3_conversions); part B's `UniformCase` edits do not touch them.
`test_ragged_sequences.py` gained a module helper `_leaves`.

**Pitfalls met:** `LeastSquaresOracle.query` returns `(values, held)`, not the values; the harness refuses
`rm -f $S/...` (write `"${S:?}"/...`); a foreground wait is moved to the background after 180 s, so wait on a
background task's notification; `run_gate.sh` finds its repository from its own path, so for a docs copy, copy
`run_gate.sh` and `timed.py` into `<copy>/dev/graded_messages/implementation/`; `git archive` gives `docs/make.bat`
other line endings (a `diff -r` shows it, not a finding).
