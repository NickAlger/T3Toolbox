NOT YET. The lean design is the right size and its measurements hold under my reruns; three small should-fix findings (a deletion that loses tests, F6 in the wrong function, the helpers' junk not seeded per test), each a few lines of the note.

# K7 design review, round 2

Reviewer 2 (Claude), 2026-12-05, of `K7_DESIGN_NOTE.md` revision 1, `k7/prose_edits.md` and `K7_DESIGN_RESPONSE_r1.md`,
with decisions 175 to 179, on `7baedb9c` (the library unchanged since `126b2b90`). Scratch:
`scratchpad/k7_reviewer2/`: `base/` = `git archive HEAD` plus the registry; `lib/` = `base/` with `k7/proto_lib.py`
applied (all six parts); `bh/` = `base/` with `k7/helpers_hostile.py` applied. My tools:
`k7/reviewer_tools/r2_partD.py`, `r2_mutants.sh`.

**What I traced before reviewing.** `UniformTuckerTensorTrain.probe` -> `ut3_sampling.ut3_probe` (`_require_layout`,
then one engine call) -> `sampling_variables`: entry selection of every floating input by `_UNIFORM_MASKS` through
`_masked` (`where(total, x, 0)`, `:2259-2267`), the held variables by their table, the exit selection of every output
including the `'w'` echo (`:2296-2298`); `_check_stacks` (`:1180`, "removable, pending O-18") and
`_require_ragged_engine_sample` (`:1897`, also called by the oracle's own sums, `backend/fitting.py:700-702`);
`packing._is_member`; `frame_form` and its readers; `fitting._require_at_frame` beside
`UT3Tangent._check_same_tangent_space` (`uniform_manifold.py:246-266`) and `safety.frames_equal`'s contract ("callers
pass real content only"); the four helpers and `UniformCase`'s `junk` (a kind or a number; `junk=False` reads as
`0.0`); `TestTheTwinsWithJunk`, the covering design's `CONFIGS`, `TestKpAtTTSlack`.

## 1. The six measurements, checked

1. **Today's suite kills the door mutants** (sample of four, each against the one file the note says kills it first,
   on today's library; `r2_mutants.sh`, records `scratchpad/k7_reviewer2/mut/`). All killed, by the tests the note
   names:
   - `D`'s entry selection: `test_the_covering_design_with_hostile_junk` (2,365 subtests), `TestJunkIsNeverRead`
     (33);
   - the exit selection: `test_the_covering_design` and its hostile twin (72 each), `TestJunkIsNeverRead` (22),
     `TestKpAtTTSlack` and `...Apply`'s sample controls;
   - a product mask on `D` alone: the covering design with hostile junk (2,437), `TestJunkIsNeverRead` (39);
   - the oracle's selection of `y`: `TestTheOraclesOwnSums`' two inf/nan tests (6).
   Revision 0's "6 of 8 survive" was indeed a measurement with these deselected. Confirmed.
2. **The registry alone kills the same sample** (on `lib/`): `D` 47, exit 2, product on `D` 45, oracle 1; unmutated 0.
   **It cannot pass vacuously:**
   - the junk writer writing nothing: 34 failures (the 30 landing subtests and the 4 known rows "now hold");
   - finite core junk with a product mask on `D`: **0 failures**; with the design's non-finite core junk: 45.
     Confirmed, but **not by the designer's tool**: `k7/meta_mutants.sh`'s sed for `product_D_finite` targets
     `junk = env('hostile', row.cores)`, a line of the withdrawn draft; on the lean prototype it matches nothing and
     the mutant runs with hostile junk (my first run, with the same sed: 45, not 0). With a correct edit of
     `run_case` the claim holds. See m1.
   - its clean run is clean only by construction (m9).
3. **The same-frame bug on today's library:** 6 failures (the 4 trial-tangent rows with "it is at a different frame",
   the 2 precondition docstrings); on `lib/`: 8 passed, 96 subtests, 1.7 s. Confirmed.
4. **The helpers hostile:** the designer's 14 files I did not rerun (recorded, and reproduced in round 1's
   helpers-only run). **The part the designer did not run: `tests/test_dispatch.py`'s tests that use the helpers**,
   which I found by a scan (`F.uniform`, `F.frontend_batch` and its `_fmodel`, `dd.*`, `tsu.UniformCase`): 21 tests,
   run by `-k` on `bh/`, single process: **21 passed** (234 s; 36 helper calls logged in 9 of them, the rest through
   `UniformCase` or unlogged `dd` paths). With `junk='finite'` written at `TestKpAtTTSlack`'s `UniformCase` the five
   controls pass (8 passed in the three classes).
5. **Size and time:** 22 enumerated names, 34 frontend entries, 63 rows, 4 known; 8 tests, 96 subtests, 1.7 to 1.9 s
   on this machine. A real new name added to `ut3_sampling.__all__` fails `test_every_name_has_a_case`; a name
   removed from it (a stale case) fails it too.
6. **What the lean design misses (§3):** complete in kind, with one weighing to correct (m3). The registry's rows are
   all `C = ()`, `K = ()`, order `()`, and the frontend's local model and optimizers run on the probe kind only; §3's
   second bullet ("an edit on a path ... a registered case does not run") covers that honestly, and the stacked,
   derivative and apply/entries paths downstream get junk only where B's helpers build their inputs.

## 2. Findings

### S1 (should fix). Deleting `TestTheTwinsWithJunk` loses assertions; the note's `TestEachTwin` does not exist

**Where.** Note §2 A ("It absorbs `TestTheTwinsWithJunk` ... clean-against-ragged is `test_sampling_typed.py`'s
`TestEachTwin` and the covering design's already"); prose §3.1.

**Evidence.**
- There is no `TestEachTwin` anywhere in the tree (`grep -rn TestEachTwin`: only the note).
- The class compares each of the 19 twins **against its ragged twin** (values) at a stack `C = (2,)`, with `K = (2,)`
  on the transposes' `c` and on the variations, and `ut3_full_sum` against the dense sum. The registry compares
  clean against junk, unstacked. What is lost: the twins' values against the ragged layer, and junk at a stack.
- For some twins this class is the only value test by name: `ut3_entries_corewise_hessian` appears elsewhere only in
  `test_ragged_sequences.py`'s refusal rows (which run the uniform call without checking its value) and in
  `test_dispatch.py`'s jit tests.

**What would resolve it.** Keep `TestTheTwinsWithJunk` (it costs nothing, and its `__all__` check beside the
registry's is harmless), and drop "absorbs" from the note, prose §3.1 and the build's test list. (Moving its ragged
comparison and its stacks into the registry is the alternative; it is more work for no gain.)

### S2 (should fix). F6 is drafted in `_check_stacks`; it belongs in `_require_ragged_engine_sample`

**Where.** Prose §1.7; `k7/proto_lib.py` part `F6`.

**Evidence** (`r2_partD.py`, on `lib/`).
- `_check_stacks`' docstring ends "(A removable check, pending O-18: delete this function, its one call and its test
  class.)". A refusal placed there goes if O-18 is acted on, and the crash returns silently.
- The oracle reads a ragged sample "by the engine's rule" without the engine when it is asked only for its own sums,
  by calling `_require_ragged_engine_sample` (`backend/fitting.py:700-702`), "so that a batch is refused alike
  whatever is asked of it". With F6 in `_check_stacks`, a list member is refused when the oracle is asked for `f`
  and **runs** when it is asked for `y_block_sumsq` (measured).
- `_require_ragged_engine_sample`'s docstring already says "its members are read after"; the entries index's members
  are read right after it (`_require_index_members`).

**What would resolve it.** The same four lines in `_require_ragged_engine_sample`, for `kind != 'entries'`, after the
container's check (the entries index's members stay `_require_index_members`', lists allowed by K3's ruling). Its
docstring and the engine's `Raises` say so. One test row through the oracle's sums-only query.

**My judgement of F6 itself** (the orchestrator's question): **as small as drafted.** Four lines, `d` `isinstance`
checks per call, at trace time only under `jit` (a jax sample traced under `jit` runs: measured). It refuses nothing
that runs: a list or tuple member crashes today (`AttributeError` in `jet_contract`); `None`, a string or a dict get
the shape's `ValueError` today and a `TypeError` after, which is the exception rule for a wrong container; a number
keeps its `ValueError`. The entries index is untouched. Take it, in the place above.

### S3 (should fix). The helpers' junk is not seeded per test

**Where.** `k7/proto/_hostile.py`: `rng()` draws from `default_rng([20261205, next(_COUNTER)])`, a module-global
counter; prose §3.2 ("each call of `rng()` gives the next of a fixed sequence, so a run is reproducible").

**Evidence.** The suite is per-test seeded and order-independent (`CLAUDE.md`; CI runs `-n auto`). The counter makes
the junk a test sees depend on how many helper calls ran before it in its worker: a hostile-only failure in CI need
not reproduce when the test is run alone. `UniformCase` and the registry draw from their own seeds and are fine.

**What would resolve it.** Key the generator to the test: for example `default_rng([20261205,
zlib.crc32(os.environ.get('PYTEST_CURRENT_TEST', '').encode()), k])` with `k` a counter reset when the test id
changes; or derive it from the arguments (shape and the helper's own seed). Two lines; do not draw from the global
`np.random` stream (that would shift what the tests draw after it).

### Minor

- **m1. Measurement 2's finite-junk row was made by a tool that does not apply to the lean prototype** (above). The
  build's mutants assert that every edit applies once, test-side edits included (`mutate.py` does so for the
  library; the shell `sed`s do not).
- **m2. G-1's regression test.** `k7/g1_check.py`'s safe-mode row (c) is refused by `randn`/`project`'s orthogonality
  precondition while the tangent is built, not by the guard. Build the tangent at the other masks under `unsafe()`,
  then call the model in safe mode, in unsafe mode and under `jax.jit` (my `r2_partD.py` (3): the fix refuses all
  three with the structural words; today safe mode refuses numerically and unsafe and `jit` **accept**), and assert
  the words. The words print the mode sizes even when only the masks differ ("`((4, 5, 3) vs (4, 5, 3))`"): name the
  ranks, or say "other rank masks" when the sizes agree.
- **m3. §3's "57% of uniform engine calls" is round 1's 142-helper run, not design B's four helpers.** Say so, or
  drop the figure: the four helpers' exposure is not measured and need not be.
- **m4. The `PRECONDITION` bucket is more than the goal needs.** Its three functions are outside the enumerated
  modules, so nothing enforces that a new one is listed; `test_the_preconditions_are_stated` greps docstrings, and
  `test_a_precondition_function_on_zero_padding` runs one of the three. Keep G-3's two sentences (true; I checked the
  arithmetic: elementwise, so padding stays in padding) and drop the bucket and its two tests; the rule's third
  option then reads "states 'zero padding in' as its precondition in its docstring".
- **m5. One junk module.** The registry's `junk_like`, `dirty`, `edge` duplicate `tests/_hostile.py`'s; import them
  (with an explicit generator). The twelve tensor-method rows are built by `eval`; a dict of argument lambdas with
  `getattr` reads as well and needs no `noqa`.
- **m6. The build's mutant "a helper whose `junk` defaults to `False`, against a row of the helper that asserts its
  junk landed" presupposes a test the note does not list.** List it (one test, a row per helper: its output's padding
  holds junk), or drop the mutant. I would list it: it is what makes B a guard and not a convention, and it is four
  assertions.
- **m7. Checklist item 3 (prose §2.3) now speaks only of the registry**, but the checklist is for every new uniform op
  (linear algebra, geometry), which the registry does not enumerate. Keep "clean == dirty, finite garbage where the
  op masks by a product" for those, and add the registry for a sampling name or a frontend entry point.
- **m8. `TestKpAtTTSlack`'s `junk='finite'`** at its one `UniformCase` (in `setUp`) also keeps the class's
  non-control tests on finite junk: the status quo, so acceptable; nicer is a case of their own for the two
  controls.
- **m9. Two weak spots of the registry's own checks.** `test_the_junk_landed`'s clean assertion
  (`env(None, None).landed == []`) is true by construction: assert the clean inputs' padding is zero. `_trial`'s junk
  (the trial tangent's frame and variations) is not in `landed`. And the engine's and oracle's rows have no `pad`, so
  "every output's padding exactly zero" holds there only as equality with the clean run: the note's and the
  docstring's sentence should say "where the row names its padding".
- **m10 (optional).** The one downstream path reading padded data that no row runs is the exact local model
  (`hessian='exact'`, `LocalModel.hessian`). Its dedicated tests corrupt every padded input (the page's "derived
  containers" precision), so a row is not needed; one would cost a line.

## 3. Part D, item by item

- **G-1 with m2: right, and on the right side.** A mask mismatch is structural by the house philosophy: the masks are
  the uniform layer's ranks, host numpy, valid under `jit`; the ragged guard already treats different core shapes as
  structural "whatever the values", and the sibling `_check_same_tangent_space` refuses different masks always. The
  fix raises in safe, unsafe and traced mode (measured). Its unconditional masking costs nothing measurable (a
  `gn_hessian` at its own frame under `unsafe()`: 5.8 ms against 6.0 ms today, noise). For P19: the released guard
  (2026.2.0 to 2026.5.0) both refuses a valid tangent whose frame differs only in its padding (safe mode) and
  **accepts a tangent of another tangent space under `unsafe()` and under `jit`** (a silent wrong answer, already
  reported in decisions 176 and 179); the "Fixed" line names both. The regression test: m2.
- **F1 to F4 (stores by container):** every reader refuses, in the table's words, with the fix run bitwise (the
  designer's record, which I read against the code); a jax array and a traced store read as one array (my
  `r2_partD.py` (5): `frame_stack_shape` under `jit` with the four stores traced runs). `TypeError`, by the rule.
- **F5, F5b, F5c:** reproduced on `lib/` (`members_today.py`: identical to the designer's record). The list member
  that runs today only in the six rescalings is refused: agreed with decision 179.
- **F6:** S2.
- **S4's rows (C3, C4c, C8), E7, E8/E9:** the words are true of the functions; C4c's "finite" matches G-3's
  data-metric sentence (zero `r` padding times a finite weight).
- **`corewise_equal` docstrings:** no behaviour change, the sentences true (round 1 measured the `nan` case).
- **The known rows:** four, each with reason, fix and owner, checked by a test.

## 4. The size of the whole

About 80 library lines in six files (`proto_lib.py`: 63 added, 14 removed; plus E7 to E9 and the docstrings); one new
test file of about 400 lines, `tests/_hostile.py` of about 70, about 40 lines across the four helpers; part D's
rows in existing files. Two parts: D first (library, its tests), then A+B+C (tests and the page). **The design is
proportionate to its goal.** Nothing wraps the library, nothing classifies modules, no gate runs twice. The one
piece larger than its job is the `PRECONDITION` bucket (m4). Keeping `TestTheTwinsWithJunk` (S1) makes the design
smaller, not larger.

**What the build reviews should check first.** Part D: `r2_partD.py` and `members_today.py` on the built tree; the
G-1 test of m2 in all three modes; F6's row through the oracle's sums-only query. Part A+B+C: the registry against
the mutants with every edit asserted (m1), the finite-core control giving 0, the junk writer writing nothing; the
helpers' landing test (m6); `test_dispatch.py`'s 21 helper tests by `-k` (my list: `scratchpad/k7_reviewer2/
dispatch_k.txt`, copied into the carryover); a run of one helper-built file twice in different orders giving the same
junk (S3).

**Do the note and the prose stand on their own for fresh builders?** Yes, once S1 to S3 are written in: the library
code is scripted (`proto_lib.py`), every text is in the prose, and the two test modules exist as drafts.
