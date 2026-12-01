NOT YET: round 1's findings are fixed and every run passes, but three mutants survive the part's own tests (finding R2-1, should fix: three test cells)

# K1 part 3, build review, round 2

Reviewer 8 (Claude), 2026-12-01. It finishes round 1 (`K1_part3_REVIEW_r1.md`, the seventh reviewer's, incomplete:
its §1 to §5 stand, rechecked where said). The working tree on `k1-wip` (part 3 uncommitted, against `HEAD`
`6da2808b`, whose library and tests are `a6167bdb`'s). Every number below is from a run of mine unless it says
otherwise.

## 1. Oriented, and two of round 1's tools rerun myself

Read: `K_BRIEF.md`, `BRIEF.md`, `CLAUDE.md`, the plan (§1, §2, §7 K1, §8), `prose_edits.md` §2.9, round 1's review
and its plan (`k1/REVIEWER7_PLAN.md`), the handover, the carryover, rulings 42 to 56. Traced `TuckerTensorTrain.probe`
and `probe_corewise_transpose` -> `probing.t3_probe` -> `sampling_variables` (its `_data_space_arrays`, `_check_y`,
`_check_full_weight`, `_check_block_weight`); then `jets.py`'s new code whole (`_metric`, the four readers, the pairs,
`_turned_back`, `_prepare_derivative_data`, the ten public functions).

After reading each tool:
- `part3_pins.py --api new --old-jets <a6167bdb's jets.py>`: **3,337 checks, 0 failed** (P3-1's 300 pairings
  bitwise, type and dtype included).
- `part3_refusals.py`: **1,385 checks, 0 failed** (144 refusal rows, 22 `check_data` rows, 192 dtype pairings, the
  jax rows).
- Round 1's uncovered corners, by a script of mine (`scratchpad/reviewer8/gaps.py`): the converters at `(1,)`, `(3,)`,
  `(1, 3)`, at `d = 1` with `W = ()` and at `d = 2`, against `flip(M * jet)` and the round trip; the packed probe
  metric with a full weight whose `K` is 1, and its padding zero. **20 checks, 0 failed.**

## 2. The runs (round 1's §6, item 1)

The detached run round 1 started (`scratchpad/reviewer7/runs/all.sh`): the suite, then the gate's steps.

**Its validity.** Started 03:56:26 CT; the last edit of the tree before it was `tests/test_data_metric.py` at
03:53:28 (`stat` of every file under `t3toolbox/backend` and `tests`); nothing was edited during the run. It is the
tree before round 1's fixes.

**The suite** (`pytest tests/ -v -n 2`): **645 failed, 1,798 passed, 5 skipped, 1 xfailed, 89,641 subtests passed**
(25:04). Part 2's log: 645 failed, 1,795 passed, 89,625 subtests passed. Kept as `k1/part3_suite_v.log.gz`.

**The red** (`reviewer_tools/part3_red.py k1/part2_suite_v.log.gz <log> --red k1/part2_EXPECTED_RED.txt --touched
<the six test files part 3 edits>`):
- part 2's log against its recorded list: the same 172 nodes;
- part 3: **the same 172 red nodes**, no NEW RED, no GREEN NOW, none GONE, **no node whose failing subtest labels
  differ**, no failure section new, **no cause moved** (152 "same red", 20 "same red (touched file)": 19 in
  `test_dispatch.py`, 1 in `test_jax_absent.py`, as part 2 recorded them).

`k1/part3_EXPECTED_RED.txt`: part 2's list line for line (729 lines), under a header saying so and how it was shown.

**The tally** (`k1/tally.py`, part 2's log against part 3's; `k1/tally_part2_vs_part3.txt`): 1,900 -> 1,903 nodes,
FAILED 198 and SUBFAILED 1,327 in both. 34 nodes differ, each accounted for:
- **13 gone**: 12 of the old `TestDualJet` (the pair's tests, rewritten onto the four converters) and
  `TestCheckers::test_check_data_passes_size_1_axes_and_a_mode_leading_array` (renamed, below).
- **16 new**: `TestTheThreeMetrics` (5); `TestDualJet`'s new five (`test_no_weight_is_the_turn_alone`,
  `test_the_dtype_is_the_metric_s_and_a_zero_dimensional_input_gives_an_array`,
  `test_the_inverse_divides_by_a_zero_weight_and_raises_nothing`, `test_the_pairing_and_the_round_trip`,
  `test_the_refusals`); `TestTheDerivativeBlockWeight` (5); the renamed
  `test_check_data_passes_size_1_C_axes_and_refuses_every_other_size_1_axis`.
- **5 with other subtest counts**, each an edit of part 3: `test_jit_jets_and_data_preparation` 274 -> 326 and
  `test_one_dispatch_over_all_the_inputs_of_a_call` 13 -> 22 (the new rows); `test_finite_junk_in_the_padding_of_y_and_
  the_full_weight` 4 -> 6 (the packed `y` alone, ruling 50); `test_every_public_function_has_a_doctest` 13 -> 21 (ten
  functions added, two removed); `TestDualJet::test_the_dual_jet_is_the_weights_then_the_turn` 44 -> 16 (rewritten).

1,900 - 13 + 16 = 1,903.

**Outside the suite** (`run_gate.sh` steps, `scratchpad/reviewer7/runs/gate/`), against `k1/part2_outside_suite.txt`:
- `doctest-modules`: **PASS, 329 passed** (part 2: 321; +8, the ten new functions' docstrings less the pair's two).
  So every doctest of part 3's docstrings, the five refusal examples' messages included, matches a real run.
- `doctest-quickstart`: PASS.
- `doctest-pages`: FAIL, 47 files, **1 with failures (`docs/fitting_and_optimization.md`), 35 failed examples: the
  same** as part 2's record. **But that step stopped at the first failing page** (ruling 57). The record taken page
  by page on part 3's tree (`k1/part3_pages_by_page.txt`) adds `docs/numerical_contracts.md`, 9 failed examples
  from `:98`. The cause is part 2's item 2 (the `k!` table placed with an edge of 1, refused by the engine), red since
  part 2 and unrecorded there; part 3 changes neither the function nor the engine. The same five refusals at lines 87, 429, 435, 569, 672 (the engine's `_check_full_weight`, shapes `(1, 1)`,
  `(4, 1, 1)`, `(1, 1)`, `(2, 1, 1)`, `(2, 1, 1)`: a per-mode weight translated, the `k!` tables), and 30 NameErrors at
  the same lines, naming the same twelve variables.
- `examples`: FAIL, **14 examples, the same 4 failed**, each at the line part 2 recorded and with its cause:
  `fit_hilbert_uniform_probe_derivatives_newton_cg.py:166` (`(3, 1, 1)`), `fit_per_mode_weight_probes.py:91`
  (`(1, 1)`), `fit_probe_display.py:89` (`(3, 1, 1)`), `fit_shared_factors_jetted_probes.py:199` (`(3, 1, 1)`).
- Sphinx with `-W`: **PASS, no warning** (the four lines of the log that match "error" are page names,
  `relative_errors`; the one matching "warning" is myst's configuration line). Its output deleted.

## 3. My fresh look (round 1's §6, item 4)

Read as a maintainer, with finding 1's class in mind: **a function that returns its input, or a view of it, where its
text promises a new array**. A script of mine (`scratchpad/reviewer8/alias_scan.py`) calls every public function of
part 3 (and the kept `derivatives_to_taylor`) at `order = ()` and `(2,)`, on float64 and int64 input, every
combination of weights and validation; ragged and packed; 0-d input, `d = 1`, `W = ()`; and the derivative functions
on jax int32. For each returned array: is it an input (`is`), does it share memory with one (`np.shares_memory`), is it
writable, its dtype. Then I read each hit against its text, and ran part 2's functions the same way
(`scratchpad/reviewer8/old_alias.py`) to tell an inherited behaviour from a new one.

**What is returned as the caller's own array, or a view of it** (numpy; jax arrays are immutable, so only the dtype
matters there):

| function, case | returned | the text | verdict |
|---|---|---|---|
| `derivative_block_weight_to_taylor`, `order = ()` (probe and apply tables) | the input itself; an int64 table stays int64 (jax: int32 stays int32) | "the result is in the table's floating precision (the default float for an integer table)" | **finding 1**, confirmed, and on jax too |
| `prepare_{probe,apply}_derivative_data`, `order = ()`, a block weight given | the block weight itself, its integer dtype kept | "The block weight returned is a new array, in the block weight's floating precision" | **finding 1** |
| `prepare_*`, `order = ()`: `y_taylor`, `validation_taylor` | `y`'s and `validation`'s own arrays (a new tuple of them for probe), an integer dtype kept; at `(2,)` new float arrays | "there is nothing to convert"; nothing promises a new array or a float for the data | not a finding (A below) |
| `probe/apply/entries_data_metric`, no weight, no scale, float `r` | `r` itself (each array) | "gamma * b**2 * f**2 * r"; nothing promises a new array | not a finding (B) |
| the four converters, no weight | a view of the jet (flipped; at `()` the same memory) | "With no weights it reads as the turn alone"; nothing promises a new array | not a finding (B) |

Everything else returns new arrays: every call with a weight or a scale, every integer input to a metric or a
converter (cast to the default float, ruling 53), the `k!` table with no block weight (P3-4: fresh, writable, also at
`()`), every 0-d case (an `ndarray`, never a numpy scalar), `d = 1` and `W = ()`.

- **A (an observation, for the fix of finding 1).** At `order = ()` the data come back as the caller's arrays and an
  integer `y` stays integer, where at `(2,)` it becomes float. It is inherited: part 2's `prepare_derivative_data` and
  the kept `derivatives_to_taylor` do the same (`old_alias.py`), and no text of part 3 promises otherwise. I do not ask
  for a change: "nothing to convert" is the honest reading, and copying the data would cost memory the plan's rules
  avoid. But the fix of finding 1 should touch the block weight only, as round 1 says, so that the data and the
  table do not end up with two different rules by accident; and it should not reach `_taylor_weight` (the old
  `derivative_weight_to_taylor_weight` keeps it until part 5).
- **B (an observation).** A metric with no weight and no scale returns `r`, and a converter with no weight a view of
  the jet. Both are part 2's behaviour exactly (part 2's `data_metric` returns `r` itself; its `jet_to_dual_jet` and
  `dual_jet_to_jet` share memory with their input: `old_alias.py`), the frontend's docstrings say "which is ``r``
  itself with no weight and no scale", and the engine never writes into either. numpy's own `asarray` and `flip`
  behave so. Not a finding.

**Where a text and the code can differ at an edge** (`d = 1`, `order = ()`, `W = ()`, integer input, 0-d): beyond
finding 1, I found nothing. Checked by the scan and by reading:
- the promise "on jax if any array given is" holds at `()` too (`_scale_slots` and `_taylor_weight` both go through the
  `xnp` read over all the inputs);
- an integer jet with no weight gives the default float in both converters, and an integer `r` in every metric;
- at `order = ()` the probe table with no block weight is `(d,)` ones, the apply one a 0-d one, both new;
- `derivative_block_weight_to_taylor((), None)` is the `TypeError` of ruling 53; a Python float or a 0-d table at `()`
  comes back a new 0-d float array.

**The entries kind's messages (finding 2), confirmed by a run:** `entries_data_metric(np.ones(3), None, np.ones(2),
None)` says "it has their rank, the jet axes exact, and each axis between them 1 or their size"; a wrong block weight
says "at the jet shape ()". Minor, as round 1 rated it.

**Lines over 120 (finding 3):** of part 3's lines, `jets.py:1784` (121) is the one in `jets.py` (the others over 120
in `jets.py` are older text: 315, 337, 1140, 1143, 1325, 1555, 1616, 1640, 1702); 11 added lines of
`test_dispatch.py` are over 120, most of them in its case table (whose layout the handover explains), four outside
it, as round 1 says.

No new finding from my fresh look. The code's structure is as round 1 read it: every check in the four readers,
nothing checked twice.

## 4. Round 1's findings: the fixes

The implementer's account: `K1_part3_RESPONSE_r1.md`; the diff: `k1/prose_edits.md` §2.10. My check is by diff
against part 3's `jets.py` before the fixes (`scratchpad/implementer6/jets_before_fix.py`, the copy my pins, refusals
and fresh look ran on before the fixes; `cmp` with my scratch tree's copy: identical).

**`jets.py` changed in exactly these places, and nowhere else** (`diff`, 75 lines):
- the new private `_taylor_block_weight`;
- `_read_block_weight`'s and `_read_full_weight`'s messages (finding 2);
- the two call sites (`_prepare_derivative_data`'s block-weight branch, `derivative_block_weight_to_taylor`'s
  return);
- the over-wide message line re-split (finding 3);
- one sentence in each of nine docstrings, and `derivative_block_weight_to_taylor`'s "a new array, also with no jets".

Since round 1's unit-by-unit text check passed on the tree before the fixes, this diff is the whole of what moved.

- **Finding 1, fixed.** `_taylor_block_weight` takes the table's floating dtype, or the default float for an integer
  table. It copies by `xnp.array(..., dtype=...)` on numpy and on jax, then applies the factorials by `_taylor_weight`
  when there are jets. `_taylor_weight`, used by the old `derivative_weight_to_taylor_weight`, is untouched, and so is
  the conversion of `y`. My alias scan rerun on the fixed tree: no output of `derivative_block_weight_to_taylor`, and no
  block weight of `prepare_*`, is an input or shares memory with one, at `()` or `(2,)`, int64 or float. A jax int32
  table gives float32 at `()` (it gave int32). The test
  (`test_the_block_weight_returned_is_a_new_floating_array_also_with_no_jets`, 24 subtests: `()` and `(2,)`; int64,
  float32, float64; the converter and both `prepare_*`) asserts no shared memory, the dtype, the values, and that
  writing into the result leaves the table. It would have failed on the old code at `()` in every row.
- **The class (the orchestrator's ruling): the sentence is true in all nine, and names exactly the aliases the code
  has on numpy.** The scan's remaining hits are exactly:
  - the three metrics with no weight and no scale on a floating `r` (`r` itself; for a tuple, each mode's array);
  - the four converters with no weight on a floating jet (a view: flipped, or at `()` a same-memory view);
  - `prepare_*`'s data and validation data at `()`, whatever their dtype (the arrays themselves; the sentence there
    says "no jets" and not "floating", correctly, since the data are not cast at `()`).

  An integer input to a metric or a converter is cast, so new, and the sentence's "a floating ``r``" or "a floating
  jet" says so. Three tests pin the aliases and the new arrays with a weight or a scale.
- **Two remarks on jax, minor and not blocking** (the sentence is a warning to copy, so an over-claim costs a user at
  most one copy):
  - the converters on a jax jet return a new array (jax's flip makes one), not "the input itself or a view of it";
  - `prepare_*` at `()` with a numpy `y` and a jax block weight or validation array give `y` back as a new jax array
    (the dispatch moves it), not as the input.

  Both are measured (`scratchpad/reviewer8/jax_alias.py`). On jax nothing can be written into, so the sentence's
  advice is moot there. If the texts are touched again: "on numpy, the result is the input itself or a view of it". I
  do not ask for a round for it.
- **Finding 2, fixed.**
  - The entries kind's block-weight message drops "at the jet shape ()".
  - Its full-weight message is "it has their rank, and each axis 1 or their size".
  - The apply message keeps "the jet axes exact"; the probe ones are unchanged in substance.
- **Finding 3, fixed.**
  - In `jets.py`, every line over 120 is now older text; the one at `:2336` is `HEAD`'s `:1571`.
  - In the tests, the 7 added lines over 120 are all rows of `test_dispatch.py`'s case table, the layout the handover
    explains. The four outside it are wrapped.
- **Finding 4, fixed.** `tests/test_jets.py`'s module docstring now names the converters and
  `TestTheDerivativeBlockWeight`; `test_data_metric.py:244` is kept as history.
- **Finding 5, fixed, and the audit's remaining FAIL is the audit's limit.** With `--reasons
  k1/full_weight_reasons_part3.tsv`: `B-REASON 2`, `BTW-UNPAIRED 4`, `FAIL (4)` (my rerun). Each of the four removes a
  `blocks_to_weight(.., table, ..)` and passes the same table as the third positional argument of the new function:
  - the module docstring's `prepare_probe_derivative_data((3,), y_derivatives, blocks)`;
  - the converter's example `probe_jet_to_dual_jet((2,), r, block, None)`;
  - `test_type_laws.py`'s two lambdas `probe_jet_to_dual_jet(order, r, w, None)` and `apply_jet_to_dual_jet(order, r,
    w, None)`.

  The audit pairs a removed `blocks_to_weight` only with a `block_weight=` keyword. The new functions' block weight is
  their third, required, positional argument by the signed-off signatures, so a keyword is not what the sites should
  say. **Accept the four by name; no site should change.**

## 5. The mutations

### 5.1 The runs on the fixed tree

- **The suite, rerun whole** (my choice: the fixes touch `jets.py`, which the engine, the oracle and the frontend
  import, and four test files; a whole run costs 25 minutes and leaves no call-graph argument to make).
  - Started at 04:48:13, after the last edit (`tests/test_data_metric.py`, 04:45:08).
  - **645 failed, 1,803 passed, 89,684 subtests passed.** Kept as `k1/part3_fixed_suite_v.log.gz`.
  - Against part 2 (`part3_red.py`): the same 172 red nodes, the same failing subtests, no new failure section, no
    cause moved.
  - Against the run before the fixes (`k1/tally_part3_vs_part3fixed.txt`): 5 nodes differ, all new and green, the
    fixes' tests (8 + 3 + 8 + 24 subtests + 1 plain = the +43 subtests and +5 nodes).
  - `k1/part3_EXPECTED_RED.txt` stands as written.
- **`jets.py`'s module doctests:** 22 passed (the nine changed docstrings among them).
- **My tools again** (`--api new`): pins 3,337 / 0 (P3-1 included); refusals 1,385 / 0; the corner script 20 / 0;
  `metric_dtype_matrix.py` 408 / 0; `part3_math.py` 0 failed.
- **The battery** (`battery.py`, form `part2`, against reviewer 7's record of `367f3e3e`): **8,435 keys bitwise,
  2,805 notes equal, PASS.**

### 5.2 The mutations

`part3_review_mutants.py`: P1 to P26 (reviewer 7's, filled from the build), P27 to P31 (mine, from my fresh look),
P32 to P35 (mine, aimed at the fix of finding 1). P18 is refitted to the fixed text. Each text occurs exactly once,
asserted by the driver. Columns: my pins, my refusals, and the part's tests `test_jets.py`, `test_data_metric.py`,
`test_type_laws.py` with `-x`. None of these files holds a red node, so `-x` is sound.

**Caught by the part's own tests: 31 of 35.** Each of those 31 is also caught by my pins or refusals, except P27, P30
and P32 to P35, which only the part's tests catch. That is as it should be: they are the `None` refusal and the dtype
and copy properties, which my tools do not ask about.

Four survive those three test files:
- **P7a** (`probe_data_metric`'s dispatch reads only `r`) and **P7b** (`prepare_*`'s reads only `y`). Caught by my
  refusals' jax rows (6 and 7 failed). The part's jax rows live in `test_dispatch.py`; see the run below.
- **P21** (the full weight's rank unchecked): **caught by nothing**, neither the tests nor my pins nor my refusals.
  - It is not equivalent: shown in-process, `probe_data_metric((2,), r, None, full, None)` with `r` of
    `F + W + (N_i,)`, `N_i = 3 = F`, and a full weight of shape `F` is accepted by the mutant. Its per-slot numbers
    are then read along the edge (`[1, 4, 9]` on the edge of slot 0).
  - The rank check is the only thing that refuses a full weight whose shape is a leading prefix of `r`'s.
  - Every refusal cell of the tests and of my table also differs in a size, so the size check catches them first.
- **P25** (the minibatch scale's check removed): caught by my refusals only.
- **P31** (the inverse with only a full weight does not divide): caught by my pins (90 failed) and refusals (9). The
  part's tests never invert a dual jet made with a full weight and no block weight.

Part 2's mutants: **M8** (the metric's dtype from `r` alone) against `tests/test_data_metric.py` alone: caught (14
failed; my dtype matrix 72). **M18** and **M20** against `tests/test_engine_data_space.py` alone: both caught (ruling
50's two gaps are closed). The implementer's own, a sample: P1, P4, P5, P6 rerun: all caught. Its P2's text no longer
exists, since the fix changed that line.

**P7a and P7b against the other test files part 3 edits** (`test_dispatch.py`, `test_jax_absent.py`,
`test_engine_data_space.py`). Run with no `-x`, since 20 red nodes live there
(`scratchpad/reviewer8/surv.py`), and counted against those files' 25 failures in the fixed suite's log:
- P7a: 34 failed;
- P7b: 38 failed.

**Both caught** (the mixed-input rows of `test_dispatch.py`). I stopped that run before P21, P25 and P31: none of
those files checks a public metric's or converter's values against anything but itself on the other backend, so
they cannot catch a value change made on both. They remain finding R2-1.


## 6. Findings of round 2

- **R2-1. Should fix. Three properties the texts promise are pinned by no test of the part** (P21, P25, P31 above).
  Each is a silent wrong answer if the line goes:
  - **(a) The full weight's rank** (`_read_full_weight`). A full weight whose shape is a leading prefix of `r`'s
    (`F` against `F + W + (N_i,)`) is refused only by the rank comparison. Without it, the full weight is broadcast
    from the right and read along the wrong axes when sizes coincide (shown: per-slot numbers applied along the
    edge).
    - **To resolve:** a refusal cell in `TestTheThreeMetrics.test_the_refusals`, and one in `TestDualJet.test_the_refusals`
      (the converters share the reader), with every axis of the short weight equal to `r`'s leading ones.
  - **(b) The minibatch scale is one number** (`_read_scale`). A scale of shape `(W,)` or `(N,)` would broadcast into
    `r`.
    - **To resolve:** a refusal cell for each metric.
  - **(c) The inverse converters with a full weight and no block weight divide** (`_turned_back`'s early return). The
    round trip and the inverse are tested with a block weight, or with no weight.
    - **To resolve:** the round trip, probe and apply, with `block_weight=None` and a full weight given, against
      `dual[order - k] / full[k]**2` or simply back to the jet.

  To check: P21, P25 and P31 then caught by `tests/test_data_metric.py` / `tests/test_jets.py`, and those files rerun.
- **R2-2. Minor, not blocking. The "nothing to apply" sentence over-claims on jax** (§4 above: a converter on a jax
  jet returns a new array, and `prepare_*` at `()` moves a numpy `y` onto jax when another argument is jax). Harmless
  (the advice is to copy). Leave it, or add "on numpy" where the texts are next touched.
- **Accept by name** (for the orchestrator): the weights audit's `FAIL (4)` (§4, finding 5): the four
  `BTW-UNPAIRED` pass the block table positionally, as the signed-off signatures require. It is the audit's limit, and
  no site should change.

Everything else that round 1's §6 left is established above:
- the runs (§2), and on the fixed tree (§5.1);
- the red (the same 172 nodes, subtests and causes, before and after the fixes);
- the pages and examples (the same, with part 2's unrecorded page);
- Sphinx (clean, on the tree before the fixes: the nine sentences and two messages are plain text, and the one new
  cross-reference is in the private `_taylor_block_weight`'s docstring, which autoapi does not render, `docs/conf.py:59`);
- the mutations (§5.2);
- the fixes (§4).
