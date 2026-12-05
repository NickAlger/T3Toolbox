# K1 part 4: handover (the eighth implementer; steps 1 to 4 by the seventh)

2026-12-01, on `k1-wip` (`HEAD` `d11a78af`, part 3 at `914ee32d`); part 4 in the working tree, uncommitted. The
library, the translation, the two pages and the harness (steps 1 to 4) are the seventh implementer's
(`K_IMPLEMENTER_CARRYOVER.md`, "Part 4: the build"); the tests (step 5) and the evidence are mine. Scratch:
`scratchpad/implementer8/`.

## 0. Read and traced

Read: `K_BRIEF.md`, the carry-over's two part-4 sections, `K1_part4_BUILD_PLAN.md`, `prose_edits.md` §8.11, the
design note's §6, decisions 62, 63, 66, 68, 70, 71. Traced: `TuckerTensorTrain.probe` (`jets.check_sample`, then
`probing.t3_probe`, one `sampling_variables('probe', x, ww, ('z',))`), `probe_corewise_transpose` (`probing.
t3_probe_corewise_transpose`, the engine on the corewise point), `__add__` (`t3_operations`); then the batch
(`__init__`, `data_metric`, `check`, `take`), `_y_metric_y_terms` with `_check_data_space` and `_selected`, the
oracle's `query` (the engine gets both fields; the two sums from the terms, once), `pack_batch`'s three refusals, the
harness. Nothing in steps 1 to 4 questioned; one observation in §5.

**State: part 4 is complete and green** (step 5 done; the evidence below; nothing running).

## 1. What changed (step 5: the tests; steps 1 to 4 are in the carry-over and `prose_edits.md` §8)

Every site of `k1/part4_sites.py`'s table converted (the scan exits 0; one keep row added, below). Library code not
touched by me. Dev tools: `k1/battery.py` (matcher fixed, rows added), `k1/tally.py` (part 4's renames),
`k1/part4_sites.py` (one keep row), new `k1/part4_reasons.py`, `k1/part4_mutations.py`.

## 2. The tests, file by file: every test whose input or assertion changed, and why

Converted (the same data, the same assertion; the keyword or the field only): `backend/test_zero_reference`,
`backend/test_optimizers` (harness keywords; the three test subclasses built from the batch's two fields;
`_resolution` reads `block_weight`, the same `(d,) + F` table its expression always reshaped), `backend/test_curvature`
and `backend/test_uniform_curvature` (the helpers renamed `block_weight=` with their call sites, D5; `batch.weight`
read as `batch.block_weight`, the same table: the expressions keep their `reshape(-1, 1, 1)`, which the block row needs
to broadcast over `W` and the edge), `test_transposes_typed`, `test_sampling_typed` (per-entry weights:
`full_weight=`), `test_fitting` (`block_weight=` the blocks; `TestPerModeWeightRowCount`'s `(5,)` and `(2,)` tables
now refused as block weights of another row count: the same subject), `test_type_laws` (the law on the blocks
directly, `P*` blocks), `test_data_preparation` (the batch's `check` with the norms as its block weight).

Changed input or assertion, each with its reason:
- **`test_jets.TestCheckers`**: `check_weight` is deleted; its three tests are rewritten **in place** on the batch's
  `check` (a departure of place: §8.11 (b) put them in `test_oracle_data_space.TestCheckBatch`; kept beside the
  `check_data` table whose fixtures they use), renamed (`tally.py --part=4`): `test_the_batch_check_passes_each_good_
  weight_and_none` (re-ruled: a full weight at `z`'s shape and with `W` and `C` of 1; the block weight; `None`; the
  old "every axis 1" and "from its blocks" forms judged by the rule computed in the test: legal for apply and entries
  placed blocks, refused for probe), `..._raises_on_every_other_full_weight` (the same 19-row table, as full weights,
  messages "the full weight of ..."; 17 raise, 2 legal, as before), `..._cannot_see_a_transposed_square_full_weight`
  (the limit; the docstring now asserted on `check_data`, whose rule the batch applies). `test_an_object_larger_than_z
  ...` checks the full weight through the batch. `test_the_trap_of_a_forgotten_jet_shape` and `test_the_checkers_
  raise_on_an_unknown_kind_and_a_bad_jet_shape` lose their `check_weight` row (no case left: the batch's constructor's
  refusals of the kind and the order are `test_least_squares_oracle.TestTheBatchConstructor`'s).
  `test_no_weight_returns_the_factorials` asserts the old placed `k!` weight is `blocks_to_weight` of the two-weight
  function's block weight, and that the batch's `check` accepts that block weight. `test_no_backend_module_calls_a_
  checker`: `{'check_sample', 'check_data'}`. `TestFrontendReach`: the six re-exports, "Eighteen".
- **`test_data_metric.TestBatchMethod`** rewritten: the method is the kind's metric with both weights and the scale
  (bitwise against that call, and against `two_weight_loop`, three kinds, none/block/full/both, scale `None`/2); the
  by-rank refusal test lost its subject and is now the refusal of a block weight of another shape (renamed).
- **`test_least_squares_oracle`**: its two oracles take both weights (`oracle_sweeps/oracle.py`'s `weighted_two`); the
  fixture's blocks are the block weight (were placed); the engine rows pass both fields; `test_take` asserts the block
  weight passes through; `test_check` adds both weights good and each refused; the pytree round trip carries a full
  weight beside the block weight; the keyword-only test names both.
- **`test_oracle_data_space`** rewritten (note §6.2): every old size-1 pattern on `y`'s non-`C` axes, and on the full
  weight's jet axes and edge, written out (`written_out`, `np.broadcast_to`, the values identical); `TestFResolution`'s
  random patterns drawn once for the `d` modes (one pattern across the modes is the rule) and a fifth trial with both
  weights (the count 120 -> 150); `TestTake` adds a block weight (identity through `take`) and its packed forms are
  `pack_vectors`; `test_a_mode_leading_weight_is_drawn_after_its_mode_axis` is a packed full weight (edge `N`, an edge
  of 1 being refused); `TestPacking` on `pack_batch` against loops (`pack_data` deleted), plus its three refusals; the
  named laws run with no block weight and with one; new `TestCheckBatch.test_each_part_wrong_with_both_weights`,
  `TestTheOraclesOwnSums` (two tests; below).
- **`test_block_sums`**: the oracle half uses the engine half's written-out `y` and `engine_weight` (cause 2 and 3);
  `TestSharedData`'s "shared by the samples" case becomes the refusal of that `y` (for `y_block_sumsq` alone), its
  `|W|` count kept for a full weight with a `W` of 1 (`y` ones); `TestTheScale`'s per-sample weight written out.
- **`test_dispatch`**: the jitted checkers on the batch's `check` (a full weight per sample with `W` of 1, a block
  table, each refused at a wrong shape); the weight-shape-is-structure test gives the block weight's numbers as a full
  weight written out full on `W` (block weight `None`): a new program, the same numbers, as before.
- **`backend/test_optimizer_display`**: `_batch(block_weight=)`; the outlier test's per-sample weight written out on
  the jet axis and edge; the per-table test's probe weight's edge written out; new `test_a_validation_block_weight_of_
  another_shape_is_refused` (§8.11 (b)).
- **`test_optimizers_frontend`**: the translation's batches asserted as `block_weight == ...` and `full_weight is
  None`; the frontend-only fit through `prepare_probe_derivative_data`; new `TestTheTranslation.test_a_packed_old_
  probe_dataset_on_a_uniform_start_is_the_ragged_one` (the orchestrator's point 1: the packed old form runs and is the
  ragged old form bitwise, plain probe and probe derivatives). The 19 pins unchanged.
- **`backend/test_uniform_fitting.TestPackSampleAndData`**: `pack_data`'s rows on `pack_batch` (the padding asserted
  zero, the block weight passed through, apply's data kept).
- `test_jax_absent`: the subprocess calls the batch's `check` with both weights.

Tests that passed a form refused for good, and what became of each: `test_block_sums` (the `y` "shared by W" and
"edge 1" forms, cause 2: written out; "shared by the samples": a refusal test plus the full-weight count);
`test_oracle_data_space` (`TestFResolution`, `TestUnbiasedOverEverySubset`, `TestTake`: written out; the refusals in
`TestTheOraclesOwnSums.test_the_engine_s_rule_when_the_engine_is_not_asked` and `TestCheckBatch`); `test_jets`'
`check_weight` forms (judged by the rule, above). No tolerance changed; no case dropped without the line above.

## 3. The evidence

- **The suite, `-v`, `-n 2`** (started 06:31 CT, 34 min; `k1/part4_suite_v.log.gz`): `1908 passed, 5 skipped, 1
  xfailed, 1 warning, 90809 subtests passed`, nothing failed. **All 172 recorded nodes of `k1/part2_EXPECTED_RED.txt`
  pass** (by name: the set of red nodes in part 3's log is exactly those 172, and every one is PASSED in part 4's).
- **The tally** (`k1/tally.py --part=4`, part 4's renames in its table; `k1/tally_part3_vs_part4.txt`) against
  `k1/part3_fixed_suite_v.log.gz`: 1908 -> 1914 nodes; 190 differ: the 172 (red to green) and 18 more, each accounted
  for: new tests (6): `TestCheckBatch.test_each_part_wrong_with_both_weights`, `TestPacking.test_pack_batch_refuses_
  what_packing_would_hide`, `TestTheOraclesOwnSums` (2), `test_optimizer_display...test_a_validation_block_weight_of_
  another_shape_is_refused`, `TestTheTranslation.test_a_packed_old_probe_dataset_on_a_uniform_start_is_the_ragged_one`;
  subtest counts changed by the rewrites (9): `TestSharedData` 6 -> 9 (the refusal subtests), `TestBatchMethod`'s
  renamed test 2 -> 24, `test_the_batch_check_passes_each_good_weight_and_none` 76 -> 110 (renamed; its forms re-ruled),
  `test_the_checkers_raise_on_an_unknown_kind...` 3 -> 2 (the `check_weight` row), `test_every_public_function_has_a_
  doctest` 21 -> 20 (`check_weight` left `__all__`), `TestFrontendReach` 13 -> 19 (six re-exports),
  `TestTheBatch.test_check` 13 -> 16 (each weight refused), `TestPacking.test_pack_batch_packs...` 5 -> 4 (cases: two
  for probe, two kinds unpacked), `TestStackedDataAreSeparateFits` 15 -> 30 (with a block weight and without); and
  three from part 3's review fixes, committed in `914ee32d` after that log was taken (05:13 against 05:57):
  `TestTheThreeMetrics.test_the_refusals` 25 -> 31, `TestDualJet.test_the_pairing_and_the_round_trip` 4 -> 8,
  `TestDualJet.test_the_refusals` 11 -> 13 (R2-1's three cells). The five renamed nodes are read under their new names.
- **The doc steps** (`run_gate.sh doctest-modules doctest-quickstart doctest-pages`, log `scratchpad/implementer8/
  gate_docs`): module doctests 327 passed; quickstart 0 failures; **the pages one by one: 47 files, 0 with failures**
  (both pages red since part 2/3 green).
- **The scan** `k1/part4_sites.py .`: `sites left to change: 0` (exit 0). One keep row added: `('tests/test_dispatch.py',
  'case.weight')`, an engine test Case's own field (`test_sampling_uniform.UniformCase`), passed to the engine as its
  full weight: an engine row of part 2, the same reason as the rows kept for `test_sampling_stacks`.
- **The weights audit** (`k1/diff_audit.py 914ee32d --part 4 --reasons k1/full_weight_reasons_part4.tsv`,
  `k1/part4_audit.txt`): **PASS**; entries `W-BLOCK 78, B-PAIRED 11, BTW-OK 7, B-REASON 100, F-REASON 59, BTW-REASON
  14, W-FULL 20, W-GONE 14`. The reasons file (159 lines) is written by `k1/part4_reasons.py` from rules, each rule
  used, every site matched; apply and entries full weights are per-entry or per-sample arrays (never a block table),
  read by hand. The 14 `W-GONE` (an old `weight=` with no new keyword on the callee) are: `weight=None` dropped (6), the
  zero-weight law moved into its helper `assert_deletes` (3), `test_engine_and_oracle` passing `**engine_weight(...)`
  (1), `TestBatchMethod` rewritten (4). **What the audit cannot see, read by hand:** the library's `_old_fit`
  (`block_weight=` the broadcast row; derivative kinds through `prepare_{probe,apply}_derivative_data`) and
  `pack_batch` (packs `y` and the full weight only); `shared_over` / `at_element` leave the block weight alone; the
  attribute reads (`batch.block_weight` in `test_curvature` x3, `test_uniform_curvature`, `test_optimizers`
  `_resolution`, the same `(d,) + F` table as before since the placed form `(d,)+F+(1,)+(1,)` reshaped to it);
  `tests/_derivative_data.py` and `oracle_sweeps` build no batch with a weight; `test_optimizers`' three test
  subclasses get both fields.
- **The line audit (no tolerance changed):** every removed line of `tests/` holding a tolerance is re-added with the
  same text (indentation moves of the zero-weight and stacked laws); the only new tolerances are the new tests'.
- **The kept-text check** (`k1/kept_text_check.py 914ee32d`, `k1/part4_kept_text.txt`): every changed statement is one
  §8 names; `_take_W` and `check_sample` change only in the words "the full weight" / the deleted `check_weight`.
- **`k1/part4_check_math.py` on the library's helper** (through the seventh implementer's `libshim`,
  `k1/part4_check_math_on_the_library.txt`): checks 1 and 2 PASS (16), check 3 stops at the deleted one-weight helper,
  as it must.
- **The battery** (`k1/battery.py`; records `scratchpad/implementer8/bat/{old,new,p3}.{npz,json}`): **the matcher
  fixed first** (decision 63): `rounding_reason(key)`, a table of tags with their reasons (`/both/`, `/both float32`
  at float32's precision, as `compare_part2` did, and `/written_out/`, unused by my rows) plus the uniform own sums
  (`/uniform/` and a key ending in `/y_block_sumsq` or `/f_resolution`); the comparison prints the keys per class and
  family. Rows added (the script is the same on every tree, by form): the batch's data metric (full and drawn), `take`
  and `pack_batch` of a full weight, `harness_rows` (backend `newton_cg` of the harness's derivative fits, three kinds,
  no weight and a block weight; a uniform derivative fit; the objective of a stacked fit shared over `C = (2,)`;
  batches with a full weight per sample and with both weights; the results recorded dense, the cores being
  gauge-dependent), the old call form for `apply_derivatives` and `entries_derivatives` with weights, and a packed
  old-form probe dataset on a uniform `x0` (an EXPECTED CHANGE: `old` raises, `new` runs and is checked bitwise against
  its ragged twin). `old` regenerated on a `git archive` of `282b46a9`. **`--compare old new --expect new`: PASS**
  (`k1/battery_old_vs_part4.txt`): 9,588 keys, notes equal; **bitwise 7,968** (batch 39, display 14, engine 2,106,
  engine_dtype 39, harness 70, jit 7, opt 58, oracle 4,824), and 811 more bitwise although in a rounding class (engine
  163, engine_dtype 4, harness 6, oracle 638); **to rounding 1,620**: both weights 1,592 (engine 539, harness 12, oracle
  1,041; rtol 1e-13), both weights in float32 9 (engine_dtype, 1e-6; relative 1.3e-8 to 1.3e-7), the oracle's own sums
  on the uniform layer 19. **Every single-weight row is bitwise**; no row needed the written-out class (the
  orchestrator's point 3 concerns tests, whose arrays are written out on one tree only; my battery's rows give both
  trees the same arrays). The expected change: `opt/old_form_probe_packed_uniform` raises `ValueError` on `282b46a9`
  and on part 4 equals `opt/old_form_probe_ragged_uniform` bitwise. **The engine rows against part 3's tree**
  (`part2` form on a `git archive` of `914ee32d`, `--expect part2`, `k1/battery_part3_vs_part4_engine.txt`): 2,860 keys,
  **2,860 bitwise, 0 rounding**, notes equal. (A first comparison failed on the harness rows' raw cores of the both-weight
  runs: the same objective path to 1e-15, the cores in another gauge, relative 0.8 to 2; recorded dense since.)
- **The mutations** (`k1/part4_mutations.py`, `k1/part4_mutations.txt`), each against one test file: **18 of 18
  CAUGHT**: Q1 the sums without the broadcast to `z`'s shape; Q2 `take` not gathering the full weight; Q3, Q4 the
  selection removed for `y`, for the full weight; Q5, Q6 `pack_batch` not comparing the mode sizes, not checking the
  modes' size-1 pattern (the test asserts the message names `np.broadcast_to`); Q7, Q8, Q9 (and Q9b, on the display's
  validation test) the helper's check of each of the three objects removed; Q10 the order check-pack-mask (pack
  before the check); Q11 the block weight dropped from the oracle's engine call; Q12 `take` gathering the block weight;
  Q13 `shared_over` giving the block weight `C` axes; Q14, Q15 a block weight passed as a full weight by the
  translation (plain probe, a derivative kind); Q16, Q17 the batch's `check` skipping each weight.
- **After review r1** (`K1_part4_RESPONSE_r1.md`): two pins added from `282b46a9` (order 2, no weight:
  `k1/part4_pin_order2.py`), a stacked harness fit with a full weight (`test_curvature`), mutants Q18 to Q20 caught;
  the touched files rerun green.
- **`TestTheTranslation`'s 19 pins**: the pin table and `_check` (rtol 1e-8) are untouched by the diff (its hunks are
  `test_each_old_form_is_the_new_form`'s four assertions and the new test); the pinned tests pass in the suite (19
  subtests), the structural test reading `batch.block_weight`.
- **The 14 examples**, run on part 4 and on a `git archive` of `282b46a9` (`scratchpad/implementer8/run_examples.sh`,
  `python -B`, a fresh cwd each; logs `k1/part4_examples_logs.tar.gz`): **all 14 exit 0 on both trees, and every
  printed line is the same on both but the wall times** (`total fit time`, the display's per-row seconds): the loss per
  iteration, the iteration counts, the stop reasons, the errors, every printed number. The four examples red on parts
  2 and 3 (`fit_hilbert_uniform_probe_derivatives_newton_cg`, `fit_per_mode_weight_probes`, `fit_probe_display`,
  `fit_shared_factors_jetted_probes`) included: their weighted and derivative optimizer paths print what they printed
  before K1.
- **Sphinx `-W`** (`run_gate.sh sphinx`, 12.8 min): PASS, 0 warning lines (the build deleted after reading).
- **The slow tier, serially** (`run_gate.sh slow`: `T3TOOLBOX_SLOW_TESTS=1 pytest tests/test_oracle_sweep.py
  tests/backend/test_uniform_curvature.py`, 25.9 min; `k1/part4_slow.log.gz`): **PASS, 52 passed, 13,076 subtests**
  (2 warnings), the first tree since part 1 on which the weighted and derivative fits run.
- One case was added to `TestTheOraclesOwnSums.test_the_engine_s_rule_when_the_engine_is_not_asked` (a padded `y` on a
  ragged frame, ruling 70) after the suite had collected that file; the file was rerun whole on the final tree (15
  passed, 349 subtests), and the mutations ran on the final tree.

## 4. Departures and decisions

The seventh implementer's (recorded in the carry-over, "Part 4: the build"): two lines re-split for width beyond §8
(`_take_data_space`'s `value` comment and its docstring; `pack_batch`'s third refusal); the build plan's findings 1 and
2 (the helper checks the block weight; the rule core `jets._check_against_z`), ruled by decision 62; finding 4's helper
renames (D5). Mine:
1. **Released behaviour restored (the orchestrator's point 1; corrected after review r1, finding 1):** 2026.5.0 ran
   a packed old-form probe dataset on a uniform `x0`, with the ragged dataset's numbers (the reviewer checked
   `git archive v2026.5.0`, plain probe and probe derivatives). This branch refused it from P16 on (`282b46a9`
   included: `prepare_batch` checked the packed array against each mode's real size). Part 4's translation unpacks a
   single-array probe dataset first (P4-5), so it runs again, the ragged dataset's run bitwise: the released behaviour
   restored, not a change of the old call form (no release-notes line is due). Pinned by `TestTheTranslation.test_a_
   packed_old_probe_dataset_on_a_uniform_start_is_the_ragged_one` (a pin of released behaviour) and by the battery's
   expected-change row (`282b46a9` refuses; part 4 equals the ragged twin).
2. **`check_weight`'s rows stay in `test_jets.TestCheckers`** (on the batch's `check`), not moved to
   `test_oracle_data_space.TestCheckBatch` as §8.11 (b) says: they use that class's fixtures beside the `check_data`
   table they mirror; the new both-weights refusals are in `TestCheckBatch`. Three renames, in `tally.py`'s part-4 table.
3. **`TestFResolution` draws its stacks' size-1 pattern once for the `d` modes** (the rule refuses probe modes whose
   patterns differ) and gains a fifth trial with both weights (its count assertion 120 -> 150).
4. **The `inf`/`nan` test as the orchestrator's point 2 words it**: `y_block_sumsq` alone through `query` with `inf`
   and `nan` in both paddings; `f_resolution` with them in `y`'s padding only (finite junk in the full weight's) and
   `f` from a held `r`. No finite `f` or `f_resolution` is asserted with junk in a full weight's padding. No pasted
   docstring promises more (the helper's says nothing of the padding's values beyond "nothing of their padding is
   read").
5. **The named laws gain a block weight** (zero sample deletes, stacked separate, unbiased): each runs with no block
   weight (the old case, unchanged) and with a table (note §6.3: the laws with two weights).
6. **`k1/part4_sites.py`: one keep row** (`test_dispatch.py`, `case.weight`), §3 above. The reviewer's check of
   keep rows kept by a callee's bare name: my conversion adds none (the harness's `old_vocabulary` calls are the four
   known).
7. **The battery**: the harness rows record the result dense (the cores are gauge-dependent); `/both float32` joins
   the rounding classes at float32's precision, as part 2's `compare_part2` did.

## 5. The `typ.Any`s left in the signatures part 4 touched, and anything for the orchestrator

`typ.Any`, each with its reason (all from steps 1 to 4, as §8.11 (c) lists them): `LeastSquaresBatch`'s `sample`,
`y`, `full_weight` (fields and `__init__`: a per-mode object in two forms, ragged or one array; the sample an index
for entries); `data_metric`'s `r` and its return (a per-mode object in two forms); `jets._check_of_type_of_z`'s
`sample`, `value`; `jets._check_against_z`'s `value`; `fitting._check_data_space`'s `value`; `_take_data_space`'s
`value` (unchanged). `_y_metric_y_terms` has none. Not a `typ.Any` but an unannotated parameter:
`fitting._selected(xnp)` (the backend module, as `get_backend` returns it; the house has no type for it).

For the orchestrator: (a) point 1 above restores released behaviour (no release-notes line); (b) the
engine still masks the full weight's padding by a product, so `inf`/`nan` in a packed full weight's padding reach `f`
(a later slice's, as you said); (c) nothing else: every step of the gate is green on this tree.
