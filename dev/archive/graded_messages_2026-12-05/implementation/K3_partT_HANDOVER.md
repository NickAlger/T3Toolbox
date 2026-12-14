# K3 part T: handover (the conversion by the second part-T implementer; the evidence and this handover by the third)

2026-12-01/02, on `k3-wip` (`HEAD` `1ba39ffa`; the tests are those of `659ceee9`, unchanged in every commit since).
Part T is in the working tree, uncommitted: **29 files under `tests/` (159 lines added, 155 removed); nothing under `t3toolbox/`,
`docs/` or `examples/`.** The conversion is the second part-T implementer's
(`k3/partT_progress.md`, its file table); the evidence, the reading of the diff and this handover are mine. Scratch:
`scratchpad/k3_partT/`.

## 0. Read and traced

Read: `K_BRIEF.md`; `BRIEF.md` "Rules for both agents" and "What the implementer hands over"; `CLAUDE.md`
(architecture, code style, verification); `k3/partT_progress.md`; the carry-over from "K3 part T: where it stands";
the design note §0, §3.2 to §3.4, §5.2, §7.1; `K3_DESIGN_REVIEW_r2.md` §2 and §3; decisions 98 to 101. Traced, the path
the conversions call into: `TuckerTensorTrain.entries` -> `_as_index` (`t3toolbox/tucker_tensor_train.py:63`: a
non-array index is converted with `np.asarray`) -> `backend/entries.py` -> `sampling_variables`
(`backend/sampling_variables.py:1969-1973`: the entries kind's count check reads `np.shape(sample)`, which takes a
tuple of `d` arrays of one shape as it takes the `(d,)+W` array); `LeastSquaresBatch.check` (`backend/fitting.py:227`,
`jets.check_sample`, which refuses a sequence index), `_W` (`np.shape`, takes either form) and `take` (`_flat_gather`
on `.shape`: an array only); `dense_entries` and `index_to_one_hot` (both `asarray` the index); the harnesses
`tests/_fits.py` (`fit` builds an unchecked batch; `derivative_fit` reads the index only through `index_to_one_hot`),
`tests/_derivative_data.py`, `tests/oracle_sweeps/oracle.py`.

## 1. What part T changed

An entries index handed to the ragged layer as one integer array `(d,)+W` is handed to it as the tuple of its `d`
rows, each of shape `W`. `tuple(a)` of a `(d,)+W` array is exactly the rows the engine read from the array, so the
same entries are computed. By class (my count from reading the diff, `git diff 659ceee9 -- tests/`):

- **MADE, the index made as a tuple where it is made** (about 30 sites; every user of the object ragged and
  array-free): the dense reference's `Problem.index` (`test_sampling_definitions.py:252`, which feeds
  `test_sampling_{apply,corewise,variables,identities,graph,entries}` through `problem.index` /
  `problem.sample('entries', ...)`); the fixtures `sample_of` of `test_sampling_functions` and `test_engine_data_space`;
  `sample()` of `test_sampling_typed` and `test_transposes_typed`; `_batch` of `backend/test_optimizer_display`;
  `_deriv_sample` and `_plain_fit` of `backend/test_curvature`; `_kind_setup`'s derivative `first` of
  `backend/test_uniform_curvature`; `_fit_and_dense` (`np.unravel_index` without the `np.array`) and
  `test_derivative_data` of `backend/test_optimizers`; three in `test_fitting`, three in `test_manifold`, four in
  `test_tucker_tensor_train`, one in `test_type_laws`, one in `test_optimizers_frontend`
  (`_derivative_fit_problem`); three in `test_dispatch` (all closed over, never traced); scripts 1 and 3 of
  `test_jax_absent` (STRING); `o1_ragged`'s `tuple(rand_index(...))`; `test_packing`'s `x.entries((1, 2, 3))`.
- **CALL, `tuple(index)` at the ragged call** (the rest of the changed lines, but the idioms below): wherever the index is
  also used as an array or also serves the uniform layer or the batch (idiom 1 of the design: the shared index stays an
  array). The main ones: `test_curvature`'s `_plain_problem` (13 ragged calls; it reads `sample.ndim` and
  `test_uniform_supercores` hands it to the uniform layer), `test_uniform_probing`'s `_index` (20 lines, 6 of them mine, 7 calls), the oracle sweeps
  `o1_uniform` and `sweep_models.make_sample` (the plain-entries index builds batches), `test_block_sums`,
  `test_sampling_uniform` (`self.ragged_sample = tuple(self.index)`, the uniform `sample` keeps the array),
  `test_frontend_sampling` (the uniform rows keep the array), `test_least_squares_oracle` / `test_oracle_data_space`
  (`target.entries(tuple(sample))`: the batch keeps the array), and `TestDenseFunctions` (its own array fixture, used
  with arithmetic and `.tolist()`).
- **IDIOM, an array operation on the index, read by hand:** `tuple(np.asarray(problem.index).astype(dtype))` and
  `bad = np.array(problem.index)` (`test_sampling_entries`); `tuple(take(sample, 1))` (`test_engine_data_space`);
  `tuple(case.sample.astype(...))` and `tuple(self.flat(...))` (`test_sampling_stacks`); `tuple(idx % ... if
  idx.ndim > 1 else idx % ...)` (`test_tucker_tensor_train`); `tuple(self.index - ...)` and `tuple(self.index[:, 0,
  0])` (`TestDenseFunctions`); `tuple(jnp.asarray(...))` for a jax index (`TestKp`, `test_jit_dense_sampling_functions`,
  where the dense function takes a traced tuple on today's library).

Harnesses (`tests/_fits.py`, `tests/_derivative_data.py`, `tests/oracle_sweeps/oracle.py`): unchanged, as the
design says.

**Changed by me after the shim (§3.4), three files:** `test_sampling_typed.TestTheForwardsAndTangents.
test_the_input_law_on_all_36` and `test_transposes_typed.TestTheInputLaw.test_all_42` (the fixture `sample()` was
made a tuple, but each of the two tests runs one table of ragged AND uniform functions on it: the uniform rows now get
`np.stack(s)`, the very array of before, two lines each); `test_uniform_probing.TestUT3DerivativeHardening` (4 nodes
the conversion had missed: their own array reached `index_to_one_hot` through `_derivative_data`; `tuple(index)` at
the 7 entries calls, as in the rest of the file).

## 2. What is left to part A, by node

`k3/partT_LEFT_FOR_PART_A.txt`: **81 nodes** still hand one array to the ragged layer on part T's tree (the shim's
after-run, §3.4, and a batch record, below), each with its tags, a class and the reason. 80 are ragged-layer nodes;
one (class U) is not. By class:

- **A, the library's own array (12): no test conversion can remove it; part A's library does.** The engine converts a
  tuple index to an array and `w_one_hot_step` hands it to `index_to_one_hot` (the ragged engine), or the uniform
  engine does it with its own array: `test_sampling_entries::TestTheIndex::test_w_is_the_one_hot_vectors`,
  `test_sampling_stacks::TestTheDtypeMatrix::test_the_index_and_the_one_hot_vectors`,
  `::TestTheStackMatrix::{test_the_covering_design, test_the_maximal_case_of_each_kind}`,
  `test_sampling_uniform::TestEquivalence::{test_the_covering_design, test_the_maximal_case_of_each_kind}`,
  `::TestTheIndex::test_one_hot_w_has_the_padded_length`. The frontend's `_as_index` turns the tuple (or a nested
  list) into an array before `t3_entries_ambient_transpose`: `test_frontend_sampling::TestTheChecks::
  test_entries_takes_no_order_and_converts_a_nested_list`, `test_transposes_typed::TestTheInputLaw::test_all_42`,
  `test_tucker_tensor_train::TestEntriesIndexSemantics::test_negative_indices_agree_across_all_entries_ops`,
  `::TestTuckerTensorTrain::test_entries_ambient_transpose`, `test_oracle_sweep::TestO1RaggedOracleSweep::
  test_full_sweep`. **Checked by caller**, not inferred: a scratch shim recording the calling file put every such
  ONE-HOT record in `sampling_steps.py` and every AMBIENT-ENTRIES record in `tucker_tensor_train.py` (the O1 sweep by
  the same reading: its index is a tuple and its FRONTEND record is gone). Part A: nothing to convert in these tests.
- **B, the batch (40): its `check` (`jets.check_sample` refuses a sequence) or `take` (reads `.shape`) reads the
  index.** `test_fitting` (`TestLocalModel`, 11; `TestExactLocalModel`, 2; `TestUniformLayerLocalModel`, 2),
  `test_least_squares_oracle` (8, `TestTheBatch::test_take` among them), `test_oracle_data_space` (6),
  `test_block_sums` (3, `TestNoWeight::test_none_ones_and_blocks_of_ones_are_the_sum_of_squares` among them),
  `test_data_preparation::TestEqualizing::test_the_block_norms_have_the_block_shape`, `test_jax_absent::
  TestJaxAbsentPolicy::test_jets_the_checkers_and_data_preparation_run_without_jax` (script 2's batch check),
  `test_optimizers_frontend::TestFrontendExactNewtonPlainKinds::test_entries`, `test_oracle_sweep::
  {TestExactHessianOracleSweep, TestO2ModelOracleSweep, TestO2OptimizerOracleSweep}`, `test_sampling_typed::
  TestTheOracle::test_the_input_law`, `test_transposes_typed::TestTheGradientOfAWeightedFit::test_every_kind` (its
  frontend calls read `drawn.sample`, `take`'s output). Part A: the index made a tuple where these tests make it, once
  the batch reads one. **The two nodes named in parentheses are invisible to the original shim** (it records the
  batch only at its `check`; after the conversion these two have no other array use): found by a record added to
  `LeastSquaresBatch.__init__` (an entries batch built from an array, called from a file under `tests/`), run on the
  144 nodes that left the shim's list (`144 passed, 11575 subtests passed`; these two the only records). A node that
  was never on the shim's list and builds an entries batch from an array that no check reads is not searched for:
  on the prototype of the design such a node was green (it is not in `red_proto_r1.txt`), so it is not part A's to
  convert; the batch's `check` is where part A refuses the array.
- **C, one ragged batch also packed for the uniform layer by `pack_batch` (6):** `backend/test_curvature::
  TestRequiredSixthOperation::test_every_layout_builds_an_exact_model` (its ragged calls are converted),
  `backend/test_optimizers::TestOracleSeam::test_a_query_given_the_models_held_runs_no_plain_sweep`,
  `backend/test_uniform_curvature::TestUniformPlainKindsExactLocalModel::{test_every_exact_action_per_element,
  test_garbage_in_the_frame_padding, test_shared_uniform_subcase}`, `backend/test_uniform_fitting::TestUniformProblem::
  test_plain_kinds_match_ragged`. Part A: the tuple, packed by part A's `pack_batch` (D4).
- **D, refusal rows whose exception or message changes (5):** `test_frontend_sampling::TestTheChecks::
  test_a_malformed_sample_raises`, `test_sampling_uniform::TestTheIndex::test_the_index_has_one_row_per_mode_on_both_
  layouts`, `test_engine_data_space::TestTheCheck::test_other_forms_raise` (a probe `y` as one array, ENGINE-Y),
  `test_oracle_data_space::TestTheOraclesOwnSums::test_the_engine_s_rule_when_the_engine_is_not_asked` (a mode-leading
  probe object), `test_fitting::TestFactoryValidation::test_mismatches_are_named_value_errors` (its index-rows row).
  Part A: the array row becomes the refusal row of the new rule; the rest take the tuple.
- **E, the old checkers' tests (4):** `test_jets::TestCheckers::{test_check_data_passes_size_1_C_axes_and_refuses_
  every_other_size_1_axis, test_check_data_raises_on_each_wrong_y, test_the_batch_check_passes_each_good_weight_and_
  none, test_the_batch_check_raises_on_every_other_full_weight}`. Part A: deleted with their subject, each row beside
  its `test_packing` twin.
- **F, a ragged face on a uniform point (1):** `backend/test_curvature::TestPlainKindsTwoHole::test_uniform_supercores`
  (its ragged call is converted; the uniform call is the subject). Part A: the twin, or a refusal row.
- **G, `jit` (9), §5:** `test_dispatch::TestDispatch::{test_jit_the_sampling_functions, test_jit_sampling_variables_
  the_entries_kind, test_jit_input_jet_helpers, test_jit_plain_kind_two_holes, test_jit_uniform_derivatives,
  test_jit_tucker_tensor_train, test_jit_tangent, test_jit_fitting, test_the_checkers_run_under_jit}`. Part A: the
  traced tuple, once the members are read with the array module of their leaves (D14); the last two are also the
  batch's.
- **H, the translation of the 2026.5.0 call form (3):** `test_optimizers_frontend::TestTheTranslation::
  {test_each_old_form_is_the_new_form, test_newton_cg_weight_forms_and_kinds, test_stochastic_draws_the_scale_and_the_
  batch_argument}`. The array is the released input, the test's subject, and stays; the record is the translation's
  own `index_to_one_hot(main, shape)` (checked by caller: `optimizers.py`). Part A: `tuple(index)` in the translation;
  the tests keep their array.
- **U, not a ragged node (1):** `test_uniform_tucker_tensor_train::TestUniformTuckerTensorTrain::test_entries` (an
  unchanged file) gives the uniform frontend its own list on purpose; the shim's UNIFORM-TUPLE tag records any
  non-array there. Likewise the UNIFORM-TUPLE of `test_entries_takes_no_order_and_converts_a_nested_list` (class A)
  is the test's own nested list.

**The tests of the array form itself, and what part A does with each:** the refusal rows (D): replace each by the
refusal of the array plus the same assertion on the tuple; the old checkers' tests (E): delete with the form, the rows
mapped to `test_packing`; the translation's tests (H): keep the array (it is the released call form the translation
turns into `tuple(index)`); `TestDenseFunctions` in `test_sampling_definitions` keeps its own array fixture and
already hands the tuple at every call (its `.tolist()` row is a nested list, the form a list member may take).
Compared with the predecessor's table, the list adds the class-A and class-U nodes (not conversions) and takes out
the 5 nodes fixed in §1; no node of the table's "left" column is missing from it.

## 3. The evidence

### 3.1 The suite and the tally

The orchestrator's run on the working tree before my three fixes (`pytest tests/ -v -rfEs -n 2 -p no:cacheprovider`,
20:51 to 21:30): **`1939 passed, 5 skipped, 1 xfailed, 1 warning, 91159 subtests passed in 2333.55s`**, the totals of
`k2/k2_suite_v.log.gz` exactly. Kept as `k3/partT_suite_v.log.gz`. The tally (`python3 k1/tally.py <k2 log> <part T
log> --part=k2`): **1,945 nodes each, `0 nodes differ`**: every node present, of the same outcome, with its subtest
count unchanged.

After my three fixes: each of the three files alone (`-v -n 2`) tallied against the k2 log's lines of the same files:
`test_sampling_typed` + `test_transposes_typed` 19 passed, 709 subtests, `0 nodes differ`; `test_uniform_probing` 35
passed, 418 subtests, `0 nodes differ`.

**The suite once more, after every file's last change** (the three fixes were the last edits to `tests/`, about
22:05; the run 23:05 to 23:40, the three files' checksums verified unchanged at its end): `PYTHONPATH=$PWD python -B -m
pytest tests/ -v -rfEs -n 2 -p no:cacheprovider`: **`1939 passed, 5 skipped, 1 xfailed, 1 warning, 91159 subtests
passed in 2102.65s`**. Kept as `k3/partT_final_suite_v.log.gz`. Tally against `k2/k2_suite_v.log.gz`: **1,945 nodes
each, `0 nodes differ`.**

### 3.2 The audit

`python3 k3/conversion_audit.py 659ceee9` on the final tree (`k3/partT_audit.txt`): **exit 0; 102 functions changed,
145 lines normalized, 11 unnormalized; no DECREASE, RAISES or REMOVED** (assertions, `subTest`s, literal loop cases,
`assertRaises` types and regexes all equal or more, per function). The 11, read with the function around each:

1. to 6. **`np.stack([<draw> for N in shape], axis=0)` -> `tuple(<draw> for N in shape)`**, in
   `backend/test_optimizers.TestBackendOptimizers.test_derivative_data` (`rng.integers(0, N, size=(NP, NX))`),
   `test_fitting.TestLocalModel.test_derivative_models` and `TestResidualWeighting._setup`
   (`rng.integers(0, N, size=NW)`), `test_manifold.TestManifold.test_derivative_methods`,
   `test_tucker_tensor_train.TestTuckerTensorTrain.test_derivative_methods` and
   `test_corewise_derivative_transpose_nontrivial_boundary` (`np.random.randint(0, N, size=W)`). The same draws in the
   same order (the list comprehension and the generator each draw once per mode, eagerly), so the members are the rows
   of the old array: the same samples and the same `W`. In each the index is used only as an entries-kind sample
   (`dd.forward`, the derivative fits, `index_to_one_hot` through the harness): no array operation on it. The cases
   (the literal loops over the kinds) and the `subTest` labels (`kind=name`, unchanged) are the same; the audit's
   counts are equal.
7. **`bad = problem.index.copy()` -> `bad = np.array(problem.index)`** (`test_sampling_entries.TestTheIndex.
   test_w_is_the_one_hot_vectors`): `problem.index` is now a tuple of `d` arrays; `np.array` of it is a fresh
   `(d,)+W` array (a copy, which `.copy()` was), edited at `[1, 0]` as before and handed to the engine as
   `tuple(bad)`. The same out-of-range sample, the same `IndexError` expected.
8. to 11. **my two pairs** (`if kind == 'entries' and name.startswith(('u', 'U')):` / `s = np.stack(s)`), in
   `test_the_input_law_on_all_36` and `test_all_42`: the uniform rows get `np.stack` of the tuple, which is the array
   `np.stack([...])` the fixture made before the conversion (`np.stack` draws nothing, so the rng stream is
   unchanged). The ragged rows get the tuple. 36 and 42 cases, the same labels (`kind`, `function`), the same counts.

### 3.3 My reading of the diff

Read whole (`git diff 659ceee9 -- tests/`). What an audit of counts cannot see, checked:

- **A fixture changed once and shared by many tests.** The made-as-tuple fixtures, and every reader of each: the
  dense reference's `Problem.index` (its readers in the 7 files that import it: iteration by rows, `[i]`, the engine,
  `sdef`, `index_to_one_hot`, `dense_entries`: none uses an array operation, and a grep for arithmetic on the index
  names (`*`, `+`) finds none; `test_sampling_entries:63` iterates its rows as before); `sample_of` /
  `sample()` / `_batch` / `_deriv_sample` / `_plain_fit` / `_kind_setup`: every reader ragged, except the two
  typed tables (UNIFORM-TUPLE in the shim; fixed, §1). **The shim's UNIFORM-TUPLE tag is the check of this point
  across the suite**: after the fixes, the only UNIFORM-TUPLE records are the two tests' own lists.
- **An index built by different arithmetic, with another `W` or other samples:** none; the MADE sites draw the
  same calls in the same order (items 1 to 6 above; the others are `np.array([...])` / `np.array(tuple(...))` /
  `np.stack([...])` of the same draws, normalized by the audit); `np.unravel_index(flat, SHAPE)` is the tuple of
  which `np.array(...)` was the stack.
- **A test that compared the array form against the tuple form and now compares a thing with itself:** searched in
  the base tree for `tuple(index)`, `tuple(sample)`, `.tolist()`, `list(index)` in every file whose fixture was made a
  tuple; the only comparisons of two forms (`TestDenseFunctions`'s `.tolist()`, `test_frontend_sampling`'s nested list
  against `tuple(idx)`, `test_uniform_tucker_tensor_train`'s list) still compare two different objects.
- **`subTest` labels:** none changed (the audit's literal-loop counts and my reading); the one label that holds an
  index (`TestEntriesIndexSemantics`, `index=index`) is the literal list, untouched.
- **Lines re-flowed:** none that the conversion did not need. Two continuation lines are re-indented to stay under
  their opened bracket (`test_tucker_tensor_train`'s `g_pos = ...(tuple(idx % ...`), one trailing comment moved back
  to its column (`test_curvature`'s `gn = ...   # J theta_hat = S(Y)`), and four shape comments `# (d,)+W` became
  `# index^d, elm_shape=W` (the comment states the new object's contract, `CLAUDE.md`'s micro-grammar). About 20
  changed lines now pass 120 characters; they are not re-flowed (unchanged lines stay byte for byte; the files already
  had such lines, and the project sets no limit).
- **A conversion made where the index is made although the object also serves the uniform layer:** the two typed
  tables (fixed); everywhere else the uniform side keeps its array (`_plain_problem`, `_index`, `UniformCase`,
  `sample_of` of `test_frontend_sampling`, `o1_uniform`, `test_uniform_fitting`'s plain case) and the shim confirms it.
  The derivative kinds' index on a uniform object (`dd.forward(ux, 'entries', tuple(index), ...)`,
  `('entries_derivatives', (tuple(index), pp))` of `TestUniformLayerLocalModel`) is right as a tuple: the harness
  and the uniform derivative path read it only through `index_to_one_hot`, a ragged-layer function.
- **Probe and apply samples turned from a list into a tuple** where a generic call wraps every kind
  (`tuple(sample_of(...))` in `test_frontend_sampling`, `tuple(jet_sample(...))` and `base = tuple(s)` in
  `test_sampling_functions`, `tuple(sample)` in `test_block_sums` / `test_packing` / `test_sampling_stacks`): the
  members are the same arrays, and every reader of a sample in the sampling layer tests `isinstance(_, (tuple,
  list))` alike (a grep of `sampling_variables`, `packing`, `probing`, `apply`, `entries`, `jets`, the two frontends
  finds no tuple-only or list-only test). Kept (decision 2, §4).

### 3.4 The shim

The instrumented scratch tree (`index_shim.py`), its `tests/` identical to the working tree's (`diff -rq`), run at
`-n 2` with `K3_SHIM_LOG` (21:31 to 22:08): **`2 failed, 1937 passed, 5 skipped, 1 xfailed, 91159 subtests passed`**;
the two failures are the instrumentation's own, as in the before-run
(`test_import_graph::TestImportGraph::test_the_jet_and_preparation_modules_import_downward`,
`test_sampling_definitions::TestStructure::test_the_module_calls_nothing_of_the_library_but_the_dense_functions`: both
scan the library source, which the shim edits); none other. **Coverage: 619 nodes reached the engine (TOUCH, as
before); every one of the 1,945 nodes of the `-v` log was run with the shim in place.** The report: **222 nodes
before, 84 after**; of the 84, 5 were conversion errors or misses (fixed, §1; the three files then rerun in the shim
alone: no UNIFORM-TUPLE, no ONE-HOT left there), leaving 79; the batch record adds 2: the **81 of §2**. No node is new against the before-report
but `test_uniform_tucker_tensor_train::test_entries` (class U: UNIFORM-TUPLE did not exist when the before-run
started), and none gained a ragged tag.

### 3.5 The floor

The 27 converted test modules (the 29 changed files: `oracle_sweeps/*.py` run as `test_oracle_sweep.py`) and the 5
importers of the dense reference's converted `Problem`, each alone and serially, on
`/home/nick/miniconda3/envs/tttt/bin/python` (Python 3.9.19, numpy 1.22.4, jax 0.4.30; `PYTHONPATH=$PWD -m pytest
<file> -q -p no:cacheprovider`; no xdist; this environment has no subtests plugin, so subtests are not counted), after
my three fixes (`scratchpad/k3_partT/floor.sh`, `floor2.sh`). **Every file passed (exit 0); none left out:**
`test_type_laws` 10 passed; `test_packing` 40 passed (1 warning); `test_least_squares_oracle` 19; `test_oracle_data_space`
15; `test_engine_data_space` 16; `test_block_sums` 4; `test_sampling_entries` 12; `test_sampling_typed` 14;
`test_transposes_typed` 5; `test_frontend_sampling` 12; `test_sampling_functions` 22; `test_manifold` 57;
`test_jax_absent` 5; `backend/test_optimizer_display` 45; `backend/test_uniform_fitting` 19; `test_uniform_probing`
35; `test_sampling_stacks` 11; `test_sampling_definitions` 72 (4:31); `test_fitting` 43; `backend/test_optimizers` 76
passed, 1 skipped (3:34); `test_optimizers_frontend` 67 (2:54); `backend/test_curvature` 76; `backend/
test_uniform_curvature` 43 passed, 2 skipped (the slow tier); `test_sampling_uniform` 15; `test_tucker_tensor_train`
81; `test_dispatch` 108 passed, 1 skipped (25:55); `test_oracle_sweep` 5 passed, 2 skipped (the slow tier; 1 warning;
6:40); the importers `test_sampling_graph` 26, `test_sampling_identities` 9, `test_sampling_corewise` 8,
`test_sampling_variables` 15 (1:53), `test_sampling_apply` 13.

## 4. Departures and decisions

1. **The shim's verdict "none tagged UNIFORM-TUPLE" is met in substance, not literally:** two UNIFORM-TUPLE records
   stay, each a test's own list given to the uniform frontend on purpose (classes A and U, §2); no shared fixture
   converted at its making reaches the uniform layer.
2. **Probe and apply samples become tuples where a generic call wraps every kind** (§3.3, last point). Restricting
   the wrap to the entries kind would add a conditional at about 15 sites for no change of what is computed or
   checked; every reader takes both containers alike, and lists of vectors are given to the ragged layer in many other
   tests. Kept.
3. **The two typed tables restack for the uniform rows** (`np.stack(s)`) rather than reverting the fixture to an
   array and wrapping each ragged user: two lines per test instead of a wrap in each of the files' ragged users;
   K4 or K5 deletes the two lines when the uniform layer takes the tuple.
4. **`test_uniform_probing.TestUT3DerivativeHardening` converted** although the predecessor's table expected its
   ONE-HOT records to be the library's own: the shim after-run and the harness (`_derivative_data.py:42`) show the
   test's own array reaching `index_to_one_hot`. Its 4 nodes are converted in part T, not listed for part A.

## 5. A finding: the design's premise for part T does not hold under `jit`

The design (§7.1; decision 98) says today's library accepts a tuple index everywhere but the batch's `check` and
`take`. **Not under `jax.jit`:** a TRACED tuple index fails today in the ragged engine and in `index_to_one_hot`
(each converts the members with numpy: `TracerArrayConversionError`) and in the frontend's `_as_index`
(`np.asarray`). The predecessor measured it: its first conversion of `tests/test_dispatch.py` had 11 failures on
the unchanged library; those conversions were reverted. The 9 `jit` nodes of class G (§2) belong to part A, where D14 (members
read with the array module of their leaves) makes them convertible. Conversions in `test_dispatch` that keep the
index closed over, or eager, are made in part T (`test_float32_in_float32_out`, `test_every_two_hole_is_the_jvp_of_
its_transpose`, `test_jit_derivative_kind_two_holes`, the eager calls of `test_jit_the_sampling_functions` and
`test_jit_input_jet_helpers`); `test_jit_dense_sampling_functions` hands the dense function a traced tuple, and is green
on the unchanged library.

## 6. What the claim is

That a converted test passes on the unchanged library does not by itself show it was not weakened (the design review
r2, minor 4). The evidence is: the counts (the tally, every node's subtest count equal; the audit's per-function
counts, no decrease); the audit's normalization, with every unnormalized line read (§3.2); my reading of the whole
diff (§3.3); the shim's coverage (§3.4); and, the reviewer's, the values each test computes and the mutants of
untouched code run on the identical library with the tests before and after.

`typ.Any`: part T touches no signature.
