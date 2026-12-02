# K3 part A: handover (the closer; steps 2 to 6 by three builders before)

2026-12-02, on `k3-wip` (`HEAD` `c155da40`; part T is `c63e7886`; the library there is `569baaa6`'s). Part A is in the
working tree, uncommitted: **43 files changed under `t3toolbox/`, `tests/`, `docs/`, `examples/`, `README.md` (1,252
lines added, 1,060 removed) and one new file, `tests/test_ragged_sequences.py`.** Built by the signed-off texts and
plan: `K3_DESIGN_NOTE.md` revision 3, `k3/prose_edits.md` (revision 5 signed off; revision 6 is the closer's, below),
`K3_partA_PLAN.md` revision 3, `K3_partA_BUILD_NOTES.md`; rulings `K_ARC_DECISIONS.md` 105 to 111. Scratch:
`scratchpad/k3_partA_close/` (logs) and `scratchpad/k3_partA_build/` (the scripts' copy).

**How part A is made, and how to make it again.** Every change is a script in `k3/steps/`, each taking a tree's root
and asserting each replacement exactly once, the texts read from `k3/prose_edits.md`; a script writes nothing unless
every assertion passed and every new line is within 120 columns. From part T's commit:

    cd dev/graded_messages/implementation/k3/steps
    ./remake.sh 2 3 3_tests 4 4_tests 5 5x 6 7_tests 8   # git archive c63e7886 -> scratchpad/k3_partA_build/tree
                                                         # (8: after the review, section 9 below)

On the working tree they were run in that order with the repository's root (`python3 -B stepN.py ROOT`);
`./remake.sh ...` then gives a tree identical to the working tree (`diff -rq`: no difference but untracked build
output). `remake.sh` now starts from `git archive c63e7886` (it copied the working tree while part A was not on it).

## 1. What was built, step by step (against the note and the prose)

- **Step 2, `packing` (refusing nothing new):** `_index_member` returns the member as one array (itself if an array;
  else read by the array module of its leaves, jax for traced leaves: B3); `_require_index_members` refuses an empty
  index (R0) and returns the tuple of members (dtype, then shape; S2, D23); `check_index`, `_check_data`, `pack_index`
  (stacks the returned members, P3) brought to it; `check_vectors` reads the form before `shape` (S1); C1's and C2's
  `unpack_vectors` clause (`_UNPACK`); prose §3's signatures and §5.4 (a), (b), (c), (e).
- **Step 3, the callers:** the ragged frontend (`tucker_tensor_train.py`, `manifold.py`) onto `packing.check_vectors`
  and `check_index`, no `_as_index` (kept for the uniform frontend until K4), §1's entries texts and examples, §3's
  signatures, the `Raises` of §5.9 and §5.10; `uniform_tucker_tensor_train._check_sample` (§5.11); the batch
  (`backend/fitting.py`: fields and `__init__` exact types, `check` three-way, `_w_axes`, `_W` with B0, `take` through
  the reader, returning a tuple; §4, §5.7); `uniform_fitting.pack_sample` / `pack_batch` pack a ragged index with
  `pack_index` (§5.8); `fitting._is_packed` (§5.12); the translation's `tuple(index)` both places (§5.13); §6 (the
  quickstart, `entries_apply_probe.md`, `glossary.md`, `README.md`, the example).
- **Step 4, the refusers:** the engine (`_require_layout`; on a ragged frame the container E1/E2, the count E3, E4, then
  the reader, whose tuple is kept; `_read_setting` off `sample[0]`; `_data_space_arrays` E4b; `_check_form` E5 with the
  words of decision 107; `_uniform_index` R1u); `w_one_hot_step`; `index_to_one_hot` (A1, A4, the reader);
  `_check_against_z` (K1, K2); the 18 faces call `_require_layout` and carry a `See Also` naming their twin; the ambient
  transposes and the dense functions (A1, A2, A3, A5, A6); the reference (A1, A2, A7, A8, D1, D2, D2b, D3, in its own
  lines); prose §3's signatures.
- **Step 5:** `jets.check_sample`, `check_data`, `_check_of_type_of_z`, `jets._require_input_jets` deleted with their
  texts and `__all__` entries; `test_jets::TestCheckers`' 13 tests of them deleted (two kept, in a class renamed
  `TestTheModule`); `test_packing`'s scan carries the batch's `check` allowance; `test_jax_absent`'s script 2 onto
  `packing`'s checkers. **Step 5x:** decision 109's examples (prose §8: the page passage, 35 examples in one doctest;
  the docstring's four and a pointer; the quickstart sentence).
- **Step 6:** `tests/test_ragged_sequences.py` (§2 below).
- **The closer (this session), first in the scripts and the prose, then on the tree:**
  - **Decision 110 (b)** (`step3.py`; prose §5.9, revision 6): `tucker_tensor_train._sample_shape` returns `None`, not
    `()`, for what is not a sequence, so `check_vectors`' refusal of the form says "a tuple or a list of d arrays"
    where it said "0 arrays". The test pins the whole message (the reviewer's point 1); the mutant that restores `()`
    is killed and is in `mutants6.py`.
  - **Decision 111** (`step4.py`; prose §5.7 (h), revision 6): the engine's entry rule for the sample (the container,
    E1 and E2; an index's count, E3) moved word for word into a private helper,
    `sampling_variables._require_ragged_sample(kind, sample, d)`, which the engine calls where the rule stood and which
    `LeastSquaresOracle.query` calls on a ragged frame before it reads `W` for its own sums. Measured before: on a
    ragged frame `('y_block_sumsq',)` accepted an entries index as one array, input jets as one packed array and an
    index of `d - 1` members, all three refused by `('f',)`. Now both refuse each with the same exception and the same
    message (the engine's words, `sampling_variables: ` included: one rule, one message). The class docstring's "block
    sums" paragraph says so. Test: `TestTheBatchReadsAnIndexInItsForm::test_the_oracle_s_own_sums_read_the_sample_by_
    the_engine_s_rule` (3 faults x 2 wants, the messages equal, and the ragged index accepted); its mutant (the call
    removed) is killed and is in `mutants6.py`. No order changes in the engine: E3 is entries-only and E4 probe-only.
  - **The build reviewer's point 2** (`step2.py` reads the docstring from prose §5.4 (c); row R1): `_require_index_
    members`' docstring says a member's dtype is numpy's reading of it: a list mixing bools and integers, `[True, 0]`,
    reads as integers, its bools as 1 and 0, as numpy's own indexing reads it. Checked:
    `x.entries(([True, 0], [0, 1], [1, 2]))` equals `X[1, 0, 1], X[0, 1, 2]`. The leaves are not scanned for bools.
  - **The reviewer's point 4** (`step5x.py` reads prose §8; the page): the grid example uses numpy's own maker,
    `np.ix_([0, 2], [1, 3, 4], [5])`, refused as it stands (members of shapes `(2, 1, 1)`, `(1, 3, 1)`), accepted after
    `np.broadcast_arrays` (a list on numpy 1.x, a tuple on 2.x: the printed output, `(2, 3, 1) True`, is the same on
    both). Outputs pasted from a run.
  - **The three nodes added to the left list** (`TestTake::test_y_and_the_weight_against_index_loops`,
    `TestSharedData::test_shared_by_the_stack_and_by_the_samples`, `TestPacking::test_pack_batch_packs_the_weight_by_
    the_rule_of_y`): converted already, by the MADE conversion of their files' `sample_of` (step 3 for
    `test_oracle_data_space`, step 4 for `test_block_sums`): each now builds its entries batch from a tuple. No further
    change; `TestSharedData` is the node of decision 111's path, and passes.
  - **`step7_tests.py`**, the conversions still owed (§2).

## 2. The tests

**New: `tests/test_ragged_sequences.py`** (20 tests, 914 subtests; the third builder's, two tests and the pinned
message added by the closer): every index path for three `W` and every member form, eagerly and under `jax.jit` (traced
arrays, lists of traced scalars), against numpy's own indexing, an index loop and adjoint identities on dense tensors
built in the test; the refusal table (376 rows: type and the words before the first `;`, order rows); the 18 faces
refusing a uniform object, naming the twin their parsed `See Also` names, the twin's parameters equal; the batch on
both forms (`take`, `n_measurements`, `pack_batch`, under `jit`), the oracle's own sums (decision 111); a fit of an
index with list members; the uniform layer (R1u incl. a packed bool batch through `newton_cg`); the released call form.

**`TestTheReleasedCallForm` compares the index forms on the same tree**, where the plan's §2 called for the numbers of
the tree before K3. The absolute anchor is `TestTheTranslation` and the reviewers' values witness: acceptable.

**Converted, by step** (part T's standard: the same samples, `W`, cases and subTest labels; tags MADE, CALL, IDIOM,
EXPECT, TWIN):
- `step3_tests.py`: the batch paths of step 3 (MADE: `test_data_preparation`, `test_oracle_data_space.sample_of`,
  `test_least_squares_oracle.jet_sample`, `test_transposes_typed`; IDIOM: two cuts of the index; the uniform fitting
  and uniform curvature plain-entries index of a ragged fit). EXPECT: `test_least_squares_oracle::TestTheBatch::
  test_check`'s probe full weight `np.ones(7)` (one array) is `TypeError` (C2).
- `step4_tests.py`: `_derivative_data._jet` (IDIOM), `test_sampling_uniform::TestTheIndex` (EXPECT, two rows: E1, then
  E3 on the members), the 12 frontend subtests (C3), the five P1 subtests of `test_sampling_definitions` (A7, A8),
  `test_engine_data_space::test_other_forms_raise` (E4b, E4), `TestTheOraclesOwnSums` (K1, E4), `test_sampling_graph`'s
  held `mu` (E5, decision 107's words), `test_block_sums.sample_of` and `test_sampling_typed` (MADE / IDIOM), the nine
  class-G nodes of `test_dispatch` (MADE / CALL; one regex alternative: `index must have shape` -> `one integer array
  per mode`, `check_index`'s count words), `test_fitting::test_mismatches_are_named_value_errors` (CALL).
- `step5.py`: `test_jets::TestCheckers` (13 tests deleted with their subject; each row's twin is in `test_packing` by
  K2's mapping), `test_packing`'s scan, `test_jax_absent` script 2.
- **`step7_tests.py` (the closer), each from the first run's red, its cause read in the log:**
  - `test_fitting`: `_setup` (TestLocalModel, 11 nodes; MADE) with its dense helper `entries_dense` reading numpy's
    multi-index (IDIOM: `T[(slice(None),)*n_c + tuple(index)]`, the same entries); `TestUniformLayerLocalModel::
    test_matches_backend_local_model`'s ragged twin (CALL; the uniform pair keeps its packed index);
    `test_plain_kinds_match_the_backend_exact_local_model`'s ragged setups (CALL; the uniform ones keep the packed
    index); `test_every_kind_builds_exact` (CALL; `pack_batch` packs it for the uniform geometries).
  - `backend/test_curvature`: `test_every_layout_builds_an_exact_model` (CALL; `F.uniform` packs it);
    **`test_uniform_supercores` (TWIN, L1)**: the ragged two-hole on uniform supercores now refuses them naming
    `ut3_sampling.ut3_<kind>_corewise_hessian`; the test calls that twin with the same arguments and asserts the same
    thing (the real block equals the ragged one to 1e-13); docstring says so.
  - `backend/test_optimizers::TestOracleSeam::test_a_query_given_the_models_held_runs_no_plain_sweep` (CALL; the line
    wrapped, it went past 120).
  - `test_optimizers_frontend::_plain_fit_problem` (MADE; one batch for the ragged and the uniform run).
  - `oracle_sweeps/sweep_models.make_sample` (MADE; the O2 model, O2 optimizer and exact-Hessian sweeps; the dense
    oracle reads it with `np.asarray`, the same `(d,)+W` array).
  - **`test_dispatch::test_the_checkers_run_under_jit`, the probe row** (EXPECT, two rows; not on part T's list: the
    node was converted for its index, but its probe full-weight row hands one array to the batch's `check`, now C2's
    `TypeError`): the row's subject, a full weight of another shape, kept for probe on the ragged form (`d` arrays of
    shape `(3,)`, `ValueError` as before), and the one-array form a `TypeError` row.

**Changes of behaviour pinned by an EXPECT conversion** (not weakenings; each a §0 row): an array index refused at the
frontend (C3), engine (E1), `index_to_one_hot`, `dense_entries`, the ambient transpose, the reference (A1); E4b, E5, K1,
K2, A8 from `ValueError` to `TypeError`; a probe `y` or full weight as one array refused (E4, K1, C2, A7); the reference's
"a mode axis of 1" rows become container rows.

## 3. The evidence

Environment: Python 3.11, numpy 2.4, jax 0.10.2 (`t3toolbox`); floor `tttt`: Python 3.9, numpy 1.22.4, jax 0.4.30.
Records in `k3/records/`.

| check | command | result |
|---|---|---|
| the touched modules import, their doctests | `pytest --doctest-modules` on the 15 touched library modules | 208 passed |
| **the first suite run of part A whole** (before `step7_tests.py`) | `pytest tests/ -v -n 2 -p no:cacheprovider` | 1,944 passed, 4 nodes failed (+ subtests), 5 skipped, 1 xfailed (33:16). Every red node on the list of conversions owed (`test_fitting` 14, `test_curvature` 2, `test_optimizers` 1, `test_optimizers_frontend` 1, the O2-model and exact-Hessian sweeps), plus `test_dispatch::test_the_checkers_run_under_jit`'s probe row (C2, above). No finding |
| `step7_tests.py` on the scratch tree | the red nodes, then `tests/test_oracle_sweep.py` | 61 passed, 357 subtests; 5 passed, 2 skipped, 12,790 subtests |
| **the suite after the last change to any file** | `pytest tests/ -v -n 2 -p no:cacheprovider` | **1,946 passed, 5 skipped, 1 xfailed, 91,809 subtests, 0 failed** (34:40; `k3/partA_final_suite_v.log.gz`) |
| the tally against part T | `python3 k1/tally.py <partT log> <partA log> --part=k3` (`k3/partA_tally_vs_partT.txt`) | 1,945 nodes -> 1,952 (-13 + 20). **34 nodes differ, each explained:** the 13 deleted `TestCheckers` tests (262 subtests); `TestTheModule::test_every_public_function_has_a_doctest` 16 -> 14 subtests (the two deleted public checkers); the 20 new nodes of `test_ragged_sequences` (914 subtests). 91,159 - 262 - 2 + 914 = 91,809. Every converted node keeps its outcome and its subtest count (the tally is by counts; labels: `subTest` calls unchanged by every conversion but the dispatch probe row, which adds an assertion inside its existing subtest) |
| the gate's other steps | `run_gate.sh --detach -n 2 doctest-modules doctest-quickstart doctest-pages examples sphinx` | modules 336 passed; quickstart PASS; 47 pages one by one, 0 failed; 14 examples, 0 failed; **Sphinx `-W`: 0 warning/error lines**; lowest MemAvailable 9.8 GB |
| the built HTML | a script over `sphinx_html/autoapi` (then deleted) | each of the 18 faces has a `See also` whose first link is its twin (`ut3_sampling` / `utv_sampling`), the link's target page exists; the index signatures render as the wrapped literal blocks of prose §3 (read: `t3_entries`, `TuckerTensorTrain.entries`) |
| the examples' printed numbers against the tree before K3 | the 14 examples on `git archive c63e7886` and in the gate, diffed with wall times masked | 14 of 14 exit 0 on both; **every printed line the same** but the wall times (4 examples print a time: 1 or 2 lines each differ raw, none once times are masked) |
| **the slow tier**, serially | `T3TOOLBOX_SLOW_TESTS=1 pytest tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py -q -p no:cacheprovider` | **52 passed, 13,076 subtests, 0 failed** (23:21, serial; lowest MemAvailable 10.9 GB) |
| the floor (`tttt`), serially | the changed and new test files; the touched modules' doctests; the page | the 21 changed and new test files: **747 passed, 4 skipped, 1 failed** (40:42): `test_ragged_sequences::TestTheRefusals::test_the_table`, and only its 21 rows "an uneven nested list" (all rows run one by one in `tttt`: 376 rows, 21 differ): numpy 1.22 reads `[[1, 2], [3]]` as an object array (numpy raises only from 1.24), so the member is refused by R1 (`index[0] must be an integer array; got dtype object`, the same `ValueError`) instead of R3. CI's floor is numpy 1.26, where R3 is reached: expected on the local `tttt`, the test not changed (for the orchestrator). Module doctests of the 15 touched modules: 208 passed. The quickstart: pass. The page `entries_apply_probe.md`: 1 of 36 fails, the line `X[[[3, 0], [1, 2], [2, 1]]].shape` (numpy before 1.23 reads a nested list as a multi-index), as the orchestrator foresaw: recorded, the page not changed. `tests/test_oracle_sweep.py` (fast tier; `sweep_models` changed): 5 passed, 2 skipped (6:44) |
| `check4.py` on the tree | `PYTHONPATH=. python -B k3/steps/check4.py` | 92 checks, 0 failed (every index path eagerly and under `jit`, 44 refusal rows, R1u) |
| `mutants6.py` | `python3 k3/steps/mutants6.py ROOT COPY` | **14 of 14 killed**, each by its named class of `test_ragged_sequences` (`k3/records/mutants6_partA.txt`): the third builder's 12 and the closer's two (`_sample_shape` back to `()`; the oracle's own sums without the engine's rule). E1's mutant was re-aimed at `_require_ragged_sample`, where the rule now stands (its first run printed NOT APPLIED; then KILLED) |
| the battery: probe and apply unchanged, the entries paths the same | `k3/partA_battery.py` (extended: probe and apply at every backend face, dense function and ambient transpose, the frontend methods of the point and a tangent, `K = (2,)`, `C` in `()` and `(2,)`, both `sum_over_samples`, jax inputs, the old call form's `newton_cg` fits for entries, apply and probe on both layers) on `569baaa6` with the array index and on the build with `tuple(index)` | **774 records, 0 differ, bitwise** |
| the public surface | `k2/surface.py` on `569baaa6` and the build, `--diff` (`k3/records/surface_569baaa6_vs_partA.txt`) | exactly: the index annotations (`TuckerTensorTrain`'s five entries methods, `T3Tangent.entries` / `entries_transpose`, `index_to_one_hot` also through `t3toolbox` and `t3toolbox.fitting`, `check_index`, `pack_index`, `check_entries_data`, `check_entries_full_weight`), the engine's `sample`, the batch's `sample` / `y` / `full_weight` (D9); `jets.check_sample` and `check_data` removed; one changed first docstring line, `dense_entries`' ("``T[index[0], ..., index[d-1]]``" became "``T[index]``, numpy's multi-index"), as prose §5.5 designs (corrected after the review: this cell said none changed) |
| the import graph | an `ast` listing of `t3toolbox`'s imports on both trees (`k3/records/import_graph_569baaa6_vs_partA.txt`) | added: `entries`, `probing`, `sampling_steps`, `sampling_variables`, `manifold`, `tucker_tensor_train`, `uniform_tucker_tensor_train` -> `backend.packing`; removed: `manifold`, `tucker_tensor_train`, `uniform_tucker_tensor_train` -> `backend.jets`. No ragged module imports a uniform one anew; the reference imports nothing new |
| the site scan | `python3 k3/k3_sites.py ROOT --detail` (`k3/records/sites_partA_built.txt`) | ARRAY index sites left on the ragged layer: 2 refusal doctests (`check_index`, the engine), `test_least_squares_oracle:547,549` (the batch's constructor only, as the review of part T found right), `test_ragged_sequences:689` (the uniform frontend's 0-d refusal row). OLD: only `packing`'s own `_require_input_jets`, the batch's local name `check_data` (packing's checker) and the uniform frontend's `_as_index` / `_check_sample` (`uniform_tucker_tensor_train`, `uniform_manifold`: K4's) |
| the kept-text check | `python3 k1/kept_text_check.py 569baaa6` (`k3/records/kept_text_569baaa6_vs_partA.txt`) and an `ast` unit list (`k3/records/changed_units_c63e7886_vs_partA.txt`) | every changed statement is one of §1's: the 18 faces (`_require_layout`, `See Also`), the frontend methods (the checkers, `Raises`, signatures), the batch, the engine's entry and its helpers, the reference's `_setting` / `_modes_of_data` / `w` / `z` / `f`, `packing`'s readers and checkers, the deleted checkers; the rest unchanged byte for byte |

## 4. Departures, and the choices made

From the builders before me (in the carry-over, collected here):
- `sampling_variables` imports `numbers` (the engine's `sample` type); `probing._require_per_mode`, a private helper of
  A2 / A3's one statement, used by `apply` too, so only `probing` imports `packing` of the two.
- Long `See Also` entries wrapped (description continued 8 spaces in) where the one-line form passes 120; the faces'
  `_require_layout` call split over two lines where long; `_data_space_arrays`' and `fitting`'s ragged-branch comments
  wrapped (the prose's one line is 122).
- `_check_against_z`'s count message for a per-mode object rewritten (it said one mode-leading array was accepted); the
  reference's `_modes_of_data` comment and docstring made true (one array now refused); three reference doctest inputs
  beyond §5.14; `_y_metric_y_terms`' "against shapes read off the frame:" kept (§5.7 (f)'s elision read as unchanged);
  `dense_entries` computes `xnp` before the count (it needs `T.ndim`; nothing is converted).
- `_uniform_index` reads `np.asarray(index).dtype` for a sequence (the prose): a list of traced scalars on the uniform
  layer fails there as before K3 (K4's).
- The reference must not use `common.is_ndarray` (its structure test): it reads `hasattr(sample, 'shape')`.
- The new tests in one file, not the note's five homes (decision 110 (a), accepted).
- `step3_tests.py` / `step4_tests.py` hold conversions found by single-file runs on the copy beyond the plan's list.

Mine:
- `_require_ragged_sample` (decision 111) is a new private function of the engine's module, its texts in prose §5.7 (h)
  (revision 6). Its `sample` annotation is the engine's exact union, written out. The words are the engine's, with the
  prefix `sampling_variables: `, also when `query` calls it for `y_block_sumsq` alone: the rule is the engine's.
- `_sample_shape`'s return annotated `typ.Optional[Tuple[int, ...]]`; `check_vectors` is then called with `shape=None`
  for a non-sequence, which it never reads (it refuses the form first).
- `remake.sh` starts from `git archive c63e7886`; `k1/tally.py` gains a `'k3'` entry (the two `TestCheckers` ->
  `TestTheModule` renames).
- `k3/partA_battery.py` extended (probe, apply, the frontend, jax, the fits) rather than a new battery.
- Two conversions of `test_fitting` (the uniform layer's local model; the plain exact models) keep the uniform
  subtests on their packed index and give the ragged ones the tuple (CALL at the ragged call), where a MADE conversion
  would have moved the uniform subtests onto `pack_batch`'s path: each subtest keeps the input form it had.

## 5. The `typ.Any`s (for the maintainer's audit)

**Removed by part A:** the batch's fields `sample`, `y`, `full_weight` and `__init__`'s three (exact unions, D9); the
engine's `sample`; `_check_stacks`' `sample`; `jets`' deleted checkers' (`check_sample.sample`, `check_data.sample` /
`y`, `_check_of_type_of_z.value`, `_require_input_jets.ww`); `packing._require_index_members`' `index`
(`typ.Sequence[typ.Any]` -> the exact type).

**Left in the signatures part A touched** (`k1/any_table.py --base 569baaa6`: 12; `k3/records/any_table_partA.txt`):
- per-mode objects in two forms: `fitting._take_data_space.value` and its return; `sampling_variables.
  _data_space_arrays.value`; `sampling_variables(y=, full_weight=)` (`Optional[Any]`) and its return tuple;
  `uniform_fitting.pack_sample.sample` and its return (an index or input jets, ragged or packed);
- refusers that read any object: `probing._require_per_mode.value` (new), `sampling_variables._check_form.value` /
  `expected`;
- `sampling_variables._read_setting.held_Jp` (a held object of the type of `z`, either form).
None of these was introduced by a change of type; each was `typ.Any` before or is a refuser of any object.

## 6. What part A leaves to K4 and K5, by name

- **K4:** the uniform frontend (`uniform_tucker_tensor_train`, `uniform_manifold`) still calls `t3._as_index` and its
  own `_check_sample` (the OLD sites above); `ux.entries` takes a tuple, a list of lists and a `(d,)+W` array until it
  takes `pack_index`; `jax.jit(lambda u, i: u.entries(i))(ux, list_index)` fails in `_as_index`; the uniform examples
  of decision 109; `_uniform_index` reading a list of traced scalars.
- **K4/K5:** the uniform `(True, 0, 1)` case (a sequence mixing bools and integers read as integers; decision 106),
  closed by construction when the uniform layer takes one array only.
- **K5:** the engine's and the steps' signatures (the `typ.Any`s of the engine above).

## 7. For P19 (released behaviour of 2026.5.0 that changes)

- `x.entries(one (d,)+W array)` and every ragged entries function given one array: refused (`TypeError`, naming
  `tuple(index)`); the frontend ambient transposes, the dense functions and `index_to_one_hot` likewise.
- A bool member (an array of dtype bool) refused (`ValueError`) on the ragged layer. **A list mixing bools and
  integers, `[True, 0]`, is read by numpy as integers and passes, as in 2026.5.0** (ragged: `_require_index_members`;
  uniform: `_uniform_index`, the `(True, 0, 1)` case).
- The old call form of the optimizers (`newton_cg(geometry, 'entries', index, data, x0)`) now also takes a tuple or a
  nested list for the index, besides the released array.
- A probe `y` or full weight given as one mode-leading array on a ragged frame: refused (`TypeError`).
- (`jets.check_sample` / `check_data`, deleted here, were not in 2026.5.0: `jets` is new on this branch.)
- Outside K3, found in passing: `docs/entries_apply_probe.md` §4's table gives the transposes' old argument orders.
- `docs/fitting_and_optimization.md:125` still describes the old call form's entries index as a "`(d,)+W` integer
  grid"; the translation now also takes a tuple or a nested list (the build review's point 6). If the page compares
  with `X[list]`, it needs the version note of prose §9 (a).

## 8. For the orchestrator

Nothing stopped the build, and the first suite run of part A showed no finding: every red node was a conversion owed,
plus one probe row of `test_dispatch` (C2) on a converted node, converted. For you:
- **The local floor (`tttt`, numpy 1.22)** fails 21 rows of the new refusal table ("an uneven nested list": refused
  there by R1, dtype object, instead of R3, since numpy raises on a ragged list only from 1.24) and the page line you
  foresaw. CI's floor is numpy 1.26, where both hold. I changed neither; if numpy 1.22 must pass the table, the row can
  accept R1's words when `np.asarray` of the member gives an object array. Your call.
- Decision 111's helper is a new private function in the engine's module, and its texts are revision 6 of the prose
  (§5.7 (h), §5.9 and §5.4 (c)): the build reviewer reads them as new text.
- Nothing is left running. Scratch trees deleted except `scratchpad/k3_partA_build/tree` (the remade copy) and the
  logs in `scratchpad/k3_partA_close/`; the Sphinx output deleted.

## After the review (2026-12-02; written by the orchestrator from the fixer's report and its own runs)

The build review signed off in round 1 (`K3_partA_REVIEW_r1.md`) and left two points for a ruling and five minors
(`K_ARC_DECISIONS.md` 114). They are made as one more step, `k3/steps/step8.py`, whose texts are `k3/prose_edits.md`
§9 (the superseded blocks of §1, §5.7 (h) and §8 are left as the earlier steps read them, each pointing to §9). Part A
is now `remake.sh 2 3 3_tests 4 4_tests 5 5x 6 7_tests 8` on `git archive c63e7886`; the remade copy equals the
working tree (`diff -r`; `docs/make.bat` differs in line endings only).

- **The refusal table on numpy before 1.24** (`tests/test_ragged_sequences.py`, `_refusal_rows`): numpy before 1.24
  reads an uneven nested list as an object array, so the reader refuses it by its dtype (row R1; D2 in the dense
  reference) and not as unreadable (R3; D2b). The 21 rows are explicit by version
  (`np.lib.NumpyVersion(np.__version__) < '1.24.0'`) and pin `got dtype object` there. No pattern loosened; the
  library unchanged.
- **The page and `TuckerTensorTrain.entries`' docstring do not depend on how numpy reads a list**: the line printing
  `X[list].shape` is dropped; the prose says to compare against the tuple and gives the version (from numpy 1.23 a
  list is a fancy index along axis 0; earlier versions read a list of lists as a multi-index, with a
  `FutureWarning`).
- **`sampling_variables._require_ragged_sample` is renamed `_require_ragged_engine_sample`** (definition, the
  engine's call, `LeastSquaresOracle.query`'s call, `mutants6.py`); it had the name of `packing`'s private function
  of another signature and job; each docstring now names the other (`packing`'s gains a three-line docstring).
- **The page's grid example:** the comment over `np.ix_` says what is true (the same points as an open grid,
  `W = (2, 3, 1)`); the comment beside `np.broadcast_arrays` is in its neighbours' column.
- This file's surface cell is corrected (`dense_entries`' first docstring line did change, as the prose's §5.5
  designs) and its P19 list gains `docs/fitting_and_optimization.md:125`.
- A reviewer's tool, `k3/reviewer_tools/r4_scope.py:60`, still lists the old name of the renamed function; left as
  the record of the review it served.

**Runs after the last change to any file:** the suite `-v -n 2`: 1,946 passed, 5 skipped, 1 xfailed, 91,809 subtests,
none failed (32:16; `k3/partA_after_review_suite_v.log.gz`); its tally against `k3/partA_final_suite_v.log.gz`: 1,952
nodes each, 0 differ. `tests/test_ragged_sequences.py` and `tests/test_packing.py`: 60 passed, 1,447 subtests. The
page's doctest, the quickstart's, and the module doctests of the four touched modules (100): passed. `check4.py`: 92
ok. `mutants6.py`: 14 of 14 killed. On the floor environment (`tttt`, numpy 1.22.4): `tests/test_ragged_sequences.py`
passes whole (20 passed) and the page's doctest passes. Sphinx not rerun (the private helpers are not rendered; the
other changes add only literals). The diff of these fixes against the reviewed tree was read by the orchestrator: six
files, as listed above, and nothing else.
