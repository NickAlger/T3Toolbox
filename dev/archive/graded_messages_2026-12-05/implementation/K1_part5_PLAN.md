# K1 part 5: the plan (the public names, the deletions, the pages, and K1's full gate)

The ninth implementer, 2026-12-01, on `k1-wip` at `ff31188e` (parts 0 to 4 committed). Plan phase: nothing under
`t3toolbox/`, `tests/`, `docs/` or `examples/` changed. The texts are `k1/prose_edits.md` §9 (in full, before and
after); the sites are the scan's, `k1/part5_sites.py` (record on this tree: `k1/part5_sites_ff31188e.txt`, 233 sites,
exit 1). Methods traced first: `TuckerTensorTrain.probe` → `probing.t3_probe` → `sampling_variables` → the whole
steps → `jets._metric`; `probe_corewise_transpose` → `probing.t3_probe_corewise_transpose` (the held-`Jp` route: its
docstring is one of §9.3's lines); `__add__` → `t3_linalg.t3_add`; and, for part 5, `jets.py` whole, the frontend
`fitting.py` (its re-exports), the translation in `t3toolbox/optimizers.py` (it calls no old name since part 4), the
batch's `data_metric` and `take`, `tests/oracle_sweeps/oracle.py`.

## 1. The build, in steps that each leave the tree importable and the suite green

1. **The tests first, while the old functions still exist** (§2): each re-based test then runs against the library
   before anything is deleted, so a re-base that is wrong fails here and not mixed with a deletion; the deleted tests
   go. Targeted run of the touched files (`-n 2`), with the witness plugin `k1/part5_witness.py` (record
   `k1/part5_rebase_witness.txt`: each re-based test's calls against the old functions). `TestFrontendReach`'s
   change is not here: it is step 2's (the review's finding 7).
2. **`t3toolbox/fitting.py`** (§9.2), with `TestFrontendReach`'s change: the four names out of the import, `__all__`
   and the module docstring. Then
   nothing outside `jets.py` reaches the four (the scan: only DELETE sites in `jets.py`, and KEEPs, are left).
3. **`backend/jets.py`** (§9.1): the module docstring's three edits, `__all__`, the seven spans cut, `_taylor_weight`
   folded into `_taylor_block_weight` (P5-2), `_metric`'s sentence (§9.11), `:19`'s "still" (§9.11). Module doctests of `jets`; `import t3toolbox`,
   with and without jax (`tests/test_jax_absent.py`).
4. **`backend/fitting.py:384`** (§9.11), **the `typ.Any`s of §5**, **the six docstring-only modules** (§9.3) by `scratchpad/implementer9/subs.py --apply` (22 lines; it asserts each
   line's form and width), and **`docs/contributor/signature_style.md`** (§9.5). Their module doctests; the page.
5. **The scans:** `k1/part5_sites.py` exits 0 (only the three KEEPs of §9.6 left); `k1/part4_sites.py` and
   `k0/k0_inventory.py --check` still exit 0; `k1/k1_sites.py --sites` shows no call of a removed name in `t3toolbox/`,
   `tests/` or `examples/`; `k1/signatures.py` rerun for the handover's "after"; `k1/any_table.py` rerun.
6. **The end of K1's evidence** (§3), then `K1_part5_HANDOVER.md` with K1's summary.

## 2. The tests: which go with their subject, which are re-based, and on what

No test is compared with the function under test, nor with a helper that calls it. "Loops" are the files' own index
loops (`metric_loop`, `two_weight_loop`), which call no library code.

| file | test | verdict | the new oracle / what stays |
|---|---|---|---|
| `test_data_metric.py` | `TestValues` (3) | re-based, names kept | the three metrics with the full weights the rule allows (per entry; `W` full with the structural axes exact; a `C` of 1; every stack axis 1), probe ragged and packed, apply, entries, the scale `None`/number/0-d, against `metric_loop` (unchanged). The old forms with a structural axis of 1 ("per slot" with an edge of 1, "one number", a mode axis of 1, a mode-leading array against a tuple) are refusals already pinned by `TestTheThreeMetrics.test_the_refusals` |
| | `TestStructure` (7) | 6 deleted with `data_metric`; `test_both_factors_are_required` moved, `TestTheThreeMetrics.test_every_argument_is_required` | the deleted six pin `data_metric`'s own pairing rule; each refusal that still holds is a row of `test_the_refusals`. The moved one pins the plan's "every argument is required" on the three metrics (their parameter lists exactly, no default, a missing argument a `TypeError`): nothing pins it today (P5-4) |
| | `TestPrecision` (1) | re-based, name kept | `apply_data_metric((2,), r, None, omega, scale)` with `omega` `F + (1,)`: the same 2 x 2 x 4 grid of dtypes (`TestTheThreeMetrics`' dtype test has no float32 `r` with a float64 weight, nor a float32 scale) |
| | `TestBlocksToWeight` (3) | the placement and the wrong blocks deleted with `blocks_to_weight`; the bitwise bridge kept, class renamed `TestTheBlockWeighting` | `_old_block_weighting` (written out, unchanged) against the kind's metric with the blocks as its block weight, and against the converters' seeds as today: bitwise, every pairing of float32 and float64 (the design note's §6.2 asks exactly this) |
| `test_jets.py` | `TestDerivativeData`: `test_the_weight_goes_the_opposite_way_on_its_jet_axes`, `test_the_objective_written_on_derivatives_is_reproduced`, `test_a_given_weight_and_validation_data_are_converted` | deleted with their subject | each is the one-weight twin of a `TestTheDerivativeBlockWeight` test (factorials written out; the objective on derivatives with a full weight passed as it is; the forms and the validation data) |
| | `test_no_weight_returns_the_factorials` | re-based, name kept | `prepare_{probe,apply}_derivative_data` against `factorials(order)` written out, `(D,) + F` and `F`; the batch's `check` with it; the data against `derivatives_to_taylor`; with no jets `(D,)` ones and a 0-d 1.0 (measured on this tree) |
| | `test_the_dtype_is_kept_and_an_unknown_kind_raises` | re-based, name kept | `prepare_apply_derivative_data` (y, block, validation float32), `derivative_block_weight_to_taylor` float32, `taylor_to_derivatives` (unchanged lines); the unknown kind on `derivatives_to_taylor` (it keeps `kind` until K6) |
| | `TestCheckers.test_the_batch_check_passes_each_good_weight_and_none` | its `'from its blocks'` form placed by the test (`reshape` to the old form), assertions unchanged | the old placement written out in three lines |
| | `TestFrontendReach.test_the_names_of_t3toolbox_fitting` | the four names move from `from_jets` to the not-re-exported list (`assertFalse(hasattr(...))`) | "Eighteen" becomes "Fourteen" |
| | helper `random_weight` | deleted (its two callers are deleted); `mode_weights`, `mapped` stay (`TestCheckers`) | |
| `test_dispatch.py` | `_jets_and_preparation_cases` (in `test_jit_jets_and_data_preparation`) | the rows of `derivative_weight_to_taylor_weight`, `prepare_derivative_data` (x2), the entries row, and `w_probe`/`w_apply` go | the rest unchanged |
| | `test_one_dispatch_over_all_the_inputs_of_a_call` | its two `prepare_derivative_data` rows go; `blocks` drawn directly | |
| | `_data_metric_cases`, `test_jit_data_metric_and_blocks_to_weight` | re-based, test renamed `test_jit_the_three_data_metrics` | the same jit contract (numpy in numpy out, jax in jax out, float32 kept, numpy's numbers): the three metrics with both weights, a full weight in every legal form of the old rows (probe tuple `F+W+(1,)+(n,)`, packed `(3,)+F+(1,1,5)`, apply `F+(1,)+C`, entries `(1, 2)`), the scale traced where it is an argument. The current rows have no full weight and no traced scale under jit |
| `test_jax_absent.py` | `_JETS_SCRIPT` (one test) | lines `:179`, `:199`, `:200` go; `:197` becomes the kind's metric with both weights reached from `t3toolbox.fitting` | the reach of the metric from the frontend with no jax stays covered |
| `test_type_laws.py` | `TestDataMetric.test_the_jet_law`, `test_the_input_law`; `TestTheLawsCatch` (2) | re-based, names kept | the same laws and controls on `probe_data_metric` / `apply_data_metric` with the same full weights (each legal: `W` or `C` of 1) and, for the "no flip" control, the block weight: the laws are of `M`, which stays |
| | `test_blocks_to_weight_and_the_batch_method` | its `blocks_to_weight` subTest goes; renamed `test_the_batch_method` | the batch's law with its block weight, unchanged |
| `test_sampling_typed.py` | `test_the_weight_converter_and_prepare_derivative_data` | re-based, renamed `test_the_block_weight_converter_and_the_prepare_functions` | `derivative_block_weight_to_taylor` moves by `P*` (lead 1 for probe); the misfit on derivatives equals the Taylor one through the kind's metric with the block weight; `prepare_{kind}_derivative_data` moves `y`, the validation data by `P` and the block weight by `P*` |
| | `test_block_norms_equalizing_and_the_recipe` | re-based, name kept | the recipe is `equalizing_weight(data_block_norms(...))`, a block weight passed as it is (`P*`); the misfit through the kind's metric |
| `test_block_sums.py` | `weight_forms` (helper of 4 tests) | `'per block'` placed by the test (`reshape` to the old form, three lines); the import goes | the dense sums (`oracle.py`'s `np.repeat`) unchanged |
| texts | §9.6 | the PREP substitution (6 docstrings), the module docstrings | |

Tally of nodes against `ff31188e`: 11 test functions deleted (6 + 2 + 3), 5 renamed (`test_every_argument_is_required`,
`TestTheBlockWeighting.test_through_the_metric_it_is_the_old_block_weighting_bitwise`,
`test_jit_the_three_data_metrics`,
`test_the_batch_method`, `test_the_block_weight_converter_and_the_prepare_functions`), the rest kept with changed
subtest counts where a row or a form goes; `k1/tally.py` gets a `--part=5` renames table.

## 3. What the end of K1 must show, and how

1. **The battery, `old` against `new`, the whole of K1.** `old` regenerated from a `git archive 282b46a9` in scratch
   (`python -B`; deterministic), `new` on the part-5 tree; `battery.py --compare OLD NEW --expect new`: PASS with
   part 4's classes (7,968 bitwise, 1,620 rounding with their reasons, the one EXPECTED CHANGE of decision 73), and
   **`--compare PART4 NEW --expect part0`: every key bitwise** (part 5 changes no number; `PART4` from a `git archive
   ff31188e`). The reviewer's own record, `k1/reviewer_tools/r9_record.py`, on `282b46a9` and on the part-5 tree, as
   its header says: a second, independent record.
2. **The tally of the suite against the tree before K1.** The `-v` suite of part 5 (gzipped `k1/part5_suite_v.log.gz`);
   `k1/tally.py k0/k0_suite_v.log.gz <part 5> --part=k1` (a new entry of `RENAMED_BY_PART`: the renames of parts 0, 1,
   2, 4 and 5 composed, a rename of a renamed node followed): every node of K0's log present, renamed, rewritten or
   deleted with its subject, each by name and with its part, read off the part tallies (`tally_k0_vs_part0.txt` ...
   `tally_part3_vs_part4.txt`, and part 5's against `k1/part4_suite_v.log.gz`); no node failing; the counts
   (passed, skipped, xfailed, subtests) before and after, the difference explained.
3. **The diff audit over the whole of K1**: `diff_audit.py 282b46a9 --part 0` (the kind and the order, audit (b)) and
   `--part 5` (the lines, audit (a); the weights, audit (c), with the reasons of parts 1 to 4 merged into
   `k1/full_weight_reasons_k1.tsv` and re-keyed to the whole diff by a copy of `part4_reasons.py`): PASS, every STALE or
   unmatched line explained. Its blind spot named: a positional full weight to a metric (part 5's re-based tests pass
   them so) is read by the reviewer from §2's table.
4. **The full gate** (`run_gate.sh --detach -n 2`): the suite, the module doctests, the quickstart, the pages one by
   one, the examples (14, their printed numbers compared with `282b46a9`'s by `r9_examples_compare.py`), Sphinx with
   `-W`; then the slow tier serially (`T3TOOLBOX_SLOW_TESTS=1 ... tests/test_oracle_sweep.py
   tests/backend/test_uniform_curvature.py -p no:cacheprovider`). MemAvailable reported. Sphinx's output deleted after.
5. **The floor.** Every `.py` file K1 changed (`git diff --name-only 282b46a9`) compiles on Python 3.9:
   `/home/nick/miniconda3/envs/tttt/bin/python -m py_compile`, and `ast.parse(..., feature_version=(3, 9))` from the
   3.11 environment. Then the K1-changed test files on `tttt` (Python 3.9, numpy 1.22, jax 0.4.30; no xdist, no optax),
   serially, detached, one file at a time with a time limit: a failure is classified as the environment's (numpy 1.22
   below CI's 1.26, optax absent: run on the 3.11 twin to confirm) or K1's. CI's floor leg is read after the push.
6. **The mutations** of part 5 (`k1/part5_mutations.py`, after `part4_mutations.py`): a re-based test that compared
   nothing (the metric replaced by `r`; the block weight's square dropped; `_taylor_block_weight` multiplying `lead`
   axes too; the frontend re-exporting an old name; `t3toolbox.fitting` losing a new one): each caught.

## 4. What K1 leaves to the later slices (final; the design note's §9 with parts 0 to 4's carry-forwards)

| for | what | source |
|---|---|---|
| K2 | `RaggedOrPacked` (the plan's `PerSite`): the `typ.Any`s of the per-mode objects in two forms (§5); a second, plain alias for objects held in either form (the batch's fields, the engine's arguments): open with the maintainer | note §9; decision of 2026-12-01 |
| K2 | the public full-weight checker (O2: `check_{probe,apply,entries}_full_weight`, a name for the maintainer); until then the batch's `check` uses `jets._check_of_type_of_z` | note §9, O2 |
| K2, K3, K5 | the rule "a size of 1 only on a stack axis" stated twice (the engine's checkers and `jets._check_against_z`): one place when the engine's reading of the forms is rewritten | decision 64 |
| K3 | `check_sample`, `check_data` replaced (`check_data` is `y`'s checker since part 3); the ragged layer takes sequences only (a mode-leading array on a ragged frame passes today where every `N_i` is equal) | note §9 (D1) |
| K4 | the frontend batch (`PackedVectors` members, `pack()`, the refusal of the backend class); `t3toolbox.fitting.LeastSquaresBatch` is the backend class in K1; the comparison of a drawn or validation batch's kind and order kept when `_frontend_draw` is rewritten | note §9; part 0 handover |
| K5 | the forms (the engine packs a ragged `y` / full weight on a uniform frame; `pack_batch` keeps a packed member; `pack_sample`, `pack_if_ragged`, `is_packed`); the engine's masking by selection (today a product: `inf`/`nan` in a packed `y` or full weight's padding reach `f` and `f_resolution`; a float64 `1e200` padding on a float32 frame casts to `inf` before the mask); the per-mode loops and the program-size gate | note §9; part 2 handover 4; part 4 handover (b) |
| K6 | `derivatives_to_taylor`, `taylor_to_derivatives`, `data_block_norms`, `rescale_direction`, `rescale_coordinates` keep `kind`; `jets.py`'s "**``kind`` says**" paragraph and module doctest, `test_jets.TestDerivativeData` touched again | note §9; plan §5 |
| P17 | the translation of the 2026.5.0 form (its `weight=`, `_old_*`); the old-form weighted calls of 5 examples and of `fitting_and_optimization.md:78-87`; the packed old-form probe dataset restored by part 4 (decision 73: no pin before P16 used packed data) | plan §4.4; decision 73 |
| P19 | the narrative pages of §9.8 (the two weights in `fitting_and_optimization.md` §4.6, the glossary, `weighting.md`, `naming_conventions.md`); `ω` undefined in `t3toolbox/fitting.py:7`, `:466`, `backend/geometry.py:492`, `:497`, `:641`, `:1058` and `t3toolbox/optimizers.py:626` (P5-6, P4-6); the upgrade note: of what K1 changed only `flat_draw` was released (2026.5.0: `flat_draw(problem, batch)`; now `flat_draw(batch, batch_size)`) and the old call form's translation; 2026.5.0 had no `jets`, no batch, no oracle, so the four names deleted here are not in it | note §9; §9.4; review r1 (f), (g) |
| K2, K3, K5 | the block weight's rule also stated twice (`sampling_variables._check_block_weight`, `jets._read_block_weight`), beside `y`'s and the full weight's | review r1 (a) |
| K3 or K7 | one exception type for a wrong container across the layer: a tuple given as apply or entries data is a `TypeError` in the metrics, a `ValueError` in `check_data`, `_check_against_z` and the engine | ruling 53; review r1 (b) |
| K2 | the eight texts naming `ut3_operations.unpack_vectors(packed, mode_sizes)` (six in `jets.py`, two of them refusal messages; the translation's two calls, `t3toolbox/optimizers.py:222`, `:243`): the parameter is `unpacking_shape` until K2 moves and renames the function | review r1 (c) |
| K4 | `pack_batch` does not refuse a packed member whose width differs from `N` (P4-8: K4's frontend compares `N`) | review r1 (d) |
| K3 | the engine's checkers read each mode's array (`value[i]`) where its shape suffices | part 2 review r2; review r1 (e) |
| K5 | K0's carry-forwards: the apply and entries cases of `TestKpAtTTSlack` first (ruling 11); the call-site floor (ruling 18): in K0's handover | review r1 (h) |

## 5. The `typ.Any`s K1 leaves in the signatures it touched (decision 77; for the maintainer's audit after K7)

`k1/any_table.py` (every header that differs from `282b46a9`, comments included; `sampling_definitions.py` exempt):
83 on `ff31188e`. Part 5 tightens the 16 that K1 itself wrote where a precise type exists today (annotations only,
`K1_part5_BUILD_NOTES.md` §2 and §5): `_taylor_block_weight` `block_weight` (`typ.Union[NDArray, float]`);
`_read_jet_axes` `array`, `_read_full_weight` `r_X` and `full_X`, `_apply_pair` `r`, `_turned_back` `dual_X`
(`NDArray`); `_turned_back` `block_X`, `full_X` (`typ.Optional[NDArray]`); the `order` of `_probe_pairs`,
`_apply_pair`, `_prepare_derivative_data` (`typ.Tuple[int, ...]`); `_probe_pairs`' return (its triple
`typ.Tuple[NDArray, typ.Optional[NDArray], typ.Optional[NDArray]]`); `sampling_steps._modes`' return (its third
element `typ.Optional[NDArray]`); `_prepare_derivative_data` `y`, `validation` and its return (a `Union` of the two
kinds' types, `typ.Union[typ.Sequence[NDArray], NDArray]`: probe a sequence, apply one array; two kinds, not two
forms). 83 → 67, the count rerun on the built tree. What is left, by class:

| class | where | removed by |
|---|---|---|
| two forms (a tuple of `d` arrays on the ragged layer, one array on the uniform one) | the batch's fields and `__init__` (`sample`, `y`, `full_weight`); `probe_data_metric` `r`, `full_weight`, return; `_probe_pairs` `r`, `full_weight`; the private checkers' `value`; the engine's and `computed_names`' `full_weight`; the steps' `full_weight` | K2's `RaggedOrPacked` where the form is returned; the union alias (open with the maintainer) where it is only held |
| duck-typed by design | `_require_draw` `batch` | none planned |
| predates K1 (its annotation; only the comment or a neighbour changed) | the batch's `data_metric`, `_take_data_space`, `check_data`, `_check_of_type_of_z`, the steps' `value`/`r`/`Jp`/`z`, the engine's `sample`, `y` and return, `flat_draw`, the backend `mc_sgd`/`adam` arguments, the frontend `regularizer`, `frame`, `val_batch`, `start_frame` | the audit after K7 |

## 6. Decisions, and points for the orchestrator

- **P5-1** (§9.3): the transposes' docstrings name `batch.data_metric(r)` first and the kind's metric by name: every
  line gets shorter and nothing is re-filled, where §5's text would have re-filled 22 paragraphs.
- **P5-2** (§9.1.5): `_taylor_weight` folds into `_taylor_block_weight`, its one caller left; bitwise, checked on 30
  tables (orders `()` to `(2, 0, 1)`, lead 0 and 1, float32, float64, int64).
- **P5-3**: tests are re-based before the deletion (§1 step 1), so each re-base runs against the old functions' tree.
- **P5-4**: `TestStructure.test_both_factors_are_required` is moved onto the three metrics, not deleted.
- **P5-5** (§9.7): nothing of `oracle_sweeps/oracle.py` goes: every function has a caller and none calls the library.
- **P5-6, for the orchestrator** (§9.4): `t3toolbox/fitting.py:7` and `:466` write `ω` with no definition; true read as
  `block_weight * full_weight` (the backend defines it so). I recommend leaving them to P19.
- **For the orchestrator, from the first reading of the tree:** nothing K1 was to do is left undone but part 5 itself
  (every row of the plan's §2.4, §4.3, §4.4 and §5 marked K1 is built); no text in `t3toolbox/` or `docs/` names a part
  or a K slice (the P-slice tags such as "(P16)" in `t3toolbox/optimizers.py` and `backend/` predate K1 and are P19's
  sweep); the design note's §2.2 named `test_manifold.py` and `test_aligned_padded_frame_frontend.py` for part 5, but
  neither refers to an old name (the scan), so neither changes.
