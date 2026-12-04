# K6 part T: progress (the part T implementer, from 2026-12-04 14:03 CT)

Part T converts the call forms of the tests, the six examples and two pages from today's five kind-switched names to
the kind-first names, on part A's library (both exist there). No library file changes; no value, assertion, `subTest`
label or case changes.

## Where things are

- Scratch: `S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partT/`:
  `A/` part A remade; `T/` part A + the T steps; `tools/` (the witness plugin `k6T_witness.py`, `run_pair.sh`,
  `ast_diff.py`); `work/` (scans `sites_A.txt`, `sites_T.txt`; `ast_diff.txt`; `runs/<label>.{A,T}.{log,jsonl}`).
  The scratch folder is not durable: what matters is copied into `k6/partT_records/` at the end.
- Part A remade: `cd k6/steps && BASE=984732a4 TREE=$S/A ./remake.sh A1 A2 A3 A4_tests`; `diff -r` of its
  `t3toolbox/` and `tests/` against the working tree: identical (14:05 CT).
- **Part T: twelve step scripts `k6/steps/stepT_*.py`**, the command in `remake.sh`'s comment:
  `BASE=984732a4 TREE=$S/T ./remake.sh A1 A2 A3 A4_tests T_derivative_data T_sweep_models T_block_sums
  T_data_preparation T_dispatch T_frontend_sampling T_jets T_optimizers_frontend T_sampling_typed T_type_laws
  T_jax_absent T_pages_examples`. Remade from scratch and `diff -r` against the incrementally built tree: identical;
  `t3toolbox/` identical to part A's.

## The rule as applied (decision 163, note §5.2), and the choices made

- A literal kind: the kind-first name.
- A kind passed as a variable: the function read from a dict keyed by the kind. Written at the call where it fits in
  120 columns (`_derivative_data`, `sweep_models`, `test_block_sums`, `test_dispatch`'s frontend-under-jit test, the
  `test_jax_absent` script); otherwise **once for the module** beside the module's own constants
  (`test_data_preparation`: `BLOCK_NORMS`, `RESCALE_DIRECTION`, `RESCALE_COORDINATES`, `FRONTEND_RESCALE_COORDINATES`;
  `test_jets`: `TO_TAYLOR`, `TO_DERIVATIVES`; `test_sampling_typed`: `TO_TAYLOR`, `TO_DERIVATIVES`, `BLOCK_NORMS`, beside
  its `BACKEND`; `test_frontend_sampling`: `TO_DERIVATIVES`, beside its `MODULES`; `test_type_laws`:
  `RESCALE_DIRECTION`, `RESCALE_COORDINATES`), or once in the method where the module has no import of the modules
  (`test_dispatch._jets_and_preparation_cases`, which imports `jets` and `prep` locally: five local dicts).
- The entries kind's norms: `entries_data_block_norms(y)` (no jet shape), written
  `prep.entries_data_block_norms(y) if kind == 'entries' else BLOCK_NORMS[kind](order, y)` where a loop includes
  entries (every such loop gives the entries kind `order = ()`, so the old call's check of it is not these tests'
  subject).
- **The converters in a loop that includes entries (no successor) keep today's call for that case** (decision 163
  (2)): `test_jets.py::TestDerivativeData::test_slot_by_slot_and_the_round_trip` (its two dicts gain
  `entries=lambda order, y: jets.derivatives_to_taylor('entries', order, y)` and the same for
  `taylor_to_derivatives`: today's call, unchanged, for the 4 entries cases of `CASES`, 3 calls each; not an identity
  stand-in: the old function runs and its result is asserted as before), and the `test_jax_absent` script's round
  trip (`if kind == 'entries':` today's line; `else:` the kind-first pair).
- **Inside the nodes of part R's table** (note §5.2) a call is converted unless its subject is today's `kind` argument
  (an unknown kind; the entries kind refused or given jets) or the new face would change what its assertion sees (a
  behaviour part R changes on purpose). Kept on today's form, each with its reason (17 `ast` calls; the line numbers
  are part T's tree):
  - `test_data_preparation.py::TestEqualizing::test_the_block_norms_are_the_norms_of_the_blocks`: `:135`
    `'probe_derivatives'` (unknown kind), `:137` `'entries', (1,)` (the entries kind given jets). Its norms loop and its
    integer-order row (the apply face: the same `_read_order` check and words) are converted.
  - `TestRescaleDirection::test_no_jets_entries_an_unknown_kind_and_an_integer_order_raise`: `:271` entries, `:273`
    `'apply_derivatives'`. Its no-jets and integer-order rows are the apply face's (the same checks and words).
  - `TestRescaleCoordinates::test_the_backend_functions_do_not_check_scales`: `:404` the short `s[:2]` (the faces count
    it: part A's S2; part R's row). Its length-1 scale is the apply face's (still unchecked there).
  - `TestRescaleCoordinates::test_the_frontend_rescale_coordinates_checks_the_scales_and_gives_the_backend_s_numbers`:
    `:448` the backend's loop over `s[:2]` and a length-1 scale (the short list is counted by the faces), `:454`
    entries, `:456` `'probes'`. Its loop over kinds (the wrong scales, the good scales safe and unsafe, the backend
    reference), the widths row and the checker's mock are converted.
  - `TestRescaleCoordinates::test_entries_an_unknown_kind_and_an_integer_order_raise`: `:504` entries, `:506`
    `'probes'`, `:508` entries with `(1,)`, and `:512` the **frontend's** integer-order row (its probe face reads `y`'s
    form before the backend reads the order: a `TypeError` with other words). The backend's integer-order row is the
    probe face's (the order is its first check).
  - `test_dispatch.py::TestDispatch::test_jit_jets_and_data_preparation` (cases built by `_jets_and_preparation_cases`):
    `:567`, `:568`, the "a packed probe array" cases of the two converters (F7's acceptance, pinned; part R makes them
    refusals).
  - `test_jets.py::TestDerivativeData::test_the_dtype_is_kept_and_an_unknown_kind_raises`: `:573`
    `'probe_derivatives'`. Its two dtype rows are the apply face's.
  - `test_jets.py::TestDerivativeData::test_slot_by_slot_and_the_round_trip`: `:514`, `:515`, the entries entries of
    the two dicts (above).
  - Outside the `ast` scan: `test_jax_absent.py`'s `_JETS_SCRIPT`, the entries branch of the round trip (2 calls).
- **Texts not touched:** test docstrings and comments that name today's functions (e.g. `_derivative_data`'s module
  docstring, `test_jets`' `TestDerivativeData` docstrings) are left for part R, which deletes the names (decision 165).
- **The examples' seven docstring and comment lines** that name the converter are renamed in part T (decision 165:
  the prose's §4 governs): the docstrings' ``` ``taylor_to_derivatives`` ``` in five examples (the three apply ones,
  `fit_probe_display`, `fit_hilbert_uniform_probe_derivatives_newton_cg`; the shared-factors example's docstrings do
  not name it), and the comment `# converts by taylor_to_derivatives, ... the data's derivatives_to_taylor)` in the two
  apply examples that have it, both names with `apply_`. Renamed in place that comment line is 122 columns (the
  designer's draft did not check), so it is split after "the data's" (one more comment line in each of the two
  files). After the change no example names an old function anywhere.
- **Long lines:** the steps wrap every converted line that would pass 120 columns, in the file's manner (hanging
  continuation); `_edit.py`'s check passes with no accepted long line. Four example lines were already over 120
  (the train/validation misfits in the two probe examples): wrapped after the converter's parenthesis.

## The 34 variable-kind sites (line numbers of part A's tree; scan `k6_sites.py`)

| # | site (A) | node | kinds the variable takes there | the function each maps to on T |
|---|---|---|---|---|
| 1 | `_derivative_data.py:41` `taylor_to_derivatives` | `_scale` (via `forward`, `tangent_transpose`, `corewise_transpose`; `kind` = the merged method, `_jet`) | probe; apply (the entries kind arrives as apply at the one-hot jet) | probe -> `jets.probe_taylor_to_derivatives`; apply -> `jets.apply_taylor_to_derivatives` |
| 2 | `oracle_sweeps/sweep_models.py:168` `taylor_to_derivatives` | `run_case`, under `kind.endswith('_derivatives')` | the key `'probe' if kind.startswith('probe') else 'apply'`: probe_derivatives -> probe; apply_derivatives, entries_derivatives -> apply (as today) | probe -> `jets.probe_taylor_to_derivatives`; apply -> `jets.apply_taylor_to_derivatives` |
| 3 | `test_block_sums.py:308` `data_block_norms` | `TestNoWeight::test_none_ones_and_blocks_of_ones_are_the_sum_of_squares` | probe, apply (orders (), (2,), (1, 1)); entries (order ()) | probe -> `probe_data_block_norms`; apply -> `apply_data_block_norms`; entries -> `entries_data_block_norms(y)` |
| 4 | `test_data_preparation.py:112` `data_block_norms` | `TestEqualizing::test_the_block_norms_have_the_block_shape` | probe, apply (4 jet shapes); entries (()) | `BLOCK_NORMS`: probe -> `probe_data_block_norms`, apply -> `apply_data_block_norms`; entries -> `entries_data_block_norms(y)` |
| 5 | `test_data_preparation.py:123` `data_block_norms` | `TestEqualizing::test_the_block_norms_are_the_norms_of_the_blocks` (R's node; its norms part T's) | probe, apply; entries (()) | as 4 |
| 6 | `test_data_preparation.py:215` `rescale_direction` | `TestRescaleDirection::test_the_rescaled_data_are_the_data_of_the_same_tensor` | probe, apply | `RESCALE_DIRECTION`: probe -> `probe_rescale_direction`, apply -> `apply_rescale_direction` |
| 7 | `test_data_preparation.py:298` `rescale_coordinates` | `TestRescaleCoordinates::test_the_rescaled_data_are_the_data_of_the_tensor_in_the_new_coordinates` | probe, apply | `RESCALE_COORDINATES`: probe -> `prep.probe_rescale_coordinates`, apply -> `prep.apply_rescale_coordinates` |
| 8-11 | `test_data_preparation.py:423`, `:426`, `:427`, `:430` `fitting.rescale_coordinates` | `TestRescaleCoordinates::test_the_frontend_rescale_coordinates_checks_the_scales_and_gives_the_backend_s_numbers` (R's node) | probe, apply | `FRONTEND_RESCALE_COORDINATES`: probe -> `fitting.probe_rescale_coordinates`, apply -> `fitting.apply_rescale_coordinates` (the frontend's own) |
| 12 | `test_data_preparation.py:433` `prep.rescale_coordinates` | the same node (the backend reference) | probe, apply | `RESCALE_COORDINATES` (the backend's) |
| 13 | `test_dispatch.py:539` `derivatives_to_taylor` | `_jets_and_preparation_cases` -> `test_jit_jets_and_data_preparation` | `kind=label`: probe, apply (orders (3,), (1, 2)) | `to_taylor`: probe -> `jets.probe_derivatives_to_taylor`, apply -> `jets.apply_derivatives_to_taylor` |
| 14 | `test_dispatch.py:540` `taylor_to_derivatives` | the same | probe, apply | `to_derivatives`: probe -> `jets.probe_taylor_to_derivatives`, apply -> `jets.apply_taylor_to_derivatives` |
| 15 | `test_dispatch.py:541` `data_block_norms` | the same | probe, apply | `block_norms`: probe -> `prep.probe_data_block_norms`, apply -> `prep.apply_data_block_norms` |
| 16, 17 | `test_dispatch.py:544`, `:546` `rescale_direction` | the same (a number; the length an array) | probe, apply | `rescale_direction`: probe -> `prep.probe_rescale_direction`, apply -> `prep.apply_rescale_direction` |
| 18 | `test_dispatch.py:549` `rescale_coordinates` | the same | probe, apply | `rescale_coordinates`: probe -> `prep.probe_rescale_coordinates`, apply -> `prep.apply_rescale_coordinates` |
| 19 | `test_dispatch.py:803` `fitting.rescale_coordinates` | `test_the_frontend_rescale_coordinates_under_jit` | probe, apply | at the call: probe -> `fitting.probe_rescale_coordinates`, apply -> `fitting.apply_rescale_coordinates` |
| 20 | `test_dispatch.py:804` `prep.rescale_coordinates` | the same (the reference) | probe, apply | at the call: probe -> `prep.probe_rescale_coordinates`, apply -> `prep.apply_rescale_coordinates` |
| 21, 22 | `test_frontend_sampling.py:380`, `:383` `taylor_to_derivatives` | `TestTheDerivativeConversion::test_against_an_exact_polynomial_derivative` | probe, apply | `TO_DERIVATIVES`: probe -> `jets.probe_taylor_to_derivatives`, apply -> `jets.apply_taylor_to_derivatives` |
| 23-25 | `test_jets.py:477`, `:478`, `:479` | `TestDerivativeData::test_against_mixed_partial_derivatives_of_a_polynomial_in_two_variables` | apply, probe | `TO_DERIVATIVES` (477, 479), `TO_TAYLOR` (478): probe -> `probe_*`, apply -> `apply_*` |
| 26-28 | `test_jets.py:515`, `:516`, `:517` | `TestDerivativeData::test_slot_by_slot_and_the_round_trip` | probe, apply (4 jet shapes x 4 stacks); entries (() x 4 stacks) | `to_taylor` / `to_derivatives` = `TO_TAYLOR` / `TO_DERIVATIVES` plus `entries`: today's `derivatives_to_taylor('entries', ...)` / `taylor_to_derivatives('entries', ...)` (no successor) |
| 29, 30 | `test_sampling_typed.py:268`, `:269` | `TestTheHelpers::test_the_taylor_converters` | probe, apply | `TO_TAYLOR`, `TO_DERIVATIVES` |
| 31 | `test_sampling_typed.py:301` | `TestTheHelpers::test_the_block_weight_converter_and_the_prepare_functions` | probe, apply | `TO_DERIVATIVES` |
| 32 | `test_sampling_typed.py:319` | `TestTheHelpers::test_block_norms_equalizing_and_the_recipe` | probe, apply | `BLOCK_NORMS`: probe -> `prep.probe_data_block_norms`, apply -> `prep.apply_data_block_norms` |
| 33 | `test_type_laws.py:128` | `TestRescalings::test_rescale_direction_is_the_jet_law` | probe, apply | `RESCALE_DIRECTION` |
| 34 | `test_type_laws.py:143` | `TestRescalings::test_rescale_coordinates_and_unscale_are_the_input_law` | probe, apply | `RESCALE_COORDINATES` (the backend's) |

Each mapping is shown right by the value witness (below): on every call, part A's tree and part T's record the same
canonical kind-and-function name, the same arguments and the same result.

## The light proof (scratch copies; each file alone, single process, witness on; part A's tree, then part T's)

Records: `k6/partT_records/` (`runs_and_examples.tgz`: every run's log and witness record, the examples' outputs;
`ast_diff.txt`; `sites_T.txt`, the scan on T; `tools/`: the witness plugin, `run_pair.sh`, `ast_diff.py`,
`run_examples.sh`; the two scripts hard-code the scratch path `S`). Remake a pair: `tools/run_pair.sh LABEL FILE
[pytest args]` with `A/` and `T/` remade under `S`.

| file (run alone) | A: passed, subtests | T: passed, subtests | witness: nodes same / differ; calls (A old -> T new, old -> old, new -> new) |
|---|---|---|---|
| `test_data_preparation.py` | 40, 452 | 40, 452 | 25 / 0; 641 calls (227, 14, 400) |
| `test_jets.py` | 31, 305 | 31, 305 | 11 / 0; 415 (138, 13, 264) |
| `test_block_sums.py` | 4, 225 | 4, 225 | 1 / 0; 7 (7, 0, 0) |
| `test_sampling_typed.py` | 15, 578 | 15, 578 | 3 / 0; 100 (100) |
| `test_frontend_sampling.py` | 12, 146 | 12, 146 | 1 / 0; 16 (16) |
| `test_type_laws.py` | 10, 49 | 10, 49 | 2 / 0; 12 (12) |
| `test_optimizers_frontend.py` | 67, 156 | 67, 156 | 9 / 0; 9 (9) |
| `test_jax_absent.py` (subprocess scripts: no witness) | 5 | 5 | - |
| `test_dispatch.py -k` the four tests T changes (`test_jit_jets_and_data_preparation`, `test_one_dispatch_over_all_the_inputs_of_a_call`, `test_a_numpy_float64_array_with_a_jax_array_when_x64_is_off`, `test_the_frontend_rescale_coordinates_under_jit`) | 4, 312 | 4, 312 | 4 / 0; 349 (317, 32, 0) |
| `test_oracle_sweep.py -k TestO2ModelOracleSweep` (`sweep_models`, and `_scale` through `dd.forward`) | 1 | 1 | 1 / 0; 1,632 (1,632) |
| `_derivative_data._scale`'s users: `test_uniform_probing.py` | 35, 418 | 35, 418 | 17 / 0; 355 (355): probe and apply, ragged and packed |
| `test_manifold.py` | 57, 166 | 57, 166 | 1 / 0; 9 (9) |
| `test_tucker_tensor_train.py` | 81, 24,225 | 81, 24,225 | 2 / 0; 7 (7) |

The `_scale` users not run here (the backend fits and curvature, `test_fitting`, the uniform fitting, the other
`test_dispatch` tests that build derivative problems) are covered by the suite after part A's commit; `_scale`'s two
keys are shown right by the 2,000-odd calls above.

**The witness, validated** on three planted conversions (a copy of T, deleted after): the entries kind's norms sent to
`apply_data_block_norms((), y)` in `test_block_sums` (the test PASSES: the values are equal) is caught (the canonical
name differs); the frontend's dict pointed at the backend's functions in `test_data_preparation` (6 failures; caught);
`test_type_laws`' coordinates dict with its keys swapped (1 failure; caught).

**The `ast` diff** (`tools/ast_diff.py A T <files>`, record `ast_diff.txt`): after normalizing (today's
`f(kind, ...)` and a kind-first call or a dict-read call both to `K6(<the arguments but the kind>)`; the entries
kind's `data_block_norms(..., (), y)` to `K6(y)`; the dict assignments dropped; the `test_jax_absent` script parsed
from its string and its one `if kind == 'entries':` split folded), the eleven converted test files are **identical**
to part A's. So every changed node is a call (its function, its arguments with the kind removed) or a dict of the
kind-first functions, plus the one entries split in the jax-absent script.

**Pages:** `python -m doctest` on both trees: `docs/fitting_and_optimization.md` 114 examples on A, 115 on T (the
table `to_derivatives = {...}` is one more `>>>` line; it prints nothing), all passed; `docs/numerical_contracts.md`
26 and 26, passed. **Examples** (`tools/run_examples.sh`): the six, each rc 0 on both trees, the outputs the same but
for the seconds (`fit_hilbert_uniform_probe_derivatives_newton_cg` and `fit_shared_factors_jetted_probes` byte for
byte), as the designer's record.

**The scan on T** (`k6_sites.py`, `sites_T.txt` §A): outside `t3toolbox/`'s module doctests (part R's texts), the old
names are called only at the 17 test lines listed above, each in a node of part R's table or in the entries cases of
`test_slot_by_slot_and_the_round_trip`; none in the examples or the pages. Plus the jax-absent script's entries
branch (outside the scan).

**After decision 165 (15:08 CT):** `stepT_pages_examples.py` renames the seven docstring and comment lines; part T
remade from `984732a4` (rc 0; `t3toolbox/`, `tests/`, `docs/` unchanged from the earlier T, the examples differing in
those seven lines only, two comments split); no line over 120 columns that was not before. The six examples rerun on
A and T: each rc 0, the same but for the seconds (three byte for byte); record
`partT_records/examples_r1_decision165.tgz`.

**State at 14:55 CT:** the scratch-copy build proven; nothing left running. Not done (waits for the orchestrator's
word after part A's commit): the steps on the working tree, the suite `-v -n 2` tallied against part A's log by node
and subtest label, the gate's examples and pages, the floor, `K6_partT_HANDOVER.md`.

## On the working tree (after part A's commit `25b8ef96`)

Steps applied from `25b8ef96` (`remake.sh`'s comment updated); `diff -r` against the remade copy identical. The suite
`-v -n 2`: 2,055 passed, 7 skipped, 1 xfailed, 95,790 subtests, 0 failed; against part A's log 0 nodes differ (by
count and by label). The gate's other steps all PASS (Sphinx 0 warnings, output deleted). The floor: every file green.
The scan on the tree: the 17 calls only. All in `K6_partT_HANDOVER.md` §4; nothing running (17:36 CT).
