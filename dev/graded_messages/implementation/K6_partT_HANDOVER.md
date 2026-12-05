# K6 part T: handover (the part T implementer: the conversion, the tree, the evidence)

2026-12-04, on `k6-wip` (part A committed as `25b8ef96`, decision 166; part T's scratch build accepted, decision 165).
Part T is in the working tree, uncommitted: **12 files under `tests/`, two pages (`docs/fitting_and_optimization.md`,
`docs/numerical_contracts.md`) and six examples; nothing under `t3toolbox/`.** The conversion: `k6/steps/stepT_*.py`
(12 steps, with `_edit.py`); the working record, with the 34-site table and every choice: `k6/partT_progress.md`; the
records: `k6/partT_records/` and `k6/partT_suite_v.log.gz`. Scratch: `scratchpad/k6_partT/`.

**How part T is made, and how to make it again.** From part A's commit `25b8ef96` (`HEAD` is `0901c469`, whose
`t3toolbox/`, `tests/`, `docs/`, `examples/` equal it: `git diff --stat 25b8ef96 HEAD -- t3toolbox tests docs
examples` is empty):

    cd dev/graded_messages/implementation/k6/steps
    BASE=25b8ef96 TREE=<dir> ./remake.sh T_derivative_data T_sweep_models T_block_sums T_data_preparation \
        T_dispatch T_frontend_sampling T_jets T_optimizers_frontend T_sampling_typed T_type_laws T_jax_absent \
        T_pages_examples

(the same tree as `BASE=984732a4 ... A1 A2 A3 A4_tests` followed by the twelve: checked). On the working tree the same
steps ran in that order with the repository's root; then `diff -r` of the working tree's `t3toolbox/`, `tests/`,
`docs/`, `examples/` against the remade copy: **identical** (the other sessions' untracked files, `docs/_build`,
`docs/_static`, and `docs/make.bat`, which the checkout holds with CRLF and `git archive` with LF, unmodified for
git, aside). `remake.sh`'s comment for part T says this; no other part's line changed. Every step asserts each
replacement once and refuses a new line over 120 columns (none accepted).

## 1. What part T changed, file by file

The rule (decision 163; note §5.2): a literal kind becomes the kind-first name; a kind passed as a variable reads the
function from a dict keyed by the kind, at the call where it fits in 120 columns, else once for the module beside the
module's own constants (or once in the method where the module imports `jets` and `prep` locally).

| file | calls converted (literal / variable) | how the variable ones read the function | left (§3) |
|---|---|---|---|
| `tests/_derivative_data.py` | 0 / 1 (`_scale`, shared by the derivative fits of ten modules) | a dict at the call | - |
| `tests/oracle_sweeps/sweep_models.py` | 0 / 1 | a dict at the call, keyed by the file's own `'probe' if kind.startswith('probe') else 'apply'` | - |
| `tests/test_block_sums.py` | 0 / 1 | `entries_data_block_norms(y) if kind == 'entries' else {...}[kind](order, y)` at the call | - |
| `tests/test_data_preparation.py` | 21 / 9 | module dicts `BLOCK_NORMS`, `RESCALE_DIRECTION`, `RESCALE_COORDINATES`, `FRONTEND_RESCALE_COORDINATES` (entries norms as in `test_block_sums`) | 12 |
| `tests/test_dispatch.py` | 12 / 8 | five dicts made once in `_jets_and_preparation_cases` (it imports `jets`, `prep` locally); two dicts at the call in `test_the_frontend_rescale_coordinates_under_jit`; case names (the `subTest` labels) unchanged | 2 |
| `tests/test_frontend_sampling.py` | 0 / 2 | module dict `TO_DERIVATIVES`, beside its `MODULES` | - |
| `tests/test_jets.py` | 10 / 6 | module dicts `TO_TAYLOR`, `TO_DERIVATIVES`; in `test_slot_by_slot_and_the_round_trip` two local dicts that add the entries kind's today's call | 1, and the entries entries of 3 converted sites |
| `tests/test_optimizers_frontend.py` | 1 / 0 (`fitting.probe_taylor_to_derivatives` in `_fit_body`, which must not name `backend`: it does not) | - | - |
| `tests/test_sampling_typed.py` | 0 / 4 | module dicts `TO_TAYLOR`, `TO_DERIVATIVES`, `BLOCK_NORMS`, beside its `BACKEND` | - |
| `tests/test_type_laws.py` | 0 / 2 | module dicts `RESCALE_DIRECTION`, `RESCALE_COORDINATES`, beside its `ORDERS` | - |
| `tests/test_jax_absent.py` (two subprocess scripts, outside the `ast` scan) | the six lines | the probe converter in the requests script; in `_JETS_SCRIPT` dicts at the call, the round trip split `if kind == 'entries':` today's line, `else:` the kind-first pair | the entries branch (2 calls) |
| six examples | 15 calls and 6 imports; the 7 docstring and comment lines that name the converter (decision 165, prose §4; the two comments split after "the data's", 122 columns otherwise); four calls on lines already over 120 columns wrapped after the converter's parenthesis | - | - |
| `docs/fitting_and_optimization.md` | the setup block's helper keeps its `kind` and reads a two-entry table (prose §4) | - | - |
| `docs/numerical_contracts.md` | one line, the probe converter | - | - |

Of the 93 `ast` calls of the scan (`k6/sites_533168b7.txt`), part T converts 78 and leaves 15; of the 34 that pass the
kind as a variable, all 34 are converted, the three in `test_slot_by_slot_and_the_round_trip` keeping today's call for
the entries case only, inside their dicts (two new call lines). So 17 old-name calls remain in the tests (§3).

## 2. The 34 variable-kind sites

The table, with the kinds the variable takes at each site and the function each maps to, is `k6/partT_progress.md`
§"The 34 variable-kind sites" (line numbers of part A's tree). In short: every site takes probe and apply; the entries
kind also reaches `test_block_sums:308`, `test_data_preparation:112` and `:123` (to `entries_data_block_norms(y)`) and
`test_jets:515-517` (today's call, no successor); at `sweep_models:168` the key is the file's own expression
(`probe_derivatives` to probe; `apply_derivatives` and `entries_derivatives` to apply, as today); at
`_derivative_data:41` the entries kind arrives as apply at the one-hot jet (`_jet`). Each mapping is shown right by
the value witness (§4).

## 3. Every old-name call left, with its node and reason (part R's)

On the working tree (`k6_sites.py .`, record `partT_records/sites_worktree.txt` §A, identical to the scratch T's), the
old names are called in the tests only here:

| line | node | why left |
|---|---|---|
| `test_data_preparation.py:135` | `TestEqualizing::test_the_block_norms_are_the_norms_of_the_blocks` | `'probe_derivatives'`: today's unknown kind |
| `:137` | the same | the entries kind given jets |
| `:271` | `TestRescaleDirection::test_no_jets_entries_an_unknown_kind_and_an_integer_order_raise` | the entries kind refused |
| `:273` | the same | `'apply_derivatives'`: unknown kind |
| `:404` | `TestRescaleCoordinates::test_the_backend_functions_do_not_check_scales` | a short `s[:2]`, which the kind-first faces count (part A's S2) |
| `:448` | `TestRescaleCoordinates::test_the_frontend_rescale_coordinates_checks_the_scales_and_gives_the_backend_s_numbers` | the backend's loop over `s[:2]` and a length-1 scale |
| `:454`, `:456` | the same | the entries kind; `'probes'` |
| `:504`, `:506`, `:508` | `TestRescaleCoordinates::test_entries_an_unknown_kind_and_an_integer_order_raise` | the entries kind; `'probes'`; the entries kind with jets |
| `:512` | the same | the frontend's integer-order row: the frontend probe face refuses this `y`'s form before the backend reads the order (other words) |
| `test_dispatch.py:567`, `:568` | `TestDispatch::test_jit_jets_and_data_preparation` | the two "a packed probe array" cases of the converters (F7's acceptance, pinned) |
| `test_jets.py:514`, `:515` | `TestDerivativeData::test_slot_by_slot_and_the_round_trip` | the entries cases of `CASES` (no successor; decision 163 (2)): today's call in the two dicts' `entries` entry; the old function runs and its result is asserted as before |
| `test_jets.py:573` | `TestDerivativeData::test_the_dtype_is_kept_and_an_unknown_kind_raises` | `'probe_derivatives'`: unknown kind |

And outside the scan, `test_jax_absent.py`'s `_JETS_SCRIPT` (node `test_jets_the_checkers_and_data_preparation_run_without_jax`):
the entries branch of the round trip, two calls. Every other node is free of the old names; the examples and the
pages call none. Inside part R's nodes the other calls are converted where the new face reaches the same check or
computation (the norms loop; the integer-order and no-jets rows of the backend; the dtype rows; the frontend test's
loop over kinds, its widths row and its checker's mock).

## 4. The evidence

| check | command | result |
|---|---|---|
| **the suite, working tree** | `PYTHONPATH=$PWD python -B -m pytest tests/ -v -n 2 -p no:cacheprovider` (detached; 15:25-16:10 CT) | **2,055 passed, 7 skipped, 1 xfailed, 95,790 subtests, 0 failed** (45:13); log `k6/partT_suite_v.log.gz` |
| tally against part A's log | `k1/tally.py` (outcome, subtest count; on the unzipped logs); `partT_records/tools/label_tally.py` (outcome and the multiset of subtest labels) against `k6/partA_suite_v.log.gz` | 2,063 nodes each; **0 differ** by both (`partT_records/tally_partA_vs_partT_suite.txt`) |
| the gate's other steps, working tree | `run_gate.sh --detach -l <dir> doctest-modules doctest-quickstart doctest-pages examples sphinx` (16:12-16:52 CT; python 3.11.15, numpy 2.4.6, jax 0.10.2) | **doctest-modules PASS 355 passed; quickstart PASS; pages PASS 48 files, 0 failures; examples PASS 14, 0 failed** (the six part T touches: `fit_hilbert_from_apply_derivatives` 23.9 s, `_flat` 17.8, `_topt` 16.8, `fit_hilbert_uniform_probe_derivatives_newton_cg` 10.2, `fit_probe_display` 2.1, `fit_shared_factors_jetted_probes` 497.6); **Sphinx `-W` PASS, 0 warning/error lines**; its `sphinx_html` and `sphinx_doctrees` deleted; logs `partT_records/gate_logs.tgz` |
| **the floor** (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30; no xdist, no subtest reporting), working tree, one file at a time | `partT_records/tools/run_floor.sh` (16:54-17:35 CT) | `test_block_sums` 4 passed; `test_data_preparation` 40; `test_frontend_sampling` 12; `test_jets` 31; `test_sampling_typed` 15; `test_type_laws` 10; `test_jax_absent` 5; `test_optimizers_frontend` 67; `test_oracle_sweep -k TestO2ModelOracleSweep` 1; `test_dispatch` (last) 114 passed, 1 skipped (33:17); **0 failed**; the node counts are the main environment's (part A's floor record: `test_data_preparation` 40, `test_jets` 31); logs `partT_records/floor_logs.tgz` |
| the scan | `python3 -B k6/k6_sites.py .` | the 17 calls of §3 only, in tests; none in examples or pages (module doctests: part R's texts) |
| **the value witness** (light runs, scratch copies; part A's tree, then part T's) | `partT_records/tools/run_pair.sh LABEL FILE` (the plugin `k6T_witness.py`) | 13 runs, **0 nodes differ**; 3,553 calls recorded, 3,207 of them a call of today's name on A and of the kind-first name on T (table below) |
| the witness, validated | three planted conversions on a copy | all three caught, one of them silent in the test (§4.1) |
| the `ast` diff | `partT_records/tools/ast_diff.py A T <the 11 test files>` | **identical after normalizing** (`partT_records/ast_diff.txt`, §4.2) |
| the pages, scratch | `python -m doctest` on A and T | `fitting_and_optimization.md` 114 and 115 examples (the table line), all passed; `numerical_contracts.md` 26 and 26 |
| the examples, scratch | `partT_records/tools/run_examples.sh` (after decision 165) | the six rc 0 on both, the same but for the seconds (three byte for byte); `partT_records/examples_r1_decision165.tgz` |

### 4.1 The value witness

`k6T_witness.py` (a pytest plugin, `-p k6T_witness`) wraps today's five functions, their eleven backend successors and
the frontend's three `rescale_coordinates` (in `jets`, `data_preparation` and `fitting`, re-exports kept the same
object) and records per test node every call: a canonical name (today's `f(kind, ...)` as `<kind>_f`, the entries
norms' `()` dropped; the frontend's with a `frontend:` prefix), a hash of the arguments without the kind (container
types, module, dtype, shape, bytes; a tracer by shape and dtype) and of the result (a raise by its type), and whether
the old or the new function ran. The global RNGs are seeded per node id on both sides. Per node the two sequences
must be equal.

| run (alone, single process) | A = T: passed, subtests | nodes same / differ | calls: old -> new, old -> old, new -> new |
|---|---|---|---|
| `test_data_preparation.py` | 40, 452 | 25 / 0 | 227, 14, 400 |
| `test_jets.py` | 31, 305 | 11 / 0 | 138, 13, 264 |
| `test_block_sums.py` | 4, 225 | 1 / 0 | 7, 0, 0 |
| `test_sampling_typed.py` | 15, 578 | 3 / 0 | 100 |
| `test_frontend_sampling.py` | 12, 146 | 1 / 0 | 16 |
| `test_type_laws.py` | 10, 49 | 2 / 0 | 12 |
| `test_optimizers_frontend.py` | 67, 156 | 9 / 0 | 9 |
| `test_dispatch.py -k` the four tests part T changes | 4, 312 | 4 / 0 | 317, 32, 0 |
| `test_oracle_sweep.py -k TestO2ModelOracleSweep` (`sweep_models`, and `_scale`) | 1 | 1 / 0 | 1,632 |
| `test_uniform_probing.py` (`_scale`, probe and apply, ragged and packed) | 35, 418 | 17 / 0 | 355 |
| `test_manifold.py` | 57, 166 | 1 / 0 | 9 |
| `test_tucker_tensor_train.py` | 81, 24,225 | 2 / 0 | 7 |
| `test_jax_absent.py` (subprocesses: no witness) | 5 | - | - |

**Validated** on a copy of T with three wrong conversions planted: the entries norms sent to
`apply_data_block_norms((), y)` in `test_block_sums` (the test passes, the values being equal: the witness catches the
name); the frontend's dict pointed at the backend functions (6 failures; caught); `test_type_laws`' coordinates dict
with its keys swapped (1 failure; caught). Records: `partT_records/runs_and_examples.tgz`.

### 4.2 The `ast` diff

Both trees' ASTs normalized: today's `f(kind, *rest)` and a kind-first call or dict-read call both become
`K6(<the arguments without the kind>)` (the entries norms' `()` dropped); `entries_data_block_norms(y) if kind ==
'entries' else D[kind](order, y)` folds to `K6(order, y)`; the dict assignments are dropped; the jax-absent script is
parsed from its string and its one `if kind == 'entries':` split folded. The eleven test files are then identical to
part A's: every changed node is a call (its function, its arguments but the kind) or a dict of the kind-first
functions, and the one entries split.

## 5. Choices and departures

- Dicts: at the call where they fit, once per module beside the module's constants otherwise (all within 120 columns).
- Inside part R's nodes: converted where the new face reaches the same check or computation; left as §3 says.
- The entries kind's converters in loops (no successor): today's call kept for that case, not an identity stand-in
  (decision 163 (2)).
- The examples' seven docstring and comment lines renamed (decision 165); the comment split after "the data's" (the
  prose's text would be 122 columns).
- Not touched: the tests' docstrings and comments that name the old functions (part R's, decision 165).

## 6. Left to part R, by name

1. The 17 calls of §3 and the jax-absent script's entries branch, with their subjects (the note's part R table;
   `test_slot_by_slot_and_the_round_trip`'s entries cases go, note §5.1 item 2).
2. The tests' docstrings and comments that name the old functions (`partT_records/sites_worktree.txt` §D: e.g.
   `_derivative_data`'s module docstring, `TestDerivativeData`'s docstrings, `test_sampling_typed`'s and
   `test_type_laws`' docstrings, `test_block_sums`' module docstring, `test_dispatch`'s
   `test_the_frontend_rescale_coordinates_under_jit` docstring, the `test_data_preparation` frontend test's docstring).
3. The fold of part A's value tests into the converted classes (decision 164; `K6_partA_HANDOVER.md` §5): the
   converted tests now call the same kind-first functions as part A's `TestTheKindFirstConverters` and
   `TestTheKindFirstFunctions`.
4. The dicts part T adds stay valid after R (they name only the kind-first functions), except `test_jets`' two local
   dicts in `test_slot_by_slot_and_the_round_trip`, whose `entries` entry R removes with those cases.
5. The case names of `test_dispatch._jets_and_preparation_cases` (`'derivatives_to_taylor' + tag`, ...) are labels,
   kept by part T's rule; R may rename them with that test.

## 7. Nothing left running; the scratch

Nothing is running (checked 17:36 CT). The working tree holds part T uncommitted (12 test files, two pages, six
examples, `k6/steps/remake.sh`'s comment) and the records; the other sessions' untracked files untouched. The scratch
copies under `scratchpad/k6_partT/` (`A/`, `T/`) can be deleted once part T is committed; every record worth keeping is
in `k6/partT_records/` (the tools, the witness records and logs, the `ast` diff, the scans, the gate's and the floor's
logs, the examples' outputs, the tally) and `k6/partT_suite_v.log.gz`.
