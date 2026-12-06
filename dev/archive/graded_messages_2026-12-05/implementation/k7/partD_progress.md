# K7 part D: progress (the part D implementer, from 2026-12-05 05:00 CT)

Base: `k7-wip` head `f832a93a` (library, tests, docs, examples = `126b2b90` = K6's end). Scratch:
`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k7_partD/`
(`built/` = all steps; `base/` = base library + the test steps; `lib/`, `proto/` = proto_lib tree; `mut/`).

## What stands

- **05:19 The scratch-copy proof is complete** (records in `k7/partD_records/`):
  - the ten steps apply from `f832a93a` (`remake.sh`, below);
  - library vs a `proto_lib.py` tree: `lib_vs_proto.diff`, prose-only texts plus E7/E8/E9 (prose §1.2-1.3, not in the
    prototype); G-3's affine_jet sentence is its own paragraph here (the prototype joined it to a line end);
  - the four evidence scripts reproduce `g1_check_r2_tD`, `store_refusals_lib`, `members_r2_tD`, `s4_fixes_lib`
    exactly (`evidence/`);
  - module doctests of the six changed modules: 65 passed;
  - the six changed test files each alone, green (`files_alone/`); the new rows red on the base library;
  - no value moves: `k7/battery_D.py` (K6's battery's kind-first calls + engine/oracle/local-model cases), 5,657 cases,
    0 differ, 0 raised (`battery_D_base_vs_built.txt`);
  - `k7/mutants_D.py`: 22 mutants, 22 killed, the unmutated tree passing (`mutants_D.txt`).
- 05:2x The orchestrator accepted the proof and ruled step D11 (decision 182): the guard compares masks only once the
  supercores' shapes agree (a frame padded wider keeps "different core shapes"); the reader refuses a number member
  (engine's words) so the oracle's own sums refuse it too. The first suite run was stopped.
- D11 built and re-proved on `d11/` (records `partD_records/d11/`): G-1 and F6 tests green; `members_today.py`
  extended with a number and a 0-d array (base: the sums-only query RUNS on both; D11: the engine's ValueError);
  g1_check / store_refusals / s4_fixes still the records; doctests 65; test_fitting and test_ragged_sequences alone
  green; battery 5,657 / 0 differ; mutants 24 / 24 killed (`partD_records/mutants_D.txt`, D11a, D11b added).
  A generator as a store: ran in four readers before (and the ragged engine's `z`), refused now
  (`partD_records/d11/generator_store.txt`).
- D1-D11 applied to the WORKING TREE; `diff -r` against `d11/`: none (but the other sessions' files, `docs/_build`,
  `docs/_static`, and `docs/make.bat`'s line endings from `git archive`).
- The suite `-v -n 2` started on the working tree (log: scratch `suite_v.log`; to be gzipped to
  `partD_records/suite_v.log.gz`).
- DONE (07:10): suite 2066 passed / 0 failed, 23 nodes differ, all named; gate on the tree (modules 349, quickstart,
  examples 14) and on a copy (pages 47, Sphinx -W 0 warnings); floor (six files) green; slow tier 85 passed;
  surface: no `__all__` change, one import edge (fitting -> backend.ufv_masking). `K7_partD_HANDOVER.md` written;
  carryover entry added. Scratch trees deleted; nothing running.

## The steps (`k7/steps/`)

- `stepD1_fitting.py` (G-1; F5 frontend `_sample_widths`; two Raises), `stepD2_sampling_variables.py` (F1-F4,
  E7, E8/E9, F6, the engine's Raises, docstrings), `stepD3_jets_data_preparation.py` (`_require_sample_members`, its
  four backend calls, Raises; S4; G-3 affine_jet), `stepD4_texts.py` (G-3 data_metric; m3 corewise_equal docstrings).
- Tests: `stepD5_tests_ragged_sequences.py` (F1-F4 replacing K5's pinned test; jax/tracer store; E7; E8/E9 words and
  the widths test; F6 class), `stepD6_tests_jets.py` (C3/C4c/C8 rows; S4 hostile fixes), `stepD7_tests_data_preparation.py`
  (F5/F5b/F5c rows), `stepD8_tests_fitting.py` (G-1 class, three modes), `stepD9_tests_sampling_uniform.py` (carried
  cases: bond widths, 'w' dtype, float masks, W=(0,)), `stepD10_tests_packed_frontend.py` (test_pickle). New test texts
  in `k7/steps/new_tests/`.

## Findings / departures so far

- A NUMBER member of a ragged sample runs through the oracle's own sums (`y_block_sumsq`: they read no member's shape;
  `f` refuses it with the shape's ValueError). As before K7; not in the note; the F6 number test excludes that reader.
- Engine Raises: F6's clause written "a member of a ragged sample is not an array" (the prose's noun phrase made a
  clause). `_require_index_members` named with its module. `PackedVectors.corewise_equal`'s return comment says
  "equal stored arrays" like its docstring.

## How to remake

    cd dev/graded_messages/implementation/k7/steps && BASE=f832a93a TREE=<dir> ./remake.sh D1_fitting \
        D2_sampling_variables D3_jets_data_preparation D4_texts D5_tests_ragged_sequences D6_tests_jets \
        D7_tests_data_preparation D8_tests_fitting D9_tests_sampling_uniform D10_tests_packed_frontend \
        D11_shapes_first_and_a_number D12_guard_texts

- 07:2x Step D12 (texts only, the review's minor): the module and `LocalModel` class docstrings of `fitting.py` state
  the guard's structural and numerical parts. Proved on a copy (same AST but the two docstrings; doctests 6 passed),
  applied, `diff -r` empty. Scan results in the handover §7.
