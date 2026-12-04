# K6 part R: progress (the part R implementer, from 2026-12-04 15:25 CT)

Part R is the end state of K6 (`K6_DESIGN_NOTE.md` §7.1 "Part R"). Built on a scratch copy only (part T was going
onto the working tree at the same time); nothing under `t3toolbox/`, `tests/`, `docs/`, `examples/` of the working
tree touched by this part.

## Where things are

- Scratch: `S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partR/`:
  `T/` part T remade (`BASE=25b8ef96`, the twelve T steps); `R/` = T + the R steps; `P/` = T + the designer's
  `proto_edit_R.py` (for the diff); `B/` the library at `984732a4` (battery save); `gen/` the steps as built;
  `tools/` one-off generators. Not durable: what matters is in `k6/steps/` and `k6/partR_records/`.
- **The library steps** (`k6/steps/stepR1_jets.py` ... `stepR7_pages.py`): R1, R2, R4, R5 are the designer's prototype
  functions (`proto_edit_R.py`'s `jets`, `preparation`, `tensors`, `geometry`) copied verbatim by `ast` into the
  step form (`edit`/`cut_def` in memory over `_edit.Files`, each old text asserted once, the 120-column check).
  Additions on top, each marked in its step: **R5** the review's n1 (the member's refusal, the protocol's text and
  the helper's docstring say "a tuple of four elements"); **R3** decision 163 (3) (both frontend faces read the
  sample's members' form before their widths, by a private reader `fitting._sample_widths`; a number in the sample is
  a `ValueError` "`<f>`: sample (mode i) has shape (); an input jet has at least one axis, its mode edge last").
  **R6** (`sampling_steps.py`, the dead copies) and **R7** (the pages) written by hand: R7 replaces whole lines (the
  prototype's old texts ended mid-line and left lines of 121 to 163 columns), the prose's words unchanged, the rest of
  each paragraph re-wrapped; the glossary's row is a table row (accepted long line).
- `diff -r` of `t3toolbox/` against the designer's prototype on the same base: only n1's three places and 163 (3).

## Proven so far (light, one process at a time)

- Steps apply from `25b8ef96` + T; module doctests of the eight changed modules pass (optimizers: 71 passed); pages
  `fitting_and_optimization`, `aligned_padded_frame`, `glossary`, `numerical_contracts`, `entries_apply_probe` pass.
- `refusals.py` (edited: n1's words in `PROTOCOL`; the two F3 rows of decision 163 (3)): **151 of 151**.
- `battery.py save` on `984732a4`, `compare` on R: **5,620 cases, 0 differ**.
- `dead_copies.py T R`: the three removed, `placed` left; the AST equal to the base's with those three dropped.

## The tests (steps written, 15:30 to 15:50 CT)

- `stepR8_tests_data_preparation.py`, `stepR9_tests_jets.py`, `stepR10_tests_texts.py` (test_dispatch, test_jax_absent,
  the decision-165 texts of five files), `stepR11_tests_padded_start.py`. New texts inline in the steps (no
  `new_tests/` file: each is a region replaced by `_edit.between`, a helper added to `_edit.py`, or a `sub`).
- The fold (decision 164): `test_data_preparation.py::TestTheKindFirstFunctions` dissolved into `TestEqualizing`,
  `TestRescaleDirection`, `TestRescaleCoordinates` (its frontend test and counts test moved whole into the last);
  `test_jets.py::TestTheKindFirstConverters` keeps `test_the_refusals` only, its value tests folded into
  `TestDerivativeData` (its dtype test moved whole, renamed `test_the_dtype_of_the_converters_and_...`).
- New classes/tests: `test_jets.py::TestTheCarriedRefusals` (C1 to C8), `TestTheModule::test_the_kind_switched_helpers_are_gone`;
  `test_data_preparation.py::TestTheRaggedOnlyHelpers` gains D1, D2, S2, M4, F3 rows; `test_padded_start.py`: S1
  (`test_the_member_s_return_is_checked`), `test_every_call_passes_timing`, `test_a_member_that_reads_no_seconds`,
  `test_a_member_without_timing_meets_python_s_type_error`.
- `k6/mutants_R.py` written (M8, M8b, M9, M10, M10b, M10c, M11, M13, M14, M17, M20, M21).
- Light proof so far: `test_data_preparation.py` 32 passed, 518 subtests; `test_jets.py` 29 passed, 305 subtests (R).
  Scans: `k6_sites.py R`: section A empty (no call of a deleted name anywhere); by word only the pair-naming prose,
  `test_dispatch`'s subTest labels and local dict names (T's, kept), and the absence tests. `any_count.py B R`: 25
  removed, 5 added (prose §5). Surface and imports (`tools/surface.py`): §7.3 exactly, plus `numbers` (note §1).

## The scratch-copy build proven (16:27 CT)

Remade from scratch (`remake.sh`'s part R command, `BASE=25b8ef96`, the twelve T steps then R1 to R11): identical to
the incrementally built tree. The working tree's `t3toolbox/`, `tests/`, `examples/`, `docs/` (part T, uncommitted, at
16:27) equal the scratch T but for the other sessions' files: the R steps apply to it as they stand.

Records in `k6/partR_records/` (tools in `tools/`: `nodes.sh` a `-v -rA` run of one file, `tally.py` the node and
subtest-label diff, `surface.py`, `gen_steps.py` the one-off that wrote R1, R2, R4, R5 from the prototype):
- every changed test file alone, single process, on T and on R: all green on R. Nodes and labels
  (`labels_T_vs_R.txt`, `labels_dispatch_T_vs_R.txt`): every difference is §5.2's table, the fold (decision 164) or a
  test that loops over a module's `__all__` (`TestPublicNames::test_every_public_name_is_a_function_of_the_module`
  14 -> 11, `test_jets.py::TestTheModule::test_every_public_function_has_a_doctest` 18 -> 16);
  `test_jit_jets_and_data_preparation` 284 -> 276 subtests (the 8 packed-converter cases); `test_frontend_sampling`,
  `test_type_laws`, `test_sampling_typed`, `test_block_sums`, `test_jax_absent` unchanged node for node.
- `mutants_R.txt`: 12 of 12 killed (M8, M8b, M9, M10, M10b, M10c, M11, M13, M14, M17, M20, M21).
- `refusals_R.txt` 151 of 151; `battery_compare_base_vs_R.txt` 5,620 / 0 differ; `dead_copies_T_vs_R.txt`;
  `any_count_R.txt` (25 removed, 5 added); `surface_base_vs_R.txt`; `sites_R.txt` (section A empty).

## Next (after part T's commit; the tree and the machine for the gate)

1. Apply the R steps to the working tree: `cd k6/steps && for k in R1_jets R2_data_preparation R3_fitting R4_tensors
   R5_geometry_optimizers R6_sampling_steps R7_pages R8_tests_data_preparation R9_tests_jets R10_tests_texts
   R11_tests_padded_start; do python3 -B step$k.py /home/nick/repos/T3Toolbox; done` (first check
   `git diff --stat <T's commit> -- t3toolbox tests docs examples` is empty), then `diff -r` against a remade tree.
2. The gate: suite `-v -n 2` (tally against part T's log by node and label: the differences must be those above),
   module doctests, quickstart, pages one by one, examples (six call K6 names), Sphinx `-W`, **the slow tier serially**
   on its three files (`CLAUDE.md`), the floor (`tttt`: the changed test files); then `K6_partR_HANDOVER.md`.
