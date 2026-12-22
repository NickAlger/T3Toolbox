# K7 part ABC: progress (the part ABC implementer, from 2026-12-05 05:21 CT)

Base: part D's steps D1 to D11 from `f832a93a` (`remake.sh`; the working tree's changed library and test files are
byte-equal to this base, checked 05:30). Scratch:
`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k7_partABC/`
(`base/` = part D with D11; `built/` = part D + part ABC; `pre_abc/` = `f832a93a` + part ABC only, no part D).
Records: `k7/partABC_records/`.

## The steps (`k7/steps/`)

- `stepABC1_new_test_modules.py`: `tests/_hostile.py` (from `new_tests/hostile.py.txt`) and
  `tests/test_junk_coverage.py` (from `new_tests/junk_coverage.py.txt`), new files, asserted absent before.
- `stepABC2_helpers.py`: `_fits.uniform` / `_fits.frontend_batch` / `_derivative_data._packed` gain `junk=True`
  (docstrings say so); `UniformCase`'s default `'hostile'`; `TestKpAtTTSlack`'s two controls `junk='finite'` in their
  own methods; that class's docstring's "(the case's default)" corrected.
- `stepABC3_page.py`: prose §2.1 to §2.3 verbatim (`new_tests/page_2_{1,2,3}.md.txt`, extracted mechanically).
- `remake.sh`: part ABC's command in a comment of its own (part D's lines unchanged).

## Log

- 05:21 Oriented; base trees made.
- 05:27 The steps apply. Registry on `built/`: 7 passed, 109 subtests (108 + n1's row), 2.5 s; `case_count()` =
  (22, 35, 64, 4). On `pre_abc/` (no part D): exactly the four same-frame rows fail
  (`registry_before_partD.txt`).
- 05:29 `partABC_registry_mutants.sh` (r2's tool adapted + the build's controls; every edit asserted): all 18 door
  mutants killed with the record's counts; finite-core control 0, non-finite 45; junk writer off 45 (record 44: +1,
  n1's row); `_fits.uniform` junk off 3 (record 2: +1, n1's row); each other helper's junk off 1; a new name in
  `ut3_sampling.__all__` / `utv_sampling.__all__` fails; a stale entry fails; a known row with a blank reason fails.
- 05:30 Seed check: 17 of 17 the same in both orders; with the per-test reset removed, 0 of 17.
- 05:31 D11 appeared: base and built remade with it; the registry and the mutants give the same counts. D11 touches
  no registry row (its guard change is for a frame of other widths; its refusal for a number member).
- 05:33 to 06:42 The helper files alone, built then base (`partABC_files_alone.sh`; records `files_alone/`): the 14
  files of the note, `test_oracle_sweep.py` (always-on tier: `o1_uniform` uses `_derivative_data`, `sweep_models`
  `_fits.frontend_batch`; not in the note's list), `test_sampling_typed.py` (`TestTheTwinsWithJunk`, unchanged) and
  `test_dispatch.py` by `-k` (21 tests, review r2's list copied to `dispatch_k.txt`). Every file green on both, the
  same counts, file for file; the only difference is the new `test_junk_coverage.py`. Page doctests: 0 examples, pass.
- **06:42 Scratch-copy proof complete; reported to the orchestrator; waiting for its word** (after part D's commit:
  the steps on the tree, the suite `-v -n 2` and its tally, the gate, the floor, `K7_partABC_HANDOVER.md`).

## Departures from the drafts (each small)

- Registry: n1's Tucker-start row (109 subtests, not 108); the docstring's ``SURFACE`` named as :func:`surface` (no
  such constant); unused imports (`geometry`, `optimizers`, `jets`) and the unused `UM`, `UC` dropped; `Env` restores
  the global `np.random` state after its `randn` draws (it reseeded it for every later test in the process); license
  header in place of the prototype's comment; two lines over 120 columns wrapped.
- `_hostile.py`: license header; docstrings for `junk_like` and `packed_vectors`; `dataclasses` imported at the top.
- Helpers: no measuring log (`K7_HELPER_LOG`); `_fits.uniform`'s member choice written as a table by kind (probe: the
  sample, `y`, the full weight; apply: the sample), the same members as the draft's predicate; the docstrings carry
  prose §3.3's sentence (`_fits.uniform` has none: its module docstring item does).
- `TestKpAtTTSlack`'s docstring said the controls keep finite junk as "the case's default": false once the default is
  hostile; reworded.
- Page: prose §2 copied verbatim but for one dash. The sentence §2.1 carries over from the page ("Garbage includes
  derived containers ... — the exact Hessian's tests") keeps the page's `—` (the orchestrator, 2026-12-05: a carried
  sentence is not changed incidentally); the new text keeps the prose's `--`. `new_tests/page_2_1.md.txt` and
  `stepABC3_page.py`'s docstring say so; `prose_edits.md` (the design record) is left as it is. Remade 06:50: the
  registry 7 passed, 109 subtests; the page's doctest run passes (no examples).

## For the handover's gate list

- `tests/test_oracle_sweep.py` uses two of the helpers (`_derivative_data` through `o1_uniform`,
  `_fits.frontend_batch` through `sweep_models`), so the slow tier on its three files is part of part ABC's gate.
- The handover names the registry's `Env` restoring the global random state it had reseeded.

## The working-tree phase (from 07:40 CT; part D committed as `8293413d`, D12 included)

- 07:42 `git diff --stat 8293413d -- t3toolbox tests docs examples` empty; ABC1 to ABC3 applied to the working tree;
  `diff -r` against a remake from `8293413d` empty but for `docs/_build`, `docs/_static`, `docs/make.bat`'s line
  endings and the other sessions' files; `diff -r` of `t3toolbox/` against `8293413d`: empty.
- 07:45 to 08:19 **The suite** `pytest tests/ -v -n 2 -p no:cacheprovider` (before ABC4): **2073 passed, 7 skipped,
  1 xfailed, 1 warning, 96,163 subtests passed, 0 failed** (34:00; `partABC_records/suite_v.log.gz`). Against part D's
  log (2066 passed, 96,054 subtests): by node (`tally_partD_vs_partABC.txt`) 7 nodes differ, all new
  (`test_junk_coverage.py`'s 7 tests, 109 subtests); by label (`label_tally_partD_vs_partABC.txt`) one more node,
  `test_sampling_uniform.py::TestEquivalence::test_the_maximal_case_of_each_kind`: the same 103 subtests, all passed,
  each label gaining `junk="'hostile'"` (its comparator labels the junk kind when it is not `'finite'`,
  `test_sampling_uniform.py:310`; the case takes `UniformCase`'s default, now hostile). Nothing else moved.
- 08:20 **ABC4** (decision 186; `stepABC4_given_frames_and_exactness.py`): rows for `local_model(frame=)` and
  `newton_cg(start_frame=)` with a junk-padded frame (both hold); `run_case` asserts every row compares an array;
  the page's sentence on the outputs' padding made exact (`prose_edits.md` §2.2 marked as changed after the
  sign-off). Built on a copy from `8293413d`, applied to the tree, `diff -r` clean. Registry: 7 passed, 111
  subtests, 1.8 s; `case_count()` = (22, 36, 66, 4); floor (`tttt`): 7 passed; the page's doctest run passes.
  Mutants rerun (`registry_mutants.tsv`): every count as before or higher (the two new rows also catch `y`, `w`,
  `D`, `L`, `R`, the product); the new `leaves_empty` (a packed result compares nothing) fails 6 rows with "the row
  compares no array". The suite's log predates ABC4; ABC4's rows are counted by the registry's own run.
- 08:25 to 10:02 The gate and the evidence, one heavy run at a time: the slow tier PASS (85 passed, 28,831 subtests,
  part D's count); doctest-modules 349, quickstart, examples 14: PASS (tree); doctest-pages 47 files, Sphinx `-W` 0
  warnings: PASS (copy from `8293413d` + ABC1-ABC4; the page read as rendered; html and doctrees deleted); the floor
  (`partABC_floor.sh`): all green, `test_dispatch.py` whole 114 passed, 1 skipped; the seed check 17/17, counter
  mutant 0/17. **`K7_partABC_HANDOVER.md` written.** Nothing left running.
