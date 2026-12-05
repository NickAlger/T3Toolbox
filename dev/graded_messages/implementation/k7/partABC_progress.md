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
