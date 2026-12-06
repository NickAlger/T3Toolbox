# K6 part A: progress (the part A implementer, 2026-12-04, from 12:20 CT)

Base: `k6-wip` at `984732a4` (the library, tests, docs, examples of `graded-messages` at K5's end).
Scratch: `/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partA/`
(`base` = `BASE=984732a4 remake.sh` with no step; `tree` = the same + the steps; `logs/`).

## The steps (`k6/steps/`)

| step | what | stands |
|---|---|---|
| `_edit.py` | K5's helper, copied | yes |
| `new_code/*.py.txt` | the fragments of `k6/proto/` (prose §2's texts), split by marker, verbatim | yes |
| `stepA1.py` | `jets.py`: readers, core, four converters, `__all__` | yes |
| `stepA2.py` | `data_preparation.py`: imports, seven functions, two readers, `__all__` | yes |
| `stepA3.py` | `fitting.py`: re-exports, `__all__`, the frontend's two | yes |
| `stepA4_tests.py` + `new_tests/*.py.txt` | the pinned lists and the new tests (`partA_jets`, `partA_data_preparation`, `partA_dispatch`) | yes |
| `k6/mutants_A.py` | M1 to M7, M12 (+ M12b, the apply face), M15, M16, M18, M19 (+ M2b, M2 against the module table) | 14 of 14 killed |
| `remake.sh` | `BASE=984732a4 TREE=<dir> ./remake.sh A1 A2 A3 A4_tests` | yes |

Remake: `cd k6/steps && BASE=984732a4 TREE=<dir> ./remake.sh A1 A2 A3 A4_tests`.

## Evidence so far (on `tree` = A1 A2 A3)

- A1 to A3 reproduce `proto_edit.py ROOT A` exactly (`diff -r` of `t3toolbox/`: identical), so prose §2's texts are
  the library's (`make_prose_texts.py` on the prototype = prose §2, checked first).
- Module doctests of `jets`, `data_preparation`, `fitting`: pass (`python -B -m doctest`).
- `battery.py inprocess` on A: 5,620 cases (5,408 numpy, 212 jax), 0 differ, 0 raised (`logs/battery_inprocess_A.txt`).
- `battery.py save` on base, `compare` on A: 5,620 compared, 0 differ (`logs/battery_compare_base_vs_A.txt`).
- `today_verdicts.py` on base and on A: identical (150 lines), and identical to the design's record
  `k6/today_verdicts_533168b7.txt`.

## On `tree` = A1 A2 A3 A4_tests

- `test_jets.py` alone: 31 passed, 305 subtests; `test_data_preparation.py`: 40 passed, 452 subtests;
  `test_import_graph.py`: 10 passed, 54 subtests; `test_dispatch.py -k kind_first`: 4 passed, 182 subtests.
- `refusals.py` on A: 94 of 149 rows pass: every J row, the S2 rows of the new functions, the unchanged D1 rows and
  C4's kept words; the 55 that fail are part R's (C1 to C8, D1's container rows, D2, M4, S1, S2 of
  `t3_unscale_coordinates`) (`logs/refusals_A.txt`).
- Mutants: `python3 -B k6/mutants_A.py TREE PYTHON`: 14 of 14 KILLED (`logs/mutants_A.txt`).
- Surface (`scratch/surface.py`, every module's `__all__` and t3toolbox imports, base vs A): exactly the 22 new names
  (eleven backend, eleven in `fitting`) and the one edge `data_preparation -> contractions`.
- `typ.Any` (`any_count.py base tree`): 0 removed, 4 added (the four private readers' `value`, prose §5).

## On the working tree (2026-12-04)

- Steps A1 A2 A3 A4_tests applied; `diff -r` against the scratch tree: only the other sessions' files.
- Suite `-v -n 2`: 2,055 passed, 7 skipped, 1 xfailed, 95,790 subtests, 0 failed; `k6/partA_suite_v.log.gz`; tally
  vs K5's final: 25 nodes differ, all named in `K6_partA_HANDOVER.md` §3.
- **Not finished at the handback:** the gate without its suite (detached at 13:33 CT, logdir
  `scratchpad/k6_partA/logs/gate`; read with `run_gate.sh wait <logdir>`, then delete its Sphinx output); the floor
  run (`tttt`) of the four touched test files, serially, after it.
