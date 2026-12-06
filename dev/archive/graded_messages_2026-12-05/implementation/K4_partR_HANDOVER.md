# K4 part R: handover (the closer; the steps R1 to R4, R_tests, R_new_tests by the part R builder, R5, R6, R7 and the padded-width fit by the closer)

2026-12-03, on `k4-wip` (`HEAD` `bf3cc21f`; part T is `6af185e5`, part A `b5be7453`). Part R is in the working tree,
uncommitted: **20 files under `t3toolbox/`, `tests/`, `docs/` (1,468 lines added, 512 removed); nothing under
`examples/` or `README.md`.** K4 whole against K3's library `13439805`: 37 files, 3,065 added, 538 removed. Built by
the signed-off texts: `K4_DESIGN_NOTE.md` revision 4 (with D18), `k4/prose_edits.md` (§0 to §6, with the closer's O5
section and as-built notes), rulings `K_ARC_DECISIONS.md` 125 to 135 (and the orchestrator's messages of job 2); the builder's readings and decisions
`K4_partR_BUILD_NOTES.md` §1 to §3 (R-D1 to R-D9), the closer's §4 (C1 to C5) and §5 (R6, R7). Scratch:
`scratchpad/k4_partR_build/` (the builder's), `scratchpad/k4_partR_close/` (job 1's copies `T`, `tree`, `R`; job 2's
logs in `job2/`).

**How part R is made, and how to make it again.** Every change is a script in `k4/steps/`, each taking a tree's root
and asserting each replacement exactly once (the texts read from `k4/prose_edits.md` where the prose has them); a
script writes nothing unless every assertion passed and every new line is within 120 columns. From part T's commit:

    cd dev/graded_messages/implementation/k4/steps
    TREE=<dir> ./remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6  # git archive 6af185e5 (remake.sh's default base)

On the working tree they were run in that order with the repository's root (`python3 -B stepX.py ROOT`). The chains
from part A's commit (`BASE=b5be7453 ./remake.sh T_... R1 ... R6`) and from the commit before it (`BASE=b5be7453^
./remake.sh A1 ... A5 T_... R1 ... R6`) stay available; `remake.sh`'s comment says so. **Checked:** `TREE=<dir> ./remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7` gives `t3toolbox/`, `tests/`,
`examples/` and `docs/` identical to the working tree (`diff -r`; untracked local Sphinx output under `docs/` aside).

## 1. What was built, step by step (against the note and the prose)

- **`R1`, the translation of the 2026.5.0 call form** (`optimizers.py`): the frontend batch (`from t3toolbox.fitting
  import LeastSquaresBatch`); `_old_sample_ragged` (note §3.10, F1, T1, T2): an old packed sample on a uniform start
  unpacked with the point's shape after its width is compared with `x0.N` (T1), refused on a ragged start (T2);
  `_old_fit(..., N)`, `_translate` and `_old_draw(..., N)` pack the batch, the validation batch and each old draw's
  batch at `x0.N`; §4.4's `_old_fit` docstring PAIR.
- **`R2`, where a batch enters; `LocalModel`; the texts** (`fitting.py`, `optimizers.py`, `backend/optimizers.py`):
  `prepare_batch` final (prose §0 E1 to E5; §3's docstring): a backend batch refused (E1), a user's own type passed
  unread with its `check` called, then E5, E2, E3, E4, then the batch's `check` (a packed batch on its members
  unpacked), returning `.data`; `_is_packed` and the paths that packed for the user deleted; the class paragraph (§3,
  with R-D2's full paths); `LocalModel.batch` the frontend batch (packed with the frame's mode sizes), `residual` and
  `jacobian` a `PackedVectors` for the probe kind on a uniform frame (D10, note §3.8); `_setup`, `_frontend_draw`
  (R-D6: the type before the kind), `newton_cg`'s validation batch (likewise), `mc_sgd`'s and `newton_cg`'s texts
  (§4.4); adam's warning and docstrings, frontend and backend (§6, D18).
- **`R3`, the uniform methods take a `PackedVectors` only** (`uniform_tucker_tensor_train.py`, `uniform_manifold.py`,
  `tucker_tensor_train.py`): every per-mode argument through `_require_packed` (U1 to U5: 12 `ww`, 3 probe `c`,
  `scales` with U6), every index through `_require_index_array` (I1 to I3: six methods), apply's and entries' `c`
  through `_require_no_edge` (U7, R-D1: six sites); probe-type results always a `PackedVectors`; §1's signatures,
  §4.1/§4.2's docstrings, the module PAIR (build notes §1.1); `_accept_packed`, `_check_sample` and
  `tucker_tensor_train._as_index` deleted (no caller left: grep, §3).
- **`R4`, the pages:** §5's passage ("On the uniform layer") in `docs/entries_apply_probe.md` (R-D5: four lines over 120
  columns re-wrapped by decision 126's rule; the prose says so); §4.8's two PAIRs (`uniform_equivalence_contract.md`,
  `glossary.md`); §6's three page PAIRs (adam).
- **`R_tests`, the 13 nodes part T left** (`k4/partT_LEFT_FOR_PART_R.txt`), each as its reason says (§2).
- **`R_new_tests`, note §5.1 items 2 (the entries half), 3, 5, 6, 8, 9** in `tests/test_packed_frontend.py` (D11), and
  the closer's `TestAFitAtAPaddedWidth` (part T's review minor 3; §2).
- **`R5`, the design's O5** (the closer; decision 134): the ragged layer given a `PackedVectors` where the ragged form
  of a per-mode object is due names its `.unpack()` (prose §0 rows O5a to O5d; `packing._ragged_refusal_end`, by the
  type's name); the engine reads a held per-mode variable's container on entry on a ragged frame (C4, §4); the
  translation refuses a `PackedVectors` in the old call form (T2's ending, T3, T4; C3); the test class
  `TestARaggedMethodGivenAPackedVectors`.
- **`R6`, the fifth reviewer's Q1 to Q5** (the closer, before the final suite): the old call form on a uniform start
  checks its batch and validation batch with the batch's checker before packing them at `x0.N` (Q1: a malformed call
  refused in the checker's words, as on part T's tree, not in `pack`'s or E3's); the apply and entries Hessians read
  `c` before the directions, as the probe Hessian (Q2); two signature columns (Q3); the opening of
  `uniform_equivalence_contract.md`'s vector I/O section says the backend mirrors and the frontend takes the packed
  form only (Q4); rows for Q1, Q2 and Q5 (an old draw and a validation batch on a start padded wider). Prose §0 records
  the two orders.
- **`R7`, the references that rendered unlinked** (the closer, from reading the built pages): `:py:class:`PackedVectors``
  on the uniform methods' pages written `:py:class:`~.PackedVectors`` (17 places), `LeastSquaresBatch.unpack`'s
  `:py:meth:`pack`` and `LocalModel.batch`'s `:py:class:`LeastSquaresBatch`` with their full paths; the rendered words
  unchanged (R-D2's rule); docstrings only.

## 2. The tests

**The 13 nodes part T left** (`k4/partT_LEFT_FOR_PART_R.txt`), by `stepR_tests.py`, each as its reason says:

| node | what part R did |
|---|---|
| `test_frontend_sampling::TestTheChecks::test_a_malformed_sample_raises` | the uniform rows become U1/U2/I1 rows (`TypeError`, §0's words) and the malformation given in the uniform layer's own form reaching the engine (its words, the M3 rule); the ragged rows stay (64 -> 68 subtests) |
| `::test_entries_takes_no_order_and_converts_a_nested_list` | the uniform pairs become I1's refusal of the list; the ragged pairs stay |
| `::TestEachMethodIsItsBackendFunction::test_the_uniform_classes` | the `ragged` case becomes U1's refusal row; the `packed` case stays |
| `test_data_preparation::TestRescaleCoordinates::test_the_methods_raise_on_scales_of_the_wrong_form` | the uniform rows become U1 (ragged scales), U2, U4, U5, U6; the ragged rows stay (2 -> 6) |
| `backend/test_uniform_fitting::TestUniformSamplingMirror`'s three | replaced by `TestUniformSamplingTakesPackedVectors::test_probe_takes_packed_vectors_and_agrees`, `test_apply_takes_packed_vectors`, `test_probe_derivatives_take_packed_vectors_and_agree` (the new law: a `PackedVectors` in, a `PackedVectors` of the tensor's sizes out, agreeing unpacked with the ragged layer; the old forms are U1/U2 rows) |
| `test_ragged_sequences::TestTheUniformLayer::test_the_frontend_takes_either_form` | renamed `test_the_frontend_takes_one_array`: the tuple and list rows I1's refusal; the array row stays; `()` and a 0-d array their measured words |
| `::test_a_dtype_that_is_not_an_integer_one_is_refused` | the frontend subtest: a packed frontend batch refused at entry in `unpack_index`'s words (label changed); the backend subtests stay |
| `test_optimizers_frontend::TestReview4aChecks::test_the_batch_is_checked_unless_packed_for_a_uniform_point` | replaced (R-D4) by `test_the_batch_is_checked_where_it_enters` (a ragged batch on a ragged point and a packed one on a uniform point checked before any work; `check=False` skips; E1, E2 rows) (4 -> 7) |
| `::TestFrontendOnlyAndUserOracles::test_a_user_batch_without_a_draw` | `_NoDrawBatch` a type of its own (no subclass of either batch) |
| `::TestReview4aChecks::test_frame_on_a_corewise_geometry_raises_structurally` | the uniform rows get a packed batch, so the subject is reached, not the order of two checks |
| `test_oracle_sweep::TestO2ModelOracleSweep::test_full_sweep` (`oracle_sweeps/sweep_models.py`) | the uniform probe model's Jacobian read as a `PackedVectors` (`.unpack()` for the real modes); its padding check kept, on `.array` |

**New, in `tests/test_packed_frontend.py`** (D11: one file; checked against the ragged layer on unpacked operands,
`np.einsum` on dense tensors, or the words of prose §0; never a uniform method against its own engine call):

- `TestEveryUniformMethod::test_entries_methods` (note §5.1 item 2, the entries half): the six entries methods
  against the ragged layer and the dense tensor (38 subtests).
- `TestTheRefusals` (item 3): `test_U1_to_U3` (64), `test_U7` (6), `test_I1_to_I3_and_the_engine_s_rows` (42),
  `test_the_order_of_the_checks` (7), and R6's `test_the_hessians_read_c_before_the_directions` (3; Q2).
- `TestWhereABatchEnters` (item 5): `test_the_rows` (E1 to E5 at every entry, 15), `test_a_user_batch_passes_unread_to_the_user_s_oracle`.
- `TestTheLocalModel` (item 6): `test_a_uniform_probe_model` (`residual`, `jacobian(p)` `PackedVectors` whose `.unpack()`
  is the ragged model's; `model.batch` the packed frontend batch), `test_apply_and_entries_models_return_arrays`.
- `TestAUniformFitNamesNoBackendModule::test_probe_and_entries` (item 8; its own source has no `backend`).
- `TestTheReleasedFormOnAUniformStart` (item 9; R-D8): `test_a_packed_sample_gives_2026_5_0_s_fitted_tensor` (the F1
  forms pinned to 2026.5.0's numbers, 6 rows), `test_a_start_padded_wider_and_the_refusals` (a start at `N = 8`
  against the ragged fit; T1; T2), `test_adam_on_a_manifold_geometry_runs_and_descends` (running, type and descent
  only, decision 123); R6's `test_a_malformed_old_form_is_refused_in_the_checker_s_words` (Q1, 5 rows) and
  `test_an_old_draw_and_a_validation_batch_on_a_start_padded_wider` (Q5, 2 rows, against the tight width).
- `TestARaggedMethodGivenAPackedVectors` (R5, O5): `test_a_packed_vectors_is_told_its_unpack` (10 rows),
  `test_one_bare_array_and_a_dict_keep_their_words` (20), `test_the_old_call_form` (T2's ending, T3, T4; 10).
- `TestAFitAtAPaddedWidth::test_the_fit_at_a_padded_width_is_the_fit_on_the_real_modes` (part T's review minor 3:
  `newton_cg` and `mc_sgd`, probe and apply, at `N = 9` against the tight width and the ragged layer; 4).

## 3. The evidence

Commands from the repository root with `PY=/home/nick/miniconda3/envs/t3toolbox/bin/python` (py3.11, numpy 2.x,
jax 0.10) unless said; logs in `scratchpad/k4_partR_close/job2/`, `gate/`, `gate7/`; the kept records in `k4/partR_records/` (the suite logs, tallies, floor, mutants, slow tier, released rows and fits, surface, import graph, scans, `typ.Any` tables).

| what | command | result |
|---|---|---|
| the first suite (R1 to R5) | `PYTHONPATH=$PWD $PY -m pytest tests/ -v -n 2 -p no:cacheprovider` | 1,988 passed, 5 skipped, 1 xfailed, 92,283 subtests, 0 failed (35:31); `k4/partR_records/partR_suite1_v.log.gz` |
| its tally against part T's | `python3 k1/tally.py partT_suite_v.log suite_v.log --part=k4R` (the five R-D9 renames mapped) | 1,977 -> 1,994 nodes, 20 differ: the 17 new nodes of §2, and 3 converted nodes' subtest counts (2 -> 6, 64 -> 68, 4 -> 7); every other node the same outcome and count; `k4/partR_records/partR_tally_T_vs_R_suite1.txt` |
| **the final suite (R1 to R6)** | the same | **1,991 passed, 5 skipped, 1 xfailed, 92,293 subtests, 0 failed (33:19)**; `k4/partR_records/partR_final_suite_v.log.gz` |
| its tally against the first run | `k1/tally.py suite_v.log suite2_v.log` | 3 nodes differ: R6's 3 new nodes (3 + 5 + 2 subtests); `k4/partR_records/partR_tally_suite1_vs_final.txt` |
| its tally against part T's | `k1/tally.py ... --part=k4R` | 1,977 -> 1,997 nodes; 23 differ: the 20 new nodes, the 3 counts above; `k4/partR_records/partR_tally_T_vs_final.txt` |
| the gate's other steps (R1 to R6) | `run_gate.sh --detach -n 2 -l gate doctest-modules doctest-quickstart doctest-pages examples sphinx` | module doctests 342 passed; quickstart 0 failures; pages 47 files, 0 failures; examples 14, 0 failed; Sphinx `-W` 0 warnings (792 s) |
| the two uniform examples | their logs against the same scripts run on `git archive 13439805` | `fit_hilbert_uniform_newton_cg` and `fit_hilbert_uniform_probe_derivatives_newton_cg`: identical byte for byte |
| the built pages read (R1 to R6) | a script over `sphinx_html/autoapi` (unresolved `xref` codes; the targets of `LeastSquaresBatch` and `PackedVectors`) | the two `LeastSquaresBatch` classes link each other unambiguously (the frontend's pages to `t3toolbox.backend.fitting.LeastSquaresBatch` where they name it, `local_model`'s and `PackedVectors`' to `t3toolbox.fitting.LeastSquaresBatch`); part A's four unlinked references: three link, `pack()` on the frontend batch's page did not (from `unpack`'s summary line); K4's `:py:class:`PackedVectors`` unlinked on 10 uniform method pages, `LeastSquaresBatch` on `LocalModel`'s: **R7** |
| after R7 | `run_gate.sh --detach -n 2 -l gate7 doctest-modules sphinx`, the pages read again | module doctests 342 passed; Sphinx `-W` 0 warnings (782 s); read: `PackedVectors` links on every uniform method page, the frontend batch's page links its own `pack` and `unpack` and the backend class, `LocalModel`'s `batch` links the frontend class; the two `LeastSquaresBatch` classes unambiguous. Left unlinked, not K4's: `local_model()` on `LocalModel`'s page, `LeastSquaresBatch` on the backend `LeastSquaresOracle`'s page, and about 80 short references elsewhere on the touched modules' pages (`LeastSquaresOracle` and the re-exported helpers on `fitting`'s module page, `T3Frame.*` on `T3Tangent`'s, ...). The Sphinx output deleted |
| **the slow tier**, serially (R1 to R6) | `T3TOOLBOX_SLOW_TESTS=1 PYTHONPATH=$PWD $PY -m pytest tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py -q -p no:cacheprovider` | **52 passed, 13,076 subtests, 0 failed** (23:23), part T's counts |
| **the floor** (`tttt`: py3.9, numpy 1.22.4, jax 0.4.30), serially | `job2/floor.sh` (each file alone, `-q`, no subtests plugin) | every file passed (exit 0), none left out (`k4/partR_records/partR_floor.txt`): `test_packed_frontend` 44 passed, 1 skipped (part A's row for current jax's `in_axes` words, by design); `test_frontend_sampling` 12; `test_data_preparation` 29; `backend/test_uniform_fitting` 19; `test_ragged_sequences` 20; `test_packing` 40; `test_sampling_variables` 15; `test_held_variables` 7; `test_sampling_graph` 26; `test_optimizers_frontend` 67 (2:55); `test_oracle_sweep` 5 passed, 2 skipped (6:43); the four changed pages' doctests: 0 failures (on the tree with R7) |
| the mutants | `python3 k4/mutants_R.py <tree R1..R6> <scratch> $PY` | **28 of 28 killed** (`scratchpad/k4_partR_close/logs/mutants_R6.txt`): the builder's 12; note §5.3's rows at the sites part R rewrote (E3, E4, E5, a packed batch not checked at entry, U6, probe wrapped with the wrong sizes); O5's 5 (the held `c` read on entry among them, C4); R6's 4 (Q1, Q2, an old draw and a validation batch packed at `N=None`); the padded-width fit's. Part A's own §5.3 rows: `k4/partA/mutants_A.py` (its sites that part R rewrote are the six above) |
| the released rows | `PYTHONPATH=<tree> $PY -B k4/released_rows.py [--new]` on the built tree | equal, row for row, to the prototype's record (`k4/released_rows_records.txt`, `=== proto`, 37 rows): every released call form of note §3.12 as the table says |
| the released fits | `k4/released_fits.py` | equal to the base's record (`released_fits_records_r1.txt`) but the `N + 2` row (T1's words); against 2026.5.0's, the corewise `adam` row 4e-10 relative (decision 123) and that row; adam on a manifold geometry: running and descending (`test_adam_on_a_manifold_geometry_runs_and_descends`) |
| the public surface of K4 whole | `k4/partA/surface.py` on `git archive 13439805` and the built tree, `--diff` (`job2/surface_base_vs_R.txt`) | part A's record (the new names `PackedVectors`, the frontend `LeastSquaresBatch` and their members, the backend batch's `repr`) plus: the uniform methods' signatures of prose §1 (`ww`, the probe `c`, `scales` a `PackedVectors`; probe-type returns a `PackedVectors`) and `adam`'s first docstring lines; nothing removed from an `__all__`; no other signature changed |
| the import graph | `python3 k4/partA/import_graph.py <13439805> <built tree>` | 365 -> 367 edges, part A's two (`fitting -> backend.packing`, `uniform_tucker_tensor_train -> backend.contractions`); part R adds none |
| the scans | `k4/k4_sites.py`, `k4/text_scan.py` on the built tree | no reference to `_is_packed`, `_check_sample`, `_as_index`, `_accept_packed` anywhere; the frontend's REMOVED-family hits are the rewritten names (`prepare_batch`, `_frontend_draw`) and the frontend `pack`'s use of `pack_batch`; the text scan's 41 lines: the backend's (27 EITHER, 7 MIRROR, 3 AUTOPACK: K5's), two pages' (true of the backend, §7), and two frontend lines that are true |
| the `typ.Any`s | `python3 k1/any_table.py <repo> --base 6af185e5` / `--base 13439805` | 11 / 13, each with its reason in §5 |
| the reproduction | `TREE=<dir> ./remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7`, `diff -r` against the working tree | identical (`t3toolbox/`, `tests/`, `examples/`, `docs/`; untracked local Sphinx output aside); the 28 mutants again on that tree after R7: 28 killed (`k4/partR_records/partR_mutants_final.txt`) |

## 4. Departures, readings and decisions

The builder's (`K4_partR_BUILD_NOTES.md` §1 and §3): §1.1 the module PAIR's "before" is part A's sentence; §1.2 §3's
two final texts replace part A's interim ones; **R-D1** `_require_no_edge`, a private reader for U7 (the prose had no
helper); **R-D2** the four short references that rendered unlinked written with their full path and `~` (rendered
words unchanged); **R-D3** O5 left (not accepted by the orchestrator, decision 133: built by the closer, below);
**R-D4** `test_the_batch_is_checked_unless_packed_for_a_uniform_point` replaced, not converted; **R-D5** the re-wraps
(prose §1 and §5 now say so); **R-D6** the draw and the validation batch read the batch's type and form before its
kind and order (note §3.7, D9; found by a new row); **R-D7** no padding selection on `LocalModel`'s results (dead code:
the engine's output has zero padding); **R-D8** note §5.1 item 9's rows a class of their own in the new file; **R-D9**
the replaced and renamed nodes (§2). A behaviour beside the rows: `ux.entries(np.array(3))` (a 0-d index, never a
working call) is now the engine's `ValueError`, not the ragged checker's `TypeError`.

The closer's (decision 134 ruled C3 and C4):

- **C1, C2 (slips, fixed):** `stepR3.py` left one blank line before `class UT3Masks`; the prose did not say where the
  build re-wrapped (§1, §5), nor that U3's built words carry `, order=<order>` as U1's do (part A's since A5).
- **C3 (accepted):** part R's translation read anything that is not a tuple or a list as one packed array: a
  `PackedVectors` sample on a uniform start met `IndexError: tuple index out of range`; T2 said "got one array
  (packed)" of a `PackedVectors` or a dict; old probe data given as a `PackedVectors` met `unpack_vectors`' words.
  Now refused with rows of their own (prose §0): **T2's ending** says what was given; **T3** `<who>: the old call form
  takes a sample on a UniformTuckerTensorTrain as a tuple or a list of d arrays, or one packed array; got a
  PackedVectors (its .unpack() is the ragged form)`; **T4** `<who>: the old call form takes the probe data as a tuple
  or a list of d arrays, or one packed array; got ...`. The old form is kept, not widened (D15).
- **C4 (accepted; a departure from the note's "`packing._given`" and from "K4 does not touch the backend"):** O5 for
  the ragged `c` of a corewise transpose or Hessian (F9) needs the engine, the only reader of that `c` (held `Jp`, `r`),
  where `_read_setting` subscripted it before any check. **The container of a held per-mode variable is read on the
  engine's entry on a ragged frame**, beside `y` and the full weight (the engine's rule, "the ragged layout takes
  sequences only, refused on entry"), in the words `_check_form` gave a bare array, unchanged for it (rows **O5c**, and
  O5d for `y` and the full weight); `_check_form`'s per-mode branch, now unreachable, is removed with its docstring
  clause; the module docstring says what a `PackedVectors` is told. Changed beside the rows: a dict (or anything that
  is neither a tuple, a list nor an array) held there is now that `TypeError` (before `KeyError: 0` for the transpose,
  `ValueError: sampling_variables: the held r must be a tuple of 3; got dict` for the Hessian); a held bare array meets
  its unchanged words before, not after, a shape error of another argument. Mutant: "O5: the held c not read on entry"
  (killed, §3).
- **O5's words (R-D10):** B11's phrase for the same case, "got a PackedVectors (its .unpack() is the ragged form)", in
  place of the note's draft "...: its .unpack() is the ragged form": one phrase for one case. The backend writes it
  from the type's name; every other form keeps its words (K3's exact-word tests pass unchanged).
- **The padded-width fit (part T's review minor 3):** `TestAFitAtAPaddedWidth`: `newton_cg` and `mc_sgd`, probe and
  apply, on `from_t3(x0, N=9)` with the batch packed to 9, against the same fits at the tight width and on the ragged
  layer (to rounding: measured 4e-15 to 1e-12 relative); mutant "the batch packs at its widths, not N" (§3).
- **`remake.sh`'s default base is part T's commit `6af185e5`** (the orchestrator's instruction); the tally tool
  `k1/tally.py` gains `--part=k4R` (R-D9's five renames).

## 5. The `typ.Any`s (for the maintainer's audit)

`k1/any_table.py --base 6af185e5` on the working tree: 11 in the signatures part R touched; `--base 13439805` (K4
whole): 13 (part A's two, `_member_form`'s and `_given_where_packed`'s `value`, listed in part A's handover).

| signature | parameter | why `typ.Any` |
|---|---|---|
| `backend/packing.py::_ragged_refusal_end` (new) | `value` | any object a user passed where the ragged form is due; read only for its type, as `_given`'s (`typ.Any` there too) |
| `optimizers.py::_old_given` (new) | `value` | likewise, an old call form's argument of any type |
| `optimizers.py::_old_sample_ragged` (new) | `sample`, return | the 2026.5.0 sample in any of its released forms (ragged, packed, `(ww, pp)`, an index); the translation goes in P17 |
| `optimizers.py::_old_fit` (changed: `N` added) | `sample`, `data`, `weight` | unchanged annotations of the translation (P17 deletes it) |
| `optimizers.py::_Setup` (a field's comment changed) | `geom`, `x0_cores`, `batch` | unchanged: a backend geometry, the cores in either layer, the batch the backend takes (the frontend batch's `.data` or a user's type) |
| `fitting.py::LocalModel.jacobian` (return comment changed) | return | `J p` of the oracle's type: a `PackedVectors`, an array, or a user oracle's own |

`typ.Union[LeastSquaresBatch, object]` (`prepare_batch`) is as part A wrote it, listed there (note §7.3, F12).

## 6. What K4 leaves to later slices, by name

**C5 (decision 134: left to K5 or K6)**, each with what it raises today (measured on part R's tree):
- the ragged apply and entries `c` (no edge) given a `PackedVectors`, the ragged twin of U7:
  `TuckerTensorTrain.apply_corewise_transpose(ww, pv)` raises the engine's `ValueError: sampling_variables: the held Jp
  has shape (); expected (7,)` (`np.shape` of a `PackedVectors` is `()`); `TuckerTensorTrain.apply_ambient_transpose(ww,
  pv)` numpy's `ValueError: cannot reshape array of size 1 into shape (7,1,1)`; the entries transposes, the apply and
  entries Hessians, `T3Tangent.apply_transpose`, `entries_transpose` reach the same engine reader (not measured one by
  one);
- the old call form's entries index given as a `PackedVectors`: `TypeError: 'PackedVectors' object is not iterable`
  (`tuple(index)` in `_old_fit`);
- raw-backend paths that do not name `.unpack()`: the backend `LeastSquaresBatch`'s `_W` with a `PackedVectors` sample
  (`TypeError: LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array whose first axis is
  the mode (packed); got a PackedVectors`); `jets.prepare_probe_derivative_data` / `prepare_apply_derivative_data`'s
  probe data and the probe metric's `r` (`TypeError: ...; a single array (packed for the uniform layout) is refused:
  unpack it with packing.unpack_vectors(packed, mode_sizes)`, which does not say what was given).

**From the note (§9):** O6, a backend function for a uniform frame's padded width: K5. O7,
`check_coordinate_scales`' `ValueError` for a wrong container (`x.unscale_coordinates(pv)` on the ragged layer): K6.
**K5:** the backend's uniform functions still take both forms and mirror (`ut3_sampling`, `utv_sampling`: their
`Vectors` alias, "MIRRORS ww", "; or packed" in the signatures; `k4/text_scan.py` on the tree: 27 EITHER and 7 MIRROR
lines, all in `t3toolbox/backend/`); the texts' promise of finite junk only (`inf` and `nan` in the padding are K5's).
**P17:** the translation of the 2026.5.0 call form (`_translate`, `_old_fit`, `_old_sample_ragged`, `_old_given`,
`_old_draw`, rows T1 to T4) and its `typ.Any`s; the two uniform examples' packing line. **After K7 (the audit):** the
`typ.Any`s of §5 and `typ.Union[LeastSquaresBatch, object]`.

## 7. For P19 (released behaviour of 2026.5.0 that changes; the pages still to change)

Released behaviour that changes (every released call form of note §3.12 keeps running but those the table refuses;
measured: `k4/released_rows.py` on the built tree equals the prototype's record row for row):
- the uniform frontend's per-mode arguments are a `PackedVectors` only: `ux.probe(ww)` and `ux.apply(ww)` with `ww` a
  list or tuple of `d` arrays raise U1, with one packed array U2 (both ran in 2026.5.0); likewise every uniform method
  that takes `ww`, the probe `c`, `scales`, and `UT3Tangent`'s; a probe-type result is a `PackedVectors`
  (`.unpack()` is the 2026.5.0 ragged result, `.array` its packed one);
- `ux.entries` with a tuple, a list, a nested list or `(True, 0, 1)` raises I1 (they ran); one array `(d,)+W` runs with
  the same numbers;
- the transposes' argument order and forms (2026.5.0 took `c` first; the branch took `(ww, c)` before K4): now
  `PackedVectors` (U rows), an index one array;
- `adam` on a manifold geometry: runs, with a `RuntimeWarning` "ill-advised and unsupported"; its iterates differ from
  2026.5.0's at about 1e-3 after a few steps (D18; decision 123);
- the optimizers' 2026.5.0 call form on a uniform start runs, the same fitted tensor (10 digits); a packed sample wider
  than `x0.N` is refused with T1's words (2026.5.0: the engine's broadcast `ValueError`).

Pages still to change (narrative; K4 changed only the definitional lines, prose §4.8): the upgrade notes for the
above; `docs/batching_and_stacking.md` §7, `vmap` of the library's pytrees on jax 0.4.30 (decision 128);
`docs/fitting_and_optimization.md`'s uniform narrative where it shows ragged batches handed to a uniform start
through the old call form (the examples' packing, P17); `docs/glossary.md`'s "packed vectors" entry and
`docs/uniform_equivalence_contract.md`'s section title "packedness mirror" (true of the backend until K5).

## 8. For the orchestrator

- **Decided by the closer, within the texts** (each recorded in the build notes §4 and §5 and the prose): C1, C2 (slips
  fixed); O5's words B11's phrase (R-D10); the padded-width fit; R6's fixes as the fifth reviewer asked (all
  accepted by the orchestrator); **R7**, the short references that rendered unlinked, written with full paths (the
  rendered words unchanged; docstrings only; module doctests and Sphinx re-run after it; the suites ran before it).
- **Ruled already (decision 134):** C3 (the old call form refuses a `PackedVectors`: T2's ending, T3, T4) and **C4
  (O5 touches the engine: a held per-mode variable's container read on entry on a ragged frame; a dict held there now a
  `TypeError`)**: in §4's departures with their rows; their mutants killed.
- **For the record:** the old call form on a uniform start now checks its batch twice (R6's check before packing, and
  `prepare_batch`'s check of the packed batch at entry): structural, two passes over the batch's shapes per fit, in a
  translation P17 deletes. The note's §7.3 said K4 writes no `typ.Any`: part R writes four (§5, each with its reason).
- **Left, by name:** §6 (K5, K6, P17, the audit) and §7 (P19).
- Nothing is running; the working tree is part R on part T's commit, uncommitted.

## 9. After the review (step R8; the fix implementer, 2026-12-03)

The review (`K4_partR_REVIEW_r1.md`, `K4_partR_REVIEW_r2.md`) found the build right, one test missing and one cosmetic
point. Both are **`k4/steps/stepR8.py`**, applied after R7 (in `remake.sh`'s order), on the working tree with the root:

- **Finding 1 (the missing test):** a row in `tests/test_packed_frontend.py`'s `TestWhereABatchEnters.test_the_rows`,
  "E1 before the kind and order of the validation batch": `topt.newton_cg(t3m.MANIFOLD, o, rg, x,
  val_batch=other_order, max_newton=1)` (`other_order` the test's backend batch of order `(1,)`) raises E1's
  `TypeError` (`E1_WORDS % ('newton_cg', 'the validation batch')`), not the kind check's `ValueError`. Its mutant (in
  `newton_cg`, the two lines `prepare_batch` / `_same_kind_and_order` swapped) is `k4/mutants_R.py`'s row "the
  validation batch: the kind before the type": killed by the new row (1 failed, `TestWhereABatchEnters`); on the tree
  without R8's row it survives (checked), and the class is green unmutated (2 passed, 16 subtests).
- **The minor (round 1's Q3):** `_old_fit`'s signature had two comment columns in one group (43 for the seven plain
  arguments, 50 for `stack_shape` and `N`; R6 had already put `N` under `stack_shape`, so round 2's wording, "`N` one
  column right of `stack_shape`'s", describes the tree before R6). A blank line before `stack_shape` makes the two
  defaulted arguments their own group (`docs/contributor/signature_style.md`, "Aligning the comment column"); no other
  line of the function changes. No text of `k4/prose_edits.md` shows this signature, so the prose is unchanged.

**Runs** (py3.11, numpy 2.x, jax 0.10; scratch `scratchpad/k4_partR_fix/`):

| check | result |
|---|---|
| `TREE=<dir> ./remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7 R8`, `diff -r` of `t3toolbox/ tests/ docs/ examples/` against the working tree | identical, apart from `docs/make.bat` (line endings only; equal with `\r` stripped) and the untracked `docs/_build`, `docs/_static` |
| `tests/test_packed_frontend.py` alone (`-n 2`) | 45 passed, 474 subtests |
| `tests/test_optimizers_frontend.py` alone (`-n 2`) | 67 passed, 156 subtests |
| module doctest of `t3toolbox/optimizers.py` | 2 passed |
| `k4/mutants_R.py` whole, on the remade copy | **29 of 29 killed** |
| the full suite `-v -n 2` (after the last change to the library and tests) | **1,991 passed, 5 skipped, 1 xfailed, 92,294 subtests, none failed** (34:44; `k4/partR_after_review_suite_v.log.gz`) | |
| `k1/tally.py --part=k4R k4/reviewer_tools/r6_partR_suite_v.log.gz` (gunzipped) against it | 1,997 nodes each; **1 node differs**: `TestWhereABatchEnters::test_the_rows`, 15 subtests to 16 (the new row) | |

The tree now: `git diff --stat HEAD -- t3toolbox tests docs examples`: 20 files, 1,472 insertions, 512 deletions (R8:
+4). The slow tier and the floor are the orchestrator's (not run here). Nothing is running.

**The fix implementer's session ended on an expired login with its suite still running; the orchestrator finished the
step** (2026-12-03): the two rows above are filled from that suite's log; the remake with R8 was repeated
(`t3toolbox/`, `tests/`, `examples/`, `README.md` identical to the working tree; `docs/` identical apart from
`make.bat`'s line endings and untracked local folders); the fix's diff against the reviewed tree was read (one blank
line in `_old_fit`'s signature; the three-line test row; nothing else). **And the two runs the second review round
could not finish, made by the orchestrator on the final tree**, one at a time:

| run | result |
|---|---|
| the slow tier, serially (`T3TOOLBOX_SLOW_TESTS=1 ... tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py`) | 52 passed, 13,076 subtests (25:42) |
| the floor (`tttt`: Python 3.9, numpy 1.22, jax 0.4.30), each file alone | `test_packed_frontend` 44 passed, 1 skipped (the designed row for the newer jax); `backend/test_uniform_fitting` 19; `test_data_preparation` 29; `test_frontend_sampling` 12; `test_optimizers_frontend` 67; `test_ragged_sequences` 20; `test_oracle_sweep` 5 passed, 2 skipped (the slow rows) |
| the floor, the four changed pages (`python -m doctest`) | `entries_apply_probe.md`, `fitting_and_optimization.md`, `glossary.md`, `uniform_equivalence_contract.md`: all pass |

