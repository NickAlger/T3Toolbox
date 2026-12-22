# K7 part ABC: handover

2026-12-05, written by the part ABC implementer on `k7-wip`. Part ABC is built from part D's commit `8293413d` and
is in the working tree, uncommitted. It touches **6 files**:
- two new test modules, `tests/_hostile.py` and `tests/test_junk_coverage.py`;
- three changed test files, `tests/_fits.py`, `tests/_derivative_data.py` and `tests/test_sampling_uniform.py`;
- one page, `docs/contributor/testing_strategy.md`.

**It changes no library line:** `diff -r` of `t3toolbox/` against `8293413d` is empty, and nothing under `examples/`
changes. It is built from:
- `K7_DESIGN_NOTE.md` revision 2 (§2 A, B and C, and §5);
- `k7/prose_edits.md` §2 and §3;
- `K7_DESIGN_REVIEW_r3.md`'s n1;
- decisions 177 to 181, and **186** (step `ABC4`, ruled after the scratch-copy proof).

Records: `k7/partABC_progress.md` and `k7/partABC_records/`; the suite log is `k7/partABC_records/suite_v.log.gz`.

**The claim.** Part ABC builds the lean design's guards, and nothing more:
- **(A)** One coverage test, `tests/test_junk_coverage.py`. It holds a registry of the public uniform sampling surface:
  - 22 names enumerated from the library, so that a new public name without a case fails and a stale entry fails;
  - 36 hand-listed frontend entry points;
  - 66 rows in all, 4 of them known gaps, each with its reason, its fix and its owner.

  Each row is one call, made twice by the test itself: once with clean padding, once with junk in every padded slot.
  The real parts must be bitwise equal, and the output's padding zero where the row names it. The real region is
  derived from the ragged inputs.
- **(B)** The four shared test helpers build hostile objects by default, with a keyword to opt out. The junk comes
  from `tests/_hostile.py`, seeded by the test's id. `TestTheHelpersJunk` checks that each helper's junk lands.
- **(C)** The rule for new uniform code and its tests, written once in `testing_strategy.md`.

**No leak was found.** No row other than a known gap differs between its clean and its junk run, and no test failed
under the hostile helpers except the two controls the note names. Those now take finite junk in their own methods.

**How part ABC is made.** Four scripts in `k7/steps/`, each taking a tree's root and asserting every replacement once:

    cd dev/graded_messages/implementation/k7/steps && BASE=8293413d TREE=<dir> ./remake.sh ABC1_new_test_modules \
        ABC2_helpers ABC3_page ABC4_given_frames_and_exactness

`diff -r` of such a tree against the working tree shows only `docs/_build`, `docs/_static`, `docs/make.bat`'s line
endings (a `git archive` export attribute) and the other sessions' files.

## 1. What was built, step by step (against the note and the prose)

| step | file(s) | what | against |
|---|---|---|---|
| ABC1 | `tests/_hostile.py` (new, 85 lines), `tests/test_junk_coverage.py` (new) | **The junk module:** `rng` (a generator keyed to the current test: its id and a counter reset when the test changes), `junk_like`, `dirty`, `edge`, `packed`, `packed_vectors`, `point_pair`. **The registry**, and `TestTheHelpersJunk`. The texts are in `k7/steps/new_tests/{hostile,junk_coverage}.py.txt`; each file is asserted absent before it is written. | the drafts `k7/proto/_hostile.py` and `k7/proto/test_junk_coverage.py`; prose §3.1, §3.2; n1 |
| ABC2 | `tests/_fits.py`, `tests/_derivative_data.py`, `tests/test_sampling_uniform.py` | **The helpers:** `_fits.uniform(..., junk=True)`, `_fits.frontend_batch(..., junk=True)` and `_derivative_data._packed(..., junk=True)`, each with prose §3.3's sentence in its docstring (for `uniform`, in the module docstring's item for it). `UniformCase`'s default `junk` is `'hostile'`. **`TestKpAtTTSlack`'s two negative controls** build their own case with `junk='finite'`; the class's `setUp` stays at the default. | `k7/helpers_hostile.py`; prose §3.3; review r2 m8 |
| ABC3 | `docs/contributor/testing_strategy.md` | Prose §2.1 (who holds the masks decides what junk may be), §2.2 (the new section "Junk in the padding: where it is checked, and the rule for new code") and §2.3 (checklist item 3), verbatim, from `k7/steps/new_tests/page_2_{1,2,3}.md.txt`. The one exception is the carried sentence, which keeps the page's own dash (§4). | prose §2 |
| ABC4 | `tests/test_junk_coverage.py`, the page | Decision 186: **two rows for a frame the caller supplies**, `local_model(frame=)` and `newton_cg(start_frame=)`. The frame is copied and junked by `_junked_frame`, the helper the trial tangent's frame now also comes from, so the landing test that checks one checks the other. **`run_case` asserts that every row compares at least one array.** **The page's sentence on the outputs' padding** is made exact. `prose_edits.md` §2.2 is changed the same way and marked "Changed after the sign-off". | decision 186 |

`remake.sh` carries part ABC's command in a comment of its own; part D's lines are unchanged.

## 2. The registry, row by row in kind

`case_count()` = **22 enumerated names, 36 frontend entries, 66 rows, 4 known**. It runs as 7 tests and 111 subtests,
in about 2 s:
- `test_the_surface`: 27 rows;
- `test_the_frontend`: 39 rows;
- `test_the_junk_landed`: 40 landing subtests;
- `TestTheHelpersJunk`: 5 subtests.

**Enumerated** (`surface()`), 22 names and 27 rows:
- **The 13 `ut3_sampling` twins:** `entries`, `apply`, `probe`, `full_sum`; the three `*_corewise_tangent`, the three
  `*_corewise_transpose` and the three `*_corewise_hessian`.
- **The 6 `utv_sampling` twins:** `probe`, `apply`, `entries` and their `_transpose`s.
- **The engine** (3 rows):
  - on a frame with variations, asking for `z`, `f`, `g`, `JtJp` and `w`;
  - on a point with core directions, asking for `z`, `f`, `g`, `Jp` and `w`;
  - on a frame with a full weight and `Vc`.
- **The oracle's `query`** (4 rows): the probe and apply kinds, on a point and on a frame, with `y_block_sumsq`,
  `f_resolution`, `r`, and a full weight.
- **`ut3_unscale_coordinates`** (1 row).

`test_every_name_has_a_case` fails for a public name without a case, and for a case of a name that is no longer public.
`test_a_new_public_function_is_caught` adds a name under `mock`.

**Hand-listed** (`FRONTEND`), 36 entries and 39 rows:
- **`UniformTuckerTensorTrain`:** its 12 sampling methods, plus `sum` and `unscale_coordinates`.
- **`UT3Tangent`:** `probe`, `apply`, `entries` and the three transposes.
- **`PackedVectors.unpack`, and `LeastSquaresBatch.data_metric`** (frontend).
- **The uniform `LocalModel`:**
  - `objective_value`, `residual`, `gradient`;
  - `hessian` (exact);
  - four operations on a user's trial tangent: `gn_hessian`, `quadratic`, `jacobian`, `retract`;
  - **`fitting.local_model` with a user's frame** (ABC4).
- **The four optimizers on a uniform point:**
  - `newton_cg`: manifold; manifold with a user's `start_frame` (ABC4); corewise;
  - `gradient_descent`: manifold and corewise;
  - `mc_sgd`: manifold;
  - `adam`: corewise.
- **`UNIFORM_COREWISE.project`.**

**What junk goes where.** Data takes `+inf`, `-inf` and `nan` everywhere. Cores take the same where a mask is held (the
twins, the engine, the oracle, the unscaling, the tensor's and the tangent's sampling methods), so that a product mask
is told from a selection. Cores take finite junk where the call runs the rest of the uniform library (the local model,
the optimizers, the geometry): that is the users' contract.

**Known gaps** (4 rows; all are G-2, sharing one reason, fix and owner, `KNOWN_G2`). The rows: `newton_cg`,
`gradient_descent` and `adam` on `UNIFORM_COREWISE`, and `UNIFORM_COREWISE.project`.
- **Reason:** the corewise geometry passes its input's padding through. Its projection is the identity and its
  retraction is additive (cores += variations), so the start's junk reaches the result. The real slots agree bitwise.
- **Fix:** one selection of the result with the geometry's masks (host constants), in
  `UniformCorewiseGeometryOps.retract` / `project` and `utv_operations.utv_corewise_retract`.
- **Owner:** the backlog's audit of the uniform retractions (`PACKING_PLAN.md` §10).
- **How a known row behaves:** it runs, its real slots must agree, and it fails with "the KNOWN row now holds: move it
  to the cases" the day its padding becomes zero.

**For the backlog list, beside the corewise gap** (the build reviewer's measurement, decision 186): `UT3Tangent.to_ut3`
and the frontend batch's `take` also pass the padding through, with the real values equal.

## 3. The helpers, and the tests each serves

The counts are the design's measurement 4 (`k7/records/lean/helpers_hostile.txt`, by a logging variant of the helpers),
plus the files that measurement did not list:

| helper | junk by default | serves |
|---|---|---|
| `_fits.uniform` | `inf`/`nan` in the edge padding of the packed batch's members that have one (probe: the sample, `y`, the full weight; apply: the sample); finite junk in the start's two supercores | 46 tests (112 calls) in 7 backend files: `test_optimizers`, `test_curvature`, `test_uniform_curvature`, `test_padded_start`, `test_zero_reference`, `test_uniform_fitting`, `test_optimizer_display` |
| `_fits.frontend_batch` | `inf`/`nan` in the padding of the packed members (`PackedVectors`) | 18 tests (94 calls) in `test_fitting`, `test_optimizers_frontend`; **also `oracle_sweeps/sweep_models.py`** (the slow tier) |
| `_derivative_data._packed` | `inf`/`nan` in the padding of what it packs | 18 tests (257 calls), nearly all in `test_uniform_probing`; also `test_manifold`; **also `oracle_sweeps/o1_uniform.py`** (`test_oracle_sweep.py`'s always-on tier) |
| `UniformCase` | `'hostile'` (it draws its own junk from its seed) | the 18 construction sites of `test_sampling_uniform`, one in `test_contractions_sharding`, two in `test_dispatch` |

**What turning them hostile changed:**
- Nothing failed but `TestKpAtTTSlack`'s two negative controls, in three classes (five nodes). They remove a mask on
  purpose and need finite junk: with `inf` the real block is `nan`, so they would fail on the junk itself, not on the
  missing mask. They now build their own case with `junk='finite'`.
- One test's subtest labels changed (§5): `test_the_maximal_case_of_each_kind`'s labels now carry the helper's default
  junk kind.

## 4. Departures, choices and corrections of the notes (each with its reason)

1. **The registry's `Env` restores the global `np.random` state.** The draft called `np.random.seed(0)` to draw the
   point, the direction and the tangent with the library's `randn`, and left the global stream reseeded for every
   later test in the same process. `Env` now saves the state before its draws and puts it back after them. The suite
   is per-test seeded, so nothing depended on it, but a test should not change the global stream for the next one.
2. **n1** (review r3): `TestTheHelpersJunk` also checks the Tucker supercore of `_fits.uniform`'s start, as one row of
   its own (5 helper rows, not 4).
3. **The registry draft's own errors, fixed:**
   - its docstring named a constant ``SURFACE`` that does not exist; it now names :func:`surface`;
   - three unused imports (`geometry`, `optimizers`, `jets`) and the unused `UM`/`UC` are dropped;
   - two lines over 120 columns are wrapped;
   - a license header replaces the prototype's comment.
4. **The junk module:** a license header, docstrings for `junk_like` and `packed_vectors`, and `dataclasses` imported
   at the top. Its module docstring is the draft's, as prose §3.2 has it.
5. **The helpers:**
   - The draft's measuring log (`K7_HELPER_LOG`) is not built.
   - `_fits.uniform` chooses the members to junk by a table of the kind. It junks the same members as the draft's
     predicate.
6. **`TestKpAtTTSlack`'s class docstring** said that the controls keep finite junk as "the case's default". That is
   false once the default is hostile, so it now says each control builds its own case with `junk='finite'`.
7. **The page's dash** (the orchestrator, after the scratch-copy proof): prose §2.1 writes `--` in the sentence it
   carries over from the page ("Garbage includes derived containers ... — the exact Hessian's tests"). That sentence
   keeps the page's own `—`, because a carried sentence is not changed incidentally. The new text keeps the prose's
   `--`. `prose_edits.md` is left as written.
8. **`case_count()` is kept.** No test calls it; it is how the evidence reports the registry's size.
9. **Corrections of the notes:**
   - **The 21-test `-k` list for `test_dispatch.py`** is said by review r3 and r2 to be in the carryover. It is not: it
     existed only in the reviewer's scratch folder. It is now copied to `k7/partABC_records/dispatch_k.txt`.
   - **The note's list of the 14 files that use the helpers misses `tests/test_oracle_sweep.py`.** Its sweeps use
     `_derivative_data` (through `o1_uniform`) and `_fits.frontend_batch` (through `sweep_models`), so its slow tier is
     part of this gate (§5).

## 5. The evidence (commands and numbers)

All runs use `/home/nick/miniconda3/envs/t3toolbox/bin/python -B`, one heavy run at a time. The floor runs use
`/home/nick/miniconda3/envs/tttt/bin/python`.

- **The registry on part D's library:** 7 passed, 111 subtests, 1.8 s (before ABC4: 109 subtests, 2.5 s).
  `case_count()` = (22, 36, 66, 4).
- **The registry before part D** (`f832a93a` plus ABC1 to ABC3; `registry_before_partD.txt`): **exactly the four
  same-frame rows fail** (`gn_hessian`, `quadratic`, `jacobian`, `retract` on a user's trial tangent), with "it is at a
  different frame". This is G-1, found by the registry.
- **The mutants** (`k7/partABC_registry_mutants.sh TREE OUT`; every edit, library-side and test-side, asserted to apply
  once; record `registry_mutants.tsv`; after ABC4). r2's 22 rows, plus the build's controls:
  - **All 18 door mutants are killed.** The failing reports are:

    | mutant | failing reports |
    |---|---|
    | the selection of `y` | 13 |
    | `w` | 47 |
    | `full_weight` | 2 |
    | `D` | 48 |
    | `U` | 16 |
    | `L` | 50 |
    | `R` | 18 |
    | `V` | 7 |
    | `H` | 7 |
    | `D_dot` | 13 |
    | `L_dot` | 13 |
    | `Vc` | 1 |
    | the held variables | 6 |
    | the exit selection | 2 |
    | the oracle's selection | 1 |
    | the unscaling's | 2 |
    | a product mask everywhere | 61 |
    | a product mask on `D` | 45 |

    These are r2's record's counts, or a little higher: ABC4's two new rows also catch `y`, `w`, `D`, `L`, `R` and the
    product.
  - **Finite vs non-finite junk:** with finite junk in the cores, the product mask on `D` survives (0); with the
    design's non-finite junk it dies (45).
  - **A junk writer that writes nothing:** 45 failures (the landing checks, the known rows, the helper rows).
  - **A helper with its junk off:** `_fits.uniform` 3; `_fits.frontend_batch` 1; `_derivative_data._packed` 1;
    `UniformCase` back to `'finite'` 1. All of these are in `TestTheHelpersJunk`.
  - **The registry's own guards:**
    - a real new function in `ut3_sampling.__all__` fails `test_every_name_has_a_case`;
    - one in `utv_sampling.__all__` fails it too, and also the `mock` control, which expects exactly one new name;
    - a stale entry (`ut3_full_sum` dropped from `__all__`) fails;
    - a known row with a blank reason fails;
    - `leaves()` returning nothing for a packed result fails 6 rows with "the row compares no array" (ABC4).
  - The unmutated tree: 0.
- **The seed check** (`k7/r2_seed_check.sh TREE tests/test_uniform_probing.py OUT`, on part D plus ABC1 to ABC4):
  - the file in its own order and in the reverse order: **17 of 17 tests with junk see the same junk, 0 differ**;
  - with `_hostile.rng`'s per-test reset removed (a module-global counter): **0 of 17 the same**, so the check can
    fail (`seed_check.txt`).
- **The helper files, each alone, single process, on part D's tree and on part D plus ABC1 to ABC3**
  (`k7/partABC_files_alone.sh`; `partABC_records/files_alone/{base,built}.tsv`). The files are the 14 of the note,
  `test_oracle_sweep.py` (its always-on tier), `test_sampling_typed.py` (`TestTheTwinsWithJunk`, byte-unchanged) and
  `test_dispatch.py` by `-k` (the 21 tests). **Every file is green on both trees, with the same counts file for file.**
  For example:

  | file | result on both trees |
  |---|---|
  | `test_sampling_uniform.py` | 31 passed, 2 skipped, 5,393 subtests |
  | `test_optimizers.py` | 76 passed, 1 skipped, 358 subtests |
  | `test_oracle_sweep.py` | 5 passed, 2 skipped, 12,790 subtests |
  | `test_dispatch.py -k` | 21 passed |

  The times are not a measurement of the junk's cost. The built tree's run came first and was up to 1.5 times
  slower per file; part D's gate was running on the machine at the time.
- **The suite**, `pytest tests/ -v -n 2 -p no:cacheprovider` on the working tree, **after ABC1 to ABC3 and before
  ABC4**: **2073 passed, 7 skipped, 1 xfailed, 1 warning, 96,163 subtests passed, 0 failed** (34:00;
  `suite_v.log.gz`). Against part D's log (2066 passed, 96,054 subtests):
  - **by node** (`k1/tally.py`; `tally_partD_vs_partABC.txt`): 7 nodes differ, all new. They are
    `test_junk_coverage.py`'s 7 tests, with 109 subtests;
  - **by subtest label** (`k6/partT_records/tools/label_tally.py`; `label_tally_partD_vs_partABC.txt`): one more node,
    `test_sampling_uniform.py::TestEquivalence::test_the_maximal_case_of_each_kind`, which carries **the helper's
    default in its labels**. It runs the same 103 subtests, all passed, and each label gains `junk="'hostile'"`: its
    comparator puts the junk kind in the label when it is not `'finite'` (`test_sampling_uniform.py:310`), and the case
    takes `UniformCase`'s default. No other label moved.
  - **The suite's log predates ABC4.** ABC4 changes only `test_junk_coverage.py` and the page, and its rows are counted
    by the registry's own run above (7 passed, 111 subtests, in both environments).
- **The slow tier**, serially on its three files (`run_gate.sh slow`: `T3TOOLBOX_SLOW_TESTS=1`, `test_oracle_sweep.py`,
  `backend/test_uniform_curvature.py`, `test_sampling_uniform.py`; it includes `sweep_models` and `o1_uniform`, which
  use the helpers): **PASS, 85 passed, 28,831 subtests** (26:08; `gate/results_slow.tsv`, `gate/slow.log.gz`). That is
  part D's count exactly.
- **The gate without its suite**, on the working tree (`run_gate.sh ... doctest-modules doctest-quickstart examples`;
  `gate/results_tree.tsv`):
  - doctest-modules PASS, 349 passed;
  - doctest-quickstart PASS;
  - examples PASS, 14 examples, 0 failed.
- **The docs steps on a copy** (`remake.sh` with `BASE=8293413d` and ABC1 to ABC4, CHANGELOG.md included,
  `run_gate.sh` placed at its depth; `gate/results_copy.tsv`):
  - doctest-pages PASS, 47 files, 0 failures. The changed page has no examples, and its own doctest run also passes on
    the tree.
  - sphinx `-W` PASS, 0 warning or error lines (`gate/sphinx_copy.log.gz`).
  - I read the changed page as rendered: the new section, the rewritten precision (the carried sentence with its `—`)
    and checklist item 3 render as written; the prose's `--` renders as an en dash.
  - The html and doctrees are deleted.
- **The floor** (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30), serially, single process, on the working tree with ABC4
  (`k7/partABC_floor.sh`; `floor/times.tsv`):
  - **All green:** the two new modules, the 15 helper files (the note's 14 and `test_oracle_sweep.py`), and
    `test_dispatch.py` whole last: 114 passed, 1 skipped, 26:18.
  - Every skip is a slow-tier gate, or `test_dispatch.py:3556` ("jax 0.4.30: jax.monitoring cannot unregister a
    listener", pre-existing).
  - Counts: `test_junk_coverage` 7 passed; `test_sampling_uniform` 31 passed, 2 skipped; `test_optimizers` 76 passed,
    1 skipped; `test_oracle_sweep` 5 passed, 2 skipped. That pytest prints no subtest counts.
- **The sizes** (the design reviewer's estimates in parentheses):

  | file | lines |
  |---|---|
  | `test_junk_coverage.py` | 454 (about 400; ABC4 added 12) |
  | `_hostile.py` | 85 (about 70; the license header and two docstrings) |
  | `_fits.py` | +23 −4 |
  | `_derivative_data.py` | +9 −4 |
  | `test_sampling_uniform.py` | +8 −3 |
  | the helpers together | +40 (about 40) |
  | the page | +57 −6 |

## 6. What the lean design does not catch (the note's §3, for the record)

- **A new test of an existing function, written inline with the library's constructors, exercises it only with clean
  padding.** The lean design relies on the author using the helpers (C) and on the registry's one case per function.
  The inline builds are three quarters of the build *sites* (836 of 1,090, round 1's reviewer).
- **An edit on a path that neither a registered case nor a helper-built test runs.** Examples: a new branch of a
  frontend method taken only for a stacked point; a new optional argument; a path of the optimizers that the
  registry's two-iteration runs do not reach. The registry's rows are unstacked and at order `()`, and the local model
  and the optimizers run the probe kind only.
- **Code outside the doors that a registered case does not reach.** The registry found G-1 only because it has a row
  that hands the local model a user's tangent (and now a user's frame, ABC4). The next guard of that kind is found only
  if someone writes its row.
- **A new module of uniform functions** is not enumerated. The rule (C) states this residual.

## 7. How a contributor adds a row

The page says when one is due: `docs/contributor/testing_strategy.md`, "Junk in the padding: where it is checked, and
the rule for new code". In `tests/test_junk_coverage.py`:
- **A new public name of `ut3_sampling` or `utv_sampling`:** add an entry to `CASES`, keyed `'<module>.<name>'`. It is
  a list of `case(lambda e: <the call on the Env e>, <pad>)`, where `pad` names how the output's padding is read:
  - `'edge'` for a packed array;
  - `'pv'` for a `PackedVectors`;
  - `'point'` for a supercore pair;
  - `'variations'` or `'tangent'`;
  - `None` for an output with no padding.

  Until it has one, `test_every_name_has_a_case` fails.
- **A frontend entry point that takes padded objects:** add an entry to `FRONTEND`, with `cores=F` when it runs code
  that masks by a product (finite core junk).
- **A case that does not hold yet:** pass `known=dict(reason=..., fix=..., owner=...)`.
- If the output is of a type `leaves()` does not know, extend `leaves()`: a row that compares no array fails.

## 8. How to reproduce

- The tree: the command at the top.
- The registry: `PYTHONPATH=$PWD python -B -m pytest -q -p no:cacheprovider tests/test_junk_coverage.py`.
- The mutants: `k7/partABC_registry_mutants.sh <tree> <out> [names]`. The tree must not be the working tree; each
  mutant is made in `<out>/tree`.
- The seed check: `k7/r2_seed_check.sh <tree> tests/test_uniform_probing.py <out>`. For its failing control, delete
  the two reset lines of `_hostile.rng` in a copy.
- The files alone: `k7/partABC_files_alone.sh <tree> <out>`.
- The suite tallies: `python3 k1/tally.py BEFORE AFTER` and `python3 k6/partT_records/tools/label_tally.py BEFORE
  AFTER`, against `k7/partD_records/suite_v.log.gz` (gunzip it for `tally.py`).

## 9. What I did not check

- **A second suite after ABC4.** ABC4's rows run in the registry's own run, in both environments.
- **`tests/test_dispatch.py` whole on the t3toolbox env outside the suite.** It ran inside the suite, its 21 helper
  tests ran alone by `-k`, and it ran whole on the floor.
- **The helpers' junk under plain `unittest`** (no `PYTEST_CURRENT_TEST`): the generator then keys on the empty id, so
  the junk depends on the order of the tests. This is the reviewer's point, not taken (decision 186).

## 10. Left running

Nothing.
