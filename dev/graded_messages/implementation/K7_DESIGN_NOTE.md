# K7 design note: the guards (a junk-in coverage test; hostile shared helpers; the rule for new code)

> **Status: revision 2 (2026-12-05, the second K7 implementer, plan phase), on `graded-messages` (the library is K6's
> `e2dbba9b`, unchanged since `126b2b90`).** The maintainer confirmed the lean design (decision 178: "This sounds
> about right"); review round 2 (`K7_DESIGN_REVIEW_r2.md`: three should-fix findings, ten minors) is answered in
> `K7_DESIGN_RESPONSE_r2.md`, every finding taken (decision 180). Revision 0 (git `2456e5c4`) proposed a `conftest.py`
> plugin; it is the paragraph of §4. Texts: `k7/prose_edits.md`. Nothing under `t3toolbox/`, `tests/`, `docs/`,
> `examples/` is changed. Runs: on scratch copies of `git archive HEAD` only, one single-process run at a time,
> `test_dispatch.py` never run whole; nothing left running.

## 0. The six measurements (scripts in `k7/`, records in `k7/records/lean/` and, for revision 2, `k7/records/r2/`)

1. **Today's suite, its dedicated junk tests left ON, against "one input's entry selection removed"**
   (`lean_mutants.sh`: every file but `test_dispatch.py`, `-x`, today's library; record `suite_mutants.tsv`):
   **every one of the 18 is killed, none survives**: the selection of `y`, `w`, `full_weight`, `D`, `U`, `L`, `R`,
   `V`, `H`, `D_dot`, `L_dot`, `Vc`, the held variables; the exit selection; the oracle's selection of `y`;
   `ut3_unscale_coordinates`' of the scales; a product mask everywhere; a product mask on `D` alone. Each dies within
   24 to 68 s, in the first file run: 15 in `test_sampling_uniform.py`'s covering design (finite junk for `U`, `L`,
   `R`, `H`, `L_dot` and the exit; hostile junk for the others), the held variables in `TestHeld`, the oracle's in
   `test_oracle_data_space.py`'s inf/nan test, the unscaling's in `test_data_preparation.py`'s junk test. **Revision
   0's "6 of 8 survive" was measured with these tests deselected**: it said what the rest of the suite sees, not what
   the suite catches. The suite catches every door mutant tried.
2. **Design A's registry, alone, against the same mutants** (on part D's library with design B; every edit,
   library and test-side, asserted to apply once: `r2_registry_mutants.sh`, record `r2/r2_registry_mutants.tsv`): **all
   18 killed**: the selection of `y` (12 failing reports), `w` (45), `full_weight` (2), `D` (47), `U` (16), `L` (48),
   `R` (16), `V` (7), `H` (7), `D_dot` (13), `L_dot` (13), `Vc` (1), the held variables (6); **the exit selection** (2,
   through the engine's `'w'` echo); the oracle's selection of `y` (1); `ut3_unscale_coordinates`' of the scales (2);
   a product mask everywhere (59); **a product mask on the store `D` alone (45; with the cores' junk forced finite,
   0: the non-finite core junk is what tells a product from a selection)**. Its own controls: the junk writer writing
   nothing, 44 failures (the landing checks and the 4 known rows); `_fits.uniform`'s junk defaulting to off, 2
   (the helpers' landing test). The unmutated tree: 0. (Revision 1's finite-core row came from a hand edit, not from
   the tool it cited, whose `sed` matched a line of the withdrawn draft: review r2 m1.)
3. **The same-frame bug, found by the registry on today's library** (record `registry_today.txt`): the four rows that
   hand the frontend uniform `LocalModel` a user's trial tangent whose frame has junk in its padding (`gn_hessian`,
   `quadratic`, `jacobian`, `retract`) fail with `ValueError: trial tangent must live at the model's frame (it is at a
   different frame)`: on today's library with design B, 4 failed of 7 tests, 104 subtests passing (revision 2, record
   `r2/registry_today_B.txt`); on part D's library all pass (record `r2/registry_partD_B.txt`).
4. **Design B, the shared helpers hostile** (`helpers_hostile.py`; record `helpers_hostile.txt`): the four helpers made
   hostile on today's library, the 14 files that use them run one at a time (`helpers_runs.sh`; `test_dispatch.py`,
   which has 6 `F.uniform` and 2 `UniformCase` sites, not run):
   - **who uses what**: `_fits.uniform` serves 46 tests (112 calls) in 7 backend files (the optimizers, the curvature,
     the padded start, the zero reference, the uniform fitting, the display); `_fits.frontend_batch` 18 tests (94
     calls) in `test_fitting.py` and `test_optimizers_frontend.py`; `_derivative_data._packed` 18 tests (257 calls),
     nearly all in `test_uniform_probing.py`; `UniformCase` the 18 construction sites of `test_sampling_uniform.py` and
     one of `test_contractions_sharding.py`;
   - **what fails: 5 nodes, all `TestKpAtTTSlack`'s negative controls** (rev 0 §2.7: they remove a mask on purpose and
     rely on finite junk; with `inf` the real block is `nan` and they fail on the junk, not on the missing mask). Each
     needs `junk='finite'` written at its `UniformCase` (K5's F8), no other mechanism. **Nothing else fails**: the
     optimizers, the local models, the curvature and the frontend fits all run correctly on hostile batches and
     junk-padded starts. The reviewer's broader helpers-only run (every test-side function not named `test*`, 142
     helpers) failed 4 nodes; the 4 shared helpers alone fail only the 5 controls;
   - **G-1 is not found by B** (`test_fitting.py` builds its trial tangents inline); A's trial-tangent rows find it
     (measurement 3).
   - **`test_dispatch.py`'s 21 tests that use the helpers** (the reviewer's scan, run by `-k`): 21 pass (review r2).
   - **Revision 2:** the five controls take `junk='finite'` in their own two test methods, the class's `setUp`
     staying hostile (m8): `test_sampling_uniform.py` then passes whole: 27 passed, 2 skipped, 5,357 subtests, 56 s (record `r2/m8_test_sampling_uniform.txt`). The helpers' junk is seeded by the
     test (S3): `test_uniform_probing.py` run in its order and in the reverse order gives every test the same junk:
     17 of 17 tests with junk, 0 differing (`r2_seed_check.sh`, record `r2/seed_check.txt`).
5. **The size of A** (revision 2): 22 enumerated names (the 19 twins, the engine, the oracle's `query`,
   `ut3_unscale_coordinates`) and 35 hand-listed frontend entries; 64 case rows (several names have two or more), 4
   of them known; 7 tests, 108 subtests, **2.0 s** on part D's library with B.
6. **What the lean design does not catch that the plugin did**: §3.

---

## 1. The goal, and what already guards it

After K5 the invariant G2 ("liberal in, canonical out") lives at three doors: the engine (`sampling_variables`), the
oracle's `query` and `ut3_unscale_coordinates` select every input by its mask on entry and every output on exit;
everything else in the sampling layer hands its padded arrays to one of them (the reviewer's trace,
`k7/REVIEWER_PRENOTES.md` §1.3). That is pinned by dedicated tests and their mutants: `test_sampling_uniform.py`'s
covering design with finite and with hostile junk, `TestJunkIsNeverRead`, `TestHeld`, `TestKpAtTTSlack`;
`TestTheTwinsWithJunk` over the twins' `__all__`; the oracle's and `ut3_unscale_coordinates`' junk rows; the
gradient test of `test_dispatch.py`; the slow tier's junk matrix. Measurement 1 says how tight that is.

What is left unguarded is narrow: (1) a new public uniform function that nobody gives a junk case; (2) code outside
the doors that reads user-supplied padded data: the frontend's uniform methods, the local models and the optimizers
see no junk in any test today (rev 0 §2.4; the reviewer: `newton_cg` 0 of 3,327 engine calls), and the same-frame bug
G-1 is of this kind; (3) a later edit that drops a selection on a path the dedicated tests do not run.

## 2. The lean design

**A. One coverage test, nothing wrapped** (`tests/test_junk_coverage.py`; draft `k7/proto/test_junk_coverage.py`;
prose §3.1).
- **The registry.** `surface()` is enumerated from the library: `ut3_sampling.__all__`, `utv_sampling.__all__` and the
  three doors. A public name there without a case fails (`test_every_name_has_a_case`), and so does a case of a name
  no longer public; the test's control adds a name to `__all__` under `mock` and sees exactly it reported.
  `FRONTEND` is a short hand-written list: the uniform tensor's 12 sampling methods, `sum` and `unscale_coordinates`;
  the uniform tangent's 6; `PackedVectors.unpack`; the frontend batch's `data_metric`; the uniform `LocalModel`'s
  operations, four of them on a user's trial tangent; the four optimizers on a uniform point;
  `UNIFORM_COREWISE.project`.
  The exact local model has one row (`hessian='exact'`, m10). No precondition bucket (m4): G-3's two sentences are
  stated in the library; nothing enumerates such functions, so a bucket would check only the three it lists.
- **A case** is a call on an `Env` of inputs, made twice by the test itself: clean, and with junk in every padded slot.
  The junk is `+inf`, `-inf`, `nan` in the data and in the cores where a mask is held (the twins, the engine, the
  oracle, the unscaling, the frontend's sampling methods), so that a product is told from a selection; finite junk in
  the cores of calls that run the rest of the uniform library (the local model, the optimizers, the geometry), the
  users' contract. The real slots of every input and output are **derived from the ragged inputs** (the library's
  converter applied to cores of ones), never read from an output's own masks or the engine's tables (m6).
  `test_the_junk_landed` asserts the fifteen inputs and the trial tangent's frame and variations junked in every
  padded slot, `inf`, `-inf`, `nan` all present where hostile, and the clean inputs' padding zero (S2, m9). The
  outputs: bitwise equal (`array_equal`) and finite; and where the row names its output's padding, that padding
  exactly zero (an engine or oracle row names none: its outputs are held equal to the clean run's, m9). The junk
  comes from `tests/_hostile.py`'s functions with the test's own generator (one junk module, m5); the tensor-method
  rows are a table of argument lambdas (no `eval`, m5). A **known** row is a case that does not hold yet, with its
  reason, its fix and its owner (checked
  present, m7): it runs, its real slots must agree, and it fails when its padding becomes zero ("move it to a case").
  Four today, all G-2: the uniform corewise optimizers (`newton_cg`, `gradient_descent`, `adam`) and
  `UNIFORM_COREWISE.project`; the fix named (one selection of the result in the corewise retraction and projection);
  the owner the backlog's audit of the uniform retractions.
- **`TestTheTwinsWithJunk` stays** (S1): it compares each of the 19 twins with its ragged twin, at a stack `C = (2,)`
  and `K = (2,)`, under hostile junk; the registry compares clean with junk, unstacked, and adds the frontend. Two
  tests, two jobs: the twins' values at a stack against the ragged layer, and every name's junk-in at its door.
- **Not** a classification of every module (decision 176's ruling on S1 withdrawn by the orchestrator): a new module
  of uniform functions is a stated residual, a sentence of the rule (C).
- No frame at TT slack is needed: the engine's `'w'` echo kills the exit mutant already (measurement 2);
  `TestKpAtTTSlack` remains its dedicated test.

**B. The plan's "hostile fixtures": the shared helpers only** (draft `k7/helpers_hostile.py`, `k7/proto/_hostile.py`;
prose §3.2, §3.3). `UniformCase`'s default junk `'finite'` → `'hostile'`; `_fits.uniform` (the packed batch's members
`inf`/`nan`, the start's supercores finite junk), `_fits.frontend_batch` (the packed members), and
`_derivative_data._packed` (every per-mode value the derivative helpers' uniform calls pack) put junk in the padding
by default, each with `junk=True` that a test whose subject is the zeros sets `False`. The junk comes from one small
module, `tests/_hostile.py` (its own table of the padding by masks and mode sizes), **drawn from a generator keyed
to the current test** (its id and a counter reset when the test changes: the same junk alone, in any order, under
xdist; S3). `TestKpAtTTSlack`'s two negative controls take `junk='finite'` in their own methods (m8).
`TestTheHelpersJunk` asserts that each helper's output holds junk in every padded slot, and that `UniformCase`'s
default is `'hostile'` (m6): a helper whose junk defaults to off fails. Nothing is wrapped; what a direct constructor
call returns does not change; no stack inspection. The tests each helper serves and
what fails: §0 measurement 4.

**C. The rule for new uniform code and its tests**, written once in `docs/contributor/testing_strategy.md` (prose
§2.2, in full): a function hands padded data to a door untouched, or selects its padding away itself, or states "zero
padding in" and is registered so; a new sampling name or frontend entry point gets a registry case in the same
change; a test of uniform code builds its inputs with the hostile helpers or junks them itself, and compares real
slots only; and what is not covered automatically. The page's "finite garbage" precision is corrected (stale since
K5) and checklist item 3 rewritten for every uniform op, the registry for a sampling name or a frontend entry point
(prose §2.1, §2.3; m7).

**D. What never depended on the mechanism** (decision 176), revised after review round 1, each drafted as code in
`k7/proto_lib.py` (parts `G1`, `F14`, `F5`, `F6`, `S4`, `G3`) and its texts in prose §0 and §1:
- **G-1 with m2**: the frontend `LocalModel`'s same-frame guard compares the frames' mode sizes and rank masks first,
  then the frames masked (prose §1.4; §6). **A difference of rank masks is structural** (the masks are the uniform
  layer's ranks, host numpy, valid under `jit`; the sibling `_check_same_tangent_space` refuses it always): the fix
  refuses it in safe mode, in unsafe mode and under `jit` (measured, `k7/g1_check.py`, records
  `g1_check_r2_*.txt`), with the words "its frame has other rank masks" (or "other mode sizes (...)" when those
  differ). The regression test builds its tangent at the other masks under `unsafe()`, so that the guard, not
  `randn`'s orthogonality check, is what refuses, and calls the model in the three modes.
- **The stores refused by their container** (F1 to F4; O2, S5), on every reader that reaches `frame_form` (the engine,
  the twins, `frame_shape`, `frame_stack_shape`, `frame_padded_width`, the oracle, the geometries, the frontend
  `LocalModel.frame`); a jax array or a tracer as a store reads as one array; K5's pinned test changes knowingly.
- **A sample member that is not an array** (F5, F5b, F5c; O4, m5), on the two frontend rescalings and the four backend
  ones, through one private reader `jets._require_sample_members`; a number a `ValueError` on the backend faces. A
  list member runs today only in these six (§7 O4).
- **The rows whose fix was "its `.array`"** (S4): C3 and C8 name `.unpack()`, C4c states the precondition; each fix run
  on a hostile object (`k7/s4_fixes.py`).
- **The two precondition sentences** (G-3); **the two `corewise_equal` docstrings** (m3: the stored arrays compared,
  padding included, by numpy's rule for `nan`); **the corewise optimizers' and projection's padding** as A's known
  rows (O3, m4).
- **The carried tests** (rev 0 §3.4): unequal padded bond widths against ragged (kills the swap of decision 153); the
  one-hot `'w'`'s dtype; 0/1 float masks; an entries index at `W = (0,)`; E7 to E9's words with each named fix run to
  its end.
- **F6** (G-4; ruled, decision 180): the ragged sample's members read by the same rule **in
  `_require_ragged_engine_sample`** (S2), which the engine calls on entry and the oracle's sums-only route calls
  without the engine, so a batch gets one verdict whatever is asked of it (measured: a list member refused for `f`
  and for `y_block_sumsq` alike, `k7/records/members_r2_tD.txt`; today `y_block_sumsq` runs on it).

## 3. What the lean design does not catch that the plugin did

Concretely, for the maintainer to weigh:
- **A new test of an existing function, written inline with the library's constructors, exercises it only with clean
  padding.** The plugin would have junked it; the lean design relies on the author using the helpers (C) and on the
  registry's one case per function. The inline builds are three quarters of the build *sites* (round 1's reviewer:
  836 of 1,090). (Round 1's helpers-only run, which junked every test-side function not named `test*`, 142 helpers,
  reached 57% of uniform engine calls; the four shared helpers' exposure is not measured.)
- **An edit on a path that neither a registered case nor a helper-built test runs**: a new branch of a frontend method
  taken only for a stacked point, a new optional argument, a code path of the optimizers that the registry's
  two-iteration runs do not reach. The plugin's door junked every call the suite made, the library's internal calls
  included; the lean design junks the registry's 64 calls and whatever the helper-built tests make. The registry's
  rows are unstacked, at order `()`, and the local model and optimizers run the probe kind only.
- **Code outside the doors that a registered case does not reach.** G-1 was found by the plugin's layer 1; the
  registry finds it too (measurement 3), but only because it has a row that hands the local model a user's tangent:
  the next guard of its kind is found only if someone writes its row.
- **A new module of uniform functions** is not enumerated (the residual sentence of C).

**My judgement.** For the sampling layer these gaps matter little: the doors hold the invariant by construction, and
measurements 1 and 2 show that the dedicated tests today and the registry alone each kill every dropped selection at
the doors; a new door function is enumerated. The real exposure is **code downstream of the doors that reads padded
data itself** (the frontend's methods, the local models, the optimizers, a future fitting facade), and there the lean
design gives one case per entry point plus the helpers, not every test. That is the trade the maintainer has chosen,
and a reasonable one: such code is few functions, and the rule (C) puts the question to its author and its reviewer.

## 4. Considered and not recommended: the `conftest.py` plugin

Revision 0 proposed a test-only plugin installed from `conftest.py`, in two layers: junk in the padding of everything
test code builds through the library's constructors (decided by stack inspection), and `inf`/`nan` written into every
input of every call of the three doors, whoever made it. **It bought:** the suite from 7% to 59% of uniform engine
calls on junk (the reviewer), the optimizers from none to most; with the dedicated junk tests deselected, its door
killed every input mutant (20 to 329 reports each; rev 0 §2.5); it found G-1. **It cost:** 30 + 5 test nodes to
dispose of (rev 0 §2.2; the reviewer: 19); every test running a wrapped library; a door that turned itself off
silently when its own code failed (review r1 B1: a mutant killed 6 times with the door working, 0 with it broken), a
bypass by a later by-name import (S3), and so its own test file, a switch, a report-header line and an on/off gate.
Revision 1's first draft answered B1 and S3 (a broken door then failed 54 test nodes, 307 of them in the plugin's
words: records `k7/records/b1/`; the draft is kept in `k7/proto/plugin_withdrawn/`). The maintainer judged it an
overly complicated answer to a small goal, a restructuring of how all testing is done; measurement 1 confirms the
premise (with the dedicated tests counted, today's suite already kills the door mutants), so the plugin's gain was
exposure downstream, which A's frontend list and B's helpers now cover by explicit cases.

## 5. Tests, mutants, parts

**New and changed tests.**
- `tests/test_junk_coverage.py` (A).
- `tests/_hostile.py` and the four helpers' `junk=True` (B), with `TestTheHelpersJunk` (in the registry's file, m6);
  `TestKpAtTTSlack`'s two controls take `junk='finite'` in their own methods (m8).
- `TestTheTwinsWithJunk` kept (S1).
- Part D's rows (rev 0 §5.1 items 3 to 9, and their revision-1 forms in `K7_DESIGN_RESPONSE_r1.md`), each refusal with
  its whole message and its fix run to its end:
  - the store refusals, with one row through `frame_stack_shape` and one with jax stores;
  - E7 to E9;
  - F5, F5b, F5c on all six faces; F6 through the engine, `t3_probe` and **the oracle's sums-only query**
    (`y_block_sumsq`) (S2);
  - G-1's regression: junk in the trial tangent's padding accepted, bitwise; a moved real slot refused in safe mode;
    a tangent at other masks, built under `unsafe()`, refused in safe mode, unsafe mode and under `jax.jit`, with the
    words "other rank masks" (`k7/g1_check.py` is the draft; m2);
  - `W = (0,)`, bond widths, `'w'`'s dtype, float masks;
  - the S4 rows run on hostile `PackedVectors`;
  - `test_packed_frontend.py::TestPackedVectors::test_pickle` (m3) rewritten to compare real slots and bytes;
  - `test_ragged_sequences.py::test_a_store_given_as_a_sequence_of_cores` replaced.

**Mutants for the build** (each in a scratch copy):
- the 18 of measurement 2 and its two controls, against the registry alone, every edit (test-side included) asserted
  to apply once (`k7/r2_registry_mutants.sh` is the form; m1);
- a name added to `ut3_sampling.__all__`;
- `_require_at_frame` without the masking, and without the mask compare;
- `frame_form` without one layout's check;
- a rescaling without `_require_sample_members`;
- E8 and E9 without the widths;
- the reader's TT widths swapped;
- `_masked` without `dtype=bool`;
- F6 placed in `_check_stacks` instead (the sums-only query must still refuse);
- one helper-built file run in two orders: the same junk per test (`k7/r2_seed_check.sh`; S3).

**Parts.**
1. **Part D:** the library and the tests that pin it. Gate: the suite, the tally against K6's log, the module doctests,
   the refusal rows.
2. **Part A+B+C:** the coverage test, the helpers, the page. Gate: the full gate (the pages and Sphinx on a copy made
   from the commit, the examples, the slow tier's three files, the floor environment on the changed files) and the
   mutants.

There is no on/off gate.

## 6. The library findings (rev 0 §2.3, revised)

- **G-1**: `fitting._require_at_frame` compares uniform frames unmasked, so a tangent whose frame differs only in its
  padding is refused in safe mode. It does not compare the masks either: under `safety.unsafe()` it **accepts** a
  valid tangent at a frame of other rank masks, and so does a trace (`k7/g1_check.py`; records
  `k7/records/g1_check_r2_*.txt`). Released in this form since 2026.2.0 (the same line at `v2026.2.0` through
  `v2026.5.0`). **P19's CHANGELOG "Fixed" line names both halves**: the false refusal, in safe mode, of a tangent whose
  frame differs from the model's only in its padding; and the silent acceptance, in unsafe mode and under `jit`, of
  a tangent at a frame of other rank masks (a tangent of another tangent space).
- **G-2**: the uniform corewise geometry passes its input's padding through (an identity `project`, an additive
  `retract`), so the corewise optimizers return the start's junk; the real slots bitwise right. Known rows.
- **G-3**: `affine_jet` and the backend batch's `data_metric` do not state the "zero padding in" precondition the plan
  says they state.
- **G-4**: the ragged engine does not read a sample's members by the layer's rule: a list or tuple member passes its
  checks and **crashes** in `contractions.jet_contract` (`AttributeError: 'tuple' object has no attribute 'ndim'`),
  through `t3_probe`, `t3_apply` and the oracle on a ragged batch (`k7/members_today.py`,
  `k7/records/members_base.txt`).
- **m5**: the backend rescalings return an array of the scales' shape `(N_i,)` for a `None` member (all `nan`) and for
  a number member, silently.

## 7. Open points

None. O1 is decided (the lean design, decision 178); O2 to O5 are ruled (decisions 176, 179, 180): the stores by
their container, the corewise padding as known rows, a non-array sample member refused on the six rescalings, and F6
in `_require_ragged_engine_sample`.

## Working files (`dev/graded_messages/implementation/k7/`)

| file | what |
|---|---|
| `proto/test_junk_coverage.py` | design A's draft (the lean registry) |
| `proto/_hostile.py`, `helpers_hostile.py TREE` | design B's draft: the junk module, and the helper edits applied to a scratch tree (with `K7_HELPER_LOG`: which tests each helper serves) |
| `proto_lib.py TREE [PARTS]` | design D's library code, applied to a scratch tree (parts `G1`, `F14`, `F5`, `F6`, `S4`, `G3`), each edit asserted once |
| `lean_mutants.sh BASE LTREE OUT`, `helpers_runs.sh TREE OUT`, `r2_registry_mutants.sh TREE OUT`, `r2_seed_check.sh TREE FILE OUT` (+ `r2_seed_check.py`) | measurements 1 and 2 (each mutant against today's suite, `-x`, junk tests included, and against the registry); measurement 4 (the helpers' files on a `helpers_hostile.py` tree); revision 2's asserted mutants; S3's two orders |
| `members_today.py`, `store_refusals.py`, `frame_form_trace.py`, `g1_check.py`, `s4_fixes.py` | part D's evidence: a sample's members through fourteen readers; a mixed frame through every reader, the fixes, jax and a tracer; who calls `frame_form`; the same-frame guard today and fixed; the S4 fixes on hostile objects |
| `proto/plugin_withdrawn/`, `b1_runs.sh`, `m1_runs.sh`, `m1_variant.py`, `meta_mutants.sh`, `install_proto.sh`, `run_plugin_matrix.sh`, `all_runs.sh` | the withdrawn plugin's revision-1 drafts and their measurements (§4) |
| rev 0's tools (`k7_shim.py`, `run_matrix.sh`, `analyze.py`, `k7_census.py`, `mutate.py`, `mutants.sh`, `carried_today.py`, `bond_widths.py`, `downstream_probe.py`, `door_cost.py`, `surface.py`) | revision 0's measurements, cited above as "rev 0" (revision 0 of this note is git `2456e5c4`) |
| `records/` | `lean/` (this revision's six measurements), `b1/` (the withdrawn plugin's), and the part-D records named above |
