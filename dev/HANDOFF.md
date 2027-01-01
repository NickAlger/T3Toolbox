# T3Toolbox: where the work stands

_Rewritten 2026-12-20, when `dev/` was reorganised into units of work. The handoff as it stood before is
`dev/archive/handoff_2026-12-20_pre-reorganisation.md`. How the units were derived (the briefing, every item with its
source, the maintainer's answers): `dev/archive/reorganisation_2026-12-20/`._

## The state of the library

- **Released:** 2026.5.0 (tag `v2026.5.0`, 2026-11-15; on PyPI). Nothing since. `main` changes only by pull request.
- **Branches:** the work in progress is on `uniform-masks` (U25), which CI runs on every push. Before it, work went on `graded-messages`; `matcher-arc` was merged into it on 2026-12-23 and deleted. The draft pull request #26 (`graded-messages` into `main`) exists so CI runs on
  every push; it is not merged. The full suite passed on CI, both environments, at `b628b3c74` (2026-12-25), the last change to the library; after it only notes.
- **Finished on 2026-12-22 and 23:** the boundary legs (U8), the messages at the ends of a chain (U9), degenerate points on the uniform layer (U14), the ruling that nothing is promised about
  padding (U7), and before them U2, U13, U16, U18 and the mechanical part of U17. What changed for a user: `CHANGELOG.md`, "Unreleased".
- **U15 (shared factors) is on hold by the maintainer's word**, "after we work on other more straightforward units". His remark on where its trouble comes from is on its page; it is not a decision.
- **The performance arc (U5, U6, U10) is closed and archived (2026-12-25): `dev/archive/performance_2026-12-25/`**, read its
  `ARCHIVED.md` first. A user has: chunks (`batch.chunked`, `Plan(chunk_ndim=1)`), which pair a step contracts first (default: the
  smallest intermediate), jets by loop or scan, the sites at once, what a model holds, a batch split over devices (`mesh`), compiled
  programs for every jax call of the engine and every part of an optimizer's step under `use_jit` (`compiled`), a plan from a memory
  budget (`plan_within`) and one timed on the machine (`measured_plan`). The page for users is `docs/howdoi/plans.md`. Measured on
  four GPUs twice: a rank ladder compiles 56 to 70 programs where it compiled 500 to 1,300. Decided on the way: weights that depend
  on the sample were removed (a rescaled sample is a weighted one; a zero sample pads a chunk); the first trust radius is 1.1 times
  the Cauchy length. Faults found and fixed: the retraction's loss of accuracy with the tensor's norm, a ragged fit with six modes,
  norms taken by squaring at extreme sizes, a finished model's arrays not freed under `use_jit`. What it left open is one unit,
  **U24** (`dev/units/performance_followups/`).
- **In progress: U25, masks apart from supercores in the uniform layer,** on the branch `uniform-masks`. Read `dev/units/uniform_masks/README.md`, "The state of the work" first; then the package `t3toolbox/uniform/`, which is the design.
  Done: the uniform T3, frames, vectors, sampling and geometries; masks as data in the backend and as arguments of `jax.jit`; fitting, the optimizers and the augmented frames on points that carry their masks; a rank
  continuation driver in `experimental/`. The names to keep or drop are decided, and what was kept is built. The uniform edge weights work on the new objects too; taking their own masks apart is a later unit, U28.
  The old uniform modules still stand beside the package. The report of the last piece of building: `dev/units/uniform_masks/report_2026-12-27.html`.
  **Now: its tests, written anew** (from 2026-12-28), family by family, by agents, and not ported from the old ones. What a test aims for: `docs/contributor/test_guidelines.md`. All 46 families are in
  `tests/uniform/` (2026-12-29, after round 11): 1547 tests, 53 expected failures, 92 seconds. The report of the run: `dev/units/uniform_masks/tests/report_2026-12-29.html`. Open `dev/units/uniform_masks/tests/status.html` first: the families done and to go, and every issue found, with whether a failing test holds it. The record of the trial that settled the process: `dev/units/uniform_masks/tests_trial_2026-12-28.html`; notes and findings: `dev/units/uniform_masks/tests/`. Next, in the order the maintainer
  chooses (none of it started): his answers to the open questions; the repairs that the expected failures hold; the ledger of what the older tests
  hold that no new file does; then the older tests and the old modules go, with his yes.
  **The repairs are done** (2026-12-30): the findings were gone through with the maintainer one by one and built; `dev/units/uniform_masks/tests/report_2026-12-30.html` says what was decided and what
  changed, with seven decisions, four pieces of wording and seven open questions, all answered by him the same day and built (the page says how), and `tests/findings.md` there has every row with its state (129 rows, 18 open). Three expected failures are left, the norm through
  orthogonalization at extreme sizes, set aside by him. New with the repairs: the type language states that a stack is empty (`Spec(limitations='C=()')`, `docs/type_patterns.md` section 7); a census in
  CI counts which functions the suite calls with each block of axes empty and nonempty (`tools/signature_comments.py groups`); the tests of the uniform layer cover the stacks and the jets both ways.
  New with the answers to the open questions: every join of the uniform layer refuses pieces stored at different padded widths, and `widened` exists for every kind of piece; on a return the type language
  states a property on condition of another, `P if x is Q`.
  **What is left of the arc, in the order agreed with him** (2026-12-30): (1) the ledger of what the older tests hold that no new file does, by reading, test by test (started); (2) the examples and how-do-I pages that
  run the old classes are converted, before the removal, since CI runs them; (3) the older tests and the old uniform code go, with his yes (the edge weights in `experimental/` stay: only their branch for the old
  bundled classes goes); (4) the docs pages on the uniform layer are rewritten, and what `import t3toolbox` offers for it is decided with him; a page on cutting and joining, `docs/segments.md`, is being
  drafted for him to read; (5) each open finding gets an end, release notes, the unit is archived, and `uniform-masks` is merged into `graded-messages` (not into `main`: the unit is one piece of the work on that
  branch, and the next unit is chosen then).
  - The stacks `K` and `C` need another look from first principles (the maintainer, 2026-12-29, after findings 72 and 21): a unit of its own now, U30, `dev/units/stacking/`.
  - `dev/als_cg_recon/` and `dev/test_tensors_recon/` are the maintainer's reconnaissance from parallel sessions: not
    units yet, and not to be changed by a session that was not asked to.
- Ready to start: U12, U17's rewrites (he sees two or three sketches first), and the small items of U24.

## The units of work

Each unit has a page, `dev/units/<folder>/README.md`: its purpose, the kind of session it needs, what it depends on,
its items (each with where it came from and how it was checked against the code on 2026-12-20), records not to plan
from, what to read first, and its questions for the maintainer. Many also have `carried_over.md`, the live parts of
older notes copied verbatim. The order is the maintainer's (2026-12-20: "These units and their ordering is mostly
right"), given by the dependencies; units with him run one at a time, the independent lists run beside them.

Kinds of session: **with him** (interactive throughout); **plan, then build** (a planning session with him, then
independent work); **a ruling / a decision, then a list**; **a list** (independent work through small items).

**Open, 21:**

| When | Unit | State | Waits on | Session | Page |
|---|---|---|---|---|---|
| Now | U25 The uniform layer: masks apart from supercores | in progress on `uniform-masks`; the new package `t3toolbox/uniform/` done, fitting and a rank continuation driver with it; what to move or drop is settled and built; its tests are written anew, all 46 families (2026-12-29), and the repairs their findings called for are built (2026-12-30); then the ledger, and the old modules go | the decisions and the wording in `units/uniform_masks/tests/report_2026-12-30.html`, and his word to start the ledger | in conversation with him | `units/uniform_masks/` |
| After U25 | U31 The sampling engine: a closed end's vector goes into the end cores first | prototyped on a copy 2026-12-30: about 120 lines in the engine's driver, the same values to rounding, a Hessian product 2.25 times faster at three sites and 1.3 at six, compiling longer; nothing built in the library | U25; three questions for him (the setting's name, its default, the other callers) | build from the prototype | `units/closed_ends/` |
| After U25 | U36 The augmented frames | **built on both layers** (2027-01-01): growing a frame and aligning it with a covector, taken apart. Open, an investigation: fits that are stuck at the start of a level, and how often alignment prevents it | U25 | with him | `units/augmented_frames/` |
| An issue, on hold | The Riesz map has no inverse: there is no function from a tangent vector `u` to the covector `v -> <u, v>` on the manifold | noted 2027-01-01. Where it is needed, a vector's coordinates are copied into a `T3Cotangent` (`docs/howdoi/tangent_vectors.md`, `docs/howdoi/modes.md`). That is not a map of vectors: it is right for gauged coordinates at an orthonormal frame, and gives another covector for other coordinates of the same vector, with no error. And the result does not hold the covector's values on the frame, which the alignment reads. Thought of: `MANIFOLD.riesz_inverse(u)` on both layers, the covector of the tensor of `u` (`tv_t3_to_cotangent` computes it, once told how the legs of `u` join those of the frame) | nothing | on hold | here |
| After U25 | U35 `orthonormalized`: to be investigated | noted 2026-12-31 by the maintainer ("Orthonormalized has many problems"); what is known is on its page, as material | U25 | with him | `units/orthonormalized/` |
| After U25 | U34 The cost of a sweep that is accurate column by column | noted 2026-12-31: since `50b469006` every orthogonalizing step takes two SVDs, which costs every caller, the retraction of a manifold fit among them (15 to 65% on compiled sweeps, by the implementer); a flag, or one SVD where no singular basis is needed | U25 | measure first | `units/sweep_cost/` |
| A candidate | U33 The alignment of a segment in an environment | noted 2026-12-30: the alignment is defined for a whole chain with closed ends; the end cores are what a segment sends out, and the method has no information about them; with it two proposals of 2026-12-31, neither settled: the messages that go out of a frame, and every object fits its environment, widths included | nothing | not planned | `units/alignment_of_a_segment/` |
| When he chooses | U32 Where the test suite's time goes | noted 2026-12-30: CI takes about an hour, the new uniform tests a few minutes; shares by theme from recorded durations, no clean timing yet | U25, whose jit tests are to be the model | three timed runs, then a list with him | `units/suite_time/` |
| When he chooses | U12 The optimizers after the mini-arc | not planned; one item agreed | nothing | plan, then build | `units/optimizers/` |
| When he chooses | U17 Rewrites toward the mathematics | mechanical part done 2026-12-22; the rewrites wait on sketches | nothing | sketches shown, then a list | `units/readability/` |
| After the straightforward units | U15 Shared factors: what "tied" promises | arithmetic and counts fixed 2026-12-23; the rest waits | nothing | plan, then build | `units/shared_factors/` |
| Beside the others | U24 After the performance arc: follow-ups | opened 2026-12-25: small faults of the kind the arc fixed, things to measure on a GPU, engine efficiencies listed and not built, stale text | nothing (a GPU machine for its part B) | a list; two questions for him | `units/performance_followups/` |
| When he chooses | U11 Per-site data: the packed layout | not planned; its first item is the answer on open legs, which came from U10 | nothing | with him, then build | `units/packed_layout/` |
| When he chooses | U27 What it means for two objects to be equal: the kinds, and one name for each | noted 2026-12-28; small | nothing; good before U19 | with him | `units/equality/` |
| When he chooses | U28 The uniform edge weights with their masks apart | an idea with a trial, noted 2026-12-28 | U25 | the design, with him | `units/uniform_weights/` |
| When he chooses | U29 Precision: single, double, and what the library promises | noted 2026-12-29, set aside from U25; tests are in double precision until then | nothing; good before the jax tests are looked at again | with him, from first principles | `units/precision/` |
| When he chooses | U30 The stacks `K` and `C`, from first principles | noted 2026-12-29: two findings in one day (stacking pieces that have a frame stack; `transport` to more new frames than old) and the maintainer's sense that the design needs another look; the two narrow repairs are made | nothing | with him, from first principles | `units/stacking/` |
| When he chooses | U26 The arrows checked outside the sampling engine | a candidate, noted 2026-12-26; not sized | nothing | plan, then build | `units/leg_typing/` |
| Late | U19 The API surface and names | not started | U2, most building | with him | `units/api_surface/` |
| Late, by page | U21 How-do-I pages | the sampling pages can be written now | the unit each page names | writer and critic, then him | `units/howdoi/` |
| Late | U22 Release documentation (P19) | not started | every interface-changing unit | with him | `units/release_docs/` |
| Last | U23 Release mechanics | — | everything | one more check, then his go-ahead | `units/release/` |

**Done and archived, 15** (each folder's `ARCHIVED.md` says how every item ended and where the rest went):

| Unit | What | `dev/archive/` |
|---|---|---|
| U1 | Fitting layers | `fitting_layers_2026-12-21/` |
| U2 | Annotations and the type language | `annotations_2026-12-22/` |
| U3, U4, U20 | Docs corrections, bug list, CI and tests | `docs_bugs_ci_2026-12-21/` |
| U5, U6, U10 | The performance arc: the contraction order, measurements on GPUs, the performance options | `performance_2026-12-25/` |
| U7 | What padding may hold | `padding_2026-12-23/` |
| U8 | Boundary conventions across the library | `boundary_conventions_2026-12-23/` |
| U9 | The engine at its boundaries: messages | `engine_boundaries_2026-12-23/` |
| U13 | Gauges, closeness and tolerances | `numerical_checks_2026-12-22/` |
| U14 | Rank 0, `d = 1`, non-minimal points, uneven stacks | `degenerate_points_2026-12-23/` |
| U16 | Weights and regularizers: the experimental folder | `weights_2026-12-22/` |
| U18 | Gaps between the layers | `layer_gaps_2026-12-22/` |


**Before building from a unit's page, talk its items through with him.** The lists were checked on 2026-12-20, and in the units done since, many items turned out to be out of date or already settled.

Beside the units: `dev/paper/` (the math notes' deferred glossary rows and the reference paper) and `dev/parked/`
(ideas waiting on a use case).

## Standing facts

- The check after a change is `tools/run_gate.sh affected` (add `docs-check` when docs or docstrings changed); four
  workers (`-n 4`) on the maintainer's laptop; one heavy run at a time. The full suite takes about half an hour
  there; before a push, run at least the test files of every module touched.
- Read `docs/contributor/boundary_internals.md` before touching boundary legs, a frame's end cores or where the engine's
  sweeps start. Forcing boundary size 1, or closing a leg inside a function to make a caller work, has been refused by
  the maintainer many times.
- The gate's `affected` step chooses tests by coverage, so it cannot see a test that inspects signatures or scans the source. Run
  these by hand after a change to a signature or a docstring: `tests/test_sampling_functions.py` (it lists the sampling functions'
  parameters), `tests/test_signature_comment_ratchet.py`, `tests/test_import_graph.py`, `tests/test_howdoi.py`, and
  `python tools/check_signature_columns.py`. CI also checks signature comments against the values the tests pass
  (`T3TOOLBOX_TYPE_TEST_MODE=FOLDER` while running tests, then `python tools/signature_comments.py check-findings FOLDER`): a new
  test that calls a function with an input its signature does not state fails there and nowhere else.
- Two tests fail now and then, for reasons not in the code under change: `tests/test_t3m.py::test_wide_legs` (it draws unseeded
  tensors, and its bound of 2 fails for about one seed in eight; whether 2 is the right bound is the maintainer's) and
  `tests/test_augmented_frame.py::TestStepInvariances::test_float32` ("SVD did not converge"). Rerun before reading anything into them.
- A test of a fit asserts what the fit claims (its stop, its answer), not how many steps it took, and leaves a tolerance room above
  the floor rounding sets: the path of an optimization differs by rounding between machines (the maintainer, 2026-12-25).
- Measurements at scale need a GPU machine, which the maintainer rents and starts; the scripts and how to rerun them are in
  `dev/archive/performance_2026-12-25/gpu_closing_2026-12-25/README.md`. No conclusion from small timings on a CPU. A synthetic
  target is scaled to norm about 1 and given a decaying spectrum, and its effective sample count `(sum y^2)^2 / sum y^4` is looked at
  before a fit that does not converge is read.
- One commit on `graded-messages` does not import (`61687421`; the next completes it): a bisect should skip it.
- `tools/signature_comments.py` writes its reports (`report`, `check-report`) to the git-ignored `tool_reports/` at the
  repository root.
- A record of decisions recorded firmer than given, or made by an agent, is Part B of
  `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`: a caution list, not decisions.

## Where finished work is

`dev/archive/`: a dated folder per closed body of work, each with an `ARCHIVED.md` (or `README.md`) saying what it holds
and where its live parts went. Besides the units above:

| Folder | What |
|---|---|
| `matcher_arc_2026-12-20/` | the matcher arc (was `dev/validator/`), with its last briefs and the answered `OPEN_QUESTION_extension_surface.md` |
| `refactor_notes_2026-12-20/` | the sampling refactor's ten documents, story and tools (was `dev/refactor/`); `names_after_the_redesign.md` |
| `simplification_surveys_2026-12-08/` | the simplification arc's surveys and candidates (was `dev/simplification/`) |
| `howdoi_pages_2026-12-05/` | the how-do-I pages' working notes and `LIBRARY_FINDINGS.md` (was `dev/howdoi/`) |
| `simplification_redesign_2026-12-14/` | the redesign of frames, tangents and geometries |
| `reorganisation_2026-12-20/` | how this layout was derived |
