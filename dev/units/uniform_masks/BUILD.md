# Building U25: how a piece is built, and where the build stands

For whoever orchestrates the build, most likely a session with none of the conversation in which the plan was made.
Read `STATEMENT.md` (the meaning and the rules, cited here by letter), then `PLAN.html` (what is being built and what
remains), then this page, then the page of the step at hand in `steps/`. `obsolete/` holds the earlier plan and the
full log of steps 1 to 3 with every decision and reversal: consult it to learn why something was built as it was,
never to learn what to build.

## Next action

**0. FIRST: `STATEMENT.md` is to be rebuilt once more (the maintainer, 2026-12-26, on its first rewrite).** His words:
"Something is wrong with this. It muddles behavior in the frontend and the backend and the rules seem weird and overly
specific where they should instead fall out from general principles. One that immediately stands out is Point 4: 'A
function takes a mask only if what it computes...'. In the backend this is true but in the frontend it is not. The
broader principle is that in the backend we (a) assume the masks are already applied and the real slots fit together,
and (b) provide tools in the backend for the user to apply the masks and check the real slot alignment. In the frontend
we make functions take masks anywhere that masking would be meaningful; 'when in doubt, break it out'. For example,
norm in the frontend must be a standalone and take a mask with no default. The user must supply 'None' to mean all real
slots." So: a few general principles, with the backend and the frontend kept apart, and the specific rules shown as
what follows from them, not as a flat list. The orchestrator proposed seven principles to him and asked one thing
(whether a backend function that takes masks also assumes its inputs are already masked); rebuild the statement when he
answers, then `PLAN.html` section 3 and the rule letters cited in it and in this page. The agent rewriting the step
pages was told to pause (it resumes with the rebuilt statement); the auditor continues, with the principle added to
its brief (it also lists backend functions that apply masks to their inputs on a caller's behalf).


1. **The build is paused** (the maintainer, 2026-12-26). No piece is started until he has seen the audit. The stopping
   point is the commit `b0d2f211b` (the algebra carries the shape), verified and pushed.
2. The plans are rewritten as a direction: `STATEMENT.md`, `PLAN.html` and this page are done. **Two agents are at work
   (launched 2026-12-26, night); their reports arrive as messages:**
   - one rewrites the step pages `steps/S3.md` to `S8.md` against the statement, the plan and the code, and moves the old
     step pages and `S3_shape.md` to `obsolete/steps/`. When it reports: read its issues, add them to `PLAN.html`
     section 7, check `git show --stat` (only `steps/` and `obsolete/`), push.
   - one audits what steps 1, 2 and 3 built against `STATEMENT.md`, rule by rule, and writes `reports/AUDIT.md`. When
     it reports: write the maintainer a page of tables from it (`reports/AUDIT.html`: the findings by kind and
     seriousness, each with what the builder would do), send it to him, and fix nothing before he has seen it.
3. Other folders of the unit still to bring in line or mark: `README.md` (the unit's page: its table of files and of
   steps), `proto/`, `census/`, `experiments/`, `history/` (evidence taken before the design changed: `PLAN.html`,
   section 10, says how to read each; `history/` can move under `obsolete/`), and `dev/HANDOFF.md`'s paragraph on U25.
4. After his word on the audit: step 3 resumes at "the shape on the supercores, sampling" (`PLAN.html`, section 5).

## How the build is run

| The maintainer's instruction (2026-12-25) | What it means here |
|---|---|
| "Please orchestrate using Opus agents so you can preserve your context as long as possible." | The orchestrator briefs, verifies and decides. Implementers are agents on the Opus model, one at a time. The orchestrator does not read large diffs: it verifies by running checks, reading `git show --stat` and the implementer's report, and seeing the new behaviour directly in a few lines of Python. |
| "The test suite takes a long time to run. You have permission to use judgement about how much of the suite needs to be run in each piece." | A piece runs the tests its change can reach. The whole suite runs on CI at every push and before a step is called done. |
| "This is a big arc ... try to help your future self with less context." | This page and the step pages are kept current after every piece. |
| "I want to make sure the target is right, but I don't want to micromanage the implementation." | Decisions inside a step are the builder's. What changes the target goes to him as a question, with the builder's real view and the case that forces it. |

**A piece** is one logical change, small enough that its diff could be read. The orchestrator writes a brief; an
implementer builds it, tests it, commits it on the branch `uniform-masks` and reports; the orchestrator verifies and
pushes. A step closes with CI green, a report for the maintainer in `reports/`, and a fast-forward of
`graded-messages`.

**The machine:** 4 cores, 13 GB; at most 4 workers; one heavy run at a time. The Python to use and the gate's `PATH`
are given in each brief and never written into a committed file.

## The standing part of a brief

Every brief tells the implementer to read this section and follow it, and adds only what is the piece's own.

- **Read first:** `STATEMENT.md` (all of it: it is short); `PLAN.html` sections 2 to 6; the page of the step; the
  project guide. `obsolete/` is not to be read for direction.
- **The forms** (rule A1): supercores `(tucker_supercore, tt_supercore, shape)`; masks `(tucker_edge_mask,
  tt_edge_mask)`; a frame `(D, U, L, R, shape)` with masks `(down, up, left, right)`. The models to copy are in
  `t3toolbox/backend/algebra/`: `ut3_even_out` (a function of the supercores), `ut3_direct_sum_masks` (a function of
  masks), `ut3_masking._read_through_shape` (the mode axis).
- **No compatibility form.** A function changes together with every caller: the frontend, other backend functions,
  `backend/optimization/`, `experimental/`, the examples, the how-do-I pages, the tests. Search the tests for a
  module's name as well as its functions' names. **A frontend user sees no change** until step 7.
- **The rules most often broken by a well-meant shortcut:**
  - no width from the values of a mask (D2);
  - no slot of a leg moved, and no refusal added so that another function works (E2);
  - nothing said, checked, cleaned or asserted about junk slots; no test with nan or inf in them; the one thing tested
    is that finite junk on the way in changes no real output (C1 to C3);
  - a backend function compares no masks (F3); it reads mask values only in arithmetic at fixed shapes (A4);
  - a shape mismatch is a structural error from the backend function, in every mode (B2);
  - the type language is not extended;
  - anything that changes what a frontend user sees, or touches a rule marked firm, comes back as a question.
- **Do not edit** `CLAUDE.md`, `STATEMENT.md`, `PLAN.html` or this page. Notes go at the end of the step's page, in a
  section "Found while building".
- **Tests:** a row for each function of the supercores in `tests/test_uniform_chain_functions.py` (against a dense
  computation, no masks, no ragged layer, a stack `C`, and `K` where there is one; `n`, `r`, `N` and the mode sizes all
  different; finite junk past the real mode sizes); a case in `tests/test_dispatch.py` for a new function; a test that
  goes only through the frontend passes unchanged. `tests/_masking_caller.py` has the helpers of a caller with masks.
- **Run:** the test files of the modules touched; `tools/run_gate.sh -n 4 affected docs-check` (about half an hour);
  by hand, because coverage cannot see them, `tests/test_sampling_functions.py`, `test_signature_comment_ratchet.py`,
  `test_import_graph.py`, `test_howdoi.py`, `test_dispatch.py`, `test_ragged_twins.py`, `test_comment_checks.py`,
  `python tests/test_what_functions_ask.py`, `python tools/check_signature_columns.py`; and TEST MODE, which only CI
  runs otherwise: the changed test files with `T3TOOLBOX_TYPE_TEST_MODE=<an empty folder>`, then
  `python tools/signature_comments.py check-findings <that folder>` (an unlisted finding fails CI although every test
  passes). The lists `comment_check_findings.json`, `what_functions_ask.json`, `ragged_twin_differences.json` and the
  signature baseline follow as the tests ask. `s = match_types(f, locals())` has to be a function's own first statement.
- **Two tests fail now and then for reasons of their own:** `tests/test_t3m.py::test_wide_legs` and
  `tests/test_augmented_frame.py::TestStepInvariances::test_float32`. Rerun before reading anything into them.
- **Commits** on `uniform-masks`, not pushed, one logical change each, with explicit paths (never `git add -A`), a
  message that says what changed for a reader of the library, and the two trailer lines given in the brief. A
  `CHANGELOG.md` entry for a changed signature of the raw backend.
- **Report:** the commits; the signatures as built; what was run, with counts; where the code disagreed with the
  pages; what was left; questions for the maintainer, each with what the implementer would do.

## The orchestrator's own rules

Each was learned by breaking it.

| Rule | |
|---|---|
| Before a push, read `git log origin/uniform-masks..HEAD` in the same command as the push, and push by commit id. | An implementer's commit made seconds earlier went out unverified three times. |
| After a fix of your own, run `tools/run_gate.sh -n 4 affected`. | A fix checked on hand-picked tests broke another test. |
| A push of anything outside `dev/` starts CI and cancels the run in progress on the branch. | Hold a push while a CI result is wanted. |
| Before removing or adding a refusal, or choosing where a leg's slots go: say what the pictures of `STATEMENT.md` give, and look for a ruling. If it touches one, ask. | Three designs were built and taken out again. |
| When the maintainer proposes a design, give your real view first, then record. | "I want your pushback and opinions on my proposal, not blanket acceptance." |
| A relaxation of what is refused is put to him as a question, with the case that forces it. | He ruled on "widths may differ" without the case, and an implementer built the opposite and took it out. |
| Nothing goes into `CLAUDE.md` before he has seen the words. | |
| A scripted edit of a page is followed by parsing it and counting its rows. | A helper deleted table rows twice. |

## State

| Step | State | Where |
|---|---|---|
| 1. Widths | Done and merged into `graded-messages`. | `reports/STEP1.html` |
| 2. Legs | Done and merged. | `reports/STEP2.html` |
| 3. The backend's functions of the supercores | In progress; paused for the audit. What is built and what remains: `PLAN.html`, section 5. | `steps/S3.md` |
| 4 to 8 | Not started. | `steps/S4.md` to `S8.md` |

Step 3's commits on `uniform-masks`, in order:

| Commit | What |
|---|---|
| `f706399fb` | `reverse`, `segment`, `concatenate`, `widened`, `stack`, `unstack` take the supercores alone; functions of masks beside them |
| `81c124842` | the sampling functions and `ut3_unscale_modes` take the supercores alone |
| `30fff3647` | the sampling engine takes no masks; `fit_variables` masks for it |
| `fe279b4e4` | `to_dense`, the direct sums, `corewise_add` |
| `939411794` | `norm`, `inner`, `squash_tails`, `scale`, `even_out` |
| `f66b721fd` | the derivatives of the inner product; the curvature data |
| `b0d2f211b` | the shape on the supercores, for the algebra |

## Notes for later steps

What the pieces built so far found, kept where a later step needs it.

| For | Note |
|---|---|
| Step 3, sampling | The sampling functions, `ut3_unscale_modes` and `ut3_full_sum` take two arrays; `ufv_point_cores` returns two; the frontend's `_masked` returns a pair for them; `fit_variables` masks the data, a full weight and the index, which copies the data on jax; `packing._notes` and `frame_form` word their refusals for the old call form. All of it changes when the shape reaches sampling. |
| Step 3, sampling | An old fault that the engine without masks cured: a uniform transpose with an open leg and a seed with a stack `K`. Older and still there: `UniformTuckerTensorTrain.probe` and its three derivatives refuse a `BoundaryMessage` as `incoming_right` although their signatures allow it. |
| Step 3, frames | `ufv_segment` and `utv_segment` will need an entry in `ragged_twin_differences.json` as `ut3_segment` did; an array with two axes at one bond needs one too. Copy the pair `ut3_squash_tails`, `ut3_squash_tails_masks`. |
| Step 4 | Read through `shape`, an orthogonalization can complete its basis past a real mode size, so "orthogonal" holds on the real mode sizes only. A stated property of `_ut3_left_orthogonalized` was removed for that reason; every function that promises an orthogonal form will meet it. |
| Step 4 | `N[i] <= N` cannot be written in a signature of supercores; the helper that reads through `shape` and `ut3_to_dense` check it; reverse, cut, join and the direct sums do not. |
| Step 4 | A sweep can return width `min(n, N)` or `min(n, r*r)`; a function that keeps its input's widths widens back. The property `prefix masks` speaks of interior edges only. |
| Step 4 | Backend functions that refuse on mask values today, to move to the caller (rule F3): `PLAN.html`, section 7, issue 1. |
| Step 5 | The engine's programs no longer depend on the rank pattern; the geometry's own programs still have masks in their keys. For ranks 1, 2, 3 at one width a jitted fit compiled 17, 11, 11 programs after the engine lost its masks. |
| Step 6 | The aligned loop of the augmented start computes its blocks from integers and has no block arguments; `ufv_augmented_centers` refuses a frame whose leg has other real slots than the old one's. |
| Step 7 | `ut3_leaf_structure` has no caller left. The three `ut3_` twins of the inner product's sweep functions add only a typed signature. A matrix given as a boundary of `inner` is taken as given. `widened` may need `N=`. |
| Step 8 | `docs/contributor/uniform_internals.md`, the glossary and the project guide's "Ragged and uniform" still describe masking on entry and static masks. `dev/units/release_docs/P19_owed_by_the_redesign.md` has a stale line on the sweep. |
| Sizing | An implementer's piece took 60 to 120 minutes and 300 to 700 thousand tokens; the gate's `affected` step about half an hour. |
