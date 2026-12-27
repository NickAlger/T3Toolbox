# Building U25: how a piece is built, and where the build stands

For whoever orchestrates the build, most likely a session with none of the conversation in which the plan was made.
Read `STATEMENT.md` (the meaning: seven principles and what follows, cited here by the number of the principle), then `PLAN.html` (what is being built and what
remains), then this page, then the page of the step at hand in `steps/`. `obsolete/` holds the earlier plan and the
full log of steps 1 to 3 with every decision and reversal: consult it to learn why something was built as it was,
never to learn what to build.

## Next action

**The build has resumed.** The maintainer has read the statement and the plan, settled issues 1 to 18, and asked the
builder to continue while he is away. Issues 19 to 29 of `PLAN.html`, section 7, wait for him (28 and 29 are the two
questions of the audit); none of them stops step 3. The stopping point before the audit was the commit `b0d2f211b`.

The queue, one implementer at a time, in this order. Each brief points at "The standing part of a brief" below, at
`STATEMENT.md`, and at the findings of `reports/AUDIT.md` it names (that file cites the statement's earlier lettered
rules: read its findings for where and what, and the statement for why).

| Piece | What | From |
|---|---|---|
| 3x1, small fixes: **done** | `local_model(x, base_point=p)` refuses a `p` whose boundary leg has other real slots than `x`'s, with `ut3_require_same_slots`, and a test. An `entries` index that is a concrete jax array is checked as a numpy one is, **only if that stays simple; if it starts to need decisions, leave it out and say so**. The text that is false today, and the leftovers. | Audit findings 1, 2, 14 (its first contradiction), 15, 16 (the two false pages), 17, 19, 20, 22; `steps/S3.md` piece 6 |
| 3x2, junk: **done** | The tests and helpers that require zeros in junk slots compare real entries instead; docstrings that promise zeros lose the clause; the two docs pages that require a finite fill say that nan or inf there is the caller's. No code is added to zero anything. | Audit findings 11, 12, 13; principle 7 |
| 3x3, returns: **done** | A backend function of the supercores returns its two arrays alone when the shape is the one it was given, and a shape only when it made one; a function that takes masks returns masks only when it made new ones; a direction, a gradient or a Hessian shaped like the supercores is a bare pair; the two functions that give a chain's closing vectors take widths and no masks. Applied to everything step 3 has built. | The statement, "In both layers", the row on returns; audit findings 9, 23. The maintainer confirmed the reading, and added that it holds of masks too: a function that leaves the masks unchanged does not return them. |
| then | `steps/S3.md`, its pieces 1 to 5 and 7, as that page cuts them (piece 6 is in 3x1). **Held for one answer:** with the returns cut, the commonest raw call became `ut3_to_dense((*ut3_apply_masks(x[:3], x[3]), x[2]))`, and chains re-bundle the shape at every step. The builder put to the maintainer whether the shape should be an argument of its own in the backend (`cores` is then the two arrays; operands in one space share one `shape` argument; a function returns `cores`, and a new shape only when it makes one). The sampling piece adds the shape either way, so it waits for his answer; the tables of `steps/S3.md` still show a direction with a shape and are wrong there. | |

After each piece: verify (its tests rerun, the new behaviour seen directly, `git show --stat`), list what is unpushed,
push by commit id, read CI, update the state table below, brief the next. When the maintainer answers issues 19 to 29:
put each answer into `STATEMENT.md` or the step page it belongs to, as a statement of the design with its reason, and
remove the issue from the plan's list.

## How the build is run

| How | Why |
|---|---|
| The orchestrator briefs, verifies and decides. Implementers are agents on the Opus model, one at a time. The orchestrator does not read large diffs: it verifies by running checks, reading `git show --stat` and the implementer's report, and seeing the new behaviour directly in a few lines of Python. | The arc is longer than one session's context. The orchestrator's context is what carries the design, so it is spent on decisions, not on diffs. |
| A piece runs the tests its change can reach. The whole suite runs on CI at every push and before a step is called done. | The suite takes a quarter of an hour or more on this machine; a piece's reach is usually much smaller. |
| This page and the step pages are kept current after every piece. | A later session starts with none of this conversation. |
| Decisions inside a step are the builder's. What changes the target goes to the maintainer as a question, with the builder's own view and the case that forces it. | He wants the target right and does not want to manage the implementation. |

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
- **The forms**: supercores `(tucker_supercore, tt_supercore, shape)`; masks `(tucker_edge_mask,
  tt_edge_mask)`; a frame `(D, U, L, R, shape)` with masks `(down, up, left, right)`. The models to copy are in
  `t3toolbox/backend/algebra/`: `ut3_even_out` (a function of the supercores), `ut3_direct_sum_masks` (a function of
  masks), `ut3_masking._read_through_shape` (the mode axis).
- **No compatibility form.** A function changes together with every caller: the frontend, other backend functions,
  `backend/optimization/`, `experimental/`, the examples, the how-do-I pages, the tests. Search the tests for a
  module's name as well as its functions' names. **A frontend user sees no change** until step 7.
- **The rules most often broken by a well-meant shortcut:**
  - no width from the values of a mask (principle 6);
  - no slot of a boundary leg moved, and no refusal added so that another function works (principle 5);
  - nothing said, checked, cleaned or asserted about junk slots; no test with nan or inf in them; the one thing tested
    is that finite junk in rank slots changes no real output of a frontend function, and finite junk past a real mode size none anywhere (principle 7);
  - a backend function takes masks only where its computation needs to know which slots are real, and compares no two operands' masks (principle 3);
  - a shape mismatch is a structural error from the backend function, in every mode (principle 2);
  - the type language is not extended;
  - anything that changes what a frontend user sees, or touches a principle, comes back as a question.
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

| Rule | What happened without it |
|---|---|
| Read `git log origin/uniform-masks..HEAD`, then push by commit id, as two separate commands. | An implementer's commit made seconds earlier went out unverified, more than once. |
| After a fix of your own, run `tools/run_gate.sh -n 4 affected`. | A fix checked on hand-picked tests broke another test. |
| A push of anything outside `dev/` starts CI and cancels the run in progress on the branch. Hold a push while a CI result is wanted. | A wanted result was lost. |
| Before removing or adding a refusal, or choosing where a boundary leg's slots go: work out what the principles and the pictures of `STATEMENT.md` give. If they do not settle it, ask. | Three designs were built and taken out again. |
| When the maintainer proposes a design, test it against the facts and say what you think, including what your own alternative costs, before recording it. | A proposal was recorded unexamined; the examination, when asked for, changed the design. |
| A relaxation of what is refused is put to him as a question, with the case that forces it. A remark made in passing is not a decision. | He ruled without the case, and an implementer built the opposite of what was needed and took it out. |
| Nothing goes into `CLAUDE.md` before he has seen the words. | |
| A page states the design in the builder's own words, reasoned from the principles. It does not quote the maintainer. | Words said in a conversation depend on its context; quoted in a page they are followed where they do not apply, and they stand in for reasoning that was not done. |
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
| `e2eae724e`, `10830b95a` | a backend function returns a shape only when it makes one (`ut3_reverse`, `ut3_segment`, `ut3_concatenate`) and its two arrays otherwise; a direction, a gradient and a Hessian are bare pairs; the closing vectors of a tangent's chain are made from widths, with no masks |
| `829e0397f`, `5993f647b` | no test requires zeros in junk slots (26 test files compare real entries); no docstring or page promises them or requires a finite fill |
| `ac20e2d9d`, `a327d4168`, `7bb44ef9c` | the small fixes after the audit: `local_model` refuses a base point on other boundary-leg slots; `ut3_leaf_structure` removed; a closing vector's length checked from a width (`ut3_masking._require_leg_width`); text that was false |

## Notes for later steps

What the pieces built so far found, kept where a later step needs it.

| For | Note |
|---|---|
| Step 3, sampling | The sampling functions, `ut3_unscale_modes` and `ut3_full_sum` take two arrays; `ufv_point_cores` returns two; the frontend's `_masked` returns a pair for them; `fit_variables` masks the data, a full weight and the index, which copies the data on jax; `packing._notes` and `frame_form` word their refusals for the old call form. All of it changes when the shape reaches sampling. |
| Step 3, sampling | An old fault that the engine without masks cured: a uniform transpose with an open leg and a seed with a stack `K`. Older and still there: `UniformTuckerTensorTrain.probe` and its three derivatives refuse a `BoundaryMessage` as `incoming_right` although their signatures allow it. |
| Step 3, frames | `sharing.ufv_tied_coordinates_residual` reads the result of `ufv_share_tucker_coordinates` raw, so junk there makes a tied vector count as untied: the one place found where library code reads junk. About a dozen tests use `zero_padding=False` to get junk into an input and nothing checks that it does; when that option goes (step 7) they use `tests/_junk.py`. |
| Step 3, frames | `ufv_segment` and `utv_segment` will need an entry in `ragged_twin_differences.json` as `ut3_segment` did; an array with two axes at one bond needs one too. Copy the pair `ut3_squash_tails`, `ut3_squash_tails_masks`. |
| Step 4 | Read through `shape`, an orthogonalization can complete its basis past a real mode size, so "orthogonal" holds on the real mode sizes only. A stated property of `_ut3_left_orthogonalized` was removed for that reason; every function that promises an orthogonal form will meet it. |
| Step 4 | `N[i] <= N` cannot be written in a signature of supercores; the helper that reads through `shape` and `ut3_to_dense` check it; reverse, cut, join and the direct sums do not. |
| Step 4 | A sweep can return width `min(n, N)` or `min(n, r*r)`; a function that keeps its input's widths widens back. The property `prefix masks` speaks of interior edges only. |
| Step 4 | Backend functions that refuse on mask values today, to move to the caller (principle 3): `PLAN.html`, section 7, issue 1. |
| Step 5 | The engine's programs no longer depend on the rank pattern; the geometry's own programs still have masks in their keys. For ranks 1, 2, 3 at one width a jitted fit compiled 17, 11, 11 programs after the engine lost its masks. |
| Step 6 | The aligned loop of the augmented start computes its blocks from integers and has no block arguments; `ufv_augmented_centers` refuses a frame whose leg has other real slots than the old one's. |
| Step 7 | `ut3_leaf_structure` has no caller left. The three `ut3_` twins of the inner product's sweep functions add only a typed signature. A matrix given as a boundary of `inner` is taken as given. `widened` may need `N=`. |
| Step 8 | `docs/contributor/uniform_internals.md`, the glossary and the project guide's "Ragged and uniform" still describe masking on entry and static masks. `dev/units/release_docs/P19_owed_by_the_redesign.md` has a stale line on the sweep. |
| Sizing | An implementer's piece took 60 to 120 minutes and 300 to 700 thousand tokens; the gate's `affected` step about half an hour. |
