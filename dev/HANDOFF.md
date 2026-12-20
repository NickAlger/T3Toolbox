> **2026-12-20: `dev/` is about to be reorganised.** Read `dev/REORGANIZATION_2026-12-20.html` first (the state of `dev/`, what is done,
> the proposed units of work, the archival plan, nine questions for the maintainer) and its companion
> `dev/REORGANIZATION_2026-12-20_items.md` (every open item under its proposed unit). Nothing has been moved yet: the maintainer decides
> first. Until then the sections below stand, with these corrections: the matcher arc is finished, including a removal of old acceptances,
> a rebuilt padded start and six follow-up items (commits `52cb1c95`, `11493cc8`, `94a5a713`); the list of known mismatches between
> signatures and calls is empty; one decided change may be uncommitted in the working tree (the frontend `fitting.probe_rescale_modes` and
> `apply_rescale_modes` becoming re-exports of the backend functions: run the whole gate, then commit). The surveys the reorganisation
> rests on are on the maintainer's scratch drive, not in the repository.

# T3Toolbox — current handoff

_Rewritten 2026-12-06, at the consolidation of the refactor's notes. The handoff as it stood until then
(the 2026.5.0 release record, three weeks of dated "resume here" blocks, the older backlog) is archived
verbatim at `dev/archive/handoff_2026-12-05_pre-consolidation.md`; older ones are beside it. This file
says where we are and what is next, and points to where the detail lives. Keep it to one screen or two. The entry for the
simplification arc was rewritten on 2026-12-14, when the redesign of frames, tangents and geometries was closed
out; the handoff as it stood just before is `dev/archive/handoff_2026-12-14_pre-closeout.md`._

## Where we are

- **Released:** 2026.5.0 (tag `v2026.5.0`, 2026-11-15; on PyPI). `main` has not moved since.
- **In progress, on the branch `graded-messages`:** the refactor of the sampling layer ("graded
  messages") and the arcs that grew out of it. Built: Part 1's slices P0 to P16, the jets (P4a to P4d),
  the data metric (M0 to M5), the packing arc (K0 to K7, which includes the old P20), seven small
  pieces on 2026-12-05, the `from_t3` slice on 2026-12-07, and on 2026-12-07/08 the word "flip" (for
  "turned"), the seed route for `c`, P17 and P18. The suite collected 2,090 tests then; 2,413 after the redesign below.
- **Not built:** the rest of Part 1: P19 (the documentation slice) and the check-in on `t3_corewise_frame`. The
  examples and the pages' code use the new interface; the pages' prose and the CHANGELOG still describe 2026.5.0. Nothing of the refactor is released,
  and the draft pull request #26 (which gives CI on every push) is not to be merged before Part 1 and
  Part 2 are both done.
- **The backend is in folders (2026-12-06, on the branch `backend-folders`).** Its modules moved, unchanged,
  into `t3toolbox/backend/{base,algebra,sampling,optimization,reference}/`, and `t3toolbox/corewise.py` is
  now `backend/base/corewise.py`; which module went where is the table in `dev/archive/backend_folders_2026-12-08/PLAN.md`.
  The documents in `dev/refactor/` and `CLAUDE.md` still write the old flat paths: read a folder into
  them. The CHANGELOG entry for the move belongs to the documentation slice, with the refactor's others.
- **A simplification arc was opened on 2026-12-08, before P19** (the maintainer's request), and its first and
  largest candidate is built and closed out: **the redesign of frame, base point, tangent, cotangent and geometry
  (ten slices, 2026-12-12 to 12-14; closed out 2026-12-14).** What it concluded is in the library's own documents:
  `CLAUDE.md` ("Objects, tiers and preconditions"), `docs/tiers_and_preconditions.md`, `docs/boundary_legs.md`,
  `docs/contributor/boundary_internals.md`, `docs/contributor/numerical_contract_catalog.md`. Its record (the
  specification, the plan, the build notes, the reports) is archived whole at
  `dev/archive/simplification_redesign_2026-12-14/`; `ARCHIVED.md` there says what is where. What it left to do was
  carried to the place of the work it belongs to:

  | What | Where |
  |---|---|
  | A reader of an older note needs the names of after the redesign ("coordinates" for "variations", `tangent_vectors.py`, `base_point`, `riesz`, one geometry for both layers) | `dev/names_after_the_redesign.md`; a line at the top of each older live plan points to it |
  | The candidates of the simplification arc not yet acted on (T2 to T20), the maintainer's rulings, ten questions that wait for him, what the redesign left in the code, and the `allclose` audit he asked for next | `dev/simplification/README.md` |
  | The planned work on graded boundary messages ("tier 3"): intended by the maintainer, not built, its place among the arcs not set. With it: the default environment (ones or open), an open right leg on the uniform probe, "PackedTensors", fitting an open tensor | `dev/graded_boundary_messages/README.md` |
  | For P19: every changelog item of the ten slices, the wrong answers fixed, the upgrade note for custom geometries and oracles, the stale pages | `dev/refactor/P19_owed_by_the_redesign.md` |
  | For Part 2: the leaves under an open leg, open legs as sample axes against leg letters, the costs accepted without measuring | `dev/refactor/IDEA_open_leg_leaves_for_part2.md`; `08_ROADMAP.md`, Part 2, "Inputs" |
  | Nineteen wrong answers and false statements the arc found that are still open | `dev/howdoi/LIBRARY_FINDINGS.md`, the section dated 2026-12-14 |

  Three things worth knowing before the next step. **The boundary:** read `docs/contributor/boundary_internals.md`
  before touching boundary legs, a frame's end cores or the engine's sweep starts; forcing boundary size 1, or
  closing a leg inside a function to make a caller work, has been refused by the maintainer many times. **The dry
  port** (`dev/dry_port_t3polynomial/`, P18) was run before the redesign and relies on names that are gone; it is to
  be rerun against the redesigned interface before it counts as a check. **One commit on the branch does not
  import** (`61687421`: a notes commit swept in two staged file moves; the next commit completes it); the maintainer
  chose to leave it, so a bisect should skip it.
- **The matcher arc is under way, on its own branch `matcher-arc`** (off `graded-messages` at `74f6bc35`), and **under way again since
  2026-12-18**. **To pick it up, read
  `dev/validator/STATUS.md`.** In one paragraph: a signature states what its arguments and its return are in its annotations,
  Python's type with a `Spec` beside it for shapes, stacks and spaces, in one formal language (`docs/type_patterns.md`); `match_types`
  reads them, as the first statement of a function, checks the arguments and returns the sizes; the test suite checks the
  returns (its test mode, a leg of CI). The guide's section is "Types in signatures" in `CLAUDE.md`.

  | Stage | State |
  |---|---|
  | Part A: the language, the parser, the tests | built 2026-12-14/15 |
  | B1 to B4: `contract` exact; linear algebra; chains and T3s; frames and tangents, with their frontends | built, the last on 2026-12-16; check-in page `dev/validator/checkin4_2026-12-16.html` |
  | Types moved from comments into annotations (the maintainer's idea, adopted 2026-12-15) | done in every file of B1 to B4 |
  | B5: the uniform layer, functions and classes; `LiftFactors` has one form in both layers | built, 2026-12-18 |
  | Returned objects say their structure (ranks that add, a tail squashed); `+`, `-`, `*` by `typing.overload` cases | built, 2026-12-18; the test suite checks returns |
  | B6 sampling | built, 2026-12-19, the dense reference included |
  | B7 optimization | built, 2026-12-19 (what the backend optimizers say of their point awaits the maintainer: `dev/optimizers_what_they_know_2026-12-19.html`) |
  | B8 the engine's entry | built, 2026-12-19 |
  | Closing (docs, tools, leftovers) | built, 2026-12-19; the report: `dev/validator/REPORT_matcher_arc_2026-12-19.html` |

- **Right after the matcher arc: the fitting mini-arc** (the maintainer, 2026-12-19). The optimizers are for least-squares fitting of T3s to
  sampling data, not general optimization. Fitting goes below (the batch, the model at a point), the optimizers above (algorithms that drive
  the model); what served a user's geometry, oracle or batch is removed; the oracle argument goes. The proposal with its four steps:
  `dev/fitting_and_optimization_layers_2026-12-19.html`; the decision in his words: the top of `dev/OPEN_QUESTION_extension_surface.md`. It
  starts with a plan of its own.
- **After the mini-arc: a session with the maintainer on the annotations and the language** (his word, 2026-12-20): back and forth, not
  independent work, to align the stated types with the intended mathematics where they differ. "Getting the annotations right is key because
  they serve as the definitions which all future work will build on." Open with it: the rule for inputs outside the stated type
  (`dev/validator/AUDIT_kept_looseness_2026-12-20.html`, question 3: he wants to talk through concrete examples first).

  The maintainer's decisions, in his words, are in `dev/validator/workshop_2026-12-14/OUTCOMES.md`. When the last file is converted:
  remove what the docs say of the comment form (`docs/reading_signatures.md`, `signature_style.md`, `type_patterns.md`, the glossary,
  the last lines of the guide's section), and sweep for stale guidance.
- **No other building is under way.** The redesign above (2026-12-12 to 12-14) was the latest. The building session before it (2026-12-07/08) was the first longer piece of
  independent work: four slices, seven agents, one report, `dev/archive/process_2026-12-08/independent_arc_report.html`. Its four
  closing decisions were answered on 2026-12-08 (the report's last table). **Everything about the refactor is in `dev/refactor/`; start at
  `dev/refactor/README.md`.**
- **What that session changed** is in the code and in its report. In brief: the word is "flip"; a transpose's
  `c` enters the engine as a seed (`JtJp_seed`, or `w_tilde` for the second-order transposes); the optimizers have
  one call form; the branch reports the version `2026.6.0.dev0`. Open, for the maintainer to think about: whether
  the regularizer is scaled on a minibatch.
- **`CLAUDE.md` was rewritten** as aims and reasons, a third of its old length. There is no standing review
  process: work is done in conversation with the maintainer, who asks for more when a change needs it.
- **Independent work** uses the personal `implementer` and `reviewer` agents and the `independent-work` skill;
  a document for the maintainer to read is an HTML page (the `briefing` skill). These live in his personal
  configuration, not in the repository.
- **The process work is finished** (the maintainer, 2026-12-08). Its working files are archived at
  `dev/archive/process_2026-12-08/` (the reports of the two trials, the docs audit, the measurements of test and
  build times, the scripts of the seed-route and stacks checks), and the plan of the backend's move into folders at
  `dev/archive/backend_folders_2026-12-08/`. The signature column check lives on as
  `tools/check_signature_columns.py`.
- **Test and docs build times (2026-12-07).** The suite runs in about 14 minutes on 4 workers (37 before; about 24
  the first time): `tests/conftest.py` keeps jax's compiled programs on disk (`~/.cache/t3toolbox-jax`) and releases
  jax's memory when a test process passes 1.5 GB. The gate script has a step `docs-check` (about a minute: sphinx
  reads and resolves everything, writes no HTML), and builds the HTML on 3 processes. Measurements, what was tried
  and what was not adopted: `dev/archive/process_2026-12-08/speed/report.html`.
- **The check after a slice is `tools/run_gate.sh -n 4 affected`** (2026-12-07): the tests and docstring examples that
  executed a function changed since they last ran, chosen by `pytest-testmon` (installed in the maintainer's
  `t3toolbox` environment), then the six tests that run the library in a separate process. Its two records,
  `.testmondata` and `.testmondata-doctests`, are git-ignored files at the repository root; without them the step
  records everything first (about half an hour). With nothing changed it takes 8 seconds. Other measured reductions
  to individual optimizer tests were left unapplied (`dev/archive/process_2026-12-08/speed/data/optimizer_reductions.patch`).
- **Branches, pushes and `main` (decided 2026-12-07).** `main` is the endorsed library; everything else on GitHub is
  not, and need not be vetted. Work happens on the arc's branch, pushed often (a push is a backup, and starts CI
  unless it changes nothing outside `dev/`; when the last push was notes only, the head commit has no checks, and
  marking the pull request ready for review runs them, which a merge needs); in independent work the orchestrator commits and pushes slices as it sees fit.
  `main` is protected on GitHub: a pull request is required (no approvals), the four CI checks must pass, force
  pushes and deletion are blocked, and the rules bind admins too. The maintainer merges, and decides when (not
  `graded-messages` before Part 2 is finished). An exception means the maintainer switches the protection off and
  on again himself: an agent does not override it or change a repository setting. The required checks are named by
  their CI job names, so renaming a job in `.github/workflows/` (a jax version in a matrix name, say) needs the
  rule updated. Publishing to PyPI already waits for the maintainer's approval in the `pypi` environment.
- **The trials of independent work**: the `from_t3` slice (2026-12-07; `dev/archive/process_2026-12-08/from_t3_report.html`), then
  the arc of four slices (2026-12-07/08; `dev/archive/process_2026-12-08/independent_arc_report.html`, whose section "How the process
  went" says what worked and what did not). One lesson for briefs: an agent that starts the gate detached should be
  told to report only after the final table, or the orchestrator ends up waiting on the run itself.
- **Done in that session:** two passes over `docs/contributor/` and `docs/naming_conventions.md`. The first cut
  and corrected the pages against the code (report: `dev/archive/process_2026-12-08/docs_audit/report.html`). The second reworked
  every page for the reader who arrives wanting guidance for a decision: who the page is for, the questions they
  come with, aims and reasons in place of rules, history de-emphasized (report:
  `dev/archive/process_2026-12-08/docs_audit/report_tone.html`). `signature_style.md`, `doctest_style.md` and
  `parameters_not_closures.md` were rebuilt with the maintainer and, with `howdoi_pages.md`, show the form.

## Parked (2026-12-07): possible later, not planned

- **Shorter CI runs**: keep the installed packages, and jax's compiled programs, between CI runs. Needs measuring;
  CI's cache has size limits.
- **The other measured reductions to optimizer tests** (the frontend twins, the switch identities, the stochastic
  adapters): about 20 seconds of waiting. The patch is `dev/archive/process_2026-12-08/speed/data/optimizer_reductions.patch`.
- **A copy of the session transcripts**, which are the only record of the conversations and are not in the
  maintainer's configuration backup.
- **An automatic backup of the maintainer's configuration** at the end of a session; today it is done by hand.

## Noticed and left alone

_Written before the redesign of frames, tangents and geometries: the names and line numbers below are of
2026-12-08 (`dev/names_after_the_redesign.md`). What that redesign noticed and left is in
`dev/simplification/README.md` and `dev/howdoi/LIBRARY_FINDINGS.md`._

Found during the documentation passes of 2026-12-06/07, outside what those passes were for. None is scheduled.
What the slices of 2026-12-07/08 noticed and left is in their report (`dev/archive/process_2026-12-08/independent_arc_report.html`,
"Noticed and left alone") and, for P17's checklist, in `dev/refactor/07_REMAINING_PART1.md`, section 4.

Stale text in code (docstrings and comments):

- `backend/algebra/utv_operations.py`, `utv_to_ut3`: the docstring says the appended boundary mask slots are
  `ones`; check against the code, which the testing page says builds zeros.
- `backend/algebra/ut3_linalg.py`, near line 183: a docstring says there is no `ut3_norm` / `ut3_inner` twin.
  Both exist in the same file. It also says the gap is logged in `deferred_and_rejected.md`, which has no such
  entry.
- `backend/base/common.py`, `ValueHashedMasks`: the docstring says it compares with `np.array_equal`; the code
  compares one cached key of shape, dtype and bytes.
- `backend/base/common.py`, `ValueHashedFields.require_parameters_are_fields`: the docstring says "Call it from
  `__post_init__`"; the code calls it when the key is first built, and a comment there says why `__post_init__`
  is too early. The class docstring also speaks of "a sampling kind rebuilt at each outer step"; kinds are gone.
- `backend/sampling/probing.py`, `t3_probe_corewise_transpose`: the comment on `sum_over_samples` says what the
  flag does, which is the docstring's to say (`docs/contributor/signature_style.md`).
- `backend/base/contractions.py`: `_grouped_einsum` has no caller, and a comment says every contraction routes
  through it.
- `backend/optimization/geometry.py`, near line 791: "the uniform layer requires a minimal-rank start".
  `from_point` does raise on a non-minimal point; whether that sits well with "minimal rank is a precondition
  of nothing" (`CLAUDE.md`) is worth a look.

Small cleanups:

- `backend/algebra/ut3_conversions.py`, `t3_to_ut3`: when `N` is too small, the message ends by naming `resize`
  and `t3svd` as the ways to truncate, as it does for `n` and `r`. `t3svd` cannot cut a mode. Giving `N` its own
  call of `require_pads_cover` without that sentence is two lines and one test line (the maintainer, 2026-12-07:
  not worth doing on its own; fold it into a later change there).

Stale text in docs, for the documentation slice:

- `docs/fitting_and_optimization.md`, near line 493: the old claim about minibatch scaling of the regularizer.
- `docs/entries_apply_probe.md`, near line 332: describes the removed `*_derivatives` methods; so does a row
  of `docs/numerical_contracts.md` (near line 141).
- `docs/glossary.md`, near line 480: the dense `_trs` twins.
- "garbage" and "junk" are both in use for the contents of padding (`CLAUDE.md` says junk; about two dozen
  lines of `docs/` say garbage).
- "Bit for bit" appears on about ten contributor pages as a property of the code or a recorded measurement. The
  advice to compare bitwise in tests was removed from `testing_strategy.md` (the maintainer, firm).

Behaviour:

- The uniform `rank_adjustment_sweep` is lossy in the wrong direction, and its orthogonality precondition is
  not checked. By the guide's definition that is a precondition safe mode would check; whether to
  add the check is the maintainer's call.

Not written, and each needs the maintainer:

- An internals section for `jet_contract`.
- A home for the design reasons of the oracle.
- Whether a packed batch with a uniform geometry needs the rank guard the old sampling kinds had.

## What is next, in order

_Changed on 2026-12-14: the maintainer took up the matcher arc now, ahead of the rest of this list, and without the
`typ.Any` audit, which is out of the arc. It is under way and paused; start at `dev/validator/STATUS.md`. The list below is
the order as it stood before that, and still holds for everything else._

1. The maintainer reads `dev/refactor/` (and the story, `dev/refactor/story/index.html`).
2. (Done: the process work is finished, the maintainer, 2026-12-08.)
3. The rest of Part 1: P19, then the check-in on `t3_corewise_frame` (`dev/refactor/07_REMAINING_PART1.md`,
   sections 6 and 7; its sections 3 and 4 say what the slices of 2026-12-07/08 left for P19). P19 is prose,
   names and conventions: work for a step-by-step session with the maintainer, not for independent work.
   Before Part 2: T3Polynomial's dry port, `dev/dry_port_t3polynomial/`, is to be rerun: it was built on 2026-12-08,
   before the redesign, and its script uses names that are gone (its `NOTES.md` lists what the port needs and what
   the interface looked like from the consumer's side then).
4. After Part 1 (`dev/refactor/08_ROADMAP.md`): fixes for the silent wrong answers found by the
   "How do I ...?" pages; the matcher arc, beginning with the `typ.Any` audit; Part 2 (performance); the
   backlog; a simplification pass; a full review; a release.
5. From the simplification arc, with no place in that order yet (the maintainer's to set): the `allclose` audit he
   asked for after the redesign; the ten questions and the remaining candidates of `dev/simplification/README.md`;
   the graded boundary messages (`dev/graded_boundary_messages/`).
6. Some time after the matcher arc: an audit of the complete API surface (the maintainer, 2026-12-15): which public
   functions are mathematics, which help a user with our conventions, and which are plumbing that need not be public.
   What was settled and what has been read: `dev/API_SURFACE_AUDIT.md`.
7. After the matcher arc: think about the words "packed" and "uniform" (the maintainer, 2026-12-18: "maybe we can unify it at that
   time"). Today `form_of` and the parser say `'uniform'` for the form, and the names `PackedVectors`, `pack_vectors`, `unpack_vectors`,
   the module `packing` and the verb "pack" stay.

## Waiting on the maintainer

- **The matcher arc:** nothing blocks; what was noted for later is at the top of `dev/validator/STATUS.md`.
- **GitHub.** The branch `graded-messages` is pushed (it is pushed after every slice now). Still to do, when you
  have looked:

  ```
  git push origin 'refs/tags/archive/*'
  git push origin --delete k1-wip k3-wip k4-wip k5-wip k6-wip k7-wip corewise-mask allclose-fix \
      carried-frame padding-gaps randn-padding randn-keyword padding-ab howdoi-docs validator-plan
  ```

  The first puts the fifteen archive tags on GitHub; two of them (`archive/p16-wip`, `archive/m2-wip`) exist
  nowhere else. The second deletes the side branches there: all fifteen are either merged or kept under a tag.
- **From the simplification arc:** ten questions (`dev/simplification/README.md`, "Questions the maintainer has
  not answered"), and whether the default environment of a boundary leg should be closed with ones or open
  (`dev/graded_boundary_messages/README.md`).
- **The open questions:** `dev/refactor/09_DECISIONS.md`, Part A (ordered by when an answer is needed; A1, A2
  and A3 were answered on 2026-12-07; A6, A7, A9 and A10 bear on P19).

## Where things are

| What | Where |
|---|---|
| The refactor: purpose, design, record, remaining work, roadmap, decisions, process | `dev/refactor/` |
| The gate script and its two helpers | `tools/` (moved 2026-12-07 from `dev/refactor/tools/`, which keeps the refactor's own tools) |
| The "How do I ...?" pages' working notes (page ideas, library findings, wiring plan) | `dev/howdoi/` |
| The matcher arc: the plan (revision 3, 2026-12-14), the worked examples, the workshop record, the scouting | `dev/validator/` (start at its `README.md`) |
| The simplification arc: the candidates not yet acted on, both survey rounds | `dev/simplification/` |
| The planned work on graded boundary messages | `dev/graded_boundary_messages/` |
| Old names to new, after the redesign of frames, tangents and geometries | `dev/names_after_the_redesign.md` |
| The record of that redesign | `dev/archive/simplification_redesign_2026-12-14/` |
| Standing open questions | `dev/OPEN_QUESTION_extension_surface.md` |
| The scope of the toolbox reference paper | `dev/paper_scope.md` |
| The release gates, the machine rules, the environments, CI | `dev/refactor/10_PROCESS.md`, section 8 |
| The backlog that predates the refactor | `dev/refactor/08_ROADMAP.md`, section 5 |
| Everything older | `dev/archive/` |

Other files at the top of `dev/` (`glossary_naming_decisions*.md`, `sharded_fitting_plan.md`,
`uniform_cpu_cost_attribution_2026-08-26.md`, `ci_floor_fix_2026-11-15.md`) predate the refactor and were
left in place; what is still live in each is listed in `dev/refactor/08_ROADMAP.md`.

## Standing constraints, in brief

The full list is in `dev/refactor/10_PROCESS.md` (section 8) and the project guide `CLAUDE.md`. The ones
most often needed: one heavy run at a time on the 13 GB laptop (the suite at `-n 2`, about 35 minutes;
never the documentation build beside tests); check both CI legs after every push; stage files by name;
untracked files to leave alone are `release_notes_2026.*.md` in the root and
`dev/check_t3svd_retraction_second_order.py`.
