# T3Toolbox — current handoff

_Rewritten 2026-12-06, at the consolidation of the refactor's notes. The handoff as it stood until then
(the 2026.5.0 release record, three weeks of dated "resume here" blocks, the older backlog) is archived
verbatim at `dev/archive/handoff_2026-12-05_pre-consolidation.md`; older ones are beside it. This file
says where we are and what is next, and points to where the detail lives. Keep it to one screen or two._

## Where we are

- **Released:** 2026.5.0 (tag `v2026.5.0`, 2026-11-15; on PyPI). `main` has not moved since.
- **In progress, on the branch `graded-messages`:** the refactor of the sampling layer ("graded
  messages") and the arcs that grew out of it. Built: Part 1's slices P0 to P16, the jets (P4a to P4d),
  the data metric (M0 to M5), the packing arc (K0 to K7, which includes the old P20), seven small
  pieces on 2026-12-05, the `from_t3` slice on 2026-12-07, and on 2026-12-07/08 the word "flip" (for
  "turned"), the seed route for `c`, P17 and P18. The suite collects 2,090 tests.
- **Not built:** the rest of Part 1: P19 (the documentation slice) and the check-in on `t3_corewise_frame`. The
  examples and the pages' code use the new interface; the pages' prose and the CHANGELOG still describe 2026.5.0. Nothing of the refactor is released,
  and the draft pull request #26 (which gives CI on every push) is not to be merged before Part 1 and
  Part 2 are both done.
- **The backend is in folders (2026-12-06, on the branch `backend-folders`).** Its modules moved, unchanged,
  into `t3toolbox/backend/{base,algebra,sampling,optimization,reference}/`, and `t3toolbox/corewise.py` is
  now `backend/base/corewise.py`; which module went where is the table in `dev/archive/backend_folders_2026-12-08/PLAN.md`.
  The documents in `dev/refactor/` and `CLAUDE.md` still write the old flat paths: read a folder into
  them. The CHANGELOG entry for the move belongs to the documentation slice, with the refactor's others.
- **A simplification arc was opened on 2026-12-08, before P19** (the maintainer's request). **Start at
  `dev/simplification/README.md`**: it says what was asked, what two survey rounds found, the maintainer's rulings,
  what is open, the wrong answers found along the way, and how to resume. In brief: the first report minimized the
  public surface and was corrected (absence of callers is not a reason to cut; code following a clean mathematical
  specification is the simple code); the second report, `dev/simplification/briefing.html`, reads the internals by
  that standard. Done in the library that day: the T4S paper's citations removed from the code; a new
  `docs/sampling_variables.md` with the naming grammar, the definitions and the types; the types' legs declared in
  the engine module and tested, with the docs page checked against them.
- **The design is decided and merged into one specification (2026-12-12); the build is under way, slice by slice,
  by the orchestrating session on its own (the maintainer's word, 2026-12-12). Slices 1 to 4 and the frontend nouns and manifold geometry of both layers (steps 5a-R, 5a-U) are built; nothing reads the
  point out of a frame any more. The order of the rest is in `dev/simplification/design/build_notes.md` ("The order of the
  remaining slices"): steps 4 (genuine end cores; frames of open tensors) and 5b (the boundary rule on the metric and gauge members; squash, cut
  and join on the four classes) and the solver (slice 7: the Newton system typed, CG on the tangent space with one Riesz map per iteration) and the corewise slice (slice 8: typed corewise vectors, one `CorewiseGeometry` for both layers, `pushforward`; the old
  `SharedGeometry` wrapper, `UNIFORM_COREWISE` and the modules `uniform_manifold.py`, `shared_geometry.py` are gone) are built
  too. Slice 9 (sampling with boundary data and open legs: tiers 1 and 2 of the segment view, below) is built too, and CG is
  back to two projections per iteration (the maintainer's decision). Left: names (slice 10), from the maintainer's answers of
  2026-12-13 in `dev/simplification/design/build_notes.md`; then the final report. Each step ends with the full gate and the how-do-I guard, since the
  per-step selection misses tests that scan source text.** The principle is the maintainer's: layouts are algebraic
  (chains of cores with consistent shapes, nothing more) and requirements are analytic (orthonormality, gauge,
  boundary legs, minimal ranks), stated at the functions that need them; segments (cut and join) are added; boundary
  vectors are keyword arguments of functions (`left_boundary=`, `right_boundary=`: default ones, `None` open).
  - **The intended end state of the boundary work, not to be narrowed (the maintainer, 2026-12-13): a T3, a frame,
    a tangent is a segment in an environment.** The caller of a function knows the rest of the network and supplies
    what the function needs of it; with nothing supplied, the default is the chain closed with ones. Its complete
    form ("tier 3") lets the sampling engine's entry take every incoming message at the two boundary bonds (plain,
    dot, tilde, tilde-dot) and return every outgoing one. Slice 9 builds tiers 1 and 2 (open legs; closing vectors
    with stack `C` and, in sampling, `W + C`); tier 3 is a design of its own after the arc and is **intended**, not
    optional. **Read `dev/simplification/design/SEGMENTS_AND_ENVIRONMENTS.md` before touching boundaries, frames'
    end cores or the engine's starts**: its section 5 lists nine assumptions that are true for every caller today
    and must not be built in (the first: applying a boundary vector by squashing it into the end cores; the
    eighth: forcing boundary size 1, or squashing inside a function to make a caller work, which is not an
    option). The history behind the warning is on that page.
  - **For Part 2, to discuss (the maintainer, 2026-12-14):** how the input leaves meet an open leg in the sampling
    engine, and whether an open leg should be extra sample axes or a leg letter in each step:
    `dev/simplification/design/IDEA_open_leg_leaves_for_part2.md`. Performance choices are not settled by small
    timings on a CPU.
  - **Proposed for `CLAUDE.md`, the maintainer's to decide** (the project guide does not yet state the arc's
    principle, and still describes the classes of before the arc; it is due to be brought in line in the
    documentation slice): a short paragraph under "Architecture, Aims": _layouts are algebraic: a data structure
    asks for consistent shapes and nothing more; a requirement (orthonormal, gauged, tied, a boundary leg open or of
    size 1, minimal ranks) is stated at the function that would be wrong without it; a chain is a segment in an
    environment, whose data the caller supplies and whose default is the chain closed with ones; no function closes
    a boundary leg, reduces ranks or orthogonalizes on its own to make another function work._
  - **Read, in this order:** `dev/simplification/design/SPEC.md` (revision 5: the one document to build from);
    `dev/simplification/design/PLAN.html` (the same for a human reader, with the build order of ten slices, the
    risks, and every decision with its date); `dev/simplification/design_point_frame_tangent.md` (every decision
    with its reason; long, read the last entries first).
  - **Nothing in the design is open.** The six calls made while merging are settled (2026-12-12; first table of
    `PLAN.html`). The last one changed the redesign's decision 5: `squash_tails` is the contraction of two closing
    vectors into the cores that carry the tangent's legs, on a T3, a frame, a base point and a tangent.
  - **What the design is, in brief:** every store keeps one core per site and environments stay on bonds (today's
    shapes); the two "carrier" slots become genuine cores and the point's centers are separate data; the metric
    functions need each boundary leg open or of size 1; frame, base point, tangent, cotangent and the corewise
    vectors are separate classes; the Riesz map takes a covector only; the local model states the Newton system and
    CG takes the Riesz map as preconditioner; one geometry object serves both layers; the shared manifold geometry
    is a class of its own. `backend/algebra/` is not split (decided).
  - **Built so far:** slices 1 and 2. Slice 2 (2026-12-12): `left_boundary=`, `right_boundary=` on the T3 functions
    of both layers outside the sampling engine; the uniform layer no longer squashes in `+`, `sum_stack`, `from_t3`;
    uniform `segment` and `concatenate`; two uniform wrong answers fixed; user page `docs/boundary_legs.md`; tests
    `tests/test_boundary_arguments_t3.py`, `_ut3.py`. What a user sees change, the calls made and the docstring
    trial's observations are kept slice by slice in `dev/simplification/design/build_notes.md`: the raw material
    of the final report and of the changelog. Slice 1: the length guard in the ragged scan and map, and the anchor tests
    `tests/test_anchor_tangent_geometry.py`. Slice 1 still owes anchors for the
    wrong answers of the specification's section 14, and dense tests with closing vectors and open legs; its
    expected failures marked "slice 4" keep their contract and are renumbered (`PLAN.html`, the build table).
  - **Still to work out** (the specification's section 15): the uniform widths of the engine's `G` store and of open
    frames; how open legs are written in the engine, which slice 9 opens with a table of public shapes for the
    maintainer.
  - **Evidence and maps:** `dev/simplification/redesign/` (the proposal `REDESIGN.md` and its report, now merged;
    `scout/`: seven numerical checks, a classification of about 1,300 functions as algebraic, analytic or tool, the
    46 functions that read the point through a carrier); `dev/simplification/design/lanes/` and `engine_graph/`
    (maps of the code with `file:line`, written for a replaced layout).
  - **Wrong answers found and not yet fixed** are listed in `dev/simplification/README.md` and, with the slice that
    fixes each, in the specification's section 14; the uniform `norm()` with a left boundary rank above 1 is
    reachable by a user today.
  - **How the build is run:** slice by slice, one implementer per slice and a reviewer where a mistake would be a
    wrong answer, a commit and push after each. Docstrings follow
    `dev/simplification/design/DOCSTRING_GUIDELINES.md` (a trial scoped to this arc); a reviewer judges docstrings
    by that page and its own judgement only; the briefs ask by name for tensor network diagrams in the class
    docstrings of the frame, base point, tangent and cotangent.
- **No building is under way.** The last building session (2026-12-07/08) was the first longer piece of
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

1. The maintainer reads `dev/refactor/` (and the story, `dev/refactor/story/index.html`).
2. A session on how the work is done: orchestration, how agents get up to speed, how questions reach the
   maintainer. Its factual ground is `dev/refactor/10_PROCESS.md`. The remaining Part 1 slices are not
   started before it (the maintainer, 2026-12-05).
3. The rest of Part 1: P19, then the check-in on `t3_corewise_frame` (`dev/refactor/07_REMAINING_PART1.md`,
   sections 6 and 7; its sections 3 and 4 say what the slices of 2026-12-07/08 left for P19). P19 is prose,
   names and conventions: work for a step-by-step session with the maintainer, not for independent work.
   Before Part 2: T3Polynomial's dry port is `dev/dry_port_t3polynomial/` (its `NOTES.md` lists what the port
   needs and what the new interface looks like from the consumer's side).
4. After Part 1 (`dev/refactor/08_ROADMAP.md`): fixes for the silent wrong answers found by the
   "How do I ...?" pages; the matcher arc, beginning with the `typ.Any` audit; Part 2 (performance); the
   backlog; a simplification pass; a full review; a release.

## Waiting on the maintainer

- **GitHub.** The branch `graded-messages` is pushed (it is pushed after every slice now). Still to do, when you
  have looked:

  ```
  git push origin 'refs/tags/archive/*'
  git push origin --delete k1-wip k3-wip k4-wip k5-wip k6-wip k7-wip corewise-mask allclose-fix \
      carried-frame padding-gaps randn-padding randn-keyword padding-ab howdoi-docs validator-plan
  ```

  The first puts the fifteen archive tags on GitHub; two of them (`archive/p16-wip`, `archive/m2-wip`) exist
  nowhere else. The second deletes the side branches there: all fifteen are either merged or kept under a tag.
- **`CLAUDE.md`.** Its "Current state" section still says the packing arc is planned and not built, and
  points into `dev/graded_messages/`, which is now `dev/archive/graded_messages_2026-12-05/`. The
  consolidation was confined to `dev/` and did not touch it. A replacement for that section's first
  paragraph, if wanted before the documentation slice brings the whole file in line:

  > **On the branch `graded-messages` (not on `main`, not released): the graded-messages refactor of the
  > sampling layer.** Built: Part 1's slices P0 to P16, the jets (P4a to P4d), the data-metric arc (M0 to
  > M5), the packing arc (K0 to K7; K0 is the old P20) and seven small pieces on 2026-12-05. Not built:
  > the seed route for `c`, P17, P18, P19. **Start at `dev/refactor/README.md`** (the
  > consolidated documents of 2026-12-06: overview, glossary, design, record, remaining work, roadmap,
  > decisions, process); `dev/HANDOFF.md` is the short where-we-are. The earlier notes are archived at
  > `dev/archive/graded_messages_2026-12-05/`. CI runs on the branch through the draft PR #26. Process
  > rule (Nick, 2026-11-24): additions to the library go through the full review process (proposal,
  > critic, implementation, review, gates); prototypes and drafts go in `dev/`. The rest of this section,
  > and of this file, describes the released library; this file is brought in line with the refactor in
  > its documentation slice (P19), not before.

  The same file's routing section names `dev/OPEN_QUESTION_extension_surface.md` as the one open
  question (the one on the masking method was answered on 2026-12-06 and is archived).
- **The open questions:** `dev/refactor/09_DECISIONS.md`, Part A (ordered by when an answer is needed; A1, A2
  and A3 were answered on 2026-12-07; A6, A7, A9 and A10 bear on P19).

## Where things are

| What | Where |
|---|---|
| The refactor: purpose, design, record, remaining work, roadmap, decisions, process | `dev/refactor/` |
| The gate script and its two helpers | `tools/` (moved 2026-12-07 from `dev/refactor/tools/`, which keeps the refactor's own tools) |
| The "How do I ...?" pages' working notes (page ideas, library findings, wiring plan) | `dev/howdoi/` |
| The matcher plan and the maintainer's rulings on it | `dev/validator/` |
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
