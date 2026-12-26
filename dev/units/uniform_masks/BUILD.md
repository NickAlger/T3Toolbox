# Building U25: the playbook and the log

For whoever orchestrates the build: most likely a later session with none of the conversation in which the plan was
made. Read `PLAN.html` first (it stands on its own), then this page, then `steps/S<n>.md` for the step at hand.
Keep this page current: it is what carries the work across sessions.

## How the build is run

The maintainer's instructions when he approved the plan (2026-12-25):

| Instruction | What it means here |
|---|---|
| "Please orchestrate using Opus agents so you can preserve your context as long as possible." | The orchestrator briefs, verifies and decides. Implementers are agents on the Opus model, one at a time (one heavy run at a time on this machine: 4 cores, 13 GB). The orchestrator does not read large diffs or files; it verifies by running checks, reading `git show --stat`, the implementer's report, and a few spot checks. |
| "The test suite takes a long time to run. You have permission to use judgement about how much of the suite needs to be run in each piece. Running the whole thing is always ok." | A piece runs the tests its change can reach (below). The whole gate runs before a step is called done. |
| "This is a big arc ... try to help your future self with less context." | This page, the unit's `README.md` table, and `dev/HANDOFF.md` are updated after every piece. |
| "I want to make sure the target is right, but I don't want to micromanage the implementation." | Decisions inside a step are the builder's. What changes the target (the six sentences, a rule, what a user sees beyond the plan) goes back to him. |

**A piece.** One logical change, small enough that its diff could be read. The orchestrator writes a brief; an
implementer builds it, tests it, commits it on the branch, and reports. The orchestrator verifies and pushes.

**The brief of an implementer contains:** the goal in terms of the plan's rules and pieces (R-numbers, P-numbers);
what to read (`PLAN.html`, `STATEMENT.md`, the step page, the prototype file that is the working model); exactly what
is in and out of the piece; the decisions already taken (names, behaviours); what to run; that it commits on
`uniform-masks` with the two trailer lines below and does not push; and what its report must say (what changed, what
it ran with results, what it found that disagrees with the plan, what it left undone).

**Tests for a piece** (the handoff's standing facts apply):
- `tools/run_gate.sh -n 4 affected` (tests chosen by coverage), with `docs-check` when a docstring or a doc changed.
- By hand, because the coverage step cannot see them, after a change to a signature or a docstring:
  `tests/test_sampling_functions.py`, `tests/test_signature_comment_ratchet.py`, `tests/test_import_graph.py`,
  `tests/test_howdoi.py`, and `python tools/check_signature_columns.py`.
- The test files of every module touched.
- Before a step is called done: the whole gate, and CI on both environments (CI runs on a push of any branch, unless
  the push changes only `dev/`). A push cancels the CI run in progress on that branch.
- Two tests fail now and then for reasons of their own: `tests/test_t3m.py::test_wide_legs` and
  `tests/test_augmented_frame.py::TestStepInvariances::test_float32`. Rerun before reading anything into them.

**Commits.** On the branch `uniform-masks`, off `graded-messages`. One logical change each. A message says what
changed for a reader of the library, and ends with

    Co-Authored-By: <the model that did the work> <noreply@anthropic.com>
    Claude-Session: <the session's link>

The branch is pushed after each verified piece. It is merged back into `graded-messages` when a step closes.

**The orchestrator's check of a piece:** the implementer's reported test results rerun where cheap; `git show --stat`
is what the brief asked for and nothing else; the new behaviour seen once directly (a few lines of Python); the
changelog has its entry; this page and the unit's table are updated.

## State

| Step | Piece | State | Commits | Notes |
|---|---|---|---|---|
| plan | the design documents | done 2026-12-25 | `bc95b2a78` (on `graded-messages`) | |
| 1 widths | 1a: the T3-SVD family, the retraction and `uniform_minimal` keep their widths; `widened` and `narrowed` | started 2026-12-25 | | |
| 1 widths | 1b: the widths of the augmented frame and of `augmented_start` are given, not computed from ranks | not started | | |
| 1 widths | close: the whole gate, CI, the changelog, merge back | not started | | |
| 2 legs | (pieces to be cut when step 1 closes; `steps/S2.md`) | not started | | |
| 3 to 8 | | not started | | |

## Decisions during the build

| When | Decision | Why | Open to change |
|---|---|---|---|
| 2026-12-25 | Wider and narrower arrays are `widened(n=, r=)` and `narrowed(n=, r=)`: `ut3_widened`, `ut3_narrowed` in the backend (the first replaces `ut3_pad_ranks`), methods of the same names on `UniformTuckerTensorTrain`. `narrowed` refuses to drop a real slot. | The plan's own placeholder, and the step page's recommendation; `padded` is taken (`UT3BasePoint.padded` raises ranks). | Yes: names are settled with the maintainer in step 7's naming pass. |
| 2026-12-25 | `x + y` and `x - y` on uniform T3s will stay as refusals that name `direct_sum` and `squash_tails` (step 2). | A default that would give a wrong answer raises and names the choices. | |
| 2026-12-25 | The optimizers go on asking for one real slot at each end, in slot 0 (step 2). | Their limitation; `squash_tails` puts the slot there. | Lifting it is a later arc. |

## What was learned while building

(Add here what a later step needs to know and the plan does not say.)

## Next action

Step 1, piece 1a, is with an implementer. When it reports: verify, push, start 1b.
