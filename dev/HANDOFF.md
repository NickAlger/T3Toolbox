# T3Toolbox — current handoff

_Rewritten 2026-12-06, at the consolidation of the refactor's notes. The handoff as it stood until then
(the 2026.5.0 release record, three weeks of dated "resume here" blocks, the older backlog) is archived
verbatim at `dev/archive/handoff_2026-12-05_pre-consolidation.md`; older ones are beside it. This file
says where we are and what is next, and points to where the detail lives. Keep it to one screen or two._

## Where we are

- **Released:** 2026.5.0 (tag `v2026.5.0`, 2026-11-15; on PyPI). `main` has not moved since.
- **In progress, on the branch `graded-messages`:** the refactor of the sampling layer ("graded
  messages") and the arcs that grew out of it. Built: Part 1's slices P0 to P16, the jets (P4a to P4d),
  the data metric (M0 to M5), the packing arc (K0 to K7, which includes the old P20), and seven small
  pieces on 2026-12-05. The suite stands at 2,097 passed; CI was green at `ae7db51d`.
- **Not built:** the rest of Part 1 (two small slices, then P17, P18, P19). The documentation, the
  examples and the CHANGELOG still describe the 2026.5.0 interface. Nothing of the refactor is released,
  and the draft pull request #26 (which gives CI on every push) is not to be merged before Part 1 and
  Part 2 are both done.
- **The backend is in folders (2026-12-06, on the branch `backend-folders`).** Its modules moved, unchanged,
  into `t3toolbox/backend/{base,algebra,sampling,optimization,reference}/`, and `t3toolbox/corewise.py` is
  now `backend/base/corewise.py`; which module went where is the table in `dev/backend_folders/PLAN.md`.
  The documents in `dev/refactor/` and `CLAUDE.md` still write the old flat paths: read a folder into
  them. The CHANGELOG entry for the move belongs to the documentation slice, with the refactor's others.
- **No building is under way.** The maintainer closed the last building session on 2026-12-05. The notes
  were then consolidated: **everything about the refactor is now in `dev/refactor/`; start at
  `dev/refactor/README.md`.**

## How the work is done now (the session of 2026-12-06/07)

- **`CLAUDE.md` was rewritten** as aims and reasons, a third of its old length. There is no standing review
  process: work is done in conversation with the maintainer, who asks for more when a change needs it.
- **Independent work** uses the personal `implementer` and `reviewer` agents and the `independent-work` skill;
  a document for the maintainer to read is an HTML page (the `briefing` skill). These live in his personal
  configuration, not in the repository.
- **Working files of that session** are in `dev/process/` (the rules catalog, the signature column check, a
  markdown-to-HTML renderer, and `docs_audit/`: the audit of the contributor pages, the review page and the
  report of the cut-and-correct pass). To be archived when the process work is finished.
- **Open from that session**, in order:
  1. Commit the cut-and-correct pass over `docs/contributor/` if it is not yet committed (see
     `dev/process/docs_audit/report.html`; its last two tables list the decisions to look at and what was
     left alone, including a few stale docstrings).
  2. A second pass over the contributor pages for tone. The first pass removed absolutes and stale text; the
     pages still read as lists of constraints (the maintainer, 2026-12-07). The aim is pages that state their
     goal and guide a reader to decisions in the spirit of the library, as `howdoi_pages.md` does. Start with
     `signature_style.md`, with the maintainer: its goal is that a signature comment carries the type
     information Python cannot (shapes, and also which axes are jets, primal or dual spaces, and the like),
     not a list of rules about shapes.
  3. A trial of independent work on a well-specified piece, such as the `from_t3` slice, in a new session.

## What is next, in order

1. The maintainer reads `dev/refactor/` (and the story, `dev/refactor/story/index.html`).
2. A session on how the work is done: orchestration, how agents get up to speed, how questions reach the
   maintainer. Its factual ground is `dev/refactor/10_PROCESS.md`. The remaining Part 1 slices are not
   started before it (the maintainer, 2026-12-05).
3. The rest of Part 1: the `from_t3` slice, the seed route for `c`, P17, P18, P19
   (`dev/refactor/07_REMAINING_PART1.md`).
4. After Part 1 (`dev/refactor/08_ROADMAP.md`): fixes for the silent wrong answers found by the
   "How do I ...?" pages; the matcher arc, beginning with the `typ.Any` audit; Part 2 (performance); the
   backlog; a simplification pass; a full review; a release.

## Waiting on the maintainer

- **GitHub.** The consolidation was done locally only. To apply it on GitHub, when you have looked:

  ```
  git push origin graded-messages
  git push origin 'refs/tags/archive/*'
  git push origin --delete k1-wip k3-wip k4-wip k5-wip k6-wip k7-wip corewise-mask allclose-fix \
      carried-frame padding-gaps randn-padding randn-keyword padding-ab howdoi-docs validator-plan
  ```

  The first runs CI through pull request #26 (the new commits touch `dev/` only, plus the merge that
  brings in the "How do I ...?" pages, which CI does not run). The second puts the fifteen archive tags
  on GitHub; two of them (`archive/p16-wip`, `archive/m2-wip`) exist nowhere else. The third deletes the
  side branches there: all fifteen are either merged or kept under a tag.
- **`CLAUDE.md`.** Its "Current state" section still says the packing arc is planned and not built, and
  points into `dev/graded_messages/`, which is now `dev/archive/graded_messages_2026-12-05/`. The
  consolidation was confined to `dev/` and did not touch it. A replacement for that section's first
  paragraph, if wanted before the documentation slice brings the whole file in line:

  > **On the branch `graded-messages` (not on `main`, not released): the graded-messages refactor of the
  > sampling layer.** Built: Part 1's slices P0 to P16, the jets (P4a to P4d), the data-metric arc (M0 to
  > M5), the packing arc (K0 to K7; K0 is the old P20) and seven small pieces on 2026-12-05. Not built:
  > the `from_t3` slice, the seed route for `c`, P17, P18, P19. **Start at `dev/refactor/README.md`** (the
  > consolidated documents of 2026-12-06: overview, glossary, design, record, remaining work, roadmap,
  > decisions, process); `dev/HANDOFF.md` is the short where-we-are. The earlier notes are archived at
  > `dev/archive/graded_messages_2026-12-05/`. CI runs on the branch through the draft PR #26. Process
  > rule (Nick, 2026-11-24): additions to the library go through the full review process (proposal,
  > critic, implementation, review, gates); prototypes and drafts go in `dev/`. The rest of this section,
  > and of this file, describes the released library; this file is brought in line with the refactor in
  > its documentation slice (P19), not before.

  The same file's routing section names `dev/OPEN_QUESTION_extension_surface.md` as the one open
  question (the one on the masking method was answered on 2026-12-06 and is archived).
- **The open questions:** `dev/refactor/09_DECISIONS.md`, Part A (twenty-four, ordered by when an answer
  is needed; five bear on the next slices).

## Where things are

| What | Where |
|---|---|
| The refactor: purpose, design, record, remaining work, roadmap, decisions, process | `dev/refactor/` |
| The gate script and helpers | `dev/refactor/tools/` |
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
