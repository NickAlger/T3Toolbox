# The refactor: start here

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

_Written 2026-12-05/06. Facts checked against commit `8530f679` on the branch `graded-messages`._

## What this folder is

Since release 2026.5.0 (2026-11-15) the library has been going through a collection of refactors on the
branch `graded-messages`: the sampling layer rebuilt around one engine ("graded messages", Part 1), and
arcs that grew out of it (jets in several variables, the data metric, ragged and packed forms), plus two
side arcs (the "How do I ...?" pages, the plan for a shape matcher). A performance phase (Part 2) and more
are planned. Nothing is released yet.

The working notes of those three weeks grew to about 2,500 files. On 2026-12-05 they were surveyed whole
and reorganized into the ten documents here. This folder is now the authoritative description of the
refactor: what it is for, the design as it stands, what was built, what is left, what is undecided, and
how the work was run. The old notes are in the archive, unchanged, for anyone who needs the full record.

## The documents

| Read | For |
|---|---|
| [`01_OVERVIEW.md`](01_OVERVIEW.md) | Why the refactor exists, its arcs, the timeline, the state in one page. **Read this first.** |
| [`02_GLOSSARY.md`](02_GLOSSARY.md) | Every term, label, letter and variable name, in plain words. Keep it open beside the others. |
| [`03_DESIGN_sampling.md`](03_DESIGN_sampling.md) | The design as it stands: graded messages, the engine, jets, kinds, the fitting layer. |
| [`04_DESIGN_data_space_and_packing.md`](04_DESIGN_data_space_and_packing.md) | The design as it stands: the data space and its weights; ragged and packed forms; padding and masking. |
| [`05_BUILT_part1.md`](05_BUILT_part1.md) | What was built, slice by slice: P0 to P16, the jets, the data metric. |
| [`06_BUILT_packing_and_after.md`](06_BUILT_packing_and_after.md) | What was built: the packing arc, the pieces after it, the two side arcs, the git cleanup. |
| [`07_REMAINING_PART1.md`](07_REMAINING_PART1.md) | The work left in Part 1, with the complete checklist of everything carried to it. |
| [`08_ROADMAP.md`](08_ROADMAP.md) | Everything planned after Part 1, in order, and the backlog. |
| [`09_DECISIONS.md`](09_DECISIONS.md) | Part A: open questions for the maintainer. Part B: decisions to revisit. Part C: the decisions in force, with who made each and how firmly. |
| [`10_PROCESS.md`](10_PROCESS.md) | How the work was run, what it cost, what went wrong and right; the machine, the gate, the release gates. |
| [`story/index.html`](story/index.html) | The story of the refactor: a narrative history in nine chapters (open in a browser). |
| [`tools/`](tools/README.md) | The gate script and its helpers. |

Every open item lives in exactly one of `07` (work inside Part 1), `08` (work after it), `09` (a question
or a decision to revisit) or, for questions about process, the last section of `10`. A check of every open
item in the survey against these documents is recorded at
`dev/archive/consolidation_2026-12-05/coverage_check_{A,B,C}.md`.

## Reading orders

**The maintainer, returning cold** (about two to three hours, or the story first for the shape of it):
`01`, then `story/index.html` if wanted, then `09` Part A (the questions waiting for you) and the heads of
Part B, then `07` section 1 and `08`'s section heads, then `10`. The two design documents and the two
records of what was built are for when a question comes up.

**A new agent, before working on a slice:** `01`; the part of `03` or `04` that covers the slice's ground;
the slice's section in `07` (or `08`); the labels in `09`'s "How to read the labels" and the rows of
Part C for the topic; `02` as needed. Then the code. The repository's `CLAUDE.md` is still the guide to the
library itself, but its "Current state" section describes the refactor as it stood on 2026-11-25 and is
out of date (bringing it in line is on the documentation slice's list in `07`).

## How these documents treat decisions

The old notes recorded more than 500 numbered decisions with almost no trace of who made each or how
firmly. Many were made by an AI orchestrator or an agent; some were the maintainer's tentative "sounds
good", later quoted as binding. Here every decision or rule carries, where the notes allow: **who** made
it (`Nick`, `Nick agreed`, `orchestrator`, `agent`), **how firm** it is (`firm`, `tentative`, `firmness
not recorded`), and **its purpose and its limit**. Treat a rule without a recorded purpose as a habit, not
a law; if following one makes something notably bigger or stranger, bring it back to the maintainer with
that cost.

## Keeping this folder healthy

These documents were written from scratch in one pass, and they stay useful only if they are edited, not
appended to. When something is done, remove it from `07` or `08` and add a line to `05` or `06` (or to
the CHANGELOG, once the documentation slice has made one). When a question in `09` Part A is answered,
move it to Part C with who answered and how firmly. Working notes of a slice in progress belong in a
folder of their own under `dev/` and go to the archive when the slice lands; they do not belong here.

## Where the old notes are

| Was | Now |
|---|---|
| `dev/graded_messages/` (plans, decision logs, the slice log, every slice's records) | `dev/archive/graded_messages_2026-12-05/`, unchanged; its own `README.md` was the old entry point and is stale |
| `dev/HANDOFF.md` up to 2026-12-05 | `dev/archive/handoff_2026-12-05_pre-consolidation.md` |
| `dev/PROCESS_HANDOFF.md` | `dev/archive/consolidation_2026-12-05/PROCESS_HANDOFF.md` (its content is in `10_PROCESS.md`) |
| `dev/zeroing_validation/` | `dev/archive/consolidation_2026-12-05/zeroing_validation/` |
| the survey of all notes (27 reports), and the briefs given to the survey agents and writers | `dev/archive/consolidation_2026-12-05/` |
| side branches of finished slices | git tags `archive/<name>` (fifteen; see `06_BUILT_packing_and_after.md`) |

Still live in their own folders, as before: `dev/howdoi/` (the "How do I ...?" pages' working notes) and
`dev/validator/` (the matcher plan), and the standing questions `dev/OPEN_QUESTION_*.md`.
