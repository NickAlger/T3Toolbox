# U23. Release mechanics

**Purpose.** What is done once, at the release of the branch: a complete review, the release gates, the branches
and tags on GitHub, the pull request, the DOI.

**Kind of session.** The maintainer's decisions, with mechanics. **Size:** small. **Depends on:** everything.

Nothing has been released since 2026.5.0 (tag `v2026.5.0`, 2026-11-15). `main` changes only by pull request.

## Items

Sources: `08`, `09`, `10` = files of `dev/archive/refactor_notes_2026-12-20/` (the relevant sections in `carried_over.md`).

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | A complete review of code and documentation before the release (scope and form not set; the precedent is the pre-release review of 2026-08-22, `dev/archive/review_2026-08-22/`) | 08 §7 | — | D + B |
| 2 | The release gates as run for 2026.5.0 (10 §8.5) and the floor environment's recipe (10 §8.2) | 10 §8 | — | B |
| 3 | Push the fifteen `archive/*` tags (two, `archive/p16-wip` and `archive/m2-wip`, exist nowhere else) and delete the side branches on `origin`. The commands are in `carried_over.md` | 09 A5; old HANDOFF | not verified (network) | H |
| 4 | PR #26 (`graded-messages` into `main`): recorded as not to be merged before Part 1 and Part 2 are done; merge or replace it | 08 §7 | — | D |
| 5 | A Zenodo DOI; the dead `gh-pages` branch | 08 §7 | — | D |
| 6 | Retire the abandoned Claude document that mirrored the design folder (09 A21) | 09 A21 | — | H |

## Records not to plan from

- "No release of Part 1 alone" and "PR #26 not before Parts 1 and 2": recorded without his words or firmness; the
  parts are now spread over units, so what "done" means for a release is his to say.
- The machine facts in 10 §8 (8 cores, `-n 2`, the gate in `dev/refactor/tools/`): the laptop has 4 physical cores,
  tests run at `-n 4`, the gate is `tools/run_gate.sh`.

## Read first

`carried_over.md`; `tools/run_gate.sh`; `.github/workflows/`.

## Questions for the maintainer that belong here

1. What has to be finished before a release; items 3 to 5.
