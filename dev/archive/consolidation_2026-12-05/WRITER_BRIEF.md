# Writer brief: the consolidated refactor documents (read this first, whole)

You are writing ONE of a small set of documents that replace about 2,500 files of working notes. Survey
agents have already read all of those notes; their reports are in
`/home/nick/repos/T3Toolbox/dev/consolidation_work/survey/` (27 files, each with the same seven sections:
1 Inventory, 2 What was done, 3 The design as it stands, 4 Decisions, 5 Open items, 6 Story material,
7 Doubts). You work mainly from those reports, go to the original notes when a report is not enough, and
check names against the code.

## Who reads your document, and why

1. **The maintainer, Nick**, first. He is a mathematician; he designed this library and directed the
   refactor, but the notes grew so large that he can no longer find things or keep the whole in mind. He
   will read these documents cold, to remember what is going on. He must be able to follow every sentence
   without looking anything up.
2. **New AI agents**, afterwards, who know nothing and must get up to speed quickly.

This is a re-organization, not a summary: the information is kept, in an order a reader can use.
Lean towards keeping. Leave out what is stale or misleading (say nothing of a superseded design unless
the reader needs it to understand the current one, and then one line).

## The set (all in `/home/nick/repos/T3Toolbox/dev/refactor/`)

| File | Holds |
|---|---|
| `README.md` | The entry point and map (written by the orchestrator, last). |
| `01_OVERVIEW.md` | Why the refactor exists, its arcs and how they relate, the timeline, the state in one page. |
| `02_GLOSSARY.md` | Every term, letter and variable name of the refactor, in plain words. |
| `03_DESIGN_sampling.md` | The design as it stands: graded messages, the engine, jets, kinds, the fitting layer. |
| `04_DESIGN_data_space_and_packing.md` | The design as it stands: the data space and its metric, weights, ragged and packed forms, padding and masking. |
| `05_BUILT_part1.md` | What was built, slice by slice: P0 to P16, the jets (P4a to P4d), the data metric (M0 to M5). |
| `06_BUILT_packing_and_after.md` | What was built: the packing arc (K0 to K7), the small pieces after it, the two side arcs. |
| `07_REMAINING_PART1.md` | The work left in Part 1, as a working description with a complete checklist. |
| `08_ROADMAP.md` | Everything planned after Part 1, and the backlog. |
| `09_DECISIONS.md` | Open questions for the maintainer, decisions to revisit, and the register of decisions in force. |
| `10_PROCESS.md` | How the work was run, what went wrong, what was learned, the practical rules of the machine and the gate. |

Refer to the other documents by these names. Do not repeat at length what another document holds: say it
in a sentence and point there. But a reader must never need another document to understand a sentence of
yours: define a term the first time you use it, even if the glossary has it.

## How every document begins

Three short sections, in this order, before anything else:

- **Purpose**: what this document is for and why the thing it describes is being done (the motivation,
  not only the fact).
- **What this covers** (and, where it helps, what it does not).
- **Connected documents**: which of the others to read before, with, or after this one, and for what.

Then a status line with the date (2026-12-05) and the commit the facts were checked against (`8530f679`
on the branch `graded-messages`).

## Truth

- **The latest statement wins, and the code wins over every note.** The notes contain many names that
  were later changed (for example the survey found that `TARGET_DECISIONS.md` still says `jet_to_dual_jet`,
  `oracle.evaluate` and the letter `J` where the code has per-kind names, `query` and `P`). Before you
  write a function, class, module or argument name as current, check that it exists:
  `grep -rn "name" /home/nick/repos/T3Toolbox/t3toolbox`. You may read the code freely. Do not run tests
  or any long command.
- If the reports disagree, or a report marks something "status unknown", look in the original notes or
  the code and settle it if that is quick; otherwise write it down as unsettled. Never smooth a doubt
  over.
- Do not invent. If you do not know, say so in the text.

## Decisions: who made them, and how firmly

The maintainer's sharpest complaint about the old notes: things he agreed to tentatively, or that an AI
orchestrator or agent decided, were written down as fixed law and followed dogmatically. So whenever
you state a decision or a rule, carry three things with it where the reports give them:

- **who**: `Nick` (his own formulation), `Nick agreed` (he accepted a recommendation), `orchestrator`
  (Claude, running the work), or `agent`;
- **how firm**: `firm`, `tentative`, or `firmness not recorded`. Most entries are "not recorded". Never
  write "firm" unless the notes say so in his words;
- **its purpose and its limit**: what problem the rule answers and where it stops. A rule without its
  purpose is how the trouble started. If the notes give no purpose, say "purpose not recorded".

Write rules as guidance with reasons, not as commandments. Do not write "must" or "never" for anything
except what the maintainer stated as firm.

## Open items

Losing an unresolved item is the one failure that matters most. Every open item in the survey reports
(their section 5) belongs in exactly one of `07_REMAINING_PART1.md` (work scheduled inside Part 1),
`08_ROADMAP.md` (work after Part 1, and the backlog) or `09_DECISIONS.md` (a question the maintainer
must answer, or a decision to revisit). The writers of those three are told this. If you write another
document and meet an open item, mention it in one line and point to where it lives; do not make your own
list.

## Pointing at the old notes

The old notes will be moved, unchanged, as follows. Cite the NEW paths (relative to the repository
root), so that your pointers work after the move:

- `dev/graded_messages/<anything>`  becomes  `dev/archive/graded_messages_2026-12-05/<anything>`
- the survey reports become `dev/archive/consolidation_2026-12-05/survey/<name>.md`
- `dev/HANDOFF.md` (the old one) becomes `dev/archive/handoff_2026-12-05_pre-consolidation.md`
- `dev/PROCESS_HANDOFF.md` becomes `dev/archive/consolidation_2026-12-05/PROCESS_HANDOFF.md`
- `dev/zeroing_validation/` becomes `dev/archive/consolidation_2026-12-05/zeroing_validation/`
- staying where they are: `dev/howdoi/`, `dev/validator/`, `dev/OPEN_QUESTION_*.md`, and everything under
  `docs/`, `t3toolbox/`, `tests/`.

Give a pointer where a reader might want the full record (a slice's handover, a plan, a measurement).
Do not litter: one pointer per topic is enough.

## Style

- Your own natural voice: plain, direct, brief. Short paragraphs. Tables where the content is tabular.
  Do not imitate the style of the old notes.
- Mathematics in plain text or simple Unicode (`J: X → Y'`, `½‖ω⊙r‖²`); code names in backticks.
- No private shorthand. The notes are full of labels such as "O-44", "F3.2", "row 5.4", "entry 187",
  "G2": use such a label only as a pointer in parentheses after you have said the thing in words.
- Dates as `2026-11-25`. Commit hashes as eight characters.
- No preamble about yourself, no closing summary of what you wrote.
- Size: as long as the content needs and no longer. Each prompt gives a rough budget.

## Rules of the task

- You write exactly one file (the path is in your prompt). You edit nothing else, run no git command
  that changes anything, and run no tests.
- When you finish, your final message to the orchestrator is at most 120 words: the path, the line
  count, anything you could not settle, and any open item you met that you believe has no home.
