# Survey brief (read this first, whole)

You are one of several agents surveying the working notes of a large refactor, so that the notes can be
reorganized. You read an assigned set of documents and write ONE survey report. You change nothing else.

## The situation

T3Toolbox (`/home/nick/repos/T3Toolbox`) is a NumPy / JAX library for Tucker tensor trains. It has a *ragged*
layer (tuples of arrays of different shapes) and a *uniform* layer (the same objects padded into single arrays
with boolean masks, so that jax can vectorize). The last release is 2026.5.0 (2026-11-15). Since then a
collection of refactors has run on the branch `graded-messages`:

- **Part 1 (slices P0 to P20):** unify the sampling operations (`probe`, `apply`, `entries` and their
  derivatives and transposes) around "graded messages", with one engine replacing the scattered kernels.
  P0 to P16 are built. P17, P18, P19 remain, plus two small slices (`from_t3`; the "seed route" for `c`).
- **The jets arc (P4a to P4d):** one jet group of any number of axes in the contraction engine.
- **The data-metric arc (M0 to M5):** weights, duality and typing of the data space.
- **The packing arc (K0 to K7):** how ragged and packed (uniform) forms cross between the layers.
- **Small pieces after K7** (2026-12-05), and a zeroing / padding guideline with its validation.
- **Side arcs:** "How do I ...?" documentation pages (`dev/howdoi/`), and a plan for a shape matcher /
  validator (`dev/validator/`).
- **Planned:** bug fixes after Part 1; the matcher arc (with a `typ.Any` audit); Part 2 (performance: plans,
  policies, tuning; possibly traced masks); a backlog called Part 3; a simplification pass; a full review
  before release.

The notes have grown to about 2,500 files and nobody can find anything. The maintainer (Nick) wants them
reorganized into a few clean documents, and the rest archived. He also reports a second problem, which
matters for how you read: **things he agreed to tentatively, or by mistake, were written down as fixed
decisions and then followed dogmatically**, sometimes in conflict with each other, with the library's
principles, or with common sense. Many "decisions" were also made by the AI orchestrator or by agents, not
by him.

## What you produce

One Markdown file, at the path your prompt gives you. Plain words. Define any term of the refactor's private
vocabulary the first time you use it (a reader who was not there must be able to follow). Cite sources as
`path` plus a section, entry number or line range, so a later writer can find the passage. Do not pad: a
fact once, in the section where it belongs. Aim for 300 to 700 lines; go over if open items need it.

Use exactly these sections:

### 1. Inventory
A table of the documents you were assigned: path | what it is (15 words at most) | dates it covers |
status | suggested disposition.
- status is one of: `LIVE` (still the working truth) / `REFERENCE` (still accurate, consulted) /
  `SUPERSEDED by <what>` / `RECORD` (history of how something was built or decided) / `TOOL` / `DATA`.
- disposition is one of: `KEEP` (must stay findable as it is) / `FOLD` (its live content goes into the
  consolidated documents, then it is archived) / `ARCHIVE` (history only).
- Folders of scripts, logs and data: one row per folder with a file count, not one row per file. Say if
  anything in them is still used (for example a gate script).

### 2. What was done
Facts in order of time: which slice or step, the dates, the commit hashes if the documents give them, what
changed in the library (modules, functions, names added, removed or renamed), test counts, CI state.

### 3. The design as it stands
The concepts, definitions, names and principles that are current *after* everything you read (the latest
statement wins; say what it replaced when that matters). This is the material a design document will be
written from. Give definitions, not pointers alone.

### 4. Decisions
A table: source (file and entry) | the decision in one or two sentences | who made it | how firm | purpose
and limit, if stated | still in force?
- "who" is one of: `Nick, his own words` (quote the key words, with the date) / `Nick, agreeing to a
  recommendation` / `orchestrator (Claude)` / `agent` / `unclear`.
- "how firm": `firm` / `tentative` / `not recorded`. Do not guess firm.
- Mark with **REVISIT** any decision that (a) conflicts with another decision or with a stated principle,
  (b) forced notable complexity, (c) was later questioned, overruled or narrowly avoided, or (d) was made by
  an agent or the orchestrator on something that reads like the maintainer's call. Say why in a few words.
- A long log need not be copied entry by entry: group routine entries ("entries 40 to 57: wording of error
  messages in K4") and spend the rows on the ones that shape the design or are marked REVISIT.

### 5. Open items
Everything not resolved, each with enough description to act on without opening the source: owed work,
things "carried" to a later slice (P17, P18, P19, or later), deferred features, bugs found and not fixed,
questions put to the maintainer and not answered, caveats a later slice must respect. For each: the source,
and when it is scheduled (P17 / P18 / P19 / after Part 1 / the matcher arc / Part 2 / Part 3 / unscheduled).
**This section must be complete. Losing an open item is the one failure that matters most.** If you are not
sure whether something was resolved later, list it and say so.

### 6. Story material
For a narrative history: turning points, surprises, mistakes and what was learned from them, how long
things took, how many agents, representative quotations of the maintainer (verbatim, dated). Short.

### 7. Doubts
Contradictions you found, things that look stale, things you could not determine.

## Rules

- Read-only, except your one report. No edits to any other file, no git command that changes anything
  (`git log`, `git show`, `git diff` are fine), no tests, no long-running commands.
- **Depth (the maintainer's instruction, updated).** Read in full: plans, decision logs, logs, handoffs,
  handovers, carry-over notes, design notes, build notes. **The back-and-forth review cycles of completed
  slices (review rounds and the responses to them) are to be summarized by their main points and then
  archived:** for those, read the verdict and the headings of each round, and read closely only what was
  deferred, disputed or left open, a decision made in passing, or something that explains why the design
  is as it is. A finding that was simply fixed needs no row; give each slice's review history two to five
  lines in section 2 (how many rounds, what the reviews caught that mattered). Reviews of PLANS (as
  opposed to slices) deserve a closer read, since they shaped the design. Two more cases where you read the head and scan the rest
  for notes, questions and TODOs: machine-generated listings (site scans, inventories, measurement tables),
  and files named `prose_edits.md` (drafts of docstrings and error messages that were then applied to the
  code). Scripts, logs and data files that are not Markdown: list them by folder; open one only if a
  document's meaning depends on it.
- Write your report as you go (inventory rows and open items as you meet them), so that nothing depends on
  your remembering a long document at the end. Your assignment is sized to fit; if you find you cannot
  finish it, stop, say exactly which files you did not read, and return.
- Report what the documents say. Do not adjudicate a conflict; flag it. Do not invent a status: if a
  document does not say whether something was done, check the code or `git log` briefly, or say "unknown".
- Other agents cover other documents. If yours refer to something outside your set, note the pointer and
  move on.
- Your final message back is a summary of 150 words at most: the path of your report, its line count, the
  three or four most important findings, and anything that needs the orchestrator's attention.
