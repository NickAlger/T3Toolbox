# 10 · How the refactor was run: process, cost, lessons, and the machine

## Purpose

The maintainer's next working session is about improving how development is done in this library: how work is
orchestrated, how agents get up to speed, how he and the agents talk. This document is the factual ground for it: how
the graded-messages refactor was actually run, what it cost, what went wrong and right, what was learned, and the
practical facts of the machine. It describes and does not prescribe. He warned that a process fix "can become just
another constraint that becomes dogma"; so every rule here comes with its origin and reason where recorded, and any
proposal found in the notes is labelled an untested idea.

## What this covers

How the work was run, period by period (1); what it cost (2); the maintainer's observations of 2026-12-05 in full
(3); the orchestrator's account and what the heavy process caught (4); the rules that accumulated (5); the light
process of the last day (6); what a new agent has to learn and what teaching it cost (7); the machine, environments,
CI, gate, tools, release gates and standing machine rules, which until now lived only in the old `dev/HANDOFF.md` (8);
open questions about process (9). Not covered: what each slice built (`05_BUILT_part1.md`,
`06_BUILT_packing_and_after.md`) and the design.

## Connected documents

Read `01_OVERVIEW.md` first (what the refactor is, its timeline); `02_GLOSSARY.md` for any term. `05_BUILT_part1.md`
and `06_BUILT_packing_and_after.md` hold the slice-by-slice record the costs here refer to. `07_REMAINING_PART1.md`
lists the slices a new process will first be tried on. `09_DECISIONS.md` holds design questions and the register of
decisions, and points here for process questions.

**Status:** 2026-12-05. Facts checked against `8530f679` on the branch `graded-messages`.

---

## Words used here

- **Maintainer**: Nick. **Orchestrator**: the Claude session that ran the work (briefed agents, relayed between them,
  ruled small questions, kept the logs, committed, read CI). **Implementer** / **reviewer**: the agents that write and
  critique a slice. **Closer** (K arc): a fresh agent that applies another's build scripts and runs the long checks.
- **Slice**: one reviewed unit of work (P0 to P20, P4a to P4d, M0 to M5, K0 to K7); a **part** is a piece of a large
  slice, reviewed on its own; a **round** is one review (verdict `SIGN OFF` or `NOT YET`) and its answer. A
  **handover** is the implementer's report; a **design note** its plan, written before code; **prose edits** every
  changed docstring and error message, written in full before the build.
- **Side branch / squash**: large slices were committed part by part on a local branch (`p16-wip`, `k1-wip`, ...) and
  squashed into one commit on `graded-messages`. **The gate**: the checks run before a commit (section 8.4).
- **Floor**: the oldest supported stack (Python 3.9, numpy 1.x, jax 0.4.30); CI has a floor leg and a current leg.
- **Battery**: a script comparing many output values on two trees. **Tally**: a node-by-node comparison of two `pytest
  -v` logs. **Witness**: a plugin recording the values each test computes. **Mutant**: a deliberate small break.
- **Padding / junk**: uniform objects are padded arrays plus host-numpy boolean masks; the slots whose mask is false
  are the padding; junk is whatever a caller or a test leaves there.
- **Decision log**: the orchestrator's numbered rulings (`M_ARC_DECISIONS.md`, 25; `K_ARC_DECISIONS.md`, 222).

---

## 1. How the work was run, period by period

### 1.0 Before the slices: planning (2026-11-13 to 11-16)

The design came out of conversation with the maintainer, criticized by reviewer agents, who found that a performance
framework piled on within a day was "the layer added last" and the weak part. The maintainer then stopped a fast
evening of decisions: "I feel like we are cutting corners here for expediency. Let's slow things down and plan
everything right." (2026-11-14, 22:19). The Part 1 plan was written by an Opus writer agent and criticized by an Opus
critic in four rounds, and approved on 2026-11-16, 21:16. Most critic findings of substance were "the plan decides X
without saying so".

### 1.1 The cloud session: P0 to P4 (2026-11-16 and 11-17)

- **The process**, as the maintainer set it (2026-11-16, 20:51): an implementer writes the slice, a reviewer critiques
  it, rounds until sign-off; the orchestrator looks it over and commits; major issues (a departure from a decided
  design row, a public name, the slice order) go to him, minor ones the orchestrator decides and records.
- **Agents**: Fable 5.2 at medium effort (his choice); a fresh implementer and reviewer per slice.
- **Artifacts per slice**: `P<n>_HANDOVER.md` (what changed, the tests and what each establishes, the gate's counts,
  departures); `P<n>_REVIEW_r<k>.md` (verdict on line 1; findings graded blocking, should fix or minor);
  `P<n>_RESPONSE_r<k>.md`; the orchestrator's entry in `LOG.md`. Reviewers judged the diff, not the handover, tested
  the tests by mutation in a scratch copy, and checked the mathematics with their own dense computation.
- **The workspace**: 2 cores, 7 to 8 GB, Python 3.13 / numpy 2.5 / jax 0.12 (ahead of CI); foreground commands cut
  off after ten minutes (hence the gate's `--detach` and `wait`); a server that stopped now and then (hence a check-in
  every 45 minutes, at the maintainer's request). A few hours per slice, one to three review rounds each.
- **How decisions reached him**: majors at once; a planned pause after P4 (2026-11-17). At that pause he decided to
  generalize the jets first; a writer and a critic planned slices P4a to P4d in three rounds, and he paused two days
  to review the whole plan.
- **Unseen**: CI runs only on `main` and on pull requests to it, so the branch had never run in CI; two floor failures
  from P1 and P2 sat unseen for three days.

### 1.2 The move to the laptop (2026-11-19)

"I'm going to continue this locally with Claude code on my laptop." The orchestrator wrote `ORCHESTRATION.md`, took a
laptop baseline of the whole gate and opened the draft pull request #26 so CI would run on the branch. The maintainer
signed off the changed plan and set how work would continue:

- **Agents**: two Opus 5.5 at high effort, the same pair kept from slice to slice ("Keep the same agents going so they
  have more context"). Their orientation turn used about 270k and 280k tokens.
- **Required reading**, new: each agent traces a handful of `TuckerTensorTrain` methods down through the backend, for
  the library's style and conventions (section 7).
- **Three planned pauses**, after P4d, P11 and P15. In between: "think from first principles about what we are trying
  to do here, and use judgement rather than blindly following rules. Please go slow and do things right rather than
  cutting corners for expediency." Big, unforeseen or uncertain questions went to him at once (a push notification
  reaches him); the rest waited for the pauses.

P4a to P4d took one afternoon. CI then found the floor leg hanging for hours (jax 0.4.30's default einsum path search)
and numpy-scalar `subTest` labels that xdist cannot send; the branch's first fully green CI came after P4b.

### 1.3 Design first, from P5 (2026-11-20 and 11-21): P5 to P15

From P5 each slice began with a design note by the implementer and a design review by the reviewer, then the
orchestrator's rulings, then the build and its review rounds. Who introduced this is not recorded (the first was
`P5_DESIGN_SKETCH.md`). Small slices (P15, P14b) skipped the design review by the orchestrator's ruling; the next
slice's design note was often written while the current build was reviewed. P5 to P11 ran overnight at 70 to 90
minutes a slice; P12a to P15 through the next night. Design reviews changed the engine's shape more than once. The
gate moved to `-n 2` workers at P9b (section 8). The first pair ended after P14b, its contexts nearly full.

### 1.4 A large slice in reviewed parts: P16 (2026-11-21)

A fresh pair (the maintainer: the first pair's contexts were near their limit), who read the required functions, the
slice log from P12, the notes of P12 to P15, and a list of "traps found so far" (section 7). P16 was built in parts on
the local side branch `p16-wip`, never pushed, the suite allowed to be red between parts, then squashed (the
maintainer, 2026-11-21). One day; 66 files, +9,895 / −4,583. During P16 he ordered a pause to make data-space weights
first-class: one agent wrote a sampling audit "to preserve Claude's context", and a data-metric plan took seven critic
rounds.

### 1.5 The data-metric arc on the orchestrator's judgement: M0 to M5 (2026-11-22 and 11-23)

The maintainer: "Go ahead with M2 and continue through the rest of the M slices, unless a major issue arises. Please
track decisions you make and we will discuss them after the M slice arc is complete." The orchestrator kept its first
decision log (`M_ARC_DECISIONS.md`). M2 was built in five parts by three implementers and two reviewers; M4 and M5
went without a design review. Six slices took about 14 hours overnight, then a stop.

On 2026-11-24 he went through the log, letting most entries stand and ruling on a handful in his own words. On M4 and
M5: "acceptable here; judgement in future. Comments are important. Scripted changes of comments have caused problems
before (e.g., breaking ascii diagrams, vertically misaligning carefully handcrafted signature type comments, etc).
When in doubt, do the review." On bitwise agreement: "Trying to keep all optimization steps bitwise is an admirable
goal but not strictly necessary." On side branches: "it is acceptable for a side branch to be temporarily wrong
during wip, as long as it is correct at the end." The same day he set a rule now in `CLAUDE.md`: additions to the
library go through the full review process (proposal, critic, implementation, review, gates); prototypes and drafts go
in `dev/`. A packing plan was then written and criticized in four rounds, and signed off on 2026-11-25.

### 1.6 The packing arc under the maintainer's process: K0 to K7 (2026-11-25 to 12-05)

The maintainer set the process in his own words on 2026-11-25:

> "The implementation will take the normal approach: an orchestrator oversees two Opus 5.5 agents on high effort, an
> implementer and a reviewer, both of which are instructed to get familiar with the library before starting, and to
> use judgement and first principles thinking rather than blindly following rules. Each slice includes a plan phase
> and an implementation phase. In the plan phase the implementer writes a more detailed plan about the specific
> slice, the reviewer critiques it, and they go back and forth until the reviewer signs off. Then they send it to the
> orchestrator, who can approve or send it back. Once approved, the implementer implements the slice, the reviewer
> reviews their implementation, and they go back and forth. Once the reviewer signs off, they send it to the
> orchestrator who either approves and initiates the next slice, or sends it back for more work. The orchestrator is
> advised to use their judgement for decisions along the way, except for big decisions or major unforseen problems
> which they can pause and talk to me about. The orchestrator logs all decisions, and then after the entire arc is
> complete, discusses it with me. I would like you to be the orchestrator."

And: "my instructions here in chat supercede those in BRIEF.md and ORCHESTRATION.md wherever they conflict." Also
that day: "Don't worry about the token cost."

How the orchestrator filled this in (its own reading, `K_ORCHESTRATOR_HANDOFF.md` §3, and `K_BRIEF.md`):

- **Artifacts per slice**: design note → design reviews and responses, rounds to sign-off → orchestrator approves →
  build → handover and build notes → reviews and responses → orchestrator approves → `LOG.md` entry, commit, push,
  both CI legs read. Working files per slice in `k<n>/`.
- **What counted as a "big decision"** to pause for: a departure from a ruling or the plan's design; a public name the
  plan lacks; a change of slice order or scope; a silent wrong answer in released behaviour; anything needing a new
  principle. Small things: decide, log, go on. `K_BRIEF.md` also gave agents latitude ("small choices are yours",
  recorded with reasons) where the P slices' brief had said "stop and report, do not decide".
- **Budget**: no agents beyond the pair (and replacements when one fills) without telling him.
- **The decision log**: `K_ARC_DECISIONS.md`, 222 entries. He covered entries 1 to 41 with one sentence after a
  four-day gap ("The decisions are fine.", 2026-11-30); of entries 42 to 222 he ruled only those where his words are
  quoted. The planned end-of-arc discussion of the log turned into the process discussion of section 3.

### 1.7 How the process grew heavier, slice by slice

Each addition answered a real miss; none was removed.

| Slice | What was added | What prompted it |
|---|---|---|
| K0 | Test edits first, run on the untouched library; deletion by script from an inventory scan; prose edits reviewed in two rounds before the build | A mechanical delete rule would have removed five section headers of kept code and left a false sentence |
| K1 (six parts) | Prose of every public text reviewed before each part was built; `ast` audits of the diff with a reason line per new keyword; expected-red lists recorded per subtest by a run; carry-over files for successor agents; re-based tests witnessed against the deleted functions | A dtype rule caught in prose that would have cast float64 data to float32; a wrong weight form gives the same numbers to every test; a predicted red list was wrong; agents ran out of context mid-part |
| K2 | An additive module of 879 lines still took a 56 KB design note, three design rounds, build notes by a fresh builder, a second reviewer's preparation: five readers before the build | (the same machinery applied to a small slice) |
| K3 | Part T: tests converted first on the unchanged library; value witnesses and shims to prove no test was weakened; the build written as step scripts on a scratch copy, applied by a "closer" | Three builders ran out of context before building anything |
| K4 | Parts A (additive), T, R (removal); refusal tables of every error message with its exact words (295 rows in a reviewer's table) | The new call forms did not exist yet, so part T could not come first |
| K5 | Three builders per part as the rule; 53 builder and 55 reviewer mutants in one part; a junk matrix; a permanent program-size gate | K5 changed how masking is done, touching every uniform number |
| K6 | Nothing new, but the full machinery for unreleased helpers: a 151-row refusal table, a 5,620-case battery, a witness plugin, three parts, 29 step scripts. Every part signed off in round 1 | (Credited for K6's speed: the reviewer's first look written before the design; the designer's reviewed prototype copied mechanically) |
| K7 | Revision 0 proposed a plugin wrapping the library in every test run; withdrawn at the maintainer's objection; the lean version is one registry test file | Goal: stop new code relying on zero padding |

By K5, each part was gated by the suite twice (builder, reviewer), the slow tier twice, a floor run, mutation runs and
value-comparison runs. A part that only changed how tests call a function cost about four hours of machine time.

### 1.8 The light process of the last day (2026-12-05)

After K7 the maintainer ordered small pieces one at a time, "very simple light edits", and the work ran differently.
Section 6 has the detail. On that day he moved the process discussion to a new session, "to develop new process
there, then test it out on the remaining Part 1 slices", and closed the session at 22:52: "that is all for now. I will
do the cleanup in another session."

---

## 2. What it cost

Agent counts are approximate (the records count differently); token counts are the agents' own where given.

| Slice or period | Dates | Wall time | Agents | Review rounds | Tokens | Change |
|---|---|---|---|---|---|---|
| P0 to P4 | 11-16, 11-17 | a few hours each | fresh Fable 5.2 pair per slice | 1 to 3 each | not recorded | P0: gate script, inventory, baseline |
| P4a to P4d | 11-19, 11:45 to 19:17 | one afternoon | the Opus pair | 2, 2, 1, 1 | orientation ~270k + ~280k | |
| P5 to P11 | 11-20, overnight | 70 to 90 min each | the same pair | design + 1 or 2 build | not recorded | |
| P12a to P15, P14b | 11-20/21, overnight | | the same pair (ends at P14b) | 1 or 2, some without design review | not recorded | |
| P16 | 11-21 | one day | fresh pair | design + parts, 1 or 2 each | not recorded | 66 files, +9,895 / −4,583 |
| M0 to M5 | 11-22/23 | ~14 h for six slices | M2: 3 implementers, 2 reviewers | 1 or 2; M4, M5 no design review | not recorded | M0: 1,579 scripted edits |
| K0 | 11-25, 16:40 to 20:46 | ~4 h | 3 (first pair filled; second reviewer) | design 3, build 2 | ~2.0M | ~11,400 lines deleted (315 names) |
| K1 | 11-25 to 12-01 | ~5 h + ~14 h, four-day gap | ~10 implementers, ~10 reviewers | 19 (design 2, prose 7, build 10) | ~12M | 16 library files, +2,329 / −1,671 |
| K2 | 12-01 | ~4 h | 2 + 2 | design 3, build 1 | not recorded | one module, 879 lines + 794 test lines |
| K3 | 12-01/02 | ~14 h, overnight | ~15 | design 2, texts 2, build 1 | not recorded | 54 files |
| K4 | 12-02/03 | ~32 h with a 13 h pause | ~21 | design 3, parts 1 or 2 | not recorded | 37 files |
| K5 | 12-03/04 | ~18 h | ~13 | design 2, each part 1 | not recorded | three parts |
| K6 | 12-04 | ~12 h | ~8 | design 2, each part 1 | not recorded | three parts, 29 step scripts |
| K7 | 12-05 | ~12 h (one redesign) | ~8 | design 3, then two parts | not recorded | lean design: ~80 library lines, 2 s of test time |

- K2 to K7 plus the last day: the library about +5,200 / −2,200 lines in 28 files; tests about +8,000 / −1,300 in 50.
- Over the K arc, about 40 implementer and 33 reviewer agents. "An agent lasted about one part after its orientation"
  (decision 83); reviewers reported context at about three quarters after orientation and one round. The orchestrator
  once ran a mechanical floor run itself, since "an eleventh reviewer would have needed an orientation to press the
  same button" (decision 81).
- K1's paper: design note 1,395 lines; prose edits 5,016 lines; 42 `K1_*` files (7,413 lines); 174 files in `k1/`.
- The maintainer expected the K arc to be "a few slices of a few hours each". It took ten calendar days and about a
  week of continuous agent work.

**Tests and commits.** 1,407 tests / 49,058 subtests at the 2026.5.0 release; 2,097 passed, 7 skipped, 1 xfailed,
96,330 subtests at the end. 372 commits on the branch (`git rev-list --count main..graded-messages` at `8530f679`).

**The size the notes reached.** `dev/graded_messages/`: 1,630 files, 51 MB (1,457 in `implementation/`). The slice
log 2,065 lines; the K decision log 2,106; the two K carry-over files 1,677 and 1,358 (grown from 42 and 73 by
appending; "where it stands" paragraphs were never retired); the agents' briefs about 350 (`BRIEF.md` 175,
`K_BRIEF.md` 171); `CLAUDE.md` 569.

**How long runs take on the laptop** (2,097 tests): the full suite at `-n 2` about 35 minutes (34 and 36 measured on
2026-12-05; 26 to 40 across the K arc); `tests/test_dispatch.py` alone about 20 minutes; module doctests 1 minute; doc
pages 20 seconds; examples about 9 minutes; Sphinx 12.5 to 15 minutes (about 18 at the release); the slow tier 24 to
29 minutes, serial. The whole gate was about 49 minutes at the 2026-11-19 baseline (1,632 tests, suite at `-n 3`).
**CI** takes 20 to 35 minutes.

---

## 3. The maintainer's observations (2026-12-05, 14:06 CT)

His words, as the orchestrator recorded them in `PROCESS_HANDOFF.md` §2 ("lightly trimmed" there; the untrimmed
message is not on file). Reproduced in full.

> A perennial pattern is that things have been over-complicated in this Part 1 arc, particularly later in the arc,
> and particularly in the K-slices. I don't have a specific diagnosis of exactly what it is, it is just an overall
> feeling that comes from seeing this arc as a whole. Some symptoms:
> 1. The narrowly avoided idea of restructuring the entire way that tests are done in K7 just to catch potential
>    drift problems with padding. The idea of guarding against future drift is good. The proposed approach was way
>    out of proportion.
> 2. The narrowly avoided modification of carried frames based on a blind reading of the junk-in clean-out rule.
>    The idea to be generous in what a function accepts and strict in what it returns is generally good hygiene.
>    But it got codified into a hard rule then taken too far.
> 3. The proliferation of bloated functions; e.g., lots of functions which have, say, 40 lines of comments and 10
>    lines of checking code, just to do a trivial operation, often a one-liner in the return. If I look at any one
>    function in particular I can see the reasoning for why it is the way it is. But scanning over the new code
>    from an eagle eye view, it just seems like something is wrong.
> 4. The huge amount of time and effort it takes to do relatively simple slices and arcs. The task in the K-slices
>    arc is really not that complicated. I was expecting a few slices of a few hours each. It ballooned into an
>    incredibly long and complicated process where slices split into sub slices and took a week of nonstop effort
>    from a team of smart agents working around the clock.
> 5. The huge amount of plan documents and how scattered they are. I am having a very difficult time following
>    your points and making good decisions, because I keep having to look up what terms mean and find the places in
>    the documentation which contain the discussion and definitions. I am absolutely sure that there are many
>    things I have misunderstood, and likely made suboptimal decisions on as a result.
>
> The pattern has been that in the early slices things are going well, but as the length of the arc drags on, the
> complexity explodes so much that it is not possible to keep everything in mind at once and make good decisions.
> Initially, we are thinking through things from first principles. Later, the complexity exceeds our capacity to
> understand as a whole, so we start reaching for rules to follow. It is particularly noticeable after starting up
> with a new agent, or after conversation compactions. It's a problem for me as a human too.
>
> I think the primary issue results from trying too hard to satisfy mis-specified constraints, rather than taking
> a look at the constraints themselves and seeing the bigger picture of what we are trying to do; where the
> constraints came from; their spirit and limitations. The harder someone tries to satisfy constraints, the more
> that minor mis-specification of the constraints matters. And the extensive plan implement and review process and
> the use of smart high effort agents is very "try hard". But using less process and agents with less effort has
> also shown drawbacks in the past, where things entered the codebase without being thought through carefully
> enough. Early on in an arc, the high effort smart agents use their intelligence to understand the goal and make
> wise decisions. Later on, they use their intelligence to find overly complicated solutions to a web of slightly
> mis-specified constraints.
>
> A compounding factor is that sometimes I don't fully understand a question, and tentatively agree to a
> recommendation. Then that becomes a "maintainer's decision" which becomes a hard constraint. At the same time,
> many times I do fully understand a question and my answers should be taken as hard constraints.
>
> Another factor is the decision to make the agents read through a battery of existing functions to get the vibe
> of the library. They seem to be copying the style literally even when it is not appropriate. It also bloats the
> context a lot. This was in response to problems in previous situations where agents without reading started
> introducing approaches and styles into the code which did not fit; for example, making lots of classes with
> mutable things and overly complicated software engineering patterns when immutable data types and pure functions
> do the trick, misunderstanding how the backend and frontend work, doing signature shape comments poorly or
> skipping them, batching and stacking incorrectly, writing plain einsums instead of using the contractions
> engines, writing code that only works properly on the layer they are working on but not in other layers, and so
> on. Forcing the agents to do some reading has reduced these issues noticeably.
>
> I don't have any solutions here. If we come up with a process solution, this can become just another constraint
> that becomes dogma and causes more problems down the road. Maybe the solution is for me to be more watchful, do
> things in smaller chunks, and accept that drift will happen and we need to periodically clean it up.

Two earlier statements of the same concern, from the K7 redesign (decision 177, 2026-12-05, 03:55): "This feels like
an overly complicated solution which arises when trying too hard to satisfy mis-specified constraints ...
Automatically preventing drift in the uniform layer padding is a small goal in the grand scheme of the library, but
the proposed solution involves a complete restructuring of the way testing is done." And on validating guidance with
an agent (decision 216): "If we try too hard to make the agents match our decisions in borderline cases, we are
trading lower variance for higher bias."

---

## 4. The orchestrator's account, and what the heavy process caught

### 4.1 Why it went wrong (the orchestrator, `PROCESS_HANDOFF.md` §4)

1. **Requirements only accumulated.** Each answered a real miss (sections 1.7, 5); none was retired.
2. **Rules were handed over without their purpose.** Briefs were long lists of musts from a log that records what was
   decided and rarely why or where it stops; a fresh agent cannot tell which rule matters, so it satisfies all of them
   as hard as it can. "Junk in, clean out" (a user's junk in the padding must not corrupt results) was written as
   "every output's padding is zero" and nearly applied to a frame a function merely carries; the maintainer caught it.
   His restatement was two questions: what does the function's contract promise to hand back as the same thing, and
   what would break downstream if it were not the same (decisions 191, 198).
3. **Nobody in the loop owned proportion.** A reviewer finds findings, an implementer satisfies them, rigor escalates;
   only the maintainer asked "is this too much?". K7's first design wrapped the library in every test run, justified
   by a proxy ("only 7% of calls see junk") and a number measured with the existing dedicated tests switched off. The
   orchestrator recommended it. With those tests on, the suite already caught all 18 mutants. Its own words (177): "I
   let a proxy become the goal."
4. **The orchestrator after a compaction is a rule-follower too**: it resumes from a file of rules and next steps.
5. **Tentative answers were recorded as decisions.** "I lean towards option C ... spell out the exact type in the
   function signature" (92) became, in the orchestrator's extension, "a signature states the exact type" and decided a
   later review finding; "I lean towards adding a public unpack. But I could be convinced otherwise" (120) was built.
6. **The bloated functions come from specific requirements**: the error-message table, docstrings in full before
   code, one argument per line with a shape comment, applied to every function touched. Much checking code is
   hand-written structural validation, which the planned matcher (`dev/validator/`) is meant to replace.
7. **Reports to the maintainer used the arc's private vocabulary** and assumed documents he had not read.

### 4.2 What the heavy process did catch

So that it is not simply thrown out:

- Released silent wrong answers closed in K3 to K5: a boolean index read as the integer 1; the uniform backend packing
  a ragged sample without reading its widths, silently dropping coordinates. K7: a same-frame guard, released since
  2026.2.0, that wrongly refused and wrongly accepted uniform tangents.
- K6, in unreleased code: one mode's data divided by another mode's scales when a list was short; a size-1 jet axis
  broadcast silently to the jet shape.
- K1's prose-first reviews, before any code: the float64-to-float32 dtype rule; an oracle path that never reaches the
  engine and would have misread a weight; a returned block weight aliasing the caller's array; a regression of the
  released call form carried since P16.
- In reviews: an assertion lost in a test merge; a claim of unreachable code disproved by a trace (the orchestrator had
  ruled without one: "a reach claim is settled by a trace before it is ruled on", decision 155). Earlier: the entries
  index's `d` never checked (P11); a packed `y`'s padding summed (P14); a wrongly "equivalent" mutant that made the
  regularizer `2d` times too large (P15); three silent wrong answers in the data-metric plan's design (M2).
- K5's masking change touched every uniform number: "the one place where the full apparatus ... clearly earned its
  cost." What reviewers credited most: a reviewer writing its own first look and dense model before seeing the design
  or the build ("paid for itself", K6, K7; "What kept holding", decision 83).

### 4.3 Things any process has to live with (`PROCESS_HANDOFF.md` §7)

An agent has a finite context and no memory: what it knows is what it reads, and reading costs context. The failures
the required reading prevents are real, and so are its costs. One laptop runs one heavy job at a time, with other
sessions in the same checkout. The orchestrator's context is compacted on long runs. The maintainer works on other
things in between and returns cold; he needs to answer a question without looking anything up.

---

## 5. The requirements that accumulated

This table is evidence of how rules piled up, not a list to follow. It lists the standing rules agents were handed by
the end of the K arc (mostly from `K_BRIEF.md`, `BRIEF.md` and the two carry-over files; survey report 22 §4). "Set
by": `Nick` (his words), `Nick agreed`, `orchestrator`, `agent`, `unclear`. Purpose and limit: whether the notes ever
stated them.

**Process rules**

| Rule as handed on | The miss it answered | Set by | Purpose / limit stated? | Cost, where known | Conflicts |
|---|---|---|---|---|---|
| Implementer and reviewer go back and forth to sign-off; orchestrator approves and commits | | Nick (11-16, 11-25) | purpose not recorded | | |
| Every slice has a reviewed plan phase, small ones too | Seams found in every design round | Nick for K (11-25); "small ones too" orchestrator, citing his "When in doubt, do the review" | not recorded | a design round per slice | Nick on 12-05: "not require sub-slices or extra machinery" |
| Required reading: trace `TuckerTensorTrain` methods into the backend | Agents' code that did not fit (section 7) | Nick (11-19, 11-21) | purpose stated at the time ("style and conventions"); no limit | about half an agent's context | Literal copying of the heaviest style (Nick, 12-05) |
| Keep the same pair slice to slice | | Nick (11-19: "so they have more context") | purpose stated | | Agents lasted about one phase; replaced by fresh pairs and, in K, fresh agents per part |
| Prose first: every changed public text written in full and reviewed before the build; pasted, never retyped | A dtype rule caught in prose | orchestrator | purpose not stated in the briefs | a prose round per part; K1's prose file 5,016 lines | Bloated functions (Nick, 12-05) |
| Every refusal's exact words tabulated; tests match the words; each message names its fix and a test runs the fix | Users not told the fix | agents' design notes; orchestrator rulings | purpose stated; no limit | tables of 295 (K4), 150 (K5), 151 (K6) rows, re-tested whole by reviewers, also under `jit` | |
| Site lists come from an `ast` scan with an explicit keep-table, never by hand | Hand lists missed sites three times | agent (a reviewer's lesson); orchestrator (K68) | purpose stated; no limit | a new scan script per slice and per reviewer (over a dozen) | |
| Expected-red lists recorded by a run, never predicted | A prediction was wrong | orchestrator | purpose stated; no limit | | |
| Per-node tally of every `-v` suite against the previous log | Slices that change which tests exist | orchestrator | purpose stated; no limit | each suite run (26 to 40 min) by implementer, reviewer, often a closer | |
| Mutants for every new check, killed by the part's own tests; reviewers add their own | "Untested branches of a structural check show up only by mutation" | orchestrator; the scale grew from agents | purpose stated; no limit | from 7 mutants (K1 part 0) to 53 + 55 (K5 part R) | |
| Value witnesses on the before and after trees prove a conversion weakened no test | Part T conversions | reviewers (agents) | purpose stated; no limit | nine separate witness plugins, each roughly doubling suite time | |
| Batteries: old against new values, bitwise, on an archive of the base | "Nothing moved" | agents' design notes | not stated | | Nick: bitwise identity has low weight; "the same value" means equal within rounding (11-20, 11-24) |
| Tests converted first on the unchanged library (part T) | A lost kill is then the conversion's | builder's proposal, orchestrator ruling (decision 98) | purpose stated | required the shims, witnesses and remake chains | |
| Build as step scripts on a scratch copy, applied by a closer; tree checked identical to the remake | Agents ran out of context; shared machine | emerged from K3's builder; orchestrator (decision 126) | purpose stated; no limit | chains of up to 9 steps, base commits to track | |
| Never re-flow a docstring paragraph to change a sentence | A wrap script re-filled a whole paragraph | unclear: the carry-over says the maintainer's; decision 33 the orchestrator's | purpose stated; a limit stated (a forced re-wrap) | helper tools `refill`, `para_sub`, `wrap(keep_literals)` | No maintainer quote found |
| K1's weights audit: a reason line for every new `full_weight=` keyword | A wrong conversion is invisible in the numbers | K1's design note (agent) | limited to K1 | 159 reason lines; spawned "no helper lambdas in construction lines", whose only purpose was the audit tool | |
| Each handover lists the `typ.Any`s left in touched signatures, with reasons | "often it signals a sub-optimal design" | Nick (11-25) | purpose and limit stated (do not hunt others; the dense reference exempt) | | |
| Floor runs on the local `tttt` env in handovers and reviews | | agents | not stated | a sign-off waited on it (K1 part 5) | The brief: the floor is CI's; `tttt` only reproduces a CI failure; `tttt` is numpy 1.22, CI's floor 1.26 |
| A reviewer writes its own first look before seeing the design | Anchoring | orchestrator | purpose stated | | |
| Reviewers start their long runs first, detached | Reviewers ran out of context at the end | agents' lessons; orchestrator (decision 137) | purpose stated | | |
| Check a historical claim at its source (`git archive v2026.5.0`) | A false claim reached a handover | agent | purpose stated | | |
| Expected test values come from loops over dense arrays, never the reference module or the engine | Tests comparing a function with itself | orchestrator | purpose stated | | |
| One heavy run at a time; one agent runs tests at a time; never Sphinx beside tests; nothing left running at the end of a turn | Out-of-memory incidents | Nick's incident report; orchestrator's wording | purpose and limit stated | | |
| Docs steps of the gate run on an archive copy of the commit | Other sessions' draft pages in the tree | Nick's relay (12-04) | purpose stated | a copy per gate | |
| Ask the orchestrator before any run longer than one test file | The permission system refused a run | agent | | | |
| "Stop and report" for anything the plan did not foresee (P slices); "small choices are yours" (K slices) | | orchestrator (both) | | | The two briefs differ; the K one won |

**Design rules handed to agents**

| Rule | The miss it answered | Set by | Purpose / limit stated? | Conflicts |
|---|---|---|---|---|
| "Junk in, clean out" (rule G2 of the packing plan) read as "every output's padding is zero" | Junk corrupting results | Nick agreed to "liberal in, canonical out"; the absolute reading came later in the log | no limit stated | Nearly zeroed a carried frame; replaced by the zeroing guidelines page (`docs/contributor/padding_zeroing_guidelines.md`) |
| Masking by selection (`where`), with a zero of the array's dtype, before any cast | `0 * nan = nan`; numpy 2 type promotion | the packing plan; orchestrator (brief's trap list) | purpose stated | Now an open question for the maintainer (multiply or select); `09_DECISIONS.md` |
| Junk in every padding of every packed test operand; K7's registry and hostile helpers | Junk leaking into a reduction | orchestrator; the lean K7 design confirmed by Nick | purpose stated; Nick's limit: "a small goal" | Revision 0 of K7 |
| Size 1 legal on the stack axes `W` and `C` only | Silent broadcasting | the packing plan, signed off by Nick | purpose and limit stated | |
| Spell out a plain union in the signature; no alias | Readers hunting for a definition | Nick (12-01, a "lean") | purpose stated | Extended by the orchestrator to "the type written is exactly true" |
| Signature columns aligned; new lines within 120 columns | Comments are the contract | `CLAUDE.md` (Nick); the 120-column check by agents' tools | purpose stated | Prose drafted at one indent breaks 120 when pasted |
| Only `packing` names `check_*` functions in the backend (a pinned test) | | unclear (a test predating the arc, extended) | purpose not recorded | Forced a variable rename and private readers |
| The dense reference module imports neither `jets` nor `packing` | An oracle sharing code with the engine | agent (a reviewer), pinned by a test | purpose stated | |
| A wrong container is `TypeError`; counts and shapes `ValueError` | | agent | | |
| Structural problems always error | `CLAUDE.md` house rule | Nick (`CLAUDE.md`) | purpose stated | K6 and K7 used it to refuse calls that ran and gave right answers; Nick's "generous in what it accepts" (decisions 195, 208) points the other way |
| Program-size gate measured at `d = 3` and `5` | Per-mode loops growing with `d` | orchestrator / agents | purpose stated | |

---

## 6. The light process of the last day (2026-12-05)

### What was done differently

From decision 189 (12:12): "This should be very simple light edits and not require sub-slices or extra machinery. I
do not want to see this slice spill over into anything complicated. ... They do not need to do the required reading
of TuckerTensorTrain methods. I want to see their plan before they start implementing." From decision 204 (18:39): "In
the remainder of this session, you can use judgement about when to use a reviewer and when not to."

- The goal in his words. One implementer (Opus, medium effort), no required reading, told to look first and report the
  smallest change, with a size budget and "if it needs more, stop and tell me". A plan of a page or two shown to him
  only where he asked (the first piece).
- Direct edits on a short side branch: no step scripts, no parts. One review, or none for a few lines (from 18:39, at
  the orchestrator's judgement).
- The suite once; the slow tier only when the optimizer path was touched; doc pages and Sphinx on an archive copy; the
  floor env on the changed test files; a tally against the previous run. Squash, push, read CI.
- Read-only survey agents for measured questions, four times: over-literal readings of the junk rule; tests relying on
  `randn`'s junk; a context-free agent validating the zeroing guidelines; the library against the guidelines.
- He began saying how firmly he holds an answer, and the log recorded it: "the preference is weak, and the decision may
  be reversed later with little fanfare if it causes undue complications" (199); "I am not so confident in it as to
  make it a hard rule or constraint that should bind future decisions going forward" (199); "Medium confidence. Not
  precedent." (212).

### The pieces

The first four are those of `PROCESS_HANDOFF.md` §6; the rest landed after it was written. All landed with green CI.

| Piece | Library change | Agents | Time (his word to commit) | Review |
|---|---|---|---|---|
| Optional `mask=` on seven corewise functions | about +170 / −90 (code +119 / −59), against an estimate of ~70 | implementer + reviewer | about 3 h | plan once, build once |
| Three classes defined `allclose` twice (the old definitions were live) | −39, a few added | implementer + reviewer | about 40 min | once |
| `local_model(frame=F)` keeps the caller's frame | 3 lines (+8 / −4 with texts) | implementer | about 40 min | orchestrator read the diff |
| Three functions returned padding they should not (`retract`, `project`, `to_ut3`) | about 30 lines | implementer | about 1.5 h | orchestrator read the diff |
| `UNIFORM_COREWISE.randn` zero padding | +5 / −3 | implementer | about 33 min | orchestrator read |
| `zero_padding=` keyword on the uniform `randn`s | about +54 / −24 code | survey agent + implementer | about 2 h | none |
| Zeroing guidelines page (105 lines) | docs page | orchestrator drafted; 1 validating agent; 1 survey agent | 19:36 to 21:13 | Nick corrected the draft three times, then after the validation |
| Fixes A and B from the library survey | +15 / −8 (six code lines) | implementer | about 1.5 h | none |

### What it showed (observations, `PROCESS_HANDOFF.md` §6 and the log)

- "Look first, then tell me the smallest change" produced three-line and thirty-line answers where the old process
  would have produced a design note. Most of the elapsed time was the 35-minute suite.
- The first piece still came in at more than twice its estimate: seven signatures rewritten one argument per line, and
  docstrings the change made false.
- Pieces turned up pre-existing bugs nobody was looking for: the `allclose` definitions dead since 2026.2.0 (found
  while planning the mask), a missing stack-shape check in `T3Variations.allclose`, `randn`'s junk.
- What went wrong: zeroing `randn`'s padding silently weakened three groups of tests that used it as their junk (one
  became vacuous; the implementer found it), which led to a survey and the keyword. The guidelines page's "never a
  multiply" ran ahead of a decision the maintainer had not made, and was removed (220). The guidelines were validated
  on an earlier version of the page; the page as it stands has not been validated.

Lessons the orchestrator wrote down for itself on the last day (`K_ORCHESTRATOR_HANDOFF.md` §0; its own notes,
untested as a process): weigh a design against the size of its goal; state a size budget; a rule carries its purpose
and its limit; questions to the maintainer are self-contained, in plain words, with a default; record how firmly he
answers; a number measured with existing guards switched off is not evidence.

---

## 7. What a new agent has to learn, and what it cost to teach it

### 7.1 What the required reading prevented

The maintainer's list (section 3): agents without the reading made classes with mutable state and complicated
patterns where immutable data and pure functions do; misunderstood how the backend and frontend divide the work; did
signature shape comments poorly or skipped them; batched and stacked incorrectly; wrote plain einsums instead of
using the contraction engines; wrote code that works on the layer they were working on and not the other. "Forcing
the agents to do some reading has reduced these issues noticeably."

From P16 the brief also listed "traps found so far", each of which cost a review round or would have shipped a
silent wrong answer: a size-1 axis broadcasting where a rank was meant; junk in the uniform padding leaking into a
reduction; a test comparing a function with itself; a wrongly claimed "equivalent mutant"; a swapped pair of
same-shaped arguments; a float64 `eps` on a float32 run.

### 7.2 What it cost

An orientation (`CLAUDE.md`, several design pages, the plan, the battery of functions) used about half of an agent's
context (about 270k to 280k tokens at P4a). So agents lasted about one phase and handed over through carry-over
files, which grew into more documents and more rules; and the reading invites literal imitation of the heaviest
examples. Most lessons the agents recorded for each other were about tools and the machine, not the library's design.
An untested idea (`PROCESS_HANDOFF.md` §8): one page of named failure modes, each with a short good example.

### 7.3 Hard-won facts about the library (from the carry-over notes)

These would seed any shorter orientation. Each was learned at a cost.

**The uniform layer and its masks**
- Masks are host numpy booleans (static jit structure); data flows through `xnp`. Most of the uniform layer masks by
  multiplying (`ut3_masking.ut3_apply_masks`, `ufv_masking.ufv_apply_frame_masks`,
  `ufv_masking.ufv_apply_variations_masks`), so core padding has to be finite; the sampling layer selects with `where`
  since K5. Which is right is open (`dev/OPEN_QUESTION_masking_mechanism.md`). Finite junk cannot tell a product from
  a selection; `inf`/`nan` can. The two differ in the sign of a zero: compare values, not bytes.
- Masking is layered: the uniform tangent faces mask twice (the engine's exit mask, then
  `utv_sampling._remasked_transpose_output`), so removing one mask family changes nothing; a negative control has to
  remove every layer. Cast after masking: before K5 a float64 `1e200` in padding became `inf` on a float32 frame.
- `UniformTuckerTensorTrain.data[3]` is the masks holder `(tucker_edge, tt_edge)`, already carrying `C`; `np.shape`
  of a tuple holding it crashes. `UT3Tangent.from_t3tangent`, `UT3Tangent.zeros`, `UniformTuckerTensorTrain.from_t3`
  are staticmethods, so a wrapper has to keep the descriptor kind.
- numpy fancy indexing broadcasts index members of two shapes and reads a bool array as a mask;
  `np.asarray((True, 0, 1))` promotes to integers, so a dtype check on the whole index cannot see a bool among
  integers.
- For apply and entries a block-weight table passed as `full_weight=` is legal and gives bitwise the same metric: a
  wrong conversion is invisible in the numbers.

**jax, tracing and the floor**
- `np.shape(tuple_of_tracers)` fails under `jit`; a list member of an index becomes a list of scalar tracers. A
  refusal that reads a traced value breaks under `jit`, so good reviews rerun every refusal inside `jax.jit`.
- `tests/test_dispatch.py` turns on `jax_enable_x64` at import; under xdist that leaks into other tests on the worker.
- jax 0.4.30's `vmap` rebuilds a pytree with `object()` leaves, which a validating unflatten refuses (hence
  `backend.common._rebuilt`); on that jax, `vmap` over a stacked `TuckerTensorTrain` fails.
- `jnp.einsum`'s default `optimize` is `'auto'` on jax 0.10 and `'optimal'` (exponential in operands) on 0.4.30: a
  many-operand einsum on jax passes `'greedy'`, or the floor leg hangs for hours.
- `subTest` labels have to be builtins (xdist on numpy 1.x cannot send numpy scalars; `tests/conftest.py` enforces
  it). Floor code runs on Python 3.9 and numpy 1.x: no run-time `X | Y` unions, no `match`, nothing new in numpy 2.
- The program-size gate measures at `d = 3` and `5`, not 1 or 2; the traced count has to recurse into sub-jaxprs.

**The test suite**
- `tests/test_packing.py::TestTheModule::test_no_backend_module_but_packing_names_its_checkers` forbids a backend call
  of a function named `check*`; the dense reference `backend/sampling_definitions.py` is pinned independent (no import
  of `packing` or `jets`).
- unittest subtests print `SUBFAILED(...)`, not `FAILED`: a mutant runner reading `^FAILED` reported 20 of 24 false
  survivors. A `skipTest` inside a `subTest` skips the whole node on the floor's pytest.
- Tests labelled by `file:line` move with any edit above the site; some tests draw from the global RNG unseeded (seed
  by node id when comparing runs); a suite run is valid only if no file was edited during it.
- Scripted test conversions miss a subclass built through a variable, positional weights, `dc.replace(...)`,
  `**kwargs`, `getattr` by string: run the changed files first.

**The gate, the docs build and the harness**
- `python -m doctest a b c` stops at the first failing file (the gate runs each page alone; CI's step does not).
- A docstring edit can swallow the blank line before a doctest: doctest passes, Sphinx `-W` is silent, the rendering is
  wrong. Sphinx `-W` does not catch dangling `:py:` roles or `See Also` names (no `nitpicky` in `docs/conf.py`): read
  the built HTML. `docs/release_notes.md` includes `../CHANGELOG.md`, so an archive copy for a docs build needs it.
- Stale bytecode: a same-size edit restored within a second makes later runs lie; mutate only in a copy, with
  `python -B`.
- Foreground commands are moved to the background after about 3 minutes (Claude Code; 10 in the cloud workspace):
  wait with `run_gate.sh wait LOGDIR 170`. A `nohup` run with the turn ended leaves nobody to notice it finished (the
  arc sat idle 35 minutes): use the harness's background mode, which notifies.
- Waiting with `pgrep -f` / `pkill -f` on a pattern in the shell's own command line matches itself (a wait loop ran
  two hours; `pkill` kills the shell). `setsid` forks, so `$!` is not the pytest PID.
- A `sed` that silently does not match makes a mutant measurement worthless. Times in records come from `date` or
  commit times, not memory (three were corrected).

---

## 8. Practical facts

### 8.1 The machine

The maintainer's laptop: 8 cores, 13 GB of memory, a 64 GB root disk with about 19 GB free (measured 2026-11-30; 8 GB
on 11-25; 18 GB of review copies once filled it, 2026-11-15). Memory is the limit. The suite peaks near 10 GB at
`-n 2`; jax workers reach 3 to 4 GB each (`-n 8` swapped). At `-n 3` the lowest free memory fell to 1.56 GB at P9a, so
the gate has run at `-n 2` since P9b, through the K arc and the last day. A suite beside a Sphinx build once left 0 GB
available (2026-11-13). So: one heavy run at a time.

Other sessions of the maintainer's work share this checkout and write untracked files (noted 2026-12-04): one writes
"How do I" pages (`docs/howdoi/`, `examples/howdoi/`, `dev/howdoi/`), one plans the matcher arc (`dev/validator/`).

### 8.2 The environments

- **Current**: the conda env `t3toolbox`, Python 3.11, numpy 2.4.6, jax 0.10.2, scipy 1.17.1, optax 0.2.8, pytest
  9.1.1, pytest-xdist 3.8.0 (pytest-subtests absent; pytest 9 reports subtests itself). The twin of CI's current leg.
  Run as `PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python ...`; the gate calls
  `python3`, so put the env first on `PATH`.
- **Floor**: the conda env `tttt`, Python 3.9, numpy 1.22.4, jax 0.4.30; no xdist, no pytest-subtests, no optax.
  CI's floor is numpy 1.26.4, so `tttt` cannot reproduce xdist serialization failures and shows numpy-1.22 artefacts
  CI does not. A CI-like floor env is kept as a recipe, not an env: `python3.9 -m venv`, then
  `pip install --only-binary=:all: numpy==1.26.4 jax==0.4.30 jaxlib==0.4.30 scipy==1.13.1 ml-dtypes==0.5.4
  opt-einsum==3.4.0 pytest==8.4.2 pytest-subtests==0.15.0 pytest-xdist==3.8.0 execnet==2.1.2` (565 MB, a minute).
  A newer Python (3.13, numpy 2.5, jax 0.12) runs ahead of anything CI sees.

### 8.3 CI

- The workflows (`.github/workflows/`) run on pushes and pull requests to `main` only. The draft pull request #26
  (`graded-messages` into `main`, opened 2026-11-19) makes them run on every push to `graded-messages`; it is not to be
  merged before Parts 1 and 2 are both done, and there is no release until then.
- `tests.yaml`, two legs: Python 3.9 / `numpy<2` / `jax==0.4.30` and Python 3.11 / `numpy>=2` / current `jax`; each
  runs the suite (`pytest tests/ -q -n auto`), the module doctests, the quickstart doctest, and every doc page except
  `doctest_style.md` in one `python -m doctest` command. An `examples` job (Python 3.11) runs every example.
  `build-sphinx-docs.yaml` runs `sphinx -W --keep-going`; `release.yaml` builds and publishes to PyPI.
- A run takes 20 to 35 minutes. Both legs are read after every push (`gh run list --branch graded-messages`; `gh` is
  authenticated); other pushes are held while CI runs (a records push cancelled a run in K3).

### 8.4 The gate script and the helper tools

They are in `dev/refactor/tools/` (moved from the old notes folder `dev/graded_messages/implementation/`).

- **`run_gate.sh`**: the gate, run before every commit of a slice. Steps, strictly one after another: `suite` (`pytest
  tests/ -q -rfEs -p no:cacheprovider`, `-n N` when N > 1), `doctest-modules`, `doctest-quickstart`, `doctest-pages`
  (each page on its own since 2026-12-01), `examples`, `sphinx` (`-W --keep-going`, built under the log dir). `slow`
  only when named: `T3TOOLBOX_SLOW_TESTS=1` on `tests/test_oracle_sweep.py`, `tests/backend/test_uniform_curvature.py`
  and (since K5) `tests/test_sampling_uniform.py`, serial. Modes: `--detach`, `wait LOGDIR [SECONDS]`, `stop LOGDIR`,
  `quick TARGET...`. A lock (`/tmp/t3toolbox_gate.lock`) allows one run at a time; each step's wall time, peak memory
  and lowest free memory are recorded; it needs Linux `/proc` and `setsid`. It finds the repository three folders
  above itself (`dev/refactor/tools/` is also three deep, so it works there unchanged) and `timed.py`, `versions.py`
  beside itself; for docs steps on an archive copy, copy the three scripts into the copy at the same place. The suite
  step uses `-q`; a tally needs a `-v` log, so in the K arc one `-v` run served both (decision 16).
- **`timed.py`**: runs a command, sampling its process tree's RSS and the machine's MemAvailable twice a second; writes
  a stats line and a `.trace` file; `--limit` ends a run at a time limit. Used by `run_gate.sh`.
- **`versions.py`**: one line of package versions for the gate's log.
- **`tally.py`** (from `k1/`; earlier copies in `m0/`, `k0/`): compares two `pytest -v` logs node by node (outcome and
  subtest counts), printing every node that differs or is in one log only. Its `--part` option maps K1's test renames;
  otherwise not needed. Every last-day piece reported its tally against the previous run.
- **`inventory.py`** with **`inventory_names.json`**: a static scan (never imports the library) of `t3toolbox/`,
  `tests/`, `docs/`, `examples/`, `CLAUDE.md` and `README.md` for the names Part 1 changes or removes, frozen at P0
  (166 sampling names, 51 frontend methods, 6 model factories, 7 others), classifying each hit by context and kind.
  Same three-up repository computation. Built for the old P20's "no reference to a deleted name" search; K0 used its own
  scan instead. It may serve P19's sweep of prose; whether it will is not decided.

Many K-arc tools and baselines (batteries, witness plugins, scan scripts, `remake.sh` chains) stay in the per-slice
folders, which go to the archive; several records named scratchpad paths, which the notes say "may be cleared".

### 8.5 The release gates (as run for 2026.5.0)

From the old `dev/HANDOFF.md`, carried over in full:

1. **Full suite**: `PYTHONPATH=$PWD <env-python> -m pytest tests/ -q -n 3` (tests are per-test seeded and
   order-independent).
2. **Slow tier**, required, serial: `T3TOOLBOX_SLOW_TESTS=1 PYTHONPATH=$PWD <env-python> -m pytest
   tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py -q -p no:cacheprovider`.
3. **Floor suite**, single process, on the floor env.
4. **Doctests and docs on both envs**: `pytest --doctest-modules t3toolbox`; `python -m doctest
   docs/getting_started.rst`; every `docs/*.md` and `docs/contributor/*.md` page except `doctest_style.md`;
   `docs/chunking.md` by hand on the floor env (CI's floor leg skips the page doctests when its test step fails);
   `python -m sphinx -W --keep-going -b html docs <out>` (about 18 minutes; zero warnings; check the rendered version).
5. **Examples**: all of `examples/*.py` (they need optax and scipy); 14 at 2026.5.0.
6. **Wheel smoke** (`dev/archive/release_plan_2026-07-13.md`, REL-2): build, `twine check`, the wheel's file list (the
   package modules and nothing else; 55 at 2026.5.0, different after the refactor), a fresh numpy-only Python 3.11 venv
   (the version, a fit, the jax-absent warning, the release's new paths). `__version__` reads installed metadata first,
   so an old editable install reports a stale version: read it from the fresh venv.
7. **A release**: bump the four version sites (`pyproject.toml`, `CITATION.cff`, the `__init__` fallback, the
   CHANGELOG heading), stamp the CHANGELOG, re-cut `release_notes_<version>.md` (untracked, repository root; the command
   is in `dev/archive/release_2026.5.0_prep_2026-11-15.md` §3), smoke, gates, commit, CI green, tag (Nick), approve
   the `pypi` environment, clean-venv check against PyPI, GitHub Release (Nick).

Two inconsistencies are open (section 9): the release command's slow tier has two files, the gate's three; and which
local env is the floor gate is unclear.

### 8.6 Standing machine and repository practice

Carried from the old handoff and the briefs, with their reasons. The old handoff words the memory rule as one that
"binds the session and every agent"; who first set it is not recorded beyond the incidents.

- **Memory**: at most `-n 3`, and `-n 2` if anything else runs (`-n 2` since P9b). If the lowest free memory of
  a run falls below 1.5 GB, the gate goes to `-n 1` (the slice log, line 986). Heavy jobs one after another: the
  suite, the docs build, the floor suite, the examples, any battery; implementer and reviewer take turns at testing;
  nothing left running at the end of a turn. Reason: the incidents of section 8.1.
- **Disk**: clear the session scratch after each slice; review agents delete their copies. A copy for mutation testing
  needs only `t3toolbox/` and `tests/` (about 35 MB; the repository is 377 MB, mostly `docs/`). Delete a gate's
  `sphinx_html` and `sphinx_doctrees` once read; gzip kept `-v` logs.
- **Commits**: stage files by name, not `-a` or a whole folder (a directory-wide `git add` once swept an agent's draft
  into a commit, and other sessions' untracked files are in the tree). Not staged: `release_notes_*.md`, `*.npz`,
  `dev/check_t3svd_retraction_second_order.py`, a leftover `dev/graded_messages_handoff/`. Each message ends with the
  `Co-Authored-By:` line of the model that did the work and the session's `Claude-Session:` line. Commits are authored
  by NickAlger (his rule of 2026-11-16, when the branch's history was rewritten to fix it). Agents do not commit, push,
  switch branches or rewrite history; the orchestrator commits.
- **Other sessions' files** (`docs/howdoi/`, `examples/howdoi/`, `dev/howdoi/`, `dev/validator/`) are left alone; a
  `diff` showing them is not a finding. The docs steps of a gate run on a copy made from the commit (`git archive
  <commit> t3toolbox tests examples docs pyproject.toml README.md CHANGELOG.md | tar -x -C DIR`), since their draft
  pages can be broken (the maintainer's relay, 2026-12-04).
- **CI discipline**: both legs read after every push; structural tests drive their events deterministically (a stub, a
  script, or parameters away from a rounding tie: the trust-region default radius ties CG's first step bitwise, which
  tests avoid with `_untied_radius` in `tests/backend/test_optimizers.py`).
- **Docs and tests** (`CLAUDE.md`): zero Sphinx warnings; doctest output run and pasted, not written by hand; a blank
  line before a markdown doctest's closing fence; no doctest pinning a stop reason or step count at the resolution
  floor (BLAS-dependent). Tolerance tests for numerical things, exact tests for structural ones; a test is not weakened
  to pass.
- **T3Polynomial** (`/home/nick/repos/T3Polynomial`) is the consumer: read, not changed, its code not run before P18.
  Reports to the maintainer carry no agent ids.

### 8.7 Where the old records are

The process handoff is `dev/archive/consolidation_2026-12-05/PROCESS_HANDOFF.md`; the old handoff
`dev/archive/handoff_2026-12-05_pre-consolidation.md`. In `dev/archive/graded_messages_2026-12-05/implementation/`: the
briefs (`BRIEF.md`, `K_BRIEF.md`), `ORCHESTRATION.md`, `K_ORCHESTRATOR_HANDOFF.md`, the logs (`LOG.md`,
`M_ARC_DECISIONS.md`, `K_ARC_DECISIONS.md`) and the carry-over files. The zeroing-guidelines validation, reusable for a
second run: `dev/archive/consolidation_2026-12-05/zeroing_validation/`. The surveys this draws on most:
`dev/archive/consolidation_2026-12-05/survey/22_K_carryover_notes.md` and `23_process_and_last_day.md`.

---

## 9. Open questions about process

Stated as questions, each with what is known. None is answered here. The first eight are `PROCESS_HANDOFF.md` §8.

1. **What decides how much process a change gets** (its size? whether it touches numerical kernels? whether it changes
   public behaviour?), who decides, and when is that revisited? *Known*: the full apparatus clearly earned its cost
   once, on K5's masking change; K6 needed it least and used most of it; the light process handled pieces of 3 to 170
   lines. The `CLAUDE.md` rule of 2026-11-24 (library additions go through proposal, critic, implementation, review,
   gates) is under reconsideration.
2. **How does a constraint carry its purpose and limit to an agent that was not there, and how is one retired?**
   *Known*: few rules in section 5 had a stated limit and none was retired; the decision log rarely records why or
   where a decision stops (195). The zeroing guidelines page was written as principles and worked cases, and the
   maintainer ruled firmly that it is not to grow with new cases (218).
3. **How should his answers be recorded so a tentative one stays revisable and a firm one firm, without tagging every
   sentence?** *Known*: on the last day he stated firmness himself; earlier, leans were recorded and extended as rulings
   (section 4.1, item 5).
4. **What is the smallest orientation that still prevents the failures he listed?** *Known*: the reading reduced them
   "noticeably" and cost about half an agent's context; the last day's small pieces ran without it. Untested idea: one
   page of named failure modes with short good examples (section 7.3 is raw material).
5. **Who owns proportion in an implementer and reviewer pair?** Can a reviewer be asked "what should come out" as
   seriously as "what is missing"? *Known*: when asked, it worked: K7's second design review called the lean design
   "the right size for its goal" and cut the one piece larger than the goal.
6. **How should questions and reports be written so he can decide from them alone?** *Known*: he had to look up terms
   and find discussions, and believes he decided some things suboptimally as a result.
7. **How is drift cleaned up?** A periodic simplification pass, and what would it look for (hand-written validation,
   repeated docstring text, stale documents)? *Known*: a simplification pass and the matcher arc are planned
   (`08_ROADMAP.md`); the doubled `allclose` shows how drift hides.
8. **What happens to the working files and the decision log?** *Known*: this consolidation archives the files. The K
   log's entries 42 to 222 were never reviewed by him one by one; `09_DECISIONS.md` carries those to revisit.

Further questions the notes raise:

9. **Keep agents or start fresh?** He asked to keep the pair "so they have more context" (11-19); agents lasted about
   one phase, and the K arc used fresh agents per part. The P slices valued a reviewer that had not watched the work.
10. **What evidence settles "nothing changed"?** His rulings give bitwise identity low weight ("equal within
    rounding"; "an admirable goal but not strictly necessary"); M0 to K7 still used bitwise batteries as main evidence.
11. **Who decides deliberate changes of released behaviour?** Several were ruled by the orchestrator as minor (the
    `aligned_padded_frame` member always returning four elements; `index_to_one_hot` raising; the regularizer's
    minibatch scaling). The K pause list names silent wrong answers in released behaviour, not deliberate changes.
12. **Which environment is the floor gate, and when is it run?** The briefs: the floor is CI's job, `tttt` only
    reproduces a CI failure; the agents ran `tttt` in every review; the release gates name `tttt` (numpy 1.22) while
    `CLAUDE.md` asks for "the numpy-1.26 floor" and CI uses 1.26.4.
13. **What is "the slow tier"?** The release command runs two files; `run_gate.sh slow` three (since K5). The last
    day's runs used one or the other. (P19 corrects `CLAUDE.md`'s command: `07_REMAINING_PART1.md` item 93.)
14. **Should CI's page-doctest step run each page alone, as the gate does** (decision 57 left CI's single command,
    which stops at the first failing page)? Should Sphinx run with `nitpicky`, so dangling roles fail? Never scheduled.
    (The CI half is also `09_DECISIONS.md` A20.)
15. **Where does live state live?** `CLAUDE.md` and `dev/README.md` describe one living `dev/HANDOFF.md`; in the K arc
    the live state was in the orchestrator's handoff, the process handoff and the slice log, and the old handoff's head
    went ten days stale. (The last session's small cleanup questions, such as the guidelines page's tensor-addition
    case and deleting the ten side branches on the remote, are in `09_DECISIONS.md`.)
