# Process handoff: how the Part 1 work has been run, what went wrong, what is open

Written 2026-12-05 by the orchestrator of the packing sub-arc (Claude), for the maintainer (Nick) to give to a new
session. The new session's job, in his words: "develop new process there, then test it out on the remaining Part 1
slices." This page is background for that conversation. **Everything in it is an observation or an account, not a
rule.** He warned that a process fix "can become just another constraint that becomes dogma"; read it in that spirit.

It is meant to be read on its own. Where a file is named, it is a pointer for someone who wants the detail, not
required reading.

## 1. The situation in plain words

T3Toolbox is a NumPy/JAX library for Tucker tensor trains. It has a *ragged* layer (tuples of arrays of different
shapes) and a *uniform* layer (the same objects padded into single arrays, with boolean masks marking the real
entries, so that jax can vectorize). A large refactor of the sampling code ("graded messages", Part 1) has been
under way on the branch `graded-messages` since November. Inside it, a sub-arc of eight slices called K0 to K7 ("the
packing sub-arc") settled how packed (uniform) and ragged data cross between the two layers. It ran from about
2026-11-25 to 2026-12-05 and is finished. What is left of Part 1: two small slices (`from_t3`; the "seed route" for
a variable called `c`), then slices P17, P18 and P19 (P19 is documentation).

The work was done by AI agents under an AI orchestrator, on the maintainer's instructions, which were: an
orchestrator oversees an implementer and a reviewer (Opus, high effort), both told to get familiar with the library
first and to use judgement; each slice has a plan phase (implementer plans, reviewer critiques, back and forth until
sign-off, then the orchestrator approves) and an implementation phase (the same loop); the orchestrator decides
along the way, pauses for big decisions, and logs every decision.

## 2. What the maintainer observed (2026-12-05, his words, lightly trimmed)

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

## 3. How the process actually ran, with numbers

These are from the orchestrator's records; treat the agent counts as approximate.

| | K5 | K6 | K7 |
|---|---|---|---|
| Wall time, start to green CI | about 18 hours | about 12 hours | about 12 hours (one redesign) |
| Agents used | about 13 | about 8 | about 8 |
| Parts the build was split into | 3 | 3 | 2 |
| Design review rounds | 2 | 2 | 3 |

- Over K2 to K7 and the small pieces after: the library changed by about +5,200 / −2,200 lines in 28 files; the
  tests by about +8,000 / −1,300 lines in 50 files.
- The working notes: `dev/graded_messages/` holds about 1,600 files; the decision log has 203 numbered entries in
  about 1,900 lines; the slice log about 2,000 lines; the agents' brief about 350 lines; the project guide
  (`CLAUDE.md`) about 570 lines.
- A full test-suite run takes about 35 minutes on the maintainer's laptop (13 GB: one heavy run at a time); CI takes
  20 to 35 minutes. By K5 each *part* of a slice was gated by the suite twice (builder, then reviewer), the slow
  test tier twice, an old-environment run, mutation runs and value-comparison runs. A part that only changed how
  tests call a function cost about four hours of machine time.
- Each slice wrote, before any code, every public docstring in full and a table of every error message with its
  exact words (295 rows in K4, 150 in K5, 151 in K6), and reviewed those.

**What the heavy process became, step by step.** Each addition was a response to a real miss, and none was ever
removed:
- a reviewer writes its own checks before seeing the work (it paid for itself several times);
- lists of call sites must be scans, not memory;
- every error message names its fix, and a test runs the fix to its end;
- a library change is built as scripts on a scratch copy, then applied;
- tests whose call form changes are converted first, on the unchanged library;
- a "witness" records the values every test computes, before and after;
- every test must have a mutant that it kills;
- docstrings and the error table are reviewed before code.

**Agents last about one phase.** A full orientation (the project guide, several design pages, the plan, a battery
of existing functions) used about half of an agent's context. So agents ran out mid-task, successors had to be
briefed from written carry-over files, and the carry-over files became more documents and more rules. The
orchestrator's own conversation was compacted several times; after each one it resumed from its own handoff file.

## 4. The orchestrator's account of why it went wrong

1. **Requirements only accumulated.** See the list above. The cost of a slice grew with every slice.
2. **Rules were handed over without their purpose.** Briefs were long lists of musts, drawn from a decision log that
   records what was decided and rarely why or where it stops. A fresh agent cannot tell which rule matters, so it
   satisfies all of them as hard as it can. Example: "junk in, clean out" (a user's junk in the padding must not
   corrupt results) was written as "every output's padding is zero" and nearly applied to a frame that a function
   merely carries along; the maintainer caught it. His later statement of the rule was two questions, not a rule:
   what does the function's contract promise to hand back as the same thing, and what would break downstream if it
   were not the same (decision log, entries 191 and 198).
3. **Nobody in the loop owned proportion.** A reviewer finds findings; an implementer satisfies them; the pair
   escalates rigor. Only the maintainer asked "is this too much?". Example: K7's goal was to stop new code from
   quietly assuming padding is zero. The first design wrapped the library in every test run. It was justified by a
   proxy ("only 7% of calls see junk") and by a number measured with the existing dedicated tests switched off. The
   orchestrator recommended it. After the maintainer objected, the measurement was redone with those tests on: the
   suite already caught every one of 18 mutants. The lean replacement is one test file.
4. **The orchestrator after a compaction is a rule-follower too.** It resumes from a file of rules and next steps.
5. **Tentative answers were recorded as decisions.** Every "sounds good" became a numbered entry and was quoted to
   agents as binding.
6. **The bloated functions come from specific requirements:** the error table, docstrings in full before code, and
   one argument per line with a shape comment, applied to every function touched. Much of the checking code is
   hand-written structural validation; a planned later arc (a "matcher", notes under `dev/validator/`) is meant to
   replace that kind of code.
7. **Reports to the maintainer used the arc's private vocabulary** and assumed he had read documents he had not.

## 5. What the heavy process did catch (so that it is not simply thrown out)

- Released silent wrong answers closed in K3 to K5 (for example a boolean index read as the integer 1; a ragged
  input wider than its declared width silently truncated).
- In K6: unreleased helper code that divided one mode's data by another mode's scales when a list was short.
- In K7: a guard, released since 2026.2.0, that wrongly refused and wrongly accepted tangents on the uniform layer.
- In reviews: an assertion lost while merging tests; a claim about unreachable code that a trace disproved (the
  orchestrator had ruled on the claim without a trace).
- K5's change of how masking is done touched every numerical value on the uniform layer. That is the one place
  where the full apparatus (value comparison of the whole suite, hostile-input matrix) clearly earned its cost.

## 6. What was tried on the last day, and how it went

After K7 the maintainer ordered small pieces one at a time, each "very simple light edits", and the orchestrator ran
them with: the goal in his words; one implementer (Opus, medium effort), told to look first and report the smallest
change, with a size budget and "if it needs more, stop and tell me"; a plan of one or two pages shown to him only
where he asked; direct edits (no scripts, no parts); one review, or none for a few lines; the test suite once.

| Piece | Library lines | Agents | Time |
|---|---|---|---|
| An optional `mask=` on the corewise functions | about +170 / −90 | implementer + reviewer | about 3 hours |
| Three classes defined `allclose` twice (old one live) | −39, +few | implementer + reviewer | about 40 minutes |
| `local_model(frame=F)` keeps the caller's frame | 3 | implementer; orchestrator read the diff | about 40 minutes |
| Three functions returned padding they should not | about 30 | implementer; orchestrator read the diff | about 1.5 hours |

All four landed with green CI. Things worth noting: the first one still came in at more than twice its own size
estimate (docstrings and reformatted signatures); two of the four turned up a pre-existing bug nobody was looking
for; "look first, then tell me the smallest change" produced three-line and thirty-line answers where the old
process would have produced a design note; most of the elapsed time is the 35-minute suite.

Also new on that day: the maintainer began saying how firmly he holds an answer ("tentatively", "medium
confidence", or with his reasoning as a firm decision), and the log now records that (entries 198, 199).

## 7. Things a new process has to live with

- An agent has a finite context and no memory; what it knows is what it reads at the start. Reading costs context.
- The failures that the required reading prevents are real (the maintainer's list in section 2). So are its costs:
  half an agent's life, and literal imitation of the heaviest examples.
- One laptop: one heavy run at a time; other sessions of the maintainer's work in the same checkout.
- The orchestrator's own context is compacted on long runs.
- The maintainer works on other things in between and returns cold. He needs to be able to answer a question
  without looking anything up.

## 8. Open questions (not answers)

1. What decides how much process a change gets? (Its size? Whether it touches numerical kernels? Whether it changes
   public behaviour?) Who decides, and when is that revisited?
2. How does a constraint carry its purpose and its limit to an agent that was not there when it was made? And how
   does a constraint get retired?
3. How should the maintainer's answers be recorded so that a tentative one stays revisable and a firm one stays
   firm, without him having to tag every sentence?
4. What is the smallest orientation that still prevents the failures he listed? (An untested idea: one page of the
   named failure modes, each with a short good example, instead of a battery of long functions.)
5. Who owns proportion in an implementer and reviewer pair? Can a reviewer be asked for "what should come out" as
   seriously as "what is missing"? (It worked when asked.)
6. How should questions and reports to the maintainer be written so that he can decide from them alone?
7. How is drift cleaned up: a periodic simplification pass, and what would it look for (hand-written validation,
   repeated docstring text, stale documents)?
8. What should happen to the 1,600 working files and the 203-entry decision log?

## 9. What remains of Part 1, to test a new process on

- A small slice on `from_t3`.
- The "seed route" slice for the sampling variable `c` (18 backend wrappers pass a `c` in a slot of the wrong type;
  no released result is wrong; described in `dev/validator/FOR_THE_REFACTOR.md`, item 1, and the decision log,
  entries 144 and 145).
- P17, P18, P19 (P19 is the documentation slice; a list of things for it has accumulated in the slice log under
  each "complete" entry's "Carried" paragraph).

## 10. Where things are, if wanted

- The project guide: `CLAUDE.md` (repository root).
- The sub-arc's plan: `dev/graded_messages/PACKING_PLAN.md`.
- The slice log: `dev/graded_messages/implementation/LOG.md` (entries "K0 complete" to "K7 complete", then the
  small pieces of 2026-12-05).
- The decision log: `dev/graded_messages/implementation/K_ARC_DECISIONS.md` (203 entries; 175 to 181 are the K7
  redesign; 189 to 203 the last day; 195 the process discussion).
- The agents' brief as it stood: `dev/graded_messages/implementation/K_BRIEF.md` and `BRIEF.md`.
- The orchestrator's resume file: `dev/graded_messages/implementation/K_ORCHESTRATOR_HANDOFF.md`.
- A survey of where the padding rule was read too literally: `dev/graded_messages/implementation/JUNK_RULE_SURVEY.md`.
- The four light pieces' notes: `dev/graded_messages/implementation/corewise_mask/`, `allclose_fix/`,
  `carried_frame/`, `padding_gaps/`.
