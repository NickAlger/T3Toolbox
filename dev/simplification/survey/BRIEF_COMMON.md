# Survey brief (common to every lane)

You are one of about fifteen surveyors of the T3Toolbox library (`/home/nick/repos/T3Toolbox`, branch
`graded-messages`). The maintainer, Nick, a mathematician, is starting a **simplification arc**. I am the
orchestrator: I cannot read the whole library, so you read one area in depth and report what you find. I
will assemble the reports into a briefing for Nick, and he and I will then talk through the candidates one
at a time. So what you produce is **evidence and candidates for a discussion, not decisions**, and nobody
edits the repository in this phase.

The project guide is `CLAUDE.md` at the repo root (its Architecture section is the map; read it if it is not
already in your context).

## What Nick wants (his words, lightly trimmed)

> Since 2026.5.0 (and even before), the code has grown in complexity and abstraction often unnecessarily, and
> often towards software design patterns that don't match the underlying math. This makes it harder for me to
> understand it and make good decisions.
>
> We want to reduce:
>
> 1. **Unnecessary complexity and abstraction.** Does a function need to call a subfunction which calls a
>    subfunction, or can it be done directly? Sometimes abstraction is great: it simplifies and unifies code,
>    and makes it easier to understand and modify later. Other times it is just additional friction. We need
>    to use judgement to decide which is which.
> 2. **Designs forced by overly strict adherence to rules that don't matter, or don't matter very much.**
>    - (2i) We do not care at all about **bitwise equality** for numerical operations; we only care about
>      numerical tolerances and stability and performance of the mathematical algorithm. Any complexity added
>      solely to ensure bitwise equality is unnecessary and should be removed.
>    - (2ii) Quantities in the **padding "junk" slots** of the uniform layer are explicitly don't-care. The
>      user can put anything in these slots, and our functions make no guarantees about what is in these
>      slots of the returned results. If callers supply infs or nans, undefined behaviour is fine. We tried
>      junk-in-clean-out, masking only by selection, and other things; each time it became a nightmare of
>      exceptions and special cases and we stopped partway. So now some functions are junk-in clean-out, some
>      are not, some mask by selection and some by multiplication. What I want is **not** more attempts to
>      unify the operations and make rules, but to simplify the code under the principle that junk is
>      don't-care and the caller is responsible for providing finite inputs.
>    - (2iii) This is a major breaking refactor; **consistency with prior code or prior versions is not
>      required**. Designs which added complexity to match previous behaviour should be reconsidered.
>      Simplification of long-standing designs is also on the table.
>    - (2iv) Many operations only matter **relative to a choice of gauge**. What matters is the mathematical
>      object a data structure represents; the particular data in the structure is often don't-care. But
>      sometimes the data matters too; this is case by case.
> 3. **The API surface.** Which public functions are really needed, and which can be removed while still
>    letting the user do important or useful tasks? Can groups of them be unified into a coherent framework?
>    One "tell" is a trivial function (often a one-liner) bloated by 40 lines of docstring and 10 lines of
>    input validation. Often (not always: complicated logic or gotchas are different) it would be easier for
>    the user to write the one-liner themselves than to find the function and learn how to use it.
> 4. **Nomenclature.** It has bloated out of control, as seen by the length of the glossary. Can we reduce the
>    number of jargon terms a user or developer needs to learn?
>
> All of these are judgement calls which must be weighed case by case. Principles for the weighing:
>
> - I. **The iron imperative: help the user and the developer.** If a change makes it easier for a human to
>   get up to speed and do what they need to do, that is a point in its favour.
> - II. **Follow the math.** I understand the code by pattern-matching it to the mathematical structures in my
>   mind. Code that closely follows the math is easy for me; code that hides the math behind software design
>   patterns I must first learn is hard. The more the structure of the code matches the structure of the
>   math, the better.
> - III. **Performance and stability are important.** Do not simplify something if it would substantially
>   hurt performance or numerical stability. Within reason: small performance losses for large gains in
>   simplicity, or losses where performance does not matter, are open for consideration.
>
> Signposts (barometers, never targets): lines of code (library and tests) going down without losing
> functionality or coverage; fewer abstraction levels in the average call stack; fewer glossary terms.
>
> - Take my "decisions" recorded in the `dev/` folder with a large grain of salt. Many were bad calls made
>   from misunderstanding the question, or tentative calls recorded as firm, or narrow calls recorded as broad.
> - This pass is about **code**. Bloated docstrings are a later unit of work; documentation bloat or
>   inconsistency can be read as an *indicator* of a problem in the code beside it.
> - A "matcher / validator" arc is already planned to address bloat caused by shape validation.

## How to read these aims

- The library has three deliberate **interpreters** (`contract`, `jet_contract`, the sampling engine). They
  replaced families of hand-written near-identical code and are the kind of abstraction that pays. If one
  of them is in your area, do not propose removing it for being an abstraction; do report, honestly, where
  its internals or the layers wrapped around it have grown past what the idea needs.
- Shape-validation volume is known and has its own arc: note how much there is in your area in one line and
  move on, unless validation is doing something beyond shapes.
- Nick does not want new rules. A finding of the form "make every function do X uniformly" is the wrong
  shape. A finding of the form "this code exists only to guarantee Y, which is don't-care; without it the
  function is these six lines" is the right shape.
- An agent handed a hypothesis tends to confirm it. You are not being asked to find that everything is
  overcomplicated. Where an abstraction earns its keep, say so and say why; that is as useful to the
  discussion as a removal candidate, and I will use it to calibrate.

## Evidence standard

- Every finding cites `file:line` and rests on **code you read**, not on names, docstrings or comments
  (those can be stale: a few known cases are listed in `dev/HANDOFF.md` under "Noticed and left alone").
- "Only used by X" or "unused" is a claim you check with a search over `t3toolbox/`, `tests/`, `examples/`,
  `docs/`, and you report the counts.
- Mark each finding's confidence (high / medium / low) and say what you did not check.
- Do not run the test suite or any test file (the machine is small and other agents share it). A snippet of
  a few seconds to confirm a fact is fine:
  `PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python -c "..."`.
- **Do not modify anything under `/home/nick/repos/T3Toolbox`.** No git operations that change state. Write
  only inside `/tmp/claude-1000/s/525195514197/scratchpad/survey/`.

## A measurement you can use

`/tmp/claude-1000/s/525195514197/scratchpad/survey/functions.csv` has one row per function and method of the
library: `module, name, line, total, sig, doc, code, valid, stmts, public, nested, decos`, where `doc` is
docstring lines, `sig` signature lines, `code` the non-blank non-comment lines of the body after the
docstring, and `valid` the body lines that look like validation (`raise`, `require_`, `isinstance(` ...).
`module_summary.txt` beside it totals these by module. Library-wide: 53k lines, of which 19k are docstrings,
9k signatures and 13k code; 876 of 1,791 functions have three or fewer lines of code.

## What to write

Write your full report to the file named in your lane brief, in markdown, in this order. Plain words: a
reader who knows the mathematics but has not seen the code should follow it.

1. **Map** (about a page). What each module in your area holds, said in terms of the mathematics, and how
   they call each other.
2. **Call stacks.** For three to five representative operations, the chain of calls from the public entry
   point down to numpy / `contract`, each step with `file:line` and what that layer adds. Mark the layers
   that only forward.
3. **Findings.** A summary table first (id, category, one line, rough size, confidence), then one entry per
   finding:
   - *Category*: 1 abstraction/indirection · 2i bitwise · 2ii padding junk · 2iii kept for compatibility or
     history · 2iv gauge/representation · 3 API surface · 4 nomenclature · other.
   - *Where*: `file:line` (all sites, or a count and representative sites for a family).
   - *What is there*: what the code does, with a short excerpt.
   - *Why it may be more than is needed*.
   - *Options*: one or more ways to simplify, each with a sketch of what the code would look like after.
   - *What would be lost, and the risk*: functionality, performance, numerical stability; who calls it
     (counts in library / tests / examples and docs).
   - *Size*: roughly how many lines of code go, and how much test code is tied to it.
   - *The question for Nick*, if the call depends on a judgement only he can make; put it at the level of
     the principle that would settle this case and its siblings, with this case as the example.
   Group siblings: thirty one-line forwarders of one kind are one finding with a list, not thirty findings.
   Aim for the ten to twenty-five most consequential findings over an exhaustive list of small ones.
4. **What is right and should stay.** The abstractions and designs in your area that pay for themselves.
5. **Themes.** Patterns that recur across your area, stated as principles: Nick prefers a principle that
   settles many cases to many case-by-case calls.
6. **Not determined.** What you could not settle and what it would take.

Your final message back to me is a summary of at most 500 words: the three to six most important findings,
the themes, and anything that surprised you. The detail lives in the file.
