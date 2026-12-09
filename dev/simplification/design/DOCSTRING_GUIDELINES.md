# API documentation: what we are aiming for (draft 7)

_A trial, scoped to the arc that rebuilds frame, base point, tangent, cotangent and geometry
(`PLAN.html`). Docstrings written or rewritten in that arc aim for this page. Depending on how it
goes, the maintainer will adjust it or move it to the contributor docs. How it was arrived at, and
two runs of it on three functions: `../docstring_trial/`. Draft 7 is draft 6 with the idea "A picture of the
network" and its line under Mechanics added._

A docstring is read by someone about to call the function, or trying to understand a call
they are looking at. They know the subject and do not know the codebase. They want to know:
is this the one I want, how do I call it, what comes back, what can go wrong, where next.

## Aims, most important first

A good docstring is:

- **A. Helpful to that reader.** This outranks everything below.
- **B. To the point.** Brief and clear.
- **C. Written with judgement.** The spirit of this page matters more than its letter.
- **D. True.** What it says has been run, or read in the code.

And, as far as each serves this function's reader, it:

- **E. Defines** what the function computes.
- **F. Shows** it being used.
- **G. Says what must hold** for the result to be right.
- **H. Gives the key properties.**
- **I. Points to where to go next.**

Not every docstring needs all of these. A function that needs one line gets one line.

## Ideas to draw on

**Getting to the point.** The first sentence is all a tooltip or a summary table shows, so
it helps when it says what the function computes and stands alone. After that, a useful test
for any line is whether the reader would miss it.

**Brevity is saying fewer things.** Asked for many things and for brevity at once, the easy
way out is to keep everything and compress it, and the result is hard to read however short
it is. Choosing what to leave out works better. A longer docstring with a good reason is
fine. One fact to a sentence and some white space go a long way; several conditions of the
same kind read better as a list.

**The types are in the signature.** The annotations and trailing comments carry them
(`docs/contributor/signature_style.md`), so the docstring can refer to arguments by name
without restating shapes. Two cases need words. An argument whose meaning the signature does
not give deserves a sentence on what the function does with it. And a type with no signature
line, such as the keys of a returned dict, has no other home. If the signature comment turns
out to be missing or unclear, this is a good moment to work out what it should say and fix it.

**An example the reader can paste and run** is worth the lines its imports and setup cost,
most of all to someone new to the codebase. The most useful example checks the defining
identity: it shows the call and confirms the definition at once.

**A picture of the network.** To a reader who knows tensors, an annotated diagram of a tensor
network says in a second what a paragraph struggles to: what the object is, its topology, the
names of the cores and of the edge sizes, and the index conventions (where counting starts,
which way it runs, what happens at the two ends). The diagram at the top of the
`TuckerTensorTrain` class is the model. It is worth considering for the larger classes, for
the most important functions, and for anything whose topology or indexing is awkward to put
in words. A diagram helps a human reader far more than it helps an agent, so a writer who is
an agent tends to undervalue it.

**What must hold** is the one thing a reader cannot find out by trying: what the inputs must
satisfy, what raises, what the result means otherwise, and the cost when it is not obvious.

**Neighbours.** Naming the function this one is most easily confused with, and the
difference in a phrase, saves the reader a wrong turn.

**Links.** When the text suggests another function, a link to it lets the reader act on the
suggestion. The adjoint, inverse or twin, and the page that defines one of the library's
words, are the other links readers follow.

**Something you could not determine** is worth finding out. Failing that, raise it with the
maintainer; a guess in a docstring looks the same as a fact.

## Mechanics

- **Links need a role.** Backticks alone do not link: double backticks give code font, single
  backticks give italics. `:py:func:`, `:py:meth:`, `:py:class:` link to code, with a leading
  `~` to show only the last name; `:doc:` links to a docs page. To show a call and link it,
  write both.
- **Examples are doctests.** Written with `>>>`, they are collected and run automatically,
  and the output shown is what was printed (`docs/contributor/doctest_style.md`).
- **A diagram goes in a literal block**: a line ending in `::`, then the indented diagram, so
  that it renders in a fixed-width font. It is worth a look by eye after any edit, since
  scripted edits and re-indentation have broken diagrams before.
- **Format, for this arc:** plain paragraphs and short lists, without numpydoc section
  headings. This is a trial.
- **A docstring that is a table of the library's facts** (the sampling engine's variables)
  is complete by purpose, and stays true because the code reads it or a test compares them.

## What belongs elsewhere

| Content | Its home |
|---|---|
| Why it is done this way | a design note, unless a user would call the function wrongly without the reason |
| How it came to be ("now", "no longer", "previously") | the changelog and the commit message |
| Notes for someone changing the function | comments in its body |
| Anything written for a reviewer, the orchestrator or the maintainer | the conversation or the report |
