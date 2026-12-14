# API documentation guidelines (draft 4)

## Principles, in priority order

- **A. Be helpful to the user of the library.** This outranks everything below. The reader
  arrives with five questions: is this the function I want, how do I call it, what do I get
  back, what can go wrong, and where do I go next.
- **B. Get to the point.** Brevity and clarity. The first sentence says what the function
  computes or what the object is, and stands alone: it is all a tooltip or a summary table
  shows. After it, a line stays only if the reader would miss it: something the name and the
  signature do not already say. A function that needs one line gets one line.
- **C. Within reason.** Follow the spirit, not the letter. Everything below is a list of what
  can help, not a form to fill in.

The rest are what a docstring can contain, most valuable first. Each is included when it
tells this function's reader something, and left out when it does not.

- **D. Define it.** The formula or the defining property. The types are half of the
  definition, and they live in the signature: the annotations and the trailing comments
  (`docs/contributor/signature_style.md`), which the reference pages print verbatim. The
  docstring refers to arguments by name and does not restate their shapes. A type with no
  signature line (the keys of a returned dict, the fields of a returned object, a module's
  variables) is written in the docstring, in the same grammar.
- **E. Show it.** An example written with `>>>`, so that the doctest run collects it, not
  marked to skip, with the output it printed (`docs/contributor/doctest_style.md`). The best
  example checks the defining identity, since it then shows the call and confirms the
  definition at once. Keep the setup short: a wall of code is as hard to read as a wall of text.
- **F. Say what must be true.** What the inputs must satisfy for the result to be right, what
  raises, what the result means when a property does not hold, and the cost where it is not
  obvious. This is the one thing a reader cannot find out by trying.
- **G. Key properties.** The identities it satisfies and what it is invariant under. Name the
  neighbour it is most easily confused with, and the difference in a phrase.
- **H. Say where to go next.** A few links, each with its reason: the adjoint, inverse or twin
  of this function, and the page that defines a word of the library's.

## Order, when several parts are present

Summary sentence; definition; example; what must be true; properties and neighbours; links.
This is an order, not a template. A part with nothing to say is absent: no empty heading, no
"None", no sentence restating the signature to fill the space.

## Docstrings that are data

Some docstrings are tables of the library's own facts, such as the sampling engine's
variables and their types. Completeness is their purpose, so brevity does not apply to the
table. Such a table has one source: the code reads it, or a test compares it with the code.
A table that nothing checks is a second copy.

## Who you are writing for

The person calling the function or using the object. Assume expertise in the subject and
ignorance of the codebase: explain the library's words, not the mathematics.

## Who you are not writing for

Everyone else, including a reviewer, the orchestrator and the maintainer.

## What to leave out, and where it goes

| Leave out | It belongs in |
|---|---|
| Why it is done this way | a design note. Keep a reason only when a user would call the function wrongly without it. |
| How it came to be, and the words that carry it ("now", "no longer", "new", "previously") | the changelog and the commit message |
| Notes for someone changing the function | comments in its body |
| Walls of text or of code | nowhere: shorten, or link to a page that has room |
