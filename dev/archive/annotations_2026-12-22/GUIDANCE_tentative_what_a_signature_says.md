# Deciding what a signature says

_Trial over, 2026-12-22: adopted, condensed, as "Deciding what it says" in `docs/contributor/signature_style.md`. This page is the record._

_Tentative guidance (the maintainer, 2026-12-20): "Let's make this guidance tentative and see how it goes over the next couple arcs.
If things go well we can adopt it and move it into docs/contributor/. If issues arise we can edit it." Written after walking through
seven concrete cases with him (the matcher arc's decision record, sections dated 2026-12-20, in
`dev/archive/matcher_arc_2026-12-20/workshop_2026-12-14/OUTCOMES.md`). He may edit it at any time._

## How to read this page

This page describes what we are aiming for and why. It is not a list of constraints to satisfy. The cases in it are
illustrations of the reasoning, not precedents to match.

If following a line here would make the code larger or stranger, or would keep something that nobody can explain, the
line is being read past its purpose. That is the moment to stop and ask, not to build.

## What we are aiming for

A signature is the definition of its function: what each argument is, mathematically, and what comes back. Everything
built later stands on it. So the signature follows the mathematics, and where the code does something else, that
difference is a decision to be made, not a fact to be recorded.

## Questions worth asking

Roughly in this order. Often the first one that applies settles the matter.

**Should this argument exist?** A puzzling input is sometimes a sign that the function takes something it does not
need. The alignment of an augmented frame once took both an old point and the same point padded to the target ranks; the
question of what to do when the two disagreed went away when the second argument did.

**What is the object?** State that. If an argument's type seems to depend on another argument, it is worth checking
whether the cases are one mathematical object written in several ways, or really different things. A corewise point
`(B, G)` turned out to be the frame `(B, G, G, G)`; the input jets of a probe and the index of an entry are different
things that happened to share a slot.

**In what form is it given?** The form is part of the type, because the code works with the argument as it was
given. An array is given as an array: a list in its place carries no array library, means something else under `jit`,
and has to be converted at every door, and the door that is missed lets a wrong value travel. A padded layout is
likewise part of the type.

Some forms can stand for each other, because users have them in hand and nothing is lost: a Python number for an array
with no axes; a list or a tuple for a collection of `d` things, or for a record such as `(tucker_cores, tt_cores)`.
Integer parameters (ranks, a shape) can be any plain sequence of integers, since the function works from the parsed
value and not from the argument. These are judgements, made by weighing the friction for a user against what the code
then has to carry. A function that users call directly may reasonably accept more than one used mostly inside the
library.

**Is something accepted on purpose?** Then the type says so, with its meaning. Data that may have an axis of size 1
on the stack of models is written `~C`, and means "the same data for every model". An acceptance that nobody can
explain is more likely an accident of the code than a feature.

**Does the function need more of its argument than its type?** Boundary legs of size one, an orthonormal frame: these
are preconditions of the function that needs them, stated and checked there. They are not properties of the object,
and not requirements of neighbouring functions. Whether the function does the work itself or raises is weighed case
by case (`CLAUDE.md`, "Objects, tiers and preconditions").

## Things that have gone wrong, and what they suggest

- **An old acceptance kept because a test or an old call exercised it.** What a test asserts is evidence of intent. A
  call it happens to make along the way is not.
- **Something removed because no caller was found.** The library is a general-purpose toolset, and the consumers
  visible from here are not all of them. That nothing uses a capability says nothing about whether it belongs. Things
  leave for other reasons: they are wrong, they duplicate another route to the same capability, or they were never a
  capability. Removing a real capability is the maintainer's decision.
- **A limitation spread outward.** A function that needed boundary legs of size one was fixed by requiring them of
  its callers, then of theirs, until the capability was half gone. A requirement stays with the function that has it.
- **Code built to satisfy a constraint whose purpose was forgotten.** Results held to identical bits where a tolerance
  was meant; guards for values in padding that nothing reads; tests pinned to the wording of an error message, so that
  improving the message breaks them. It helps to ask what the constraint was for.
- **A checker function that repeats a function's own checks.** These predate the parser. Where the function now
  refuses the same misfit by name, the checker is a second statement of the same thing.

## When in doubt

Bring it to the maintainer, as a question about the principle with the case as its example. Resolving a doubt by
keeping the behaviour and listing it, or by adding code so that both readings work, leaves something later work has to
respect without knowing why.
