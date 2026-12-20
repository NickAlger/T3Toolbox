# The maintainer's answers to the reorganisation briefing (2026-12-20)

To the nine "Decisions for you" of `REORGANIZATION_2026-12-20.html`, in his words:

1. "These units and their ordering is mostly right. For the performance chain, I have larger intentions than what is listed; we can address
   that when we get there. For example, contraction orderings are in-scope for control by the user and will be tunable. Another big part of
   this unit of work will be a measurement tool which automatically tunes the options based on measurements. But other than that the units
   look mostly OK."
2. "Yes." (the graded boundary messages split three ways)
3. "Yes." (Part 2 split)
4. "Yes." (statements in the docs that are false today are fixed now, as their own unit)
5. "Yes." (`dev/OPEN_QUESTION_extension_surface.md` may be archived: its question is answered)
6. "Yes. The tentative guidance is subject to change as we work through the units." (the rule of check-in 2, "never refused on a default",
   is withdrawn; `dev/GUIDANCE_tentative_what_a_signature_says.md` stands in its place, tentatively)
7. "Yes." (the sentence of `CLAUDE.md` on files not yet converted is deleted: done with this commit)
8. "Yes, but these are subject to re-consideration in graded boundary messages units." (the simplification candidates T2 and T6 are closed
   as settled)
9. "Agree with recommendation: A git-ignored folder outside dev/, created when needed" (where `tools/signature_comments.py` writes its
   reports once `dev/validator/` is archived)

Carried into the unit pages: under the performance units, that contraction orderings are to be controllable and tunable by the user, and
that a measurement tool which tunes the options automatically from measurements is a large part of that work; under the units of the graded
boundary messages, that T2 and T6 may be reconsidered there.
