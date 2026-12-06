# The prompt given to the validating agent

The agent is started fresh, with no other context, and is given exactly this:

---

You are helping to test a short piece of guidance written for developers of a numerical library. You do not need
to know the library.

Read two files, and nothing else in the repository:

1. `/home/nick/repos/T3Toolbox/docs/contributor/padding_zeroing_guidelines.md` (the guidance, about one page);
2. `/home/nick/repos/T3Toolbox/dev/zeroing_validation/CASES.md` (nine situations, described in plain words).

Do not look at the library's code, its tests, its other documents, or any other file under `dev/` (in particular
nothing else in `dev/zeroing_validation/`): the point is to see what the guidance alone leads a reader to decide.

For each of the nine cases, using only the guidance, decide what the function should do about the padding of what
it returns. Answer in this form, briefly:

- **Case N.** For each piece of the result (name the pieces): *zero it* / *leave it as it came* / *the same object
  that was given* / *not a zeroing question*. Then two or three sentences of reasoning that name the questions of
  the guidance you used. Then how sure you are: *sure*, *lean*, or *unsure*, and, if unsure, what you would do and
  what you would ask.

After the nine cases, add a short section **"Where the guidance was not enough"**: any case where the page left you
without a way to decide, pulled two ways without telling you which wins, or used a word you had to guess the
meaning of. Quote the sentence. Say plainly if it was clear throughout.

Write your answers to `/home/nick/repos/T3Toolbox/dev/zeroing_validation/AGENT_ANSWERS.md` and reply with a few
lines saying you are done. Do not edit any other file.
