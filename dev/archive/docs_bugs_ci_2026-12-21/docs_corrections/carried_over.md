# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/units/engine_boundaries/...`). The unit's `README.md` says what each
section bears on.

---

## Stopgap passages on the how-do-I pages, to undo when findings A and B are fixed

_From `dev/howdoi/LIBRARY_FINDINGS.md`, lines 26 to 39; now at `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`._

**Note, 2026-12-20:** Findings A and B are fixed; whether these passages are still on the pages is one of this unit's checks (the guard re-run).


**To undo on the pages when A and B are fixed** (the drift guard will fail at each, which is the
reminder):

- `docs/howdoi/arithmetic.md`, section "Uniform supercores": remove the "Squash a sum before
  taking its norm or an inner product" passage and its code block, and the ", then squash" in the
  Sum row of the top table. Nick, 2026-12-04: the passage is a stopgap and should be unnecessary
  after the fix.
- `docs/howdoi/checking.md`: the passages that show `to_ut3().norm()` returning zero and
  `ut3_norm` wrong on unsquashed input, and their squash-first advice.

When one of these is fixed, the page that documents it will fail the drift guard, which is the
prompt to update the page. Those are marked **(on a page)**.

---

## The wiring owed "now" (as written 2026-12-05)

_From `dev/howdoi/README.md`, lines 35 to 45; now at `dev/archive/howdoi_pages_2026-12-05/README.md`._

##### What is owed, by milestone

**Owed now (the pages are on `graded-messages`; these steps edit files outside `docs/howdoi/`):**

- Run the guard in CI (at least one leg needs jax, scipy and optax installed, or the programs that
  use them are never run).
- Link the landing page from `docs/index.rst` and the contributor page from
  `docs/contributor_guide.rst`, and remove their `orphan` marks. Consider a "How do I ...?" list
  in the README.

**After Part 1 of the graded-messages refactor (before the matcher/validator arc):**
