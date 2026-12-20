# Lines for the refactor's own handoff (`dev/HANDOFF.md`)

_Note of 2026-12-06: overtaken. The branch `howdoi-docs` was merged into `graded-messages` on 2026-12-05, and
the pointers below are now carried by `dev/HANDOFF.md` and `dev/refactor/08_ROADMAP.md` (sections 1 and 3) and
`dev/refactor/07_REMAINING_PART1.md` (P17). Kept as the record of what the documentation session asked for._

The documentation session cannot edit `dev/HANDOFF.md`. These are the pointers it would add.

- **After Part 1, before the matcher/validator arc** (Nick's ruling, 2026-12-04): fix the silent
  wrong answers and the high-priority items in `dev/howdoi/LIBRARY_FINDINGS.md`, on the branch
  `howdoi-docs`. Its paragraph "The promoted set" lists them. The two worst are in the released
  2026.5.0: `UT3Tangent.to_ut3().norm()` returns zero, and the backend `ut3_norm` / `ut3_inner`
  are wrong on the unsquashed output of `ut3_add`.
- **When planning Part 2:** read `dev/howdoi/IDEA_traced_masks_for_part2.md` (no recompile when
  the ranks of a uniform object change; where to start; when to grow the padded size).
- **At the P17 slice (examples and pages):** twenty "How do I ...?" pages exist on `howdoi-docs`
  (`docs/howdoi/`). They avoid the sampling and fitting layers on purpose. `dev/howdoi/README.md`
  lists what is owed at each milestone, including the pages that wait for the new sampling API
  and a contractions page already drafted in `dev/howdoi/drafts/contractions/`.
- **Working-tree builds:** `docs/howdoi/`, `docs/contributor/howdoi_pages.md`, `examples/howdoi/`
  and `dev/howdoi/` are untracked files of the documentation session in this checkout. A `-W`
  Sphinx build of the working tree includes them; build from a copy of the commit to exclude them.
