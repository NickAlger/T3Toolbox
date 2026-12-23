# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## The contractions how-do-I draft: what it is and what is owed

_From `dev/howdoi/drafts/README.md`, lines 5 to 16; now at `dev/archive/howdoi_pages_2026-12-05/drafts/README.md`._

- `contractions/`: "How do I compute grouped and jetted contractions?", written 2026-12-04 by the
  second validation run of the contributor page (a fresh agent with only
  `docs/contributor/howdoi_pages.md` as instruction), against the refactor head. It passed the
  drift guard and a `-W` Sphinx build there. It cannot pass on `main`: `jet_contract`,
  `GroupLengths` use and `affine_jet` are refactor-branch API, and it leans on
  `x.apply(..., order=)`, which the refactor is still changing. To adopt it: copy
  `contractions.md` to `docs/howdoi/`, the three `contractions_*.py` to `examples/howdoi/`, add
  the entry to `docs/howdoi/index.md`, and run the guard.

  **To do when we come back to it (Nick, 2026-12-04):** add one or two examples with unusual
  group lengths, a group of more than one axis and an empty group, to show that the engine
  handles them with the same string. The page is otherwise good.
