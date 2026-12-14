# `dev/` — internal working notes

Working notes for *developing* T3Toolbox: handoffs, status, and plans. This is **not**
user documentation (that lives in `docs/`), **not** part of the shipped package, and
**not** rendered into the doc site.

- **`HANDOFF.md`** — where we are and what is next, in a screen or two. Read it first.
- **`refactor/`** — the refactor in progress on the branch `graded-messages` (the sampling
  layer and the arcs around it): its purpose, the design as it stands, what was built, what
  is left, the decisions, the process. Start at `refactor/README.md`. These documents are
  edited as the work moves, not appended to.
- **`howdoi/`**, **`validator/`** — the working notes of two side projects of the refactor
  (the "How do I ...?" pages; the plan for a shape matcher). Each has its own `README.md`.
- **`simplification/`** — the simplification arc (opened 2026-12-08): the candidates not yet acted
  on, the maintainer's rulings, and both survey rounds. Its first candidate, the redesign of
  frames, tangents and geometries, is built; its record is in `archive/simplification_redesign_2026-12-14/`.
- **`graded_boundary_messages/`** — a planned arc that grew out of that redesign: the complete form
  of "a chain is a segment in an environment". Nothing of it is built.
- **`names_after_the_redesign.md`** — old names to new, for readers of notes written before the
  redesign.
- **`OPEN_QUESTION_*.md`** — standing questions. They are unresolved, not superseded, and stay
  here until resolved.
- **Other files at the top level** — notes of threads that are live or parked.
- **`archive/`** — dated, superseded notes, preserved for the record and swept here
  periodically. The notes of the refactor up to 2026-12-05 are in
  `archive/graded_messages_2026-12-05/` and `archive/consolidation_2026-12-05/`.

**Routing rule** (where new writing goes): user-facing design rationale → `docs/`;
durable contributor references → `docs/contributor/`; process / status / plans → here;
research experiments + findings → a separate research repo (maintainer-local).

**Keeping it small.** The notes of a slice in progress go in a folder of their own and move
to `archive/` when the slice lands. What a later reader needs from them (an open item, a
decision with its reason) is moved into the living documents first.
