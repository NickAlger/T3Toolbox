# Archived 2026-12-20: the sampling refactor's notes ("graded messages")

This folder is history: the ten documents of the refactor of the sampling layer (`01_OVERVIEW` to `10_PROCESS`), its
story (`story/`), its tools (`tools/`), its README, and the table of old names to new after the redesign of frames and
tangents (`names_after_the_redesign.md`). Moved here from `dev/refactor/` and `dev/` when `dev/` was reorganised into
units of work. Nothing here is kept up to date. **Read first:** `README.md`, then `01_OVERVIEW.md`.

Built: Part 1 (one engine computes every sampling quantity from a declared graph of rules; jets; the data metric;
packing; `from_t3`; the seed route; P17, P18). Not built: P19 (the documentation) and Part 2 (performance).

**Where the live parts went** (copied, verbatim, into each unit's `carried_over.md`):

| Was | Now |
|---|---|
| `07` §6 (the P19 checklist), §3-§4 leftovers; `09` A4, A6, A7; `P19_owed_by_the_redesign.md` (moved) | `dev/units/release_docs/` |
| `07` §7 (loose ends); `09` A20 | `dev/units/ci_tooling/` |
| `08` §1 (bug fixes); `09` A13; `08` §5 (the backlog, whole, for re-triage) | `dev/units/bugs/` |
| `08` §4 (Part 2, whole); `09` A15; `07` §8 | `dev/units/performance_options/` (shared with contractions, benchmark, engine_boundaries) |
| `08` §3 (how-do-I pages) | `dev/units/howdoi/` |
| `08` §7; `10` §8; `09` A5, A21 | `dev/units/release/` |
| `03` §8 (soft spots of the engine); `IDEA_open_leg_leaves_for_part2.md` (moved) | `dev/units/engine_boundaries/` |
| `04` §6 (soft spots of the data space) | `dev/units/packed_layout/` |
| `09` A9, A22 | `dev/units/annotations/` |
| `09` A10 | `dev/units/api_surface/` |
| `09` A16, A17 | `dev/units/optimizers/` |
| `09` A19 | `dev/archive/weights_2026-12-22/` |
| `09` A24 | `dev/archive/numerical_checks_2026-12-22/` |

**Part B of `09_DECISIONS.md`** (decisions recorded firmer than given, calls by an orchestrator or an agent, readings
never confirmed) stays here as a caution list: none of it is a decision of the maintainer's. Questions A1-A3, A8, A11,
A12, A14, A18, A23 were answered, withdrawn or overtaken; A7 is answered by his framing of 2026-12-19.

**Paths.** Read `dev/archive/refactor_notes_2026-12-20/` for `dev/refactor/`; `dev/validator/` is now
`dev/archive/matcher_arc_2026-12-20/`, `dev/howdoi/` is `dev/archive/howdoi_pages_2026-12-05/`, `dev/simplification/` is
`dev/archive/simplification_surveys_2026-12-08/`, `dev/graded_boundary_messages/` is `dev/units/engine_boundaries/`.
Machine facts here are outdated (the gate is `tools/run_gate.sh`; tests run at `-n 4`).
