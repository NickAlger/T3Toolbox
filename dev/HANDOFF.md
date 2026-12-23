# T3Toolbox: where the work stands

_Rewritten 2026-12-20, when `dev/` was reorganised into units of work. The handoff as it stood before is
`dev/archive/handoff_2026-12-20_pre-reorganisation.md`. How the units were derived (the briefing, every item with its
source, the maintainer's answers): `dev/archive/reorganisation_2026-12-20/`._

## The state of the library

- **Released:** 2026.5.0 (tag `v2026.5.0`, 2026-11-15; on PyPI). Nothing since. `main` changes only by pull request.
- **Branches:** work goes on `graded-messages`. `matcher-arc` was merged into it on 2026-12-23, a fast-forward; everything below is there. The draft pull request
  #26 (`graded-messages` into `main`) exists so CI runs on every push; it is not merged.
- **Last finished: U14 and U7** (2026-12-23; `dev/archive/degenerate_points_2026-12-23/`, `dev/archive/padding_2026-12-23/`), the same day as U8 and U9, the boundary legs and the messages at the ends of a chain (2026-12-22 and 23; `dev/archive/boundary_conventions_2026-12-23/` and
  `dev/archive/engine_boundaries_2026-12-23/`, `ARCHIVED.md` first).
- **Before that:** U18, the mechanical part of U17, U13 and U16 (2026-12-22, archived); U2, the annotations and the type language
  (`dev/archive/annotations_2026-12-22/`); U3, U4 and U20, the small lists (`dev/archive/docs_bugs_ci_2026-12-21/`); U1, the fitting mini-arc
  (`dev/archive/fitting_layers_2026-12-21/`); the matcher arc and the reorganisation of `dev/` (2026-12-20).
- **Next: the maintainer's to choose.** Ready to start: the performance group U5, U6 and U10, U17's rewrites, U12.

## The units of work

Each unit has a page, `dev/units/<folder>/README.md`: its purpose, the kind of session it needs, what it depends on,
its items (each with where it came from and how it was checked against the code on 2026-12-20), records not to plan
from, what to read first, and its questions for the maintainer. Many also have `carried_over.md`, the live parts of
older notes copied verbatim. The order is the maintainer's (2026-12-20: "These units and their ordering is mostly
right"), given by the dependencies; units with him run one at a time, the independent lists run beside them.

Kinds of session: **with him** (interactive throughout); **plan, then build** (a planning session with him, then
independent work); **a ruling / a decision, then a list**; **a list** (independent work through small items).

| When | Unit | State | Waits on | Session | Page |
|---|---|---|---|---|---|
| Done | U18 Gaps between the layers, and conveniences | built 2026-12-22, archived | — | — | `archive/layer_gaps_2026-12-22/` |
| When he chooses | U17 Rewrites toward the mathematics | mechanical part done 2026-12-22; the rewrites wait on sketches | nothing | sketches shown, then a list | `units/readability/` |
| Done | U13 Gauges, closeness and tolerances | done 2026-12-22, archived | — | — | `archive/numerical_checks_2026-12-22/` |
| Done | U16 Weights and regularizers: the experimental folder | moved 2026-12-22, archived | — | — | `archive/weights_2026-12-22/` |
| Done | U8 Boundary conventions across the library | built, archived 2026-12-23 | — | — | `archive/boundary_conventions_2026-12-23/` |
| Done | U14 Rank 0, `d = 1`, non-minimal points, uneven stacks | built, archived 2026-12-23 | — | — | `archive/degenerate_points_2026-12-23/` |
| Performance, with U6 and U10 | U5 The contraction interpreters: speed and layout | needs its plan agreed | nothing | plan, then build | `units/contractions/` |
| Performance | U6 A benchmark against 2026.5.0 at scale | ready | nothing | a list (investigation) | `units/benchmark/` |
| Performance | U10 Performance options (plan, chunking, sharding, traced masks, tuning, open legs) | not planned; his scope is larger than listed | U6 | with him, then build | `units/performance_options/` |
| When he chooses | U12 The optimizers after the mini-arc | not planned; one item agreed | nothing | plan, then build | `units/optimizers/` |
| Done | U9 The engine at its boundaries (messages; `inner` with a matrix) | built, archived 2026-12-23; open legs went to U10 | — | — | `archive/engine_boundaries_2026-12-23/` |
| After U10's open legs | U11 Per-site data: the packed layout | not planned | U10, item 11 | with him, then build | `units/packed_layout/` |
| Done | U7 What padding may hold | ruled (nothing is promised), archived 2026-12-23 | — | — | `archive/padding_2026-12-23/` |
| After the straightforward units | U15 Shared factors: what "tied" promises | arithmetic and counts fixed 2026-12-23; the rest waits, starting from sharing as a property of the object | nothing | plan, then build | `units/shared_factors/` |
| Late | U19 The API surface and names | not started | U2, most building | with him | `units/api_surface/` |
| Late, by page | U21 How-do-I pages | the sampling pages can be written now | the unit each page names | writer and critic, then him | `units/howdoi/` |
| Late | U22 Release documentation (P19) | not started | every interface-changing unit | with him | `units/release_docs/` |
| Last | U23 Release mechanics | — | everything | one more check, then his go-ahead | `units/release/` |

**The order, as the maintainer set it on 2026-12-22.** The smaller, mostly mechanical units first: U18, the mechanical part of U17, U13, U16 (done). U14 was to go with
U8 (what is left of it stayed open, 2026-12-23), "because whether d=1 (or even d=0) make sense is connected to how the T3s are seen in their environments". U5, U6 and U10 are one chunk of work on
performance: "the decisions made in U5 will inform what we can do in U10, and things we may want to do in U10 might require U5 work".

Beside the units: `dev/paper/` (the math notes' deferred glossary rows and the reference paper) and `dev/parked/`
(ideas waiting on a use case).

## Standing facts

- The check after a change is `tools/run_gate.sh affected` (add `docs-check` when docs or docstrings changed); four
  workers (`-n 4`) on the maintainer's laptop; one heavy run at a time. The full suite takes about a quarter of an hour.
- Read `docs/contributor/boundary_internals.md` before touching boundary legs, a frame's end cores or where the engine's
  sweeps start. Forcing boundary size 1, or closing a leg inside a function to make a caller work, has been refused by
  the maintainer many times.
- One commit on `graded-messages` does not import (`61687421`; the next completes it): a bisect should skip it.
- `tools/signature_comments.py` writes its reports (`report`, `check-report`) to the git-ignored `tool_reports/` at the
  repository root.
- A record of decisions recorded firmer than given, or made by an agent, is Part B of
  `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`: a caution list, not decisions.

## Where finished work is

`dev/archive/`: a dated folder per closed body of work, each with an `ARCHIVED.md` (or `README.md`) saying what it holds
and where its live parts went. The latest:

| Folder | What |
|---|---|
| `degenerate_points_2026-12-23/`, `padding_2026-12-23/` | U14, U7 |
| `engine_boundaries_2026-12-23/` | U9: the messages at the ends of a chain |
| `boundary_conventions_2026-12-23/` | U8: the boundary legs across the library |
| `layer_gaps_2026-12-22/`, `numerical_checks_2026-12-22/`, `weights_2026-12-22/` | U18, U13, U16 |
| `annotations_2026-12-22/` | U2: the annotations and the type language |
| `docs_bugs_ci_2026-12-21/` | U3, U4 and U20: the bug list, the docs corrections, CI and tests |
| `fitting_layers_2026-12-21/` | U1, the fitting mini-arc, with the T3Polynomial dry port |
| `matcher_arc_2026-12-20/` | the matcher arc (was `dev/validator/`), with its last briefs and the answered `OPEN_QUESTION_extension_surface.md` |
| `refactor_notes_2026-12-20/` | the sampling refactor's ten documents, story and tools (was `dev/refactor/`); `names_after_the_redesign.md` |
| `simplification_surveys_2026-12-08/` | the simplification arc's surveys and candidates (was `dev/simplification/`) |
| `howdoi_pages_2026-12-05/` | the how-do-I pages' working notes and `LIBRARY_FINDINGS.md` (was `dev/howdoi/`) |
| `simplification_redesign_2026-12-14/` | the redesign of frames, tangents and geometries |
| `reorganisation_2026-12-20/` | how this layout was derived |
