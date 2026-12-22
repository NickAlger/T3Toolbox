# T3Toolbox: where the work stands

_Rewritten 2026-12-20, when `dev/` was reorganised into units of work. The handoff as it stood before is
`dev/archive/handoff_2026-12-20_pre-reorganisation.md`. How the units were derived (the briefing, every item with its
source, the maintainer's answers): `dev/archive/reorganisation_2026-12-20/`._

## The state of the library

- **Released:** 2026.5.0 (tag `v2026.5.0`, 2026-11-15; on PyPI). Nothing since. `main` changes only by pull request.
- **Branches:** the sampling refactor and the arcs around it are on `graded-messages`; the matcher arc is on
  `matcher-arc` (off `graded-messages` at `74f6bc35`). The draft pull request #26 (`graded-messages` into `main`) exists
  so CI runs on every push; it is not merged.
- **Last finished: U3, U4 and U20**, the small lists (2026-12-21, on `matcher-arc`; `dev/archive/docs_bugs_ci_2026-12-21/`, its
  `ARCHIVED.md` and report first).
- **Before that: U1, the fitting mini-arc** (2026-12-20 to 21, on `matcher-arc`; `dev/archive/fitting_layers_2026-12-21/`,
  its `ARCHIVED.md` first). Fitting is below, the optimizers above; `newton_cg(MANIFOLD, batch, x0)`; three batch classes
  that check themselves; the T3Polynomial dry port runs.
- **And before:** the matcher arc and the reorganisation of `dev/` (2026-12-20).
- **In progress: U2**, the annotations and the type language. **Read `dev/units/annotations/START_HERE.md`**: the goal and its reasons, what is
  built (frames and properties in the signatures of `manifold.py`), and the approved plan to build next, a notation of their own for uniform
  objects.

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
| **Now** | U2 The annotations and the type language | in progress; the uniform notation is planned and approved | nothing | with him, then build | `units/annotations/START_HERE.md` |
| Within U2 | U24 Preconditions, limitations and guarantees in the signatures | stage 1 built; the rest after the uniform notation | the uniform notation | build in stages | `units/annotations/` |
| Now, beside | U5 The contraction interpreters: speed and layout | needs its plan agreed | nothing | plan, then build | `units/contractions/` |
| Now, beside | U6 A benchmark against 2026.5.0 at scale | ready | nothing | a list (investigation) | `units/benchmark/` |
| When he chooses | U12 The optimizers after the mini-arc | not planned; one item agreed | nothing | plan, then build | `units/optimizers/` |
| After U2 | U8 Boundary conventions across the library | not planned | U2 | with him, then a list | `units/boundary_conventions/` |
| After U8 | U9 The engine at its boundaries (graded boundary messages, open legs) | designed in part (`SEGMENTS_AND_ENVIRONMENTS.md`) | U8, U6, U2 | with him, then build in slices | `units/engine_boundaries/` |
| After U9 | U11 Per-site data: the packed layout | not planned | U9 | with him, then build | `units/packed_layout/` |
| When he chooses | U7 What padding may hold | not planned | nothing | a decision, then a list | `units/padding/` |
| After U7 | U10 Performance options (plan, chunking, sharding, traced masks, tuning) | not planned; his scope is larger than listed | U6, U7; U9 for sites | with him, then build | `units/performance_options/` |
| After U2, interleaved | U13 Gauges, closeness and tolerances | not planned | better after U2 | plan, then build | `units/numerical_checks/` |
| After U2, interleaved | U14 Rank 0, `d = 1` and non-minimal points | not planned | nothing | a ruling, then a list | `units/degenerate_chains/` |
| After U2, interleaved | U15 Shared factors: what "tied" promises | not planned | nothing | plan, then build | `units/shared_factors/` |
| After U2, interleaved | U16 Weights and regularizers: the experimental folder | not planned | nothing | a decision, then a list | `units/weights/` |
| After U2, beside | U17 Rewrites toward the mathematics | not planned | nothing | sketches shown, then a list | `units/readability/` |
| After U2, beside | U18 Gaps between the layers, and conveniences | not planned | nothing | a triage, then a list | `units/layer_gaps/` |
| Late | U19 The API surface and names | not started | U2, most building | with him | `units/api_surface/` |
| Late, by page | U21 How-do-I pages | the sampling pages can be written now | the unit each page names | writer and critic, then him | `units/howdoi/` |
| Late | U22 Release documentation (P19) | not started | every interface-changing unit | with him | `units/release_docs/` |
| Last | U23 Release mechanics | — | everything | his decisions | `units/release/` |

Beside the units: `dev/paper/` (the math notes' deferred glossary rows and the reference paper) and `dev/parked/`
(ideas waiting on a use case).

## Guidance on trial

`dev/GUIDANCE_tentative_what_a_signature_says.md`: how to decide what a signature states, written from seven cases
talked through with the maintainer on 2026-12-20. Tentative: "Let's make this guidance tentative and see how it goes
over the next couple arcs. If things go well we can adopt it and move it into docs/contributor/. If issues arise we can
edit it", and "subject to change as we work through the units". It replaces the matcher arc's earlier rule for inputs
outside the stated type. U2 is its first trial.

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
| `docs_bugs_ci_2026-12-21/` | U3, U4 and U20: the bug list, the docs corrections, CI and tests |
| `fitting_layers_2026-12-21/` | U1, the fitting mini-arc, with the T3Polynomial dry port |
| `matcher_arc_2026-12-20/` | the matcher arc (was `dev/validator/`), with its last briefs and the answered `OPEN_QUESTION_extension_surface.md` |
| `refactor_notes_2026-12-20/` | the sampling refactor's ten documents, story and tools (was `dev/refactor/`); `names_after_the_redesign.md` |
| `simplification_surveys_2026-12-08/` | the simplification arc's surveys and candidates (was `dev/simplification/`) |
| `howdoi_pages_2026-12-05/` | the how-do-I pages' working notes and `LIBRARY_FINDINGS.md` (was `dev/howdoi/`) |
| `simplification_redesign_2026-12-14/` | the redesign of frames, tangents and geometries |
| `reorganisation_2026-12-20/` | how this layout was derived |
