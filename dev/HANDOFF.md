# T3Toolbox: where the work stands

_Rewritten 2026-12-20, when `dev/` was reorganised into units of work. The handoff as it stood before is
`dev/archive/handoff_2026-12-20_pre-reorganisation.md`. How the units were derived (the briefing, every item with its
source, the maintainer's answers): `dev/archive/reorganisation_2026-12-20/`._

## The state of the library

- **Released:** 2026.5.0 (tag `v2026.5.0`, 2026-11-15; on PyPI). Nothing since. `main` changes only by pull request.
- **Branches:** work goes on `graded-messages`; `matcher-arc` was merged into it on 2026-12-23 and deleted. The draft pull request #26 (`graded-messages` into `main`) exists so CI runs on
  every push; it is not merged. The full suite passed on CI, both environments, at `aaa98cf6d` (2026-12-23); after it only notes.
- **Finished on 2026-12-22 and 23:** the boundary legs (U8), the messages at the ends of a chain (U9), degenerate points on the uniform layer (U14), the ruling that nothing is promised about
  padding (U7), and before them U2, U13, U16, U18 and the mechanical part of U17. What changed for a user: `CHANGELOG.md`, "Unreleased".
- **U15 (shared factors) is on hold by the maintainer's word**, "after we work on other more straightforward units". His remark on where its trouble comes from is on its page; it is not a decision.
- **The performance work (U5, U6, U10): its mechanisms are built (2026-12-24).** The plan, agreed with the maintainer after a design session and a battery of measurements on four GPUs, is
  **`dev/units/performance_options/PLAN.md`**: read it first; it has the table of slices and where each stands. Built and pushed: chunks (`chunk_ndim`, `Plan`, `batch.chunked`), the order of
  contractions (`first`, `first_pairs`; default: smallest intermediate), `over_orders`, `sites_at_once`, `hold`, `plan_within`, sharding (`mesh`), the float32 warning and the GPU page.
  The report of that work, with the choices the maintainer might have made differently: `dev/units/performance_options/REPORT_2026-12-24.html`.
  **The arc was closed on 2026-12-25** (PLAN.md, section "State on 2026-12-25"; the closing page for the maintainer:
  `dev/units/performance_options/REPORT_2026-12-25.html`). Built after the first report: the measured plan (`measured_plan`), compiled
  programs for every jax call of the engine and every part of an optimizer's step under `use_jit` (the setting `compiled`), the default
  trust radius at 1.1 times the Cauchy length, a how-do-I page (`docs/howdoi/plans.md`). Weights that depend on the sample were removed
  by the maintainer's decision. Measured on four GPUs twice (`gpu_validation_2026-12-24/`, `gpu_closing_2026-12-25/`): a rank ladder
  compiles 56 to 70 programs where it compiled 500 to 1,300. Faults found on the way and fixed: the retraction's loss of accuracy with
  the tensor's norm, a ragged fit with six modes, norms taken by squaring at extreme sizes, a finished model's arrays not freed under
  `use_jit`. What was left for later is listed in that section of PLAN.md.
  Later arc by his word: the padded rank ladder with masks as data, which he is planning (`dev/unbundled_masks_recon/`).
- Ready to start beside it: U12, U17's rewrites (he sees two or three sketches first).

## The units of work

Each unit has a page, `dev/units/<folder>/README.md`: its purpose, the kind of session it needs, what it depends on,
its items (each with where it came from and how it was checked against the code on 2026-12-20), records not to plan
from, what to read first, and its questions for the maintainer. Many also have `carried_over.md`, the live parts of
older notes copied verbatim. The order is the maintainer's (2026-12-20: "These units and their ordering is mostly
right"), given by the dependencies; units with him run one at a time, the independent lists run beside them.

Kinds of session: **with him** (interactive throughout); **plan, then build** (a planning session with him, then
independent work); **a ruling / a decision, then a list**; **a list** (independent work through small items).

**Open, 11:**

| When | Unit | State | Waits on | Session | Page |
|---|---|---|---|---|---|
| When he chooses | U12 The optimizers after the mini-arc | not planned; one item agreed | nothing | plan, then build | `units/optimizers/` |
| When he chooses | U17 Rewrites toward the mathematics | mechanical part done 2026-12-22; the rewrites wait on sketches | nothing | sketches shown, then a list | `units/readability/` |
| Performance, with U6 and U10 | U5 The contraction interpreters: speed and layout | items 1 and 3 done 2026-12-24 (the order is the library's rule and can be given; the expected failure is gone); the layout items 2 and 4 to 8 are open | nothing | plan, then build | `units/contractions/` |
| Performance | U6 A benchmark against 2026.5.0 at scale | replaced 2026-12-24 by a harness and a battery on four GPUs (`units/performance_options/design_session_2026-12/`) | nothing | done | `units/benchmark/` |
| Performance | U10 Performance options (plan, chunking, sharding, tuning) | closed 2026-12-25 (`units/performance_options/PLAN.md`, `REPORT_2026-12-25.html`): the settings, `plan_within`, `measured_plan`, compiled programs; measured on GPUs twice. Traced masks and the padded rank ladder are a later arc | nothing | done | `units/performance_options/` |
| After the straightforward units | U15 Shared factors: what "tied" promises | arithmetic and counts fixed 2026-12-23; the rest waits | nothing | plan, then build | `units/shared_factors/` |
| After U10's open legs | U11 Per-site data: the packed layout | not planned | U10, item 11 | with him, then build | `units/packed_layout/` |
| Late | U19 The API surface and names | not started | U2, most building | with him | `units/api_surface/` |
| Late, by page | U21 How-do-I pages | the sampling pages can be written now | the unit each page names | writer and critic, then him | `units/howdoi/` |
| Late | U22 Release documentation (P19) | not started | every interface-changing unit | with him | `units/release_docs/` |
| Last | U23 Release mechanics | — | everything | one more check, then his go-ahead | `units/release/` |

**Done and archived, 12** (each folder's `ARCHIVED.md` says how every item ended and where the rest went):

| Unit | What | `dev/archive/` |
|---|---|---|
| U1 | Fitting layers | `fitting_layers_2026-12-21/` |
| U2 | Annotations and the type language | `annotations_2026-12-22/` |
| U3, U4, U20 | Docs corrections, bug list, CI and tests | `docs_bugs_ci_2026-12-21/` |
| U7 | What padding may hold | `padding_2026-12-23/` |
| U8 | Boundary conventions across the library | `boundary_conventions_2026-12-23/` |
| U9 | The engine at its boundaries: messages | `engine_boundaries_2026-12-23/` |
| U13 | Gauges, closeness and tolerances | `numerical_checks_2026-12-22/` |
| U14 | Rank 0, `d = 1`, non-minimal points, uneven stacks | `degenerate_points_2026-12-23/` |
| U16 | Weights and regularizers: the experimental folder | `weights_2026-12-22/` |
| U18 | Gaps between the layers | `layer_gaps_2026-12-22/` |

**U5, U6 and U10 are one chunk of work on performance** (the maintainer, 2026-12-22): "the decisions made in U5 will inform what we can do in U10, and things we may want to do in U10 might require U5 work".

**Before building from a unit's page, talk its items through with him.** The lists were checked on 2026-12-20, and in the units done since, many items turned out to be out of date or already settled.

Beside the units: `dev/paper/` (the math notes' deferred glossary rows and the reference paper) and `dev/parked/`
(ideas waiting on a use case).

## Standing facts

- The check after a change is `tools/run_gate.sh affected` (add `docs-check` when docs or docstrings changed); four
  workers (`-n 4`) on the maintainer's laptop; one heavy run at a time. The full suite takes about half an hour
  there; before a push, run at least the test files of every module touched.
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
and where its live parts went. Besides the units above:

| Folder | What |
|---|---|
| `matcher_arc_2026-12-20/` | the matcher arc (was `dev/validator/`), with its last briefs and the answered `OPEN_QUESTION_extension_surface.md` |
| `refactor_notes_2026-12-20/` | the sampling refactor's ten documents, story and tools (was `dev/refactor/`); `names_after_the_redesign.md` |
| `simplification_surveys_2026-12-08/` | the simplification arc's surveys and candidates (was `dev/simplification/`) |
| `howdoi_pages_2026-12-05/` | the how-do-I pages' working notes and `LIBRARY_FINDINGS.md` (was `dev/howdoi/`) |
| `simplification_redesign_2026-12-14/` | the redesign of frames, tangents and geometries |
| `reorganisation_2026-12-20/` | how this layout was derived |
