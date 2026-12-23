# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## The aim of simplification, and the maintainer's rulings (as of 2026-12-14)

_From `dev/simplification/README.md`, lines 30 to 64; now at `dev/archive/simplification_surveys_2026-12-08/README.md`._

**Note, 2026-12-20:** These rulings bear on every unit, not this one only. The rows on T4 and on functions split by kind are carried in the weights and annotations units.

##### The aim, as corrected by the maintainer

The first report minimized the public surface subject to not breaking visible callers. He rejected that: "it seems
that the agents simply reached for API surface as the next quantifiable number". The aim, in his words:

> Something following a clean mathematical spec is the most simple, and deviations from it or exceptions to it
> are the complexity.

- A change is a simplification when it brings the code closer to the mathematical statement. Fewer features, fewer
  options, fewer names or fewer lines are not simplifications in themselves.
- "Nothing calls it" is not a reason to cut or shrink anything: the library is meant to be well-featured and
  general, for users who cannot be seen from the repository.
- Private helpers count as much as the public interface: "I cannot follow the code that agents write under the
  hood ... chopped up into a ton of little helpers with inscrutable names, layered on top of one another."

`survey2/BRIEF_ROUND2.md` states this aim as it was given to the second round of surveyors, with the structure that
is kept and the tests they applied. It is the best short statement of the standard.

##### The maintainer's rulings

| Topic | Ruling | Firmness, as far as stated |
|---|---|---|
| The interpreters (`contract`, `jet_contract`, the engine) | Features of independent value with complete formal languages. `contract`'s exact group-size solver stays | firm ("I object strongly") |
| `continuation_ranks` and rank continuation | Important: what his paper and T3Polynomial do, and what he recommends to users. Almost every fit should use rank continuation | firm |
| Boundary TT ranks | Arbitrary boundary ranks stay: every core a 3-tensor, no first or last special cases. Forcing them to 1 is "a hard no". Since the redesign: a leg is open, closed with ones, or closed with a vector, as an argument (`docs/boundary_legs.md`) | firm |
| Degenerate points | Handling them correctly is an explicit goal: numerical rank below structural rank, non-minimal structural rank, boundary bonds not 1. Manifold rank continuation warm-starts at the degenerate point with no jitter | firm |
| Vectors and covectors | Different types; converting takes an explicit Riesz map. Built for tangents and cotangents in the redesign. For the data space: fitting without weighting is non-functional, so data-space weights are structural, not experimental; only diagonal metrics are in view | firm on the principle |
| Edge weights (`T3Weights`, `T3FrameWeights`, uniform twins) and regularizers | Still research; should not be in the library proper. To move to an experimental folder inside T3Toolbox, backend only | a lean ("my thinking is"); not done (T4) |
| Keyword arguments on high-level functions | A long list is not a cost in itself. The risk is an option whose design is not stable | his view |
| Functions split by kind (`probe_*`, `apply_*`, `entries_*`) | The reason is strict shape typing: different domains and ranges; an output type must not depend on a string. Whether to merge any is undecided | undecided |
| The T4S paper | No longer a source of truth. Its citations are out of the code | firm; done |
| The sampling-variable names and types | The grammar `<letter>[_<basis>][_tilde][_dot]` is intentional; one tested source of truth for the types | firm; done (`docs/sampling_variables.md`) |
| What a function does with an input that does not meet a precondition | A judgement, case by case; no rule is to be written down for it yet. What has been worth weighing is in `CLAUDE.md` and `docs/contributor/numerical_contract_catalog.md` | 2026-12-14 |
| A cost question | Not settled by a small timing on a CPU; numerical stability comes before a saved operation | 2026-12-13, 12-14 |
| The second report | "Broadly it hits the right aims" | |

---

## Candidates without a T number; withdrawn candidates; what the redesign left in the code

_From `dev/simplification/README.md`, lines 97 to 132; now at `dev/archive/simplification_surveys_2026-12-08/README.md`._

###### Three candidates of the first report that were neither carried forward nor withdrawn

They have no T number, so they would be lost with the first report. They wait for a ruling or a deliberate drop.

| First report's id | What | Since |
|---|---|---|
| S11 | Gauge, four cases: `MANIFOLD.inner` demanded gauged operands; `T3Tangent.allclose` compared coordinates; the reference norm depends on an arbitrary seeded frame; ten gauge-moving methods on the tensor class | the first two were changed by the redesign (`inner` gauges; `allclose` compares the vectors); the third is part of T7; the fourth was not discussed |
| S22 | About forty one-line members on frames and tangents that mirror another member | the redesign removed some of the tangent's delegating copies; the list was not re-audited |
| S28 | Two complete T3-SVD algorithms (interlaced; two-phase with sharing) | `survey2/R7` §3.2 covers the grouped variant |

###### Withdrawn, and not to be revived

From the first report: replacing `contract`'s solver; forcing boundary ranks to 1; a plain SVD in the uniform
T3-SVD (it breaks the contract at degenerate points, and T10 runs the other way); one direction and one adjoint per
engine call; fewer options on `newton_cg` and the alignment; dropping `continuation_ranks`; a smaller tensor class,
a smaller uniform frontend, fewer named entries; "public leftovers" and a smaller stacking module argued from usage.
Merging by kind is not withdrawn but re-posed as a question for the matcher arc's shape language.

##### What the redesign left in the code

Noticed during the build and left alone. None is wrong (the wrong ones are in the next section); each is a
candidate of the same kind as those above.

| What | Note |
|---|---|
| The prefixes `fv_`, `ufv_`, `tv_`, `utv_` and the import aliases `bvf`, `ubvf` no longer spell their words ("frame, coordinates") | a rename of about 150 functions; not asked |
| `UT3CorewiseTangent.data` is still a plain-UT3 tuple with shape and masks | the rest of the uniform coordinates are bare pairs |
| The stacking helpers (`ufv_stack`, `ufv_unstack`, `ufv_stack_axes`, …) keep an `n_supercores` argument that is now always 4 | |
| `ufv_augmented_centers` takes two arguments that must be `None` together | it could take the old frame's data and read the masks from it |
| `ut3_corewise_frame` is unused by the library (a backend function for users, with tests); `ut3svd_supercores(squash_tails_first=True)`'s default branch is unused | |
| The exact Hessian's curvature query could be a T3 call on the base point's T3, leaving the manifold graph with frame rows only | left for later by the maintainer's ruling (2026-12-11) |
| With genuine end cores, the `2d` centers follow from the frame and one boundary center | "a possible later saving" |
| The edge-weights classes and the regularizer were adapted in place | moving them is T4 |
| Newton-CG has no general preconditioner argument | the maintainer's lean (2026-12-13): to revisit if a good preconditioner turns up |
| About thirty uses of "raw core variations" (a direction of a core) keep that word | on purpose: another sense than "coordinates" |
| A rule "algebraic code does not import analytic code" pinned in `tests/test_import_graph.py` | it would have come with a split of `backend/algebra/`, which was decided against |

---

## How far to trust the simplification surveys

_From `dev/simplification/README.md`, lines 203 to 224; now at `dev/archive/simplification_surveys_2026-12-08/README.md`._

##### How far to trust the reports

- The second round's verdicts come from tests that count what a person has to do (how many definitions to open,
  whether a helper is a mathematical unit or a fragment). They are the surveyors' reading; the orchestrating
  session read the cases the briefing quotes and not the rest.
- "Checked" on a rewrite sketch means a surveyor ran it against the function of 2026-12-08 on the cases stated. None
  has been through the test suite, and the functions have changed since.
- The static call-graph numbers (`survey2/helpers.csv`, `entry_fragmentation.csv`) undercount: they do not follow
  scan bodies, functions passed as values, or the engine's rules named by string.
- **Disregard in the first round**: every argument from usage counts or from size, and the candidates listed as
  withdrawn. Its factual findings (duplicates, dead code, the test-suite survey in `survey/lane_K_tests.md`, the
  history of rulings in `survey/lane_O_history_decisions.md`) still stand.
- **Disregard in the second round**: `R3`'s remarks that the engine's names "collide" with the paper's. The names
  follow the grammar in `docs/sampling_variables.md`. Sketches in `R5` to `R7` that say "as the paper's" mean "as the
  mathematics".
- **Records only, since the redesign**: `survey/lane_B_frontend_frames_tangents.md` and
  `survey2/R11_frames_tangents_geometry_inventory.md` describe classes that were replaced; the parts of `survey2/R2`,
  `R10` and `survey/lane_C`, `lane_J` about frames, carriers, tails and the geometry classes likewise. The usage
  census (`survey/lane_M`, `usage_census.csv`) and the line counts (`survey/functions.csv`) are out of date, and by
  the aim above were never an argument.
- Paths under `/tmp/claude-1000/...` inside the reports are a session's scratch folder; the same files are in
  `survey/` and `survey2/` here.
