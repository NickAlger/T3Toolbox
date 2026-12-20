# The simplification arc: the candidates not yet acted on

_Rewritten 2026-12-14, when the arc's first and largest candidate, the redesign of frames, tangents and geometries,
was built and closed out. This file is the place to pick the arc up from: the aim, the maintainer's rulings, each
remaining candidate with its state now, the questions that wait for him, and where the evidence is. The redesign's
own record is archived at `dev/archive/simplification_redesign_2026-12-14/` (its `ARCHIVED.md` says what is where);
what it concluded is in `CLAUDE.md` and `docs/`._

**The names in the reports are those of before the redesign.** Both survey rounds, and the second report, say
"variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, "carriers", `project`. The table of
old and new names is `dev/names_after_the_redesign.md`. Line numbers in the reports are those of commit `27b9341b`.

**Not the same thing:** `dev/refactor/08_ROADMAP.md`, section 6, has an older item called "the simplification
pass", whose scope is not set. This arc was opened later (2026-12-08) by the maintainer's request and has its own
plan, below. Whether they are one piece of work is his to say.

## The plan, and where we are in it

The maintainer's plan for the arc (his opening message, 2026-12-08):

| Step | What | Status |
|---|---|---|
| 1 | Survey the library with agents | done, twice (`survey/`, `survey2/`) |
| 2 | Categorize what is overcomplicated; write a briefing | done: `briefing.html`, with `readability_by_area.html` as its second page. (A first report was superseded and is archived) |
| 3 | Talk the candidates through, one at a time | one candidate talked through, designed and built: T1 (2026-12-09 to 12-14). The others have not been talked through |
| 4 | Validate the agent's judgement on a few unforeseen examples | not done. The briefing proposes T10, T11 and T7 as the first examples |
| 5 | A detailed plan document | not started |
| 6 | Implementation with implementer and reviewer agents | done for T1 only |

## The aim, as corrected by the maintainer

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

## The maintainer's rulings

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

## The candidates

From `briefing.html`, section 6. None removes a capability, an option or generality. **Every rewrite sketch (T7 to
T16) was checked by a surveyor against the functions as they were on 2026-12-08**; several of those functions have
since changed names or arguments, and the surveys' check scripts no longer run. A sketch is to be re-read against
the code before it is built. The statuses below were surveyed on 2026-12-14 and checked against the code where
they say so.

| Id | Candidate | State now | Evidence |
|---|---|---|---|
| T1 | Point, frame, tangent, geometry from first principles | **built** (2026-12-12 to 12-14) | the archive |
| T2 | A specification for the boundary ranks of every operation's result | **settled in effect by the redesign**: sums and products take no boundary arguments and keep their legs; other functions take the two arguments. The maintainer was not asked this question in its own terms | `docs/boundary_legs.md` |
| T3 | Rank 0, `d = 1` and the empty chain through the general formulas; rank 0 legal everywhere | partly: a rank-0 frame no longer crashes. Still there: `truncated_svd` floors the rank at 1 (checked); the `d == 1` branch in `t3_linalg.py`; the uniform tangent at `d = 1` is not implemented (his ruling); the branches inside `tv_to_t3`. **Whether rank 0 is legal everywhere is an open question of his** | `survey2/R10_deviations.md` §2.1, §3.1, §3.12; `R6` §3.2, §3.3 |
| T4 | An experimental folder for edge weights and regularizers; which optimizer features are unsettled | standing. No folder exists; the redesign adapted the weights classes in place | `survey/lane_A`, `lane_J`; `survey2/R1` |
| T5 | `PackedVectors`: a typed object or a plain packed array | standing, and now joined by the maintainer's "PackedTensors" idea (`dev/graded_boundary_messages/README.md`) | `survey/lane_C`, `lane_I`; `survey2/R4` |
| T6 | The `K` stack of tangents, independent of the frame stack `C` | **settled in effect by the redesign: kept** (`tangent_stack_shape=`). No separate ruling of his was recorded | `survey2/R11` §5 |
| T7 | The Newton loop: the iteration contiguous, instruments wrapping calls, one history-row builder, one reference-norm function, named CG state; all options kept | standing. The redesign changed the solver's typing and kept the loop's structure; the sketch says `project`, `frame`, `zero_point_frame` | `survey2/R1` §3, §4, §7 |
| T8 | The engine's entry and bookkeeping; held values as a class or a checked dict | standing. The engine's arguments changed (`centers=`, `coordinates=`, boundary vectors); `HeldVariables` is still a class. Disregard `R3`'s remarks about the paper's names | `survey2/R3`, `R12` |
| T9 | Padded and aligned frames: a pass as loops in the math note's order; six duplicate helpers; one schedule for both layers | standing | `survey2/R5` §3, §4, §7; `survey/lane_F` |
| T10 | The uniform T3-SVD written once, pad-safe always, one rank recurrence | standing | `survey2/R7` §3.1; `survey2/checks_r7/sketch_ut3svd.py` (needs porting) |
| T11 | Ragged algebra: the inner-product sweep once, `tv_to_t3` as the general block core, the truncating Hadamard product with named steps | standing, and still describes the code. The remark about the carrier is moot: the point is now added by the caller | `survey2/R6` §3; `survey2/r6_check*.py` (need porting) |
| T12 | Base: `contractions.py` laid out to mirror its specification (language and exact solver kept); `jet_contract` as two named parts; the dispatch idiom; `corewise` | standing | `survey2/R8`; `survey/lane_G` |
| T13 | Sharing, ranks, stacking: one partition form, the tied projection as `U diag(keep) Uᵀ`, the continuation rule on explicit edges, a leafwise stack | partly: the four-way dispatch in the old shared geometry is gone. The other four cases are untouched | `survey2/R9` §3, cases 1 to 4; `survey2/checks_r9/` |
| T14 | Jets, packing, data preparation: checks first, per-block decomposition once, the dual jet in one place | standing (`rescale_coordinates` is now `rescale_modes`) | `survey2/R4` |
| T15 | Fitting and geometry: the metric applied whole in one place; no-op branches and sentinels gone; the frontend's translation in one place | partly: one geometry for both layers, covector gradients and `riesz` are built. Still open: the minibatch scale applied after the engine; the frontend `fitting.py` translation; `LocalModel` and `LeastSquaresBatch` each exist in the frontend and the backend | `survey2/R2` §3A to §3D (written against the old geometry classes) |
| T16 | The dense reference: each definition readable in place; independent of the library's dense functions | standing; the reference still imports them (checked) | `survey2/R12` §6 |
| T17 | Code that only cleans an output's padding (`out_mask` threading) | standing. Two cases need his ruling: a gradient's padding stays zero; the checkers' nan guards | `survey2/R7` §3.3; `survey/lane_N` |
| T18 | Code and tests that exist only for bitwise equality | standing | `survey/lane_N`, `lane_K`; `survey2/R4`, `R8` |
| T19 | Compatibility with earlier versions, in the library and in the tests' translation layer | standing | `survey/lane_O`, `lane_J`, `lane_K` |
| T20 | Unreachable or superseded code: `_grouped_einsum`, `items_are_uniform`, a commented-out `t3_sum_stack` | standing, and still true (checked) | `survey/lane_D`, `lane_G`, `lane_M` |

### Three candidates of the first report that were neither carried forward nor withdrawn

They have no T number, so they would be lost with the first report. They wait for a ruling or a deliberate drop.

| First report's id | What | Since |
|---|---|---|
| S11 | Gauge, four cases: `MANIFOLD.inner` demanded gauged operands; `T3Tangent.allclose` compared coordinates; the reference norm depends on an arbitrary seeded frame; ten gauge-moving methods on the tensor class | the first two were changed by the redesign (`inner` gauges; `allclose` compares the vectors); the third is part of T7; the fourth was not discussed |
| S22 | About forty one-line members on frames and tangents that mirror another member | the redesign removed some of the tangent's delegating copies; the list was not re-audited |
| S28 | Two complete T3-SVD algorithms (interlaced; two-phase with sharing) | `survey2/R7` §3.2 covers the grouped variant |

### Withdrawn, and not to be revived

From the first report: replacing `contract`'s solver; forcing boundary ranks to 1; a plain SVD in the uniform
T3-SVD (it breaks the contract at degenerate points, and T10 runs the other way); one direction and one adjoint per
engine call; fewer options on `newton_cg` and the alignment; dropping `continuation_ranks`; a smaller tensor class,
a smaller uniform frontend, fewer named entries; "public leftovers" and a smaller stacking module argued from usage.
Merging by kind is not withdrawn but re-posed as a question for the matcher arc's shape language.

## What the redesign left in the code

Noticed during the build and left alone. None is wrong (the wrong ones are in the next section); each is a
candidate of the same kind as those above.

| What | Note |
|---|---|
| The prefixes `fv_`, `ufv_`, `tv_`, `utv_` and the import aliases `bvf`, `ubvf` no longer spell their words ("frame, coordinates") | a rename of about 150 functions; not asked |
| `UT3CorewiseTangent.data` is still a plain-UT3 tuple with shape and masks | the rest of the uniform coordinates are bare pairs |
| The stacking helpers (`ufv_stack`, `ufv_unstack`, `ufv_stack_axes`, …) keep an `n_supercores` argument that is now always 4 | |
| `ufv_padded_centers` takes two arguments that must be `None` together | it could take the old frame's data and read the masks from it |
| `ut3_corewise_frame` is unused by the library (a backend function for users, with tests); `ut3svd_supercores(squash_tails_first=True)`'s default branch is unused | |
| The exact Hessian's curvature query could be a T3 call on the base point's T3, leaving the manifold graph with frame rows only | left for later by the maintainer's ruling (2026-12-11) |
| With genuine end cores, the `2d` centers follow from the frame and one boundary center | "a possible later saving" |
| The edge-weights classes and the regularizer were adapted in place | moving them is T4 |
| Newton-CG has no general preconditioner argument | the maintainer's lean (2026-12-13): to revisit if a good preconditioner turns up |
| About thirty uses of "raw core variations" (a direction of a core) keep that word | on purpose: another sense than "coordinates" |
| A rule "algebraic code does not import analytic code" pinned in `tests/test_import_graph.py` | it would have come with a split of `backend/algebra/`, which was decided against |

### The stacks of a corewise vector (noted 2026-12-18, from the matcher arc)

The maintainer's view of the meaning: a corewise tangent is a perturbation `(G_1+dG_1)(B_1+dB_1) ... (G_d+dG_d)(B_d+dB_d)` of a point `(G, B)`,
so "the most direct analogy to how we do it in the manifold case (which has had the most careful thought) is to let the base point (G,B) carry
the C stack, and the perturbations (dG,dB) carry the extended K+C stack." The classes are not like this: a ragged corewise vector has one
stack and does not know its split into `K` and `C`; a uniform one carries a copy of the point's masks at `C`, and its one `stack` stacks the
masks too, so that a stacked vector's masks carry the whole stack. Every operation that also takes the point already follows his model
(`randn(x, K)`, `zeros(x, K)`, `retract(x, v)`, `pushforward`).

Where it came from: a weak call of the orchestrating session in slice 8 of the redesign (2026-12-12, "one leading stack, no separate K and C";
"`stack` named as on the T3"), with no reason recorded beyond keeping the classes thin. The one constraint behind it is the decision of
2026-12-09 that a corewise vector holds no base point, so that vectors at different points can be added (Adam); knowing the split is less than
holding the point. What it costs today: seven signatures write the operand out (`+`, `-`, `allclose`, `coordinate_dot`, `pair`, and `v` in
`COREWISE.inner` and `retract`); `stack` cannot tell more vectors at the same points from more points.

The maintainer, 2026-12-18: "Note it for later. This requires more thinking about the meaning of corewise tangents, which is off task for this
matcher arc." A sketch, not decided: the vector records its split (the uniform one has it in its masks), and has the two stackings the tangent
classes have, over `K` and over `C`.

## Wrong answers found, and their state

The arc found fourteen in its surveys and more in the redesign. **Fixed by the redesign** (they are in
`dev/refactor/P19_owed_by_the_redesign.md`, section 2, for the changelog): the uniform shifted tangent and
retraction on wide legs; the uniform orthogonal representation with open legs; the uniform lift's last slot; the
frontend orthogonal representation returning centers under the name "variations"; tangents at `x` and `2x`
refused; the uniform `norm()` with a wide left leg; the uniform orthogonalization with gaps in an end mask; the
center, lift and sharing-companion factors on wide legs; the dense ambient projection on a wide leg.

**Still open:** nineteen items, listed with where each is and whether it was re-checked, in
`dev/howdoi/LIBRARY_FINDINGS.md`, the section dated 2026-12-14 (items S1 to S19). They sit there because that is the
list the bug-fix block after Part 1 is built from. Among them: a shared companion from another base point is
accepted and gives a wrong answer; `truncated_svd` floors the rank at 1; the alignment can stop after the
truncating pass; the dense reference is not independent of the library.

More, of the same kind but smaller and not re-checked, are at the end of `readability_by_area.html` and in the
reports' sections "Deviations" and "Not determined".

## Questions the maintainer has not answered

One list; the second report's numbering in brackets.

1. **T3:** is a rank-0 edge legal everywhere, and should chains of length 0 and 1 go through the general formulas?
   (Q4)
2. **T4:** the experimental folder's rules; and which of `hessian='switch'`, `timing` and the reference-norm modes
   count as settled. (Q6)
3. **T17:** keep a gradient's padding zero? Drop the checkers' nan guards? (Q8)
4. **T5:** `PackedVectors`, now together with "PackedTensors". (Q10)
5. **T8:** the engine's held values: a class with 41 typed slots, or a dictionary with its keys checked against the
   call. (Q7)
6. **Functions split by kind:** the briefing proposes to leave the split alone in this arc and treat it as the
   matcher arc's question. (Q9)
7. **Step 4 of the plan:** do the readability rewrites match what he wants? Look at two or three first (T10, T11,
   T7). (Q5)
8. **The order of arcs:** the rest of this one against P19, the matcher and Part 2. (Q11)
9. **S11, S22, S28** above: carry forward, or drop.
10. **T2 and T6** above: settled in effect; confirm, or say otherwise.

The surveyors' own unanswered points are in each report's "Not determined" section.

## Next, by the maintainer's word: the `allclose` audit

Asked for on 2026-12-11, for after the redesign: an audit of whether `allclose` is used consistently across the
library (arrays against what the arrays represent). Not started; a survey first, then a table for him. The redesign
settled it for frames, tangents and cotangents only: a frame's `allclose` compares the cores, a tangent's the
vectors (gauged first), a cotangent's the Riesz images; whether a base point's `allclose` should compare the point
in any gauge was not settled. Evidence to start from: `survey/lane_A`, `lane_B`, `lane_C`, `lane_N`, `lane_O`
(the decision that every runtime class has `allclose` and `corewise_equal`); and an equality audit of 585 candidate
lines made before the redesign, in the archive at `design/lanes/M6_tests_examples_docs.md`, section 3.

## How far to trust the reports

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

## The files

| Path | What |
|---|---|
| `briefing.html` | the second report, for the maintainer; corrected after his reading. Its causes 1 and 2 (the point stored in the frame; boundary ranks) are what the redesign removed |
| `readability_by_area.html` | its second page: each area's operations with a verdict |
| `survey2/` | the second round: `BRIEF_ROUND2.md`, the twelve reports `R1` to `R12`, the call-graph measurements, and the scripts behind the checks (written against the old names) |
| `survey/` | the first round: `BRIEF_COMMON.md`, fifteen lane reports, the per-function measurements and the usage census |
| `dev/archive/simplification_redesign_2026-12-14/` | the redesign: specification, plan, build notes, reports, the decision record, the first report (`v1/`), the docstring trial |
| `dev/graded_boundary_messages/` | the planned work on boundaries that grew out of the redesign |
| `dev/names_after_the_redesign.md` | old names to new |

## To resume

1. Read this file, then `survey2/BRIEF_ROUND2.md` for the standard, then `briefing.html` with the names table
   beside it.
2. Put the questions above to the maintainer, one at a time, each standing on its own.
3. Then step 4 of the plan: show two or three rewrites before doing more, re-read against the code as it is.
