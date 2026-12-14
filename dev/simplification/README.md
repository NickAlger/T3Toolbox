# The simplification arc: where it stands

_Written 2026-12-08, at the point where the surveys and the two reports are finished and the design session on
point, frame and tangent is about to start. This file is the place to pick the arc up from. It says what was
asked, what was found, what the maintainer ruled, what is still open, and where each piece is._

## The plan, and where we are in it

The maintainer's plan for the arc (his opening message, 2026-12-08), with its status:

| Step | What | Status |
|---|---|---|
| 1 | Survey the library with agents | done, twice (`survey/`, `survey2/`) |
| 2 | Categorize what is overcomplicated; write a briefing | done, twice: `v1/briefing.html` (superseded), `briefing.html` |
| 3 | Talk the candidates through, one at a time | **in progress**: the maintainer has read both reports and corrected their aim; the first topic is the design of point, frame and tangent (`design_point_frame_tangent.md`). On 2026-12-09 he delegated the complete design; it was decided with him by 2026-12-11: `design/PLAN.html` (final form), `design/SPEC.md` (revision 5). **That first topic (candidate T1) is built, 2026-12-14: `design/FINAL_REPORT.html`.** The other candidates have not been talked through |
| 4 | Validate the agent's judgement on a few unforeseen examples | not done. The briefing proposes T10, T11 and T7 as the first examples |
| 5 | A detailed plan document | not started |
| 6 | Implementation with implementer and reviewer agents | not started |

The arc has changed the library twice: the microslice of 2026-12-08 (below), and the build of the design of point,
frame and tangent (2026-12-12 to 12-14; `design/FINAL_REPORT.html`).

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

## The maintainer's rulings in this session

| Topic | Ruling | Firmness, as far as stated |
|---|---|---|
| The interpreters (`contract`, `jet_contract`, the engine) | Features of independent value with complete formal languages. `contract`'s exact group-size solver stays | firm ("I object strongly") |
| `continuation_ranks` and rank continuation | Important: what his paper and T3Polynomial do, and what he recommends to users. Almost every fit should use rank continuation | firm |
| Boundary TT ranks ("tails") | Arbitrary boundary ranks stay: every core a 3-tensor, no first/last special cases. Forcing them to 1 is "a hard no" | firm |
| Degenerate points | Handling them correctly is an explicit goal: numerical rank below structural rank, non-minimal structural rank, boundary bonds not 1. Manifold rank continuation warm-starts at the degenerate point with no jitter | firm |
| Vectors and covectors of the data space | Different types; converting takes an explicit Riesz map. Fitting without weighting is non-functional, so data-space weights are structural, not experimental. Only diagonal metrics are in view; non-diagonal ones and general losses are low priority | firm on the principle |
| Edge weights (`T3Weights`, `T3FrameWeights`, uniform twins) and regularizers | Still research; should not be in the library proper. To move to an experimental folder inside T3Toolbox, backend only | a lean ("my thinking is") |
| Keyword arguments on high-level functions | A long list is not a cost in itself. The risk is an option whose design is not stable | his view |
| Functions split by kind (`probe_*`, `apply_*`, `entries_*`) | The reason is strict shape typing: different domains and ranges; an output type must not depend on a string. Whether to merge any is undecided | undecided |
| The T4S paper | No longer a source of truth; it remains only as a note of where the project came from. Its citations are out of the code (done) | firm |
| The sampling-variable names | The grammar `<letter>[_<basis>][_tilde][_dot]` is intentional and more coherent than the paper's notation | firm |
| The types of the sampling variables | One source of truth: data in the library, checked in the test suite, with automated checks that the docs cannot drift (done) | firm |
| The legs of `D`, `U`, `V`, `H` | Confirmed, and checked three ways | settled |
| The arrows of plain T3 cores (the base point) | Open: "I have not thought through it carefully enough to make a good decision" | open |
| The base point stored in the frame (the "carriers") | His own early decision, now regarded as "an incorrect grouping of things from a mathematical perspective, and also technically gauge-incorrect" | to be redesigned |
| The `K` stack independent of `C` | His own early decision; "I'm not sure if I want to do anything about it" | open |
| The cluster of variations, tangents, geometries and fitting | "Needs a new look from first principles" | agreed |
| The second report | "Broadly it hits the right aims" | |

## What was done to the library (the microslice of 2026-12-08)

| Commit | What |
|---|---|
| `525b88b4` | Every citation of the T4S paper removed from comments and docstrings (library, tests, examples). Comments only: the syntax trees are unchanged |
| `c2adf311` | `docs/sampling_variables.md`: the naming grammar, every variable as a recurrence and as a subnetwork, and the types. The legs of the types declared in the engine module (`_CORE_LEGS`, `_leg`, `_block_legs`) and tested in `tests/test_sampling_typed.py::TestTheLegs`, which also checks the docs page against them |

Left for P19: `docs/entries_apply_probe.md` §8 (still the "Paper ↔ code map" with old kernel names), the glossary's
"edge variables" entry (`sigma`, `tau`, `dxi`, `deta`), eight docs pages that cite the paper, and the rest of the
planned sampling-variables page (a doctest per variable, the identities, how to use it).

## What the surveys found

`briefing.html` is the account for the maintainer; `readability_by_area.html` is its second page. In brief, five
causes:

1. **The base point is stored inside the frame.** About 110 sites in 24 files; the source of `tv_to_t3`'s four
   formulas, the corewise frame's two forms, two base-point reconstructions, and geometry members that dig the
   point out of the frame. Facts: `survey2/R11_frames_tangents_geometry_inventory.md`.
2. **Boundary ranks are general in some functions and squashed in others.** Path-dependent boundary ranks of
   results, redundant squashes, and uniform code that assumes one real slot on the boundary bond.
3. **A degenerate case handled by a branch above the general formula.** 38 special-case sites, 21 of which the
   general formula would cover; `d = 1`, rank 0, the zero tensor, sentinels. Catalogue: `survey2/R10_deviations.md`.
4. **Mathematics that cannot be read in one place.** Concentrated in the Newton loop, the engine's entry function,
   the padded frames, the uniform T3-SVD and the dense reference, and produced by about ten habits of
   construction (briefing, section 4).
5. **Promises the mathematics does not make**: bitwise equality, clean output padding, compatibility with earlier
   versions.

### Candidates still standing

From `briefing.html` section 6. None removes a capability, an option or generality.

| Id | Candidate | Kind | State |
|---|---|---|---|
| T1 | Point, frame, tangent, geometry | design | decided 2026-12-11, not built: `design/PLAN.html`, `design/SPEC.md` (rev 4); the record in `design_point_frame_tangent.md`; mapping reports in `design/lanes/` |
| T2 | A specification for the boundary ranks of every operation's result | design | not discussed |
| T3 | Rank 0, `d = 1`, the empty chain through the general formulas | design | not discussed; the maintainer's goal implies yes |
| T4 | The experimental folder: edge weights, regularizers; which optimizer features are unsettled | design | a lean recorded; the folder's rules and the optimizer features not discussed |
| T5 | `PackedVectors`: a typed object or a plain packed array | design | not discussed |
| T6 | The `K` stack | design | the maintainer is unsure; facts in R11 thread 5. The tangent-space typing gives an argument for keeping it |
| T7 | The Newton loop: the iteration contiguous, instruments wrapping calls, all options kept | rewrite | sketch only (`survey2/R1_optimizers.md` §3) |
| T8 | The engine's entry and bookkeeping | rewrite | sketch only (`survey2/R3_sampling_engine.md`). Read the grammar first; that report measured the names against the paper, which was wrong |
| T9 | Padded and aligned frames | rewrite | sketch; six duplicate helpers confirmed by running (`survey2/R5_padded_frames.md`) |
| T10 | The uniform T3-SVD: once, pad-safe always, one rank recurrence | rewrite | sketch reproduces `ut3svd` on six cases and under `jit` (`survey2/R7_algebra_uniform.md` §3.1, `survey2/checks_r7/`) |
| T11 | Ragged algebra: the inner-product sweep once, `tv_to_t3` as the general block core, the truncating Hadamard product with named steps | rewrite | the three run and agree with the current code (`survey2/R6_algebra_ragged.md` §3, `survey2/r6_check*.py`) |
| T12 | Base: `contractions.py` laid out to mirror its specification (full language and exact solver kept), `jet_contract`, the dispatch idiom, `corewise` | rewrite | sketch (`survey2/R8_base.md`) |
| T13 | Sharing, ranks, stacking | rewrite | continuation rule: 0 differences on 24,000 cases; projection within 9e-16 at full group rank; leafwise stack reproduces today's output (`survey2/R9_sharing_ranks_stacking.md`, `survey2/checks_r9/`) |
| T14 | Jets, packing, data preparation | rewrite | sketch (`survey2/R4_jets_packing_data.md`) |
| T15 | Fitting and geometry | rewrite | sketch (`survey2/R2_geometry_fitting.md`) |
| T16 | The dense reference: each definition readable in place; independent of the library's dense functions | rewrite | a closed form for `Kp` agrees to 2e-15 (`survey2/R12_dense_reference.md`) |
| T17 | Code that only cleans an output's padding | don't-care | two cases need a ruling: a gradient's padding (mathematically zero), and the checkers' nan guards |
| T18 | Code and tests for bitwise equality | don't-care | not started |
| T19 | Compatibility with earlier versions, in the library and in the tests' translation layer | don't-care | not started |
| T20 | Unreachable or superseded code | dead | not started |

### Withdrawn, and not to be revived

From the first report (`v1/`): replacing `contract`'s solver (S25); forcing boundary ranks to 1 (S27); a plain SVD in
the uniform T3-SVD (S9: it breaks the contract at degenerate points, and T10 runs the other way); one direction and
one adjoint per engine call (S24); fewer options on `newton_cg` and the alignment (S14, S15); dropping
`continuation_ranks` (S16); a smaller tensor class, a smaller uniform frontend, fewer named entries (S17, S18, S20);
"public leftovers" and a smaller stacking module argued from usage (S21, S29). Merging by kind (S6) is not
withdrawn but re-posed as a question for the matcher arc's shape language.

### Questions the maintainer has not answered yet

1. T2: for each operation, are the result's boundary ranks preserved, summed, or squashed?
2. T3: is a rank-0 edge legal everywhere, and should chains of length 0 and 1 go through the general formulas?
3. T4: the experimental folder's rules; and which of `hessian='switch'`, `timing` and the reference-norm modes
   count as settled.
4. T17: keep a gradient's padding zero? Drop the checkers' nan guards?
5. T5: `PackedVectors`.
6. The engine's held values: a class with 41 typed slots, or a dictionary with its keys checked against the call.
7. Step 4 of the plan: do the readability rewrites match what he wants (look at two or three first)?
8. The order of arcs: this one before the matcher arc and before P19?

## Wrong answers found along the way

None is fixed or scheduled. Each is evidence for causes 2 and 3.

| What | Where | Standing |
|---|---|---|
| The uniform shifted tangent adds only column 0 of the last left core, as if the last bond had one real slot. With boundary ranks above 1 it is off by 26 on a tensor of size 65; the uniform retraction inherits it | `backend/algebra/utv_operations.py`, `utv_to_ut3(include_shift=True)` | reproduced: `survey2/checks_r7/tails_check.py` |
| `ut3_orthogonal_representations(squash_tails=False)` on a tensor with boundary ranks above 1 returns a frame whose base point is not the tensor; the ragged function is right. The orthogonal-representation rank recurrence exists twice and the copies disagree on the tails | `fv_conversions.py` (keeps them) against `ranks.py` (forces 1) | reproduced: `survey2/r6_check4.py` |
| The uniform lift's pass-through for the last slot is a single 1 at `(0, 0)`; the ragged one is the identity | `backend/algebra/ufv_operations.py`, the lift factors | surveyor ran `survey2/checks_r7/tails_lift.py` |
| `truncated_svd` floors the rank at 1, so a rank-0 cap is not the zero tensor on the ragged layer (norm 46.0) while it is on the uniform layer | `backend/base/linalg.py`, `truncated_svd` | surveyor ran it; the floor is in the code |
| Retraction at `d = 1` works on the ragged layer and raises `NotImplementedError` on the uniform one | `utv_operations.py`, `utv_to_ut3` | read |
| With `alternate=False` the alignment loop can stop right after the truncating pass, which the docs say never happens | `padded_frames.py`, the schedule | surveyor read it |
| The regularizer's guard against a stacked point gives a reason that is no longer true | `require_unstacked_for_regularizer` | surveyor ran it |
| `contract('XaY,XaY->', a, a)` raises as underdetermined although every split gives the same value | `contractions.py` | surveyor ran it |
| Fourteen signature comments on the SVD functions state a per-singular-value cut; the code uses the tail-Frobenius rule. Five rank bounds and two return shapes there are also wrong | `backend/base/linalg.py` | surveyor ran an example |
| The second output of the frontend `t3_orthogonal_representations` is called "variations" but holds the centers; read as a tangent it is `2d·x`, and docstring examples build tangents from it | `frame_variations_format.py` | surveyor ran it |
| `T3Weights.is_consistent_with(x)` is False for a stacked tensor and unstacked weights, yet `t3_weighted_norm(x, W)` accepts the pair | `tucker_tensor_train.py` | surveyor ran it |
| The safe-mode tolerance is chosen by "is this a jax array" as a stand-in for float32 | `safety.py` | read |
| The same-tangent-space guard refuses to add tangents at `x` and `2x`, which have the same tangent space: only the carriers differ | the frames-equal check | surveyor ran it |
| The dense reference calls the library's `dense_probe`, `dense_apply`, `dense_entries`, so it is not independent of what it checks | `backend/reference/sampling_definitions.py` | read |

More, of the same kind but smaller, are at the end of `readability_by_area.html` and in the reports' sections
"Deviations" and "Not determined".

## How far to trust the reports

- The second round's verdicts come from tests that count what a person has to do (how many definitions to open,
  whether a helper is a mathematical unit or a fragment). They are the surveyors' reading; the orchestrating
  session read the cases the briefing quotes and not the rest.
- "Checked" on a rewrite sketch means a surveyor ran it against the current function on the cases stated. None has
  been through the test suite.
- The static call-graph numbers (`survey2/helpers.csv`, `entry_fragmentation.csv`) undercount: they do not follow
  scan bodies, functions passed as values, or the engine's rules named by string.
- **Disregard in the first round**: every argument from usage counts or from size, and the candidates listed as
  withdrawn. Its factual findings (duplicates, dead code, the test-suite survey in `survey/lane_K_tests.md`, the
  history of rulings in `survey/lane_O_history_decisions.md`) still stand.
- **Disregard in the second round**: `R3`'s remarks that the engine's names "collide" with the paper's and that the
  mapping is undocumented. The surveyor was pointed at the paper and at a stale docs page; the names follow the
  grammar, now stated in `docs/sampling_variables.md`. Sketches in `R5` to `R7` that say "as the paper's" mean "as
  the mathematics".
- Paths under `/tmp/claude-1000/...` inside the reports are the session's scratch folder; the same files are in
  `survey/` and `survey2/` here.

## The files

| Path | What |
|---|---|
| `briefing.html` | the second report, for the maintainer; corrected after his reading |
| `readability_by_area.html` | its second page: each area's operations with a verdict |
| `sampling_variable_types.html` | the review page for the types of the sampling variables (its three questions are answered; the result is in the library and in `docs/sampling_variables.md`) |
| `design_point_frame_tangent.md` | the starting notes of the design session |
| `design/` | the complete design of T1: `SPEC.md` (revision 5, the document to build from), `PLAN.html` (for review), the docstring guidelines on trial, and maps of the code in `lanes/` and `engine_graph/` |
| `design/SEGMENTS_AND_ENVIRONMENTS.md` | the intended end state of the boundary work (a chain is a segment in an environment; tier 3) and the assumptions that must not be built in before it exists; `design/SEGMENT_VIEW.html` is the analysis the maintainer read; `design/build_notes.md` the record of the build; `design/BUILD_REPORT.html` the check-in after slice 8; `design/FINAL_REPORT.html` the report at its end; `design/IDEA_open_leg_leaves_for_part2.md` a question for Part 2 |
| `redesign/` | the redesign proposal of 2026-12-11 and the maintainer's twelve decisions (`REDESIGN.md`, `REPORT.html`), merged into `design/SPEC.md`; the evidence in `scout/` |
| `survey2/` | the second round: `BRIEF_ROUND2.md`, the twelve reports `R1` to `R12`, the call-graph measurements and the scripts behind the checks |
| `survey/` | the first round: `BRIEF_COMMON.md`, fifteen lane reports, the per-function measurements and the usage census |
| `v1/` | the first report and its second page, superseded |

Added 2026-12-11: the build of T1 was paused after its first slice and a redesign proposed
(`redesign/REPORT.html`, `redesign/REDESIGN.md`), awaiting the maintainer's review. Four more wrong answers were found by
its scouts, all from a closed boundary of size 1 assumed and not stated (`redesign/REDESIGN.md` section 8): the uniform
`norm()` when the left boundary rank is above 1 (reachable by a user today); the uniform orthogonalization with gaps in
an end mask; the center factors, lift factors and sharing companion on a frame with wide boundary legs; the dense
ambient projection on a wide leg.

Added 2026-12-11, for after the design of T1 is built: an audit of whether `allclose` is used consistently across the
library (arrays against what the arrays represent). The design settles it for frames, tangents and cotangents only.

## To resume

1. Read this file, then `survey2/BRIEF_ROUND2.md` for the standard, then `briefing.html`.
2. The design of point, frame and tangent comes first: it is decided and merged into one specification
   (`design/SPEC.md` revision 5, `design/PLAN.html`; 2026-12-12). **All ten slices are built (2026-12-14): `design/FINAL_REPORT.html`** is the
   report, `design/build_notes.md` the record; the names in this file and in the surveys are those of before the
   build ("variations" is now "coordinates"; `frame_variations_format.py` is `tangent_vectors.py`). The design
   session's record is `design_point_frame_tangent.md`; the evidence is in `redesign/scout/`; `design/lanes/` and
   `survey2/R11_frames_tangents_geometry_inventory.md` map the code for a replaced layout.
3. Then the unanswered questions above, one at a time.
4. Then step 4 of the plan: show two or three rewrites before doing more.
