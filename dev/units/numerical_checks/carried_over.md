# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## The `allclose` audit (asked for 2026-12-11)

_From `dev/simplification/README.md`, lines 193 to 201; now at `dev/archive/simplification_surveys_2026-12-08/README.md`._

##### Next, by the maintainer's word: the `allclose` audit

Asked for on 2026-12-11, for after the redesign: an audit of whether `allclose` is used consistently across the
library (arrays against what the arrays represent). Not started; a survey first, then a table for him. The redesign
settled it for frames, tangents and cotangents only: a frame's `allclose` compares the cores, a tangent's the
vectors (gauged first), a cotangent's the Riesz images; whether a base point's `allclose` should compare the point
in any gauge was not settled. Evidence to start from: `survey/lane_A`, `lane_B`, `lane_C`, `lane_N`, `lane_O`
(the decision that every runtime class has `allclose` and `corewise_equal`); and an equality audit of 585 candidate
lines made before the redesign, in the archive at `design/lanes/M6_tests_examples_docs.md`, section 3.

---

## Question A24: mirrored gauges

_From `dev/refactor/09_DECISIONS.md`, lines 529 to 560; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A24. Mirrored gauges (how-do-I findings 106, 116 to 119, 121)

**The question.** Should the tangent operations accept a vector in the mirrored gauge, keep refusing it, or only
document what happens?

**Background.** A tangent vector is a frame plus variations. Its gauge is a set of conditions on the variations under
which the plain coordinate inner product equals the true (Hilbert–Schmidt) one. The library's gauge makes each TT
variation but the last orthogonal to the left core; the mirrored gauge makes each but the first orthogonal to the
right core; the Tucker condition is the same in both (you confirmed this explanation). A reversed tangent (after
`reverse()`) is in the mirrored gauge. The "How do I" work found (`dev/howdoi/LIBRARY_FINDINGS.md`):

- `MANIFOLD.inner` / `norm` (and their uniform and shared twins) refuse a mirrored-gauge vector in safe mode, though
  its value is right; they need only that both operands share a gauge (106, 116).
- The inner product of a library-gauged and a mirrored-gauged vector is wrong by 8 to 83 percent: safe mode refuses
  it, for the wrong stated reason, and unsafe mode is silent (117).
- Tangent `allclose` compares coordinates, so one vector held in two gauges compares unequal (118).
- The weighted metrics (`weighted_norm`, `weighted_inner`, `absorb_weights`) check no gauge, and their value changes
  with the representative (119).
- `MANIFOLD.project` (the orthogonal gauge projection) changes a mirrored-gauge vector by 22 to 57 percent: correct
  by definition, a trap after `reverse()` (121).

Item 120 of the same group is in A13.

**Options.** Accept both gauges: a check that accepts either costs the same as `tv_gauge_residual`; more generally,
the two gauges are the ends of a family of "centre-k" gauges (all five at `d = 5` gave correct inner products), so a
general centre-k check is possible (`dev/howdoi/reviews/gauge_requirements_scout.md` §(c); an idea, not decided).
Keep refusing, as today. Or only document.

**If unanswered.** They wait with the rest of `08_ROADMAP.md` §5b.


---

## The gauge an operation needs against the gauge it checks (scout, 2026-12-04)

_From `dev/howdoi/LIBRARY_FINDINGS.md`, lines 776 to 806; now at `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`._

##### The gauge an operation needs against the gauge it checks (scout, 2026-12-04)

Full catalogue: `dev/howdoi/reviews/gauge_requirements_scout.md` (every operation that takes a
tangent vector or a frame-and-variations pair, classed as needing no gauge, any gauge, or the
library's own gauge, with what safe mode checks). Asked for by Nick after `T3Tangent.reverse()`
turned out to give a vector in the MIRRORED gauge: the library's gauge makes each TT variation but
the last orthogonal to the left core; the mirrored one makes each but the first orthogonal to the
right core; the Tucker condition is the same in both. Nick confirmed the explanation.

Mismatches between need and check, none decided:

116. **Stricter than needed:** `MANIFOLD.inner` / `norm` (and the uniform and shared twins) need
     only that both operands are in the same gauge, library or mirrored, but refuse a
     mirrored-gauge vector in safe mode. (Extends item 106.)
117. **Looser than needed:** an inner product of a library-gauged vector with a mirrored-gauged one
     is wrong by 8 to 83 percent. Safe mode refuses it (correctly, though for the wrong stated
     reason); in unsafe mode it is silent.
118. **Looser:** tangent `allclose` checks only that the frames match, so it says `False` for one
     tangent vector held in two gauges. (Extends the note on tangent `allclose` in item C's area.)
119. **Looser:** the weighted metrics (`weighted_norm`, `weighted_inner`, `absorb_weights`) check
     nothing about the gauge, and their value changes with the representative.
120. `tv_align_augmented_frame`'s docstring says "gauged or not", but its result depends on the
     representative (its loop is unaffected). Needs Nick's call on which is meant.
     **Wrong, 2026-12-21:** the step depends on the tangent only, tested; the comparison had read cores, whose new slots
     have an arbitrary basis.
121. `MANIFOLD.project` (the orthogonal gauge projection) is the identity only on the library's
     gauge: it changed a mirrored-gauge vector by 22 to 57 percent. Correct by definition, but a
     trap after `reverse()`.

A check that accepts both gauges would cost the same as `tv_gauge_residual`. The two gauges are
the ends of a family of "centre-k" gauges; all five at `d = 5` gave correct inner products. The
library has no notion of this today.
