# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/units/engine_boundaries/...`). The unit's `README.md` says what each
section bears on.

---

## The stacks of a corewise vector (noted 2026-12-18)

_From `dev/simplification/README.md`, lines 134 to 151; now at `dev/archive/simplification_surveys_2026-12-08/README.md`._

###### The stacks of a corewise vector (noted 2026-12-18, from the matcher arc)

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

---

## Question A9: conventions the P19 notes will need

_From `dev/refactor/09_DECISIONS.md`, lines 336 to 354; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A9. Conventions the P19 notes will need

P19 is to write `docs/sampling_variables.md` and a `.tex` note with diagrams and arrows (TD 9.7). Three points are not
settled in your words:

1. **The base point's arrows.** In the arrow convention (an arrow shows the way a vector travels; TD 9.5, yours), the
   base point's cores would point bottom-to-top and left-to-right, with the last `L` core and the first `R` core as
   exceptions. You answered "I think so" (2026-11-15); the wording of the exception is Claude's. The matcher plan's
   ruling 10 (VD) says plain tensor cores have no arrow convention yet. Decide, or have P19 draw no arrows on base-point
   cores.
2. **Where a site index goes in a formula** (`ν` with subscript `L,3`: the basis first, then the site). Claude's
   choice, "to be corrected if wrong", never confirmed (RD 56).
3. **The ambient transposes and the metric.** You said they "require the ambient space Euclidean metric"; an
   experiment found them covariant as maps into their declared dual space, the metric entering only when the result is
   read as a tensor. The matcher plan (`dev/validator/PLAN.md` §8.4) states Claude's version; no record that you
   accepted it.

**If unanswered.** P19's writer asks, or leaves these out.

---

## Question A22: four readings of the maintainer's that were never confirmed

_From `dev/refactor/09_DECISIONS.md`, lines 507 to 522; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A22. Four readings of yours that were never confirmed

All are built as read; each is low stakes.

- Row 3.7's details: `f` keeps the base-point stack `C`, `Jp_norm_sq` keeps the tangent and base-point stacks
  `K + C`, `r_block_sumsq` keeps `C`. Claude's, "not spoken of in his answer" (TD 3.7).
- Row 4.4: frames the library builds are squashed by default (`squash_tails=True`). "Not spoken of" (TD 4.4).
- Row 4.1: does the centers' consistency check need an orthogonal frame? Claude believes yes; not written. Moot for the
  frontend, which no longer checks centers, but it is `fv_centers_consistency_residual`'s contract.
- With curvature damping above zero, the lifted direction is not exactly the tangent, so the dots `Kp` reads are along
  a slightly different direction: "not examined".

Closed, for the record: the doctest added to `backend/jets.py` outside the process on 2026-11-24 "for him to verify"
was deleted in K1 with the function it illustrated; the case it showed is now refused. Nothing is left to verify.
`error_table=True` was confirmed on 2026-11-19.
