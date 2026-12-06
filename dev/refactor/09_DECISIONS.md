# 09 · Decisions: open questions, decisions to revisit, and the decisions in force

## Purpose

The refactor's working notes hold more than 500 numbered decisions in five logs. Most do not say who made them or how
firmly. The maintainer's complaint about this, in his words (2026-12-05, in his request for this consolidation): "a number of things which I agreed to
tentatively or mistakenly have been written as if they are immutable law and followed dogmatically, causing problems
when these 'decisions' conflicted with themselves, library principles, or basic common sense." And: "sometimes I don't
fully understand a question, and tentatively agree to a recommendation. Then that becomes a 'maintainer's decision'
which becomes a hard constraint. At the same time, many times I do fully understand a question and my answers should
be taken as hard constraints."

This document puts the decisions in one place, labelled honestly, so that:

- Nick can see what is actually his, what is still open, and what deserves a second look;
- a future agent can tell a firm ruling from a habit, and knows that anything not marked firm in his words may be
  revisited when it starts to force complexity.

## What this covers

- **Part A**: every question that is the maintainer's to answer and has not been answered, written so that it can be
  answered from this page alone, ordered by when an answer is needed.
- **Part B**: decisions that deserve a second look, grouped by why.
- **Part C**: the register of decisions in force, by topic, starting with the ground rules he stated himself and
  firmly.

Not here: process questions (how much review a change gets, how answers are recorded, what agents read first) are in
`10_PROCESS.md`. Scheduled Part 1 work is in `07_REMAINING_PART1.md`; work after Part 1 and the backlog are in
`08_ROADMAP.md`. The design itself is explained in `03_DESIGN_sampling.md` and `04_DESIGN_data_space_and_packing.md`.

## Connected documents

- Before: `01_OVERVIEW.md` (the arcs and the timeline), and `02_GLOSSARY.md` whenever a term is unfamiliar.
- With: `03_DESIGN_sampling.md` and `04_DESIGN_data_space_and_packing.md`, which describe the design these decisions
  produced.
- After: `07_REMAINING_PART1.md` and `08_ROADMAP.md` hold the work an answer here sets in motion; `10_PROCESS.md`
  says how decisions are to be recorded from now on.

Status: 2026-12-05, checked against commit `8530f679` on the branch `graded-messages`.

---

## How to read the labels

Every decision below carries three things where the notes give them.

- **Who.** `Nick` = his own formulation; `Nick agreed` = he accepted a recommendation; `orchestrator` = Claude, running
  the work; `agent` = an implementer, reviewer, critic or survey agent.
- **How firm.** `firm` only where his words say so (or where the wording leaves no doubt, such as "I want to lock in
  this new notation"); `tentative` where his words say "I lean towards", "for now", "ambivalent", "medium
  confidence"; otherwise `not recorded`. Most entries are `not recorded`. An entry the logs mark "Ruled" or
  "Decided" without his words is `not recorded`.
- **Purpose and limit.** What the decision answers and where it stops. Where the notes give none: "purpose not
  recorded". A rule without its purpose is how the trouble started.

A decision not labelled firm is guidance with reasons. It can be revisited without ceremony when it starts to cost
more than it gives.

### Where the decisions came from

| Log | What it is | Dates | Size |
|---|---|---|---|
| `TARGET_DECISIONS.md` | The target design, row by row, settled with Nick | 2026-11-15 to 11-25 | 57 rows, O-1 to O-50, notes |
| `REVIEW_DECISIONS.md` | The design conversation from the first two reviews to the Part 1 plan | 2026-11-14 to 11-17 | 122 entries |
| `PART1_PLAN.md` §11 | Answers to the plan's open points and the names table | 2026-11-16 to 11-20 | O-1 to O-50, N1 to N47 |
| `implementation/M_ARC_DECISIONS.md` | The orchestrator's log of the data-metric arc, with Nick's rulings | 2026-11-22 to 11-24 | 25 entries |
| `PACKING_PLAN_NOTES.md`, `PACKING_PLAN.md` §11 to §14 | The packing rulings | 2026-11-24 to 11-25 | about 40 rulings |
| `implementation/K_ARC_DECISIONS.md` | The orchestrator's log of the packing arc and the pieces after it | 2026-11-25 to 12-05 | 222 entries |
| `dev/validator/DECISIONS.md` | The matcher plan's rulings | 2026-12-03 | 18 rulings |

### Pointers used in the tables

All paths are as they will be after the old notes move. `GM` stands for `dev/archive/graded_messages_2026-12-05`.

| Short | Path | Cited by |
|---|---|---|
| TD | `GM/TARGET_DECISIONS.md` | row number (2.4) or O-number |
| RD | `GM/REVIEW_DECISIONS.md` | entry |
| P1P | `GM/PART1_PLAN.md` | O- or N-number |
| LOG | `GM/implementation/LOG.md` | line |
| MD | `GM/implementation/M_ARC_DECISIONS.md` | entry |
| KD | `GM/implementation/K_ARC_DECISIONS.md` | entry |
| DMP | `GM/DATA_METRIC_PLAN.md` | question Q1 to Q12 |
| AUD | `GM/SAMPLING_AUDIT.md` | section |
| INV | `GM/PACKING_INVESTIGATION.md` | section |
| PN | `GM/PACKING_PLAN_NOTES.md` | section |
| PP | `GM/PACKING_PLAN.md` | section |
| VD | `dev/validator/DECISIONS.md` (stays) | ruling |
| HO | `dev/archive/handoff_2026-12-05_pre-consolidation.md` | line |
| PH | `dev/archive/consolidation_2026-12-05/PROCESS_HANDOFF.md` | section |
| survey NN | `dev/archive/consolidation_2026-12-05/survey/NN_*.md` | section |

---

# Part A. Open questions for the maintainer

Each question says what is asked, the background, the options, what was recommended and by whom, what happens if it
is not answered, and what it would cost to change the answer later. They are ordered by when an answer is needed.

Process questions (how much process a change gets, how firm and tentative answers are recorded, what agents read)
are in `10_PROCESS.md`, not here.

## A.1 Before the next slice

The next slices are a small one on `UniformTuckerTensorTrain.from_t3`, then the "seed route" for `c` (both described
in `07_REMAINING_PART1.md`), then P17. By Nick's instruction none starts before the new process exists (PH §0).

### A1. Where the corewise sampling operations live (the sampling audit's decision 3)

**The question.** Should the corewise sampling operations stay methods of the tensor classes that take a plain pair of
core tuples, or become operations on tangent vectors of the corewise geometry?

**Background.** "Corewise" means treating a tensor's cores, the Tucker cores `B` and the tensor-train cores `G`, as
plain Euclidean coordinates; the geometry object for this is `COREWISE`. The corewise sampling operations are, for
each kind (`probe`, `apply`, `entries`): the forward derivative `*_corewise_tangent` (computes `J ẋ`, the change of the
sampled output for a change `ẋ` of the cores), the transpose `*_corewise_transpose` (computes `Jᵀ c` for a data-space
vector `c`), and the second-order transpose `*_corewise_hessian` (the derivative of `Jᵀ c` along `ẋ`). They exist as
backend functions (`t3_probe_corewise_tangent`, ..., `ut3_*` twins) and as frontend methods of `TuckerTensorTrain` and
`UniformTuckerTensorTrain`. Since P16 the corewise geometry's base point is the tensor itself, so its tangent space
is the space of core pairs. The library therefore reaches these operations two ways: (i) the methods, taking raw core
pairs, as you ruled on 2026-11-20 (P1P O-49: "Although the arrays are the same, the meaning is different"); (ii)
through `T3Tangent` operations at the four-store frame `COREWISE.frame(x) = (B, G, G, G)` built by
`t3_corewise_frame`. `fitting.LocalModel` on `COREWISE` runs its queries on the point `(B, G)`; only its tangents sit
at that four-store frame.

**Options** (AUD §4.3).

- *Stay as methods with raw pairs* (today). Nothing moves. Your O-49 ruling stands.
- *Make them tangent operations of `COREWISE`*, taking a `T3Tangent` at the corewise frame. About 12 frontend methods
  move; the backend is unchanged; reverses O-49.
- *Your proposal of 2026-11-21* ("a proposal, not a decision", LOG 1283): separate sampling functions by the object
  they act on and by whether they depend on the objective; forwards and transposes stay methods, the Hessians become
  functions in `t3toolbox.fitting` (6 frontend methods move, and `inner_product_corewise_hessian` with them for
  consistency).
- *Claude's variant*: the Hessians stay methods (perhaps renamed, A2); only what depends on an objective lives in the
  fitting layer.

**What speaks for what.** Your own refinement (2026-11-21) made the dividing line "whether it depends on the objective
function". Checked since: `*_corewise_hessian(x, ww, c, ẋ)` is the second derivative of `φ_c(x) = <c, z(x)>` and
depends on no objective (agrees with a difference quotient of the transpose to 5e-9, survey 13 §5A). By that line
they are objective-free, like the transposes, and nothing moves. The geometry's curvature members
(`curvature_precompute`, `tangential_curvature`) follow whatever is decided here.

**Recommended.** The audit (an agent) recommended, as its "minimal and principled" combination, keeping them as
methods; the orchestrator agreed, suggesting the problem may be only the name (A2).

**Also hangs on this.** The old plan's last step was "`t3_corewise_frame` deleted if unused, after the maintainer is
consulted". It is used today (`manifold.py`, `uniform_manifold.py`, `fitting.py`); its fate follows this answer and was
left "after P19".

**If unanswered.** They stay methods with raw pairs, and P19 documents them that way.

**Cost of changing later.** Before release: moving a few unreleased frontend methods. After release: a breaking
change. Deciding before P17 keeps the examples and pages to one rewrite (the audit's advice).

### A2. The name "Hessian" (the sampling audit's decision 4)

**The question.** Should the corewise second-order transposes keep the word "Hessian" in their names?

**Background.** Twelve names on the branch (`t3_probe_corewise_hessian`, `ut3_apply_corewise_hessian`, ..., and the
frontend methods `probe_corewise_hessian`, ...) and two released ones (`t3_inner_product_corewise_hessian`,
`ut3_inner_product_corewise_hessian`, released in 2026.3.0) compute `d(J(x)ᵀ c)[ẋ]`, the second derivative of
`φ_c(x) = <c, z(x)>`. "Hessian" suggests the Hessian of an objective; these depend on none. The plan's prose already
calls them "second-order transposes".

**Options.** Keep the name with a docstring that leads with `φ_c`; `*_corewise_transpose_tangent` (fits the `_tangent`
stem you chose for the forward derivative, O-48); `*_corewise_second_adjoint`; `*_corewise_transpose_derivative`
(Claude's earlier candidate). The audit: rename both families or neither; the released pair needs a deprecation.

**Already settled parts of decision 4.** The data argument is `c` (DMP Q2). The dual-jet converters are now per kind
(`probe_jet_to_dual_jet`, ...), public in the backend and private in the frontend (DMP Q9), so the question "do
`jet_to_dual_jet` and `dual_jet_to_jet` stay public" is overtaken, unless you want to reopen it.

**Recommended.** No choice was recommended. The orchestrator's view: the problem may be only the name.

**If unanswered.** The names stay.

**Cost of changing later.** Low now: the seed-route slice (A3) rewrites the six wrappers of these functions anyway.
After the release, every renamed name needs a deprecation.

### A3. The seed route for `c`: the points left for its plan

**Background.** A transpose's or second-order transpose's `c` is a vector of the data space `Y`. Today 18 backend
wrappers hand it to the engine (the one function `sampling_variables` that computes every sampled quantity) in the
`Jp` slot (12 wrappers) or the `r` slot (6 wrappers), whose type is the dual space `Y*`. The numbers are right only
because no weight is passed; with a weight the result would be `Jᵀ M c` instead of `Jᵀ c` (`M` the data metric). You
ruled (VD 17, 2026-12-03): "enter at the right type": `c` enters as the engine's seed. You agreed to a slice for it
after K7 and before P17 (KD 145). Its plan phase needs:

1. **All 18 together, or separately?** Your words: "No strong preference about whether to move together or
   separately; weak lean to move together."
2. **The six doctests and two examples that pass a `Jp` or a `z` where a `c` is due** (the doctests of
   `tv_probe_transpose`, `t3_probe_corewise_transpose`, `t3_probe_corewise_hessian` and their apply twins;
   `examples/fit_hilbert_from_apply_derivatives.py` and its `_flat` variant). Your words: "I will decide that with the
   orchestrator when we get to it." The orchestrator's proposal (VD round 5): pass them through the data metric with
   no weights.
3. **Afterwards, is holding a `c` in the `Jp` slot refused, or kept as a documented linear route?** No recommendation.
4. **Names**: the engine's public seed entry that carries the tangent stack `K` (today only a private node does), and a
   public way to turn a forward-order `c` into the engine's stored order (today the private `jets._flipped`).

**If unanswered.** The slice's plan proposes answers and brings them to you before building.

**Cost of changing later.** Low before the release (unreleased internals), except the doctests and examples, which
users read.

### A4. The decisions nobody discussed

**The question.** How should the K-arc decisions you never reviewed be treated?

**Background.** The packing arc's process, in your words (2026-11-25): the orchestrator "logs all decisions, and then
after the entire arc is complete, discusses it with me." On resuming (2026-11-30) you said "The decisions are fine,"
which covered entries 1 to 41. From entry 42 on you ruled in your own words on about 35 entries (all quoted in Part C
where they stand). The other entries of 42 to 188 were never put to you. The end-of-arc discussion became a process
discussion (KD 195) and moved to another session (KD 204). One M-arc entry (MD 13 (f), a wording fix) was also never
put to you. Most of these entries are test mechanics, message wording, approvals of parts, and agent replacements;
the ones that changed public behaviour or set a library-wide rule are in Part B and in A6.

**Options.** (a) Treat this document as the record: what is not quoted as yours is the orchestrator's or an agent's,
revisable without ceremony; look only at Part B and A6. (b) Go through the log entry by entry. (c) Declare every
orchestrator entry non-binding and let the simplification pass revisit what it meets.

**Recommended** (this document's writer): (a), with (c) as its consequence. Part B already lifts out the entries that
matter.

**If unanswered.** (a) holds by default.

**Cost.** None.

### A5. The side branches, and two that were never pushed

**Background.** Every side branch has been squashed into `graded-messages`. Still on the remote: `k1-wip`, `k3-wip` to
`k7-wip`, `corewise-mask`, `allclose-fix`, `carried-frame`, `padding-gaps`, `randn-padding`, `randn-keyword`,
`padding-ab`, `howdoi-docs`, `validator-plan`; and two older unrelated ones, `optimization-layer-value-typed` and
`origin/review-2026-08-22`. Two branches, `p16-wip` and `m2-wip`, were never pushed. During this consolidation all
fifteen side branches, those two included, were kept under local tags `archive/<name>` (for example
`archive/p16-wip`), so no part-by-part history is lost locally (survey 27 §5 feared otherwise; the tags settle it).

**The question.** Delete the remote side branches, now that the local tags hold them? Push the `archive/*` tags to
the remote, so that the history is not only on the laptop?

**If unanswered.** Nothing is deleted; the tags stay local.

**Cost.** Deleting a remote branch loses only a remote copy of what the local tags and the squash commits hold.

## A.2 Before the documentation slice P19

### A6. Changes to released behaviour: confirm or reverse

**Background.** The refactor is breaking by your choice (ground rule 0.1). Most breaks follow from your decisions.
Some changes to what 2026.5.0 users see were made on the orchestrator's or an agent's judgement, and you may not know
of them. P19 writes the release and upgrade notes, so each needs a yes or a no before then. Reversing is cheapest
before P17 rewrites the examples.

**Made without you** (confirm or reverse):

| What 2026.5.0 did | What the branch does | Decided by | Source |
|---|---|---|---|
| Minibatch steps: the minibatch misfit as is, the regularizer scaled by `batch/n` | The minibatch misfit scaled by `n/batch`, the regularizer unscaled. The two objectives differ by the factor `n/batch` (same minimizer, gradients `n/batch` times larger); reported objective values change. `CLAUDE.md` still describes the old rule | orchestrator, settling a conflict between two plan texts; "the maintainer told", not asked | LOG 1133-1136; survey 12 §4 |
| A user-written geometry's `aligned_padded_frame` member returned two elements | It is expected to return four elements and take `timing`. You agreed the four-element design (INV §10.8 C5), but that user-written members break was only "told" to you ("unless he says otherwise"), with no answer recorded; they were already broken on the branch since P16 | plan; the break by orchestrator | KD 160, 161 |
| `flat_draw(problem, batch)` | `flat_draw(batch, batch_size)` | orchestrator (covered only by "The decisions are fine") | KD 22 |
| The same-frame guard of uniform tangents was documented as numerical, skipped under `unsafe()` and under a jax trace | A difference of rank masks, shape or mode size is now structural: refused in every mode. It also fixes the guard, which was wrong both ways since 2026.2.0. `docs/numerical_contracts.md` still states the old behaviour | reviewer's judgement, accepted by the orchestrator | KD 179, 180, 185 |
| An untied frame given to a shared geometry was used as is | Refused in safe mode, also by `newton_cg(start_frame=)` | orchestrator ("ruled in scope"; the reviewer had offered "backlog instead") | survey 12 §4 (P16 part 4a) |
| `x.entries(np.array([9, 4, 7]))` read a 1-d array as one point | Refused, naming `tuple(index)` | orchestrator, on an agent's recommendation | K3 design note O5; survey 19 §4 |
| `x.entries((True, 0, 1))` read the bool as 1 | Refused | orchestrator | KD 100 |
| A frame store given as a generator or a list of padded slices ran in some readers | Refused by container on both layers | orchestrator | KD 176 O2, 182 |
| `ut3_operations.pack_vectors` / `unpack_vectors` | Moved to `backend/packing.py`, parameter renamed `mode_sizes`, stricter refusals; gone from `ut3_operations` | plan (module name yours, PN 3a); details orchestrator | KD 87 |
| A ragged mode wider than its declared width was silently cut by the uniform backend | Refused (a fix) | orchestrator | KD 141 |
| `T3Variations.allclose` ignored different stack shapes | Raises, as its docstring says | implementer, beyond the order | KD 197 |
| `format_newton_iter` took a fourth argument `obj_unweighted` | Removed with no shim; an old positional call passes silently | orchestrator; you "accepted" (11-24) | MD 20 |

**For the record, no longer a change:** a stacked local model took one residual per stack element in 2026.5.0; P16
made it share one `y` across the stack ("a capability narrowing, accepted for P16"; orchestrator, LOG 1239-1242). This
was lifted in M2 (`y` carries `C`, the backend `LeastSquaresBatch` docstring), so the released behaviour is restored
and no upgrade line is owed. At most an end-to-end test of per-element `y` is owed.

**Your own decisions that change released behaviour** (for the record and the release notes; no question):
the whole fitting surface (the six model factories, `least_squares_problem`, the 24 `*_derivatives` methods,
`chunk_size` accepted and dropped until Part 2, `docs/chunking.md`); the entries index form (O2); the uniform layer
taking packed forms only (the layer rule); `residual=` renamed `c=` (DMP Q2); old positional probe-transpose calls not
guarded (P13); `UT3Frame.is_consistent` thresholded at `max(1, ‖T‖)` (P4); uniform `corewise_equal` comparing real
slots only (KD 190, "J1: Yes, compare real slots only"); `UT3Variations.randn` / `randn_like` zeroing their padding by
default (KD 212, "Medium confidence. Not precedent."); `UNIFORM_COREWISE.project(v)` no longer returning `v` itself, and
the uniform corewise `retract` and `UT3Tangent.to_ut3` returning zero padding (KD 200); `local_model(frame=F)` keeping
`F` (KD 199, medium confidence); the three `allclose` methods now as the 2026.2.0 notes said (KD 193); tensor `+`,
`-`, `sum_stack`, `squash_tails` and the TT orthogonalizations returning zero Tucker padding (KD 219); the adam warning
(KD 125).

**If unanswered.** Everything in the first table stays as built and P19 writes it into the notes.

### A7. Is the extension-surface question answered?

**Background.** `dev/OPEN_QUESTION_extension_surface.md` (opened 2026-08-21) asks what extension the fitting layer is
meant to support: the old open `SamplingKind` hierarchy cost much and nobody used it. The refactor's row 3.4 (TD;
your words 2026-11-16 02:22: "Agree with split. I have been wanting to do something like this for some time.") closed
the kind in the sampling layer and made the oracle (`LeastSquaresOracle`'s `query`) the extension point. The file
still reads as open, and `CLAUDE.md` lists it as one of the open questions. The project rule is that such a file is
archived only when resolved. One part stays open by your choice: forward-only probing (probe output for some modes
only), "Leave it off this arc. Nice to have not need to have."

**The question.** Is the question answered by row 3.4? If yes, the file gets a resolution banner and moves to the
archive, now or in P19 (the plan put it in P19).

**If unanswered.** It stays open in `dev/`; P19 does it as planned.

### A8. Three small questions left by the last session

1. **The tensor-addition case in the zeroing guidelines.** `docs/contributor/padding_zeroing_guidelines.md` gained a
   worked case "adding two tensors: zero" (KD 216) before your rule that the page gets no new cases or precedent
   without a strong stated reason (KD 218, firm). Keep the row, or remove it?
2. **A pointer in `CLAUDE.md` to `dev/OPEN_QUESTION_masking_mechanism.md`.** `CLAUDE.md` lists only the
   extension-surface question as open. Add the pointer now, or in P19 (when `CLAUDE.md` is brought in line)?
3. **A second validation run of the guidelines page.** The one run (an agent with no other context deciding nine cases
   from the page alone, KD 215) used an earlier version of the page. The page changed after it (KD 216: made and
   carried defined, cost against downstream use, the tensor-addition case, a borderline paragraph; KD 220: mechanism
   neutral). The page as it stands was never validated. You were offered a second run; you may not want one, given
   your point that matching our answers trades variance for bias.
   The run also named two smaller gaps. One went into the page (slots that are real in an input and padding in a
   smaller result are "made", KD 216); the other did not: which operand's frame to hand back when two frames are
   numerically equal but distinct objects (today the uniform tangent `+` and `-` keep the first operand's frame,
   padding included, `t3toolbox/uniform_manifold.py:275`). By KD 218 it enters the page only with a strong reason;
   say whether it has one.

**If unanswered.** The row stays; `CLAUDE.md` is updated in P19; no second run.

### A9. Conventions the P19 notes will need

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

### A10. What goes into the "reference" tier

**Background.** You ruled (VD 16) that the dense reference module `backend/sampling_definitions.py` stays public, in a
tier of its own, "reference": "This tier also becomes a place where [we] may add other reference code later." Open:
do `dense_probe`, `dense_apply` and `dense_entries` (public "in the same spirit", TD 9.7) move into it too? The
orchestrator advised creating the tier before P19 writes the sampling-variables page.

**If unanswered.** The tier is created with the module alone.

## A.3 Before the matcher arc (and the bug fixes after Part 1)

The matcher is a planned tool that checks every argument's shape against the pattern written in its signature comment
(`dev/validator/`); its arc comes after Part 1. The bug fixes promoted from the "How do I" project come after Part 1
and before it.

### A11. Automatic gauge checking: is it part of the matcher arc?

**Background.** You describe the matcher arc as including "automatic checking of gauge correctness for much of the
library" (as relayed to this consolidation). The plan as written adds no automatic gauge check (survey 25 §3.8).
Numerical gauge correctness (do the variations satisfy the gauge conditions, `D_i V_iᵀ = 0` and the `L`/`H`
condition?) stays as today: checked in the frontend's safe mode at `MANIFOLD.inner` and `norm`, no backend guarantee.
The matcher is structural only. The planned arrow lint ("duality lint") enforces the arrow orientation, which matches
the gauge conditions, but deliberately excludes the gauge code itself (10 contractions in `fv_operations.py`,
`tv_operations.py`, `utv_operations.py`) until a "form rule" exists, which would need types for 52 untyped
intermediate arrays.

**The question.** Should the matcher arc deliver gauge checking? If so, which: structural (the arrow lint extended
to the gauge code, the form rule designed), or numerical (gauge residuals checked in more places)?

**If unanswered.** The arc is built as planned, without it.

### A12. "Every public backend function calls the matcher" against "checkers are checkers, not guarantees"

**Background.** Your ruling (VD 2, 2026-12-03): every backend function in the public interface calls the matcher,
"minor exceptions can be granted on a case-by-case basis", because "this checker obviates the main reasons against
backend checking". It revises, for structural checks only, your 2026-11-16 rule "We make no checking guarantees about
backend functions" (the numerical side stands: no safe mode in the backend). Two texts of the packing arc state the
opposite and are not mentioned in the matcher plan: `backend/packing.py` (lines 60, 560, 601) "The checkers are
checkers, not guarantees: no backend function calls them but `LeastSquaresBatch.check`", and `_check_stacks` in
`sampling_variables.py` "A removable check, pending O-18". O-18 (yours) says the engine checks what it needs to run and
nothing more. The scale is 440 functions in backend `__all__` lists. Your later concern about proportion (the
"Proportion over rule-following" note) bears on it.

**The question.** Confirm ruling 2 at full scale, or narrow it (the plan's first recommendation was about 70 functions
of the algebra backend)? And should the matcher check the engine's entry beyond O-18?

**A related detail for the arc's design.** The refactor pins every refusal's words before the first `;` and tests
them (374 pinned sites); the matcher plan pins the first line of a multi-line message. Your ruling 8 allows changing
reviewed messages if better ones exist; the arc picks one convention. Likewise, the refactor specifies and tests the
order of its checks (container before kind, count before members, structural before packing); whether a generic
matcher reproduces that order is not discussed (`08_ROADMAP.md` §2c, tension 5).

**If unanswered.** The plan proceeds as ruled; the packing texts are rewritten in the arc.

### A13. Which silent wrong answers are fixed first

**Background.** You ruled (2026-12-04, as recorded in `dev/howdoi/LIBRARY_FINDINGS.md`) that silent wrong answers and a
few high-priority findings are fixed after Part 1, before the matcher arc, the rest after Part 2. Which findings count
as "silent wrong answers" was the orchestrator's classification. Arguable exclusions: item 103 (a uniform twin silently
averaging slices of different real widths) and item 115 (a constructor silently combining a frame with variations from
another frame). Two findings wait for your call:

- **Item 29.** `COREWISE.retract` applied to a manifold tangent returns a wrong point silently (more than 10 times the
  step; about 480 times at a minimal frame); `MANIFOLD.retract` on a corewise vector raises only in safe mode. You:
  "this is an unusual operation; undecided ... Look into it later." Options: allow with a warning, raise, other.
- **Item 120.** `tv_align_padded_frame`'s docstring says "gauged or not", but its result depends on the representative.
  Fix the docstring, or gauge the input? (The optimizer loop feeds it projected input, so it is unaffected.)

Also: the four `zip` truncations on raw backend tuples (`t3_apply` with a short `tt_cores`, and three more;
`08_ROADMAP.md` §1b), which the matcher plan leaves to the matcher arc, and, in the same table, the engine accepting a
raw point whose cores' ranks disagree (it broadcasts and returns a number), which P12a's notes also leave to that
arc. Fix them with the set after Part 1, or leave them to the arc?

**If unanswered.** The classification stands; items 29 and 120 wait; the raw-tuple cases go to the matcher arc.

## A.4 Before Part 2

### A14. The masking mechanism: multiply or select

**The question.** To keep the padding of a uniform object out of a result, code can multiply by the mask (`x * m`) or
select with it (`where(m, x, 0)`). The library does both. Which should it be, and where?

**Background.** In the uniform layer the cores are padded to common sizes, and boolean masks mark the real slots;
the rest is padding, and what sits there is "junk". Most of the uniform layer multiplies, through three functions
almost everything calls (`ut3_masking.ut3_apply_masks`, `ufv_masking.ufv_apply_frame_masks`,
`ufv_masking.ufv_apply_variations_masks`). Since `0 * nan = nan`, the documented contract
(`docs/uniform_equivalence_contract.md`) is that core padding is finite. Since K5 (2026-12-04) the sampling layer
selects: the engine, the fitting oracle's own sums, `ut3_unscale_coordinates`; since then also the masked corewise
functions, `utv_corewise_inner` (KD 190, your "J2: Option B"), the corewise geometry's `retract` and `project`, and
`utv_to_ut3`. Masks are host numpy booleans (static structure; a jit cache key by value).

The selection rule came from the packing plan (PN §13.5): you "accepted in principle, pending a check for hidden
issues"; after the orchestrator's check it was recorded as "ruled". On 2026-12-05 you said: "This derives from an
ancient research version of this code, from years ago, where the masks were float arrays. The advantage of that was it
provided a unified mechanism for masking and weighting, and that it allowed for masks to be traced device arrays so
rank changes could happen without recompiling, as long as the supercore shapes remained constant. ... we went with
host boolean masks, for a variety of reasons. We are considering resurrecting the idea of rank changes without
recompiles in the performance arc Part 2, perhaps in a limited sense. The selection rule from K5 cuts against the main
way masking has been done for a long time. That said, it does deal with nans correctly." And: "This requires further
thought."

**Options.**

- *Multiply everywhere*, with the finite-padding contract. For: the long-standing mechanism; unifies masking with
  weighting (both at once would be roughly `where(m != 0, x * m, 0)` under selection); objects the library makes have
  zero padding, so failures concern hand-built arrays or an upstream bug. The sampling layer would be converted back.
- *Select everywhere*. For: with `nan` or `inf` in a core's padding about forty public calls fail today under the
  product (they return `nan`, raise `LinAlgError`, or flip a verdict: `x.allclose(x)`, the same-frame guards, `norm`,
  `t3svd`, the orthogonalizations, ...; `dev/archive/consolidation_2026-12-05/zeroing_validation/LIBRARY_SURVEY.md`
  R3 to R6). A 16-line scratch patch switching the three functions fixed all but two measured cases (`ut3_sum_stack`,
  the tied `utv_to_ut3`, about a line each); it was not run against the suite. Selection does not need host masks (a
  `where` takes a traced boolean or a float mask), so it does not by itself rule out traced masks.
- *The present split*: the sampling layer selects, the rest multiplies.

**Neutral facts.** With finite padding both give the same real values, except the sign of a zero (`-3.0 * 0 = -0.0`;
selection gives `+0.0`). Cost is one elementwise pass either way. Under autodiff, selecting a product
(`where(m, x * y, 0)`) gives a `nan` gradient when unselected slots hold `nan`; selecting each operand first does not.

**What it touches.** Part 2's traced masks (A15); the weighted layer, if masking and weighting are unified again; the
finite-padding contract; `docs/contributor/padding_zeroing_guidelines.md` is silent on it by your instruction.

**Recommended.** Nothing; the orchestrator laid out the evidence.

**If unanswered.** Frozen as is: new code uses the mechanism its module already uses, nothing is converted between
the two as a side effect, and fixes go through the existing mask functions (as fixes A and B did, KD 222). P19
documents the split.

**Cost of changing later.** Switching the three functions is small in code; the cost is a run of every uniform test,
a check of jax, and the contract pages.

### A15. The Part 2 design decisions

Part 2 changes how things are computed, not a number. `08_ROADMAP.md` describes it as work; the questions below are
yours to settle in its design sitting. Until answered, Part 1's behaviour stays.

| # | Question | What is known | Source |
|---|---|---|---|
| 1 | On the uniform layout, run the per-site steps one site at a time or all sites at once, and which is the default? | Part 1 does one at a time (your "Let's do the xmap style one (less memory) temporarily. This must be revisited in Part 2.") | TD 5.3, O-19 |
| 2 | The contraction order inside one term: per term function or per use (you: "unclear"); the form of the plan's field; helper functions ("need a design phase") | The engine measured 2 to 6 times slower than the old kernels at scale, because numpy's pairwise path contracts the carried jet with the core first; with that fixed, 2 to 3 times faster. Your criterion (paraphrased): overhead on small problems acceptable, a limit at scale not. An expected-failure test marks it | TD 5.5; LOG 43-48 |
| 3 | Defaults: the default plan, what a model holds between calls, which phases are compiled, which minibatch draws ship | | TD 7.2 |
| 4 | Where the plan lives: the local model, a solver parameter, or the oracle | RD 3 put it in `LocalModel` against your own reservation that the plan "is conceptually a solver parameter"; reopened | TD 7.3; RD 3 |
| 5 | Padded samples for the entries kind | A 0/1 mask accepted with your reservation ("gives me pause"); revisit if an index value that gathers a zero column turns up | TD 7.5; RD 2 |
| 6 | Automatic sizing of chunks, the names of the sizing helpers, a "measure" policy | Sizing by compiling costs compiles T3Polynomial avoids | TD 7.6 |
| 7 | Sharding and device placement; sharded fitting: `newton_cg` only? a `mesh=` argument? an `axis_name` threaded into the two reductions over samples? | The three leanings in `dev/sharded_fitting_plan.md` are Claude's, written for deleted code | TD 7.7; survey 26 O-26 |
| 8 | Trial-point policies: you decided three options with default (b) (retract and orthogonalize at every trial, value through the centers); Part 1 runs (a). Name and values of the option | Default (b) rests on an unmeasured estimate that an adjoint pass costs about a forward pass | TD 4.3; RD 66 |
| 9 | The name of the setting that chooses scan or loop for products of full jets (`over_orders` in Part 1) | | TD 2.9 |
| 10 | Your condition on order 0: "Do it only if order 0 loses no performance" | Never measured at scale; at example size the engine is about 2 times slower (overhead). The benchmark against 2026.5.0 owes it | TD 2.7 |
| 11 | The engine option to skip its input masking: its name, and whether it is part of a Plan object | You: "Not certain, let's deal with it when we get there." | PN 2; INV §10.9 O1 |
| 12 | Several MC-SGD steps in one compiled program | "Wanted eventually, not in this arc"; nothing may block it | TD 8.3; RD 85 |
| 13 | Traced masks, so that ranks can change without recompiling | Your idea, "Look for a clean way that does not re-architect"; tied to A14 | `dev/howdoi/IDEA_traced_masks_for_part2.md` |
| 14 | Whether the house rule "no `optimize` argument to `einsum` on jax" needs a caveat | The dense reference passes `optimize='greedy'` on jax (the floor's jax hangs otherwise) | TD "Carried to Part 2" item 7 |

## A.5 No deadline

### A16. The default trust-region radius ties with CG's first step

The default Gauss-Newton trust-region radius equals, bitwise, the length of CG's first step, so the first row's
boundary verdict, and with it the whole trajectory, depends on the BLAS library and on eager versus jit. Option 1 was
done (tests moved off the tie). Option 2, a default that cannot tie (for example twice the Cauchy length), changes
every default Gauss-Newton trust-region run and needs its own slice, benchmarks on the Darcy ladders and a changelog
line; an agent recommended it as a decision after the release, with a benchmark. Option 3 (a tolerance) was rejected
by the agent. Your answer is not recorded. If unanswered: as is. (Survey 26 O-1; HO 19-22.)

### A17. Which Newton mode a continuation level starts in

Should a level of rank continuation start in Gauss-Newton or exact-Hessian mode by default? You lean exact with the
warm start. Data: from the library's start the switch beat both pure modes (223 Newton steps against exact 267 and
Gauss-Newton 1,625); from the aligned start exact took 231 against the switch's 303, mostly at level 4; at 20 x 1000
they were even. The fitting layer has been rewritten since, so the experiments need re-running. If unanswered: as is.
(Survey 26 O-8.)

### A18. `T3Frame.to_t3` reads the right cores, the refactor the left

`T3Frame.to_t3` builds the tensor from the down and right stores `(D, R)`; the refactor treats `(D, L)` as the
authoritative base point (RD 7, "noted for the maintainer; no change is proposed"). The two agree for a consistent
frame and differ for an inconsistent one. Leave it, or switch to `(D, L)`? If unanswered: as is.

### A19. A guard on reciprocal weights

`T3Weights.reciprocal()` computes `1/w` on every edge; the uniform versions guard only the padding. Candidates:
`1/max(eps, σ)` (your recollection of the intended form), `1/sqrt(σ² + eps²)`, or the Tikhonov form `σ/(σ² + eps²)`
(exists as `linalg.filtered_reciprocal`, but makes a metric singular). You: "record it as an open design question for
now"; it belongs with a revisit of the Grasedyck–Kramer ideas. If unanswered: as is.

### A20. CI's documentation step stops at the first failing page

`.github/workflows/tests.yaml` runs `python -m doctest` over all documentation pages in one call, which stops at the
first failing file and hides later failures. The local gate runs each page alone since K1 (KD 57), when a red page
hid another for two parts; CI was left "for the maintainer's attention after the arc". Change CI the same way? A few
lines. If unanswered: as is. (The work item is `07_REMAINING_PART1.md`, section 7.5, item 34.)

### A21. The Claude document that mirrored the design folder

A Claude Docs document mirrored the design notes (tabs such as "Target decisions" and "Sample variables", and 28
variable diagrams that exist nowhere else but in `scripts/variable_diagrams_gen.py`). It was abandoned on 2026-11-19
("far behind ... do not read it for the state") and never reconciled. Retire it (with a note saying so), or rebuild
it? And should P19 reuse the diagram generator? Recommended (this writer): retire it; keep the generator for P19. If
unanswered: it stays, stale. (Survey 08 §5 items 9, 10.)

### A22. Four readings of yours that were never confirmed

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

### A23. A public junk-in checker, and the `project` alternative

**The question.** Should the library offer backend users a public "junk-in" checker for uniform functions they write
themselves? And is the junk-rule survey's alternative for `UNIFORM_COREWISE.project` dropped?

**Background.** In the uniform layer, cores and data are padded to common sizes and boolean masks mark the real
slots; whatever sits in the rest (the padding) is "junk". A junk-in check puts junk into an input's padding and checks
that no real value of the output depends on it; the library's tests do this for the library (`tests/_hostile.py`,
`tests/test_junk_coverage.py`). K7's reviewer suggested a public version for backend users, but proposed keeping the
helpers test-only (a public one is new library surface: a name, a signature, documentation) and recording it as
deferred "for the maintainer"; you were never asked (`GM/implementation/k7/REVIEWER_PRENOTES.md` §6, question 5).
Also never put to you: the junk-rule survey's alternative for `UNIFORM_COREWISE.project`, which on the corewise
geometry hands back the tangent it is given: return the whole tangent as given, and fix the padding leak in `retract`
only (`GM/implementation/JUNK_RULE_SURVEY.md`, finding 2). KD 191 and 203 took another route: `project` zeroes the
padding of the variations it returns and keeps the given frame.

**Options.** For the checker: build it (public and documented), or drop it (the helpers stay test-only). For the
alternative: drop it (KD 191 and 203 stand), or reopen it.

**If unanswered.** Neither is built or reopened; both stay in `08_ROADMAP.md` §5e item 38. (Survey 21, items 26, 30.)

### A24. Mirrored gauges (how-do-I findings 106, 116 to 119, 121)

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

# Part B. Decisions to revisit

Each entry: what was decided, where, what it led to, why it is flagged, what revisiting involves. Nothing here is
judged; it is laid out. The changes to released behaviour made without the maintainer are in A6 and not repeated.

## B.1 Tentative words recorded as a firm ruling

| His words | What the record made of them | Where | What it led to | Revisiting |
|---|---|---|---|---|
| "I lean towards option C. For the union, we can spell out the exact type in the function signature. The reader will not need to go searching for the definition." (2026-12-01) | "Ruled by the maintainer, no alias"; then Claude's reading of "exact" (each site writes the type that is exactly true of its object) and Claude's scope rule; later quoted as "the maintainer's rule: the type written is exactly true" (KD 157) and "the maintainer's ruling: a signature states the exact type" (K2 handover) | KD 92, 157, 158 | Long annotations such as `typ.Union[NDArray, numbers.Number]` on public checkers. (The long exact type of the ragged entries index was then approved in your words: "Long is fine", KD 103, 109) | Decide whether "spell out" means only "no alias for a plain union" or "the most exact type". The `typ.Any` audit at the start of the matcher arc is the natural place |
| "accepted in principle, pending a check for hidden issues" (2026-11-25), on masking by selection | Recorded "ruled: masking by selection, as the engine's one mechanism" after the orchestrator's own check | PN §13.5 | Selection in the engine (K5) and in later fixes, against the library's product masking | Now A14 |
| "leaning towards" a full weight of size 1 on the sample axes `W` (2026-11-25) | "Ruled" | PN §13.7 | Brought back a size-1 meaning that the two-weight design had just removed ("no size-1 axes"); forced a rule that the modes of a probe object agree except at the edge (critic r3 S4) | Keep; or allow size 1 only on `C` and pay `y`'s memory for a constant weight |
| "I'm ambivalent regarding lens. Let's go with it." (2026-11-16) | The `GroupLengths(P, W, K, C)` record passed at every `jet_contract` call | TD 5.4 | 67 occurrences in the library | Low cost to keep; revisit only if it gets in the way |
| "I'm ambivalent ... let's go with your recommendation" (2026-11-20) | The zero tilde names (`xi_tilde`, `mu_tilde`, their dots) left off the apply and entries graphs | P9a; survey 11 §4 | Defines the names of a kind for the P19 page | Easy to switch |
| "I lean towards adding a public unpack. But I could be convinced otherwise", then "Ok sounds good. Agree to add it." (2026-12-02) | A public `unpack()` on the frontend batch | KD 120, 121 | Built | Ended in agreement; listed because the first answer was a lean |
| "left as it is for now; a known pun" (2026-11-24) | The tangent transposes return an element of `X*` (an ungauged cotangent) in a `T3Tangent` container | MD 25 | Built so | Correctly labelled tentative; listed so it is not treated as settled |
| "Oracle is ok ... I have not thought of anything better" (2026-11-16) | The name `Oracle` (now `LeastSquaresOracle`, a top-level export) | RD 70, 75 | Public name | Rename freely before the release if a better name appears |
| "I think so" (2026-11-15), on the base point's arrows | Recorded as your convention, with Claude's wording of the exception | RD 32, 34; TD 9.5 | The matcher plan's ruling 10 says plain cores have no convention | Now A9 |
| Your words on a uniform batch remembering its shape ("I like the idea of having the uniform batch remember its shape in the frontend with a frozen dataclass. The name LeastSquaresBatch seems too specific though.") | Recorded "too strongly as a rejection" (PN §3c); caught by the critic; restored in PN §6 | PN §3c, §6 | The opposite case: a view recorded as a rejection | Done; an example of the hazard |

Correctly labelled as weak and not to be quoted as binding (they are in Part C with their labels): the engine's
`'w'` echo left a zeroed copy and a held variable cleaned ("the preference is weak, and the decision may be reversed
later with little fanfare", KD 199); the local model keeping a caller's frame ("not so confident in it as to make it a
hard rule", KD 199); `model.batch` left ("a lean, not a rule", KD 205); the `zero_padding` keyword's scope ("Medium
confidence. Not precedent.", KD 212).

## B.2 Calls by the orchestrator or an agent on something that reads like the maintainer's

### Behaviour and contracts

| Decision | Who | Where | What it led to | Why flagged; what revisiting involves |
|---|---|---|---|---|
| One exception rule for the sampling layer: a wrong container is a `TypeError`; a wrong count, shape, size or dtype a `ValueError` | orchestrator | KD 53, 78, 85 (c) | Refusal tables of 150 to 388 rows per slice, each message tested | A library-wide convention set without you; the matcher arc may replace it |
| The optimizers carry the accepted trial's point-route objective value; the history reports point-route values while the stopping floor and display use the frame route | orchestrator (the reviewer: "your call rather than the maintainer's") | P16 part 2; LOG 1188-1196 | Two objective values per point; broke two float32 tests, one on CI | Optimizer acceptance semantics; revisit if the two routes confuse users |
| A result "may be the input itself or a view of it" when there is nothing to apply (metrics, converters, `prepare_*` data) | orchestrator | KD 48, 60, 67 | Documented aliasing | An API contract on aliasing set below you |
| A residual with a tangent stack goes through a second `JtJp` route from a held `Jp`; holding any vector of `Jp`'s shape as `Jp` gives `Jᵀ(weight² c)` | agent's option, orchestrator's ruling | P12 ruling 1 | Widened what "held" means; the type hazard A3 removes | Being undone by the seed route |
| A `Vc` (Tucker center) given to apply or entries is read by nothing and accepted silently | orchestrator | P9a ruling 3 | Silent acceptance of unused structural input | Worth a look in the matcher arc |
| Masks read as host booleans, so 0/1 float or integer masks keep running | agent (closer), accepted | KD 149 | Widened the documented boolean-mask contract; later pinned by a test | Decide whether float masks are supported (relevant to A14) |
| The engine's `'w'` echo keeps the sample's own dtype, unlike every other output | agent | K5 D2 | An exception easy to lose | Low |
| Uniform twins select padding where the library multiplies (P4, 2026-11-17), the first selection in the library | agent | P4 response r1 #5 | The start of the split now in A14 | Now A14 |
| The probe helpers' data checkers require a ragged sample even for apply and entries, where only `W` is read | agent ("the module's one rule, not a necessity") | K2 D9 | Refuses a valid input for uniformity | Relax in the matcher arc if wanted |
| The data metric takes a residual with the tangent stack `K` (`probe_data_metric`'s `r: F+W+[K]+C+(Ni,)`, `backend/jets.py:941`; apply and entries alike), reversing your answer Q3 of 2026-11-22 ("`r` without `K` (raises by rank)") | agents, in the packing plan's §2.3 signatures; covered only by the sign-off of 2026-11-25 | PP §2.3; DMP §3, §8 Q3 | A `K`-stacked `r` is weighted where it used to raise; `02_GLOSSARY.md` said "never `K`" (corrected 2026-12-06 to state the code) | Record it as decided, or restore the refusal; keep the glossary entry in line with the answer |

### Names, signatures and types

| Decision | Who | Where | Why flagged |
|---|---|---|---|
| New public backend name `check_coordinate_scales` | orchestrator ("to be recorded for the maintainer") | P3 | A new public name is yours (plan §12); no record you were told |
| `LeastSquaresBatch`'s fields after `y` keyword-only, by a hand-written `__init__` | agent | K1 D2 | Public constructor shape |
| `t3toolbox.fitting` re-exports six new names in place of four old | agent, confirmed by orchestrator | K1 D4 | A public frontend name the plan did not list |
| `apply_rescale_coordinates` keeps `order` and returns `y` as given; the reviewer: "yours if you prefer it" | orchestrator | KD 161 O3 | Decided without you |
| The typing vocabulary of the comments (a corewise point is `X`; the frame, `Vc` and `ω` named by role; the engine's `Type` column) | orchestrator, agents | MD 25 | Vocabulary decided without you; you left only the `T3Tangent` pun open |
| The matcher's pattern language has no anonymous `...` group | orchestrator, answering your question | VD round 1 | A language choice not put to you as a choice |
| `jet_contract` called with one record per node rather than one per computation (amends the plan) | orchestrator | P5 ruling 2 | Plan rule amended below you |

### Readings of your rows that were never confirmed (low stakes)

Row 3.1 closed by row 9.6 ("Claude's reading of his decision"); row 6.6's reach (the merged plain-and-jetted function
applied to apply, entries, the transposes, `T3Tangent` and the uniform twins: "Claude's reading"); row 6.7's zero
block (gets the floor weight, no special case); the consequence of O1.4 that the engine need not mask the sample
(later overtaken by selection); the readout of a third full jet under `'scan'` (P1, routed to you by the reviewer,
decided by Claude). Each is built and consistent with what followed. The four left as questions are in A22.

### Tests, evidence and documentation scope

| Decision | Who | Where | Why flagged |
|---|---|---|---|
| Three test floors lowered (100 to 60 twice, 400 to 150) | orchestrator | KD 8, 18 | A lowered assertion; logged, as such changes should be |
| A test bound moved from 9 to 17 at a new seed, not logged at the time | agent, accepted | M2 CI fix; disclosed 2026-11-24 | Disclosed late |
| The comparison with the released kernels dropped from the suite (moved to Part 2's benchmark) | unclear | K0 §4 (a) | Part 1 has no comparison with the release at all |
| P10's tests depart from the signed plan's letter (a covering design instead of the full product) | orchestrator | P10 | Recorded as a departure, not put to you |
| The hygiene test's negative control patches three private masking points | orchestrator | K0 §8.2 | Ties a test to private internals |
| `sampling_definitions._einsum` passes `optimize='greedy'` on jax, against the house rule | orchestrator ("minor") | P4b | An exception to a stated style rule; now in A15 row 14 |
| The "How do I" pages leave out sampling, jets, fitting, packing and `jax.grad` | unclear (a "session rule" in a file not in the repository) | survey 24 §4 | Shaped every page's scope; source unknown |
| Consistency-pass items not applied "by ruling" (A-T1, A-T4, A-D1 to A-D4) | unclear | survey 24 §4 | Ruler unrecorded |

### Designs recorded as "agreed" in the backlog

- **Re-gauging for corewise optimization** (an option with a period and two modes, `'orthogonalize'` and
  `'balance'`): recorded as agreed on 2026-11-20 in a backlog entry (HO 417-427). A whole design; treat it as a
  proposal when its time comes.
- **RD 1's "consequences accepted"** (block sizes leave the plan; padded samples are zero vectors; the pad helper on
  the kind; sharding is the user placing the chunk axis) and **RD 8's plan vocabulary** (`SamplePlan`, `SampleScan`,
  `scan_sites`, `chunk`, `unchunk`): Claude's proposals recorded "not objected to". Part 2 should treat them as
  proposals.

## B.3 Rules read too literally or widened without anyone saying so

### The padding rule

This is the chief case. In the uniform layer the cores are padded and masks mark the real slots; "junk" is whatever
sits in the padding. The question is what a function may assume about the padding of its inputs and what it promises
about the padding of its outputs.

**History.**

| Date | Statement | Who | Source |
|---|---|---|---|
| before the refactor | Core padding is junk; "an operation makes no promise about what it writes there (a uniform `t3svd` putting 9's in the padding would be fine)"; masking by product, so junk is assumed finite | the library's contract | `docs/uniform_equivalence_contract.md` |
| 2026-11-24 | Nick asks whether the same should hold for the data passed to sampling: inputs junk, outputs no promise | Nick | INV §9.8 |
| 2026-11-24 | Claude answers "yes for inputs; keep a guarantee for outputs" and names it "liberal in, canonical out" (G2). Scope: "The padding of every output of a sampling operation is exactly zero. Core-producing operations outside sampling (`t3svd`, orthogonalization) keep 'no promise', as now." Purposes: sampling outputs are consumed by generic code that uses the array's own inner product; it happened once (2026.3.0's transposes wrote up to 3e12 into the padding); junk is not stable under iteration (`inf * 0 = nan`); it is cheap; it makes an unmasked engine mode safe in chains | Claude's formulation; Nick agreed | INV §2, §9.8 |
| 2026-11-24 | Widened without saying so: after Nick's two concerns (erosion: "new code may start taking for granted that the padded regions are zero ..."; mask threading), Claude's restatement "one statement holds for the whole public surface" became "every public function returns zero padding whenever its stated preconditions hold. No exceptions." Also "every packer returns a canonical object" | Nick agreed | INV §10.9 O5, O6 |
| 2026-11-24/25 | Narrowed: G2's reach is sampling and what is downstream; the rest of the uniform library goes to a backlog audit | Nick | PN 1a |
| 2026-11-25 | The engine masks by selection; data padding may hold anything; core padding is assumed finite | see B.1 | PN §13.5 |
| 2026-12-01 to 12-05 | Read as absolute in the K arc: "every `PackedVectors` the library returns has zero padding" (KD 118 (c)); `ut3_unscale_coordinates` zeroes its TT supercore because "exact zero in every output's padding has no exception" (KD 142 (a)); the engine's `'w'` echo (a returned copy of the caller's sample) zeroed on exit; K7's registry rows "outputs bitwise equal clean against junk; padding zero where named"; the known-gap fix text "one selection of the result ... in retract / project", which read plainly would have zeroed a tangent's frame (KD 176 O3, 186); the K4 commit message "What the library returns has zero padding"; `docs/contributor/testing_strategy.md` "every output's padding is exactly zero" | orchestrator, agents | KD as cited |
| 2026-12-05 03:55 | K7's first design, a plugin wrapping the library in every test run to inject junk, withdrawn: "This feels like an overly complicated solution which arises when trying too hard to satisfy mis-specified constraints ... Automatically preventing drift in the uniform layer padding is a small goal in the grand scheme of the library" | Nick | KD 177 |
| 2026-12-05 12:12 | "A function that returns something returns it with zero padding in the junk slots; an object that only holds what the user gave keeps it with whatever junk it came with" | Nick | KD 189 |
| 2026-12-05 12:45 | What is new in an output has zero padding; what is carried through from the input is returned untouched. "A user who asks for their tangent vector to be projected does not intend to get a new frame." | Nick | KD 191 |
| 2026-12-05 16:15 | **Firm.** The rule is read through two tests: (1) the contract, what the function promises to hand back as the same thing ("the tt cores and tucker cores are considered as one unit, representing a single t3 ... There is no contract on what that representation is ... In contrast, the expectation of a returned tangent vector is that [it] is represented with respect to the same frame as was given"); (2) the practical analysis, what would break ("nothing I can see would break if the tt cores are zeroed out (it seems safe), while I can envision many workflows breaking if the frame cores are modified in a tangent vector (unsafe)") | Nick | KD 198 |
| 2026-12-05 19:36 to 20:28 | The guidelines page: "a few core principles and questions to consider, along with some exemplars ... rather than a hard set of rules"; "generous to inputs and strict to outputs" as a principle, not a rule; cost as evidence; a `zero_padding=` keyword where a wrong choice could hurt; no new cases or precedent without a strong stated reason (firm) | Nick; the orchestrator added "reading is not returning" and "carried means the same object" | KD 208 to 218 |
| 2026-12-05 21:03 | The page made mechanism-neutral; the mechanism is an open question (A14) | Nick | KD 220 |

**The rule as it stands**, in `docs/contributor/padding_zeroing_guidelines.md`: reading is not returning (no real
value may depend on the padding; close to absolute; the one exception is a primitive that states "zero padding in" as
its precondition). For what is returned, ask per piece of the output: is it made or carried; what does the contract
promise back as "the same thing"; what would break downstream either way; what does zeroing cost against the function
and against what is done with the result; if still unsure, leave it when a wrong choice costs little, add
`zero_padding=` when it could hurt. The second and third questions (Nick's two tests) outweigh "made or carried".

**What is still stale.** `docs/contributor/testing_strategy.md` (its K7 section, lines 97 and 125) still says every
output's padding is exactly zero; three of the engine's docstrings say the `'w'` echo is "the sample as given" while
two say its padding is zero (KD 199 leaves both to P19).

**What revisiting involves.** The rule itself has been revisited; what remains is fixing the stale texts (P19) and
the tentative cases (the echo, a held variable).

### Other rules widened

| Original | Who said it | How it was widened | Where | Led to |
|---|---|---|---|---|
| "Comments are important ... When in doubt, do the review." (2026-11-24, on M4 and M5 built without a design review) | Nick | Every public docstring written in full and reviewed before any part is built; "a docstring describes the tree of its own part", so interim texts were written that never shipped | KD 2, 12, 28, 45, 51 (b); K1 design §10 | Seven prose rounds in K1 alone; part of the cost you described |
| "Structural problems always error" (the house rule) | Nick | Applied to refuse calls that ran and gave right answers: rescalings given data at another jet shape, list members of a sample, generator stores, a number member on the oracle's sums, `x.entries(np.array(...))` | KD 161 O2, 176, 179, 182; K3 design note O5 | Sits uneasily with "generous to inputs" (KD 208); a candidate for the simplification pass |
| G3, "split when the computation depends on the kind" | Nick (PN 1b) | Extended in review to "or the structural check of its arguments", which split the data metric into three | PP §1.4, §13.3 | 16 helpers became 28 functions; a dict keyed by kind at 34 sites in tests and one page. Your answer: "acceptable, but maybe we can deal with these by reconsidering the batch design" (the batch then took the kind) |
| "At the end of the arc ... I would like to do an audit of typ.Any's" (2026-11-25) | Nick | Each slice also tightened the `typ.Any`s it touched and listed the rest | KD 34, 77 | Mild; the audit itself moved to the matcher arc |
| "Never re-flow a docstring paragraph to change a sentence" | unclear: called "the maintainer's rule" in one note, "found by Claude reading a diff" in another | Helper scripts to split lines and keep literals | survey 22 Table A | No quote of yours found |
| "We do not require bitwise identical results." (2026-11-20) | Nick | Kept, but most slices from M0 to K7 still made bitwise equality their main evidence | LOG 622-624; survey 02 §7 | Cost; see `10_PROCESS.md` |

The process rules that grew the same way (lists made by scans, per-test tallies, mutants, value witnesses, step
scripts on scratch copies, tests converted first) are in `10_PROCESS.md`.

## B.4 Decisions reversed more than once

| Subject | The sequence | Where it stands | Sources |
|---|---|---|---|
| The weight's shape | exact shape `(d,) + T` (11-15) → block or full form by rank (data-metric review r1) → full form only, any axis 1 (11-22, Q5/Q8) → two weights, block × full, size 1 only on `W` and `C` (11-24/25) | Two weights | TD 2.5; DMP Q5, Q8; PN 3d, §13.7 |
| The public metric's name | `weigh` → `data_riesz_map` → `apply_data_metric` → `data_metric` ("equally good") → one per kind (`probe_data_metric`, ...) | Per kind | DMP Q1; PP §13.3 |
| Ragged and packed at the uniform layer | June 2026 "packing-strict" (never built) → July "packedness mirror, agreed with Nick" ("don't 'normalize' it") → November, the layer rule | The layer rule | INV §3 |
| A `kind` argument | "A kind argument is acceptable and sometimes even desirable" (11-17) → G3 splits by kind (11-24) | Split per kind | TD P3 note; INV §10.5 |
| Frame consistency | a precondition (first proposal) → a diagnostic (RD 7) → a safe-mode precondition (TD 4.2) | Precondition; see B.5 | RD 7; TD 4.2 |
| The value through the frame | parked (RD 7) → optional centers `Vc`, `Hc` used if given (TD 4.1) | Centers | RD 7, 65 |
| Jets | input always affine, one variable ("We are not supporting things like f(w + sp + tq)", 11-15) → several variables a future feature (11-17 02:35) → one jet group of any number of axes (11-17 13:31) | General jets | RD 17, 114, 116 |
| The affine group `A` | kept at 02:31 → merged into one jet group at 13:31 the same day | Merged | RD 113; TD |
| The probe signature | `probe(ww, pp=None, order=0)` ("Perfect", 11-15) → one `ww` plus a tuple `order` (11-17) | No `pp` | TD 6.6; RD 117 to 121 |
| Who holds the kind | the oracle (11-16) → the batch (11-25) | The batch | TD 8.3; PN B1 |
| `aligned_padded_frame` | a frame only (P15, Claude) → `(frame, centers)` (Nick) → four elements with `timing` (K6) | Four elements | LOG 1073-1109; KD 160 |
| The corewise Hessian on the frontend | no frontend method (O-22) → frontend methods (11-20) | Methods; see A1 | TD O-22 |
| The checkers | ragged-form checkers as frontend methods taking a target (11-24, "agreed on all five") → plain arguments, no frontend `check_*` (11-25) | Plain arguments in `backend/packing.py` | INV §10.9 O3; PN 3a, 3c |
| Masking | product (library) → selection in the P4 twins (agent) → selection the engine's one mechanism (11-25) → open (12-05) | Open, A14 | survey 10; PN §13.5; KD 220 |
| Held variables | one keyword argument each (RD 6) → one frozen object `HeldVariables` (RD 102) | `HeldVariables` | RD 6, 102 |

Several entries of `REVIEW_DECISIONS.md` were reversed by later entries without a pointer back (RD 4, 6, 7, 17, 21,
84, 98, 113, 114); a reader taking any one of them alone is misled. Part C gives only the current state.

## B.5 Decisions that conflict with each other or with a stated principle

| Conflict | Details | Sources |
|---|---|---|
| Matcher ruling 2 against "checkers are checkers, not guarantees" and O-18 | Now A12 | VD 2; `backend/packing.py:60` |
| `order=()` as the default against the reason `order` is a tuple | O-36 makes an integer `order` raise because a misread jet shape is silent; O-44 keeps `order=()` as the default on the sampling functions, where an input jet passed without `order` is silently read as a sample axis (the trap is documented, not caught; at order 1 a fit through the methods would pass every check). Not on the "How do I" list of silent wrong answers | TD O-36, O-44 |
| Old positional probe-transpose calls left unguarded | You declined keyword-only arguments ("compromises the design for (anti-)compatibility"); this knowingly keeps a silent wrong answer for upgrading users whose positional `residual` now lands on a swapped argument. Documented by right and wrong doctests and a changelog note | P13a; TD (third pause) |
| Frame consistency as a precondition against the contract catalog | The catalog's own test makes a property that governs only what a result means a caveat, not enforced; TD 4.2 enforces consistency in safe mode. The catalog needs an amendment or the rule a narrower reading | TD 4.2; survey 04 §5 item 15 |
| A kind-free converter that can misread | `derivative_block_weight_to_taylor` stays kind-free and cannot tell a coinciding apply `F + W` from a probe table: a known silent misreading kept for naming economy, against G3 and the rule on silent wrong answers | PP §12.2; survey 18 |
| Entries faces without `order` | `entries_data_metric` and `entries_data_block_norms` exist though each is apply at `order=()`, against G3's criterion (same computation, one function); the critic raised it | PP §12.10 |
| Two contracts for core padding | The engine tolerates `inf` in core padding, but the texts promise only finite core padding because the rest of the library multiplies | K5 D15; A14 |
| `vmap` on old jax | You ruled `vmap` "nice-to-have if it works, but not worth bending over backwards to support" (KD 128); the arc built a helper that recognizes a private jax class by name, and tests that probe jax internals (KD 127, 131) | KD 127 to 131 |
| A uniform refusal names a backend module | The packing plan's test "a uniform fit names no backend module"; you chose "Backend packing function" for the entries refusal (KD 120); reconciled by narrowing the test | KD 116, 120 |
| Ground rule 0.5 and the containers | "No containers whose contents must be inspected": you made `HeldVariables` an explicit exception; the batch records and the union-typed `sample` were not discussed | TD 0.5, O-8 |
| `RaggedOrPacked`'s constraint | Written as `typ.Tuple[...]` though lists are accepted and become tuples | K2 O5 |
| "The notes win" | `PN`'s header and the agents' brief say that where the plan and the notes disagree, the notes win; the notes' early sections (§1 to §5) hold positions their own later sections and the plan overturned (slice order, the field `shape`, a kind-free `data_metric`, `DataSpace`). A literal reading restores them | PN header; survey 16 §7 |
| The regularizer under minibatching | `CLAUDE.md` says λ is scaled by `batch/n`; the code does not (A6) | LOG 1133 |
| `T3Frame.to_t3` against `(D, L)` | A18 | RD 7 |
| Base-point arrows against matcher ruling 10 | A9 | RD 32; VD 10 |

## B.6 One-line approvals of long lists

These are the places where a tentative or tired "yes" most easily became a fixed decision. Most of what they approved
has since changed or is routine; the table says what they covered.

| When | Words | What it covered | What has changed since |
|---|---|---|---|
| 2026-11-15 | "all of these decisions are approved, including the two ones which I did not say" | RD 22's list (the sample as `Union[ww, (ww, pp)]`, `pp` on frontend functions, ...) | `pp` gone; `order` a tuple |
| 2026-11-16 | "I agree with all the proposals in the table of names" | 29 names proposed by an agent (N1 to N15, N17 to N30) | Many renamed (`residual` → `c`, `J` → `P`, per-kind helpers, checkers moved, oracle fields to the batch) |
| 2026-11-16 | "as proposed" | O-3, 4, 7, 9, 12, 13, 17, 23, 26 of the Part 1 plan | Mostly stand |
| 2026-11-16 | "Agree with all O-29 -- O-35. Names approved." | Claude's answers: `check_batch` an optional protocol member, `held` any object, no geometry consistency member, ... | O-29 replaced by `batch.check` |
| 2026-11-17 | "Agree with proposed names" | N31 to N42 of the jet plan (`J`, `len_J`, "jet shape", `error_table`) | `J` → `P`, `len_J` → `len_P` |
| 2026-11-24 | "agreed on all five" | O3 of the packing investigation: packers' home, identity packers, frontend functions and methods, `PerSite` / `DataSpace` | Reversed the next day |
| 2026-11-24 | no objection | M-arc entries 1 to 6, 8, 9, 12, 14, 15, 17, 21, 23 | Stand; M13 (f) never put |
| 2026-11-24 | "Agreed on all 3 points" | Old kernels deleted first; upstream rulings to the backlog; K before P17 | Stand |
| 2026-11-25 | "no objection" | Claude's ten draft decisions of the packing plan (§12), including where the `k!` factor goes (block weight only), `index_to_one_hot` ragged only, entries faces without `order` | Stand; see B.5 |
| 2026-11-25 | "The decisions in 14 look fine, including the naming collision with LeastSquaresBatch. I sign off on the design." | §14: the frontend batch named like the backend's, refusals of the backend batch at frontend entries, nine more | Stand; the name collision forced module-qualified messages and reprs |
| 2026-11-30 | "The decisions are fine." | KD 1 to 41 | See A4 |
| 2026-12-03 | logged "Ruled" without words | VD rulings 1, 5, 9, 12, 13 (Claude's recommendations) | Stand |

Also: `PACKING_PLAN.md` §11 attributes every ruling to "the maintainer", although several details (the `k!` placement,
field orders, the list of supersessions) were Claude's, accepted later in a block (survey 16 §7).

---

# Part C. The decisions in force

## C.0 The ground rules the maintainer stated himself, firmly

These bind. Each in his words, with the date.

1. **Design from first principles; compatibility is not a reason.** "We are relying on preserving old behavior as a
   crutch, instead of doing the hard work of deciding what stays and what goes from first principles reasoning. This
   is a major and breaking change with a wide blast radius, there is no way around that, we must embrace it."
   (2026-11-15 02:32, RD 12)
2. **The target before the sequencing.** "We are focusing too much on the sequencing of phases of the refactor (how
   we will get it done), before we have fully decided on the target (what we want to do)." (2026-11-15, RD 12)
3. **Go slowly; use judgement.** "I feel like we are cutting corners here for expediency. Let's slow things down and
   plan everything right." (2026-11-14 22:19, RD 11) "Please think from first principles about what we are trying to
   do here, and use judgement rather than blindly following rules. Please go slow and do things right rather than
   cutting corners for expediency." (2026-11-19)
4. **Code is for its reader.** "This is not for the compiler; it is for the reader of the code." (2026-11-14, RD 6:
   no graded containers; each variable its own array.) Exception made by him: `HeldVariables`, "the natural datatype
   for held variables really is a dictionary" (2026-11-16, O-8).
5. **Two users, two tiers.** Frontend and backend users "must be able to do all the important operations with tools
   in their own layer" (2026-11-16 19:54). "Backend importing from frontend is not acceptable ... There is no such
   thing as safe mode in the backend." (2026-11-16, O-6) Revised for structural checks only by "this checker obviates
   the main reasons against backend checking" (2026-12-03, VD 2; A12).
6. **No dense tensors in runtime checks.** "Runtime safety checks must not go through dense ..." (2026-11-16, TD 4.2)
7. **New groups only after deliberation.** "S should go." and "I am worried that the introduction of the optional T
   has given license to invent new optional groups for convenience. This is not the case." (2026-11-17, RD 112)
8. **Break now rather than later.** "I would like to generalize it from the start ... This release is already
   mega-breaking, so this is the time to do it." (2026-11-17 13:58)
9. **The same value means equal within rounding.** "We do not require bitwise identical results." "Not changing means
   not changing to within numerical rounding." (2026-11-20) "Trying to keep all optimization steps bitwise is an
   admirable goal but not strictly necessary." (2026-11-24)
10. **No silent covector-to-vector conversion.** "any place where there is a silent conversion of a data space
    co-vector to vector without the option to use weights should be viewed as a kind of type error." (2026-11-21)
11. **Predictable behaviour.** "whatever is decided needs a well-thought-out principle behind it that makes the
    behaviour predictable" (2026-11-24, INV §2). "First, the sampling functions disallow mixing and matching of ragged
    with padded or uniform with unpadded. Second, if there is ambiguity, we force the user to specify what they want
    rather than guessing." (2026-11-24, PN 1c)
12. **`typ.Any` is a smell.** "sometimes typ.Any may be unavoidable, but often it signals a sub-optimal design."
    (2026-11-25)
13. **Readers should not chase definitions.** "having to remember definitions or jump between files to find the
    definition adds considerable friction" (2026-12-03, VD 4)
14. **Messages help the user.** "The iron imperative is to make the messages helpful to the user who encounters them
    ... Messages that are already reviewed can be changed if better ones are available." (2026-12-03, VD 8)
15. **Proportion.** "Automatically preventing drift in the uniform layer padding is a small goal in the grand scheme
    of the library, but the proposed solution involves a complete restructuring of the way testing is done."
    (2026-12-05, KD 177)
16. **Padding: the two tests.** Firm, quoted in B.3 (2026-12-05 16:15, KD 198).
17. **Guidance pages stay disciplined.** "Whatever comes back, it is important that we be disciplined and not change
    the guidance document or create more precedent, unless there is a strong reason to do so." (2026-12-05 20:28, KD
    218)
18. **What a recorded answer means.** "sometimes I don't fully understand a question, and tentatively agree to a
    recommendation. Then that becomes a 'maintainer's decision' which becomes a hard constraint. At the same time,
    many times I do fully understand a question and my answers should be taken as hard constraints." (2026-12-05, PH
    §2)

Guidance, explicitly not hard rules: the scope rows 1.1 to 1.3 ("not hard answers but more principles to help guide
judgement", 2026-11-15), and the zeroing guidelines page ("rather than a hard set of rules", 2026-12-05).

A process rule of 2026-11-24 (additions to the library go through proposal, critic, implementation, review and gates;
drafts in `dev/`) and the instruction that the remaining Part 1 slices wait for a new process (2026-12-05: "develop
new process there, then test it out on the remaining Part 1 slices") are covered in `10_PROCESS.md`.

## C.1 Scope and ground rules

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| Ground rules 0.1 to 0.8: compatibility not a criterion; target before sequencing; design as if writing today; T3Polynomial can use every addition without rewriting the optimizers or changing T3Toolbox; code statically readable; users control performance, the target scale is very large sharded problems and small CPU timings decide nothing; keep it simple, avoid state; tolerance tests for numerics, exact tests for structure | Nick (written up by Claude as "the maintainer's"); 0.4 paraphrased | 0.1, 0.2, 0.5 firm (C.0); the rest recorded as "Decided" | the criteria for every row | TD 0 |
| What may be redesigned: everything downstream of sampling. Off limits: `t3svd`, orthogonalization, tensor addition, the flagship data structures, and the signatures of frame construction, projection, lift and retraction. Fixed: both layouts, both backends, the `W`/`K`/`C` stacks, the four frame stores, Tucker-factor sharing | Nick | guidance | "principles to help guide judgement" | TD 1.1 to 1.3; RD 15, 16 |
| Two parts: Part 1 is what is computed (names, interfaces, results); Part 2 is how (plans, performance) and changes no number; Part 2 adds optional arguments and fields and does not change Part 1's interface | Nick agreed ("Ok, let's do it.") | not recorded | so the work can be held in mind; cost: no sample chunking until Part 2 | TD "two parts"; RD 94 |
| Part 1 is not released alone; all work on the branch `graded-messages`; draft PR #26 only runs CI | Nick ("No, both parts are needed for the release"; "this refactor will be major and severely breaking") | firm on the branch | keeps `main` releasable | TD small item 4; HO 37-41 |
| The matcher arc runs between Part 1 and Part 2 | Nick | firm | signatures settled first; Part 2 written against checked signatures | VD 3 |
| Silent wrong answers and high-priority findings from the "How do I" project are fixed after Part 1, before the matcher arc; the rest after Part 2 | Nick (as recorded, 2026-12-04) | not recorded | correctness ahead of tooling | `dev/howdoi/LIBRARY_FINDINGS.md` 3-7 |
| The backlog is considered after Parts 1 and 2, possibly as a Part 3 before the release | Nick ("We may make another Part 3") | tentative | | HO 391-392 |
| The `typ.Any` audit of the sampling layer and downstream moves to the start of the matcher arc; the dense reference is exempt | Nick | not recorded (relayed) | the audit and the matcher pass over the same signatures | VD 18; KD 146 |

## C.2 Jets

A jet is an array of Taylor coefficients along one or more input directions; the jet group `P` is its axes.

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| Taylor coefficients are the only form inside sampling, fitting and optimization; derivative data are converted outside by standalone per-kind functions (`prepare_probe_derivative_data`, ...) | Nick ("Ok, let's move it out and add the standalone conversion function like you suggest") | firm | one form, no branch in fitting | TD 2.1 to 2.3; RD 13, 86 |
| One jet group of any number of axes, truncated by a box (each variable to its own order, never total degree); explicit output jet shape | Nick | firm | the dual pairing survives only in the box | TD jets note; RD 116 |
| `order` is a tuple only (`()` for no jets); an integer raises; never inferred from shapes | Nick ("Agree. Order is a tuple only.") | firm | an integer `0` would mean `()` while `n` means `(n,)` | TD O-36 |
| Inputs are jets; no `pp`; `affine_jet(ww, *directions)` builds the line `w + s p` | Nick | firm by 11-17 | | RD 117 to 120 |
| Entries is order 0 only; `entries_derivatives` removed; `index_to_one_hot` for jets through apply | Nick ("it is not clear what the function should be") | firm | no derivative off the grid | TD entries; RD 120 |
| Order 0 is the same functions with no jet axis, on the condition that order 0 loses no performance | Nick | conditional | condition never measured (A15 row 10) | TD 2.7 |
| A product of full jets: scan (default) or loop, chosen by the plan in Part 2; Part 1 sets it by layout (`over_orders`) | Nick ("Let's have two options ... The scan is the default") | firm | program size constant in the order; memory | TD 2.9 |
| With two or more jet variables both forms loop; the program grows with the box until Part 2 | Nick, confirming a loss the critic named | not recorded | | TD O-38 |
| Every slot along a jet axis is data; no mask, no checker on jet axes | Nick ("Agree with proposal. Every slot along a jet axis is data.") | firm | | TD O-45 |
| A tilde (dual) variable is an adjoint; data and residual are of the type of `z`, in forward order; the misfit is slot by slot; dualization is one step at the seed (metric, then turn); tilde variables stored turned (every jet axis flipped); `r = z - y` | Nick's formulation plus three precisions he agreed | firm | | TD 2.4; RD 23 to 34 |
| No default `order` on the data (now the batch); `()` the default on sampling functions, the trap shown in docstrings | Nick agreed ("Go with recommendation (b)") | not recorded | see B.5 | TD O-44 |
| The ambient transposes stay without jets: "there is no plan to add jetting to ambient transposes in the future" | Nick | firm; not a deferred item | | TD O-43 |
| The contraction order inside a `jet_contract` step is deferred to Part 2 and marked (an expected-failure test) | Nick ("I lean to defer this to part 2. Make sure it is clearly marked so we don't forget.") | tentative | | RD 111 |
| Letters: `P` the jet group, `Q` dual jets (Part 2 typing), `F` the box, `M` the data metric, `J` the Jacobian only | Nick (declined `Ω`) | not recorded | retire collisions | TD (2026-11-22); DMP |

## C.3 Variables, kinds and names

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| Variables are named by four letters (`mu`, `nu`, `xi`, `eta`, the subnetworks on the four sides of a cut edge) and a basis suffix where needed (`nu_L`, `eta_D`), then the grade (`_dot`, `_tilde`, `_tilde_dot`) | Nick ("I want to lock in this new notation") | firm | a name readable without a table | TD 9.6; RD 55 to 57 |
| No attempt to keep the T4S paper's notation; a paper-to-code map instead | Nick ("Trying to keep consistency with the t4s paper's notation through this refactor is an impossible task.") | firm | | TD note (2026-11-15) |
| Every variable at every grade can be wanted and held; wanting a variable never changes a value | Nick (the first part his; the second Claude's, confirmed) | firm | | TD 6.4; RD 51 to 53 |
| One step function per letter and grade, serving both bases | Nick ("There is no need for extra step functions if they literally do the exact same things") | firm | | TD 5.1 |
| The kind is a plain string; the kind is closed in the sampling layer; the extension point is the oracle | Nick agreed ("Agree with split. I have been wanting to do something like this for some time.") | not recorded | answers the extension-surface question (A7) | TD 3.4, 9.2 |
| Forward-only probing left off: "Nice to have not need to have." | Nick | firm for this arc | | TD 3.4 |
| Outputs `f r z g Jp JtJp Kp Hp`; `Hp` does not mean Gauss-Newton; `Jp_norm_sq` | Nick | not recorded | | RD 8, 82 |
| The arrow convention: an arrow shows the way a vector travels; frame arrows point away from their store towards the hole; direction words in prose ("left-to-right", ...) | Nick ("Describing directionality with respect to diagrams ... is immensely valuable to humans ... It's a risk that is worth it") | firm | the base point's exception is open (A9) | TD 9.5; RD 26 to 29 |
| `nu_L` an ordinary variable; tilde names mean the residual-seeded sweep | Nick agreed | not recorded | | TD 3.2, 3.3 |
| The corewise forward derivative is `*_corewise_tangent` | Nick, after a signature prototype he asked for | firm | the trio tangent / transpose / second-order transpose | P1P O-48 |
| `RaggedOrPacked` (the type of an argument that may be ragged or packed, returned in the form given) | Nick ("Changed my mind. Go with RaggedOrPacked.", 2026-12-01) | not recorded | "the user of the function needs to be able to look at the type and understand immediately" | KD (after 72) |
| `mode_sizes` for the tuple of mode sizes on `PackedVectors`, the batch and `unpack_vectors` | Nick ("mode sizes" is the library's phrase) | not recorded | `shape` was ambiguous | PN §7 |
| `frame_padded_width`; `zero_padding`; `frame_stack_shape` public | Nick | not recorded | | KD 145, 211; MD 22 |
| Matcher vocabulary: `match_shapes`, shape pattern, `TuplePattern`, `ShapeMatch`, `backend/shape_patterns.py`; the tool is "the matcher" | Nick | firm on `match_shapes` | "contract" too close to "contraction" | VD 6, 11 |
| Algebraic types in comments in Unicode, identifiers ASCII | orchestrator; Nick agreed | not recorded | | MD 11 |
| No alias for a plain union; `RaggedOrPacked` the only named type | Nick's lean (B.1) | tentative | the reader need not look up a definition | KD 92 |
| Routine: the 47 names of the Part 1 plan (most renamed since; see B.6) | Nick agreed in blocks | | | P1P §3, §11 |

## C.4 The frame and the value

A frame is the orthogonal base point of a tangent, four stores of cores `(D, U, L, R)`.

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| `(D, L)` is the base point | Nick agreed | not recorded | `to_t3` still reads `(D, R)` (A18) | RD 7 |
| Optional centers `Vc` (Tucker) and `Hc` (TT) give the value when supplied; the library's optimizers supply them; frames the library builds return them; the aligned padded frame returns `(frame, centers)` | Nick | firm | saves a sweep | TD 4.1; LOG 1107 |
| Frame consistency is a precondition in safe mode, checked only where needed, never through a dense tensor; narrowed to a frame the caller supplies, checked when the model is built; checkers in the backend, enforcement in the frontend | Nick | firm | memory; see B.5 | TD 4.2, O-5, O-6 |
| Frames support arbitrary tails, unchecked; "Functions which require squashed tails should be looked at with suspicion"; the discipline applies only to functions this refactor touches | Nick ("This refactor arc is already too big") | firm | | TD 4.4 |
| Projection, lift and exact-Hessian assembly stay in the geometry; the engine returns unprojected blocks | Nick agreed | not recorded | | TD 4.5 |
| Three trial-point policies, default (b); Part 1 implements (a) | Nick ("Add all three as options, default to (b)") | firm | Part 2 (A15 row 8) | TD 4.3 |
| Corewise is first-class: "a feature people expect, and it should work well rather than be an afterthought" | Nick | firm | | P1P (2026-11-20) |
| A corewise call passes `(B, G)` in place of a frame; the engine does not sweep twice | Nick ("This will be a real performance hit and is unacceptable.") | firm | | RD 58, 59 |
| A frontend corewise direction is the pair of core tuples only | Nick ("Although the arrays are the same, the meaning is different.") | firm | `+` of a tensor concatenates ranks | P1P O-49 |
| A corewise call takes `core_directions`; `variations` raises | orchestrator; Nick ("agree, keep core_directions only for corewise and refuse variations") | not recorded | | P8 |
| `point_data(x_cores)` is a required geometry member | Nick agreed | not recorded | | P16 D1 |
| `project` returns the frame it was given, the same object; `retract` returns a new point | Nick | not recorded (read through KD 198) | frames are compared by identity | KD 191 |
| `local_model(frame=F)` keeps `F` | Nick | medium confidence, not precedent | | KD 199 |
| Uniform same-frame guard: mask, shape and mode-size differences structural in every mode | orchestrator (A6) | not recorded | the masks are the ranks | KD 180 |

## C.5 The engine and its functions

The engine is the one backend function `sampling_variables` that computes any named sampled quantity and reuses
quantities the caller passes in ("held").

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| One public backend engine; held variables in a frozen dictionary-like `HeldVariables`; no frontend entry ("If a use case arises, we can add the frontend version at that time") | Nick | firm | | TD 6.1, O-8; P1P |
| Check shapes, trust values; a user may run the sweeps on modified variables | Nick ("Check shapes, trust values. Also, I want to leave it open to the user ...") | firm | | TD 6.5 |
| The engine checks what it needs to run, nothing more; the stack checks stay ("Yes, keep the checks. Strongly agree.") | Nick | firm | | TD O-18; P10 |
| The public sampling functions: the engine, the jet helpers, the preparation functions, one backend function behind each frontend method; old kernels and `*_derivatives` removed, no adapters | Nick ("Confirmed. Exactly what I intend.") | firm | | TD 6.3 |
| `computed_names` replaces an engine keyword `keep=`; the engine returns exactly `want` | Nick | firm | output predictable from inputs | TD (third pause) |
| `frame_form` kept (a reviewer's name); `frame_shape` added at his request | Nick | not recorded | | TD (third pause) |
| Literal contraction strings per placement at the call sites, through `jet_contract` | Nick ("so the code is more self-documenting") | firm | readability | TD 5.4 |
| One set of steps for both layouts; mask once ("Sweep polymorphism ... is intended and stays") | Nick | firm | | TD 5.2 |
| The engine creates no array with a default dtype; jax beats numpy; lower precision beats higher ("the output will not be more precise than its inputs") | Nick | not recorded | | TD 5.6, O-11 |
| Transposes that return cores sum the samples by default (`sum_over_samples=True`); ambient transposes default `False` | Nick | firm | ambient: the sum folds `W` into the CP rank | TD 3.7; TD ambient |
| Argument order: the object, then the sample, then what is applied | Nick agreed ("I like your proposal") | firm | | TD N16 |
| Old positional probe-transpose calls documented, not guarded | Nick | firm | see B.5 | TD (third pause) |
| The engine is exempt from G3 "and from nothing else"; typed faces fix the kind, the call type, the layer and `want` | Nick | not recorded | so that the exemption does not leak | PN 2 |
| The seed route: a transpose's `c` enters as the seed ("enter at the right type") | Nick | firm on the route | A3 | VD 17; KD 145 |
| Correct means the definitions: each output checked against its dense definition | Nick ("I agree wholeheartedly") | firm | checks double as documentation | TD 9.3 |
| The dense reference `backend/sampling_definitions.py` is public in a "reference" tier of its own | Nick | firm | A10 | VD 15, 16 |
| Routine: route rows, start values, twin names, the `HISTORICAL` table, per-slice engine rulings P5 to P12 | orchestrator, agents | not recorded | | LOG; surveys 10, 11 |

## C.6 The public interface

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| G3: one mathematical operation per function, one return type; split by kind when the computation (or, as extended, the structural check) depends on the kind | Nick (criterion); extension by agents (B.3) | not recorded | signatures that state their types | INV §10.5; PN 1b; PP §1.4 |
| A switch is split; an index is data | Nick ("The index is data, not a switch between operations") | not recorded | | INV §10.7 |
| The same operation over two forms is one function with a constrained type variable; mixed forms are a structural error | Nick | not recorded | | INV §10.6, §10.7 |
| A recursive container type is one type (`ut3_to_t3` and siblings; built after Part 2) | Nick, overruling Claude | not recorded | | INV §10.7 ex. 1 |
| A diagnostic may keep its layer's natural form | Nick ("It's a diagnostic.") | not recorded | | INV §10.8 C5 |
| Structural problems always error; numerical preconditions are checked in safe mode | Nick (house rule) | firm | see B.3 on widening | `CLAUDE.md` |
| Explicit equality: `allclose` and `corewise_equal` on every runtime class, `PackedVectors` included | Nick ("Yes") | not recorded | | KD 117 |
| Fitting helpers reachable from `t3toolbox.fitting` ("Frontend user must be able to fit their tensors without digging through the backend") | Nick | firm | | P1P O-16 |
| Top-level exports of `LeastSquaresOracle`, `LeastSquaresBatch`, `local_model` | Nick agreed | not recorded | | P16 D7 |
| Adam on a manifold geometry allowed, with a warning that it is "ill-advised and unsupported" | Nick ("I don't think adam actually makes sense on the manifold because the entries of the representation have no meaning there") | not recorded | | KD 125 |
| `vmap` over old pytree classes on jax 0.4.30 not repaired; repair on the Part 3 list | Nick ("Vmap is nice-to-have if it works, but not worth bending over backwards to support.") | not recorded | | KD 128, 129 |
| One exception rule (container `TypeError`; count, shape, size, dtype `ValueError`); refusals name the fix | orchestrator (B.2) | not recorded | | KD 85 (c) |
| The matcher is public and called by every public backend function | Nick | firm (A12) | | VD 2, 7 |
| Routine: refusal wordings, `See Also` entries, signature layouts | agents | | | KD; slice notes |

## C.7 The fitting layer

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| `LocalModel` is the geometry, oracle and regularizer at one frame, a holder of local information; `residual` and `jacobian(p)` stay | Nick ("It serves as a holder for local information at a point") | firm | users' own optimizers | TD 8.1 |
| The oracle is a hashable description with no arrays and one operation, `query`, taking `want` and `held` and returning values and `held` | Nick ("I have a greater appreciation for your original design ... Let's go with that"; "query is better than evaluate") | firm | state explicit, not hidden | TD 8.2, 8.3 |
| The data are a batch passed as an argument; the target API is `newton_cg(geom, oracle, batch, x0, regularizer=None, ...)` | Nick ("is ideal if we can make it work without substantially complicating the rest of the code") | firm, conditional | "I am concerned about how the data is bundled with other things at such a high level and so early" | TD oracle/batch; RD 87 |
| The kind and `order` live in the batch (static fields); the oracle keeps `query` | Nick | not recorded | the kind is a property of the measurements | PN B1 |
| A frontend batch of `PackedVectors` members (design F), named like the backend's `LeastSquaresBatch`, with a public `unpack()` | Nick ("Let's go with F"; the name in §14's sign-off) | not recorded | every packed per-mode object of the frontend has one type | PN B2; PP §14.1; KD 121 |
| Five compile units; safe-mode checks on the host; a traceable `take`; nothing may block multi-step MC-SGD | Nick agreed ("Confirmed") | firm | | TD 8.3 |
| A minibatch is a drawn batch; its misfit scaled by `n/batch`; the regularizer unscaled | orchestrator (A6) | not recorded | an unbiased estimator | LOG 1133 |
| The display reads the oracle and the batch; nothing reduced over modes or orders; block sums weighted; a per-block error table printed by default (`error_table=True`; `False` prints the header lines only) | Nick (`error_table` his own addition) | firm | | TD 8.4; P1P O-42 |
| Equalizing data is standalone preparation (block norms, a relative filtered inverse with floor 1e-6, coordinate rescaling), with no keyword in the fitting functions; an example shows a bad fit made good | Nick ("Confirmed both") | firm | the example is owed (P19) | TD 6.7 |
| Preparation functions in both tiers | Nick | firm | | TD O-16 |
| The old optimizer call form kept running by a translation until P17 | Nick ("Split. Two commits.") | firm | | TD O-24 |
| A bridge to external optimizers, `point_value_and_gradient` (owed in P17); on a shared geometry the gradient is the group mean | Nick agreed; the mean by an agent | not recorded | | P1P O-50 |
| `format_newton_iter`'s `obj_unweighted` removed | orchestrator; Nick accepted | not recorded | | MD 20 |
| The oracle does not ask for per-sample blocks; wait for a use case | Nick | tentative | | HO 381-390 |

## C.8 The data space and weights

The data space `Y` holds the sampled outputs; the data metric `M` maps its covectors to vectors.

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| The line between layers is whether a function depends on the objective, not whether it needs a metric | Nick ("a proposal, not a decision") | tentative | placement still open (A1) | LOG 1283-1302 |
| Transposes take `c ∈ Y`, paired slot by slot, no weight inside; a separate public function applies `M` | Nick agreed | not recorded | objective-free maps hold no metric | AUD decision 1 |
| `*` is the algebraic dual; types are written in backend and frontend signatures ("arguably more important in the backend") | Nick | not recorded | | DMP Q10, Q11 |
| The weight input is `ω`, squared inside | Nick agreed | not recorded | matches `1/σ` | DMP Q6 |
| Taylor coordinates everywhere, one conversion at the boundary; weights computed after converting the data | Nick agreed | not recorded | mixing stored derivative copies is the real risk | DMP Q7 |
| The dual-jet converters are backend-public, frontend-private | Nick | not recorded | backend users hold tilde variables | DMP Q9 |
| "'unweighted' or 'default' means weights of 1.0 in the natural coordinates" | Nick | stated as "a general principle" | | DMP (defaults) |
| Two weights: `M = γ · block_weight² · full_weight²`; `y` exactly the type of `z` | Nick ("this design is better. Let's do it.") | not recorded | the weights had been "a constant sticking point" | PN 3d |
| A size of 1 allowed exactly on the stack axes `W` and `C`, not on structural axes; `y` exact on `W` | Nick, "leaning towards" | tentative (B.1) | | PN §13.7 |
| The default weight is ones, "with an asterisk that the default is subject to change" | Nick | tentative by his words | | TD 2.5 |
| The data metric and block norms are per kind (`probe_data_metric`, ...) | agents; Nick "acceptable, but ..." | not recorded | | PP §13.3 |
| The `k!` factor goes into the block weight only | orchestrator; "no objection" | not recorded | | PP §12.1 |
| `_metric` is the one place a weight is squared; the result's dtype is the lowest precision of the data and weights | orchestrator | not recorded | | KD 40, 47, 53 |
| No `sample_weight` yet; later a named factor of one fixed shape | Nick | not recorded | the full weight is the catch-all | PN 3d |

## C.9 Ragged and packed

Ragged: a tuple of `d` arrays of different shapes. Packed: one array, the mode axis leading, padded to a common width.

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| The container is the form; no mixing; no guessing | Nick | firm | | PN 1c |
| Each layer takes and returns its own form; no sampling function packs, unpacks or mirrors; a wrong form raises naming the converter | Nick's view, named by Claude | not recorded | an explicit pack makes a costly loop visible ("a list comprehension deep in a subfunction is easily hidden") | INV §9.6; PN 1c |
| On the ragged layer every per-mode input is a sequence; one array is refused, the entries index included (a tuple of `d` integer arrays) | Nick, overruling Claude ("This is a real risk." "Entries is not exempt ...") | not recorded | an axis-order coincidence was read silently | INV §10.9 O2; PN 4 |
| Widths are checked on the ragged form before packing; `PackedVectors` carries them, so the frontend checks automatically | Nick | not recorded | packing erases widths | PN 3c |
| Packing in `backend/packing.py`; checkers on plain arguments; no identity packers; one unpacker | Nick | not recorded | data may exist before a tensor | PN 3a, 3b |
| `PackedVectors`: its constructor packs; `.unpack()`; no arithmetic; padding not validated | Nick | not recorded | | PN 3c, 5 |
| Probe helpers ragged only, except `probe_data_metric` and `affine_jet` | Nick agreed ("This also encourages the desired pipeline ...") | not recorded | prepare once, pack once | PN §13.4 |
| No Python loop over the `d` slices of a packed array in library code; a program-size test pins it | Nick | not recorded | | PN 3e |
| Old kernels deleted first (K0); the investigation's rulings upstream of sampling moved to the backlog after Part 2 | Nick agreed | not recorded | | PN 3f |
| A packed array built for other mode sizes at the same padded width is accepted and read wrongly: a stated precondition | orchestrator | not recorded | by design; not checkable on the packed form | KD 141, 142 (g) |
| The equivalence contract becomes `unpack(op_uniform(pack(v))) == op_ragged(v)` up to zero coefficients on jet axes | agents, orchestrator | not recorded | documented in P19 | PP §1.1 |

## C.10 Padding and masking

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| Reading: no real value may depend on the padding; the exception is a primitive stating "zero padding in" | orchestrator's wording in a page Nick read and corrected | near absolute | | guidelines page; KD 208 |
| Returning: the guidelines page, principles and questions, not rules; the two tests (contract; what breaks) outweigh "made or carried"; cost is evidence; `zero_padding=` where a wrong choice could hurt | Nick | the two tests firm | B.3 | KD 198, 208 to 211 |
| The page changes only for a strong stated reason; cases are fixed, not added | Nick | firm | | KD 218 |
| Worked cases: `project` zeroes the variations and returns the given frame; `retract` zero; `ut3_unscale_coordinates` zeroes its TT cores (firm); `to_ut3` zero; tensor `+` zero | Nick | as stated | | KD 191, 198, 200, 216 |
| The engine's `'w'` echo a zeroed copy; a held variable a cleaned copy | Nick | tentative | | KD 199 |
| `model.batch` left as a holder | Nick's lean | lean | | KD 205 |
| Uniform random constructors of tangents and variations zero their padding by default, `zero_padding=False` keeps the raw draw; ragged geometries take no keyword | Nick ("Medium confidence. Not precedent.") | medium | restore tests that took junk from `randn` | KD 212, 221 |
| Uniform `corewise_equal` compares real slots only; `mask=` on the corewise functions; `utv_corewise_inner` selects | Nick ("J1: Yes ... J2: Option B.") | not recorded | | KD 189, 190 |
| Masks are host numpy booleans | Nick (2026, before the refactor) | not recorded | jit cache keys by value; open for Part 2 (A15 row 13) | `CLAUDE.md` |
| The masking mechanism is open; meanwhile nothing is converted and fixes use the module's existing mechanism | Nick ("This requires further thought"; "list this as an open issue in dev") | interim | A14 | KD 219, 220 |
| Data padding may hold anything; core padding is assumed finite outside the engine | plan contract | not recorded | follows from the split | PN §13.5 |
| The engine option to skip input masking moves to Part 2 | Nick | firm on the deferral | | PN 2 |
| Junk guards: K7's lean design (one registry test `tests/test_junk_coverage.py`, test helpers that put junk in padding by default with an opt-out, the rule in the testing page), leaving three gaps uncaught by decision | Nick ("This sounds about right.") | not recorded | a small goal | KD 177, 178 |

## C.11 Tests and verification

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| Correctness is checked against definitions on small problems; identities are tests | Nick | firm | | TD 9.3 |
| Tolerance tests for numerics, exact tests for structure | Nick | recorded as decided | | TD 0.8 |
| Bitwise agreement is welcome, not required; on a knife-edge run, change the run, not the tolerance | Nick (softening an agent's rule) | firm (C.0 item 9) | | MD 19 |
| No benchmark gate in Part 1; Part 2 benchmarks against 2026.5.0 | Nick ("Yes, delete and use 2026.5.0 branch for comparison in Part 2") | firm | | TD O-1, O-2 |
| A side branch may be wrong between parts if it is right at the end | Nick | not recorded | | MD 16 |
| A test's expected values come from loops over dense arrays, not from the reference or the engine; the dense reference imports neither `jets` nor `packing` | orchestrator, agents | not recorded | no test compares a function with itself | survey 22 Table B |
| The four-site half of `TestJetsTwoWays` kept ("leave the tests in for now") | Nick | tentative | | HO 428-444 |
| Routine: tallies, mutants, witnesses, expected-red lists, the gate script | orchestrator, agents | | see `10_PROCESS.md` | KD; survey 22 |

## C.12 Documentation

| Decision | Who | Firm | Purpose and limit | Source |
|---|---|---|---|---|
| Four layers: the engine's docstring as an index; one page with an entry per variable; an example tour; a `.tex` derivation; dependency structure as a table and diagrams; the definitions shipped as a reference module | Nick ("Yes, this is exactly right.") | firm | one source per fact | TD 9.7 |
| A paper-to-code page in `docs/`; the `.tex` note on symmetric probe derivatives archived | Nick | not recorded | | TD O-15 |
| P19 fixes only what is stale in `signature_style.md` and `reading_signatures.md`; their grammar goes to the matcher arc | Nick | not recorded | grammar written once | VD 18 |
| The "How do I" guide is at the right balance; add to it sparingly; pages document what exists, not new algorithms | Nick (as recorded, 2026-12-04) | not recorded | "would reduce variance at the cost of bias" | `dev/howdoi/PAGE_IDEAS.md`, `FEATURE_IDEAS.md` |
| Routine: what each page owes P19 | | | `07_REMAINING_PART1.md` | |
