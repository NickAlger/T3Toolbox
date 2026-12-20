# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/units/engine_boundaries/...`). The unit's `README.md` says what each
section bears on.

---

## Bug fixes after Part 1 (the old plan for this unit; the order it gives no longer holds)

_From `dev/refactor/08_ROADMAP.md`, lines 89 to 206; now at `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`._

**Note, 2026-12-20:** The matcher arc ran first and fixed most of the promoted set in passing; the re-run is this unit's first item.

##### 1. Bug fixes after Part 1, before the matcher arc

###### Purpose

Writing the how-do-I pages (2026-12-04) turned into a bug hunt: the writers and their critics ran every claim, and
found calls that return a wrong number or a broken object with no error or warning ("silent wrong answers"). The two
worst are in the released 2026.5.0: a uniform tangent's `to_ut3().norm()` returns zero, and the backend `ut3_norm` /
`ut3_inner` are wrong on the unsquashed output of `ut3_add`. A silent wrong answer is worse than any missing feature,
so the maintainer moved these, with four high-priority fixes, ahead of the matcher arc.

###### What is already decided

- **Schedule** (Nick, 2026-12-04; recorded by Claude as "Nick's rulings" in `dev/howdoi/LIBRARY_FINDINGS.md` lines
  3-7; firmness not recorded): the silent wrong answers and the high-priority bug fixes go after Part 1, before the
  matcher arc; everything else in that file after Part 2, possibly as Part 3. Older lines that put all findings after
  Part 2 (`dev/howdoi/PAGE_IDEAS.md` lines 65-66, commit `f3192798`) predate the ruling and are stale.
- **High priority** (Nick, 2026-12-04): findings 12a, 2, 14 and 22.
- **Which findings count as silent wrong answers** was decided by the orchestrator, not by Nick. It left out 46, 72,
  86, 87, 95, 102, 103 and 115 as "the caller's contract, by design, or jax's". Two of those are arguable (103, 115),
  and C is a false negative rather than a wrong value, yet promoted. Question in `09_DECISIONS.md`.
- **The squash-first passage** on `docs/howdoi/arithmetic.md` is a stopgap, "unnecessary after the fix" (Nick,
  2026-12-04).
- **How much process each fix gets** is open: additions to the library went through proposal, critic,
  implementation, review and gates (Nick, 2026-11-24), but that process is under review since 2026-12-05 (`10_PROCESS.md`;
  question in `09_DECISIONS.md`).

###### Inputs

- `dev/howdoi/LIBRARY_FINDINGS.md`: every finding with its reproduction (stays live until worked).
- Survey 24 §5.1: the full table, with the re-run of 2026-12-05.
- The how-do-I pages that show a finding: their drift guard (`docs/howdoi/check_howdoi.py`) fails at the block that
  shows it once it is fixed, which is the reminder to update the page.
- `dev/howdoi/reviews/gauge_requirements_scout.md` (which tangent operations need which gauge) for B and the gauge
  questions.
- `dev/archive/consolidation_2026-12-05/zeroing_validation/LIBRARY_SURVEY.md` (the padding survey of 2026-12-05) for
  the uniform items.

###### The items

**State of the evidence.** None of these was confirmed as a bug, or as intended, through the library's own process.
Each was observed by running code on the released library (`main`, 2026.5.0) and on the refactor head. On 2026-12-05
survey 24 re-ran thirteen of the twenty on `graded-messages` (A, B, 2, 3, 4, 6, 14, 22, 31, 82, 83, 84, 85): all
thirteen still reproduce. 12a's false text is still in the docs. The others were not re-run. The padding fixes of
2026-12-05 (`d8bc281f`, `b58752e3`) changed padding values, not the mask form that A and B depend on. One finding
outside the promoted set, 55 (two definitions each of `T3Frame.allclose` and `T3Variations.allclose`, the live one
wrong), was fixed on 2026-12-05 (`ba58cc4a`).

####### 1a. The promoted set (20 findings)

Numbers and letters are those of `LIBRARY_FINDINGS.md`. "Page" names the how-do-I page that shows the behaviour.

| # | What happens | State on 2026-12-05 | Page |
|---|---|---|---|
| A | `UT3Tangent.to_ut3()` (backend `utv_to_ut3`) returns a uniform T3 whose leading boundary TT mask has its one real slot in the middle of the padding. Its default (orthogonalizing) `norm()` is 0, `inner` is wrong, `t.allclose(t)` is False; two uniform tangents of one tensor compare unequal. Right: `norm(use_orthogonalization=False)`, `to_dense`, or `squash_tails()` first. In 2026.5.0 | reproduces (0.0 against 9.77) | checking, reproducible, marginals |
| B | Backend `ut3_norm` / `ut3_inner` (orthogonalizing) are wrong on the unsquashed output of `ut3_add` or `utv_to_ut3`: `ut3_norm` assumes a leading boundary mask `[T, F, ...]`, `ut3_inner` fails when a boundary mask is not a prefix; `ut3_add(x, -x)` has norm 662.7. Probably one cause with A. Suggested tests: exact output masks and garbage padding on unsquashed input. In 2026.5.0 | reproduces (608.04 against 1630.08) | arithmetic, checking |
| C | float32 (jax without x64): `allclose`'s default `rtol=1e-5` rejects correct `t3svd` results (the compressed-form distance carries roundoff that grows with `d`); the checkers keep `atol=1e-9` on jax. A false negative, not a wrong value | not re-run; `ba58cc4a` made `T3Frame.allclose`'s default rtol follow the array type | checking |
| 3 | `x + u` or `x * u` with a non-scalar object (e.g. a `T3Tangent`) takes the scalar branch and builds object-dtype cores; it fails only later, in `to_dense` | reproduces | none |
| 4 | `X * x` with a dense array on the left silently returns an object array of T3s (`X + x` raises) | reproduces | none |
| 6 | Uniform `inner` does not check `stack_shape`: a stacked `.inner(unstacked)` broadcasts silently (ragged raises) | reproduces | none |
| 11 | Uniform `rank_adjustment_sweep('left_to_right')` after `t3svd(max_tucker_ranks=(5, 1, 4))` changes the tensor (ragged only leaves rank); stated in the docstring | not re-run | rounding |
| 24 | `jet_contract` gives wrong coefficients when `order` exceeds a truncated operand's jet length (documented; refactor branch only) | not re-run | contractions draft |
| 30 | `T3Tangent.align_padded` given non-minimal old ranks returns a non-orthogonal frame (`T3Frame.padded` reduces to minimal ranks first; `align_padded` does not) | not re-run | ranks |
| 31 | `from_vector` reads only the start of a too-long vector (also a too-small `stack_shape`): `TuckerTensorTrain`, `T3Tangent`, `t3_from_vector`, `fv_variations_from_vector` | reproduces | outside_tools |
| 32 | `t3svd(..., assume_orthogonal=True)` truncates suboptimally on a right-orthogonal input with boundary TT ranks above 1 (it squashes first, undoing the orthogonality) | not re-run | orthogonalize |
| 33 | A gradient of other ranks passes silently through `jax.tree_util.tree_map` / optax when the shapes broadcast | not re-run | outside_tools |
| 82 | `UniformTuckerTensorTrain.from_t3(x, n=..., r=...)` with a width below a rank truncates silently; so does backend `t3_to_ut3`. **Fixed 2026-12-07 by Part 1's `from_t3` slice** (`07_REMAINING_PART1.md`): it raises | fixed | errors |
| 83 | `TuckerTensorTrain.randn` with rank sequences of the wrong length takes `d` from the Tucker ranks and drops extras silently | reproduces | errors |
| 84 | `x + ux`, `x - ux`, `x * ux` (a ragged T3 with a uniform one) return a broken T3 through the scalar branch (same mechanism as 3) | reproduces | errors |
| 85 | `MANIFOLD.frame(ux)` returns the frame of the tensor zero-padded to the padded shape and runs on (`UNIFORM_MANIFOLD.frame(x)` raises an unpacking error) | reproduces | errors |
| 12a (high priority) | `docs/t3svd_minimal_ranks.md` (lines 44-49 and about 122) says tolerance-based `t3svd` results are minimal; false (20 of 180 runs were not). `rank_adjustment_sweep('right_to_left')` fixes it losslessly | text still present | rounding |
| 2 (high priority) | `x / y` (a T3 by a T3) raises a `TypeError` that names "float and TuckerTensorTrain" | reproduces | arithmetic |
| 14 (high priority) | Ragged `TuckerTensorTrain.stack` of different ranks fails inside numpy with numpy's message (it differs between numpy versions) | reproduces | errors |
| 22 (high priority) | `safety.frames_equal` raises `TypeError` on frame objects (it wants `.data`) and `AttributeError` on uniform `.data` | reproduces | checking, safety |

**Stopgaps to undo when A and B are fixed** (`LIBRARY_FINDINGS.md` lines 25-33, plus two the list missed, survey
24 §5.6):

- `docs/howdoi/arithmetic.md`, section "Uniform supercores": the passage "Squash a sum before taking its norm or an
  inner product" (line 676) and its code block, and ", then squash" in the Sum row of the top table;
- `docs/howdoi/checking.md`: the passages showing `to_ut3().norm()` returning zero and `ut3_norm` wrong on unsquashed
  input, and their squash-first advice (the table rows at lines 21, 22, 32 spell `ut3_squash_tails`);
- `docs/howdoi/marginals.md`: the row "Any of these for a tangent vector" and the `squash_tails` inner-product blocks
  in "Tangent vectors" and "Uniform supercores";
- `docs/howdoi/reproducible.md`: the squashed spelling for comparing uniform tangents.

More generally, every finding with a page in the table above needs that page updated when it is fixed.

####### 1b. Other unfixed defects, recorded only in slice notes

None of these is in the promoted set. Each says where the notes schedule it, if anywhere. Placing them here does not
schedule them; it keeps them beside the fixes they resemble.

| Defect | Source | Schedule in the notes |
|---|---|---|
| `tt_squash_tails` (ragged) turns float32 numpy cores into float64: it contracts with `xnp.ones(...)` of the default dtype (`backend/tt_operations.py` lines 78, 83, checked). Frames built from a float32 numpy point then have float64 cores in places | survey 10, item 3 (`P4_HANDOVER.md` §5.2) | unscheduled; "may be in the bug-fix list after Part 1" |
| A float32 numpy frame is refused by every safe-mode precondition: `safety.effective_rtol` (`safety.py:149`) picks `rtol_numpy` (1e-9) by jax-ness, not dtype, while a float32 frame's orthogonality residual is about 1e-7, so `MANIFOLD.randn(frame)`, `project`, `retract` raise "requires an orthogonal frame" (reproduced 2026-12-05). Finding C is the jax analogue; finding 54 the same rule in `allclose` | survey 10, item 7 (`P4_HANDOVER.md` 4.1; `P4_REVIEW_r1.md` #14) | unscheduled; bears on float32 end to end (§5d item 25) |
| numpy's SVD never returns on a Tucker core containing `inf`: `t3_orthogonal_representations` and every orthogonalization hang on such input (P4's checkers guard themselves) | survey 10, item 4 | unscheduled |
| `T3Frame.to_t3` reads the base point as `(D, R)` (`frame_variations_format.py` line 730, checked); the backend geometry reads `(D, L)`, which was recorded as authoritative (Nick agreed, 2026-11-14, `REVIEW_DECISIONS.md` entry 7, "noted for the maintainer; no change proposed"). Same tensor on a consistent frame; different on an inconsistent one | survey 04, item 14; survey 05, item 23 | unscheduled; whether to change it is a question (`09_DECISIONS.md`) |
| The default trust-region radius (`_initial_radius`, `backend/optimizers.py` line 1886) ties bitwise with CG's first step, so the boundary verdict and the whole trajectory depend on the last bit (BLAS, eager against jit). Options recorded: tests kept off the tie (done for 2026.5.0); a default that cannot tie, e.g. twice the Cauchy length (changes every default trajectory: own slice, benchmarks on the Darcy ladders, CHANGELOG); a relative tolerance on the boundary test (P16's suggestion; the 2026.5.0 note rejected a tolerance) | survey 26, O-1; survey 12, item 23; `dev/ci_floor_fix_2026-11-15.md` §4 | unscheduled; Nick's answer not recorded (`09_DECISIONS.md`) |
| `(x - y).norm()` loses accuracy when `x` and `y` are in different gauges (error about `eps ‖T‖²`; a frame of norm 3.7e6 read 3.9e-10 by subtraction, 4e-15 by the better route). The better route exists privately (`_tt_difference_norm`, `backend/fv_operations.py` line 318). To decide: a public function (by the backend/frontend razor, in `t3_linalg`) and whether `-` then `norm` should use it | survey 10, item 1; survey 26, O-10 | Nick, 2026-11-17: "Note for consideration later, after this refactor" (firm on timing). **Placement uncertain**: "after this refactor" may mean after Part 2 |
| Mixed forms in `t3_absorb_tucker_into_tt` and kin: a call with ragged Tucker cores and uniform TT cores that needs no padding silently returns a malformed ragged object | survey 15, item 14 | the packing plan put it in the Part 3 list (5a); "a live bug until then". **Placement uncertain**: it is silent, so it fits the spirit of this section |
| Four silent wrong answers on raw backend tuples, all `zip` truncation on unequal lengths: `t3_apply` with a short `tt_cores`; `t3_add` and `t3_inner_product` on `d = 3` against `d = 2`; `t3_to_dense` with a short `tucker_cores` | `dev/validator/FOR_THE_REFACTOR.md`, last section; survey 25, item 13 | "the matcher arc closes them" (§2). The 2026-12-04 ruling would put silent wrong answers here first; reconcile (`09_DECISIONS.md` A13) |
| On raw `.data` the engine does not check a point's cores against each other: `apply.t3_apply((B, G), ww)` with `G[1]` of left rank 1 against `G[0]`'s right rank 2 broadcasts and returns a number (reproduced 2026-12-05); only the frontend's `validate()` refuses it | survey 11, item 16 (`P12a_HANDOVER.md` §2) | "candidate for the matcher/validator arc"; as a silent wrong answer it is a candidate for §1 (`09_DECISIONS.md` A13) |
| Complex cores are accepted and `norm` is then silently wrong (39.53 against the dense 40.61); the verdict of the type survey was "refuse complex ... where the math is real" | survey 25, item 10; `dev/validator/survey/C_type_information_taxonomy.md`, G1; `FOR_THE_REFACTOR.md`, last section | unscheduled (a dtype tag in the matcher could refuse them) |
| `t3svd(..., assume_orthogonal=True)` does not check its input's orthogonality (`tucker_tensor_train.py` line 857 says so; the type survey's verdict: check it in safe mode, at the cost of Gram products per core, cached per object) | survey 25, item 12 | unscheduled |
| `ut3_apply` with garbage padding and all-True masks reads phantom rank (off by 3.4e4). Value-dependent, so no shape check can see it | survey 25, item 14 | unscheduled |
| The uniform twin of `fv_share_tucker_variations_corewise` runs silently with manifold variations and averages slices of different real widths (the ragged one raises numpy's broadcast error). Finding 103, left out of the promoted set by the orchestrator | survey 24, item 103 | after Part 2 by the classification; arguable (`09_DECISIONS.md`) |
| The Newton display's `x_norm` (`backend/optimizers.py` about line 2491) reads a uniform iterate's padding ("known gap G-2"); since 2026-12-05 only a junk-padded `x0` can reach it | survey 23 F | unscheduled; whether still live is unknown; also a Part 1 loose end (`07_REMAINING_PART1.md`, section 7.4, item 32) |
| A jax entries index out of range reads a zero column where numpy raises (a documented caveat; a value check, outside any shape matcher) | survey 25, item 11; survey 11, item 16 | unscheduled |
| `rescale_direction`: a 0-d float32 `length` does not lower the dtype (left as is in P3) | survey 09, item 30 | "candidate for the post-Part-1 fixes" |

###### What it waits on

- Part 1 finished (`07_REMAINING_PART1.md`). Finding 82 is fixed inside it, by the `from_t3` slice.
- A decision on how much process a fix gets (`09_DECISIONS.md`, `10_PROCESS.md`).


---

## Question A13: which silent wrong answers are fixed first

_From `dev/refactor/09_DECISIONS.md`, lines 409 to 429; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

**Note, 2026-12-20:** Item 29 is fixed (refused by type); item 120 is in the fitting unit. The finding numbers 103 and 115 here may be of an older numbering: unverified.

###### A13. Which silent wrong answers are fixed first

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

---

## Findings still open from the simplification arc and the redesign (2026-12-14) and from the matcher arc (2026-12-18)

_From `dev/howdoi/LIBRARY_FINDINGS.md`, lines 807 to 860; now at `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`._

**Note, 2026-12-20:** Each is also a row of a unit's page; S-numbers are the ones used there.

##### Found by the simplification arc and the redesign of frames, tangents and geometries, and still open (recorded 2026-12-14)

Lifted from that arc's notes when the redesign was closed out, so that they sit with the other findings. The arc's
record is `dev/archive/simplification_redesign_2026-12-14/`; the surveys that found most of them are still live in
`dev/simplification/survey2/` (written against the names of before the redesign: `dev/names_after_the_redesign.md`).
None is scheduled. "Checked" means run or read against the library on 2026-12-14.

**The redesign also fixed things on this page** without the page being revised: A and B above; item 32
(`assume_orthogonal` with a boundary TT rank above 1 now raises on a wide closed leg); and anything that names
`MANIFOLD.frame`, `UNIFORM_MANIFOLD`, `project` or a tangent's "variations" describes an interface that was replaced.
Re-run an item before acting on it.

###### Wrong answers and wrong refusals

| # | What | Where | Status |
|---|---|---|---|
| S1 | **A shared companion (`shared_data=`) computed at another base point of the same layer is accepted and gives a wrong answer** (7% in one case, 50% in another). It carries no identity; a cheap check is possible | the shared manifold geometry's members | open; found in the redesign's reviews |
| S2 | `truncated_svd` floors the rank at 1, so a rank-0 cap does not give the zero tensor on the ragged layer (`t3svd(max_tt_ranks=(1, 0, 0, 1))` returns ranks `(1, 1, 1, 1)`), while it does on the uniform layer | `backend/base/linalg.py` | checked: still so. Tied to the maintainer's open question on rank 0 (`dev/simplification/README.md`, T3) |
| S3 | With `alternate=False` the alignment loop can stop right after the truncating pass, which the user page and the math note say never happens | `backend/algebra/padded_frames.py`, the schedule | read: the stop is still tested after the truncating pass; the docs were not re-read |
| S4 | `contract('XaY,XaY->', a, a)` raises as underdetermined although every split of the groups gives the same value | `backend/base/contractions.py` | checked: still raises |
| S5 | `left_orthogonalize_tt_cores()` returns a tensor for which `is_left_orthogonal()` is False | `tucker_tensor_train.py` | checked: still so; whether the two mean different things was not looked into |
| S6 | `T3Weights.is_consistent_with(x)` is False for a stacked tensor and unstacked weights, yet `t3_weighted_norm(x, W)` accepts the pair | `tucker_tensor_train.py`, `t3_operations.py` | not re-run; the code is unchanged |
| S7 | The uniform orthogonal representation's `U` store differs between `jit` and eager (a legitimate other frame, probably a sign choice in an SVD), so frames made the two ways do not combine | `ufv_conversions.py` | open |
| S8 | `adam` on the manifold gives different results on the two layers (relative 2e-3): its moments live in coordinates and the layers use different gauges | the optimizers | open |
| S9 | In unsafe mode on a non-orthonormal start frame the Riesz map is not a projection, and re-applying it grows the residual (overflow warnings in one test) | `backend/optimization/optimizers.py` | open |
| S10 | Rank continuation still reduces the old point to minimal ranks on a corewise geometry, which the optimizers no longer do for `x0` | `optimizers._padded_from` | open |

###### Messages, comments and statements that are false or unhelpful

| # | What | Where | Status |
|---|---|---|---|
| S11 | Fourteen signature comments on the SVD functions state a per-singular-value cut ("removes singular values satisfying …"); the code uses the tail-Frobenius rule. Five rank bounds and two return shapes there are also wrong | `backend/base/linalg.py` | `truncated_svd`'s own comment is fixed; the other fourteen are not |
| S12 | The regularizer's guard against a stacked point gives a reason that is no longer true; whether a regularizer on a stack can now work is not known | `backend/optimization/regularization.py`, `require_unstacked_for_regularizer` | open |
| S13 | A `c` of the wrong shape to `probe_transpose` raises from inside the engine, naming an internal variable (`the held JtJp_seed[0] has shape …`) | the frame's transposes | checked: still so |
| S14 | The message of the uniform `from_point` on a point with wide boundary legs speaks of minimal rank, not of the boundary | the uniform frontend | not re-checked |
| S15 | The uniform tangent and `project_ambient` at `d = 1` are not implemented (the maintainer's ruling), and the error says little | `utv_operations.py` | open by decision; the message could improve |
| S16 | `UT3Masks` and some `ut3_` docstrings still say masks are "canonically a prefix" | the uniform frontend and backend | open |

###### Not independent, or chosen by a stand-in

| # | What | Where | Status |
|---|---|---|---|
| S17 | The dense reference calls the library's `dense_probe`, `dense_apply`, `dense_entries`, so it is not independent of what it checks | `backend/reference/sampling_definitions.py` | read: still so. Also candidate T16 of `dev/simplification/README.md` |
| S18 | The safe-mode tolerance is chosen by "is this a jax array" as a stand-in for float32 | `safety.py` | read: still so |
| S19 | The uniform manifold geometry in the backend reads masks from two places: `inner` from the masks the geometry object holds, `riesz`, `retract` and `lift` from the frame in the call. They agree on every path the optimizers reach; a direct backend caller who passes another frame gets them on different masks | `backend/optimization/geometry.py` | open; a check in the geometry, or `inner` taking the masks, would close it |

##### Found during the matcher arc, 2026-12-18 (open)

- **`T3Tangent.stack_frame` and `UT3Tangent.stack_frame` (and the cotangents') fail on leaves whose frames are already stacked.** It is
  written as the inverse of `unstack_frame`, whose leaves are at unstacked frames; `tv_stack_frame_stack` counts a leaf's own frame axes as tangent
  axes, so the new axes land after them in the coordinates and before them in the frame, and the constructor refuses the result ("disagree on
  C"). Three tangents at a frame with `C = (4,)`, with `K = ()` or `(2,)`: raises on both layers, before the arc too. Either a limitation to state
  in the docstring or a case to support.

---

## The backlog ("Part 3"), whole, for the re-triage

_From `dev/refactor/08_ROADMAP.md`, lines 872 to 1267; now at `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`._

**Note, 2026-12-20:** Only the items with a clear identity were placed in units on 2026-12-20; the rest is to be read line by line in this unit's re-run, each line to the unit its region names. "Part 3" is not a unit.

##### 5. Part 3: the backlog

###### Purpose

Work that is wanted but has no slot: items parked by the arcs of the refactor "for after Part 2", the rest of the
how-do-I findings, and the backlog that predates the refactor. The maintainer, 2026-11-20 (tentative): "let's make sure
we take a moment to consider the backlog. We may make another Part 3 from the backlog before release." He chooses what,
if anything, goes into it.

###### What is already decided

Little: the items below carry their own rulings. The packing arc's rulings upstream of sampling stand, with only their
timing moved (5a). The `fit(...)` facade was deferred to a later release (`CLAUDE.md` still says "1.1", the old version
naming).

###### Inputs

- `dev/archive/handoff_2026-12-05_pre-consolidation.md` (the old `dev/HANDOFF.md`), its backlog (lines 310-503);
  survey 26 §5 (all 51 items, with whether the refactor changed their footing).
- `dev/archive/graded_messages_2026-12-05/PACKING_PLAN.md` §10 and `PACKING_INVESTIGATION.md` §10.7-10.9.
- `dev/howdoi/LIBRARY_FINDINGS.md`, `FEATURE_IDEAS.md`.
- `docs/contributor/deferred_and_rejected.md` (the rendered ledger of deferred items).
- `dev/paper_scope.md` (the toolbox reference paper).
- `dev/archive/consolidation_2026-12-05/zeroing_validation/LIBRARY_SURVEY.md` and
  `dev/archive/graded_messages_2026-12-05/implementation/JUNK_RULE_SURVEY.md`.

###### The items

####### 5a. Parked by the packing arc for after Part 2

1. **Reads that depend on the padding.** The padding is don't-care junk, so a real value must not depend on what is
   in it. The 2026-12-05 library survey (`dev/archive/consolidation_2026-12-05/zeroing_validation/LIBRARY_SURVEY.md`)
   found six places where one does; `b58752e3` fixed some of them. What remains is unknown: start from the survey.
   (The audit for "canonical" outputs that this item used to describe was withdrawn on 2026-12-06 with every rule
   about what a function leaves in its padding; `09_DECISIONS.md`, C.10.)
2. **The packing investigation's rulings upstream of sampling** (standing; only the timing moved; Nick's caution on the
   pad-safe move: "very tricky"). Some of these functions were touched after K7 (`b58752e3`), so re-check each:
   - `tt_left/right_orthogonalize` always return both results (the frontend `left/right_orthogonalize_tt_cores` too,
     whose annotation is wrong today when the flag is set);
   - the pad-safe sweep moves into its own uniform function over a private sweep core: **a move, not a rewrite, checked
     bitwise** (pinned by `TestPadSafeFrame`, `TestPadSafeSvd`, `TestPadSafePinnedCompletion`, pad-safe cases in
     `test_dispatch.py` and `backend/test_uniform_fitting.py`; reasoning in `docs/pad_safe_svd.tex`);
   - `t3_orthogonal_representations` becomes ragged only; the pad-safe sweep becomes the body of the uniform
     `ut3_orthogonal_representations` (with the per-step masks moved from `fv_conversions.py`); the unmasked uniform
     path, which has no caller and is unsafe, is deleted;
   - `fv_to_t3` ragged only (a uniform twin only if needed);
   - masks required on `down_orthogonalize_tucker_supercores` and `up_orthogonalize_tt_supercores`; `content`
     required on `ut3svd_supercores` (its plain path returns up to 1.0 in the padding; exported but uncalled);
   - the rank functions: a shared `Ranks` type variable; mixed tuple/array inputs a clear structural error in
     `compute_minimal_ranks` and `compute_orthogonal_representation_ranks`; remove `use_jax` from those and from
     `compute_raw_sweep_ranks` ("a random dinosaur that survived the meteor", Nick);
   - annotations and stated zero-padding preconditions of `tt_reverse`, `tt_squash_tails`, `t3_absorb_tucker_into_tt`;
     mixed forms become a structural error (the silent case is in §1b);
   - `ut3_to_t3`, `ut3weights_to_t3weights`, `ut3frame_to_t3frame`, `ut3variations_to_t3variations`,
     `ut3frameweights_to_t3frameweights`: one recursive tree type each (a 3.9-compatible forward reference); check how
     autodoc renders it.

   (Survey 15, items 5, 9 to 15; survey 16, item 23; survey 26, O-35; `PACKING_PLAN.md` §10.)
3. **A `sample_weight` factor** (shape `W`): a named factor of one fixed shape, to be earned by a structured case (Nick
   envisions outlier weighting: varying along samples, constant along slots and the edge). Until then a per-sample
   weight is a full weight, costing `y`'s memory on the probe kind. P18 measures T3Polynomial's per-sample-and-slot
   weight as a full weight; that measurement decides (`07_REMAINING_PART1.md`). (Survey 26, O-33; survey 15, item 28;
   survey 13, item 24.)
4. **Out of the packing arc's scope, never planned:** a non-diagonal data metric (see 4d item 38) (survey 16, item 28).

####### 5b. The rest of the how-do-I findings, and the feature idea

The list stays in `dev/howdoi/LIBRARY_FINDINGS.md` (survey 24 §5.1 has all of it in one table, with severities and the
status of each; that table is the source for every number below). It holds about a hundred findings outside the
promoted set. By kind:

- **Missing functions or layer asymmetries:** 1 (no `__radd__`/`__rsub__`), 7 (no `/` on `UT3Tangent`, `T3Variations`,
  `UT3Variations`), 9, 13, 15, 16, 17 (partly moot), 18a, 20, 21 (no backend whole-tangent ragged/uniform conversion;
  the razor may call for one), 23, 36, 40, 45, 59, 67, 69, 71 (no function weights a mode's index), 74, 77, 97, 99,
  104, 108, 114, 25, 26 (`jet_contract` takes only the group letters `P`, `W`, `K`, `C`; `over_orders` has no default
  and `GroupLengths` needs all four fields; branch only), 52 (`tree_to_jax(u.data)` raises on a `T3Tangent`; no
  backend `tree_to_numpy`; `common.to_numpy` and `is_jax_ndarray` are lambdas, unlinkable in the API reference).
- **Misleading or raw errors:** 5, 12, 27, 35, 50, 53, 68, 70, 107, 109, 110, 111.
- **Wrong or stale documentation:** 10 (`t3svd` "numerically-zero tail is dropped"), 12b (an untested lower bound;
  add a test), 28 (P19), 34 (`save`/`load` extension), 37, 56, 57 (the orthogonal representations represent `2d·x`, a
  trap), 58 (unverified), 63 (a signature comment's store order), 75, 76, 79, 91 (partly fixed), 96, 98.
- **Behaviours worth knowing; possibly naming:** 8, 19, 38, 39, 41, 42, 43, 44, 47, 48, 49, 54, 60 (`is_consistent`
  differs between release and branch: a release-notes item), 61, 62, 65 (`resize` truncates), 66, 73, 81, 100, 105,
  113, 121, 78 (`t3svd`'s rank arguments in opposite orders: frontend `(max_tucker_ranks, max_tt_ranks)`, backend
  `(x, max_tt_ranks, max_tucker_ranks)`).
- **Silent but classified as the caller's contract, by design, or jax's (not promoted by the orchestrator):** 46, 72
  (partly addressed), 86, 87, 95, 102, 103, 115 (no random constructor takes a
  `seed` or `rng`; see 5d item 13). 103 is listed in §1b.
- **Possible bugs, unverified:** 64 (`TuckerTensorTrain.zeros` with zero ranks reports non-minimal ranks, and the
  padded-frame code uses it as the zero tensor), 80 (`has_numerically_minimal_ranks()` True on a zero tensor; one
  agent's run).
- **Inconsistencies:** 88 (weight stacks), 89 (uniform `+`/`concatenate` duality holds on ragged only), 90, 92, 93
  (checkers' fixed `atol=1e-9` against the ambient tolerance), 94 (safety-mode controls), 101, 112 (the backend
  validates almost nothing; the matcher arc), 51 (old jax, see 5f).
- **Need the maintainer** (`09_DECISIONS.md`: 29 and 120 in A13, the gauge group in A24, the reciprocal guard in
  A19): 29 (`COREWISE.retract` on a manifold tangent returns a wrong point silently; he is undecided: "Look into it
  later"); the gauge group 106, 116 to 121 (a mirrored-gauge vector, e.g.
  after `reverse()`, is refused by `MANIFOLD.inner`/`norm` though correct; mixed gauges give wrong inner products;
  tangent `allclose` compares coordinates; weighted metrics check no gauge; 120: fix `tv_align_padded_frame`'s
  docstring or gauge its input, "Nick's call"), with the idea of a check that accepts both gauges at the same cost, or a
  general "centre-k" gauge check; and the reciprocal-weight guard (`T3Weights.reciprocal()` is `1/w` on every edge;
  candidates `1/max(eps, sigma)`, which he recalled as the intended form, `1/sqrt(sigma² + eps²)`, Tikhonov; "an open
  design question for now", with the Grasedyck-Kramer revisit).
- **Cleanup:** 18 (a commented-out `t3_sum_stack` in `backend/t3_operations.py` line 237).
- **The feature idea** (`FEATURE_IDEAS.md`): compress a dense array that does not fit in memory, slab by slab
  (`t3svd_dense` per slab, widen, add, round). The critic showed the error guarantee is about `K·eps` for `K` slabs,
  not `eps`; as a feature it needs a real error analysis, slab axis and size, intermediate ranks, and a comparison with
  fitting from samples. Not planned, not decided. Program: `dev/howdoi/drafts/slab_compression/compress_slabs.py`.
  (Survey 24 §5.3.)

####### 5c. Features and design work

5. **The `fit(...)` facade** (the largest single item): automatic geometry, optimizer, ranks and `x0`, rank
   continuation and validation, for "the standard user, no fiddling". The Newton-schedule hooks are its seam; it is the
   only layer where a data-preparation keyword might return (a remark of Claude's). (Survey 26, O-23; survey 03,
   item 67; `CLAUDE.md`, "Open questions".)
6. **The Grasedyck-Kramer `SingularValueRegularizer`**, and the weighted-layer follow-ups: weighted `+`, `-`, scale and
   Hadamard product, plus an optional thin container. Both layers have the primitives. Goes with the
   singular-value-weight question of 5b and `weights.md`. (Survey 26, O-24.)
7. **Riemannian Adam**: an Adam with transported moments and a coordinate-free second moment (new design work); and,
   not recommended, a deterministic frame at a degenerate spectrum. **An entry in `docs/contributor/deferred_and_rejected.md`
   is owed and does not exist** (grepped: only a line about the switch mentions `adam`). Background: Adam on a manifold
   was never reproducible to rounding (a 35-commit bisection, 2026-12-02); Nick: "I don't think adam actually makes
   sense on the manifold because the entries of the representation have no meaning there." (Survey 23 E; survey 01,
   item 16; `ADAM_MANIFOLD_INVESTIGATION.md` §4-§5; decision log 123.)
8. **Re-gauging for corewise optimization**: an option on the corewise optimizers (or retraction) with a period and two
   modes, `'orthogonalize'` (canonical form, optionally spreading the norm; reset Adam's moments; L-BFGS pairs transform
   exactly) and `'balance'` (a positive scalar per core equalizing norms; carries optimizer state exactly). Defaults to
   be chosen on Darcy ladders, not CPU microbenchmarks. Recorded as "agreed" (Nick agreed, 2026-11-20, "for after the
   refactor"), but a whole design in a backlog entry: treat it as a proposal. Caveat: the carried objective has to be
   recomputed after any step that changes `x` between iterations. (Survey 26, O-14; survey 11, item 14; survey 12,
   item 25.)
9. **Forward-only probing** (a probe with output for some modes only; T3Polynomial would use it): "Nice to have not
   need to have" (Nick, 2026-11-16); one more step function in the engine. (Survey 26, O-42; survey 03, item 55.)
10. **Shared sample vectors**: compute `xi` once per sharing group when its modes get the same sample vector (parked by
    Nick as "low priority and not worth it at this time"; row 8.5). About fifteen lines ragged; the real work is the
    uniform gather, a safe-mode check and the group map in the compile key. Applies to T3Polynomial's main fit.
    (Survey 04, item 35; prototype in `dev/archive/graded_messages_2026-12-05/scripts/parked/`.)
11. **Weights on internal edges as (pseudo-)inner products**, and orthogonality with respect to them: parked by Nick
    "for another arc". (Survey 03, item 54; survey 08, item 7; survey 05, item 25.)
12. **Unsummed per-sample blocks from the oracle**, and their low-rank structure (with `sum_over_samples=False` the
    engine materializes each sample's `g`/`JtJp`/`Kp` block dense, though each is low rank): "wait for a use case"
    (Nick, 2026-11-20, a lean). (Survey 26, O-11; survey 11, item 13.)
13. **The default weight may change** "if and when we figure out a more robust 'just works' method" (row 2.5); the two
    data estimates (a direction length and a coordinate scale, computed inline in an example, not shipped) after "more
    in-depth investigations on scaling". (Survey 03, item 64; survey 05, items 26, 30.)
14. **The Grasedyck-Kramer frame metric cannot be plugged into a `Geometry`.** The metric on tangent coordinates is
    fixed per geometry, so `T3FrameWeights` (the Grasedyck-Kramer preconditioner) cannot be given to one, and a
    preconditioned manifold needs a hand-written geometry. Unscheduled. (Survey 13 §5 E, item 20: the sampling audit's
    point P2, `dev/archive/graded_messages_2026-12-05/SAMPLING_AUDIT.md`.)
15. **No input-space weighting exists anywhere.** For probe, an input metric `M_i` on mode `i` would act as a data
    metric `M_i⁻¹` on that mode; the only route today is scaling the inputs. Nick: it can be done by preparing the
    data; no decision recorded; not asked for. Unscheduled. (Survey 13 §5 E, item 21: audit point D6; survey 02,
    item 64.)
16. **`T3Tangent` holds both tangents and cotangents** (the tangent transposes return an ungauged cotangent typed as a
    `T3Tangent`): "left as it is for now; a known pun" (Nick, 2026-11-24). (Survey 13, item 19; survey 14, item 14.)
    Related, optional: the unscale functions could carry the input type `X` (survey 14, item 13).
16a. **`backend/jets.py` holds both sides of the objective line** (audit point N4): the objective-free input jets
    (`affine_jet`, `index_to_one_hot`) beside the objective-side weight functions (the per-kind data metrics, the
    dual-jet functions, `derivative_block_weight_to_taylor`, `prepare_*_derivative_data`). The audit's L2(ii) proposed
    splitting the module or documenting its weight half as fitting-side; the packing arc moved the checkers to
    `backend/packing.py`, the rest is open and follows A1 of `09_DECISIONS.md`. (Survey 13 §5 E, item 22:
    `SAMPLING_AUDIT.md` N4.)
17. **I-36: which Newton mode a continuation level should start in** (Gauss-Newton or exact; Nick leans exact with the
    warm start). The data are mixed (from the library start the switch beat both; from the aligned start exact won,
    mostly at one level; one hypothesis untested; two arms never finished). The fitting layer was rewritten, so re-run on
    the new code. Inputs in `dev/archive/curvature_impl_review_2026-10-29/shared_exp/`. (Survey 26, O-8.)
18. **The switch's other deferred items** (in the ledger): switching back, a delayed tracking start, a product-free
    trigger, a secant update, carrying state across calls, public helpers, lift diagnostics on Gauss-Newton rows. And a
    **jitted tracking product** (at most 3.3% of a switch run's wall time; "no need for more elaborate options at this
    time", Nick, 2026-11-13). (Survey 26, O-6, O-7.)
19. **A public reader of a call's names**, a one-call helper on `computed_names`, and a frontend entry to the engine:
    each "not now; maybe later if a need arises". (Survey 03, items 61, 62; survey 06 §5 F; survey 11, item 12.)
20. **Drawing a variable's picture and its dense contraction from one specification**: "not examined" (survey 03,
    item 68).
21. **A display for the other optimizers** (through `callback=`) and per-stack tables for batched fits: low (survey 26,
    O-47).
22. **The standalone grouped-contractions library**: parked (survey 26, O-30).
23. **The toolbox reference paper** (`dev/paper_scope.md`; ACM TOMS target; independent of releases): walk the 11
    groups (numbered algorithm, prose, or omit); decide the "design principles" thread; cosmetic doc cleanups; move two
    verification scripts to the research repo; the `method_porting_plan.md` deletion (Nick's call); the skeleton;
    extract three nuggets while writing. Group 6 (sampling) and the notation map describe the pre-refactor layer and
    need rewriting; the paper is now to be written in Taylor form. Its "live-file cleanup" item looks done. (Survey 26,
    O-29; survey 04, item 32; survey 03, item 58.)
24. **Zenodo DOI** (Nick, later); the dead `gh-pages` branch (optional) (survey 26, O-31).

####### 5d. Numerics, dtype, randomness

25. **float32 end to end**: a float32 fit comes back float64 (38 default-dtype constructors in eight backend modules
    upstream of the jet kernels in 2026-10). A patch exists
    (`dev/archive/curvature_impl_review_2026-10-29/slices/float32_end_to_end_followup.patch`) but targets the
    pre-refactor code; the engine now follows an absorbing dtype rule (jax over numpy, lower precision over higher).
    Re-derive: each scan start takes the dtype of its scan's operands; a mixed-dtype jax test per site. Related: §1b's
    `tt_squash_tails`. (Survey 26, O-16; survey 04, item 29.)
26. **Legacy random numbers**: move the random constructors off the global `np.random` stream to explicit
    `Generator` / jax-key arguments (the cause of two known flakes; also how-do-I finding 115). (Survey 26, O-17.)
27. **The uniform tied projection clips** (`ufv_share_tucker_variations`): it clips at the padded dimensions and does
    not mask padded group levels: 17% off ragged at a near-singular point; not robust to garbage in a hand-built
    companion. The zeroing guidelines now bear on it; needs its own bit-identity run. (Survey 26, O-19.)
28. **S7b follow-ups**: carry the operand scale through `normalized`, `sum_tangents`, `unstack_tangents`; a
    `UT3Tangent.__truediv__` (still absent); a faster `corewise_stack_norm` (safe-mode `±` 4 to 6 times slower since
    S7b). (Survey 26, O-21.)
29. **The audit items from 2026.4.0 and the store rename**: canonical bases (sign canonicalization) at the
    representation level, so representations of one point in different bases give the same hint-free start; the code's
    `H` for companion centers collides with the frame-variations `H` (the refactor's centers `(Vc, Hc)` may bear on it);
    the shared note's `V̇_i`, `Ẇ_i` are not store letters; a `functools.partial`-free uniform loop; the dependence of
    `ranks` on sharing (with 5a's rank functions). (Survey 26, O-5.)
30. **`Kp` with curvature damping above zero**: the lifted direction is then not exactly the tangent, so the twin
    relation between the frame's dots and the base point's is not exact; "not examined". (Survey 08, item 2; survey 05,
    item 29; survey 03, item 28.)
31. **A padded uniform frame as a further exception to `M Mᵀ = I`** (`M Mᵀ` a projector): not checked (survey 08,
    item 6).
32. **The squashed-tails audit**: functions outside the refactor that require or assume squashed boundary ranks; and
    the question of the library's frames being squashed by default ("not spoken of"; `09_DECISIONS.md`). (Survey 03,
    items 50, 56; survey 04, item 16; survey 05, item 24.)
33. **Center-core consistency**: the engine checks nothing numerical about the centers against `(D, L)`; whether a
    check is owed anywhere is unknown (possibly with the backend checkers). The frontend's safe-mode refusal of a zero
    weight in the dual-jet conversion (O-20 of the plan review) did not survive the per-kind split: since K1 the
    frontend has no dual-jet conversion, and the backend `probe_dual_jet_to_jet` / `apply_dual_jet_to_jet` divide by a
    zero weight silently, as documented (`backend/jets.py` lines 505, 516); what remains is whether a check is owed in
    the backend. **Placement uncertain.** (Survey 08, item 15; survey 06 §5 F.)

####### 5e. Uniform-layer padding leftovers

Items 34 to 36, 38 and 39 were withdrawn on 2026-12-06 with the rules about padding (`09_DECISIONS.md`, C.10): they
listed results that keep junk in their padding, areas the padding surveys did not cover, a public "junk-in" checker,
and what the K7 test guard did not catch. What is left of item 37 is not about padding:

37. **Recorded and not changed**: the batch's `take` does not refuse a `y` with a sample axis of 1; `LocalModel.batch`
    rebuilds its wrapper on each access (decision 205); the frontend `fitting.LeastSquaresBatch(...)` constructor
    accepts any member kind until checked. (Survey 01, item 26; survey 21, item 23; survey 02, item 59.)

####### 5f. Tests, CI and tooling

40. **jax 0.4.30 and `vmap`**: `jax.vmap` rebuilds pytrees with bare placeholder leaves; the validating constructors
    then fail (`jax.vmap(lambda y: y.norm())(x)` over a stacked `TuckerTensorTrain` raises on the floor jax). Ruled for
    now: nothing repaired; P19 adds a sentence to `docs/batching_and_stacking.md` §7. The repair, if Part 3 takes it
    (Nick, 2026-12-03: "make a note of this in the list of things to consider for Part 3"; `vmap` "nice to have, not
    worth bending over backwards for"): one shared helper in each validating class's unflatten, like `common._rebuilt`
    (about a dozen of 21 classes; needs `vmap` tests). Related, left: a wrong `in_axes` over a `PackedVectors` on old
    jax surfaces as an `AttributeError` from its `repr`; jax 0.4.30's `pjit` explain-cache-misses path (a debugging
    option) rebuilds from a class named `Leaf`, which `_rebuilt` does not let through (seen and not acted on,
    `K4_partA_HANDOVER.md` lines 294-295); `_rebuilt` lets an `object()` returned by a `tree_map` through;
    `vmap` over a `PackedVectors`' mode axis is unsupported and not always refused. (Survey 26, O-13; survey 19,
    items 24 to 27; survey 01, item 15.)
41. **CI's documentation-doctest step stops at the first failing page** (see `07_REMAINING_PART1.md`, section 7.5,
    item 34; the question is `09_DECISIONS.md` A20).
42. **Sphinx `-W` misses dangling roles** (`nitpicky` is off): about 80 short references render unlinked on the touched
    modules' pages, and one role (`t3_unscale_coordinates` on `t3toolbox.fitting`'s page) does not resolve. Turning
    `nitpicky` on was never scheduled. P19 may take the references (`07_REMAINING_PART1.md`). (Survey 22, item 23;
    survey 20, item 9; survey 19, item 19.)
43. **Test time**: the reserve cut, the four-site half of `TestJetsTwoWays::test_every_variable`
    (`tests/test_sampling_definitions.py`; saves about 74 s on the floor; loses the only full-degree check of the 22 edge
    variables against an independent route; "leave the tests in for now", Nick, 2026-11-20); `test_dispatch.py`'s
    `jet_contract` jit test (about 53 to 60 s) and the dense test (about 20 s). Caveats when trimming: step-count tests
    cannot see the `K_{grad f}` curvature term (Hessian-level tests guard it); the law tests are homogeneity tests,
    blind to a constant factor and to the `(c, ww)` swap; exact Newton counts from a zero-padded restart are a draw over
    the BLAS kernel; ties of shared factors need to be exact by construction in any perturbation study; high-order probe
    tests need many modes (probe derivatives vanish above order `d-1`). (Survey 26, O-15; survey 10, items 23, 24;
    survey 14, items 17 to 20; survey 04, item 23.)
44. **Small test cleanups**: the reference's independence guard misses three contrived routes (`__globals__`,
    `__builtins__`, reading `_`); the hostile helpers' junk under plain `python -m unittest` depends on test order
    (decision 186). (Survey 09, item 23; survey 21, item 22.) The others are Part 1 loose ends (see
    `07_REMAINING_PART1.md`, section 7.3, items 14, 19, 20, 23, 24, 26, 27; section 7.2, items 6, 7, 10, 12).
45. **Verification debts from the first design** (status unknown; check before relying on them): the sort of
    exact-equality assertions (see `07_REMAINING_PART1.md`, section 4, item 9; counted 37 + 17 + 9 and 36 + 24 + 10
    in 2026-11); the pairing identity as a test with its corrected scope; review 2's F19 list (tests indexing
    the sweep tuple; the closed-form memory floors; dispatch rows for each new public backend function); whether the
    ambient transposes' input law (`InputLaw.ambient`, deferred from M1 to M4) was built. (Survey 04, items 18 to 21;
    survey 13, item 31.) Also from K1: the positional-binding extension of `k1/diff_audit.py` and the whole-K1
    weights audit with merged reasons were never done; reviewer 10 judged the structural argument enough (a full
    weight has `r`'s rank, so a block table passed as a full weight is refused wherever the data have a sample or
    stack axis); probably moot, drop after a look
    (`dev/archive/graded_messages_2026-12-05/implementation/K1_part5_HANDOVER.md` §8; survey 18, item 19; survey 22,
    item 27).
46. **Carries between the packing slices whose closure was never reported**: about thirty small items (message
    wordings, refusals that do not name `.unpack()`, annotations that leave out numbers). Most are probably closed;
    verify once against the code, then drop. Already settled: the bool beside integers in a uniform index, an index at
    `W = (0,)`, `pack_batch`'s raw `IndexError` and the 121-column line in `jets.py` are closed (see
    `07_REMAINING_PART1.md`, appendix); the "got a int" message is a Part 1 loose end (see `07_REMAINING_PART1.md`,
    section 7.4, item 30). Also unscanned: callers in the research repo of the 18 ragged faces on uniform
    objects. **Placement uncertain.** (Survey 02 §5.10, items 66 to 79; survey 22, "Unscheduled, or status unknown",
    items 15 to 31; survey 19, item 31.)
47. **Gate tooling** (the SIGTERM limit, `-rx`): see `07_REMAINING_PART1.md`, section 7.5, item 37.
48. **The local floor environment**: add `pytest-xdist` and `pytest-subtests` to the `tttt` env so floor checks run in
    parallel; and which local env is the floor gate (`tttt` has numpy 1.22, CI's floor 1.26) is unclear
    (`10_PROCESS.md`). (Survey 26, O-2; survey 22, item 24.)

####### 5g. Documentation and records

49. **69 deferred rows of the glossary docs pass** (`dev/glossary_naming_decisions_status.md`): 7 were fixed by hand
    (`51782061`) but are still marked deferred (re-mark them); 62 are math-note rows, each waiting for its note's next
    rebuild (`docs/exact_hessian_two_hole.tex` 37, `padded_frame_cone.tex` 12, `pad_safe_svd.tex` 8,
    `symmetric_probe_derivatives.tex` 4, `shared_t3_math.tex` 1). The refactor's renames may need more than these rows.
    Also `docs/padded_frame_cone.tex` line 51 still says `\author{T3Toolbox 2026.4.0}`; `docs/pad_safe_svd.tex` lines
    29 and 336 cite `dev/review_2026-08-22/` (now under `dev/archive/`): fix and rebuild the PDF. (Survey 26, O-4,
    O-22 e.)
50. **Ledger lines owed in `docs/contributor/deferred_and_rejected.md`** beyond Riemannian Adam (item 7): ambient
    transposes with jets are a deliberate gap ("no plan to add them"); what stays deferred of jets in several variables
    (the fast algorithms). P19 may write some of these (`07_REMAINING_PART1.md`). (Survey 05, items 32, 33.)
51. **The 2026.2 recon backlog** (re-verify each before starting): frontend access to `edge_condition_numbers` and
    `t3_tie_tucker_factors`; uniform `share`; `reverse`/`stack` on `UT3Weights`/`UT3FrameWeights`; the
    `shared_geometry.py` signature pass; `T3Weights`' `len=d+1`; `t3_stack`'s docstring; `core_shapes` against
    `get_core_shapes` (both still in `tucker_tensor_train.py`); the R2-12/R2-13 review leftovers; a default-path
    doctest pass; `fv_share_tucker_variations`' mixed-backend inference; a `docs/conf.py` cross-reference variant for
    the dead `:py:func:` links. (Survey 26, O-28, O-22 a and c; detail in the archived handoffs.)
52. **Two wrongly named private identifiers** (matricization against unfolding): `backend/padded_frames._unfold` /
    `_fold`, and the test `test_compute_minimal_ranks_matches_matricization` (cited in `docs/t3svd_minimal_ranks.md`
    and `tests/test_sharing.py`). Reported, no rename proposed. (Survey 26, O-46.)
53. **`TuckerTensorTrain.__mul__` carries an unused `use_jax=None`** (`tucker_tensor_train.py` line 2066). (Survey 26,
    O-45.)
54. **The earliest notes' losses** (`API_IMPACT.md`): downstream code calling backend kernels by name; how
    `padded_frames.py` and `uniform_padded_frames.py` treat the carriers (not read); `dev/` tooling such as the rename
    scripts (which hard-code `dev/store_rename_slices` and do not run from the archive). And the `implicit_probing`
    README of T3Polynomial calls its outputs "a Taylor coefficient" though they carry no `1/k!`. (Survey 04, items 27,
    41; survey 26, O-50.)
55. **The abandoned Claude doc** (`https://claude.ai/artifact/PvTCvDZBKaPKqRTnntH42s`, "far behind the files" since
    2026-11-19): retire it or rebuild it (`09_DECISIONS.md`). The notation checker scripts no longer run against the
    library: keep as records. (Survey 08, items 10, 11; survey 04, item 28.)
56. **Housekeeping.** Done in the consolidation of 2026-12-05: the Newton display plan, the per-mode weighting
    plan, the two data-shaped residual weight documents and the broken benchmark script were moved to `dev/archive/`
    (dated names), and the stale compiled caches at the top of `dev/` were deleted. Still open: move the untracked
    `dev/check_t3svd_retraction_second_order.py` to the research repo; fix the stale paths in
    `dev/glossary_naming_decisions*.md` (moot once they are folded and archived, item above). (Survey 26, O-32,
    O-49, O-51.)
56a. **Lines past 120 columns since the backend moved into folders** (2026-12-06). The longer module paths pushed 251
    lines past 120 columns: 244 of them by 13 characters or fewer, 167 of them docstring prose in the library (mostly
    cross-references). Nothing fails. Nick, 2026-12-06: fine for now, to be considered for Part 3. Re-wrapping means
    re-flowing about 200 docstring paragraphs, so the diff has to be read for diagrams and aligned comments. (The
    move's plan and script: `dev/archive/backend_folders_2026-12-08/`, in the archive once swept.)
56c. **The parked note on the ambient derivative transpose** (`dev/parked_ambient_derivative_transpose_note.md`,
    moved out of the contributor guide on 2026-12-07). Its mathematics is kept; it was written for the removed
    `*_derivatives` functions and uses derivative scaling where the library now uses Taylor coefficients. To be
    rewritten in terms of jets if the ambient derivative transpose is taken up (Nick, 2026-12-07).
56b. **Padding: a possible design, to consider** (Nick, 2026-12-06). For now there is no rule: padding is don't-care
    junk, nothing is promised about what a function leaves in it or about `nan` and `inf` in it, and it may be masked
    by any means (the released principle; the zeroing guidelines page and the K arc's rule were withdrawn that day).
    The design to consider: a function's real outputs do not depend on what is in the padding of its inputs, `nan`
    included; padding is selected away from operands before they are used; what a function leaves in its padding stays
    unspecified. Known costs: a selection must be applied to operands, not results, or gradients are `nan`; it gives
    up masks that double as weights; the guarantee needs a stated scope; comparisons and guards must read real
    entries only; every uniform number passes through the three mask functions. The measurements are in
    `dev/archive/OPEN_QUESTION_masking_mechanism_2026-12-06_resolved.md`. Done on 2026-12-06 with the withdrawal: the
    K arc's tests of `inf`/`nan` junk and of zero output padding were removed (the test helpers put finite junk in
    padding), the docstrings' padding guarantees were removed, and these notes were brought in line. The code was
    left as it is.

####### 5h. Downstream: T3Polynomial's migration

**Placement uncertain**: after Part 1 for T3Polynomial itself; P18 only dry-ports its main fit without changing it.
Source for all three: survey 04, items 39 to 43 (`T3POLYNOMIAL_JET_USE.md` §4, `T3POLYNOMIAL_SCALING_SURVEY.md` §4).

57. **What breaks loudly**: the bare `(J+1,)` weight vector (scripts `s05`, `s00`, `tests/test_fitting_recovery.py`);
    `tests/test_jets_identities.py` (uses a deleted dense oracle); scripts on private backend API; `docs/offset_orders.tex`
    and `jets.py` lines 28-37 need their Taylor forms; `newton_cg(geometry, 'probe_derivatives', (ww, pp), data, x0,
    order=, weight=)` and `{'chunk_size': None}` go when P17 deletes the old call form.
58. **What breaks silently**: converting to Taylor only at the `newton_cg` call would leave about 20 comparisons of
    model outputs against stored derivative data wrong by `j!` per slot, likewise hand residuals and a derivative-data
    weight beside Taylor data (24 times too low at slot 4); its `kappa_auto` grows by `(J!)^(1/J)` if its data move to
    Taylor coordinates ("T3Polynomial's to pin, not the library's").
59. **To verify**: a weight of exactly zero removes a block entirely (how it masks dead cells); its production
    `uniform_jax` runs, whose input edges (`n+1`) differ from the output edge (`m`), are a test case worth keeping for
    the packing path.

####### 5i. Overtaken: backlog items that no longer apply

| Item | Why it no longer applies |
|---|---|
| The leftover-chunk overshoot (`max_chunk_size_within`, `_wchunked_sum`) | the code went with the old kernels in K0 (`282b46a9`); its lesson is 4d item 35 |
| The data-shaped residual weight (`dev/archive/data_shaped_residual_weight_plan_2026-09-03_superseded.md`, deferred 2026-09-03; also review finding F17) | K1's `block_weight` times `full_weight` is the product the 2026-09-03 reviews recommended; what remains is the `sample_weight` factor (5a) |
| Optional `_blm.hvp` routing for the frontend exact `hessian(p)` | `_blm` was removed in P16 (`eb4d5732`) |
| The frontend-only `chunk_size='auto'` derivation (2026.2 recon backlog) | chunking is gone until Part 2 |
| The `(order+1)+W` tuple comma (2026.2 recon backlog) | `order` is now a tuple; probably moot |
| `make_newton_display`'s backend uniform validation packing (2026.2 recon backlog) | the packing arc changed its footing; probably moot (verify) |
| Confirmations owed from the jets plan | `error_table=True` was confirmed on 2026-11-19 (target decisions); the doctest added to `jets.py` outside the process "for him to verify" no longer exists (K1 split `data_metric` by kind and the case is now refused) |
| A public "base point as a tangent" operation | the backend now exports `fv_base_point_tangent` / `ufv_base_point_tangent`; whether a frontend operation was also meant is unknown (verify, then drop) |
| Six `u_*_corewise_transpose_vs_ragged` oracle-harness checks excluded since 2026-08 | the corewise transposes were rewritten; probably moot (unknown) |
| Iterate-dependent weights forcing a recompile | weights are data now; "a new weight no longer recompiles" (P16) |
| Per-sample weighting through input scaling (audit D5) | full weights exist |
| `pack_if_ragged` zero-padding a size-1 edge | `pack_if_ragged` was deleted in K5 |
| The "rerun the laptop Newton comparison on the aligned start" item | stands only if Nick asks; the pre-release measurements stand |

**Where the old backlog's 51 items went** (survey 26 numbering): §1b: O-1, O-10. §4: O-20 (its lesson), O-26, O-36,
O-37, O-44, O-48. §5 (live): O-4, O-5, O-6, O-7, O-8 (= O-18), O-11, O-13, O-14, O-15, O-16, O-17, O-19, O-21,
O-22 (a, c, e; f is T3Polynomial's own `NameError` in its `x01` script, not ours), O-23, O-24, O-28 (rest), O-29,
O-30, O-31, O-32 (5g item 56), O-33, O-34, O-35, O-42, O-45, O-46, O-47, O-49, O-51. Overtaken (5i): O-9 (conditional),
O-20, O-22 b and d, O-25, O-27, O-28 (parts), O-40. Part 1 (`07_REMAINING_PART1.md`): O-39. Questions
(`09_DECISIONS.md`): O-38, O-41, O-43. Practice (`10_PROCESS.md`): O-2 (CI discipline; its `tttt` addition is 5f
item 48), O-3, O-50. The frame of Part 3 itself: O-12.

###### What it waits on

Parts 1 and 2. Then the maintainer's choice of what goes into a Part 3, if any.

