# 08 · Roadmap: everything planned after Part 1, and the backlog

## Purpose

Part 1 of the graded-messages refactor settles *what* the sampling layer computes: its names, interfaces and
results. A good deal of wanted work was deliberately pushed past it: fixes for silent wrong answers that the
documentation work turned up, an arc that makes the signature shape comments machine-checked (the matcher arc), the
performance work (Part 2), a backlog the maintainer may turn into a Part 3, a clean-up of code that grew too
complicated, and finally the release. Until now these plans were scattered over the tail of a 3,000-line decision
agenda, notes inside slice handovers, two side-project folders, a ten-day-stale handoff, the project guide and
memory. This document gathers them in one place, in the intended order, so that nothing planned is forgotten and each
future arc can start from a plain statement of why it exists and what it can build on.

## What this covers

Everything scheduled after Part 1, and the backlog (items with no schedule at all). For each arc: its purpose, what is
already decided (with who decided and how firmly), its inputs, every open item that belongs to it, and what it waits
on. Items whose place I could not settle are included and marked **placement uncertain**.

It does not cover:

- work inside Part 1 (the `from_t3` slice, the seed-route slice, P17, P18, P19 and their checklists): see
  `07_REMAINING_PART1.md`;
- questions the maintainer must answer: see `09_DECISIONS.md`, Part A. Where an arc is blocked or shaped by one,
  this document says so in a line and points there;
- how the work is run, the gates and the machine rules: see `10_PROCESS.md`.

## Connected documents

- **Before:** `01_OVERVIEW.md` (the arcs and how they relate) and `02_GLOSSARY.md` (every term).
- **With:** `07_REMAINING_PART1.md` (what finishes first), `09_DECISIONS.md` (the questions that shape these arcs),
  `03_DESIGN_sampling.md` and `04_DESIGN_data_space_and_packing.md` (the design that Part 2 and the matcher arc build
  on).
- **When starting an arc:** `10_PROCESS.md` (how to run it; the release gates).

**Status:** 2026-12-05, facts checked against `8530f679` on the branch `graded-messages`.

---

## How to read this document

**Words** (each defined here once; `02_GLOSSARY.md` has more):

- **T3**: a Tucker tensor train. **Ragged layer**: tuples of arrays of different shapes (`TuckerTensorTrain`,
  `T3Tangent`). **Uniform layer**: the same objects padded into stacked arrays ("supercores") with boolean **masks**
  marking the real entries; the rest is **padding** (also called junk when its values are arbitrary). **Packed**: the
  uniform form of a per-mode object, one padded array (the frontend class is `PackedVectors`).
- **Frame**: the four orthogonal core stores `(D, U, L, R)` at a base point. A **tangent** vector is a frame plus
  variations. The **gauge** is a set of conditions on the variations under which the plain coordinate inner product
  equals the true (Hilbert-Schmidt) one.
- **Frontend / backend**: the classes / the plain functions on raw `.data` tuples.
- **Engine**: `sampling_variables` (backend), the one function that computes every sampling variable (the partial
  contractions behind `probe`, `apply`, `entries` and their derivatives and transposes). **Jet**: the Taylor
  coefficients of a quantity along one or more directions; `jet_contract` is the contraction routine that carries
  them.
- **Slice**: one reviewed implementation step. **Part 1**: what is computed. **Part 2**: how it is carried out (speed
  and memory only; it changes no number). **Part 3**: the maintainer's name for a possible slice of backlog work after
  Part 2 and before a release.
- **`typ.Any`**: the library's spelling of `typing.Any` in signatures, i.e. "no type stated".

**Sources.** "Survey NN" means the survey report
`dev/archive/consolidation_2026-12-05/survey/NN_<name>.md`, section 5 (its open items) unless another section is
named. Old notes are cited at their paths after the move: `dev/graded_messages/X` becomes
`dev/archive/graded_messages_2026-12-05/X`. Two are cited often: **the target decisions**
(`dev/archive/graded_messages_2026-12-05/TARGET_DECISIONS.md`, the design ledger of Part 1, with its section
"Carried to Part 2") and **the decision log** (`dev/archive/graded_messages_2026-12-05/implementation/K_ARC_DECISIONS.md`,
numbered entries of the packing arc and after). `dev/howdoi/` and `dev/validator/` stay where they are.

**Who and how firm.** `Nick` = his own formulation; `Nick agreed` = he accepted a recommendation; `orchestrator` =
Claude running the work; `agent` = a sub-agent. Firmness is `firm` only where the notes say so in his words;
otherwise `tentative` or `firmness not recorded`.

### The intended order

| # | Arc | When | Who set it, how firmly |
|---|---|---|---|
| 1 | Bug fixes (the "promoted set") | right after Part 1, before the matcher arc | Nick, 2026-12-04 (recorded as his ruling; firmness not recorded) |
| 2 | The matcher arc | between Part 1 and Part 2 | Nick, 2026-12-03, firm (`dev/validator/DECISIONS.md`, ruling 3) |
| 3 | The how-do-I pages, continued | alongside, at milestones of the other arcs | Nick's rulings per page, 2026-12-04 |
| 4 | Part 2: performance | after the matcher arc | follows from ruling 3; the split into two parts is Nick's, 2026-11-16 ("Ok, let's do it") |
| 5 | Part 3: the backlog | after Parts 1 and 2, before the release, if he chooses | Nick, 2026-11-20, tentative ("We may make another Part 3 from the backlog before release") |
| 6 | The simplification pass | not set | the maintainer's to set (`09_DECISIONS.md`) |
| 7 | Before release | after Parts 1 and 2 | "No release of Part 1 alone" (2026-11-16, `REVIEW_DECISIONS.md` entry 95, among items settled with him; his words not quoted; firmness not recorded) |

---

## 1. Bug fixes after Part 1, before the matcher arc

### Purpose

Writing the how-do-I pages (2026-12-04) turned into a bug hunt: the writers and their critics ran every claim, and
found calls that return a wrong number or a broken object with no error or warning ("silent wrong answers"). The two
worst are in the released 2026.5.0: a uniform tangent's `to_ut3().norm()` returns zero, and the backend `ut3_norm` /
`ut3_inner` are wrong on the unsquashed output of `ut3_add`. A silent wrong answer is worse than any missing feature,
so the maintainer moved these, with four high-priority fixes, ahead of the matcher arc.

### What is already decided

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

### Inputs

- `dev/howdoi/LIBRARY_FINDINGS.md`: every finding with its reproduction (stays live until worked).
- Survey 24 §5.1: the full table, with the re-run of 2026-12-05.
- The how-do-I pages that show a finding: their drift guard (`docs/howdoi/check_howdoi.py`) fails at the block that
  shows it once it is fixed, which is the reminder to update the page.
- `dev/howdoi/reviews/gauge_requirements_scout.md` (which tangent operations need which gauge) for B and the gauge
  questions.
- `dev/archive/consolidation_2026-12-05/zeroing_validation/LIBRARY_SURVEY.md` (the padding survey of 2026-12-05) for
  the uniform items.

### The items

**State of the evidence.** None of these was confirmed as a bug, or as intended, through the library's own process.
Each was observed by running code on the released library (`main`, 2026.5.0) and on the refactor head. On 2026-12-05
survey 24 re-ran thirteen of the twenty on `graded-messages` (A, B, 2, 3, 4, 6, 14, 22, 31, 82, 83, 84, 85): all
thirteen still reproduce. 12a's false text is still in the docs. The others were not re-run. The padding fixes of
2026-12-05 (`d8bc281f`, `b58752e3`) changed padding values, not the mask form that A and B depend on. One finding
outside the promoted set, 55 (two definitions each of `T3Frame.allclose` and `T3Variations.allclose`, the live one
wrong), was fixed on 2026-12-05 (`ba58cc4a`).

#### 1a. The promoted set (20 findings)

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
| 82 | `UniformTuckerTensorTrain.from_t3(x, n=..., r=...)` with a width below a rank truncates silently; so does backend `t3_to_ut3`. **This is the defect Part 1's `from_t3` slice fixes** (`07_REMAINING_PART1.md`) | reproduces | errors |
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

#### 1b. Other unfixed defects, recorded only in slice notes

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
| `nan` or `inf` in core padding: about forty public calls raise or return `nan` under masking by multiplication (R3); the same-frame guards judge a `nan`-padded copy of a frame a different tangent space (R4); `ut3_sum_stack` puts `nan` into real slots (R5); `utv_to_ut3(shared_data=...)` raises `LinAlgError` (R6); `apply_masks()` returns `nan` padding for `nan` input, against its contract (J6). The stated contract today is finite padding | survey 23 B; `LIBRARY_SURVEY.md` | waits on the masking question (`dev/OPEN_QUESTION_masking_mechanism.md`; `09_DECISIONS.md`) |
| The Newton display's `x_norm` (`backend/optimizers.py` about line 2491) reads a uniform iterate's padding ("known gap G-2"); since 2026-12-05 only a junk-padded `x0` can reach it | survey 23 F | unscheduled; whether still live is unknown; also a Part 1 loose end (`07_REMAINING_PART1.md`, section 7.4, item 32) |
| A jax entries index out of range reads a zero column where numpy raises (a documented caveat; a value check, outside any shape matcher) | survey 25, item 11; survey 11, item 16 | unscheduled |
| `rescale_direction`: a 0-d float32 `length` does not lower the dtype (left as is in P3) | survey 09, item 30 | "candidate for the post-Part-1 fixes" |

### What it waits on

- Part 1 finished (`07_REMAINING_PART1.md`). Finding 82 is fixed inside it, by the `from_t3` slice.
- A decision on how much process a fix gets (`09_DECISIONS.md`, `10_PROCESS.md`).
- For the `nan`/`inf` row: the masking question.

---

## 2. The matcher arc

### Purpose

Every function checks its arguments by hand, or not at all. Hand-written structural checking is about 19% of
function body lines (590 `raise` sites; survey B of `dev/validator/survey/`), it is a large part of why functions grew
long, and the algebra backend is nearly free of checks, so a user of raw `.data` tuples meets silent wrong answers
(the four `zip` truncations above) and opaque numpy errors. A signature's shape comment, such as
`C+(ri, ni, r(i+1))`, is already a pattern with free variables. The arc makes that language formal ("shape
patterns"), adds one public function, `match_shapes`, that matches the arguments against the patterns, solves for
every named size and returns them (so the body stops re-deriving them), and lints that each comment and its call
agree. It is meant to replace much of the hand-written validation that the simplification pass would otherwise
target (§6), and to hand Part 2's typed engine a ready-made declaration language.

### What is already decided

All in `dev/validator/DECISIONS.md`, 2026-12-03, unless stated. The file labels every item "Ruled"; where his words
are not recorded, that label is Claude's.

- **An explicit `match_shapes` call in each function body**, kept in step with the comment by a lint; not
  annotations, not a decorator (ruling 1; Nick agreed; firmness not recorded).
- **Every public backend function calls the matcher**, "minor exceptions can be granted on a case-by-case basis"
  (ruling 2; Nick, firm): "this checker obviates the main reasons against backend checking". Structural checks only;
  his 2026-11-16 ruling stands on the numerical side (no numerical guarantee and no safe mode in the backend). This
  sits awkwardly with the packing arc's built principle (see the tensions below).
- **Its own arc, between Part 1 and Part 2** (ruling 3; Nick, firm). Purpose: signatures settled first; Part 2
  written against checked signatures.
- **Comments keep their shapes spelled out**; named patterns are used in code only (ruling 4; Nick, firm: "having to
  remember definitions or jump between files to find the definition adds considerable friction").
- **Names**: shape pattern, `match_shapes`, `TuplePattern`, `ShapeMatch`, module `backend/shape_patterns.py`; the
  tool is "the matcher" (ruling 11; Nick agreed to the names; "matcher" is his). Immutable objects are frozen
  dataclasses (ruling 6; Nick, firm).
- **The matcher is public**; a caller's name for messages is optional (ruling 7; Nick, firm on public; the parameter's
  name tentative).
- **Messages**: "The iron imperative is to make the messages helpful to the user who encounters them ... If the fix
  is clear, also consider mentioning the fix (but within reason). Messages that are already reviewed can be changed if
  better ones are available." (ruling 8; Nick, firm as a principle).
- **Signature-check mode** (the test suite checks every comment, returns included, against the values that flow): in
  CI if reasonably fast, else a release gate (ruling 9; Nick agreed).
- **Duality** (the arrows on frame and tangent edges) is linted where the typing is declared; plain T3 cores have no
  arrow convention yet and are not checked (ruling 10; Nick, firm).
- **Numpy-style broadcasting is out of the language**; functions that accept it are exceptions case by case; `~G`
  (a size of 1 on a named stack) stays for the two packing rules (ruling 12; Nick agreed).
- **Comment forms**: `;` ends the pattern and starts the note; tags before the shape; glued `Ni` kept (ruling 5;
  Nick agreed). A kind-dependent shape is written `probe: ... | apply: ... | entries: ...` (ruling 13; Nick agreed).
  A static argument that carries a variable's value is written `# F = order+1` (ruling 14; tentative, "no strong
  preference").
- **The dense reference** `backend/sampling_definitions.py` is exempt from ruling 2 and stays public, in a tier of its
  own, "reference", "a place where [we] may add other reference code later" (rulings 15 and 16; Nick, firm).
- **The `typ.Any` audit opens the arc** (ruling 18, relayed 2026-12-03 as decision 146 of the decision log; his words
  not quoted). It revised his own 2026-11-25 instruction to audit at the end of the packing arc. Part 1 closes with that
  debt open, by decision.
- **No anonymous `...` in the language** (76 of 79 prefixes are one or two named groups): answered by the
  orchestrator, never put to him as a choice. Revisit if it matters.
- **The slices V0 to V7** are the orchestrator's proposal, deferred to the arc's own design note.

### Inputs

- `dev/validator/PLAN.md` (revision 2, the plan), `DECISIONS.md` (the rulings, rounds 1 to 5), `FOR_THE_REFACTOR.md`
  (what the rulings ask of the refactor), `README.md`.
- `dev/validator/prototype/`: a working matcher (`shapespec.py`, the first revision's, with the ruled names as
  aliases), the demos with saved outputs, the comment lint (`lint_comments.py`), the duality-lint prototype.
- `dev/validator/survey/` A to I: the language census, validation census, type taxonomy, refactor constraints, the
  replay of 56 recorded mistakes, the comment lint over 4,915 comments, broadcasting, the refactor's plans, the
  duality lint; with their data (`signature_corpus.jsonl`, `F_comment_lint.jsonl`).
- `dev/validator/tools/`, `experiments/` (`c_typed_routes.py`: the seed-route evidence).
- The arrow-checker trio, which still runs on the current tree: `dev/archive/graded_messages_2026-12-05/scripts/review/arrow_type_check.py`
  with `jet_steps_check.py` and `type_catalog_check.py`. V7's lint replaces it.
- The `typ.Any` records of the packing slices (2a below).

### The plan in half a page

The full plan stays live at `dev/validator/PLAN.md`; this is its shape.

- **Three layers.** (1) The language: the notation of the signature comments made formal; a pattern such as
  `len=d, elm_shape=C+(ri,ni,r(i+1))` says there are a tuple `C` and integers `r[i]`, `n[i]`, `r[i+1]` with
  `array.shape == C + (r[i], n[i], r[i+1])`. (2) The matcher: about 500 lines, no dependencies, reading only
  containers, `.shape` and `.dtype`, so under `jax.jit` it runs once at trace time. Group lengths are solved exactly
  from the numbers of axes, never guessed from sizes; where they are not determined the caller says so (`len_W`).
  (3) The lints: every comment parses; each `match_shapes` call agrees with its comments; signature-check mode; two
  static duality lints.
- **What the prototype showed.** `TuckerTensorTrain.validate` (43 lines of checks) becomes one pattern and one
  `d >= 1` line; `pack_vectors`' 24 checking lines become 7; `check_probe_data` with its helpers (about 60) becomes 3,
  with the same verdicts. Of 56 recorded mistakes on raw backend tuples, 50 are refused, each naming the argument,
  including four of the five silent wrong answers and 21 of 23 opaque errors.
- **Cost.** 4 to 9 µs for a call whose shapes were seen before; about 65 µs for new sizes, unoptimized. For scale:
  today's `TuckerTensorTrain` construction with `validate` is about 10 µs, a tiny probe about 1,300 µs.
- **Proposed slices** (orchestrator): **V0** the `typ.Any` audit; **V1** `backend/shape_patterns.py` (parser,
  matcher, named patterns, a length solver shared with `contractions`; no call sites); **V2** the comment grammar in
  the two signature pages and the comment lint as a ratchet; **V3** comments normalized module by module (about 1,065
  by rule, about 470 by hand, 49 files; comments are content, so each rule's edits are reviewed); **V4** the frontend's
  13 `validate()` methods on patterns (frontend messages change); **V5** the public backend by family, about 440
  functions less exceptions (silent and opaque failures become refusals); **V6** signature-check mode, built and
  measured; **V7** the duality lints, the arrow table, the arrow convention written into `docs/`. V1, V2, V6 and V7
  change no behaviour and no message.

### What it asks of the refactor (`dev/validator/FOR_THE_REFACTOR.md`)

1. **The seed route**: a Part 1 slice (`07_REMAINING_PART1.md`).
2. **The reference tier** for `backend/sampling_definitions.py` with its own stated rules (ruling 16). To settle:
   whether `dense_probe`, `dense_apply`, `dense_entries` move with it. Advice: create the tier before P19 writes the
   page on the sampling variables, to save editing it. Unscheduled. **Placement uncertain** (could be done in Part 1).
3. **Backend checking texts** read differently after ruling 2: the `_check_stacks` docstring "A removable check,
   pending O-18: delete this function, its one call and its test class" (`backend/sampling_variables.py` line 1206)
   and the "a checker, not a guarantee" texts in `backend/packing.py` (lines 60, 560, 720, 757, 819). The arc replaces
   those checks (V5); nothing needs doing before then.
4. **The two signature-convention pages** (`docs/contributor/signature_style.md`, `docs/reading_signatures.md`): P19
   fixes only what is stale (`07_REMAINING_PART1.md`); the grammar is V2's, written once.
5. **The `typ.Any` audit**: V0 (2a below).

### First step on resuming

Regenerate the survey data before V0. Every count and line number in `PLAN.md`, the surveys and
`FOR_THE_REFACTOR.md` describes the tree at `b7f54141` or before (surveys A, B, C, E, F at the older `k4-wip`), and
K5 to K7 and the rest of Part 1 rewrite many of those signatures. Run `dev/validator/tools/extract_signature_comments.py`,
then `dev/validator/prototype/lint_comments.py --write` (`DECISIONS.md`, "On resuming after Part 1"). This also clears
a known off-by-one in surveys A and F for `t3toolbox/optimizers.py` from line 250 on. The 18 seed-route line numbers
in `FOR_THE_REFACTOR.md` have already moved for the uniform files.

### The items

#### 2a. V0: the `typ.Any` audit, and what each slice left

The plan's count was 268 `typ.Any` lines outside the dense reference at `b7f54141`; the slice log counted 305 at
2026-11-30 (63 unchanged since the branch's base, 242 new or rewritten); a plain grep at `8530f679` finds 231 lines,
109 of them in `backend/optimizers.py`. The methods differ; the regenerated survey is the count to use. The maintainer
asked that the audit be done with him "from a reasoned list and not from a grep" (decision log). Its list of survivors
starts the arc's list of exceptions. Records are under `dev/archive/graded_messages_2026-12-05/implementation/`.

| Left by | What (from the handovers; some go with P17's deletion of the old-call-form translation, marked †) | Record |
|---|---|---|
| K1 | 67 `typ.Any` on its signatures, classed as "two forms" (mostly rewritten as `RaggedOrPacked` in K2), "duck-typed by design" (`_require_draw`'s and `flat_draw`'s `batch`; the backend `mc_sgd`/`adam` protocol arguments) or "older than K1". 22 "not forms" entries were left to the audit. Reviewer note: the pre-K1 `sample`, `y`, `weight` could be `typ.Union[typ.Sequence[NDArray], NDArray, None]` | `k1/any_table_part5.txt`; `k2/sites_6229d101.md` §E |
| K2 | Eight private ones in `backend/packing.py`, each "because it reads any object and is what refuses a wrong one": `_form.value`, `_given.value`, `_is_member.value`, `_read_int.n`, `_require_index_members.index`, `_require_input_jets.vectors`, `_require_ragged_sample.sample`, `_check_data.sample`. Also `np.bool_` accepted by `_is_member` but outside its `numbers.Number` annotation | `K2_HANDOVER.md` §5 |
| K3 | Twelve: `fitting._take_data_space.value` and return; `sampling_variables._data_space_arrays.value`; the engine's `y=` and `full_weight=` (`Optional[Any]`) and its return tuple; `probing._require_per_mode.value`; `sampling_variables._check_form.value` and `expected`; `_read_setting.held_Jp`. (`uniform_fitting.pack_sample` and `_check_y`/`_check_full_weight` were rewritten or deleted in K5) | `k3/records/any_table_partA.txt` |
| K4 | `fitting._member_form.value`; `uniform_tucker_tensor_train._given_where_packed.value`; `packing._ragged_refusal_end.value`; `optimizers._old_given.value` †, `_old_sample_ragged` † (sample, return), `_old_fit` † (sample, data, weight); `_Setup` fields; `LocalModel.jacobian`'s return; `LocalModel.geometry`; `local_model`'s `regularizer` and `frame`. And `typ.Union[LeastSquaresBatch, object]` in `fitting.prepare_batch` (argument and return) and `LocalModel.batch`, "`typ.Any` in all but name"; the alternative is a `Protocol` of what a batch must have | `K4_partR_HANDOVER.md` §5, `K4_partA_HANDOVER.md` §3, `K4_DESIGN_NOTE.md` §7.3 |
| K5 | Nine in part R: `packing._packed_refusal_end`'s `value`; `_require_uniform_engine_arguments`' `sample`, `y`, `full_weight`, `Vc`, `variations`, `core_directions`; `computed_names`' `sample`; the engine's return `typ.Tuple[typ.Any, ...]` (heterogeneous by `want`). Older ones left: `_closure_facts`' and `_read_setting`'s `held_Jp`, `_check_form`'s `value`, `_mask_variable`'s `value`. Also: `Jp_norm_sq_step`'s `Jp` runs with a number but is not annotated so; the `RaggedOrPacked` annotations of `_with_K`, `w_tilde_step`, `r_step` receive numpy scalars | `k5/partR_records/any_table.txt`; `K5_partR_HANDOVER.md` §6 |
| K6 | `value` in `jets._is_packed_vectors`, `_require_ragged`, `_require_probe_data`, `_require_one_array`; `geom` in `optimizers._aligned_padded_frame` (read for its class name) and six older ones there (`x_old`, `hint`, the options' values, the returned frame, centers and movements); `hint` in both geometry members | `K6_partR_HANDOVER.md` §6 |
| K7 | `jets._require_sample_members(sample: typ.Sequence[typ.Any], ...)` | `K7_partD_HANDOVER.md` §6 |
| Others | 17 union sites left by decision 92's scope rule ("no slice edits a signature only to change its annotation"); `regularizer: typ.Any` (13 sites in `fitting.py`, `optimizers.py`, `backend/optimizers.py`; also on the 2026.2 recon backlog); the batch's `sample`, `y` and weights; annotations that leave out numbers (the public apply/entries checkers annotate `y` and `full_weight` as `NDArray` though they take numbers) | decision log 34, 89, 92; survey 22, item 14; survey 26, O-28 |

#### 2b. Owed inside the arc (from the plan's own gaps)

1. **V1: build what the prototype lacks** (`PLAN.md` §4.4; survey E "prototype bugs"): frozen dataclasses and text-keyed
   caches; `renamed`, `as_comment`, `lens`, `group_lengths`, `shapes_match`, `notes`; the `parts` and `NAME = expr`
   comment forms; remove `...`, `*G` and `broadcast`; optimize the new-sizes path (62 µs); decide a sequence of tuple
   patterns (`t3_concatenate(xx)`, T3s of differing `d`); update the import-graph pins (`tests/test_import_graph.py`).
2. **V1: message gaps** from the replay: an awkward length message with an offset (`len=d+1`); self-referential
   provenance (two axes of one array); stack-count errors that should say "one extra leading axis"; no binding of the
   end ranks (`r_0`, `r_d`, the `t3_concatenate` seam rank) and no way to say they are 1; static values cannot bind
   variables (a uniform point's `shape` passed by hand as `given={'N_i': ...}`); no value relations.
3. **V1: matching a function over two forms** (`RaggedOrPacked`): the grammar labels `ragged:` / `packed:`, but the
   matcher has no alternatives; the caller would read the form first and pick a pattern. Not stated in `PLAN.md`.
4. **Arc design note** (round 5 of the rulings): the arc's name and slices; the exception list for functions that
   accept numpy-style broadcasting (11 rules, C1 to C11 of survey G; six have no check today); whether inputs a strict
   pattern would newly refuse become refusals (float or jax masks in eager mode; variations broadcast over the frame
   stack in `tv_to_dense` and `tv_retract`, deliberate; a ragged point given to `ut3_apply`, possibly refused since K5;
   an entries index as nested lists); the reserved keyword names (`given`, `notes`); where the export lives; whether
   group names must be capitalized (`lead` is a group today).
5. **V2/V3: about 470 comments need a person**, and grammar gaps the lint found that the plan does not settle
   (`dev/validator/survey/F_comment_lint.md`, "Where the draft grammar looks wrong"): 136 shapes stated by reference
   ("of the type of z"); mode sizes as one tuple `(N0,...,N(d-1))` (52); alternatives labelled by argument rather than
   kind (38); `None = ones` (310, left as notes); "the i-th element" (135); complex dtypes; constraint words
   (`exactly`, `>= 0`); formula roles (80). Plus about five edits from survey I §4.2 (three `utv_*_transpose` return
   types written after `):`; the one-line `LocalModel.jacobian(self, p)`; an overloaded `taylor_to_derivatives`,
   possibly dissolved by K6's split).
6. **V6: the cost of signature-check mode**, unknown until built; it decides CI against release gate.
7. **V7: the duality lints**: the arrow table beside `_SHAPES`; typing of the 11 engine steps that contract nothing;
   a lint of about 300 lines replacing the arrow-checker trio; the arrow convention (every frame arrow points away from
   its store, towards the hole) written into `docs/`, where it appears in no file today. Fix first the contradiction in
   `SAMPLE_VARIABLES.md` §7, which states both an older letter-variance rule and the decided arrow rule (P19 or V7).
8. **Unscheduled, raised by the plan:** an arrow convention for plain T3 cores (five things to decide: orientation,
   convention against gauge state, the boundary ones-vectors, how `+`, `⊙`, `t3svd`, `t3m` and weights act on arrows,
   two-train contractions); a "form rule" for the gauge and orthogonality code before any strict arrow check there;
   the 113 `contract` sites outside the engine, which have no library-wide letter convention; keyword-only parameters
   for the transposes' same-typed arguments (`ww` and `c`), "an API decision outside this plan".
9. **Documented limits, no action:** which of two equal-size groups is which (`W`/`C` order); `U` against `L` at equal
   ranks; exact against truncated jets; provenance between variables of one type.
10. **Feeds Part 2:** Part 2's "hard typing inside the engine" (§4) is meant to get "the declaration language and the
    arrow table ready-made" from this arc.

#### 2c. Known tensions (each a question in `09_DECISIONS.md`)

1. **Gauge checking.** The maintainer's description of the arc (as relayed to survey 25) includes automatic checking
   of gauge correctness. The plan adds none: numerical gauge checks stay in frontend safe mode, and the arrow lint
   deliberately excludes the gauge code until a "form rule" exists.
2. **"Every public backend function calls the matcher" against "checkers, not guarantees".** The packing arc built
   the principle "The checkers are checkers, not guarantees: no backend function calls them but
   `LeastSquaresBatch.check`" (`backend/packing.py` line 60 and four docstrings). `FOR_THE_REFACTOR.md` item 3 does not
   mention it. The packing arc's reason (widths `N_i` can only be checked on the ragged form, before packing) still
   holds and is compatible: the matcher cannot check packed widths either.
3. **The engine's own limit** ("the engine checks what it needs to run, and nothing more", O-18 of the target
   decisions): a match of the whole engine entry may check more. Watch in V5.
4. **Pinned refusal words.** The refactor pins the exact wording of every refusal (374 sites; tests match the words
   before the first `;`); the plan pins the first line of a multi-line message. Ruling 8 allows changing reviewed
   messages, so this is a migration cost; the arc picks one convention.
5. **The order of checks** is specified and tested in the refactor (container before kind, count before members,
   structural before packing); whether a generic matcher reproduces it is not discussed.
6. **Who documents the arrows first**: P19's planned note (`docs/sampling_variables.tex`, "every diagram shows its
   arrows") or V7. `FOR_THE_REFACTOR.md` does not ask P19 to hold back on arrows as it does on the grammar.
7. **The plain-T3 arrow convention**: ruling 10 says none exists; a 2026-11-16 exchange recorded his "I think so" to a
   base-point convention, which one survey reads as a decision and another as a lean.
8. **The ambient transposes**: the maintainer said they "require the ambient space Euclidean metric"; Claude's
   experiment found them covariant as maps into their declared dual space, the metric entering only when the result is
   read as a tensor; `PLAN.md` §8.4 states Claude's version; no record that he accepted it.
9. **Scale against proportion.** V3 (about 1,535 comments) and V5 (about 440 functions) are large; his later process
   notes warn against over-complication while also naming the matcher as the cure for hand-written checking.
10. **The four `zip` truncations** (§1b): scheduled here by the plan, but silent, so the 2026-12-04 ruling may pull
    them into §1.

### What it waits on

Part 1 finished, so the signatures are settled; the bug fixes of §1 first. The regenerated survey data. The
questions above. Its own design note, with the maintainer, before V0.

---

## 3. The how-do-I pages, continued

### Purpose

Task-oriented documentation: each page answers one question ("How do I ...?") and shows the task in every cell of the
layer grid {ragged, uniform} × {T3, tangent vector} × {frontend, backend}, with code that runs, so the backend-only
user is served as well as the frontend user. A drift guard re-runs every page, so a documented example cannot rot
silently. Twenty pages (15,143 lines, 145 generated programs) were written and signed off by Nick on 2026-12-04 and
early 2026-12-05, and merged into `graded-messages` at `8530f679`. Areas that were changing (sampling, jets, fitting,
packing, `jax.grad`) were left off on purpose, so pages are owed as those areas settle. The writing also produced the
findings of §1.

### What is already decided

Nick's rulings of 2026-12-04, as recorded by Claude in `dev/howdoi/PAGE_IDEAS.md` and `README.md` (mostly
paraphrased; firmness not recorded unless said):

- The contributor guide `docs/contributor/howdoi_pages.md` is at the right balance; add to it sparingly (more would
  "reduce variance at the cost of bias").
- The pages become a top-level category of the documentation: in the top bar and near the start of the landing page,
  and linked from the project `README.md` (Nick, 2026-12-05). The landing page is grouped in five sections (Nick
  agreed; done), a sixth, "Sample and fit", when those pages exist.
- Page 15 (contractions) is picked up from its draft after Part 1, with examples of unusual group lengths (a multi-axis
  group, an empty group) added; "the page is otherwise good".
- Packing of per-mode vectors goes into `ragged_uniform.md` "once that API is stable".
- Fitting goes into `shared_factors.md` after Part 2 ("fitting is a big reason to do the sharing").
- Pages 26 and 27 hold until after Part 2 "in case that changes them"; 25 waits for Part 2 (it "will grow greatly");
  29 is deferred and may become a contributor document; the differentiation theme (10, 17, 28) waits until after Part 2
  and is assessed together; 14 and 17 "need Nick in the loop"; 32 waits for the end of the refactor.
- Singular-value weights stay off `weights.md` until the Grasedyck-Kramer ideas are revisited (an area "he has not
  thought through").
- No new algorithms on a page: a page documents what the library does; a new method is a feature idea (from his
  ruling on slab compression: "a little much for a documentation page ... more like a new feature").
- The scope rule that kept sampling, fitting, jets, packing and `jax.grad` off the pages cannot be traced to his words
  (writers cite a session brief not in the repository).

### Inputs: the map of `dev/howdoi/` (it stays live)

| Path | What it is |
|---|---|
| `dev/howdoi/README.md` | The map and what is owed at each milestone (several sentences made untrue by the merge; listed below) |
| `dev/howdoi/PAGE_IDEAS.md` | The 32 page ideas, Nick's rulings, the waves, follow-ups owed |
| `dev/howdoi/LIBRARY_FINDINGS.md` | About 125 library behaviours found while writing; the schedule; the promoted set (§1) |
| `dev/howdoi/FEATURE_IDEAS.md` | One idea: compress a too-large dense array slab by slab |
| `dev/howdoi/IDEA_traced_masks_for_part2.md` | Nick's idea for Part 2 (§4e) |
| `dev/howdoi/wiring/README.md` | The nine-step plan to put the pages in the navigation, the README and CI |
| `dev/howdoi/wiring/NOTE_for_refactor_handoff.md` | Four pointers meant for the old handoff; never copied there |
| `dev/howdoi/wiring/test_howdoi.py` | Draft pytest wrapper of the guard, one test per page (to copy to `tests/`) |
| `dev/howdoi/drafts/` | Held drafts: `contractions/` (finished page plus 3 programs; refactor-only API), `weights_singular_values/` (the page before that material was cut; maths not checked by Nick), `slab_compression/` (the feature idea's program); `README.md` says why |
| `dev/howdoi/reviews/` | One folder per page (writer notes, critiques, responses), the two scouts (`jit_recompile_scout.md`, `gauge_requirements_scout.md`), the consistency pass, fixes and critique |
| `docs/howdoi/*.md`, `docs/howdoi/index.md` | The 20 pages and the landing page (marked `orphan`) |
| `docs/howdoi/check_howdoi.py` | The drift guard: runs each program, compares printed output, checks programs equal the page, links and anchors; about 3 to 4 minutes for all pages on one core; not in CI |
| `docs/contributor/howdoi_pages.md` | How to write a page (marked `orphan`) |
| `examples/howdoi/*.py` | 145 programs generated from the pages by the guard; never edited by hand |

### The items

**Owed by milestone** (`dev/howdoi/README.md` lines 28-68, survey 24 §5.5):

1. **Now (possible since the merge): wire the pages in.** The wiring plan's steps, with their state:
   - step 1, `docs/index.rst` main toctree: insert `howdoi/index` third (optionally `html_theme_options =
     {'header_links_before_dropdown': 8}` in `docs/conf.py`, not test-built): not done;
   - step 2, remove `orphan: true` from `docs/howdoi/index.md` and `docs/contributor/howdoi_pages.md`: not done;
   - step 3, `docs/contributor_guide.rst`: add `contributor/howdoi_pages` after `contributor/doctest_style`: not done;
   - steps 4 and 5, short sidebar names and five groups on the landing page: done;
   - step 6, a teaser of six questions in `docs/index.rst` before installation: not done;
   - step 7, a "How do I ...?" section in `README.md` with absolute URLs (it is the PyPI description), only after
     the pages are on `main` and deployed: not done;
   - step 8, copy `wiring/test_howdoi.py` to `tests/test_howdoi.py` and run `check_howdoi.py` in CI's examples job
     (the one with scipy and optax): not done;
   - step 9, housekeeping: mention the pages, the guard and the contributor page in `CLAUDE.md` (routing rule and
     testing section): not done.
2. **Now: re-run the guard on `graded-messages`.** The last run (02:19 on 2026-12-05) predates K7 and that day's
   fixes, which changed printed behaviour: `8cea63d9` (uniform `corewise_equal` reads real slots), `ba58cc4a`
   (`allclose` defaults), `d8bc281f` (`UNIFORM_COREWISE.project` returns the given frame; zero padding in `retract` and
   `to_ut3`), `402ee628` and `6ade2284` (uniform `randn` padding). Any page printing these may now fail.
3. **After Part 1, before the matcher arc:** after the §1 fixes, update the pages whose guard fails, and remove the
   stopgaps (§1a).
4. **After Part 1:** adopt the contractions draft (page 15) with the unusual-group-length examples; check first
   whether `jet_contract`, `GroupLengths`, `affine_jet`, `over_orders` and `x.apply(..., order=)` as drafted on 12-04
   survived K5 to K7.
5. **After Part 1** (the sampling and fitting interface is final after P17): write the pages that waited for it,
   items 11 (sample a T3: entries, applies, probes; maybe merged with 16), 12 (fit a T3 to samples), 13 (objective,
   gradient, Hessian-vector products of the sampling fits), 14 (tune a fit: weights, regularization, validation, rank
   continuation, exact Hessian, minibatch, verbose, timing; probably several pages; needs Nick in the loop), 16 (sample
   derivatives: Taylor jets, `order=`), and half of 19 (where the gradient comes from, with 12 and 17).
6. **After Part 1:** add packing and unpacking of per-mode vectors (`PackedVectors`, `backend/packing.py`) to
   `ragged_uniform.md`.
7. **After P19:** re-run the guard and the `-W` Sphinx build, since the pages link into `docs/*.md` by section anchor
   and P19 rewrites those pages. Fix the glossary's "jet" (finding 28: `docs/glossary.md` defines it as order-stacked
   derivatives; the branch means Taylor coefficients), which is P19's (`07_REMAINING_PART1.md`).
8. **When planning Part 2:** raise the traced-masks idea (§4e).
9. **After Part 2:** the differentiation theme, items 10 (a Riemannian gradient from `jax.grad` plus projection), 17
   (minimize my own objective over fixed-rank T3s; also waits on `dev/OPEN_QUESTION_extension_surface.md`) and 28
   (gradient and Hessian of an inner product with respect to the cores, without autodiff), assessed together; items 25
   (estimate memory and cost), 26 (own jit-compiled function on uniform T3s, from
   `docs/uniform_backend_jit_recipe.md`), 27 (a backend function for both NumPy and JAX), 29 (batched truncated,
   pad-safe or damped SVDs; maybe a contributor document); fitting on `shared_factors.md`; the rest of
   `LIBRARY_FINDINGS.md` (§5b).
10. **When the Grasedyck-Kramer ideas are revisited:** re-add singular-value weights to `weights.md` from the draft,
    and settle the reciprocal-weight guard question (§5b).
11. **At the end of the refactor:** item 32 (upgrade my code to a new release: an index over the upgrade notes).
12. **When sampling settles:** `checking.md` spot-checks with `dense_entries` / `dense_apply` / `dense_probe` when the
    dense tensor is too large.
13. **Unscheduled:** the backend tree utilities (`tree_zip`, `apply_func_to_leaf_subtrees`,
    `trees_have_same_structure`) on `stacking.md`; `t3_broadcast_to_common_stack` on `arithmetic.md`.
14. **Page 31** (`reproducible.md`) was written as its own page and signed off, while `PAGE_IDEAS.md` line 141 still
    says "merge into 4 or keep separate, undecided": update the note.

**Smaller leftovers** (survey 24 §5.7):

15. Consistency-critique suggestions not applied: 5 (marginals: link "why" to `checking.md`), 6 (marginals cell
    wording), 7 (a shorter `frames_equal` sentence), 8 (long See-also lists; duplicate notes on `arithmetic.md` near
    lines 833, 837), 9 (index names differ from toctree names: "Create, read and save" against "Create, read, save";
    "Marginals and integrals" against "Sums and marginals"), 10 (`tangent_vectors.md` line 842, "the supercores'
    shapes" unclear).
16. Consistency-pass items not applied "by ruling" (who ruled is not recorded): `n` and `r` mean padded sizes on some
    pages and rank values on others; TT bond against TT edge; duplicated tables and demos; `outside_tools.md` and
    `tangent_vectors.md` promise a `jax.grad` page that does not exist.
17. `weights` critique round 4: cut ", and weights built from singular values" from the See-also entry; two stale lines
    in `reviews/weights/writer_notes.md` "Left out".
18. `marginals.md` uses `ut3_full_sum` from a sampling module (`backend/ut3_sampling.py`); recheck when sampling
    settles (the guard fails if it moves).
19. Delete the remote branch `origin/howdoi-docs` (Nick's call).
20. **Sentences in `dev/howdoi/` made untrue by the merge:** `README.md` lines 3-4 (the pages "live on the branch
    `howdoi-docs`"), 23-25 (every page passes on the refactor head: true only as of 02:19 on 2026-12-05), 30, 37-38
    and 70-76 (the separate-index commit recipe: obsolete); `PAGE_IDEAS.md` lines 27, 77-79; `wiring/README.md`
    lines 3-4, 85-86, 199-204; `wiring/NOTE_for_refactor_handoff.md` lines 3, 5-7, 12-13, 16-18 (the files are now
    tracked, and every `-W` build includes them). Also stale: `PAGE_IDEAS.md` lines 65-66 (all findings after
    Part 2).
21. Neither `CLAUDE.md` nor the old handoff mentions the pages, the guard or the findings; only the maintainer's memory
    note says the promoted findings are owed after Part 1. This roadmap now does.

### What it waits on

Items 1 and 2 wait on nothing. The rest wait on the milestones named: the §1 fixes, the end of Part 1 (P17 settles the
sampling and fitting interface), P19, Part 2, and the Grasedyck-Kramer revisit.

---

## 4. Part 2: performance

### Purpose

Part 1 carries out every computation the way the old library did, through one engine, and claims nothing about speed.
Part 2 is "how it is carried out": the maintainer's original aim for the whole refactor was **a framework that gives
users control over performance options**, "such as what to recompute, which they tune for their own problems" (stated
more than once, `dev/archive/graded_messages_2026-12-05/README.md`, list of his requirements). As relayed for this
consolidation, the intent is: hooks that let a user control performance choices in the sampling layer at a fine grain;
good defaults; simple policies (for example least memory, or least flops); and automated or adaptive tuning by timing.
Behind it sit his standing requirements: no loss of performance against the hand-written kernels, "including memory at
large sample counts"; and no decisions from small-scale tests, because the target is "far larger problems, sharded
across large numbers of GPUs". Straight after the refactor he intends to profile T3Polynomial (the main downstream
consumer) and tune the new options, so every option must be usable without rewriting the optimizers (Nick,
2026-11-14, firm; ground rule 0.4 of the target decisions).

> **No sample chunking exists on the branch.** `estimate_chunk_size`, `max_chunk_size_within`, `_wchunked_sum` and
> `docs/chunking.md` are gone; `chunk_size` survives only in the translation of the 2026.5.0 call form, which accepts
> and drops it and is deleted in P17. The memory control 2026.5.0 had for large sample counts (chunked
> probe-derivative transposes and two-hole assemblies on the uniform jax path, with the default `chunk_size='auto'`)
> has **no replacement until Part 2 builds it**. T3Polynomial's uniform fits did chunk under that default; a large
> jetted uniform fit now uses more memory. This was accepted knowingly when the parts were split (target decisions,
> "The two parts", "The cost").

### What is already decided

- **The split** (Nick, 2026-11-16, 16:35-16:45, "Ok, let's do it"; the test for an item is his line from row 2.9: a
  performance option "changes how the computation is carried out and never what is computed"). Part 2 adds to Part 1's
  interface and does not change it: the plan arrives as optional arguments and fields. By row 9.3 the result does not
  depend on the plan, so Part 1 is the reference every Part 2 option is tested against.
- **No executor; chunking is a scan inside the compiled program** (Nick, 2026-11-14, firm, "LOCKED IN";
  `REVIEW_DECISIONS.md` entries 1, 2): the loop over chunks is a scan over a sample-stack axis; the user pads and
  reshapes, so chunk sizes are array shapes and compile keys are structural; scanned axes are named by a tuple of axis
  indices, not a count ("a user of this feature can handle the generality, and this kind of generality tends to pay
  off later"). A host loop remains only for numpy and streamed data. One mechanism serves outer chunking, inner
  chunking and holding: an ordered tuple of levels (Nick agreed, "LOCKED IN").
- **The plan's form** (rows 7.1, 7.4, 7.8 of the target decisions; standing as decided for Part 2): a plan is an
  ordered tuple of scans over sample axes, each with a `hold` (variable names to keep), plus a top-level `hold` and the
  `over_orders` setting; chunk sizes are array shapes with pad-and-reshape helpers; `chunk_size` has left the kind
  (done). The post-review names were `SamplePlan(hold, scans, scan_sites, vectorize_sites)` and `SampleScan(axes,
  hold)`; nothing of it is built.
- **The form over the orders** (row 2.9; Nick, firm, 2026-11-15 19:32): "two options, controllable by the user through
  the Plan abstraction ... The scan is the default." Part 1 sets it by layout (scan on uniform, loop on ragged).
- **Trial points** (row 4.3): three policies, (a) raw cores, (b) a frame per trial with its plain variables held, the
  decided default, (c) a frame per trial with the gradient. Part 1 builds (a) only. Default (b) rests on an unmeasured
  estimate that an adjoint pass costs about a forward pass.
- **Padded entries samples**: a 0/1 mask, accepted "for now" with his reservation on record ("gives me pause"; revisit
  if "an index value that gathers a zero column" turns up). Tentative.
- **The contraction order inside one step** was deferred to Part 2 by Nick (2026-11-17, 01:51): "clearly marked so we
  don't forget".
- **The benchmark** moved out of Part 1 into Part 2 (Nick, the answers to O-1 and O-2 of the plan review). The old
  kernels were then deleted in K0 (2026-11-25) without the planned performance gate.
- **Order 0 as the one-coefficient case of the jet functions** was conditional (Nick, 2026-11-15): "If we can make
  this work without sacrificing performance for order-0, then we should do it." Never measured.
- **His criterion for the measured slowdown** (2026-11-21, paraphrased in the target decisions, not quoted): overhead
  on microbenchmarks is acceptable; a limit at scale is not.
- **Where the plan lives** was put on `LocalModel` (2026-11-14, entry 3) against his own stated view that the plan "is
  a solver parameter, not part of the local model", because threading it through about 25 optimizer functions was "too
  much"; reopened as row 7.3. A conflict to settle when Part 2 is planned (`09_DECISIONS.md`).
- **Held for "one sitting on performance hooks and defaults"** with him: rows 5.3, 5.5, 7.2, 7.3, 7.5, 7.6, 7.7 (4a).
  He wants the sizing names taken up "in the broader context of performance optimization hooks and defaults".
- **Pre-review ideas, not decisions** (`EXECUTION_PLANS.md`, 2026-11-14, partly superseded): an immutable plan made
  once and executed, "on the FFTW model", with policies as plain functions from a problem to a plan, so users can write
  their own: `current` (reproduce today's choices; the default), `balance` (scratch comparable to what is resident),
  `fill(fraction)` (size to a fraction of a measured memory budget, spending memory in a stated priority order), and
  `measure` (time a few candidates on one small block; opt-in). "Fill the available memory" is not his preferred sizing
  rule; he leans (not a decision) towards a larger outer chunk before more caching. Record the chosen plan with each
  run, so a performance result can be reproduced.

### Inputs

- The target decisions: "The two parts", "Carried to Part 2 from the implementation of Part 1", "What remains, in
  groups" (groups D and E) and rows 2.9, 4.3, 5.3, 5.5, 7.1 to 7.8, 8.3.
- `dev/archive/graded_messages_2026-12-05/EXECUTION_PLANS.md` (constraints, keep-against-chunk reasoning, small-scale
  timings with their limits), `EVALUATOR.md` (reuse identities, the fusion, the parked idea), `DESIGN_AFTER_REVIEW.md`
  §5, `REVIEW_DECISIONS.md` entries 1 to 5, 9, 76 to 80, 85, 94 to 96, 101, 111.
- **The benchmark scripts** `dev/archive/graded_messages_2026-12-05/implementation/bench/` (`bench_apply_jets.py`,
  `bench_probe_jets.py`, `bench_order3*.py`, measured 2026-11-21) **need the old kernels, which K0 deleted**; they run
  only against a 2026.5.0 checkout (tag `v2026.5.0`). The two `p16_part*_side_by_side.py` scripts need the pre-P16
  library (`git archive 0acf7868 t3toolbox`). The folder's README still says the kernels go "in P20".
- Timing prototypes in `dev/archive/graded_messages_2026-12-05/scripts/` (`eta_axes.py`, `sweep_blocks.py`,
  `gn_fusion_check.py`, `order_numpy.py`) and `scripts/review/` (`levels_jax_check.py`, `contraction_order_check.py`,
  `pad_reshape_check.py`, `order_scan_check.py`): all run against `v2026.5.0` only.
- `dev/sharded_fitting_plan.md` (a postponed design, written for code since replaced).
- `dev/uniform_cpu_cost_attribution_2026-08-26.md` (measured on deleted code; the lessons stand).
- `dev/archive/bench_uniform_vs_ragged_2026-07-11_broken_on_branch.py`: broken on the branch (calls removed functions); a new benchmark is needed anyway.
- P18's dry port of T3Polynomial (`07_REMAINING_PART1.md`): what lets T3Polynomial's own benchmark run on the branch.
- `dev/howdoi/IDEA_traced_masks_for_part2.md` and `dev/howdoi/reviews/jit_recompile_scout.md` (4e).
- `dev/OPEN_QUESTION_masking_mechanism.md` (bears on 4c item 9 and 4e).

### The items

#### 4a. Rows held open for "one sitting on performance hooks and defaults"

Sources: survey 03 §5 A; survey 05, items 1 to 6; survey 04, items 3 to 6; survey 06 §5 E.

1. **Sites scanned or vectorized** (row 5.3). Per variable, map one site at a time or all sites at once on the
   uniform layout; the default; which variables admit which. Part 1 maps one site at a time through `xmap` (O-19,
   "must be revisited in Part 2"), so plain uniform map steps are slower than 2026.5.0, whose plain kernels did all
   sites at once; vectorizing the jetted maps would make their intermediates `d` times larger. All-sites code would be
   uniform code of its own with the `d` axis, not a site group (Nick, 2026-11-17: there is no site group).
2. **The contraction order inside a term** (row 5.5). Granularity (per term function or per use; Nick "unclear"); the
   plan field's form (a tuple of operand-position pairs; `contract` has no path argument and numpy and jax spell paths
   differently); helpers to choose an order: a bound on the intermediates' memory, or measured test contractions tied
   to the `measure` policy (he does not trust flop counts: "flops often don't reflect real world performance",
   `REVIEW_DECISIONS.md` entry 79), which "need a design phase. We can do several"; and Claude's unconfirmed reading
   of what an order means when the operands are jets (the operand paired with the core first is taken coefficient by
   coefficient).
3. **The defaults** (row 7.2): the default plan; what a model holds between calls (Part 1 holds the plain sweep
   variables and the residual; a lean default of "the frame sweep, plus `r` only in exact mode" was chosen late on
   2026-11-14 and flagged as a behaviour change); which phases are compiled by default; which minibatch draws ship.
   Evidence: holding residual-dependent state costs about +60% of the resident jet sweep for 10 to 15% of the two-hole
   cost, and the `nu` re-sweep is 1 to 3% (review 2, F15).
4. **Where the plan lives** (row 7.3): the model, a solver parameter, or a field of the least-squares oracle; and how
   it reaches the jitted CG, whose Hessian product takes one argument (review 2, F3).
5. **Inert padded samples for entries** (row 7.5): the 0/1 mask, with his reservation; the readout form "has not been
   rerun". Entries has been order 0 only since 2026-11-17.
6. **Automatic sizing** (row 7.6): confirming a size by compiling costs about four compiles per Newton solve, which
   T3Polynomial already avoids, so it "should be opt-in and reusable across levels. Not designed"; sizing the outer
   chunk is untried; the names of the sizing and pad-and-reshape helpers (`estimate_chunk_size`,
   `max_chunk_size_within`, `chunk`, `unchunk` were the candidates); the `measure` policy; quantize policy-produced
   sizes so compile keys stay few (review 2, F6).
7. **Sharding and device placement** (row 7.7). `dev/sharded_fitting_plan.md`: shard the sample stack `W` over devices
   with `shard_map`, a `psum` at the reductions over `W`, everything else per-sample or replicated, one all-reduce per
   matrix-vector product; tests on a fake CPU mesh. Three decisions open there (scope: `newton_cg` only?; API: a `mesh=`
   and `w_axis`?; plumbing: an `axis_name` threaded into the reductions?); a smaller first step is a sharded-transpose
   building block plus a docs recipe. Postponed by Nick (2026-07-16, "wants to think about the scope more"); written for
   `SamplingKind.sumsq/transpose`, now replaced by the engine and the oracle, so it needs re-deriving.

#### 4b. Decided rows whose options wait for Part 2

Sources: survey 03 §5 B; survey 05, items 8 to 11; survey 06 §5 E.

8. **The user's choice of `over_orders` through the plan** (row 2.9). Its name is undecided; on layouts where the
   scan is a Python loop, `'scan'` does more work than `'loop'` for nothing; nothing timed.
9. **Trial policies (b) and (c)** (row 4.3), an optimizer option; its name and values are open. Check the adjoint cost
   estimate before fixing (b) as the default.
10. **The plan itself and sample chunking** (rows 7.1, 7.4): an optional `plan=None` keyword on `sampling_variables`
    and wherever row 7.3 puts it; chunk sizes as array shapes of the batch; the pad-and-reshape helpers; the
    least-squares oracle's fixed hold list (`xi`, `mu`, `nu`, `eta`, `r`) becomes a field of the plan. **This restores
    the memory control lost in Part 1** (see the box above).
11. **Compiled phases** (row 8.3): which phases are compiled; several MC-SGD steps in one program (natural size
    `check_every`; a user's draw would need a host part and a traceable part; "wanted eventually, not in this arc");
    a whole Newton iteration as one program was "not proposed". Part 1's requirement: nothing may block these.

#### 4c. Carried to Part 2 from the implementation of Part 1 (target decisions, that section)

Sources: survey 03 §5 C; survey 07, items 1 to 6; survey 09, item 8; survey 10, items 15, 16; survey 02, items
42 to 45; survey 16, items 19 to 21; survey 21, items 13, 14; survey 17, item 32; survey 11, item 9; survey 12, item 20.

12. **The contraction order inside one step of `jet_contract` on numpy.** A product step is one three-operand
    `contract` call; numpy's forced `_pairwise_path` breaks a three-way tie towards the first pair and contracts the
    carried jet (all its slots) with the core first, the expensive order, at every step: 16 of 20 product cases at
    orders 2 and above, 20 of 20 at order 1. Representative step (`W = 2000`, TT ranks 24, Tucker rank 12, order 4):
    7.2e7 against 2.0e7 flops. Measured 2026-11-21 (numpy, laptop): the engine is 2 to 6 times slower than the old
    kernels at scale; with only this order fixed it is 2 to 3 times faster on every operation measured; numpy's
    `optimize='greedy'` made it 5 to 8 times worse; jax not measured. jax's default already picks the cheap order on
    full-slot steps. **Markers:** `PART 2 (row 5.5)` comments in `backend/contractions.py` (lines 490, 906) and the
    expected-failure test `TestOrderInsideAStep.test_on_numpy_no_product_step_pairs_the_carried_jet_with_the_core_first`
    (`tests/test_jet_contract.py` line 1038, the "1 xfailed" of every run). The day the order is fixed that test passes
    unexpectedly and the run fails: remove the decorator and the notes, and update the pinned counts of
    `test_on_numpy_what_a_product_step_pairs_first_today`. The fix is internal to `jet_contract` (or `contract`'s path
    choice) or the per-term order of item 2; `over_orders` is not the handle.
13. **Map-type operations on the uniform layout one site at a time** (= item 1).
14. **The benchmark against the released 2026.5.0**, on CPU and on a GPU pod, including the order-0 condition. It also
    stands in for the deleted bridge tests as a cross-check of the dense reference's conventions (K0 design note). It
    needs a 2026.5.0 checkout (see Inputs) and T3Polynomial running on the branch (P18). Known so far: Part 1 is slower
    on small problems (`examples/fit_hilbert_from_apply_derivatives.py` went from 5.8 s to about 11 s: per-call
    overhead plus item 12; whether users are told is not recorded); the cost of `Kp` (the curvature part of the exact
    Hessian product) against the old two-hole kernel was never measured ("the benchmark is Part 2's").
15. **A scan over several jet axes**: with two or more jet variables `jet_contract` loops over the partners'
    multi-indices under both `over_orders` settings, so the compiled program grows with the box. Faster algorithms
    (order of multi-indices, a scan over more than one jet axis, transforms) live inside `jet_contract`. Marker:
    `PART 2 (row 5.4, jets in several variables)` in `backend/contractions.py` (lines 485, 899). Not verified: whether a
    nested scan over several jet axes fits the scan-body rules.
16. **The zero slots of an input affine in several variables**: `affine_jet(ww, p_1, ..., p_m)` fills a box of `2^m`
    slots holding `m + 1` nonzero coefficients, and Part 1 visits every slot. A sparse form, if it matters.
17. **Data measured to a total degree**: Part 1 stores it in the box with weight zero on unmeasured slots. A cheaper
    storage, if wanted.
18. **The contraction order of a many-operand einsum**: `jnp.einsum`'s default `optimize` differs between jax
    versions (`'auto'` on 0.10, `'optimal'` on 0.4.30, exhaustive and exponential); the dense reference contracts a
    whole network in one einsum, which hung CI's floor leg, so `sampling_definitions._einsum` passes
    `optimize='greedy'` (line 455). Open: how such an order is chosen, and whether the house rule "no `optimize` on
    jax" needs a caveat in `CLAUDE.md`. Marker: that function's docstring.
19. **Hard typing inside the engine** (Nick, 2026-11-22): a group letter (`Q`) for dual jets in `jet_contract`'s
    grammar beside the jet group `P`; products of `P` give `P`, a `Q` operand makes the product `Q`, a readout needs
    exactly one `Q`, two are an error; checked once per cached string. And types on the declared graph (each variable
    and step typed, checked at import). Meant to take the matcher arc's declaration language and arrow table (§2b
    item 10). The target decisions still write the jet group as `J` (renamed `P` in M0).
20. **The option to skip the engine's entry masking** (the packing plan, §10; "it may become part of the Plan object.
    Not certain, let's deal with it when we get there"). **Its stated premise is now false**: the packing plan argued
    it was safe because outputs are "canonical everywhere", but since decision 191 a carried frame keeps the caller's
    padding (tangents from `project`, `project_oblique`, `transport`, `+`, `randn`, `local_model(frame=)`,
    `newton_cg(start_frame=)`, and a batch's `take`). It needs its own precondition ("every input made by the
    library") and is entangled with the masking question. Related cost: the engine re-selects a frame held fixed
    through a CG loop on every call (junk-rule survey, "Not covered").

#### 4d. Further Part 2 items from the notes

21. **Algebraic fusion of the Gauss-Newton product for probes.** With an orthogonal frame and a gauged tangent,
    `xi_tilde` seeded by `Jp` equals the frame's `eta_D_dot`, and the Tucker term reduces to two `n x n` Gram matrices
    with no intermediate of ambient size (5e-16; `EVALUATOR.md` "Two kinds of fusion"; `scripts/gn_fusion_check.py`).
    Needs a composed product hook; unchecked with weights, jets or a tangent stack; does not apply to the corewise
    frame. **Proved in the first design and mentioned in no later plan**: possibly lost (survey 04, item 7).
22. **Cheaper alternative rules in the variable graph** (`EVALUATOR.md`, "Open questions"): `nu` through `L` as the
    bond gauge matrix applied to `nu`; for apply and entries, `nu_tilde` as the residual times the held plain `nu` (a
    multiplication in place of a sweep). Should the engine choose between rules, resolved before the walk? (Survey 04,
    item 8.)
23. **Route selection by what is held** (e.g. use a held `eta_D` instead of recomputing `eta` on the centers route):
    deliberately not built in P5 (survey 10, item 17).
24. **Exact mode on a manifold frame recomputes `nu_L` and its tilde at every `Kp` query** (not on Part 1's hold
    list); at parity with 2026.5.0's two-hole re-sweeps (survey 12, item 21).
25. **Costs accepted in P16**: the floor value `f_resolution` is queried per trust-region rejection (O(data); 2026.5.0
    cached it once per run); the display's slow path costs one forward per row on another batch; a `start_frame`
    without centers costs one extra compile under `use_jit` and, for probe, recomputes `nu`, `eta` in every Hessian
    product; the alignment loop recomputes the forward at each pass. (Survey 12, item 22.)
26. **Entries' scatter on numpy** (`np.add.at`, `backend/sampling_steps.py` line 832) is slow; swap in `np.bincount`
    per column, or a sort and `add.reduceat`, behind the step (survey 11, item 10).
27. **The same-frame guard masks both frames even when `p.frame is frame`** (0.07 to 0.15 ms per call), recorded and
    not taken; `utv_corewise_inner` on the CG path (0.53 against 0.64 ms eager), informational. (Survey 21, items 15,
    16.)
28. **Compilation per `(want, held)` pair under jit**, and **memoized scan bodies keyed on a hashable structural
    specification** (else eager jax recompiles every call): status unknown. (Survey 04, items 9, 13.)
29. **Bond arrays of length `d+1`**: per-site maps read `mu[:-1]` and `nu[1:]`, which are copies on jax; storage as
    `d+1` arrays or `d` plus a terminal behind a view: cost unknown (survey 04, item 12).
30. **A readout holds all order slots of its pair at once** (one `contract` along the order axis); which jet carries,
    and which two form a readout's pair, is a free and untested choice (a per-term choice belongs to item 2); strings
    with more than three full jets loop beyond the first (none exist in Part 1). The maintainer was to be told of
    the three-full-jets readout choice before P6; no record that he was. (Survey 09, items 9 to 11, 13, 14.)
31. **The open questions of `EXECUTION_PLANS.md`**: the priority for spending memory; whether a timed `measure`
    policy is wanted at all (it makes the plan machine-dependent); which executors first and how streamed data enter;
    reduction order and accumulator precision over very many chunks; padding the last chunk so one trace serves any
    count; several sweeps in one scan; float precision; held variables kept in host memory and fed a chunk at a time;
    measurements on target hardware (`eta_axes.py`, `sweep_blocks.py` "need a GPU run before any default beyond
    `current` is chosen"). (Survey 04, item 10.)
32. **Untested in the level experiments** (2026-11-14): real GPUs; eager jax (needs a stable scan body with operands
    on the carry); whether XLA copies on reshape; compile time of nested scans; the exact Hessian and apply under
    levels; held variables per level on the uniform layout. (Survey 05, item 3; survey 04, item 24.)
33. **Not assessed for speed**: order 0 against the old plain kernels where it matters; the tilde-dot grade, the uniform
    layout, `K`/`C` stacks, several sample axes, apply and entries at higher order; "whether one contraction per term
    is itself the best plain program". (Survey 05, item 13.)
34. **Tests the plan design called for**: plan invariance (including a sample count not divisible by the chunk); no
    reference cycles after a call; peak memory within budget for every call a sizing function claims to serve; memory
    affine in the chunk size; plan validation at construction. (Survey 04, item 11.)
35. **Lessons from 2026.5.0's chunking** for when it returns: on current XLA a remainder chunk is allocated on top of
    the full one (`max_chunk_size_within` overshot about twice; `_wchunked_sum` doubled the peak). (Survey 26, O-20;
    survey 04, item 34.)
36. **Lessons from the uniform CPU cost attribution** (2026-08-26): padding every TT bond to the uniform maximum costs a
    factor `r` on the boundary modes, whose true rank is 1 (predicted 11.1x, measured 10.1x); batching over `d` on CPU
    turns many small BLAS-friendly einsums into fewer, much dearer batched ones; a memory estimate that compiles XLA
    cost about 0.8 s per call on the numpy path, at every continuation level; time only on a quiet machine (contention
    once inflated a gap 15x). (Survey 26, O-44, O-48.)
37. **A consumer acceptance list** (2026-11-14, "draft, not yet agreed in detail"): a `plan=` keyword on the frontend
    `newton_cg` reaching the local model; chunking of the sample, the data and the validation pair from that call; all
    three backends with jit, a sharing geometry, `padded_from`, the exact Hessian and the verbose display. Re-derive
    against the new signature `newton_cg(geometry, oracle, batch, x0, ...)`. (Survey 04, item 44.)
38. **An operator data metric** (within-mode mass matrices or quadrature weights for probe, correlated slots, a
    nonlinear loss's Hessian): "Part 2 at the earliest" (data-metric audit, R-2); only the `Y`-typed argument leaves
    room for it. **Placement uncertain** (a feature more than performance; see also §5c). (Survey 13 §5 B, item 5.)
39. **The `jnp.einsum` / jit test-time costs** that grew with the engine (`test_dispatch.py`'s `jet_contract` jit test
    about 53 to 60 s): listed in §5f; Part 2's test-time work could take them.

#### 4e. Traced masks: no recompile when uniform ranks change

Nick's idea (2026-12-04, `dev/howdoi/IDEA_traced_masks_for_part2.md`: "a note, not a plan: nothing here is designed or
decided"); he wants it **raised when Part 2 is planned**.

- **The situation.** A jitted function of a uniform object recompiles whenever the ranks change, even at fixed padded
  sizes `N`, `n`, `r`: the masks are host numpy arrays, static structure hashed by value into the compile key, and a
  traced mask is refused (`require_concrete_masks`). New values never recompile; new ranks always do. Padding buys
  shared layouts (stacking, `+`, batching), not fewer compiles (`jit_recompile_scout.md`, with trace counts under both
  supported jax versions).
- **The idea.** Grow the padded size rarely and in big steps (20, 40, 60, ...) while ranks grow often and in small
  steps, with no recompile between big steps: masks become traced data, at least somewhere.
- **His scope thoughts.** Find a clean way that does not re-architect the uniform layer; if one exists, Part 2 is the
  time. It could be limited to what fitting needs. The backend sampling functions look easy (they mask only on input
  and output), so Newton-CG's inner CG loop could be jitted on traced masks and not recompile on a rank change.
  Retraction and orthogonalization are less clear.
- **What exists.** `backend/linalg.py::pad_safe_svd` accepts traced masks; `tests/test_dispatch.py::test_jit_pad_safe_svd`
  shows one compile for every mask pattern. Every caller passes host masks today. The packing plan noted that masking
  by `where` "would work with traced masks". The current plans keep "a rank change recompiles, as today" on purpose.
- **When to grow the padded size.** Nick: a fixed schedule is the wrong shape; compile cost is roughly constant while
  operation cost grows with rank, so recompile more often at high ranks (e.g. 20, 30, 35, 37, 39, 40, 41, ...),
  eventually at every change; look at ski rental, measure compile and operation times, decide adaptively. Claude's
  first analysis (unchecked): offline this is lot sizing (Wagner-Whitin); a continuous approximation gives a
  square-root rule for the step; an online rule keeps time wasted on padding about equal to time spent compiling
  (2-competitive). Caveats: the cost may be flat on GPU at small sizes; a persistent compile cache favours a fixed
  lattice of sizes; memory caps; three padded sizes. Prefer a user-settable schedule with a model-based default over a
  hidden controller.
- **Bears on it:** the masking question (multiply or select; selection does not need host masks):
  `dev/OPEN_QUESTION_masking_mechanism.md`, `09_DECISIONS.md`.
- **If done, update** `docs/howdoi/numpy_jax.md` ("What recompiles", "Uniform objects under jit", whose printed trace
  counts will fail the guard) and sentences in `ragged_uniform.md`, `ranks.md`, `rounding.md`.

### What it waits on

The matcher arc (ruling 3 puts it first). P18's dry port, so T3Polynomial runs on the branch. A 2026.5.0 checkout for
the comparison, and a GPU pod. The masking question, for item 20 and traced masks. The sitting with Nick on
performance hooks and defaults, for 4a. The conflict over where the plan lives (`09_DECISIONS.md`).

---

## 5. Part 3: the backlog

### Purpose

Work that is wanted but has no slot: items parked by the arcs of the refactor "for after Part 2", the rest of the
how-do-I findings, and the backlog that predates the refactor. The maintainer, 2026-11-20 (tentative): "let's make sure
we take a moment to consider the backlog. We may make another Part 3 from the backlog before release." He chooses what,
if anything, goes into it.

### What is already decided

Little: the items below carry their own rulings. The packing arc's rulings upstream of sampling stand, with only their
timing moved (5a). The `fit(...)` facade was deferred to a later release (`CLAUDE.md` still says "1.1", the old version
naming).

### Inputs

- `dev/archive/handoff_2026-12-05_pre-consolidation.md` (the old `dev/HANDOFF.md`), its backlog (lines 310-503);
  survey 26 §5 (all 51 items, with whether the refactor changed their footing).
- `dev/archive/graded_messages_2026-12-05/PACKING_PLAN.md` §10 and `PACKING_INVESTIGATION.md` §10.7-10.9.
- `dev/howdoi/LIBRARY_FINDINGS.md`, `FEATURE_IDEAS.md`.
- `docs/contributor/deferred_and_rejected.md` (the rendered ledger of deferred items).
- `dev/paper_scope.md` (the toolbox reference paper).
- `dev/archive/consolidation_2026-12-05/zeroing_validation/LIBRARY_SURVEY.md` and
  `dev/archive/graded_messages_2026-12-05/implementation/JUNK_RULE_SURVEY.md`.

### The items

#### 5a. Parked by the packing arc for after Part 2

1. **The audit of the rest of the uniform library for canonical padding** ("liberal in what it accepts, canonical in
   what it returns" for new outputs): `ut3_linalg`, `ut3_svd`, uniform `+` and `*`, `resize`, the uniform retractions,
   the weights. Footing changed: the 2026-12-05 library survey (`LIBRARY_SURVEY.md`) found six reads that depend on
   padding and ten results returning junk; fixes A and B landed (`b58752e3`); five lean cases were left (5e); the
   plan's tool `packing_audit/junk_in_plugin.py` was withdrawn with K7's first design; audit new outputs only (the
   junk-rule survey's finding 4); the guide is now `docs/contributor/padding_zeroing_guidelines.md`. What remains is
   unknown: start from the library survey. (Survey 26, O-34; survey 15, item 16; survey 16, item 22; survey 21, item 13.)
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

#### 5b. The rest of the how-do-I findings, and the feature idea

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
  (partly addressed; the rest waits on the masking question), 86, 87, 95, 102, 103, 115 (no random constructor takes a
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

#### 5c. Features and design work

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

#### 5d. Numerics, dtype, randomness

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

#### 5e. Uniform-layer padding leftovers

34. **The library survey's lean cases, left by decision 219**: tensor scaling `*`, `/`, `-x` (`ut3_scale`) passes
    Tucker and TT padding through (two lines to fix); `UT3Weights` and `UT3FrameWeights` `concatenate`/`kronecker` keep
    junk; `ut3_absorb_weights` keeps junk (its docstring argues "garbage-transparent"); `ut3_tie_tucker_factors`
    leaves the group mean of junk in Tucker padding, and `shared(UNIFORM_COREWISE).frame(x)` carries it into all four
    frame stores; `ufv_base_point_tangent`'s last TT variation slice holds the frame's last left core padding. Borderline,
    the surveyor's lean is to leave: tangent and variation entrywise operations carry their inputs' junk. (Survey 23
    §5 C; survey 01, item 19; `LIBRARY_SURVEY.md` §2, §3.)
35. **Areas no padding survey covered**: jax, jit and float32; the engine internals (relied on the registry); `mc_sgd`
    and `adam` on a uniform point; the uniform regularization path; `optimizer_display`; shared geometries with weights
    or `align_padded(sharing=...)`; `ut3_operations` arithmetic, `ut3svd`, the `ufv_*` conversions, stacked `C`/`K`
    cases; the optimizers' per-step objects. (Survey 23 §5 C; survey 21, item 24.)
36. **Small gaps from the last day's pieces**: numpy's "invalid value" warning for `±inf` padding in `allclose`; a
    public elementwise-mask builder was deliberately not added. The others are Part 1 loose ends (see
    `07_REMAINING_PART1.md`, section 7.4, item 33; section 7.3, items 22 and 25; and the section's caveats for the
    `None` leaf in a `mask=` tree). (Survey 23 §5 F.)
37. **Recorded and not changed**: the batch's `take` passes the caller's padding through (a holder, decision 200) and
    does not refuse a `y` with a sample axis of 1; `LocalModel.batch` rebuilds its wrapper on each access (decision
    205); the frontend `fitting.LeastSquaresBatch(...)` constructor accepts any member kind until checked. (Survey 01,
    item 26; survey 21, item 23; survey 02, item 59.)
38. **A public "junk-in" checker for backend users** who write their own uniform functions (a tool that feeds junk
    padding and checks the output does not depend on it). K7's reviewer suggested it and proposed keeping the helpers
    test-only and recording it as deferred "for the maintainer"; nobody answered. This is a question for the
    maintainer before it is work: see `09_DECISIONS.md` A23, which also asks about the `project` alternative below.
    (Survey 21, item 26; `dev/archive/graded_messages_2026-12-05/implementation/k7/REVIEWER_PRENOTES.md` §6 Q5.)
    Also never answered, and may be dropped: the junk-rule survey's alternative for `UNIFORM_COREWISE.project` (return
    the whole tangent as given), which decision 203 did not take (survey 21, item 30).
39. **What the lean K7 guard does not catch**, by decision: inline-built tests see clean padding (836 of 1,090 builder
    calls); paths no registered case runs; a new module of uniform functions until it is added to the registry.
    Authors and reviewers cover these. (Survey 21, item 21; survey 22, item 21.)

#### 5f. Tests, CI and tooling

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

#### 5g. Documentation and records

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
    move's plan and script: `dev/backend_folders/`, in the archive once swept.)

#### 5h. Downstream: T3Polynomial's migration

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

#### 5i. Overtaken: backlog items that no longer apply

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

### What it waits on

Parts 1 and 2. Then the maintainer's choice of what goes into a Part 3, if any.

---

## 6. The simplification pass

### Purpose

The maintainer, 2026-12-05 (his words, `dev/archive/consolidation_2026-12-05/PROCESS_HANDOFF.md` §2): "A perennial
pattern is that things have been over-complicated in this Part 1 arc, particularly later in the arc, and particularly
in the K-slices." Among the symptoms: "The proliferation of bloated functions; e.g., lots of functions which have,
say, 40 lines of comments and 10 lines of checking code, just to do a trivial operation, often a one-liner in the
return. If I look at any one function in particular I can see the reasoning for why it is the way it is. But scanning
over the new code from an eagle eye view, it just seems like something is wrong." And his conclusion: "Maybe the
solution is for me to be more watchful, do things in smaller chunks, and accept that drift will happen and we need to
periodically clean it up." The pass is that clean-up: smaller code that does the same thing.

### What is already decided

Only that it is wanted. Its place in the order is the maintainer's to set (`09_DECISIONS.md`), as is what it looks
for; "how drift is cleaned up: a periodic simplification pass, and what it looks for (hand-written validation,
repeated docstring text, stale documents)" is an open process question. One consideration for placing it: the matcher
arc (§2, V4 and V5) replaces much of the hand-written checking, so a pass after it sees less; a pass before Part 2 lets
Part 2 build on simpler code.

### Inputs

- `PROCESS_HANDOFF.md` §2 (his observations), §4 (the orchestrator's account of why functions grew: requirements
  that only accumulated, rules handed over without their purpose, nobody owning proportion), §8 (open questions).
- `dev/validator/PLAN.md` §3.11 (what the matcher replaces) and survey B (590 `raise` sites; checking is 19% of body
  lines).
- `JUNK_RULE_SURVEY.md` (where "junk in, clean out" was applied too literally).
- Surveys 10, 11, 17, 21, 22 (the candidates below).

### The items: candidates the notes already identify

1. **Hand-written structural validation**, to be replaced by `match_shapes` (§2, V4 and V5):
   `TuckerTensorTrain.validate` (43 lines of checks, one pattern and one line in the prototype) and the other 12
   `validate()` methods; `check_fv_pair` (26 lines); `check_probe_data` with its helpers (about 60 lines, 3 in the
   prototype); `pack_vectors`' 24 checking lines; the engine's `_check_stacks`, `_read_K`, and its `y` and weight shape
   readers; bodies that re-derive sizes (`lead = arrays[0].shape[len_P:-1]`, building `GroupLengths`). (Survey 25
   §3.11; `dev/validator/PLAN.md` §0.)
2. **The requirements that made functions long** (the orchestrator's account, §4 item 6): the error table, docstrings
   written in full before code, one argument per line with a shape comment, each applied to every function touched.
   Review whether each is earning its length per function, not as a rule. (Survey 23 §6.)
3. **Over-literal "junk in, clean out"** (junk-rule survey): the engine's `'w'` echo is cleaned on the uniform layout
   (a carried object rewritten; real values unchanged; decision 199 kept the behaviour and asked P19 to correct three
   docstrings) and `ut3_unscale_coordinates` rewrites its TT supercore; the 14 groups of sentences that state the plain
   rule ("every output's padding is zero") are P19's to correct (`07_REMAINING_PART1.md`). The refined rule (decision
   191): what is new in an output has zero padding; what is carried through is returned as given. (Survey 21, item 9;
   `JUNK_RULE_SURVEY.md` findings 1 to 3.)
4. **Layered masks in the engine**: the sample's `N` mask, the start masks and the exit masks cover one another; the
   uniform tangent faces mask twice (the engine's exit mask, then `_remasked_transpose_output`). Kept on purpose in
   P11; K5 rewrote the masking; what survives is unknown. (Survey 11, item 17; survey 22 §3.2.)
5. **Duplicated helpers**: three in `backend/fv_operations.py` copy code of modules it cannot import
   (`_tucker_down_factors`, `_tt_left_orthogonal_norm`, `_tt_core_direct_sum`, each naming its twin) (survey 10,
   item 21).
6. **Private helpers used across modules**: `jets._lowest_precision_dtype`, imported by `data_preparation` and
   `sampling_variables` (a public home in `common`?); the frontend reaching private backend helpers
   (`jets._kind_and_order`, `_squared_weights`; check whether still so). (Survey 10, items 18, 20.)
7. **Small code smells**: `fitting._frontend_frame` repeats `frame_form`'s layer test by hand (`t3toolbox/fitting.py`
   line 1017); `sampling_variables._DIRECTION_MASKS` (line 771) is read only by a test
   (`tests/test_sampling_graph.py:173-177`): a record kept as code beside `_UNIFORM_MASKS`. (Survey 15, item 25;
   survey 11, doubt 3.) The others are Part 1 loose ends (see `07_REMAINING_PART1.md`, section 7.4, items 29 and 31;
   section 7.3, item 21; section 6.9, item 85).
8. **Tests**: see `07_REMAINING_PART1.md`, section 7.1, item 2; section 7.3, items 15, 16, 18, 25.
9. **The codebase-wide style audit** announced in the 2026-11-02 handoff ("Nick's own read first; breaking
   release"): never planned since; status unknown (survey 04, item 33; survey 03, item 57).
10. **Stale documents in `dev/`**: this consolidation is the first such pass.

### What it waits on

The maintainer's decision on its place and scope.

---

## 7. Before release

### Purpose

A release ships Parts 1 and 2 (and whatever of §1, §2, §5 and §6 is done) to users, as one large and breaking change
from 2026.5.0. Before it: a complete review, the gates, and the notes that tell a 2026.5.0 user what changed.

### What is already decided

- **No release of Part 1 alone**; the work stays on the branch until both parts are done (2026-11-16,
  `REVIEW_DECISIONS.md` entry 95, among the small items settled with the maintainer; restated in the old handoff's
  "standing rules" as "No release until Part 1 and Part 2 are both done"; his own words not quoted; firmness not
  recorded).
- **The backlog is considered after Parts 1 and 2, before the release**, and a Part 3 may be made from it (Nick,
  2026-11-20, tentative).
- **The draft pull request #26** (`graded-messages` into `main`, opened 2026-11-19) exists so that both CI legs, the
  examples and the docs build run on every push to the branch. It is not to be merged before Parts 1 and 2 are done
  (`dev/archive/graded_messages_2026-12-05/PART1_PLAN.md` line 2811 and the old handoff; who set this is not recorded).
- Nothing in the notes says when, in calendar terms, a release can happen, or what its version number is.

### Inputs

- `10_PROCESS.md` for the release gates (as run for 2026.5.0: full suite; the slow tier, serially; the floor suite;
  doctests and the `-W` docs build on both environments; all examples; a wheel smoke test in a fresh venv) and the
  release steps (bump the version sites, stamp the CHANGELOG, re-cut the untracked `release_notes_<version>.md`, gates,
  CI green, tag, approve `pypi`, clean-venv check, GitHub Release).
- The precedent for a complete review: the whole-library pre-release review of 2026-08-22 (19 lanes, 186 findings;
  `dev/archive/review_2026-08-22/`), done before 2026.2.0.
- `07_REMAINING_PART1.md` for the upgrade notes and CHANGELOG lines that P19 writes.

### The items

1. **A complete review of code and documentation** before the release: planned (as relayed for this consolidation);
   no note gives its scope or form yet. It is the natural place to show the maintainer the public names the
   orchestrator decided alone (for example `check_coordinate_scales`, recorded "for the maintainer" in P3 with no
   record that he saw it; survey 09, items 31, 32).
2. **The release gates** (`10_PROCESS.md`). Two notes bear on them: the slow-tier command in `CLAUDE.md` lacks
   `tests/test_sampling_uniform.py`, whose slow rows `run_gate.sh` already runs (P19's fix, `07_REMAINING_PART1.md`);
   and which local environment is the floor gate is unclear (`10_PROCESS.md`).
3. **Upgrade notes and CHANGELOG.** `CHANGELOG.md` and `docs/release_notes.md` are untouched on the branch, though much
   released behaviour has changed. P19 writes Part 1's notes (`07_REMAINING_PART1.md` holds the list). Each later arc
   adds its own: §1's fixes change released results (A, B, 82 and others); the matcher arc turns silent and opaque
   failures into refusals and changes frontend messages (V4, V5); Part 2 adds options and restores chunking. Whether
   users are told that Part 1 is slower on small problems is not recorded (4c item 14).
4. **The how-do-I page on upgrading** (item 32) and the wiring of the pages into the docs and README (§3); the README's
   how-do-I section only after the pages are on `main` and deployed.
5. **PR #26**: merge it, or replace it, once Parts 1 and 2 are done.
6. **Branch clean-up** (Nick's call, `09_DECISIONS.md`): the side branches on `origin` (`k1-wip`, `k3-wip` to
   `k7-wip`, `corewise-mask`, `allclose-fix`, `carried-frame`, `padding-gaps`, `randn-padding`, `randn-keyword`,
   `padding-ab`, `howdoi-docs`, `validator-plan`) can be deleted once `graded-messages` and the tags `archive/<name>`
   are pushed: every one is either merged or kept under a tag. `p16-wip` and `m2-wip` were never pushed; they exist
   only as the local tags `archive/p16-wip` and `archive/m2-wip` until the tags are pushed. The commands are in
   `dev/HANDOFF.md`.
7. **Zenodo DOI and the `gh-pages` branch** (5c item 24), if wanted with this release.

### What it waits on

Parts 1 and 2 (and the matcher arc between them); the maintainer's choice on a Part 3 and on the simplification pass;
the complete review; green gates.
