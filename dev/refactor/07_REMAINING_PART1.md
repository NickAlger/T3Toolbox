# 07 · The work left in Part 1

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

## Purpose

Part 1 of the graded-messages refactor rebuilds the library's sampling layer (`probe`, `apply`, `entries`, their
derivatives and transposes) around one engine, and the fitting layer on top of it. Slices P0 to P16 are built, and so
are two arcs inserted on the way: the data metric (M0 to M5) and packing (K0 to K7), plus a few small pieces on
2026-12-05. What is left is the finishing work: two small corrective slices, the switch of the examples and pages to
the new call form, a dry run of the main downstream consumer, and the documentation slice that writes the release
notes and brings every page in line.

This document is the working description for the session that builds that remainder. For each piece it says why it
exists, what it must do (in today's names), and lists every item that earlier slices carried to it. Over three weeks
those carried items were scattered across a 2,000-line log, about forty handovers and two carry-over files; this is
their one home. An item not listed here, in `08_ROADMAP.md` or in `09_DECISIONS.md` is lost.

## What this covers

- The `from_t3` slice, the seed-route slice for `c`, P17, P18 and P19.
- What the notes carried to "the check-in between P19 and P20" or to the old P20 that K0 (which took P20's place)
  did not do.
- Loose ends of finished slices that are plainly Part 1 clean-up: items handed between the K slices and never
  reported closed, small test and message nits.

It does not cover work planned after Part 1 (the bug fixes from the how-do-I pages, the matcher arc and its `typ.Any`
audit, Part 2 on performance, the backlog): that is `08_ROADMAP.md`. Questions only the maintainer can answer are in
`09_DECISIONS.md`, Part A; where one blocks or shapes a piece here, this document says so in a line and points there.

## Connected documents

- Before: `01_OVERVIEW.md` (why the refactor exists, the state in one page). For the design that P19 documents:
  `03_DESIGN_sampling.md` and `04_DESIGN_data_space_and_packing.md`. For what each finished slice built:
  `05_BUILT_part1.md` and `06_BUILT_packing_and_after.md`.
- With: `09_DECISIONS.md` (open questions that shape P17 and P19; the register of decisions in force);
  `10_PROCESS.md` (how slices are run, the gate, the machine's limits); `02_GLOSSARY.md` for any term.
- After: `08_ROADMAP.md` (what follows Part 1).

**Status:** 2026-12-05. Facts checked against commit `8530f679` on the branch `graded-messages`.

---

## Terms used here

- **Ragged / uniform / packed.** The ragged layer holds a Tucker tensor train (T3) as tuples of arrays of different
  shapes. The uniform layer pads them into single arrays ("supercores") with boolean masks marking the real slots, so
  jax can vectorize. A *packed* per-mode object is the uniform form of `d` vectors: one array of width `N`, with the
  mode sizes alongside (the frontend class `PackedVectors`).
- **The engine.** `t3toolbox.backend.sampling_variables.sampling_variables`: one function computing any sampling
  quantity from a declared graph of rows. **Held variables** (`HeldVariables`) are values handed back to it so it does
  not recompute them; the engine trusts their values.
- **Data space `Y` and its dual `Y*`.** The forward outputs `z`, the residual `r = z − y` and a forward derivative
  `Jp` are elements of `Y*`. The data metric `M = γ · block_weight² · full_weight²` (`γ` the minibatch scale) maps
  `Y* → Y`. A transpose takes an element `c` of `Y` and returns `Jᵀc`. The misfit is `½⟨r, M r⟩`.
- **Turned.** Stored with every jet (Taylor) axis flipped, so that the pairing of two jets is a corner coefficient.
- **Two-hole.** The second-order transpose `d(J(x)ᵀc)[ẋ]`; public as `*_corewise_hessian`; the engine's `Kp`.
  `JtJp` is the engine's `Jᵀ(M Jp)`, the Gauss–Newton product.
- **Oracle and batch.** The fitting layer's access to data: `LeastSquaresOracle` answers queries on a
  `LeastSquaresBatch` (kind, jet shape `order`, sample, data `y`, `block_weight`, `full_weight`).
- **The translation.** Temporary code in `t3toolbox/optimizers.py` that still accepts the 2026.5.0 optimizer call
  form `(geometry, kind, sample, data, x0, order=, weight=, ...)` and maps it onto `(geometry, oracle, batch, x0,
  ...)`. It was always to be deleted in P17.
- **Corewise.** Optimization over the raw cores `(B, G)` of a point; its "frame" is the point itself.
  `t3_corewise_frame` builds the four-store frame `(B, G, G, G)` that lets tangent code run at such a point.
- **The gate.** `dev/refactor/tools/run_gate.sh`: suite, module doctests, quickstart, pages, examples, Sphinx `-W`,
  and on request the slow tier. Its helpers sit beside it.
- **T3Polynomial.** The main downstream consumer, a separate repository at `/home/nick/repos/T3Polynomial`, still on
  the 2026.5.0 interface.

## How to read the checklists

Each item ends with its status and its source.

- Status: **[checked]** = open, and seen open in the tree at `8530f679`; **[not checked]** = open according to the
  notes, not looked at here; **[unknown]** = carried and never reported closed, not settled here. **[placement
  uncertain]** = it may belong after Part 1; listed here so it is not lost.
- Sources: `S02 #24` = survey report 02, its section 5, item 24. The reports will live at
  `dev/archive/consolidation_2026-12-05/survey/`: 01 K and M decisions, 02 slice log, 03 target decisions, 04 origin,
  05 review-decisions log, 06 Part 1 plan, 07 plan reviews, 08 notation, 09 P0–P3, 10 P4–P7, 11 P8–P12, 12 P13–P16,
  13 M0–M1, 14 M2–M5, 15 packing investigation, 16 packing plan, 17 K0–K2, 18 K1, 19 K3–K4, 20 K5, 21 K6–K7,
  22 K carry-over notes, 23 process and last day, 24 how-do-I pages, 25 matcher plan, 26 old handoff and backlog,
  27 commit history and code (its section 4 is the documentation census).
- Old notes: `GM/` = `dev/archive/graded_messages_2026-12-05/`, `IMPL/` = `GM/implementation/`. `PLAN` =
  `GM/PART1_PLAN.md`, `TD` = `GM/TARGET_DECISIONS.md`, `PPLAN` = `GM/PACKING_PLAN.md`, `LOG` = `IMPL/LOG.md`,
  `KAD n` = entry n of `IMPL/K_ARC_DECISIONS.md`; `RD n` = entry n of `GM/REVIEW_DECISIONS.md`. Labels such as
  `O-50` (an open point of `PLAN`, answered by the maintainer), `N47` (a row of `PLAN`'s table of names) and
  "row 9.7" (a row of `TD`) are pointers only. Line numbers in the tree are at `8530f679`.
- The names in `PLAN` are often stale (survey 06, section 7): `J` is now `P`, `residual` is `c`, the kind-polymorphic
  helpers are split per kind, `weight` is `block_weight` and `full_weight`. Do not copy its code snippets.

---

## 1. The order of work and what each piece is for

| # | Piece | Purpose | Size (as the notes give it) | Waits on |
|---|---|---|---|---|
| 0 | New-process session (not a slice) | Settle how much process each change gets, then try it on the slices below | not given | the maintainer |
| 1 | `from_t3` | Make the ragged-to-uniform conversion refuse widths below the ranks instead of truncating silently | **built 2026-12-07** (see section 2) | done |
| 2 | Seed route for `c` | Hand a transpose's data argument to the engine as a seed of its own type, not in a slot of the dual type | **built 2026-12-07** (see section 3) | done |
| 3 | P17 | Move every example, page, test and the README to the new optimizer call form; delete the translation; add the external-optimizer helper | **built 2026-12-08** (see section 4) | done |
| 4 | P18 | Run T3Polynomial's main fit through the new interface without changing it, so Part 2 can benchmark it | not given | 3 |
| 5 | P19 | Write the CHANGELOG and upgrade notes; rewrite and correct every page; new pages on the sampling variables | not given; the largest | 3 (its external-optimizer section), 1, 2 |
| 6 | Check-in on `t3_corewise_frame` | Show the maintainer every remaining use; delete or keep with a reason | small | 5 (its closing note) |
| – | Loose ends (section 7) | Small clean-ups left by finished slices | each small | none; any time |

**Why this order.** The maintainer paused the work after K7 ("Once K7 is complete, please pause", KAD 183); the log
records what comes next "on his word, before P17: the small `from_t3` slice and the seed-route slice for `c`"
(LOG:1990-1992). The seed route goes
before P17 so that P17, P19 and the matcher arc all find the transposes on their final route (Claude's placement
reasoning, KAD 144; Nick: "Let's plan it as a slice after K7 and before P17, as recommended", 2026-12-03, KAD 145;
firmness not recorded).

**Before any of it: the new process.** On 2026-12-05 the maintainer moved the process discussion to a new session,
"to develop new process there, then test it out on the remaining Part 1 slices" (KAD 204; Nick's own words). The
handoff for that session is `dev/archive/consolidation_2026-12-05/PROCESS_HANDOFF.md`; see `10_PROCESS.md`. Until
that session decides otherwise, the rule in `CLAUDE.md` is the one on record: "additions to the library go through
the full review process (proposal, critic, implementation, review, gates)" (Nick, 2026-11-24).

**Questions that shape these pieces** (all in `09_DECISIONS.md`, Part A):

- The sampling audit's decisions 3 and 4 (corewise sampling as point methods or as tangent operations of `COREWISE`;
  the name "Hessian" for `*_corewise_hessian`), pending since 2026-11-22. The audit advised deciding before P17. They
  shape P19's naming pages, how the pages present the corewise functions, and the `t3_corewise_frame` check-in.
- (Answered 2026-12-06: the padding is don't-care junk and there is no rule on the masking method; the released
  wording of the equivalence contract stands. `09_DECISIONS.md`, C.10.)
- For P19's mathematical note: the base point's arrows (the maintainer's "I think"), and where an index goes in a
  formula (`ν` with subscript `L,3`, Claude's choice, never confirmed).

---

## 2. The `from_t3` slice

**Built 2026-12-07.** Every ragged-to-uniform converter that takes padded sizes now raises a `ValueError` for a size
that is too small: `t3_to_ut3` (all of `N`, `n`, `r`, counted after the tails are squashed), the weights converter,
and the frame, variations, frame-weights and tangent converters. One shared check,
`common.require_pads_cover`; the T3 message also names `resize` and `t3svd`. Three things differ from the text below,
each decided by the maintainer that day: the backend checks `N` too (it truncated the mode axis silently; only the
frontend refused); the frame, variations and tangent converters are in the slice (they raised already, with numpy's
message); and the tests compare the dense tensor and the ranks with a tolerance, not bitwise against the old output.
Finding 82 is closed, the how-do-I page `errors.md` shows the refusal, and `CHANGELOG.md` has an "Unreleased" entry.
What follows is the plan as it stood.

### Purpose

`UniformTuckerTensorTrain.from_t3(x, N=, n=, r=)` packs a ragged T3 into the uniform layer, padding every core to
a common mode width `N`, Tucker width `n` and TT width `r`. It is meant to be a pure change of representation: the
uniform equivalence contract (`docs/uniform_equivalence_contract.md`) promises that converting, operating and
converting back equals operating on the ragged object. But when `n` or `r` is below the largest Tucker or TT rank,
`from_t3` truncates the cores by slicing and says nothing (the P16 implementer: Tucker ranks `(5, 5, 2)` at `n = 4`
became `(4, 4, 2)`, 30% relative error; Claude's check in `TD`: 8.8% and 62%). A width `N` below a mode size already
raises. The fault is in the released 2026.5.0 too. The how-do-I pages found it independently and list it among the
silent wrong answers (`dev/howdoi/LIBRARY_FINDINGS.md` #82).

**Decision** (Nick, 2026-11-21, `TD` after "The notes carried to P16, settled"; firmness not recorded): `from_t3` is
a change of representation and raises a `ValueError` for `n` or `r` below a rank, as it does for `N`, with a message
pointing to `TuckerTensorTrain.resize` (truncation by slicing, a deliberate operation the library keeps) or `t3svd`.
His reasoning: truncation when "padding" is a valid thing to ask for, but it belongs in `resize`, not in a
conversion. The backend conversion raises too, so raw-`.data` users get it; `from_t3weights` is to be checked for the
same gap. Its limit: it is about widths only; nothing else about `from_t3` changes (it still squashes the boundary
TT bonds to 1 by default, a separate fact, LIBRARY_FINDINGS #105).

### Specification

- Backend `t3toolbox/backend/ut3_conversions.py::t3_to_ut3` (line 31) refuses; the frontend
  `UniformTuckerTensorTrain.from_t3` (`t3toolbox/uniform_tucker_tensor_train.py:568`) inherits the refusal and
  documents it.
- The weight conversion `t3weights_to_ut3weights` (`ut3_conversions.py:178`, behind
  `UniformTuckerTensorTrain.from_t3weights` at `uniform_tucker_tensor_train.py:1762`) gets the same structural
  refusal.
- The old specification also said "fix P15's uniform frame-centers test, which used widths below the ranks". That
  was done in P16 (`eb4d5732`): `tests/backend/test_geometry.py:49-52` now sizes `n` and `r` from the point. Nothing
  left there.
- Acceptance: each converter refuses a width below a rank (Tucker and TT separately, stacked and unstacked,
  `squash_tails` on and off), with the words naming `resize` and `t3svd`; at or above the ranks, results are bitwise
  what they are today; the full gate.

### Checklist

1. `t3_to_ut3`: `ValueError` for `n` below the largest Tucker rank or `r` below the largest TT rank, in the style of
   the existing `N` refusal [checked: no such raise] (S12 #19; S16 #1; S03 #46; `IMPL/P16_part1_HANDOVER.md` §6).
2. `UniformTuckerTensorTrain.from_t3`: a Raises section in the docstring (today one line) [checked] (same sources).
3. `t3weights_to_ut3weights`: with `n` or `r` below a weight's length it hands a negative pad width to `xnp.pad`
   (my reading of lines 217-224; numpy's own error, not run); give it the library's refusal [checked by reading]
   (`TD`, same entry).
4. Not in the decision, same pattern, check each: `UT3Frame.from_t3frame`, `UT3Variations.from_t3variations`,
   `UT3FrameWeights.from_t3frameweights` (`t3toolbox/uniform_frame_variations_format.py:346, 739, 1364`) and
   `UT3Tangent.from_t3tangent` (`t3toolbox/uniform_manifold.py:521`) all take padded widths [not checked]
   [placement uncertain].
5. Tests as in the acceptance list.
6. Search the tree for calls that pass widths below the ranks. Only one is deliberate: `docs/howdoi/errors.md:570-584`
   shows the truncation ("Padding below an object's ranks does not raise, but cuts the cores", printing
   `[3 3 2] False`). Rewrite it to show the refusal and re-run the how-do-I guard `docs/howdoi/check_howdoi.py`, which
   regenerates `examples/howdoi/` [checked] (S24 5.1 #82).
7. Mark finding #82 fixed in `dev/howdoi/LIBRARY_FINDINGS.md` (it belongs to the promoted set scheduled after Part 1;
   this slice closes it early) (S24 5.1).
8. A CHANGELOG line (a silent wrong answer in released code, now refused); listed again in P19 so it is not missed
   (S02 #36; S03 #40).

### Caveats

- `t3_to_ut3` squashes the boundary TT bonds before padding when `squash_tails=True` (the default). The comparison
  should be against the ranks of the cores actually padded; this is my reading of the code, for the builder to
  confirm.
- The uniform `stack` error message suggests `from_t3(x, n=, r=)` (`uniform_tucker_tensor_train.py:1285, 1296`). It
  still holds, since it advises padding up.

---

## 3. The seed-route slice for `c`

**Built 2026-12-07** (commit `92ccf195`), on decisions the maintainer made that day (`09_DECISIONS.md`, C.5, last rows),
which differ from the plan below in three ways. (1) The seed with a stack `K` is not the public `w_tilde` but a seed
of its own: the `Jp`-seeded sweep's seed, made public as `JtJp_seed`; `w_tilde` and `g` never carry `K` (the stacks
principle). The 12 transposes hold the flip of `c` as `JtJp_seed` and want `JtJp`; the 6 second-order transposes hold
it as `w_tilde` and want `Kp`. (2) The public flips are `jets.probe_flip_jet_axes` and `jets.apply_flip_jet_axes`,
and the word is "flip" everywhere ("turn" is gone, commit `903bda7c`). (3) The licence to hold a `c` as `Jp` is
deleted from the engine's text; the route of a held true `Jp` stays. Nine doctests (the six below and their entries
twins) pass their `Jp` or `z` through the data metric with no weights; the two examples were found correctly typed
and left. No number changed: `dev/archive/process_2026-12-08/seed_route/capture.py` compares 2,560 arrays bitwise with the library
before the change. The names `*_corewise_hessian` stay (A2), with a sentence in each docstring. What follows is the
plan as it stood.

### Purpose

**What `c` is.** Every transpose (`tv_probe_transpose`, `t3_apply_corewise_transpose`, ...) and every two-hole
(`*_corewise_hessian`) takes a data argument `c`, an element of the data space `Y`, with the shape of the output `z`.
It was called `residual` until M4 renamed it.

**What a seed is.** The engine computes a transpose by an adjoint ("tilde") sweep. The sweep starts from one value,
the seed `w_tilde`, which in a fit is the residual passed through the data metric and turned:
`w_tilde = turn(M r)`. The seed is of type `Y` (turned). The Gauss–Newton product uses a private twin of the same
sweep, seeded by `turn(M Jp)`.

**What is wrong.** Eighteen backend wrappers compute `Jᵀc` or the two-hole by handing `c` to the engine as if it were
a `Jp` (12 wrappers, wanting `JtJp`) or an `r` (6 wrappers, wanting `Kp`). Those slots are of type `Y*`. The engine
then applies the metric: it returns `Jᵀ(M c)`. The wrappers pass no weight, so `M` is the identity and the answer is
`Jᵀc`. **No released result is wrong.** It was a chosen contract of P12, documented in the engine ("holding any
vector of `Jp`'s shape as `Jp` gives `Jᵀ` of that vector"). The defect is a type inconsistency with a latent hazard:
a weight reaching this route gives `Jᵀ M c` silently (measured: 4 × `Jᵀc` at a full weight of 2).

**Why fix it now.** The maintainer ruled in the matcher planning that `c` "enters at the right type", as the seed
(`dev/validator/DECISIONS.md` ruling 17; `dev/validator/FOR_THE_REFACTOR.md` item 1; Nick, 2026-12-03). The matcher
arc will check exactly these types; P17 and P19 rewrite the examples and pages that describe the transposes. Doing
the seed route first means all three meet the final route. Placement: Claude's proposal (KAD 144), accepted by Nick
(KAD 145). His lean: all 18 wrappers together, once the seed entry exists. Firmness of the ruling: not recorded.

### Specification

The slice has its own plan phase (KAD 145). Its design must settle:

- a holdable seed entry that carries the tangent stack `K`, and its public name;
- a public way to turn a forward-order `c`;
- what to do with the doctests and examples that pass a `Jp` or a `z` (type `Y*`) where a `c` is due — **left open by
  the maintainer**: "I will decide that with the orchestrator when we get to it" (KAD 146(c)); the proposal on record
  is to pass them through the data metric with no weights;
- the text of the "one contract on a value" paragraph;
- whether holding a `c` as `Jp` is then refused, or stays as the engine's documented linear route.

Acceptance: every one of the 18 wrappers returns bitwise what it returns today, on all three kinds, both layers,
with and without jets and a `K` stack; the full gate.

### Checklist

1. The 18 sites [checked]. `HeldVariables(Jp=c)`, wanting `JtJp`: `t3toolbox/backend/probing.py` 171, 355;
   `apply.py` 216, 313; `entries.py` 231, 332; `utv_sampling.py` 129, 148, 166; `ut3_sampling.py` 149, 187, 226.
   `HeldVariables(r=c)`, wanting `Kp`: `probing.py` 410; `apply.py` 365; `entries.py` 386; `ut3_sampling.py` 284,
   306, 329 (S25 #1; S01 #3; S16 #2; KAD 144).
2. The seed entry with `K`. Today the public slot `w_tilde` (type `Y` turned) has no `K`; the private node
   `_Jp.w_tilde` has it and cannot be held (engine table, `sampling_variables.py:56, 93`). A transpose's `c` may carry
   `[K]`; a two-hole's does not [checked] (S25 #1).
3. A public turn. Today `jets._flipped` (`t3toolbox/backend/jets.py:335`) is private; `probe_jet_to_dual_jet` and
   `apply_jet_to_dual_jet` turn but also apply the metric, typed `Y* → Y` [checked] (S25 #1).
4. The doctests and examples that pass a `Y*` value as `c`: the doctests of `tv_probe_transpose`,
   `t3_probe_corewise_transpose`, `t3_probe_corewise_hessian` (`probing.py` 128, 298, 365) and their three apply
   twins; `examples/fit_hilbert_from_apply_derivatives.py` (about line 145) and
   `examples/fit_hilbert_from_apply_derivatives_flat.py:137-142`, which pass
   `apply_taylor_to_derivatives(..., r / sv)` with a comment on the contragredient rule [flat example checked; the
   rest not checked] (S25 #2; `dev/validator/survey/I_duality_lint.md` §2c).
5. The "one contract on a value" text, in two places: the `HeldVariables` docstring (`sampling_variables.py:925`)
   and the module docstring (`:117-125`) [checked] (S25 #1).
6. The decision whether a `c` held as `Jp` is then refused (S16 #2).
7. Evidence. Starting point: `dev/validator/experiments/c_typed_routes.py`, which shows a turned `c` held as
   `w_tilde`, wanting `g` or `Kp`, bit-identical to today at orders `()` and `(2,)`, probe kind, ragged. Not yet run:
   the apply and entries kinds and the uniform layout [not checked] (S25 #1; KAD 144).

### Caveats

- Keep P13's "right and wrong adjoint" doctests: the scaling-law tests cannot see a probe transpose called with `c`
  and the sample swapped; those doctests are the guard (S13 #14; S14 #20).
- The uniform wrappers were rewritten in K5 (packed input only; masking by selection); the lines above are today's.
- This is a pure re-routing. If anything changes a number, stop: no released result is wrong today.

---

## 4. P17: the examples, the pages and the end of the old call form

**Built 2026-12-08**. The helper of `49de8fdf` described next was **removed the same day** on the maintainer's
decision (`70febd4b`: it added little over `local_model`, and a frontend function with no backend twin treated the
two users differently); each layer's `local_model` docstring now gives the recipe, the three examples use it again,
and the helper's tests stay as `tests/test_corewise_value_and_gradient.py`. `49de8fdf`:
`fitting.point_value_and_gradient(geometry, oracle, batch, x, regularizer=None)`, the objective and its partial derivatives with respect to the cores as a pair of core tuples:
the `objective` and `gradient` of the backend `local_model` at `x`. It is **frontend only** (the plan below asked for
a backend twin; a raw-data user reads the two off `local_model`, and a twin would have made the backend optimizers
module test a geometry's class to refuse a manifold geometry). On shared factors the gradient is each group's mean,
replicated (checked against the mathematics: the slope along a tied direction). On a drawn batch the regularizer is
not scaled, as built; the maintainer left that rule as a design question (`09_DECISIONS.md`, A6). The three examples
`fit_hilbert_from_entries_lbfgs`, `..._probes_optax`, `..._probes_adam` use it. `d3199249`: every caller of the four
optimizers uses `(geometry, oracle, batch, x0, ...)`; the translation and `fitting._canonical_weight` are deleted; a
string where the oracle goes raises a `TypeError` showing the new form; the 16 tests of the translation are deleted
and one test of the refusal added; the converted examples print the same numbers.

**Left from the checklist below** (none is a call of the optimizers; no user sees them): item 5 (the test-only
2026.5.0 vocabulary: `old_vocabulary`, `old_model`, `old_factory`, `_fmodel`, `_model`, `_pair`, `pp=`), item 6
(`sum_over_probes` in the test helper `tests/_derivative_data.py`, 63 occurrences), the `chunk_size` keyword of the
test helper `_uniform_pd_problem_jax` (item 7), item 8, item 9; comments naming the deleted translation tests at
`tests/_fits.py:205`, `tests/test_fitting.py:426, 513`. For P19: the prose of `docs/fitting_and_optimization.md`
still describes the old call ("Kind is a string", the `sample`/`data`/`weight` bullets, `probe_model` in its section
2.2), as do `docs/weighting.md:15` and the glossary's entries on the residual weight and the verbose display; the
page section on external optimizers (the recipe on `local_model`: `model.objective_value`,
`model.gradient.to_vector()`); the line for scoring in derivative form,
`probe_taylor_to_derivatives((J,), X.probe(affine_jet(ww, pp), order=(J,)))` (no helper, the maintainer 2026-12-08). What follows is the plan as it stood.

### Purpose

Since P16 the frontend optimizers take `(geometry, oracle, batch, x0, ...)`. To keep the examples, pages and tests
green in the meantime, P16 added the translation, which still accepts the 2026.5.0 form. P17 moves every remaining
caller to the new form and deletes the translation, so that the release has one call form. It also adds the helper
for external optimizers (scipy, optax), approved at the second pause (O-50, N47; Nick agreed; firmness not recorded):
a corewise fit through a hand-flattened raw query is silently wrong on shared factors, with a regularizer, and on a
drawn minibatch, so the library offers the value and gradient through the geometry instead.

### Specification

1. **Convert every old-form call** of `gradient_descent`, `mc_sgd`, `adam`, `newton_cg` in examples, page doctests,
   tests and the README. In today's names: the oracle is `fitting.LeastSquaresOracle()` (no fields); the batch is
   `fitting.LeastSquaresBatch(kind, order, sample, y, *, block_weight=, full_weight=)`; a uniform `x0` takes the
   batch packed (`batch.pack()`, or `batch.pack(N=x0.N)` when `x0` is padded wider; a ragged batch is refused there,
   `fitting.prepare_batch`); the weight becomes `block_weight` and/or `full_weight`; `val_sample`, `val_data`
   become `val_batch`; derivative data use `affine_jet` and `prepare_probe_derivative_data` /
   `prepare_apply_derivative_data`; examples that took `probe_/apply_taylor_to_derivatives` of dense jets take the
   Taylor jets directly (PLAN:2171-2218; S06 A1).
2. **Delete the translation** and `fitting._canonical_weight`. After P17 the old form raises. The wording of that
   refusal is not specified anywhere; a short message naming the new form would help a 2026.5.0 user (my suggestion,
   not decided).
3. **The external-optimizer helper.** Backend `point_value_and_gradient(geom, oracle, batch, x_cores,
   regularizer=None) -> (f, g)` in `t3toolbox/backend/optimizers.py`, beside `point_objective` (line 578); frontend
   `fitting.point_value_and_gradient(geometry, oracle, batch, x, regularizer=None)`, taking the frontend batch
   (ragged, or packed for a uniform `x`) and handing its `.data` to the backend (PPLAN §4.3).
   - `f` includes the regularizer's term. `g` is the gradient in the geometry's coordinates, as the pair of core
     tuples (the form of a corewise direction, O-49): `t3_to_vector` of it is scipy's flat gradient (`jac=True`),
     and the pair goes to optax as it is.
   - On a shared geometry `g` is the **mean over each group, replicated** (the orthogonal projection onto the tied
     subspace), so an external line search sees the true slope; the sum replicated would overstate it by the group
     size.
   - On a drawn batch the oracle scales the misfit's `f` and `g` by `minibatch_scale`; **the regularizer is not
     scaled**, as in P16's minibatch steps. (That rule was the orchestrator's ruling at P16 under O-21, resolving a
     conflict between the plan's P16 and P17 texts, with the maintainer told, LOG:1133-1136; whether he explicitly
     approved it is not recorded.)
4. **Tests in the suite**, each against the library's own objective (S06 A4).
5. **Gate**: the full gate and the slow tier; then a search of `t3toolbox/`, `tests/`, `docs/`, `examples/` and
   `README.md` for the old form finds nothing (a kind string in a frontend optimizer's second position, `val_sample=`,
   `val_data=`, `chunk_size=`). This is P17's part of the old P20's search for deleted names (S16 #6).

### Checklist

*The translation (`t3toolbox/optimizers.py`)*

1. Delete the section "The old call form (2026.5.0), translated (P16; removed in P17)" (line 153):
   `_old_gradient_descent`, `_old_mc_sgd`, `_old_newton_cg` (159-170), `_shared_by_the_stack` (183), `_old_given`
   (198), `_old_sample_ragged` (208), `_old_fit` (241), `_old_draw` (315), `_translate` (327), `_translates` (370)
   and its four uses (385, 430, 455, 547), and the module docstring's paragraph (38-39). With it go its three
   `packing.unpack_vectors` calls (230, 282, 308), its `chunk_size` keywords, and its crash on an entries index given
   as a `PackedVectors` (`tuple(index)` in `_old_fit`). `_old_point_data` (516) is not part of it: it serves
   `padded_from` [checked] (S06 A2; S12 #11; S14 #11; S17 #2, #3; S19 #2, #11; S20 #4, #5; S21 #12).
2. Delete `fitting._canonical_weight` (`t3toolbox/fitting.py:739`), used only by the translation [checked]
   (S12 #11; S06 A2).

*Tests*

3. `TestTheTranslation` and `test_chunk_size_is_accepted_and_dropped` (`tests/test_optimizers_frontend.py`, the
   latter at 1522) go. Decide what happens to their pins (19 numbers taken before P16; K4 pinned 2026.5.0's numbers
   for the old forms). None of the pins used packed data, which is how a regression (packed probe data on a uniform
   start, refused from P16 to K1 part 3) went unseen [checked] (S01 #2; S12 #14; KAD 73, 118, 121).
4. Convert the tests that call the optimizers in the old form. By grep: `tests/test_optimizers_frontend.py`
   (`TestFrontendOptimizers`, `TestFrontendUniformOptimizers`), `test_dispatch.py`, `test_jax_absent.py` (its
   script), `test_aligned_padded_frame_frontend.py`, `test_packed_frontend.py`, `test_ragged_sequences.py` [checked];
   named by the notes, not found by that grep: `tests/test_sharing.py`, `tests/oracle_sweeps/sweep_optimizers.py`
   [not checked] (S12 #12; S02 #5).
5. Convert or rename the test-only 2026.5.0 vocabulary, which the search for the old form will not find:
   `tests/_fits.py` `old_vocabulary` (194), `old_model` (245), `_one_over_the_stack` (284), `old_factory` (294);
   `tests/test_dispatch.py` `_fmodel` (55); `tests/test_fitting.py` `_model` (75), `_pair` (82); their users include
   `tests/oracle_sweeps/sweep_exact.py` and `sweep_models.py`. The test-local `pp=` field (`tests/test_fitting.py`,
   about 440) goes with them [checked] (S12 #13; S02 #9; S17 #4).
6. `sum_over_probes` → `sum_over_samples` in the test helper `tests/_derivative_data.py`, its callers and labels: 63
   occurrences in 7 files (`_derivative_data.py` 6, `oracle_sweeps/o1_ragged.py` 6, `o1_uniform.py` 6,
   `test_dispatch.py` 6, `test_manifold.py` 3, `test_tucker_tensor_train.py` 3, `test_uniform_probing.py` 33). The
   oracle sweeps' README asks for byte-closeness to the archive, so the `o1_*` labels need a decision. The helper also
   accepts and ignores `chunk_size` [checked] (S17 #1; S02 #7; S12 #17; S01 #1).
7. `chunk_size` in `tests/test_dispatch.py`: `_uniform_pd_problem_jax(..., chunk_size=100)` (2121, unread), its
   callers (2148, 2227), a docstring (2221), two old-form calls (2245, 2341) [checked] (S17 #2; S02 #8).
8. `tests/oracle_sweeps/oracle.py:146`: "the old forms above stay for the sweeps until the old kinds go" — the old
   kinds are gone; reword or drop (P17 or P19) [checked] (S17 #5; S22 #3).
9. The plan's per-slice rule: in every test file the slice rewrites, sort exact-equality assertions into structural
   (kept exact) and numerical (moved to a tolerance) (PLAN:1270, rule 0.8; S04 #18) [not checked].

*Examples*

10. Convert, with the packing line on the uniform ones and the two weights on the weighted ones [checked]
    (S06 A1; S16 #3; S19 #12; S20 #6; S21 #11; S12 #15):
    - `examples/fit_hilbert_regularized.py:108`;
    - `examples/fit_per_mode_weight_probes.py:90-91` (`weight=omega`), and its comments naming removed factories;
    - `examples/fit_hilbert_uniform_newton_cg.py` (docstring 15-16; calls 32, 151-152);
    - `examples/fit_hilbert_uniform_probe_derivatives_newton_cg.py` (docstring 38; call 166-168, `order=`, `weight=`);
    - `examples/fit_probe_display.py:73, 89` (`val_sample`/`val_data`);
    - `examples/fit_shared_factors_jetted_probes.py:129`;
    - `examples/fit_hilbert_from_apply_derivatives_topt.py:164` (`mc_sgd` with a custom draw);
    - the comment at `examples/fit_hilbert_from_apply_derivatives.py:167` naming `fitting.apply_derivatives_model`.
    - Survey 20 (#6) also names `fit_varied_rank_tensor_newton_cg.py`; it builds its own batch and Newton loop and
      calls no library optimizer (checked): nothing owed there.
11. `examples/fit_hilbert_from_entries_lbfgs.py` (143-148) and `examples/fit_hilbert_from_probes_optax.py` (127-128)
    move to `point_value_and_gradient`; today they build `fitting.local_model(t3m.COREWISE, ...)` at every step.
    `examples/fit_hilbert_from_probes_adam.py` (165-166) does the same and is not named by the plan; decide
    [checked] (S06 A3; S11 #1).

*Pages and README*

12. Page doctests in the old form: `docs/fitting_and_optimization.md` (68-93, 207, 473, 573-576, 676-696, 989,
    1000, 1195-1198), `docs/sharing.md` (123, 236), `docs/getting_started.rst` (108, 142), and the code of
    `docs/rank_continuation.md` (140, 209, 229). P17 moves the calls; the prose around them is P19's [checked]
    (S06 A1; S12 #12; S27 §4).
13. `README.md:87`, `t3t.newton_cg(t3t.MANIFOLD, 'apply', ww, b, x0, max_newton=30)`. No CI step runs the README:
    rewrite by hand and run the new snippet once. Its lines 72-74 and 84 are already current [checked] (S09 #2;
    S02 #3).

*The external-optimizer helper*

14. Backend `point_value_and_gradient` beside `point_objective` [checked: absent] (S11 #1; S12 #16; S03 #42).
15. Frontend `fitting.point_value_and_gradient` (S06 A3; S16 #4).
16. Tests: plain `COREWISE`, full batch — value and flat gradient equal the corewise transpose's; a
    polynomial-exact difference-quotient gradient check; scipy L-BFGS-B decreases `f` on a small entries fit (skipped
    without scipy); one optax step (skipped without optax). Shared factors — the flat gradient equals the tied one; a
    step keeps the tie (`has_shared_tucker_factors`); a gradient check along a tied direction `(u, ..., u)`, which
    must fail for the sum replicated. Regularized — value equals `point_objective` with the regularizer; gradient
    check. A drawn batch — value and gradient equal `mc_sgd`'s step objective on that batch (S06 A4; S11 #1).
17. Add the helper's row to `tests/test_dispatch.py` (the house rule in `CLAUDE.md`, "Verification & testing": jax
    dispatch of every new op is covered there).

*Closing*

18. The final search for the old form and for the deleted-name families of the documentation census (S27 §4: old
    derivative methods and kind strings; the six model factories; `Problem`, `least_squares_problem`,
    `LeastSquaresSetup`; chunking; the old call form) in code, tests and examples (S06 A5; S16 #6).
19. The gate with the slow tier. Note that the slow command in `CLAUDE.md` misses `tests/test_sampling_uniform.py`
    (the gate script includes it) and that `tests/backend/test_optimizers.py:1758` (`test_the_remainder_is_small`) is
    switched on by `T3TOOLBOX_SLOW_TESTS` but lies outside both commands; say whether it ran [checked for
    `CLAUDE.md`] (S09 #1, #5; S20 #1). P19 corrects the command (item 93).

### Caveats

- The translation handled ragged old forms only, and accepted more than 2026.5.0 did (a tuple or nested-list
  entries index; packed probe data on a uniform start). Nothing of that needs preserving (S12 #29; S27 oddity 10).
- The stacked-`y` narrowing that P16 noted for the CHANGELOG ("a stacked local model shares one `y`") was lifted in
  M2: `y` now carries the frame stack `C` (backend `LeastSquaresBatch` docstring, checked). No upgrade line is owed
  for it (S02 #9; S12 #2; S13 #13).
- Carried-objective invariant (D9): the objective an optimizer carries is the point-route value of exactly the
  current `x`; a step that changes `x` between iterations must recompute it. Tests must not mix routes: a hand-built
  floor reads `lm.misfit`, not the history's misfit. `held` is valid for one frame and one batch only (S12 #25-27).
- High-order tests need many modes: probe derivatives vanish above order `d − 1` (S04 #23). Every function the
  refactor touches is to support arbitrary boundary tails (S03 #32).
- Test with distinct and with equal sizes: the checkers cannot see weight axes given in another order when their
  sizes coincide. The input and scaling laws hold for metric-free maps only (not `MANIFOLD.project`, `retract`,
  `inner`, `frame(x)`, `t3svd`) (S13 #15, #16).
- The how-do-I pages avoid sampling and fitting on purpose; P17 has nothing to change there. The pages that wait for
  the new API are written after Part 1 (`08_ROADMAP.md`) (S24 5.5).

---

## 5. P18: the dry port of T3Polynomial

### Purpose

T3Polynomial is the library's main consumer, and Part 2 will benchmark the branch against 2026.5.0 on its fits.
After P17 its calls stop working: it calls `newton_cg(geometry, 'probe_derivatives', (ww, pp), data, X0,
order=, weight=, ...)` and `X.probe_derivatives(...)`, both gone. P18 shows its main fit runs through the new
interface **without changing T3Polynomial or the library**, by replacing two functions at run time inside a script's
own process. The plan counts a port of the consumer as part of "done" (`TD`, "The two parts", small item 5; the plan
was approved by Nick on 2026-11-16 and confirmed as a whole on 2026-11-19). Part 1 runs no benchmark itself.

### Specification

In today's names (PLAN:2537-2605; S06 B; S07 #9; PPLAN §2.2, §9):

- **Replacement 1**, `t3polynomial/fitting.py::_newton_fit` (calls at lines 225 and 236 at T3Polynomial `dbda0de6`):
  a function of the same signature that converts data, validation data and weight to Taylor form; builds
  `LeastSquaresBatch('probe', (J,), affine_jet(ww, pp), y, ...)` and a validation batch (jet shape `(J,)` for every
  `J`, `0` included); calls `newton_cg(geometry, LeastSquaresOracle(), batch, X0, val_batch=..., **kwargs)` with
  `chunk_size` dropped (its `newton_kwargs` hold `{'chunk_size': None}`, lines 529-530); keeps T3Polynomial's own
  handling (uniform and jax conversion of `X0` and `padded_from`, the warm-start warning).
- **Replacement 2**, the scoring `X.probe_derivatives(ww, pp, jet_order)` (lines 384-385, 597-598), given back to
  `TuckerTensorTrain` as `probe_taylor_to_derivatives((J,), X.probe(affine_jet(ww, pp), order=(J,)))`, so the
  consumer's misfits keep their derivative form. `polynomial_predict`'s `T.probe(ww)[-1]` is unchanged.
- **Checks**: every `stats` key it reads is present with today's meaning (`newton_steps`, `newton_accepted`,
  `stop_reason`, `history`, `diagnostics`; adaptive: `start_frame`, `start_movements`, `cone_movements`; `timing` is
  not read and its keys changed); every option it passes is accepted (`padded_from`, `g0_reference`, `hessian`,
  `cg_forcing_power`; `val_sample`/`val_data` become `val_batch`); on its toy problem (`t3polynomial/toy.py`), two
  levels each of `fit_rank_continuation` and `fit_rank_continuation_adaptive` on the backends `'ragged'`,
  `'uniform'`, `'uniform_jax'` reach the known answer to the release's validation error; the display table appears;
  output recorded beside the script.

### Checklist

1. The script. The plan put it at `dev/graded_messages/scripts/dry_port_t3polynomial.py`, a folder now archived;
   choose a home under `dev/` (open) (S06 B).
2. Replacement 1, as specified. The weight arrives as `(J+1,)` or `(degree+1, J+1)` and may be `None`; a per-slot
   `(J+1,)` weight is broadcast to `(d, J+1)` first, since weight shapes are exact (S06 B; S07 #9).
3. Replacement 2, as specified (S06 B; S07 #9).
4. Its weights in the two-weight form: per-order weights as a block weight; its per-component weight as a full weight
   with sample axes of 1; its weight per sample and slot (its open issue 29, today reached by scaling the directions)
   as a full weight, **measuring the memory cost**. The measurement decides whether a structured factor (a
   `sample_weight`, in the backlog after Part 2) is earned (S16 #7; PPLAN §9).
5. Settle what the packing critic never checked, since nobody read T3Polynomial's code: whether its assembly or
   `κ_auto` calls a probe helper on packed data (now refused); which tier it builds its batches in; the size
   coincidence `d = J + 1` it would meet (critic experiment E3b) [unknown] (S16 #8).
6. A table of what every consumer call becomes after P17 (PLAN:2591-2597), including the scripts `d05`, `d06`,
   `d09`, `d11`, `e01`, `g05`, `n01`, `o01`, `s00b`, `s05`, `x02`, `x06`, `x07` and the `least_squares_problem` users
   (`d07`, `d08`, `d11`, `g06*`, `h01`, `g01`). The scripts are not part of the dry port (S06 B; S07 #9).
7. The deleted names and changed signatures of the K arc were never checked against T3Polynomial; P18 is that check
   (S18 #20).
8. Note for T3Polynomial (its work, after Part 1): if it converted to Taylor only at the `newton_cg` call, its ~20
   comparisons against stored derivative data would be wrong by `j!` per slot, so would the hand residual of
   `x06`/`x07`, and a derivative-data weight beside Taylor data would be 24× too low at slot 4 (576× in the
   objective); `κ_auto` grows by `(J!)^(1/J)` (2.21 at `J = 4`) if its data move to Taylor coordinates, and `κ` is not
   loss-neutral. Loud breaks: the bare `(J+1,)` weight vector, `tests/test_jets_identities.py` (uses
   `sd.dense_probe_derivatives`), scripts on private API (`topt._geometry_ops`, `bfit.probe_derivatives_kind`,
   `kind.transpose`), `docs/offset_orders.tex` and `jets.py:28-37` (S04 #39, #40).
9. Worth keeping as a library test case: its input edges (`n+1`) differ from its output edge (`m`), so its
   `'uniform_jax'` runs exercise `pack_batch`; and its requirement that a weight of exactly zero removes a block
   entirely (how it masks dead cells) should be verified [unknown] (S04 #42, #43).
10. Callers in the research repository of the 18 ragged faces on uniform objects (refused since K3) were never scanned
    [placement uncertain] (S19 #31).

### Caveats

- T3Polynomial is read-only; its code is not run before P18 (`IMPL/BRIEF.md`).
- The uniform backends use more memory than the release (chunking is gone until Part 2), which may matter on
  `'uniform_jax'` (S06 B; S07 #5).
- The plan reads T3Polynomial from `/home/claude/t3polynomial`, an agent workspace path; the clone here is
  `/home/nick/repos/T3Polynomial` (S06 doubt 8).

---

## 6. P19: the documentation slice

### Purpose

The branch changed released behaviour in many places, and `CHANGELOG.md` and `docs/release_notes.md` are untouched
(S27 §3). The pages were edited only as far as needed to keep their doctests green; none was rewritten for the new
interface (S27 §4). P19 writes the release's record (CHANGELOG, upgrade notes for 2026.5.0 users, the old-to-new name
map), documents the new sampling layer (a page on the sampling variables, a tour example, a mathematical note,
generated diagrams), and corrects every page, docstring and contributor note that the refactor made stale. `CLAUDE.md`
says of itself that it is brought in line "in its documentation slice (P19), not before".

**Added 2026-12-14.** The redesign of frames, tangents and geometries (built after this section was written) owes
P19 a second batch: its changelog items slice by slice, the wrong answers it fixed, an upgrade note for custom
geometries and oracles, and the pages it left stale. All of it is in `P19_owed_by_the_redesign.md`, beside this
file. That redesign also brought the "Architecture" and "Errors and checks" parts of `CLAUDE.md` in line with the
library, and moved the docstring guidelines to `docs/contributor/docstring_guidelines.md`.

The governing rule of the new material (`TD` row 9.7, kept in the plan): each kind of fact has one source, and every
other place is generated from it or tested against it.

### Specification

- **Two commits** (PLAN:2222-2230): (1) the new material; (2) rewrites, removals and moves.
- **New material**: the engine's docstring table of variables and a pointer to the page; `docs/sampling_variables.md`;
  `examples/tour_sampling_variables.py`; `docs/sampling_variables.tex` and its pdf; one doctest per function of the
  reference module `backend/sampling_definitions.py`; a script generating dependency diagrams with a test;
  `examples/fit_badly_scaled_data.py`; `docs/paper_to_code.md`. Details in 6.6.
- **Rewrites** of the pages that describe sampling, fitting, transposes, batching, contractions, contracts and
  naming; the contributor pages; `CLAUDE.md`. Page doctests were already moved by the slices that changed their
  functions; P19 is prose.
- **Records**: the glossary, the naming pages, the ledger of deferred and rejected ideas, `CHANGELOG.md`,
  `docs/release_notes.md`.
- **It ends** with its part of the old P20's search for deleted names (the pages' prose), and with a short note to
  the maintainer listing every remaining use of `t3_corewise_frame` and `ut3_corewise_frame` (section 7.1).
- **Since the plan was written**: every name must be today's; the M and K arcs added pages the plan does not list
  (`docs/contributor/contractions_internals.md`); the plan's
  data-space rule of `GM/DATA_METRIC_PLAN.md` §2 and its single weight are superseded — document the current rule
  (S06 C; S13 #6; S16 #30).
- Acceptance: the gate (pages run one by one; Sphinx `-W` with 0 warnings); the how-do-I guard and `-W` re-run after
  the edits, since those pages link into `docs/*.md` by section anchor; a search of `docs/`, `CLAUDE.md`, docstrings
  and comments for the deleted-name families of S27 §4 finds only history (`docs/release_notes.md`).

### Checklist

The census of references to removed names, as a guide to size (S27 §4, matches at `ae7db51d`):
`docs/fitting_and_optimization.md` 70, `docs/glossary.md` 17, `docs/naming_conventions.md` 16,
`docs/entries_apply_probe.md` 13, `docs/user_guide.rst` 5, one each in `getting_started.rst`, `sharing.md`,
`transposes.md`, `reading_signatures.md`, `uniform_equivalence_contract.md`; 53 across 15 contributor pages; 21 in
`docs/release_notes.md` (history; may stay). The counts miss what no name reveals: pages showing the 2026.5.0 entries
index as one array, a uniform call given a ragged sample, or a single `weight=`.

#### 6.1 CHANGELOG: Added

1. The engine and its reference: `sampling_variables`, `HeldVariables`, `computed_names`, `frame_form`,
   `frame_shape`, `frame_stack_shape`, `frame_padded_width`; `backend/sampling_definitions.py` (37 functions named as
   the variables); `contractions.jet_contract`, `GroupLengths`; `common.RaggedOrPacked` [checked: CHANGELOG untouched]
   (S27 §3; S09 #15).
2. The data-space helpers: `jets` (`affine_jet`, `index_to_one_hot`, the per-kind data metrics, converters and
   dual-jet functions, `derivative_block_weight_to_taylor`, `prepare_probe/apply_derivative_data`);
   `data_preparation` (block norms, `equalizing_weight`, the rescalings, `check_coordinate_scales`, the unscalings);
   `packing` (13 names) (S27 §3).
3. The fitting layer and frontend: `LeastSquaresOracle`, `LeastSquaresBatch`, `Oracle`, `local_model`,
   `point_objective`, `uniform_fitting.pack_batch`; the consistency residuals; top-level `LeastSquaresBatch`,
   `LeastSquaresOracle`, `PackedVectors`, `affine_jet`, `index_to_one_hot`, `local_model`; methods
   `*_corewise_tangent`, `*_corewise_hessian`, `unscale_coordinates`, `consistency_residual`; `dense_apply`,
   `dense_entries` (S27 §3).
4. The last day's options: `mask=` on seven corewise functions; `zero_padding=` on the uniform geometries'
   `randn`/`randn_like` (S23 D; S02 #34).
5. From P17: `point_value_and_gradient`. Also the display's `error_table` option (S07 #13; S03 #42).

#### 6.2 CHANGELOG: Changed (released behaviour; each needs an upgrade line, 6.5)

6. The merged sampling signature ("object, sample, what is applied; `order=()`; `sum_over_samples=True`") and the
   transposes' new argument order. **The silent trap:** `TuckerTensorTrain.probe_corewise_transpose`, its uniform
   twin and `probe_ambient_transpose` now take `(ww, c, ...)` where 2026.5.0 took `(ztildes, ww, ...)`; an old
   positional call at `d ≥ 3` runs and returns `grad ⟨ww, z(x; ztildes)⟩`, and the ambient one even keeps its
   shapes. Name exactly these methods and the symptom (S12 #1; S02 #25).
7. The transposes sum over samples by default (`sum_over_samples=True`; the corewise default was
   `sum_over_probes=False`) (S12 #1; S05 #17).
8. `residual=` → `c=` in the 42 transposes and Hessians; positional calls unaffected; the old keyword raises
   `TypeError`; no shim (S14 #4; S02 #16; S13 #13).
9. `order` is a tuple; an integer raises (S03 #40; S07 #13).
10. The optimizer call form `(geometry, oracle, batch, x0, ...)`; `val_batch`; `flat_draw(problem, batch)` →
    `flat_draw(batch, batch_size)` (S18 #15; S01 #6; S06 C).
11. The weight: `weight=` → `block_weight` and `full_weight`, `M = γ · block_weight² · full_weight²`; a probe weight
    must have exactly `d` rows (extra rows were truncated); the default is ones, "subject to change" (Nick's
    "asterisk", `TD` 2.5) (S12 #5; S03 #40).
12. Statistics: `stats['diagnostics']`' `train_err`/`val_err` have the weight's shape (verbose records `(d,)`, was
    `(d, 1)`); history values are point-route values; `stats['timing']` keys (`oracle` replaces `sweep` and
    `residual`) (S12 #3, #5; S06 C).
13. Minibatching: only the per-step minibatch objective is scaled by `n/b`; the full-batch losses that `mc_sgd` and
    `adam` record are unchanged; the regularizer is no longer scaled (2026.5.0 scaled `λ` by `batch/n`) (S12 #4;
    S06 C, doubt 4).
14. `format_newton_iter`: its fourth argument (`obj_unweighted`) is gone; positional callers remove it; an old call
    passes silently, so promise no error (S14 #1; S01 #6).
15. A new weight no longer recompiles; a given `start_frame` is checked for consistency and, on a shared geometry,
    for tied factors (S12 #5).
16. `T3Frame.is_consistent` / `UT3Frame.is_consistent`: threshold `rtol · max(1, ‖T‖)`, computed core-wise with no
    dense tensor (released: dense, `rtol · ‖T‖`); new `consistency_residual` (S02 #24; S10 #2; S24 5.1 #60).
17. The entries index (K3): on the ragged layer numpy's multi-index, a tuple of `d` integer arrays. `x.entries` given
    one `(d,)+W` array is refused (`TypeError` naming `tuple(index)`), as are every ragged entries function, the
    frontend ambient transpose, the dense functions and `index_to_one_hot`; a bool member (`(True, 0, 1)`, which ran
    in 2026.5.0 read as 1) is refused on the ragged layer; a probe `y` or full weight as one mode-leading array on a
    ragged frame is refused; a ragged function given a uniform point is refused, naming the twin (S19 #13; S02 #29;
    S22 #7; S01 #8).
18. The uniform frontend (K4): per-mode arguments are `PackedVectors` only (a sequence or bare array ran in
    2026.5.0); probe-type results are `PackedVectors` (`.unpack()` gives the 2026.5.0 ragged result, `.array` the
    packed one); `ux.entries` with a tuple, list, nested list or `(True, 0, 1)` is refused, one array runs with the
    same numbers (S19 #14; S02 #30).
19. The uniform backend (K5): ragged input is refused, naming the packer and `N` (`ut3_probe`, `ut3_apply`,
    `ut3_entries` with a tuple index, the transposes, `utv_probe`, `utv_apply`, `utv_probe_transpose`, the probe
    Hessian); packed forms give the released numbers; a 2026.5.0 transpose call with `c` first now meets
    `frame_form`'s `ValueError`; the messages on `y` and the weights change on the ragged layer too (old and new words
    in `IMPL/k5/prose_edits.md` §0). Skip `UniformTuckerTensorTrain.unscale_coordinates`: it is new on the branch
    (S20 #2).
20. Custom geometries: the protocol's `frame` returns `(frame, centers)` (P15); its member `aligned_padded_frame`
    takes `timing=` and returns `(frame, centers, movements, seconds)`. A 2026.5.0 member (two elements) has been
    broken since P16; another arity is refused in the optimizers' words; a member without `timing` meets Python's
    `TypeError`. This withdraws a released promise (S21 #1; S22 #10; S02 #31).
21. K7's new refusals, stated by their rules, not by examples (the orchestrator's ruling, KAD 182): stores by
    container on both layouts (a list of padded slices on uniform; a ragged store as one array; a generator); a
    non-array member of a ragged probe or apply sample (engine, every ragged sampling function, the oracle); a number
    or 0-d member on the oracle's own sums. The rescalings' refusals need no line (the rescalings are new on the
    branch). Changed words: E7, E8, E9, C3, C4c, C8, G-1 (old and new in `IMPL/K7_partD_HANDOVER.md` §5) (S21 #6).
22. The last day's changes of behaviour: uniform `corewise_equal`, `allclose` on `UT3Variations`, `UT3Weights`,
    `UT3FrameWeights`, `UT3Tangent`, the tangent's `corewise_norm`/`corewise_inner` and the geometries' `inner` read
    the real slots only; `local_model(..., frame=F)` keeps `F`; `UNIFORM_COREWISE.project(v)` no longer returns `v`
    itself; `UT3Variations.randn`/`randn_like` and `UNIFORM_COREWISE.randn` take `zero_padding=`. (What these
    functions leave in their padding is not documented as a promise: the padding rules were withdrawn on
    2026-12-06.) Text drafted in `IMPL/corewise_mask/HANDOVER.md`,
    `IMPL/carried_frame/LOOK.md`, `IMPL/padding_gaps/LOOK.md`, `IMPL/padding_gaps/RANDN_KEYWORD.md`,
    `dev/archive/consolidation_2026-12-05/zeroing_validation/AB_LOOK.md` (S23 D; S02 #33-35; S21 #10).
23. `adam`: "takes the same steps up to its `eps` (relative ~1e-10 on COREWISE); on a manifold geometry its iterates
    were never reproducible to rounding … and they differ from 2026.5.0 at ~1e-3 after a few steps"; adam on a
    manifold warns (`IMPL/ADAM_MANIFOLD_INVESTIGATION.md` §4 item 3; KAD 123, 125) (S23 D; S19 #14).
24. `common.xcat` always returns a tuple for sequences; word it as a fix (its 2026.5.0 annotation already said tuple)
    (S17 #11; S22 #8; S01 #7).
25. Performance: Part 1 is slower than 2026.5.0 on small problems (`fit_hilbert_from_apply_derivatives.py` 5.8 s →
    about 11 s; stochastic examples differ in the last digits) and uses more memory on large jetted uniform fits
    (chunking returns in Part 2). Whether to tell users is not recorded; decide (S02 #38; S07 #5; S04 #2).

#### 6.3 CHANGELOG: Removed

26. The 24 `*_derivatives*` methods (`{probe,apply,entries}_derivatives`, `*_corewise_derivatives_transpose` on both
    tensor classes; `*_derivatives`, `*_derivatives_transpose` on `T3Tangent` and `UT3Tangent`); entries with jets is
    removed (RD 120's reason; migrate to apply at one-hot vectors) (S27 §3; S06 C; S05 #17).
27. The six model factories (`probe_model`, `apply_model`, `entries_model`, `*_derivatives_model`),
    `least_squares_problem`, `LeastSquaresSetup`, `Problem`, `uniform_least_squares_problem`, the backend kinds
    (`SamplingKind` and 19 more) and the six uniform kinds; chunking (`chunk_size`, `estimate_chunk_size`,
    `max_chunk_size_within`, `docs/chunking.md`) (S12 #5; S27 §3).
28. The old kernels: `backend/sampling_derivatives.py` (57 names), `probing`'s `compute_*`/`assemble_*` (27), the
    `*_from_sweep` and `*_precompute_*_frame_sweep` functions of `apply`, `entries`, `ut3_sampling`, `utv_sampling`
    (S27 §3).
29. `ut3_operations.pack_vectors`/`unpack_vectors` (now in `packing`, parameters renamed `unpacked_vectors` →
    `vectors`, `packed_vectors` → `packed`, `unpacking_shape` → `mode_sizes`, stricter refusals);
    `ut3_operations.is_packed`, `pack_if_ragged` (no successor: the backend never converts);
    `uniform_fitting.pack_sample`/`pack_data` (→ `pack_batch`, or `packing.pack_vectors`/`pack_index`) (S20 #2;
    S17 #11; S02 #28).
30. `ztildes`, `sum_over_probes` and `pp` leave every signature (S05 #17).
31. The old optimizer call form (after P17) (S01 #6).

#### 6.4 CHANGELOG: Fixed

32. The same-frame guard of `fitting.LocalModel` on a uniform point, both halves, shipped since 2026.2.0: in safe mode
    it refused a trial tangent whose frame differs from the model's only in its padding; under `unsafe()` and `jit` it
    accepted a tangent at a frame of other rank masks. A frame padded to other widths keeps "different core shapes"
    (S21 #5; S02 #32; S01 #7).
33. `T3Frame`/`T3Variations`/`UT3Variations.allclose` behave as the 2026.2.0 notes said (symmetric, `rtol` by array
    type; the definitions added then were shadowed by older duplicates); `T3Variations.allclose` raises on different
    stack shapes (`IMPL/allclose_fix/NOTES.md`) (S23 D; S27 oddity 9).
34. A released silent wrong answer (K5, row B23): a ragged mode wider than its `N_i` but within `N` was packed and its
    extra entries dropped; now refused (S20 #2; S01 #7).
35. `UT3Variations.sum_stack` over a stack of varying ranks read the padding (S02 #35).
36. `UniformTuckerTensorTrain.from_t3` with widths below the ranks (from the `from_t3` slice) (S02 #36).

#### 6.5 Upgrade notes (`docs/release_notes.md`, "Upgrading from 2026.5.0")

37. A line for every Changed and Removed entry above that breaks a 2026.5.0 call, written by its rule (S21 #6).
38. Upgrading a jet call: `probe_derivatives(ww, pp, 3)` → `probe(affine_jet(ww, pp), order=(3,))`, in Taylor
    coefficients (`probe_taylor_to_derivatives` gives the derivative form); `entries_derivatives(index, pp, n)` and its
    tangent forms → apply at `affine_jet(index_to_one_hot(index, shape), pp)` (S06 C; S07 #13).
39. The old-to-new name map from 2026.5.0's kernel names to the engine's variables: the "library" column of
    `GM/SAMPLE_VARIABLES.md` §10, which now describes 2026.5.0 (S08 #8; S06 C).
40. The optimizer call form, old and new, ragged and uniform (with `batch.pack`).
41. Two notes on bool indices: a ragged member list mixing bools and integers (`[True, 0]`) is still read as integers,
    as in 2026.5.0 (closed by no slice, KAD 112); in a uniform index numpy promotes a bool among integers before any
    check (KAD 106) (S01 #8; S19 #28; S22 #11).
42. Never document as removed what was never released: K1's four deleted names, the batch and the oracle;
    `jets.check_sample`/`check_data`; the frontend `jet_to_dual_jet`/`dual_jet_to_jet`. For branch users only, K6's
    successors: `derivatives_to_taylor(kind, ...)` → `probe_`/`apply_derivatives_to_taylor`, likewise
    `taylor_to_derivatives`; `data_block_norms` → `probe_`/`apply_`/`entries_data_block_norms`; `rescale_direction` →
    `probe_`/`apply_rescale_direction`; `rescale_coordinates` → `probe_`/`apply_rescale_coordinates`; no entries
    converters (S18 #15; S13 #13; S21 #4; S02 #20).

#### 6.6 Pages to rewrite, and new pages

43. **New `docs/sampling_variables.md`** (N22), grown out of `GM/SAMPLE_VARIABLES.md`: the naming scheme in half a
    page; a section per grade (plain, tilde, dot, tilde-dot); an entry per variable (diagram, definition, recurrence,
    shape, a doctest against `sampling_definitions`); the identities, each with a doctest; dependency structure; sizes
    for choosing what to hold; how to use it (holding, a custom oracle, modified variables). CI runs its doctests
    (S06 C; S05 #16). Fold in:
    - the corrections `SAMPLE_VARIABLES.md` owes: `J` → `P`, `J_in_i` → `F_in_i`; the seed is
      `turn(block_weight² · full_weight² · r)`; `ztildes` is `c` and the transposes apply no metric; its §10 column
      and §5.3's kernel names describe 2026.5.0; the public `w_tilde` has no `K`; the entries index is `d` arrays;
      §11's open corewise spellings are settled; its "Checked by" script no longer runs (S08 #1);
    - two of the four multiplier pairings (`mu_tilde` with `nu_L_dot`, `xi_tilde` with `eta_D_dot`) hold for probe
      only; tests and the page must not assume them for apply and entries (S09 #19; S08 #13);
    - "the names of a kind": the zero tilde names are unknown names for apply and entries (with the reason), and
      entries' `w` is not a held slot (S11 #4);
    - the docs must say that the letter under a tilde moved (RD 8, the maintainer's condition) (S05 #16);
    - the function-type table (`J: X → Y*`, ...) of `GM/DATA_METRIC_PLAN.md` §9.1, the typing, the data metric and
      the data-space rule as they now stand (`IMPL/M_ARC_DECISIONS.md` entry 25) (S14 #8; S13 #6; S02 #15);
    - the reference module's limits: ragged only (a uniform `.data` would be read as four stores, with no error),
      complex unsupported, at most 16 sites, no `K`/`C` stacks, not tested under `jit`, checks nothing numerical,
      `i` before `order` positionally (S09 #25);
    - the dots `Kp` reads under curvature damping are along a slightly different direction: "not examined" — say so
      (S03 #28; S08 #2);
    - the corewise call's names (`nu_dot`, `eta_dot`, `nu_tilde_dot`, `eta_tilde_dot`) were confirmed, but whether the
      reference gets functions of those names or a documented table was left open; its `__all__` is still the 37
      names (S09 #20).
44. The engine's docstring table of variables, generated or tested against the declared graph (P5's exact test
    exists), with a pointer to the page (S06 C).
45. `examples/tour_sampling_variables.py` (N23): a small problem, a few variables computed and checked, identities,
    a held variable reused; CI runs it [checked: absent] (S06 C).
46. `docs/sampling_variables.tex` + pdf (N24): why the recurrences equal the subnetworks; jets; adjoint variables;
    arrows; notation = the code's names. Before drawing arrows: the base point's arrows and the index convention are
    open (09); state the arrow convention once (TensorKit and TeNPy read arrows oppositely; store names give position
    while arrows point the other way); `GM/SAMPLE_VARIABLES.md` §7 states two rules that disagree (the older
    letter-variance rule and the decided arrow rule: every frame arrow points away from its store, towards the hole);
    the arrow convention is in no file under `t3toolbox/` or `docs/` (the matcher arc's V7 also plans to write it)
    [placement uncertain for the arrow text] (S08 #3-5; S25 #8, #9).
47. The reference module's docs: one doctest per function (S06 C).
48. Dependency diagrams: a script `docs/sampling_diagrams.py` (N29) generates from the declared graph one layered
    picture per grade and per output, committed as SVGs beside the page, run by hand; a test checks every name has a
    diagram and the files match a fresh run (O-23); every diagram shows its arrows (row 9.5). Whether to reuse the
    old generator `GM/scripts/variable_diagrams_gen.py` (28 diagrams, one caption wrong) is undecided [checked:
    absent] (S06 C; S08 #9).
49. `examples/fit_badly_scaled_data.py` (required by Nick, RD 39): bad as given, good after the preparation
    functions; computes the two estimates (a length for directions, a coordinate scale) inline (O-14: not shipped as
    functions); frontend only, from `t3toolbox.fitting`; from `GM/scripts/review/bad_scaling_example.py`; CI runs it.
    It should show that the equalizing weight alone does not rescue the fit and the coordinate rescaling decides it;
    "adjust the length scales first, before equalizing"; for probe, coordinate rescaling also changes the loss
    [checked: absent] (S05 #14; S03 #37; S07 #15; S13 #10).
50. `docs/paper_to_code.md` (O-15, O-33): T4S letters against the code's, updated for the new variables with the
    differences explained; takes the notation paragraph out of `CLAUDE.md` (a one-line pointer stays) and the
    probing map of `docs/entries_apply_probe.md` §8 (which then links to it); letters checked against arXiv
    [checked: absent] (S06 C; S03 #34; S04 #25; S07 #11).
51. A doctest of the derivative-data conversions showing what happens to the data in each of the three cases (for
    probe the weight has a mode axis); draft `GM/scripts/review/adapter_doctest_draft.py` [unknown where planned]
    (S05 #15; S03 #38).
52. A frontend-only teaching example that imports only `t3toolbox.fitting` (the examples of the three cases, the
    weight trap, the probe kind and the bad scaling sit in backend modules) (S09 #29; S02 #12).
53. The reference tier (`dev/validator/DECISIONS.md` ruling 16, Nick): `backend/sampling_definitions.py` stays
    public and moves to a tier of its own, "reference", with stated rules; to settle whether `dense_probe`,
    `dense_apply`, `dense_entries` move with it. The advice: create it before the sampling-variables page is written
    [placement uncertain] (S25 #3).
54. **`docs/fitting_and_optimization.md`**: oracle, batch, the new signatures; jet shape and input jets, `affine_jet`
    for the line, `index_to_one_hot` for derivatives at grid points; derivative data prepared outside; total-degree
    data in the box with weight zero; `error_table` (with `False` the table prints its header only); columns for
    several jet variables (S06 C; S07 #13). Its stale passages [checked]:
    - §4.6 prose (about 381-415 when listed): one `ω` "owned by the kind", right-aligned broadcasting, "more rows than
      modes are ignored", "a bare vector means per-order"; rewrite for the two weights, with the derivative-data
      recipe and the caution that the two weights multiply (a relative full weight on Taylor data plus the returned
      `k!` table gives both) (S18 #13; S14 #3; S16 #14; S21 #3);
    - one sentence that `rescale_direction` is a weight change (it leaves `ω` fixed, so it changes the loss; the two
      routes differ in conditioning), and "rescale the direction first, then equalize" beside the recipe (S13 #8,
      #10);
    - about line 116, `‖S(x)_ij − y_ij‖/‖y_ij‖` → the weighted ratio `‖ω⊙r_b‖/‖ω⊙y_b‖` (the plain one for a weight
      constant within each block), reworded for the two weights (S14 #2; S01 #9);
    - about line 127, "Kind is a string … `(d,)+W` integer grid": the old form and old index; add the version note of
      `IMPL/k3/prose_edits.md` §9(a); its uniform narrative hands ragged batches to a uniform start through the old
      form (S19 #15; S22 #9; S02 #18);
    - `SamplingKind` and subclasses (about 253-263), the oracle's `n_measurements` lines, the paragraph above §4.6's
      doctest naming removed factories (S17 #6; S18 #13; S12 #8);
    - §4.12/§4.14 write `K_{Aᵀω²r}` (179, 390, 539 when listed) where docstrings say `K_{Aᵀ M r}` (S14 #9);
    - a new section on fitting with an external optimizer: P17's helper as a doctest, scipy and optax named and
      skipped where absent, and why a hand-flattened raw query is wrong on shared factors, with a regularizer, or on
      a drawn batch (S06 C; S11 #2);
    - say that a user oracle's batch must be a pytree under `use_jit`, and that the frontend takes the ragged batch
      or one already packed for a uniform `x` [unknown whether done] (S12 #30).
55. **`docs/entries_apply_probe.md`** [checked]: the §4 table (295-297) gives the transposes' old argument orders
    (`entries_transpose(c, index, frame, …)`; the code is `(frame, index, c)`) (S19 #16; S22 #15; S01 #9); the
    `compute_*` helper chain (now about 398-415) (S17 #6); prose naming removed methods (S12 #7); the Riemannian
    gradient written `MANIFOLD.project(op_transpose(r, …, sum_over_probes=True))` (311, 320), which assumes `M = I`
    and names a removed keyword (S13 #7); present the corewise trio at a point (forward derivative, transpose,
    two-hole) with its frontend methods, beside the tangent functions at a frame (S06 C; S11 #2); §8's probing map
    moves to `paper_to_code.md`.
56. **`docs/transposes.md`** [checked]: table and headings in the order of names table N16; summing by default; the
    argument called "residual" (20, 36) → `c`; `ztildes` (209-217); the corewise trio (S08 #12; S14 #5; S02 #16;
    S06 C).
57. **`docs/grouped_contractions.md`**: `jet_contract` (not mentioned today, checked); one table of letters — the
    stacks `C`, `W`, `K` against the jet group `P` (not `J`), which means truncated polynomial multiplication and is
    not an ordinary group (RD 113); output jet shape; corner coefficient; why a box, not total degree (S06 C; S09 #15;
    S05 #16; S08 #12).
58. **`docs/batching_and_stacking.md`** [checked]: the jet group beside the three stacks; the sample stack on outputs;
    §7 (line 372, "Ragged objects `vmap` fine with default axes"): `vmap` of the library's pytrees needs a jax newer
    than 0.4.30, and the library's own stacks are the recommended way to batch (KAD 128); `ztildes` at 482 (S19 #17;
    S26 O-13; S08 #12).
59. **`docs/numerical_contracts.md`** [checked]: backend checkers are checkers, not guarantees; what the frontend
    enforces and when; the row on `fitting.LocalModel` (185: "checked numerically, identity fast path") → the guard
    is now partly structural; the cached residuals now include `consistency_residual` (S21 #7; S02 #21; S10 #9;
    S06 C).
60. **`docs/uniform_equivalence_contract.md`**: the vector-I/O section's contract becomes
    `unpack(op_uniform(pack(v))) == op_ragged(v)`, "up to zero coefficients" (S16 #9; S15 #21); O-45's sentence: the
    slots along a jet axis are data, never don't-care (S03 #41; S07 #13); `sumsq_over_probes` at 115 [checked]
    (S17 #6). Survey 19 also names a section titled "packedness mirror" — not found by grep; check (S19 #18). (S23 B).

#### 6.7 Pages with stale passages

61. `docs/weighting.md:15-16`, made false by K1's weights (S18 #13).
62. `docs/frame_variations.md`: the centers (S06 C).
63. `docs/sharing.md`, `docs/rank_continuation.md`, `docs/aligned_padded_frame.md`: the prose around the optimizer
    calls P17 moved (S06 C).
64. `docs/user_guide.rst` (five matches: the factories, `Problem`), `docs/getting_started.rst`,
    `docs/design_notes.rst`: names (S06 C; S12 #8; S27 §4).
65. `docs/exact_hessian_two_hole.tex`: names. If its pdf is rebuilt, the 37 glossary rows deferred to "the note's
    next rebuild" could go with it [placement uncertain for the rows] (S06 C; S26 O-4).
66. `docs/symmetric_probe_derivatives.tex` → archive under `dev/archive/` (O-15); `dev/paper_scope.md` names it and is
    not changed [checked: still in `docs/`] (S06 C; S03 #34).
67. `docs/uniform_masks_vs_ranks.md`: sentences on product masking or "finite garbage" (S20 #3).
68. A terminology hazard: T3Polynomial's `implicit_probing` README calls its outputs "a Taylor coefficient" though
    they carry no `1/k!`; the library's docs could warn where users are told their data are Taylor coefficients
    [placement uncertain] (S04 #41).

#### 6.8 The API reference

69. `docs/api_reference.rst`'s hand-written module list (95-140) lacks `jets`, `data_preparation`,
    `sampling_definitions`, `sampling_variables`, `packing`, and the names `LeastSquaresOracle`, `LeastSquaresBatch`,
    `PackedVectors`, `RaggedOrPacked`, `jet_contract`, `GroupLengths`, `affine_jet`, `index_to_one_hot`,
    `local_model` [checked: none listed]. This item was lost once from a carry-over file (S02 #11; S09 #21; S17 #8;
    S22 #6; S10 #10; S27 §4).
70. Names re-exported into `t3toolbox.fitting` render as plain text (autoapi documents no imported name under the
    importing module; targets `t3toolbox.backend.jets.<name>` and `t3toolbox.backend.data_preparation.<name>` would
    link) (S09 #29; S02 #12).
71. About 80 short references render unlinked on the touched modules' pages (they predate K4; `nitpicky` is off, so
    nothing warns), including `local_model()` on `LocalModel`'s page and `LeastSquaresBatch` on the backend
    `LeastSquaresOracle`'s page, now ambiguous between two classes of that name (S19 #19; S16 #26).
72. One unresolved role: `t3_unscale_coordinates` on `t3toolbox.fitting`'s page [unknown] (S20 #9).
73. Links to the deleted `t3toolbox.fitting.rescale_coordinates` in the `unscale_coordinates` docstrings → the
    per-kind names (the uniform one already names them, checked; the ragged one not checked) (S09 #29).
74. Turning `nitpicky` on was never scheduled; the docs checks compared built HTML by script instead; a `docs/conf.py`
    cross-reference variant for dead `:py:func:` links is in the old backlog [placement uncertain] (S22 #23;
    S26 O-22c).

#### 6.9 Docstrings and comments

75. `t3toolbox/backend/optimizers.py` still writes `Π 𝒥ᵀ ω² r` and `½‖ω⊙r‖²` where the metric `M` (with `γ`) is
    meant: lines 779, 867, 944, 1124, 1467, 1746, 1753, 2067, 2070 [checked] (S14 #6; S02 #15).
76. Frontend `t3toolbox/fitting.py:7` (`½‖ω⊙(S(X) − y)‖²`) and the undefined `ω` elsewhere: `fitting.py` (7, 466 when
    listed), `t3toolbox/optimizers.py` (637, 643, 713), `backend/geometry.py` (492, 497, 641, 1058 when listed)
    [checked for `fitting.py:7` and `optimizers.py`] (S14 #7; S18 #14; S02 #17).
77. (Done 2026-12-06: the docstrings' sentences about what is in the padding were removed with the padding rules.)
78. (Withdrawn 2026-12-06 with the padding rules: no sentence states a rule for output padding any more.)
79. `backend/utv_operations.py:201`: `utv_to_ut3`'s docstring says the appended boundary mask slots are "FULL ones";
    the code appends zeros (KAD 203) [checked] (S21 #10; S23 D; S27 oddity 12).
80. `fitting._require_at_frame` (`t3toolbox/fitting.py:689`) opens with "NUMERICAL frame compare"; it is partly
    structural now [checked] (S21 #8).
81. Docstrings and doctests that show a `tv_*` function at `t3_corewise_frame(x)` should show the corewise function
    instead: `probing.py:264`, `apply.py:235`, `entries.py:252`, `tv_operations.py:506, 551`, `sharing.py:791`
    [checked]. Coordinate with the check-in (7.1) (S06 C).
82. Slice tags in library text ("(P16)", "P17 deletes it", ...): `backend/geometry.py:284`,
    `backend/sampling_variables.py:120, 406, 678, 1198`, `backend/fitting.py:59`, and two in the translation (which
    P17 deletes); a wider grep may find more [checked] (S18 #16).
83. `from_point`'s docstring: a non-minimal geometry's `retract` is where the masks desync (D5) [unknown] (S12 #30).
84. About 23 backend docstring lines promising the one-array form, and "mirrors" wording (counts from 2026-11-24:
    `jets` 13, `sampling_variables` 4, ...; "mirrors" in `ut3_sampling` 7, `utv_sampling` 6, ...); K5 rewrote much of
    this [unknown] (S15 #21).
85. `packing.form_of` says `'packed'` where `sampling_variables.frame_form` says `'uniform'` for the same layer; a
    reviewer wanted the docstring to explain the two words [unknown] (S17 #38).

#### 6.10 The glossary and naming pages

86. `docs/glossary.md` [checked]: new entries for the variables, oracle, batch, held variables, centers,
    `PackedVectors`; old names removed (S06 C). Stale passages: "jet" (431) defined as order-stacked derivatives
    where the branch means Taylor coefficients (S24 5.1 #28); the `K` row (774) and line 507 `K_{Aᵀω²r}`, line 532
    `Π𝒥ᵀω²𝒥Π` → `M` (S14 #9); the "frame sweep" entry (about 425: `SamplingKind.precompute`, `*_from_sweep`); the
    `chunk_size` entry (400-406) (S12 #6; S02 #14); the residual-weight entry (456-458 and 41 when listed) (S18 #13);
    the "FINITE" lines (682, 704) (S20 #3); the K0 list's 404, 421, 461, 789 (S17 #6). Optional: the `[G]` example
    writes `F + W + [K] + C`; as a family `P + W + [K] + C` (S13 #12). Its "packed vectors" entry already names
    `backend.packing` (checked; S17 #10 done there).
87. `docs/naming_conventions.md` [checked where lines given]: the `_tangent` entry (161-165) cites deleted kernels
    (`compute_tau_tilde_tangent_jets`, ...); replace by the `*_corewise_tangent` functions, recording the `_tangent`
    stem beside `_transpose` and `_hessian` (O-48) (S06 C; S11 #2; S03 #45); the lowercase-`t`/`trs` jet-axis paragraph
    (150-151) describes the old `sampling_derivatives` kernels (S13 #11); `:14` `v.apply_derivatives(...)` (S12 #7);
    40-44 the collision of `weight=` with edge weights (now `block_weight`/`full_weight`) (S18 #13); about 220
    `pack_data`, and the packers are layer conversions, not fitting infrastructure (S18 #13; S15 #21); the module map:
    `packing` has no family prefix (like `jets`, `contractions`), and it still names `is_packed`, `pack_if_ragged`,
    `pack_sample` (S17 #9); the kind-first names (S21 #2; S16 #12); `PackedVectors` (S16 #12); the sampling modules,
    the new modules, the corewise-call rule (S06 C). The K0 list also gives 82, 88, 193 (S17 #6).
88. `docs/contributor/naming_rules.md`: the same records (S06 C).
89. `docs/reading_signatures.md` (11-17) and `docs/contributor/signature_style.md` (55-62): their exemplar is the
    deleted `compute_mu`. Fix only what is stale (Nick, `dev/validator/DECISIONS.md` ruling 18, 2026-12-03; the
    grammar is the matcher arc's): choose a new exemplar among the engine's public functions or a kept function of
    `probing`. Also in `signature_style.md`: line 98 is 130 characters (house width 120); "identifiers stay ASCII
    (`omega`, `gamma`)" names an identifier the library no longer has [checked] (S25 #5; S17 #7; S22 #4; S14 #10;
    S18 #14; S07 #10).
90. A script that checks the name-token map against the glossary's symbol table (RD 8) [placement uncertain]
    (S04 #22).

#### 6.11 `CLAUDE.md` and the contributor guide

91. `CLAUDE.md` "Current state": says the packing arc is "planned and signed off … not built" and points at
    `dev/graded_messages/PACKING_REFACTOR.md`, `PACKING_PLAN.md` and `implementation/K_ORCHESTRATOR_HANDOFF.md`
    (lines 414-417). These pointers break with the archive move and should be fixed sooner than P19; the maintainer
    will be asked (orchestrator, 2026-12-05) [checked] (S27 oddity 8).
92. `CLAUDE.md:452`: "λ auto-scaled by `batch/n` in minibatch steps" — the branch no longer scales the regularizer
    [checked] (S06 doubt 4).
93. `CLAUDE.md:376`: the slow-tier release command gains `tests/test_sampling_uniform.py` (the gate already runs it);
    decide about `tests/backend/test_optimizers.py:1758` (7.5) [checked] (S20 #1; S02 #22; S01 #10; S09 #1).
94. `CLAUDE.md:379`: names the deleted `docs/chunking.md` [checked] (S06 C).
95. `CLAUDE.md:272`: "reference module: `backend/probing.py`" for the signature style → the new exemplar's module
    [checked] (S06 C; S07 #10).
96. `CLAUDE.md`: the paper-to-code paragraph → a pointer to `docs/paper_to_code.md`; the safe-mode paragraph's
    "Frontend-only for now (a backend mirror … is deferred)" → the backend's checkers (the backend has no safe mode,
    Nick 2026-11-16); the sampling section; the shipped surface; the module list (S06 C; S07 #11, #14). Minor: the
    `fit(...)` facade is "Deferred to 1.1", an old version naming [placement uncertain] (S26 O-23).
97. `CLAUDE.md` open questions: `dev/OPEN_QUESTION_extension_surface.md`, named open at line 46, is to be given its resolution (`TD` row 3.4: the
    oracle) and archived. The how-do-I pages note that forward-only probing ("not hypothetical") and their page idea
    17 still lean on that question, so confirm the resolution with the maintainer before archiving (S03 #33;
    S26 O-39; S04 #38; S24 5.2).
98. `CLAUDE.md`: the how-do-I pages in the routing rule (task pages in `docs/howdoi/`, the guard, the contributor page)
    and the guard in the testing section (how-do-I wiring step 9, not done) [placement uncertain] (S24 5.5).
99. `docs/contributor/deferred_and_rejected.md`: reverse "A kwarg-unified derivative interface" (line 20); three new
    records — fast algorithms for `m ≥ 2` jet variables deferred to Part 2 behind `jet_contract`, truncation by total
    degree rejected because dual jets need the box, the entries kind with jets removed (with RD 120's reason and the
    migration); ambient transposes with jets are a deliberate gap, not deferred (O-43: "no plan to add them"); lines
    122 and 257-260 name `_wchunked_sum`, `max_chunk_size_within`; a Riemannian adam with transported moments and a
    coordinate-free second moment (new design work), and, not recommended, a deterministic frame at a degenerate
    spectrum (KAD 123) [checked for line 20; adam record absent per S23] (S06 C; S03 #36; S05 #32, #33; S17 #6;
    S23 E; S19 #29).
100. `docs/contributor/numerical_contract_catalog.md`: §`LocalModel (fitting)` and its "blurs" item 1 call the guard
     numerical; which functions require frame consistency (a caveat under the catalog's own test) (S21 #7; S04 #15).
101. `docs/contributor/precompute_and_caching.md`: line 11 says the carrying cost of a held object "is not memory"
     (amend); the scope ladder's "per-problem" row; the cached residuals (`consistency_residual`) [checked for line 11]
     (S03 #35; S06 C; S10 #9).
102. `docs/contributor/fitting_internals.md`: `_ScaledRegularizer` (about 97); product masking / "finite garbage"
     sentences; five old names (S06 C; S07 #10; S20 #3; S27 §4).
103. `docs/contributor/curvature_internals.md` (31, 102, 112, 114, 122, 349 when listed; 11 old names) (S17 #6;
     S27 §4).
104. `docs/contributor/scan_body_principles.md` (223, 228: old kernels as examples) [checked] (S17 #6).
105. `docs/contributor/parameters_not_closures.md` (24, 28, 156, 187: the old kinds; its worked example of the
     `dc.replace(APPLY, ...)` miscompile) (S17 #6; S27 §4).
106. `docs/contributor/uniform_polymorphism.md`: the loop table cites `compute_mu`, `compute_eta_jets`; its strict
     wording at 44-47 ("never a silent auto-pack") contradicted the mirror; after K5 it is true — keep it, fix the
     packers' names (S16 #10; S15 #20; S06 C).
107. `docs/contributor/uniform_internals.md` ("the kinds re-mask"); `padded_frame_internals.md`
     (`least_squares_problem`, `Problem.local_model`); `sharing_internals.md` (`Problem.local_model`);
     `ambient_derivative_transpose_note.md` (13 and more); `batching_internals.md` (66); `verification_records.md`
     (87; product masking); `weighted_internals.md` (product masking); `refactoring_methodology.md` (one old name)
     (S06 C; S17 #6; S20 #3; S27 §4).
108. `docs/contributor/testing_strategy.md`: (done 2026-12-06: its K-arc section on junk was removed and the page is
     back to its released wording on padding).
109. Durable test lessons from the M arc, to promote to the contributor guide (the routing rule) [placement
     uncertain]: perturbing a zero-padded shared restart without an exact tie makes both layers fail, so ties must be
     exact by construction (`t3_tie_tucker_factors`); step-count tests cannot see the `K_{grad f}` curvature term,
     only Hessian-level tests guard it; exact Newton counts from a zero-padded restart are a draw over the BLAS kernel,
     so count bounds must sit between measured distributions; the law tests are homogeneity tests, blind to a constant
     factor and to the `(c, ww)` swap (S14 #17-20).

#### 6.12 Examples, README and the how-do-I pages

110. Examples that fit derivative data use the derivative-data preparation (S06 C); the origin survey counted seven
     example scripts needing a one-time `t!` rescale [unknown] (S04 #26).
111. After the edits, re-run the how-do-I guard (`docs/howdoi/check_howdoi.py`) and the `-W` build: the pages link
     into `docs/*.md` by section anchor (S24 5.5). The guard's last run (2026-12-05, 02:19) predates K7 and the last
     day's padding and `allclose` changes, so some pages may fail already; a run now costs little [unknown]
     [placement uncertain] (S24 5.7).
112. How-do-I wiring not yet done: `docs/index.rst` toctree entry, removing `orphan` from `docs/howdoi/index.md` and
     `docs/contributor/howdoi_pages.md`, `docs/contributor_guide.rst` entry, a teaser in `docs/index.rst`, the guard in
     CI (copy `dev/howdoi/wiring/test_howdoi.py` to `tests/`). Marked "any time" by its plan; the README section waits
     until the pages are deployed [placement uncertain] (S24 5.5).
113. `README.md`: nothing beyond P17's line 87 [checked] (S27 §4).

### Caveats

- Write the current rule, not the plans' superseded ones (`PART1_PLAN.md`, `DATA_METRIC_PLAN.md`, the notes before
  the packing rulings) (S16 #30; S13 #6). Use `P` for the jet group, never `J` (S08 #12).
- A guidance page that has been validated is not amended with each new case; fix the case, leave the page (the
  maintainer's rule; firmness not recorded).
- Sphinx: a numpydoc parameter type written as a tuple, e.g. `(tucker_supercore, tt_supercore, shape, masks)`, is
  parsed as cross-references and fails `-W`; write `x: tuple` and spell the tuple in the text (S09 #36). Page doctests
  need a blank line before the closing fence (`CLAUDE.md`). Run the pages one by one (the gate does; CI stops at the
  first failing page, 7.5).
- The final search: `dev/refactor/tools/inventory.py` scans for the names frozen at P0 (`inventory_names.json`); it
  may serve here. Its limits: two test files import with `*` (`tests/oracle_sweeps/o1_ragged.py`, `o1_uniform.py`),
  so their bindings are undetermined; on a non-ASCII line string extents in doctests are measured in bytes; do not
  run `--freeze` again; the 616 old kind strings are spelled like removed methods, so a name search finds them
  (S09 #6, #7; S23 §1).
- The docs build should run on a copy made from the commit if another session is drafting pages in the working tree
  (S02 #86).

---

## 7. Loose ends

### Purpose

Small items that finished slices handed on and never reported closed, and nits found in passing. None changes a
design. Each can be done in a few minutes or folded into the nearest slice. They are listed so that a clean-up pass
can close them in one go; several are status unknown and need only a look.

### 7.1 The old P20's leftovers

The Part 1 plan ended with P20 (deleting the old kernels), with a check-in with the maintainer before it. P20 ran early,
as K0 (`282b46a9`, 2026-11-25), without that check-in.

1. **The check-in on `t3_corewise_frame` and `ut3_corewise_frame`.** The plan: between P19 and P20, show Nick every
   use; delete them with every reference if unused, else keep them and say why (PLAN:2618-2621). The packing rulings
   moved it "after P19" (`TD`, packing rulings). P19 ends with the note listing the uses. Uses at `8530f679`
   [checked]: `t3toolbox/manifold.py:1408` (the frontend `COREWISE` geometry's frame), `t3toolbox/fitting.py:1025-1027`
   (`LocalModel`'s tangents on a corewise point sit at the four-store frame `(B, G, G, G)`; its queries run on the
   point `(B, G)`), `t3toolbox/uniform_manifold.py:1176`, `t3toolbox/backend/t3_linalg.py:794`; docstrings and
   doctests in `tv_operations.py` (506, 551), `sharing.py` (791), `probing.py` (264), `apply.py` (235), `entries.py`
   (252), a mention in `geometry.py` (276); tests `tests/backend/_curvature_oracles.py`, `test_curvature.py`,
   `test_geometry.py`, `tests/test_packing.py`, `test_sampling_functions.py`; the page
   `docs/contributor/parameters_not_closures.md`. Shaped by the audit's decision 3 (09). The slot it was scheduled in
   no longer exists; this document gives it "after P19" (S02 #39; S06 D; S11 #5, #6; S12 #10; S17 #33; S16 #18;
   S03 #44; S27 oddity 4).
2. **The `_by_old_order` test adapter** (`tests/backend/test_uniform_curvature.py:487`). It was to go at P20 with the
   `*_from_sweep` functions it paired with; K0 deleted those, and the adapter now only reorders the test's own
   arguments. Remove it [checked] (S11 #7; S02 #40).

### 7.2 Items carried between the K slices, never reported closed

3. Checkers that read `value[i]` where a shape would do; a message saying `vectors[i]` to a frontend user who called
   `x.probe(ww)` (K1 → K3, K2 → K3) [unknown] (S02 #67; S17 #18).
4. `pack_batch`'s width check of a packed member, and `PackedVectors.pack` reading the widths only after
   `pack_vectors` has checked (K1 → K4, K2 → K4). Probably covered by `test_the_width_and_the_packed_members`
   [unknown] (S02 #68; S17 #21; S20 #16).
5. A `PackedVectors` with no edge given as a ragged apply or entries `c` (it met the engine's "the held Jp has shape
   ()" or numpy's reshape error); the backend batch's `_W` given a `PackedVectors` without naming `.unpack()`. K6 took
   the probe and apply helpers' half; these cases are not named anywhere as done [unknown] (S19 #1, #3; S22 #17;
   S01 #28; S02 #72).
6. K0's hygiene control: its three patch points (`_UNIFORM_MASKS`, `_mask_variable`,
   `ufv_masking.ufv_apply_variations_masks`) must follow K5's masking points; the scan floors in
   `tests/test_contractions_interpreter.py` (call sites `> 90`, vocabulary `> 60`, ...) were to be re-measured at K5,
   and K0's third floor "waits for the orchestrator's confirmation" [unknown] (S02 #75; S17 #14, #15; S22 #26).
7. Mutant gaps found by reviews: dropping `utv`'s re-mask (a second layer behind the exit mask) survived; `pack_batch`
   with `N=None` one too wide survived (probably killed since); K5 part R's C8, D7, F2 [unknown] (S20 #16; S22 #29).
8. K7's G-2 (the corewise `retract` is the only accepted call that differs in the guard matrix) and G-4 (a list
   member passing the ragged engine's checks and crashing later) [unknown] (S22 #20).
9. K3 part A review findings 1 and 2, "for the orchestrator": the numpy 1.22 rows of the refusal table, and a page
   line on how numpy reads a list. The local floor env (numpy 1.22) is older than CI's floor (numpy 1.26) [unknown]
   (S22 #24).
10. K6 design review: three test texts state the old arity of `aligned_padded_frame`
    (`tests/backend/test_padded_start.py`, `tests/test_dispatch.py`; lines have moved). Lines 48 and 719 of
    `test_padded_start.py` say "return two" of the public loops, which may be right (the loops return two; the
    member returns four) [unknown] (S22 #30).
11. K5 part R minors: two comment columns off in `optimizers.py`; KAD 156's test could assert "not the library's"
    [unknown] (S22 #29).
12. Optional, K5: a one-line comment on the probe `TestKpAtTTSlack`'s second control naming the entries subclass that
    drops it; a wider layered exit-mask test (judged unnecessary) [unknown] (S20 #15, #17).

### 7.3 Small test nits

13. Three test comments point at notes by their old path and go stale with the archive move:
    `tests/_generic_twin.py:7` (`dev/graded_messages/scripts/graded_messages_prototype.py`),
    `tests/test_dispatch.py:3857` (`IMPL/P16_CI_FIX.md`), `tests/backend/test_uniform_curvature.py:1821`
    (`IMPL/M2_CI_FIX.md`). Better than re-pointing: replace each pointer by the one sentence it stands for [checked]
    (orchestrator, 2026-12-05).
14. `TestTheEngineShardsOverW` (`tests/test_contractions_sharding.py:204`) has no `skipUnless(jax)` though its
    `setUpClass` imports jax [checked] (S02 #56; S17 #36).
15. `tests/backend/test_curvature.py:1025`: `_flat_inner` is unused [checked] (S02 #57; S17 #35).
16. `tests/backend/_curvature_oracles.py:6`: "Two oracles" over three bullets [checked] (S17 #37).
17. Docstrings naming the removed `uniform_least_squares_problem`: `tests/backend/test_uniform_curvature.py` 25, 841,
    858, 1648, 1764 [checked] (S12 #9; S22 #5; S17 #34; S02 #23).
18. A history phrase about "the old kinds": `tests/_fits.py:19` and `tests/test_fitting.py:42` (`oracle.py:146` is
    P17's item 8; the others listed in K0 are gone) [checked]
    (S17 #12; S02 #23).
19. `tests/test_sampling_typed.py:180` and `tests/test_transposes_typed.py:209`: the comment "the uniform layer's
    index stays one (d,)+W array until K4, K5" is wrong (the uniform layer takes one array for good); the code is
    right, fix the comment [checked] (S19 #32).
20. `type_column()` (`tests/test_sampling_typed.py:423`) should refuse a repeated engine-table name
    (`len(rows) == len(set(names))`); the test at 448 compares sets, so a duplicated row hides [checked] (S14 #12).
21. `tests/test_data_preparation.py:831`: refusal row J4 for `entries_data_block_norms` runs
    `probe_data_block_norms((), [a[0] for a in v])`, not the call its message names [checked] (S21 #29).
22. `tests/test_equality_semantics.py:96`: "deterministic sweep: bitwise too" now checks only real slots [checked]
    (S23 F).
23. Optional: `test_dispatch.test_jit_ragged_local_model_parameterized_kind` could assert that the eager products
    differ (`2w` gives four times `w`'s) [checked: absent] (S12 #24; S02 #58).
24. Dispatch coverage: `tests/test_dispatch.py` has no rows for `PackedVectors` or the frontend batch under `jit`
    (covered in `test_packed_frontend`); more generally, check that every new public backend function has a dispatch
    row (the house rule) [unknown] (S19 #30; S04 #21).
25. Optional test hygiene: fold the 16 test files' private junk helpers (`_corrupt`, `junked`,
    `packed_with_garbage`, `GARBAGE`) into `tests/_junk.py` (finite junk); a direct junk test of the unshared
    `ut3svd` [not checked] [placement uncertain] (S21 #27; S23 F).
26. P10 asked that P11's sharding test include the unsummed blocks (`sum_over_samples=False`); the sharding test has
    none (each unsummed literal is swept by the contract tests) [checked] [placement uncertain] (S11 #15).
27. Optional: 372 test lines exceed 120 columns; no rule sets a width for tests (KAD 111) [placement uncertain]
    (S19 #33).
28. Two tests owed by `TD` row 8.1 (`⟨p, JtJp⟩ = Jp_norm_sq`; `g` the derivative of `f` by finite differences with a
    random weight): probably landed (`Jp_norm_sq` appears in five test files); confirm [unknown] (S03 #48).
28a. `tests/test_fitting.py:620` (`TestUniformLayerLocalModel.test_same_frame_guard`): `default_rng(0)` seeds only
    the batch; both `TuckerTensorTrain.randn` calls and `UNIFORM_MANIFOLD.randn` draw from the global `np.random`
    stream and the class has no seeding `setUp`. Add `np.random.seed(0)` [checked] (KAD 135; S01 #17).

### 7.4 Small library nits

29. `t3toolbox/backend/optimizers.py:1091`: the arity message reads "returned a NoneType"; "returned None" reads
    better [checked] (S21 #28).
30. A message for `stack_shape=2` reads "got a int" [not checked] (S17 #40).
31. `_check_data`'s `except` branch rebinds the parameter `what` (harmless) [not checked] [placement uncertain]
    (S17 #39).
32. `t3toolbox/backend/optimizers.py:2491`: `x_norm`, a display figure, reads a uniform iterate's padding (known
    gap G-2 of the corewise-mask plan). Since the padding fixes, only a junk-padded `x0` may reach it [unknown] (S23 F).
    Also listed among the defects after Part 1 (`08_ROADMAP.md` §1b).
33. `UNIFORM_MANIFOLD.random_orthogonal` did not get `zero_padding`; a `SharedGeometry` over a ragged base with
    `zero_padding=False` raises `TypeError` [not checked] [placement uncertain] (S23 F).

### 7.5 Tools, gate and CI

34. CI's documentation-doctest step (`.github/workflows/tests.yaml:61-63`, `python -m doctest $(ls ...)`) stops at the
    first failing page and hides later failures. The gate runs pages one by one since K1; CI was left "for the
    maintainer's attention after the arc" (KAD 57) [checked] [placement uncertain: may be a question for 09] (S18 #17;
    S01 #20). The question is asked as `09_DECISIONS.md` A20.
35. The slow test `tests/backend/test_optimizers.py:1758` (`test_the_remainder_is_small`) is switched on by
    `T3TOOLBOX_SLOW_TESTS` but neither `CLAUDE.md`'s command nor the gate's `slow` step runs its file; include it or
    say why not [checked for `CLAUDE.md`] (S09 #1).
36. The gate's tools now live in `dev/refactor/tools/` (`run_gate.sh`, `timed.py`, `versions.py`, `inventory.py`,
    `inventory_names.json`, and the small `tally`, `any_table`, `kept_text_check` tools). `run_gate.sh` computes the
    repository root as three folders above itself (line 57), and `inventory.py` likewise (line 93);
    `dev/refactor/tools/` is also three deep, so this should hold; confirm on first use (S23 §1).
37. Gate known limit: a descendant that ignores SIGTERM outlives a timed-out step, and the lock is released; after a
    timed-out step check `pgrep -f pytest`. Optional fix: kill what is left of the process group. Also, the pytest
    flags `-rfEs` count the expected failure but do not name it (`-rx` would) [not checked] [placement uncertain]
    (S09 #3, #16; S02 #60).

### Caveats for loose ends

- Machine and gate practice (memory: `-n 2`, `-n 1` below 1.5 GB free, nothing beside the suite; hold pushes while
  a CI run is being read; stale bytecode after same-size edits — use `python -B`) are in `10_PROCESS.md` (S02 #83-85).
- Recorded limitations, not to be "fixed" without a decision: a sample with no jet axes, given at a jet shape, has its
  first `W` axis scaled as a jet axis by the direction rescalings (not closable without `len(W)`); a bare packed array
  built for other mode sizes at the same `N` is accepted by the uniform backend and read wrongly (only the frontend
  closes it); a `None` leaf in a `mask=` tree is accepted silently; the frontend `LeastSquaresBatch` constructor accepts any member kind until `check` or the
  model's build (S02 #80-82; S21 #19-23; S20 #10; S23 F; S01 #26).
- Test practice from K5: a gate test across `W` uses `W ≥ 5` (S20 #12, #13). The dense reference accepts a probe full weight whose modes
  disagree in their size-1 `W` pattern while the engine refuses it; test that as a refusal on its own; keep the
  reference independent of the engine (S22 #32, #33; S18 #21).

---

## 8. What is deliberately not in Part 1

- **The `typ.Any` audit.** Moved by the maintainer to the start of the matcher arc (2026-12-03, ruling 18, KAD 146(a)):
  it is a pass over the same signatures, and its survivors start that arc's list of exceptions. Part 1 closes with
  that debt open, by decision. The rule for a slice is unchanged: annotate what Python can express; each handover
  lists the `typ.Any` it leaves, with reasons. The per-slice lists are the audit's starting point (`08_ROADMAP.md`).
- **The grammar of the two signature-style pages** (`docs/contributor/signature_style.md`,
  `docs/reading_signatures.md`): the matcher arc's (V2). P19 fixes only what is stale (ruling 18). Likewise the backend
  checking texts (O-18 and `_check_stacks`' "removable check" label at `sampling_variables.py:1206`) wait for the
  matcher arc, which replaces those checks.
- **Performance** (Part 2): chunking, the plan object, the contraction order inside a `jet_contract` step (the suite's
  one expected failure), sites scanned at once on the uniform layout, fast algorithms for several jet variables, the
  benchmark against 2026.5.0 (which uses P18's dry port), traced masks, the option to skip the engine's input
  masking.
- **The how-do-I findings**: the silent wrong answers and high-priority items run after Part 1, before the matcher arc
  (Nick, 2026-12-04), except finding #82, which the `from_t3` slice closes. Writing the sampling and fitting how-do-I
  pages also comes after Part 1.
- **The backlog** (a possible Part 3, considered after Parts 1 and 2: re-gauging for corewise optimization, an
  accurate norm of a difference, the `vmap` repair on old jax, float32 end to end, a `sample_weight` factor, the
  upstream cleanups of the packing investigation) and the
  simplification pass: `08_ROADMAP.md`.
- **Questions for the maintainer** (audit decisions 3 and 4, the process questions, the fate of
  the old Claude doc, the side branches): `09_DECISIONS.md`.
- The draft PR #26 is not to be merged before Parts 1 and 2 are done (PLAN:2811).

---

## Appendix: carried items found closed (do not redo)

- P15's uniform frame-centers test with widths below the ranks: fixed in P16 (`eb4d5732`).
- The bridge tests, `test_probe_derivatives.py`, the old kinds, `_old_pack_sample`, the direction-mask control of
  `test_uniform_curvature`: deleted in K0 (S02 5.4; S11 #8; S12 #18).
- A test that `held` is not carried across MC-SGD draws: exists (`tests/backend/test_optimizers.py:1333`) (S02 #78).
- `unpack_vectors(packed, mode_sizes)`: the parameter is `mode_sizes` now (`backend/packing.py:339`) (S02 #66).
- `pack_batch`'s raw `IndexError` on a batch with no per-mode member: now a `ValueError` (`uniform_fitting.py:107`)
  (S02 #69; S19 #6).
- An index at `W = (0,)`; E7's second ending; E8/E9's fixes with the widths; unequal padded bond widths, the one-hot
  `'w'` dtype, 0/1 float masks: done in K7 (S01, resolved list; S20 #20-22).
- A list or tuple sample member accepted where the scales' are refused; a `None`/string member: refused in K7
  (S21, closed list; S02 #74).
- The bool beside integers in a uniform index: closed by K4's refusal of a tuple; what remains is an upgrade note
  (item 41 of 6.5) (S01 #8; S02 #70).
- M2's doctest flag and `f_resolution` error; M4's Hessian docstrings and nine `#` columns: done in M2 part 5 and M5
  (S14, resolved list).
- `jets.py:1814` at 121 columns: no line of `jets.py` exceeds 120 now (checked) (S22 #31).
- `tests/test_data_metric.py:244`'s `jet_to_dual_jet` history line: the file now uses the per-kind names (checked)
  (S18 #22).
- The dead nested copies in `backend/sampling_steps.py`: removed in K6 (`e2dbba9b`) (S25 #7).
- `frame_stack_shape` public; the padded-width reader (`frame_padded_width`, name approved by Nick, KAD 145(b)): done in
  K2 and K5 (S14; S19 #8; S22 #18).
- The stacked-`y` narrowing of P16: lifted in M2 (section 4, caveats).
- The K3/K4 items handed to K5 and K6 (the uniform twins' mirroring and auto-packing, masking by selection,
  `pack_if_ragged`/`is_packed`/`pack_sample` deleted, the re-exports removed from `ut3_operations`,
  `check_coordinate_scales`' exception type, the engine reading `C` with `frame_stack_shape`, `ut3_sampling.Vectors`
  deleted): done in K5 and K6 per their commits; the deletions checked in the tree (S19 5.1; S17 #24, #25).
- The import edges from `sampling_variables`, `backend/fitting` and `data_preparation` into uniform modules: none left
  at module level (checked) (S17 #26).
- `InputLaw.ambient`, deferred from M1 to M4: exists (`tests/_typing_laws.py:166`) (S13 #31).
- The `HISTORICAL` table of `tests/test_contractions_interpreter.py`: settled at P5 by keeping `jet_contract` literals
  out of the `contract` vocabulary (S09 #17; S05 #21).
