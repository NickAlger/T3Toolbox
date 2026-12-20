# U1. Fitting below, optimizers above (the fitting mini-arc)

**Purpose.** Put the least-squares model at a point and its data on the fitting side, and the algorithms (Newton-CG,
gradient descent, the stochastic ones) above it; remove what only served a user's own geometry, oracle or batch; drop
the oracle argument, so the call becomes `newton_cg(MANIFOLD, batch, x0)`. Decided by the maintainer on 2026-12-19;
the next unit.

**Kind of session.** A planning session with the maintainer, then independent work. **Size:** large (an arc).
**Depends on:** nothing. **Waiting on it:** the annotations (U2, which types the optimizers once their protocols are
closed), the benchmark (U6, which needs the dry port re-run at the end of this unit), the performance options (U10,
which needs to know where the model lives), the optimizers' readability (U12), the weights (U16), the fitting how-do-I
pages (U21), the release docs (U22).

## Words used here

- **Oracle**: `LeastSquaresOracle`, the object the optimizers call for "what is fitted". It has no fields and one
  implementation; the decision is that its work becomes plain functions.
- **Geometry**: where the optimizer moves (`MANIFOLD`, `COREWISE`, `shared(...)`): points, tangents, retraction, metric.
- **Batch**: `LeastSquaresBatch`, the sampling data of a fit (samples, data, weights). There are two classes of that
  name, one in the frontend and one in the backend.
- **Model at a point**: `LocalModel` / `local_model`, the objective, gradient and Hessian products of a fit at one base
  point.
- **Padded start**: the start of a fit continued at higher ranks (`padded_start`), rebuilt on 2026-12-20.

## The decision, in the maintainer's words

2026-12-19: "it is becoming clear that the purpose of the optimizers is laser focused to least squares fitting of
Tucker tensor trains to sampling data, and that trying to support more general optimization is complicating things
more than simplifying them. [...] But the thing we don't want to lose are simplifications and decouplings that come
with clear internal boundaries." On the proposal: "I like this organization. Let's do it right after the matcher arc
completes as a mini-arc. Responses to questions: 1. Yes. 2. Yes. 3. Yes. Your draft is fine." Not supporting general
loss functions is, in his words, a lean. The full text, with the padded start's design of 2026-12-20, is the first
section of `carried_over.md`.

## Items

Sources: `LAYERS` = `fitting_and_optimization_layers_2026-12-19.html` (in this folder); `OQ` =
`dev/archive/matcher_arc_2026-12-20/OPEN_QUESTION_extension_surface.md` (its live part is in `carried_over.md`); `M/` =
`dev/archive/matcher_arc_2026-12-20/`; `OUTCOMES` = `M/workshop_2026-12-14/OUTCOMES.md`; `LF` =
`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`;
`03`, `09` = the files of that number in `dev/archive/refactor_notes_2026-12-20/`. "Checked" is against the code of
2026-12-20: **ran** (reproduced), **read**, **grep**, or **no** (taken from the note). Kind: **D** a design question for
the maintainer, **B** a build with a clear specification, **R** a decided removal or move, **F** a fix, **Doc**, **I** an
investigation, **H** housekeeping.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | Move the backend `LocalModel`, `local_model`, `point_objective`, `flat_draw` to the fitting side; remove the lookups by name and the branches for user geometries, oracles and batches (keep `Regularizer` and the `draw` argument); one home for the two "reduce to minimal ranks" steps | LAYERS steps 1-3; OQ | grep: `backend/optimization/optimizers.py` lines 304, 506, 637, 716; the `Geometry` and `Oracle` protocols at 73, 176 | B + R |
| 2 | Drop the oracle argument: `newton_cg(MANIFOLD, batch, x0)`; about 160 call sites in tests, examples and docs | LAYERS step 4; OQ | grep: `backend/optimization/fitting.py:554`; `docs/aligned_padded_frame.md` 92-135 still shows it | B |
| 3 | Reword the guide's line in `CLAUDE.md` ("An optimizer knows nothing of what is fitted ..."), with the draft the maintainer approved (in `carried_over.md`, item 3 of the decision), when step 1 is done | OQ | read: the old line is still in `CLAUDE.md` | H |
| 4 | The batch checks itself when it is built, as the other frontend classes do; then the eight `check_*` functions of `backend/sampling/packing.py` (569-870) and `LeastSquaresBatch.check` (frontend `fitting.py:452`, backend `fitting.py:223`) are reviewed one by one. The maintainer's lean on checkers the parser has made unnecessary: remove them, "but cautiously", case by case | OUTCOMES, last section (in `carried_over.md`) | grep | D then B/R |
| 5 | The parser (`match_types`) picks the stated class of a `Union` by the value's class, so the frontend `LeastSquaresBatch` (a field is a list in one form, a `PackedVectors` in the other) and `LocalModel`'s trial vector `p` can be parsed. And whether a `Union` may mix a class that states its types with one that does not | `M/STATUS.md` top; `M/REPORT_matcher_arc_2026-12-19.html` decision E; `M/CLOSING_BRIEF.md` | read: `t3toolbox/fitting.py` 241-258, 742 | D then B |
| 6 | Stale sections of `docs/fitting_and_optimization.md` (§1, §3, §4.3, §4.4: `SamplingKind`, `Problem`, `least_squares_problem`, writing your own) and `docs/glossary.md` near line 608 (`least_squares_problem`, `LeastSquaresSetup`, `.rewrap`): rewrite to the end state of this unit | `M/STATUS.md`; `M/CLOSING_BRIEF.md` piece 3 | grep: page lines 19, 258, 263-280, 314, 327; none of the names exists | Doc |
| 7 | `typ.Any` in the optimization signatures: `backend/optimization/optimizers.py` (80 lines), `t3toolbox/optimizers.py` (22), `fitting.py` (14), `packing.py` (15). Typeable once the protocols are closed (the rest of the `typ.Any` lines are U2) | `M/PLAN.md` §10 | grep | D per case, then B |
| 8 | Frontend `probe_rescale_modes`, `apply_rescale_modes` as re-exports of the backend ones | the maintainer, 2026-12-20 | **done** in `b9b711a0` | — |
| 9 | `T3BasePoint.padded` and `UT3BasePoint.padded` take a point and return a base point; their siblings (`fv_aligned_padded_frame`, `at_padded_frame`) go frame to frame since 2026-12-20. Should they take a frame? A short question to the maintainer first | conversation of 2026-12-20, not written before | read: `tangent_vectors.py:1152`, `uniform_tangent_vectors.py:1252` | D then B |
| 10 | `align_padded`'s docstring says "gauged or not" but the result depends on the representative (LF #120, 09 A13); the function's role changed on 2026-12-20, so re-read first | LF #120; 09 A13 | no | Doc / D |
| 11 | The regularizer under minibatching: the misfit is scaled by `n/batch`, the regularizer is not; 2026.5.0 did the opposite. Set by an orchestrator, never asked of the maintainer; `docs/fitting_and_optimization.md` near line 493-520 states the old rule | 09 A6 row 1; 03 §8 item 13 | read (the docs line) | D |
| 12 | Two objective values per point: the history reports `point_objective`'s; the model's `f`, the trust-region floor and the display read the frame route. The split broke float32 tests twice | 03 §8 item 12; 09 B.2 | grep: `point_objective`, 32 references | D |
| 13 | Two classes named `LeastSquaresBatch` (frontend `fitting.py:180`, backend `optimization/fitting.py:98`). The maintainer accepted the shared name earlier; it forced module-qualified messages | 04 §6 item 13 | grep | D (naming) |
| 14 | `geometry.py` (about lines 1098, 1151): "the uniform layer requires a minimal-rank start", against the guide's "minimal rank is a precondition of nothing" | old HANDOFF "Noticed" | read | D |
| 15 | Whether a packed batch with a uniform geometry needs the rank guard the old sampling kinds had | old HANDOFF "Not written" | no | D |
| 16 | T15 of the simplification candidates: the metric applied whole in one place; the frontend's translation in one place (`LocalModel`, `LeastSquaresBatch` each defined in both layers) | SR T15 | grep | D + B |
| 17 | T14, the checks half: in jets, packing and data preparation, checks first, the per-block decomposition once, the dual jet in one place (overlaps item 4; the rest of T14 is U17) | SR T14 | read (names moved 2026-12-20) | B |
| 18 | LF S19: the backend uniform manifold geometry reads masks from two places (latent) | LF S19 | no | F |
| 19 | The upgrade note for custom geometries and oracles (`P19_owed_by_the_redesign.md` §3) is overturned by the decision; it is rewritten for the release docs after this unit | `dev/units/release_docs/P19_owed_by_the_redesign.md` §3 | read | Doc (for U22) |
| 20 | Re-run the T3Polynomial dry port against the new call form at the end of this unit. The consumer's observations then: the `k!` hazard, building a validation batch by hand, the compile cost of `uniform_jax` (in `carried_over.md`) | old HANDOFF "What is next" 3; `dev/archive/dry_port_t3polynomial_2026-12-08/` | read: `dry_port.py` uses the removed `padded_from`, `'cone'`, `start_frame` | I |

The question that was `OPEN_QUESTION_extension_surface.md` is closed: the maintainer agreed on 2026-12-20 that his
framing of 2026-12-19 answers it.

## Records not to plan from

- The call-site and line counts in `LAYERS` (162 call sites, line numbers): recount.
- `OQ` below its line 68, and `03` §5: they describe `SamplingKind`, the kinds and "the oracle as the extension point",
  which no longer exist. So does `09` A7 ("is the extension-surface question answered").
- `newton_cg(padded_from=, g0_reference='cone')`, the stats `start_frame`, `cone_movements`, a geometry member
  `aligned_padded_frame` returning timing: removed on 2026-12-20. `padded_start` is one function.
- "P18 done: T3Polynomial runs on the branch": stale; the dry port script uses removed options.
- `point_value_and_gradient` as the bridge to external optimizers: removed 2026-12-08; the recipe is `local_model`.
- Not part of this unit: splitting each optimizer into a blind algorithm and a T3 driver (in U12, to look at again when
  `fit(...)` is built).

## Read first

`fitting_and_optimization_layers_2026-12-19.html` (this folder); `carried_over.md`; `CLAUDE.md`, the `optimization` row of
"Where code lives"; `t3toolbox/backend/optimization/optimizers.py` and `fitting.py`; `t3toolbox/fitting.py`;
`docs/fitting_and_optimization.md`; `docs/aligned_padded_frame.md`.

## Questions for the maintainer that belong here

1. Should `T3BasePoint.padded` / `UT3BasePoint.padded` take a frame, like the rest of the padded design (item 9)?
2. May the parser read a `Union` that mixes a class stating its types with others (item 5)?
3. The regularizer's scaling on a drawn batch (item 11), the two objective values (item 12), the two `LeastSquaresBatch`
   names (item 13), the minimal-rank start of the uniform geometry (item 14).
