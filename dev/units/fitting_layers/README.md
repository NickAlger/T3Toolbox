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
| 9 | `T3BasePoint.padded` and `UT3BasePoint.padded` take a point and return a base point; their siblings (`fv_aligned_padded_frame`, `at_padded_frame`) go frame to frame since 2026-12-20. **Ruled 2026-12-21: they stay as they are**, from the point: the logic is complicated enough that a user composing it could go wrong, e.g. by not reducing to minimal ranks or by padding the frame and the centers inconsistently | conversation of 2026-12-20, not written before | read: `tangent_vectors.py:1152`, `uniform_tangent_vectors.py:1252` | D then B |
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

1. Answered 2026-12-21: `T3BasePoint.padded` / `UT3BasePoint.padded` stay, taking the point (item 9).
2. May the parser read a `Union` that mixes a class stating its types with others (item 5)?
3. The regularizer's scaling on a drawn batch (item 11), the two objective values (item 12), the two `LeastSquaresBatch`
   names (item 13), the minimal-rank start of the uniform geometry (item 14).

## Decided in the planning session (2026-12-20)

- **Order of work** (the maintainer: "fine"): A move the model to the fitting side; B remove what served a user's own
  geometry, oracle or batch; C drop the oracle argument; D the padded start; E the batch checks itself; F typing (items
  5, 7); G docs; H the dry port. One commit per piece with its tests; each piece's open questions are settled when it
  starts.
- **Item 11, the regularizer on a drawn batch:** today's rule is right. In his words: "The misfit is scaled so that it
  provides a stochastic estimator at the same magnitude, and the regularization does not need to be scaled." The docs
  near `docs/fitting_and_optimization.md` 493-520 are corrected to it (piece G).
- **Item 16, part A: the minibatch scale γ belongs to the optimizer.** His reasoning: M (the block and full weights) is
  the user's inner product on the data space, which the library accepts as given; γ = n/b is a coarse correction for a
  smaller minibatch, used only when minibatches are; it does not belong in the engine, where many variables (the
  unsummed edge variables; `g` with `sum_over_samples=False`) have no "sample out of n" meaning. Decided:
  1. γ leaves the engine, the data-metric functions (`*_data_metric`, `batch.data_metric`) and the batch
     (`minibatch_scale` goes); the data metric is M alone. `_SCALED` and `_scale_tree` go. (Yes.)
  2. A draw returns the pair `(batch, γ)`; the default draw returns `(batch.take(indices), n/b)`, and `take` returns a
     plain sub-batch. A per-sample importance weight is not a scalar γ: noted, not built. (Yes.)
  3. `local_model(geometry, batch, x, regularizer, misfit_scale=γ)`, default 1: the model of γ·misfit + ρ, each method
     writing its formula once. The algorithm chooses γ; Newton-CG passes none. (His choice of option (i).)
  4. `drawn_indices` leaves the batch with γ (left to me; my call: it goes, and the draw returns only the pair).
  This lands in piece C, where the oracle's `query` is rewritten anyway. The rest of item 16 (the frontend's
  translation; the two classes of each name) is still to be discussed.
- **Visible callers decide nothing**, for removing or for keeping (his remark in this session): changes are judged by
  whether they make mathematical sense.
- **Item 16, part A, the data's own sums:** ⟨y, M y⟩ per element of C and per block become engine variables,
  `y_norm_sq` (shape `C`, mirroring `f`) and `y_block_norm_sq` (the block shape, summed over W and C, mirroring the
  block sums); `r_block_sumsq` is renamed `r_block_norm_sq` to match `Jp_norm_sq`. Inputs `y` (Y*, of the type of z,
  each C axis 1 or full), `block_weight`, `full_weight`, as the engine reads them today. `f_resolution` stays in the
  fitting code and reads `y_norm_sq`. A `y` shared by the stack is broadcast to z's shape before the sums (else
  `y_block_norm_sq` undercounts). Types and names confirmed by the maintainer.
- **Item 16, the shared y:** broadcast to the full C on the engine's entry, beside the masking of inputs (proposed;
  no objection). The rows' steps then state `C`, not `~C`.
- **Item 16, part B:** the geometry helpers (`_is_manifold`, `_sharing_of`, `backend_geometry`) become private to the
  fitting module once the optimizers' setup moves there (piece A); `_require_layer` goes, its check being the
  signature's (yes). The reduction to minimal ranks stays a documented recipe (`t3svd`, then a right-to-left
  `rank_adjustment_sweep`), not a public method; its two copies get one private home on the fitting side. His reason,
  firm: "I want there to be friction when reducing to minimal ranks": the sweeping SVDs cost, and if it is easy, parts
  of the library start to assume minimal ranks where they are not needed, as boundary legs of size 1 once crept in.
  Bears on item 14.
- **Item 14, ruled:** fitting and optimization may require minimal ranks at this time; removing that assumption there
  is not part of this arc. Other parts of the library require minimal ranks only where strictly necessary.
- **Item 4, the checkers (his ruling):** "The matcher obviates the need for checker functions, since the code
  automatically checks itself, and the user can use the matcher engine to do the checking themselves if desired"; a
  yes/no answer is a try/except around it. Removing a checker is a win for the matcher arc. His remark of 2026-12-15
  that the `packing` checkers are important user tools predates the matcher's completion and is obsolete. Open: when
  and where the checking is done (his suggestion: perhaps one-line backend checkers that state the types and call the
  matcher).
- **The kinds, his view (not a ruling):** each kind (probe, apply, entries) is a different type of object; the fitting
  layer binds them together so that each optimizer is not written three times. Unsure what follows for the batch.
- **Item 17, split (yes):** in U1, piece E: the `packing` checkers and the kind-chosen block-weight check; the third
  copy of the block split goes with ⟨y, M y⟩ into the engine (piece C). To U2 (its item 18): two extensions of the
  type language, a lower bound on a length and equal padded widths across arguments. To U17 (its item 14): leftover
  hand checks the language already states. The index-range check of `index_to_one_hot` is a check of values and stays.
- **Piece E's shape (yes):** the batch checks its own consistency when built (its fields state their types, parsed on
  construction); the batch against the model (N, C) is checked in the signatures of `local_model` and the optimizers;
  the eight `check_*` functions of `packing`, `LeastSquaresBatch.check` (both layers) and the checking in
  `prepare_batch` go. A batch type per kind is open until E starts (item 5 makes a `Union` of them parse).
- **Item 18 (yes):** stays in U1, in piece B: `inner(frame, a, b)` on every geometry, the uniform one reading the
  frame's masks, so there is one source. Whether the geometry then needs to hold coordinate masks at all is looked at
  in B and brought to him only if removing them is clean. The scope of U1 is settled.
- **Piece A, settled:** the one setup function shared by `local_model` and the optimizers is `prepare_fit` (yes). The
  reduction to minimal ranks keeps both steps, `t3svd` then the right-to-left `rank_adjustment_sweep` (his word: "leave
  it"; the sweep repairs a bond forced below its structural value by a hard rank cap, which matters near the end of a
  rank continuation). Checked 2026-12-20: an uncapped `t3svd` alone was minimal in 600 random cases (ragged, uniform,
  tied), so on the fit's uncapped call the sweep is a lossless extra pass; kept as is. Its two copies
  (`_ragged_minimal`, the backend `uniform_minimal`) become one private function in the frontend `fitting.py`.
- **Piece A, the reduction (decided):** the second sweep is guarded by an integer check of minimal ranks after `t3svd`
  (his suggestion). The backend `uniform_minimal` took a frontend object typed `Any` and called its methods, the only
  backend function to do so (scan of 2026-12-20; added `3adc1b5b`, 2026-07-07); "not acceptable whatsoever". It is
  replaced by a raw-data pair `ragged_minimal` / `uniform_minimal` in `backend/optimization/fitting.py` (names
  confirmed), built on `t3svd`/`t3_rank_adjustment_sweep` and `ut3svd`/`ut3_rank_adjustment_sweep`. Noted for him,
  not acted on: the backend recognises the frontend's `PackedVectors` by type name for its messages (`jets._is_packed_vectors`).
- **Piece A, built 2026-12-20.** One departure from the plan: `_require_layer` stays (private to `fitting.py`, no longer
  called from the optimizers). The parser does not refuse a wrong geometry: `local_model('MANIFOLD-string', ...)`
  passes `match_types` and, without `_require_layer`, fails later with an `AttributeError`. A class that states no
  field types is not checked by class (item 5's territory); `_require_layer` goes when piece F settles that.
- **Piece B, built 2026-12-20** (`1d67a0a6` B1, `e82e693c` B2). A base point given to the backend `local_model` on a
  corewise geometry is refused by class (his "fine for now" to question 17). The held coordinate masks of the uniform
  manifold geometry stay: after B2 only `require_frame_structure` reads them, and for a `from_frame` geometry at a
  non-minimal point they are the only record of its frame structure. Test instruments that subclass
  `LeastSquaresOracle` (`_BlockSumApplyOracle`, `_OffsetOracle`, ...) stay until piece C.
- **Piece C, planned 2026-12-20:** C1 ⟨y, M y⟩ in the engine (`y_norm_sq`, `y_block_norm_sq`; `r_block_sumsq` renamed
  `r_block_norm_sq`; a shared y broadcast on entry); C2 γ to the optimizer (data metric M alone; the batch loses
  `minibatch_scale` and `drawn_indices`; a draw returns `(batch, γ)`; `local_model(..., misfit_scale=γ)`); C3 the
  oracle argument goes, its `query` becomes `fit_variables(frame, batch, want, ...)` (name confirmed),
  `_refuse_the_old_form` goes. Item 13 moves to piece E (he will think about it meanwhile).
- **Piece E, settled 2026-12-21:** three classes, `ProbeBatch`, `ApplyBatch`, `EntriesBatch`, in place of the one with
  a `kind` ("Three classes"); the same names in the frontend and the backend (item 13: "let's keep the same names").
  Their fields need the matcher to tell a `PackedVectors` from a sequence of arrays by its class (item 5, in a field as
  in a parameter). He allowed it with reluctance: he is wary of adding to the language to address little issues, and
  prefers matching on the structure of the data to class names, within reason; "Let's go with your plan for now. But
  this is not precedent to start adding to the language lightly."
- **Piece C, built 2026-12-21** (`d814c775` C1, `90da1598` C2, `67b2c442` C3). Full suite, module and page doctests,
  examples and docs-check pass at C3. Notes for later pieces: the backend `padded_start` moved from `geometry.py` to
  `fitting.py` in C3 (an import cycle otherwise; piece D's direction anyway); the timing phase of the model's build is
  renamed `'fit_variables'` (his choice, 2026-12-21);
  the prose of `docs/fitting_and_optimization.md` still speaks of oracles in places (piece G rewrites it).

## Where U1 stands (2026-12-21, written for a planned compaction)

Built and pushed to `matcher-arc`: A (`6771d82a`), B1 (`1d67a0a6`), B2 (`e82e693c`), C1 (`d814c775`), C2 (`90da1598`),
C3 (`67b2c442`), and the timing phase renamed `fit_variables` (`d470db86`, his choice). At C3 the full suite, the
module and page doctests, the examples and docs-check passed. The decisions of the planning session are the
"Decided in the planning session" list above; nothing there is still open except as noted per piece below.

Left, in the agreed order, each piece's open question settled with him when it starts (propose the piece's plan in a
few lines first, as for A, B and C):

| Piece | What | Open question for him first |
|---|---|---|
| D | **Built 2026-12-21**: the frontend `padded_start` moved to `t3toolbox/fitting.py` (`fitting.padded_start`), the backend `geometry.__all__` no longer lists it (a star import raised since C3), and `test_import_graph` checks every module's `__all__`. The rest of the design was already in `11493cc8`: twins frame in, frame out; no stack in the loops; the geometry member gone | none: item 9 is answered (`padded` stays, taking the point) |
| E | **Built 2026-12-21**: `ProbeBatch`, `ApplyBatch`, `EntriesBatch` in both layers, checked when made and against the point in `prepare_batch` (one place, called by `local_model`, the optimizers, `padded_start`, a validation batch and each draw); the eight `check_*`, both `check` methods gone; the matcher tells an object from a sequence by its class. A batch needs its sample now (reported to him) | none |
| F | **Built 2026-12-21**: the batches, `regularizer` (checked by `require_regularizer`), `held`, the model's values are typed; the backend `local_model`, `point_objective` and the four optimizers parse the batch against the point; `_require_layer` is `_require_geometry`; `geom` is `GeometryOps`, a base class of the four geometries (his choice: a `Union` of them is not read by the matcher, which stays as it is). The backend model's `batch` field stays `Any` with a comment | none |
| G | **Built 2026-12-21**: `docs/fitting_and_optimization.md` §1, §3 rewritten and its stale passages, the glossary, the README's first example (it passed an oracle), `CLAUDE.md`'s line (his draft), the contributor pages. Item 10: the finding (LF #120) is wrong. The step depends on the tangent only: gauged and ungauged coordinates give the same subspaces, tested. Only the bases of the new slots differ, which misled a comparison of cores. Item 11's docs were right already | none |
| H | **Done 2026-12-21**: `dry_port/` (script, notes, output); all checks pass on ragged, uniform and uniform_jax | none |

Items still to bring to him when their piece comes: 12 (two objective values per point), 15 (a rank guard for a
packed batch on a uniform geometry). Item 14 is ruled (fitting may require minimal ranks). Moved out: 16 C with 13 to
E; 17's rest to U17 (its item 14) and U2 (its item 18); 18 done in B2.

Working notes: `tools/run_gate.sh -n 4 affected docs-check` after each commit, plus the source-scanning tests
(`test_comment_checks`, `test_signature_comment_ratchet`, `test_import_graph`, `tools/check_signature_columns.py`);
the full gate for a wide piece. Scripted edits across tests have bitten twice in C3 (a variable named `oracle` that
meant a reference value): read the diff of every file a script touches.
