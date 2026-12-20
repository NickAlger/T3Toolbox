# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/units/engine_boundaries/...`). The unit's `README.md` says what each
section bears on.

---

## The decision of 2026-12-19 and the padded start of 2026-12-20, in the maintainer's words

_From `dev/OPEN_QUESTION_extension_surface.md`, lines 6 to 69; now at `dev/archive/matcher_arc_2026-12-20/OPEN_QUESTION_extension_surface.md`._

**Note, 2026-12-20:** The two questions this section calls "not yet answered" (the per-pass seconds; `padded_from=`) were answered and built in `11493cc8`. The offered search is item A#10 of the bug list unit. The rest of the old file (below its line 69) describes `SamplingKind`, which no longer exists, and stays in the archive.

##### 2026-12-19: the framing that answers most of this (Nick)

Out of the matcher arc's conversion of the optimizers, and the investigation `dev/optimizers_what_they_know_2026-12-19.html`:

> "it is becoming clear that the purpose of the optimizers is laser focused to least squares fitting of Tucker tensor trains to sampling
> data, and that trying to support more general optimization is complicating things more than simplifying them. Our decisions should start
> from this basic framing. Even more general loss functions really aren't important at this time, and since they are nebulous my lean is to
> not try to support them at this time. When a need arises in the future, we can expand at that time, with better knowledge of what exactly is
> needed. But the thing we don't want to lose are simplifications and decouplings that come with clear internal boundaries. For example
> ... some of the genericity has already paid off internally, with code being reused for corewise vs manifold, apply vs entries vs probes
> (and vs jetted versions), and so on. I think initially the idea was that the optimization layer would be the generic one and fitting would
> be where it gets specialized. Under this new conception, that may no longer make sense, and we should have a look at how the fitting and
> optimization layers fit together."

Read so (the orchestrator's reading; firmness as he gave it): the purpose is the starting point for decisions; not supporting general loss
functions is a lean; the internal boundaries that give reuse are to be kept. He also said that another library's design (his own
`nicks-optimizers` was one example) is not a model to match: "The T3Toolbox optimizers should do what is right for them."

Consequences so far: the backend optimizers state their point as T3 cores (built in the matcher arc, B7b).

**Decided the same day: the fitting mini-arc**, to be done right after the matcher arc completes. The proposal is
`dev/fitting_and_optimization_layers_2026-12-19.html` ("fitting below, the optimizers above"; four steps). His answer: "I like this
organization. Let's do it right after the matcher arc completes as a mini-arc. Responses to questions: 1. Yes. 2. Yes. 3. Yes. Your draft is
fine." That is:

1. Yes to the arrangement: fitting owns the data and the model at a point; the optimizers are algorithms that drive that model; steps 1
   (say it in docs, docstrings and the guide), 2 (the backend `LocalModel`, `local_model`, `point_objective`, `flat_draw` move to the fitting
   side; the optimizers import them) and 3 (remove what served a user's geometry, oracle or batch; the `Regularizer` base and the `draw`
   argument stay), as one piece of work with its own plan.
2. Yes to step 4: the oracle argument goes (`newton_cg(MANIFOLD, batch, x0)`), before the next release.
3. Yes to rewording the guide's line on optimization in `CLAUDE.md` when step 1 is done, with the draft of the page: "The optimizers fit
   T3s to sampling data by least squares. They see a fit through its model at a point, and reach T3s only through a geometry and the data
   only through the engine, so one algorithm serves every geometry, layer and kind." (His word covers this one edit, at that step.)

**Added to the mini-arc on 2026-12-20: the padded start** (from a walk through `aligned_padded_frame` with the maintainer). What the
alignment is, in his words: at a degenerate point the tangent space is a family, one for each limit of tangent spaces of non-degenerate
points; the function selects the one that best approximates a hint in a Galerkin sense, by a fixed-point iteration on projections of the
hint. Its inputs: the degenerate point's subspaces (its frame at minimal ranks), the target ranks, the hint as a projection, the method's
parameters, and (not built) an initial guess for the frame. Found: four versions exist (the algebra functions in `padded_frames.py` and
`uniform_padded_frames.py`; frontend functions in `tangent_vectors.py` and `uniform_tangent_vectors.py` that take the old point and return a
base point; a member of the two backend manifold geometries with another signature, `(x0, x_old, project, hint, ..., timing)`, which exists
only because the optimizers could not call T3 algebra; `padded_start` in the optimizers, which calls the member). His design:

- "we should have the backend algebra functions, frontend twins which match its signature exactly but with frontend objects replacing backend
  ones (e.g., old_frame), the padded_start function, and everything else is deleted."
- **No stack in the alignment loop**: "each element of the stack may require different numbers of iterations to converge. I would prefer that
  the user unstack and call the function on each element individually, then restack ... for now I do not think stacking should be supported
  inside any iterative method which ends based on a numerical tolerance. Even in things like truncated_svd we refuse a stack when a numerical
  tolerance is provided." (The loop stops on the largest movement over the stack, so today an element's result depends on the others.) The
  single pass and the hint-free start have no tolerance and may keep a stack.
- "Do not worry about breaking old releases. The next release breaks almost everything already."

Consequences to carry into the plan: the frontend twins become frame in, frame out (padding the centers is a separate call, which exists;
the default projection by the hint's class goes or is a stated exception); "the frame of the point at its minimal ranks" becomes a stated
precondition; `padded_start` takes the old point and the target ranks, makes the old frame, chooses the layer's algebra function, reads the
sharing groups and pads the centers at each pass, so it lives with the fitting code that knows T3s and not in the file of algorithms; the
`'cone'` reference is rebuilt as `padded_start` from the zero tensor; the guard against a stack that mixes structurally zero and nonzero old
points goes with the stack. **Two questions put to him and not yet answered:** whether the seconds of each alignment pass
(`newton_cg(timing=True)`) may be dropped for the total; whether `newton_cg` loses `padded_from=` in favour of `start_base_point=` with a
separate call of `padded_start`. Also offered: a search for other iterative functions that stop on a tolerance and take a stack.

Not decided and not part of the mini-arc: splitting each optimizer into a blind algorithm and a T3 driver (to look at again when `fit(...)`,
the ladder of ranks, is built). The text below is the question as it stood before; most of it describes a design (`SamplingKind`) that is no
longer in the code.

---

## The checkers, decided one by one (2026-12-20)

_From `dev/archive/matcher_arc_2026-12-20/workshop_2026-12-14/OUTCOMES.md`, lines 645 to 668; now at `dev/archive/matcher_arc_2026-12-20/workshop_2026-12-14/OUTCOMES.md`._

**Note, 2026-12-20:** Its last sub-item, the data checkers of `packing`, is item A#4 of this unit. The rest is done (`94a5a713`).

- **Case 5, the predicates (`*_weights_consistent`) and the checkers generally**: "Most of these are historical. Before the matcher, we left
  correctness checking out of most of the backend functions, because it was too complicated and would bloat the codebase. But we wanted to
  allow the user to do checks if they so desired. Hence these checker functions. Now with the matcher in place, these checking functions may
  no longer be necessary. So my lean is D [remove], but cautiously. If there is a checker whose functionality is subsumed by the matcher
  engine, we can remove it, and that is viewed as a win for the matcher arc. For cases where it is not totally clear (maybe the matcher does
  most of the work but there is a small piece it cannot do), we have to look at it case by case. My lean in these cases is to remove the
  checker and hoist the small remaining checks into the functions themselves. But this cannot be done as a blanket rule, judgement is needed
  based on the circumstances." An inventory of the structural checkers is being made for him to judge from, one by one.
- **The checkers, decided one by one** (the inventory found 4 weight predicates, 10 data checkers in `packing` with
  `LeastSquaresBatch.check`, `check_mode_scales`, and things that are not checkers: `validate_sharing` a converter, `frame_form` a reader,
  `check_given_base_point` numerical, `require_frame_structure` and `tt_require_open_or_size_one` checks already inside functions):
  - The ragged predicates `t3_weights_consistent`, `fv_weights_consistent` and their `is_consistent_with` methods: "Yes, remove." They are
    copies of the absorb functions' parse.
  - The uniform predicates carry a check the absorb functions lack (the weights' masks equal the object's: `ut3_absorb_weights` and
    `ufv_absorb_weights` return a wrong answer silently without it): hoist it into the two functions, the second gaining a masks argument,
    and remove the predicates. "Ok, but weakly and not precedent. The concern is forcing backend functions to become heavier (more
    arguments) just for the purpose of checking things. Here I guess it is ok. I don't want this to become a pattern applied blindly going
    forward."
  - `check_mode_scales`: the backend rescale functions state one scale per coordinate, `(N[i],)`, and parse it; the length-1 broadcast is
    refused; the checker goes. ("Yes.") The two regimes he named are two mechanisms: one scale per mode and jet order is a block weight;
    a scale per component of a mode is a mode rescaling (a change of coordinates, undone by `unscale_modes`) or a full weight.
  - A non-raising entry point of the parser: "Nothing now. The user can use your try/except recipe."
  - The data checkers of `packing`: to the fitting mini-arc, with the idea that the batch checks its own arrays when it is built, as the
    other frontend classes do.

---

## The dry port of T3Polynomial: what the consumer saw (2026-12-08)

_From `dev/dry_port_t3polynomial/NOTES.md`, lines 55 to 140; now at `dev/archive/dry_port_t3polynomial_2026-12-08/NOTES.md`._

**Note, 2026-12-20:** Written before the redesign of frames and tangents and before the padded start was rebuilt: the script uses `padded_from`, `'cone'` and `start_frame`, which are gone. Kept for the consumer's observations, which are to be re-checked when the port is re-run.

##### Library calls in `t3polynomial/` that this branch breaks

Only `t3polynomial/fitting.py` imports the library. Everything else it uses still works unchanged:
`from_t3(X, N=)`, the `UniformTuckerTensorTrain` constructor and `.tucker_supercore` / `.tt_supercore` /
`.masks` / `.N`, `to_t3`, `resize`, `continuation_ranks`, `has_shared_tucker_factors`, `manifold_dim`,
`MANIFOLD`, `UNIFORM_MANIFOLD`, `shared_geometry.shared`, and `T.probe(ww)` in `polynomial_predict`.

| Where (at dbda0de) | 2026.5.0 call | Becomes |
|---|---|---|
| `fitting.py:225`, `:236` | `topt.newton_cg(geom, 'probe_derivatives', (ww, pp), data, X0, order=J, weight=w, val_sample=, val_data=, ...)` | `prepare_probe_derivative_data` + `LeastSquaresBatch('probe', (J,), affine_jet(ww, pp), y, block_weight=)` (`.pack(N=ux0.N)` on a uniform point) + `newton_cg(geom, LeastSquaresOracle(), batch, X0, val_batch=, ...)` |
| `fitting.py:384-385`, `:597-598` | `X.probe_derivatives(ww, pp, J)` | `probe_taylor_to_derivatives((J,), X.probe(affine_jet(ww, pp), order=(J,)))` |
| `newton_kwargs={'chunk_size': None}` (its docstrings, lines 74-78, 459, 529-530; its scripts) | `chunk_size=` | removed; `newton_cg` raises `TypeError` on it |
| module and function docstrings | the `'probe_derivatives'` kind, `weight=`, the bare-vector rule | prose |

##### Files in T3Polynomial's `scripts/` and `tests/` that use removed names

From a search for `'probe_derivatives'` (the kind), `.probe_derivatives(`, `probe_derivatives_kind`,
`dense_probe_derivatives`, `least_squares_problem`, `_geometry_ops`, `chunk_size`, `val_sample`, `val_data`,
`optimizers.padded_start`, and the moved modules `t3toolbox.backend.{fitting, fv_conversions, fv_operations,
optimizers, ranks, sampling_derivatives, tv_operations}` and `t3toolbox.corewise` (now under
`backend/algebra/`, `backend/optimization/`, `backend/base/corewise.py`): 27 Python files and one README.

scripts: `b01_backend_bench`, `d05_darcy_fit_assess`, `d06_level_diagnostics`, `d07_curvature_dispersion`,
`d08_profile_ops`, `d09_slot_tables`, `d10_darcy_o01_fit`, `d11_profile_ops`, `e01_eigen_fit`, `g01_g0_common`,
`g04_start_frames`, `g05_cone_ladder`, `g06_aligned_frame`, `g06b_movement_diag`, `g06c_cycle_repro`,
`g06d_cycle_minimal`, `h01_hessian_playground`, `n01_deq_compress`, `o01_ot_fit`, `s00b_toy_sharing`, `s05_fit`,
`w03_switch_benchmark`, `x01_backend_divergence_probe`, `x02_top_order_comparison`, `x06_hessian_fd_probe`,
`x07_hessian_free_newton` (`.py`), and `w03_README.md`.

tests: `test_jets_identities.py`. (`test_fitting_recovery.py` and `test_fitting_selection.py` break only through
`fitting.py`, and pass their calls through `_newton_fit` in a form the port keeps.)

The search finds names, not signatures: a script calling a surviving name with a changed signature is not in it.

##### What the new interface looks like from the consumer's side

Wrong or missing in the library:

- **`t3toolbox.__version__` still says `2026.5.0` on this branch** (`pyproject.toml:14`). A benchmark that
  records the version will label both arms 2026.5.0. Worth bumping, or recording the commit, before Part 2.
- **No one-call scoring in derivative form.** `X.probe_derivatives(ww, pp, J)` became three calls
  (`affine_jet`, `probe(order=)`, `probe_taylor_to_derivatives`). Each is in `t3toolbox.fitting`, so nothing
  had to come from the backend, but every consumer with derivative data will write this same line.
  Whether that is "missing" or "fine as is" is a design call; it is the one place the port felt longer.

Just different, and worth knowing:

- **The `k!` sits in two places, and only one is silent when wrong.** The data are divided by `k!`, the
  block weight multiplied by `k!`. `prepare_probe_derivative_data` does both together, and the port uses
  only it. The easy mistake is a weight computed from derivative data (as T3Polynomial's `per_order_weights`
  and `per_block_weights` are) passed straight as `block_weight` beside Taylor data: slot `k` is then
  under-weighted by `k!` (`k!²` in the objective, 36 at `J = 3`), with no error. Nothing in the library can
  catch it: it does not know which coordinates a weight was chosen in.
- **The weight's misfit is unchanged by the conversion**: `weight × residual` is the same number in either
  coordinates, so the objective, `g0norm`, the per-block relative errors in the display table, and
  T3Polynomial's own `weighted_misfit` all mean what they did. Only raw residual and data arrays differ.
- **A bare per-slot weight `(J+1,)` is refused**: a block weight has exactly the shape `(d, J+1)`. The tiling
  is one line and the error is loud.
- **The validation batch is built by hand**: `prepare_probe_derivative_data` converts the validation data,
  but the second `LeastSquaresBatch` (with the block weight repeated) and its second `.pack(N=)` are the
  caller's. Five lines; it reads as plumbing.
- **Two widths to keep in step on the uniform path**: `from_t3(X0)` chooses `N`, and the batch is packed
  separately. Packing at `N=ux0.N` is safe; the defaults happen to agree here (`N` = largest mode size, 7).
- `order` is the tuple `(J,)`, and `J = 0` is `(0,)`, not `()`; both work and nothing needed special-casing.
- `chunk_size` raises `TypeError` rather than being ignored, so every script passing it fails loudly.

##### Speed and memory as seen (no comparison with 2026.5.0)

- `'uniform_jax'` on CPU is 2 to 3 times slower than ragged here (49 s against 16 s for the uniform ladder),
  mostly compilation: 21 s for the first adaptive level, where ragged takes 2 s. T3Polynomial's own
  docstring says the same of 2026.5.0 on CPU; it is not new.
- `'uniform'` (numpy) is within 1.5 times of ragged.
- Memory was not measured; at this size (W = 160) it is not visible. Chunking is gone until Part 2, so
  the Darcy sizes on `'uniform_jax'` are where to look first.

##### Not done

- No benchmark against 2026.5.0, and no memory measurement of a per-sample weight as a full weight
  (the old checklist's item 4). T3Polynomial's weights here are all block weights.
- Its scripts were not converted or run; the list above gives their names only.
- The dead cell at `J = degree` (a block of weight exactly 0, which should drop out) is not exercised:
  the toy runs at `J = 3 < degree = 4`, where every cell is live. A zero block weight stays zero after the
  `k!` (it is a product), so it should hold, but it was not run.
- `sharing=` and `selection='forward_summed_reverse'` were not run; they do not touch the replaced calls.
- The research repository was not scanned.
