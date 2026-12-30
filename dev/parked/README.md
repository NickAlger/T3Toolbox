# Parked ideas

Ideas waiting on a use case, or on a design the maintainer has not asked for. None is to be dropped for lack of a
consumer in this repository: the library is general-purpose, and its users cannot be seen from here. When one is taken
up it becomes part of a unit (`dev/HANDOFF.md`) or a unit of its own.

`08 §5c` below is the backlog section of the old roadmap, now whole in `dev/archive/docs_bugs_ci_2026-12-21/bugs/carried_over.md`; its items carry
the detail and their sources.

| Idea | Where it is written |
|---|---|
| The exact Hessian's product with the covector to subtract as an input, so that the function needs no metric and only the geometry makes `grad f` (the maintainer, 2026-12-23: low priority, for a later release) | `docs/contributor/curvature_internals.md`, "Where the metric enters"; `dev/archive/engine_boundaries_2026-12-23/checks/where_the_metric_enters.py` |
| The exact Hessian on the manifold for a piece of a chain: the second derivative of `<grad f, Phi(theta)>` needs a matrix message with its dot, and the lift treats the last site apart (2026-12-23) | `dev/archive/engine_boundaries_2026-12-23/README.md`, "The exact Hessian on the manifold by pieces" |
| A Hessian beyond Gauss-Newton that uses only the data metric: the curvature seeded by the residual left after a Gauss-Newton step (the Fisher metric's Riemannian Hessian). The maintainer, 2026-12-23: a curiosity, not to be implemented | `data_metric_hessian.md`, `data_metric_hessian.py` (this folder) |
| Singular-value weights: reciprocal weights blow up where a lossless `t3svd` keeps a zero singular value (a guard `1/max(eps, s)`); a Grasedyck-Kramer frame metric; a `SingularValueRegularizer`; a how-do-I draft whose mathematics the maintainer has not checked | `howdoi_draft_weights_singular_values/` (this folder); `dev/archive/weights_2026-12-22/`, items 3, 5, 6 |
| The stacks of a corewise vector: one today, where the point carries `C` and the perturbation `K + C`. The maintainer, 2026-12-18: "Note it for later. This requires more thinking about the meaning of corewise tangents". With it: `stack_frame` on frames already stacked | `dev/archive/annotations_2026-12-22/carried_over.md`, "The stacks of a corewise vector"; `dev/archive/layer_gaps_2026-12-22/README.md`, items 19, 21 |
| Uniform code that gives right real entries with `nan` or `inf` in the padding. Not promised, and the user's responsibility (the maintainer, 2026-12-23). Measured that day: of 31 operations 7 are right with `nan`, and 29 where the three mask functions (`ut3_apply_masks`, `ufv_apply_frame_masks`, `ufv_apply_coordinates_masks`) select in place of multiplying; `x + y` and `sum_stack` are left | `dev/archive/OPEN_QUESTION_masking_mechanism_2026-12-06_resolved.md` |
| Weights that depend on the sample. Removed from the library on 2026-12-24 (the maintainer: "the weights are properly understood as defining a certain kind of data space inner product, and the inner product shouldn't depend on the sample"; "at least separate it from the main library until we figure out whether it is worth doing and how to do it properly"). To experiment without the feature: a weight `s >= 0` on a sample is that sample rescaled, exactly, for applies and for probes with `d >= 2` (`docs/fitting_and_optimization.md`, section 4.6); for entries, write an entry as an apply of unit vectors. What it cannot give: a weight that varies inside one probed vector from sample to sample, and so the relative misfit weight `1/abs(y)` for probes and per jet slot, which the docs used to recommend | `dev/archive/performance_2026-12-25/PLAN.md`, "Run on real GPUs", item 2; commit `a0bbec9ff` |
| The end sites at their own size inside the uniform orthogonalizations and T3-SVD, whose cost does not grow with the samples and so weighs most in gradient and stochastic gradient methods; the sibling of U31. Parked 2026-12-30 before a trial: the reduced size has to be a static fact given from outside (masks are data under `jit`), more code is touched than in the engine, and a GPU may not show the saving | `end_sites_in_orthogonalization_and_t3svd.md` (this folder) |
| Wishes for the type language, collected when its unit closed | `type_language_wishes.md` (this folder) |
| The ambient derivative transpose (to be rewritten in jets if taken up) | `parked_ambient_derivative_transpose_note.md` (this folder) |
| Compressing a dense array too large for memory, slab by slab, with its program | `FEATURE_IDEAS.md`, `slab_compression/compress_slabs.py` (this folder) |
| The `fit(...)` facade: automatic geometry, optimizer, ranks and start; the ladder of ranks (the largest single item). Splitting each optimizer into a blind algorithm and a T3 driver is to be looked at again when it is built (U12) | 08 §5c item 5 |
| Riemannian Adam: transported moments and a coordinate-free second moment; new design work ("doesn't make sense" on the manifold as the optimizers stand) | 08 §5c item 7 |
| Re-gauging for corewise optimization (recorded as "agreed": treat it as a proposal) | 08 §5c item 8 |
| Forward-only probing (a probe with output for some modes only; T3Polynomial would use it) | 08 §5c item 9 |
| Shared sample vectors: compute `xi` once per sharing group | 08 §5c item 10 |
| Weights on internal edges as (pseudo-)inner products, and orthogonality with respect to them | 08 §5c item 11 |
| Unsummed per-sample blocks from the oracle, and their low-rank structure | 08 §5c item 12 |
| The default weight may change "if and when we figure out a more robust 'just works' method" | 08 §5c item 13 |
| Input-space weighting (an input metric on a mode); an operator data metric | 08 §5c item 15 |
| The switch's other deferred items (switching back, a delayed tracking start, ...) | 08 §5c item 18 |
| Drawing a variable's picture and its dense contraction from one specification ("not examined") | 08 §5c item 20 |
| A display for the other optimizers (through `callback=`) and per-stack tables for batched fits | 08 §5c item 21 |
| The standalone grouped-contractions library | 08 §5c item 22 |
| Fitting an open tensor: the data space, the batches, the model and the optimizers carry no legs and work at boundary size 1 (a stated limitation) | `dev/archive/engine_boundaries_2026-12-23/graded_boundary_messages.md`, "What else belongs to this arc" |
