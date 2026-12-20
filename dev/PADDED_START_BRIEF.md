# The padded start: one design, three layers

_2026-12-20, by the orchestrator, from a walk through `aligned_padded_frame` with the maintainer. His words are in
`dev/OPEN_QUESTION_extension_surface.md` (top, "Added to the mini-arc on 2026-12-20: the padded start") and are the authority where this
page is short. Read also `CLAUDE.md`; `docs/aligned_padded_frame.md` (the user guide of the alignment); the module docstring of
`t3toolbox/backend/algebra/padded_frames.py`._

## What the alignment is

At a degenerate point (ranks lower than the target) the tangent space is a family, one for each limit of tangent spaces of nearby
non-degenerate points. The alignment selects the member that best approximates a hint tensor in a Galerkin sense, by a fixed-point iteration
that uses only projections of the hint. It is hard, and an exact minimizer is not expected. Its inputs: the degenerate point's subspaces
(its frame at its minimal ranks), the target ranks, the hint as a projection, and the method's parameters.

## Today

Four versions: the algebra functions (`padded_frames.fv_aligned_padded_frame`, `uniform_padded_frames.ufv_aligned_padded_frame`: old frame,
target ranks, hint, project); frontend functions of the same names in `tangent_vectors.py` and `uniform_tangent_vectors.py` (they take the
old point and return a base point); a member `aligned_padded_frame(x0, x_old, project, hint, ..., timing)` of the two backend manifold
geometries, which exists only because the optimizers were not to call T3 algebra; and `padded_start` in `backend/optimization/optimizers.py`,
which calls the member. `newton_cg` bundles two alignments and passes their options through its own signature: `padded_from=` with six
`padded_*` options (the start), and `g0_reference='cone'` with six `cone_*` options (the reference of its stopping test).

## The design (the maintainer's)

"we should have the backend algebra functions, frontend twins which match its signature exactly but with frontend objects replacing backend
ones (e.g., old_frame), the padded_start function, and everything else is deleted."

| Piece | What it is after this work |
|---|---|
| The algebra functions | As they are, but **the loop takes no stack**: "I do not think stacking should be supported inside any iterative method which ends based on a numerical tolerance" (today it stops on the largest movement over the stack, so one element's result depends on the others). The movement of a pass is then one number. The single pass (`tv_align_padded_frame`, `utv_align_padded_frame`) and the hint-free start (`fv_padded_frame`, `ufv_padded_frame`) have no tolerance and keep their stack. The guard against a stack that mixes structurally zero and nonzero old points goes with the stack. |
| The frontend twins | The algebra function's signature exactly, with frontend objects for backend ones: a frame in (`T3Frame`, `UT3Frame`), a frame out, the movements. The centers of a point at the new frame are a separate call, which exists (`fv_padded_centers` and its frontend form). That the frame is the frame of the point at its minimal ranks is a stated precondition. |
| `padded_start` | Takes the geometry, the oracle, the batch, **the old point** and **the target ranks**, and the alignment's parameters. It makes the old frame from the old point, calls the layer's algebra function with the oracle's gradient as the hint (padding the centers at each pass so the oracle can evaluate it), and returns the start as a base point `(frame, centers)` together with **the total seconds of the alignment and the movement of each pass** (their count is the number of passes). The zero tensor is a point of rank 0, not `None`. No `x0` argument: the padded point is what the returned base point is a point of. It calls T3 algebra, so it does not live in the file of algorithms, whose import rule stays (`tests/test_import_graph.py`): give it a home in `backend/optimization/` beside the geometry, and a frontend form that takes and returns frontend objects. |
| `newton_cg`, `gradient_descent` | Lose `padded_from`, the six `padded_*`, `g0_reference='cone'` and the six `cone_*`. A padded start is passed as `start_base_point=`; a reference computed from an aligned zero frame is passed as the number `g0norm_newton=` (or the option of that role in `gradient_descent`). `'zero'` and `'warm_start'` stay. His words: "I would prefer to have the padded start done outside of newton_cg, rather than bundling it together and passing options through the seam to control it"; and for the cone, "Yes, move the cone reference outside newton_cg too." |
| Timing | The seconds of each pass go. `padded_start` reports the total and the number of passes: "The purpose of the timing is to allow a user who is seeking increased optimization performance to tune the parameters of the alignment (e.g., tolerance, max iterations) or decide to turn it off." `newton_cg(timing=True)` no longer reports alignment or reference passes. |
| Deleted | The two geometry members; the optimizers' `_aligned_padded_frame`, `_alignment_member`, the check of what a member returns, `_cone_reference`, the protocol's text on the member; `with_frame` if nothing else uses it; the frontend's `_old_point_data` and its check that `padded_from` and `x0` are one tensor; the tests of a geometry without the member or with a member that returns something else. |

How a user gets the number for a cone reference (the gradient norm at the aligned zero frame) should be a short recipe with what exists (a
local model at the returned base point, its gradient, the Riesz map, the geometry's norm). If no such recipe exists, say so in your report
with the smallest thing that would give one, and do not build it.

"Do not worry about breaking old releases. The next release breaks almost everything already."

## Follow

Docs and examples that use `padded_from`, `'cone'` or the frontend functions: `docs/aligned_padded_frame.md`,
`docs/fitting_and_optimization.md` (the sections that are current; leave its stale sections 1, 3, 4.3, 4.4 to the mini-arc),
`docs/howdoi/` (the page on ranks), `examples/`, the glossary, `CHANGELOG.md` ("Changed — breaking"). A continuation of a fit at higher ranks
should read as two calls: `padded_start`, then `newton_cg(..., start_base_point=...)`.

## What good looks like

Less code than before. One design at three layers, each a thin step above the one below. No option that changes what a function returns.
Nothing kept because a test or an old call exercised it; a test of something deleted is deleted, and a test of the alignment's results is
kept and moved to the function that now owns the result. Results of an unstacked alignment and of a fit started from it agree with before to
rounding; identical bits are not required.
