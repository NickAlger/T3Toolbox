# U34. The cost of a sweep that is accurate column by column

**State.** Noted on 2026-12-31, to be picked up after U25. Nothing here blocks anything.

## What it is

Since 2026-12-31 (commit `50b469006`) every step of a sweep that orthogonalizes takes two SVDs (`linalg._orthonormal_and_remainder`): one of the unfolding with its columns scaled to one size, and one of the small remainder, which makes `U` the singular basis of the unscaled matrix. The reason: one SVD is accurate relative to the largest column only, and `norm`, `inner` and `t3svd` of a chain whose blocks differ much in size, such as the T3 of a tangent vector, lost their digits. It is a repair of the sweep, found through its callers.

The cost is on every caller of a left or a down orthogonalization, the retraction of a manifold fit among them, whose own cheap balance was removed in favour of it. The implementer measured 15 to 65% on compiled sweeps; this has not been measured again.

## The question

How to get the accuracy at less cost. Two ideas, neither tried:

- **A flag** by which the caller takes the cheaper, less robust step (the maintainer's first thought). It would stand in the signature of every function that sweeps, on both layers.
- **One SVD where no singular basis is needed.** A step that only orthogonalizes needs any orthonormal `U` with the zero directions last, and the SVD of the scaled matrix gives that. Only a step whose result is truncated by position needs the singular basis of the unscaled matrix (the uniform T3-SVD reuses the down step this way). If that is the only such caller, the others can be accurate at the old price, without a flag. Which callers rely on the exact basis is not checked.

## Two older tests that changed with the sweep

Both were changed in `50b469006` so that they pass with the new step. Neither is verified to be the fault of the test alone; look at them when the sweep is looked at.

- `tests/backend/test_curvature.py`, `TestExactLocalModel` (near line 1090): the point is redrawn, up to 20 times, until the smallest singular value of the lift is above `5e-3`. Its comment says the difference at a nearly singular lift is all rounding. The input was drawn once before.
- `tests/test_fitting.py` (near line 492): an absolute tolerance of `1e-11` became `1e-12` relative to the largest entry, which is about `1e-8` for the numbers there.

## First step

Measure the cost (a retraction, `norm`, `t3svd`, compiled and not, before and after `50b469006`), then try the second idea on the tests of unbalanced chains (`tests/backend/test_retraction_scale.py`, `tests/uniform/test_backend_to_dense_norm_inner.py`).
