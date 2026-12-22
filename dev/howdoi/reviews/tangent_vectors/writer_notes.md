# Writer notes: tangent_vectors.md

## Proposed landing-page entry

**... work with tangent vectors?** → [Tangent vectors](tangent_vectors.md)

- [make the frame at a point, and count the dimensions of the tangent space](tangent_vectors.md#frames-and-tangent-spaces)
- [make random, zero and unit tangent vectors](tangent_vectors.md#random-zero-and-unit-vectors)
- [project a T3 or a dense tensor onto the tangent space](tangent_vectors.md#project-a-tensor-onto-the-tangent-space)
- [check and fix the gauge](tangent_vectors.md#the-gauge), and choose between
  [`project` and `project_oblique`](tangent_vectors.md#project-or-project-oblique)
- [retract to the manifold](tangent_vectors.md#retract) and
  [transport to another tangent space](tangent_vectors.md#transport)
- [choose between the `MANIFOLD` and `COREWISE` geometries](tangent_vectors.md#the-two-geometries)
- do the same with [uniform tangent vectors](tangent_vectors.md#uniform-tangent-vectors), or with
  the backend functions for [ragged](tangent_vectors.md#backend-ragged-frames-and-variations) or
  [uniform](tangent_vectors.md#backend-uniform-frames-and-variations) data

(toctree entry: `tangent_vectors`)

## Programs

`tangent_vectors_frames.py`, `_make.py`, `_gauge.py`, `_move.py`, `_corewise.py`, `_uniform.py`,
`_backend.py`, `_backend_uniform.py`. The ragged frontend is split by topic (four programs) rather
than one per column, so that every `##` section a reader lands on is a complete program.

## Left out, and why

- Sampling a tangent vector (`probe` / `apply` / `entries`, transposes, derivatives): under change
  (SESSION.md).
- Fitting, `fitting.LocalModel`, optimizers; how to obtain a gradient (`jax.grad`): out of scope.
  The page has one sentence saying `project_ambient` turns a Euclidean gradient into a Riemannian one.
- Arithmetic, inner products, norms, the gauge trap for inner products: arithmetic.md (linked).
  Stacks `C` / `K`: stacking.md. Ragged/uniform conversion: ragged_uniform.md. Retract as rounding:
  rounding.md.
- `T3Frame.padded`, `T3Tangent.align_padded`, `fv_aligned_padded_frame` (rank continuation): a
  fitting tool; candidate for a "change the ranks" page.
- Shared factors (`shared(...)`), weighted norms (`T3FrameWeights`): their own topics.
- `save` / `load`, `reverse`, `T3Frame.orthogonalize`, `is_consistent`: neighbours of little use
  here. `is_consistent` also differs between the two exports (main densifies and tests
  `<= rtol * ||right||`; the branch uses a cached core-wise residual with `max(1, ||right||)`), so
  it was avoided.
- `tv_corewise_lift` / `utv_corewise_lift` (exact-Hessian machinery): fitting.
- (Round 1) The uniform backend corewise retraction is now run, with its variations built in the
  frontend.

## Library behaviour that surprised me (not claimed to be bugs)

1. `COREWISE.retract(0.001 * u)` with `u = MANIFOLD.randn(MANIFOLD.frame(x))` at a minimal-rank
   frame raises nothing and returns a point whose distance from `x + 0.001 u` is about 480 times
   the step. The docstring calls pairing each geometry with its frames "the caller's contract";
   the page shows it as a wart.
2. `t3_orthogonal_representations(x)` returns variations that, paired with the frame, represent
   `2d * x` (here `6 * X`), and they are not gauged. Users who take both outputs as "x as a
   tangent vector" get a wrong result; the page says to take the frame only.
3. `UNIFORM_MANIFOLD.project_ambient(frame, Y)` with a dense `Y` raises `TypeError`; the ragged
   twin accepts dense arrays. Documented; the page shows the route through the ragged layer
   (`frame.to_t3frame()` then `UT3Tangent.from_t3tangent`), which lands at a frame numerically
   equal to the uniform one, so the result adds to uniform vectors at `frame`.
4. `MANIFOLD.retract(0.01 * MANIFOLD.randn(MANIFOLD.frame(xn)))` with
   `xn = TuckerTensorTrain.randn((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))` (non-minimal) returns Tucker
   ranks `(4, 4, 2)`: neither the frame's `(4, 4, 4)` nor the minimal `(2, 4, 2)`. The docs say it
   "drops the numerically redundant rank"; here it dropped only part of it. The page says only
   that retract keeps the frame's ranks when they are minimal.
5. `T3Tangent.normalized()` scales by the coordinate norm, so on an ungauged vector the dense norm
   is not 1 (0.94 in the example). Documented in its docstring; shown on the page.
6. `UT3Tangent` has no `to_vector` / `from_vector` (the ragged class has both).
7. `MANIFOLD.project(g)` is not the ambient projection of `g.to_dense()` (it projects the
   coordinates); `MANIFOLD.project_ambient(frame, G)` is. The page explains the difference.
