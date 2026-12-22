# Deferred and rejected — the ledger

For someone about to propose or build a feature or a design change: look here first to see whether
it was weighed before, and why it went the way it did. A rejected entry gives the reason, so a new
argument can be judged against it; a deferred entry says what it would take and what covers the
need meanwhile. Entries whose full account lives in another internals page appear here as short
cross-references.

## Rejected

- **Truncation kwargs on dense tangent projection** (`project_dense_onto_tangent`). With the library's
  full-SVD `truncated_svd`, the T3-SVD-then-project path's *first* matricization SVD costs `O(Nᵈ·N₀)`
  whatever the tolerance (truncation only shrinks steps that are not the bottleneck), while the
  contraction method's dominant step is `O(Nᵈ·n)` with `n ≤ N₀` the Tucker rank. Contraction is
  cheaper everywhere; the literature agrees (projection is contractions; the SVD belongs to retraction
  and rounding).
- **A global or ambient jit toggle** (context manager, module flag, contextvar). The bar for a global
  toggle is very high: `safety.py`'s contextvar is the one global, and it is accepted because it does
  not change the numbers. The jit choice is per function, at the call site, which is what the
  optimizers' `use_jit` parameters and the close-over recipe give.
- **The exact Hessian by automatic differentiation**, as the shipped route; it is kept as an oracle.
  Differentiating *through the T3-SVD* (the "level 3" Hessian of `f ∘ R`) is expensive, numerically
  fragile at the near-degenerate points continuation lives at, and unnecessary: the T3-SVD retraction
  is second order, so the Riemannian Hessian is the Lagrangian form the hand-written two-hole sweeps
  compute exactly. A `jax.jvp` of the corewise transpose and a polynomial finite difference are the
  **test oracles** (`TestCurvatureJvpOracle` in `tests/test_dispatch.py`; the block-sum and dense
  oracles of `tests/backend/_curvature_oracles.py`). As a production path the jvp would make the numpy
  path depend on jax and give up the factored assemblies.
- **The damping as a geometry field.** It changes how the solver approaches the problem, not the set
  optimized over, so it is a solver option passed to the call that reads it
  ([`parameters_not_closures.md`](parameters_not_closures.md#where-a-value-goes), "Where a value goes").
- **Other completions for the zero-reference frame.** The library uses the seeded, keyed, nested Haar
  recipe ([`curvature_internals.md`](curvature_internals.md)). (a) A coordinate-aligned completion (an
  identity prefix, or LAPACK's completion of a zero core) gives a reference of **exactly 0** on data
  with no energy on the leading coordinates. (b) `'warm_start'` as the default with `'zero'` opt-in
  keeps the continuation deflation the zero reference removes (every warm-started level ran to its
  cap at the default `gtol_rel`). (c) Per-mode seeds are equivalent to the per-group keying used (a
  singleton group is its mode). A possible refinement, not planned: averaging the reference over a few
  seeds (each draw is a one-sweep estimate of a frame-averaged norm; the O(1) spread across seeds is
  that estimate's sampling variance).

- **Riemannian Adam as a supported optimizer.** Adam's moments are kept entry by entry, and on the manifold the
  entries of tangent coordinates depend on the gauge of the frame, so they have no meaning from one point to the
  next. `adam` on a manifold geometry runs with a warning. A version that makes sense needs transported moments and
  a coordinate-free second moment, which is new design work; `newton_cg` and `gradient_descent` cover the manifold.
- **Ambient transposes with jets.** Deliberately not built: the back-projection has intrinsically exponential
  rank, and there is no use case. The tangent and corewise transposes take jets.

## Deferred (would be built if the need arises)

### The uniform layer

- **Uniform twins of `resize`, `to_vector`, `from_vector`.** The uniform layer has what is faster there; the rest goes through ragged and
  back (the maintainer, 2026-12-22). Growing the ranks inside the layer is `UT3BasePoint.augmented`, which does not need `resize`; a flat
  vector would have to say what becomes of the masks.
- **Joining uniform T3s whose masks differ at the seam** (rejected, the maintainer, 2026-12-22): "like trying to plug in a cord to a plug
  that doesn't match because the pins are in the wrong locations". Matching by order is one choice among the permutations, so the
  operation is undefined without an adapter.
- **The uniform tied projection's clip.** `ufv_share_tucker_coordinates`, the shared uniform
  manifold's Riesz map `riesz`, clips at the PADDED dims and does not mask padded `s_g` levels,
  unlike the tied lift, which clips at the REAL dims × the group rank mask. A level between the two
  clips (~1e-15 relative) is kept by the lift and the ragged layer but dropped by the projection: 17 %
  off ragged at a near-singular point, which the equivalence contract exempts (at the default damping
  the Hessian cannot see the difference). The fix touches Gauss-Newton code and needs its own
  check.

### Optimization

- **Stacked optimization.** A stacked point carries a batch of base points `C`, so every objective is
  an array of shape `C`, but the optimizers' convergence tests, Armijo line searches and plateau
  detection reduce it with a Python `float()`. All four optimizers raise `NotImplementedError` at the
  entry rather than failing inside the loop. The *model* supports stacked points and returns a
  shape-`C` objective, so a hand-written loop works today; making the optimizers vectorize over `C`
  (and deciding what a per-element convergence test means when elements converge at different rates)
  is the real work. Low priority. Regularizing a stacked point is a separate, sharper problem: the
  misfit keeps `C` while every regularizer scalar collapses it, so it raises regardless of the
  optimizer ([`fitting_and_optimization.md`](../fitting_and_optimization.md) §4.10).
- **Jitting the outer Newton loop.** Per iteration the host does about a dozen device→host syncs, plus
  one per line-search backtrack (up to 40): noise on a CPU, not on a GPU. The prerequisite (a pytree
  `LocalModel`) is met; what stands in the way is the `callback` diagnostic display, which reads the
  concrete residual on the host (`jax.debug.callback` is the likely route).
- **Riemannian L-BFGS with vector transport**: see the deferred list in
  [`fitting_internals.md`](fitting_internals.md), which also says why plain L-BFGS is not a library
  optimizer (the scipy bridge is the intended pattern).
- **The Newton schedule: an open, empirical question.** Which mode a continuation level should start in
  (Gauss-Newton, exact, or `hessian='switch'`, [`../fitting_and_optimization.md`](../fitting_and_optimization.md)
  §4.14) is unsettled: on the downstream measurements the switch beat exact from the library start and
  lost to it from the aligned start (`augmented_start`). Every schedule knob is a per-call `newton_cg`
  keyword, so a continuation loop can run a per-level schedule. Numbers:
  [`verification_records.md`](verification_records.md).
- **What the Gauss-Newton-to-exact switch leaves out**, each reachable from the shipped pieces.
  *Switching back* (the switch is one-way). *A delayed tracking start*: run the product only once
  Gauss-Newton is visibly linear (its `|1 − ρ|`, or the ratio of successive gradient norms, levels off);
  in the implementation it was adapted from, the switch fired one or two steps before convergence on
  Rosenbrock, where the tracking bought nothing. *A trigger with no product* (Fletcher–Xu: the relative
  decrease of `f`), as a baseline. *A secant `S`* (NL2SOL-style). *Carrying the state across calls*:
  not done for continuation levels, since after a rank increase the run may have left the basin.
  *Thinning or jitting the tracking* (`switch_track_every`, a jitted product, a measured default): on an
  A100 at 10 points × 100 directions the eager product was dispatch-bound, about 80 ms at every rank
  (12–32 Gauss-Newton applies, against about 2 on a CPU), yet at most 3.3 % of a switch run's net wall;
  a jitted product is the candidate if a problem tracks much longer. *Public `_switch_sample` /
  `_gauss_newton_view`* (when a user asks). *The lift diagnostics on Gauss-Newton-phase rows*: left
  `None`, so a Gauss-Newton-phase row equals the pure Gauss-Newton run's; the price is that the rows
  cannot show why the switch holds off near small singular values. *`gradient_descent`, `mc_sgd`,
  `adam`*: no Hessian to switch.
- **Exact-Newton refinements**, each reachable from the shipped pieces. *Storing* the
  residual-dependent curvature state per model instead of recomputing it per Hessian-apply (~+60 % of
  the jet sweep resident for ~10–15 % of the two-hole; the T/S transforms of
  [`curvature_internals.md`](curvature_internals.md) are how). A **preconditioner** for the inner CG, LM
  damping or an NL2SOL-style β (the trust region bounds the step, not the CG count; 3–8
  Hessian-applies per step were measured). A **per-mode** lift damping `ε`. Reusing the shared
  companion's **centers** across the projection and the lift (today recomputed by zipper). A
  **curvature-carrying regularizer hook**: the curvature uses the misfit gradient because `∇ρ` is
  tangent for ridge and weight decay; a Grasedyck–Kramer prior would need an optional
  `Regularizer.normal_gradient`. An **η floor** and an **objective-plateau stop** (the trust region's
  `objective_floor` covers the resolution limit, not a slow plateau). `tr_radius0` carried across
  continuation levels (today each level recomputes `Δ0`). A zero **start** using the canonical
  zero-point frame too: it would make zero-start trajectories independent of the layer, but changes
  today's zero-start numbers; left as is, to investigate.
- **Normal-space sector norms.** The curvature term's normal-space operand Z (the misfit gradient's
  ambient lift) splits into 2^d sectors `E_S = ⊗_k (D_k^⊥ if k ∈ S else D_k)`. The tangent space sees
  `∅` (the core) and the singletons `{k}` (the Tucker slots), so the normal part decomposes as
  `‖N_core‖² = ‖P_∅Z‖² − ‖H^grad‖²`, `‖N_k‖² = ‖P_{k}Z‖² − ‖V_k^grad‖²`, and `‖N_{≥2}‖²` as the
  remainder. Per sector they would say where the data pull leaves the manifold: a rank-continuation
  signal and a curvature diagnostic. Two routes: an exact Gram route, `O(m²dN)`, for apply and entries;
  and unbiased rank-one Gaussian probing, `E[⟨Z, P_S(⊗y_j)⟩²] = ‖P_S Z‖²`, for every kind. Deferred
  because the always-on diagnostics (Δ, ρ, κ, σ_min) cover the solver's needs, and rank continuation
  already reads the T3-SVD matricization and unfolding condition numbers.
- **Structured tangent stacks (`K`): an open idea.** When the `K` tangent vectors carry special
  structure, e.g. an orthonormal block within one tangent space `T_x M`, can `𝒥⁽ˢ⁾` be applied more
  cheaply than by the general 3-group sweep? Plausible angles: shared sub-contractions across the
  block, a factored form of the perturbation edge variables, work that cancels under orthonormality.
  Not pursued; the general path stays the default regardless.

### Operations and internals

- **Fast algorithms for jets in several variables.** With two or more jet variables, `jet_contract` loops over the
  partners' multi-indices, so the compiled program grows with the box of the jet shape. The results are right; a scan
  over more than one jet axis, a better order of the multi-indices, or transforms would live inside `jet_contract`.
- **Consolidating the sharing-partition normalization.** "`None` or all singletons → skip the shared
  path" is open-coded at seven sites in `backend/algebra/ranks.py`, `t3_svd.py` and `ut3_svd.py`, each
  normalizing to a `None` sentinel. `sharing.canonical_groups` is the named form (it normalizes to
  `()`, which a geometry can store as a field and compare by value). The seven are duplicates, not
  wrong; converting them means touching the SVD layer.
- **A shared base for the repeated uniform-geometry methods.** `n_stack`, `stack_shape`, `point_data`
  and `inner` are identical across `UniformManifoldGeometryOps` and `UniformCorewiseGeometryOps` (~20
  lines). A mixin would remove the repetition; dataclass inheritance with defaulted fields is finicky
  enough that the duplication is the clearer of the two for now.
- **numpy 2-operand einsum: `optimize=False` is not BLAS** (low priority). `_grouped_einsum`'s
  docstring says 2-operand contractions "are already BLAS, so they pass straight through on both". For
  numpy that is false: passing through runs `c_einsum`. Forcing the path (`_pairwise_path` already
  returns `('einsum_path', (0,1))` for 2 operands) buys BLAS at a fixed ~20–25 µs dispatch cost, so
  there is a crossover, measured on `'WCi,Cio->WCo'`: **0.1× at W=1, 0.7× at W=32, 1.8× at W=64, 9.0×
  at W=2048**. The current behaviour is a defensible default for small contractions, a tradeoff that
  depends on the regime rather than a bug. The library's operating point is well above the crossover
  (`W` indexes the samples being fitted, so it is large; the core dims are tied to it, `r ≈ a ≈ i ≈ b`
  from 1 to `sqrt(W)/2` for probing and `cbrt(W)/2` for entries and apply), but numpy is not the
  performance path (jax is, and its einsum selects paths well), so the bar is "nothing dumb", not
  "optimal". The BLAS path also sums in another order (a difference of about 1.7e-16).
  The MULTI-operand case is different: there numpy's own optimizer picks a FLOP-tied non-BLAS path, and
  `_pairwise_path` was measured 22× faster on a 4-operand contraction.
- **Small dtype and dispatch leftovers** (measured before the sampling engine; to re-check on it).
  **A float32 fit comes back float64** (numpy, or jax under x64) on every `MANIFOLD` fit and most
  others: default-dtype constructors in several backend modules sit upstream (the sampling scan inits,
  `tt_squash_tails`'s tail vectors, so `t3_orthogonal_representations` builds the frame in float64; the
  TT zipper boundaries; the tangent-to-T3 block builders; the uniform T3-SVD and shared-retraction
  paddings; `to_dense`'s tail vectors). Passing the operands' dtype at each site keeps a float32 numpy
  fit float32 end to end and leaves float64 as it is. It is a piece of work of its own because each
  scan init must take the dtype of ALL its scan's operands (a jax carry may not change type under x64
  with mixed-precision inputs), which wants a mixed-dtype jax test per site. Separately,
  `sharing.fv_share_tucker_coordinates` infers the redistribution's backend from the coordinates only
  but the solve's from all inputs (a mixed numpy / jax call returns numpy through a jax float32 solve:
  harmless, but the two should agree).
